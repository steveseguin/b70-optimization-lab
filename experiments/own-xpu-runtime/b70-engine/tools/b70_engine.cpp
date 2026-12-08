// b70_engine.cpp — Single-binary unified Xe2 SYCL/ESIMD GGUF engine CLI & persistent --serve worker.
// Supports ALL models in ONE executable:
//   - Inkling-2-Mini (inkling2 / inkling2_loop): native clean-room graphs for --model runs (Inkling2Graph: 1x/TP2/TP4 with
//     expert-sharded TP and DFlash-2, --vision image encoder, prefix cache files and snapshots; Inkling2WideGraph: up
//     to 32 sequences on one card); the embedded Mega-Win #62 backend stays behind ink_run / ink_run_multi,
//     --inkling2-single / --inkling2-wide, positional invocation and --inkling2-legacy
//   - Qwen4-35B-A3B (qwen4exp): HC=4, lazy-mmap PLE, GDN+QSA, 256x8 MoE XMX, MTP 0..7 + adaptive, TP=1/2/4, wide B<=32
//   - Gemma 4 (gemma4), Qwen 3.5/3.6/3.8 (qwen35 / qwen35moe), Llama / Qwen2 / Qwen3 / Qwen3MoE / Phi3
// with native zero-dependency GGUF BPE tokenizer, FP16/Q8_0 KV, 1x/2x/4x TP, Xe2 XMX DPAS prefill, & wide batching.

#include "../src/engine.hpp"
#include "../src/inkling2_backend.hpp"
#include "../src/models/inkling2_graph.hpp"
#include "../src/models/inkling2_wide.hpp"
#include "../../shared/tokenizer.hpp"
#include "b70_cli_args.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

static std::string hex_encode(std::string_view raw) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(raw.size() * 2u);
    for (size_t i = 0; i < raw.size(); ++i) {
        uint8_t b = static_cast<uint8_t>(raw[i]);
        out[i * 2u]      = kHex[b >> 4];
        out[i * 2u + 1u] = kHex[b & 0xFu];
    }
    return out;
}

static bool hex_decode(std::string_view hx, std::string& out) {
    out.clear();
    if (hx.size() % 2u != 0u) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out.reserve(hx.size() / 2u);
    for (size_t i = 0; i < hx.size(); i += 2u) {
        int hi = nib(hx[i]);
        int lo = nib(hx[i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return true;
}

// "1,2,3" (empty items skipped): every item a decimal integer >= 0. Returns "" or the reason.
static std::string parse_csv_tokens(const std::string& s, std::vector<int32_t>& out) {
    out.clear();
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!b70::cli::parse_int(item, v) || v < 0) return "'" + item + "' is not a token id";
        out.push_back(v);
    }
    return {};
}

// A serve reply never spans lines: newlines in an exception message become spaces.
static std::string one_line(std::string s) {
    for (char& c : s)
        if (c == '\n' || c == '\r') c = ' ';
    return s;
}

// Engine: b70::UniversalEngine or NativeInklingEngine (same members and methods).
// Requests are checked completely before anything changes: a malformed or out-of-range request is answered
// "@@ERR bad_request <reason>" (W: "@@ERR bad_wide_args <reason>") and changes nothing. A failure inside the engine
// (an exception from a forward, prefill or reset) is answered "@@ERR failed <command>: <message>" (G after its @@TOK
// lines, instead of @@DONE) and leaves the sequence state unknown, so F, W and G answer "@@ERR needs_reset" until an R
// succeeds. Tokenizer commands (V, E, D) never touch the engine.
template <class Engine>
static void run_serve_loop(Engine& eng, const b70::GGUFTokenizer* tok) {
    // mtp= stays the speculative draft depth (blk.40 MTP or DFlash-2 --spec); spec= names which one.
    // Wave-8E: kv=f16|q8_0 plus mode=lossless|balanced|speed (speed adds topk=<k> delta=<d>).
    std::printf("@@READY arch=%s ctx=%d kv=%s vocab=%d eos=%d tp=%zu slots=%d mtp=%d mtp_adaptive=%d tok=%d spec=%s %s%s\n",
                eng.cfg.arch.c_str(), eng.max_ctx, eng.kv_name(),
                eng.cfg.vocab_size, eng.cfg.eos_id, eng.cards.size(), eng.wide_slots,
                eng.mtp_draft_count(), eng.mtp_is_adaptive() ? 1 : 0, tok ? 1 : 0, eng.spec_kind(),
                eng.quality_desc(" ").c_str(), eng.wire_desc(" ").c_str());
    std::fflush(stdout);

    const int vocab_limit = eng.cfg.vocab_size > 0 ? eng.cfg.vocab_size : std::numeric_limits<int>::max();
    int32_t pending_tok = -1;
    bool needs_reset = false;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const auto fields = b70::cli::split_fields(line);
        if (fields.empty()) continue;
        const std::string cmd(fields[0]);
        auto reply = [](const std::string& text) {
            std::printf("%s\n", text.c_str());
            std::fflush(stdout);
        };
        auto failed = [&](const std::exception& e) {
            needs_reset = true;
            pending_tok = -1;
            reply("@@ERR failed " + cmd + ": " + one_line(e.what()));
        };
        if (cmd == "Q") {
            reply("@@BYE");
            break;
        } else if (cmd == "V") {
            try {
                if (!tok) {
                    reply("@@ERR no_tokenizer");
                } else {
                    const int32_t nv = tok->vocab_size();
                    std::printf("@@VOCAB %d\n", nv);
                    for (int32_t i = 0; i < nv; ++i) {
                        std::string hx = hex_encode(tok->piece_bytes(i, false));
                        std::printf("%s\n", hx.c_str());
                    }
                    std::fflush(stdout);
                }
            } catch (const std::exception& e) {
                reply("@@ERR failed V: " + one_line(e.what()));
            }
        } else if (cmd == "E" || cmd == "E0") {
            try {
                if (!tok) {
                    reply("@@ERR no_tokenizer");
                } else {
                    const std::string hx = fields.size() > 1 ? std::string(fields[1]) : std::string();
                    std::string raw;
                    if (fields.size() > 2 || (!hx.empty() && !hex_decode(hx, raw))) {
                        reply("@@ERR bad_hex");
                    } else {
                        const bool parse_special = (cmd == "E");
                        auto ids = tok->encode(raw, false, parse_special);
                        std::string out = "@@IDS";
                        for (int32_t id : ids) out += " " + std::to_string(id);
                        reply(out);
                    }
                }
            } catch (const std::exception& e) {
                reply("@@ERR failed " + cmd + ": " + one_line(e.what()));
            }
        } else if (cmd == "D") {
            try {
                if (!tok) {
                    reply("@@ERR no_tokenizer");
                } else {
                    std::vector<int32_t> ids;
                    const std::string err = b70::cli::parse_token_fields(fields, 1, tok->vocab_size(), ids);
                    if (!err.empty()) reply("@@ERR bad_request " + err);
                    else reply("@@HEX " + hex_encode(tok->decode(ids, false)));
                }
            } catch (const std::exception& e) {
                reply("@@ERR failed D: " + one_line(e.what()));
            }
        } else if (cmd == "O") {
            int val = 0;
            if (fields.size() != 3 || !b70::cli::parse_int(fields[2], val)) {
                reply("@@ERR bad_option");
                continue;
            }
            try {
                reply(eng.set_runtime_option(std::string(fields[1]), val) ? "@@OK" : "@@ERR bad_option");
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "R") {
            pending_tok = -1;
            try {
                eng.reset();
                needs_reset = false;
                reply("@@OK");
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "I") {
            // I <key> <width> <height> <rgb file>: encode a picture (8-bit RGB rows, top first; a regular file of exactly
            // width x height x 3 bytes) with the --vision encoder and register its rows; a later F prompt feeds them as
            // the contiguous ids first .. first + rows - 1. key: 0 .. 2^30 - 2 with key + rows <= 2^30 - 1.
            // "@@IMG <key> <rows> <first id> <seconds>[ cached]" ("cached": the same pixels were held under that key;
            // other content under a held key: image-id-collision); nothing in the sequence changes.
            if constexpr (requires(Engine& e, std::string& out) { e.add_picture(0, 0, 0, std::string(), out); }) {
                int key = 0, w = 0, h = 0;
                if (fields.size() != 5 || !b70::cli::parse_int(fields[1], key) || key < 0 ||
                    !b70::cli::parse_int(fields[2], w) || !b70::cli::parse_int(fields[3], h) || w < 1 || h < 1) {
                    reply("@@ERR bad_request I: I <key> <width> <height> <rgb file>");
                    continue;
                }
                try {
                    std::string out;
                    eng.add_picture(key, w, h, std::string(fields[4]), out);
                    reply(out);
                } catch (const std::invalid_argument& e) {
                    reply("@@ERR bad_request I: " + one_line(e.what()));
                } catch (const std::exception& e) {
                    reply("@@ERR failed I: " + one_line(e.what()));
                }
            } else {
                reply("@@ERR no_vision");
            }
        } else if (cmd == "F") {
            std::vector<int32_t> toks;
            // An engine with registered pictures (I) also takes their ids in a prompt.
            constexpr bool pictures = requires(Engine& e) { e.is_picture(int32_t{}); };
            std::string err =
                b70::cli::parse_token_fields(fields, 1, pictures ? std::numeric_limits<int>::max() : vocab_limit, toks);
            if constexpr (pictures)
                for (size_t i = 0; err.empty() && i < toks.size(); ++i)
                    if (toks[i] >= vocab_limit && !eng.is_picture(toks[i]))
                        err = "token " + std::to_string(toks[i]) + " is outside the vocabulary";
            if (err.empty() && toks.size() > static_cast<size_t>(std::max(0, eng.max_ctx - eng.cur_pos)))
                err = "prompt of " + std::to_string(toks.size()) + " tokens does not fit the context (" +
                      std::to_string(eng.max_ctx - eng.cur_pos) + " positions left)";
            if (!err.empty()) {
                pending_tok = -1;
                reply("@@ERR bad_request " + err);
                continue;
            }
            if (needs_reset) {
                pending_tok = -1;
                reply("@@ERR needs_reset");
                continue;
            }
            try {
                auto t0 = std::chrono::steady_clock::now();
                pending_tok = eng.prefill(toks);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                // "@@FED <tokens> <next> <ms>"; an engine with prefix reuse appends the split: positions restored from a
                // cache file or snapshot, positions evaluated, and the restore's milliseconds (ms stays the whole F).
                if constexpr (requires { eng.last_prefill.restored; }) {
                    const auto& pf = eng.last_prefill;
                    std::printf("@@FED %zu %d %.2f restored=%zu eval=%zu restore_ms=%.2f\n", toks.size(), pending_tok, ms,
                                pf.restored, pf.evaluated, pf.restore_ms);
                } else {
                    std::printf("@@FED %zu %d %.2f\n", toks.size(), pending_tok, ms);
                }
                std::fflush(stdout);
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "W") {
            // Wide batch step: W <B> <slot0:pos0:tok0> <slot1:pos1:tok1> ...
            std::vector<b70::cli::WideTuple> tuples;
            std::string err = b70::cli::parse_wide_fields(fields, 1, std::max(1, eng.wide_slots), eng.max_ctx,
                                                          vocab_limit, tuples);
            std::vector<int32_t> slots, pos_arr, toks, out_next;
            for (const auto& t : tuples) {
                slots.push_back(t.slot);
                pos_arr.push_back(t.pos);
                toks.push_back(t.tok);
            }
            if constexpr (requires { eng.wide_request_error(toks, slots, pos_arr); }) {
                if (err.empty()) err = eng.wide_request_error(toks, slots, pos_arr);
            }
            if (!err.empty()) {
                reply("@@ERR bad_wide_args " + err);
                continue;
            }
            if (needs_reset) {
                reply("@@ERR needs_reset");
                continue;
            }
            try {
                auto t0 = std::chrono::steady_clock::now();
                eng.decode_wide(toks, slots, pos_arr, out_next);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::printf("@@WTOK");
                for (int32_t nt : out_next) std::printf(" %d", nt);
                std::printf(" %.2f\n", ms);
                std::fflush(stdout);
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "G") {
            int max_gen = 64;
            std::vector<int32_t> stops;
            if (fields.size() > 1 && (!b70::cli::parse_int(fields[1], max_gen) || max_gen < 0)) {
                reply("@@ERR bad_request G: max_gen must be an integer >= 0");
                continue;
            }
            bool bad = false;
            for (size_t i = 2; i < fields.size() && !bad; ++i) {
                int st = 0;
                bad = !b70::cli::parse_int(fields[i], st);
                stops.push_back(st);
            }
            if (bad) {
                reply("@@ERR bad_request G: stop ids must be integers");
                continue;
            }
            if (needs_reset) {
                pending_tok = -1;
                reply("@@ERR needs_reset");
                continue;
            }
            if (stops.empty() && eng.cfg.eos_id >= 0) stops.push_back(eng.cfg.eos_id);
            if (eng.cfg.eot_id >= 0) stops.push_back(eng.cfg.eot_id);

            auto is_stop = [&](int32_t id) {
                for (int32_t s : stops) if (s == id) return true;
                return false;
            };

            auto t0 = std::chrono::steady_clock::now();
            int gen_n = 0;
            int32_t cur = pending_tok;
            pending_tok = -1;
            std::vector<int32_t> step_toks;
            char out_buf[256];
            try {
                if (gen_n < max_gen && cur >= 0) {
                    if (is_stop(cur)) {
                        std::printf("@@EOS %d\n", cur);
                        std::fflush(stdout);
                        cur = -1;
                    } else {
                        std::printf("@@TOK %d\n", cur);
                        std::fflush(stdout);
                        gen_n++;
                    }
                }
                // Feeding `cur` writes position cur_pos, so a step is legal while cur_pos < max_ctx; a speculative
                // step emits at most as many tokens as positions remain.
                while (gen_n < max_gen && cur >= 0 && eng.cur_pos < eng.max_ctx) {
                    if (eng.mtp_draft_count() > 0) {
                        const int rem = std::min(max_gen - gen_n, eng.max_ctx - eng.cur_pos);
                        eng.decode_step_mtp(cur, rem, step_toks, nullptr, nullptr, &stops);
                        if (step_toks.empty()) break;
                        int bpos = 0;
                        bool stopped = false;
                        for (size_t si = 0; si < step_toks.size(); ++si) {
                            int32_t t = step_toks[si];
                            if (is_stop(t)) {
                                bpos += std::snprintf(out_buf + bpos, sizeof(out_buf) - static_cast<size_t>(bpos), "@@EOS %d\n", t);
                                stopped = true;
                                break;
                            }
                            bpos += std::snprintf(out_buf + bpos, sizeof(out_buf) - static_cast<size_t>(bpos), "@@TOK %d\n", t);
                            gen_n++;
                            cur = t;
                            if (gen_n >= max_gen) { stopped = true; break; }
                        }
                        if (bpos > 0) {
                            std::fwrite(out_buf, 1, static_cast<size_t>(bpos), stdout);
                            std::fflush(stdout);
                        }
                        if (stopped) break;
                    } else {
                        cur = eng.decode_step(cur);
                        if (cur < 0) break;
                        if (is_stop(cur)) {
                            std::printf("@@EOS %d\n", cur);
                            std::fflush(stdout);
                            break;
                        }
                        std::printf("@@TOK %d\n", cur);
                        std::fflush(stdout);
                        gen_n++;
                    }
                }
            } catch (const std::exception& e) {
                failed(e);
                continue;
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("@@DONE %d %.2f\n", gen_n, ms);
            std::fflush(stdout);
            if constexpr (requires { eng.finish_request(); }) eng.finish_request();
        } else {
            reply("@@ERR unknown_cmd");
        }
    }
}

template <class Engine>
static int run_wide_bench(
    Engine& eng, int B, const std::vector<int32_t>& user_prompt, int gen_n
) {
    if (!eng.graph || !eng.graph->supports_wide_batch()) {
        std::fprintf(stderr, "[b70_engine] ERROR: architecture '%s' does not support wide-batch mode\n",
                     eng.cfg.arch.c_str());
        return 1;
    }
    if (B <= 0 || B > eng.wide_slots) {
        std::fprintf(stderr, "[b70_engine] ERROR: --wide-bench %d exceeds allocated slots=%d\n", B, eng.wide_slots);
        return 1;
    }

    auto safe_tok = [&](int64_t raw) -> int32_t {
        int64_t v = std::max<int64_t>(1, eng.cfg.vocab_size);
        int32_t t = static_cast<int32_t>(((raw % v) + v) % v);
        while (t == eng.cfg.eos_id || t == eng.cfg.eot_id) {
            t = static_cast<int32_t>((static_cast<int64_t>(t) + 1) % v);
        }
        return t;
    };

    const int32_t bos = (eng.cfg.bos_id >= 0) ? eng.cfg.bos_id : 1;
    std::vector<std::vector<int32_t>> slot_prompts(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        if (!user_prompt.empty()) {
            slot_prompts[static_cast<size_t>(b)] = user_prompt;
            if (b > 0) {
                slot_prompts[static_cast<size_t>(b)].back() =
                    safe_tok(static_cast<int64_t>(user_prompt.back()) + static_cast<int64_t>(b) * 7);
            }
        } else {
            slot_prompts[static_cast<size_t>(b)] = {
                bos,
                safe_tok(static_cast<int64_t>(bos) + 11 + static_cast<int64_t>(b) * 3),
                safe_tok(static_cast<int64_t>(bos) + 37 + static_cast<int64_t>(b) * 5),
                safe_tok(static_cast<int64_t>(bos) + 73 + static_cast<int64_t>(b) * 11),
            };
        }
    }

    const int P = static_cast<int>(slot_prompts[0].size());
    if (P + gen_n > eng.max_ctx) {
        std::fprintf(stderr, "[b70_engine] ERROR: prompt(%d) + gen(%d) exceeds max_ctx(%d)\n",
                     P, gen_n, eng.max_ctx);
        return 1;
    }

    eng.reset();
    std::vector<int32_t> slots(static_cast<size_t>(B));
    std::vector<int32_t> pos_arr(static_cast<size_t>(B));
    std::vector<int32_t> toks(static_cast<size_t>(B));
    std::vector<int32_t> out_next(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) slots[static_cast<size_t>(b)] = b;

    auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < P; ++p) {
        for (int b = 0; b < B; ++b) {
            toks[static_cast<size_t>(b)] = slot_prompts[static_cast<size_t>(b)][static_cast<size_t>(p)];
            pos_arr[static_cast<size_t>(b)] = p;
        }
        eng.decode_wide(toks, slots, pos_arr, out_next);
    }
    auto t1 = std::chrono::steady_clock::now();
    double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<std::vector<int32_t>> wide_gen(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        wide_gen[static_cast<size_t>(b)].reserve(static_cast<size_t>(gen_n + 1));
        wide_gen[static_cast<size_t>(b)].push_back(out_next[static_cast<size_t>(b)]);
    }

    std::vector<int32_t> cur = out_next;
    auto t2 = std::chrono::steady_clock::now();
    for (int step = 0; step < gen_n; ++step) {
        for (int b = 0; b < B; ++b) {
            toks[static_cast<size_t>(b)] = cur[static_cast<size_t>(b)];
            pos_arr[static_cast<size_t>(b)] = P + step;
        }
        eng.decode_wide(toks, slots, pos_arr, out_next);
        for (int b = 0; b < B; ++b) {
            cur[static_cast<size_t>(b)] = out_next[static_cast<size_t>(b)];
            wide_gen[static_cast<size_t>(b)].push_back(cur[static_cast<size_t>(b)]);
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    const int pref_toks = B * P;
    const int dec_toks  = B * gen_n;
    const double pref_agg_tps = pref_toks * 1000.0 / std::max(pref_ms, 1e-3);
    const double dec_agg_tps  = dec_toks  * 1000.0 / std::max(dec_ms,  1e-3);
    const double dec_slot_tps = gen_n     * 1000.0 / std::max(dec_ms,  1e-3);
    const double step_ms      = dec_ms / std::max(gen_n, 1);

    std::printf("WIDE_PREFILL B=%d P=%d (%d tok) in %.2f ms (%.1f agg tok/s)\n",
                B, P, pref_toks, pref_ms, pref_agg_tps);
    std::printf("WIDE_DECODE  B=%d gen=%d (%d tok) in %.2f ms | %.2f agg tok/s | %.2f tok/s/slot | %.2f ms/step [kv=%s, tp=%zu, slots=%d, ctx=%d]\n",
                B, gen_n, dec_toks, dec_ms, dec_agg_tps, dec_slot_tps, step_ms,
                eng.q8_kv ? "q8_0" : "f16", eng.cards.size(), eng.wide_slots, eng.max_ctx);

    // Exact parity check of slots 0..B-1 against single-slot forward_chunk
    const int default_parity = (B * gen_n <= 256) ? gen_n : std::min(gen_n, std::max(8, 10 - P));
    const int req_parity = b70::env_int("B70_WIDE_PARITY_STEPS", default_parity);
    const int parity_steps = (req_parity < 0) ? gen_n : std::min(gen_n, req_parity);
    bool parity_failed = false;
    if (parity_steps > 0) {
        int matched_toks = 0;
        int total_toks = 0;
        int exact_slots = 0;
        int first_bad_slot = -1, first_bad_step = -1;
        int32_t first_bad_wide = -1, first_bad_ref = -1;

        for (int b = 0; b < B; ++b) {
            // The reference prompt goes through prefill(), in steps of the graph's largest prompt step (the native
            // wide graph takes at most 512 positions per forward_chunk).
            eng.reset();
            int32_t ref_tok = eng.prefill(slot_prompts[static_cast<size_t>(b)]);
            bool slot_ok = true;
            ++total_toks;
            if (ref_tok == wide_gen[static_cast<size_t>(b)][0]) {
                ++matched_toks;
            } else {
                slot_ok = false;
                if (first_bad_slot < 0) {
                    first_bad_slot = b; first_bad_step = 0;
                    first_bad_wide = wide_gen[static_cast<size_t>(b)][0];
                    first_bad_ref  = ref_tok;
                }
            }
            for (int step = 0; step < parity_steps; ++step) {
                ref_tok = eng.forward_chunk(&ref_tok, 1, true);
                ++total_toks;
                const int32_t wtok = wide_gen[static_cast<size_t>(b)][static_cast<size_t>(step + 1)];
                if (ref_tok == wtok) {
                    ++matched_toks;
                } else {
                    slot_ok = false;
                    if (first_bad_slot < 0) {
                        first_bad_slot = b; first_bad_step = step + 1;
                        first_bad_wide = wtok;
                        first_bad_ref  = ref_tok;
                    }
                }
            }
            if (slot_ok) ++exact_slots;
        }
        const double match_pct = 100.0 * static_cast<double>(matched_toks) / std::max(total_toks, 1);
        std::printf("WIDE_PARITY  slots=0..%d steps=%d/%d | tokens=%d/%d (%.2f%%) | exact_slots=%d/%d [%s]\n",
                    B - 1, parity_steps, gen_n, matched_toks, total_toks, match_pct,
                    exact_slots, B, (exact_slots == B) ? "EXACT PASS" : "DIFF");
        parity_failed = (first_bad_slot >= 0);
        if (parity_failed) {
            std::printf("WIDE_PARITY_FIRST_DIFF slot=%d step=%d wide=%d ref=%d\n",
                        first_bad_slot, first_bad_step, first_bad_wide, first_bad_ref);
        }
    }

    std::printf("SLOT0_TOKENS ");
    for (size_t i = 0; i < wide_gen[0].size(); ++i) {
        std::printf("%s%d", i ? "," : "", wide_gen[0][i]);
    }
    std::printf("\n");
    return parity_failed ? 1 : 0;
}

static std::string path_basename(const char* p) {
    if (!p) return "";
    std::string_view sv(p);
    auto slash = sv.find_last_of("/\\");
    return std::string(slash == std::string_view::npos ? sv : sv.substr(slash + 1));
}

static bool is_inkling2_arch(std::string_view arch) {
    return arch == "inkling2" || arch == "inkling2_loop";
}

static bool env_wants_inkling2_wide() {
    if (const char* sp = std::getenv("INK_SPLIT_PIPE"); sp && sp[0] != '\0' && std::strcmp(sp, "0") != 0) {
        return true;
    }
    if (const char* sq = std::getenv("INK_SEQS"); sq && sq[0] != '\0') {
        if (std::atoi(sq) > 8) return true;
    }
    return false;
}

// Fast, zero-GPU GGUF header metadata peeker for `general.architecture`.
// Only reads the leading KV table (never maps tensors or touches any GPU).
static std::string peek_gguf_architecture(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    auto rd_u32 = [&](uint32_t& v) -> bool {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), 4));
    };
    auto rd_u64 = [&](uint64_t& v) -> bool {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), 8));
    };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd_u64(n) || n > (1ull << 24)) return false;
        s.resize(static_cast<size_t>(n));
        if (n == 0) return true;
        return static_cast<bool>(f.read(s.data(), static_cast<std::streamsize>(n)));
    };
    auto skip_bytes = [&](uint64_t n) -> bool {
        f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return static_cast<bool>(f);
    };
    auto scalar_size = [](uint32_t t) -> uint64_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    auto skip_val = [&](uint32_t t) -> bool {
        if (t == 8) {
            uint64_t n = 0;
            return rd_u64(n) && skip_bytes(n);
        }
        if (t == 9) {
            uint32_t at = 0;
            uint64_t cnt = 0;
            if (!rd_u32(at) || !rd_u64(cnt)) return false;
            if (at == 8) {
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t n = 0;
                    if (!rd_u64(n) || !skip_bytes(n)) return false;
                }
                return true;
            }
            const uint64_t sz = scalar_size(at);
            return sz > 0 && skip_bytes(sz * cnt);
        }
        const uint64_t sz = scalar_size(t);
        return sz > 0 && skip_bytes(sz);
    };

    char magic[4] = {};
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return "";
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(ver) || (ver != 2 && ver != 3) || !rd_u64(n_tensors) || !rd_u64(n_kv)) return "";
    (void)n_tensors;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!rd_str(key) || !rd_u32(vtype)) return "";
        if (key == "general.architecture" && vtype == 8) {
            std::string arch;
            return rd_str(arch) ? arch : "";
        }
        if (!skip_val(vtype)) return "";
    }
    return "";
}

// ---- Native Inkling-2-Mini (Wave-8V) -----------------------------------------------------------------------------
// Directory of this executable ("" if unknown).
static std::string self_exe_dir() {
#if defined(__linux__)
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::string p(buf);
        const auto slash = p.find_last_of('/');
        if (slash != std::string::npos) return p.substr(0, slash);
    }
#endif
    return "";
}

static bool readable_file(const std::string& p) {
    std::ifstream f(p);
    return static_cast<bool>(f);
}

// The DFlash-2 draft head's token list (Win #62's 47,912-token dsp-vocab-freq.txt). INK_DF2_VOCAB (or the legacy
// INK_DSP_VOCAB=<file>) wins; INK_DSP_VOCAB=0 asks for the whole vocabulary; otherwise the first dsp-vocab-freq.txt
// beside the drafter GGUF, beside this binary, or in this source tree's inkling2/data. "" = the whole vocabulary.
// The list only steers which tokens get drafted; the target model checks every draft, so the output is the same.
static std::string find_inkling_draft_vocab(const std::string& draft_path, std::string& origin) {
    if (const char* v = std::getenv("INK_DF2_VOCAB"); v && *v) { origin = "INK_DF2_VOCAB"; return v; }
    if (const char* v = std::getenv("INK_DSP_VOCAB"); v && *v) {
        if (std::strcmp(v, "0") == 0) { origin = "INK_DSP_VOCAB=0"; return ""; }
        if (std::strcmp(v, "1") != 0) { origin = "INK_DSP_VOCAB"; return v; }
    }
    std::vector<std::string> dirs;
    const auto slash = draft_path.find_last_of('/');
    dirs.push_back(slash == std::string::npos ? std::string(".") : draft_path.substr(0, slash));
    if (const std::string exe = self_exe_dir(); !exe.empty()) {
        dirs.push_back(exe);
        dirs.push_back(exe + "/../share");
    }
    {
        const std::string src(__FILE__);   // .../b70-engine/tools/b70_engine.cpp
        const auto at = src.rfind("/b70-engine/tools/");
        if (at != std::string::npos) dirs.push_back(src.substr(0, at) + "/inkling2/data");
    }
    for (const auto& d : dirs) {
        const std::string p = d + "/dsp-vocab-freq.txt";
        if (readable_file(p)) { origin = "found"; return p; }
    }
    origin = "dsp-vocab-freq.txt not found";
    return "";
}

// The clean-room Inkling graphs behind the part of b70::UniversalEngine's interface the CLI paths use, so --serve,
// --prompt / --chat / --tokens and --wide-bench run the same code for every model:
//   - b70::Inkling2Graph: one sequence on 1 card or tensor-parallel over 2 / 4 cards, optional DFlash-2 drafter;
//   - b70::Inkling2WideGraph: 1..32 sequences on one card (--slots > 1, --wide, --wide-bench).
// Lossless by default: FP16 KV and the unchanged model's greedy output (DFlash-2 commits only the target's own
// choices; expert-sharded TP adds in the one-card order). The one lossy lever, partial TP sums (INK_TP_EXACT=0), runs
// only under an explicit non-lossless --mode and is then reported as that mode plus tp_sums=partial on the load
// banner, @@READY, the generation report and `O mode`.
class NativeInklingEngine {
public:
    b70::ModelConfig cfg;
    std::vector<int> cards;
    int max_ctx = 8192;
    int wide_slots = 1;
    bool q8_kv = false;
    int cur_pos = 0;
    b70::QualityMode mode = b70::QualityMode::Lossless;   // effective mode (lossless unless partial sums run)
    bool partial_sums = false;
    std::unique_ptr<b70::ModelGraph> graph;

    // spec_k: the DFlash-2 draft ceiling (1..7) when draft_path is set. requested: --mode; a non-lossless mode is
    // used only to admit partial TP sums (and then reported), otherwise the engine runs and reports lossless.
    // vision_path: the image encoder (mmproj GGUF) on the first card. cache_load / cache_save: a prefix state file read
    // before the first prompt (served: held as the snapshot) / written after it. serve_mode: snapshots (INK_SNAP).
    NativeInklingEngine(const std::string& path, const std::vector<int>& card_list, int ctx_limit, int slots,
                        bool wide, const std::string& draft_path, int spec_k, b70::QualityMode requested,
                        const std::string& vision_path = {}, const std::string& cache_load = {},
                        const std::string& cache_save = {}, bool serve_mode = false)
        : cards(card_list) {
        const auto t0 = std::chrono::steady_clock::now();
        {
            b70::GGUFFile gguf(path);   // metadata; the graph maps the file itself
            cfg = gguf.cfg;
            // Rows past the unpadded vocabulary are head padding, never tokens.
            if (auto it = gguf.meta_i.find("inkling2.vocab_size_unpadded"); it != gguf.meta_i.end())
                cfg.vocab_size = static_cast<int>(it->second);
            // Both architecture names keep their keys under "inkling2." (the graphs read inkling2.context_length);
            // the generic reader looks under the architecture's own prefix, which the inkling2_loop alias lacks.
            if (auto it = gguf.meta_i.find("inkling2.context_length"); it != gguf.meta_i.end() && it->second > 0)
                cfg.max_ctx_train = static_cast<int>(std::min<int64_t>(it->second, std::numeric_limits<int>::max()));
        }
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        const auto gpus = b70::enumerate_intel_gpus();
        std::vector<sycl::device> devices;
        for (int c : cards) {
            if (c < 0 || c >= static_cast<int>(gpus.size()))
                throw std::runtime_error("card " + std::to_string(c) + " is not one of the " +
                                         std::to_string(gpus.size()) + " visible Intel GPUs");
            devices.push_back(gpus[static_cast<size_t>(c)]);
        }
        std::string extra;
        if (wide && (!vision_path.empty() || !cache_load.empty() || !cache_save.empty()))
            throw std::runtime_error("native Inkling-2 wide decoding has no image encoder or prefix cache; use --slots 1");
        if (wide) {
            if (devices.size() != 1)
                throw std::runtime_error("native Inkling-2 wide decoding runs on one card (got " +
                                         std::to_string(devices.size()) + "); --inkling2-legacy has 2-card Split+Pipe");
            if (!draft_path.empty())
                throw std::runtime_error("native Inkling-2 wide decoding has no DFlash-2 drafter; drop --draft or use --slots 1");
            graph = std::make_unique<b70::Inkling2WideGraph>(path, devices[0], max_ctx, slots);
            wide_slots = graph->max_wide_slots();
            extra = " wide";
        } else {
            auto g = std::make_unique<b70::Inkling2Graph>(path, devices, max_ctx);
            partial_sums = g->experts_sharded() && !g->sums_exact();
            if (partial_sums) {
                if (const std::string err = b70::ink_p2p::sum_mode_error(true, requested == b70::QualityMode::Lossless);
                    !err.empty())
                    throw std::invalid_argument(err);
                mode = requested;
            }
            if (g->tp_world() > 1)
                extra = std::string(" experts=") + (g->experts_sharded() ? "sharded" : "replicated") +
                        (g->experts_sharded() ? (g->sums_exact() ? " sums=exact" : " sums=partial") : "") +
                        " exchange=" + g->exchange_mode();
            if (!draft_path.empty()) {
                std::string origin;
                const std::string vocab = find_inkling_draft_vocab(draft_path, origin);
                g->attach_dflash2(draft_path, vocab, spec_k);
                std::fprintf(stderr, "[b70_engine] Inkling-2 DFlash-2 drafter %s, up to %d drafts, draft vocabulary %s (%s)\n",
                             draft_path.c_str(), g->mtp_draft_count(), vocab.empty() ? "whole" : vocab.c_str(),
                             origin.c_str());
            }
            if (!vision_path.empty()) {
                g->attach_vision(vision_path);
                std::fprintf(stderr, "[b70_engine] Inkling-2 image encoder %s on card %d (%.0f MiB, up to %d rows per picture)\n",
                             vision_path.c_str(), cards[0], double(g->vision_vram_bytes()) / double(1u << 20),
                             g->max_picture_rows());
            }
            cache_save_path = cache_save;
            snapshots = serve_mode && snap.on;
            // A saved or snapshotted state carries the drafter's context (its taps), kept from position 0. (A restore
            // injects a file's taps whether or not this ring is kept.)
            if (g->supports_mtp() && (snapshots || !cache_save.empty())) g->keep_draft_context();
            if (!cache_load.empty()) {
                if (serve_mode) {   // held apart from the snapshots (INK_SNAP=0 too): a request that starts with it continues from it
                    const auto t = std::chrono::steady_clock::now();
                    held = b70::ink_state::load_file(cache_load, g->state_geometry(), uint64_t(max_ctx));
                    // An explicit file is retained independently of automatic snapshot admission.
                    const size_t held_bytes = held.bytes();
                    const size_t auto_cap = size_t(std::max(1, b70::env_int("INK_SNAP_MAX_MB", 1024))) << 20;
                    const size_t auto_remaining = snapshots && held_bytes < auto_cap ? auto_cap - held_bytes : 0;
                    std::fprintf(stderr, "[b70_engine] cache: %zu positions held from %s (%.1f MiB; %.3f s)"
                                 " held_bytes=%zu auto_enabled=%d auto_limit_bytes=%zu auto_remaining_bytes=%zu\n",
                                 held.tokens.size(), cache_load.c_str(), double(held_bytes) / double(1u << 20),
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(),
                                 held_bytes, int(snapshots), auto_cap, auto_remaining);
                } else {
                    cache_load_path = cache_load;
                }
            }
            graph = std::move(g);
        }
        if (graph->slot_ctx_limit() > 0) max_ctx = graph->slot_ctx_limit();
        std::string card_s, per_card;
        for (size_t i = 0; i < cards.size(); ++i) {
            if (i) card_s += ",";
            card_s += std::to_string(cards[i]);
        }
        if (auto* g = dynamic_cast<b70::Inkling2Graph*>(graph.get()); g && g->tp_world() > 1) {
            char b[64];
            for (int r = 0; r < g->tp_world(); ++r) {
                std::snprintf(b, sizeof(b), "%s%.2f", r ? "/" : " per card ", double(g->rank_vram_bytes(r)) / double(1u << 30));
                per_card += b;
            }
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "[b70_engine] Loaded %s (arch=%s, native Inkling2%sGraph%s) on card(s) %s (TP=%zu) | ctx=%d slots=%d "
                     "kv=f16 %s spec=%s | VRAM=%.2f GiB%s | %.2fs\n",
                     cfg.name.c_str(), cfg.arch.c_str(), wide ? "Wide" : "", extra.c_str(), card_s.c_str(), cards.size(),
                     max_ctx, wide_slots, quality_desc(" ").c_str(), graph->spec_kind(),
                     double(graph->total_vram_bytes()) / double(1u << 30), per_card.c_str(), load_s);
    }

    std::string cache_load_path, cache_save_path;
    b70::ink_state::State held;   // serving: the --cache-load file, consulted for every fresh prompt
    b70::ink_state::Snapshot<b70::Inkling2Graph> snap;
    bool snapshots = false;   // serving: keep the state after each prompt (INK_SNAP=0: off)
    // The last prefill(): positions restored from a cache file or snapshot (restore_ms: that restore), positions the
    // model evaluated, and keep_ms: saving a cache file or keeping a snapshot. PREFILL / @@FED report them apart so a
    // restored prefix never counts as evaluated throughput.
    struct PrefillStats {
        size_t restored = 0, evaluated = 0;
        double restore_ms = 0.0, keep_ms = 0.0;
    };
    PrefillStats last_prefill;

    const char* kv_name() const { return "f16"; }
    int mtp_draft_count() const { return graph->mtp_draft_count(); }
    bool mtp_is_adaptive() const { return graph->mtp_is_adaptive(); }
    const char* spec_kind() const { return graph->spec_kind(); }
    void set_spec_stats(bool on) { graph->set_spec_stats(on); }
    // The serve loop's end of a G request: the request's DFlash-2 summary (set_spec_stats) while its counters remain.
    void finish_request() {
        if (auto* g = dynamic_cast<b70::Inkling2Graph*>(graph.get())) g->finish_request_stats(stderr);
    }
    // No other quality levers: `O mode <m>` is accepted only for the mode this engine runs (lossless, or the mode that
    // admitted partial TP sums) on an empty sequence; every other mode is refused.
    bool set_runtime_option(const std::string& key, int val) {
        if (key == "mode") return val == static_cast<int>(mode) && graph->current_pos() == 0 && cur_pos == 0;
        return graph->set_runtime_option(key, val);
    }
    std::string quality_desc(const char* sep) const {
        std::string d = std::string("mode=") + b70::quality_mode_name(mode);
        if (partial_sums) d += std::string(sep) + "tp_sums=partial";
        return d;
    }
    std::string wire_desc(const char* sep) const {
        return cards.size() > 1 ? std::string(sep) + "wire=f32" : std::string();   // FP32 partial sums
    }

    void reset() {
        graph->reset();
        cur_pos = 0;
    }
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) {
        const int32_t tok = graph->forward_chunk(tokens, M, compute_logits);
        cur_pos = graph->current_pos();
        return tok;
    }
    // ---- Pictures and prefix state (one-sequence Inkling2Graph) ----
    b70::Inkling2Graph* ink() const { return dynamic_cast<b70::Inkling2Graph*>(graph.get()); }
    bool is_picture(int32_t id) const {
        const auto* g = ink();
        return g && g->is_picture(id);
    }
    // Encode an 8-bit RGB picture file (w x h, rows top first) and register its rows (serve: I). Geometry, key range
    // and the file (regular, exactly w x h x 3 bytes, opened without blocking) are checked before anything is read or
    // encoded; std::invalid_argument for a bad request.
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) {
        auto* g = ink();
        if (!g || !g->has_vision()) throw std::invalid_argument("no image encoder (start with --vision <mmproj.gguf>)");
        const auto geo = b70::ink_vision::check_image_geometry(w, h, g->max_picture_rows());
        if (key < 0 || !b70::Inkling2Graph::picture_key_fits(uint64_t(key), geo.rows))
            throw std::invalid_argument("key " + std::to_string(key) + " with " + std::to_string(geo.rows) +
                                        " rows: keys are 0.." + std::to_string(b70::Inkling2Graph::picture_span - 1) +
                                        " with key + rows <= " + std::to_string(b70::Inkling2Graph::picture_span));
        const auto rgb = b70::ink_vision::read_rgb_file(path, geo.rgb_bytes);
        bool cached = false;
        const int rows = g->add_picture(uint32_t(key), rgb.data(), rgb.size(), w, h, &cached);
        char b[160];
        std::snprintf(b, sizeof(b), "@@IMG %d %d %d %.3f%s", key, rows, b70::Inkling2Graph::picture_id(uint32_t(key), 0),
                      cached ? 0.0 : g->last_picture_seconds(), cached ? " cached" : "");
        reply = b;
    }
    // INK_IMAGE_TEST=<rgb file>:<width>:<height>:<out file>: encode one picture, save its rows (F32), stop.
    int image_test(const std::string& spec) {
        auto* g = ink();
        if (!g || !g->has_vision()) throw std::invalid_argument("INK_IMAGE_TEST needs --vision <mmproj.gguf>");
        const size_t c1 = spec.find(':');
        const size_t c2 = c1 == std::string::npos ? std::string::npos : spec.find(':', c1 + 1);
        const size_t c3 = c2 == std::string::npos ? std::string::npos : spec.find(':', c2 + 1);
        int w = 0, h = 0;
        if (c3 == std::string::npos || c1 == 0 || c3 + 1 >= spec.size() ||
            !b70::cli::parse_int(spec.substr(c1 + 1, c2 - c1 - 1), w) ||
            !b70::cli::parse_int(spec.substr(c2 + 1, c3 - c2 - 1), h))
            throw std::invalid_argument("INK_IMAGE_TEST=<rgb file>:<width>:<height>:<out file>");
        const auto geo = b70::ink_vision::check_image_geometry(w, h, g->max_picture_rows());
        const auto rgb = b70::ink_vision::read_rgb_file(spec.substr(0, c1), geo.rgb_bytes);
        b70::PageAlignedBuffer<float> rows;
        const int count = g->encode_picture(rgb.data(), rgb.size(), w, h, rows);
        std::ofstream o(spec.substr(c3 + 1), std::ios::binary);
        o.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.count * sizeof(float)));
        if (!o) throw std::runtime_error("INK_IMAGE_TEST: cannot write " + spec.substr(c3 + 1));
        std::fprintf(stderr, "[b70_engine] vision: %d x %d -> %d rows in %.3f s\n", w, h, count, g->last_picture_seconds());
        return 0;
    }

    int32_t prefill(const std::vector<int32_t>& toks) {
        last_prefill = {};
        if (toks.empty()) return -1;
        auto* g = ink();
        const bool fresh = g && g->current_pos() == 0;
        using clock = std::chrono::steady_clock;
        const auto ms_since = [](clock::time_point t) {
            return std::chrono::duration<double, std::milli>(clock::now() - t).count();
        };
        size_t done = 0;
        int32_t next_tok = -1;
        if (fresh) {
            // The whole prompt (restored prefix and evaluated suffix) must fit the context.
            if (toks.size() > static_cast<size_t>(max_ctx))
                throw std::invalid_argument("prompt of " + std::to_string(toks.size()) + " tokens does not fit the context (" +
                                            std::to_string(max_ctx) + ")");
            if (!cache_load_path.empty()) {   // one-shot runs: the first prompt starts from the file
                const std::string path = std::exchange(cache_load_path, std::string());
                const auto t = clock::now();
                const auto st = b70::ink_state::load_file_checked_prefix(
                    path, g->state_geometry(), uint64_t(max_ctx), [&](const b70::ink_state::State& prefix) {
                        if (!g->state_matches(prefix, toks))
                            throw std::invalid_argument("cache file " + path + ": the prompt does not start with its " +
                                                        std::to_string(prefix.tokens.size()) + " tokens (or their picture rows differ)");
                    });
                next_tok = g->restore_state(st);
                done = st.tokens.size();
                last_prefill.restore_ms = ms_since(t);
                std::fprintf(stderr, "[b70_engine] cache: %zu of %zu prompt positions loaded from %s in %.3f s\n", done,
                             toks.size(), path.c_str(), last_prefill.restore_ms / 1e3);
            } else {
                // Serving: the longer of the held cache file and the snapshot that this prompt continues.
                const b70::ink_state::State* from = nullptr;
                if (held.held() && g->state_matches(held, toks)) from = &held;
                if (snapshots && snap.fits(*g, toks) && (!from || snap.st.tokens.size() > from->tokens.size())) from = &snap.st;
                if (from) {
                    const auto t = clock::now();
                    next_tok = g->restore_state(*from);
                    done = from->tokens.size();
                    last_prefill.restore_ms = ms_since(t);
                    std::fprintf(stderr, "[b70_engine] %s: %zu of %zu prompt positions restored in %.3f s\n",
                                 from == &held ? "cache" : "snapshot", done, toks.size(), last_prefill.restore_ms / 1e3);
                }
            }
        }
        last_prefill.restored = done;
        last_prefill.evaluated = toks.size() - done;
        if (done < toks.size()) next_tok = feed(toks, done);
        cur_pos = graph->current_pos();
        std::optional<b70::ink_state::State> saved;
        if (fresh && !cache_save_path.empty()) {
            const auto t = clock::now();
            saved.emplace(g->capture_state(toks));
            const size_t bytes = b70::ink_state::save_file(*saved, cache_save_path);
            const double save_ms = ms_since(t);
            last_prefill.keep_ms += save_ms;
            std::fprintf(stderr, "[b70_engine] cache: %zu positions saved to %s (%.1f MiB, %.3f s)\n", toks.size(),
                         cache_save_path.c_str(), double(bytes) / double(1u << 20), save_ms / 1e3);
            cache_save_path.clear();   // after the first prompt only
        }
        // Serving: the state after a prompt read from position 0, for a later request that starts with it. Prompts of
        // at least INK_SNAP_MIN (16) tokens whose retained copy (exact state bytes), with the held cache file, stays
        // within INK_SNAP_MAX_MB (1024) of host memory.
        if (fresh && snapshots && done < toks.size() && toks.size() >= size_t(std::max(1, b70::env_int("INK_SNAP_MIN", 16)))) {
            const size_t want = g->capture_bytes(), kept = held.held() ? held.bytes() : 0;
            const size_t cap = size_t(std::max(1, b70::env_int("INK_SNAP_MAX_MB", 1024))) << 20;
            if (want <= cap && kept <= cap - want) {
                const auto t = clock::now();
                // The file save above captured the exact same committed prompt state.
                if (saved) snap.st = std::move(*saved);
                else snap.take(*g, toks);
                const double take_ms = ms_since(t);
                last_prefill.keep_ms += take_ms;
                std::fprintf(stderr, "[b70_engine] snapshot: %zu positions kept (%.1f MiB, %.3f s)\n", toks.size(),
                             double(snap.st.bytes()) / double(1u << 20), take_ms / 1e3);
            } else {
                std::fprintf(stderr, "[b70_engine] snapshot: %zu positions not kept (%.1f MiB%s exceeds INK_SNAP_MAX_MB)\n",
                             toks.size(), double(want) / double(1u << 20), kept ? " with the held cache file" : "");
            }
        }
        return next_tok;
    }
    int32_t feed(const std::vector<int32_t>& toks, size_t from) {
        const int g_max = graph->max_prefill_chunk();
        const int max_chunk = std::max(1, std::min(g_max, b70::env_int("B70_PREFILL_CHUNK", g_max)));
        struct FutureGuard {
            b70::ModelGraph* g;
            ~FutureGuard() { g->set_prefill_future_tokens(0); }
        } guard{graph.get()};
        int32_t next_tok = -1;
        for (size_t off = from; off < toks.size();) {
            const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_chunk), toks.size() - off));
            const size_t rem = toks.size() - off - static_cast<size_t>(chunk);
            graph->set_prefill_future_tokens(static_cast<int>(std::min<size_t>(rem, std::numeric_limits<int>::max())));
            next_tok = forward_chunk(toks.data() + off, chunk, off + static_cast<size_t>(chunk) == toks.size());
            off += static_cast<size_t>(chunk);
        }
        return next_tok;
    }
    int32_t decode_step(int32_t tok) { return forward_chunk(&tok, 1, true); }
    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted = nullptr, int* out_accepted = nullptr,
                         const std::vector<int32_t>* stop_ids = nullptr) {
        graph->decode_step_mtp(cur_tok, max_new, out_tokens, out_drafted, out_accepted, stop_ids);
        cur_pos = graph->current_pos();
    }
    // "" or why a wide step cannot run, checked before anything changes: sizes, slots in range and distinct, tokens in
    // the vocabulary, and (native wide graph) each position either the slot's next one or 0. Position 0 on a slot that
    // holds a sequence starts a new one there: universal_server's scheduler hands a finished request's slot to the
    // next request at position 0.
    std::string wide_request_error(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                                   const std::vector<int32_t>& pos_arr) const {
        if (slots.size() != tokens.size() || pos_arr.size() != tokens.size() || tokens.empty() ||
            tokens.size() > static_cast<size_t>(std::max(1, wide_slots)))
            return "batch size must be 1.." + std::to_string(std::max(1, wide_slots));
        auto* w = dynamic_cast<b70::Inkling2WideGraph*>(graph.get());
        if (!w) return "this engine runs one sequence (no wide graph)";
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int s = slots[i];
            if (s < 0 || s >= w->num_slots()) return "slot " + std::to_string(s) + " is out of range";
            for (size_t j = 0; j < i; ++j)
                if (slots[j] == s) return "slot " + std::to_string(s) + " is listed twice";
            if (tokens[i] < 0 || tokens[i] >= cfg.vocab_size)
                return "token " + std::to_string(tokens[i]) + " is outside the vocabulary";
            if (pos_arr[i] != 0 && pos_arr[i] != w->seq_pos(s))
                return "slot " + std::to_string(s) + " is at position " + std::to_string(w->seq_pos(s)) + ", not " +
                       std::to_string(pos_arr[i]);
            if (pos_arr[i] >= max_ctx) return "position " + std::to_string(pos_arr[i]) + " is outside the context";
        }
        return {};
    }
    void decode_wide(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                     const std::vector<int32_t>& pos_arr, std::vector<int32_t>& out_next) {
        if (const std::string err = wide_request_error(tokens, slots, pos_arr); !err.empty())
            throw std::invalid_argument("decode_wide: " + err);
        auto* w = dynamic_cast<b70::Inkling2WideGraph*>(graph.get());
        for (size_t i = 0; i < tokens.size(); ++i)
            if (pos_arr[i] == 0 && w->seq_pos(slots[i]) != 0) w->reset_seq(slots[i]);
        out_next.resize(tokens.size());
        graph->forward_wide_batch(tokens.data(), slots.data(), pos_arr.data(), static_cast<int>(tokens.size()),
                                  out_next.data());
    }
};

struct ScopedTempFile {
    std::string path;
    ~ScopedTempFile() {
        if (!path.empty()) std::remove(path.c_str());
    }
};

static int dispatch_shifted_inkling2(int argc, char** argv, bool wide) {
    std::vector<char*> sub_argv;
    sub_argv.reserve(static_cast<size_t>(argc));
    sub_argv.push_back(argv[0]);
    for (int i = 2; i < argc; ++i) sub_argv.push_back(argv[i]);
    const int sub_argc = static_cast<int>(sub_argv.size());
    return wide ? b70::inkling2_wide_main(sub_argc, sub_argv.data())
                : b70::inkling2_single_main(sub_argc, sub_argv.data());
}

int main(int argc, char** argv) {
    // 1) Drop-in compatibility dispatch when invoked via ink_run / ink_run_multi symlink
    const std::string prog_name = path_basename(argc > 0 ? argv[0] : nullptr);
    if (prog_name == "ink_run") {
        return b70::inkling2_single_main(argc, argv);
    }
    if (prog_name == "ink_run_multi") {
        return b70::inkling2_wide_main(argc, argv);
    }

    // 2) Explicit embedded Inkling-2-Mini submodes & native positional invocation
    if (argc > 1) {
        std::string_view a1(argv[1]);
        if (a1 == "--inkling2-single") {
            return dispatch_shifted_inkling2(argc, argv, false);
        }
        if (a1 == "--inkling2-wide") {
            return dispatch_shifted_inkling2(argc, argv, true);
        }
        if (a1 == "-multi-bench") {
            return b70::inkling2_wide_main(argc, argv);
        }
        if (argc >= 4 && !a1.empty() && a1[0] != '-') {
            const std::string pos_arch = peek_gguf_architecture(std::string(a1));
            if (is_inkling2_arch(pos_arch)) {
                return env_wants_inkling2_wide()
                    ? b70::inkling2_wide_main(argc, argv)
                    : b70::inkling2_single_main(argc, argv);
            }
        }
    }

    std::string model_path;
    std::string ple_path;
    std::string ple_vram_mode;   // R3: --ple-vram[=full|partial] -> B70_PLE_VRAM (default off)
    std::string draft_path;
    std::string vision_path;
    std::string cache_load, cache_save;   // M7: Inkling-2 prefix state files (--cache-load / --cache-save)
    std::string dflash_dir;   // Wave-8B: native Qwen4 DFlash-2 drafter (safetensors dir); --spec = max drafts
    int spec_k = -1;
    bool force_wide = false;
    bool print_dispatch = false;
    bool inkling2_legacy = false;   // Wave-8V: --model Inkling runs on the native graphs unless this is set
    int card = b70::env_int("B70_CARD", b70::env_int("INK_CARD", 0));
    bool cards_given = false;
    std::string cards_csv;
    int max_ctx = 8192;
    int slots = 1;
    int mtp_draft = -1;
    b70::AdaptiveMtpConfig mtp_adaptive{};
    mtp_adaptive.enabled = b70::env_flag("B70_MTP_ADAPTIVE", false);
    bool mtp_tau_explicit = false;
    bool mtp_tau_cum_explicit = false;
    bool mtp_decay_explicit = false;
    bool mtp_drop_tail_explicit = false;
    int mtp_min_nd_cli = -1;
    if (const char* s = std::getenv("B70_MTP_TAU"))         { mtp_adaptive.tau_step    = std::strtof(s, nullptr); mtp_tau_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_TAU_CUM"))     { mtp_adaptive.tau_cum     = std::strtof(s, nullptr); mtp_tau_cum_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_TAU_SKIP"))    mtp_adaptive.tau_skip    = std::strtof(s, nullptr);
    if (const char* s = std::getenv("B70_MTP_DEPTH_DECAY")) { mtp_adaptive.depth_decay = std::strtof(s, nullptr); mtp_decay_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_DROP_TAIL"); s && s[0] != '\0') {
        mtp_adaptive.drop_tail = b70::env_flag("B70_MTP_DROP_TAIL", mtp_adaptive.drop_tail);
        mtp_drop_tail_explicit = true;
    }
    int wide_bench = 0;
    bool q8_kv = false;
    bool kv_explicit = false;
    // Wave-8E quality/speed mode: --mode/--quality (default lossless, or B70_MODE), --speed-topk, --speed-delta.
    b70::QualityMode quality = b70::QualityMode::Lossless;
    bool mode_explicit = false;
    if (const char* s = std::getenv("B70_MODE"); s && s[0] != '\0') {
        if (!b70::parse_quality_mode(s, quality)) {
            std::fprintf(stderr, "ERROR: B70_MODE=%s: expected lossless, balanced or speed\n", s);
            return 2;
        }
        mode_explicit = true;
    }
    // Wave-8G TP decode wire: --decode-wire auto|f32|bf16 (or B70_TP_DECODE_WIRE), default auto.
    b70::DecodeWire decode_wire = b70::DecodeWire::Auto;
    if (const char* s = std::getenv("B70_TP_DECODE_WIRE"); s && s[0] != '\0') {
        if (!b70::parse_decode_wire(s, decode_wire)) {
            std::fprintf(stderr, "ERROR: B70_TP_DECODE_WIRE=%s: expected auto, f32 or bf16\n", s);
            return 2;
        }
    }
    int speed_topk_cli = -1;       // -1 = unset (speed default 6), 0 = every expert
    bool speed_delta_set = false;
    float speed_delta_cli = 0.0f;
    bool serve = false;
    bool tokenize_only = false;
    std::string chat_effort = "off";  // Wave-8G: qwen4exp official effort off|low|high|xhigh (--think = high)
    // Inkling-2: the template's own effort names (none, minimal, low, medium, high, xhigh, max); "" = its default 0.9.
    std::string inkling_effort;
    bool has_prompt = false;
    bool has_chat = false;
    std::string prompt_text;
    std::string chat_text;
    std::string system_text;
    std::string tokens_csv;
    std::string decode_csv;
    int gen_n = 32;

    // Integer options: decimal digits only (exit 2 otherwise), parsed after the loop.
    std::string bad_number;
    auto int_arg = [&](const std::string& name, const char* v, int& out) {
        if (!b70::cli::parse_int(v, out) && bad_number.empty()) bad_number = name + " " + v;
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--ple-vram" || a == "--ple-vram=full" || a == "--ple-vram=1") ple_vram_mode = "1";
        else if (a == "--ple-vram=partial") ple_vram_mode = "partial";
        else if (a == "--no-ple-vram" || a == "--ple-vram=off" || a == "--ple-vram=0") ple_vram_mode = "0";
        else if (a.rfind("--ple-vram=", 0) == 0) {
            std::fprintf(stderr, "ERROR: invalid %s (use --ple-vram[=full|partial|off] or --no-ple-vram)\n", a.c_str());
            return 2;
        }
        else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
        else if (a == "--vision" || a == "--cache-load" || a == "--cache-save") {
            // A file path must follow (not missing, empty, or another option): exit 2 before anything else.
            std::string& out = a == "--vision" ? vision_path : a == "--cache-load" ? cache_load : cache_save;
            if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "ERROR: %s needs a file path\n", a.c_str());
                return 2;
            }
            out = argv[++i];
        }
        else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
        else if (a == "--spec" && i + 1 < argc) int_arg(a, argv[++i], spec_k);
        else if (a == "--wide") force_wide = true;
        else if (a == "--print-dispatch") print_dispatch = true;
        else if (a == "--inkling2-legacy") inkling2_legacy = true;
        else if (a == "--mtp" && i + 1 < argc) int_arg(a, argv[++i], mtp_draft);
        else if (a == "--mtp-adaptive") mtp_adaptive.enabled = true;
        else if (a == "--no-mtp-adaptive") mtp_adaptive.enabled = false;
        else if (a == "--mtp-tau" && i + 1 < argc) { mtp_adaptive.tau_step = std::strtof(argv[++i], nullptr); mtp_tau_explicit = true; }
        else if (a == "--mtp-tau-cum" && i + 1 < argc) { mtp_adaptive.tau_cum = std::strtof(argv[++i], nullptr); mtp_tau_cum_explicit = true; }
        else if (a == "--mtp-tau-skip" && i + 1 < argc) mtp_adaptive.tau_skip = std::strtof(argv[++i], nullptr);
        else if (a == "--mtp-depth-decay" && i + 1 < argc) { mtp_adaptive.depth_decay = std::strtof(argv[++i], nullptr); mtp_decay_explicit = true; }
        else if (a == "--mtp-drop-tail") { mtp_adaptive.drop_tail = true; mtp_drop_tail_explicit = true; }
        else if (a == "--no-mtp-drop-tail") { mtp_adaptive.drop_tail = false; mtp_drop_tail_explicit = true; }
        else if (a == "--mtp-min-nd" && i + 1 < argc) int_arg(a, argv[++i], mtp_min_nd_cli);
        else if (a == "--card" && i + 1 < argc) int_arg(a, argv[++i], card);
        else if (a == "--cards" && i + 1 < argc) { cards_csv = argv[++i]; cards_given = true; }
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) int_arg(a, argv[++i], max_ctx);
        else if (a == "--slots" && i + 1 < argc) int_arg(a, argv[++i], slots);
        else if (a == "--wide-bench" && i + 1 < argc) int_arg(a, argv[++i], wide_bench);
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            q8_kv = (kv == "q8" || kv == "q8_0" || kv == "balanced");
            kv_explicit = true;
        }
        else if ((a == "--mode" || a == "--quality") && i + 1 < argc) {
            const char* mv = argv[++i];
            if (!b70::parse_quality_mode(mv, quality)) {
                std::fprintf(stderr, "ERROR: %s %s: expected lossless, balanced or speed\n", a.c_str(), mv);
                return 2;
            }
            mode_explicit = true;
        }
        else if (a == "--decode-wire" && i + 1 < argc) {
            const char* wv = argv[++i];
            if (!b70::parse_decode_wire(wv, decode_wire)) {
                std::fprintf(stderr, "ERROR: --decode-wire %s: expected auto, f32 or bf16\n", wv);
                return 2;
            }
        }
        else if (a == "--speed-topk" && i + 1 < argc) {
            int_arg(a, argv[++i], speed_topk_cli);  // clamped to [1, expert_used_count] by the graph; 0 = every expert
            if (speed_topk_cli < 0) {
                std::fprintf(stderr, "ERROR: --speed-topk must be >= 0 (got %d)\n", speed_topk_cli);
                return 2;
            }
        }
        else if (a == "--speed-delta" && i + 1 < argc) {
            speed_delta_cli = std::strtof(argv[++i], nullptr);
            if (!(speed_delta_cli >= 0.0f)) speed_delta_cli = 0.0f;  // clamp >= 0 (NaN -> 0)
            speed_delta_set = true;
        }
        else if (a == "--serve") serve = true;
        else if (a == "--tokenize-only") tokenize_only = true;
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) { prompt_text = argv[++i]; has_prompt = true; }
        else if (a == "--chat" && i + 1 < argc) { chat_text = argv[++i]; has_chat = true; }
        else if (a == "--system" && i + 1 < argc) system_text = argv[++i];
        else if (a == "--think") { chat_effort = "high"; inkling_effort = "high"; }
        else if (a == "--no-think") { chat_effort = "off"; inkling_effort = "none"; }
        else if ((a == "--reasoning-effort" || a == "--effort") && i + 1 < argc) {
            const char* ev = argv[++i];
            const char* eff = b70::normalize_reasoning_effort(ev);
            if (!eff) {
                std::fprintf(stderr, "ERROR: %s %s: expected off, low, high or xhigh "
                                     "(aliases none/disabled, minimal, medium, max/ultra)\n", a.c_str(), ev);
                return 2;
            }
            chat_effort = eff;
            // Inkling-2 keeps the template's distinct levels (minimal 0.1, medium 0.7); other aliases map through
            // the normalized name.
            inkling_effort = b70::inkling_effort_level(ev) ? std::string(ev)
                             : (std::string_view(eff) == "off" ? std::string("none") : std::string(eff));
        }
        else if ((a == "--tokens" || a == "--prompt-ids") && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--decode" && i + 1 < argc) decode_csv = argv[++i];
        else if (a == "--gen" && i + 1 < argc) int_arg(a, argv[++i], gen_n);
        else if (a == "-h" || a == "--help") {
            std::printf(
                "b70_engine — Single-Binary Unified Xe2 SYCL/ESIMD GGUF Engine\n"
                "  Architectures: inkling2 / inkling2_loop (native Inkling2Graph 1x/TP2/TP4 + DFlash-2, native wide\n"
                "                 Inkling2WideGraph --slots 2..32 on one card; --inkling2-legacy: Mega-Win #62),\n"
                "                 qwen4exp, gemma4, qwen35, qwen35moe, qwen3, qwen3moe, qwen2, llama, phi3\n"
                "Usage: b70_engine --model <file.gguf> [--ple <shard2.gguf>] [--draft <dflash2.gguf>] [--spec 1..7] [--vision <mmproj.gguf>]\n"
                "                  [--dflash <Qwen4-DFlash2 dir> [--spec 1..7]]   (qwen4exp only; --slots 1, no --mtp > 0)\n"
                "                  [--mtp 0..7] [--mtp-adaptive] [--mtp-min-nd <n>] [--mtp-tau <f>] [--mtp-tau-cum <f>]\n"
                "                  [--card 0 | --cards 0,1 | --cards 0,1,2,3] [--ctx 8192] [--slots 1..64] [--wide] [--kv f16|q8_0]\n"
                "                  [--ple-vram[=full|partial]] (qwen4exp, B70_PLE_VRAM; default off) keep the PLE n-gram\n"
                "                    table in VRAM, sharded by head over the --cards ranks: rows are gathered on their card\n"
                "                    instead of read from NVMe (bit-identical). full: every head or NVMe fallback;\n"
                "                    partial: the heads that fit. Budget per card keeps B70_MEM_RESERVE_MB (512) free\n"
                "                    plus B70_PLE_VRAM_MARGIN_MB (512) for runtime pools\n"
                "                  [--mode|--quality lossless|balanced|speed] [--speed-topk <n>] [--speed-delta <nats>]\n"
                "                    lossless (default, B70_MODE): FP16 KV, exact greedy output (MTP=0 == MTP == DFlash-2)\n"
                "                    balanced: Q8_0 KV + ESIMD hc_up prefill (near-lossless)\n"
                "                    speed   : balanced + MoE top-k pruning (--speed-topk; default 6, but every expert\n"
                "                              while DFlash-2 drafts) + relaxed speculative acceptance within\n"
                "                              --speed-delta nats of the target argmax (default 1.50); lossy\n"
                "                    an explicit --kv wins over the mode's KV; --kv q8_0 without --mode means balanced\n"
                "                  [--decode-wire auto|f32|bf16] (B70_TP_DECODE_WIRE; TP > 1 decode allreduce wire)\n"
                "                    auto (default): f32 in lossless, bf16 in balanced/speed; bf16 halves the PCIe bytes\n"
                "                    but rounds the partial sums, so it is refused with lossless\n"
                "                  [--serve | --wide-bench 1..64 --gen 64 | --print-dispatch |\n"
                "                   --prompt \"text\" | --chat \"user msg\" [--system \"sys\"] [--think|--no-think]\n"
                "                     [--reasoning-effort off|low|high|xhigh] (qwen4exp: official chat_template.jinja\n"
                "                     effort system turn; --think = high, default off) |\n"
                "                   --tokens/--prompt-ids 1,2,3 --gen 64 |\n"
                "                   --tokenize-only (--prompt \"...\" | --chat \"...\" | --decode 1,2,3)]\n"
                "                  [--inkling2-legacy] (Inkling-2 --model runs: embedded Mega-Win #62 backend instead of native;\n"
                "                    also implied by INK_SPLIT_PIPE)\n"
                "                  Inkling-2 native, one sequence: --vision <mmproj.gguf> (image encoder on the first card; serve\n"
                "                    I <key> <w> <h> <rgb file> registers a picture, F prompts take its ids; INK_IMAGE_TEST=\n"
                "                    <rgb>:<w>:<h>:<out> encodes one and stops), --cache-save / --cache-load <file> (INK_CACHE_SAVE /\n"
                "                    INK_CACHE_LOAD: the state after the prompt; a prompt that starts with it reads only the rest;\n"
                "                    served: held even if INK_SNAP=0 or the file exceeds INK_SNAP_MAX_MB);\n"
                "                    INK_SNAP=0 disables automatic snapshots only. INK_SNAP_MAX_MB (default 1024 MiB)\n"
                "                    limits admission of automatic snapshots after counting the held file.\n"
                "                    Inkling-2 only (legacy: one card, one sequence)\n"
                "       b70_engine [--inkling2-single | --inkling2-wide] <inkling2.gguf> <card> <tokens.txt|/dev/null> [n_gen] [ctx]\n"
                "       b70_engine -multi-bench <n_seqs> <n_gen> <ctx> <inkling2.gguf> <card> <tokens.txt|/dev/null>\n"
            );
            return 0;
        }
    }

    if (!bad_number.empty()) {
        std::fprintf(stderr, "ERROR: %s: expected a decimal integer\n", bad_number.c_str());
        return 2;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model <path.gguf> is required\n");
        return 2;
    }
    // Cards, slots and sizes are checked before anything is printed or loaded (--print-dispatch included).
    std::vector<int> cards;
    if (cards_given) {
        if (const std::string err = b70::cli::parse_cards(cards_csv, cards); !err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }   // --cards wins over --card, as before
    } else {
        if (card < 0) {
            std::fprintf(stderr, "ERROR: --card %d is negative\n", card);
            return 2;
        }
        cards.push_back(card);
    }
    if (const std::string err = b70::cli::check_slots(slots); !err.empty()) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (wide_bench < 0 || wide_bench > b70::cli::max_slots) {
        std::fprintf(stderr, "ERROR: --wide-bench must be 1..%d (got %d)\n", b70::cli::max_slots, wide_bench);
        return 2;
    }
    if (max_ctx <= 0) {
        std::fprintf(stderr, "ERROR: --ctx must be > 0 (got %d)\n", max_ctx);
        return 2;
    }
    if (gen_n < 0) {
        std::fprintf(stderr, "ERROR: --gen must be >= 0 (got %d)\n", gen_n);
        return 2;
    }
    std::vector<int32_t> cli_tokens, cli_decode;
    for (auto [csv, out, name] : {std::tuple{&tokens_csv, &cli_tokens, "--tokens"}, std::tuple{&decode_csv, &cli_decode, "--decode"}}) {
        if (const std::string err = parse_csv_tokens(*csv, *out); !err.empty()) {
            std::fprintf(stderr, "ERROR: %s: %s\n", name, err.c_str());
            return 2;
        }
    }
#if defined(__linux__)
    // R3 --ple-vram: read by Qwen4Graph at the end of construction. The budget check needs the card's real free
    // memory (Level Zero sysman), so request it before the first SYCL call for both CLI flags and env-only activation.
    if (!ple_vram_mode.empty()) {
        setenv("B70_PLE_VRAM", ple_vram_mode.c_str(), 1);
    }
    if (b70::ple_vram_mode_from_env() != b70::PleVramMode::Off) {
        setenv("ZES_ENABLE_SYSMAN", "1", 0);
    }
#endif
    // Wave-8E mode <-> KV resolution. No --kv: lossless -> f16, balanced/speed -> q8_0. An explicit --kv always
    // wins; --kv q8_0 without --mode keeps the old meaning (balanced). Explicit lossless + --kv q8_0 cannot be
    // lossless (compressed KV), so it is reported as balanced rather than mislabelled.
    const b70::QualityMode mode_requested = quality;   // --mode / B70_MODE before the KV rule (Inkling: FP16 KV only)
    if (kv_explicit) {
        if (q8_kv && !mode_explicit) quality = b70::QualityMode::Balanced;
        if (q8_kv && quality == b70::QualityMode::Lossless) {
            std::fprintf(stderr, "[b70_engine] WARN: --kv q8_0 compresses the KV cache, so the output is not lossless; "
                                 "running --mode balanced\n");
            quality = b70::QualityMode::Balanced;
        }
    } else {
        q8_kv = (quality != b70::QualityMode::Lossless);
    }
    // Wave-8J: -1 (no --speed-topk) leaves the graph's automatic default: kSpeedTopKDefault for serial / MTP
    // decode, every expert while a DFlash-2 drafter is active. Any --speed-topk N >= 0 is explicit and always wins.
    const int speed_topk_cfg = speed_topk_cli;
    const float speed_delta_cfg = speed_delta_set ? speed_delta_cli : b70::kSpeedDeltaDefault;
    if (quality != b70::QualityMode::Speed && (speed_topk_cli >= 0 || speed_delta_set)) {
        std::fprintf(stderr, "[b70_engine] WARN: --speed-topk/--speed-delta take effect only with --mode speed "
                             "(stored for `O mode 2`)\n");
    }
    if (!dflash_dir.empty()) {
        // Wave-8B DFlash-2 is single-sequence greedy speculative decoding replacing blk.40 MTP.
        if (mtp_draft > 0) {
            std::fprintf(stderr, "ERROR: --dflash and --mtp %d are mutually exclusive (DFlash-2 replaces blk.40 MTP)\n", mtp_draft);
            return 2;
        }
        if (slots > 1) {
            std::fprintf(stderr, "ERROR: --dflash requires --slots 1 (got %d)\n", slots);
            return 2;
        }
        if (wide_bench > 0) {
            std::fprintf(stderr, "ERROR: --dflash cannot be combined with --wide-bench\n");
            return 2;
        }
        if (spec_k == 0 || spec_k < -1 || spec_k > 7) {
            std::fprintf(stderr, "ERROR: --spec must be 1..7 with --dflash (got %d)\n", spec_k);
            return 2;
        }
        if (spec_k < 0) spec_k = 7;
    }

    if (tokenize_only) {
        try {
            auto tok = b70::GGUFTokenizer::from_gguf(model_path);
            if (!decode_csv.empty()) {
                const auto& ids = cli_decode;
                std::string text = tok.decode(ids, false);
                std::printf("TEXT %s\n", text.c_str());
                return 0;
            }
            std::vector<int32_t> ids;
            if (has_chat) {
                std::vector<b70::ChatMessage> msgs;
                if (!system_text.empty()) msgs.push_back({"system", system_text});
                msgs.push_back({"user", chat_text});
                ids = tok.encode_chat_effort(msgs, tok.is_inkling_arch() ? inkling_effort : chat_effort);
            } else {
                ids = tok.encode(prompt_text, false, true);
            }
            std::printf("TOKENS ");
            for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
            std::printf("\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[b70_engine] FATAL (tokenize-only): %s\n", e.what());
            return 1;
        }
    }

    if (wide_bench > 0) {
        if (slots < wide_bench) slots = wide_bench;
        if (mtp_draft < 0) mtp_draft = 0;
    }

    std::string cards_joined;
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i) cards_joined += ",";
        cards_joined += std::to_string(cards[i]);
    }

    // The native tokenizer for --serve / --prompt / --chat (required for the latter two).
    auto load_tokenizer = [&]() {
        std::unique_ptr<b70::GGUFTokenizer> tok;
        if (serve || has_prompt || has_chat) {
            try {
                tok = std::make_unique<b70::GGUFTokenizer>(b70::GGUFTokenizer::from_gguf(model_path));
            } catch (const std::exception& e) {
                if (has_prompt || has_chat) throw;
                std::fprintf(stderr, "[b70_engine] WARN: native tokenizer unavailable (%s)\n", e.what());
            }
        }
        return tok;
    };
    // --serve, --wide-bench or one prompt with a loaded engine (b70::UniversalEngine or NativeInklingEngine).
    auto run_loaded = [&](auto& eng, const b70::GGUFTokenizer* tok) -> int {
        if (serve) {
            eng.set_spec_stats(true);  // per-request DFlash-2 AL / acceptance lines on stderr
            run_serve_loop(eng, tok);
            return 0;
        }

        std::vector<int32_t> chat_stops;
        std::vector<int32_t> prompt;
        if (has_chat && tok) {
            std::vector<b70::ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text});
            msgs.push_back({"user", chat_text});
            prompt = tok->encode_chat_effort(msgs, tok->is_inkling_arch() ? inkling_effort : chat_effort, &chat_stops);
        } else if (has_prompt && tok) {
            prompt = tok->encode(prompt_text, false, true);
            chat_stops = tok->default_stop_ids();
        } else if (!tokens_csv.empty()) {
            prompt = cli_tokens;
        }

        if (wide_bench > 0) {
            return run_wide_bench(eng, wide_bench, prompt, gen_n);
        }

        if (prompt.empty()) {
            prompt = {eng.cfg.bos_id >= 0 ? eng.cfg.bos_id : 1};
        }
        if (prompt.size() > static_cast<size_t>(eng.max_ctx)) {
            std::fprintf(stderr, "[b70_engine] ERROR: the prompt (%zu tokens) does not fit --ctx %d\n", prompt.size(),
                         eng.max_ctx);
            return 2;
        }

        auto t0 = std::chrono::steady_clock::now();
        int32_t next_tok = eng.prefill(prompt);
        auto t1 = std::chrono::steady_clock::now();
        double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<int32_t> stops = chat_stops;
        auto add_stop = [&](int32_t id) {
            if (id < 0) return;
            for (int32_t s : stops) if (s == id) return;
            stops.push_back(id);
        };
        add_stop(eng.cfg.eos_id);
        add_stop(eng.cfg.eot_id);
        auto is_stop = [&](int32_t id) {
            for (int32_t s : stops) if (s == id) return true;
            return false;
        };

        std::vector<int32_t> gen;
        gen.reserve(gen_n);
        int total_drafted = 0, total_accepted = 0, mtp_steps = 0;
        auto t2 = std::chrono::steady_clock::now();
        int32_t cur = next_tok;
        if (gen_n > 0) {
            gen.push_back(cur);
            std::vector<int32_t> step_toks;
            // Feeding `cur` writes position cur_pos: legal while cur_pos < max_ctx; a speculative step emits at most
            // the remaining positions.
            while (static_cast<int>(gen.size()) < gen_n && !is_stop(cur) && eng.cur_pos < eng.max_ctx) {
                if (eng.mtp_draft_count() > 0) {
                    const int rem = std::min(gen_n - static_cast<int>(gen.size()), eng.max_ctx - eng.cur_pos);
                    int dn = 0, an = 0;
                    eng.decode_step_mtp(cur, rem, step_toks, &dn, &an, &stops);
                    total_drafted += dn;
                    total_accepted += an;
                    ++mtp_steps;
                    for (int32_t t : step_toks) {
                        gen.push_back(t);
                        cur = t;
                        if (is_stop(cur) || static_cast<int>(gen.size()) >= gen_n) break;
                    }
                } else {
                    cur = eng.decode_step(cur);
                    gen.push_back(cur);
                }
            }
            if (static_cast<int>(gen.size()) < gen_n && !is_stop(cur) && eng.cur_pos >= eng.max_ctx)
                std::fprintf(stderr, "[b70_engine] WARN: the context (%d positions) is full after %zu generated tokens\n",
                             eng.max_ctx, gen.size());
        }
        auto t3 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        int dec_steps = static_cast<int>(gen.size()) > 1 ? static_cast<int>(gen.size()) - 1 : 1;

        // Throughput counts evaluated positions only: a prefix restored from a cache file or snapshot (and the time a
        // cache save took) is reported apart, never as prefill speed.
        size_t pf_restored = 0, pf_eval = prompt.size();
        double pf_restore_ms = 0.0, pf_keep_ms = 0.0;
        if constexpr (requires { eng.last_prefill.restored; }) {
            pf_restored = eng.last_prefill.restored;
            pf_eval = eng.last_prefill.evaluated;
            pf_restore_ms = eng.last_prefill.restore_ms;
            pf_keep_ms = eng.last_prefill.keep_ms;
        }
        if (pf_restored == 0 && pf_keep_ms == 0.0) {
            std::printf("PREFILL %zu tok in %.2f ms (%.1f tok/s)\n",
                        prompt.size(), pref_ms, prompt.size() * 1000.0 / std::max(pref_ms, 1e-3));
        } else {
            const double eval_ms = std::max(0.0, pref_ms - pf_restore_ms - pf_keep_ms);
            std::printf("PREFILL %zu tok in %.2f ms (%.1f tok/s)%s restored=%zu eval=%zu restore_ms=%.2f save_ms=%.2f "
                        "prompt=%zu\n", pf_eval, pf_eval ? eval_ms : 0.0,
                        pf_eval ? double(pf_eval) * 1000.0 / std::max(eval_ms, 1e-3) : 0.0, pf_eval ? "" : " cached",
                        pf_restored, pf_eval, pf_restore_ms, pf_keep_ms, prompt.size());
        }
        // Wave-8E: "mode=..." (+ ", topk=.., delta=.." in speed); Wave-8G: + ", wire=f32|bf16" on TP > 1.
        const std::string mode_s = eng.quality_desc(", ") + eng.wire_desc(", ");
        if (eng.mtp_draft_count() > 0 && (total_drafted > 0 || mtp_steps > 0)) {
            if (eng.mtp_is_adaptive()) {
                const double avg_nd = static_cast<double>(total_drafted) / std::max(mtp_steps, 1);
                const double tok_per_step = static_cast<double>(dec_steps) / std::max(mtp_steps, 1);
                std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d(adapt), steps=%d, avg_nd=%.2f, tok/step=%.2f, accept=%d/%d (%.1f%%), %s]\n",
                            gen.size(), dec_ms, dec_steps * 1000.0 / std::max(dec_ms, 1e-3),
                            eng.kv_name(), cards.size(), slots,
                            eng.mtp_draft_count(), mtp_steps, avg_nd, tok_per_step,
                            total_accepted, total_drafted,
                            100.0 * total_accepted / std::max(total_drafted, 1), mode_s.c_str());
            } else {
                const double tok_per_step = static_cast<double>(dec_steps) / std::max(mtp_steps, 1);
                // spec label: "mtp" (blk.40) or "dflash2" (Wave-8B native drafter; the value is --spec)
                const bool is_df2 = std::string(eng.spec_kind()) == "dflash2";
                std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, %s=%d, steps=%d, tok/step=%.2f, accept=%d/%d (%.1f%%), %s]\n",
                            gen.size(), dec_ms, dec_steps * 1000.0 / std::max(dec_ms, 1e-3),
                            eng.kv_name(), cards.size(), slots,
                            is_df2 ? "dflash2" : "mtp", eng.mtp_draft_count(), mtp_steps, tok_per_step,
                            total_accepted, total_drafted,
                            100.0 * total_accepted / std::max(total_drafted, 1), mode_s.c_str());
            }
        } else {
            std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d, %s]\n",
                        gen.size(), dec_ms, dec_steps * 1000.0 / std::max(dec_ms, 1e-3),
                        eng.kv_name(), cards.size(), slots, eng.mtp_draft_count(), mode_s.c_str());
        }
        std::printf("TOKENS ");
        for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
        std::printf("\n");
        if (tok && (has_prompt || has_chat)) {
            std::vector<int32_t> clean_gen = gen;
            if (!clean_gen.empty() && is_stop(clean_gen.back())) clean_gen.pop_back();
            std::string decoded = tok->decode(clean_gen, true);
            std::printf("TEXT %s\n", decoded.c_str());
        }
        return 0;
    };

    // 3) Inkling-2-Mini GGUFs: the native graphs (Wave-8V; --vision and prefix caches since M7), or the compiled-in
    //    Mega-Win #62 backend for --inkling2-legacy and INK_SPLIT_PIPE (2-card Split+Pipe).
    const std::string detected_arch = peek_gguf_architecture(model_path);
    if (is_inkling2_arch(detected_arch)) {
        if (!dflash_dir.empty()) {
            std::fprintf(stderr, "ERROR: --dflash is the native Qwen4 DFlash-2 drafter; for Inkling-2 use --draft <gguf>\n");
            return 2;
        }
        const char* split_pipe = std::getenv("INK_SPLIT_PIPE");
        const bool legacy = inkling2_legacy || (split_pipe && split_pipe[0] != '\0' && std::strcmp(split_pipe, "0") != 0);
        // Prefix state files: the CLI flags, else INK_CACHE_LOAD / INK_CACHE_SAVE (or Win #62's INK_LOAD_CACHE /
        // INK_SAVE_CACHE names).
        auto env_path = [](const char* a, const char* b) {
            const char* v = std::getenv(a);
            if (!v || !*v) v = std::getenv(b);
            return std::string(v && *v ? v : "");
        };
        if (cache_load.empty()) cache_load = env_path("INK_CACHE_LOAD", "INK_LOAD_CACHE");
        if (cache_save.empty()) cache_save = env_path("INK_CACHE_SAVE", "INK_SAVE_CACHE");
        const bool use_wide = legacy ? (force_wide || (wide_bench > 0) || (slots > 8) || env_wants_inkling2_wide())
                                     : (force_wide || (wide_bench > 0) || (slots > 1));
        const int eff_seqs = std::max(slots, wide_bench);
        // The same checks for --print-dispatch and a launch: topology, drafter, draft depth and sum mode (exit 2).
        const auto backend = legacy ? (use_wide ? b70::cli::Backend::InklingLegacyWide : b70::cli::Backend::InklingLegacySingle)
                                    : (use_wide ? b70::cli::Backend::InklingNativeWide : b70::cli::Backend::InklingNative);
        if (const std::string err = b70::cli::check_topology(backend, cards.size(), eff_seqs); !err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        // Both Inkling drafters (DFlash-2 and the legacy prompt lookup) check at most 7 tokens per step.
        if (spec_k < -1 || spec_k > 7 || (spec_k == 0 && !draft_path.empty())) {
            std::fprintf(stderr, "ERROR: --spec must be %s for Inkling-2 (got %d)\n",
                         draft_path.empty() ? "0..7" : "1..7 with --draft", spec_k);
            return 2;
        }
        const int ink_spec = draft_path.empty() ? (legacy ? std::max(spec_k, 0) : 0) : (spec_k < 0 ? 7 : spec_k);
        // Partial TP sums (INK_TP_EXACT=0) are lossy: only under an explicit non-lossless --mode (or B70_MODE).
        const bool ink_partial = !legacy && !use_wide && b70::ink_p2p::partial_sums_selected(int(cards.size()));
        const b70::QualityMode ink_requested = mode_explicit ? mode_requested : b70::QualityMode::Lossless;
        if (const std::string err = b70::ink_p2p::sum_mode_error(ink_partial, ink_requested == b70::QualityMode::Lossless);
            !err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        const b70::QualityMode ink_mode = ink_partial ? ink_requested : b70::QualityMode::Lossless;
        if (!legacy && use_wide && !draft_path.empty()) {
            std::fprintf(stderr, "ERROR: native Inkling-2 wide decoding has no DFlash-2 drafter; drop --draft or run "
                                 "--slots 1\n");
            return 2;
        }
        const bool ink_files = !vision_path.empty() || !cache_load.empty() || !cache_save.empty();
        if (!legacy && use_wide && ink_files) {
            std::fprintf(stderr, "ERROR: native Inkling-2 wide decoding has no image encoder or prefix cache; drop "
                                 "--vision / --cache-load / --cache-save or run --slots 1\n");
            return 2;
        }
        // Mega-Win #62 reads INK_VISION / INK_LOAD_CACHE / INK_SAVE_CACHE on one card with one sequence only (its TP,
        // split and wide paths refuse or ignore them): refuse those combinations here rather than report a dispatch.
        const bool split_pipe_on = split_pipe && split_pipe[0] != '\0' && std::strcmp(split_pipe, "0") != 0;
        if (legacy && ink_files && (use_wide || cards.size() != 1 || eff_seqs > 1 || split_pipe_on)) {
            std::fprintf(stderr, "ERROR: the Mega-Win #62 backend takes --vision / --cache-load / --cache-save on one card "
                                 "with one sequence only (not TP, wide or INK_SPLIT_PIPE); drop them or use the native "
                                 "graph (no --inkling2-legacy)\n");
            return 2;
        }
        // The native one-sequence graph's attention-head mode: checked before a dispatch is printed or anything loads.
        if (!legacy && !use_wide) {
            if (const std::string err = b70::ink_p2p::tp_heads_error(std::getenv("INK_TP_HEADS")); !err.empty()) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 2;
            }
        }

        if (print_dispatch) {
            std::printf("DISPATCH backend=%s arch=%s model=%s cards=%s ctx=%d slots=%d draft=%s serve=%d spec=%d mode=%s%s "
                        "vision=%s cache_load=%s cache_save=%s\n",
                        b70::cli::backend_name(backend), detected_arch.c_str(), model_path.c_str(), cards_joined.c_str(),
                        max_ctx, eff_seqs, draft_path.empty() ? "none" : draft_path.c_str(), serve ? 1 : 0, ink_spec,
                        legacy ? "legacy" : b70::quality_mode_name(ink_mode), ink_partial ? " tp_sums=partial" : "",
                        vision_path.empty() ? "none" : vision_path.c_str(), cache_load.empty() ? "none" : cache_load.c_str(),
                        cache_save.empty() ? "none" : cache_save.c_str());
            return 0;
        }
        if (!legacy) {
            if (ink_partial)
                std::fprintf(stderr, "[b70_engine] WARN: INK_TP_EXACT=0: partial TP sums (FP32 reassociation, can change "
                                     "tokens), running --mode %s%s\n", b70::quality_mode_name(ink_mode),
                             kv_explicit ? "; --kv ignored (FP16 KV)" : "");
            else if (quality != b70::QualityMode::Lossless || kv_explicit)
                std::fprintf(stderr, "[b70_engine] WARN: native Inkling-2 runs lossless with FP16 KV; --mode/--kv ignored\n");
            if (draft_path.empty() && spec_k >= 0)
                std::fprintf(stderr, "[b70_engine] WARN: --spec %d needs --draft <dflash2.gguf>; ignored\n", spec_k);
            if (mtp_draft > 0)
                std::fprintf(stderr, "[b70_engine] WARN: Inkling-2 has no MTP head; --mtp %d ignored (use --draft)\n", mtp_draft);
#if defined(__linux__)
            setenv("ZES_ENABLE_SYSMAN", "1", 0);   // the graphs size their buffers from the card's free memory
#endif
            try {
                auto tok = load_tokenizer();
                NativeInklingEngine eng(model_path, cards, max_ctx, use_wide ? eff_seqs : 1, use_wide, draft_path, ink_spec,
                                        ink_mode, vision_path, cache_load, cache_save, serve);
                if (const char* it = std::getenv("INK_IMAGE_TEST"); it && *it) return eng.image_test(it);
                return run_loaded(eng, tok.get());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[b70_engine] FATAL: %s\n", e.what());
                return 1;
            }
        }
#if defined(__linux__)
        if (!draft_path.empty()) {
            setenv("INK_DRAFT", draft_path.c_str(), 1);
            if (spec_k >= 0) setenv("INK_SPEC", std::to_string(spec_k).c_str(), 1);
            else setenv("INK_SPEC", "7", 0);
        } else if (spec_k > 0) {
            setenv("INK_SPEC", std::to_string(spec_k).c_str(), 1);
        }
        if (!vision_path.empty()) {
            setenv("INK_VISION", vision_path.c_str(), 1);
        }
        if (!cache_load.empty()) setenv("INK_LOAD_CACHE", cache_load.c_str(), 1);   // Win #62's names
        if (!cache_save.empty()) setenv("INK_SAVE_CACHE", cache_save.c_str(), 1);
        if (serve) {
            setenv("INK_SERVE", "1", 1);
        }
        if (use_wide) {
            if (eff_seqs > 1) setenv("INK_SEQS", std::to_string(eff_seqs).c_str(), 1);
        } else {
            if (eff_seqs > 1) setenv("INK_SEQS", std::to_string(eff_seqs).c_str(), 1);
            if (cards.size() == 2) {
                setenv("INK_TP2", cards_joined.c_str(), 1);
            } else if (cards.size() == 4) {
                setenv("INK_TP4", cards_joined.c_str(), 1);
            } else if (cards.size() != 1) {
                std::fprintf(stderr, "[b70_engine] ERROR: Inkling-2-Mini supports 1, 2 (TP=2), or 4 (TP=4) cards (got %zu)\n", cards.size());
                return 2;
            }
        }
#endif
        ScopedTempFile tmp_toks;
        std::string tok_arg = "/dev/null";
        std::string gen_arg = serve ? "0" : std::to_string(gen_n);
        if (!serve) {
            std::vector<int32_t> prompt_ids;
            if (has_prompt || has_chat) {
                try {
                    auto tok = b70::GGUFTokenizer::from_gguf(model_path);
                    if (has_chat) {
                        std::vector<b70::ChatMessage> msgs;
                        if (!system_text.empty()) msgs.push_back({"system", system_text});
                        msgs.push_back({"user", chat_text});
                        prompt_ids = tok.encode_chat_effort(msgs, tok.is_inkling_arch() ? inkling_effort : chat_effort);
                    } else {
                        prompt_ids = tok.encode(prompt_text, false, true);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[b70_engine] FATAL (inkling2 tokenize): %s\n", e.what());
                    return 1;
                }
            } else if (!tokens_csv.empty()) {
                prompt_ids = cli_tokens;
            } else {
                prompt_ids = {1};
            }
            if (prompt_ids.empty()) prompt_ids = {1};
#if defined(__linux__)
            char tmpl[] = "/tmp/b70_ink_tok_XXXXXX";
            int fd = mkstemp(tmpl);
            if (fd < 0) {
                std::fprintf(stderr, "[b70_engine] FATAL: mkstemp failed for Inkling-2-Mini prompt tokens\n");
                return 1;
            }
            tmp_toks.path = tmpl;
            FILE* fp = fdopen(fd, "w");
            if (!fp) {
                close(fd);
                std::fprintf(stderr, "[b70_engine] FATAL: fdopen failed for Inkling-2-Mini prompt tokens\n");
                return 1;
            }
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                std::fprintf(fp, "%s%d", i ? " " : "", prompt_ids[i]);
            }
            std::fprintf(fp, "\n");
            std::fclose(fp);
            tok_arg = tmp_toks.path;
#endif
        }

        std::string card_arg = std::to_string(cards[0]);
        std::string ctx_arg  = std::to_string(max_ctx);
        std::vector<char*> ink_argv = {
            argv[0],
            model_path.data(),
            card_arg.data(),
            tok_arg.data(),
            gen_arg.data(),
            ctx_arg.data(),
        };
        return use_wide
            ? b70::inkling2_wide_main(static_cast<int>(ink_argv.size()), ink_argv.data())
            : b70::inkling2_single_main(static_cast<int>(ink_argv.size()), ink_argv.data());
    }

    // Image encoder and prefix cache files exist for Inkling-2 only: another model refuses them (exit 2).
    if (!vision_path.empty() || !cache_load.empty() || !cache_save.empty()) {
        std::fprintf(stderr, "ERROR: --vision / --cache-load / --cache-save are Inkling-2 options (this model's "
                             "architecture is %s)\n", detected_arch.empty() ? "unknown" : detected_arch.c_str());
        return 2;
    }

    // Wave-8G: the BF16 decode wire rounds the TP partial sums; it never runs lossless (fail closed, no relabel).
    // Checked before --print-dispatch too so invalid combinations never report a launchable dispatch plan.
    if (!b70::decode_wire_allowed(decode_wire, quality)) {
        std::fprintf(stderr, "ERROR: --decode-wire bf16 (or B70_TP_DECODE_WIRE=bf16) is lossy and cannot run --mode lossless; "
                             "use --mode balanced or speed, or --decode-wire auto|f32\n");
        return 2;
    }

    if (print_dispatch) {
        std::printf("DISPATCH backend=b70-universal arch=%s model=%s cards=%s ctx=%d slots=%d kv=%s serve=%d dflash=%s spec=%d mode=%s decode_wire=%s\n",
                    detected_arch.empty() ? "unknown" : detected_arch.c_str(),
                    model_path.c_str(), cards_joined.c_str(),
                    max_ctx, slots, q8_kv ? "q8_0" : "f16", serve ? 1 : 0,
                    dflash_dir.empty() ? "none" : dflash_dir.c_str(), dflash_dir.empty() ? 0 : spec_k,
                    b70::quality_mode_name(quality), b70::decode_wire_name(decode_wire));
        return 0;
    }
#if defined(__linux__)
    if (mtp_min_nd_cli > 0) {
        setenv("B70_MTP_MIN_ND", std::to_string(mtp_min_nd_cli).c_str(), 1);
    }
    // On multi-card TP>1, disable UR L0 v2 cross-engine copy offload by default on primary compute
    // queues (pure CCS -> lowest decode TPAllReduce latency); q_copy binds directly to hardware BCS
    // via Level Zero immediate-command-list interop for 100% hardware BCS||CCS prefill overlap!
    if (cards.size() > 1 && !b70::env_flag("B70_COPY_OFFLOAD", false)) {
        setenv("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD", "1", 0);
    }
#endif
    // TP-aware lossless adaptive MTP defaults (overridden by any explicit CLI/env setting).
    // On TP=2/4, per-step TP AllReduce is fixed overhead while marginal verify cost per extra draft
    // drops 2x-4x; we keep 100% lossless greedy parity while avoiding early nd=1 stops and ESIMD M>4 cliffs.
    if (mtp_adaptive.enabled && cards.size() > 1) {
        if (cards.size() >= 4) {
            if (!mtp_tau_explicit)       mtp_adaptive.tau_step    = 0.65f;
            if (!mtp_tau_cum_explicit)   mtp_adaptive.tau_cum     = 0.30f;
            if (!mtp_decay_explicit)     mtp_adaptive.depth_decay = 0.75f;
            if (!mtp_drop_tail_explicit) mtp_adaptive.drop_tail   = true;
        } else {
            if (!mtp_tau_explicit)       mtp_adaptive.tau_step    = 0.68f;
            if (!mtp_tau_cum_explicit)   mtp_adaptive.tau_cum     = 0.35f;
            if (!mtp_decay_explicit)     mtp_adaptive.depth_decay = 0.75f;
            if (!mtp_drop_tail_explicit) mtp_adaptive.drop_tail   = true;
        }
    }

    try {
        auto tok = load_tokenizer();
        b70::UniversalEngine eng(model_path, cards, max_ctx, q8_kv, slots, ple_path, mtp_draft, mtp_adaptive,
                                 dflash_dir, dflash_dir.empty() ? -1 : spec_k,
                                 quality, speed_topk_cfg, speed_delta_cfg, decode_wire);
        return run_loaded(eng, tok.get());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[b70_engine] FATAL: %s\n", e.what());
        return 1;
    }
}
