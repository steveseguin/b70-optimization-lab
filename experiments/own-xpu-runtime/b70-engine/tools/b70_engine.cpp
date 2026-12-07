// b70_engine.cpp — Single-binary unified Xe2 SYCL/ESIMD GGUF engine CLI & persistent --serve worker.
// Supports ALL models in ONE executable:
//   - Inkling-2-Mini (inkling2 / inkling2_loop): embedded Mega-Win #62 single/TP2/TP4/DFlash2 & Wide B<=32/Split+Pipe
//   - Qwen4-35B-A3B (qwen4exp): HC=4, lazy-mmap PLE, GDN+QSA, 256x8 MoE XMX, MTP 0..7 + adaptive, TP=1/2/4, wide B<=32
//   - Gemma 4 (gemma4), Qwen 3.5/3.6/3.8 (qwen35 / qwen35moe), Llama / Qwen2 / Qwen3 / Qwen3MoE / Phi3
// with native zero-dependency GGUF BPE tokenizer, FP16/Q8_0 KV, 1x/2x/4x TP, Xe2 XMX DPAS prefill, & wide batching.

#include "../src/engine.hpp"
#include "../src/inkling2_backend.hpp"
#include "../../shared/tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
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

static std::vector<int32_t> parse_csv_tokens(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static std::vector<int> parse_csv_cards(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static void run_serve_loop(b70::UniversalEngine& eng, const b70::GGUFTokenizer* tok) {
    // mtp= stays the speculative draft depth (blk.40 MTP or DFlash-2 --spec); spec= names which one.
    // Wave-8E: kv=f16|q8_0 plus mode=lossless|balanced|speed (speed adds topk=<k> delta=<d>).
    std::printf("@@READY arch=%s ctx=%d kv=%s vocab=%d eos=%d tp=%zu slots=%d mtp=%d mtp_adaptive=%d tok=%d spec=%s %s%s\n",
                eng.cfg.arch.c_str(), eng.max_ctx, eng.kv_name(),
                eng.cfg.vocab_size, eng.cfg.eos_id, eng.cards.size(), eng.wide_slots,
                eng.mtp_draft_count(), eng.mtp_is_adaptive() ? 1 : 0, tok ? 1 : 0, eng.spec_kind(),
                eng.quality_desc(" ").c_str(), eng.wire_desc(" ").c_str());
    std::fflush(stdout);

    int32_t pending_tok = -1;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "Q") {
            std::printf("@@BYE\n");
            std::fflush(stdout);
            break;
        } else if (cmd == "V") {
            if (!tok) {
                std::printf("@@ERR no_tokenizer\n");
            } else {
                const int32_t nv = tok->vocab_size();
                std::printf("@@VOCAB %d\n", nv);
                for (int32_t i = 0; i < nv; ++i) {
                    std::string hx = hex_encode(tok->piece_bytes(i, false));
                    std::printf("%s\n", hx.c_str());
                }
            }
            std::fflush(stdout);
        } else if (cmd == "E" || cmd == "E0") {
            if (!tok) {
                std::printf("@@ERR no_tokenizer\n");
            } else {
                std::string hx;
                iss >> hx;
                std::string raw;
                if (!hx.empty() && !hex_decode(hx, raw)) {
                    std::printf("@@ERR bad_hex\n");
                } else {
                    const bool parse_special = (cmd == "E");
                    auto ids = tok->encode(raw, false, parse_special);
                    std::printf("@@IDS");
                    for (int32_t id : ids) std::printf(" %d", id);
                    std::printf("\n");
                }
            }
            std::fflush(stdout);
        } else if (cmd == "D") {
            if (!tok) {
                std::printf("@@ERR no_tokenizer\n");
            } else {
                std::vector<int32_t> ids;
                int32_t id = 0;
                while (iss >> id) ids.push_back(id);
                std::string hx = hex_encode(tok->decode(ids, false));
                std::printf("@@HEX %s\n", hx.c_str());
            }
            std::fflush(stdout);
        } else if (cmd == "O") {
            std::string key;
            int val = 0;
            if ((iss >> key >> val) && eng.set_runtime_option(key, val)) {
                std::printf("@@OK\n");
            } else {
                std::printf("@@ERR bad_option\n");
            }
            std::fflush(stdout);
        } else if (cmd == "R") {
            eng.reset();
            pending_tok = -1;
            std::printf("@@OK\n");
            std::fflush(stdout);
        } else if (cmd == "F") {
            std::vector<int32_t> toks;
            int32_t t;
            while (iss >> t) toks.push_back(t);
            auto t0 = std::chrono::steady_clock::now();
            pending_tok = eng.prefill(toks);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("@@FED %zu %d %.2f\n", toks.size(), pending_tok, ms);
            std::fflush(stdout);
        } else if (cmd == "W") {
            // Wide batch step: W <B> <slot0:pos0:tok0> <slot1:pos1:tok1> ...
            int B = 0;
            iss >> B;
            std::vector<int32_t> slots, pos_arr, toks, out_next;
            std::string tup;
            for (int b = 0; b < B && (iss >> tup); ++b) {
                auto c1 = tup.find(':');
                auto c2 = tup.find(':', c1 + 1);
                if (c1 == std::string::npos || c2 == std::string::npos) break;
                slots.push_back(std::stoi(tup.substr(0, c1)));
                pos_arr.push_back(std::stoi(tup.substr(c1 + 1, c2 - c1 - 1)));
                toks.push_back(std::stoi(tup.substr(c2 + 1)));
            }
            if (static_cast<int>(toks.size()) != B || B <= 0) {
                std::printf("@@ERR bad_wide_args\n");
            } else {
                auto t0 = std::chrono::steady_clock::now();
                eng.decode_wide(toks, slots, pos_arr, out_next);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::printf("@@WTOK");
                for (int32_t nt : out_next) std::printf(" %d", nt);
                std::printf(" %.2f\n", ms);
            }
            std::fflush(stdout);
        } else if (cmd == "G") {
            int max_gen = 64;
            iss >> max_gen;
            std::vector<int32_t> stops;
            int32_t st;
            while (iss >> st) stops.push_back(st);
            if (stops.empty() && eng.cfg.eos_id >= 0) stops.push_back(eng.cfg.eos_id);
            if (eng.cfg.eot_id >= 0) stops.push_back(eng.cfg.eot_id);

            auto is_stop = [&](int32_t id) {
                for (int32_t s : stops) if (s == id) return true;
                return false;
            };

            auto t0 = std::chrono::steady_clock::now();
            int gen_n = 0;
            int32_t cur = pending_tok;
            std::vector<int32_t> step_toks;
            char out_buf[256];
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
            while (gen_n < max_gen && cur >= 0 && eng.cur_pos + 1 < eng.max_ctx) {
                if (eng.mtp_draft_count() > 0) {
                    int rem = max_gen - gen_n;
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
            pending_tok = -1;
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("@@DONE %d %.2f\n", gen_n, ms);
            std::fflush(stdout);
        } else {
            std::printf("@@ERR unknown_cmd\n");
            std::fflush(stdout);
        }
    }
}

static int run_wide_bench(
    b70::UniversalEngine& eng, int B, const std::vector<int32_t>& user_prompt, int gen_n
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
            eng.reset();
            int32_t ref_tok = eng.forward_chunk(slot_prompts[static_cast<size_t>(b)].data(), P, true);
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
    std::string dflash_dir;   // Wave-8B: native Qwen4 DFlash-2 drafter (safetensors dir); --spec = max drafts
    int spec_k = -1;
    bool force_wide = false;
    bool print_dispatch = false;
    int card = b70::env_int("B70_CARD", b70::env_int("INK_CARD", 0));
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
    bool has_prompt = false;
    bool has_chat = false;
    std::string prompt_text;
    std::string chat_text;
    std::string system_text;
    std::string tokens_csv;
    std::string decode_csv;
    int gen_n = 32;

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
        else if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
        else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
        else if (a == "--spec" && i + 1 < argc) spec_k = std::atoi(argv[++i]);
        else if (a == "--wide") force_wide = true;
        else if (a == "--print-dispatch") print_dispatch = true;
        else if (a == "--mtp" && i + 1 < argc) mtp_draft = std::atoi(argv[++i]);
        else if (a == "--mtp-adaptive") mtp_adaptive.enabled = true;
        else if (a == "--no-mtp-adaptive") mtp_adaptive.enabled = false;
        else if (a == "--mtp-tau" && i + 1 < argc) { mtp_adaptive.tau_step = std::strtof(argv[++i], nullptr); mtp_tau_explicit = true; }
        else if (a == "--mtp-tau-cum" && i + 1 < argc) { mtp_adaptive.tau_cum = std::strtof(argv[++i], nullptr); mtp_tau_cum_explicit = true; }
        else if (a == "--mtp-tau-skip" && i + 1 < argc) mtp_adaptive.tau_skip = std::strtof(argv[++i], nullptr);
        else if (a == "--mtp-depth-decay" && i + 1 < argc) { mtp_adaptive.depth_decay = std::strtof(argv[++i], nullptr); mtp_decay_explicit = true; }
        else if (a == "--mtp-drop-tail") { mtp_adaptive.drop_tail = true; mtp_drop_tail_explicit = true; }
        else if (a == "--no-mtp-drop-tail") { mtp_adaptive.drop_tail = false; mtp_drop_tail_explicit = true; }
        else if (a == "--mtp-min-nd" && i + 1 < argc) mtp_min_nd_cli = std::atoi(argv[++i]);
        else if (a == "--card" && i + 1 < argc) card = std::atoi(argv[++i]);
        else if (a == "--cards" && i + 1 < argc) cards_csv = argv[++i];
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--slots" && i + 1 < argc) slots = std::atoi(argv[++i]);
        else if (a == "--wide-bench" && i + 1 < argc) wide_bench = std::atoi(argv[++i]);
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
            speed_topk_cli = std::atoi(argv[++i]);  // clamped to [1, expert_used_count] by the graph; 0 = every expert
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
        else if (a == "--think") chat_effort = "high";
        else if (a == "--no-think") chat_effort = "off";
        else if ((a == "--reasoning-effort" || a == "--effort") && i + 1 < argc) {
            const char* ev = argv[++i];
            const char* eff = b70::normalize_reasoning_effort(ev);
            if (!eff) {
                std::fprintf(stderr, "ERROR: %s %s: expected off, low, high or xhigh "
                                     "(aliases none/disabled, minimal, medium, max/ultra)\n", a.c_str(), ev);
                return 2;
            }
            chat_effort = eff;
        }
        else if ((a == "--tokens" || a == "--prompt-ids") && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--decode" && i + 1 < argc) decode_csv = argv[++i];
        else if (a == "--gen" && i + 1 < argc) gen_n = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::printf(
                "b70_engine — Single-Binary Unified Xe2 SYCL/ESIMD GGUF Engine\n"
                "  Architectures: inkling2 / inkling2_loop (Mega-Win #62 single/TP/DFlash2 & wide),\n"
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
                "       b70_engine [--inkling2-single | --inkling2-wide] <inkling2.gguf> <card> <tokens.txt|/dev/null> [n_gen] [ctx]\n"
                "       b70_engine -multi-bench <n_seqs> <n_gen> <ctx> <inkling2.gguf> <card> <tokens.txt|/dev/null>\n"
            );
            return 0;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model <path.gguf> is required\n");
        return 2;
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
                auto ids = parse_csv_tokens(decode_csv);
                std::string text = tok.decode(ids, false);
                std::printf("TEXT %s\n", text.c_str());
                return 0;
            }
            std::vector<int32_t> ids;
            if (has_chat) {
                std::vector<b70::ChatMessage> msgs;
                if (!system_text.empty()) msgs.push_back({"system", system_text});
                msgs.push_back({"user", chat_text});
                ids = tok.encode_chat_effort(msgs, chat_effort);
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

    std::vector<int> cards = cards_csv.empty() ? std::vector<int>{card} : parse_csv_cards(cards_csv);
    if (cards.empty()) cards.push_back(card);
    std::string cards_joined;
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i) cards_joined += ",";
        cards_joined += std::to_string(cards[i]);
    }

    // 3) Auto-dispatch Inkling-2-Mini GGUFs to the compiled-in Mega-Win #62 backend
    const std::string detected_arch = peek_gguf_architecture(model_path);
    if (is_inkling2_arch(detected_arch)) {
        if (!dflash_dir.empty()) {
            std::fprintf(stderr, "ERROR: --dflash is the native Qwen4 DFlash-2 drafter; for Inkling-2 use --draft <gguf>\n");
            return 2;
        }
        const bool use_wide = force_wide || (wide_bench > 0) || (slots > 8) || env_wants_inkling2_wide();
        const int eff_seqs = std::max(slots, wide_bench);
        if (print_dispatch) {
            std::printf("DISPATCH backend=%s arch=%s model=%s cards=%s ctx=%d slots=%d draft=%s serve=%d\n",
                        use_wide ? "inkling2-wide" : "inkling2-single",
                        detected_arch.c_str(), model_path.c_str(), cards_joined.c_str(),
                        max_ctx, eff_seqs, draft_path.empty() ? "none" : draft_path.c_str(),
                        serve ? 1 : 0);
            return 0;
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
                        prompt_ids = tok.encode_chat_effort(msgs, chat_effort);
                    } else {
                        prompt_ids = tok.encode(prompt_text, false, true);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[b70_engine] FATAL (inkling2 tokenize): %s\n", e.what());
                    return 1;
                }
            } else if (!tokens_csv.empty()) {
                prompt_ids = parse_csv_tokens(tokens_csv);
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
        std::unique_ptr<b70::GGUFTokenizer> tok;
        if (serve || has_prompt || has_chat) {
            try {
                tok = std::make_unique<b70::GGUFTokenizer>(b70::GGUFTokenizer::from_gguf(model_path));
            } catch (const std::exception& e) {
                if (has_prompt || has_chat) throw;
                std::fprintf(stderr, "[b70_engine] WARN: native tokenizer unavailable (%s)\n", e.what());
            }
        }

        b70::UniversalEngine eng(model_path, cards, max_ctx, q8_kv, slots, ple_path, mtp_draft, mtp_adaptive,
                                 dflash_dir, dflash_dir.empty() ? -1 : spec_k,
                                 quality, speed_topk_cfg, speed_delta_cfg, decode_wire);
        if (serve) {
            eng.set_spec_stats(true);  // per-request DFlash-2 AL / acceptance lines on stderr
            run_serve_loop(eng, tok.get());
            return 0;
        }

        std::vector<int32_t> chat_stops;
        std::vector<int32_t> prompt;
        if (has_chat && tok) {
            std::vector<b70::ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text});
            msgs.push_back({"user", chat_text});
            prompt = tok->encode_chat_effort(msgs, chat_effort, &chat_stops);
        } else if (has_prompt && tok) {
            prompt = tok->encode(prompt_text, false, true);
            chat_stops = tok->default_stop_ids();
        } else if (!tokens_csv.empty()) {
            prompt = parse_csv_tokens(tokens_csv);
        }

        if (wide_bench > 0) {
            return run_wide_bench(eng, wide_bench, prompt, gen_n);
        }

        if (prompt.empty()) {
            prompt = {eng.cfg.bos_id >= 0 ? eng.cfg.bos_id : 1};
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
            while (static_cast<int>(gen.size()) < gen_n && !is_stop(cur)) {
                if (eng.mtp_draft_count() > 0) {
                    int rem = gen_n - static_cast<int>(gen.size());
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
        }
        auto t3 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        int dec_steps = static_cast<int>(gen.size()) > 1 ? static_cast<int>(gen.size()) - 1 : 1;

        std::printf("PREFILL %zu tok in %.2f ms (%.1f tok/s)\n",
                    prompt.size(), pref_ms, prompt.size() * 1000.0 / std::max(pref_ms, 1e-3));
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
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[b70_engine] FATAL: %s\n", e.what());
        return 1;
    }
}
