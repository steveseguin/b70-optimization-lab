// b70_engine.cpp — Single-binary unified Xe2 SYCL GGUF engine CLI & persistent --serve worker.
// Supports llama, qwen2, qwen3, phi3, qwen3moe, gemma4 (dense & 26B-A4B MoE), and qwen35 / qwen35moe (35B-A3B)
// with FP16 KV (lossless), Q8_0 KV (balanced), 1x/2x/4x TP, Xe2 XMX DPAS prefill, & wide batching (B<=32).

#include "../src/engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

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

static void run_serve_loop(b70::UniversalEngine& eng) {
    std::printf("@@READY arch=%s ctx=%d kv=%s vocab=%d eos=%d tp=%zu slots=%d\n",
                eng.cfg.arch.c_str(), eng.max_ctx, eng.q8_kv ? "q8" : "f16",
                eng.cfg.vocab_size, eng.cfg.eos_id, eng.cards.size(), eng.wide_slots);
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
            while (gen_n < max_gen && cur >= 0) {
                if (is_stop(cur)) {
                    std::printf("@@EOS %d\n", cur);
                    std::fflush(stdout);
                    break;
                }
                std::printf("@@TOK %d\n", cur);
                std::fflush(stdout);
                gen_n++;
                if (gen_n >= max_gen || eng.cur_pos + 1 >= eng.max_ctx) break;
                if (eng.mtp_draft_count() > 0) {
                    int rem = max_gen - gen_n;
                    eng.decode_step_mtp(cur, rem, step_toks, nullptr, nullptr, &stops);
                    bool stopped = false;
                    for (size_t si = 0; si + 1 < step_toks.size(); ++si) {
                        int32_t t = step_toks[si];
                        if (is_stop(t)) {
                            std::printf("@@EOS %d\n", t);
                            std::fflush(stdout);
                            stopped = true;
                            break;
                        }
                        std::printf("@@TOK %d\n", t);
                        std::fflush(stdout);
                        gen_n++;
                        if (gen_n >= max_gen) { stopped = true; break; }
                    }
                    if (stopped) break;
                    cur = step_toks.empty() ? -1 : step_toks.back();
                } else {
                    cur = eng.decode_step(cur);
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

int main(int argc, char** argv) {
    std::string model_path;
    std::string ple_path;
    int card = b70::env_int("B70_CARD", b70::env_int("INK_CARD", 0));
    std::string cards_csv;
    int max_ctx = 8192;
    int slots = 1;
    int mtp_draft = -1;
    int wide_bench = 0;
    bool q8_kv = false;
    bool serve = false;
    std::string tokens_csv;
    int gen_n = 32;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_draft = std::atoi(argv[++i]);
        else if (a == "--card" && i + 1 < argc) card = std::atoi(argv[++i]);
        else if (a == "--cards" && i + 1 < argc) cards_csv = argv[++i];
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--slots" && i + 1 < argc) slots = std::atoi(argv[++i]);
        else if (a == "--wide-bench" && i + 1 < argc) wide_bench = std::atoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            q8_kv = (kv == "q8" || kv == "q8_0" || kv == "balanced");
        }
        else if (a == "--serve") serve = true;
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--gen" && i + 1 < argc) gen_n = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            std::printf(
                "b70_engine — Unified Xe2 SYCL GGUF Engine (llama/qwen2/qwen3/qwen3moe/phi3/gemma4/qwen35/qwen35moe/qwen4exp)\n"
                "Usage: b70_engine --model <file.gguf> [--ple <shard2.gguf>] [--mtp 0..3] [--card 0 | --cards 4,5]\n"
                "                  [--ctx 8192] [--slots 1..32] [--kv f16|q8]\n"
                "                  [--serve | --wide-bench 1..32 --gen 64 | --tokens 1,2,3 --gen 64]\n"
            );
            return 0;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model <path.gguf> is required\n");
        return 2;
    }

    if (wide_bench > 0) {
        if (slots < wide_bench) slots = wide_bench;
        if (mtp_draft < 0) mtp_draft = 0;
    }

    std::vector<int> cards = cards_csv.empty() ? std::vector<int>{card} : parse_csv_cards(cards_csv);
    if (cards.empty()) cards.push_back(card);

    try {
        b70::UniversalEngine eng(model_path, cards, max_ctx, q8_kv, slots, ple_path, mtp_draft);
        if (serve) {
            run_serve_loop(eng);
            return 0;
        }
        if (wide_bench > 0) {
            std::vector<int32_t> user_prompt = tokens_csv.empty()
                ? std::vector<int32_t>{}
                : parse_csv_tokens(tokens_csv);
            return run_wide_bench(eng, wide_bench, user_prompt, gen_n);
        }

        std::vector<int32_t> prompt = tokens_csv.empty()
            ? std::vector<int32_t>{eng.cfg.bos_id >= 0 ? eng.cfg.bos_id : 1}
            : parse_csv_tokens(tokens_csv);

        auto t0 = std::chrono::steady_clock::now();
        int32_t next_tok = eng.prefill(prompt);
        auto t1 = std::chrono::steady_clock::now();
        double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<int32_t> gen;
        gen.reserve(gen_n);
        int total_drafted = 0, total_accepted = 0;
        auto t2 = std::chrono::steady_clock::now();
        int32_t cur = next_tok;
        if (gen_n > 0) {
            gen.push_back(cur);
            std::vector<int32_t> step_toks;
            std::vector<int32_t> stops;
            if (eng.cfg.eos_id >= 0) stops.push_back(eng.cfg.eos_id);
            while (static_cast<int>(gen.size()) < gen_n && cur != eng.cfg.eos_id) {
                if (eng.mtp_draft_count() > 0) {
                    int rem = gen_n - static_cast<int>(gen.size());
                    int dn = 0, an = 0;
                    eng.decode_step_mtp(cur, rem, step_toks, &dn, &an, &stops);
                    total_drafted += dn;
                    total_accepted += an;
                    for (int32_t t : step_toks) {
                        gen.push_back(t);
                        cur = t;
                        if (cur == eng.cfg.eos_id || static_cast<int>(gen.size()) >= gen_n) break;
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
        if (eng.mtp_draft_count() > 0 && total_drafted > 0) {
            std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d, accept=%d/%d (%.1f%%)]\n",
                        gen.size(), dec_ms, dec_steps * 1000.0 / std::max(dec_ms, 1e-3),
                        q8_kv ? "q8_0" : "f16", cards.size(), slots,
                        eng.mtp_draft_count(), total_accepted, total_drafted,
                        100.0 * total_accepted / std::max(total_drafted, 1));
        } else {
            std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d]\n",
                        gen.size(), dec_ms, dec_steps * 1000.0 / std::max(dec_ms, 1e-3),
                        q8_kv ? "q8_0" : "f16", cards.size(), slots, eng.mtp_draft_count());
        }
        std::printf("TOKENS ");
        for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
        std::printf("\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[b70_engine] FATAL: %s\n", e.what());
        return 1;
    }
}
