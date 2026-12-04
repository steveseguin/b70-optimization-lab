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

int main(int argc, char** argv) {
    std::string model_path;
    std::string ple_path;
    int card = b70::env_int("B70_CARD", b70::env_int("INK_CARD", 0));
    std::string cards_csv;
    int max_ctx = 8192;
    int slots = 1;
    int mtp_draft = -1;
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
                "                  [--ctx 8192] [--slots 1..32] [--kv f16|q8] [--serve | --tokens 1,2,3 --gen 64]\n"
            );
            return 0;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model <path.gguf> is required\n");
        return 2;
    }

    std::vector<int> cards = cards_csv.empty() ? std::vector<int>{card} : parse_csv_cards(cards_csv);
    if (cards.empty()) cards.push_back(card);

    try {
        b70::UniversalEngine eng(model_path, cards, max_ctx, q8_kv, slots, ple_path, mtp_draft);
        if (serve) {
            run_serve_loop(eng);
            return 0;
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
