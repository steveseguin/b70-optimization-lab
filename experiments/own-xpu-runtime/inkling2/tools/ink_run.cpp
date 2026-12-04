// ink_run: greedy generation with our Inkling-2 engine on one card.
//   ink_run <model.gguf> <card> <tokens.txt> [n_gen] [ctx]
// Prints "ids: ..." (generated ids, stops at the end-of-turn token) like tools/ref_gen.cpp, timings on stderr.
// INK_DUMP=<dir> saves the reference's named tensors for the prompt (one step: prompt <= INK_UBATCH tokens).
#include "../src/cache_file.hpp"
#include "../src/snapshot.hpp"
#include "../src/vision.hpp"
#include <memory>
#include <cerrno>
#include <cstring>
#include <limits>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <thread>
#include <deque>
#include <poll.h>
#include <unistd.h>
#ifdef INK_WIDE_MULTI
#include <array>
#include <iostream>
#endif

namespace {

// prompt lookup through an index: for n = 2..4, each n-gram's most recent start among the n-grams that end before the
// newest token (the guesses are the tokens after it). The same choice as scanning back from the end.
struct NgramIndex {
    std::unordered_map<uint64_t, int> m[3];
    int upto[3] = {0, 0, 0}; // n-grams with starts below this are in m[n - 2]
    static uint64_t key(const int32_t *p, int n) {
        uint64_t h = 1469598103934665603ull ^ (uint64_t)n;
        for (int i = 0; i < n; ++i) { h ^= (uint32_t)p[i]; h *= 1099511628211ull; }
        return h;
    }
    // index every n-gram with start + n <= H - 1
    void extend(const std::vector<int32_t> &hist, int H) {
        for (int n = 2; n <= 4; ++n) {
            auto &mm = m[n - 2];
            for (int s = upto[n - 2]; s + n <= H - 1; ++s) mm[key(hist.data() + s, n)] = s;
            upto[n - 2] = std::max(upto[n - 2], H - n);
        }
    }
    // the most recent start st with st + n <= H - 1 whose n tokens equal the last n of hist[0, H); -1 if none
    int find(const std::vector<int32_t> &hist, int H, int n) {
        if (n < 2 || n > 4 || H - 1 < n) return -1;
        extend(hist, H);
        auto &mm = m[n - 2];
        auto it = mm.find(key(hist.data() + H - n, n));
        if (it == mm.end()) return -1;
        const int st = it->second;
        return std::equal(hist.begin() + st, hist.begin() + st + n, hist.end() - n) ? st : -1;
    }
};

#ifdef INK_WIDE_MULTI
// External multi-sequence oracle and benchmark protocol. No prompt or logits history is retained on the host.
//   G <request> <slot> <max_new> <T> <top_p> <top_k> <min_p> <seed> <n_prompt> <ids...>
//   B <n> <slot...>   advance each listed active slot once, in exactly this row order
//   Q                 report decode totals, by_rows=<width>:<count>, and attn=<actual-group-shape>:<count>, then stop
// @@READY adds dec_cap and mr_batch so the driver can reconcile every actual full-attention group shape.
// @@T <request> <slot> <gen> <token> <absolute_position> is followed by V raw FP32 values iff INK_MULTI_LOGITS=1.
// @@D <request> <slot> <eos|max> <generated> <decode_seconds> marks the slot reusable.
int multi_protocol(ink::Engine &e, ink::Device &d, int n_gen) {
    using namespace ink;
    struct Slot {
        bool active = false, decoded = false;
        int request = -1, slot = -1, max_new = 0, gen = 0, last = -1;
        uint64_t epoch = 0;
        double decode_start = 0.0;
    };
    const int ns = (int)e.seqs.size(), V = e.m.hp.vocab, VP = e.m.hp.vocab_padded;
    const bool save_logits = live_env_flag("INK_MULTI_LOGITS", false), fixed = live_env_flag("INK_MULTI_FIXED", false);
    std::vector<Slot> slots(ns);
    std::set<int> requests;
    uint64_t next_slot_epoch = 0;
    std::vector<float> row(save_logits ? (size_t)V : 0);
    std::vector<long> by_rows(ns + 1);
    std::map<std::string, long> attention_groups;
    double decode_s = 0.0;
    long decode_tokens = 0, decode_steps = 0;
    std::fprintf(stdout, "@@READY %d %d %d %d %d %zu %d\n", e.cap, ns, V, VP, e.m.hp.eos, e.dec_cap, e.mr_batch ? 1 : 0);
    std::fflush(stdout);
    if (e.split_pipe_requested()) {
        if (!e.split_pipe_admitted()) throw std::runtime_error("multi: INK_SPLIT_PIPE topology is not admitted");
        std::fprintf(stdout, "@@SPLIT_PIPE 1\n");
        std::fflush(stdout);
    }

    auto finish = [&](Slot &s, const char *why, double active_s = -1.0) {
        if (active_s < 0.0) active_s = s.decoded ? decode_s - s.decode_start : 0.0;
        std::fprintf(stdout, "@@D %d %d %s %d %.9f\n", s.request, s.slot, why, s.gen, active_s);
        std::fflush(stdout);
        s.active = false;
    };
    std::vector<float> staged_logits;
    bool logits_staged = false;
    auto emit = [&](Slot &s, int logit_row, int position = -1) {
        const float *src = row.data();
        if (save_logits) {
            if (logits_staged) {
                src = staged_logits.data() + (size_t)logit_row * V;
            } else {
                d.q.memcpy(row.data(), e.lg + (size_t)logit_row * VP, sizeof(float) * (size_t)V).wait_and_throw();
                d.rethrow_async_error();
            }
        }
        std::fprintf(stdout, "@@T %d %d %d %d %d\n", s.request, s.slot, s.gen, s.last,
                     position >= 0 ? position : e.seq_past(s.slot));
        if (save_logits && std::fwrite(src, sizeof(float), V, stdout) != (size_t)V)
            throw std::runtime_error("multi: short logits write");
        if (std::fflush(stdout)) throw std::runtime_error("multi: output flush failed");
    };
    auto start = [&](int request, int sn, int max_new, ops::SampleArgs samp, uint64_t seed, const std::vector<int32_t> &prompt) {
        if (request < 0 || !requests.insert(request).second) throw std::runtime_error("multi: duplicate or invalid request");
        if (sn < 0 || sn >= ns || slots[sn].active) throw std::runtime_error("multi: slot missing or busy");
        if (max_new < 1 || max_new > n_gen) throw std::runtime_error("multi: max_new outside 1..CLI n_gen");
        if (prompt.empty() || prompt.size() > (size_t)e.cap || (size_t)max_new > (size_t)e.cap - prompt.size() + 1)
            throw std::runtime_error("multi: prompt and generation exceed the context");
        Slot &s = slots[sn];
        s = Slot{}; s.active = true; s.request = request; s.slot = sn; s.max_new = max_new; s.epoch = ++next_slot_epoch;
        e.bind(sn); e.reset(); e.host_logits = false; e.all_logits = false;
        e.samp = samp; e.samp_seed = seed;
        // Never record prefill events into the decode profiler or wipe accumulated B decode totals on slot reuse.
        struct ProfPause {
            bool &on;
            bool saved;
            explicit ProfPause(bool &o) : on(o), saved(o) { on = false; }
            ~ProfPause() { on = saved; }
        } prof_pause(e.prof.on);
        e.feed(prompt);
        s.last = e.next_token();
        emit(s, e.n_logit_rows - 1);
        ++s.gen;
        if (s.last == e.m.hp.eos && !fixed) finish(s, "eos");
        else if (s.gen == s.max_new) finish(s, "max");
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd; is >> cmd;
        if (cmd == "Q") {
            std::string hist;
            for (int k = 1; k <= ns; ++k) if (by_rows[k]) {
                if (!hist.empty()) hist += ',';
                hist += std::to_string(k) + ':' + std::to_string(by_rows[k]);
            }
            std::string attn;
            for (const auto &[shape, count] : attention_groups) {
                if (!attn.empty()) attn += ',';
                attn += shape + ':' + std::to_string(count);
            }
            std::fprintf(stdout, "@@STATS %ld %.9f %ld %.6f by_rows=%s attn=%s\n", decode_tokens, decode_s, decode_steps,
                         decode_s > 0.0 ? decode_tokens / decode_s : 0.0, hist.c_str(), attn.c_str());
            std::fflush(stdout);
            if (e.prof.on) e.prof.report(stderr);
            return 0;
        }
        if (cmd == "G") {
            int request, sn, max_new, np;
            ops::SampleArgs samp;
            unsigned long long seed;
            is >> request >> sn >> max_new >> samp.T >> samp.topp >> samp.topk >> samp.minp >> seed >> np;
            if (!is || np < 1 || max_new < 1 || max_new > n_gen)
                throw std::runtime_error("multi: malformed G command or generation budget");
            // Python uses the same eight-position margin. Check the CLI budget before allocating or touching the device.
            constexpr int safety = 8;
            if (e.cap < safety || n_gen > e.cap - safety || np > e.cap - safety - n_gen)
                throw std::runtime_error("multi: G prompt plus CLI n_gen and 8-position safety margin exceed the context");
            std::vector<int32_t> prompt(np);
            for (int &t : prompt) {
                is >> t;
                if (!is) throw std::runtime_error("multi: short G prompt");
                if (t < 0 || t >= V) throw std::runtime_error("multi: G token ID outside the logical vocabulary");
            }
            start(request, sn, max_new, samp, seed, prompt);
            continue;
        }
        if (cmd == "P") {
            int rounds = 0, n = 0;
            is >> rounds >> n;
            if (!is || rounds < 1 || rounds > n_gen || n < 1 || n > ns)
                throw std::runtime_error("multi: malformed P command or generation budget");
            std::vector<int> rs(n), remaining(ns, 0);
            std::vector<bool> listed(ns, false);
            for (int t = 0; t < n; ++t) {
                is >> rs[t];
                const int sn = rs[t];
                if (!is || sn < 0 || sn >= ns || listed[sn] || !slots[sn].active)
                    throw std::runtime_error("multi: duplicate, inactive or out-of-range P slot");
                listed[sn] = true;
                Slot &s = slots[sn];
                const int quota = std::min(rounds, s.max_new - s.gen);
                if (s.last < 0 || s.last >= V || quota < 1 || e.seq_past(sn) < 0 || quota > e.cap - e.seq_past(sn))
                    throw std::runtime_error("multi: P token, quota or remaining context is invalid");
                remaining[sn] = quota;
            }
            is >> std::ws;
            if (!is.eof()) throw std::runtime_error("multi: trailing fields in P command");

            long pd_batches = 0, pd_tokens = 0;
            const double command_base = decode_s, command_t0 = now_s();
            for (int sn : rs) {
                Slot &s = slots[sn];
                if (!s.decoded) { s.decoded = true; s.decode_start = decode_s; }
            }
            auto publish = [&](const int *batch_slots, const int32_t *nx, const int *positions, int count,
                               const auto &groups) {
                if (count < 1 || groups.empty()) throw std::runtime_error("multi: P retired an empty physical batch or attention record");
                std::fprintf(stdout, "@@M %d", count);
                for (int t = 0; t < count; ++t) std::fprintf(stdout, " %d", batch_slots[t]);
                std::fputc('\n', stdout);
                ++pd_batches; ++decode_steps; ++by_rows[count];
                pd_tokens += count; decode_tokens += count;
                std::string shape;
                for (int rows : groups) {
                    if (!shape.empty()) shape += '+';
                    shape += std::to_string(rows);
                }
                ++attention_groups[shape];
                for (int t = 0; t < count; ++t) {
                    Slot &s = slots[batch_slots[t]];
                    s.last = nx[t];
                    emit(s, t, positions ? positions[t] : -1);
                    ++s.gen;
                    --remaining[s.slot];
                    const bool terminal = s.last == e.m.hp.eos && !fixed;
                    if (terminal || s.gen == s.max_new) {
                        // D carries this request's current decode total; the command-wide clock is sampled again only
                        // after every row (including this terminal D) has been emitted and retired below.
                        const double active_s = s.decoded ? command_base + now_s() - command_t0 - s.decode_start : 0.0;
                        finish(s, terminal ? "eos" : "max", active_s);
                    }
                }
                decode_s = command_base + now_s() - command_t0;
            };
            auto live = [&] {
                int count = 0;
                for (int sn : rs) if (slots[sn].active && remaining[sn] > 0) ++count;
                return count;
            };

            if (e.split_pipe_requested() && n > 16) {
                if (!e.split_pipe_admitted()) throw std::runtime_error("multi: INK_SPLIT_PIPE topology is not admitted");
                std::vector<Engine::SplitPipeRow> initial;
                initial.reserve(n);
                for (int sn : rs) {
                    Slot &s = slots[sn];
                    auto &r = initial.emplace_back();
                    r.request = (uint64_t)s.request;
                    r.slot = sn;
                    r.slot_epoch = (uint64_t)s.epoch;
                    r.generation = (uint64_t)s.gen;
                    r.input_id = s.last;
                    r.pre_position = e.seq_past(sn);
                    r.pre_cpar = e.seq_cpar(sn);
                    r.remaining_rounds = remaining[sn];
                }
                Engine::SplitPipeHooks hooks;
                hooks.readback = [&](const Engine::SplitPipeResult &result) {
                    logits_staged = false;
                    if (!save_logits) return;
                    const size_t nrows = result.rows.size();
                    staged_logits.resize(nrows * (size_t)V);
                    for (size_t t = 0; t < nrows; ++t) {
                        d.q.memcpy(staged_logits.data() + t * (size_t)V, e.lg + t * (size_t)VP, sizeof(float) * (size_t)V).wait_and_throw();
                        d.rethrow_async_error();
                    }
                    logits_staged = true;
                };
                hooks.drain = [&] { return live() <= 16; };
                hooks.next = [&](int, const Engine::SplitPipeResult &result) {
                    std::vector<Engine::SplitPipeRow> next;
                    next.reserve(result.rows.size());
                    for (size_t t = 0; t < result.rows.size(); ++t) {
                        auto r = result.rows[t];
                        Slot &s = slots[r.slot];
                        if (!s.active || remaining[r.slot] <= 0) continue;
                        r.generation = (uint64_t)s.gen;
                        r.input_id = s.last;
                        r.pre_position = result.positions[t];
                        r.pre_cpar ^= 1;
                        r.remaining_rounds = remaining[r.slot];
                        next.push_back(r);
                    }
                    return next;
                };
                // Validate and classify the complete cohort before its first output byte. No callback here mutates a
                // slot: split_pipe_run commits these terminal flags before publish emits the corresponding records.
                hooks.terminal = [&](const Engine::SplitPipeResult &result) {
                    if (result.rows.empty() || result.rows.size() > 16) throw std::runtime_error("multi: invalid pipeline cohort size");
                    std::vector<bool> terminal(result.rows.size());
                    for (size_t t = 0; t < result.rows.size(); ++t) {
                        const auto &r = result.rows[t];
                        if (r.slot < 0 || r.slot >= ns || result.ids[t] < 0 || result.ids[t] >= V)
                            throw std::runtime_error("multi: stale or invalid pipeline result");
                        Slot &s = slots[r.slot];
                        if (!s.active || r.request != (uint64_t)s.request || r.slot_epoch != s.epoch ||
                            r.generation != (uint64_t)s.gen || result.positions[t] != e.seq_past(r.slot))
                            throw std::runtime_error("multi: pipeline request, epoch, generation or position mismatch");
                        terminal[t] = remaining[r.slot] <= 1 || (result.ids[t] == e.m.hp.eos && !fixed) || s.gen + 1 >= s.max_new;
                    }
                    return terminal;
                };
                hooks.publish = [&](const Engine::SplitPipeResult &result) {
                    std::array<int, 16> batch_slots;
                    for (size_t t = 0; t < result.rows.size(); ++t) batch_slots[t] = result.rows[t].slot;
                    if (e.prof.on) e.prof.collect();
                    publish(batch_slots.data(), result.ids.data(), result.positions.data(), (int)result.rows.size(), result.attention_groups);
                    logits_staged = false;
                };
                e.split_pipe_run(std::move(initial), hooks);
            }

            // Serial fallback finishes only the quotas left by accepted pipeline work. With pipeline disabled (or at the
            // 16-writer boundary) this is also the complete P execution path.
            for (;;) {
                std::vector<int> wr;
                std::vector<int32_t> tk, nx;
                wr.reserve(n); tk.reserve(n);
                for (int sn : rs) if (slots[sn].active && remaining[sn] > 0) {
                    wr.push_back(sn);
                    tk.push_back(slots[sn].last);
                }
                if (wr.empty()) break;
                const int count = (int)wr.size();
                nx.resize(count);
                e.step_rows(tk.data(), wr.data(), count);
                e.next_rows(wr.data(), count, nx.data());
                if (e.prof.on) e.prof.collect();
                publish(wr.data(), nx.data(), nullptr, count, e.multi_attn_groups);
            }
            std::fprintf(stdout, "@@PD %ld %ld\n", pd_batches, pd_tokens);
            std::fflush(stdout);
            continue;
        }
        if (cmd != "B") throw std::runtime_error("multi: expected G, B, P or Q");
        int n; is >> n;
        if (!is || n < 1 || n > ns) throw std::runtime_error("multi: bad B row count");
        std::vector<int> rs(n);
        std::vector<int32_t> tk(n), nx(n);
        for (int t = 0; t < n; ++t) {
            is >> rs[t];
            if (!is || rs[t] < 0 || rs[t] >= ns || !slots[rs[t]].active) throw std::runtime_error("multi: inactive B slot");
            tk[t] = slots[rs[t]].last;
        }
        const double t0 = now_s();
        for (int sn : rs) {
            Slot &s = slots[sn];
            if (!s.decoded) { s.decoded = true; s.decode_start = decode_s; }
        }
        e.step_rows(tk.data(), rs.data(), n);
        e.next_rows(rs.data(), n, nx.data());
        if (e.prof.on) e.prof.collect();
        decode_tokens += n; ++decode_steps; ++by_rows[n];
        if (e.multi_attn_groups.empty()) throw std::runtime_error("multi: B launched no recorded full-attention group");
        std::string shape;
        for (int rows : e.multi_attn_groups) {
            if (!shape.empty()) shape += '+';
            shape += std::to_string(rows);
        }
        ++attention_groups[shape];
        for (int t = 0; t < n; ++t) {
            Slot &s = slots[rs[t]];
            s.last = nx[t];
            emit(s, t);
            ++s.gen;
            if (s.last == e.m.hp.eos && !fixed) finish(s, "eos", s.decoded ? decode_s + now_s() - t0 - s.decode_start : 0.0);
            else if (s.gen == s.max_new) finish(s, "max", s.decoded ? decode_s + now_s() - t0 - s.decode_start : 0.0);
        }
        decode_s += now_s() - t0;
    }
    throw std::runtime_error("multi: input ended before Q");
}
#endif

} // namespace

#ifdef INK_EMBEDDED_ENTRY
int INK_EMBEDDED_ENTRY(int argc, char **argv) {
#else
int main(int argc, char **argv) {
#endif
    using namespace ink;
#ifdef INK_WIDE_MULTI
    int multi_seqs = 0, multi_n_gen = 0, multi_ctx = 0;
    if (argc > 1 && std::string(argv[1]) == "-multi-bench") {
        auto positive = [](const char *s) {
            if (!s || !*s) return -1;
            long long v = 0;
            for (; *s; ++s) {
                if (*s < '0' || *s > '9') return -1;
                v = v * 10 + (*s - '0');
                if (v > INT_MAX) return -1;
            }
            return v > 0 ? (int)v : -1;
        };
        if (argc != 8 || (multi_seqs = positive(argv[2])) < 1 || multi_seqs > multi::MAX_SEQS ||
            (multi_n_gen = positive(argv[3])) < 1 || (multi_ctx = positive(argv[4])) < 1) {
            std::fprintf(stderr, "usage: ink_run_multi -multi-bench <n_seqs> <n_gen> <ctx> <model.gguf> <card> <tokens.txt|/dev/null>\n");
            return 2;
        }
        if (setenv("INK_SEQS", argv[2], 1)) { std::fprintf(stderr, "multi: setenv(INK_SEQS) failed\n"); return 2; }
        argc -= 4; argv += 4;
    }
#endif
    if (argc < 4) { std::fprintf(stderr, "usage: ink_run <model.gguf> <card> <tokens.txt> [n_gen] [ctx]\n"); return 2; }
    try {
#ifdef INK_WIDE_MULTI
        bool split_multi = false;
        auto strict_positive = [](const char *name, const char *value) {
            if (!value || !*value) throw std::runtime_error(std::string(name) + ": expected a positive integer");
            long long v = 0;
            for (const char *p = value; *p; ++p) {
                if (*p < '0' || *p > '9') throw std::runtime_error(std::string(name) + ": expected a positive integer");
                v = v * 10 + (*p - '0');
                if (v > INT_MAX) throw std::runtime_error(std::string(name) + ": integer overflow");
            }
            if (v < 1) throw std::runtime_error(std::string(name) + ": expected a positive integer");
            return (int)v;
        };
        int configured_seqs = multi_seqs;
        if (!configured_seqs && std::getenv("INK_SEQS")) configured_seqs = multi::parse_seq_count(std::getenv("INK_SEQS"));
        if (configured_seqs) multi::validate_slot_count(configured_seqs);
        const char *split_env = std::getenv("INK_SPLIT");
        if (split_env && std::string(split_env) != "0") {
            if (configured_seqs <= 1)
                throw std::runtime_error("INK_SPLIT: the wide binary admits split only with INK_SEQS in 2..32");
            const int tail_card = strict_positive("split tail card", argv[2]);
            if (std::string(split_env) != "24" || !std::getenv("INK_SPLIT_CARDS") ||
                std::string(std::getenv("INK_SPLIT_CARDS")) != "0" || std::getenv("INK_SPLIT_CARD"))
                throw std::runtime_error("INK_SPLIT: wide multi requires exactly INK_SPLIT=24 and INK_SPLIT_CARDS=0");
            multi::validate_split_wide_topology(24, 0, tail_card, 48, configured_seqs);
            multi::validate_split_wide_switches(multi::split_wide_switches_from_env());
            for (const char *key : {"INK_DRAFT", "INK_VISION", "INK_LOAD_CACHE", "INK_SAVE_CACHE", "INK_SERVE_CACHES"})
                if (std::getenv(key)) throw std::runtime_error(std::string("INK_SPLIT: split-wide is incompatible with ") + key);
            for (const char *key : {"INK_SHARD", "INK_SHARD_COPY", "INK_SHARD_SERVE", "INK_SPEC"})
                if (std::getenv(key) && std::string(std::getenv(key)) != "0")
                    throw std::runtime_error(std::string("INK_SPLIT: split-wide is incompatible with ") + key);
            split_multi = true;
        }
#endif
#ifdef INK_WIDE_MULTI
        if (!multi_seqs && std::getenv("INK_SEQS_TEST")) {
            const char *configured = std::getenv("INK_SEQS");
            if (configured && std::atoi(configured) > Engine::SB_MAX)
                throw std::runtime_error("INK_SEQS_TEST: refusing INK_SEQS > 8 because legacy comparisons retain two host logits histories; use ink_run_multi -multi-bench");
        }
#endif
#ifdef INK_WIDE_MULTI
        setenv("ZES_ENABLE_SYSMAN", "1", 0); // Level Zero Sysman telemetry is needed for live free_mem() admission
        const multi::WideConfig wide_cfg = multi::wide_config_from_env(); // strict switches fail before GGUF, weights or Device/GPU work
        const bool split_pipe = multi::env_bool("INK_SPLIT_PIPE", false);
        if (split_pipe && !split_multi)
            throw std::runtime_error("INK_SPLIT_PIPE=1 requires the admitted cut-24 two-card split-wide topology");
#endif
        ink::validate_r13_env_flags(); // strict 0/1 optimization switches fail before GGUF, weights or Device/GPU work
#ifndef INK_WIDE_MULTI
        bool tp2_on = false;
        int tp_world = 1;
        int tp_cut = tp2m::CUT_DEFAULT;
        int tp_cards[tp2m::TP_MAX] = {-1, -1, -1, -1};
        {
            const char *tp2_env = std::getenv("INK_TP2");
            const char *tp4_env = std::getenv("INK_TP4");
            const bool tp2_set = tp2_env && tp2_env[0] != '\0' && std::strcmp(tp2_env, "0") != 0;
            const bool tp4_set = tp4_env && tp4_env[0] != '\0' && std::strcmp(tp4_env, "0") != 0;
            if (tp2_set && tp4_set)
                throw std::runtime_error("INK_TP2 and INK_TP4 are mutually exclusive");
            if (tp2_set || tp4_set) {
                const char *tag = tp4_set ? "INK_TP4" : "INK_TP2";
                for (const char *k : {"INK_DUMP", "INK_VISION", "INK_SEQS_TEST",
                                      "INK_LOAD_CACHE", "INK_SAVE_CACHE",
                                      "INK_SERVE_CACHES", "INK_SPLIT_CARDS", "INK_SPLIT_CARD", "INK_P_MB",
                                      "INK_SHARD", "INK_SHARD_SERVE", "INK_SHARD_MIN",
                                      "INK_SHARD_SPLIT", "INK_SHARD_END"})
                    if (std::getenv(k) != nullptr)
                        throw std::runtime_error(std::string(tag) + ": incompatible with " + k);
                if (std::getenv("INK_BENCH_STEP") && std::getenv("INK_BENCH_REAL") && std::atoi(std::getenv("INK_BENCH_REAL")))
                    throw std::runtime_error(std::string(tag) + ": incompatible with INK_BENCH_REAL");
                for (const char *fk : {"INK_FLASH", "INK_FLASH_DEC", "INK_XMX", "INK_XMX_Q", "INK_XMX_DENSE", "INK_XMX_Q6", "INK_VT", "INK_ROUTE_SG"})
                    if (const char *v = std::getenv(fk); v && std::strcmp(v, "1") != 0)
                        throw std::runtime_error(std::string(tag) + ": incompatible with " + fk + "!=1");
                if (const char *v = std::getenv("INK_SPLIT"); v && v[0] != '\0' && std::strcmp(v, "0") != 0)
                    throw std::runtime_error(std::string(tag) + ": incompatible with INK_SPLIT");
                if (const char *v = std::getenv("INK_SHARD_COPY"); v && v[0] != '\0' && std::strcmp(v, "0") != 0)
                    throw std::runtime_error(std::string(tag) + ": incompatible with INK_SHARD_COPY");
                if (const char *v = std::getenv("INK_SEQS")) {
                    errno = 0;
                    char *ep_seq = nullptr;
                    const long nseq = std::strtol(v, &ep_seq, 10);
                    if (errno != 0 || !ep_seq || ep_seq == v || *ep_seq != '\0' || nseq != 1)
                        throw std::runtime_error(std::string(tag) + ": incompatible with INK_SEQS (only unset or 1 is supported)");
                }
                setenv("ZES_ENABLE_SYSMAN", "1", 0);
                const int n_gpus = (int)ink::cards().size();
                if (tp4_set) {
                    tp2_on = tp2m::parse_tp4_cards(tp4_env, n_gpus, tp_cards);
                    tp_world = 4;
                    tp_cut = tp2m::NE_EXPERTS / 4;
                } else {
                    tp2_on = tp2m::parse_tp2_cards(tp2_env, n_gpus, tp_cards[0], tp_cards[1]);
                    tp_world = 2;
                    tp_cut = tp2m::CUT_DEFAULT;
                }
            }
        }
#endif
        GGUF g(argv[1]);
#ifndef INK_WIDE_MULTI
        Device d(tp2_on ? tp_cards[0] : std::atoi(argv[2]));
        std::vector<std::unique_ptr<Device>> d_tp_peers;
        std::vector<std::shared_ptr<tp2m::AsyncErrState>> tp_async;
        if (tp2_on) {
            tp_async.resize((size_t)tp_world);
            tp_async[0] = tp2m::attach_latching_queue(d);
            d_tp_peers.reserve((size_t)(tp_world - 1));
            for (int r = 1; r < tp_world; ++r) {
                d_tp_peers.push_back(std::make_unique<Device>(tp_cards[r]));
                // Install latching async_handler queues BEFORE any weight upload, repacking, or Engine construction!
                tp_async[r] = tp2m::attach_latching_queue(*d_tp_peers.back());
            }
        }
#else
        Device d(std::atoi(argv[2]));
#endif
#ifdef INK_WIDE_MULTI
        std::unique_ptr<Device> wide_admission_device; // retained and reused as the split head after preflight
#endif
        std::vector<int32_t> tok;
        {
            std::ifstream f(argv[3]);
            if (!f) throw std::runtime_error(std::string("cannot read the prompt file ") + argv[3]);
            long v;
            while (f >> v) tok.push_back((int32_t)v);
#ifdef INK_WIDE_MULTI
            if (tok.empty() && multi_seqs) tok.push_back(0); // the external protocol supplies every prompt through G
#endif
            // (a missing or misnamed token file used to run an empty prompt; serving reads its prompts from stdin)
            if (tok.empty() && !std::getenv("INK_SERVE") && !std::getenv("INK_LOAD_CACHE"))
                throw std::runtime_error(std::string("no token ids in ") + argv[3]);
        }
        int n_gen = argc > 4 ? std::atoi(argv[4]) : 0;
#ifdef INK_WIDE_MULTI
        if (multi_seqs) n_gen = multi_n_gen;
#endif
        // INK_TURNS=<file>: follow-up turns, one per line (token ids, e.g. <|message_user|><|content_text|>...<|end_message|>).
        // After an answer, its last token (the end token <|content_model_end_sampling|>, which the chat template keeps at
        // the end of the model's message, thinking included) and the next turn go through the cache as a prompt step,
        // then the turn is answered (n_gen tokens at most); one "ids:" line per turn. A fresh run of the whole
        // conversation as one prompt gives the same ids (every path computes the same values)
        std::vector<std::vector<int32_t>> turns;
        if (const char *tf = std::getenv("INK_TURNS")) {
            std::ifstream f(tf);
            if (!f) throw std::runtime_error(std::string("INK_TURNS: cannot read ") + tf);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ls(line);
                std::vector<int32_t> t;
                for (long v; ls >> v;) t.push_back((int32_t)v);
                if (!t.empty()) turns.push_back(t);
            }
        }
        size_t turn_tok = 0;
        for (const auto &t : turns) turn_tok += t.size() + 1 + n_gen;
        int ctx = argc > 5 ? std::atoi(argv[5]) : (int)(tok.size() + n_gen + 16 + turn_tok);
#ifdef INK_WIDE_MULTI
        if (multi_seqs) ctx = multi_ctx;
#endif
        // prompt step size (the same bits for every size), by context. Bigger steps fill the expert tiles better; at long
        // contexts the attention takes most of the time and they stop paying (2026-11-25, logits identical; tok/s for
        // steps of 1,024 / 2,048 / 4,096 tokens: 3K 869-884 / 941-945 / 965-967 on card 2, 31K 935-943 / 956-966 /
        // 969-971 on card 3, 100K 712-718 / 719-723 / 717-718 on cards 1 and 5, 200K 559-563 / 553-554 / - on cards 1
        // and 5). Card memory at 100K: 19.46 / 20.70 / 23.79 GiB; past 300K positions 512 (one card holds 521K; 1,024
        // was slower at 403K). Again with the matrix-engine kernels (2026-11-26, ink_run_xd11, same card both orders,
        // ids identical): 31K 4,096 -> 8,192 1,487.1 / 1,483.0 -> 1,521.5 / 1,509.8 (card 3), 1,409.7 / 1,397.1 ->
        // 1,426.0 / 1,421.6 (card 1), card memory 20.60 -> 25.75 GiB; 100K 2,048 -> 4,096 978.8 / 978.6 -> 992.0 / 985.6
        // (card 5), 984.3 / 981.4 -> 986.2 / 984.7 (card 2), 20.21 -> 22.80 GiB; 200K 1,024 706.8 / 702.6, 2,048 700.1 /
        // 699.7 (card 4). Never more than the context needs (the next power of two from 512). INK_UBATCH=<n>: that size.
        // On distinct-card splits Engine::feed auto-sizes only the scheduling chunks below this allocation limit.
        // An explicit INK_UBATCH keeps its old meaning; INK_PIPE_CHUNK=<n> instead overrides the schedule without
        // changing T, card allocations or context-fit retries (0 or absent with no INK_UBATCH: automatic).
        const char *ub_env = std::getenv("INK_UBATCH");
        const bool ub_fixed = ub_env != nullptr;
        int ub = ctx <= 65536 ? 8192 : ctx <= 131072 ? 4096 : ctx <= 300000 ? 1024 : 512;
        if (ub_fixed) {
            const std::string us(ub_env);
            if (us.empty() || us.size() > 10 || us.find_first_not_of("0123456789") != std::string::npos)
                throw std::runtime_error("INK_UBATCH='" + us + "': expected a positive integer");
            const long long v = std::stoll(us);
            if (v < 1 || v > INT_MAX) throw std::runtime_error("INK_UBATCH='" + us + "': out of range");
            ub = (int)v;
        }
#ifdef INK_WIDE_MULTI
        if (configured_seqs > 1 && !ub_fixed) ub = std::min(ub, multi::RING9_MAX_UBATCH);
#endif
        if (!ub_fixed) {
            int need = 512;
            while (need < ctx && need < ub) need *= 2;
            ub = std::min(ub, need);
        }
#ifdef INK_WIDE_MULTI
        // Resolve the same admission contract HTTP uses before either split stage uploads weights. In particular, an
        // unset INK_UBATCH has already been clamped above (default up to 896 with automatic fallback to 512 if 896 does
        // not fit admission), and auto no_fit cannot fall through to standard R=2048.
        if (configured_seqs > 1) {
            HParams admission_hp;
            admission_hp.load(g);
            multi::SplitWideSwitches admission_switches;
            if (split_multi) {
                multi::validate_split_wide_admission(configured_seqs, ub);
                multi::validate_split_wide_topology(24, 0, d.index, 48, configured_seqs);
                admission_switches = multi::split_wide_switches_from_env();
                multi::validate_split_wide_switches(admission_switches);
            } else {
                if (ub < configured_seqs)
                    throw std::runtime_error("INK_UBATCH must be at least INK_SEQS (" + std::to_string(configured_seqs) + ")");
                admission_switches.vt = multi::env_bool("INK_VT", true);
                admission_switches.ring = multi::env_bool("INK_RING", true);
            }
            uint64_t admission_available = 0;
            if (wide_cfg.ring9 == multi::Ring9Mode::Auto) {
                admission_available = d.free_mem();
                if (split_multi) {
                    wide_admission_device = std::make_unique<Device>(0);
                    const uint64_t head_free = wide_admission_device->free_mem(), tail_free = admission_available;
                    admission_available = std::min(head_free, tail_free);
                    std::fprintf(stderr, "[ring9] pre-upload live free: card 0 %.3f GiB, card 1 %.3f GiB\n",
                                 head_free / (double)multi::GIB, tail_free / (double)multi::GIB);
                }
            }
            auto check_admission = [&](int cand_ub) {
                if (split_multi) multi::validate_split_wide_admission(configured_seqs, cand_ub);
                else if (cand_ub < configured_seqs)
                    throw std::runtime_error("INK_UBATCH must be at least INK_SEQS (" + std::to_string(configured_seqs) + ")");
                const int admission_ring_w = multi::split_ring_width(cand_ub, admission_hp.n_swa);
                const bool admission_ring = multi::split_ring_active(ctx, admission_ring_w, admission_switches.vt, admission_switches.ring);
                bool admission_ring9 = wide_cfg.ring9 == multi::Ring9Mode::On;
                if (wide_cfg.ring9 == multi::Ring9Mode::Auto) {
                    const multi::Ring9Memory memory = multi::b70_ring9_memory(configured_seqs, ctx, cand_ub, split_multi,
                                                                              admission_available, admission_switches.vt);
                    const bool tight_valid = multi::ring9_geometry_valid(admission_ring, cand_ub, admission_ring_w, admission_hp.n_swa);
                    admission_ring9 = multi::plan_ring9(wide_cfg.ring9,
                        multi::estimate_ring9(configured_seqs, memory, admission_ring ? admission_ring_w : 0, tight_valid));
                }
                multi::validate_effective_ring9(admission_ring9, admission_ring, cand_ub, admission_ring_w, admission_hp.n_swa);
            };
            if (!ub_fixed && ub > multi::RING9_BASE_UBATCH) {
                try {
                    check_admission(ub);
                } catch (const std::runtime_error &) {
                    const int fallback_ub = multi::RING9_BASE_UBATCH;
                    std::fprintf(stderr, "[ink] auto wide ubatch %d did not fit admission for seqs=%d ctx=%d; falling back to %d\n",
                                 ub, configured_seqs, ctx, fallback_ub);
                    ub = fallback_ub;
                    check_admission(ub);
                }
            } else {
                check_admission(ub);
            }
        }
#endif
        Weights w;
        // INK_PLANAR=0: keep every weight in the file layout (the first version's kernels)
        bool planar = !std::getenv("INK_PLANAR") || std::atoi(std::getenv("INK_PLANAR"));
        // expert tensors with a decode copy (layers 20-23) stay off the card in the file layout (planarize makes the copy)
        // Q6_K weights stay off too (only their padded planar copy goes on the card; INK_Q6K_SKIP=0: both, as before)
        const bool q6skip = !std::getenv("INK_Q6K_SKIP") || std::atoi(std::getenv("INK_Q6K_SKIP"));
        // the token embedding table stays in host memory (0.49 GB; Engine::embed decodes each step's rows on the host with
        // the kernel's expressions; INK_EMBD_HOST=0: on the card)
        const bool embd_host = planar && (!std::getenv("INK_EMBD_HOST") || std::atoi(std::getenv("INK_EMBD_HOST")));
#ifndef INK_WIDE_MULTI
        std::array<SliceFn, tp2m::TP_MAX> tp_slices;
        if (tp2_on) {
            const char *tag = (tp_world == 4) ? "INK_TP4" : "INK_TP2";
            if (!planar || !dec_on() || !q6skip || !embd_host)
                throw std::runtime_error(std::string(tag) + ": requires default weight layouts (INK_PLANAR=1, INK_DEC=1, INK_Q6K_SKIP=1, INK_EMBD_HOST=1)");
            HParams tp2_hp;
            tp2_hp.load(g);
            const char *draft_env = std::getenv("INK_DRAFT");
            const bool has_draft = draft_env != nullptr;
            const bool draft_is_dspark = has_draft && !is_dflash2_file(draft_env);
            size_t req_b[tp2m::TP_MAX]{}, res_b[tp2m::TP_MAX]{};
            for (int r = 0; r < tp_world; ++r) {
                Device &dev_r = (r == 0) ? d : *d_tp_peers[r - 1];
                req_b[r] = Engine::tp2_estimate_vram_bytes(tp2_hp, ctx, ub, r == 0 && has_draft,
                                                           res_b[r], r > 0, tp_world, dev_r.limit(), draft_is_dspark);
            }
            size_t free_b[tp2m::TP_MAX]{};
            if (!d.free_mem_opt(free_b[0]))
                throw std::runtime_error(std::string(tag) + ": live free VRAM telemetry unavailable (export ZES_ENABLE_SYSMAN=1 before launch)");
            for (int r = 1; r < tp_world; ++r)
                if (!d_tp_peers[r - 1]->free_mem_opt(free_b[r]))
                    throw std::runtime_error(std::string(tag) + ": live free VRAM telemetry unavailable (export ZES_ENABLE_SYSMAN=1 before launch)");
            std::fprintf(stderr, "[tp%d] cards ", tp_world);
            for (int r = 0; r < tp_world; ++r) std::fprintf(stderr, "%s%d", r ? "," : "", tp_cards[r]);
            std::fprintf(stderr, ": req %.2f / %.2f GiB (ctx=%d ub=%d), driver free", req_b[0] / 1073741824.0, req_b[1] / 1073741824.0, ctx, ub);
            for (int r = 0; r < tp_world; ++r) std::fprintf(stderr, " %.2f", free_b[r] / 1073741824.0);
            std::fprintf(stderr, " GiB\n");
            for (int r = 0; r < tp_world; ++r) {
                Device &dev_r = (r == 0) ? d : *d_tp_peers[r - 1];
                if (dev_r.limit() < req_b[r] - res_b[r])
                    throw std::runtime_error(std::string(tag) + ": card VRAM limit below required budget for ctx=" + std::to_string(ctx));
                if (free_b[r] < req_b[r])
                    throw std::runtime_error(std::string(tag) + ": insufficient live free VRAM on card " + std::to_string(dev_r.index));
            }
            const tp2m::FullAttnSliceCfg tp2_attn_cfg = Engine::tp2_full_attn_cfg(tp2_hp, tp_world);
            Engine::tp2_validate_gguf_full_attn(g, tp2_hp, tp2_attn_cfg);
            const bool tp2_use_nff = Engine::tp2_nff_split_active(tp2_hp, tp_world);
            if (tp2_use_nff) Engine::tp2_validate_gguf_moe_nff(g, tp2_hp, tp_world);
            for (int r = 0; r < tp_world; ++r)
                tp_slices[r] = Engine::tp2_make_slice_fn(r, tp_cut, tp2_hp, tp2_attn_cfg, tp_world, tp2_use_nff);
        }
#endif
        const auto host_t = [embd_host](const Tensor &t) { return embd_host && t.name == "token_embd.weight"; };
        const size_t mw = d.mark(); // (a retry with a smaller step loads the weights again from here)
        std::map<std::string, WView> views;
#ifndef INK_WIDE_MULTI
        std::vector<Weights> w_tp_peers;
        std::vector<std::map<std::string, WView>> views_tp_peers;
#endif
        const auto load = [&]() {
#ifndef INK_WIDE_MULTI
            if (planar && dec_on())
                w.upload(d, g, true, [q6skip, host_t](const Tensor &t) { return dec_target(t) || (q6skip && q6k_target(t)) || host_t(t); }, tp_slices[0]);
            else if (embd_host) w.upload(d, g, true, host_t, tp_slices[0]);
            else w.upload(d, g, true, {}, tp_slices[0]);
            if (planar) views = planarize(d, g, w, true, host_t, tp_slices[0]);
#else
            if (planar && dec_on())
                w.upload(d, g, true, [q6skip, host_t](const Tensor &t) { return dec_target(t) || (q6skip && q6k_target(t)) || host_t(t); });
            else if (embd_host) w.upload(d, g, true, host_t);
            else w.upload(d, g);
            if (planar) views = planarize(d, g, w, true, host_t);
#endif
        };
        if (!std::getenv("INK_SPLIT") || !std::atoi(std::getenv("INK_SPLIT"))) load(); // (INK_SPLIT: below, each engine's own)
        bool dumping = std::getenv("INK_DUMP") != nullptr;
        // a step size that does not fit is halved down to 256 (the same bits; 512 was the floor until 2026-11-26, when the
        // Q6E copies' 31 MiB more pushed 530K positions past the card at 512); above 512 it must leave 1 GiB for the
        // drafter (which takes ~0.55 GiB), so a context that fits only with 512 or 256 keeps it as before
        const bool drafting = std::getenv("INK_DRAFT") != nullptr;
        std::unique_ptr<Engine> ep;
#ifndef INK_WIDE_MULTI
        // Declared AFTER d, d_tp_peers, w, w_tp_peers, views, views_tp_peers, ep so ~Bridge joins WorkerPool FIRST on exit/unwind!
        std::vector<std::unique_ptr<Engine>> ep_tp_peers;
        std::unique_ptr<tp2m::Bridge> tp2_br;
#endif
        // INK_SPLIT=<S1>[,<S2>,...]: the model over a chain of engines (Engine::prev): applications 0 .. S1 - 1, S1 ..
        // S2 - 1, ... on the cards INK_SPLIT_CARDS=<c1>[,<c2>,...] (INK_SPLIT_CARD for one; default: this card), the last
        // range on this card; each engine holds only its layers' weights. Every step of this card's engine (the one the
        // rest of this driver uses) runs the earlier engines' parts first and takes their rows through host memory. The
        // same bits as one engine; prompts in a pipeline when every engine has its own card (Engine::feed). Saved
        // prompts are the same files as one engine's (each application's state from and to the engine that runs it) and
        // serving copies cover every engine; not with several sequences or pictures
        std::vector<int> cuts, ccards;
        auto ints = [](const char *v) {
            std::vector<int> r;
            for (const char *p = v; p && *p;) {
                r.push_back(std::atoi(p));
                p = std::strchr(p, ',');
                if (p) ++p;
            }
            return r;
        };
        if (const char *v = std::getenv("INK_SPLIT")) cuts = ints(v);
        if (cuts.size() == 1 && cuts[0] == 0) cuts.clear();
        const int split_at = cuts.empty() ? 0 : cuts[0];
        std::vector<std::unique_ptr<Device>> devs; // the other cards
        std::vector<std::unique_ptr<Engine>> chain; // the engines before this card's
        std::vector<std::unique_ptr<Weights>> wch;
        std::vector<std::unique_ptr<std::map<std::string, WView>>> vch;
        if (split_at) {
            HParams hp;
            hp.load(g);
            for (size_t i = 0; i < cuts.size(); ++i)
                if (cuts[i] < 1 || cuts[i] >= hp.n_app || (i && cuts[i] <= cuts[i - 1]))
                    throw std::runtime_error("INK_SPLIT: rising application numbers from 1 to " + std::to_string(hp.n_app - 1));
            if (!planar || !dec_on() || !q6skip || !embd_host) throw std::runtime_error("INK_SPLIT: the default weight layouts only");
#ifdef INK_WIDE_MULTI
            if (!split_multi)
                for (const char *v : {"INK_VISION", "INK_SEQS"})
                    if (std::getenv(v)) throw std::runtime_error(std::string("INK_SPLIT: not with ") + v);
            if (split_multi && std::getenv("INK_VISION")) throw std::runtime_error("INK_SPLIT: not with INK_VISION");
#else
            for (const char *v : {"INK_VISION", "INK_SEQS"})
                if (std::getenv(v)) throw std::runtime_error(std::string("INK_SPLIT: not with ") + v);
#endif
            if (const char *v = std::getenv("INK_SPLIT_CARDS")) ccards = ints(v);
            else if (const char *v1 = std::getenv("INK_SPLIT_CARD")) ccards = ints(v1);
            if (ccards.empty()) ccards.assign(cuts.size(), d.index);
            if (ccards.size() != cuts.size()) throw std::runtime_error("INK_SPLIT_CARDS: one card per engine before this card's");
#ifdef INK_WIDE_MULTI
            if (split_multi) {
                if (cuts.size() != 1) throw std::runtime_error("INK_SPLIT: split-wide admits exactly two stages");
                multi::validate_split_wide_topology(cuts[0], ccards[0], d.index, hp.n_app, configured_seqs);
            }
#endif
            auto dev_of = [&](int c) -> Device & {
                if (c == d.index) return d;
#ifdef INK_WIDE_MULTI
                if (wide_admission_device && wide_admission_device->index == c) {
                    devs.push_back(std::move(wide_admission_device));
                    return *devs.back();
                }
#endif
                for (auto &x : devs) if (x->index == c) return *x;
                devs.push_back(std::make_unique<Device>(c));
                return *devs.back();
            };
            const auto own_of = [&](int lo, int hi) {
                return [&, lo, hi](const Tensor &t) { return host_t(t) || Engine::unused_tensor(hp, lo, hi, t); };
            };
            for (size_t i = 0; i <= cuts.size(); ++i) {
                const int lo = i ? cuts[i - 1] : 0, hi = i < cuts.size() ? cuts[i] : hp.n_app;
                const bool last = i == cuts.size();
                Device &dx = last ? d : dev_of(ccards[i]);
                Weights &wx = last ? w : *wch.emplace_back(std::make_unique<Weights>());
                std::map<std::string, WView> &vx = last ? views : *vch.emplace_back(std::make_unique<std::map<std::string, WView>>());
                const auto own = own_of(lo, hi);
                wx.upload(dx, g, true, [&](const Tensor &t) { return dec_target(t) || q6k_target(t) || own(t); });
                vx = planarize(dx, g, wx, true, own);
                if (last) d.hold = drafting && ub > 512 ? (size_t)1 << 30 : 0;
                auto ex = std::make_unique<Engine>(dx, g, wx, ctx, ub, last ? dumping : false, &vx, lo, last ? -1 : hi);
                if (!chain.empty()) { ex->prev = chain.back().get(); chain.back()->next = ex.get(); }
                std::fprintf(stderr, "[ink] split: applications %d-%d on card %d, card memory in use %.2f GiB (driver: %.2f GiB free)\n", lo,
                             hi - 1, dx.index, dx.allocated / 1073741824.0, dx.free_mem() / 1073741824.0);
                if (last) ep = std::move(ex);
                else chain.push_back(std::move(ex));
            }
            for (auto &x : devs) {
                auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(x->ctx, {x->dev});
                (void)kb;
            }
        }
        for (; !split_at;) {
            d.hold = drafting && ub > 512 ? (size_t)1 << 30 : 0;
            try {
#ifndef INK_WIDE_MULTI
                ep = std::make_unique<Engine>(d, g, w, ctx, ub, dumping, planar ? &views : nullptr, 0, -1,
                                              tp2_on ? 0 : -1, tp_cut, tp2_on ? tp_world : 2);
#else
                ep = std::make_unique<Engine>(d, g, w, ctx, ub, dumping, planar ? &views : nullptr);
#endif
                break;
            } catch (const std::runtime_error &ex) {
                if (ub_fixed || ub <= 256 || !std::strstr(ex.what(), "would pass the card's memory")) throw;
                // the failed constructor may have changed weights in place already (the NVFP4 tile, XQ and Q8E layouts; the
                // Q6E copies free their planar ones): a retry on them read freed memory (530K, 2026-11-26: device lost) or
                // would lay a layout out twice, so everything is loaded again (~3-4 s) before the smaller step
                d.release_to(mw);
                w = Weights();
                views.clear();
                std::fprintf(stderr, "[ink] steps of %d tokens do not fit beside %d positions: %d (weights loaded again)\n", ub, ctx, ub / 2);
                load();
                ub /= 2;
            }
        }
        d.hold = 0;
        Engine &e = *ep;
        // every kernel program loaded now (INK_PRELOAD=0: each on its first launch, as before). The runtime otherwise
        // loads them inside the first prompt step: the card waited 145 ms before the first attention-input product and
        // 25 ms after the first embedding copy (INK_PROF_GAPS). 2026-11-25, card 2: 0.2 s at load, 3K prompt 3.23 -> 3.06 s
        // (968 -> 1,021 tok/s), same values; card memory the same, host peak +53 MB
        if (!std::getenv("INK_PRELOAD") || std::atoi(std::getenv("INK_PRELOAD"))) {
            const double tp = now_s();
            auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev});
            std::fprintf(stderr, "[ink] kernel programs loaded in %.3f s (%zu kernels)\n", now_s() - tp, kb.get_kernel_ids().size());
        }
        std::fprintf(stderr, "[ink] context %d positions, steps of %d tokens, card memory in use %.2f of %.2f GiB (score rows %d; driver: %.2f GiB free)\n",
                     ctx, ub, d.allocated / 1073741824.0, d.total_mem() / 1073741824.0, e.prow, d.free_mem() / 1073741824.0);
#ifndef INK_WIDE_MULTI
        if (tp2_on) {
            const double t_tp = now_s();
            w_tp_peers.resize((size_t)(tp_world - 1));
            views_tp_peers.resize((size_t)(tp_world - 1));
            ep_tp_peers.resize((size_t)(tp_world - 1));
            const bool preload_on = !std::getenv("INK_PRELOAD") || std::atoi(std::getenv("INK_PRELOAD"));
            // Sequential peer setup on main thread (parallel setup on ephemeral threads regressed TP=4 M=1 decode
            // by +0.46 ms due to Level-Zero per-thread command-list/context affinity; logged in DO-NOT-REPEAT.md).
            for (int r = 1; r < tp_world; ++r) {
                Device &dr_p = *d_tp_peers[r - 1];
                const bool peer_verbose = (tp_world == 2);
                w_tp_peers[r - 1].upload(dr_p, g, peer_verbose,
                    [q6skip, host_t](const Tensor &t) { return dec_target(t) || (q6skip && q6k_target(t)) || host_t(t); },
                    tp_slices[r]);
                views_tp_peers[r - 1] = planarize(dr_p, g, w_tp_peers[r - 1], peer_verbose, host_t, tp_slices[r]);
                ep_tp_peers[r - 1] = std::make_unique<Engine>(dr_p, g, w_tp_peers[r - 1], ctx, e.T, false,
                                                              &views_tp_peers[r - 1], 0, -1, r, tp_cut, tp_world);
                if (preload_on) {
                    auto kbp = sycl::get_kernel_bundle<sycl::bundle_state::executable>(dr_p.ctx, {dr_p.dev});
                    (void)kbp;
                }
                tp2m::sync_queue(dr_p, tp_async[r].get());
            }
            tp2_br = std::make_unique<tp2m::Bridge>();
            tp2_br->init(e.m.hp.n_embd, e.m.hp.vocab_padded / tp_world, tp_cut, tp_world);
            Engine *peer_ptrs[tp2m::TP_MAX]{};
            for (int r = 1; r < tp_world; ++r) {
                ep_tp_peers[r - 1]->tp2_attach(r, tp2_br.get(), nullptr, 0, std::move(tp_async[r]));
                peer_ptrs[r - 1] = ep_tp_peers[r - 1].get();
            }
            e.tp2_attach(0, tp2_br.get(), peer_ptrs, tp_world - 1, std::move(tp_async[0]));
            std::fprintf(stderr, "[tp%d] attached in %.3f s: card %d (rank 0, %.2f GiB, vocab=%d)",
                         tp_world, now_s() - t_tp, d.index, d.allocated / 1073741824.0, e.tp2_out_valid);
            for (int r = 1; r < tp_world; ++r)
                std::fprintf(stderr, " + card %d (rank %d, %.2f GiB, vocab=%d)",
                             d_tp_peers[r - 1]->index, r, d_tp_peers[r - 1]->allocated / 1073741824.0,
                             ep_tp_peers[r - 1]->tp2_out_valid);
            if (e.tp2_nff_split) {
                std::fprintf(stderr, "; n_ff-split (%d", e.tp2_nff_local);
                for (int r = 1; r < tp_world; ++r)
                    std::fprintf(stderr, "+%d", ep_tp_peers[r - 1]->tp2_nff_local);
                std::fprintf(stderr, ", %d experts/card)\n", e.tp2_ne_local);
            } else {
                std::fprintf(stderr, "; %d experts/card\n", e.tp2_ne_local);
            }
        }
#endif
#ifdef INK_WIDE_MULTI
        if (multi_seqs) {
            const int shown_ring = e.ring9_active ? swa9::RING : e.ring_w;
            const size_t descriptors = (size_t)e.m.hp.n_app * e.seqs.size(); // live rows; exclude ring9's appended slot table
            std::fprintf(stderr, "[multi] slots %d, ring %d, dec_rows %d, dec_cap %zu, descriptors %zu, argmax rows %zu\n",
                         (int)e.seqs.size(), shown_ring, e.dec_rows, e.dec_cap, descriptors,
                         std::max((size_t)Engine::SB_MAX, e.seqs.size()));
        }
#endif
        // INK_BENCH_REAL=1 with INK_BENCH_STEP: the steps take the prompt's last 8 tokens (fed without them), each repeat
        // at the same positions: consecutive real tokens choose their experts as in a check of guesses
        const bool bench_real = std::getenv("INK_BENCH_STEP") && std::getenv("INK_BENCH_REAL") && std::atoi(std::getenv("INK_BENCH_REAL"));
        std::vector<int32_t> tail;
        if (bench_real) {
            if (tok.size() < 16) throw std::runtime_error("INK_BENCH_REAL needs a prompt of at least 16 tokens");
            tail.assign(tok.end() - 8, tok.end());
            tok.resize(tok.size() - 8);
        }
        // INK_DRAFT=<dspark or dflash2 gguf>: auto-detects DFlash2 vs DSpark from GGUF metadata (reads every step's rows)
        std::unique_ptr<AnyDrafter> dr;
        if (const char *dp = std::getenv("INK_DRAFT")) {
#ifndef INK_WIDE_MULTI
            if (e.cap < DFlash2Drafter::B && is_dflash2_file(dp)) {
                std::fprintf(stderr, "[ink] DFlash2 drafter skipped (ctx=%d < block_size=%d); running plain\n", e.cap,
                             DFlash2Drafter::B);
            } else
#endif
            {
                const double tl = now_s();
                dr = std::make_unique<AnyDrafter>(e, dp, &tok);
                // a split: the engines before this card's carry the drafter's feature rows of their applications along
                for (auto &c : chain) c->extra_rows = {e.feat_vis[0], e.feat_vis[1], e.feat_vis[2]};
                std::fprintf(stderr, "[ink] %s drafter loaded in %.2f s, card memory in use %.2f GiB\n", dr->kind_name(),
                             now_s() - tl, d.allocated / 1073741824.0);
            }
        }
        // INK_SHARD_COPY (below, after the prompt) and its switches are checked here, before the prompt is read and before
        // the lookup thread starts: a malformed value stops the run at once (the layout itself is chosen at the prompt's
        // context, after it)
        int shard_copy_s = 0;
        if (const char *sh = std::getenv("INK_SHARD_COPY")) {
            shard_copy_s = (int)ink::shard_parse_int("INK_SHARD_COPY", sh, 0, INT_MAX);
            if (shard_copy_s > 0) {
                if ((std::getenv("INK_SERVE") && std::atoi(std::getenv("INK_SERVE"))) || std::getenv("INK_SEQS"))
                    throw std::runtime_error("INK_SHARD_COPY: not with serving (INK_SHARD_SERVE) or sequences");
                (void)ink::shard_env((int)e.chain_engines().size(), true);
            }
        }
        // the lookup index of the prompt (INK_SPEC_LOOKUP below) is built on a host thread while the card reads the prompt
        NgramIndex ngi;
        std::thread ngt;
        // (joined on every way out of this scope, a throw included: a joinable std::thread destroyed while an exception
        // unwinds calls std::terminate, and the thread reads ngi and tok)
        struct JoinAtExit {
            std::thread &t;
            ~JoinAtExit() { if (t.joinable()) t.join(); }
        } ngt_join{ngt};
        if (std::getenv("INK_SPEC") && std::atoi(std::getenv("INK_SPEC")) > 0 &&
            (!std::getenv("INK_SPEC_LOOKUP") || std::atoi(std::getenv("INK_SPEC_LOOKUP"))))
            ngt = std::thread([&] { ngi.extend(tok, (int)tok.size() + 1); });
        // INK_LOAD_CACHE=<file>: start from a prompt saved by INK_SAVE_CACHE (src/cache_file.hpp); this run's prompt must
        // start with the file's, and only the rest is read. INK_SAVE_CACHE=<file>: save the state after the prompt
        // the model file's size, with the top bit set for the matrix-engine experts' arithmetic (INK_XMX, baseline v5) and bit
        // 62 for the dense matrices' (INK_XMX_DENSE, baseline v6), bit 61 for the Q6_K ones' (INK_XMX_Q6, baseline v7; all on
        // by default), bit 60 for layers 20-23's experts' (INK_XMX_Q): a
        // file saved with the other arithmetic is refused ("saved by another model or engine"), as its continuation would
        // not equal a fresh read
        const uint64_t model_id = (uint64_t)std::filesystem::file_size(argv[1]) | (e.xmx ? 1ull << 63 : 0) | (e.xdense ? 1ull << 62 : 0) | (e.xq6 ? 1ull << 61 : 0) |
                                  (e.xq ? 1ull << 60 : 0);
        size_t loaded = 0;
        const bool serve = std::getenv("INK_SERVE") && std::atoi(std::getenv("INK_SERVE"));
#ifdef INK_WIDE_MULTI
        if (multi_seqs) return multi_protocol(e, d, n_gen);
#endif
        if (const char *lc = std::getenv("INK_LOAD_CACHE"); lc && !serve) {
            const double tl = now_s();
            size_t fb = 0;
            loaded = load_cache(lc, e, dr.get(), tok, model_id, &fb);
            const double dt = now_s() - tl;
            std::fprintf(stderr, "[ink] cache: %zu positions loaded from %s in %.3f s (%.2f GB/s)\n", loaded, lc, dt, fb / dt / 1e9);
        }
        double t0 = now_s();
        if (loaded < tok.size()) e.feed(std::vector<int32_t>(tok.begin() + (long)loaded, tok.end()));
#ifndef INK_WIDE_MULTI
        if (tp2_on) e.tp2_sync();
        else d.q.wait(); // (feed returns once its launches are queued; the prompt's time ends when the card is done)
#else
        d.q.wait(); // (feed returns once its launches are queued; the prompt's time ends when the card is done)
#endif
        double t1 = now_s();
        // INK_SHARD=<S> (two engines, INK_SPLIT=<cut>): after the prompt, each engine also holds positions 0 .. S - 1 of the
        // other one's full-context applications and folds them for its writing steps (Engine::shard_start; the same values)
        if (const char *sh = std::getenv("INK_SHARD"); sh && std::atoi(sh) > 0) {
            if (serve || std::getenv("INK_TURNS") || std::getenv("INK_SEQS") || std::getenv("INK_SAVE_CACHE"))
                throw std::runtime_error("INK_SHARD: a prompt and its answer only (no serving, turns, sequences or saves yet)");
            const double ts = now_s();
            e.shard_start(std::atoi(sh));
            std::fprintf(stderr, "[ink] shard: positions 0-%d of each full-context application moved to the other engine in %.3f s\n",
                         std::atoi(sh) - 1, now_s() - ts);
            t0 += now_s() - ts; t1 += now_s() - ts;
        }
        // INK_SHARD_COPY=<s> (any number of engines): copies of each engine's oldest positions on the others
        // (Engine::shard_copy_start; nothing moves, the same values), in slices of whole 16,384-position groups:
        // INK_SHARD_BAL=1 (default) balanced over all the engines at this context (s only asks for sharing), 2 the same
        // with the extra groups on the last partners, 0 slices of s on each other engine (as before 2026-11-28);
        // INK_SHARD_PARTNERS=<k> balanced over the owner and k partners only; INK_SHARD_SPLIT=<l0,l1,...> the given
        // partner lengths in ring order (a screen of other layouts; Engine::shard_copy_plan). Every switch is checked
        // whole (src/shard_plan.hpp shard_env): a malformed, empty or out-of-range value stops the run, and so does a
        // layout with nothing to copy (e.g. INK_SHARD_PARTNERS=0): a shared arm never runs unshared
        if (shard_copy_s > 0) { // (checked before the prompt, above)
            const double ts = now_s();
            const ink::ShardPlan pl = e.shard_copy_plan(shard_copy_s, true);
            if (pl.len.empty()) throw std::runtime_error("INK_SHARD_COPY: nothing to share (" + pl.mode + ")");
            e.shard_copy_start(pl.len, pl.mode);
            std::fprintf(stderr, "[ink] shard: positions 0-%d of each full-context application copied to the other engines (%zu: %s) in %.3f s\n",
                         e.shard_S - 1, e.shard_ring.size(), e.shard_layout().c_str(), now_s() - ts);
            t0 += now_s() - ts; t1 += now_s() - ts;
        }
        if (const char *sc = std::getenv("INK_SAVE_CACHE")) {
            const double ts = now_s();
            const size_t fb = save_cache(sc, e, dr.get(), tok, model_id);
            const double dt = now_s() - ts;
            std::fprintf(stderr, "[ink] cache: %zu positions saved to %s in %.3f s (%.2f GB/s)\n", tok.size(), sc, dt, fb / dt / 1e9);
            t0 += now_s() - ts; t1 += now_s() - ts; // (the save is in neither the prompt's time nor the writing's)
        }
        if (ngt.joinable()) ngt.join(); // (every path past here; an index of 471K tokens takes ~0.2 s, the prompt minutes)
        if (const char *sp = std::getenv("INK_SAVE_LOGITS")) { // the prompt's last logits row, F32
            std::ofstream o(sp, std::ios::binary);
            const int V = e.m.hp.vocab;
            o.write((const char *)(e.logits.data() + e.logits.size() - V), (std::streamsize)V * 4);
        }
        e.prof.collect(); // the prompt
        if (e.prof.on && std::getenv("INK_PROF_PROMPT")) { std::fprintf(stderr, "[prof] the prompt:\n"); e.prof.report(stderr); }
        e.prof.rows.clear(); e.prof.busy_ms = e.prof.span_ms = 0; e.prof.steps = 0;
        if (const char *bs = std::getenv("INK_BENCH_STEP")) { // time steps of k tokens after the prompt: "k1,k2,..."
            e.host_logits = false;
            std::string list = bs;
            size_t p0 = 0;
            while (p0 < list.size()) {
                size_t p1 = list.find(',', p0);
                if (p1 == std::string::npos) p1 = list.size();
                int k = std::atoi(list.substr(p0, p1 - p0).c_str());
                p0 = p1 + 1;
                std::vector<int32_t> tk(k, tok.back());
                if (bench_real) {
                    if (k > 8) throw std::runtime_error("INK_BENCH_REAL: steps of at most 8 tokens");
                    tk.assign(tail.begin(), tail.begin() + k);
                }
                const int reps = 6, base = e.n_past;
                e.step(tk.data(), k);
#ifndef INK_WIDE_MULTI
                if (tp2_on) e.tp2_sync();
                else d.q.wait(); // warm
#else
                d.q.wait(); // warm
#endif
                if (bench_real) {
                    e.n_past = base;
#ifndef INK_WIDE_MULTI
                    if (tp2_on) for (auto &pe : ep_tp_peers) pe->n_past = base;
#endif
                }
                e.prof.collect(); e.prof.rows.clear(); e.prof.busy_ms = e.prof.span_ms = 0; e.prof.steps = 0;
                double a0 = now_s(), host = 0;
                for (int r = 0; r < reps; ++r) {
                    const double h0 = now_s();
                    e.step(tk.data(), k);
                    host += now_s() - h0; // the host's time to submit the step's launches
#ifndef INK_WIDE_MULTI
                    if (tp2_on) e.tp2_sync();
                    else d.q.wait();
#else
                    d.q.wait();
#endif
                    e.prof.collect();
                    if (bench_real) {
                        e.n_past = base;
#ifndef INK_WIDE_MULTI
                        if (tp2_on) for (auto &pe : ep_tp_peers) pe->n_past = base;
#endif
                    }
                }
                double ms = (now_s() - a0) / reps * 1e3;
                std::fprintf(stderr, "[bench] step of %d tokens: %.2f ms (%.2f ms per token), at position %d; host submits in %.2f ms\n", k, ms,
                             ms / k, e.n_past, host / reps * 1e3);
                if (e.prof.on) { e.prof.report(stderr); e.prof.rows.clear(); e.prof.busy_ms = e.prof.span_ms = 0; e.prof.steps = 0; }
            }
            return 0;
        }
        std::vector<int32_t> conv = tok; // the conversation so far: every token fed, then each answer
        const int n_gen0 = n_gen;
        size_t fed_n = tok.size() - loaded;
        // INK_SERVE=1: requests on stdin, answers on stdout (the DeepSeek server's protocol; /home/steve/inkling-serve)
        //   in  G <id> <max_new> <nstop> <stop ids...> <n> <ids...>   the whole conversation so far as token ids
        //   in  S <id>                                               stop that request after the current round
        //   in  W <id> <file>                                        save the conversation read so far (src/cache_file.hpp)
        //   in  Q (or end of input)                                  quit
        //   out @@READY <context>; @@P <id> <read> <secs>; @@T <id> <tok>...; @@R <id> (a new conversation);
        //       @@D <id> <eos|max|stop> <read> <gen> <read_s> <gen_s> <rounds> <guessed> <kept> <context>;
        //       @@E <id> <reason> (refused, the state unchanged); @@W <id> <bytes> <secs>
        // The engine keeps the conversation it has read (the answer's last token is decided, not read). A request that
        // extends what was read is read from there; any other is a new conversation: the cache starts over, from the
        // longest saved prompt in INK_SERVE_CACHES=<dir> (*.inkc) that the request starts with, if any (a long document
        // loads in seconds instead of being read again). Stop tokens: the end token (the only one the engine stops at).
        // INK_LOAD_CACHE=<file> with INK_SERVE: start holding that saved prompt.
        std::string ibuf, rid;
        bool in_eof = false, stop_req = false;
        std::deque<std::string> lines;
        auto pump = [&](int ms) { // input bytes into lines; waits up to ms (-1: until something arrives)
            for (;;) {
                const size_t nl = ibuf.find('\n');
                if (nl != std::string::npos) { lines.push_back(ibuf.substr(0, nl)); ibuf.erase(0, nl + 1); continue; }
                if (in_eof) return;
                pollfd pf{0, POLLIN, 0};
                const int r = poll(&pf, 1, ms);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) return;
                char b[65536];
                const ssize_t n = read(0, b, sizeof b);
                if (n <= 0) { in_eof = true; continue; }
                ibuf.append(b, (size_t)n);
                ms = 0;
            }
        };
        auto sout = [](const std::string &l) { std::fputs(l.c_str(), stdout); std::fputc('\n', stdout); std::fflush(stdout); };
        auto poll_stop = [&]() -> bool { // "S <rid>" among the lines that arrived (others stay queued)
            pump(0);
            for (auto it = lines.begin(); it != lines.end();) {
                std::istringstream is(*it);
                std::string c, id;
                is >> c >> id;
                if (c == "S" && id == rid) { stop_req = true; it = lines.erase(it); } else ++it;
            }
            return stop_req;
        };
        int pend_row = 0; // the logits row of the last decided token (W saves it)
        // INK_SAMPLE="<temperature> <top_p> <top_k> <min_p> <seed>" (runs outside serving): sample instead of choosing the
        // most likely token (ops::sample_rows; the same text with or without guessing)
        if (const char *sv = std::getenv("INK_SAMPLE"); sv && !serve) {
            std::istringstream ss(sv);
            unsigned long long sd = 0;
            ss >> e.samp.T >> e.samp.topp >> e.samp.topk >> e.samp.minp >> sd;
            if (!ss) throw std::runtime_error("INK_SAMPLE: <temperature> <top_p> <top_k> <min_p> <seed>");
            e.samp_seed = sd;
        }
        std::string samp_id; // the request id of the last P line (sampling settings), and those settings
        ops::SampleArgs samp_next;
        unsigned long long samp_seed_next = 0;
        long req_rounds = 0, req_guessed = 0, req_kept = 0;
        auto emit = [&](const std::vector<int> &o, size_t from) {
            if (!serve || from >= o.size()) return;
            std::string l = "@@T " + rid;
            for (size_t i = from; i < o.size(); ++i) l += " " + std::to_string(o[i]);
            sout(l);
        };
        // serving: a copy of the state at each request's start (src/snapshot.hpp), when it fits on the card
        // snap: at the start of the last request's last message; snapb (when a second copy fits): at the start of the
        // conversation's first message after the system messages, so a new conversation with the same system prompt
        // (and tools and effort) or another question after the same document continues from there
#ifndef INK_WIDE_MULTI
        const bool serve_snap = !tp2_on && live_env_flag("INK_SERVE_SNAP", true);
#else
        const bool serve_snap = live_env_flag("INK_SERVE_SNAP", true);
#endif
        Snapshot snap, snapb;
        if (serve && serve_snap && e.seqs.size() == 1) snap.init(e, dr.get()); // (several sequences: no copies)
        if (serve && snap.ok) snapb.init(e, dr.get());
        // INK_VISION=<mmproj.gguf>: the image encoder (src/vision.hpp), when it fits after the copies
        Vision vis(e);
        if (const char *vp = std::getenv("INK_VISION")) vis.init(vp);
        // INK_SEQS_TEST=<n>: several conversations in shared steps (Engine::step_rows) against each alone. INK_SEQS_PROMPTS
        // = token files, comma-separated, one per sequence (INK_SEQS of them); sequence s writes n - s * n / (2 * count)
        // tokens (so the shared steps shrink from all rows to one). Each prompt alone first (plain greedy writing), then
        // all prompts read on their own sequences and written together, the rows in turn in forward and reverse order.
        // Prints per sequence whether the ids and the logits row of every step are bit-identical, and the speeds
        if (const char *stv = std::getenv("INK_SEQS_TEST")) {
            const int ng = std::atoi(stv);
            std::vector<std::vector<int32_t>> pp;
            {
                std::string all = std::getenv("INK_SEQS_PROMPTS") ? std::getenv("INK_SEQS_PROMPTS") : "", f;
                std::istringstream ls(all);
                while (std::getline(ls, f, ',')) {
                    std::ifstream in(f);
                    if (!in) throw std::runtime_error("INK_SEQS_PROMPTS: cannot read " + f);
                    std::vector<int32_t> t;
                    for (long v; in >> v;) t.push_back((int32_t)v);
                    pp.push_back(t);
                }
            }
            const int ns = (int)pp.size();
            if (ns < 1 || ns != (int)e.seqs.size()) throw std::runtime_error("INK_SEQS_TEST: INK_SEQS must equal the number of prompts");
            const int V = e.m.hp.vocab, VP = e.m.hp.vocab_padded;
            std::vector<int> want(ns);
            const bool same_n = std::getenv("INK_SEQS_SAME") && std::atoi(std::getenv("INK_SEQS_SAME")); // every sequence n tokens
            for (int s = 0; s < ns; ++s) want[s] = same_n ? ng : std::max(1, ng - s * ng / (2 * ns));
            std::vector<std::vector<int32_t>> ia(ns), ib(ns);
            std::vector<std::vector<float>> ra(ns), rb(ns);
            e.host_logits = false;
            double alone_s = 0;
            long alone_tok = 0;
            for (int s = 0; s < ns; ++s) {
                e.bind(s); e.reset(); e.all_logits = false;
                e.feed(pp[s]);
                d.q.wait();
                const double t0 = now_s();
                for (int i = 0; i < want[s]; ++i) {
                    ra[s].resize((size_t)(i + 1) * V);
                    d.get(ra[s].data() + (size_t)i * V, e.lg + (size_t)(e.n_logit_rows - 1) * VP, V);
                    ia[s].push_back(e.next_token());
                    if (i + 1 < want[s]) e.step_next();
                }
                d.q.wait();
                alone_s += now_s() - t0; alone_tok += want[s] - 1;
            }
            for (int s = 0; s < ns; ++s) {
                e.bind(s); e.reset(); e.all_logits = false;
                e.feed(pp[s]);
                d.q.wait();
                rb[s].resize(V);
                d.get(rb[s].data(), e.lg + (size_t)(e.n_logit_rows - 1) * VP, V);
                ib[s].push_back(e.next_token());
            }
            e.prof.collect(); e.prof.rows.clear(); e.prof.busy_ms = e.prof.span_ms = 0; e.prof.steps = 0; // (the shared steps only)
            const double t0 = now_s();
            long tok_b = 0, steps = 0;
#ifdef INK_WIDE_MULTI
            std::vector<long> by_rows(ns + 1);
#else
            std::vector<long> by_rows(Engine::SB_MAX + 1);
#endif
            for (;;) {
                std::vector<int> rs;
                std::vector<int32_t> tk;
                for (int k = 0; k < ns; ++k) {
                    const int s = steps % 2 ? ns - 1 - k : k;
                    if ((int)ib[s].size() < want[s]) { rs.push_back(s); tk.push_back(ib[s].back()); }
                }
                if (rs.empty()) break;
                const int n = (int)rs.size();
                e.step_rows(tk.data(), rs.data(), n);
                d.q.wait();
                for (int t = 0; t < n; ++t) {
                    std::vector<float> &r = rb[rs[t]];
                    r.resize(r.size() + V);
                    d.get(r.data() + r.size() - V, e.lg + (size_t)t * VP, V);
                }
                std::vector<int32_t> nx(n);
                e.next_rows(rs.data(), n, nx.data());
                for (int t = 0; t < n; ++t) ib[rs[t]].push_back(nx[t]);
                tok_b += n; ++steps; ++by_rows[n];
                if (e.prof.on) e.prof.collect();
            }
            const double tb = now_s() - t0;
            bool all = true;
            for (int s = 0; s < ns; ++s) {
                int same = 0;
                while (same < want[s] && ia[s][same] == ib[s][same]) ++same;
                int rsame = 0;
                while (rsame < want[s] && std::memcmp(ra[s].data() + (size_t)rsame * V, rb[s].data() + (size_t)rsame * V, sizeof(float) * V) == 0) ++rsame;
                const bool ok = same == want[s] && rsame == want[s];
                all &= ok;
                std::fprintf(stderr, "[seqs] sequence %d (prompt %zu tokens, %d written): ids %s (%d of %d), logits rows %s (%d of %d)\n", s,
                             pp[s].size(), want[s], same == want[s] ? "identical" : "DIFFER", same, want[s], rsame == want[s] ? "identical" : "DIFFER",
                             rsame, want[s]);
            }
            std::string hist;
#ifdef INK_WIDE_MULTI
            for (int k = 1; k <= ns; ++k) if (by_rows[k]) hist += " " + std::to_string(k) + ":" + std::to_string(by_rows[k]);
#else
            for (int k = 1; k <= Engine::SB_MAX; ++k) if (by_rows[k]) hist += " " + std::to_string(k) + ":" + std::to_string(by_rows[k]);
#endif
            std::fprintf(stderr, "[seqs] alone %.1f tok/s (%ld tokens, %.3f s); together %.1f tok/s (%ld tokens in %ld steps, %.3f s; steps by rows%s)\n",
                         alone_tok / alone_s, alone_tok, alone_s, tok_b / tb, tok_b, steps, tb, hist.c_str());
            std::fprintf(stderr, "[seqs] %s\n", all ? "ALL IDENTICAL" : "DIFFERENCES");
            if (e.prof.on) { e.prof.collect(); e.prof.report(stderr); }
            return all ? 0 : 1;
        }
        // INK_IMAGE_TEST=<rgb file>:<width>:<height>:<out file>: encode one picture (8-bit RGB rows), save its rows
        // (rows x 2304 floats) and stop
        if (const char *it = std::getenv("INK_IMAGE_TEST")) {
            std::string a(it);
            const size_t c1 = a.find(':'), c2 = a.find(':', c1 + 1), c3 = a.find(':', c2 + 1);
            if (c1 == std::string::npos || c2 == std::string::npos || c3 == std::string::npos)
                throw std::runtime_error("INK_IMAGE_TEST=<rgb file>:<width>:<height>:<out file>");
            const int w = std::atoi(a.substr(c1 + 1, c2 - c1 - 1).c_str()), hh = std::atoi(a.substr(c2 + 1, c3 - c2 - 1).c_str());
            std::ifstream f(a.substr(0, c1), std::ios::binary);
            std::vector<uint8_t> rgb((size_t)w * hh * 3);
            if (!f.read((char *)rgb.data(), (std::streamsize)rgb.size())) throw std::runtime_error("INK_IMAGE_TEST: short rgb file");
            int M = 0;
            for (int rep = 0; rep < 3; ++rep) {
                std::vector<float> rows = vis.encode(rgb.data(), w, hh, M);
                std::fprintf(stderr, "[vision] %d x %d -> %d rows in %.3f s\n", w, hh, M, vis.last_s);
                if (rep == 0) {
                    std::ofstream o(a.substr(c3 + 1), std::ios::binary);
                    o.write((const char *)rows.data(), (std::streamsize)(rows.size() * sizeof(float)));
                }
            }
            if (e.prof.on) { e.prof.collect(); e.prof.report(stderr); }
            return 0;
        }
        const bool lk_serve = serve && std::getenv("INK_SPEC") && std::atoi(std::getenv("INK_SPEC")) > 0 &&
                              (!std::getenv("INK_SPEC_LOOKUP") || std::atoi(std::getenv("INK_SPEC_LOOKUP")));
        // INK_SHARD_SERVE (below): INK_SHARD_BAL / INK_SHARD_PARTNERS are checked here, once, before @@READY (a malformed
        // value stops the server before it announces it is ready); INK_SHARD_PARTNERS=0 turns sharing off, moved positions
        // included; INK_SHARD_SPLIT is not used when serving (logged), the [serve] copy lines name the layout actually chosen
        bool shard_serve = serve && std::getenv("INK_SHARD_SERVE") && std::atoi(std::getenv("INK_SHARD_SERVE")) && e.prev;
        if (shard_serve) {
            const ink::ShardEnv se = ink::shard_env((int)e.chain_engines().size(), false);
            if (se.split_ignored) std::fprintf(stderr, "[serve] INK_SHARD_SPLIT is ignored when serving (the %s layout is used)\n",
                                               se.bal == 0 ? "uniform" : se.bal == 2 ? "balanced, last" : "balanced");
            if (se.partners == 0) { std::fprintf(stderr, "[serve] shared caches off (INK_SHARD_PARTNERS=0)\n"); shard_serve = false; }
        }
        if (serve) {
            if (const char *lc = std::getenv("INK_LOAD_CACHE")) {
                const double tl = now_s();
                size_t fb = 0;
                std::vector<int32_t> ft;
                load_cache(lc, e, dr.get(), {}, model_id, &fb, &ft);
                conv = ft;
                std::fprintf(stderr, "[serve] holding %zu tokens from %s (%.3f s)\n", ft.size(), lc, now_s() - tl);
            }
            sout("@@READY " + std::to_string(e.cap));
#ifndef INK_WIDE_MULTI
            if (tp2_on) {
                if (tp_world == 4) {
                    sout("@@TP4 " + std::to_string(tp_cards[0]) + " " + std::to_string(tp_cards[1]) + " " +
                         std::to_string(tp_cards[2]) + " " + std::to_string(tp_cards[3]));
                } else {
                    sout("@@TP2 " + std::to_string(tp_cards[0]) + " " + std::to_string(tp_cards[1]));
                }
            }
#endif
#ifdef INK_WIDE_MULTI
            if (e.split_pipe_requested()) {
                if (!e.split_pipe_admitted()) throw std::runtime_error("serve: INK_SPLIT_PIPE topology is not admitted");
                sout("@@SPLIT_PIPE 1");
            }
#endif
        }
        // INK_SHARD_SERVE=1 (serving a split, INK_SPLIT=<cuts>): shared caches (the same values) for long answers. Once an
        // answer has INK_SHARD_AFTER (default 448) tokens and the context holds INK_SHARD_MIN (default 32,768, measured) positions or
        // more, each engine's oldest full-context positions are folded by the others while it folds the rest: copies of
        // whole 16,384-position groups balanced over all the engines (Engine::shard_copy_plan; INK_SHARD_BAL=0: n_past /
        // engines positions on each other engine, as before 2026-11-28; Engine::shard_copy_start), or with two engines and no room
        // for copies the oldest half moved (Engine::shard_start). They stay shared across turns: a read of up to
        // INK_SHARD_FEED (default 256) tokens goes in steps of dec_rows (any step size gives the same values); moved
        // positions go back first for a longer read or a save (Engine::shard_end; copies need nothing); a copy below
        // the shared positions drops or moves them back; a new conversation from position 0 drops them (Engine::reset)
        // INK_SHARD_MODE: copy (copies only), move (two engines, moved only) or auto (default: copies when they fit, which
        // also keeps them through long reads and saves; else moved with two engines). Copies are shared again, larger,
        // once the context has grown by half. The switches were checked before @@READY (shard_serve, above)
        const std::string shard_mode = std::getenv("INK_SHARD_MODE") ? std::getenv("INK_SHARD_MODE") : "auto";
        bool shard_copy_fits = shard_mode != "move";
        auto env_int = [](const char *k, int dv) { const char *v = std::getenv(k); return v ? std::atoi(v) : dv; };
        const int shard_min = env_int("INK_SHARD_MIN", 32768), shard_after = env_int("INK_SHARD_AFTER", 448),
                  shard_feed = env_int("INK_SHARD_FEED", 256);
        if (shard_serve) std::fprintf(stderr, "[serve] shared caches (%s) past %d positions, after %d answer tokens, reads of up to %d tokens shared\n",
                                      shard_mode.c_str(), shard_min, shard_after, shard_feed);
        auto shard_back = [&](const char *why) { // (moved positions only: copies need nothing)
            if (!e.shard_S || e.shard_copy) return;
            const double ts = now_s();
            const int S = e.shard_S;
            e.shard_end();
            std::fprintf(stderr, "[serve] shared positions 0-%d back on their own engines (%s) in %.3f s\n", S - 1, why, now_s() - ts);
        };
        std::string shard_skip; // (the last reason no copies were made, logged once while it stays the same)
        auto shard_try = [&] {
            if (!shard_serve || e.n_past < shard_min) return;
            if (e.shard_S && !(e.shard_copy && (long)e.n_past * 2 >= (long)e.shard_n0 * 3)) return;
            const int Q = 128 * fz::PVB, ext = e.m.hp.rel_extent, N = (int)e.chain_engines().size();
            if (shard_copy_fits) {
                int s = (e.n_past / N + Q / 2) / Q * Q;
                while (s >= Q && (long)(N - 1) * s + ext > e.n_past) s -= Q;
                const ink::ShardPlan pl = e.shard_copy_plan(s >= Q ? s : 0, false);
                const std::vector<int> &sl = pl.len;
                const int64_t cpos = ink::shard_sum(sl);
                if (e.shard_S && (cpos <= e.shard_S || e.shard_copy_room(cpos) >= 0)) return; // (not larger, or no room: the current ones stay)
                if (sl.empty() && pl.mode != shard_skip) {
                    std::fprintf(stderr, "[serve] no shared copies at context %d (%s)\n", e.n_past, pl.mode.c_str());
                    shard_skip = pl.mode;
                }
                if (!sl.empty()) {
                    const bool again = e.shard_S > 0;
                    if (again) e.shard_end();
                    const double ts = now_s();
                    try {
                        e.shard_copy_start(sl, pl.mode);
                        shard_skip.clear();
                        std::fprintf(stderr, "[serve] positions 0-%d of each full-context application copied to the other engines (%s)%s in %.3f s (context %d)\n",
                                     e.shard_S - 1, e.shard_layout().c_str(), again ? " again" : "", now_s() - ts, e.n_past);
                        return;
                    } catch (std::exception &ex) {
                        std::fprintf(stderr, "[serve] %s\n", ex.what());
                        shard_copy_fits = false;
                    }
                }
            }
            if (e.shard_S || shard_mode == "copy" || N != 2) return;
            int S = (e.n_past / 2 + Q / 2) / Q * Q;
            if (S + ext > e.n_past) S = (e.n_past - ext) / Q * Q;
            if (S < Q) return;
            const double ts = now_s();
            e.shard_start(S);
            std::fprintf(stderr, "[serve] positions 0-%d of each full-context application shared with the other engine in %.3f s (context %d)\n",
                         S - 1, now_s() - ts, e.n_past);
        };
        // a read: shared, in steps of dec_rows tokens
        auto feedx = [&](const std::vector<int32_t> &t) {
            if (!e.shard_S || t.size() > (size_t)shard_feed) { e.feed(t); return; } // (copies: long reads as usual)
            for (size_t p = 0; p < t.size(); p += (size_t)e.dec_rows) e.step(t.data() + p, (int)std::min<size_t>((size_t)e.dec_rows, t.size() - p));
        };
        const char *lib_dir = std::getenv("INK_SERVE_CACHES");
        // pictures (serving): V lines register a picture's rows under ids from Engine::XID0 + key (the server's 30-bit
        // hash of the picture), kept in host memory up to INK_VISION_HOST_MB (default 256) MiB; the least recently
        // used ones go first, never one registered since the last G line
        struct Pic { std::vector<float> rows; int M = 0, w = 0, h = 0; uint64_t used = 0; };
        std::map<uint32_t, Pic> pics;
        uint64_t pic_gen = 1;
        size_t pic_bytes = 0;
        const size_t pic_cap = (size_t)(std::getenv("INK_VISION_HOST_MB") ? std::atol(std::getenv("INK_VISION_HOST_MB")) : 256) << 20;
        constexpr uint32_t XSPAN = (1u << 30) - 1;
        auto pic_ids = [&](uint32_t key, int r) { return (int32_t)(Engine::XID0 + (int32_t)((key + (uint32_t)r) % XSPAN)); };
        std::function<bool(uint32_t)> pic_busy = [](uint32_t) { return false; }; // (a picture a request still has to read)
        auto handle_v = [&](std::istringstream &is, const std::string &id) {
            unsigned long key = 0;
            int w = 0, hh = 0;
            std::string path;
            is >> key >> w >> hh >> path;
            try {
                if (!is || w < 1 || hh < 1) throw std::runtime_error("bad-V-line");
                if (!vis.ok) throw std::runtime_error("no-image-encoder");
                const uint32_t k = (uint32_t)(key & ((1ul << 30) - 1));
                auto it = pics.find(k);
                char b[160];
                if (it != pics.end()) {
                    if (it->second.w != w || it->second.h != hh) throw std::runtime_error("image-id-collision");
                    it->second.used = pic_gen;
                    std::snprintf(b, sizeof b, "@@V %s %d 0.000 cached", id.c_str(), it->second.M);
                    sout(b);
                    return;
                }
                std::ifstream f(path, std::ios::binary);
                std::vector<uint8_t> rgb((size_t)w * hh * 3);
                if (!f.read((char *)rgb.data(), (std::streamsize)rgb.size())) throw std::runtime_error("short-rgb-file");
                Pic pc;
                pc.w = w; pc.h = hh; pc.used = pic_gen;
                pc.rows = vis.encode(rgb.data(), w, hh, pc.M);
                for (int r = 0; r < pc.M; ++r)
                    if (e.xrow.count(pic_ids(k, r))) throw std::runtime_error("image-id-collision");
                const size_t nb = pc.rows.size() * sizeof(float);
                while (pic_bytes + nb > pic_cap) { // least recently used first, never one of this request
                    auto lru = pics.end();
                    for (auto jt = pics.begin(); jt != pics.end(); ++jt)
                        if (jt->second.used < pic_gen && !pic_busy(jt->first) && (lru == pics.end() || jt->second.used < lru->second.used)) lru = jt;
                    if (lru == pics.end()) break;
                    for (int r = 0; r < lru->second.M; ++r) e.xrow.erase(pic_ids(lru->first, r));
                    pic_bytes -= lru->second.rows.size() * sizeof(float);
                    pics.erase(lru);
                }
                Pic &st = pics[k] = std::move(pc);
                for (int r = 0; r < st.M; ++r) e.xrow[pic_ids(k, r)] = st.rows.data() + (size_t)r * Vision::OUT;
                pic_bytes += nb;
                std::snprintf(b, sizeof b, "@@V %s %d %.3f", id.c_str(), st.M, vis.last_s);
                sout(b);
            } catch (std::exception &ex) { sout("@@E " + id + " image " + std::string(ex.what()).substr(0, 200)); }
        };
        // several conversations (INK_SEQS = n > 1): sequence s holds conversation s. "C <id> <s>" before a G line puts
        // that request on sequence s (default 0); a sequence takes one request at a time (else @@E <id> busy). A prompt
        // is read in steps of INK_SEQS_CHUNK tokens (default 512) while other sequences write, of the engine's step size
        // when none does; every writing sequence gets one token per shared step (Engine::step_rows: each row's values
        // are those of its sequence alone). No guessing, state copies, saved prompts or W lines here. Replies as above;
        // @@D's rounds = tokens written, guessed and kept 0
        if (serve && e.seqs.size() > 1) {
            const int ns = (int)e.seqs.size(), eos = e.m.hp.eos;
#ifdef INK_WIDE_MULTI
            // Wide serving defaults INK_SEQS_CHUNK to min(ubatch, 896) so prefill matches auto wide ubatch.
            const int chunk = std::getenv("INK_SEQS_CHUNK") ? std::max(16, std::atoi(std::getenv("INK_SEQS_CHUNK"))) : std::min(e.T, 896);
#else
            const int chunk = std::getenv("INK_SEQS_CHUNK") ? std::max(16, std::atoi(std::getenv("INK_SEQS_CHUNK"))) : 512;
#endif
            struct Job {
                std::string rid;
                std::vector<int32_t> ids, out;
                size_t at = 0, fed = 0; // the next prompt token to read; tokens this request reads
                int max_new = 0;
#ifdef INK_WIDE_MULTI
                uint64_t epoch = 0;
#endif
                double t0 = 0, t1 = 0;
                bool live = false, reading = true, stop = false;
            };
            std::vector<Job> jobs(ns);
            std::vector<std::vector<int32_t>> convs(ns);
            std::map<std::string, int> seq_of;
            std::map<std::string, std::pair<ops::SampleArgs, uint64_t>> samp_of;
            int rr = 0;
#ifdef INK_WIDE_MULTI
            uint64_t next_job_epoch = 0;
#endif
            pic_busy = [&](uint32_t k) {
                const int32_t first = pic_ids(k, 0);
                for (const Job &j : jobs)
                    if (j.live && j.reading && std::find(j.ids.begin() + (long)j.at, j.ids.end(), first) != j.ids.end()) return true;
                return false;
            };
            auto tok_line = [&](const Job &j, int32_t t) { sout("@@T " + j.rid + " " + std::to_string(t)); };
            auto finish = [&](int s, const char *why) {
                Job &j = jobs[s];
                const double t2 = now_s();
                if (j.reading) { j.t1 = t2; convs[s].assign(j.ids.begin(), j.ids.begin() + (long)j.at); } // (stopped while reading)
                else { convs[s] = j.ids; convs[s].insert(convs[s].end(), j.out.begin(), j.out.end()); }
                char b[256];
                std::snprintf(b, sizeof b, "@@D %s %s %zu %zu %.3f %.3f %zu 0 0 %d", j.rid.c_str(), why, j.fed, j.out.size(), j.t1 - j.t0,
                              t2 - j.t1, j.out.size(), e.seq_past(s) + (j.reading ? 0 : 1));
                sout(b);
                std::fprintf(stderr, "[serve] %s (sequence %d): read %zu tokens in %.3f s, answered %zu in %.3f s (%.2f tok/s), %s, context %d\n",
                             j.rid.c_str(), s, j.fed, j.t1 - j.t0, j.out.size(), t2 - j.t1, j.out.size() > 1 ? (j.out.size() - 1) / (t2 - j.t1) : 0.0,
                             why, e.seq_past(s) + (j.reading ? 0 : 1));
                j = Job{};
            };
#ifdef INK_WIDE_MULTI
            auto request_failed = [&](int s, const std::exception &ex, bool preserve_history = false) {
                Job &j = jobs[s];
                sout("@@E " + j.rid + " engine " + std::string(ex.what()).substr(0, 200));
                std::fprintf(stderr, "[serve] %s (sequence %d): recoverable engine failure: %s\n", j.rid.c_str(), s, ex.what());
                if (preserve_history) {
                    const int kept = e.seq_past(s);
                    if (kept > 0) {
                        std::vector<int32_t> prefix = j.ids;
                        prefix.insert(prefix.end(), j.out.begin(), j.out.end());
                        if (prefix.size() >= (size_t)kept) {
                            prefix.resize((size_t)kept);
                            convs[s] = std::move(prefix);
                        }
                    }
                } else {
                    convs[s].clear(); // only actually poisoned/executing slots discard their history
                }
                j = Job{};
            };
#endif
            bool quit = false;
            while (!quit) {
                bool busy = false;
                for (const Job &j : jobs) busy |= j.live;
                pump(busy ? 0 : -1);
#ifdef INK_WIDE_MULTI
                // EOF closes admission immediately, including with live jobs. Never turn buffered input into another
                // prefill/decode launch; accepted device work drains during engine/device destruction and exit wakes readers.
                if (in_eof) break;
#else
                if (!busy && lines.empty() && in_eof) break;
#endif
                while (!lines.empty() && !quit) {
                    const std::string ln = lines.front();
                    lines.pop_front();
                    std::istringstream is(ln);
                    std::string cmd, id;
                    is >> cmd >> id;
                    if (cmd == "Q") { quit = true; break; }
                    if (cmd.empty()) continue;
                    if (cmd == "S") { for (Job &j : jobs) if (j.live && j.rid == id) j.stop = true; continue; }
                    if (cmd == "C") {
                        int sq = -1;
                        is >> sq;
                        if (!is || sq < 0 || sq >= ns) sout("@@E " + id + " no-sequence");
                        else seq_of[id] = sq;
                        continue;
                    }
                    if (cmd == "V") { handle_v(is, id); continue; }
                    if (cmd == "P") {
                        ops::SampleArgs a;
                        unsigned long long sd = 0;
                        is >> a.T >> a.topp >> a.topk >> a.minp >> sd;
                        if (!is || !(a.T >= 0.0f && a.T <= 100.0f) || !(a.topp > 0.0f && a.topp <= 1.0f) || a.topk < 0 ||
                            !(a.minp >= 0.0f && a.minp < 1.0f)) { sout("@@E " + id + " bad-sampling"); continue; }
                        samp_of[id] = {a, (uint64_t)sd};
                        continue;
                    }
                    if (cmd == "W") { sout("@@E " + id + " unsupported-with-several-sequences"); continue; }
                    if (cmd != "G") { sout("@@E - unknown-command"); continue; }
                    long mx = 0, nstop = 0, n = 0;
                    is >> mx >> nstop;
                    for (long i = 0; i < nstop && is; ++i) { long v; is >> v; }
                    is >> n;
                    std::vector<int32_t> ids;
                    for (long i = 0; i < n && is; ++i) { long v; is >> v; ids.push_back((int32_t)v); }
                    const int sq = seq_of.count(id) ? seq_of[id] : 0;
                    seq_of.erase(id);
                    auto sp = samp_of.find(id);
                    const ops::SampleArgs sa = sp != samp_of.end() ? sp->second.first : ops::SampleArgs{};
                    const uint64_t sseed = sp != samp_of.end() ? sp->second.second : 0;
                    if (sp != samp_of.end()) samp_of.erase(sp);
                    bool bad = !is || (long)ids.size() != n || n < 1 || mx < 1;
                    for (int32_t v : ids) bad |= v < 0 || (v >= e.m.hp.vocab && !(v >= Engine::XID0 && e.xrow.count(v)));
                    if (bad) { sout("@@E " + id + " bad-request"); continue; }
                    if ((long)ids.size() + mx + 8 > e.cap) { sout("@@E " + id + " context " + std::to_string(e.cap)); continue; }
                    if (jobs[sq].live) { sout("@@E " + id + " busy"); continue; }
                    ++pic_gen;
                    Job &j = jobs[sq];
                    j = Job{};
                    j.live = true; j.rid = id; j.ids = ids; j.max_new = (int)mx; j.t0 = now_s();
#ifdef INK_WIDE_MULTI
                    j.epoch = ++next_job_epoch;
#endif
                    e.bind(sq);
                    e.samp = sa; e.samp_seed = sseed;
                    const size_t h = (size_t)e.n_past;
                    const bool ext = h > 0 && ids.size() > h && convs[sq].size() >= h && std::equal(convs[sq].begin(), convs[sq].begin() + (long)h, ids.begin());
                    if (!ext) {
                        if (h > 0 || !convs[sq].empty()) sout("@@R " + id);
                        e.reset();
                        convs[sq].clear();
                    }
                    j.at = (size_t)e.n_past;
                    j.fed = ids.size() - j.at;
                }
                if (quit) break;
                bool writers = false;
                for (const Job &j : jobs) writers |= j.live && !j.reading;
                int rd = -1; // reading: one piece of one sequence's prompt (in turn)
                for (int k = 0; k < ns && rd < 0; ++k) {
                    const int sq = (rr + k) % ns;
                    if (jobs[sq].live && jobs[sq].reading) rd = sq;
                }
                if (rd >= 0) {
                    rr = (rd + 1) % ns;
                    Job &j = jobs[rd];
                    if (j.stop) finish(rd, "stop");
                    else {
#ifdef INK_WIDE_MULTI
                        try {
#endif
                        e.bind(rd);
                        e.all_logits = false; e.host_logits = false;
                        const size_t n = std::min(j.ids.size() - j.at, (size_t)(writers ? std::min(chunk, e.T) : e.T));
                        e.step(j.ids.data() + j.at, (int)n);
                        j.at += n;
                        if (j.at == j.ids.size()) {
                            d.q.wait();
                            j.t1 = now_s();
                            char b[160];
                            std::snprintf(b, sizeof b, "@@P %s %zu %.3f", j.rid.c_str(), j.fed, j.t1 - j.t0);
                            sout(b);
                            j.reading = false;
                            const int32_t x = e.next_token();
                            j.out.push_back(x);
                            tok_line(j, x);
                            if (x == eos || (int)j.out.size() >= j.max_new || j.stop) finish(rd, x == eos ? "eos" : j.stop ? "stop" : "max");
                        }
#ifdef INK_WIDE_MULTI
                        } catch (std::exception &ex) {
                            request_failed(rd, ex); // report this G; do not let a poisoned slot terminate the worker
                        }
#endif
                    }
                }
                std::vector<int> wr; // writing: one token of every writing sequence
                std::vector<int32_t> tk;
                for (int sq = 0; sq < ns; ++sq) {
                    Job &j = jobs[sq];
                    if (!j.live || j.reading) continue;
                    if (j.stop) { finish(sq, "stop"); continue; }
                    wr.push_back(sq);
                    tk.push_back(j.out.back());
                }
                if (!wr.empty()) {
                    const int n = (int)wr.size();
#ifdef INK_WIDE_MULTI
                    if (rd < 0 && e.split_pipe_requested() && n > 16) {
                        if (!e.split_pipe_admitted()) throw std::runtime_error("serve: INK_SPLIT_PIPE topology is not admitted");
                        std::vector<Engine::SplitPipeRow> initial;
                        initial.reserve(wr.size());
                        for (int sq : wr) {
                            Job &j = jobs[sq];
                            auto &r = initial.emplace_back();
                            r.request = (uint64_t)j.epoch;
                            r.slot = sq;
                            r.slot_epoch = (uint64_t)j.epoch;
                            r.generation = (uint64_t)j.out.size();
                            r.input_id = j.out.back();
                            r.pre_position = e.seq_past(sq);
                            r.pre_cpar = e.seq_cpar(sq);
                            r.remaining_rounds = j.max_new - (int)j.out.size();
                        }
                        Engine::SplitPipeHooks hooks;
                        hooks.terminal = [&](const Engine::SplitPipeResult &result) {
                            std::vector<bool> terminal(result.rows.size());
                            for (size_t t = 0; t < result.rows.size(); ++t) {
                                const auto &r = result.rows[t];
                                if (r.slot < 0 || r.slot >= ns) throw std::runtime_error("serve: invalid pipeline slot");
                                Job &j = jobs[r.slot];
                                if (!j.live || j.reading || r.request != j.epoch || r.slot_epoch != j.epoch ||
                                    r.generation != j.out.size() || result.positions[t] != e.seq_past(r.slot))
                                    throw std::runtime_error("serve: stale pipeline completion");
                                terminal[t] = result.ids[t] == eos || j.out.size() + 1 >= (size_t)j.max_new || j.stop;
                                j.out.reserve(j.out.size() + 1);
                            }
                            return terminal;
                        };
                        hooks.publish = [&](const Engine::SplitPipeResult &result) {
                            for (size_t t = 0; t < result.rows.size(); ++t) {
                                const auto &r = result.rows[t];
                                Job &j = jobs[r.slot];
                                const int32_t x = result.ids[t];
                                j.out.push_back(x);
                                tok_line(j, x);
                                if (x == eos) finish(r.slot, "eos");
                                else if ((int)j.out.size() >= j.max_new) finish(r.slot, "max");
                                else if (j.stop) finish(r.slot, "stop");
                            }
                        };
                        hooks.drain = [&] {
                            pump(0);
                            for (size_t li = 0; li < lines.size();) {
                                std::istringstream is(lines[li]);
                                std::string command, id;
                                is >> command >> id;
                                if (command == "S") {
                                    bool found_live = false;
                                    for (Job &j : jobs) if (j.live && j.rid == id) { j.stop = true; found_live = true; }
                                    if (!found_live) {
                                        // G may still be deferred behind the active pipeline. Cancel that exact earlier
                                        // request rather than erasing its S before any Job exists to hold the stop bit.
                                        size_t deferred = li;
                                        for (size_t gi = 0; gi < li; ++gi) {
                                            std::istringstream gs(lines[gi]);
                                            std::string gcmd, gid;
                                            gs >> gcmd >> gid;
                                            if (gcmd == "G" && gid == id) { deferred = gi; break; }
                                        }
                                        if (deferred < li) {
                                            lines.erase(lines.begin() + (long)deferred);
                                            --li;
                                            // Its not-yet-consumed C/P configuration belongs to the cancelled G too.
                                            for (size_t ci = 0; ci < deferred;) {
                                                std::istringstream cs(lines[ci]);
                                                std::string ccmd, cid;
                                                cs >> ccmd >> cid;
                                                if ((ccmd == "C" || ccmd == "P") && cid == id) {
                                                    lines.erase(lines.begin() + (long)ci);
                                                    --deferred;
                                                    --li;
                                                } else ++ci;
                                            }
                                            seq_of.erase(id);
                                            samp_of.erase(id);
                                            sout("@@D " + id + " stop 0 0 0.000 0.000 0 0 0 0");
                                        }
                                    }
                                    lines.erase(lines.begin() + (long)li);
                                } else if (command == "Q") {
                                    quit = true;
                                    lines.erase(lines.begin() + (long)li);
                                } else ++li;
                            }
                            if (in_eof) quit = true;
                            int writers_left = 0;
                            bool readers = false;
                            for (const Job &j : jobs) if (j.live) {
                                if (j.reading) readers = true;
                                // Stopped accepted rows stay live until their already-launched tail drains, but are
                                // removed from admission now: 17 minus a just-retired/stopped row must not launch A1.
                                else if (!j.stop) ++writers_left;
                            }
                            return quit || readers || !lines.empty() || writers_left <= 16;
                        };
                        hooks.next = [&](int, const Engine::SplitPipeResult &result) {
                            std::vector<Engine::SplitPipeRow> next;
                            next.reserve(result.rows.size());
                            for (size_t t = 0; t < result.rows.size(); ++t) {
                                auto r = result.rows[t];
                                Job &j = jobs[r.slot];
                                if (!j.live) continue;
                                if (j.stop) { finish(r.slot, "stop"); continue; }
                                r.generation = (uint64_t)j.out.size();
                                r.input_id = j.out.back();
                                r.pre_position = result.positions[t];
                                r.pre_cpar ^= 1;
                                r.remaining_rounds = j.max_new - (int)j.out.size();
                                next.push_back(r);
                            }
                            return next;
                        };
                        hooks.poison = [&](const int *affected, int count, const std::exception &ex) {
                            for (int t = 0; t < count; ++t) {
                                const int sq = affected[t];
                                if (sq >= 0 && sq < ns && jobs[sq].live) {
                                    request_failed(sq, ex);
                                }
                            }
                        };
                        try {
                            e.split_pipe_run(std::move(initial), hooks);
                        } catch (std::exception &ex) {
                            // A pure preflight rejection submitted zero rows and poisoned zero slots. Fail those Gs
                            // without discarding their existing histories; once anything was submitted, poison() names
                            // exactly the unretired set and healthy completed siblings remain schedulable.
                            if (!e.split_pipe_submissions)
                                for (int sq : wr) if (jobs[sq].live) request_failed(sq, ex, true);
                            if (e.split_pipe_completion_failed) throw; // device completion unknown: retire this worker
                        }
                        continue;
                    }
#endif
#ifdef INK_WIDE_MULTI
                    std::vector<int32_t> nx(n);
                    try {
                        e.step_rows(tk.data(), wr.data(), n);
                        e.next_rows(wr.data(), n, nx.data());
                    } catch (std::exception &ex) {
                        // split_step_rows/next_rows poison only these participants; fail exactly their request set.
                        for (int s : wr) request_failed(s, ex);
                        continue;
                    }
#else
                    e.step_rows(tk.data(), wr.data(), n);
                    std::vector<int32_t> nx(n);
                    e.next_rows(wr.data(), n, nx.data());
#endif
                    for (int t = 0; t < n; ++t) {
                        Job &j = jobs[wr[t]];
                        j.out.push_back(nx[t]);
                        tok_line(j, nx[t]);
                        if (nx[t] == eos || (int)j.out.size() >= j.max_new) finish(wr[t], nx[t] == eos ? "eos" : "max");
                    }
                }
            }
            return 0;
        }
        for (int turn = 0;; ++turn) {
        if (serve) {
            std::vector<int32_t> ids;
            int max_new = 0;
            bool got = false, quit = false;
            for (std::string ln; !got && !quit;) {
                if (lines.empty()) pump(-1);
                if (lines.empty()) { if (in_eof) quit = true; continue; }
                ln = lines.front(); lines.pop_front();
                std::istringstream is(ln);
                std::string cmd, id;
                is >> cmd >> id;
                if (cmd == "Q") { quit = true; break; }
                if (cmd == "S" || cmd.empty()) continue;
                if (cmd == "W") {
#ifndef INK_WIDE_MULTI
                    if (tp2_on) {
                        sout("@@E " + id + (tp_world == 4 ? " save unsupported-with-INK_TP4" : " save unsupported-with-INK_TP2"));
                        continue;
                    }
#endif
                    std::string path;
                    is >> path;
                    try {
                        const double ts = now_s();
                        shard_back("a save");
                        const std::vector<int32_t> fed(conv.begin(), conv.begin() + e.n_past);
                        const size_t fb = save_cache(path, e, dr.get(), fed, model_id, pend_row);
                        char b[160];
                        std::snprintf(b, sizeof b, "@@W %s %zu %.3f", id.c_str(), fb, now_s() - ts);
                        sout(b);
                    } catch (std::exception &ex) { sout("@@E " + id + " save " + std::string(ex.what()).substr(0, 200)); }
                    continue;
                }
                if (cmd == "V") { handle_v(is, id); continue; } // V <id> <key> <width> <height> <rgb file>
                if (cmd == "P") { // P <id> <temperature> <top_p> <top_k> <min_p> <seed>: sampling for the G of that id
                    ops::SampleArgs a;
                    unsigned long long sd = 0;
                    is >> a.T >> a.topp >> a.topk >> a.minp >> sd;
                    if (!is || !(a.T >= 0.0f && a.T <= 100.0f) || !(a.topp > 0.0f && a.topp <= 1.0f) || a.topk < 0 ||
                        !(a.minp >= 0.0f && a.minp < 1.0f)) { sout("@@E " + id + " bad-sampling"); continue; }
                    samp_id = id; samp_next = a; samp_seed_next = sd;
                    continue;
                }
                if (cmd != "G") { sout("@@E - unknown-command"); continue; }
                long mx = 0, nstop = 0, n = 0;
                is >> mx >> nstop;
                for (long i = 0; i < nstop && is; ++i) { long v; is >> v; }
                is >> n;
                ids.clear();
                for (long i = 0; i < n && is; ++i) { long v; is >> v; ids.push_back((int32_t)v); }
                bool bad = !is || (long)ids.size() != n || n < 1 || mx < 1;
                for (int32_t v : ids) bad |= v < 0 || (v >= e.m.hp.vocab && !(v >= Engine::XID0 && e.xrow.count(v)));
                if (bad) { sout("@@E " + id + " bad-request"); continue; }
                if ((long)ids.size() + mx + 8 > e.cap) { sout("@@E " + id + " context " + std::to_string(e.cap)); continue; }
                rid = id; max_new = (int)mx; got = true;
                ++pic_gen;
                // sampling when a P line for this id came first, else the most likely token
                e.samp = samp_id == id ? samp_next : ops::SampleArgs{};
                e.samp_seed = samp_id == id ? samp_seed_next : 0;
                samp_id.clear();
            }
            if (!got) break;
            const size_t h = (size_t)e.n_past;
            const bool ext = h > 0 && ids.size() > h && std::equal(conv.begin(), conv.begin() + (long)h, ids.begin());
            bool restored = false;
            if (!ext) { // a new conversation: from the copy of a request's start (src/snapshot.hpp) when this one continues
                // from it, else from the longest saved prompt it starts with, else from position 0
                const double tz = now_s();
                std::string best;
                size_t best_n = 0;
                if (lib_dir) {
                    std::error_code ec;
                    const uint64_t want_dr = dr ? dr->cache_tag() : 0u;
                    for (const auto &f : std::filesystem::directory_iterator(lib_dir, ec)) {
                        if (f.path().extension() != ".inkc") continue;
                        try {
                            const size_t max_tok = ids.size() > 0 ? ids.size() - 1 : 0;
                            const std::vector<int32_t> ft = cache_tokens(f.path().string(), d.q, model_id, want_dr, max_tok);
                            if (ft.size() > best_n && ft.size() < ids.size() && std::equal(ft.begin(), ft.end(), ids.begin())) {
                                best = f.path().string(); best_n = ft.size();
                            }
                        } catch (std::exception &) {}
                    }
                }
                ngi = NgramIndex();
                // the copy unless a saved prompt holds 4,096 or more tokens past it (a load takes ~0.2-3 s, a copy ~ms)
                Snapshot *from = snap.fits(ids) ? &snap : (snapb.fits(ids) ? &snapb : nullptr);
                if (from && best_n < (size_t)from->pos + 4096) {
                    if (e.shard_S && from->pos < (int64_t)e.shard_S + e.m.hp.rel_extent) {
                        if (e.shard_copy) { e.shard_end(); std::fprintf(stderr, "[serve] shared copies dropped (a copy below them)\n"); }
                        else shard_back("a copy below them");
                    }
                    from->restore(e, dr.get());
                    d.q.wait();
                    conv = from->tok;
                    restored = true;
                    if (from == &snapb) snap.pos = -1; // (the positions past it are written again)
                    std::fprintf(stderr, "[serve] continuing from the %s copy at %ld tokens (%.3f s)\n",
                                 from == &snap ? "last-message" : "first-message", (long)from->pos, now_s() - tz);
                } else {
                    if (h > 0 || conv.size() > 0) sout("@@R " + rid);
                    snap.pos = -1;
                    snapb.pos = -1;
                    e.reset();
                    if (dr) dr->reset();
                    conv.clear();
                    if (!best.empty()) {
                        try {
                            std::vector<int32_t> ft;
                            load_cache(best, e, dr.get(), ids, model_id, nullptr, &ft);
                            conv = ft;
                            std::fprintf(stderr, "[serve] new conversation: %zu tokens loaded from %s in %.3f s\n", ft.size(), best.c_str(), now_s() - tz);
                        } catch (std::exception &ex) {
                            std::fprintf(stderr, "[serve] %s not loaded (%s): reading from position 0\n", best.c_str(), ex.what());
                            e.reset();
                            if (dr) dr->reset();
                        }
                    }
                }
            } else if (conv.size() > h && ids[h] != conv[h])
                ngi = NgramIndex(); // (n-grams through the old last token)
            if (e.shard_S && ids.size() - (size_t)e.n_past > (size_t)shard_feed)
                shard_back(("a read of " + std::to_string(ids.size() - (size_t)e.n_past) + " tokens").c_str());
            const std::vector<int32_t> rest(ids.begin() + e.n_past, ids.end());
            stop_req = false;
            n_gen = max_new;
            // the copy (src/snapshot.hpp) is taken at the start of the request's last message (<|message_user|>,
            // <|message_model|>, <|message_system|> or <|message_tool|>), so a regenerated answer, an edited last message
            // or another question after the same messages continues from it; the read goes in two parts around it
            // (steps of any size give the same values)
            size_t mark = (size_t)e.n_past;
            for (size_t i = ids.size(); i-- > (size_t)e.n_past + 1;)
                if (ids[i] >= 200000 && ids[i] <= 200003) { mark = i; break; }
            // the first message after the system messages (<|message_user|>, <|message_model|> or <|message_tool|>)
            size_t markb = ids.size();
            for (size_t i = 0; i < ids.size(); ++i)
                if (ids[i] == 200000 || ids[i] == 200001 || ids[i] == 200003) { markb = i; break; }
            t0 = now_s();
            bool took_b = false;
            if (snapb.ok && markb >= (size_t)e.n_past && markb <= mark && markb > 0) {
                if (markb > (size_t)e.n_past) feedx(std::vector<int32_t>(ids.begin() + e.n_past, ids.begin() + (long)markb));
                if (!(restored && (size_t)snapb.pos == markb)) snapb.take(e, dr.get(), ids);
                took_b = true;
            }
            if (mark > (size_t)e.n_past) feedx(std::vector<int32_t>(ids.begin() + e.n_past, ids.begin() + (long)mark));
            // the conversation's only message is the last one (a document and its question in one message): the
            // first-message copy holds its start, so the last-message copy goes before the prompt's last token instead,
            // when that message is long (1,024 tokens or more): a follow-up whose answer part differs from ours (an
            // answer cut at its length limit, the client's own text) or a regenerated answer then reads only the rest
            size_t at = mark;
            if (took_b && mark == markb) {
                at = ids.size() - 1 >= mark + 1024 ? ids.size() - 1 : mark;
                if (at > mark) feedx(std::vector<int32_t>(ids.begin() + (long)mark, ids.begin() + (long)at));
            }
            if (took_b && at == markb) snap.pos = -1; // (the same state: the first-message copy serves)
            else if (!(restored && (size_t)snap.pos == at)) snap.take(e, dr.get(), ids); // (queued before the next feed)
            feedx(std::vector<int32_t>(ids.begin() + (long)at, ids.end()));
            if (lk_serve) ngi.extend(ids, (int)ids.size()); // (on the host while the card reads)
#ifndef INK_WIDE_MULTI
            if (tp2_on) e.tp2_sync();
            else d.q.wait();
#else
            d.q.wait();
#endif
            t1 = now_s();
            pend_row = e.n_logit_rows - 1;
            conv = ids;
            fed_n = rest.size();
            {
                char b[160];
                std::snprintf(b, sizeof b, "@@P %s %zu %.3f", rid.c_str(), fed_n, t1 - t0);
                sout(b);
            }
            e.prof.collect(); e.prof.rows.clear(); e.prof.busy_ms = e.prof.span_ms = 0; e.prof.steps = 0;
        } else if (turn > 0) { // the previous answer's last token (chosen, not yet fed) and the next turn, as a prompt step
            std::vector<int32_t> tt(1, conv.back());
            tt.insert(tt.end(), turns[turn - 1].begin(), turns[turn - 1].end());
            n_gen = n_gen0;
            t0 = now_s();
            e.feed(tt);
#ifndef INK_WIDE_MULTI
            if (tp2_on) e.tp2_sync();
            else d.q.wait();
#else
            d.q.wait();
#endif
            t1 = now_s();
            conv.insert(conv.end(), turns[turn - 1].begin(), turns[turn - 1].end());
            fed_n = tt.size();
            e.prof.collect(); e.prof.rows.clear(); e.prof.busy_ms = e.prof.span_ms = 0; e.prof.steps = 0;
        }
        std::vector<int> out;
        // INK_HOST_ARGMAX=1: copy every step's logits to the host and choose there (the first version's loop)
        const bool host_argmax = std::getenv("INK_HOST_ARGMAX") && std::atoi(std::getenv("INK_HOST_ARGMAX"));
        e.host_logits = host_argmax;
        // INK_SAVE_GEN=<file>: every step's last logits row (the prompt's, then each generated token's), F32, appended
        std::ofstream gen_out;
        std::vector<float> gen_row;
        if (const char *gp = std::getenv("INK_SAVE_GEN")) {
            gen_out.open(gp, std::ios::binary);
            gen_row.resize(e.m.hp.vocab);
#ifndef INK_WIDE_MULTI
            if (tp2_on) e.tp2_full_logits = true;
#endif
        }
        // INK_SPEC=<k> (1-7): guess up to k tokens by prompt lookup (the most recent earlier occurrence of the last
        // INK_SPEC_MAXN .. INK_SPEC_MINN tokens of the text so far; the tokens that followed it) and check them in one
        // step with the chosen token (Engine::check / accept). The text is the one-token text: each row's scores are
        // bit-identical to a one-token step's.
        const int spec = std::getenv("INK_SPEC") ? std::atoi(std::getenv("INK_SPEC")) : 0;
        if (spec > 0 && !host_argmax && n_gen > 0) {
            if (spec > Engine::SB_MAX - 1) throw std::runtime_error("INK_SPEC: at most " + std::to_string(Engine::SB_MAX - 1));
            const int maxn = std::getenv("INK_SPEC_MAXN") ? std::atoi(std::getenv("INK_SPEC_MAXN")) : 4;
            const int minn = std::getenv("INK_SPEC_MINN") ? std::atoi(std::getenv("INK_SPEC_MINN")) : 2;
            std::vector<int32_t> hist = conv; // the conversation, then every chosen token
            auto save_rows = [&](int nrows) {
                for (int r = 0; r < nrows; ++r) {
#ifndef INK_WIDE_MULTI
                    if (tp2_on) {
                        d.q.memcpy(gen_row.data(), e.lg + (size_t)r * e.m.hp.vocab_padded, sizeof(float) * gen_row.size());
                        e.tp2_sync();
                    } else
#endif
                    d.get(gen_row.data(), e.lg + (size_t)r * e.m.hp.vocab_padded, gen_row.size());
                    gen_out.write((const char *)gen_row.data(), (std::streamsize)gen_row.size() * 4);
                }
            };
            if (gen_out.is_open()) {
#ifndef INK_WIDE_MULTI
                if (tp2_on) {
                    d.q.memcpy(gen_row.data(), e.lg + (size_t)(e.n_logit_rows - 1) * e.m.hp.vocab_padded, sizeof(float) * gen_row.size());
                    e.tp2_sync();
                } else
#endif
                { d.q.wait(); d.get(gen_row.data(), e.lg + (size_t)(e.n_logit_rows - 1) * e.m.hp.vocab_padded, gen_row.size()); }
                gen_out.write((const char *)gen_row.data(), (std::streamsize)gen_row.size() * 4);
            }
            int x = e.next_token();
            const int32_t *xdev = e.ids; // the last chosen token on the card (the drafter's anchor)
            out.push_back(x); hist.push_back(x);
            emit(out, 0);
            long checks = 0, plain = 0, guessed = 0, kept = 0;
            // INK_SPEC_ADAPT (default 1 with the drafter): draft INK_SPEC guesses, then check the count k (0..INK_SPEC)
            // with the most expected tokens per ms: keep chance of guess j from the drafter's probability (tenths;
            // measured 2026-11-23 on code, haiku and a 3K prompt: 0.9+ kept 283 of 304, 0.8+ 35 of 57, ...), step costs
            // INK_SPEC_COST (ms, steps of 1..8 tokens at a short context) plus, per position of context, INK_SPEC_KV
            // (ms; the cache read of a step) and INK_SPEC_KVX (ms, each further token's attention), so long contexts
            // check more guesses (2026-11-24, card 3 profile at 200K: 1 token 12.5 ms of attention, 4 tokens 14.8)
            const bool adapt = dr && (!std::getenv("INK_SPEC_ADAPT") || std::atoi(std::getenv("INK_SPEC_ADAPT")));
            // Strict env parsers for Win #44 adaptive speculation parameters (reject NaN/Inf/overflow/trailing junk).
            auto parse_strict_double = [](const char *s, double lo, double hi, double fallback) -> double {
                if (!s || !*s) return fallback;
                errno = 0;
                char *end = nullptr;
                const double v = std::strtod(s, &end);
                if (end == s || errno == ERANGE || !std::isfinite(v) || v < lo || v > hi) return fallback;
                while (*end == ' ' || *end == '\t') ++end;
                return *end == '\0' ? v : fallback;
            };
            auto parse_strict_int = [](const char *s, int lo, int hi, int fallback) -> int {
                if (!s || !*s) return fallback;
                errno = 0;
                char *end = nullptr;
                const long long v = std::strtoll(s, &end, 10);
                if (end == s || errno == ERANGE || v < lo || v > hi) return fallback;
                while (*end == ' ' || *end == '\t') ++end;
                return *end == '\0' ? (int)v : fallback;
            };
            auto parse_strict_int_clamp_lo = [](const char *s, int lo, int hi, int fallback) -> int {
                if (!s || !*s) return fallback;
                errno = 0;
                char *end = nullptr;
                const long long v = std::strtoll(s, &end, 10);
                if (end == s || errno == ERANGE || v > hi) return fallback;
                while (*end == ' ' || *end == '\t') ++end;
                if (*end != '\0') return fallback;
                return v < lo ? lo : (int)v;
            };
            auto parse_csv_doubles = [](const char *s, double *out_arr, int min_n, int max_n, double lo, double hi, bool strict_lo = false) -> bool {
                if (!s || !*s) return false;
                double tmp[16];
                const char *p = s;
                int count = 0;
                while (count < max_n) {
                    errno = 0;
                    char *end = nullptr;
                    const double v = std::strtod(p, &end);
                    if (end == p || !std::isfinite(v) || (strict_lo ? !(v > lo) : (v < lo)) || v > hi) return false;
                    tmp[count++] = v;
                    p = end;
                    while (*p == ' ' || *p == '\t') ++p;
                    if (*p == '\0') break;
                    if (*p != ',' || count == max_n) return false;
                    ++p;
                }
                if (*p != '\0' || count < min_n) return false;
                for (int i = 0; i < count; ++i) out_arr[i] = tmp[i];
                return true;
            };
            // Win #44: calibrated DFlash2 adaptive speculation defaults (measured Win #41 step costs, empirical 4,904-guess
            // QK keep table, qmin=2048 matching DFlash2's 2048-token SWA ring, kvx=3.85e-6). INK_SPEC_DF2_CAL=0 reverts to Win #41.
            const bool is_df2 = dr && dr->is_dflash2();
            const bool df2_cal = is_df2 && (parse_strict_int(std::getenv("INK_SPEC_DF2_CAL"), 0, 1, 1) != 0);
            KeepTable base_qk = dr ? dr->default_keep(is_df2 && !df2_cal) : Drafter::QK;
            if (df2_cal) {
                double qtmp[10];
                if (parse_csv_doubles(std::getenv("INK_SPEC_QK"), qtmp, 10, 10, 0.0, 1.0))
                    for (int b = 0; b < 10; ++b) base_qk.v[b] = (float)qtmp[b];
            }
            float qk[10];
            for (int b = 0; b < 10; ++b) qk[b] = base_qk.v[b];
            auto prob_bucket = [](float p) {
                if (!(p > 0.0f)) return 0;
                if (p >= 0.9f) return 9;
                return (int)(p * 10.0f);
            };
            // INK_SPEC_QLEARN=0 disables the default calibration at >=qmin context: update each probability bucket
            // from this request's checked guesses, with four prior observations. Short contexts keep the static table.
            const bool qlearn = adapt && (!std::getenv("INK_SPEC_QLEARN") || std::atoi(std::getenv("INK_SPEC_QLEARN")));
            const int qmin = parse_strict_int_clamp_lo(std::getenv("INK_SPEC_QMIN"), 0, std::numeric_limits<int>::max(), df2_cal ? 2048 : 100000);
            double cost0[8] = {11.4, 14.9, 17.4, 20.4, 23.9, 27.5, 30.5, 33.1}, cost[8]; // (5-8: card 3 2026-11-24 + 4 tokens)
            if (df2_cal) {
#ifndef INK_WIDE_MULTI
                if (tp2_on && tp_world == 4) {
                    static constexpr double tp4_cost0[8] = {9.40, 11.70, 12.80, 13.90, 14.70, 15.60, 16.40, 17.00};
                    for (int k = 0; k < 8; ++k) cost0[k] = tp4_cost0[k];
                } else if (tp2_on) {
                    static constexpr double tp2_cost0[8] = {9.91, 12.92, 14.22, 15.60, 16.56, 17.74, 18.91, 19.59};
                    for (int k = 0; k < 8; ++k) cost0[k] = tp2_cost0[k];
                } else
#endif
                {
                    static constexpr double df2_cost0[8] = {10.8, 13.7, 16.0, 17.8, 19.2, 20.9, 22.5, 23.2};
                    for (int k = 0; k < 8; ++k) cost0[k] = df2_cost0[k];
                }
            }
            parse_csv_doubles(std::getenv("INK_SPEC_COST"), cost0, 1, 8, 0.0, std::numeric_limits<double>::max(), true);
            // Win #47 fix: kvx=3.85e-6 (Win #44's 4.0e-4 added +24 ms/guess at 60K, shutting off DFlash2 at >=10K ctx).
            const double kv1 = parse_strict_double(std::getenv("INK_SPEC_KV"), 0.0, 1e3, 6.2e-5),
                         kvx = parse_strict_double(std::getenv("INK_SPEC_KVX"), 0.0, 1e3, 3.85e-6);
            long kchose[8] = {};
            // INK_SPEC_LOOKUP (default 1 with the drafter): also guess by prompt lookup (the tokens after the most recent
            // earlier occurrence of the last 4, 3 or 2 tokens) and check whichever of the drafter's guesses, lookup's,
            // or the drafter's agreeing prefix continued by lookup's promises the most tokens per ms (the count rule
            // above). Lookup's keep chance per match length is learned from every round whether or not its guesses were
            // checked: the round's tokens y[0..a] are the model's, so lookup's guesses are scored against them (kept up
            // to the first difference); counts decay by INK_SPEC_LK_DECAY (default 0.9) a round, from 1 kept of 4.
            // Without the drafter (INK_SPEC alone) lookup's guesses are checked by the same rule against a plain step
            // (INK_SPEC_LOOKUP=0 there: every lookup match checked, as before).
            const bool lk = (!dr || adapt) && (!std::getenv("INK_SPEC_LOOKUP") || std::atoi(std::getenv("INK_SPEC_LOOKUP")));
            const double lk_decay = std::getenv("INK_SPEC_LK_DECAY") ? std::atof(std::getenv("INK_SPEC_LK_DECAY")) : 0.9;
            double lk_n[5] = {4, 4, 4, 4, 4}, lk_k[5] = {1, 1, 1, 1, 1};
            std::vector<int32_t> gl_round; int lnn_round = 0; // this round's lookup guesses (scored after the check)
            const float lk_skip = std::getenv("INK_SPEC_LK_SKIP") ? (float)std::atof(std::getenv("INK_SPEC_LK_SKIP")) : 0.8f;
            long lk_skipped = 0;
            long lk_rounds[3] = {}; // rounds that checked the drafter's guesses, lookup's, a merge
            long lk_used = 0, lk_kept = 0;
            long pb_n[10] = {}, pb_k[10] = {}; // guesses and kept guesses by the drafter's probability (tenths), first rejection ends a check
            double tdraft = 0;
            // INK_SPEC_PLAIN_SKIP=<n>: after three drafted zero-guess decisions at long context, skip n draft rounds
            // (default 8; 0 disables).
            const int plain_skip = std::getenv("INK_SPEC_PLAIN_SKIP") ? std::max(0, std::atoi(std::getenv("INK_SPEC_PLAIN_SKIP"))) : 8;
            int plain_run = 0, skip_drafts = 0;
            long draft_skipped = 0;
            // INK_DRAFT_LOG=<file> with INK_ORACLE=<ids of the plain run>: draft 7 guesses each round and log their
            // probabilities and how many lead the plain text, then check as usual (study of longer checks)
            std::vector<int> oracle;
            FILE *dlog = nullptr, *dlog2 = nullptr;
            if (dr && std::getenv("INK_DRAFT_LOG") && std::getenv("INK_ORACLE")) {
                std::ifstream of(std::getenv("INK_ORACLE"));
                std::string w;
                of >> w; // "ids:"
                for (int v; of >> v;) oracle.push_back(v);
                dlog = std::fopen(std::getenv("INK_DRAFT_LOG"), "w");
                if (const char *l2 = std::getenv("INK_DRAFT_LOG2")) dlog2 = std::fopen(l2, "w");
                dr->stop_thr_ref() = 0.0f; // every guess computed for the study
            }
            while (x != e.m.hp.eos && (int)out.size() < n_gen && !(serve && poll_stop())) {
                if (shard_serve && (int)out.size() >= shard_after) shard_try();
                std::vector<int32_t> g;
                const int H = (int)hist.size();
                const int room = n_gen - (int)out.size() - 1; // guesses past the end would never be shown
                if (adapt || lk) {
                    const double np = (double)std::max(0, e.n_past);
                    for (int k = 0; k < 8; ++k) { // (a check of more rows than the engine's dec_rows reads the cache again)
                        const double ck = cost0[k] + np * (kv1 * ((k + e.dec_rows) / e.dec_rows) + kvx * k);
                        cost[k] = (std::isfinite(ck) && ck > 0.0) ? ck : cost0[k];
                    }
                }
                if (adapt && !dr->is_dflash2()) {
                    // the drafter's slots 4-7 are worth reading only if a 4th guess could be checked: with r the 5-token
                    // step's extra cost over 4 tokens, that needs the chain c of guesses 1-3 above r / (0.93 - 3 r)
                    // (0.93 c > (1 + 3 c) r: the 4th guess adds at most 0.93 c expected tokens, the 3 before at least c each)
                    const double r = cost[4] / cost[3] - 1.0, den = 0.93 - 3.0 * r;
                    if (!dlog) dr->stop_hi_ref() = den > 0.0 ? (float)(r / den) : 1.0f;
                }
                // this round's lookup guesses (INK_SPEC_LOOKUP), before drafting: with a 4-token match, at least 4 guesses
                // and a learned keep chance of INK_SPEC_LK_SKIP (default 0.8) or more, the drafter is not run this round
                // (its context rows come from every step, not from draft(), so a round without it changes nothing)
                std::vector<int32_t> gl;
                int lnn = 0;
                float ql = 0.0f;
                bool skipd = false;
                if (lk) {
                    for (int nn = 4; nn >= 2 && gl.empty(); --nn) {
                        const int st = ngi.find(hist, H, nn);
                        if (st < 0) continue;
                        lnn = nn;
                        for (int j = st + nn; j < H && (int)gl.size() < std::min(spec, room); ++j) gl.push_back(hist[j]);
                    }
                    ql = lnn ? (float)(lk_k[lnn] / lk_n[lnn]) : 0.0f;
                    gl_round = gl; lnn_round = lnn;
                    skipd = dr && !dlog && lnn == 4 && (int)gl.size() >= 4 && ql >= lk_skip;
                    if (skipd) ++lk_skipped;
                }
                if (dr && qlearn && e.n_past >= qmin && skip_drafts > 0) {
                    skipd = true; --skip_drafts; ++draft_skipped;
                }
                if (dr && dr->is_dflash2() && e.cap - e.n_past < 8) skipd = true;
                const bool drafted = dr && room > 0 && !skipd;
                if (dr) {
                    for (int b = 0; b < 10; ++b) dr->keep_ref().v[b] = qk[b];
                    if (room > 0 && !skipd) {
                        const double td = now_s();
                        if (dlog) {
                            const int o0 = (int)out.size(), nd = std::min(7, (int)oracle.size() - o0);
                            if (nd > 0) {
                                g = dr->draft(e.n_past, xdev, nd, x);
                                const int ng = (int)std::min(g.size(), dr->probs().size());
                                int m = 0;
                                while (m < ng && g[m] == oracle[o0 + m]) ++m;
                                std::fprintf(dlog, "%d", m);
                                for (int j = 0; j < ng; ++j) std::fprintf(dlog, " %.4f", dr->probs()[j]);
                                std::fprintf(dlog, "\n");
                                if (dlog2) { // INK_DRAFT_LOG2: output index, lead count, the guesses, their probabilities
                                    std::fprintf(dlog2, "%d %d |", o0, m);
                                    for (int j = 0; j < ng; ++j) std::fprintf(dlog2, " %d", g[j]);
                                    std::fprintf(dlog2, " |");
                                    for (int j = 0; j < ng; ++j) std::fprintf(dlog2, " %.4f", dr->probs()[j]);
                                    std::fprintf(dlog2, "\n");
                                }
                                g.resize(std::min(spec, (int)g.size()));
                            }
                        } else
                            g = dr->draft(e.n_past, xdev, std::min(spec, room), x);
                        tdraft += now_s() - td;
                    }
                } else if (!lk)
                    for (int nn = std::min(maxn, H - 1); nn >= minn && g.empty(); --nn)
                        for (int st = H - nn - 1; st >= 0; --st) {
                            if (!std::equal(hist.begin() + st, hist.begin() + st + nn, hist.end() - nn)) continue;
                            for (int j = st + nn; j < H && (int)g.size() < spec; ++j) g.push_back(hist[j]);
                            break;
                        }
                if ((int)g.size() > room) g.resize(std::max(0, room));
                int lsrc = 0; // guesses from lookup start at index lsrc of g (lsrc = g.size(): none)
                std::vector<float> gch; // the chosen guesses' keep chances
                if (lk) {
                    lsrc = (int)g.size();
                    // a candidate's best count and its tokens per ms (the rule above)
                    auto rate = [&](const std::vector<float> &ch, int &bk) {
                        double best = 1.0 / cost[0], ex = 1.0, pr = 1.0;
                        bk = 0;
                        for (int j = 0; j < (int)ch.size(); ++j) {
                            pr *= ch[j]; ex += pr;
                            if (ex / cost[j + 1] > best) { best = ex / cost[j + 1]; bk = j + 1; }
                        }
                        return best;
                    };
                    std::vector<float> cd(g.size());
                    for (size_t j = 0; j < g.size(); ++j) cd[j] = qk[prob_bucket(dr->probs()[j])];
                    int bd = 0, bl = 0;
                    const double rd = rate(cd, bd);
                    double rl = -1;
                    std::vector<float> cl;
                    int L = 0; // the drafter's guesses that lookup's agree with
                    if (!gl.empty()) {
                        while (L < (int)g.size() && L < (int)gl.size() && g[L] == gl[L]) ++L;
                        // lookup's keep chances: where both guess the same token, the better of the two; at the first
                        // difference at most 1 - the drafter's chance (the two cannot both be kept); after it, ql
                        cl.resize(gl.size());
                        for (int j = 0; j < (int)gl.size(); ++j)
                            cl[j] = j < L ? std::max(cd[j], ql) : j == L && L < (int)g.size() ? std::min(ql, 1.0f - cd[j]) : ql;
                        rl = rate(cl, bl);
                    }
                    if (rl > rd) { // lookup's guesses (the drafter's first L among them)
                        g = gl; g.resize(bl); gch.assign(cl.begin(), cl.begin() + bl); lsrc = std::min(L, bl);
                        ++lk_rounds[L > 0 ? 2 : 1];
                    } else {
                        g.resize(bd); gch.assign(cd.begin(), cd.begin() + bd); lsrc = bd; ++lk_rounds[0];
                    }
                    ++kchose[g.size()];
                } else if (adapt && !g.empty()) {
                    double best = 1.0 / cost[0], ex = 1.0, pr = 1.0;
                    int bk = 0;
                    for (int j = 0; j < (int)g.size(); ++j) {
                        pr *= qk[prob_bucket(dr->probs()[j])];
                        ex += pr;
                        if (ex / cost[j + 1] > best) { best = ex / cost[j + 1]; bk = j + 1; }
                    }
                    g.resize(bk);
                    ++kchose[bk];
                    lsrc = bk;
                }
                if (dr && qlearn && e.n_past >= qmin && plain_skip > 0) {
                    if (!g.empty()) plain_run = 0;
                    else if (drafted && ++plain_run >= 3) { skip_drafts = plain_skip; plain_run = 0; }
                }
                if (g.empty()) {
                    e.step(&x, 1);
                    if (gen_out.is_open()) {
#ifndef INK_WIDE_MULTI
                        if (tp2_on) e.tp2_sync();
                        else d.q.wait();
#else
                        d.q.wait();
#endif
                        save_rows(1);
                    }
                    x = e.next_token();
                    if (lk && lnn_round && !gl_round.empty()) { // lookup's first guess against the model's token
                        for (int n = 2; n <= 4; ++n) { lk_n[n] *= lk_decay; lk_k[n] *= lk_decay; }
                        lk_n[lnn_round] += 1;
                        if (gl_round[0] == x) lk_k[lnn_round] += 1;
                    }
                    xdev = e.ids;
                    out.push_back(x); hist.push_back(x);
                    pend_row = e.n_logit_rows - 1;
                    emit(out, out.size() - 1);
                    ++plain;
                    continue;
                }
                std::vector<int32_t> tk(1, x);
                tk.insert(tk.end(), g.begin(), g.end());
                struct PendingInjGuard {
                    AnyDrafter *p;
                    ~PendingInjGuard() noexcept { if (p) p->clear_pending_inject(); }
                } pend_inj_guard{dr.get()};
                const std::vector<int32_t> y = e.check(tk.data(), (int)tk.size());
                int a = 0; // guesses that match the model's choices
                while (a < (int)g.size() && g[a] == y[a] && y[a] != e.m.hp.eos) ++a;
                if (!dr && lk)
                    for (int j = 0; j <= a && j < (int)g.size(); ++j) { ++lk_used; if (j < a) ++lk_kept; }
                if (dr)
                    for (int j = 0; j <= a && j < (int)g.size(); ++j) { // guesses the check decided (up to the first rejection)
                        if (lk && j >= lsrc) { // a lookup guess
                            ++lk_used;
                            if (j < a) ++lk_kept;
                            continue;
                        }
                        const int b = prob_bucket(dr->probs()[j]);
                        ++pb_n[b];
                        if (j < a) ++pb_k[b];
                        if (qlearn && e.n_past >= qmin) qk[b] = (float)((pb_k[b] + 4.0 * base_qk.v[b]) / (pb_n[b] + 4.0));
                    }
                e.accept(a + 1); // commits DFlash2 deferred accepted-prefix injection via Engine::on_drafter_accept (#61C-1)
                if (dr) dr->on_accept(a); // DSpark updates r_last; DFlash2 no-op since Engine::accept already committed
                pend_inj_guard.p = nullptr;
                if (lk && lnn_round) { // lookup's guesses of this round against the model's tokens y[0..a]
                    for (int n = 2; n <= 4; ++n) { lk_n[n] *= lk_decay; lk_k[n] *= lk_decay; }
                    for (int j = 0; j < (int)gl_round.size() && j <= a; ++j) {
                        lk_n[lnn_round] += 1;
                        if (gl_round[j] != y[j]) break;
                        lk_k[lnn_round] += 1;
                    }
                }
                xdev = e.cids + a;
                if (gen_out.is_open()) save_rows(a + 1);
                const size_t o0 = out.size();
                for (int r = 0; r <= a && (int)out.size() < n_gen; ++r) { out.push_back(y[r]); hist.push_back(y[r]); }
                pend_row = a;
                emit(out, o0);
                x = out.back();
                ++checks; guessed += (long)g.size(); kept += a;
                e.prof.collect(); // one profile step per round (INK_PROF)
            }
            std::fprintf(stderr, "[spec] %ld checks (%ld guesses, %ld kept: %.1f %%), %ld plain steps; %.2f tokens per check; drafting %.3f s\n",
                         checks, guessed, kept, guessed ? 100.0 * kept / guessed : 0.0, plain, checks ? 1.0 + (double)kept / checks : 0.0, tdraft);
            if (lk)
                std::fprintf(stderr, "[spec] lookup: rounds checking the drafter's (or no) / lookup's / merged guesses %ld / %ld / %ld (%ld without drafting); lookup guesses kept %ld of %ld\n",
                             lk_rounds[0], lk_rounds[1], lk_rounds[2], lk_skipped, lk_kept, lk_used);
            if (dr) {
                if (adapt) {
                    std::fprintf(stderr, "[spec] guesses checked per round:");
                    for (int k = 0; k <= std::min(7, spec); ++k) std::fprintf(stderr, " %d x%ld", k, kchose[k]);
                    std::fprintf(stderr, "\n");
                    if (plain_skip) std::fprintf(stderr, "[spec] plain-streak draft skips: %ld\n", draft_skipped);
                }
                std::fprintf(stderr, "[spec] kept by the drafter's probability:");
                for (int b = 0; b < 10; ++b) if (pb_n[b]) std::fprintf(stderr, " 0.%d+ %ld/%ld", b, pb_k[b], pb_n[b]);
                std::fprintf(stderr, "\n");
                if (qlearn && e.n_past >= qmin) {
                    std::fprintf(stderr, "[spec] calibrated keep chances:");
                    for (int b = 0; b < 10; ++b) if (pb_n[b]) std::fprintf(stderr, " 0.%d+ %.3f", b, qk[b]);
                    std::fprintf(stderr, "\n");
                }
            }
            if (dlog) std::fclose(dlog);
            if (dlog2) std::fclose(dlog2);
            req_rounds = checks + plain; req_guessed = guessed; req_kept = kept;
            n_gen = 0; // done: the loop below does nothing
        }
        for (int i = 0; i < n_gen; ++i) {
            if (gen_out.is_open()) {
#ifndef INK_WIDE_MULTI
                if (tp2_on) {
                    d.q.memcpy(gen_row.data(), e.lg + (size_t)(e.n_logit_rows - 1) * e.m.hp.vocab_padded, sizeof(float) * gen_row.size());
                    e.tp2_sync();
                } else
#endif
                {
                    d.q.wait();
                    d.get(gen_row.data(), e.lg + (size_t)(e.n_logit_rows - 1) * e.m.hp.vocab_padded, gen_row.size());
                }
                gen_out.write((const char *)gen_row.data(), (std::streamsize)gen_row.size() * 4);
            }
            int b = host_argmax ? e.argmax_last() : e.next_token();
            out.push_back(b);
            pend_row = e.n_logit_rows - 1;
            emit(out, out.size() - 1);
            req_rounds = (long)out.size();
            if (b == e.m.hp.eos) break;
            if (i + 1 == n_gen) break;
            if (serve && poll_stop()) break;
            // INK_SHARD_END=<k>: the shared caches back as they were after k tokens (Engine::shard_end; a test of the reverse)
            static const int shard_end_at = std::getenv("INK_SHARD_END") ? std::atoi(std::getenv("INK_SHARD_END")) : -1;
            if (shard_end_at == i + 1 && e.shard_S) {
                const double ts = now_s();
                e.shard_end();
                std::fprintf(stderr, "[ink] shard: %d tokens written in %.3f s (%.2f tok/s) with the caches shared; back on their own engines in %.3f s\n",
                             i + 1, ts - t1, (i + 1) / (ts - t1), now_s() - ts);
            }
            if (shard_serve && i + 1 >= shard_after) shard_try();
            e.all_logits = false;
            if (host_argmax) e.feed({b});
            else e.step_next();
            e.prof.collect();
        }
        double t2 = now_s();
        if (serve) {
            const char *why = !out.empty() && out.back() == e.m.hp.eos ? "eos" : stop_req ? "stop" : "max";
            char b[256];
            std::snprintf(b, sizeof b, "@@D %s %s %zu %zu %.3f %.3f %ld %ld %ld %d", rid.c_str(), why, fed_n, out.size(), t1 - t0, t2 - t1,
                          req_rounds, req_guessed, req_kept, e.n_past + 1);
            sout(b);
            std::fprintf(stderr, "[serve] %s: read %zu tokens in %.3f s, answered %zu in %.3f s (%.2f tok/s), %s, context %d\n", rid.c_str(),
                         fed_n, t1 - t0, out.size(), t2 - t1, out.size() > 1 ? (out.size() - 1) / (t2 - t1) : 0.0, why, e.n_past + 1);
            conv.insert(conv.end(), out.begin(), out.end());
            req_rounds = req_guessed = req_kept = 0;
            e.prof.rows.clear(); e.prof.busy_ms = e.prof.span_ms = 0; e.prof.steps = 0;
            continue;
        }
        std::printf("ids:");
        for (int t : out) std::printf(" %d", t);
        std::printf("\n");
        std::fflush(stdout);
        if (turn > 0) std::fprintf(stderr, "[ink] turn %d (from position %zu): ", turn, conv.size() - turns[turn - 1].size() - 1);
        else std::fprintf(stderr, "[ink] ");
        std::fprintf(stderr, "prompt %zu tokens %.3f s (%.1f tok/s); generated %zu in %.3f s (%.2f tok/s)\n", fed_n,
                     t1 - t0, fed_n ? fed_n / (t1 - t0) : 0.0, out.size(), t2 - t1, out.size() > 1 ? (out.size() - 1) / (t2 - t1) : 0.0);
        e.prof.report(stderr);
        conv.insert(conv.end(), out.begin(), out.end());
        if (turn >= (int)turns.size() || out.empty()) break;
        e.prof.rows.clear(); e.prof.busy_ms = e.prof.span_ms = 0; e.prof.steps = 0;
        } // turns
        std::fprintf(stderr, "[ink] at the end: driver reports %.2f GiB free (card memory in use %.2f GiB)\n", d.free_mem() / 1073741824.0,
                     d.allocated / 1073741824.0);
    } catch (std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
#ifndef INK_WIDE_MULTI
    } catch (...) {
        std::fprintf(stderr, "error: unknown exception\n");
        return 1;
#endif
    }
    return 0;
}
