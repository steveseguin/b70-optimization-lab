// Wave-NC10 Track C standalone host-only CPU tests: pure contracts for per-position MTP confidence gating +
// draft dropping (B70_NEMOCHONK_MTP_TAU_CONT / _TAU_VERIFY, legacy B70_NEMOCHONK_MTP_CONF_TAU fallback) and
// 0-ULP MqaV2 multi-head shared-KV reduction vs single-head MqaKernel order.
// No SYCL, no GPU, no model files, and NO unreleased symbols from nemochonk_graph.hpp.
//
// Uses host constants, nc_exp(), f16_to_f32() and ref::mqa() from src/models/nemochonk_ops.hpp (-DB70_SHARED_HOST_ONLY):
//   1. Strict per-position float-list env parser + CONF_TAU backward compatibility + -0.0 normalization.
//   2. Per-position draft-dropping decision rule (tv drop vs tc keep-and-stop, i == k-1 tv ask, precedence),
//      drafts == 0 accounting (M=1, snap=false, no d_tokens+1 memcpy, mtp->pos consistency), stop-token M clamp,
//      and 10,000 randomized lossless 0-ULP stream trials vs serial forward_chunk.
//   3. Bit-exact (memcmp == 0) CPU FP32 MqaKernel lane model vs H_TILE multi-head shared-KV reference across
//      dense/sparse/boundary lengths, signed zeros, exact ties, extreme logits, and n = 1, 63, 64, 65, 512, 1024.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders arcane/tests/test_nemochonk_nc10_cpu.cpp -o /tmp/test_nemochonk_nc10_cpu

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/nemochonk_ops.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nc = b70::nemochonk;

namespace {

constexpr int kMaxSpec = 5;   // Options::kMaxSpec in nemochonk_graph.hpp (mirrored, never included)

int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures <= 30) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 1) {}
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545f4914f6cdd1dULL; }
    int uniform(int lo, int hi) { return lo + int(next() % uint64_t(hi - lo + 1)); }  // inclusive
};

// ---------------------------------------------------------------------------------------------------------------------
// 1. Per-position float-list env parser (models Options::from_env tau fields without graph symbols)
// ---------------------------------------------------------------------------------------------------------------------

struct TauOptions {
    std::array<float, kMaxSpec> mtp_tau_cont{};
    std::array<float, kMaxSpec> mtp_tau_verify{};
    float mtp_conf_tau = 0.0f;

    bool mtp_tau_active() const {
        for (int i = 0; i < kMaxSpec; ++i)
            if (mtp_tau_cont[i] > 0.0f || mtp_tau_verify[i] > 0.0f) return true;
        return false;
    }
    size_t margin_alloc_bytes() const { return mtp_tau_active() ? sizeof(float) : size_t(0); }
};

float parse_scalar_tau(const std::string& name, const std::string& tok) {
    if (tok.empty()) throw std::invalid_argument(name + ": empty float segment");
    float v = 0.0f;
    const auto [end, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), v);
    if (ec != std::errc{} || end != tok.data() + tok.size() || !std::isfinite(v) || v < 0.0f)
        throw std::invalid_argument(name + ": expected finite non-negative float (got '" + tok + "')");
    if (v == 0.0f) v = 0.0f;   // normalize -0.0 to +0.0 (clears signbit)
    return v;
}

std::array<float, kMaxSpec> parse_tau_list(const std::string& name, const std::string& text) {
    std::vector<float> vals;
    size_t start = 0;
    for (;;) {
        const size_t comma = text.find(',', start);
        const std::string tok = comma == std::string::npos ? text.substr(start) : text.substr(start, comma - start);
        vals.push_back(parse_scalar_tau(name, tok));
        if (vals.size() > size_t(kMaxSpec))
            throw std::invalid_argument(name + ": more than " + std::to_string(kMaxSpec) + " entries");
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    std::array<float, kMaxSpec> out{};
    for (int i = 0; i < kMaxSpec; ++i)
        out[size_t(i)] = vals[size_t(i < int(vals.size()) ? i : int(vals.size()) - 1)];
    return out;
}

TauOptions tau_options_from_map(const std::map<std::string, std::string>& env) {
    TauOptions o;
    if (const auto it = env.find("B70_NEMOCHONK_MTP_CONF_TAU"); it != env.end() && !it->second.empty())
        o.mtp_conf_tau = parse_scalar_tau("B70_NEMOCHONK_MTP_CONF_TAU", it->second);
    if (const auto it = env.find("B70_NEMOCHONK_MTP_TAU_CONT"); it != env.end() && !it->second.empty()) {
        o.mtp_tau_cont = parse_tau_list("B70_NEMOCHONK_MTP_TAU_CONT", it->second);
    } else if (o.mtp_conf_tau > 0.0f) {
        o.mtp_tau_cont.fill(o.mtp_conf_tau);
    }
    if (const auto it = env.find("B70_NEMOCHONK_MTP_TAU_VERIFY"); it != env.end() && !it->second.empty())
        o.mtp_tau_verify = parse_tau_list("B70_NEMOCHONK_MTP_TAU_VERIFY", it->second);
    return o;
}

bool arr_is(const std::array<float, kMaxSpec>& a, std::initializer_list<float> want) {
    return want.size() == a.size() && std::equal(a.begin(), a.end(), want.begin());
}

void test_tau_env_parser() {
    using Env = std::map<std::string, std::string>;
    const auto o1 = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", "1.8"}});
    check(arr_is(o1.mtp_tau_cont, {1.8f, 1.8f, 1.8f, 1.8f, 1.8f}), "single value broadcasts to all kMaxSpec slots");
    check(arr_is(o1.mtp_tau_verify, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}), "TAU_VERIFY defaults to all zeros");
    check(o1.mtp_tau_active() && o1.margin_alloc_bytes() == sizeof(float), "active tau allocates 4-byte margin");

    const auto o2 = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", "1.8,2.2"}});
    check(arr_is(o2.mtp_tau_cont, {1.8f, 2.2f, 2.2f, 2.2f, 2.2f}), "partial list broadcasts last value");

    const auto o3 = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_VERIFY", "1.8,1.8,0"}});
    check(arr_is(o3.mtp_tau_verify, {1.8f, 1.8f, 0.0f, 0.0f, 0.0f}), "full 3-position verify list padded by last (0)");
    const auto o3b = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", "1.8,1.8,0"}});
    check(arr_is(o3b.mtp_tau_cont, {1.8f, 1.8f, 0.0f, 0.0f, 0.0f}), "full 3-position cont list padded by last (0)");

    const auto o5 = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", "1,2,3,4,5"},
                                          {"B70_NEMOCHONK_MTP_TAU_VERIFY", "0.5,0.6,0.7,0.8,0.9"}});
    check(o5.mtp_tau_cont[4] == 5.0f && o5.mtp_tau_verify[4] == 0.9f, "exactly kMaxSpec entries accepted");

    const auto oz = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", "-0.0,0,-0"},
                                          {"B70_NEMOCHONK_MTP_TAU_VERIFY", "-0.0"},
                                          {"B70_NEMOCHONK_MTP_CONF_TAU", "-0.0"}});
    bool no_neg_zero = true;
    for (int i = 0; i < kMaxSpec; ++i) {
        if (std::signbit(oz.mtp_tau_cont[size_t(i)]) || std::signbit(oz.mtp_tau_verify[size_t(i)])) no_neg_zero = false;
    }
    check(no_neg_zero && !std::signbit(oz.mtp_conf_tau) && !oz.mtp_tau_active() && oz.margin_alloc_bytes() == 0,
          "-0.0 normalized to +0.0 (signbit clear) and zero taus allocate 0 B margin");

    const auto inh = tau_options_from_map({{"B70_NEMOCHONK_MTP_CONF_TAU", "1.8"}});
    check(arr_is(inh.mtp_tau_cont, {1.8f, 1.8f, 1.8f, 1.8f, 1.8f}) && inh.mtp_conf_tau == 1.8f
          && arr_is(inh.mtp_tau_verify, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}), "unset TAU_CONT inherits CONF_TAU");
    const auto ovr = tau_options_from_map({{"B70_NEMOCHONK_MTP_CONF_TAU", "2.5"},
                                           {"B70_NEMOCHONK_MTP_TAU_CONT", "0"}});
    check(arr_is(ovr.mtp_tau_cont, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}) && ovr.mtp_conf_tau == 2.5f
          && !ovr.mtp_tau_active(), "explicit TAU_CONT=0 overrides and disables CONF_TAU inheritance");
    const auto ovr2 = tau_options_from_map({{"B70_NEMOCHONK_MTP_CONF_TAU", "2.5"},
                                            {"B70_NEMOCHONK_MTP_TAU_CONT", "1.2,0"},
                                            {"B70_NEMOCHONK_MTP_TAU_VERIFY", "2.2"}});
    check(ovr2.mtp_tau_cont[0] == 1.2f && ovr2.mtp_tau_cont[1] == 0.0f && ovr2.mtp_tau_verify[0] == 2.2f,
          "explicit TAU_CONT list overrides CONF_TAU while TAU_VERIFY is independent");

    const char* bad_lists[] = {"1,,2", ",1", "1,", "1, ,2", " 1", "1 ", "1.0x", "abc", "-0.1", "-1",
                               "nan", "NaN", "inf", "+inf", "-inf", "1e999", "1,2,3,4,5,6", "1;2", "0x1p2"};
    for (const char* s : bad_lists) {
        bool threw_cont = false, threw_ver = false;
        try { (void)tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", s}}); }
        catch (const std::invalid_argument&) { threw_cont = true; }
        try { (void)tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_VERIFY", s}}); }
        catch (const std::invalid_argument&) { threw_ver = true; }
        check(threw_cont && threw_ver, std::string("strict invalid_argument rejection for list: '") + s + "'");
    }
    for (const char* s : {"-0.1", "nan", "inf", "-inf", "1.0x", "abc"}) {
        bool threw = false;
        try { (void)tau_options_from_map({{"B70_NEMOCHONK_MTP_CONF_TAU", s}}); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, std::string("strict invalid_argument rejection for CONF_TAU: '") + s + "'");
    }
    const Env empty_default;
    check(!tau_options_from_map(empty_default).mtp_tau_active(), "all env unset -> taus all 0.0f (default rollback)");
    // Empty env string is treated as unset in Options::from_env() (inherits CONF_TAU / stays default 0).
    const auto empty_cont_opt = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", ""},
                                                      {"B70_NEMOCHONK_MTP_CONF_TAU", "2.5"}});
    check(empty_cont_opt.mtp_tau_cont[0] == 2.5f && empty_cont_opt.mtp_tau_cont[kMaxSpec - 1] == 2.5f,
          "empty TAU_CONT treated as unset (inherits CONF_TAU)");
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Per-position draft-dropping decision state machine + speculative verify/resync accounting
// ---------------------------------------------------------------------------------------------------------------------

// Matches BandArgmaxKernel (nemochonk_q8_fast.hpp): NaN logits are skipped by comparisons (emitting 0.0f if none finite),
// and v2 <= -1e38f || v <= -1e38f || v == v2 ? 0.0f : v - v2.
float kernel_margin(float v1, float v2) {
    if (!std::isfinite(v1) || !std::isfinite(v2) || v2 <= -1e38f || v1 <= -1e38f || v1 == v2) return 0.0f;
    return v1 - v2;
}

struct PosDecision {
    float tv = 0.0f, tc = 0.0f;
    bool ask = false, drop = false, stop_keep = false;
    int next_drafts = 0;
};

// Exact Track A per-position rule (note tc is masked on i + 1 == k, tv is NOT masked on i == k - 1).
PosDecision decide_pos(int i, int k, const TauOptions& opt, float margin) {
    PosDecision d;
    d.tv = (opt.mtp_tau_verify[size_t(i)] > 0.0f) ? opt.mtp_tau_verify[size_t(i)] : 0.0f;
    d.tc = (i + 1 < k && opt.mtp_tau_cont[size_t(i)] > 0.0f) ? opt.mtp_tau_cont[size_t(i)] : 0.0f;
    d.ask = (d.tv > 0.0f || d.tc > 0.0f);
    d.next_drafts = i + 1;
    if (!d.ask) return d;
    if (d.tv > 0.0f && margin < d.tv) {         // strict '<': equality keeps/continues; tv drops draft i
        d.drop = true;
        d.next_drafts = i;
    } else if (d.tc > 0.0f && margin < d.tc) {  // tc keeps draft i and stops further drafting
        d.stop_keep = true;
        d.next_drafts = i + 1;
    }
    return d;
}

struct DraftPlan {
    int drafts = 0, asks = 0, drafter_calls = 0, host_memcpy_calls = 0;
    size_t host_memcpy_ints = 0;
    bool tv_fired = false, tc_fired = false, ran_last_index = false, last_pos_asked = false;
    int stop_index = -1;
};

DraftPlan plan_drafts(int k, const TauOptions& opt, const std::array<float, kMaxSpec>& margins) {
    DraftPlan p;
    int drafts = k;
    for (int i = 0; i < k; ++i) {
        ++p.drafter_calls;
        if (i == k - 1) p.ran_last_index = true;
        // mtp_draft(i, i + 1 == k, ask ? mtp->margin : nullptr) runs first; only ask reads margin.
        const PosDecision probe = decide_pos(i, k, opt, margins[size_t(i)]);
        if (!probe.ask) continue;
        ++p.asks;
        if (i == k - 1) p.last_pos_asked = true;
        const PosDecision d = decide_pos(i, k, opt, margins[size_t(i)]);
        if (d.drop) {
            drafts = d.next_drafts;
            p.tv_fired = true;
            p.stop_index = i;
            break;
        }
        if (d.stop_keep) {
            drafts = d.next_drafts;
            p.tc_fired = true;
            p.stop_index = i;
            break;
        }
    }
    p.drafts = drafts;
    // CRITICAL: guard q.memcpy(toks.data() + 1, d_tokens + 1, sizeof(int32_t) * drafts) with drafts > 0.
    if (drafts > 0) {
        p.host_memcpy_calls = 1;
        p.host_memcpy_ints = size_t(drafts);
    }
    return p;
}

constexpr int kVocab = 64;
constexpr int32_t kEos = 0, kEot = 1;

// Pure FP32 causal target model: consuming token `tok` at the current position produces greedy `next` and updates
// recurrent FP32 state. Row arithmetic is strictly serial per token, independent of trunk batch size M.
struct TargetModel {
    std::array<float, 8> state{};
    int cur_pos = 0;

    static float logit_of(const std::array<float, 8>& st, int32_t tok, int v) {
        float acc = 0.0f;
        for (int j = 0; j < 8; ++j)
            acc += st[size_t(j)] * (float((j * 17 + v * 7) % 23) - 11.0f) * 0.03125f;
        return acc + float((v * 131 + tok * 31) % 97) * 0.125f;
    }

    int32_t predict(const std::array<float, 8>& st, int32_t tok) const {
        float best = -FLT_MAX;
        int32_t best_t = 0;
        for (int v = 0; v < kVocab; ++v) {
            const float lg = logit_of(st, tok, v);
            if (lg > best) { best = lg; best_t = v; }
        }
        return best_t;
    }

    static std::array<float, 8> advance_state(const std::array<float, 8>& st, int32_t tok) {
        std::array<float, 8> ns{};
        for (int j = 0; j < 8; ++j)
            ns[size_t(j)] = st[size_t(j)] * 0.875f + float(tok % (j + 3)) * 0.125f + float(j - 3) * 0.0625f;
        return ns;
    }

    int32_t forward_one(int32_t tok) {   // serial forward_chunk(..., 1, true) row step
        const int32_t next = predict(state, tok);
        state = advance_state(state, tok);
        ++cur_pos;
        return next;
    }
};

struct MtpSim {
    TargetModel target;
    int mtp_pos = 0;   // invariant while in sync: mtp_pos == target.cur_pos - 1
    long long steps = 0, drafted = 0, accepted = 0, emitted = 0;

    int32_t forward_chunk(const int32_t* tokens, int M) {   // serial reference path (incl. mtp_follow)
        int32_t next = -1;
        for (int m = 0; m < M; ++m) next = target.forward_one(tokens[m]);
        if (mtp_pos == target.cur_pos - M - 1) mtp_pos += M;   // mtp_follow: mtp->pos += M when in sync
        return next;
    }
};

struct StepTrace {
    int drafts = 0, M = 0, a = 0, accepted = 0, proposed = 0, emitted = 0;
    bool snap = false, fallback = false, toks_tail_clean = true;
    int host_memcpy_calls = 0;
    size_t host_memcpy_ints = 0;
    DraftPlan plan;
    std::vector<int32_t> out_tokens;
};

int32_t drafter_propose(int seed, int pos, int i, int32_t cur_tok, const std::vector<int32_t>& prior) {
    uint32_t h = uint32_t(seed) * 2654435761u ^ uint32_t(pos + 17) * 2246822519u ^ uint32_t(i + 3) * 3266489917u;
    h ^= uint32_t(cur_tok) * 668265263u;
    for (int32_t t : prior) h = (h ^ uint32_t(t + 1)) * 16777619u;
    h ^= h >> 15;
    return int32_t(h % uint32_t(kVocab));
}

// Full decode_step_mtp model with per-position (tau_cont, tau_verify) draft dropping.
StepTrace run_mtp_step(MtpSim& sim, int32_t cur_tok, int max_new, int max_ctx, int spec, const TauOptions& opt,
                       const std::array<float, kMaxSpec>& margins, const std::vector<int32_t>& stop_ids,
                       int seed, int force_stop_at_tok = -1) {
    StepTrace tr;
    if (max_new <= 0) return tr;
    const int P = sim.target.cur_pos;
    const int k = std::min({spec, max_new - 1, max_ctx - P - 1});
    if (k < 1 || P == 0 || sim.mtp_pos != P - 1) {
        tr.fallback = true;
        tr.M = 1;
        tr.snap = false;
        const int32_t one[1] = {cur_tok};
        tr.out_tokens.assign(1, sim.forward_chunk(one, 1));
        ++sim.steps;
        ++sim.emitted;   // mtp->emitted += 1; drafted/accepted unchanged
        tr.emitted = 1;
        return tr;
    }

    std::vector<int32_t> d_toks(size_t(k) + 1, -777);   // simulated device d_tokens
    std::array<int32_t, kMaxSpec + 1> toks{};           // host staging: only toks[0] initialized on host
    toks[0] = cur_tok;
    d_toks[0] = cur_tok;
    for (size_t j = 1; j < toks.size(); ++j) toks[j] = 555000 + int(j);   // host sentinels

    int drafts = k;
    {
        DraftPlan& p = tr.plan;
        std::vector<int32_t> chain;
        for (int i = 0; i < k; ++i) {
            ++p.drafter_calls;
            if (i == k - 1) p.ran_last_index = true;
            // mtp_draft writes draft token d_tokens[i+1] on device even when i == k-1 (last=true).
            int32_t dt = drafter_propose(seed, P, i, cur_tok, chain);
            if (i + 1 == force_stop_at_tok) dt = kEos;   // forced drafted stop token in d_tokens slot i+1
            d_toks[size_t(i) + 1] = dt;
            chain.push_back(dt);
            const PosDecision probe = decide_pos(i, k, opt, margins[size_t(i)]);
            if (!probe.ask) continue;   // margin buffer not read when !ask
            ++p.asks;
            if (i == k - 1) p.last_pos_asked = true;
            const PosDecision d = decide_pos(i, k, opt, margins[size_t(i)]);
            if (d.drop) {
                drafts = d.next_drafts;
                p.tv_fired = true;
                p.stop_index = i;
                break;
            }
            if (d.stop_keep) {
                drafts = d.next_drafts;
                p.tc_fired = true;
                p.stop_index = i;
                break;
            }
        }
        p.drafts = drafts;
        // Guarded memcpy(toks.data() + 1, d_tokens + 1, sizeof(int32_t) * drafts) ONLY when drafts > 0.
        if (drafts > 0) {
            std::memcpy(toks.data() + 1, d_toks.data() + 1, sizeof(int32_t) * size_t(drafts));
            p.host_memcpy_calls = 1;
            p.host_memcpy_ints = size_t(drafts);
        }
    }
    tr.drafts = drafts;
    tr.host_memcpy_calls = tr.plan.host_memcpy_calls;
    tr.host_memcpy_ints = tr.plan.host_memcpy_ints;
    tr.toks_tail_clean = true;
    for (int j = drafts + 1; j <= kMaxSpec; ++j)
        if (toks[size_t(j)] != 555000 + j) tr.toks_tail_clean = false;

    const auto is_stop = [&](int32_t id) {
        if (!stop_ids.empty()) return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end();
        return id == kEos || id == kEot;
    };
    int M = 1;
    while (M <= drafts && !is_stop(toks[size_t(M)])) ++M;
    tr.M = M;

    // run_trunk(M, snap = (M > 1)): compute target predictions and per-row post-consume states for rows 0..M-1.
    std::array<std::array<float, 8>, kMaxSpec + 1> row_state{};
    std::array<int32_t, kMaxSpec + 1> pred{};
    std::array<float, 8> st = sim.target.state;
    for (int m = 0; m < M; ++m) {
        pred[size_t(m)] = sim.target.predict(st, toks[size_t(m)]);
        st = TargetModel::advance_state(st, toks[size_t(m)]);
        row_state[size_t(m)] = st;
    }
    tr.snap = (M > 1);

    int a = 0;
    while (a + 1 < M && toks[size_t(a) + 1] == pred[size_t(a)]) ++a;
    // Rollback when a < M - 1 restores state snapshot a; committed target state is always row_state[a].
    sim.target.state = row_state[size_t(a)];
    // mtp_resync: mtp_capture(a+1), mtp_append (if a > 0), mtp_keep_last(a+1) -> drafter resyncs to kept target rows.
    sim.mtp_pos = P + a;
    sim.target.cur_pos = P + a + 1;

    tr.a = a;
    tr.accepted = a;
    tr.proposed = drafts;   // mtp->drafted += drafts
    tr.emitted = a + 1;     // step.tokens = a + 1; mtp->emitted += a + 1
    tr.out_tokens.assign(pred.begin(), pred.begin() + a + 1);
    sim.steps += 1;
    sim.drafted += drafts;
    sim.accepted += a;
    sim.emitted += a + 1;
    return tr;
}

void test_decision_edges() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::array<float, kMaxSpec> m{100.0f, 100.0f, 100.0f, 100.0f, 100.0f};

    TauOptions zero = tau_options_from_map({});
    const auto pz = plan_drafts(3, zero, m);
    check(pz.drafts == 3 && pz.asks == 0 && pz.host_memcpy_calls == 1 && pz.host_memcpy_ints == 3,
          "all-zero taus -> zero asks, drafts = k, full draft memcpy");

    // Draft 0 dropped by tau_verify[0].
    TauOptions tv0 = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_VERIFY", "1.8"}});
    std::array<float, kMaxSpec> m0{0.5f, 100.0f, 100.0f, 100.0f, 100.0f};
    const auto p0 = plan_drafts(3, tv0, m0);
    check(p0.drafts == 0 && p0.asks == 1 && p0.tv_fired && p0.host_memcpy_calls == 0 && p0.host_memcpy_ints == 0,
          "tau_verify[0] low margin drops draft 0 -> drafts=0, zero d_tokens+1 memcpy");
    {
        MtpSim sim; sim.target.cur_pos = 10; sim.mtp_pos = 9;
        const auto tr = run_mtp_step(sim, 42, 32, 4096, 3, tv0, m0, {}, 7);
        check(tr.drafts == 0 && tr.M == 1 && !tr.snap && !tr.fallback && tr.host_memcpy_calls == 0
              && tr.host_memcpy_ints == 0 && tr.accepted == 0 && tr.a == 0 && tr.proposed == 0 && tr.emitted == 1
              && tr.out_tokens.size() == 1 && tr.toks_tail_clean, "drafts=0 runtime accounting: M=1 snap=false no memcpy");
        check(sim.mtp_pos == 10 && sim.target.cur_pos == 11 && sim.mtp_pos == sim.target.cur_pos - 1
              && sim.steps == 1 && sim.drafted == 0 && sim.accepted == 0 && sim.emitted == 1,
              "drafts=0 mtp->pos / cur_pos / stats consistent (no div-by-0: drafted=0, steps=1, emitted=1)");
        // Also under stop-token pressure at slot 1 (must still hold M=1 when drafts=0).
        const auto trs = run_mtp_step(sim, 43, 32, 4096, 3, tv0, m0, {kEos}, 8, 1);
        check(trs.drafts == 0 && trs.M == 1 && trs.emitted == 1 && sim.mtp_pos == sim.target.cur_pos - 1,
              "drafts=0 with stop token config stays M=1 and mtp->pos in sync");
    }

    // Fallback path (k clamped to 0 by max_new == 1 or small context) never divides by zero and keeps mtp->pos.
    {
        MtpSim sim; sim.target.cur_pos = 10; sim.mtp_pos = 9;
        const auto tr = run_mtp_step(sim, 42, 1, 4096, 3, tv0, m0, {}, 7);
        check(tr.fallback && tr.drafts == 0 && tr.M == 1 && tr.emitted == 1 && sim.mtp_pos == sim.target.cur_pos - 1,
              "max_new=1 clamps k to 0 -> fallback forward_chunk(1) keeps mtp->pos == cur_pos-1");
    }

    // tau_verify[k-1] triggers ask on the LAST draft position and drops ONLY draft k-1.
    TauOptions tv_last = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_VERIFY", "0,0,2.5"}});
    std::array<float, kMaxSpec> ml{50.0f, 50.0f, 1.25f, 50.0f, 50.0f};
    const auto pl = plan_drafts(3, tv_last, ml);
    check(pl.drafts == 2 && pl.asks == 1 && pl.last_pos_asked && pl.ran_last_index && pl.tv_fired
          && pl.host_memcpy_ints == 2, "tau_verify[k-1] asks on last draft (i == k-1) and drops only draft k-1");
    // Also when tau_cont[k-1] alone is set: tc masked at i+1 == k -> zero ask on last position.
    TauOptions tc_last = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", "0,0,9.0"}});
    const auto pcl = plan_drafts(3, tc_last, ml);
    check(pcl.drafts == 3 && pcl.asks == 0, "tau_cont[k-1] is masked on last position (nothing left to save)");

    // Exact equality margin == tau continues; margin just below tau (<) drops/stops.
    TauOptions eq_tv = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_VERIFY", "2.5"}});
    const float tau = 2.5f, below = std::nextafter(tau, 0.0f), above = std::nextafter(tau, inf);
    check(plan_drafts(3, eq_tv, {tau, 100.0f, 100.0f, 0, 0}).drafts == 3,
          "margin == tau_verify continues to full k drafts (strict <)");
    check(plan_drafts(3, eq_tv, {above, 100.0f, 100.0f, 0, 0}).drafts == 3, "margin just above tau_verify continues");
    check(plan_drafts(3, eq_tv, {below, 100.0f, 100.0f, 0, 0}).drafts == 0, "margin nextafter below tau_verify drops draft 0");
    check(plan_drafts(3, eq_tv, {100.0f, tau, 100.0f, 0, 0}).drafts == 3,
          "margin == tau_verify at pos 1 continues (draft 1 kept and pos 2 drafted)");
    check(plan_drafts(3, eq_tv, {100.0f, below, 100.0f, 0, 0}).drafts == 1,
          "margin < tau_verify at pos 1 drops draft 1 -> drafts = 1");

    TauOptions eq_tc = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", "2.5"}});
    const auto tc_eq = plan_drafts(3, eq_tc, {tau, 100.0f, 100.0f, 0, 0});
    check(tc_eq.drafts == 3 && !tc_eq.tc_fired, "margin == tau_cont keeps draft and continues (not early stop)");
    const auto tc_stop = plan_drafts(3, eq_tc, {below, 100.0f, 100.0f, 0, 0});
    check(tc_stop.drafts == 1 && tc_stop.tc_fired && !tc_stop.tv_fired,
          "margin < tau_cont keeps draft i and stops -> drafts = i + 1");

    // tau_verify precedence over tau_cont when both fire or when tv fires and tc alone would keep.
    TauOptions both = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_CONT", "3.0"}, {"B70_NEMOCHONK_MTP_TAU_VERIFY", "5.0"}});
    const auto both1 = plan_drafts(3, both, {1.0f, 100.0f, 100.0f, 0, 0});   // below both tv=5 and tc=3
    const auto both2 = plan_drafts(3, both, {4.0f, 100.0f, 100.0f, 0, 0});   // below tv=5, above tc=3
    check(both1.drafts == 0 && both1.tv_fired && !both1.tc_fired, "tv takes precedence when both tv and tc fire");
    check(both2.drafts == 0 && both2.tv_fired && !both2.tc_fired,
          "tv drop fires even when margin >= tc (tv precedence decisive)");

    // Negative taus in raw struct also treated as disabled (> 0 guard) in decision rule.
    TauOptions neg_t;
    neg_t.mtp_tau_cont = {-1.0f, -0.0f, 0.0f, 0.0f, 0.0f};
    neg_t.mtp_tau_verify = {-0.1f, -2.0f, 0.0f, 0.0f, 0.0f};
    check(plan_drafts(3, neg_t, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}).asks == 0, "negative or -0.0 taus never trigger ask");

    // NaN / -Inf margin: kernel emits +0.0f -> drops (tv > 0) or stops-keeps (tc > 0) when tau > 0; ignored when tau = 0.
    const float m_nan = kernel_margin(nan, 1.0f), m_ninf = kernel_margin(10.0f, -inf);
    check(m_nan == 0.0f && !std::signbit(m_nan) && m_ninf == 0.0f && !std::signbit(m_ninf),
          "NaN / -Inf logit margins emit exact +0.0f from kernel");
    check(kernel_margin(10.0f, -1e38f) == 0.0f && kernel_margin(3.0f, 3.0f) == 0.0f && kernel_margin(10.0f, -1e37f) > 0.0f,
          "v2 <= -1e38 and ties emit 0.0f while v2=-1e37 emits positive margin");
    check(plan_drafts(3, tv0, {m_nan, 100.0f, 100.0f, 0, 0}).drafts == 0,
          "NaN-sourced 0.0f margin drops draft 0 when tau_verify > 0");
    check(plan_drafts(3, eq_tc, {m_ninf, 100.0f, 100.0f, 0, 0}).drafts == 1,
          "-Inf-sourced 0.0f margin stops-keeps draft 0 when tau_cont > 0");
    check(plan_drafts(3, zero, {m_nan, m_ninf, m_nan, 0, 0}).drafts == 3,
          "0.0f kernel margins ignored when taus are 0 (zero asks)");

    // Stop-token clamping M <= drafts + 1 across every drafts = 0..k with stop token at every reachable slot.
    TauOptions tv_pos = tau_options_from_map({{"B70_NEMOCHONK_MTP_TAU_VERIFY", "2.0"}});
    int stop_cases = 0;
    bool stop_ok = true, parity_under_stop = true;
    for (int target_drafts = 0; target_drafts <= 3; ++target_drafts) {
        // margins chosen so verify rule lands on exact target_drafts (or keeps all for k):
        // to get drafts = d in 0..k-1 via tv at i = d, put margin=0 at i=d and high margins before d.
        std::array<float, kMaxSpec> mm{100.0f, 100.0f, 100.0f, 100.0f, 100.0f};
        if (target_drafts < 3) mm[size_t(target_drafts)] = 0.5f;
        const int k = 3;
        for (int stop_tok_slot = -1; stop_tok_slot <= k; ++stop_tok_slot) {
            MtpSim sim; sim.target.cur_pos = 20; sim.mtp_pos = 19;
            MtpSim ref_sim; ref_sim.target.state = sim.target.state; ref_sim.target.cur_pos = 20; ref_sim.mtp_pos = 19;
            const auto tr = run_mtp_step(sim, 15, 32, 4096, 3, tv_pos, mm, {}, 99, stop_tok_slot);
            if (tr.drafts != target_drafts || tr.M < 1 || tr.M > tr.drafts + 1 || tr.snap != (tr.M > 1)) stop_ok = false;
            const int want_M = (stop_tok_slot >= 1 && stop_tok_slot <= target_drafts) ? stop_tok_slot : (target_drafts + 1);
            if (tr.M != want_M) stop_ok = false;
            // Serial reference for exactly tr.emitted tokens from the same cur_tok = 15:
            int32_t cur = 15;
            std::vector<int32_t> serial;
            for (int t = 0; t < tr.emitted; ++t) {
                const int32_t nx = ref_sim.forward_chunk(&cur, 1);
                serial.push_back(nx);
                cur = nx;
            }
            if (serial != tr.out_tokens || ref_sim.target.state != sim.target.state
                || ref_sim.target.cur_pos != sim.target.cur_pos)
                parity_under_stop = false;
            ++stop_cases;
        }
    }
    check(stop_cases == 20 && stop_ok, "stop-token M clamp 1 <= M <= drafts+1 holds for drafts=0..k and all stop slots");
    check(parity_under_stop, "target state & emitted tokens stay 0-ULP identical to serial forward_chunk with stops");
}

void test_randomized_lossy_free_fuzz() {
    Rng rng(0x10c10abba2026ULL);
    constexpr int kTrials = 10000;
    constexpr int kBatch = 500;   // 20 trials batches -> 20 aggregate checks per invariant (120 total fuzz checks)
    int total_steps = 0;
    for (int batch = 0; batch < kTrials; batch += kBatch) {
        bool bounds_ok = true, m_ok = true, accounting_ok = true, mtp_pos_ok = true, stream_ok = true;
        bool state_parity_ok = true, memcpy_guard_ok = true;
        for (int t = 0; t < kBatch; ++t) {
            const int trial = batch + t;
            const uint32_t seed = uint32_t(trial * 7919 + 13);
            TauOptions opt;
            auto rand_tau = [&]() -> float {
                static const float pool[] = {0.0f, 0.0f, 0.5f, 1.8f, 2.2f, 2.5f, 4.0f};
                const int pick = rng.uniform(0, 39);
                if (pick == 0) return -1.0f;   // defensive raw negative (>0 guard in decision rule)
                if (pick == 1) return -0.0f;
                return pool[rng.uniform(0, 6)];
            };
            for (int i = 0; i < kMaxSpec; ++i) {
                opt.mtp_tau_cont[size_t(i)] = rand_tau();
                opt.mtp_tau_verify[size_t(i)] = rand_tau();
            }
            const int spec = rng.uniform(1, kMaxSpec);
            const int P0 = rng.uniform(1, 12);
            const int target_budget = rng.uniform(24, 48);
            const int max_ctx = P0 + target_budget + kMaxSpec + 4;   // never exceed physical context capacity

            MtpSim spec_sim, serial_sim;
            for (int j = 0; j < 8; ++j) {
                const float init = float(rng.uniform(-40, 40)) * 0.0625f;
                spec_sim.target.state[size_t(j)] = init;
                serial_sim.target.state[size_t(j)] = init;
            }
            spec_sim.target.cur_pos = serial_sim.target.cur_pos = P0;
            spec_sim.mtp_pos = serial_sim.mtp_pos = P0 - 1;

            const int32_t cur0 = int32_t(rng.uniform(2, kVocab - 1));
            int32_t spec_cur = cur0, serial_cur = cur0;
            std::vector<int32_t> serial_tokens;
            std::vector<int32_t> spec_tokens;
            std::vector<int32_t> stop_ids;
            if (rng.uniform(0, 3) == 0) stop_ids = {kEos};
            else if (rng.uniform(0, 7) == 0) stop_ids = {kEot, kEos};

            // Serial reference: exact target_budget one-token forward_chunk calls.
            for (int s = 0; s < target_budget; ++s) {
                const int32_t nx = serial_sim.forward_chunk(&serial_cur, 1);
                serial_tokens.push_back(nx);
                serial_cur = nx;
            }

            int guard_steps = 0;
            while (int(spec_tokens.size()) < target_budget && guard_steps++ < target_budget * 2) {
                std::array<float, kMaxSpec> margins{};
                for (int i = 0; i < kMaxSpec; ++i) {
                    const int mk = rng.uniform(0, 11);
                    if (mk == 0) margins[size_t(i)] = opt.mtp_tau_verify[size_t(i)];    // exact tv equality
                    else if (mk == 1) margins[size_t(i)] = opt.mtp_tau_cont[size_t(i)]; // exact tc equality
                    else if (mk == 2) margins[size_t(i)] = 0.0f;
                    else if (mk == 3) margins[size_t(i)] = -2.5f;
                    else margins[size_t(i)] = float(rng.uniform(0, 80)) * 0.1f;
                }
                const int rem = target_budget - int(spec_tokens.size());
                const int force_stop = rng.uniform(0, 5) == 0 ? rng.uniform(1, spec) : -1;
                const auto tr = run_mtp_step(spec_sim, spec_cur, rem, max_ctx, spec, opt, margins, stop_ids,
                                             int(seed) + guard_steps * 131, force_stop);
                ++total_steps;
                if (tr.drafts < 0 || tr.drafts > spec) bounds_ok = false;
                if (!tr.fallback) {
                    if (tr.M < 1 || tr.M > tr.drafts + 1) m_ok = false;
                    if (tr.snap != (tr.M > 1)) accounting_ok = false;
                    if (tr.plan.drafter_calls < tr.drafts || tr.plan.drafter_calls > spec) bounds_ok = false;
                    if (tr.drafts == 0 && (tr.host_memcpy_calls != 0 || tr.host_memcpy_ints != 0)) memcpy_guard_ok = false;
                    if (tr.host_memcpy_ints != size_t(tr.drafts) || !tr.toks_tail_clean) memcpy_guard_ok = false;
                } else if (tr.M != 1 || tr.drafts != 0 || tr.host_memcpy_calls != 0) {
                    m_ok = false;
                }
                if (tr.out_tokens.empty() || tr.out_tokens.size() != size_t(tr.emitted)
                    || tr.emitted != tr.accepted + 1 || tr.accepted != tr.a || tr.a < 0 || tr.a >= tr.M
                    || tr.proposed != tr.drafts) accounting_ok = false;
                if (spec_sim.mtp_pos != spec_sim.target.cur_pos - 1) mtp_pos_ok = false;
                for (size_t j = 0; j < tr.out_tokens.size(); ++j) {
                    const size_t at = spec_tokens.size() + j;
                    if (at >= serial_tokens.size() || serial_tokens[at] != tr.out_tokens[j]) stream_ok = false;
                }
                for (int32_t x : tr.out_tokens) spec_tokens.push_back(x);
                spec_cur = tr.out_tokens.back();
            }
            // Both consumed exactly target_budget tokens: [cur0, t1 .. t_{target_budget-1}].
            if (spec_tokens.size() != serial_tokens.size() || spec_sim.target.cur_pos != serial_sim.target.cur_pos
                || std::memcmp(spec_sim.target.state.data(), serial_sim.target.state.data(), 8 * sizeof(float)) != 0)
                state_parity_ok = false;
        }
        check(bounds_ok, "fuzz batch: 0 <= drafts <= k holds");
        check(m_ok, "fuzz batch: 1 <= M <= drafts + 1 (and M == 1 on fallback)");
        check(accounting_ok, "fuzz batch: accepted/proposed/emitted/M accounting exact");
        check(memcpy_guard_ok, "fuzz batch: guarded d_tokens+1 memcpy & host tail untouched");
        check(mtp_pos_ok, "fuzz batch: mtp->pos == cur_pos - 1 always");
        check(stream_ok, "fuzz batch: emitted token stream matches serial forward_chunk prefix 0-ULP");
        check(state_parity_ok, "fuzz batch: final target FP32 recurrent state & cur_pos 0-ULP vs serial");
    }
    check(total_steps >= kTrials, "10,000 randomized speculative trials executed (multi-step streams)");
}

// Tight physical context: max_ctx - P - 1 == 0 clamps k to 0 -> 1-token fallback with exact mtp->pos accounting.
void test_tight_context_clamp() {
    MtpSim sim; sim.target.cur_pos = 20; sim.mtp_pos = 19;
    const TauOptions opt = tau_options_from_map({});
    const auto tr = run_mtp_step(sim, 9, 32, 21, 3, opt, {1.0f, 1.0f, 1.0f, 0, 0}, {}, 3);
    check(tr.fallback && tr.drafts == 0 && tr.M == 1 && tr.emitted == 1 && sim.target.cur_pos == 21
          && sim.mtp_pos == 20, "max_ctx = P+1 clamps drafts to 0 via fallback without ctx overflow");
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. MqaV2 0-ULP reference contract: exact MqaKernel operation order vs multi-head shared-KV CPU reference
// ---------------------------------------------------------------------------------------------------------------------

struct F4 { float x, y, z, w; };
F4 load_f4(const float* p) { return {p[0], p[1], p[2], p[3]}; }
F4 load_h4(const uint16_t* p) { return {nc::f16_to_f32(p[0]), nc::f16_to_f32(p[1]), nc::f16_to_f32(p[2]), nc::f16_to_f32(p[3])}; }
void fma_acc(F4& a, const F4& x, const F4& y) { a.x += x.x * y.x; a.y += x.y * y.y; a.z += x.z * y.z; a.w += x.w * y.w; }
float sum4_exact(const F4& a) { return (a.x + a.y) + (a.z + a.w); }

// Lane-exact simulation of MqaKernel (nemochonk_ops.hpp:1583): 64 lanes, float4 dot at i=0..252 step 4,
// sum4(acc) * kAttnScale, per-lane mx over t = lane, lane+64..., lanes[0..63] SLM max fold, nc_exp(s[t] - mx),
// join_lanes ascending l = 0..63 over SLM base kLanes, then serial t = 0..n-1 V accumulation per lane float4.
void mqa_single_kernel_cpu(const float* Q, const uint16_t* K, const uint16_t* V, const int32_t* idx, float* out,
                           int pos, int M) {
    std::vector<float> s(size_t(nc::kDsaTopK));
    for (int m = 0; m < M; ++m) {
        const int seq = pos + m + 1;
        const bool sparse = seq > nc::kDsaTopK;
        const int n = sparse ? nc::kDsaTopK : seq;
        const int32_t* ids = idx + size_t(m) * size_t(nc::kDsaTopK);
        for (int h = 0; h < nc::kHeads; ++h) {
            const float* q = Q + (size_t(m) * nc::kHeads + size_t(h)) * nc::kHeadDim;
            float lane_mx[nc::kLanes], fin_mx[nc::kLanes], lane_acc[nc::kLanes];
            for (int lane = 0; lane < nc::kLanes; ++lane) {
                float mx = -FLT_MAX;
                for (int t = lane; t < n; t += nc::kLanes) {
                    const uint16_t* key = K + size_t(sparse ? ids[t] : t) * nc::kHeadDim;
                    F4 acc{0.0f, 0.0f, 0.0f, 0.0f};
                    for (int i = 0; i < nc::kHeadDim; i += 4) fma_acc(acc, load_f4(q + i), load_h4(key + i));
                    const float v = sum4_exact(acc) * nc::kAttnScale;
                    s[size_t(t)] = v;
                    mx = v > mx ? v : mx;
                }
                lane_mx[lane] = mx;
            }
            // SLM lanes[l] = lane_mx[l]; barrier; every lane folds l = 0..63 starting from its own mx.
            for (int l = 0; l < nc::kLanes; ++l) {
                float mx = lane_mx[l];
                for (int j = 0; j < nc::kLanes; ++j) mx = lane_mx[j] > mx ? lane_mx[j] : mx;
                fin_mx[l] = mx;
            }
            for (int lane = 0; lane < nc::kLanes; ++lane) {
                float acc = 0.0f;
                for (int t = lane; t < n; t += nc::kLanes) {
                    const float e = nc::nc_exp(s[size_t(t)] - fin_mx[lane]);
                    s[size_t(t)] = e;
                    acc += e;
                }
                lane_acc[lane] = acc;
            }
            // join_lanes(it, lanes, kLanes, acc): SLM base kLanes holds lane_acc, ascending sum l = 0..63.
            float total = 0.0f;
            for (int l = 0; l < nc::kLanes; ++l) total += lane_acc[l];
            const float inv = 1.0f / total;
            float* dst = out + (size_t(m) * nc::kHeads + size_t(h)) * nc::kHeadDim;
            for (int lane = 0; lane < nc::kLanes; ++lane) {
                F4 o{0.0f, 0.0f, 0.0f, 0.0f};
                for (int t = 0; t < n; ++t) {
                    const uint16_t* vp = V + size_t(sparse ? ids[t] : t) * nc::kHeadDim + size_t(lane) * 4;
                    const float w = s[size_t(t)] * inv;   // (s[t] * inv) computed once, serial t ascending
                    o.x += w * nc::f16_to_f32(vp[0]);
                    o.y += w * nc::f16_to_f32(vp[1]);
                    o.z += w * nc::f16_to_f32(vp[2]);
                    o.w += w * nc::f16_to_f32(vp[3]);
                }
                dst[size_t(lane) * 4 + 0] = o.x;
                dst[size_t(lane) * 4 + 1] = o.y;
                dst[size_t(lane) * 4 + 2] = o.z;
                dst[size_t(lane) * 4 + 3] = o.w;
            }
        }
    }
}

// Multi-head shared-KV CPU reference: H_TILE query heads share each K and V row load, while preserving each
// head's exact dot sum4 order, lane-local t stride order, SLM lanes max fold, nc_exp, join_lanes sum and serial
// t = 0..n-1 V accumulation order.
void mqa_shared_kv_cpu(const float* Q, const uint16_t* K, const uint16_t* V, const int32_t* idx, float* out,
                       int pos, int M, int h_tile) {
    for (int m = 0; m < M; ++m) {
        const int seq = pos + m + 1;
        const bool sparse = seq > nc::kDsaTopK;
        const int n = sparse ? nc::kDsaTopK : seq;
        const int32_t* ids = idx + size_t(m) * size_t(nc::kDsaTopK);
        for (int h0 = 0; h0 < nc::kHeads; h0 += h_tile) {
            const int ht = std::min(h_tile, nc::kHeads - h0);
            std::vector<float> s_all(size_t(ht) * size_t(n));
            float lane_mx[16][nc::kLanes], fin_mx[16][nc::kLanes], lane_acc[16][nc::kLanes];
            float inv[16];
            for (int lane = 0; lane < nc::kLanes; ++lane) {
                float mx[16];
                for (int hh = 0; hh < ht; ++hh) mx[hh] = -FLT_MAX;
                for (int t = lane; t < n; t += nc::kLanes) {
                    const uint16_t* key = K + size_t(sparse ? ids[t] : t) * nc::kHeadDim;
                    F4 acc[16];
                    for (int hh = 0; hh < ht; ++hh) acc[hh] = F4{0.0f, 0.0f, 0.0f, 0.0f};
                    for (int i = 0; i < nc::kHeadDim; i += 4) {
                        const F4 kv = load_h4(key + i);   // K row segment loaded ONCE, shared by all ht heads
                        for (int hh = 0; hh < ht; ++hh) {
                            const float* q = Q + (size_t(m) * nc::kHeads + size_t(h0 + hh)) * nc::kHeadDim + i;
                            fma_acc(acc[hh], load_f4(q), kv);
                        }
                    }
                    for (int hh = 0; hh < ht; ++hh) {
                        const float v = sum4_exact(acc[hh]) * nc::kAttnScale;
                        s_all[size_t(hh) * size_t(n) + size_t(t)] = v;
                        mx[hh] = v > mx[hh] ? v : mx[hh];
                    }
                }
                for (int hh = 0; hh < ht; ++hh) lane_mx[hh][lane] = mx[hh];
            }
            for (int hh = 0; hh < ht; ++hh) {
                for (int l = 0; l < nc::kLanes; ++l) {
                    float mx = lane_mx[hh][l];
                    for (int j = 0; j < nc::kLanes; ++j) mx = lane_mx[hh][j] > mx ? lane_mx[hh][j] : mx;
                    fin_mx[hh][l] = mx;
                }
            }
            for (int lane = 0; lane < nc::kLanes; ++lane) {
                float lacc[16] = {};
                for (int t = lane; t < n; t += nc::kLanes) {
                    for (int hh = 0; hh < ht; ++hh) {
                        float& sv = s_all[size_t(hh) * size_t(n) + size_t(t)];
                        const float e = nc::nc_exp(sv - fin_mx[hh][lane]);
                        sv = e;
                        lacc[hh] += e;
                    }
                }
                for (int hh = 0; hh < ht; ++hh) lane_acc[hh][lane] = lacc[hh];
            }
            for (int hh = 0; hh < ht; ++hh) {
                float total = 0.0f;
                for (int l = 0; l < nc::kLanes; ++l) total += lane_acc[hh][l];
                inv[hh] = 1.0f / total;
            }
            for (int lane = 0; lane < nc::kLanes; ++lane) {
                F4 o[16];
                for (int hh = 0; hh < ht; ++hh) o[hh] = F4{0.0f, 0.0f, 0.0f, 0.0f};
                for (int t = 0; t < n; ++t) {
                    const uint16_t* vp = V + size_t(sparse ? ids[t] : t) * nc::kHeadDim + size_t(lane) * 4;
                    const float v0 = nc::f16_to_f32(vp[0]), v1 = nc::f16_to_f32(vp[1]);
                    const float v2 = nc::f16_to_f32(vp[2]), v3 = nc::f16_to_f32(vp[3]);   // V loaded ONCE
                    for (int hh = 0; hh < ht; ++hh) {
                        const float w = s_all[size_t(hh) * size_t(n) + size_t(t)] * inv[hh];
                        o[hh].x += w * v0;
                        o[hh].y += w * v1;
                        o[hh].z += w * v2;
                        o[hh].w += w * v3;
                    }
                }
                for (int hh = 0; hh < ht; ++hh) {
                    float* dst = out + (size_t(m) * nc::kHeads + size_t(h0 + hh)) * nc::kHeadDim + size_t(lane) * 4;
                    dst[0] = o[hh].x; dst[1] = o[hh].y; dst[2] = o[hh].z; dst[3] = o[hh].w;
                }
            }
        }
    }
}

uint16_t f32_to_f16_bits(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return uint16_t(sign);   // only used for small test values -> flush to signed zero
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

void test_mqa_v2_reference() {
    const int max_ctx = nc::kDsaTopK + 1200;
    const size_t k_elems = size_t(max_ctx) * nc::kHeadDim;
    std::vector<uint16_t> K(k_elems), V(k_elems);
    std::vector<float> Q(size_t(8) * nc::kHeads * nc::kHeadDim);
    std::vector<int32_t> idx(size_t(8) * nc::kDsaTopK);

    struct Case { const char* name; int pos, M, mode; };
    std::vector<Case> cases;
    // Required n = 1, 63, 64, 65, 512, 1024 (dense seq = n for M=1), each with normal, ties, extreme & poison-idx modes.
    for (int n : {1, 63, 64, 65, 512, 1024}) {
        cases.push_back({"dense-n-normal", n - 1, 1, 0});
        cases.push_back({"dense-n-ties-zeros", n - 1, 1, 1});
        cases.push_back({"dense-n-extreme", n - 1, 1, 2});
        cases.push_back({"dense-n-idx-poison", n - 1, 1, 3});
    }
    // Multi-row M=4 straddling lane boundaries 63/64/65 and the dense->sparse kDsaTopK boundary.
    cases.push_back({"dense-M4-63-66", 62, 4, 0});
    cases.push_back({"dense-M4-64-67-ties", 63, 4, 1});
    cases.push_back({"boundary-dense-to-sparse", nc::kDsaTopK - 2, 4, 0});
    cases.push_back({"boundary-dense-to-sparse-ties", nc::kDsaTopK - 2, 4, 1});
    cases.push_back({"boundary-dense-to-sparse-extreme", nc::kDsaTopK - 2, 4, 2});
    // Pure sparse cases (seq > kDsaTopK, n = kDsaTopK) using non-trivial idx permutations.
    cases.push_back({"sparse-2049", nc::kDsaTopK, 2, 0});
    cases.push_back({"sparse-2049-ties", nc::kDsaTopK, 2, 1});
    cases.push_back({"sparse-3001-extreme", 3000, 1, 2});
    cases.push_back({"sparse-3001", 3000, 1, 0});

    check(std::signbit(nc::f16_to_f32(0x8000u)) && !std::signbit(nc::f16_to_f32(0x0000u)), "f16 signed zero probe");
    int case_count = 0, shared_checks = 0, ref_checks = 0, negzero_inputs = 0;
    for (const Case& c : cases) {
        Rng r(uint64_t(c.pos) * 1315423911ULL + uint64_t(c.M) * 2654435761ULL + uint64_t(c.mode + 7) * 97ULL);
        for (size_t j = 0; j < k_elems; ++j) {
            const int sel = int(j % 64);
            uint16_t kh = f32_to_f16_bits(r.uniform(-32, 32) * 0.0625f);
            uint16_t vh = f32_to_f16_bits(r.uniform(-32, 32) * 0.0625f);
            if (c.mode == 0 || c.mode == 3) {
                if (sel == 0) kh = 0x0000u;         // +0.0 half
                if (sel == 1) kh = 0x8000u;         // -0.0 half
                if (sel == 2) vh = 0x8000u;         // -0.0 V
                if (sel == 3) vh = 0x0000u;
            }
            K[j] = kh;
            V[j] = vh;
        }
        ++negzero_inputs;   // K and V above contain both +0.0 (0x0000) and -0.0 (0x8000) rows

        for (size_t j = 0; j < Q.size(); ++j) {
            float q = r.uniform(-32, 32) * 0.125f;
            if (c.mode == 2) q *= (j % 7 == 0) ? 512.0f : 0.015625f;   // extreme logit spread -> nc_exp tails
            if (j % 97 == 0) q = -0.0f;
            Q[j] = q;
        }
        if (c.mode == 1) {
            // Exact ties: copy K row 0 into many rows and replicate Q head 0 across heads.
            for (int row = 1; row < 64; row += 3)
                std::memcpy(K.data() + size_t(row) * nc::kHeadDim, K.data(), size_t(nc::kHeadDim) * sizeof(uint16_t));
            for (int m = 0; m < c.M; ++m)
                for (int h = 1; h < nc::kHeads; ++h)
                    std::memcpy(Q.data() + (size_t(m) * nc::kHeads + size_t(h)) * nc::kHeadDim,
                                Q.data() + (size_t(m) * nc::kHeads) * nc::kHeadDim, size_t(nc::kHeadDim) * sizeof(float));
        }
        if (c.mode == 2) {
            // Duplicate extreme K rows to create exact ties at extreme magnitude as well.
            for (int row = 1; row < nc::kDsaTopK; row += 5)
                std::memcpy(K.data() + size_t(row) * nc::kHeadDim, K.data() + size_t(row + 1) * nc::kHeadDim,
                            size_t(nc::kHeadDim) * sizeof(uint16_t));
        }
        // idx rows: valid permutations of [0, max_ctx) for sparse; poisoned (-1) for pure-dense poison tests
        // to prove dense MqaKernel never dereferences idx.
        const int max_seq = c.pos + c.M + 1;
        if (c.mode == 3 && max_seq <= nc::kDsaTopK) {
            for (int32_t& v : idx) v = -1;
        } else {
            for (int m = 0; m < c.M; ++m) {
                int32_t* row = idx.data() + size_t(m) * nc::kDsaTopK;
                for (int t = 0; t < nc::kDsaTopK; ++t) row[t] = t % max_ctx;
                for (int t = nc::kDsaTopK - 1; t > 0; --t) std::swap(row[t], row[r.uniform(0, t)]);
            }
        }

        const size_t out_n = size_t(c.M) * nc::kHeads * nc::kHeadDim;
        std::vector<float> out_single(out_n), out_ref(out_n), out_shared(out_n);
        mqa_single_kernel_cpu(Q.data(), K.data(), V.data(), idx.data(), out_single.data(), c.pos, c.M);
        nc::ref::mqa(Q.data(), K.data(), V.data(), idx.data(), out_ref.data(), c.pos, c.M);
        check(std::memcmp(out_single.data(), out_ref.data(), out_n * sizeof(float)) == 0,
              std::string(c.name) + ": lane-exact MqaKernel CPU model 0-ULP matches nc::ref::mqa");
        ++ref_checks;

        bool all_ht_exact = true;
        for (int ht : {1, 2, 4}) {
            std::fill(out_shared.begin(), out_shared.end(), 0.0f);
            mqa_shared_kv_cpu(Q.data(), K.data(), V.data(), idx.data(), out_shared.data(), c.pos, c.M, ht);
            if (std::memcmp(out_shared.data(), out_single.data(), out_n * sizeof(float)) != 0) {
                all_ht_exact = false;
                std::fprintf(stderr, "  MQA memcmp mismatch case=%s ht=%d\n", c.name, ht);
            }
            ++shared_checks;
        }
        check(all_ht_exact, std::string(c.name) + ": shared-KV H_TILE in {1,2,4} 0-ULP memcmp == 0 vs single-head");
        ++case_count;
    }
    check(case_count == 33 && shared_checks == case_count * 3 && ref_checks == case_count && negzero_inputs == case_count,
          "all 33 MQA configurations (n=1,63,64,65,512,1024, dense/boundary/sparse, signed zeros, ties, extremes) checked");
}

}  // namespace

int main() {
    test_tau_env_parser();
    test_decision_edges();
    test_tight_context_clamp();
    test_randomized_lossy_free_fuzz();
    test_mqa_v2_reference();
    std::printf("NEMOCHONK_NC10_CPU %s checks=%d failures=%d\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
