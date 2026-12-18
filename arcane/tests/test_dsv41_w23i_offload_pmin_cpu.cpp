// test_dsv41_w23i_offload_pmin_cpu.cpp — Wave-23I Track A gate for the DeepSeek-V4.1-Flash-1214 offload-aware DSpark
// draft width: the four Tier-0-share bands of dsv41_dspark::resolve_offload_pmin (off / moderate / heavy-mid / tight)
// at and around every edge, B70_DSV41_OFFLOAD_AUTO_PMIN=0, the per-knob user-override matrix (DSPARK_PMIN /
// LOSSLESS_PMIN keep the cutoffs, DSPARK_CUM_PMIN keeps cum_p_min, DSPARK_MIN_ND / MTP_MIN_ND keep min_nd), the
// B70_DSV41_OFFLOAD_* replacement variables and their rejection of junk, parse_min_nd / min_nd_user_set, and
// select_verify_proposals under every band's policy against an independent prefix-product reference, including the
// empty draft min_nd 0 allows (the DDTree builder turns it into the anchor-only M = 1 chain; ConfidenceStats counts it
// as width 0 without dividing by zero).
//
// Host-only (-DB70_SHARED_HOST_ONLY), g++ -O2 and ASan/UBSan, driven by test_dsv41_w23i_offload_pmin_cpu.py. This
// compiles the production headers, not a copy. The drafter's set_offload_vram_fraction (SYCL) only forwards
// getenv values to resolve_offload_pmin and applies the three set_* fields; apply() below mirrors that.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/deepseek41_dspark.hpp"
#include "../src/models/deepseek41_dspark_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ds = b70::dsv41_dspark;
namespace vw = b70::dsv41_verify_width;

static_assert(ds::kOffloadMaxMinNd == ds::kBlockSize);

int g_fail = 0;
long g_checks = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                             \
    } while (0)

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

// Returns the invalid_argument message, or "" when nothing was thrown.
template<class F>
std::string thrown(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what()[0] ? e.what() : "?";
    }
    return {};
}

bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

// Independent band table, written from the Wave-23I brief (not from offload_regime); Wave-23J moved the heavy-mid /
// moderate edge from 0.62 to 0.65.
struct Want {
    bool active;
    float lossless, balanced, cum;
    int min_nd;
};
Want expected_band(float f) {
    if (!(f >= 0.0f) || f >= 0.990f) return {false, 0.0f, 0.0f, 0.0f, 1};
    if (f >= 0.650f) return {true, 0.55f, 0.55f, 0.0f, 1};
    if (f >= 0.500f) return {true, 0.55f, 0.55f, 0.55f, 0};
    return {true, 0.75f, 0.75f, 0.0f, 0};
}

const float kFracs[] = {
    -kInf, -1.0f, -0.1f, -0.0f, 0.0f, std::nextafter(0.0f, 1.0f), 0.1f, 0.282f, 0.369f, 0.499f,
    std::nextafter(0.50f, 0.0f), 0.500f, std::nextafter(0.50f, 1.0f), 0.55f, 0.585f, 0.619f,
    std::nextafter(0.62f, 0.0f), 0.620f, std::nextafter(0.62f, 1.0f), 0.625f, 0.649f,
    std::nextafter(0.65f, 0.0f), 0.650f, std::nextafter(0.65f, 1.0f), 0.667f, 0.9f, 0.989f,
    std::nextafter(0.99f, 0.0f), 0.990f, std::nextafter(0.99f, 1.0f), 0.999f, 1.0f, 1.5f, kInf, kNan,
};

// ---- 1. Band table, edges, AUTO_PMIN=0, inactive regimes ignore every offload variable ------------------------------
int test_bands() {
    int cases = 0;
    for (float f : kFracs) {
        ++cases;
        const Want w = expected_band(f);
        const auto r = ds::resolve_offload_pmin(f, true, false);
        CHECK(r.active == w.active);
        CHECK(r.set_cutoffs == w.active && r.set_cum_p_min == w.active && r.set_min_nd == w.active);
        if (w.active) {
            CHECK(same(r.lossless, w.lossless) && same(r.balanced, w.balanced));
            CHECK(same(r.cum_p_min, w.cum) && r.min_nd == w.min_nd);
            const auto band = ds::offload_regime(f);
            CHECK(same(band.lossless, w.lossless) && same(band.balanced, w.balanced) && same(band.cum_p_min, w.cum) &&
                  band.min_nd == w.min_nd);
        }
        // AUTO_PMIN=0 disables everything, whatever the share, the user flags or the offload variables hold.
        for (int u = 0; u < 8; ++u) {
            const auto off = ds::resolve_offload_pmin(f, false, u & 1, "junk", "2", "-1", "x", u & 2, u & 4);
            CHECK(!off.active && !off.set_cutoffs && !off.set_cum_p_min && !off.set_min_nd);
        }
        // Offload off (or a NaN / negative share): the offload variables are not even parsed.
        if (!w.active) {
            const auto r2 = ds::resolve_offload_pmin(f, true, false, "junk", "2", "-1", "x");
            CHECK(!r2.active);
        }
    }
    // The measured splits land in their bands.
    ++cases;
    CHECK(!ds::resolve_offload_pmin(1.0f, true, false).active);               // 6x UD-IQ2_XXS, offload off
    auto r = ds::resolve_offload_pmin(0.667f, true, false);                    // 4x UD-IQ2_XXS
    CHECK(r.lossless == 0.55f && r.balanced == 0.55f && r.cum_p_min == 0.0f && r.min_nd == 1);
    for (float f : {0.585f, 0.625f}) {                                          // 6x UD-Q3_K_XL (23I, 23J est.)
        r = ds::resolve_offload_pmin(f, true, false);
        CHECK(r.lossless == 0.55f && r.balanced == 0.55f && r.cum_p_min == 0.55f && r.min_nd == 0);
    }
    // Wave-23J edge: 0.649 is heavy-mid, 0.65 is moderate.
    r = ds::resolve_offload_pmin(0.649f, true, false);
    CHECK(r.cum_p_min == 0.55f && r.min_nd == 0);
    r = ds::resolve_offload_pmin(0.65f, true, false);
    CHECK(r.lossless == 0.55f && r.balanced == 0.55f && r.cum_p_min == 0.0f && r.min_nd == 1);
    for (float f : {0.369f, 0.282f}) {                                          // 4x UD-Q3_K_XL, 2x UD-IQ2_XXS
        r = ds::resolve_offload_pmin(f, true, false);
        CHECK(r.lossless == 0.75f && r.balanced == 0.75f && r.cum_p_min == 0.0f && r.min_nd == 0);
    }
    // Offload off leaves the attach defaults alone.
    ++cases;
    ds::ConfidenceStats<5> c(5, false, nullptr, nullptr, nullptr);
    CHECK(c.cutoff(false) == vw::kDefaultLosslessPMin && c.cutoff(true) == vw::kDefaultBalancedPMin);
    return cases;
}

// ---- 2. Per-knob user overrides x offload variables -----------------------------------------------------------------
int test_overrides() {
    int cases = 0;
    const float fracs[] = {0.0f, 0.369f, 0.499f, 0.5f, 0.585f, 0.619f, 0.62f, 0.625f, 0.649f, 0.65f, 0.667f, 0.989f};
    const char* const ll_vals[] = {nullptr, "", "0.6", "1"};
    const char* const bl_vals[] = {nullptr, "", "0.35", "0"};
    const char* const cum_vals[] = {nullptr, "", "0.4", "0"};
    const char* const nd_vals[] = {nullptr, "", "3", "0", "5"};
    const auto as_float = [](const char* s, float d) { return (s && *s) ? std::strtof(s, nullptr) : d; };
    const auto as_int = [](const char* s, int d) { return (s && *s) ? std::atoi(s) : d; };
    for (float f : fracs) {
        const Want w = expected_band(f);
        for (int u = 0; u < 8; ++u) {
            const bool uc = u & 1, ucum = u & 2, und = u & 4;
            for (const char* ll : ll_vals)
                for (const char* bl : bl_vals)
                    for (const char* cm : cum_vals)
                        for (const char* nd : nd_vals) {
                            ++cases;
                            const auto r = ds::resolve_offload_pmin(f, true, uc, ll, bl, cm, nd, ucum, und);
                            CHECK(r.set_cutoffs == !uc && r.set_cum_p_min == !ucum && r.set_min_nd == !und);
                            CHECK(r.active == (!uc || !ucum || !und));
                            if (!uc)
                                CHECK(same(r.lossless, as_float(ll, w.lossless)) &&
                                      same(r.balanced, as_float(bl, w.balanced)));
                            if (!ucum) CHECK(same(r.cum_p_min, as_float(cm, w.cum)));
                            if (!und) CHECK(r.min_nd == as_int(nd, w.min_nd));
                        }
        }
    }
    // A knob the user kept does not read its offload variable, so junk there is ignored ...
    ++cases;
    for (float f : {0.3f, 0.55f, 0.7f}) {
        CHECK(thrown([&] { (void)ds::resolve_offload_pmin(f, true, true, "junk", "-1", nullptr, nullptr); }).empty());
        CHECK(thrown([&] { (void)ds::resolve_offload_pmin(f, true, false, nullptr, nullptr, "x", nullptr, true); })
                  .empty());
        CHECK(thrown([&] {
                  (void)ds::resolve_offload_pmin(f, true, false, nullptr, nullptr, nullptr, "x", false, true);
              }).empty());
        const auto all = ds::resolve_offload_pmin(f, true, true, "junk", "junk", "junk", "junk", true, true);
        CHECK(!all.active);
    }
    // ... while a knob the policy owns rejects it and names its variable.
    ++cases;
    CHECK(thrown([] { (void)ds::resolve_offload_pmin(0.3f, true, false, "junk"); }).find("OFFLOAD_LOSSLESS_PMIN") !=
          std::string::npos);
    CHECK(thrown([] { (void)ds::resolve_offload_pmin(0.3f, true, false, nullptr, "junk"); })
              .find("OFFLOAD_BALANCED_PMIN") != std::string::npos);
    CHECK(thrown([] { (void)ds::resolve_offload_pmin(0.3f, true, true, nullptr, nullptr, "junk"); })
              .find("OFFLOAD_CUM_PMIN") != std::string::npos);
    CHECK(thrown([] { (void)ds::resolve_offload_pmin(0.3f, true, true, nullptr, nullptr, nullptr, "junk", true); })
              .find("OFFLOAD_MIN_ND") != std::string::npos);
    return cases;
}

// ---- 3. Invalid values -----------------------------------------------------------------------------------------------
int test_invalid() {
    int cases = 0;
    const char* const bad_p[] = {"-0.1", "-1", "1.01", "2", "nan", "NaN", "inf", "-inf", "x", " 0.5", "0.5 ",
                                 "\t0.5", "0.5x", "0x", "1e-50", "--0.5", "0.5\n", "."};
    for (const char* b : bad_p)
        for (float f : {0.2f, 0.55f, 0.8f}) {
            ++cases;
            CHECK(!thrown([&] { (void)ds::resolve_offload_pmin(f, true, false, b); }).empty());
            CHECK(!thrown([&] { (void)ds::resolve_offload_pmin(f, true, false, nullptr, b); }).empty());
            CHECK(!thrown([&] { (void)ds::resolve_offload_pmin(f, true, false, nullptr, nullptr, b); }).empty());
        }
    const char* const bad_nd[] = {"-1", "-0", "6", "10", "99999999999999999999", "x", " 1", "1 ", "1.0", "+1",
                                  "0x1", "1e0", "nan", "\n", "1\n", "\xd9\xa3"};
    for (const char* b : bad_nd)
        for (float f : {0.2f, 0.55f, 0.8f}) {
            ++cases;
            CHECK(!thrown([&] { (void)ds::resolve_offload_pmin(f, true, false, nullptr, nullptr, nullptr, b); })
                       .empty());
        }
    // Valid edges: [0, 1] for the cutoffs, 0..5 for min_nd, leading zeros allowed.
    ++cases;
    auto r = ds::resolve_offload_pmin(0.3f, true, false, "0", "1", "1", "0");
    CHECK(r.lossless == 0.0f && r.balanced == 1.0f && r.cum_p_min == 1.0f && r.min_nd == 0);
    r = ds::resolve_offload_pmin(0.3f, true, false, nullptr, nullptr, nullptr, "05");
    CHECK(r.min_nd == 5);
    r = ds::resolve_offload_pmin(0.3f, true, false, nullptr, nullptr, nullptr, "00");
    CHECK(r.min_nd == 0);
    return cases;
}

// ---- 4. Helpers in deepseek41_verify_width.hpp -----------------------------------------------------------------------
int test_helpers() {
    int cases = 0;
    for (int mx = 0; mx <= 7; ++mx) {
        ++cases;
        CHECK(vw::parse_min_nd(nullptr, 1, mx, "e") == 1);
        CHECK(vw::parse_min_nd(nullptr, -3, mx, "e") == -3);   // fallback is the caller's
        for (int v = 0; v <= 12; ++v) {
            const std::string s = std::to_string(v);
            if (v <= mx) CHECK(vw::parse_min_nd(s.c_str(), 1, mx, "e") == v);
            else CHECK(thrown([&] { (void)vw::parse_min_nd(s.c_str(), 1, mx, "e"); }) == "e");
        }
        CHECK(thrown([&] { (void)vw::parse_min_nd("", 1, mx, "e"); }) == "e");
    }
    ++cases;
    CHECK(thrown([] { (void)vw::parse_min_nd("0", 1, -1, "e"); }) == "e");
    CHECK(vw::parse_min_nd(nullptr, 2, -1, "e") == 2);
    CHECK(vw::parse_min_nd("2147483647", 1, std::numeric_limits<int>::max(), "e") ==
          std::numeric_limits<int>::max());
    CHECK(thrown([] { (void)vw::parse_min_nd("2147483648", 1, std::numeric_limits<int>::max(), "e"); }) == "e");
    CHECK(thrown([] { (void)vw::parse_min_nd("9999999999", 1, std::numeric_limits<int>::max(), "e"); }) == "e");
    // parse_cum_p_min keeps its Wave-21 defaults and message.
    ++cases;
    CHECK(vw::parse_cum_p_min(nullptr) == 0.0f && vw::parse_cum_p_min("0.15") == 0.15f);
    CHECK(vw::parse_cum_p_min(nullptr, 0.55f, "e") == 0.55f);
    CHECK(thrown([] { (void)vw::parse_cum_p_min("x"); }).find("B70_DSV41_DSPARK_CUM_PMIN") != std::string::npos);
    CHECK(thrown([] { (void)vw::parse_cum_p_min("x", 0.0f, "e"); }) == "e");
    // min_nd_user_set mirrors read_min_nd: DSPARK_MIN_ND, else MTP_MIN_ND, empty = unset.
    ++cases;
    CHECK(!vw::min_nd_user_set(nullptr, nullptr) && !vw::min_nd_user_set("", "") && !vw::min_nd_user_set("", nullptr));
    CHECK(vw::min_nd_user_set("0", nullptr) && vw::min_nd_user_set(nullptr, "2") && vw::min_nd_user_set("", "1") &&
          vw::min_nd_user_set("1", "1"));
    return cases;
}

// ---- 5. select_verify_proposals under each band, min_nd 0 empties ----------------------------------------------------
// Reference: the longest prefix whose every row at or past min_nd passes p_min and the running product cutoff. The
// product is recomputed from row 0 for each n (left to right, like the drafter), not carried.
int reference_width(const float* conf, int produced, float p_min, int min_nd, float cum_p_min) {
    if (produced <= 0) return 0;
    const bool any = p_min > 0.0f || cum_p_min > 0.0f;
    if (!any) return produced;
    for (int n = 0; n < produced; ++n) {
        if (n < min_nd) continue;
        if (p_min > 0.0f && !(conf[n] >= p_min)) return n;
        if (cum_p_min > 0.0f) {
            double prod = 1.0;
            for (int i = 0; i <= n; ++i)
                prod = (std::isfinite(conf[i]) && conf[i] >= 0.0f) ? prod * double(std::min(conf[i], 1.0f)) : 0.0;
            if (!(prod >= double(cum_p_min))) return n;
        }
    }
    return produced;
}

int test_select() {
    int cases = 0;
    const float grid[] = {0.0f, 0.2f, 0.5499f, 0.55f, 0.7499f, 0.75f, 0.8f, 0.95f, 1.0f, kNan};
    constexpr int G = int(sizeof(grid) / sizeof(grid[0]));
    std::array<long, 4> zero_hits{}, full_hits{};
    int b = 0;
    for (float frac : {0.369f, 0.585f, 0.667f, 1.0f}) {
        auto r = ds::resolve_offload_pmin(frac, true, false);
        // Offload off keeps the attach defaults.
        const float ll = r.active ? r.lossless : vw::kDefaultLosslessPMin;
        const float bl = r.active ? r.balanced : vw::kDefaultBalancedPMin;
        const float cum = r.active ? r.cum_p_min : 0.0f;
        const int min_nd = r.active ? r.min_nd : 1;
        for (float p : {ll, bl}) {
            for (int nd = 1; nd <= 5; ++nd) {
                // Every grid pattern for nd <= 3, a deterministic sweep of patterns above that.
                const long total = nd <= 3 ? long(std::pow(G, nd)) : 4000;
                uint64_t lcg = 0x9e3779b97f4a7c15ull ^ uint64_t(nd * 131 + b);
                for (long k = 0; k < total; ++k) {
                    float conf[5]{};
                    long code = k;
                    for (int i = 0; i < nd; ++i) {
                        int idx;
                        if (nd <= 3) {
                            idx = int(code % G);
                            code /= G;
                        } else {
                            lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
                            idx = int((lcg >> 33) % uint64_t(G));
                        }
                        conf[i] = grid[idx];
                    }
                    const vw::VerifyWidthPolicy policy{p, min_nd, std::min(3, nd - 1), 0.0f, nd, cum};
                    const int got = vw::select_verify_proposals(conf, nd, policy);
                    const int want = reference_width(conf, nd, p, min_nd, cum);
                    ++cases;
                    CHECK(got == want);
                    CHECK(got >= 0 && got <= nd && got >= std::min(min_nd, nd));
                    if (got == 0) ++zero_hits[size_t(b)];
                    if (got == nd) ++full_hits[size_t(b)];
                    // No confidence buffer (need_conf false) keeps the whole block.
                    CHECK(vw::select_verify_proposals(nullptr, nd, policy) == nd);
                }
            }
        }
        ++b;
    }
    // Tight and heavy-mid (min_nd 0) can empty a block and also keep a full one; moderate and offload off never
    // empty one (min_nd 1).
    CHECK(zero_hits[0] > 0 && zero_hits[1] > 0 && zero_hits[2] == 0 && zero_hits[3] == 0);
    for (long h : full_hits) CHECK(h > 0);
    // Hand cases at the band edges.
    ++cases;
    const auto width = [](float frac, bool balanced, std::initializer_list<float> c) {
        const auto r = ds::resolve_offload_pmin(frac, true, false);
        const std::vector<float> v(c);
        const vw::VerifyWidthPolicy policy{balanced ? r.balanced : r.lossless, r.min_nd, 3, 0.0f, int(v.size()),
                                           r.cum_p_min};
        return vw::select_verify_proposals(v.data(), int(v.size()), policy);
    };
    CHECK(width(0.369f, false, {0.7499f, 1, 1, 1, 1}) == 0);   // tight: weak row 0 -> anchor only
    CHECK(width(0.369f, false, {0.75f, 0.75f, 0.74f, 1, 1}) == 2);
    CHECK(width(0.369f, true, {1, 1, 1, 1, 1}) == 5);
    CHECK(width(0.585f, false, {0.5f, 1, 1, 1, 1}) == 0);     // heavy-mid: p_min 0.55 and cum 0.55 at row 0
    CHECK(width(0.585f, false, {0.9f, 0.6f, 1, 1, 1}) == 1);  // 0.9 * 0.6 = 0.54 < 0.55
    CHECK(width(0.585f, false, {0.9f, 0.62f, 0.99f, 0.98f, 1}) == 3);  // 0.558, 0.5524, then 0.5414 < 0.55
    CHECK(width(0.667f, false, {0.0f, 1, 1, 1, 1}) == 5);     // moderate: min_nd 1 keeps a weak row 0
    CHECK(width(0.667f, false, {0.0f, 0.5f, 1, 1, 1}) == 1);
    CHECK(width(0.667f, true, {1, 0.5f, 1, 1, 1}) == 1);
    return cases;
}

// ---- 6. Empty drafts downstream: DDTree anchor-only chain, ConfidenceStats width 0 -----------------------------------
int test_empty_draft() {
    int cases = 0;
    ++cases;
    const int32_t alt[2] = {7, 8};
    const float conf[2] = {0.6f, 0.6f};
    for (int branch : {1, 2})
        for (int cap : {0, 1, 4}) {
            const auto t = ds::build_dspark_tree(42, nullptr, 0, alt, 0, cap, branch, ds::kVocab, conf);
            CHECK(t.M == 1 && t.tok[0] == 42 && t.n_spine == 0 && t.is_chain());
        }
    ++cases;
    for (bool enabled : {false, true}) {
        ds::ConfidenceStats<5> c(5, enabled, nullptr, nullptr, nullptr);
        const auto r = ds::resolve_offload_pmin(0.369f, true, false);
        c.set_base_cutoffs(r.lossless, r.balanced);
        c.set_quality_mode(0);
        const float scores[5] = {0.1f, 0.9f, 0.9f, 0.9f, 0.9f};
        c.observe_draft(0, 5, scores);   // a full block computed, none proposed
        c.observe_draft(0, 0, nullptr);  // a rejected block
        c.observe_accepted(0, 0);
        c.set_quality_mode(1);
        c.observe_draft(0, 3, scores);
        const auto& life = c.lifetime();
        if (enabled) {
            CHECK(life.draft_calls == 3 && life.proposed == 0 && life.hist[0] == 3 && life.samples[0] == 2);
            CHECK(life.observations == 1 && life.verified == 0 && life.verified_hist[0] == 1);
            CHECK(c.mode_counts(0).draft_calls == 2 && c.mode_counts(1).draft_calls == 1);
        } else {
            CHECK(life.draft_calls == 0);
        }
        std::FILE* sink = std::tmpfile();
        CHECK(sink != nullptr);
        if (sink) {
            c.print(sink);
            CHECK(std::ftell(sink) >= 0 && (std::ftell(sink) > 0) == enabled);
            std::fclose(sink);
        }
        CHECK(c.cutoff(false) == 0.75f && c.cutoff(true) == 0.75f && c.effective_p_min() == 0.75f);
    }
    return cases;
}

// ---- 7. The drafter's application of the result (mirror of set_offload_vram_fraction) -------------------------------
struct DrafterKnobs {
    ds::ConfidenceStats<5> conf;
    int min_nd;
    float cum_p_min;
};
bool apply(DrafterKnobs& d, const ds::OffloadPMin& r) {
    if (!r.active) return false;
    if (r.set_cutoffs) d.conf.set_base_cutoffs(r.lossless, r.balanced);
    if (r.set_cum_p_min) d.cum_p_min = r.cum_p_min;
    if (r.set_min_nd) d.min_nd = r.min_nd;
    return true;
}

int test_apply() {
    int cases = 0;
    // User PMIN=0.4 + DSPARK_CUM_PMIN=0.2 + DSPARK_MIN_ND=2 on the heavy-mid band: every knob is the user's.
    ++cases;
    {
        DrafterKnobs d{ds::ConfidenceStats<5>(5, false, "0.4", nullptr, nullptr), 2, 0.2f};
        const auto r = ds::resolve_offload_pmin(0.585f, true, d.conf.user_cutoffs(), nullptr, nullptr, nullptr,
                                                nullptr, true, vw::min_nd_user_set("2", nullptr));
        CHECK(!apply(d, r));
        CHECK(d.conf.cutoff(false) == 0.4f && d.conf.cutoff(true) == 0.4f && d.cum_p_min == 0.2f && d.min_nd == 2);
    }
    // User LOSSLESS_PMIN only: cutoffs stay, cum_p_min / min_nd follow the tight band.
    ++cases;
    {
        DrafterKnobs d{ds::ConfidenceStats<5>(5, false, nullptr, "0.6", nullptr), 1, 0.0f};
        const float speed = d.conf.cutoff_for_mode(2);
        const auto r = ds::resolve_offload_pmin(0.369f, true, d.conf.user_cutoffs());
        CHECK(apply(d, r));
        CHECK(d.conf.cutoff(false) == 0.6f && d.conf.cutoff(true) == vw::kDefaultBalancedPMin);
        CHECK(d.cum_p_min == 0.0f && d.min_nd == 0 && d.conf.cutoff_for_mode(2) == speed);
    }
    // No user knobs, moderate band: only the balanced cutoff moves (0.30 -> 0.55); lossless 0.50 -> 0.55.
    ++cases;
    {
        DrafterKnobs d{ds::ConfidenceStats<5>(5, false, nullptr, nullptr, nullptr), 1, 0.0f};
        CHECK(apply(d, ds::resolve_offload_pmin(0.667f, true, d.conf.user_cutoffs())));
        CHECK(d.conf.cutoff(false) == 0.55f && d.conf.cutoff(true) == 0.55f && d.cum_p_min == 0.0f && d.min_nd == 1);
    }
    // Offload off: nothing moves even with every offload variable set.
    ++cases;
    {
        DrafterKnobs d{ds::ConfidenceStats<5>(5, false, nullptr, nullptr, nullptr), 1, 0.0f};
        CHECK(!apply(d, ds::resolve_offload_pmin(1.0f, true, false, "0.9", "0.9", "0.9", "0")));
        CHECK(d.conf.cutoff(false) == 0.50f && d.conf.cutoff(true) == 0.30f && d.cum_p_min == 0.0f && d.min_nd == 1);
    }
    return cases;
}
}  // namespace

// An unexpected exception (for example an offload variable parsed where it must be ignored) is a failure, not an
// abort, so the summary line still prints.
int guarded(const char* name, int (*test)()) {
    try {
        return test();
    } catch (const std::exception& e) {
        ++g_fail;
        std::fprintf(stderr, "FAIL %s: unexpected exception: %s\n", name, e.what());
    }
    return -1;
}

int main() {
    const int bands = guarded("bands", test_bands);
    const int overrides = guarded("overrides", test_overrides);
    const int invalid = guarded("invalid", test_invalid);
    const int helpers = guarded("helpers", test_helpers);
    const int select = guarded("select", test_select);
    const int empty = guarded("empty_draft", test_empty_draft);
    const int applied = guarded("apply", test_apply);
    std::printf("W23I_OFFLOAD_PMIN_CPU band_cases=%d override_cases=%d invalid_cases=%d helper_cases=%d "
                "select_cases=%d empty_cases=%d apply_cases=%d checks=%ld failures=%d\n",
                bands, overrides, invalid, helpers, select, empty, applied, g_checks, g_fail);
    return g_fail ? 1 : 0;
}
