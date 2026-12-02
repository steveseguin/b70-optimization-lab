// test_mix_live_nopriv.cpp: Tier-0 pure-host ASan+UBSan verification for Mega-Win #56C (src/mix_live_nopriv.hpp).
//
// Build & run (BOTH FMA and -DINK_NO_FMA; delete /tmp binaries immediately after):
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror tools/test_mix_live_nopriv.cpp -o /tmp/test_mixnp_fma
//   g++ -std=c++20 -O2 -g -ffp-contract=off -DINK_NO_FMA -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror tools/test_mix_live_nopriv.cpp -o /tmp/test_mixnp_nofma

#define INK_MIXNP_HOST_ONLY 1
#include "../src/mix_live_nopriv.hpp"
#undef INK_MIXNP_HOST_ONLY

// Strict zero-macro-leak check
#if defined(INK_MIXNP_UNROLL) || defined(INK_MIXNP_SET_MLO_HOST) || defined(INK_MIX_LIVE_HOST_ONLY)
#error "mix_live_nopriv.hpp leaked an internal macro"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int E = mixnp::E; // 2304
constexpr int T_CAP = 16;
constexpr int NQA_CAP = 12;
constexpr int SLOT_CAP = 8;
constexpr size_t LD_PAD = 2368u; // > 2304, multiple of 4
constexpr size_t GUARD = 32u;
constexpr uint32_t POISON_REF_U32 = 0x7fc0deadU;
constexpr uint32_t POISON_CAND_U32 = 0x7fc0beefU;
constexpr uint16_t POISON_REF_U16 = 0xA55Au;
constexpr uint16_t POISON_CAND_U16 = 0x5AA5u;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

struct HostWarmSet {
    const uint8_t *p[mixnp::WARM_MAX] = {};
    size_t n[mixnp::WARM_MAX] = {};
    int k = 0;
};
struct HostWarm {
    HostWarmSet s{};
    int nwg = 0;
    uint32_t *sink = nullptr;
};
struct HostMixF {
    int ns = 0, nq = 0, t0 = 0, mk_slot = -1, T = 0, NQA = 0, qi0 = 0;
    const float *st[mlo::MIXN] = {};
    int slot[mlo::MIXN] = {};
    const float *query = nullptr, *tinv = nullptr, *tsc = nullptr;
    const uint64_t *qall = nullptr;
};
struct HostNormOut {
    float *y[mixnp::NQ_MAX] = {};
    const float *w[mixnp::NQ_MAX] = {};
    float *yl[mixnp::NQ_MAX] = {};
    uint16_t *yp[mixnp::NQ_MAX] = {};
};

template <class T>
struct AlignedBuf {
    std::vector<uint8_t> raw;
    T *ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n, size_t align = 64u) {
        count = n;
        raw.assign(n * sizeof(T) + align + 64u, 0u);
        const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t al = (base + align - 1u) & ~(align - 1u);
        ptr = reinterpret_cast<T *>(al);
    }
    void fill(T v) {
        for (size_t i = 0; i < count; ++i) ptr[i] = v;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

struct OutSet {
    AlignedBuf<float> out;
    std::array<AlignedBuf<float>, mixnp::NQ_MAX> y;
    std::array<AlignedBuf<float>, mixnp::NQ_MAX> yl;
    std::array<AlignedBuf<uint16_t>, mixnp::NQ_MAX> yp;
    uint32_t pf_bits = 0;
    uint16_t pu16 = 0;

    void init(uint32_t pf, uint16_t p16) {
        pf_bits = pf;
        pu16 = p16;
        const size_t xlf = xlane_floats(E);
        out.alloc(GUARD + static_cast<size_t>(mixnp::NQ_MAX) * 8u * E + GUARD, 64u);
        for (int j = 0; j < mixnp::NQ_MAX; ++j) {
            y[static_cast<size_t>(j)].alloc(GUARD + 8u * E + GUARD, 64u);
            yl[static_cast<size_t>(j)].alloc(GUARD + 8u * xlf + GUARD, 64u);
            yp[static_cast<size_t>(j)].alloc(GUARD + 3u * E + GUARD, 64u);
        }
    }
    void poison() {
        const float pf = std::bit_cast<float>(pf_bits);
        out.fill(pf);
        for (int j = 0; j < mixnp::NQ_MAX; ++j) {
            y[static_cast<size_t>(j)].fill(pf);
            yl[static_cast<size_t>(j)].fill(pf);
            yp[static_cast<size_t>(j)].fill(pu16);
        }
    }
};

struct Fixture {
    std::array<AlignedBuf<float>, mixnp::NS_MAX> st;
    AlignedBuf<float> query;
    AlignedBuf<float> tinv;
    AlignedBuf<float> tsc;
    std::array<AlignedBuf<float>, mixnp::NQ_MAX> w;
    std::array<AlignedBuf<uint8_t>, 4> warm_bufs;
    uint32_t warm_sink = 0u;
    OutSet o_ref, o_cand;

    Fixture() {
        std::mt19937_64 rng(0x56c00001ull);
        std::normal_distribution<float> nd(0.0f, 0.9f);
        std::uniform_real_distribution<float> ud(0.4f, 1.8f);
        for (int s = 0; s < mixnp::NS_MAX; ++s) {
            st[static_cast<size_t>(s)].alloc(static_cast<size_t>(T_CAP) * LD_PAD, 64u);
            for (size_t i = 0; i < st[static_cast<size_t>(s)].size(); ++i) st[static_cast<size_t>(s)].data()[i] = nd(rng);
        }
        query.alloc(static_cast<size_t>(mixnp::NQ_MAX) * E, 64u);
        for (size_t i = 0; i < query.size(); ++i) query.data()[i] = nd(rng);
        tinv.alloc(static_cast<size_t>(SLOT_CAP) * T_CAP, 64u);
        for (size_t i = 0; i < tinv.size(); ++i) tinv.data()[i] = ud(rng);
        tsc.alloc(static_cast<size_t>(SLOT_CAP) * T_CAP * NQA_CAP, 64u);
        for (size_t i = 0; i < tsc.size(); ++i) tsc.data()[i] = nd(rng) * 12.0f;
        for (int j = 0; j < mixnp::NQ_MAX; ++j) {
            w[static_cast<size_t>(j)].alloc(E, 64u);
            for (size_t i = 0; i < w[static_cast<size_t>(j)].size(); ++i) w[static_cast<size_t>(j)].data()[i] = ud(rng);
        }
        for (size_t r = 0; r < warm_bufs.size(); ++r) {
            warm_bufs[r].alloc(4096u + r * 2048u, 64u);
            for (size_t i = 0; i < warm_bufs[r].size(); ++i) {
                warm_bufs[r].data()[i] = static_cast<uint8_t>((i * 13u + r * 7u) & 0xFFu);
            }
        }
        o_ref.init(POISON_REF_U32, POISON_REF_U16);
        o_cand.init(POISON_CAND_U32, POISON_CAND_U16);
    }
};

bool check_f32_buf(const AlignedBuf<float> &r, const AlignedBuf<float> &c, size_t active_n,
                   uint32_t pr, uint32_t pc, std::string &why, const char *name) {
    for (size_t i = 0; i < GUARD; ++i) {
        if (std::bit_cast<uint32_t>(r.data()[i]) != pr || std::bit_cast<uint32_t>(c.data()[i]) != pc) {
            why = std::string(name) + " prefix guard clobbered";
            return false;
        }
    }
    for (size_t i = 0; i < active_n; ++i) {
        const uint32_t br = std::bit_cast<uint32_t>(r.data()[GUARD + i]);
        const uint32_t bc = std::bit_cast<uint32_t>(c.data()[GUARD + i]);
        if (br != bc) {
            why = std::string(name) + " bit mismatch at " + std::to_string(i);
            return false;
        }
    }
    for (size_t i = GUARD + active_n; i < r.size(); ++i) {
        if (std::bit_cast<uint32_t>(r.data()[i]) != pr || std::bit_cast<uint32_t>(c.data()[i]) != pc) {
            why = std::string(name) + " tail/suffix guard clobbered at " + std::to_string(i);
            return false;
        }
    }
    return true;
}

bool check_yl_buf(const AlignedBuf<float> &r, const AlignedBuf<float> &c, int ntok,
                  uint32_t pr, uint32_t pc, std::string &why) {
    const size_t xlf = xlane_floats(E);
    std::vector<bool> live(xlf, false);
    for (int i = 0; i < E; ++i) live[xlane_at(i)] = true;
    for (size_t i = 0; i < GUARD; ++i) {
        if (std::bit_cast<uint32_t>(r.data()[i]) != pr || std::bit_cast<uint32_t>(c.data()[i]) != pc) {
            why = "yl prefix guard clobbered";
            return false;
        }
    }
    const size_t active_span = static_cast<size_t>(ntok) * xlf;
    for (int t = 0; t < ntok; ++t) {
        const size_t base = GUARD + static_cast<size_t>(t) * xlf;
        for (size_t k = 0; k < xlf; ++k) {
            const uint32_t br = std::bit_cast<uint32_t>(r.data()[base + k]);
            const uint32_t bc = std::bit_cast<uint32_t>(c.data()[base + k]);
            if (live[k]) {
                if (br != bc) { why = "yl active bit mismatch"; return false; }
            } else {
                if (br != pr || bc != pc) { why = "yl padding slot clobbered"; return false; }
            }
        }
    }
    for (size_t i = GUARD + active_span; i < r.size(); ++i) {
        if (std::bit_cast<uint32_t>(r.data()[i]) != pr || std::bit_cast<uint32_t>(c.data()[i]) != pc) {
            why = "yl tail/suffix guard clobbered";
            return false;
        }
    }
    return true;
}

bool check_u16_buf(const AlignedBuf<uint16_t> &r, const AlignedBuf<uint16_t> &c, size_t active_n,
                   uint16_t pr, uint16_t pc, std::string &why, const char *name) {
    for (size_t i = 0; i < GUARD; ++i) {
        if (r.data()[i] != pr || c.data()[i] != pc) {
            why = std::string(name) + " prefix guard clobbered";
            return false;
        }
    }
    for (size_t i = 0; i < active_n; ++i) {
        if (r.data()[GUARD + i] != c.data()[GUARD + i]) {
            why = std::string(name) + " bit mismatch at " + std::to_string(i);
            return false;
        }
    }
    for (size_t i = GUARD + active_n; i < r.size(); ++i) {
        if (r.data()[i] != pr || c.data()[i] != pc) {
            why = std::string(name) + " tail/suffix guard clobbered at " + std::to_string(i);
            return false;
        }
    }
    return true;
}

template <int NS, int KIND, bool HAS_WARM, int MUT = 0>
bool run_case(Fixture &fx, int nq, int ntok, int t0, int qi0, size_t ld,
              bool use_out, bool use_w, bool use_y, bool use_yl, bool use_yp, int nW, std::string &why) {
    HostMixF mf{};
    mf.ns = NS;
    mf.nq = nq;
    mf.t0 = t0;
    mf.mk_slot = -1;
    mf.T = T_CAP;
    mf.NQA = NQA_CAP;
    mf.qi0 = qi0;
    for (int s = 0; s < NS; ++s) mf.st[s] = fx.st[static_cast<size_t>(s)].data();
    const std::array<int, 4> slots = {5, 2, 7, 1};
    for (int b = 0; b + 1 < NS; ++b) mf.slot[b] = slots[static_cast<size_t>(b)];
    mf.query = fx.query.data();
    mf.tinv = fx.tinv.data();
    mf.tsc = fx.tsc.data();

    HostWarm wm{};
    if constexpr (HAS_WARM) {
        wm.nwg = nW;
        wm.sink = &fx.warm_sink;
        wm.s.k = 4;
        for (int r = 0; r < 4; ++r) {
            wm.s.p[r] = fx.warm_bufs[static_cast<size_t>(r)].data();
            wm.s.n[r] = fx.warm_bufs[static_cast<size_t>(r)].size();
        }
    }

    auto make_nop = [&](OutSet &os) {
        HostNormOut no{};
        for (int j = 0; j < nq; ++j) {
            no.y[j] = use_y ? (os.y[static_cast<size_t>(j)].data() + GUARD) : nullptr;
            no.w[j] = use_w ? fx.w[static_cast<size_t>(j)].data() : nullptr;
            no.yl[j] = use_yl ? (os.yl[static_cast<size_t>(j)].data() + GUARD) : nullptr;
            no.yp[j] = (use_yp && ntok == 1) ? (os.yp[static_cast<size_t>(j)].data() + GUARD) : nullptr;
        }
        return no;
    };

    HostNormOut no_ref = make_nop(fx.o_ref);
    HostNormOut no_cand = make_nop(fx.o_cand);
    float *out_ref = use_out ? (fx.o_ref.out.data() + GUARD) : nullptr;
    float *out_cand = use_out ? (fx.o_cand.out.data() + GUARD) : nullptr;

    const HostNormOut *np_ref = (KIND == mixnp::KIND_NORM_RMS) ? &no_ref : nullptr;
    const HostNormOut *np_cand = (KIND == mixnp::KIND_NORM_RMS) ? &no_cand : nullptr;

    const auto d_ref = mlo::live_desc(mixnp::MIX_NS_RMS, mf, SLOT_CAP, ld, out_ref, np_ref, E, ntok, wm);
    const auto p_ref = mlo::live_admit(d_ref);
    if (!p_ref.live || p_ref.kind != KIND || p_ref.ns != NS) {
        why = "live_admit rejected valid case";
        return false;
    }

    const auto c_ref = mlo::live_call(mf, ld, out_ref, np_ref, 1e-6f, E, ntok);
    const auto c_cand = mlo::live_call(mf, ld, out_cand, np_cand, 1e-6f, E, ntok);
    const auto gr = mlo::live_grid(d_ref);

    fx.o_ref.poison();
    fx.o_cand.poison();
    mixnp::host::eval_mlo_ref<NS, KIND>(c_ref, gr);
    mixnp::host::eval_nopriv<NS, KIND, HAS_WARM, MUT>(c_cand, gr, HAS_WARM ? &wm : nullptr);

    const size_t out_n = use_out ? (static_cast<size_t>(nq) * static_cast<size_t>(ntok) * E) : 0u;
    if (!check_f32_buf(fx.o_ref.out, fx.o_cand.out, out_n, POISON_REF_U32, POISON_CAND_U32, why, "out")) return false;
    if constexpr (KIND == mixnp::KIND_NORM_RMS) {
        for (int j = 0; j < mixnp::NQ_MAX; ++j) {
            const bool active_q = (j < nq);
            const size_t yn = (active_q && use_y) ? (static_cast<size_t>(ntok) * E) : 0u;
            const int ylt = (active_q && use_yl) ? ntok : 0;
            const size_t ypn = (active_q && use_yp && ntok == 1) ? (3u * E) : 0u;
            if (!check_f32_buf(fx.o_ref.y[static_cast<size_t>(j)], fx.o_cand.y[static_cast<size_t>(j)], yn,
                               POISON_REF_U32, POISON_CAND_U32, why, "y"))
                return false;
            if (!check_yl_buf(fx.o_ref.yl[static_cast<size_t>(j)], fx.o_cand.yl[static_cast<size_t>(j)], ylt,
                              POISON_REF_U32, POISON_CAND_U32, why))
                return false;
            if (!check_u16_buf(fx.o_ref.yp[static_cast<size_t>(j)], fx.o_cand.yp[static_cast<size_t>(j)], ypn,
                               POISON_REF_U16, POISON_CAND_U16, why, "yp"))
                return false;
        }
    }
    return true;
}

void test_full_matrix() {
    auto fx = std::make_unique<Fixture>();

    auto sweep_ns = [&]<int NS>() {
        for (int nq : {1, 2, 3}) {
            for (int ntok : {1, 2, 8}) {
                const int t0 = (ntok == 8) ? 2 : 5;
                const int qi0 = 3;
                const size_t ld = (ntok == 2) ? LD_PAD : static_cast<size_t>(E);
                std::string why;

                // KIND_OUT (HAS_WARM = false & true)
                check(run_case<NS, mixnp::KIND_OUT, false>(*fx, nq, ntok, t0, qi0, ld, true, false, false, false, false, 0, why),
                      "KIND_OUT HAS_WARM=false 0-ULP");
                if (ntok == 1) {
                    check(run_case<NS, mixnp::KIND_OUT, true>(*fx, nq, ntok, t0, qi0, ld, true, false, false, false, false, 4, why),
                          "KIND_OUT HAS_WARM=true 0-ULP");
                }

                // KIND_NORM_RMS (with/without w, out, y, yl, yp, HAS_WARM = false & true)
                const bool use_out = (nq == 2);
                const bool use_w = (ntok != 2);
                const bool use_yp = (ntok == 1);
                check(run_case<NS, mixnp::KIND_NORM_RMS, false>(*fx, nq, ntok, t0, qi0, ld, use_out, use_w, true, true, use_yp, 0, why),
                      "KIND_NORM_RMS HAS_WARM=false 0-ULP");
                if (ntok == 1) {
                    check(run_case<NS, mixnp::KIND_NORM_RMS, true>(*fx, nq, ntok, t0, qi0, ld, false, true, true, false, true, 4, why),
                          "KIND_NORM_RMS HAS_WARM=true 0-ULP");
                }
            }
        }
    };
    sweep_ns.template operator()<2>();
    sweep_ns.template operator()<3>();
    sweep_ns.template operator()<4>();
    sweep_ns.template operator()<5>();
}

void test_special_values_and_mutants() {
    auto fx = std::make_unique<Fixture>();
    // Inject special values (-0.0f, subnormals, huge softmax logits) into row 0
    for (int s = 0; s < mixnp::NS_MAX; ++s) {
        fx->st[static_cast<size_t>(s)].data()[0] = -0.0f;
        fx->st[static_cast<size_t>(s)].data()[1] = 1.0e-40f;
        fx->st[static_cast<size_t>(s)].data()[2] = -1.0e-40f;
    }
    fx->tsc.data()[5 * T_CAP * NQA_CAP + 0] = 5000.0f; // large logit exercises mx subtraction!

    std::string why;
    check(run_case<5, mixnp::KIND_OUT, false>(*fx, 3, 2, 0, 0, E, true, false, false, false, false, 0, why),
          "special values KIND_OUT NS=5 0-ULP");
    check(run_case<5, mixnp::KIND_NORM_RMS, false>(*fx, 3, 1, 0, 0, E, true, true, true, true, true, 0, why),
          "special values KIND_NORM_RMS NS=5 0-ULP");

    // 4/4 mutation kills on KIND_NORM_RMS (nq=3 exercises sel3 j=0,1,2!) and KIND_OUT
    check(!run_case<5, mixnp::KIND_NORM_RMS, false, 1>(*fx, 3, 2, 0, 0, E, false, true, true, true, false, 0, why),
          "MUT=1 (sel3 wrong query) killed");
    check(!run_case<5, mixnp::KIND_NORM_RMS, false, 2>(*fx, 3, 2, 0, 0, E, false, true, true, true, false, 0, why),
          "MUT=2 (drop block NS-2) killed");
    check(!run_case<5, mixnp::KIND_NORM_RMS, false, 3>(*fx, 3, 2, 0, 0, E, false, true, true, true, false, 0, why),
          "MUT=3 (reverse state order) killed");
    check(!run_case<5, mixnp::KIND_OUT, false, 4>(*fx, 3, 2, 0, 0, E, true, false, false, false, false, 0, why),
          "MUT=4 (skip chunk 2 in KIND_OUT) killed");

    // Verify malformed rejection via mlo::live_admit still throws
    HostMixF bad{};
    bad.ns = 5;
    bad.nq = 4; // invalid > 3
    bad.T = T_CAP;
    bad.NQA = NQA_CAP;
    HostWarm wm{};
    bool threw = false;
    try {
        const auto d = mlo::live_desc(mixnp::MIX_NS_RMS, bad, SLOT_CAP, E, nullptr, static_cast<const HostNormOut *>(nullptr), E, 1, wm);
        (void)mlo::live_admit(d);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw, "mlo::live_admit rejects malformed nq=4");
}

} // namespace

int main() {
#ifdef INK_NO_FMA
    const char *mode = "NO_FMA";
#else
    const char *mode = "FMA";
#endif
    test_full_matrix();
    test_special_values_and_mutants();

    std::printf("test_mix_live_nopriv [%s]: %d PASS, %d FAIL\n", mode, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
