// prod/test_ctl_out_pack64_wide.cpp: Host ASan+UBSan exactness test for production lean ctl_out_pack64_wide.hpp (PACK16_T1).
#define INK_CTL64W_HOST_ONLY 1
#include "../src/ctl_out_pack64_wide.hpp"
#undef INK_CTL64W_HOST_ONLY

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using namespace ink::ctl64w;
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif
int g_fails = 0; long g_checks = 0; uint64_t g_words = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fails <= 30) { std::printf("FAIL:%d ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)
uint32_t u32(float f) { return std::bit_cast<uint32_t>(f); }
float f32(uint32_t u) { return std::bit_cast<float>(u); }
uint64_t fnv_add(uint64_t h, const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t w = u32(p[i]);
        for (int b = 0; b < 4; ++b) { h ^= static_cast<uint8_t>((w >> (8 * b)) & 0xffu); h *= 1099511628211ull; }
    }
    return h;
}
[[gnu::noinline]] float ref_add(float a, float b) { return a + b; }
[[gnu::noinline]] float ref_mul(float a, float b) { return a * b; }
[[gnu::noinline]] float ref_mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = ref_mul(a, b); return ref_add(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
float ref_dot(const uint8_t *slot, int r, const float *xt) {
    const uint8_t *row = slot + static_cast<size_t>(r) * COLS * 2u;
    float cs[2] = {0.0f, 0.0f};
    for (int c = 0; c < 2; ++c) {
        float sm = 0.0f;
        for (int i = 0; i < 32; ++i) {
            uint16_t hi = 0; std::memcpy(&hi, row + static_cast<size_t>(32 * c + i) * 2u, 2);
            sm = ref_mac(sm, f32(static_cast<uint32_t>(hi) << 16), xt[32 * c + i]);
        }
        cs[c] = sm;
    }
    float v[16]; for (int l = 0; l < 16; ++l) v[l] = 0.0f;
    v[0] = ref_add(v[0], cs[0]); v[1] = ref_add(v[1], cs[1]);
    for (int off = 8; off > 0; off >>= 1) {
        float nxt[16];
        for (int l = 0; l < 16; ++l) nxt[l] = ref_add(v[l], v[l ^ off]);
        for (int l = 0; l < 16; ++l) v[l] = nxt[l];
    }
    return v[0];
}
struct AlignedSlot {
    std::vector<uint8_t> raw; uint8_t *p = nullptr;
    AlignedSlot() : raw(F32_BYTES + 128, 0xa5u) {
        p = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t(63u));
    }
};
struct AlignedF32 {
    std::vector<float> raw; float *p = nullptr;
    explicit AlignedF32(size_t n) : raw(n + 32, 0.0f) {
        p = reinterpret_cast<float *>((reinterpret_cast<uintptr_t>(raw.data() + 8) + 15u) & ~uintptr_t(15u));
    }
};
struct Rng {
    uint64_t s = 0x3141592653589793ull;
    uint32_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return static_cast<uint32_t>((s * 2685821657736338717ull) >> 32); }
};
void pack_inplace(uint8_t *slot) {
    uint8_t *dst = slot + PACK_OFFSET;
    for (int r = 0; r < ROWS; ++r)
        for (int p = 0; p < WORDS; ++p) {
            uint32_t w = 0;
            std::memcpy(&w, slot + (static_cast<size_t>(r) * WORDS + p) * 4u, 4);
            std::memcpy(dst + pack_index(r, p) * 4u, &w, 4);
        }
}
} // namespace

int main() {
    Rng rng{};
    AlignedSlot wg[3], wf[3];
    for (int k = 0; k < 3; ++k) {
        for (uint8_t *s : {wg[k].p, wf[k].p}) {
            for (size_t i = 0; i < HI16_BYTES; i += 2) {
                uint16_t hi = static_cast<uint16_t>(0x3b00u + (rng.next() & 0x3ffu));
                if (rng.next() & 1u) hi |= 0x8000u;
                s[i] = static_cast<uint8_t>(hi & 0xffu); s[i + 1] = static_cast<uint8_t>(hi >> 8);
            }
            pack_inplace(s);
        }
    }
    // Refusals
    {
        AlignedF32 x(32 * COLS), cur(32 * ROWS), msg(32 * ROWS), y(32 * ROWS);
        auto base = [&]() {
            JobsT<CtlOpHost> jb{}; jb.nm = 1; jb.nt = 32; jb.wg = WG_DEFAULT;
            auto &m = jb.m[0];
            m.g = wg[0].p; m.f = wf[0].p; m.x = x.p; m.ldx = COLS; m.op = CtlOpHost{cur.p, msg.p, y.p, ROWS};
            m.g_bytes = F32_BYTES; m.f_bytes = F32_BYTES; m.x_floats = 32 * COLS;
            m.out_floats = 32 * ROWS; m.cur_floats = 32 * ROWS; m.msg_floats = 32 * ROWS; m.packed_verified = true;
            return jb;
        };
        CHECK(Plan<CtlOpHost>::make(base()).valid(), "valid baseline failed");
        auto rej = [&](const char *t, auto fn) {
            auto jb = base(); fn(jb);
            bool ok = false; try { (void)Plan<CtlOpHost>::make(jb); } catch (const std::invalid_argument &) { ok = true; }
            CHECK(ok, "not rejected: %s", t);
        };
        rej("packed_verified=false", [](auto &j) { j.m[0].packed_verified = false; });
        rej("g_bytes=HI16", [](auto &j) { j.m[0].g_bytes = HI16_BYTES; });
        rej("nt=33", [](auto &j) { j.nt = 33; });
        rej("y overlaps 2nd half", [&](auto &j) { j.m[0].op.y = reinterpret_cast<float *>(wg[0].p + PACK_OFFSET); });
    }
    uint64_t dig = 14695981039346656037ull;
    for (int nt : {1, 9, 16, 17, 32}) {
        for (int nm : {1, 3}) {
            for (int ldx : {COLS, 0}) {
                if (nm == 3 && ldx == 0) continue;
                const size_t x_n = ldx == 0 ? COLS : (static_cast<size_t>(nt - 1) * ldx + COLS);
                const size_t v_n = static_cast<size_t>(nt) * ROWS;
                std::vector<AlignedF32> xs, curs, msgs, yo, go, fo;
                xs.reserve(nm); curs.reserve(nm); msgs.reserve(nm); yo.reserve(nm); go.reserve(nm); fo.reserve(nm);
                JobsT<CtlOpHost> jbc{}; jbc.nm = nm; jbc.nt = nt;
                JobsT<DotOp> jbd{}; jbd.nm = nm; jbd.nt = nt;
                for (int k = 0; k < nm; ++k) {
                    xs.emplace_back(x_n); curs.emplace_back(v_n); msgs.emplace_back(v_n);
                    yo.emplace_back(v_n); go.emplace_back(v_n); fo.emplace_back(v_n);
                    for (size_t i = 0; i < x_n; ++i) xs[k].p[i] = (static_cast<float>(static_cast<int>(rng.next() & 511u) - 256)) * 0.015625f;
                    for (size_t i = 0; i < v_n; ++i) {
                        curs[k].p[i] = (static_cast<float>(static_cast<int>(rng.next() & 511u) - 256)) * 0.03125f;
                        msgs[k].p[i] = (static_cast<float>(static_cast<int>(rng.next() & 511u) - 256)) * 0.03125f;
                    }
                    auto &mc = jbc.m[k];
                    mc.g = wg[k].p; mc.f = wf[k].p; mc.x = xs[k].p; mc.ldx = ldx;
                    mc.op = CtlOpHost{curs[k].p, msgs[k].p, yo[k].p, ROWS};
                    mc.g_bytes = F32_BYTES; mc.f_bytes = F32_BYTES; mc.x_floats = x_n;
                    mc.out_floats = v_n; mc.cur_floats = v_n; mc.msg_floats = v_n; mc.packed_verified = true;
                    auto &md = jbd.m[k];
                    md.g = wg[k].p; md.f = wf[k].p; md.x = xs[k].p; md.ldx = ldx;
                    md.op = DotOp{go[k].p, fo[k].p, ROWS};
                    md.g_bytes = F32_BYTES; md.f_bytes = F32_BYTES; md.x_floats = x_n;
                    md.out_floats = v_n; md.packed_verified = true;
                }
                eval_host(Plan<CtlOpHost>::make(jbc));
                eval_host(Plan<DotOp>::make(jbd));
                for (int k = 0; k < nm; ++k) {
                    for (int t = 0; t < nt; ++t) {
                        const float *xt = xs[k].p + static_cast<size_t>(t) * ldx;
                        for (int r = 0; r < ROWS; ++r) {
                            const size_t j = static_cast<size_t>(t) * ROWS + r;
                            const float gv = ref_dot(wg[k].p, r, xt), fv = ref_dot(wf[k].p, r, xt);
                            const float fo_v = std::tanh(fv), ga_v = std::tanh(gv);
                            const float yv = ref_add(ref_mul(ref_add(ref_mul(fo_v, -1.0f), 1.0f), curs[k].p[j]), ref_mul(ga_v, msgs[k].p[j]));
                            g_words += 3;
                            CHECK(u32(gv) == u32(go[k].p[j]) && u32(fv) == u32(fo[k].p[j]) && u32(yv) == u32(yo[k].p[j]),
                                  "nt=%d nm=%d ldx=%d k=%d t=%d r=%d", nt, nm, ldx, k, t, r);
                        }
                    }
                    dig = fnv_add(dig, yo[k].p, v_n);
                }
            }
        }
    }
    std::printf("prod/test_ctl_out_pack64_wide (%s): checks=%ld words=%llu digest=%016llx fails=%d\n",
                BUILD_MODE, g_checks, static_cast<unsigned long long>(g_words),
                static_cast<unsigned long long>(dig), g_fails);
    return g_fails ? 1 : 0;
}
