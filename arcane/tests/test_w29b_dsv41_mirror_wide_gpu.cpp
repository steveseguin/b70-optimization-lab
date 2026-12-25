// Wave-29B (Card 4): the batched mirror of the source-20 rows (dsv41_commit_fast::plan_source20_wide, Pack, one copy per
// mirror, Scatter) against the per-slot copies, bit for bit. One card stands in for the owner and both mirrors.
// Modes: gate | time.   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include "deepseek41_commit_fast.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
namespace cf = b70::dsv41_commit_fast;
using b70::dsv41_attn::CommitRange;
using hf = sycl::half;
namespace {
constexpr int S = cf::kSlots, ROW = cf::kRow, CTX = 96, GUARD = 640;
constexpr size_t CACHE = size_t(CTX) * ROW, ALL = S * CACHE, PACK = size_t(S) * ROW;
using Base = std::array<hf*, S>;
using New = std::array<CommitRange, S>;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) { ++cases; if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); } }
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    hf *src, *ref[2], *dst[2], *pk[3];   // caches [32 slots, CTX, 640]; staging rows of owner and mirrors
    hf* get(size_t n) {
        hf* p = sycl::aligned_alloc_device<hf>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    explicit Rig(sycl::queue& queue) : q(queue) {
        src = get(ALL);
        auto* w = reinterpret_cast<uint16_t*>(src);   // every FP16 pattern, NaN payloads included
        q.parallel_for(sycl::range<1>(ALL), [=](sycl::id<1> i) { w[i] = uint16_t(mix(uint32_t(i))); });
        for (int i = 0; i < 2; ++i) { ref[i] = get(ALL); dst[i] = get(ALL); }
        for (auto& p : pk) p = get(PACK + GUARD);
        clear();
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    void clear() {
        for (int i = 0; i < 2; ++i) { q.memset(ref[i], 0x33, ALL * 2); q.memset(dst[i], 0x33, ALL * 2); }
        for (auto* p : pk) q.memset(p, 0x5a, (PACK + GUARD) * 2);
        q.wait();
    }
    static Base base(hf* c, const std::array<int, S>& slot) { Base b{}; for (int m = 0; m < S; ++m) b[size_t(m)] = c + size_t(slot[size_t(m)]) * CACHE; return b; }
    std::vector<uint16_t> rd(const hf* p, size_t n) { q.wait(); std::vector<uint16_t> h(n); q.memcpy(h.data(), p, n * 2).wait(); return h; }
    void loop(const std::array<int, S>& slot, const New& r, int M) {   // mirror_rows_range per slot: export, two pulls
        for (int m = 0; m < M; ++m) {
            if (!r[size_t(m)].num_rows) continue;
            const size_t o = size_t(slot[size_t(m)]) * CACHE + size_t(r[size_t(m)].first_row) * ROW;
            q.memcpy(pk[0], src + o, ROW * 2); q.wait_and_throw();
            for (int i = 0; i < 2; ++i) { q.memcpy(ref[i] + o, pk[0], ROW * 2); q.wait_and_throw(); }
        }
    }
    bool wide(const std::array<int, S>& slot, const New& r, int M) {
        cf::Source20Plan s, d[2];
        if (!cf::plan_source20_wide(q, base(src, slot), CTX, r, M, pk[0], PACK * 2, s)) return false;
        for (int i = 0; i < 2; ++i) if (!cf::plan_source20_wide(q, base(dst[i], slot), CTX, r, M, pk[1 + i], PACK * 2, d[i])) return false;
        cf::launch_source20_rows<cf::PackSource20WideKernel>(q, s, pk[0]);
        q.wait_and_throw();
        for (int i = 0; i < 2 && s.n; ++i) { q.memcpy(pk[1 + i], pk[0], size_t(s.n) * ROW * 2); q.wait_and_throw(); }
        for (int i = 0; i < 2; ++i) cf::launch_source20_rows<cf::ScatterSource20WideKernel>(q, d[i], pk[1 + i]);
        return true;
    }
    bool same() {
        for (int i = 0; i < 2; ++i) if (std::memcmp(rd(ref[i], ALL).data(), rd(dst[i], ALL).data(), ALL * 2)) return false;
        return true;
    }
};

void gate(sycl::queue& q) {
    Rig t(q);
    std::array<int, S> perm{};
    for (int m = 0; m < S; ++m) perm[size_t(m)] = (m * 13 + 5) % S;
    for (int M : {2, 3, 16, 17, 31, 32})
        for (int pat = 0; pat < 6; ++pat) {   // 0 every slot, 1 mixed, 2 none, 3 only the last, 4 row 0, 5 the last row
            New r{};
            int n = 0;
            for (int m = 0; m < M; ++m) {
                const uint32_t h = mix(uint32_t(m * 7 + M));
                const bool on = pat == 1 ? h % 3 != 0 : pat == 2 ? false : pat == 3 ? m == M - 1 : true;
                r[size_t(m)] = {pat == 4 ? 0 : pat == 5 ? CTX - 1 : int(h >> 8) % CTX, int(on)};
                n += on;
            }
            t.clear();
            t.loop(perm, r, M);
            const auto ok = t.wide(perm, r, M);
            q.wait_and_throw();
            const auto guard = t.rd(t.pk[1] + size_t(n) * ROW, PACK + GUARD - size_t(n) * ROW);
            check(ok && t.same() && std::all_of(guard.begin(), guard.end(), [](uint16_t x) { return x == 0x5a5a; }),
                  "M=" + std::to_string(M) + " pattern " + std::to_string(pat) + " rows " + std::to_string(n));
        }
    // Refusals.
    t.clear();
    std::array<int, S> slot{};
    New r{};
    for (int m = 0; m < S; ++m) { slot[size_t(m)] = m; r[size_t(m)] = {m, 1}; }
    const Base b = Rig::base(t.dst[0], slot);
    cf::Source20Plan p;
    const auto plan = [&](const Base& x, const New& y, int M = 8, hf* pk = nullptr, size_t cap = PACK * 2, int rows = CTX) {
        return cf::plan_source20_wide(q, x, rows, y, M, pk ? pk : t.pk[1], cap, p);
    };
    check(plan(b, r) && p.n == 8 && p.rows[7] == b[7] + 7 * ROW, "accepts");
    auto dup = slot; dup[5] = 4;
    check(!t.wide(dup, r, 8), "refuses a shared slot");
    auto off = r; off[5].num_rows = 0;
    check(plan(Rig::base(t.dst[0], dup), off) && p.n == 7, "a shared slot without a row is fine");
    check(!plan(b, r, 1) && !plan(b, r, 0) && !plan(b, r, 33), "refuses M");
    for (CommitRange bad : {CommitRange{-1, 1}, CommitRange{CTX, 1}, CommitRange{3, 2}, CommitRange{3, -1}}) { auto y = r; y[3] = bad; check(!plan(b, y), "refuses a row range"); }
    auto x = b; x[2] = nullptr; check(!plan(x, r), "refuses null");
    x = b; x[2] += 1; check(!plan(x, r), "refuses misaligned rows");
    check(!plan(b, r, 8, t.pk[1] + 1) && !plan(b, r, 8, b[3]) && !plan(b, r, 8, nullptr, 8 * ROW * 2 - 1) && !plan(b, r, 8, nullptr, PACK * 2, 0), "refuses the staging rows");
    sycl::queue ooo(q.get_context(), q.get_device());
    check(!cf::plan_source20_wide(ooo, b, CTX, r, 8, t.pk[1], PACK * 2, p), "refuses an out-of-order queue");
    check(t.same(), "refusals write nothing");
    // The comparison notices one changed bit.
    t.loop(slot, r, 32);
    check(t.wide(slot, r, 32) && t.same(), "accepts 32");
    q.memset(t.dst[1] + 9 * CACHE + 9 * ROW + 639, 1, 1).wait();
    check(!t.same(), "negative control");
}

void timing(sycl::queue& q) {
    Rig t(q);
    std::array<int, S> slot{};
    New r{};
    for (int m = 0; m < S; ++m) { slot[size_t(m)] = m; r[size_t(m)] = {int(mix(uint32_t(m)) % CTX), 1}; }
    const auto us = [&](bool wide, int M) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!wide) t.loop(slot, r, M);
        else if (!t.wide(slot, r, M)) throw std::runtime_error("declined");
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int M : {2, 8, 16, 17, 24, 32}) {
        std::vector<double> a, b;
        us(false, M); us(true, M);
        for (int k = 0; k < 15; ++k) { a.push_back(us(false, M)); b.push_back(us(true, M)); b.push_back(us(true, M)); a.push_back(us(false, M)); }
        printf("M=%-2d  %8.1f -> %6.1f us  %.2fx  (same-card copies, not peer copies)\n", M, med(a), med(b), med(a) / med(b));
    }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    if (mode == "time") { timing(q); return 0; }
    gate(q);
    printf("%s mirror wide: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
