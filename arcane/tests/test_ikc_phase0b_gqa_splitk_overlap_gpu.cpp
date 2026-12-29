// test_ikc_phase0b_gqa_splitk_overlap_gpu.cpp — Two-queue overlap, caller-owned workspace isolation,
// and fail-closed scratch-safety gate for b70::GqaSplitKWorkspace and
// b70::launch_gqa_splitk_if_applicable in kernels/attention/xe2_gqa_splitk.hpp.
//
// Decoupled: includes ONLY kernels/attention/xe2_gqa_splitk.hpp (+ SYCL & standard headers).
//
// Build (AOT B70 / bmg-g31, from repo root):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -Wall -Wextra
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        -Wno-overriding-option -Iarcane/include -Iarcane/include/runtime
//        arcane/tests/test_ikc_phase0b_gqa_splitk_overlap_gpu.cpp
//        -o /tmp/test_ikc_phase0b_gqa_splitk_overlap_gpu
// Run on one card (unset B70_GQA_SPLITK or set B70_GQA_SPLITK=1):
//   ZE_AFFINITY_MASK=0 B70_GQA_SPLITK=1 /tmp/test_ikc_phase0b_gqa_splitk_overlap_gpu
//
// Prints: PASS test_ikc_phase0b_gqa_splitk_overlap_gpu: cases=<N> checks=<M> fails=0

#include <sycl/sycl.hpp>
#include "kernels/attention/xe2_gqa_splitk.hpp"
#include "runtime/kernel_plan_config.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

long long g_cases = 0;
long long g_checks = 0;
long long g_fails = 0;

void check(bool ok, const char* expr, int line, const char* detail = "") {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fails <= 64) {
            std::fprintf(stderr, "FAIL line %d: %s %s\n", line, expr, detail);
        }
    }
}

#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)
#define CHECK_MSG(cond, msg) check(static_cast<bool>(cond), #cond, __LINE__, (msg))

// SplitMix64: deterministic, finite FP32 / FP16 / Q8_0 KV inputs (no NaN/Inf).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(static_cast<double>(next() >> 40) * (1.0 / 16777216.0));
        return lo + (hi - lo) * u;
    }
    sycl::half half_val(float lo, float hi) { return sycl::half(uniform(lo, hi)); }
    int8_t q8_val() { return static_cast<int8_t>(static_cast<int>(next() % 127u) - 63); }
    sycl::half scale_val() { return sycl::half(0.005f + 0.025f * uniform(0.0f, 1.0f)); }
};

template <typename T>
struct DeviceBuf {
    sycl::context ctx;
    T* p = nullptr;
    size_t n = 0;

    DeviceBuf() = default;
    DeviceBuf(sycl::queue& q, size_t count) : ctx(q.get_context()), n(count) {
        if (n > 0) {
            p = sycl::malloc_device<T>(n, q);
            if (!p) throw std::runtime_error("sycl::malloc_device failed");
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ctx(o.ctx), p(o.p), n(o.n) {
        o.p = nullptr;
        o.n = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ctx = o.ctx;
            p = o.p;
            n = o.n;
            o.p = nullptr;
            o.n = 0;
        }
        return *this;
    }
    ~DeviceBuf() { reset(); }

    void reset() noexcept {
        if (p) {
            sycl::free(p, ctx);
            p = nullptr;
            n = 0;
        }
    }
};

struct Spec {
    bool q8;
    int hd;
    int M;
    int swa;
    int nh;
    int nkv;
};

struct StreamTask {
    Spec spec{false, 128, 1, 0, 10, 2};
    int pos0 = 0;
    size_t seq_len = 0;
    size_t q_floats = 0;
    size_t out_floats = 0;
    float scale = 1.0f;

    DeviceBuf<float> d_Q;
    DeviceBuf<sycl::half> d_kf, d_vf, d_ks, d_vs;
    DeviceBuf<int8_t> d_kq, d_vq;
    DeviceBuf<float> d_out;

    std::vector<float> ref_out;
    std::vector<float> got_out;

    StreamTask() = default;
    StreamTask(const StreamTask&) = delete;
    StreamTask& operator=(const StreamTask&) = delete;
    StreamTask(StreamTask&&) noexcept = default;
    StreamTask& operator=(StreamTask&&) noexcept = default;
};

struct PairTask {
    StreamTask a;
    StreamTask b;
    std::string label;
};

template <bool Q8_KV>
bool launch_on(sycl::queue& q, const StreamTask& t, const float* Q_ptr, float* out_ptr,
               float* scratch, size_t scratch_floats) {
    // Production launch_gqa_splitk_if_applicable caps M <= 8 to preserve launch_gqa_attn_impl dispatch;
    // chunk larger M (e.g., M=64) in 8-row sub-batches, matching muse_glimmer_graph.hpp.
    const size_t row_stride = static_cast<size_t>(t.spec.nh) * static_cast<size_t>(t.spec.hd);
    bool all_ok = true;
    for (int off = 0; off < t.spec.M; off += 8) {
        const int sub_m = std::min(8, t.spec.M - off);
        const bool ok = b70::launch_gqa_splitk_if_applicable<Q8_KV>(
            q, Q_ptr + static_cast<size_t>(off) * row_stride,
            t.d_kf.p, t.d_vf.p, t.d_kq.p, t.d_ks.p, t.d_vq.p, t.d_vs.p,
            out_ptr + static_cast<size_t>(off) * row_stride,
            sub_m, t.pos0 + off, t.spec.nh, t.spec.nkv, t.spec.hd,
            t.scale, t.spec.swa, scratch, scratch_floats, b70::detail::gqa_splitk_enabled());
        if (!ok) all_ok = false;
    }
    return all_ok;
}

template <bool Q8_KV>
void alloc_and_upload_task(sycl::queue& q, StreamTask& t, Spec spec, int pos0, uint64_t seed) {
    t.spec = spec;
    t.pos0 = pos0;
    t.seq_len = static_cast<size_t>(pos0 + spec.M + 8);
    t.q_floats = static_cast<size_t>(spec.M) * spec.nh * spec.hd;
    t.out_floats = t.q_floats;
    t.scale = 1.0f / std::sqrt(static_cast<float>(spec.hd));

    SplitMix64 rng(seed);
    std::vector<float> hQ(t.q_floats);
    for (float& v : hQ) v = rng.uniform(-0.5f, 0.5f);

    t.d_Q = DeviceBuf<float>(q, t.q_floats);
    t.d_out = DeviceBuf<float>(q, t.out_floats);
    t.ref_out.assign(t.out_floats, 0.0f);
    t.got_out.assign(t.out_floats, 0.0f);
    q.memcpy(t.d_Q.p, hQ.data(), t.q_floats * sizeof(float)).wait();

    const size_t kv_elems = t.seq_len * static_cast<size_t>(spec.nkv) * static_cast<size_t>(spec.hd);
    const size_t sc_elems = t.seq_len * static_cast<size_t>(spec.nkv) * static_cast<size_t>(spec.hd / 32);
    if constexpr (!Q8_KV) {
        std::vector<sycl::half> hk(kv_elems), hv(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) hk[i] = rng.half_val(-0.25f, 0.25f);
        for (size_t i = 0; i < kv_elems; ++i) hv[i] = rng.half_val(-0.5f, 0.5f);
        t.d_kf = DeviceBuf<sycl::half>(q, kv_elems);
        t.d_vf = DeviceBuf<sycl::half>(q, kv_elems);
        q.memcpy(t.d_kf.p, hk.data(), kv_elems * sizeof(sycl::half)).wait();
        q.memcpy(t.d_vf.p, hv.data(), kv_elems * sizeof(sycl::half)).wait();
    } else {
        std::vector<int8_t> hkq(kv_elems), hvq(kv_elems);
        std::vector<sycl::half> hks(sc_elems), hvs(sc_elems);
        for (size_t i = 0; i < kv_elems; ++i) hkq[i] = rng.q8_val();
        for (size_t i = 0; i < kv_elems; ++i) hvq[i] = rng.q8_val();
        for (size_t i = 0; i < sc_elems; ++i) hks[i] = rng.scale_val();
        for (size_t i = 0; i < sc_elems; ++i) hvs[i] = rng.scale_val();
        t.d_kq = DeviceBuf<int8_t>(q, kv_elems);
        t.d_vq = DeviceBuf<int8_t>(q, kv_elems);
        t.d_ks = DeviceBuf<sycl::half>(q, sc_elems);
        t.d_vs = DeviceBuf<sycl::half>(q, sc_elems);
        q.memcpy(t.d_kq.p, hkq.data(), kv_elems * sizeof(int8_t)).wait();
        q.memcpy(t.d_vq.p, hvq.data(), kv_elems * sizeof(int8_t)).wait();
        q.memcpy(t.d_ks.p, hks.data(), sc_elems * sizeof(sycl::half)).wait();
        q.memcpy(t.d_vs.p, hvs.data(), sc_elems * sizeof(sycl::half)).wait();
    }
    q.wait();
}

template <bool Q8_KV>
void compute_serial_reference(sycl::queue& qRef, b70::GqaSplitKWorkspace& wsRef,
                              float* d_ref_out, StreamTask& t, const char* label) {
    const int max_seq = static_cast<int>(t.seq_len);
    const size_t want = b70::gqa_splitk_workspace_floats(
        t.spec.M, max_seq, t.spec.nh, t.spec.hd, t.spec.swa);
    CHECK_MSG(want > 0, label);
    float* sp = wsRef.ensure(qRef, want);
    CHECK_MSG(sp != nullptr && wsRef.capacity_floats() >= want, label);

    const bool ok = launch_on<Q8_KV>(qRef, t, t.d_Q.p, d_ref_out, sp, wsRef.capacity_floats());
    CHECK_MSG(ok, label);
    // Isolated serial reference: wait immediately after every call before touching outputs.
    qRef.wait();
    qRef.memcpy(t.ref_out.data(), d_ref_out, t.out_floats * sizeof(float)).wait();
    qRef.wait();

    bool finite = true;
    for (float v : t.ref_out) finite = finite && std::isfinite(v);
    CHECK_MSG(finite, label);
}

template <bool Q8_KV>
void submit_overlap_pair(sycl::queue& q, b70::GqaSplitKWorkspace& ws, StreamTask& t) {
    // Pure asynchronous submissions: no queue.wait(), no reserve/ensure, no host blocking.
    const bool ok = launch_on<Q8_KV>(q, t, t.d_Q.p, t.d_out.p, ws.data(), ws.capacity_floats());
    CHECK(ok);
}

void test_workspace_guards_and_lifecycle(sycl::queue& qA, sycl::queue& qB,
                                         b70::GqaSplitKWorkspace& wsA,
                                         b70::GqaSplitKWorkspace& wsB) {
    qA.wait();
    qB.wait();

    // 7. Scratch buffers on qA and qB are non-null and fully disjoint memory ranges.
    CHECK(wsA.data() != nullptr);
    CHECK(wsB.data() != nullptr);
    CHECK(wsA.data() != wsB.data());
    CHECK(wsA.capacity_bytes() == wsA.capacity_floats() * sizeof(float));
    CHECK(wsB.capacity_bytes() == wsB.capacity_floats() * sizeof(float));
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(wsA.data());
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(wsB.data());
    const uintptr_t a1 = a0 + wsA.capacity_bytes();
    const uintptr_t b1 = b0 + wsB.capacity_bytes();
    CHECK(a1 <= b0 || b1 <= a0);

    // 1. Cross-queue rejection: wsA is bound to qA, wsB is bound to qB.
    float* const saved_a = wsA.data();
    const size_t saved_acap = wsA.capacity_floats();
    bool threw_a = false;
    try {
        float* r = wsA.reserve(qB, 1024);
        (void)r;
    } catch (const std::logic_error&) {
        threw_a = true;
    } catch (...) {
    }
    CHECK(threw_a);
    CHECK(wsA.data() == saved_a && wsA.capacity_floats() == saved_acap);

    bool threw_b = false;
    try {
        float* r = wsB.reserve(qA, 1024);
        (void)r;
    } catch (const std::logic_error&) {
        threw_b = true;
    } catch (...) {
    }
    CHECK(threw_b);
    CHECK(wsB.data() != nullptr && wsB.data() != wsA.data());

    ++g_cases;

    // 6. Move-construct / move-assign / release() / rebind lifecycle without leaks or crashes.
    {
        b70::GqaSplitKWorkspace w1;
        float* p1 = w1.reserve(qA, 4096);
        CHECK(p1 != nullptr && w1.data() == p1);
        const size_t cap1 = w1.capacity_floats();
        CHECK(cap1 >= 4096u);
        float* pe = w1.ensure(qA, 1024);  // ensure smaller keeps capacity
        CHECK(pe != nullptr && w1.capacity_floats() >= cap1);

        b70::GqaSplitKWorkspace w2(std::move(w1));  // move-construct transfers ownership & binding
        CHECK(w2.data() == p1 && w2.capacity_floats() == cap1);

        // Moved-from w1 release + rebind to a DIFFERENT queue qB.
        w1.release();
        CHECK(w1.data() == nullptr);
        float* pb = w1.reserve(qB, 8192);
        CHECK(pb != nullptr && w1.data() == pb);
        float* pbg = w1.ensure(qB, 16384);
        CHECK(pbg != nullptr && w1.capacity_floats() >= 16384u);

        // Move-assign over w3's existing allocation on qB: old buffer freed, qA ownership moved in.
        b70::GqaSplitKWorkspace w3;
        float* pw3_old = w3.reserve(qB, 2048);
        CHECK(pw3_old != nullptr);
        w3 = std::move(w2);
        CHECK(w3.data() == p1 && w3.capacity_floats() == cap1);
        CHECK(w3.data() != w1.data());  // w1 still owns a distinct live allocation on qB

        // release() frees and unbinds w3 so it can rebind cleanly to qB.
        w3.release();
        CHECK(w3.data() == nullptr);
        float* pr = w3.reserve(qB, 12345);
        CHECK(pr != nullptr && w3.data() == pr);
        CHECK(w3.data() != w1.data());
        w1.release();
        w3.release();
        CHECK(w1.data() == nullptr && w3.data() == nullptr);
        CHECK(wsA.data() == saved_a && wsA.capacity_floats() == saved_acap);
    }
    ++g_cases;
    qA.wait();
    qB.wait();
}

template <bool Q8_KV>
void run_negative_launch_tests(sycl::queue& qA) {
    constexpr bool Q8 = Q8_KV;
    const Spec spec{Q8, 128, 4, 0, 10, 2};
    const int pos0 = 1024;  // row_len = 1025..1028 (constant splits across all M=4 rows)
    StreamTask proto;
    alloc_and_upload_task<Q8>(qA, proto, spec, pos0, 0xdeadbeefcafe1234ULL ^ (Q8 ? 0x55ULL : 0xaaULL));

    int max_splits = 0;
    for (int m = 0; m < spec.M; ++m) {
        max_splits = std::max(max_splits, b70::detail::gqa_splitk_row_splits(pos0 + m + 1, spec.nh, spec.hd));
    }
    CHECK(max_splits > 0);
    const size_t row_floats = static_cast<size_t>(spec.nh) * static_cast<size_t>(max_splits) *
                              static_cast<size_t>(spec.hd + 2);
    CHECK(row_floats > 0);
    CHECK(static_cast<size_t>(spec.M) * row_floats < b70::detail::kGqaSplitkRowCapFloats);

    const size_t out_floats = proto.out_floats;   // 4*10*128 = 5120
    const size_t q_floats = proto.q_floats;       // 5120
    const size_t tail_floats = static_cast<size_t>(spec.M) * row_floats + 256u;
    const size_t out_buf_floats = out_floats + tail_floats;
    const size_t q_buf_floats = q_floats + tail_floats;

    b70::GqaSplitKWorkspace wsNeg;
    const size_t ws_want = b70::gqa_splitk_workspace_floats(spec.M, pos0 + spec.M, spec.nh, spec.hd, spec.swa);
    CHECK(ws_want >= row_floats);
    wsNeg.reserve(qA, std::max(ws_want, static_cast<size_t>(spec.M) * row_floats));
    CHECK(wsNeg.data() != nullptr && wsNeg.capacity_floats() >= row_floats);

    // Sentinel bit patterns are finite, non-NaN floats with distinct values per index.
    std::vector<float> sentinel(out_buf_floats);
    for (size_t i = 0; i < out_buf_floats; ++i) {
        const uint32_t bits = 0x3f000000u | (static_cast<uint32_t>(i * 2654435761u) & 0x0007ffffu);
        std::memcpy(&sentinel[i], &bits, sizeof(float));
    }
    std::vector<float> q_init(q_buf_floats, 0.125f);
    SplitMix64 rng(0x1122334455667788ULL ^ (Q8 ? 0x99ULL : 0x11ULL));
    for (size_t i = 0; i < q_floats; ++i) q_init[i] = rng.uniform(-0.5f, 0.5f);

    DeviceBuf<float> bigOut(qA, out_buf_floats);
    DeviceBuf<float> bigQ(qA, q_buf_floats);
    const size_t out_bytes = out_buf_floats * sizeof(float);
    std::vector<float> got(out_buf_floats, 0.0f);

    auto reset_out = [&]() {
        qA.memcpy(bigOut.p, sentinel.data(), out_bytes).wait();
        qA.wait();
    };
    auto expect_fail_closed = [&](bool launched, const char* name) {
        ++g_cases;
        qA.wait();
        qA.memcpy(got.data(), bigOut.p, out_bytes).wait();
        qA.wait();
        CHECK_MSG(!launched, name);
        CHECK_MSG(std::memcmp(got.data(), sentinel.data(), out_bytes) == 0, name);
        reset_out();
    };
    auto call = [&](const float* Qp, float* out_p, float* scratch, size_t scratch_floats) {
        return launch_on<Q8>(qA, proto, Qp, out_p, scratch, scratch_floats);
    };

    qA.memcpy(bigQ.p, q_init.data(), q_buf_floats * sizeof(float)).wait();
    qA.wait();

    // 2. nullptr scratch.
    reset_out();
    expect_fail_closed(call(bigQ.p, bigOut.p, nullptr, 0), "nullptr scratch (0 floats)");
    reset_out();
    expect_fail_closed(call(bigQ.p, bigOut.p, nullptr, row_floats), "nullptr scratch (large float count)");

    // 3. Undersized scratch (row_floats - 1).
    expect_fail_closed(call(bigQ.p, bigOut.p, wsNeg.data(), row_floats - 1u), "undersized scratch row_floats-1");

    // 4. Overlapping split_scratch with out: exact base and interior offsets (plenty of scratch_floats given,
    //    so rejection must be caused by overlap rather than undersized capacity).
    expect_fail_closed(call(bigQ.p, bigOut.p, bigOut.p, row_floats), "scratch == out base");
    expect_fail_closed(call(bigQ.p, bigOut.p, bigOut.p + out_floats / 2u, row_floats), "scratch = out + mid");
    expect_fail_closed(call(bigQ.p, bigOut.p, bigOut.p + out_floats - 16u, row_floats), "scratch = out end - 16");

    // 5. Overlapping split_scratch with Q: exact base and interior offsets.
    expect_fail_closed(call(bigQ.p, bigOut.p, bigQ.p, row_floats), "scratch == Q base");
    expect_fail_closed(call(bigQ.p, bigOut.p, bigQ.p + q_floats / 2u, row_floats), "scratch = Q + mid");
    expect_fail_closed(call(bigQ.p, bigOut.p, bigQ.p + q_floats - 16u, row_floats), "scratch = Q end - 16");

    // Verify failed Q-overlap calls never scribbled into Q either.
    {
        std::vector<float> q_after(q_buf_floats, 0.0f);
        qA.memcpy(q_after.data(), bigQ.p, q_buf_floats * sizeof(float)).wait();
        qA.wait();
        CHECK(std::memcmp(q_after.data(), q_init.data(), q_buf_floats * sizeof(float)) == 0);
    }

    // Positive controls on the exact same buffers: valid non-overlapping scratch MUST succeed and write out.
    {
        reset_out();
        const bool ok_valid = call(bigQ.p, bigOut.p, wsNeg.data(), wsNeg.capacity_floats());
        CHECK(ok_valid);
        qA.wait();
        qA.memcpy(got.data(), bigOut.p, out_bytes).wait();
        qA.wait();
        CHECK(std::memcmp(got.data(), sentinel.data(), out_bytes) != 0);

        // Half-open interval boundary: starting exactly at [out + M*n_heads*HD) is NON-overlapping.
        reset_out();
        const bool ok_adj_out = call(bigQ.p, bigOut.p, bigOut.p + out_floats, spec.M * row_floats);
        CHECK(ok_adj_out);
        qA.wait();

        // Starting exactly at [Q + M*n_heads*HD) is also non-overlapping.
        reset_out();
        const bool ok_adj_q = call(bigQ.p, bigOut.p, bigQ.p + q_floats, spec.M * row_floats);
        CHECK(ok_adj_q);
        qA.wait();
        ++g_cases;
    }

    qA.wait();
    // proto and bigOut/bigQ destruct after queue is idle; wsNeg destructs on its owning queue context.
}

void run_all_gpu_tests() {
    sycl::device dev;
    bool found_intel = false;
    for (const sycl::device& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (d.get_info<sycl::info::device::vendor_id>() == 0x8086u) {
            dev = d;
            found_intel = true;
            break;
        }
    }
    if (!found_intel) {
        std::fprintf(stderr, "FAIL: no Intel GPU found for test_ikc_phase0b_gqa_splitk_overlap_gpu\n");
        ++g_fails;
        return;
    }

    sycl::context ctx(dev);
    const sycl::property_list in_order_props{sycl::property::queue::in_order{}};
    sycl::queue qRef(ctx, dev, in_order_props);
    sycl::queue qA(ctx, dev, in_order_props);
    sycl::queue qB(ctx, dev, in_order_props);
    CHECK(qRef.is_in_order() && qA.is_in_order() && qB.is_in_order());

    // Scope all device allocations & workspaces inside ctx/qA/qB/qRef lifetime.
    {
        constexpr size_t WS_RESERVE_FLOATS = 2u * 1024u * 1024u;  // kGqaSplitkRowCapFloats = 8 MiB each
        CHECK(WS_RESERVE_FLOATS == b70::detail::kGqaSplitkRowCapFloats);
        b70::GqaSplitKWorkspace wsRef, wsA, wsB;
        wsRef.reserve(qRef, WS_RESERVE_FLOATS);
        wsA.reserve(qA, WS_RESERVE_FLOATS);
        wsB.reserve(qB, WS_RESERVE_FLOATS);
        CHECK(wsRef.data() != nullptr && wsA.data() != nullptr && wsB.data() != nullptr);
        CHECK(wsA.capacity_floats() >= WS_RESERVE_FLOATS && wsB.capacity_floats() >= WS_RESERVE_FLOATS);

        std::vector<Spec> specs;
        for (bool q8 : {false, true}) {
            for (int hd : {128, 256}) {
                for (int M : {1, 8, 64}) {
                    for (int swa : {0, 512}) {
                        // (nh, nkv) pairs with exact GQA divisibility; nh=10 is non-divisible by NSG=8.
                        specs.push_back(Spec{q8, hd, M, swa, 10, 2});
                        specs.push_back(Spec{q8, hd, M, swa, 32, 8});
                    }
                }
            }
        }
        CHECK(specs.size() == 48u);

        std::vector<PairTask> pairs(specs.size());
        size_t max_out_floats = 0;
        for (size_t i = 0; i < specs.size(); ++i) {
            const Spec& s = specs[i];
            const int base_pos = 131 + static_cast<int>((i * 733u) % 2900u);  // >= 131 so all row_len >= 128
            const int posA = base_pos;
            const int posB = base_pos + 977;  // distinct pos0 on qB vs qA
            const uint64_t seedA = 0x123456789abcdef0ULL ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
            const uint64_t seedB = 0xfedcba9876543211ULL ^ (static_cast<uint64_t>(i) * 0xd1b54a32d192ed03ULL);

            pairs[i].label = "case_idx=" + std::to_string(i);
            if (s.q8) {
                alloc_and_upload_task<true>(qA, pairs[i].a, s, posA, seedA);
                alloc_and_upload_task<true>(qB, pairs[i].b, s, posB, seedB);
            } else {
                alloc_and_upload_task<false>(qA, pairs[i].a, s, posA, seedA);
                alloc_and_upload_task<false>(qB, pairs[i].b, s, posB, seedB);
            }
            max_out_floats = std::max(max_out_floats, pairs[i].a.out_floats);
            max_out_floats = std::max(max_out_floats, pairs[i].b.out_floats);
        }
        qA.wait();
        qB.wait();

        // Phase 1: isolated serial reference outputs on qRef, waiting after every call and copying to host.
        DeviceBuf<float> d_ref_out(qRef, max_out_floats);
        for (size_t i = 0; i < specs.size(); ++i) {
            ++g_cases;
            const std::string la = pairs[i].label + " refA";
            const std::string lb = pairs[i].label + " refB";
            if (specs[i].q8) {
                compute_serial_reference<true>(qRef, wsRef, d_ref_out.p, pairs[i].a, la.c_str());
                compute_serial_reference<true>(qRef, wsRef, d_ref_out.p, pairs[i].b, lb.c_str());
            } else {
                compute_serial_reference<false>(qRef, wsRef, d_ref_out.p, pairs[i].a, la.c_str());
                compute_serial_reference<false>(qRef, wsRef, d_ref_out.p, pairs[i].b, lb.c_str());
            }
            // Sanity: A and B references differ (different pos0 & PRNG data).
            CHECK(pairs[i].a.ref_out.size() == pairs[i].b.ref_out.size());
            CHECK(std::memcmp(pairs[i].a.ref_out.data(), pairs[i].b.ref_out.data(),
                              pairs[i].a.ref_out.size() * sizeof(float)) != 0);
        }
        qA.wait();
        qB.wait();
        qRef.wait();

        // Phase 2: interleaved submissions on qA (wsA) and qB (wsB) with NO waits between queues.
        constexpr int kOverlapRounds = 24;
        const size_t N = pairs.size();
        for (int r = 0; r < kOverlapRounds; ++r) {
            for (size_t i = 0; i < N; ++i) {
                const size_t ia = (i + static_cast<size_t>(r) * 7u) % N;
                size_t ib = 0;
                const int mode = r % 3;
                if (mode == 0) {
                    ib = ia;  // same matrix shape concurrently, different pos0 & PRNG data
                } else if (mode == 1) {
                    ib = (i + static_cast<size_t>(r) * 7u + 3u) % N;  // shifted different case
                } else {
                    ib = (i * 11u + static_cast<size_t>(r) * 13u + 5u) % N;  // gcd(11,48)=1 permutation
                }

                StreamTask& ta = pairs[ia].a;
                StreamTask& tb = pairs[ib].b;
                if (ta.spec.q8) submit_overlap_pair<true>(qA, wsA, ta);
                else submit_overlap_pair<false>(qA, wsA, ta);

                // Deliberately NO qA.wait() / qB.wait() between qA and qB submissions.
                if (tb.spec.q8) submit_overlap_pair<true>(qB, wsB, tb);
                else submit_overlap_pair<false>(qB, wsB, tb);
            }
            qA.wait();
            qB.wait();

            // Enqueue all readbacks without blocking per pair, then verify every output is 0-ULP identical.
            for (size_t p = 0; p < N; ++p) {
                qA.memcpy(pairs[p].a.got_out.data(), pairs[p].a.d_out.p,
                          pairs[p].a.out_floats * sizeof(float)).wait();
                qB.memcpy(pairs[p].b.got_out.data(), pairs[p].b.d_out.p,
                          pairs[p].b.out_floats * sizeof(float)).wait();
            }
            qA.wait();
            qB.wait();

            for (size_t p = 0; p < N; ++p) {
                const std::string ma = pairs[p].label + " overlap A r=" + std::to_string(r);
                const std::string mb = pairs[p].label + " overlap B r=" + std::to_string(r);
                CHECK_MSG(std::memcmp(pairs[p].a.got_out.data(), pairs[p].a.ref_out.data(),
                                      pairs[p].a.out_floats * sizeof(float)) == 0, ma.c_str());
                CHECK_MSG(std::memcmp(pairs[p].b.got_out.data(), pairs[p].b.ref_out.data(),
                                      pairs[p].b.out_floats * sizeof(float)) == 0, mb.c_str());
            }
        }
        // Negative safety & workspace lifecycle gates (after overlap queues are idle).
        test_workspace_guards_and_lifecycle(qA, qB, wsA, wsB);
        run_negative_launch_tests<false>(qA);
        run_negative_launch_tests<true>(qA);

        qA.wait();
        qB.wait();
        qRef.wait();
        pairs.clear();  // free all per-case device buffers before workspaces/queues/context tear down
    }
}

} // namespace

int main() {
    const char* env = std::getenv("B70_GQA_SPLITK");
    if (env != nullptr && (env[0] == '0' || env[0] == 'f' || env[0] == 'F')) {
        std::fprintf(stderr,
                     "FAIL: B70_GQA_SPLITK='%s' disables GQA Split-K; unset B70_GQA_SPLITK or set B70_GQA_SPLITK=1\n",
                     env);
        return 2;
    }
    if (!b70::detail::gqa_splitk_enabled()) {
        std::fprintf(stderr, "FAIL: detail::gqa_splitk_enabled() is false; enable GQA Split-K to run overlap gate\n");
        return 2;
    }

    try {
        run_all_gpu_tests();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "FAIL: uncaught SYCL exception: %s\n", e.what());
        ++g_fails;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: uncaught std::exception: %s\n", e.what());
        ++g_fails;
    }

    if (g_fails == 0) {
        std::printf("PASS test_ikc_phase0b_gqa_splitk_overlap_gpu: cases=%lld checks=%lld fails=0\n",
                    g_cases, g_checks);
        return 0;
    }
    std::printf("FAIL test_ikc_phase0b_gqa_splitk_overlap_gpu: cases=%lld checks=%lld fails=%lld\n",
                g_cases, g_checks, g_fails);
    return 1;
}
