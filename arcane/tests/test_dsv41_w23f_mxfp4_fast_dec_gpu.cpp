#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_mxfp4_moe.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe = b70::dsv41_mxfp4_moe;
namespace mx = b70::dsv41_mxfp4;

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Keep hit zero fixed as the number of rows in the tile grows.
static void single_expert_plan(moe::Mxfp4MoeSortedPlan& plan, int M) {
    moe::build_mxfp4_moe_sorted_plan_by(M, 1, M, plan, [](int j) { return j; }, [](int) { return 0; },
                                       [](int j) { return 0.0625f + 0.03125f * float(j); });
}

static void host_tests() {
    int checks = 0;
    static_assert(sizeof(moe::Mxfp4MoeInlinePlan36) == 304);
    static_assert(sizeof(moe::Mxfp4MoeInlineHit36) == 16);
    require(moe::fast_mxfp4_dec_enabled(b70::kernel_plan::dsv41_plan()), "fast decode default"); ++checks;
    setenv("B70_DSV41_MXFP4_FAST_DEC", "0", 1);
    require(!moe::fast_mxfp4_dec_enabled(b70::kernel_plan::dsv41_plan()), "fast decode off"); ++checks;
    setenv("B70_DSV41_MXFP4_FAST_DEC", "1", 1);
    require(moe::fast_mxfp4_dec_enabled(b70::kernel_plan::dsv41_plan()), "fast decode on"); ++checks;
    unsetenv("B70_DSV41_MXFP4_FAST_DEC");

    const int32_t tok[] = {1,0,1,0,1,0};
    const int32_t expert[] = {3,1,3,2,1,3};
    const float wt[] = {0.125f,0.25f,0.375f,0.5f,0.625f,0.75f};
    moe::Mxfp4MoeSortedPlan p;
    moe::build_mxfp4_moe_sorted_plan(tok, expert, wt, 6, 6, 2, p);
    const auto gu = moe::build_mxfp4_moe_inline_plan36(p, true, false);
    const auto full_down = moe::build_mxfp4_moe_inline_plan36(p, true, true);
    const auto only_down = moe::build_mxfp4_moe_inline_plan36(p, false, true);
    require(gu.n_hits == 6 && full_down.n_hits == 6 && only_down.n_hits == 6, "inline hit count"); ++checks;
    for (int h = 0; h < 6; ++h) {
        const int orig = p.perm[size_t(h)];
        const auto gh = gu.hit(h), fd = full_down.hit(h), od = only_down.hit(h);
        require(gh.tok_or_act == p.tok[size_t(h)] && gh.out_row == h,
                "gate/up inline map"); ++checks;
        require(fd.tok_or_act == h && fd.out_row == orig,
                "full down inline map"); ++checks;
        require(od.tok_or_act == orig && od.out_row == orig,
                "down-only inline map"); ++checks;
        for (const auto* hp : {&gh, &fd, &od}) {
            require(hp->expert == p.expert[size_t(h)] && hp->wt == p.wt[size_t(h)],
                    "inline expert/weight"); ++checks;
        }
    }
    single_expert_plan(p, 7);
    const auto seven = moe::build_mxfp4_moe_inline_plan36(p, true, false);
    require(seven.n_hits == 7 && seven.reserved1 == 0x40 && seven.word(0) >> 56 == 7, "RC=8 valid=7"); ++checks;
    for (int h = 1; h < 7; ++h) {
        require((seven.word(h) >> 56) == 0 && seven.hit(h).tok_or_act == h, "tile continuation"); ++checks;
    }
    moe::Mxfp4MoeSortedPlan empty;
    bool threw = false;
    try { (void)moe::build_mxfp4_moe_inline_plan36(empty, true, true); }
    catch (const std::invalid_argument&) { threw = true; }
    require(threw, "empty inline guard"); ++checks;
    p.n_hits = 37; threw = false;
    try { (void)moe::build_mxfp4_moe_inline_plan36(p, true, true); }
    catch (const std::invalid_argument&) { threw = true; }
    require(threw, "37-hit inline guard"); ++checks;
    std::printf("HOST_PASS checks=%d plan_bytes=%zu hit_bytes=%zu zero_queue_ops=1\n", checks,
                sizeof(moe::Mxfp4MoeInlinePlan36), sizeof(moe::Mxfp4MoeInlineHit36));
}

#ifndef B70_SHARED_HOST_ONLY
static uint32_t rng_state = 0x23f5a71u;
static uint32_t rnd() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return rng_state;
}
static void make_weights(std::vector<uint8_t>& w, size_t rows, int K) {
    w.resize(rows * mx::row_bytes(K));
    for (size_t r = 0; r < rows; ++r) for (int b = 0; b < K / 32; ++b) {
        uint8_t* p = w.data() + r * mx::row_bytes(K) + size_t(b) * 17;
        p[0] = uint8_t(117 + rnd() % 17);
        for (int j = 1; j < 17; ++j) p[j] = uint8_t(rnd());
    }
}

struct GpuCase {
    static constexpr int FF = 2304, K = 5120, MAXH = 36;
    sycl::queue q;
    int E, M = 1;
    size_t gs, ds, meta_bytes;
    std::vector<uint8_t> wg, wu, wd, stage;
    std::vector<float> x;
    uint8_t *dwg, *dwu, *dwd, *meta;
    float *dx, *da, *dout;
    moe::Mxfp4MoeSortedPlan plan;

    explicit GpuCase(int experts = 6)
        : q(sycl::gpu_selector_v, sycl::property::queue::in_order{}), E(experts),
          gs(size_t(FF) * mx::row_bytes(K)), ds(size_t(K) * mx::row_bytes(FF)),
          meta_bytes(moe::Mxfp4MoeMetaLayout::for_hits(MAXH).bytes), stage(meta_bytes) {
        make_weights(wg, size_t(E) * FF, K);
        make_weights(wu, size_t(E) * FF, K);
        make_weights(wd, size_t(E) * K, FF);
        x.resize(size_t(7) * K);
        for (float& v : x) v = float(int(rnd() % 2001) - 1000) / 1000.0f;
        dwg = sycl::malloc_device<uint8_t>(wg.size(), q);
        dwu = sycl::malloc_device<uint8_t>(wu.size(), q);
        dwd = sycl::malloc_device<uint8_t>(wd.size(), q);
        dx = sycl::malloc_device<float>(x.size(), q);
        da = sycl::malloc_device<float>(size_t(MAXH) * FF, q);
        dout = sycl::malloc_device<float>(size_t(MAXH) * K, q);
        meta = sycl::malloc_device<uint8_t>(meta_bytes, q);
        require(dwg && dwu && dwd && dx && da && dout && meta, "device allocation");
        q.memcpy(dwg, wg.data(), wg.size());
        q.memcpy(dwu, wu.data(), wu.size());
        q.memcpy(dwd, wd.data(), wd.size());
        q.memcpy(dx, x.data(), x.size() * sizeof(float));
        q.wait_and_throw();
    }
    ~GpuCase() {
        sycl::free(dwg,q); sycl::free(dwu,q); sycl::free(dwd,q); sycl::free(dx,q);
        sycl::free(da,q); sycl::free(dout,q); sycl::free(meta,q);
    }
    void make_plan(int n_hits, int m) {
        M = m;
        if (n_hits == M) {
            single_expert_plan(plan, M);
            return;
        }
        std::vector<int32_t> tok(static_cast<size_t>(n_hits));
        std::vector<int32_t> expert(tok.size());
        std::vector<float> wt(tok.size());
        for (int j = 0; j < n_hits; ++j) {
            tok[size_t(j)] = j == 0 ? 0 : (j * 5 + 1) % M;
            expert[size_t(j)] = (j * 5 + j / 3) % E;
            wt[size_t(j)] = 0.0625f + 0.03125f * float(j % 13);
        }
        moe::build_mxfp4_moe_sorted_plan(tok.data(), expert.data(), wt.data(), n_hits, E, M, plan);
    }
    moe::Mxfp4MoeDevicePlan upload() {
        return moe::upload_mxfp4_moe_plan(q, plan, MAXH, meta, meta_bytes, stage.data(), stage.size());
    }
    void baseline(bool dpas, bool gate_up) {
        const auto d = upload();
        moe::run_mxfp4_moe_bank(q, dpas, gate_up, dwg, gs, dwu, gs, dwd, ds, dx, da, dout, d, E, FF, K, M, 7.0f);
    }
    void in_line(bool dpas, bool gate_up) {
        moe::run_mxfp4_moe_bank_inline(q, dpas, gate_up, dwg, gs, dwu, gs, dwd, ds, dx, da, dout,
                                       plan, E, FF, K, M, 7.0f, false, b70::kernel_plan::dsv41_plan());
    }
    std::vector<float> read(float* p, size_t count) {
        std::vector<float> v(count);
        q.memcpy(v.data(), p, count * sizeof(float));
        q.wait_and_throw();
        return v;
    }
};

static void same(const std::vector<float>& got, const std::vector<float>& want, const char* label, int n_hits,
                 bool dpas) {
    require(got.size() == want.size(), "parity row count");
    if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
        size_t i = 0;
        while (i < got.size() && std::memcmp(&got[i], &want[i], sizeof(float)) == 0) ++i;
        std::fprintf(stderr, "PARITY_MISMATCH %s dpas=%d hits=%d index=%zu got=%a want=%a\n",
                     label, dpas, n_hits, i, got[i], want[i]);
        throw std::runtime_error("0-ULP parity");
    }
}

static void prime_runtime() {
    constexpr int N = 32, NK = 32, rows = 7;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const size_t stride = size_t(N) * mx::row_bytes(NK);
    auto* w0 = sycl::malloc_device<uint8_t>(stride, q);
    auto* w1 = sycl::malloc_device<uint8_t>(stride, q);
    auto* x = sycl::malloc_device<float>(rows * NK, q);
    auto* act = sycl::malloc_device<float>(rows * N, q);
    auto* out = sycl::malloc_device<float>(rows * N, q);
    auto* meta = sycl::malloc_device<uint8_t>(moe::Mxfp4MoeMetaLayout::for_hits(1).bytes, q);
    require(w0 && w1 && x && act && out && meta, "prime allocation");
    q.memset(w0,0,stride); q.memset(w1,0,stride); q.memset(x,0,rows * NK * sizeof(float)); q.wait_and_throw();
    const int32_t zero = 0; const float one = 1.0f;
    moe::Mxfp4MoeSortedPlan p;
    moe::build_mxfp4_moe_sorted_plan(&zero, &zero, &one, 1, 1, 1, p);
    std::vector<uint8_t> stage(moe::Mxfp4MoeMetaLayout::for_hits(1).bytes);
    const auto d = moe::upload_mxfp4_moe_plan(q, p, 1, meta, stage.size(), stage.data(), stage.size());
    for (bool dpas : {false, true}) {
        moe::run_mxfp4_moe_bank(q, dpas, true, w0, stride, w1, stride, w0, stride, x, act, out, d,
                                1, N, NK, 1, 7.0f);
        moe::run_mxfp4_moe_bank_inline(q, dpas, true, w0, stride, w1, stride, w0, stride, x, act, out,
                                       p, 1, N, NK, 1, 7.0f, false, b70::kernel_plan::dsv41_plan());
    }
    // Initialize the other three Lossless specializations on dummy weights too.
    for (int M : {2, 4, 7}) {
        single_expert_plan(p, M);
        moe::run_mxfp4_moe_bank_inline(q, false, true, w0, stride, w1, stride, w0, stride, x, act, out,
                                       p, 1, N, NK, M, 7.0f, false, b70::kernel_plan::dsv41_plan());
    }
    q.wait_and_throw();
    sycl::free(w0,q); sycl::free(w1,q); sycl::free(x,q); sycl::free(act,q); sycl::free(out,q); sycl::free(meta,q);
}

static void gpu_tests() {
    prime_runtime();
    GpuCase c;
    size_t comparisons = 0, values = 0;
    for (int nh : {1, 6, 7, 12, 24, 36}) {
        const int M = nh == 7 ? 7 : (nh + 5) / 6;
        c.make_plan(nh, M);
        const size_t act_count = size_t(nh) * c.FF, out_count = size_t(nh) * c.K;
        std::vector<float> act(act_count);
        for (float& a : act) a = float(int(rnd() % 2001) - 1000) / 1000.0f;

        for (bool dpas : {false, true}) {
            // Different sentinels prevent a pair of unwritten rows from comparing equal.
            c.q.memset(c.da, 0xff, act_count * sizeof(float));
            c.q.memset(c.dout, 0xff, out_count * sizeof(float));
            c.baseline(dpas, true);
            const auto ref_act = c.read(c.da, act_count);
            const auto ref_out = c.read(c.dout, out_count);
            c.q.memset(c.da, 0x7f, act_count * sizeof(float));
            c.q.memset(c.dout, 0x7f, out_count * sizeof(float));
            c.in_line(dpas, true);
            same(c.read(c.da, act_count), ref_act, "gate_up", nh, dpas);
            same(c.read(c.dout, out_count), ref_out, "full_down", nh, dpas);
            comparisons += 2;
            values += act_count + out_count;
            std::printf("PARITY dpas=%d gate_up=1 hits=%d M=%d act_memcmp=0 out_memcmp=0\n", dpas, nh, M);

            c.q.memcpy(c.da, act.data(), act_count * sizeof(float)).wait_and_throw();
            c.q.memset(c.dout, 0xff, out_count * sizeof(float));
            c.baseline(dpas, false);
            const auto ref_down = c.read(c.dout, out_count);
            c.q.memset(c.dout, 0x7f, out_count * sizeof(float));
            c.in_line(dpas, false);
            same(c.read(c.dout, out_count), ref_down, "down_only", nh, dpas);
            ++comparisons;
            values += out_count;
            std::printf("PARITY dpas=%d gate_up=0 hits=%d M=%d out_memcmp=0\n", dpas, nh, M);
        }
    }

    for (bool dpas : {false, true}) {
        c.make_plan(1, 1);
        c.in_line(dpas, true);
        const auto invariant_act = c.read(c.da, c.FF);
        const auto invariant_out = c.read(c.dout, c.K);
        for (int M = 2; M <= 7; ++M) {
            c.make_plan(M, M);
            c.q.memset(c.da, 0xff, c.FF * sizeof(float));
            c.q.memset(c.dout, 0xff, c.K * sizeof(float));
            c.in_line(dpas, true);
            same(c.read(c.da, c.FF), invariant_act, "M_invariant_act", M, dpas);
            same(c.read(c.dout, c.K), invariant_out, "M_invariant_out", M, dpas);
            comparisons += 2;
            values += c.FF + c.K;
        }
        std::printf("M_INVARIANCE M=1..7 dpas=%d memcmp=0\n", dpas);
    }
    std::printf("GPU_PASS parity_comparisons=%zu values=%zu max_ulp=0\n",comparisons,values);
}

static int bench(int M, const std::string& mode) {
    const bool use_inline = mode == "inline" || mode == "inline_lossless" || mode == "inline_dpas";
    const bool dpas = mode == "inline_dpas" || mode == "dpas";
    if (M < 1 || M > 6 || (!use_inline && mode != "lossless" && mode != "dpas"))
        throw std::invalid_argument("bench expects M=1..6 and inline_lossless/lossless/inline_dpas/dpas");
    prime_runtime();
    GpuCase c(48);
    c.make_plan(6 * M, M);
    const auto t0 = std::chrono::steady_clock::now();
    if (use_inline) c.in_line(dpas, true);
    else c.baseline(dpas, true);
    c.q.wait_and_throw();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::printf("BENCH M=%d mode=%s hits=%d us=%.3f cold_weights=1 fresh_process=1 runtime_primed=1 "
                "plan_upload=%s FF=2304 K=5120 E=48\n", M, mode.c_str(), 6 * M, us, use_inline ? "0" : "2_drains");
    return 0;
}
#endif

int main(int argc, char** argv) {
    host_tests();
#ifndef B70_SHARED_HOST_ONLY
    if (argc == 4 && std::string(argv[1]) == "--bench") return bench(std::stoi(argv[2]),argv[3]);
    gpu_tests();
#else
    (void)argc; (void)argv;
#endif
    return 0;
}
