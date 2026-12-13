// Card-5 0-ULP parity, boundary, and 128K KV-sweep benchmark test for b70::swa_relpe::launch_attn_full.
// Compile with Arcane's exact FP flags:
//   -O3 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
#include "../include/kernels/attention/xe2_swa_relpe.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace sr = b70::swa_relpe;

void exact_bits(sycl::queue& q, const char* label, const float* ref, const float* got, size_t n) {
    std::vector<float> a(n), b(n + 1);
    q.memcpy(a.data(), ref, n * sizeof(float));
    q.memcpy(b.data(), got, (n + 1) * sizeof(float));
    q.wait_and_throw();
    if (std::bit_cast<uint32_t>(b[n]) != UINT32_MAX) {
        throw std::runtime_error(std::string(label) + " wrote past trailing canary");
    }
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
            std::fprintf(stderr, "%s[%zu] ref=%a (0x%08x) got=%a (0x%08x)\n",
                         label, i, a[i], std::bit_cast<uint32_t>(a[i]),
                         b[i], std::bit_cast<uint32_t>(b[i]));
            break;
        }
        throw std::runtime_error(std::string(label) + " 0-ULP mismatch");
    }
}

struct FullAttnFixture {
    int nh = 0;
    int nkvh = 0;
    int vld = 0;
    int max_ntok = 0;
    int ext = 1024;
    int nr = 16;
    sycl::half* K = nullptr;
    sycl::half* Vt = nullptr;
    float* Q = nullptr;
    float* Rc = nullptr;
    float* rel_bias = nullptr;
    float* sink = nullptr;
    float* gate = nullptr;
    float* out_ref = nullptr;
    float* out_got = nullptr;

    void init(DeviceContext& dev, std::mt19937& rng, int nh_, int nkvh_, int max_pos, int max_ntok_) {
        nh = nh_;
        nkvh = nkvh_;
        max_ntok = max_ntok_;
        vld = ((max_pos + 127) / 128) * 128;
        const size_t k_elems = static_cast<size_t>(vld) * static_cast<size_t>(nkvh) * sr::HD;
        const size_t q_elems = static_cast<size_t>(max_ntok) * static_cast<size_t>(nh) * sr::HD;
        K = dev.alloc_dev<sycl::half>(k_elems);
        Vt = dev.alloc_dev<sycl::half>(k_elems);
        Q = dev.alloc_dev<float>(q_elems);
        Rc = dev.alloc_dev<float>(static_cast<size_t>(max_ntok) * static_cast<size_t>(nh) * nr);
        rel_bias = dev.alloc_dev<float>(static_cast<size_t>(ext) * nr);
        sink = dev.alloc_dev<float>(static_cast<size_t>(max_ntok) * static_cast<size_t>(nh));
        gate = dev.alloc_dev<float>(q_elems);
        out_ref = dev.alloc_dev<float>(q_elems);
        out_got = dev.alloc_dev<float>(q_elems + 1);

        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
        // Reuse bounded host staging while keeping K/V non-uniform.
        // A queue orders device work, not host reuse/destruction of copy sources.
        auto copy = [&](void* dst, const void* src, size_t bytes) {
            dev.q.memcpy(dst, src, bytes).wait_and_throw();
        };
        const int pat = std::min(vld, 4096);
        std::vector<sycl::half> kh_pat(static_cast<size_t>(pat) * nkvh * sr::HD);
        for (auto& v : kh_pat) v = sycl::half(dist(rng));
        for (int off = 0; off < vld; off += pat) {
            const int chunk = std::min(pat, vld - off);
            copy(K + static_cast<size_t>(off) * nkvh * sr::HD,
                         kh_pat.data(),
                         static_cast<size_t>(chunk) * nkvh * sr::HD * sizeof(sycl::half));
        }
        std::vector<sycl::half> v_row(static_cast<size_t>(vld));
        for (int c = 0; c < nkvh * sr::HD; ++c) {
            for (int p = 0; p < pat; ++p) v_row[p] = sycl::half(dist(rng));
            for (int p = pat; p < vld; ++p) v_row[p] = v_row[p % pat];
            copy(Vt + static_cast<size_t>(c) * vld, v_row.data(), static_cast<size_t>(vld) * sizeof(sycl::half));
        }

        auto fill_f32 = [&](float* dst, size_t n) {
            std::vector<float> buf(n);
            for (auto& x : buf) x = dist(rng);
            copy(dst, buf.data(), n * sizeof(float));
        };
        fill_f32(Q, q_elems);
        fill_f32(Rc, static_cast<size_t>(max_ntok) * nh * nr);
        fill_f32(rel_bias, static_cast<size_t>(ext) * nr);
        fill_f32(sink, static_cast<size_t>(max_ntok) * nh);
        fill_f32(gate, q_elems);
    }

    sr::AttnArgs args(int pos0, int ntok, float* out) const {
        sr::AttnArgs a;
        a.ntok = ntok;
        a.pos0 = pos0;
        a.nh = nh;
        a.nkvh = nkvh;
        a.win = 0;
        a.ext = ext;
        a.scale = 1.0f / std::sqrt(static_cast<float>(sr::HD));
        a.Q = Q;
        a.K = K;
        a.Vt = Vt;
        a.vld = vld;
        a.km = 0x7fffffff;
        a.Rc = Rc;
        a.rel_bias = rel_bias;
        a.nr = nr;
        a.sink = sink;
        a.gate = gate;
        a.out = out;
        return a;
    }
};

void run_seq_ref(sycl::queue& q, const FullAttnFixture& fx, int pos0, int ntok, const sr::Workspace& ws) {
    for (int t = 0; t < ntok; ++t) {
        sr::AttnArgs a = fx.args(pos0 + t, 1, fx.out_ref + static_cast<size_t>(t) * fx.nh * sr::HD);
        a.Q = fx.Q + static_cast<size_t>(t) * fx.nh * sr::HD;
        a.Rc = fx.Rc + static_cast<size_t>(t) * fx.nh * fx.nr;
        a.sink = fx.sink + static_cast<size_t>(t) * fx.nh;
        a.gate = fx.gate + static_cast<size_t>(t) * fx.nh * sr::HD;
        sr::launch_attn_full<3>(q, a, ws);
    }
}

void set_canary(sycl::queue& q, float* out, size_t n) {
    const uint32_t sentinel = UINT32_MAX;
    q.memset(out, 0xA5, n * sizeof(float));
    q.memcpy(out + n, &sentinel, sizeof(sentinel));
    q.wait_and_throw();
}

void check_mode(sycl::queue& q, const char* label, const FullAttnFixture& fx, int pos0, int ntok,
                const sr::Workspace& ws_ref, const sr::Workspace& ws_test, const char* env_val) {
    ::setenv("B70_INK_FULL_ATTN_GROUP_STREAM", env_val, 1);
    run_seq_ref(q, fx, pos0, ntok, ws_ref);
    const size_t elems = static_cast<size_t>(ntok) * fx.nh * sr::HD;
    set_canary(q, fx.out_got, elems);
    sr::AttnArgs a = fx.args(pos0, ntok, fx.out_got);
    sr::launch_attn_full<3>(q, a, ws_test);
    q.wait_and_throw();
    exact_bits(q, label, fx.out_ref, fx.out_got, elems);
}

double bench_us(sycl::queue& q, const FullAttnFixture& fx, int pos0, int ntok,
                const sr::Workspace& ws, const char* env_val, int warmup = 6, int reps = 40) {
    ::setenv("B70_INK_FULL_ATTN_GROUP_STREAM", env_val, 1);
    sr::AttnArgs a = fx.args(pos0, ntok, fx.out_got);
    for (int i = 0; i < warmup; ++i) sr::launch_attn_full<3>(q, a, ws);
    q.wait_and_throw();
    std::vector<double> us;
    us.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        sr::launch_attn_full<3>(q, a, ws);
        q.wait_and_throw();
        const auto t1 = std::chrono::steady_clock::now();
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}
} // namespace

int main() {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    if (!selector || std::strcmp(selector, "level_zero:5") != 0) {
        std::fprintf(stderr, "Refusing GPU test without ONEAPI_DEVICE_SELECTOR=level_zero:5\n");
        return 2;
    }
    std::mt19937 rng(0x17A128u);
    DeviceContext dev(sycl::device{sycl::gpu_selector_v}, 5);
    auto& q = dev.q;
    std::printf("[INFO] Device: %s\n", dev.dev.get_info<sycl::info::device::name>().c_str());

    // TP=2 full-attention geometry: nh=12, nkvh=4, G=3, 128K capacity
    FullAttnFixture fx2;
    fx2.init(dev, rng, 12, 4, 128128, 19);

    sr::Workspace ws_small  = sr::alloc_workspace(q, 12288, 192, 0, 0, 0, 0);  // bcap=128 (96*128)
    sr::Workspace ws_legacy = sr::alloc_workspace(q, 24576, 192, 0, 0, 0, 0);  // Inkling TP=1/2 legacy (bcap=256)
    sr::Workspace ws_single = sr::alloc_workspace(q, 98304, 192, 0, 0, 0, 0);  // TP=2 128K single-pass (96*1024)

    // Reuse the owning workspace to isolate the launch geometry without another allocation.
    // This view has bcap=512 for 8 tokens and 12 query heads; leave q null and free only ws_single.
    sr::Workspace ws_mid;
    ws_mid.part = ws_single.part;
    ws_mid.pml = ws_single.pml;
    ws_mid.st = ws_single.st;
    ws_mid.scr = ws_single.scr;
    ws_mid.st_rows = ws_single.st_rows;
    ws_mid.scr_floats = ws_single.scr_floats;
    ws_mid.part_rows_blocks = 8u * 12u * 512u;

    // 1. 128K parity across legacy, streaming tiers and TP=2 single-pass
    check_mode(q, "tp2_128k_legacy_off",  fx2, 127992, 8, ws_single, ws_legacy, "0");
    check_mode(q, "tp2_128k_stream_256",  fx2, 127992, 8, ws_single, ws_legacy, "1");
    check_mode(q, "tp2_128k_stream_128",  fx2, 127992, 8, ws_single, ws_small,  "1");
    check_mode(q, "tp2_128k_stream_512",  fx2, 127992, 8, ws_single, ws_mid,    "1");
    check_mode(q, "tp2_128k_single_pass", fx2, 127992, 8, ws_single, ws_single, "1");

    // At the 512-block seam the last query just fits, or three queries fit and five spill.
    check_mode(q, "tp2_64k_fit_b512",      fx2, 65528, 8, ws_single, ws_mid, "1");
    check_mode(q, "tp2_64k_cross_b512",    fx2, 65533, 8, ws_single, ws_mid, "1");

    // 2. Boundary-straddling step where tokens 0..2 end in block 255 and tokens 3..7 spill into block 256
    for (int ntok : {2, 3, 5, 7, 8, 19}) {
        const std::string tag_s = "tp2_boundary_b256_ntok" + std::to_string(ntok);
        const std::string tag_c = "tp2_boundary_b128_ntok" + std::to_string(ntok);
        const std::string tag_p = "tp2_boundary_1p_ntok" + std::to_string(ntok);
        check_mode(q, tag_s.c_str(), fx2, 32765, ntok, ws_single, ws_legacy, "1");
        check_mode(q, tag_c.c_str(), fx2, 32765, ntok, ws_single, ws_small,  "1");
        check_mode(q, tag_p.c_str(), fx2, 32765, ntok, ws_single, ws_single, "1");
    }

    // 3. Single-chunk edge case where token 0..2 span 128 blocks and token 3..7 span 129 blocks (bcap=128, 2 chunks)
    check_mode(q, "tp2_16k_boundary_b128", fx2, 16381, 8, ws_single, ws_small, "1");

    // 4. TP=1 geometry sanity at 32K+ (nh=24, nkvh=8, G=3, 24*257 = 6168 per_tok, 8*24*128 = 24576 -> bcap=128)
    // Buffers were allocated via dev.alloc_dev and are owned/freed by DeviceContext::~DeviceContext().
    {
        FullAttnFixture fx1;
        fx1.init(dev, rng, 24, 8, 33024, 8);
        check_mode(q, "tp1_32k_legacy_off", fx1, 32765, 8, ws_single, ws_legacy, "0");
        check_mode(q, "tp1_32k_stream_128", fx1, 32765, 8, ws_single, ws_legacy, "1");
    }

    // 5. Fallback safety: tiny part_rows_blocks where bcap_group < 128 but per_tok fits once, plus st=nullptr fallback
    {
        ::setenv("B70_INK_FULL_ATTN_GROUP_STREAM", "1", 1);
        run_seq_ref(q, fx2, 127992, 8, ws_single);
        sr::Workspace ws_tiny = sr::alloc_workspace(q, 12000, 192, 0, 0, 0, 0);
        const size_t elems = static_cast<size_t>(8) * 12 * sr::HD;
        set_canary(q, fx2.out_got, elems);
        sr::AttnArgs a = fx2.args(127992, 8, fx2.out_got);
        sr::launch_attn_full<3>(q, a, ws_tiny);
        q.wait_and_throw();
        exact_bits(q, "fallback_bcap_lt_128", fx2.out_ref, fx2.out_got, elems);

        sr::Workspace ws_nost;
        ws_nost.part = ws_legacy.part;
        ws_nost.pml = ws_legacy.pml;
        ws_nost.part_rows_blocks = ws_legacy.part_rows_blocks;
        set_canary(q, fx2.out_got, elems);
        sr::launch_attn_full<3>(q, a, ws_nost);
        q.wait_and_throw();
        exact_bits(q, "fallback_no_st", fx2.out_ref, fx2.out_got, elems);

        bool threw_unordered = false;
        try {
            sycl::queue ooo(dev.ctx, dev.dev);
            sr::launch_attn_full<3>(ooo, a, ws_legacy);
        } catch (const std::runtime_error&) {
            threw_unordered = true;
        }
        if (!threw_unordered) {
            throw std::runtime_error("Expected unordered queue to throw in launch_attn_full");
        }
        sr::free_workspace(ws_tiny);
    }

    // 6. Card-5 40-rep latency benchmark at 128K (nh=12, nkvh=4, pos0=127992, ntok=8)
    const double us_legacy = bench_us(q, fx2, 127992, 8, ws_legacy, "0");
    const double us_stream = bench_us(q, fx2, 127992, 8, ws_legacy, "1");
    const double us_mid    = bench_us(q, fx2, 127992, 8, ws_mid,    "1");
    const double us_single = bench_us(q, fx2, 127992, 8, ws_single, "1");
    // Exact 128K KV cache bytes (K + Vt FP16 across 4 KV heads, 128 dims, 128,000 rows)
    const double kv_mb = static_cast<double>(128000ULL * 4ULL * sr::HD * 2ULL * 2ULL) / 1e6;
    std::printf("[PASS] All 0-ULP + boundary + fallback tests passed!\n");
    std::printf("[BENCH 128K TP=2 ntok=8] KV=%.1f MB/layer | legacy(0)=%.1f us (%.1f GB/s eff) | "
                "stream_256(1)=%.1f us (%.2fx, %.1f GB/s) | stream_512(1)=%.1f us (%.2fx, %.1f GB/s) | "
                "single_pass(1)=%.1f us (%.2fx, %.1f GB/s)\n",
                kv_mb,
                us_legacy, kv_mb / (us_legacy / 1e3),
                us_stream, us_legacy / us_stream, kv_mb / (us_stream / 1e3),
                us_mid, us_legacy / us_mid, kv_mb / (us_mid / 1e3),
                us_single, us_legacy / us_single, kv_mb / (us_single / 1e3));

    sr::free_workspace(ws_small);
    sr::free_workspace(ws_legacy);
    sr::free_workspace(ws_single);
    if (us_legacy / us_stream < 1.8 || us_legacy / us_single < 2.2) {
        std::fprintf(stderr, "Expected >= 1.8x (stream) / >= 2.2x (single_pass) 128K speedup on Card 5!\n");
        return 2;
    }
    return 0;
}
