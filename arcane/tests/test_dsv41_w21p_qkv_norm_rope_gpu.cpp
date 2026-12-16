// Wave-21P Track B: exact QA/KV RMSNorm + KV RoPE fusion, optional FP16 pack/sums.
#include "xe2_dsv41_qkv_norm_rope_fuse.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace dv = b70::dsv41_attn;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

const void* P(uintptr_t p) { return reinterpret_cast<const void*>(p); }

void cpu_tests() {
    constexpr uintptr_t qa = 0x10000000, qw = 0x20000000, ka = 0x30000000, kw = 0x40000000;
    constexpr uintptr_t qr = 0x50000000, kv = 0x60000000, hf = 0x70000000, sx = 0x80000000;
    auto valid = [](uintptr_t QA, uintptr_t QW, uintptr_t QR, uintptr_t KA, uintptr_t KW, uintptr_t KV,
                    int M = 512, int pos = 32000, int ratio = 2, float eps = 1e-6f,
                    uintptr_t HF = 0x70000000, uintptr_t SX = 0x80000000) {
        return dv::detail::valid_qkv_norm_rope_io(P(QA), P(QW), P(QR), P(KA), P(KW), P(KV),
                                                  M, pos, ratio, eps, P(HF), P(SX));
    };
    for (int m : {1, 2, 3, 4, 5, 6, 8, 16, 256, 512})
        for (int ratio : {0, 1, 2}) check(valid(qa, qw, qr, ka, kw, kv, m, 0, ratio), "valid shapes");
    check(valid(qa, qw, qr, ka, kw, kv, 1, 0, 0, 1e-20f, 0, 0), "lossless optional outputs absent");
    check(valid(qa, qw, qr, ka, kw, kv, 16, 127, 1, 1e-6f, hf, 0), "V6 FP16 without sums");
    check(valid(qa, qw, qr, ka, kw, kv, 16, 127, 1, 1e-6f, 0, sx), "sums independently optional");
    check(valid(qa, qw, qa, ka, kw, ka), "exact in-place inputs accepted");
    check(valid(qa, qw, qr, ka, kw, kv, 1, INT32_MAX - 1), "last valid position");
    for (int m : {0, -1}) check(!valid(qa, qw, qr, ka, kw, kv, m), "M rejection");
    check(!valid(qa, qw, qr, ka, kw, kv, 1, -1) && !valid(qa, qw, qr, ka, kw, kv, 2, INT32_MAX - 1),
          "position rejection");
    for (int ratio : {-1, 3}) check(!valid(qa, qw, qr, ka, kw, kv, 1, 0, ratio), "ratio rejection");
    for (float eps : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()})
        check(!valid(qa, qw, qr, ka, kw, kv, 1, 0, 0, eps), "epsilon rejection");
    const std::array<uintptr_t, 8> base{qa, qw, qr, ka, kw, kv, hf, sx};
    for (int i = 0; i < 8; ++i) {
        auto p = base;
        p[size_t(i)] = 0;
        if (i < 6) check(!valid(p[0], p[1], p[2], p[3], p[4], p[5], 1, 0, 0, 1e-6f, p[6], p[7]),
                         "required null rejection");
        p = base;
        p[size_t(i)] += 4;
        check(!valid(p[0], p[1], p[2], p[3], p[4], p[5], 1, 0, 0, 1e-6f, p[6], p[7]),
              "alignment rejection");
    }
    check(!valid(qa, qw, qa + 64, ka, kw, kv) && !valid(qa, qw, qr, ka, kw, ka + 64),
          "partial in-place overlap rejection");
    check(!valid(qa, qw, qr, ka, kw, qr) && !valid(qa, qw, kv, ka, kw, kv),
          "QA/KV output overlap rejection");
    check(!valid(qa, qw, qr, ka, kw, kv, 512, 0, 0, 1e-6f, qr, sx) &&
          !valid(qa, qw, qr, ka, kw, kv, 512, 0, 0, 1e-6f, hf, hf) &&
          !valid(qa, qw, qr, ka, kw, kv, 512, 0, 0, 1e-6f, hf, hf + 64),
          "pack output overlap rejection");
    check(!valid(qa, qw, qr, ka, kw, kv, 512, 0, 0, 1e-6f, qa, sx) &&
          !valid(qa, qw, qr, ka, kw, kv, 512, 0, 0, 1e-6f, hf, ka),
          "pack input overlap rejection");
    for (int i = 0; i < 8; ++i) {
        auto p = base;
        p[size_t(i)] = UINTPTR_MAX - 63;
        check(!valid(p[0], p[1], p[2], p[3], p[4], p[5], 512, 0, 0, 1e-6f, p[6], p[7]),
              "pointer overflow rejection");
    }
    std::printf("CPU checks=%d failures=0\n", checks);
}

#if defined(TEST_GPU_MODE) && !defined(B70_SHARED_HOST_ONLY)
using hf = sycl::half;
using Floats = std::vector<float>;
using Halves = std::vector<hf>;
using Clock = std::chrono::steady_clock;
constexpr int kMaxM = 512, kSlots = 40;
constexpr float kEps = 1e-6f;

template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, q)), n(count) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    std::vector<T> read(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
    void write(const std::vector<T>& v) { q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw(); }
    void poison(size_t count) { q.memset(p, 0xa5, count * sizeof(T)).wait_and_throw(); }
};

// Test-local copies of the two lightweight pack kernels avoid pulling the model prefill header.
struct RefPackF16SumKernel {
    const float* x;
    hf* y;
    float* sx;
    size_t blocks;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t blk = it.get_global_linear_id() / 16;
        if (blk >= blocks) return;
        const auto sg = it.get_sub_group();
        const size_t lane = sg.get_local_linear_id(), i = blk * 32 + lane;
        const float lo = x[i], hi = x[i + 16];
        const sycl::vec<float, 1> vlo(sycl::clamp(lo, -65504.0f, 65504.0f));
        const sycl::vec<float, 1> vhi(sycl::clamp(hi, -65504.0f, 65504.0f));
        y[i] = vlo.convert<hf, sycl::rounding_mode::rte>()[0];
        y[i + 16] = vhi.convert<hf, sycl::rounding_mode::rte>()[0];
        float sum = lo + hi;
#pragma unroll
        for (int d = 1; d < 16; d *= 2) sum = sum + sycl::shift_group_left(sg, sum, d);
        if (lane == 0) sx[blk] = sum;
    }
};

struct RefRmsNormPackF16SumKernel {
    const float* x;
    const float* w;
    float* y;
    hf* y_hf;
    float* sx;
    int dim;
    float eps;
    dv::detail::LocalFloats partial;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), local = int(it.get_local_linear_id());
        const size_t off = size_t(it.get_group(0)) * size_t(dim);
        float ss = 0.0f;
        for (int i = local; i < dim; i += 256) ss += x[off + i] * x[off + i];
        const float sum = dv::detail::sum256(it, partial, ss);
        const float r = 1.0f / sycl::sqrt(sum / dim + eps);
        for (int blk = int(sg.get_group_linear_id()); blk < dim / 32; blk += 16) {
            const int col = blk * 32 + lane;
            const size_t i = off + size_t(col);
            const float lo = (x[i] * r) * w[col], hi = (x[i + 16] * r) * w[col + 16];
            y[i] = lo;
            y[i + 16] = hi;
            const sycl::vec<float, 1> vlo(sycl::clamp(lo, -65504.0f, 65504.0f));
            const sycl::vec<float, 1> vhi(sycl::clamp(hi, -65504.0f, 65504.0f));
            y_hf[i] = vlo.convert<hf, sycl::rounding_mode::rte>()[0];
            y_hf[i + 16] = vhi.convert<hf, sycl::rounding_mode::rte>()[0];
            float sum32 = lo + hi;
#pragma unroll
            for (int d = 1; d < 16; d *= 2) {
                const float other = sycl::shift_group_left(sg, sum32, d);
                sum32 = sum32 + other;
            }
            if (lane == 0) sx[off / 32 + blk] = sum32;
        }
    }
};

void ref_pack(sycl::queue& q, const float* x, hf* y, float* sx, int M) {
    const size_t blocks = size_t(M) * (dv::kQLora / 32);
    q.parallel_for(sycl::nd_range<1>{(blocks + 15) / 16 * 256, 256},
                   RefPackF16SumKernel{x, y, sx, blocks});
}

void ref_rms_pack(sycl::queue& q, const float* x, const float* w, float* y, hf* yh, float* sx, int M) {
    q.submit([&](sycl::handler& h) {
        dv::detail::LocalFloats partial(16, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * 256, 256},
                       RefRmsNormPackF16SumKernel{x, w, y, yh, sx, dv::kQLora, kEps, partial});
    });
}

void reference(sycl::queue& q, const float* qa, const float* qw, float* qr,
               const float* ka, const float* kw, float* kv, int M, int pos, int ratio,
               hf* qr_hf, float* qr_sx, bool pack) {
    if (pack && M >= 16) ref_rms_pack(q, qa, qw, qr, qr_hf, qr_sx, M);
    else {
        dv::rms_norm_f32(q, qa, qw, qr, M, dv::kQLora, kEps);
        if (pack) ref_pack(q, qr, qr_hf, qr_sx, M);
    }
    dv::rms_norm_f32(q, ka, kw, kv, M, dv::kHeadDim, kEps);
    dv::rope_last64_inplace_f32(q, kv, pos, nullptr, M, 1, dv::kHeadDim, ratio, true, true);
}

int case_ok = 0, buffer_ok = 0, buffer_total = 0;

template<class T>
void exact(const std::vector<T>& a, const std::vector<T>& b, const char* name, int M, int pos, int ratio, bool pack) {
    ++buffer_total;
    if (a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0) {
        ++buffer_ok;
        return;
    }
    size_t first = 0;
    while (first < std::min(a.size(), b.size()) && std::memcmp(&a[first], &b[first], sizeof(T)) == 0) ++first;
    std::fprintf(stderr, "MISMATCH %s M=%d pos=%d ratio=%d pack=%d index=%zu\n", name, M, pos, ratio, int(pack), first);
    throw std::runtime_error("0-ULP parity failure");
}

void gpu_tests(sycl::queue& q) {
    const std::string pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("Selected PCI %s ZE_AFFINITY_MASK=%s\n", pci.c_str(), std::getenv("ZE_AFFINITY_MASK"));
    check(pci == "0000:e3:00.0", "physical Card 5 PCI");
    check(std::getenv("ZE_AFFINITY_MASK") && std::string(std::getenv("ZE_AFFINITY_MASK")) == "5",
          "ZE_AFFINITY_MASK=5");
    std::printf("Card 5 PCI %s W21P_B=1\n", pci.c_str());
    Buffer<float> qa(q, size_t(kMaxM) * dv::kQLora), ka(q, size_t(kMaxM) * dv::kHeadDim);
    Buffer<float> qw(q, dv::kQLora), kw(q, dv::kHeadDim);
    Buffer<float> rqr(q, size_t(kMaxM) * dv::kQLora), rkv(q, size_t(kMaxM) * dv::kHeadDim);
    Buffer<float> gqr(q, size_t(kMaxM) * dv::kQLora), gkv(q, size_t(kMaxM) * dv::kHeadDim);
    Buffer<hf> rhf(q, size_t(kMaxM) * dv::kQLora), ghf(q, size_t(kMaxM) * dv::kQLora);
    Buffer<float> rsx(q, size_t(kMaxM) * (dv::kQLora / 32)), gsx(q, size_t(kMaxM) * (dv::kQLora / 32));
    std::mt19937 rng(0x21b0);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    Floats hqw(dv::kQLora), hkw(dv::kHeadDim);
    for (float& v : hqw) v = 0.25f + 1.5f * std::abs(dist(rng));
    for (float& v : hkw) v = 0.25f + 1.5f * std::abs(dist(rng));
    qw.write(hqw);
    kw.write(hkw);
    const std::array<int, 10> ms{1, 2, 3, 4, 5, 6, 8, 16, 256, 512};
    const std::array<int, 4> positions{0, 127, 4096, 32000};
    for (int M : ms) {
        Floats hqa(size_t(M) * dv::kQLora), hka(size_t(M) * dv::kHeadDim);
        for (float& v : hqa) v = dist(rng);
        for (float& v : hka) v = dist(rng);
        hqa[0] = 100.0f;
        if (hqa.size() > 1) hqa[1] = -100.0f;
        hka[0] = -0.0f;
        qa.write(hqa);
        ka.write(hka);
        for (int ratio : {0, 1, 2}) for (int pos : positions) for (bool pack : {false, true}) {
            const size_t nq = size_t(M) * dv::kQLora, nk = size_t(M) * dv::kHeadDim, ns = nq / 32;
            rqr.poison(nq); gqr.poison(nq); rkv.poison(nk); gkv.poison(nk);
            if (pack) { rhf.poison(nq); ghf.poison(nq); rsx.poison(ns); gsx.poison(ns); }
            reference(q, qa.p, qw.p, rqr.p, ka.p, kw.p, rkv.p, M, pos, ratio, rhf.p, rsx.p, pack);
            dv::launch_dsv41_qa_kv_norm_rope(q, qa.p, qw.p, gqr.p, ka.p, kw.p, gkv.p, M, pos, ratio, kEps,
                                              pack ? ghf.p : nullptr, pack ? gsx.p : nullptr);
            const auto aqr = rqr.read(nq), bqr = gqr.read(nq), akv = rkv.read(nk), bkv = gkv.read(nk);
            exact(aqr, bqr, "qr", M, pos, ratio, pack);
            exact(akv, bkv, "kv", M, pos, ratio, pack);
            if (pack) {
                exact(rhf.read(nq), ghf.read(nq), "qr_hf", M, pos, ratio, pack);
                exact(rsx.read(ns), gsx.read(ns), "qr_sx", M, pos, ratio, pack);
            }
            ++case_ok;
        }
    }
    std::printf("GPU_CASES_MEMCMP0=%d/240 GPU_BUFFER_MEMCMP0=%d/%d\n", case_ok, buffer_ok, buffer_total);
}

struct Bench {
    int M;
    bool pack;
    size_t sx_stride;
    Buffer<float> qa, ka, qr, kv;
    Buffer<hf> hf;
    Buffer<float> sx;
    Bench(sycl::queue& q, int m, bool p, const Floats& hqa, const Floats& hka)
        : M(m), pack(p), sx_stride((size_t(m) * (dv::kQLora / 32) + 15) / 16 * 16),
          qa(q, size_t(kSlots) * m * dv::kQLora), ka(q, size_t(kSlots) * m * dv::kHeadDim),
          qr(q, size_t(kSlots) * m * dv::kQLora), kv(q, size_t(kSlots) * m * dv::kHeadDim),
          hf(q, p ? size_t(kSlots) * m * dv::kQLora : 1), sx(q, p ? size_t(kSlots) * sx_stride : 1) {
        qa.write(hqa);
        ka.write(hka);
    }
    size_t qoff(int slot) const { return size_t(slot) * M * dv::kQLora; }
    size_t koff(int slot) const { return size_t(slot) * M * dv::kHeadDim; }
    size_t sxoff(int slot) const { return size_t(slot) * sx_stride; }
};

template<class F>
double rotation(sycl::queue& q, F body) {
    const auto start = Clock::now();
    for (int slot = 0; slot < kSlots; ++slot) body(slot);
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / kSlots;
}

std::array<double, 6> bench_case(sycl::queue& q, Bench& b, const float* qw, const float* kw, int pos, int ratio) {
    auto base = [&](int slot) {
        reference(q, b.qa.p + b.qoff(slot), qw, b.qr.p + b.qoff(slot), b.ka.p + b.koff(slot), kw,
                  b.kv.p + b.koff(slot), b.M, pos, ratio, b.pack ? b.hf.p + b.qoff(slot) : nullptr,
                  b.pack ? b.sx.p + b.sxoff(slot) : nullptr, b.pack);
    };
    auto fast = [&](int slot) {
        dv::launch_dsv41_qa_kv_norm_rope(q, b.qa.p + b.qoff(slot), qw, b.qr.p + b.qoff(slot),
                                          b.ka.p + b.koff(slot), kw, b.kv.p + b.koff(slot), b.M, pos, ratio, kEps,
                                          b.pack ? b.hf.p + b.qoff(slot) : nullptr,
                                          b.pack ? b.sx.p + b.sxoff(slot) : nullptr);
    };
    const double a1 = rotation(q, base), b1 = rotation(q, fast), b2 = rotation(q, fast), a2 = rotation(q, base);
    const double a = (a1 + a2) * 0.5, f = (b1 + b2) * 0.5;
    return {a1, b1, b2, a2, a, a / f};
}

void gpu_bench(sycl::queue& q, const Buffer<float>& qw, const Buffer<float>& kw) {
    std::mt19937 rng(0x21bb);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::map<std::pair<int, bool>, std::pair<double, double>> times;
    for (int M : {1, 2, 3, 4, 5, 6, 256, 512}) {
        Floats hqa(size_t(kSlots) * M * dv::kQLora), hka(size_t(kSlots) * M * dv::kHeadDim);
        for (float& v : hqa) v = dist(rng);
        for (float& v : hka) v = dist(rng);
        for (bool pack : {false, true}) {
            if (M > 6 && !pack) continue;
            Bench b(q, M, pack, hqa, hka);
            const auto t = bench_case(q, b, qw.p, kw.p, 4096, 2);
            const double fast = t[4] / t[5];
            times[{M, pack}] = {t[4], fast};
            std::printf("ABBA M=%d pack=%d A1_us=%.4f B1_us=%.4f B2_us=%.4f A2_us=%.4f "
                        "base_us=%.4f fast_us=%.4f speedup=%.6fx\n",
                        M, int(pack), t[0], t[1], t[2], t[3], t[4], fast, t[5]);
        }
    }
    constexpr std::array<double, 6> weights{0.30, 0.20, 0.15, 0.15, 0.10, 0.10};
    double base = 0.0, fast = 0.0;
    for (int M = 1; M <= 6; ++M) for (bool pack : {false, true}) {
        const double w = 0.5 * weights[size_t(M - 1)];
        base += w * times[{M, pack}].first;
        fast += w * times[{M, pack}].second;
    }
    std::printf("WEIGHTED_M1_6 base_us=%.6f fast_us=%.6f speedup=%.6fx threshold=1.35x\n",
                base, fast, base / fast);
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
        cpu_tests();
#if defined(TEST_GPU_MODE) && !defined(B70_SHARED_HOST_ONLY)
        if (argc == 2 && std::string(argv[1]) == "--gpu") {
            sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
            gpu_tests(q);
            Floats hqw(dv::kQLora, 1.0f), hkw(dv::kHeadDim, 1.0f);
            Buffer<float> bqw(q, hqw.size()), bkw(q, hkw.size());
            bqw.write(hqw); bkw.write(hkw);
            gpu_bench(q, bqw, bkw);
            std::printf("GPU checks=%d failures=0\n", checks);
        }
#else
        (void)argc; (void)argv;
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
