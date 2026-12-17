// Wave-21Y Track B: standalone single-launch prefill parity, resources and cold ABBA.
#ifdef B70_SHARED_HOST_ONLY
#include "gguf.hpp"
#else
#include "deepseek41_lossless_hits_mr.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

#ifdef B70_SHARED_HOST_ONLY
static_assert(b70::GGML_IQ1_S != b70::GGML_IQ1_M && b70::GGML_IQ2_XXS != b70::GGML_IQ3_XXS);
void host_only_test() { std::puts("HOST_ONLY_SYNTAX_OK"); }
#else
using namespace b70;
namespace fast = b70::dsv41_lossless_hits_mr;
static_assert(!fast::prefill_eligible(GGML_Q2_K, fast::Pass::gate_up));
static_assert(fast::prefill_eligible(GGML_IQ1_S, fast::Pass::down) ==
              (fast::prefill_speedup(GGML_IQ1_S, fast::Pass::down) >= 1.05));
#ifndef B70_XE_LPG
namespace pd = fast::prefill_detail;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Hit = dsv41_ep::EpRankHit;
constexpr int E = 5120, FF = 2304, K = 5120, M = 512, EXPERTS = 64;
constexpr std::array<uint32_t, 6> types{
    GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS};
static_assert(fast::kMaxPrefillHits == 4096 && pd::kMetaBytes == 65536);

struct Bank { const uint8_t* p; size_t stride; };
struct Config { int max_cnt, r; };
constexpr std::array<Config, 4> configs{{{8, 2}, {8, 1}, {4, 2}, {4, 1}}};
bool enabled(fast::Pass pass, Config cfg) {
    if (!cfg.max_cnt) return true;
    if (pass == fast::Pass::gate_up) return cfg.max_cnt == 4;
    return cfg.max_cnt != 8 || cfg.r != 2;
}

Bank make_bank(DeviceContext& dev, uint32_t type, int rows, int cols, uint32_t seed, Bytes& host) {
    const size_t rb = iquant_detail::row_bytes(type, cols), stride = rows * rb;
    host.resize(EXPERTS * stride);
    std::mt19937 rng(seed);
    for (auto& v : host) v = uint8_t(rng());
    const size_t block = iquant_detail::block_bytes(type);
    for (size_t off = 0; off < host.size(); off += block) {
        if (type == GGML_IQ1_M) {
            const uint16_t scale = uint16_t(0x2800 + (rng() & 0x7ff));
            for (int s = 0; s < 4; ++s) {
                uint16_t v = uint16_t(host[off + 48 + 2 * s]) |
                             (uint16_t(host[off + 49 + 2 * s]) << 8);
                v = uint16_t((v & 0x0fffu) | (((scale >> (4 * s)) & 15u) << 12));
                host[off + 48 + 2 * s] = uint8_t(v);
                host[off + 49 + 2 * s] = uint8_t(v >> 8);
            }
        } else {
            const uint16_t scale = uint16_t((type == GGML_IQ1_S ? 0x2800 : 0x1800) + (rng() & 0x7ff));
            host[off] = uint8_t(scale);
            host[off + 1] = uint8_t(scale >> 8);
        }
    }
    auto* p = dev.alloc_dev<uint8_t>(host.size());
    dev.q.memcpy(p, host.data(), host.size()).wait_and_throw();
    return {p, stride};
}

std::vector<Hit> make_hits(int n, uint32_t seed) {
    require(n >= 1 && n <= fast::kMaxPrefillHits, "test hit count");
    std::vector<Hit> hits(static_cast<size_t>(n));
    std::mt19937 rng(seed);
    for (int i = 0; i < n; ++i) {
        hits[size_t(i)] = Hit{(i * 5 + i / 3) % M, i % dsv41_ep::kTopK,
                              int(rng() & 63u), float(int(i % 7) - 3) * 0.03125f + 0.375f};
    }
    if (n > 1) hits[1] = hits[0];  // exact duplicate token+expert, distinct original hit slot
    if (n > 8) {
        hits[7].token_idx = hits[2].token_idx;
        hits[7].local_expert = hits[2].local_expert;
    }
    return hits;
}

Dsv41HitPack36 slice_pack(const std::vector<Hit>& hits, int base, int count) {
    Dsv41HitPack36 p{};
    for (int j = 0; j < count; ++j) {
        const auto& h = hits[size_t(base + j)];
        p.token_idx[j] = uint16_t(h.token_idx);
        p.local_expert[j] = uint16_t(h.local_expert);
        p.weight[j] = h.weight;
    }
    return p;
}

void reference_gate(DeviceContext& dev, uint32_t type, Bank gate, Bank up, const float* x, float* act,
                    const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        const auto p = slice_pack(hits, base, count);
        launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride, up.p, up.stride,
            x, act + size_t(base) * FF, p, count, M, EXPERTS, FF, K, 30.0f, true, true);
    }
}

void reference_down(DeviceContext& dev, uint32_t type, Bank down, const float* act, float* out,
                    const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        const auto p = slice_pack(hits, base, count);
        launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride,
            act + size_t(base) * FF, out + size_t(base) * E, p, count, EXPERTS, E, FF, true, true);
    }
}

bool mr_baseline(uint32_t type) {
    return type == GGML_IQ1_M || type == GGML_IQ1_S || type == GGML_IQ2_XS;
}

void baseline_gate(DeviceContext& dev, uint32_t type, Bank gate, Bank up, const float* x, float* act,
                   const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        const auto p = slice_pack(hits, base, count);
        if (mr_baseline(type)) {
            require(fast::try_launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride,
                up.p, up.stride, x, act + size_t(base) * FF, p, count, M, EXPERTS, FF, K, 30.0f,
                true, true), "MR baseline gate declined");
        } else {
            launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride, up.p, up.stride,
                x, act + size_t(base) * FF, p, count, M, EXPERTS, FF, K, 30.0f, true, true);
        }
    }
}

void baseline_down(DeviceContext& dev, uint32_t type, Bank down, const float* act, float* out,
                   const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        const auto p = slice_pack(hits, base, count);
        if (mr_baseline(type)) {
            require(fast::try_launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride,
                act + size_t(base) * FF, out + size_t(base) * E, p, count, EXPERTS, E, FF,
                true, true), "MR baseline down declined");
        } else {
            launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride,
                act + size_t(base) * FF, out + size_t(base) * E, p, count, EXPERTS, E, FF, true, true);
        }
    }
}

void new_gate(DeviceContext& dev, uint32_t type, Bank gate, Bank up, const float* x, float* act,
              const std::vector<Hit>& hits, Config cfg) {
    const int n = int(hits.size());
    const bool launched = cfg.max_cnt ? pd::launch_gate_up(dev.q, type, gate.p, gate.stride, up.p, up.stride,
        x, act, hits.data(), n, M, EXPERTS, FF, K, 30.0f, cfg.max_cnt, cfg.r)
        : fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, type, gate.p, gate.stride,
            up.p, up.stride, x, act, hits.data(), n, M, EXPERTS, FF, K, 30.0f);
    require(launched, "prefill gate declined");
}

void new_down(DeviceContext& dev, uint32_t type, Bank down, const float* act, float* out,
              const std::vector<Hit>& hits, Config cfg) {
    const int n = int(hits.size());
    const bool launched = cfg.max_cnt ? pd::launch_down(dev.q, type, down.p, down.stride, act, out,
        hits.data(), n, EXPERTS, E, FF, cfg.max_cnt, cfg.r)
        : fast::try_launch_dsv41_routed_hits_prefill_down_scale(dev.q, type, down.p, down.stride,
            act, out, hits.data(), n, EXPERTS, E, FF);
    require(launched, "prefill down declined");
}

void exact(DeviceContext& dev, const char* label, const float* ref, const float* got, size_t n) {
    Floats a(n), b(n);
    dev.q.memcpy(a.data(), ref, n * sizeof(float));
    dev.q.memcpy(b.data(), got, n * sizeof(float)).wait_and_throw();
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) if (std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::fprintf(stderr, "%s idx=%zu ref=%08x got=%08x ref_f=%a got_f=%a\n", label, i,
                std::bit_cast<uint32_t>(a[i]), std::bit_cast<uint32_t>(b[i]), a[i], b[i]);
            break;
        }
        throw std::runtime_error("0-ULP memcmp failed");
    }
}

void invalid_inputs(DeviceContext& dev, Bank gate, Bank up, Bank down, const float* x, float* act,
                    float* out) {
    auto hits = make_hits(1, 91);
    auto throws = [&](auto&& fn, const char* label) {
        bool caught = false;
        try { fn(); } catch (const std::invalid_argument&) { caught = true; }
        require(caught, label);
    };
    auto gate_call = [&](const Hit* h, int n, int m) {
        return fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, GGML_IQ1_S,
            gate.p, gate.stride, up.p, up.stride, x, act, h, n, m, EXPERTS, FF, K, 30.0f);
    };
    throws([&] { (void)gate_call(hits.data(), 0, M); }, "zero hits accepted");
    throws([&] { (void)gate_call(hits.data(), fast::kMaxPrefillHits + 1, M); }, "oversize hits accepted");
    throws([&] { (void)gate_call(hits.data(), 1, 0); }, "zero M accepted");
    throws([&] { (void)gate_call(nullptr, 1, M); }, "null hits accepted");
    auto bad = hits;
    bad[0].token_idx = M;
    throws([&] { (void)gate_call(bad.data(), 1, M); }, "bad token accepted");
    bad = hits;
    bad[0].local_expert = -1;
    throws([&] { (void)gate_call(bad.data(), 1, M); }, "bad expert accepted");
    bad = hits;
    bad[0].weight = std::numeric_limits<float>::quiet_NaN();
    throws([&] { (void)gate_call(bad.data(), 1, M); }, "NaN weight accepted");
    throws([&] {
        (void)fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, GGML_IQ1_S,
            gate.p, gate.stride, up.p, up.stride, x, act, hits.data(), 1, M, EXPERTS, FF, K, 0.0f);
    }, "zero clamp accepted");
    require(!fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, GGML_Q2_K,
        gate.p, gate.stride, up.p, up.stride, x, act, hits.data(), 1, M, EXPERTS, FF, K, 30.0f),
        "unsupported type accepted");
    require(!fast::try_launch_dsv41_routed_hits_prefill_down_scale(dev.q, GGML_IQ1_S,
        down.p, down.stride, act, out, hits.data(), 1, EXPERTS, E, FF - 256), "bad down shape accepted");
    sycl::queue unordered(dev.ctx, dev.dev);
    require(!fast::try_launch_dsv41_routed_hits_prefill_down_scale(unordered, GGML_IQ1_S,
        down.p, down.stride, act, out, hits.data(), 1, EXPERTS, E, FF), "out-of-order queue accepted");
    std::puts("INVALID_INPUTS rejected=8 declined=3 failures=0");
}

struct FlushKernel {
    uint64_t* p;
    size_t words;
    void operator()(sycl::nd_item<1> it) const {
        const size_t stride = it.get_global_range(0);
        for (size_t i = it.get_global_linear_id(); i < words; i += stride) p[i] += 0x9e3779b97f4a7c15ULL;
    }
};

void cold_flush(DeviceContext& dev, uint64_t* flush) {
    constexpr size_t bytes = size_t(256) << 20;
    constexpr size_t global = size_t(2) << 20;
    dev.q.parallel_for(sycl::nd_range<1>(global, 128), FlushKernel{flush, bytes / sizeof(uint64_t)});
}

template<class Launch>
double timed_cold(DeviceContext& dev, uint64_t* flush, Launch&& launch) {
    dev.q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    cold_flush(dev, flush);
    launch();
    dev.q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void abba(DeviceContext& dev, uint64_t* flush, fast::Pass pass, uint32_t type,
          Bank gate, Bank up, Bank down, const float* x, float* ref_act, float* got_act,
          float* ref_out, float* got_out, const std::vector<Hit>& hits, Config cfg) {
    auto baseline = [&] {
        if (pass == fast::Pass::gate_up) baseline_gate(dev, type, gate, up, x, ref_act, hits);
        else baseline_down(dev, type, down, ref_act, ref_out, hits);
    };
    auto candidate = [&] {
        if (pass == fast::Pass::gate_up) new_gate(dev, type, gate, up, x, got_act, hits, cfg);
        else new_down(dev, type, down, got_act, got_out, hits, cfg);
    };
    auto segment = [&](bool use_fast) {
        double sum = 0;
        for (int i = 0; i < 2; ++i) {
            if (use_fast) sum += timed_cold(dev, flush, candidate);
            else sum += timed_cold(dev, flush, baseline);
        }
        return sum / 2;
    };
    const double a1 = segment(false), b1 = segment(true), b2 = segment(true), a2 = segment(false);
    const double base = (a1 + a2) / 2, fast_us = (b1 + b2) / 2;
    std::printf("ABBA type=%s pass=%s max_cnt=%d r=%d A1_us=%.3f B1_us=%.3f B2_us=%.3f A2_us=%.3f "
                "base_us=%.3f fast_us=%.3f speedup=%.4fx cold_flush_MiB=256\n", ggml_type_name(type),
        pass == fast::Pass::gate_up ? "gate_up" : "down", cfg.max_cnt, cfg.r,
        a1, b1, b2, a2, base, fast_us, base / fast_us);
}

void gpu_tests() {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
        device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
        device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (6ull << 30), "low free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0 WAVE_21Y=1");
    DeviceContext dev(device, 5);
    auto* x = dev.alloc_dev<float>(M * K);
    auto* ref_act = dev.alloc_dev<float>(fast::kMaxPrefillHits * FF);
    auto* got_act = dev.alloc_dev<float>(fast::kMaxPrefillHits * FF);
    auto* ref_out = dev.alloc_dev<float>(fast::kMaxPrefillHits * E);
    auto* got_out = dev.alloc_dev<float>(fast::kMaxPrefillHits * E);
    auto* flush = dev.alloc_dev<uint64_t>((size_t(256) << 20) / sizeof(uint64_t));
    dev.q.memset(flush, 0, size_t(256) << 20);
    Floats hx(size_t(M) * K);
    std::mt19937 input_rng(0x21f00);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : hx) v = dist(input_rng);
    dev.q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    int parity = 0;
    Bytes host;
    for (int ti = 0; ti < int(types.size()); ++ti) {
        const uint32_t type = types[size_t(ti)];
        Bank gate = make_bank(dev, type, FF, K, 0x7100 + ti, host);
        Bank up = make_bank(dev, type, FF, K, 0x7200 + ti, host);
        Bank down = make_bank(dev, type, E, FF, 0x7300 + ti, host);
        if (ti == 0) invalid_inputs(dev, gate, up, down, x, got_act, got_out);
        for (auto pass : {fast::Pass::gate_up, fast::Pass::down}) for (const auto cfg : configs) {
            if (!enabled(pass, cfg))
                std::printf("SKIPPED_PARITY type=%s pass=%s max_cnt=%d r=%d reason=private_spill\n",
                    ggml_type_name(type), pass == fast::Pass::gate_up ? "gate_up" : "down", cfg.max_cnt, cfg.r);
        }
        for (int n : {37, 256, 512, 1024, 4096}) {
            const auto hits = make_hits(n, 0x2100 + ti * 1009 + n);
            reference_gate(dev, type, gate, up, x, ref_act, hits);
            reference_down(dev, type, down, ref_act, ref_out, hits);
            for (const auto cfg : configs) {
                if (enabled(fast::Pass::gate_up, cfg)) {
                    new_gate(dev, type, gate, up, x, got_act, hits, cfg);
                    exact(dev, "prefill gate_up", ref_act, got_act, size_t(n) * FF);
                    ++parity;
                }
                if (enabled(fast::Pass::down, cfg)) {
                    new_down(dev, type, down, ref_act, got_out, hits, cfg);
                    exact(dev, "prefill down", ref_out, got_out, size_t(n) * E);
                    ++parity;
                }
            }
            std::printf("PARITY type=%s hits=%d M=%d gate_variants=2 down_variants=3 duplicates=1 memcmp=0\n",
                        ggml_type_name(type), n, M);
        }
        const auto hits = make_hits(512, 0x5100 + ti);
        for (auto pass : {fast::Pass::gate_up, fast::Pass::down}) {
            // Compare the public entry point against the selected current baseline before timing it.
            if (pass == fast::Pass::gate_up) {
                baseline_gate(dev, type, gate, up, x, ref_act, hits);
                new_gate(dev, type, gate, up, x, got_act, hits, {0, 0});
                exact(dev, "public ABBA gate", ref_act, got_act, size_t(512) * FF);
            } else {
                dev.q.memcpy(got_act, ref_act, size_t(512) * FF * sizeof(float)).wait_and_throw();
                baseline_down(dev, type, down, ref_act, ref_out, hits);
                new_down(dev, type, down, got_act, got_out, hits, {0, 0});
                exact(dev, "public ABBA down", ref_out, got_out, size_t(512) * E);
            }
            for (const auto cfg : configs) {
                if (!enabled(pass, cfg)) {
                    std::printf("SKIPPED_ABBA type=%s pass=%s max_cnt=%d r=%d reason=private_spill\n",
                        ggml_type_name(type), pass == fast::Pass::gate_up ? "gate_up" : "down", cfg.max_cnt, cfg.r);
                    continue;
                }
                abba(dev, flush, pass, type, gate, up, down, x, ref_act, got_act, ref_out, got_out, hits, cfg);
            }
            abba(dev, flush, pass, type, gate, up, down, x, ref_act, got_act, ref_out, got_out, hits, {0, 0});
            const double ratio = fast::prefill_speedup(type, pass);
            std::printf("POLICY type=%s pass=%s recorded_speedup=%.4fx eligible=%d threshold=1.05\n",
                ggml_type_name(type), pass == fast::Pass::gate_up ? "gate_up" : "down", ratio,
                int(fast::prefill_eligible(type, pass)));
        }
    }
    std::printf("GPU 0-ULP memcmp==0: %d/%d failures=0\n", parity, parity);
    require(parity == 150, "GPU coverage count");
    std::puts("WAVE_21Y_MEASURED");
}
#endif // !B70_XE_LPG
#endif // !B70_SHARED_HOST_ONLY
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    require(argc == 1, "host-only syntax executable takes no arguments");
    host_only_test();
#elif defined(B70_XE_LPG)
    (void)argv;
    require(argc == 1, "XE_LPG syntax executable takes no arguments");
    std::puts("XE_LPG_SYNTAX_OK");
#else
    require(argc == 2 && std::strcmp(argv[1], "--gpu") == 0, "device execution requires --gpu");
    gpu_tests();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
