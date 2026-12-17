// Wave-22P / Issue #214: LFM3 exact RoPE angle reuse, host 0-ULP screen and Card-5 three-arm gate.
#include "lfm3_rope_reuse.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

constexpr int kHeads = 16;
[[maybe_unused]] constexpr int kKvHeads = 4;
constexpr int kHd = 128;
constexpr int kHalf = kHd / 2;
constexpr std::array<int, 5> kMs{1, 7, 32, 255, 256};
[[maybe_unused]] constexpr std::array<int, 9> kPos{0, 1, 255, 256, 4095, 32767, 65536, 261888, 262144};
constexpr float kThetaGlobal = 1000000.0f;
constexpr float kThetaSwa = 10000.0f;
// LFM3-1.7B attention order: 11 attention layers, 5 SWA and 6 global.
constexpr std::array<bool, 11> kLayerSwa{true, false, true, false, true, false, true, false, true, false, false};

uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

// Inputs include -0.0, NaN payloads, infinities and subnormals so inactive lanes prove untouched bits.
float input_bits(uint32_t seed, size_t idx) {
    const uint32_t r = mix(seed * 0x9e3779b9u + uint32_t(idx) * 0x85ebca6bu + 1u);
    switch (r & 15u) {
    case 0: return std::bit_cast<float>(0x80000000u);
    case 1: return std::bit_cast<float>(0x7fc00000u | (r >> 12));
    case 2: return std::bit_cast<float>(0x00000001u + (r >> 10));
    case 3: return std::bit_cast<float>(0x80000000u | (0x00000001u + (r >> 10)));
    default: return float(int((r >> 8) & 4095u) - 2048) * 0.0009765625f;
    }
}

std::vector<float> global_freqs(int variant) {
    std::vector<float> f(kHalf);
    for (int i = 0; i < kHalf; ++i) {
        if (i >= kHalf / 2) f[size_t(i)] = b70::kLfm3RopeInactive;
        else f[size_t(i)] = 1.0f + float(i) * (variant ? 0.0625f : 0.03125f);
    }
    return f;
}

// Host 0-ULP screen: the three expression orders are bitwise identical on the CPU too.
void host_rotate(float* buf, int M, int heads, int pos0, float theta, const float* rf, int mode,
                 const std::vector<float>* table) {
    for (int m = 0; m < M; ++m) for (int i = 0; i < kHalf; ++i) {
        if (rf && rf[i] == b70::kLfm3RopeInactive) continue;
        float c = 0.0f, s = 0.0f;
        auto trig = [&] {
            float freq = std::pow(theta, -2.0f * float(i) / float(kHd));
            if (rf) freq /= rf[i];
            const float angle = float(pos0 + m) * freq;
            c = std::cos(angle);
            s = std::sin(angle);
        };
        if (mode == 2) { c = (*table)[size_t(m * kHalf + i) * 2]; s = (*table)[size_t(m * kHalf + i) * 2 + 1]; }
        else trig();
        for (int h = 0; h < heads; ++h) {
            if (mode == 0) trig();
            float* p = buf + (size_t(m) * heads + h) * kHd;
            const float x0 = p[i], x1 = p[i + kHalf];
            p[i] = x0 * c - x1 * s;
            p[i + kHalf] = x0 * s + x1 * c;
        }
    }
}

void host_checks() {
    using namespace b70;
    const char* key = "B70_LFM3_ROPE_REUSE";
    struct EnvCase { const char* value; bool enabled; };
    for (const auto& c : {EnvCase{nullptr, kLfm3RopeReuseDefault}, EnvCase{"", kLfm3RopeReuseDefault},
                          EnvCase{"1", true}, EnvCase{"0", false}, EnvCase{"off", false},
                          EnvCase{"OFF", false}, EnvCase{"false", false}, EnvCase{"yes", true}}) {
        if (c.value) ::setenv(key, c.value, 1); else ::unsetenv(key);
        require(lfm3_rope_reuse_env_enabled() == c.enabled, "env toggle");
    }
    ::unsetenv(key);

    // Grouping: LFM3 geometry gives two groups (SWA no-freqs, global shared freqs).
    std::vector<Lfm3RopeLayerKey> keys;
    for (bool swa : kLayerSwa)
        keys.push_back(swa ? Lfm3RopeLayerKey{kHd, kThetaSwa, false, {}}
                           : Lfm3RopeLayerKey{kHd, kThetaGlobal, true, global_freqs(0)});
    std::vector<int> leaders;
    auto groups = lfm3_rope_table_groups(keys, &leaders);
    require(leaders.size() == 2 && leaders[0] == 0 && leaders[1] == 1, "LFM3 two groups");
    for (size_t l = 0; l < keys.size(); ++l) require(groups[l] == (kLayerSwa[l] ? 0 : 1), "LFM3 group ids");
    require(lfm3_rope_table_bytes(256, kHd, 2) == 262144u, "table scratch <= 256 KiB");
    // Synthetic per-layer override: distinct bytes never share.
    auto k2 = keys;
    k2[3].freqs = global_freqs(1);
    groups = lfm3_rope_table_groups(k2, &leaders);
    require(leaders.size() == 3 && groups[3] == 2 && groups[1] == 1 && groups[5] == 1, "override splits group");
    k2[5].freqs[7] = std::nextafter(k2[5].freqs[7], 2.0f);
    groups = lfm3_rope_table_groups(k2, &leaders);
    require(leaders.size() == 4 && groups[5] == 3 && groups[3] == 2, "1-ULP freqs splits group");
    auto k3 = keys;
    k3[2].theta = std::nextafter(kThetaSwa, 0.0f);
    groups = lfm3_rope_table_groups(k3, &leaders);
    require(leaders.size() == 3 && groups[2] == 2 && groups[0] == 0, "theta ULP splits group");
    auto k4 = keys;
    k4[0].theta = kThetaGlobal;  // same theta as global, but no freqs: must not share
    groups = lfm3_rope_table_groups(k4, &leaders);
    require(groups[0] != groups[1], "freqs presence splits group");
    auto k5 = keys;
    k5[1].freqs[0] = -0.0f; k5[3].freqs[0] = 0.0f;  // memcmp, not ==
    groups = lfm3_rope_table_groups(k5, &leaders);
    require(groups[1] != groups[3], "signed zero splits group");
    bool threw = false;
    try { auto bad = keys; bad[1].freqs.pop_back(); (void)lfm3_rope_table_groups(bad); }
    catch (const std::invalid_argument&) { threw = true; }
    require(threw, "short freqs rejected");

    // Arithmetic screen on CPU: arm0 order == arm1 order == arm2 table, inactive lanes untouched.
    size_t cases = 0;
    const auto gf = global_freqs(0);
    for (int M : kMs) for (int pos : {0, 1, 4095, 32767, 262144}) for (int kind = 0; kind < 2; ++kind) {
        const float theta = kind ? kThetaGlobal : kThetaSwa;
        const float* rf = kind ? gf.data() : nullptr;
        const size_t n = size_t(M) * kHeads * kHd;
        std::vector<float> a(n), b(n), c(n);
        for (size_t x = 0; x < n; ++x) a[x] = input_bits(uint32_t(M * 131 + pos + kind), x);
        b = a; c = a;
        const auto orig = a;
        std::vector<float> table(size_t(M) * kHalf * 2, 0.0f);
        for (int m = 0; m < M; ++m) for (int i = 0; i < kHalf; ++i) {
            if (rf && rf[i] == kLfm3RopeInactive) continue;
            float freq = std::pow(theta, -2.0f * float(i) / float(kHd));
            if (rf) freq /= rf[i];
            const float angle = float(pos + m) * freq;
            table[size_t(m * kHalf + i) * 2] = std::cos(angle);
            table[size_t(m * kHalf + i) * 2 + 1] = std::sin(angle);
        }
        host_rotate(a.data(), M, kHeads, pos, theta, rf, 0, nullptr);
        host_rotate(b.data(), M, kHeads, pos, theta, rf, 1, nullptr);
        host_rotate(c.data(), M, kHeads, pos, theta, rf, 2, &table);
        require(std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0, "host arm0 vs arm1");
        require(std::memcmp(a.data(), c.data(), n * sizeof(float)) == 0, "host arm0 vs arm2");
        if (rf) for (size_t r = 0; r < size_t(M) * kHeads; ++r) for (int i = kHalf / 2; i < kHalf; ++i) {
            require(std::memcmp(&a[r * kHd + i], &orig[r * kHd + i], 4) == 0 &&
                    std::memcmp(&a[r * kHd + i + kHalf], &orig[r * kHd + i + kHalf], 4) == 0, "inactive untouched");
        }
        ++cases;
    }
    std::printf("CPU W22P_ROPE_REUSE checks=%zu failures=0 arithmetic_cases=%zu memcmp=0 max_ulp_diff=0 "
                "lfm3_groups=2 override_groups=3 table_bytes_m256=262144 env_default=%d\n",
                checks, cases, kLfm3RopeReuseDefault ? 1 : 0);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
// Byte-for-byte copy of lfm3_detail::RopeKernel's body (the .py checks the text against lfm3_graph.hpp).
struct W22PArm0RopeKernel {
    float* buf;
    int M, n_heads, head_dim, pos0;
    float theta;
    const float* rope_freqs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return b70::lfm3_rope_detail::kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const int half = head_dim / 2;
        const size_t count = static_cast<size_t>(M) * n_heads * half;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const int i = static_cast<int>(g % half);
        const size_t mh = g / half;
        const int m = static_cast<int>(mh / n_heads);
        float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            // The GGUF represents inactive Python RoPE angles with a 1e30 divisor.
            if (rf == 1.0e30f) return;
            freq /= rf;
        }
        const float angle = static_cast<float>(pos0 + m) * freq;
        const float c = sycl::cos(angle);
        const float s = sycl::sin(angle);
        float* p = buf + mh * head_dim;
        const float x0 = p[i];
        const float x1 = p[i + half];
        p[i] = x0 * c - x1 * s;
        p[i + half] = x0 * s + x1 * c;
    }
};

void launch_arm0(sycl::queue& q, float* buf, int M, int n_heads, int pos0, float theta, const float* rf) {
    constexpr int WG = 128;
    const size_t count = static_cast<size_t>(M) * n_heads * kHalf;
    const size_t glob = ((count + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(glob, WG), W22PArm0RopeKernel{buf, M, n_heads, kHd, pos0, theta, rf});
}

struct Layer { float theta; const float* rf; int group; };

struct Dev {
    explicit Dev(sycl::queue& q_) : q(q_) {
        const size_t qn = size_t(256) * kHeads * kHd, kn = size_t(256) * kKvHeads * kHd;
        q_in = alloc(qn); k_in = alloc(kn);
        for (int a = 0; a < 4; ++a) { qa[a] = alloc(qn); ka[a] = alloc(kn); }
        cs = alloc(size_t(4) * 256 * kHalf * 2);
        rf0 = alloc(kHalf); rf1 = alloc(kHalf);
        const auto g0 = global_freqs(0), g1 = global_freqs(1);
        std::memcpy(rf0, g0.data(), kHalf * 4); std::memcpy(rf1, g1.data(), kHalf * 4);
    }
    ~Dev() { for (float* p : owned) sycl::free(p, q); }
    float* alloc(size_t n) {
        float* p = sycl::malloc_shared<float>(n, q);
        if (!p) throw std::bad_alloc();
        owned.push_back(p);
        return p;
    }
    sycl::queue& q;
    std::vector<float*> owned;
    float *q_in, *k_in, *qa[4], *ka[4], *cs, *rf0, *rf1;
};

std::vector<Layer> lfm3_layers(const Dev& d, bool override_layer3) {
    std::vector<Layer> layers;
    std::vector<b70::Lfm3RopeLayerKey> keys;
    for (size_t l = 0; l < kLayerSwa.size(); ++l) {
        const bool alt = override_layer3 && l == 3;
        const float theta = kLayerSwa[l] ? kThetaSwa : kThetaGlobal;
        const float* rf = kLayerSwa[l] ? nullptr : (alt ? d.rf1 : d.rf0);
        layers.push_back({theta, rf, -1});
        keys.push_back(kLayerSwa[l] ? b70::Lfm3RopeLayerKey{kHd, theta, false, {}}
                                    : b70::Lfm3RopeLayerKey{kHd, theta, true, global_freqs(alt ? 1 : 0)});
    }
    const auto groups = b70::lfm3_rope_table_groups(keys);
    for (size_t l = 0; l < layers.size(); ++l) layers[l].group = groups[l];
    return layers;
}

// One decode/prefill step's RoPE work over all attention layers, per arm.
void step(Dev& d, int arm, const std::vector<Layer>& layers, int M, int pos, float* Qb, float* Kb) {
    if (arm == 0) {
        for (const auto& L : layers) {
            launch_arm0(d.q, Qb, M, kHeads, pos, L.theta, L.rf);
            launch_arm0(d.q, Kb, M, kKvHeads, pos, L.theta, L.rf);
        }
    } else if (arm == 1 || arm == 3) {
        for (const auto& L : layers)
            b70::launch_lfm3_rope_qk(d.q, Qb, Kb, M, kHeads, kKvHeads, kHd, pos, L.theta, L.rf, arm == 3 ? 1 : 0);
    } else {
        int built = 0;
        for (const auto& L : layers) {
            if (L.group >= built) {
                b70::launch_lfm3_rope_table(d.q, d.cs + size_t(L.group) * 256 * kHalf * 2, M, kHd, pos,
                                            L.theta, L.rf);
                built = L.group + 1;
            }
            b70::launch_lfm3_rope_table_apply(d.q, Qb, Kb, d.cs + size_t(L.group) * 256 * kHalf * 2,
                                              M, kHeads, kKvHeads, kHd, L.rf);
        }
    }
}

void gpu_parity(sycl::queue& q) {
    Dev d(q);
    size_t cases = 0, bytes = 0;
    for (int ov = 0; ov < 2; ++ov) {
        const auto layers = lfm3_layers(d, ov == 1);
        for (int M : kMs) for (int pos : kPos) for (size_t l = 0; l <= layers.size(); ++l) {
            // l < layers.size(): one layer in isolation; l == size: the full 11-layer chain.
            const size_t qn = size_t(M) * kHeads * kHd, kn = size_t(M) * kKvHeads * kHd;
            for (size_t x = 0; x < qn; ++x) d.q_in[x] = input_bits(uint32_t(M * 977 + pos + int(l) * 31 + ov), x);
            for (size_t x = 0; x < kn; ++x) d.k_in[x] = input_bits(uint32_t(M * 977 + pos + int(l) * 31 + ov + 7), x);
            std::vector<Layer> sel = l < layers.size() ? std::vector<Layer>{layers[l]} : layers;
            if (l < layers.size()) sel[0].group = 0;
            for (int a = 0; a < 4; ++a) {
                std::memcpy(d.qa[a], d.q_in, qn * 4);
                std::memcpy(d.ka[a], d.k_in, kn * 4);
                step(d, a, sel, M, pos, d.qa[a], d.ka[a]);
            }
            q.wait_and_throw();
            for (int a = 1; a < 4; ++a) {
                require(std::memcmp(d.qa[0], d.qa[a], qn * 4) == 0, "GPU Q memcmp vs arm0");
                require(std::memcmp(d.ka[0], d.ka[a], kn * 4) == 0, "GPU K memcmp vs arm0");
            }
            for (const auto& L : sel) if (L.rf && sel.size() == 1) {
                for (size_t r = 0; r < size_t(M) * kHeads; ++r) for (int i = kHalf / 2; i < kHalf; ++i)
                    require(std::memcmp(&d.qa[1][r * kHd + i], &d.q_in[r * kHd + i], 4) == 0 &&
                            std::memcmp(&d.qa[1][r * kHd + i + kHalf], &d.q_in[r * kHd + i + kHalf], 4) == 0,
                            "GPU inactive Q untouched");
                for (size_t r = 0; r < size_t(M) * kKvHeads; ++r) for (int i = kHalf / 2; i < kHalf; ++i)
                    require(std::memcmp(&d.ka[1][r * kHd + i], &d.k_in[r * kHd + i], 4) == 0 &&
                            std::memcmp(&d.ka[1][r * kHd + i + kHalf], &d.k_in[r * kHd + i + kHalf], 4) == 0,
                            "GPU inactive K untouched");
            }
            // Active lanes must really rotate for pos > 0 (guards against a no-op arm).
            if (pos > 0 && l == 0) require(std::memcmp(d.qa[1], d.q_in, qn * 4) != 0, "rotation happened");
            bytes += 2 * (qn + kn) * 4;
            ++cases;
        }
        int groups = 0;
        for (const auto& L : layers) groups = std::max(groups, L.group + 1);
        require(groups == (ov ? 3 : 2), "device-side group count");
        std::printf("PARITY override=%d groups=%d cases_so_far=%zu memcmp=0\n", ov, groups, cases);
    }
    std::printf("W22P_ROPE_REUSE_PARITY cases=%zu compared_bytes=%zu memcmp=0 max_ulp_diff=0\n", cases, bytes);
}

void gpu_bench(sycl::queue& q, int arm) {
    Dev d(q);
    const auto layers = lfm3_layers(d, false);
    for (size_t x = 0; x < size_t(256) * kHeads * kHd; ++x) d.q_in[x] = 0.25f;
    for (size_t x = 0; x < size_t(256) * kKvHeads * kHd; ++x) d.k_in[x] = 0.125f;
    for (int M : kMs) {
        float* Qb = d.qa[arm];
        float* Kb = d.ka[arm];
        std::memcpy(Qb, d.q_in, size_t(M) * kHeads * kHd * 4);
        std::memcpy(Kb, d.k_in, size_t(M) * kKvHeads * kHd * 4);
        // Prefault/migrate shared pages before timing.
        q.prefetch(Qb, size_t(M) * kHeads * kHd * 4); q.prefetch(Kb, size_t(M) * kKvHeads * kHd * 4);
        q.wait_and_throw();
        auto t0 = std::chrono::steady_clock::now();
        step(d, arm, layers, M, 4096, Qb, Kb);
        q.wait_and_throw();
        const double cold = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        constexpr int warm_rounds = 400;
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < warm_rounds; ++r) step(d, arm, layers, M, 4096 + (r & 1), Qb, Kb);
            q.wait_and_throw();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()
                              / warm_rounds;
            best = std::min(best, us);
        }
        std::printf("BENCH arm=%d M=%d cold_us=%.3f warm_us=%.4f launches=%d\n", arm, M, cold, best,
                    arm == 0 ? 22 : arm == 2 ? 13 : 11);
    }
}

sycl::queue card5_queue() {
    const char* affinity = std::getenv("ZE_AFFINITY_MASK");
    require(affinity && std::strcmp(affinity, "5") == 0, "ZE_AFFINITY_MASK=5 required");
    const sycl::device dev{sycl::gpu_selector_v};
    const auto name = dev.get_info<sycl::info::device::name>();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:e3:00.0" &&
            name.find("B70") != std::string::npos, "Card 5 B70 required");
    std::printf("DEVICE name=%s pci=%s affinity=%s\n", name.c_str(), pci.c_str(), affinity);
    return sycl::queue(dev, sycl::property::queue::in_order{});
}
#endif
} // namespace

int main(int argc, char** argv) try {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)argc; (void)argv;
    host_checks();
    return 0;
#else
    if (argc == 1) { host_checks(); return 0; }
    const std::string mode = argv[1];
    sycl::queue q = card5_queue();
    if (mode == "--gpu-parity" && argc == 2) gpu_parity(q);
    else if (mode == "--gpu-bench" && argc == 3 && std::stoi(argv[2]) >= 0 && std::stoi(argv[2]) <= 3)
        gpu_bench(q, std::stoi(argv[2]));
    else throw std::invalid_argument("use --gpu-parity or --gpu-bench ARM");
    q.wait_and_throw();
    return 0;
#endif
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
