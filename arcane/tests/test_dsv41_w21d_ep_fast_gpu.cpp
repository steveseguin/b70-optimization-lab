// Wave-21D Track C. Host-only routing and dispatch tests, plus a single-card
// pointer-combine parity and ABBA gate using six logical rank buffers.
#include "runtime/dsv41_ep.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
namespace ep = b70::dsv41_ep;
constexpr int R = ep::kEpRanks, K = ep::kTopK, D = ep::kEmbd;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

#ifdef B70_SHARED_HOST_ONLY
template <class F>
void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

void check_routes(int M, int pattern, const ep::Ep6BlockPlacement* place) {
    const int n = M * K;
    std::vector<int32_t> ids(n);
    std::vector<float> weights(n);
    for (int s = 0; s < n; ++s) {
        const int spread = (s * 71 + 13) % ep::kTotalExperts;
        switch (pattern) {
            case 0: ids[s] = spread; break;
            case 1: ids[s] = s % 19 ? 383 : spread; break;
            case 2: ids[s] = 383; break;
            case 3: ids[s] = s % 2 ? 0 : 191; break;
            default: ids[s] = s < 16 * K ? 0 : 383; break;
        }
        weights[s] = s % 11 ? float(s - 310) / 19.f : -0.f;
    }
    const auto plan = ep::build_ep6_route_plan(ids.data(), weights.data(), M, place);
    CHECK(plan.M == M && plan.total_hits() == size_t(n));
    std::vector<uint16_t> packed(n + 1, UINT16_MAX);
    ep::pack_ep6_direct_slots<K>(plan, [&](int s, uint16_t e) {
        CHECK(s >= 0 && s < n && packed[s] == UINT16_MAX);
        packed[s] = e;
    });
    CHECK(packed.back() == UINT16_MAX);
    const auto diag = ep::detail::ep6_gather_plan_from_slots(packed.data(), M, K);
    std::array<int, R> next{};
    for (int s = 0; s < n; ++s) {
        // The test permutation reverses all 384 physical positions.
        const int physical = place ? ep::kTotalExperts - 1 - ids[s] : ids[s];
        const int rank = physical / ep::kExpertsPerRank, j = next[rank]++;
        const auto& hit = plan.rank_hits[rank].at(j);
        CHECK(hit.token_idx == s / K && hit.slot_idx == s % K);
        CHECK(hit.local_expert == physical % ep::kExpertsPerRank);
        CHECK(std::memcmp(&hit.weight, &weights[s], sizeof(float)) == 0);
        CHECK(packed[s] == (rank | (j << 3)));
        const auto& g = diag.rank_hits[rank].at(j);
        CHECK(g.token_idx == hit.token_idx && g.slot_idx == hit.slot_idx);
    }
    for (int r = 0; r < R; ++r) CHECK(plan.rank_hits[r].size() == size_t(next[r]));
    ids.back() = ep::kTotalExperts;
    rejects([&] { ep::build_ep6_route_plan(ids.data(), weights.data(), M, place); });
    ids.front() = -1;
    rejects([&] { ep::build_ep6_route_plan(ids.data(), weights.data(), M, place); });
}

void check_dspark_gather() {
    constexpr int m = 256, k = ep::kDsparkTopK;
    std::vector<int32_t> ids(m * k);
    std::vector<float> weights(m * k, 1.f);
    std::vector<uint16_t> map(m * k);
    for (int s = 0; s < m * k; ++s) ids[s] = (s * 53) % ep::kDsparkTotalExperts;
    const auto plan = ep::build_dspark_ep6_route_plan(ids.data(), weights.data(), m);
    ep::pack_ep6_direct_slots<k>(plan, [&](int s, uint16_t entry) { map[s] = entry; });
    const auto diag = ep::detail::ep6_gather_plan_from_slots(map.data(), m, k);
    for (int r = 0; r < R; ++r) {
        CHECK(plan.rank_hits[r].size() == diag.rank_hits[r].size());
        for (size_t j = 0; j < plan.rank_hits[r].size(); ++j) {
            const auto& hit = plan.rank_hits[r][j];
            const auto& g = diag.rank_hits[r][j];
            CHECK(g.token_idx == hit.token_idx && g.slot_idx == hit.slot_idx);
        }
    }
}

void check_dispatch() {
    const char* all = "B70_DSV41_EP_PEER_FIRST";
    const char* prefill = "B70_DSV41_EP_PREFILL_PEER_FIRST";
    const char* vec = "B70_DSV41_EP_VEC4_COMBINE";
    CHECK(unsetenv(all) == 0 && unsetenv(prefill) == 0 && unsetenv(vec) == 0);
    CHECK(!b70::env_flag(all) && ep::env_flag_on_default_true(prefill) && ep::env_flag_on_default_true(vec));
    for (bool force : {false, true}) {
        CHECK(setenv(all, force ? "1" : "0", 1) == 0);
        for (bool enable : {false, true}) {
            CHECK(setenv(prefill, enable ? "1" : "0", 1) == 0);
            CHECK(setenv(vec, enable ? "1" : "0", 1) == 0);
            CHECK(ep::env_flag_on_default_true(vec) == enable);
            for (bool prepared : {false, true}) {
                for (int m : {1, 6, 64, 127, 128, 256, 512}) {
                    const bool first = ep::detail::ep6_peers_first(
                        prepared, m, b70::env_flag(all), ep::env_flag_on_default_true(prefill));
                    CHECK(first == (prepared && (force || (enable && m >= 128))));
                }
            }
        }
    }

    struct Queue {
        int copies = 0, waits = 0;
        bool pending = false, fail = false;
        void memcpy(void*, const float*, size_t) { ++copies; pending = true; }
        void wait_and_throw() {
            ++waits;
            if (fail) throw std::runtime_error("pack failed");
            pending = false;
        }
    };
    for (bool half : {false, true}) {
        for (bool pre : {false, true}) {
            Queue q;
            q.pending = half && !pre;  // enqueue_pack_x_half was just submitted
            bool ready = pre;
            for (int r = 1; r < R; ++r) {
                ep::detail::ensure_ep6_export(q, ready, half, nullptr, nullptr, D * sizeof(float));
                CHECK(ready && !q.pending);  // a direct read can now start
            }
            CHECK(q.waits == !pre && q.copies == (!half && !pre));
        }
    }
    Queue q;
    q.pending = q.fail = true;
    bool ready = false;
    try { ep::detail::ensure_ep6_export(q, ready, true, nullptr, nullptr, 0); }
    catch (const std::runtime_error&) { CHECK(!ready && q.pending); return; }
    throw std::runtime_error("failed pack was published");
}

template <class Wire>
void check_inputs() {
    alignas(16) Wire hits[64]{};
    alignas(16) float shared[16]{}, out[16]{};
    uint16_t map[K] = {5, 13, 21, 29, 37, 45}, device[K]{};
    const Wire* ptrs[R] = {nullptr, nullptr, nullptr, nullptr, nullptr, hits};
    auto can_vectorize = [&](bool allow, int d, float* sh, float* dst) {
        return ep::detail::check_ep6_ptr_inputs(ptrs, map, K, device, sh, dst, d, d * sizeof(float), allow);
    };
    CHECK(can_vectorize(true, 8, shared, out));
    CHECK(can_vectorize(true, 8, nullptr, out));
    CHECK(!can_vectorize(false, 8, shared, out));
    CHECK(!can_vectorize(true, 7, shared, out));
    CHECK(!can_vectorize(true, 8, shared + 1, out));
    CHECK(!can_vectorize(true, 8, shared, out + 1));
    ptrs[5] = hits + 1;
    CHECK(!can_vectorize(true, 8, shared, out));
    ptrs[5] = nullptr;
    rejects([&] { can_vectorize(false, 8, shared, out); });
    ptrs[5] = hits;
    rejects([&] { can_vectorize(true, 8, shared, reinterpret_cast<float*>(hits + 40)); });
    for (uint16_t bad : {6, 53}) {
        map[K - 1] = bad;
        rejects([&] { can_vectorize(true, 8, shared, out); });
    }
}

void cpu_tests() {
    auto table = ep::make_identity_placement().global_of;
    for (int r = 0; r < R; ++r)
        for (auto& e : table[r]) e = ep::kTotalExperts - 1 - e;
    ep::Ep6BlockPlacement reverse;
    CHECK(ep::validate_block_placement(table, reverse));
    int routes = 0;
    for (int m : {1, 6, 127, 128, 256, 512}) {
        for (int p = 0; p < 5; ++p) {
            check_routes(m, p, nullptr);
            check_routes(m, p, &reverse);
            routes += 2;
        }
    }
    check_dspark_gather();
    check_dispatch();
    check_inputs<float>();
    check_inputs<uint16_t>();
    std::printf("CPU routes=%d dispatch=PASS export_fence=PASS pointer_checks=PASS failures=0\n", routes);
}
#else
#ifdef W21D_CHECK_EXCHANGE
// Instantiate the full prepared path during syntax checks without connecting devices.
[[maybe_unused]] void check_exchange_syntax(ep::Dsv41Ep6Comm& comm, const int32_t* ids, const float* w,
                                            const float* x, const float* sh, float* out) {
    comm.exchange_moe_ep6_prepared(0, 512, x, ids, w,
        [](int, const ep::EpRankHit*, int, const float*, float*, const sycl::half*, sycl::half*) {},
        sh, out, [] {}, [](int, const ep::EpRankHit*, int) {}, nullptr, true, true);
}
#endif

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    Buffer(sycl::queue& queue, size_t n) : q(queue), p(sycl::malloc_device<T>(n, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { sycl::free(p, q); }
};

template <bool Half>
void gpu_cases(sycl::queue& q, int M, bool timing) {
    using Wire = ep::detail::EpWire<Half>;
    const size_t n = size_t(M) * D, bytes = n * sizeof(float);
    Buffer<Wire> src(q, K * n + 1);
    Buffer<float> sh(q, n), dst(q, n);
    Buffer<uint16_t> dm(q, M * K);
    std::vector<Wire> hits(K * n + 1);
    std::vector<float> shared(n), baseline(n), candidate(n);
    std::vector<uint16_t> map(M * K);
    // Mixed magnitudes expose reassociation even for half inputs converted to FP32.
    constexpr float scales[K] = {32768.f, 0x1p-10f, -32768.f, 1.f, -0.125f, 0.0003f};
    for (size_t i = 0; i < hits.size(); ++i) {
        const float value = scales[(i / D) % K] * (1.f + float((i * 73) % 97) / 128.f);
        hits[i] = Wire(value);
    }
    for (size_t i = 0; i < n; ++i) shared[i] = float(int(i % 47) - 23) / 71.f;
    q.memcpy(src.p, hits.data(), hits.size() * sizeof(Wire)).wait_and_throw();
    q.memcpy(sh.p, shared.data(), bytes).wait_and_throw();
    const auto enable = [](bool vec) {
        CHECK(setenv("B70_DSV41_EP_VEC4_COMBINE", vec ? "1" : "0", 1) == 0);
    };
    for (bool skew : {false, true}) {
        if (timing && skew) continue;
        for (int s = 0; s < M * K; ++s) {
            const int m = s / K;
            map[s] = uint16_t(skew ? ((s << 3) | 5) : ((m << 3) | ((s + m) % R)));
        }
        q.memcpy(dm.p, map.data(), map.size() * sizeof(uint16_t)).wait_and_throw();
        for (int offset : {0, 1}) {
            const Wire* p[R]{};
            if (skew) p[5] = src.p + offset;
            else for (int r = 0; r < R; ++r) p[r] = src.p + n * r + offset;
            for (bool has_sh : {false, true}) {
                if (timing && (offset || !has_sh)) continue;
                const float* shexp = has_sh ? sh.p : nullptr;
                CHECK(ep::detail::check_ep6_ptr_inputs(p, map.data(), map.size(), dm.p, shexp,
                                                       dst.p, D, bytes, true) == (offset == 0));
                auto launch = [&] {
                    ep::launch_direct_combine_ptr<K, Half>(q, p[0], p[1], p[2], p[3], p[4], p[5],
                                                           shexp, dst.p, dm.p, map.data(), M, D, 512);
                };
                if (timing) {
                    constexpr int reps = 10, rounds = 5;
                    std::array<double, 2 * rounds> times[2]{};
                    for (int i = 0; i < rounds; ++i) {
                        int count[2]{};
                        for (bool vec : {false, true, true, false}) {
                            enable(vec);
                            launch();
                            q.wait_and_throw();
                            const auto start = std::chrono::steady_clock::now();
                            for (int j = 0; j < reps; ++j) launch();
                            q.wait_and_throw();
                            const auto elapsed = std::chrono::steady_clock::now() - start;
                            times[vec][2 * i + count[vec]++] = std::chrono::duration<double, std::micro>(elapsed).count() / reps;
                        }
                    }
                    for (auto& samples : times) std::sort(samples.begin(), samples.end());
                    const double a = (times[0][rounds - 1] + times[0][rounds]) / 2;
                    const double b = (times[1][rounds - 1] + times[1][rounds]) / 2;
                    std::printf("ABBA M=%d half=%d scalar_us=%.3f vec4_us=%.3f speedup=%.4fx\n", M, Half, a, b, a / b);
                    continue;
                }
                for (bool vec : {false, true}) {
                    enable(vec);
                    q.memset(dst.p, vec ? 0xff : 0, bytes);
                    launch();
                    q.wait_and_throw();
                    q.memcpy(vec ? candidate.data() : baseline.data(), dst.p, bytes).wait_and_throw();
                }
                CHECK(std::memcmp(baseline.data(), candidate.data(), bytes) == 0);
                // Independently verify slot and shared-add order across every row.
                for (int m = 0; m < M; ++m) {
                    for (int d : {0, 1, 2, 3, 511, D - 1}) {
                        auto read = [&](int k) {
                            const uint16_t e = map[m * K + k];
                            const size_t base = skew ? 0 : (e & 7u) * n;
                            return float(hits[base + (e >> 3) * D + d + offset]);
                        };
                        float sum = read(0);
                        for (int k = 1; k < K; ++k) sum += read(k);
                        const size_t i = size_t(m) * D + d;
                        sum += has_sh ? shared[i] : 0.f;
                        CHECK(std::memcmp(&sum, &candidate[i], sizeof(sum)) == 0);
                    }
                }
                std::printf("PARITY M=%d half=%d skew=%d offset=%d shexp=%d memcmp=0\n",
                            M, Half, skew, offset, has_sh);
            }
        }
    }
}
#endif
}  // namespace

int main() try {
#ifdef B70_SHARED_HOST_ONLY
    cpu_tests();
#else
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    for (int M : {1, 6, 64, 128, 256, 257, 512}) {
        gpu_cases<false>(q, M, false);
        gpu_cases<true>(q, M, false);
    }
    for (int M : {256, 512}) {
        gpu_cases<false>(q, M, true);
        gpu_cases<true>(q, M, true);
    }
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
