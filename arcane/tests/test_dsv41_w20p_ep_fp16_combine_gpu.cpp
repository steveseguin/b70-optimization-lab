// Wave-20P. The shared-context fixture exercises six in-order queues on Card 5 only.
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"

#include <chrono>
#include <cstdio>
#include <random>

namespace {
using namespace b70;
namespace dp = b70::dsv41_moe_dpas;
namespace ep = b70::dsv41_ep;
using Hit = ep::EpRankHit;
using hf = sycl::half;
constexpr int K = ep::kTopK, E = ep::kEmbd, FF = 2304, R = ep::kEpRanks, MaxM = 512;
int checks = 0;

void check(bool ok, const char* msg) {
    ++checks;
    if (!ok) throw std::runtime_error(msg);
}

template <class Fn>
void rejects(Fn f, const char* msg) {
    try { f(); }
    catch (const std::invalid_argument&) { ++checks; return; }
    throw std::runtime_error(msg);
}

float wire(float x) {
    // oneAPI 2026.1 host sycl::half truncates subnormals. Use IEEE
    // round-to-nearest-even here, including below the smallest normal.
    return float(static_cast<_Float16>(std::clamp(x, -65504.0f, 65504.0f)));
}

void cpu_test() {
    static_assert(E == 5120 && FF % 256 == 0);
    check(wire(-112.75f * 0x1p-24f) == -113.f * 0x1p-24f &&
          wire(112.5f * 0x1p-24f) == 112.f * 0x1p-24f, "subnormal rounding");
    alignas(16) hf h[32]{};
    alignas(16) float f[32]{};
    check(dp::detail::valid_down_output(nullptr, h), "half only");
    check(dp::detail::valid_down_output(f, nullptr), "float only");
    check(dp::detail::valid_down_output(f, h), "half takes precedence");
    check(!dp::detail::valid_down_output(nullptr, nullptr), "missing output");
    check(!dp::detail::valid_down_output(f, h + 1), "unaligned selected output");
    dp::detail::require_disjoint(h, 16, h + 16, 16);
    rejects([&] { dp::detail::require_disjoint(h, 16, h + 15, 16); }, "one-half overlap");
    rejects([&] { dp::detail::require_disjoint(h + 8, 8, reinterpret_cast<float*>(h), 5); }, "mixed overlap");

    // Tiny addends between cancelling large values expose reordered or half arithmetic.
    const float raw[K] = {1e6f, 0.0001f, -1e6f, 1.0003f, 0.125f, -1.f};
    const float shared = 0.003177f;
    for (int j = 0; j < K; ++j) h[j] = hf(wire(raw[j]));
    for (bool half : {true, false}) {
        float slots[K]{}, out = 0;
        std::vector<Hit> hits;
        for (int j = 0; j < K; ++j) hits.push_back({0, j, j, 1.f});
        ep::visit_ep6_gather_copies(hits, true, [&](size_t start, size_t dst, size_t count) {
            for (size_t j = 0; j < count; ++j)
                slots[dst + j] = half ? ep::detail::load_ep_hit<false>(h, start + j) : raw[start + j];
        });
        check(slots[0] == (half ? 65504.f : 1e6f) && slots[2] == -slots[0], "clamped diagnostic rows");
        ep::combine_ep6_slots_cpu(slots, &shared, &out, 1, 1);
        check(out == ((half ? 1.f : raw[3]) + 0.125f - 1.f) + shared, "left-to-right + FP32 shared");
    }

    ep::Ep6RoutePlan route;
    bool peers[R]{};
    route.rank_hits[5].resize(8192);
    check(ep::ep6_direct_hits_readable(route, 5, peers), "8192 local hits");
    route.rank_hits[0].push_back({});
    check(!ep::ep6_direct_hits_readable(route, 5, peers), "staged FP32 fallback");
    peers[0] = true;
    check(ep::ep6_direct_hits_readable(route, 5, peers), "active peers only");
    route.rank_hits[5].push_back({});
    check(!ep::ep6_direct_hits_readable(route, 5, peers), "13-bit hit overflow fallback");
    check(ep::parse_ep_p2p_mode("off") == ep::EpP2pMode::Off, "P2P off");

    std::vector<Hit> hits;
    for (int m = 0; m < MaxM; ++m) hits.push_back({m, m % K, m % 16, float(m + 1) / MaxM});
    PageAlignedBuffer<uint8_t> stage;
    for (bool wide : {false, true}) {
        const auto plan = dp::pack_dsv41_moe_meta(hits.data(), MaxM, MaxM, 16, stage, wide);
        const int stride = wide ? 16 : 8;
        check(!plan.use_inline && plan.stride() == stride && plan.n_tiles == MaxM / stride, "tile plan");
        const auto o = dp::detail::compute_meta_offsets(plan.n_tiles, stride);
        check(o.total == plan.meta_bytes && stage.count >= o.total, "metadata extent");
        for (auto off : {o.exp, o.cnt, o.tok, o.slot, o.wt, o.total}) check(off % 256 == 0, "metadata alignment");
        auto ints = [&](size_t off) { return reinterpret_cast<const int32_t*>(stage.data() + off); };
        const auto* wt = reinterpret_cast<const float*>(stage.data() + o.wt);
        std::array<bool, MaxM> seen{};
        for (int i = 0; i < MaxM; ++i) {
            const int j = ints(o.slot)[i];
            check(j >= 0 && j < MaxM && !seen[j] && ints(o.tok)[i] == hits[j].token_idx &&
                  ints(o.exp)[i / stride] == hits[j].local_expert && ints(o.cnt)[i / stride] == stride &&
                  wt[i] == hits[j].weight, "packed metadata");
            seen[j] = true;
        }
    }
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE

template <class T>
std::vector<T> read(sycl::queue& q, const T* src, size_t n) {
    std::vector<T> v(n);
    q.memcpy(v.data(), src, n * sizeof(T)).wait_and_throw();
    return v;
}

void exact(const float* a, const float* b, size_t n, const char* what) {
    if (std::memcmp(a, b, n * sizeof(float))) {
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(a + i, b + i, sizeof(float))) {
                std::fprintf(stderr, "%s i=%zu got=%a expected=%a\n", what, i, a[i], b[i]);
                throw std::runtime_error(what);
            }
        }
    }
    ++checks;
}

void compare(const std::vector<float>& got, const std::vector<float>& ref) {
    double xx = 0, xy = 0, yy = 0, abs_err = 0, rel_err = 0;
    size_t worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double x = ref[i], y = got[i], err = std::abs(x - y);
        xx += x * x;
        xy += x * y;
        yy += y * y;
        abs_err = std::max(abs_err, err);
        const double relative = x ? err / std::abs(x) : (err ? INFINITY : 0.);
        if (relative > rel_err) { rel_err = relative; worst = i; }
    }
    const double cosine = xy / std::sqrt(xx * yy);
    std::printf("cos=%.12g max_abs=%.17g max_rel=%.17g at ref=%.9g got=%.9g\n",
                cosine, abs_err, rel_err, ref[worst], got[worst]);
    check(cosine >= .99999, "FP16 output cosine");
}

template <class Fn>
void abba(sycl::queue& q, const char* name, int m, Fn launch) {
    for (bool half : {false, true}) {
        launch(half);
        q.wait_and_throw();
    }
    std::vector<double> us[2];
    for (int i = 0; i < 8; ++i) {
        for (bool half : {false, true, true, false}) {
            const auto start = std::chrono::steady_clock::now();
            launch(half);
            q.wait_and_throw();
            us[half].push_back(std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count());
        }
    }
    auto median = [](auto& v) {
        std::sort(v.begin(), v.end());
        return (v[v.size()/2 - 1] + v[v.size()/2]) / 2;
    };
    const double a = median(us[0]), b = median(us[1]);
    std::printf("ABBA %s M=%d D=%d samples=16/arm FP32=%.3f us FP16=%.3f us %.4fx\n", name, m, E, a, b, a/b);
}

void test_combine(DeviceContext& dev) {
    auto& q = dev.q;
    constexpr size_t N = MaxM * E;
    auto* src = dev.alloc_dev<float>(R * N);
    auto* half = dev.alloc_dev<hf>(R * N);
    auto* dst = dev.alloc_dev<float>(N);
    auto* shared = dev.alloc_dev<float>(N);
    auto* map = dev.alloc_dev<uint16_t>(MaxM * K);
    std::vector<uint16_t> table(MaxM * K);
    for (int i = 0; i < MaxM * K; ++i) table[i] = uint16_t((i / K << 3) | (i % K));
    q.memcpy(map, table.data(), table.size() * sizeof(uint16_t));
    q.fill(shared, 0.12345f, N);
    const float values[R] = {65504, 0.0001f, -65504, 1, 0.125f, -1};
    for (int r = 0; r < R; ++r) {
        q.fill(src + r*N, values[r], N);
        q.fill(half + r*N, hf(values[r]), N);
    }
    q.wait_and_throw();
    auto launch = [&](bool narrow) {
        if (narrow)
            ep::launch_direct_combine_ptr_half<K>(q, half, half+N, half+2*N, half+3*N, half+4*N, half+5*N,
                                                   shared, dst, map, table.data(), MaxM, E, MaxM);
        else
            ep::launch_direct_combine_ptr<K>(q, src, src+N, src+2*N, src+3*N, src+4*N, src+5*N,
                                             shared, dst, map, table.data(), MaxM, E, MaxM);
    };
    for (bool narrow : {false, true}) {
        launch(narrow);
        const auto out = read(q, dst, N);
        check(std::all_of(out.begin(), out.end(), [](float v) { return v == 0.125f + 0.12345f; }),
              "cancellation order");
    }
    // Use nonuniform, exactly representable hit rows for the timing runs.
    // Both arms read the same values from distinct buffers on this device.
    std::mt19937 rng(517);
    std::vector<float> rows(N);
    std::vector<hf> rows_h(N);
    for (int r = 0; r < R; ++r) {
        for (size_t i = 0; i < N; ++i) {
            rows[i] = (int(rng() % 4096) - 2048) / 1024.f;
            rows_h[i] = hf(rows[i]);
        }
        q.memcpy(src + r*N, rows.data(), N*sizeof(float));
        q.memcpy(half + r*N, rows_h.data(), N*sizeof(hf)).wait_and_throw();
    }
    launch(false);
    const auto ref = read(q, dst, N);
    launch(true);
    exact(read(q, dst, N).data(), ref.data(), N, "pointer benchmark parity");
    abba(q, "direct_ptr", MaxM, launch);

    // Force scalar reads with an odd width and a two-byte offset, then half4
    // reads with an eight-byte offset. The last valid row abuts the map.
    ep::EpDirectSlotMap96 slots{};
    uint16_t host[K]{};
    for (int k = 0; k < K; ++k) slots.set(k, host[k] = uint16_t(k << 3));
    for (int width : {7, 8}) {
        for (int offset : {1, 4}) {
            auto* p = half + offset;
            auto* dm = reinterpret_cast<uint16_t*>(p + K * width);
            for (int k = 0; k < K; ++k) q.fill(p + k * width, hf(values[k]), width);
            q.memcpy(dm, host, sizeof(host)).wait_and_throw();
            auto ptr = [&](float* out, uint16_t* device_map) {
                ep::launch_direct_combine_ptr_half<K>(q, p, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                      nullptr, out, device_map, host, 1, width, 1);
            };
            rejects([&] { ptr(dst, dm - 1); }, "half rows overlap device map");
            rejects([&] { ptr(reinterpret_cast<float*>(half + 8), dm); }, "half rows overlap output");
            for (bool large : {true, false}) {
                if (large) ptr(dst, dm);
                else ep::launch_direct_combine_half<K>(q, p, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                       nullptr, dst, slots, 1, width);
                for (float v : read(q, dst, width)) check(v == 0.125f, "scalar or half4 wire");
            }
        }
    }
}

constexpr int Experts = 64;
constexpr uint32_t IQ = GGML_IQ1_M;
struct Fixture {
    DeviceContext& dev;
    std::vector<sycl::queue> queues;
    std::array<sycl::queue*, R> qs;
    std::array<dp::Dsv41MoeDpasWorkspace, R> ws{};
    std::array<PageAlignedBuffer<uint8_t>, R> stage;
    std::array<dp::Dsv41MoEDpasPreparedPlan, R> plans{};
    std::vector<float> shared, weights;
    std::vector<int32_t> ids;
    uint8_t *gate, *up, *down;
    float *x, *shexp, *out;
    static constexpr int owner = 5;
    static constexpr size_t N = MaxM * E;

    explicit Fixture(DeviceContext& d) : dev(d), shared(N), weights(MaxM * K), ids(MaxM * K) {
        for (int r = 0; r < R; ++r) {
            queues.emplace_back(dev.ctx, dev.dev, sycl::property::queue::in_order{});
            ws[r].allocate(&dev, MaxM, MaxM, E, FF);
        }
        for (int r = 0; r < R; ++r) qs[r] = r == owner ? &dev.q : &queues[r];
        std::mt19937 rng(20261214);
        auto randomize = [&](auto& v, float limit) {
            std::uniform_real_distribution<float> dist(-limit, limit);
            for (auto& x : v) x = dist(rng);
        };
        std::vector<float> input(N);
        randomize(input, .25f);
        randomize(shared, .03f);
        x = dev.alloc_dev<float>(N);
        shexp = dev.alloc_dev<float>(N);
        out = dev.alloc_dev<float>(N);
        dev.q.memcpy(x, input.data(), N * sizeof(float));
        dev.q.memcpy(shexp, shared.data(), N * sizeof(float)).wait_and_throw();
        // One hit per rank per token, rotating slot order. Different local
        // experts per rank share an immutable bank in the same device context.
        for (int i = 0; i < MaxM * K; ++i) {
            const int m = i / K, r = (i % K + m) % R;
            ids[i] = r * Experts + (m / 16 + r * 7) % Experts;
            weights[i] = float(11 + rng() % 30) / 128.f;
        }
        const size_t block = ggml_block_bytes(IQ);
        std::vector<uint8_t> bytes(size_t(Experts) * FF * (E / 256) * block);
        auto bank = [&](int rows, int cols) {
            for (auto& b : bytes) b = uint8_t(rng());
            // IQ1_M distributes the scale across four upper nibbles.
            for (size_t i = 0; i < bytes.size(); i += block)
                for (size_t j = 49; j < 56; j += 2) bytes[i+j] = (bytes[i+j] & 15u) | 0x20u;
            auto* p = dev.alloc_dev<uint8_t>(bytes.size());
            dev.q.memcpy(p, bytes.data(), bytes.size()).wait_and_throw();
            check(dp::repack_dsv41_moe_to_xmx_gpu_inplace(dev.q, IQ, p, Experts, rows, cols), "IQ1_M repack");
            return p;
        };
        gate = bank(FF, E);
        up = bank(FF, E);
        down = bank(E, FF);
        dev.q.wait_and_throw();
    }

    void launch(int r, const float* in, float* dst, const hf* x_hf, hf* out_hf, bool slm) {
        check(dp::launch_dsv41_routed_moe_dpas_prepared(*qs[r], IQ, gate, up, IQ, down, in, dst, nullptr,
              plans[r], Experts, FF, E, 10.f, ws[r], x_hf, slm, slm, out_hf), "IQ1_M down");
    }

    void test_down() {
        auto& q = dev.q;
        auto* narrow = dev.alloc_dev<hf>(N);
        auto& w = ws[owner];
        for (int m : {6, MaxM}) {
            auto hits = ep::build_ep6_route_plan(ids.data(), weights.data(), m).rank_hits[owner];
            const bool slm = m >= 16;
            auto& plan = plans[owner];
            plan = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), m, m, Experts, w,
                                                         stage[owner], false, slm);
            if (m == 6) {
                rejects([&] { launch(owner, x, nullptr, nullptr, nullptr, slm); }, "null outputs");
                for (hf* alias : {narrow+1, reinterpret_cast<hf*>(x), reinterpret_cast<hf*>(gate),
                                  reinterpret_cast<hf*>(up), reinterpret_cast<hf*>(down), w.d_x_hf, w.d_act_hf})
                    rejects([&] { launch(owner, x, out, nullptr, alias, slm); }, "invalid half output");
                rejects([&] { launch(owner, nullptr, nullptr, narrow, narrow, slm); }, "prepacked alias");
            }
            auto run = [&](bool half) {
                launch(owner, x, half ? nullptr : out, nullptr, half ? narrow : nullptr, slm);
            };
            abba(q, "IQ1_M_prepared", m, run);
            // Force values beyond both FP16 limits, including the NT=2 second store.
            for (auto& h : hits) h.weight = 1.e9f;
            plan = dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), m, m, Experts, w,
                                                         stage[owner], false, slm);
            run(false);
            const size_t n = size_t(m) * E;
            const auto ref = read(q, out, n);
            q.fill(out, 17.f, n);
            launch(owner, x, out, nullptr, narrow, slm);
            const auto got = read(q, narrow, n);
            bool pos = false, neg = false;
            for (size_t j = 0; j < n; ++j) {
                if (float(got[j]) != wire(ref[j])) throw std::runtime_error("DPAS saturation");
                pos |= ref[j] > 65504.f;
                neg |= ref[j] < -65504.f;
            }
            check(pos && neg, "missing saturation cases");
            const auto untouched = read(q, out, n);
            check(std::all_of(untouched.begin(), untouched.end(), [](float v) { return v == 17.f; }),
                  "both passed, FP32 overwritten");
        }
    }

    struct Result { std::vector<float> slots, sum; };

    Result exchange(ep::Dsv41Ep6Comm& comm, int m, bool slm, bool requested, bool direct) {
        const bool use_half = requested && direct;
        auto prepare = [&](int r, const Hit* h, int n) {
            check(n == m, "rank hit count");
            plans[r] = dp::prepare_dsv41_routed_moe_dpas_meta(*qs[r], h, n, m, Experts, ws[r], stage[r], true, slm);
            check((plans[r].n_tiles_9to16 > 0) == (slm && m == MaxM), "unexpected NT");
        };
        auto run = [&](int r, const Hit*, int, const float* in, float* dst, const hf* packed, hf* dst_h) {
            check(bool(dst_h) == use_half && bool(dst) != use_half, "wrong output wire");
            check(bool(packed) == slm, "activation wire");
            launch(r, in, dst, packed, dst_h, slm);
        };
        comm.exchange_moe_ep6_prepared(owner, m, x, ids.data(), weights.data(), run, shexp, out, [] {},
                                       prepare, nullptr, slm, requested);
        const size_t n = size_t(m) * E;
        auto* gather = comm.last_gather_dev(owner);
        check(gather == comm.last_gather_dev(owner), "repeat gather");
        Result result{read(dev.q, gather, n*K), read(dev.q, out, n)};
        std::vector<float> ref(n);
        ep::combine_ep6_slots_cpu(result.slots.data(), shared.data(), ref.data(), m);
        exact(result.sum.data(), ref.data(), n, "FP32 addition order");
        return result;
    }

    void test_exchange() {
        setenv("B70_DSV41_EP_P2P", "1", 1);
        setenv("B70_DSV41_EP_ASYNC_COMBINE", "1", 1);
        Result golden;
        {
            ep::Dsv41Ep6Comm comm(qs, MaxM, 0, 1, ep::ep_p2p_mode_from_env(), false);
            check(comm.same_device() && comm.p2p_edge_count() == 30 && comm.async_combine_enabled(), "EP6 fixture");
            auto old = [](int, const Hit*, int, const float*, float*, const hf*) {};
            rejects([&] {
                comm.exchange_moe_ep6_prepared(owner, 1, x, ids.data(), weights.data(), old, shexp, out, [] {},
                                               [](int, const Hit*, int) {}, nullptr, false, true);
            }, "six-argument callback allowed on half wire");
            Result prefix;
            for (int m : {8, 7, 6, 5, 4, 3, 2, 1, 16, 64, MaxM}) {
                for (bool slm : {false, true}) {
                    auto base = exchange(comm, m, slm, false, true);
                    const auto half = exchange(comm, m, slm, true, true);
                    std::printf("EP6 M=%d SLM=%d NT=%d ", m, int(slm), slm && m == MaxM ? 2 : 1);
                    compare(half.sum, base.sum);
                    if (m == 6 && slm) golden = base;
                    for (float& value : base.slots) value = wire(value);
                    exact(half.slots.data(), base.slots.data(), half.slots.size(), "last_gather_dev");
                    if (m == 8 && !slm) prefix = half;
                    if (m <= 8) {
                        exact(half.sum.data(), prefix.sum.data(), half.sum.size(), "M-invariant sum");
                        exact(half.slots.data(), prefix.slots.data(), half.slots.size(), "M-invariant hits");
                    }
                }
            }
            std::puts("EP6 M=1..8 FP16 hits+sum 0-ULP, inline+pointer gathers exact");
            test_phase_reuse(comm);
        }
        setenv("B70_DSV41_EP_P2P", "off", 1);
        ep::Dsv41Ep6Comm staged(qs, 6, 0, 1, ep::ep_p2p_mode_from_env(), false);
        check(staged.same_device() && staged.p2p_edge_count() == 0, "P2P off");
        const auto fallback = exchange(staged, 6, true, true, false);
        exact(fallback.sum.data(), golden.sum.data(), golden.sum.size(), "staged FP32 combine");
        exact(fallback.slots.data(), golden.slots.data(), golden.slots.size(), "staged FP32 gather");
        std::puts("EP6 P2P=off FP32 fallback exact");
    }

    void test_phase_reuse(ep::Dsv41Ep6Comm& comm) {
        // No diagnostic waits between exchanges. Alternate maps and wire
        // types on the two phases with a hitless owner.
        constexpr int m = 64;
        std::vector<int32_t> routes(m*K);
        for (int step = 0; step < 5; ++step) {
            const bool half = step % 2 == 0;
            for (int i = 0; i < m*K; ++i) routes[i] = ((i / K + step) % owner) * Experts + i % K;
            auto run = [&](int r, const Hit*, int n, const float*, float* f, const hf*, hf* h) {
                check(bool(h) == half, "hitless owner wire");
                if (h) qs[r]->fill(h, hf(r+1), size_t(n)*E);
                else qs[r]->fill(f, float(r+1), size_t(n)*E);
            };
            comm.exchange_moe_ep6_prepared(owner, m, x, routes.data(), weights.data(), run, nullptr,
                                           out + step*m*E, [] {}, [](int, const Hit*, int) {}, nullptr, false, half);
        }
        const auto sums = read(dev.q, out, 5*m*E);
        for (int i = 0; i < 5*m*E; ++i)
            if (sums[i] != K * (1 + (i/E % m + i/(m*E)) % owner)) throw std::runtime_error("stale phase map");
        const auto last = read(dev.q, comm.last_gather_dev(owner), m*K*E);
        for (int i = 0; i < m*K*E; ++i)
            if (last[i] != 1 + (i/(K*E) + 4) % owner) throw std::runtime_error("coalesced gather");
        std::puts("EP6 async slot map reuse 5 exchanges exact");
    }
};

void gpu_test() {
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    check(mask && std::strcmp(mask, "5") == 0 && selector && std::strcmp(selector, "level_zero:0") == 0,
          "Card 5 mask and selector required");
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(devices.size() == 1, "expected one visible GPU");
    DeviceContext dev(devices.front(), 5);
    check(dev.pci_bdf == "0000:e3:00.0", "expected Card 5 PCI address");
    check(dev.dev.get_info<sycl::ext::intel::info::device::free_memory>() > (size_t(4) << 30), "free VRAM");
    test_combine(dev);
    Fixture fx(dev);
    fx.test_down();
    fx.test_exchange();
}
#endif
}  // namespace

int main() {
    try {
        cpu_test();
#ifdef TEST_GPU_MODE
        checks = 0;
        gpu_test();
        std::printf("GPU checks=%d failures=0\n", checks);
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
