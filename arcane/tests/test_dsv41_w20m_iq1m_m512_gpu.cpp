// Wave-20M. Test the production planner on the host and both IQ1 encodings on Card 4.
#include "dsv41_ep.hpp"
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"
#include "platform.hpp"
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>

namespace {
using namespace b70;
namespace dp = b70::dsv41_moe_dpas;
using Hit = dsv41_ep::EpRankHit;
using hf = sycl::half;
constexpr int E = 5120, FF = 2304, max_m = 512, max_hits = max_m * dsv41_ep::kTopK;

void req(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

std::vector<Hit> by_count(const std::vector<int>& counts) {
    std::vector<Hit> hits;
    for (int e = 0; e < int(counts.size()); ++e)
        for (int c = 0; c < counts[e]; ++c)
            hits.push_back({int(hits.size() % max_m), int(hits.size() / max_m), e, float(c + 1) / 512});
    return hits;
}

void check_plan(const std::vector<int>& counts, bool allow, int stride) {
    auto hits = by_count(counts);
    PageAlignedBuffer<uint8_t> stage;
    auto plan = dp::pack_dsv41_moe_meta(hits.data(), int(hits.size()), max_m, int(counts.size()), stage, allow);
    req(!plan.use_inline && plan.stride() == stride, "hybrid threshold");
    auto o = dp::detail::compute_meta_offsets(plan.n_tiles, stride);
    req(o.total == plan.meta_bytes && stage.count >= o.total, "metadata extent");
    for (auto off : {o.exp, o.cnt, o.tok, o.slot, o.wt, o.total}) req(off % 256 == 0, "alignment");
    auto ints = [&](size_t off) { return reinterpret_cast<const int32_t*>(stage.data() + off); };
    const auto* wt = reinterpret_cast<const float*>(stage.data() + o.wt);
    std::vector<int> seen(hits.size()), totals(counts.size());
    int expected = 0;
    for (int n : counts) expected += (n + stride - 1) / stride;
    req(plan.n_tiles == expected, "tile count");
    for (int u = 0; u < plan.n_tiles; ++u) {
        const int e = ints(o.exp)[u], n = ints(o.cnt)[u];
        req(size_t(e) < counts.size() && n >= 1 && n <= stride, "expert/count");
        req((n <= 4) == (u < plan.n_tiles_le4) &&
            (n > 8) == (u >= plan.n_tiles - plan.n_tiles_9to16), "bucket");
        totals[e] += n;
        for (int c = 0; c < stride; ++c) {
            const int i = u * stride + c;
            const int j = ints(o.slot)[i], tok = ints(o.tok)[i];
            if (c >= n) {
                req(j == 0 && tok == 0 && wt[i] == 0, "padding");
                continue;
            }
            req(size_t(j) < hits.size() && !seen[j]++, "duplicate or invalid slot");
            req(hits[j].token_idx == tok && hits[j].local_expert == e && wt[i] == hits[j].weight, "slot data");
        }
    }
    req(totals == counts, "lost hit");
}

void cpu_test() {
    using namespace dp::detail;
    static_assert(EsimdDsv41GateUpDpasKernel<GGML_IQ1_M, false, 8, true>::SLM_TOTAL_BYTES == 36864);
    static_assert(EsimdDsv41GateUpDpasKernel<GGML_IQ1_S, false, 8, true, true>::SLM_TOTAL_BYTES == 8192);
    static_assert(EsimdDsv41DownScaleDpasKernel<GGML_IQ1_M, 16, true, true, 2>::SLM_TOTAL_BYTES == 12288);
    dp::Dsv41MoeDpasWorkspace ws;
    const size_t bytes = ws.allocate(nullptr, max_m, max_hits, E, FF);
    req(ws.meta_bytes == 614400 && bytes == 2u * (max_m * E + max_hits * FF) +
        ws.meta_bytes + round_up_256(kTotalLutDw * 4), "workspace sizing");
    req(dsv41_ep::ep6_router_packet_bytes(max_hits) == 24576, "route packet");
    for (int i = 0; i < 2048; ++i) {
        const uint32_t code = kIq1mPacked2b[i / 2] >> (16 * (i % 2));
        for (int j = 0; j < 8; ++j) {
            const uint16_t v = ((code >> j) & 1 ? 0x3c00 : 0) | ((code >> (8 + j)) & 1 ? 0x8000 : 0);
            req(v == uint16_t(iq12_moe_dpas::iq1m_hf[4 * i + j / 2] >> (16 * (j % 2))), "trit identity");
        }
    }
    std::vector<int> counts(40);
    std::iota(counts.begin(), counts.end(), 1);
    check_plan(counts, true, 16);
    check_plan(counts, false, 8);
    for (int n : {11, 12}) {
        std::vector<int> edge(n, 9);
        edge.push_back(1);
        check_plan(edge, true, n == 12 ? 16 : 8);
    }
    check_plan(std::vector<int>(max_hits, 1), true, 8);
    check_plan(std::vector<int>(6, 512), true, 16);
    check_plan(std::vector<int>(1, max_hits), true, 16);
    bool rejected = false;
    try { (void)compute_meta_offsets(-1, 16); } catch (const std::invalid_argument&) { rejected = true; }
    req(rejected, "negative tile count");
    std::printf("CPU LUT=16384 counts=1..40 max_hits=3072 meta=%zu workspace=%zu failures=0\n", ws.meta_bytes, bytes);
}

#ifdef TEST_GPU_MODE
template <class T>
struct GpuBuf {
    sycl::queue& q;
    T* p = nullptr;

    GpuBuf(sycl::queue& queue, size_t n)
        : q(queue), p(sycl::aligned_alloc_device<T>(64, std::max<size_t>(1, n), q)) {
        if (!p) throw std::bad_alloc();
    }
    GpuBuf(sycl::queue& queue, const std::vector<T>& v) : GpuBuf(queue, v.size()) {
        if (!v.empty()) q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    ~GpuBuf() {
        try { q.wait(); } catch (...) {}
        if (p) sycl::free(p, q);
    }
    std::vector<T> read(size_t n) const {
        std::vector<T> out(n);
        if (n) q.memcpy(out.data(), p, n * sizeof(T)).wait_and_throw();
        return out;
    }
};
std::vector<float> rand_floats(std::mt19937& rng, size_t n, float lo = -0.35f, float hi = 0.35f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

std::vector<uint8_t> init_finite_qbytes(std::mt19937& rng, uint32_t wtype, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    for (size_t i = 0; i < bytes; ++i) v[i] = uint8_t(rng() & 0xFFu);
    const size_t blk = ggml_block_bytes(wtype);
    for (size_t off = 0; off + blk <= bytes; off += blk) {
        if (wtype == GGML_IQ1_M) {
            // IQ1_M stores 4 high nibbles of fp16 scale d in the top nibble of uint16_t scales[0..3] (bytes 48..55).
            for (int k = 0; k < 4; ++k) {
                v[off + 48u + size_t(k) * 2u + 1u] = uint8_t((v[off + 48u + size_t(k) * 2u + 1u] & 0x0Fu) | 0x20u);
            }
        } else {
            const uint16_t d = uint16_t(0x2800u + (rng() % 512u));
            std::memcpy(v.data() + off, &d, 2);
        }
    }
    return v;
}

std::vector<dsv41_ep::EpRankHit> make_realistic_hits(
    std::mt19937& rng, int M, int n_hits, int n_exp, bool zipf
) {
    std::vector<int> perm(static_cast<size_t>(n_exp));
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<double> probs(static_cast<size_t>(n_exp), 1.0);
    if (zipf) {
        for (int r = 0; r < n_exp; ++r) {
            probs[size_t(r)] = 1.0 / std::pow(double(r) + 4.0, 0.85);
        }
    }
    std::discrete_distribution<int> exp_dist(probs.begin(), probs.end());
    std::uniform_int_distribution<int> tok_dist(0, M - 1);
    std::uniform_real_distribution<float> wt_dist(0.05f, 0.35f);

    std::vector<dsv41_ep::EpRankHit> hits(static_cast<size_t>(n_hits));
    for (int j = 0; j < n_hits; ++j) {
        const int tok = (j < M) ? j : tok_dist(rng);
        const int le = perm[static_cast<size_t>(exp_dist(rng))];
        hits[size_t(j)] = {tok, j % dsv41_ep::kTopK, le, wt_dist(rng)};
    }
    // Sort by token_idx to match canonical EP rank hit emission order
    std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
        if (a.token_idx != b.token_idx) return a.token_idx < b.token_idx;
        return a.slot_idx < b.slot_idx;
    });
    return hits;
}
double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <class Fn>
double measure_once_us(sycl::queue& q, Fn&& fn) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void test_iq1(DeviceContext& dev, uint32_t type) {
    constexpr int experts = 64;
    auto& q = dev.q;
    const char* name = type == GGML_IQ1_M ? "IQ1_M" : "IQ1_S";
    std::mt19937 rng(0x20261214u);
    const size_t bytes = size_t(experts) * (E / 256) * FF * ggml_block_bytes(type);
    GpuBuf<uint8_t> gate(q, init_finite_qbytes(rng, type, bytes));
    GpuBuf<uint8_t> up(q, init_finite_qbytes(rng, type, bytes));
    GpuBuf<uint8_t> down(q, init_finite_qbytes(rng, type, bytes));
    for (auto* w : {gate.p, up.p, down.p}) {
        const bool dn = w == down.p;
        req(dp::repack_dsv41_moe_to_xmx_gpu_inplace(q, type, w, experts, dn ? E : FF, dn ? FF : E), "repack");
    }
    GpuBuf<float> x(q, rand_floats(rng, size_t(max_m) * E, -0.25f, 0.25f));
    GpuBuf<float> out(q, size_t(max_hits) * E);
    dp::Dsv41MoeDpasWorkspace opt{};
    setenv("B70_DSV41_IQ1_PACKED_LUT", "0", 1);
    dp::Dsv41MoeDpasWorkspace base{};
    unsetenv("B70_DSV41_IQ1_PACKED_LUT");
    req(!base.packed_lut, "legacy LUT override");
    req(opt.packed_lut && opt.m16, "default flags");
    PageAlignedBuffer<uint8_t> stage_a, stage_b;
    for (auto* ws : {&base, &opt}) ws->allocate(&dev, max_m, max_hits, E, FF);
    stage_a.resize(base.meta_bytes);
    stage_b.resize(opt.meta_bytes);

    auto check = [&](int m, const char* label, const std::vector<Hit>& hits, bool bench, bool wide) {
        const int n = int(hits.size());
        auto prepare = [&](auto& ws, auto& stage) {
            return dp::prepare_dsv41_routed_moe_dpas_meta(q, hits.data(), n, m, experts, ws, stage, true, true);
        };
        auto a = prepare(base, stage_a);
        auto b = prepare(opt, stage_b);
        req(a.stride() == 8 && b.stride() == (wide ? 16 : 8), "unexpected bucket selection");
        auto run = [&](const auto& plan, const auto& ws) {
            req(dp::launch_dsv41_routed_moe_dpas_prepared(q, type, gate.p, up.p, type, down.p, x.p, out.p,
                nullptr, plan, experts, FF, E, 10.0f, ws, nullptr, m >= 16, true), "down");
        };
        auto act = [&](const auto& ws) {
            std::vector<hf> v(size_t(n) * FF);
            q.memcpy(v.data(), ws.d_act_hf, v.size() * sizeof(hf)).wait_and_throw();
            return v;
        };
        run(a, base);
        const auto ref_act = act(base);
        const auto ref_out = out.read(size_t(n) * E);
        for (float v : ref_out) req(std::isfinite(v), "non-finite reference");
        auto compare = [&] {
            q.memset(out.p, 0xff, ref_out.size() * sizeof(float));
            q.memset(opt.d_act_hf, 0xff, ref_act.size() * sizeof(hf));
            run(b, opt);
            const auto got_act = act(opt);
            const auto got_out = out.read(ref_out.size());
            req(!std::memcmp(got_act.data(), ref_act.data(), ref_act.size() * sizeof(hf)), "activation mismatch");
            req(!std::memcmp(got_out.data(), ref_out.data(), ref_out.size() * sizeof(float)), "output mismatch");
        };
        compare();
        std::printf("PARITY %s M=%d %s hits=%d rc4/8/16=%d/%d/%d NT=%d act+out memcmp=0\n", name, m, label, n,
                    b.n_tiles_le4, b.n_tiles - b.n_tiles_le4 - b.n_tiles_9to16, b.n_tiles_9to16, wide ? 2 : 1);
        if (bench) {
            auto A = [&] { run(a, base); };
            auto B = [&] { run(b, opt); };
            for (int i = 0; i < 6; ++i) { A(); B(); }
            q.wait_and_throw();
            std::vector<double> ta, tb;
            for (int i = 0; i < 8; ++i) {
                ta.push_back(measure_once_us(q, A));
                tb.push_back(measure_once_us(q, B));
                tb.push_back(measure_once_us(q, B));
                ta.push_back(measure_once_us(q, A));
            }
            const double ua = median_of(ta), ub = median_of(tb);
            std::printf("ABBA %s M=%d %s %.1f -> %.1f us %.3fx\n", name, m, label, ua, ub, ua / ub);
            req(ub < ua, "ABBA median regression");
        }
        if (wide) {
            // Production always pairs Down tiles in this bucket. Also exercise
            // NT=1 on the same RC=16 rows to isolate reuse of the weight tile.
            const auto o = dp::detail::compute_meta_offsets(b.n_tiles, 16);
            auto ints = [&](size_t off) { return reinterpret_cast<const int32_t*>(opt.d_meta + off); };
            auto single = [&]<uint32_t WT>() {
                using Kernel = dp::detail::EsimdDsv41DownScaleDpasKernel<WT, 16, true, true, 1>;
                q.parallel_for(sycl::nd_range<2>({size_t(b.n_tiles_9to16), E / 16}, {1, Kernel::WG_N}),
                    Kernel{reinterpret_cast<const uint32_t*>(down.p), opt.d_act_hf, opt.d_packed2b,
                           ints(o.exp), ints(o.cnt), ints(o.slot), reinterpret_cast<const float*>(opt.d_meta + o.wt),
                           b.dn_inl, out.p, bytes / experts / sizeof(uint32_t), E, FF,
                           b.n_tiles - b.n_tiles_9to16, 16});
            };
            if (type == GGML_IQ1_M) single.template operator()<GGML_IQ1_M>();
            else single.template operator()<GGML_IQ1_S>();
            const auto nt1 = out.read(ref_out.size());
            req(!std::memcmp(nt1.data(), ref_out.data(), ref_out.size() * sizeof(float)), "RC16 NT1 mismatch");
            setenv("B70_DSV41_MOE_DPAS_M16", "0", 1);
            opt.m16 = dp::Dsv41MoeDpasWorkspace{}.m16;
            unsetenv("B70_DSV41_MOE_DPAS_M16");
            b = prepare(opt, stage_b);
            req(b.stride() == 8, "M16 disable");
            compare();
            opt.m16 = true;
        }
    };
    std::mt19937 routes(20261214);
    for (int m : {1, 16, 64, 256, 512}) {
        for (bool zipf : {false, true}) {
            check(m, zipf ? "Zipf" : "Uniform", make_realistic_hits(routes, m, m, experts, zipf), m >= 256, m == 512);
        }
    }
    check(512, "full", by_count(std::vector<int>(6, 512)), false, true);
    check(512, "tails", by_count({1, 4, 5, 8, 9, 12, 16, 17, 25, 40, 40, 40}), false, true);
}

// Six queues on one device exercise both verified shared-context and staged
// transport, including the largest possible receive and on-demand gather.
void test_ep(DeviceContext& dev) {
    using namespace dsv41_ep;
    std::vector<sycl::queue> queues;
    for (int r = 0; r < kEpRanks; ++r)
        queues.emplace_back(dev.ctx, dev.dev, sycl::property::queue::in_order{});
    std::array<sycl::queue*, kEpRanks> qs{};
    for (int r = 0; r < kEpRanks; ++r) qs[r] = &queues[r];
    GpuBuf<float> x(dev.q, std::vector<float>(max_m * E, 1.0f)), out(dev.q, max_m * E);
    std::vector<int32_t> ids(max_hits);
    std::vector<float> weights(max_hits, 1.0f);
    for (int i = 0; i < max_hits; ++i) ids[i] = i % kTopK;
    size_t direct = 0;
    constexpr int owner = 5;
    for (auto mode : {EpP2pMode::On, EpP2pMode::Off}) {
        Dsv41Ep6Comm comm(qs, max_m, max_m * 2048, 4096, mode, false);
        const bool on = mode == EpP2pMode::On;
        req(comm.p2p_edge_count() == (on ? 30 : 0), "peer edges");
        if (on) direct = comm.per_rank_bytes();
        else req(comm.per_rank_bytes() == direct + (120u << 20), "receive trim");
        auto fill = [&](int r, const EpRankHit*, int n, const float*, float* dst) {
            req(r != owner && n == max_hits, "remote full rank");
            qs[r]->fill(dst, 2.0f, size_t(n) * E);
        };
        for (int phase = 0; phase < 2; ++phase) {
            comm.exchange_moe_ep6(owner, max_m, x.p, ids.data(), weights.data(), fill, x.p, out.p, [] {});
            std::vector<float> gather(size_t(max_hits) * E);
            qs[owner]->memcpy(gather.data(), comm.last_gather_dev(owner), gather.size() * sizeof(float)).wait_and_throw();
            for (float v : gather) req(v == 2.0f, "materialized gather");
            for (float v : out.read(max_m * E)) req(v == 13.0f, "EP combine");
        }
    }
    std::puts("EP6 single-device On/Off phases=2 recv delta=120 MiB/rank");
}
#endif
} // namespace

int main() {
    try {
        cpu_test();
#ifdef TEST_GPU_MODE
        const auto* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
        req(sel && !std::strcmp(sel, "level_zero:4"), "Card 4 only");
        DeviceContext dev(sycl::device{sycl::gpu_selector_v}, 4);
        test_iq1(dev, GGML_IQ1_M);
        test_iq1(dev, GGML_IQ1_S);
        test_ep(dev);
        std::puts("GPU failures=0");
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
