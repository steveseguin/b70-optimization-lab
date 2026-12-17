// Wave-22E Track A: Card-4 gate for 8-node DDTree XMX DPAS verify (attend_window_tree_dpas,
// pos_dev-fused QKV/WQB RoPE).
// Build with -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt.
#include "xe2_dsv41_attn.hpp"
#include "xe2_dsv41_tree_attn.hpp"
#include "xe2_dsv41_qkv_norm_rope_fuse.hpp"
#include "xe2_dsv41_mla_dpas.hpp"
#include "deepseek41_unsloth_bal_decode.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef B70_SHARED_HOST_ONLY
int main() {
    using namespace b70::dsv41_attn;
    size_t checks = 0;
    auto req = [&](bool ok, const char* msg) {
        ++checks;
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            std::exit(1);
        }
    };
    req(dpas_detail::tree_dpas_supported(MlaDpasVariant::H32_SPLIT_SLM), "H32_SPLIT_SLM supported");
    const int depth8[8] = {0, 1, 2, 3, 4, 5, 1, 2};
    const auto t = make_tree_mask({-1, 0, 1, 2, 3, 4, 0, 6});
    req(t.M == 8 && t.depth[5] == 5 && t.depth[7] == 2, "8-node DDTree mask");
    for (int m = 0; m < 8; ++m) req(t.depth[m] == depth8[m], "8-node depths");
    // Ensure valid_qkv_norm_rope_io rejects unaligned or overlapping pos_dev.
    const auto* a = reinterpret_cast<const void*>(0x100000u);
    const auto* b = reinterpret_cast<const void*>(0x200000u);
    const auto* c = reinterpret_cast<const void*>(0x300000u);
    const auto* d = reinterpret_cast<const void*>(0x400000u);
    const auto* e = reinterpret_cast<const void*>(0x500000u);
    const auto* f = reinterpret_cast<const void*>(0x600000u);
    const auto* g = reinterpret_cast<const void*>(0x700000u);
    const auto* p_bad = reinterpret_cast<const void*>(0x800002u);
    req(detail::valid_qkv_norm_rope_io(a, b, c, d, e, f, 8, 100, 1, 1e-6f, nullptr, nullptr, g), "pos_dev valid");
    req(!detail::valid_qkv_norm_rope_io(a, b, c, d, e, f, 8, 100, 1, 1e-6f, nullptr, nullptr, p_bad), "unaligned pos_dev");
    req(!detail::valid_qkv_norm_rope_io(a, b, c, d, e, f, 8, 100, 1, 1e-6f, nullptr, nullptr, c), "overlapping pos_dev");
    struct FakeQueue {};
    FakeQueue fq{};
    req(!b70::dsv41_unsloth_bal::try_launch_rope_cs_table(fq, nullptr, 0, 8, 1, nullptr), "host stub rope_cs false");
    std::printf("CPU W22E DDTree DPAS host checks=%zu failures=0\n", checks);
    return 0;
}
#else

namespace {
using namespace b70::dsv41_attn;
using Clock = std::chrono::steady_clock;
constexpr size_t kRingHalfs = size_t(kSwa) * kHeadDim;
constexpr size_t kNodeOut = size_t(kHeads) * kHeadDim;

void require_ok(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
uint32_t xorshift(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
float random_float(uint32_t& s, float scale) {
    return float(int32_t(xorshift(s) >> 8) - 8388608) * (scale / 8388608.0f);
}

template <class T>
struct Dev {
    sycl::queue& q;
    T* p = nullptr;
    size_t n = 0;
    Dev(sycl::queue& q_, size_t count) : q(q_), n(count) {
        p = sycl::aligned_alloc_device<T>(64, std::max<size_t>(1, count), q);
        if (!p) throw std::bad_alloc();
    }
    ~Dev() { if (p) sycl::free(p, q); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void upload(const std::vector<T>& h) {
        if (!h.empty()) q.memcpy(p, h.data(), h.size() * sizeof(T)).wait();
    }
    std::vector<T> read(size_t count, size_t offset = 0) const {
        q.wait_and_throw();
        std::vector<T> h(count);
        if (count) q.memcpy(h.data(), p + offset, count * sizeof(T)).wait();
        return h;
    }
};

template <class T>
void exact(const std::vector<T>& want, const std::vector<T>& got, const std::string& what) {
    require_ok(want.size() == got.size(), what + " size mismatch");
    if (!want.empty() && std::memcmp(want.data(), got.data(), want.size() * sizeof(T)) != 0)
        throw std::runtime_error(what + " memcmp != 0");
}

void test_pos_dev_qkv_and_rope(sycl::queue& q, int& pos_checks) {
    uint32_t s = 0x55aau;
    constexpr int M = 8;
    Dev<float> qa(q, M * kQLora), qn(q, kQLora), qr_ref(q, M * kQLora), qr_got(q, M * kQLora);
    Dev<float> kvr(q, M * kHeadDim), kvn(q, kHeadDim), kv_ref(q, M * kHeadDim), kv_got(q, M * kHeadDim);
    Dev<sycl::half> hf_ref(q, M * kQLora), hf_got(q, M * kQLora);
    Dev<float> sx_ref(q, (M * kQLora) / 32), sx_got(q, (M * kQLora) / 32);
    Dev<float> cs_ref(q, 64 * M), cs_got(q, 64 * M);
    Dev<int32_t> pos_dev(q, M);

    auto fill = [&](Dev<float>& d, size_t n, float sc) {
        std::vector<float> v(n);
        for (float& x : v) x = random_float(s, sc);
        d.upload(v);
    };
    fill(qa, M * kQLora, 1.0f);
    fill(qn, kQLora, 1.0f);
    fill(kvr, M * kHeadDim, 1.0f);
    fill(kvn, kHeadDim, 1.0f);

    const std::array<int, 8> depths{0, 1, 2, 3, 4, 5, 1, 2};
    Dev<float> qa1(q, kQLora), qr1(q, kQLora), kvr1(q, kHeadDim), kv1(q, kHeadDim), sx1(q, kQLora / 32);
    Dev<sycl::half> hf1(q, kQLora);
    for (int pos0 : {0, 127, 4096}) {
        std::vector<int32_t> pvec(M);
        for (int m = 0; m < M; ++m) pvec[m] = pos0 + depths[m];
        pos_dev.upload(pvec);
        for (int ratio : {0, 1, 2}) {
            // QKV fuse with pos_dev vs per-row 64-byte-aligned M=1 reference calls
            launch_dsv41_qa_kv_norm_rope(q, qa.p, qn.p, qr_got.p, kvr.p, kvn.p, kv_got.p, M, pos0, ratio, 1e-6f,
                                         hf_got.p, sx_got.p, pos_dev.p);
            std::vector<float> qr_all, kv_all, sx_all;
            std::vector<sycl::half> hf_all;
            for (int m = 0; m < M; ++m) {
                q.memcpy(qa1.p, qa.p + size_t(m) * kQLora, size_t(kQLora) * sizeof(float));
                q.memcpy(kvr1.p, kvr.p + size_t(m) * kHeadDim, size_t(kHeadDim) * sizeof(float));
                launch_dsv41_qa_kv_norm_rope(
                    q, qa1.p, qn.p, qr1.p, kvr1.p, kvn.p, kv1.p,
                    1, pvec[m], ratio, 1e-6f, hf1.p, sx1.p);
                auto a = qr1.read(kQLora); qr_all.insert(qr_all.end(), a.begin(), a.end());
                auto b = kv1.read(kHeadDim); kv_all.insert(kv_all.end(), b.begin(), b.end());
                auto c = hf1.read(kQLora); hf_all.insert(hf_all.end(), c.begin(), c.end());
                auto d = sx1.read(kQLora / 32); sx_all.insert(sx_all.end(), d.begin(), d.end());
            }
            exact(qr_all, qr_got.read(M * kQLora), "qkv_fuse pos_dev qr");
            exact(kv_all, kv_got.read(M * kHeadDim), "qkv_fuse pos_dev kv");
            exact(hf_all, hf_got.read(M * kQLora), "qkv_fuse pos_dev hf");
            exact(sx_all, sx_got.read((M * kQLora) / 32), "qkv_fuse pos_dev sx");
            ++pos_checks;

            // RopeCsTableKernel<true> via try_launch_rope_cs_table
            require_ok(b70::dsv41_unsloth_bal::try_launch_rope_cs_table(q, cs_got.p, pos0, M, ratio, pos_dev.p),
                       "try_launch_rope_cs_table pos_dev");
            for (int m = 0; m < M; ++m) {
                require_ok(b70::dsv41_unsloth_bal::try_launch_rope_cs_table(q, cs_ref.p + size_t(m) * 64, pvec[m], 1,
                                                                            ratio, nullptr),
                           "try_launch_rope_cs_table linear");
            }
            exact(cs_ref.read(M * 64), cs_got.read(M * 64), "rope_cs pos_dev");
            ++pos_checks;
        }
    }
    (void)qr_ref; (void)kv_ref; (void)hf_ref; (void)sx_ref;
}

void test_tree_dpas(sycl::queue& q, int& node_checks, int& packed_checks, double& min_cos, double& max_diff) {
    struct TC { const char* name; std::vector<int> p; };
    const std::vector<TC> cases = {
        {"root1", {-1}},
        {"chain6", {-1, 0, 1, 2, 3, 4}},
        {"chain8", {-1, 0, 1, 2, 3, 4, 5, 6}},
        {"dspark6", {-1, 0, 0, 1, 1, 2}},
        {"dspark8", {-1, 0, 1, 2, 3, 4, 0, 6}},
        {"wide8", {-1, 0, 0, 0, 1, 1, 2, 3}},
        {"deep8", {-1, 0, 1, 1, 2, 3, 5, 6}},
    };
    Dev<float> query(q, kMaxTreeM * kNodeOut), kv(q, kMaxTreeM * kHeadDim), sinks(q, kHeads);
    Dev<float> out_tree(q, kMaxTreeM * kNodeOut), out_ref(q, kMaxTreeM * kNodeOut);
    Dev<float> br_query(q, kMaxTreeM * kNodeOut), br_kv(q, kMaxTreeM * kHeadDim);
    Dev<sycl::half> hf_tree(q, kMaxTreeM * kNodeOut / 1), hf_ref(q, kMaxTreeM * kNodeOut); // halfs
    Dev<float> sx_tree(q, kMaxTreeM * kNodeOut / 32), sx_ref(q, kMaxTreeM * kNodeOut / 32);
    Dev<sycl::half> comp(q, size_t(4608) * kCompRowHalfs), tcomp(q, kMaxTreeM * kCompRowHalfs);
    Dev<sycl::half> initial(q, kRingHalfs), ring_tree(q, kRingHalfs), ring_ref(q, kRingHalfs);
    Dev<sycl::half> scratch_tree(q, (kSwa + kMaxTreeM) * kHeadDim), scratch_ref(q, (kSwa + kMaxTreeM) * kHeadDim);
    Dev<sycl::half> tree_win(q, kMaxTreeM * kHeadDim);
    Dev<int32_t> topk(q, kMaxTreeM * kTopK), br_topk(q, kMaxTreeM * kTopK);
    MlaSplitKScratch splitk;
    splitk.allocate(q);

    uint32_t st = 0x22e01u;
    std::vector<sycl::half> init_h(kRingHalfs);
    for (auto& x : init_h) x = sycl::half(random_float(st, 1.5f));
    initial.upload(init_h);
    std::vector<float> s_h(kHeads);
    for (float& x : s_h) x = random_float(st, 3.0f);
    sinks.upload(s_h);

    for (const auto& tc : cases) {
        const auto tree = make_tree_mask(tc.p.data(), int(tc.p.size()));
        const int M = tree.M;
        std::vector<float> qh(M * kNodeOut), kh(M * kHeadDim);
        for (float& x : qh) x = random_float(st, 0.35f);
        for (float& x : kh) x = random_float(st, 1.25f);
        query.upload(qh);
        kv.upload(kh);

        for (int pos0 : {0, 5, 125, 127, 4095}) {
            for (int ratio : {0, 1, 2}) {
                for (int k_sel : {0, 256, 512}) {
                    if (ratio == 0 && k_sel != 0) continue;
                    const int selected = ratio ? k_sel : 0;
                    const int base_comp = selected ? pos0 / ratio : 0;
                    const int max_comp = selected ? (pos0 + M + 1) / ratio + 2 : 0;
                    if (max_comp) {
                        std::vector<sycl::half> ch(size_t(max_comp) * kCompRowHalfs), tch(size_t(M) * kCompRowHalfs);
                        for (auto& x : ch) x = sycl::half(random_float(st, 1.25f));
                        for (auto& x : tch) x = sycl::half(random_float(st, 1.25f));
                        comp.upload(ch);
                        tcomp.upload(tch);
                    }
                    std::vector<int32_t> ids(size_t(M) * selected);
                    for (int m = 0; m < M; ++m) {
                        const int vis = ratio ? (pos0 + int(tree.depth[m]) + 1) / ratio : 0;
                        for (int j = 0; j < selected; ++j)
                            ids[size_t(m) * selected + j] = (j & 3) == 2 ? -1 : (vis ? int(uint32_t(j * 31 + m * 7) % uint32_t(vis)) : -1);
                    }
                    topk.upload(ids);
                    const sycl::half* comp_p = selected ? comp.p : nullptr;
                    const sycl::half* tcomp_p = (selected && ratio) ? tcomp.p : nullptr;
                    const int32_t* topk_p = selected ? topk.p : nullptr;

                    for (bool use_splitk : {false, true}) {
                        // Packed & FP32 tree DPAS
                        q.memcpy(ring_tree.p, initial.p, kRingHalfs * sizeof(sycl::half));
                        RawWindowCache tcache{ring_tree.p, kRingHalfs * sizeof(sycl::half)};
                        attend_window_tree_dpas(q, tcache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, tree,
                                                ratio, scratch_tree.p, tree_win.p, out_tree.p,
                                                MlaDpasVariant::H32_SPLIT_SLM, nullptr, nullptr, &splitk, use_splitk,
                                                tcomp_p);
                        exact(init_h, ring_tree.read(kRingHalfs), "tree_dpas mutated ring");
                        const auto t_out = out_tree.read(size_t(M) * kNodeOut);

                        q.memcpy(ring_tree.p, initial.p, kRingHalfs * sizeof(sycl::half));
                        attend_window_tree_dpas(q, tcache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, tree,
                                                ratio, scratch_tree.p, tree_win.p, nullptr,
                                                MlaDpasVariant::H32_SPLIT_SLM, hf_tree.p, sx_tree.p, &splitk,
                                                use_splitk, tcomp_p);
                        const auto t_hf = hf_tree.read(size_t(M) * kNodeOut);
                        const auto t_sx = sx_tree.read((size_t(M) * kNodeOut) / 32);

                        // Compare every node against linear attend_and_update_window_dpas rollout of its path!
                        for (int node = 0; node < M; ++node) {
                            int path[kMaxTreeM];
                            const int n = tree_path(tree, node, path);
                            for (int i = 0; i < n; ++i) {
                                q.memcpy(br_query.p + size_t(i) * kNodeOut, query.p + size_t(path[i]) * kNodeOut,
                                         kNodeOut * sizeof(float));
                                q.memcpy(br_kv.p + size_t(i) * kHeadDim, kv.p + size_t(path[i]) * kHeadDim,
                                         kHeadDim * sizeof(float));
                                if (selected) {
                                    q.memcpy(br_topk.p + size_t(i) * selected, topk.p + size_t(path[i]) * selected,
                                             size_t(selected) * sizeof(int32_t));
                                }
                            }
                            if (tcomp_p) {
                                for (int i = 0; i < n; ++i) {
                                    const int pos_i = pos0 + i;
                                    if (((pos_i + 1) % ratio) == 0) {
                                        const int cid = pos_i / ratio;
                                        if (cid >= base_comp) {
                                            q.memcpy(comp.p + size_t(cid) * kCompRowHalfs,
                                                     tcomp.p + size_t(path[i]) * kCompRowHalfs,
                                                     kCompRowHalfs * sizeof(sycl::half));
                                        }
                                    }
                                }
                            }
                            q.memcpy(ring_ref.p, initial.p, kRingHalfs * sizeof(sycl::half));
                            RawWindowCache rcache{ring_ref.p, kRingHalfs * sizeof(sycl::half)};
                            attend_and_update_window_dpas(
                                q, rcache, br_query.p, br_kv.p, sinks.p, comp_p, selected ? br_topk.p : nullptr,
                                k_sel, pos0, n, ratio, scratch_ref.p, out_ref.p, MlaDpasVariant::H32_SPLIT_SLM,
                                nullptr, nullptr, &splitk, use_splitk);
                            const auto r_last = out_ref.read(kNodeOut, size_t(n - 1) * kNodeOut);
                            const std::vector<float> got_row(t_out.begin() + size_t(node) * kNodeOut,
                                                             t_out.begin() + size_t(node + 1) * kNodeOut);
                            exact(r_last, got_row, std::string(tc.name) + " splitk=" + std::to_string(use_splitk));
                            ++node_checks;

                            q.memcpy(ring_ref.p, initial.p, kRingHalfs * sizeof(sycl::half));
                            attend_and_update_window_dpas(
                                q, rcache, br_query.p, br_kv.p, sinks.p, comp_p, selected ? br_topk.p : nullptr,
                                k_sel, pos0, n, ratio, scratch_ref.p, nullptr, MlaDpasVariant::H32_SPLIT_SLM,
                                hf_ref.p, sx_ref.p, &splitk, use_splitk);
                            const auto r_hf = hf_ref.read(kNodeOut, size_t(n - 1) * kNodeOut);
                            const auto r_sx = sx_ref.read(kNodeOut / 32, size_t(n - 1) * (kNodeOut / 32));
                            exact(r_hf, std::vector<sycl::half>(t_hf.begin() + size_t(node) * kNodeOut,
                                                                t_hf.begin() + size_t(node + 1) * kNodeOut),
                                  "tree_dpas packed_hf");
                            exact(r_sx, std::vector<float>(t_sx.begin() + size_t(node) * (kNodeOut / 32),
                                                           t_sx.begin() + size_t(node + 1) * (kNodeOut / 32)),
                                  "tree_dpas packed_sx");
                            ++packed_checks;
                        }
                    }

                    // Branched cosine / max_abs sanity vs scalar attend_window_tree on M=8
                    if (M == 8 && pos0 == 4095 && ratio == 2 && k_sel == 512) {
                        q.memcpy(ring_ref.p, initial.p, kRingHalfs * sizeof(sycl::half));
                        RawWindowCache scache{ring_ref.p, kRingHalfs * sizeof(sycl::half)};
                        attend_window_tree(q, scache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, tree,
                                           ratio, scratch_ref.p, out_ref.p, kMaxTreeM, tcomp_p);
                        const auto ref_f = out_ref.read(M * kNodeOut);
                        q.memcpy(ring_tree.p, initial.p, kRingHalfs * sizeof(sycl::half));
                        RawWindowCache tcache{ring_tree.p, kRingHalfs * sizeof(sycl::half)};
                        attend_window_tree_dpas(q, tcache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, tree,
                                                ratio, scratch_tree.p, tree_win.p, out_tree.p,
                                                MlaDpasVariant::H32_SPLIT_SLM, nullptr, nullptr, &splitk, true,
                                                tcomp_p);
                        const auto got_f = out_tree.read(M * kNodeOut);
                        double dot = 0, na = 0, nb = 0;
                        for (size_t i = 0; i < ref_f.size(); ++i) {
                            dot += double(ref_f[i]) * double(got_f[i]);
                            na += double(ref_f[i]) * double(ref_f[i]);
                            nb += double(got_f[i]) * double(got_f[i]);
                            max_diff = std::max(max_diff, std::abs(double(ref_f[i]) - double(got_f[i])));
                        }
                        min_cos = std::min(min_cos, dot / (std::sqrt(na) * std::sqrt(nb)));
                    }
                }
            }
        }
    }
    splitk.free(q);
}

void abba_tree_dpas(sycl::queue& q) {
    const size_t flush_elems = (256ull << 20) / sizeof(uint64_t);
    Dev<uint64_t> fl_a(q, flush_elems), fl_b(q, flush_elems);
    q.memset(fl_a.p, 1, flush_elems * sizeof(uint64_t)).wait();
    auto flush = [&] { q.memcpy(fl_b.p, fl_a.p, flush_elems * sizeof(uint64_t)).wait(); };

    Dev<float> query(q, 8 * kNodeOut), kv(q, 8 * kHeadDim), sinks(q, kHeads), out_f(q, 8 * kNodeOut);
    Dev<sycl::half> hf_out(q, 8 * kNodeOut), comp(q, 4608 * kCompRowHalfs), tcomp(q, 8 * kCompRowHalfs);
    Dev<float> sx_out(q, (8 * kNodeOut) / 32);
    Dev<sycl::half> ring(q, kRingHalfs), scratch(q, (kSwa + 8) * kHeadDim), twin(q, 8 * kHeadDim);
    Dev<int32_t> topk(q, 8 * kTopK);
    MlaSplitKScratch splitk;
    splitk.allocate(q);

    for (const auto& [M, tree] : std::vector<std::pair<int, Dsv41TreeMask>>{
             {6, make_tree_mask({-1, 0, 1, 2, 0, 4})},
             {8, make_tree_mask({-1, 0, 1, 2, 3, 4, 0, 6})}}) {
        for (int pos0 : {1536, 7680}) {
            RawWindowCache cache{ring.p, kRingHalfs * sizeof(sycl::half)};
            auto run_arm = [&](bool dpas) {
                flush();
                q.wait_and_throw();
                const auto t0 = Clock::now();
                for (int r = 0; r < 4; ++r) {
                    if (dpas) {
                        attend_window_tree_dpas(q, cache, query.p, kv.p, sinks.p, comp.p, topk.p, 512, pos0, tree, 2,
                                                scratch.p, twin.p, nullptr, MlaDpasVariant::H32_SPLIT_SLM, hf_out.p,
                                                sx_out.p, &splitk, true, tcomp.p);
                    } else {
                        attend_window_tree(q, cache, query.p, kv.p, sinks.p, comp.p, topk.p, 512, pos0, tree, 2,
                                           scratch.p, out_f.p, kTreeFuseDeropeMaxM, tcomp.p);
                    }
                }
                q.wait_and_throw();
                return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 4.0;
            };
            (void)run_arm(false);
            (void)run_arm(true);
            double a_sum = 0, b_sum = 0;
            for (int rep = 0; rep < 3; ++rep) {
                a_sum += run_arm(false);
                b_sum += run_arm(true);
                b_sum += run_arm(true);
                a_sum += run_arm(false);
            }
            const double scalar_ms = a_sum / 6.0, dpas_ms = b_sum / 6.0;
            std::printf("ABBA M=%d pos0=%d scalar_ms=%.3f dpas_packed_ms=%.3f speedup=%.3fx\n",
                        M, pos0, scalar_ms, dpas_ms, scalar_ms / dpas_ms);
        }
    }
    splitk.free(q);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || std::string(argv[1]) != "--gpu")
        throw std::runtime_error("usage: test_dsv41_w22e_ddtree_dpas_gpu --gpu");
    const sycl::device dev{sycl::gpu_selector_v};
    require_ok(dev.get_backend() == sycl::backend::ext_oneapi_level_zero &&
               dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
               "expected B70 Level Zero device");
    sycl::queue q(dev, sycl::property::queue::in_order{});
    int pos_checks = 0, node_checks = 0, packed_checks = 0;
    double min_cos = 1.0, max_diff = 0.0;
    test_pos_dev_qkv_and_rope(q, pos_checks);
    test_tree_dpas(q, node_checks, packed_checks, min_cos, max_diff);
    require_ok(min_cos >= 0.99999 && max_diff <= 2e-3, "branched DPAS vs scalar accuracy check failed");
    std::printf("GPU_W22E_DDTREE_DPAS_PASS pos_dev=%d node_0ulp=%d packed_0ulp=%d min_cos=%.6f max_diff=%.6g\n",
                pos_checks, node_checks, packed_checks, min_cos, max_diff);
    abba_tree_dpas(q);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
#endif
