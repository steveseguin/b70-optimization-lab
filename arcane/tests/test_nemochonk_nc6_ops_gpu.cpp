// Wave-NC6 Track B GPU tests for nemochonk_ops.hpp (split <30 kernels per binary):
//   -DB70_NEMOCHONK_XETILE16_ONLY: Lever 2A ExpertDown 1/2/4 SG/WG 0-ULP + cold-DRAM & warm-L2 ABBA (M=1,4,6, groups 1,3,6,12)
//   -DB70_NEMOCHONK_CORE_ONLY:     Lever 2B hc_read2_norm / hc_write_read_norm and Lever 2C fast RouteKernel 0-ULP + ABBA
// Build from arcane/ with -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt and
// -fsycl-device-code-split=per_kernel; verify .ze_info with python3 -B arcane/tests/arcane_zeinfo.py.
#if !defined(B70_NEMOCHONK_XETILE16_ONLY) && !defined(B70_NEMOCHONK_CORE_ONLY)
#define B70_NEMOCHONK_CORE_ONLY 1
#endif

#include <sycl/sycl.hpp>

#include "models/nemochonk_ops.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace nc = b70::nemochonk;

namespace {

int checks = 0, failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures <= 40) std::printf("FAIL: %s\n", what);
    }
}

double mean_of(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / double(v.empty() ? 1 : v.size());
}

[[maybe_unused]] double med_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

sycl::queue make_queue(int card) {
    sycl::device d = sycl::device(sycl::gpu_selector_v);
    // Select explicit device ordinal among Intel GPU devices when --card is given.
    std::vector<sycl::device> devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> intel;
    for (const auto& x : devs)
        if (x.get_info<sycl::info::device::vendor_id>() == 0x8086) intel.push_back(x);
    if (card >= 0 && card < int(intel.size())) d = intel[size_t(card)];
    return sycl::queue(d, sycl::property_list{sycl::property::queue::in_order{},
                                              sycl::property::queue::enable_profiling{}});
}

double ev_us(const sycl::event& e) {
    const auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto en = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return double(en - s) * 1e-3;
}

[[maybe_unused]] float fbits(uint32_t u) { return std::bit_cast<float>(u); }

} // namespace

#ifdef B70_NEMOCHONK_XETILE16_ONLY

struct FlushL2Kernel : nc::KernelBase {
    const uint32_t* src; uint32_t* sink; size_t n;
    FlushL2Kernel(const uint32_t* s, uint32_t* k, size_t words) : src(s), sink(k), n(words) {}
    void operator()(sycl::nd_item<2> it) const {
        size_t gid = it.get_global_linear_id(), gsz = it.get_global_range(0) * it.get_global_range(1);
        uint32_t acc = 0;
        for (size_t i = gid; i < n; i += gsz) acc += src[i];
        sink[gid] = acc;
    }
};

int main(int argc, char** argv) {
    int card = 0, reps = 15;
    bool skip_bench = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--card" && i + 1 < argc) card = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--skip-bench") skip_bench = true;
    }
    try {
        sycl::queue q = make_queue(card);
        std::fprintf(stderr, "[nc6_xetile] device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::mt19937 rng(20261228);
        const size_t n_slots = 16;
        std::vector<uint32_t> h_packed(n_slots * nc::kExpertDwords);
        for (auto& v : h_packed) v = rng();   // incompressible PRNG, never FlatCCS-friendly
        uint32_t* d_packed = sycl::malloc_device<uint32_t>(h_packed.size(), q);
        q.memcpy(d_packed, h_packed.data(), h_packed.size() * 4).wait();

        const int max_jobs = 12 * 6;
        std::vector<float> h_in(size_t(max_jobs) * nc::kExpertFF);
        for (auto& v : h_in) v = float(int(rng() % 20001) - 10000) * 1e-4f;
        float* d_h = sycl::malloc_device<float>(h_in.size(), q);
        q.memcpy(d_h, h_in.data(), h_in.size() * 4).wait();

        uint32_t* d_flush = sycl::malloc_device<uint32_t>(16u * 1024u * 1024u, q);
        uint32_t* d_sink = sycl::malloc_device<uint32_t>(8192, q);
        std::vector<uint32_t> flush_init(16u * 1024u * 1024u, 0xA5A5A5A5u);
        q.memcpy(d_flush, flush_init.data(), flush_init.size() * 4).wait();
        flush_init.clear();
        flush_init.shrink_to_fit();

        const size_t y_words = size_t(max_jobs) * nc::kLatent;
        std::vector<uint32_t> y_fill(y_words, 0xCDCDCDCDu);
        std::vector<float> y_ref(y_words, 0.0f), y_got(y_words, 0.0f);
        const double bytes_per_group = double(nc::kDownBytes);

        for (int M : {1, 4, 6}) {
            for (int ng : {1, 3, 6, 12}) {
                const int njobs = ng * M;
                std::vector<nc::ExpertJob> jobs(static_cast<size_t>(njobs));
                std::vector<nc::ExpertGroup> groups(static_cast<size_t>(ng));
                for (int g = 0; g < ng; ++g) {
                    groups[g] = nc::ExpertGroup{g, g * M, M};
                    for (int t = 0; t < M; ++t) {
                        const int j = g * M + t;
                        jobs[j] = nc::ExpertJob{t, g, j};   // unique out per job: race-free writes
                    }
                }
                nc::ExpertJob* d_jobs = sycl::malloc_device<nc::ExpertJob>(jobs.size(), q);
                nc::ExpertGroup* d_groups = sycl::malloc_device<nc::ExpertGroup>(groups.size(), q);
                float* d_y = sycl::malloc_device<float>(y_words, q);
                q.memcpy(d_jobs, jobs.data(), jobs.size() * sizeof(jobs[0])).wait();
                q.memcpy(d_groups, groups.data(), groups.size() * sizeof(groups[0])).wait();
                q.memset(d_y, 0, y_words * 4).wait();

                // Reference = existing 4 SG/WG (retile=false, sg_override=0 default).
                q.memcpy(d_y, y_fill.data(), y_words * 4).wait_and_throw();
                nc::launch_expert_down_xetile16(q, d_packed, d_jobs, d_groups, ng, d_h, d_y, nc::kExpertFF,
                                               nc::kLatent, M, false).wait_and_throw();
                q.memcpy(y_ref.data(), d_y, y_words * 4).wait_and_throw();
                const size_t cmp_bytes = size_t(njobs) * nc::kLatent * 4;
                for (int sg : {1, 2, 4}) {
                    q.memcpy(d_y, y_fill.data(), y_words * 4).wait_and_throw();
                    nc::launch_expert_down_xetile16(q, d_packed, d_jobs, d_groups, ng, d_h, d_y, nc::kExpertFF,
                                                   nc::kLatent, M, sg != 4, sg).wait_and_throw();
                    q.memcpy(y_got.data(), d_y, y_words * 4).wait_and_throw();
                    char msg[160];
                    std::snprintf(msg, sizeof msg, "down 0-ULP sg=%d M=%d groups=%d", sg, M, ng);
                    check(std::memcmp(y_got.data(), y_ref.data(), cmp_bytes) == 0, msg);
                }
                // retile=false must equal 4 SG; retile=true must equal selected retile SG and also be 0-ULP.
                q.memcpy(d_y, y_fill.data(), y_words * 4).wait_and_throw();
                nc::launch_expert_down_xetile16(q, d_packed, d_jobs, d_groups, ng, d_h, d_y, nc::kExpertFF,
                                               nc::kLatent, M, false, 0).wait_and_throw();
                q.memcpy(y_got.data(), d_y, y_words * 4).wait_and_throw();
                check(std::memcmp(y_got.data(), y_ref.data(), cmp_bytes) == 0, "retile=false equals 4 SG");

                // Benchmark 1 vs 2 vs 4 SG/WG: ABBA (4, sg, sg, 4) cold-DRAM and warm-L2.
                if (!skip_bench) {
                    for (int pass = 0; pass < 2; ++pass) {   // pass 0 cold, pass 1 warm
                        // Warm all variants once for warm-L2 pass.
                        for (int sg : {4, 1, 2}) {
                            nc::launch_expert_down_xetile16(q, d_packed, d_jobs, d_groups, ng, d_h, d_y, nc::kExpertFF,
                                                           nc::kLatent, M, false, sg).wait_and_throw();
                        }
                        auto one = [&](int sgw) {
                            sycl::event f, e;
                            if (pass == 0) {
                                f = q.parallel_for(sycl::nd_range<2>({4096, 1}, {64, 1}),
                                                   FlushL2Kernel(d_flush, d_sink, 16u * 1024u * 1024u));
                            }
                            (void)f;
                            e = nc::launch_expert_down_xetile16(q, d_packed, d_jobs, d_groups, ng, d_h, d_y,
                                                               nc::kExpertFF, nc::kLatent, M, false, sgw);
                            e.wait_and_throw();
                            return ev_us(e);
                        };
                        std::vector<double> c1, c2, b1, b2;
                        for (int r = 0; r < reps; ++r) {
                            b1.push_back(one(4)); c1.push_back(one(1)); c1.push_back(one(1)); b1.push_back(one(4));
                            b2.push_back(one(4)); c2.push_back(one(2)); c2.push_back(one(2)); b2.push_back(one(4));
                        }
                        double m4c = mean_of(b1), m1c = mean_of(c1), m2c = mean_of(c2);
                        double bw4 = bytes_per_group * ng / (m4c * 1e-6) * 1e-9;
                        std::printf("DOWN_%s M=%d groups=%d sg1=%.2f sg2=%.2f sg4=%.2f us speedup_vs4: sg1=%.3fx sg2=%.3fx "
                                    "bw4=%.1f GB/s med4=%.2f\n",
                                    pass == 0 ? "COLD" : "WARM", M, ng, m1c, m2c, m4c, m4c / m1c,
                                    mean_of(b2) / m2c, bw4, med_of(b2));
                    }
                }

                // Explicit check of retile=true path output.
                q.memcpy(d_y, y_fill.data(), y_words * 4).wait_and_throw();
                nc::launch_expert_down_xetile16(q, d_packed, d_jobs, d_groups, ng, d_h, d_y, nc::kExpertFF,
                                               nc::kLatent, M, true).wait_and_throw();
                q.memcpy(y_got.data(), d_y, y_words * 4).wait_and_throw();
                check(std::memcmp(y_got.data(), y_ref.data(), cmp_bytes) == 0, "retile=true 0-ULP");

                sycl::free(d_jobs, q);
                sycl::free(d_groups, q);
                sycl::free(d_y, q);
            }
        }

        // Invalid sg_override throws cleanly.
        bool threw = false;
        try {
            nc::launch_expert_down_xetile16(q, nullptr, nullptr, nullptr, 1, nullptr, nullptr, nc::kExpertFF,
                                           nc::kLatent, 1, false, 3);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "sg_override=3 rejected");

        sycl::free(d_packed, q);
        sycl::free(d_h, q);
        sycl::free(d_flush, q);
        sycl::free(d_sink, q);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        ++failures;
    }
    std::printf("NEMOCHONK_NC6_XETILE_GPU_%s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}

#else // B70_NEMOCHONK_CORE_ONLY

namespace {

struct DevF {
    sycl::queue& q; float* p; size_t n;
    DevF(sycl::queue& qq, size_t nn) : q(qq), p(sycl::malloc_device<float>(nn, qq)), n(nn) {}
    ~DevF() { sycl::free(p, q); }
    void put(const std::vector<float>& v) { q.memcpy(p, v.data(), std::min(n, v.size()) * 4).wait(); }
    std::vector<float> get(size_t count) {
        std::vector<float> h(count);
        q.memcpy(h.data(), p, count * 4).wait();
        return h;
    }
    DevF(const DevF&) = delete;
};

struct DevI {
    sycl::queue& q; int32_t* p; size_t n;
    DevI(sycl::queue& qq, size_t nn) : q(qq), p(sycl::malloc_device<int32_t>(nn, qq)), n(nn) {}
    ~DevI() { sycl::free(p, q); }
    std::vector<int32_t> get(size_t count) {
        std::vector<int32_t> h(count);
        q.memcpy(h.data(), p, count * 4).wait();
        return h;
    }
    DevI(const DevI&) = delete;
};

void fill_vals(std::vector<float>& v, int mode, std::mt19937& rng) {
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t r = rng();
        switch (mode) {
            case 0: v[i] = float(int(r % 200001) - 100000) * 1e-4f; break;
            case 1: {   // subnormals and signed zero
                const uint32_t tab[] = {0u, 0x80000000u, 1u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu, 0x00000002u, 0x33800000u};
                v[i] = fbits(tab[i % 8]);
                break;
            }
            case 2: {   // mixed finite/NaN/+-Inf (sparse non-finite)
                if (i % 977 == 13) v[i] = std::numeric_limits<float>::quiet_NaN();
                else if (i % 1231 == 17) v[i] = std::numeric_limits<float>::infinity();
                else if (i % 1553 == 29) v[i] = -std::numeric_limits<float>::infinity();
                else v[i] = float(int(r % 2001) - 1000) * 0.01f;
                break;
            }
            case 3:     // exact +-0 and ties
                v[i] = (i % 3 == 0) ? 0.0f : ((i % 3 == 1) ? -0.0f : 0.25f);
                break;
            default: v[i] = float(int(r % 1000) - 500) * 0.05f; break;
        }
    }
}

template <class F> bool throws_ia(F&& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    int card = 0;
    bool skip_bench = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--card" && i + 1 < argc) card = std::atoi(argv[++i]);
        else if (a == "--skip-bench") skip_bench = true;
    }
    try {
        sycl::queue q = make_queue(card);
        std::fprintf(stderr, "[nc6_core] device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::mt19937 rng(99173);
        const int D = nc::kEmbd;
        const float eps = nc::kRmsEps;

        DevF d_streams(q, 8 * 3 * D), d_w1(q, 3), d_n1(q, D), d_w2(q, 3), d_n2(q, D);
        DevF d_o1a(q, 8 * D), d_o2a(q, 8 * D), d_o1b(q, 8 * D), d_o2b(q, 8 * D);
        DevF d_mix(q, 9), d_ww(q, 3), d_u(q, 8 * D), d_rw(q, 3), d_fn(q, D), d_outa(q, 8 * D), d_outb(q, 8 * D);
        DevF d_sref(q, 8 * 3 * D), d_scand(q, 8 * 3 * D);

        // ---- Lever 2B: hc_read2_norm across M and edge modes ----
        for (int M : {1, 2, 3, 4, 5, 6, 8}) {
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<float> s(8 * 3 * D), w1(3), n1(D), w2(3), n2(D);
                fill_vals(s, mode == 2 ? 0 : mode, rng);   // keep streams finite in read2 norm stress below separately
                fill_vals(w1, mode, rng); fill_vals(n1, mode, rng);
                fill_vals(w2, mode, rng); fill_vals(n2, mode, rng);
                // Also inject NaN/Inf into streams for a dedicated non-finite propagation run on mode 3.
                if (mode == 3) {
                    s[0] = std::numeric_limits<float>::quiet_NaN();
                    s[D + 17] = std::numeric_limits<float>::infinity();
                    s[2 * D + 63] = -std::numeric_limits<float>::infinity();
                }
                d_streams.put(s); d_w1.put(w1); d_n1.put(n1); d_w2.put(w2); d_n2.put(n2);
                d_o1a.put(std::vector<float>(8 * D, 7.0f)); d_o2a.put(std::vector<float>(8 * D, 9.0f));
                nc::launch_hc_read_norm(q, d_streams.p, d_w1.p, d_n1.p, d_o1a.p, M, D, eps);
                nc::launch_hc_read_norm(q, d_streams.p, d_w2.p, d_n2.p, d_o2a.p, M, D, eps);
                nc::launch_hc_read2_norm(q, d_streams.p, d_w1.p, d_n1.p, d_o1b.p, d_w2.p, d_n2.p, d_o2b.p, M, D, eps);
                q.wait_and_throw();
                auto a1 = d_o1a.get(size_t(M) * D), b1 = d_o1b.get(size_t(M) * D);
                auto a2 = d_o2a.get(size_t(M) * D), b2 = d_o2b.get(size_t(M) * D);
                char m[160];
                std::snprintf(m, sizeof m, "hc_read2_norm out1 memcmp M=%d mode=%d", M, mode);
                check(std::memcmp(a1.data(), b1.data(), a1.size() * 4) == 0, m);
                std::snprintf(m, sizeof m, "hc_read2_norm out2 memcmp M=%d mode=%d", M, mode);
                check(std::memcmp(a2.data(), b2.data(), a2.size() * 4) == 0, m);
            }
        }

        // ---- Lever 2B: hc_write_read_norm across M and edge modes (incl. u==streams aliasing) ----
        for (int M : {1, 2, 3, 4, 5, 6, 8}) {
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<float> s(8 * 3 * D), mix(9), ww(3), u(8 * D), rw(3), fn(D);
                fill_vals(s, mode == 2 ? 0 : mode, rng);
                fill_vals(mix, mode == 2 ? 0 : mode, rng);
                fill_vals(ww, mode == 2 ? 0 : mode, rng);
                fill_vals(u, mode, rng);
                fill_vals(rw, mode, rng); fill_vals(fn, mode, rng);
                if (mode == 2) {
                    s[3] = std::numeric_limits<float>::quiet_NaN();
                    mix[4] = std::numeric_limits<float>::infinity();
                }
                d_mix.put(mix); d_ww.put(ww); d_rw.put(rw); d_fn.put(fn);
                d_sref.put(s); d_scand.put(s); d_u.put(u);
                nc::launch_hc_write(q, d_sref.p, d_mix.p, d_ww.p, d_u.p, M, D);
                nc::launch_hc_read_norm(q, d_sref.p, d_rw.p, d_fn.p, d_outa.p, M, D, eps);
                nc::launch_hc_write_read_norm(q, d_scand.p, d_mix.p, d_ww.p, d_u.p, d_rw.p, d_fn.p, d_outb.p,
                                              M, D, eps);
                q.wait_and_throw();
                auto sr = d_sref.get(size_t(M) * 3 * D), sc = d_scand.get(size_t(M) * 3 * D);
                auto oa = d_outa.get(size_t(M) * D), ob = d_outb.get(size_t(M) * D);
                char m[180];
                std::snprintf(m, sizeof m, "hc_write streams memcmp M=%d mode=%d", M, mode);
                check(std::memcmp(sr.data(), sc.data(), sr.size() * 4) == 0, m);
                std::snprintf(m, sizeof m, "hc_write_read_norm out memcmp M=%d mode=%d", M, mode);
                check(std::memcmp(oa.data(), ob.data(), oa.size() * 4) == 0, m);
            }
        }
        // ---- Argument guard tests: invalid sizes, null pointers, and conflicting overlaps throw invalid_argument ----
        check(throws_ia([&] { nc::launch_hc_read2_norm(q, d_streams.p, d_w1.p, d_n1.p, d_o1b.p, d_w2.p, d_n2.p, d_o2b.p, 0, D, eps); }),
              "hc_read2_norm M=0 rejected");
        check(throws_ia([&] { nc::launch_hc_read2_norm(q, d_streams.p, d_w1.p, d_n1.p, d_o1b.p, d_w2.p, d_n2.p, d_o2b.p, 2, 0, eps); }),
              "hc_read2_norm E=0 rejected");
        check(throws_ia([&] { nc::launch_hc_write_read_norm(q, d_scand.p, d_mix.p, d_ww.p, d_u.p, d_rw.p, d_fn.p, d_outb.p, 0, D, eps); }),
              "hc_write_read_norm M=0 rejected");
        check(throws_ia([&] { nc::launch_hc_write_read_norm(q, d_scand.p, d_mix.p, d_ww.p, d_u.p, d_rw.p, d_fn.p, d_outb.p, 2, 0, eps); }),
              "hc_write_read_norm E=0 rejected");

        // Null pointers in each position of launch_hc_read2_norm (M=2, E=D).
        {
            const float* s = d_streams.p; const float* a = d_w1.p; const float* n1 = d_n1.p;
            const float* b = d_w2.p; const float* n2 = d_n2.p;
            float* o1 = d_o1b.p; float* o2 = d_o2b.p;
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, nullptr, a, n1, o1, b, n2, o2, 2, D, eps); }), "read2 null streams");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, nullptr, n1, o1, b, n2, o2, 2, D, eps); }), "read2 null w1");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, nullptr, o1, b, n2, o2, 2, D, eps); }), "read2 null norm1");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, nullptr, b, n2, o2, 2, D, eps); }), "read2 null out1");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, o1, nullptr, n2, o2, 2, D, eps); }), "read2 null w2");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, o1, b, nullptr, o2, 2, D, eps); }), "read2 null norm2");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, o1, b, n2, nullptr, 2, D, eps); }), "read2 null out2");
            // out1 or out2 overlapping streams (exact and partial offsets) rejected.
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, d_streams.p, b, n2, o2, 2, D, eps); }), "read2 out1==streams rejected");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, o1, b, n2, d_streams.p, 2, D, eps); }), "read2 out2==streams rejected");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, d_streams.p + D, b, n2, o2, 2, D, eps); }), "read2 out1=streams+D rejected");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, o1, b, n2, d_streams.p + D, 2, D, eps); }), "read2 out2=streams+D rejected");
            // out1/out2 overlap each other or weights/norms rejected.
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, o1, b, n2, o1, 2, D, eps); }), "read2 out1==out2 rejected");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, o1, b, n2, o1 + 1, 2, D, eps); }), "read2 out1/out2 partial overlap rejected");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, const_cast<float*>(a), b, n2, o2, 2, D, eps); }), "read2 out1 overlaps w1 rejected");
            check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, a, n1, o1, b, n2, const_cast<float*>(n2), 2, D, eps); }), "read2 out2 overlaps norm2 rejected");
        }

        // Null pointers in each position of launch_hc_write_read_norm and conflicting u/out/streams overlaps.
        {
            float* s = d_scand.p; const float* mx = d_mix.p; const float* ww = d_ww.p; const float* up = d_u.p;
            const float* rw = d_rw.p; const float* fn = d_fn.p; float* o = d_outb.p;
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, nullptr, mx, ww, up, rw, fn, o, 2, D, eps); }), "w_r null streams");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, nullptr, ww, up, rw, fn, o, 2, D, eps); }), "w_r null mix");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, nullptr, up, rw, fn, o, 2, D, eps); }), "w_r null write_w");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, nullptr, rw, fn, o, 2, D, eps); }), "w_r null u");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, nullptr, fn, o, 2, D, eps); }), "w_r null read_w");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, rw, nullptr, o, 2, D, eps); }), "w_r null ffn_norm");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, rw, fn, nullptr, 2, D, eps); }), "w_r null out");
            // u overlapping streams (u == streams and partial shifts) rejected for M=1 and M>=2 (pitch E vs 3*E).
            for (int m_t : {1, 2, 6}) {
                check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, s, rw, fn, o, m_t, D, eps); }), "w_r u==streams rejected");
                check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, s + D, rw, fn, o, m_t, D, eps); }), "w_r u=streams+D rejected");
                check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, s + 1, rw, fn, o, m_t, D, eps); }), "w_r u=streams+1 rejected");
            }
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, rw, fn, s, 1, D, eps); }), "w_r out==streams rejected");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, rw, fn, s + 2 * D, 2, D, eps); }), "w_r out partial streams overlap rejected");
            // Partial u/out overlap is rejected (only exact u == out is allowed).
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, o + 1, rw, fn, o, 2, D, eps); }), "w_r u=out+1 partial overlap rejected");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, o, rw, fn, o + 1, 2, D, eps); }), "w_r out=u+1 partial overlap rejected");
            // out overlapping mix/write_w/read_w/ffn_norm rejected.
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, rw, fn, const_cast<float*>(mx), 2, D, eps); }), "w_r out overlaps mix rejected");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, rw, fn, const_cast<float*>(ww), 2, D, eps); }), "w_r out overlaps write_w rejected");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, rw, fn, const_cast<float*>(rw), 2, D, eps); }), "w_r out overlaps read_w rejected");
            check(throws_ia([&] { nc::launch_hc_write_read_norm(q, s, mx, ww, up, rw, fn, const_cast<float*>(fn), 2, D, eps); }), "w_r out overlaps ffn_norm rejected");
        }

        // Benign aliasing out == u (both row pitch E) works in unfused and fused kernels, 0-ULP.
        for (int M : {1, 4, 6, 8}) {
            std::vector<float> s(8 * 3 * D, 0.05f), u(8 * D, 0.03f);
            d_streams.put(s); d_sref.put(s); d_scand.put(s);
            DevF d_ua(q, 8 * D), d_ub(q, 8 * D);
            d_ua.put(u); d_ub.put(u);
            nc::launch_hc_write(q, d_sref.p, d_mix.p, d_ww.p, d_ua.p, M, D);
            nc::launch_hc_read_norm(q, d_sref.p, d_rw.p, d_fn.p, d_ua.p, M, D, eps);
            nc::launch_hc_write_read_norm(q, d_scand.p, d_mix.p, d_ww.p, d_ub.p, d_rw.p, d_fn.p, d_ub.p, M, D, eps);
            q.wait_and_throw();
            check(std::memcmp(d_ua.get(size_t(M) * D).data(), d_ub.get(size_t(M) * D).data(),
                              size_t(M) * D * 4) == 0, "hc_write_read_norm out==u alias 0-ULP");
        }

        // Non-multiple-of-64 E parity (E = 1, 63, 65, 127) for hc_read2_norm and hc_write_read_norm, plus u==out alias.
        for (int E : {1, 63, 65, 127}) {
            for (int M : {1, 2, 4, 6}) {
                for (int mode = 0; mode < 4; ++mode) {
                    std::vector<float> s(size_t(8) * 3 * E), w1(3), n1(E), w2(3), n2(E), u(size_t(M) * E);
                    fill_vals(s, mode == 2 ? 0 : mode, rng);
                    fill_vals(w1, mode, rng); fill_vals(n1, mode, rng);
                    fill_vals(w2, mode, rng); fill_vals(n2, mode, rng);
                    fill_vals(u, mode, rng);
                    d_streams.put(s); d_w1.put(w1); d_n1.put(n1); d_w2.put(w2); d_n2.put(n2);
                    nc::launch_hc_read_norm(q, d_streams.p, d_w1.p, d_n1.p, d_o1a.p, M, E, eps);
                    nc::launch_hc_read_norm(q, d_streams.p, d_w2.p, d_n2.p, d_o2a.p, M, E, eps);
                    nc::launch_hc_read2_norm(q, d_streams.p, d_w1.p, d_n1.p, d_o1b.p, d_w2.p, d_n2.p, d_o2b.p, M, E, eps);
                    q.wait_and_throw();
                    auto a1 = d_o1a.get(size_t(M) * E), b1 = d_o1b.get(size_t(M) * E);
                    auto a2 = d_o2a.get(size_t(M) * E), b2 = d_o2b.get(size_t(M) * E);
                    char m[160];
                    std::snprintf(m, sizeof m, "hc_read2_norm E=%d out1 M=%d mode=%d 0-ULP", E, M, mode);
                    check(std::memcmp(a1.data(), b1.data(), a1.size() * 4) == 0, m);
                    std::snprintf(m, sizeof m, "hc_read2_norm E=%d out2 M=%d mode=%d 0-ULP", E, M, mode);
                    check(std::memcmp(a2.data(), b2.data(), a2.size() * 4) == 0, m);

                    std::vector<float> mix(9), ww(3), rw(3), fn(E);
                    fill_vals(mix, mode == 2 ? 0 : mode, rng);
                    fill_vals(ww, mode, rng); fill_vals(rw, mode, rng); fill_vals(fn, mode, rng);
                    d_mix.put(mix); d_ww.put(ww); d_rw.put(rw); d_fn.put(fn); d_u.put(u);
                    d_sref.put(s); d_scand.put(s);
                    nc::launch_hc_write(q, d_sref.p, d_mix.p, d_ww.p, d_u.p, M, E);
                    nc::launch_hc_read_norm(q, d_sref.p, d_rw.p, d_fn.p, d_outa.p, M, E, eps);
                    nc::launch_hc_write_read_norm(q, d_scand.p, d_mix.p, d_ww.p, d_u.p, d_rw.p, d_fn.p, d_outb.p, M, E, eps);
                    q.wait_and_throw();
                    auto sr = d_sref.get(size_t(M) * 3 * E), sc = d_scand.get(size_t(M) * 3 * E);
                    auto oa = d_outa.get(size_t(M) * E), ob = d_outb.get(size_t(M) * E);
                    std::snprintf(m, sizeof m, "hc_write_read_norm E=%d streams M=%d mode=%d 0-ULP", E, M, mode);
                    check(std::memcmp(sr.data(), sc.data(), sr.size() * 4) == 0, m);
                    std::snprintf(m, sizeof m, "hc_write_read_norm E=%d out M=%d mode=%d 0-ULP", E, M, mode);
                    check(std::memcmp(oa.data(), ob.data(), oa.size() * 4) == 0, m);
                }
                // Exact u == out aliasing at non-multiple-of-64 E vs unfused reference.
                {
                    std::vector<float> s(size_t(8) * 3 * E, 0.017f), uu(size_t(M) * E, -0.031f);
                    d_sref.put(s); d_scand.put(s);
                    DevF d_ua(q, size_t(M) * E), d_ub(q, size_t(M) * E);
                    d_ua.put(uu); d_ub.put(uu);
                    nc::launch_hc_write(q, d_sref.p, d_mix.p, d_ww.p, d_ua.p, M, E);
                    nc::launch_hc_read_norm(q, d_sref.p, d_rw.p, d_fn.p, d_ua.p, M, E, eps);
                    nc::launch_hc_write_read_norm(q, d_scand.p, d_mix.p, d_ww.p, d_ub.p, d_rw.p, d_fn.p, d_ub.p, M, E, eps);
                    q.wait_and_throw();
                    auto ua = d_ua.get(size_t(M) * E), ub = d_ub.get(size_t(M) * E);
                    char m[160];
                    std::snprintf(m, sizeof m, "hc_write_read_norm u==out E=%d M=%d 0-ULP", E, M);
                    check(std::memcmp(ua.data(), ub.data(), ua.size() * 4) == 0, m);
                }
            }
        }
        q.wait_and_throw();
        // ---- Lever 2C: FastRouteKernel exact parity vs original RouteKernel ----
        DevF d_l(q, 8 * nc::kExperts), d_b(q, nc::kExperts), d_wa(q, 8 * 10), d_wb(q, 8 * 10);
        DevI d_ia(q, 8 * 10), d_ib(q, 8 * 10);
        nc::ExpertGroup* d_ga = sycl::malloc_device<nc::ExpertGroup>(8 * 10, q);
        nc::ExpertGroup* d_gb = sycl::malloc_device<nc::ExpertGroup>(8 * 10, q);

        for (int M : {1, 2, 3, 4, 5, 6, 8}) {
            for (int tc = 0; tc < 10; ++tc) {
                std::vector<float> l(size_t(M) * nc::kExperts), b(nc::kExperts);
                for (size_t i = 0; i < b.size(); ++i) b[i] = float(int(rng() % 2001) - 1000) * 1e-4f;
                for (size_t i = 0; i < l.size(); ++i) l[i] = float(int(rng() % 4001) - 2000) * 0.05f;
                if (tc == 1) { for (auto& v : l) v = 0.5f; for (auto& v : b) v = 0.25f; }   // 512-way exact tie
                if (tc == 2) { for (size_t i = 0; i < l.size(); ++i) l[i] = (i % 2) ? -0.0f : 0.0f; for (auto& v : b) v = 0.0f; }
                if (tc == 3) {   // subnormal logits & bias, all near-equal sigmoid
                    for (size_t i = 0; i < l.size(); ++i) l[i] = fbits((i % 4 == 0) ? 0x80000001u : ((i % 3) ? 1u : 0u));
                    for (size_t i = 0; i < b.size(); ++i) b[i] = fbits((i % 2) ? 0x80000001u : 0x00000001u);
                }
                if (tc == 4) { for (size_t i = 0; i < l.size(); ++i) l[i] = float(i % 3); }   // small integer tie groups
                if (tc == 5) {   // NaN logits (non-finite p -> bad row)
                    for (int m = 0; m < M; ++m) { l[size_t(m) * 512 + 0] = std::numeric_limits<float>::quiet_NaN();
                        l[size_t(m) * 512 + 63] = std::numeric_limits<float>::quiet_NaN();
                        l[size_t(m) * 512 + 511] = -std::numeric_limits<float>::quiet_NaN(); }
                }
                if (tc == 6) {   // +-Inf logits: p is 1.0 or 0.0 (finite!), so rows are ranked unless bias non-finite
                    for (int m = 0; m < M; ++m) { l[size_t(m) * 512 + 5] = std::numeric_limits<float>::infinity();
                        l[size_t(m) * 512 + 7] = -std::numeric_limits<float>::infinity(); }
                }
                if (tc == 7) { b[17] = std::numeric_limits<float>::infinity(); b[200] = std::numeric_limits<float>::quiet_NaN(); }
                if (tc == 8) {   // only a few distinct finite bias values -> many ties on sel
                    for (size_t i = 0; i < b.size(); ++i) b[i] = float(int(i % 5)) * 0.1f;
                    for (auto& v : l) v = -0.0f;
                }
                if (tc == 9) {   // sigmoid underflow / subnormal p and sum < 1e-12 clamp
                    for (size_t i = 0; i < l.size(); ++i) l[i] = (i % 7 == 0) ? -95.0f : -105.0f;
                }
                d_l.put(l); d_b.put(b);
                for (int use_groups = 0; use_groups < 2; ++use_groups) {
                    nc::ExpertGroup* ga = use_groups ? d_ga : nullptr;
                    nc::ExpertGroup* gb = use_groups ? d_gb : nullptr;
                    const int32_t pat[80] = {};
                    q.memcpy(d_ia.p, pat, sizeof pat).wait();
                    q.memcpy(d_ib.p, pat, sizeof pat).wait();
                    nc::launch_route(q, d_l.p, d_b.p, d_ia.p, d_wa.p, M, ga, false).wait_and_throw();
                    nc::launch_route(q, d_l.p, d_b.p, d_ib.p, d_wb.p, M, gb, true).wait_and_throw();
                    auto ia = d_ia.get(size_t(M) * 10), ib = d_ib.get(size_t(M) * 10);
                    auto wa = d_wa.get(size_t(M) * 10), wb = d_wb.get(size_t(M) * 10);
                    char m[180];
                    std::snprintf(m, sizeof m, "fast_route ids M=%d tc=%d groups=%d", M, tc, use_groups);
                    check(std::memcmp(ia.data(), ib.data(), ia.size() * 4) == 0, m);
                    std::snprintf(m, sizeof m, "fast_route wts M=%d tc=%d groups=%d", M, tc, use_groups);
                    check(std::memcmp(wa.data(), wb.data(), wa.size() * 4) == 0, m);
                    if (use_groups) {
                        std::vector<nc::ExpertGroup> ga_h(size_t(M) * 10), gb_h(size_t(M) * 10);
                        q.memcpy(ga_h.data(), d_ga, ga_h.size() * sizeof(nc::ExpertGroup)).wait();
                        q.memcpy(gb_h.data(), d_gb, gb_h.size() * sizeof(nc::ExpertGroup)).wait();
                        std::snprintf(m, sizeof m, "fast_route groups memcmp M=%d tc=%d", M, tc);
                        check(std::memcmp(ga_h.data(), gb_h.data(), ga_h.size() * sizeof(nc::ExpertGroup)) == 0, m);
                    }
                    // Cross-check ids against scalar reference on finite cases (tc != 5 and != 7).
                    if (!use_groups && tc != 5 && tc != 7) {
                        std::vector<int32_t> ri(size_t(M) * 10);
                        std::vector<float> rw(size_t(M) * 10);
                        nc::ref::route(l.data(), b.data(), ri.data(), rw.data(), M);
                        check(std::memcmp(ri.data(), ia.data(), ri.size() * 4) == 0, "ref::route ids parity");
                    }
                }
            }
        }
        sycl::free(d_ga, q); sycl::free(d_gb, q);

        if (!skip_bench) {
            // GPU event timing of fused vs unfused hc and original vs fast route at M=1,4,6 (28 layer-equivalents).
            std::vector<float> s(8 * 3 * D, 0.02f), u(8 * D, 0.01f);
            d_streams.put(s); d_u.put(u);
            for (int M : {1, 4, 6}) {
                auto batch_us = [&](const std::function<void(std::vector<sycl::event>&)>& submit) {
                    std::vector<sycl::event> evs;
                    submit(evs);
                    q.wait_and_throw();
                    double tot = 0;
                    for (const auto& e : evs) tot += ev_us(e);
                    return tot;
                };
                // Genuine per-repetition ABBA (U F F U); write_read resets each arm to identical initial streams.
                std::vector<double> r_u, r_f, w_u, w_f;
                const int reps_hc = 25;
                for (int rep = 0; rep < reps_hc; ++rep) {
                    for (int k = 0; k < 4; ++k) {
                        const bool fused = (k == 1 || k == 2);
                        const double t = batch_us([&](std::vector<sycl::event>& ev) {
                            for (int l = 0; l < 28; ++l) {
                                if (fused)
                                    ev.push_back(nc::launch_hc_read2_norm(q, d_streams.p, d_w1.p, d_n1.p, d_o1b.p,
                                                                          d_w2.p, d_n2.p, d_o2b.p, M, D, eps));
                                else {
                                    ev.push_back(nc::launch_hc_read_norm(q, d_streams.p, d_w1.p, d_n1.p, d_o1a.p, M, D, eps));
                                    ev.push_back(nc::launch_hc_read_norm(q, d_streams.p, d_w2.p, d_n2.p, d_o2a.p, M, D, eps));
                                }
                            }
                        });
                        if (fused) r_f.push_back(t); else r_u.push_back(t);
                    }
                    for (int k = 0; k < 4; ++k) {
                        const bool fused = (k == 1 || k == 2);
                        if (fused) d_scand.put(s); else d_sref.put(s);
                        const double t = batch_us([&](std::vector<sycl::event>& ev) {
                            for (int l = 0; l < 28; ++l) {
                                if (fused)
                                    ev.push_back(nc::launch_hc_write_read_norm(q, d_scand.p, d_mix.p, d_ww.p, d_u.p,
                                                                               d_rw.p, d_fn.p, d_outb.p, M, D, eps));
                                else {
                                    ev.push_back(nc::launch_hc_write(q, d_sref.p, d_mix.p, d_ww.p, d_u.p, M, D));
                                    ev.push_back(nc::launch_hc_read_norm(q, d_sref.p, d_rw.p, d_fn.p, d_outa.p, M, D, eps));
                                }
                            }
                        });
                        if (fused) w_f.push_back(t); else w_u.push_back(t);
                    }
                }
                const double r2 = mean_of(r_f), ru = mean_of(r_u), wrr = mean_of(w_f), wru = mean_of(w_u);
                std::printf("HC_ABBA M=%d read2 unfused=%.2f fused=%.2f us (%.2fx) | write_read unfused=%.2f fused=%.2f us "
                            "(%.2fx)\n", M, ru, r2, ru / r2, wru, wrr, wru / wrr);

                // (deterministic pseudo-random logits for timing)
                std::vector<float> hl(size_t(M) * nc::kExperts);
                for (size_t i = 0; i < hl.size(); ++i) hl[i] = float(int((i * 2654435761u) % 2000) - 1000) * 0.02f;
                d_l.put(hl);
                double t_orig = 0, t_fast = 0;
                for (int half = 0; half < 2; ++half) {
                    for (int side = 0; side < 2; ++side) {
                        bool fast = (half == 0) ? (side == 1) : (side == 0);
                        std::vector<double> v;
                        for (int it = 0; it < 25; ++it) {
                            std::vector<sycl::event> evs;
                            evs.reserve(28);
                            for (int l = 0; l < 28; ++l)
                                evs.push_back(nc::launch_route(q, d_l.p, d_b.p, d_ia.p, d_wa.p, M, nullptr, fast));
                            q.wait_and_throw();
                            double s_us = 0;
                            for (const auto& e : evs) s_us += ev_us(e);
                            v.push_back(s_us);
                        }
                        double avg = mean_of(v);
                        if (fast) t_fast += avg / 2; else t_orig += avg / 2;
                    }
                }
                std::printf("ROUTE_NC6_ABBA M=%d 28x orig=%.4f ms (%.2f us/lnch) fast=%.4f ms (%.2f us/lnch) speedup=%.2fx "
                            "saving_per_28=%.4f ms\n", M, t_orig / 1000.0, t_orig / 28.0, t_fast / 1000.0, t_fast / 28.0,
                            t_orig / t_fast, (t_orig - t_fast) / 1000.0);
            }
        }

    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        ++failures;
    }
    std::printf("NEMOCHONK_NC6_CORE_GPU_%s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
#endif
