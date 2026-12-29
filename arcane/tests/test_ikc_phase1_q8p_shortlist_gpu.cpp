// SPDX-License-Identifier: MIT-0
// IKC Phase 1 (Wave-72) Track 1B: Q8_0_P DPAS dual-contract test after Track 1A's ProfEmitFn split.
// Requires Track 1A's runtime/prof_hook.hpp (b70::ProfEmitFn = sycl::event(*)(sycl::event)) and trailing
// `ProfEmitFn emit = nullptr` on BOTH launch_q8p_dpas_m8 overloads in dpas/xe2_q8p_dpas_m8.hpp.
//
// Exercises:
//   (a) weight_rows overload (physical scale plane at W + weight_rows*K, NOT N*K!) with N < weight_rows
//       (weight_rows=1024, N=256, K=512, M in {1,4,8}, plus M=12 for a 2-slice launch), 0-ULP vs CPU ref,
//       plus a negative control proving a wrong N*K scale offset does NOT match.
//   (b) geometry_rows overload (reduction geometry selector + out_ev return), 0-ULP vs CPU ref.
//   Both run with emit = nullptr and with a counting ProfEmitFn callback, asserting callback count equals
//   expected slice launches (ceil(M/8)), > 0 when M >= 1, and bit-identical outputs across both modes.
//
// Inputs are exact dyadic values (integer X in [-16,16] and power-of-two FP16 scales) so every partial
// dot-product sum is exact in FP32 and 0-ULP parity holds independent of reduction tree / WG_K.
//
// Standalone build (AOT B70 / bmg-g31, from repo root, AFTER Track 1A lands):
//   icpx -std=c++20 -O2 -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Wno-pass-failed \
//     -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels \
//     arcane/tests/test_ikc_phase1_q8p_shortlist_gpu.cpp -o /tmp/test_ikc_phase1_q8p_shortlist_gpu -ldl -pthread
//
// Run (example on Card 4; --device defaults to 0):
//   /tmp/test_ikc_phase1_q8p_shortlist_gpu --device 4 --json /tmp/ikc1/q8p_shortlist.json

#include <sycl/sycl.hpp>
#include "runtime/prof_hook.hpp"
#include "dpas/xe2_q8p_dpas_m8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <locale>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_emit_calls = 0;

// RAII USM device buffer. Every destructor path drains the owning queue BEFORE sycl::free
// so in-flight device work can never touch freed memory or host vectors on unwind.
class Usm {
public:
    Usm(sycl::queue& q, size_t bytes)
        : ctx_(q.get_context()), q_(&q), bytes_(bytes) {
        p_ = sycl::malloc_device(bytes ? bytes : 64, q.get_device(), ctx_);
        if (!p_) throw std::bad_alloc();
    }
    Usm(const Usm&) = delete;
    Usm& operator=(const Usm&) = delete;
    Usm(Usm&& o) noexcept : ctx_(o.ctx_), q_(o.q_), p_(o.p_), bytes_(o.bytes_) {
        o.p_ = nullptr;
        o.bytes_ = 0;
    }
    Usm& operator=(Usm&& o) noexcept {
        if (this != &o) {
            reset();
            ctx_ = o.ctx_;
            q_ = o.q_;
            p_ = o.p_;
            bytes_ = o.bytes_;
            o.p_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }
    ~Usm() { reset(); }

    void reset() noexcept {
        if (q_) {
            try { q_->wait(); } catch (...) {}
        }
        if (p_) {
            try { sycl::free(p_, ctx_); } catch (...) {}
            p_ = nullptr;
        }
        bytes_ = 0;
    }

    template <typename T> T* as() const { return static_cast<T*>(p_); }

private:
    sycl::context ctx_{};
    sycl::queue* q_ = nullptr;
    void* p_ = nullptr;
    size_t bytes_ = 0;
};

// Declared AFTER `q` and BEFORE USM buffers: on scope exit (normal or exception) it drains `q`
// after local USM buffers have freed and before `q` itself unwinds.
class QueueDrainGuard {
public:
    explicit QueueDrainGuard(sycl::queue& q) noexcept : q_(q) {}
    QueueDrainGuard(const QueueDrainGuard&) = delete;
    QueueDrainGuard& operator=(const QueueDrainGuard&) = delete;
    ~QueueDrainGuard() {
        try { q_.wait(); } catch (...) {}
    }
private:
    sycl::queue& q_;
};

// Non-capturing counting ProfEmitFn callback (sycl::event(*)(sycl::event)).
sycl::event counting_prof_emit(sycl::event ev) {
    ++g_emit_calls;
    return ev;
}

uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

void wr_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (static_cast<unsigned char>(c) < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

struct Q8pBuffers {
    int weight_rows = 0;
    int N = 0;
    int K = 0;
    int M = 0;
    std::vector<uint8_t> w;   // [weight_rows * K] int8 qs, then [weight_rows * K/32] FP16 scales
    std::vector<float> x;     // [M * K] exact integers (exact in FP16 too)
    std::vector<float> bias;  // [N] exact dyadic values (used when use_bias)
    std::vector<float> init_y;// [M * N] exact dyadic initial Y (used when add_to_y)
    bool use_bias = false;
    bool add_to_y = false;
};

Q8pBuffers make_buffers(int weight_rows, int N, int K, int M, uint64_t seed, bool use_bias, bool add_to_y) {
    Q8pBuffers b;
    b.weight_rows = weight_rows;
    b.N = N;
    b.K = K;
    b.M = M;
    b.use_bias = use_bias;
    b.add_to_y = add_to_y;
    b.w.resize(static_cast<size_t>(weight_rows) * K + static_cast<size_t>(weight_rows) * (K / 32) * 2u);
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < static_cast<size_t>(weight_rows) * K; ++i) {
        b.w[i] = static_cast<uint8_t>(static_cast<int>(rng() % 127u) - 63); // int8 in [-63, 63]
    }
    // Fill ALL weight_rows scale rows with exact power-of-two scales (+/- 2^-6, 2^-5, 2^-4).
    const uint16_t scales_half[6] = {0x2400u, 0x2800u, 0x2C00u, 0xA400u, 0xA800u, 0xAC00u};
    uint8_t* sp = b.w.data() + static_cast<size_t>(weight_rows) * K;
    for (int r = 0; r < weight_rows; ++r) {
        for (int blk = 0; blk < K / 32; ++blk) {
            wr_u16(sp + static_cast<size_t>(r) * (K / 16) + static_cast<size_t>(blk) * 2u,
                   scales_half[rng() % 6u]);
        }
    }
    b.x.resize(static_cast<size_t>(M) * K);
    for (float& v : b.x) v = static_cast<float>(static_cast<int>(rng() % 33u) - 16);
    if (use_bias) {
        b.bias.resize(N);
        for (float& v : b.bias) v = static_cast<float>(static_cast<int>(rng() % 33u) - 16) * 0.015625f;
    }
    if (add_to_y) {
        b.init_y.resize(static_cast<size_t>(M) * N);
        for (float& v : b.init_y) v = static_cast<float>(static_cast<int>(rng() % 65u) - 32) * 0.015625f;
    }
    return b;
}

// Exact CPU reference for planar Q8_0_P. scale_offset_rows selects the physical scale row count:
// weight_rows for the true layout, N for the wrong-N*K negative control.
std::vector<float> cpu_ref_q8p(const Q8pBuffers& b, int scale_offset_rows) {
    const size_t scale_byte_off = static_cast<size_t>(scale_offset_rows) * static_cast<size_t>(b.K);
    const uint8_t* scales_base = b.w.data() + scale_byte_off;
    std::vector<float> ref(static_cast<size_t>(b.M * b.N), 0.0f);
    for (int m = 0; m < b.M; ++m) {
        for (int n = 0; n < b.N; ++n) {
            double acc = 0.0;
            const float* xp = b.x.data() + static_cast<size_t>(m) * b.K;
            const uint8_t* qr = b.w.data() + static_cast<size_t>(n) * b.K;
            const uint8_t* sr = scales_base + static_cast<size_t>(n) * (b.K / 16);
            for (int blk = 0; blk < b.K / 32; ++blk) {
                const float d = b70::f16_bits_to_f32(rd_u16(sr + static_cast<size_t>(blk) * 2u));
                int isum = 0;
                for (int j = 0; j < 32; ++j) {
                    const int qv = static_cast<int>(static_cast<int8_t>(qr[static_cast<size_t>(blk) * 32 + j]));
                    const int xv = static_cast<int>(xp[static_cast<size_t>(blk) * 32 + j]);
                    isum += qv * xv;
                }
                acc += static_cast<double>(d) * static_cast<double>(isum);
            }
            if (b.use_bias) acc += static_cast<double>(b.bias[static_cast<size_t>(n)]);
            if (b.add_to_y) acc += static_cast<double>(b.init_y[static_cast<size_t>(m) * b.N + n]);
            ref[static_cast<size_t>(m) * b.N + n] = static_cast<float>(acc);
        }
    }
    return ref;
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct CaseReport {
    const char* contract = "";
    const char* overload = "";
    int weight_rows = 0;        // physical rows allocated in W (unmasked fixture value)
    int scale_offset_rows = 0;  // physical scale row offset used by kernel + reference
    int geometry_rows = 0;      // geometry selector for geometry_rows overload (0 for shortlist)
    int N = 0, K = 0, M = 0;
    bool use_bias = false, add_to_y = false;
    bool emit_null = false;
    bool ok_launch = false;
    bool fixture_weight_rows_matches_N = true;
    long long callback_calls = 0;
    long long expected_launches = 0;
    bool bit_exact_vs_ref = false;
    bool bit_identical_to_peer = false;
    bool wrong_offset_distinct = false;
    double max_abs_err = 0.0;
    bool pass = false;
};

void run_pair_case(
    sycl::queue& q, int which_overload, int weight_rows, int geometry_rows, int N, int K, int M,
    uint64_t seed, bool use_bias, bool add_to_y, std::vector<CaseReport>& out_cases)
{
    QueueDrainGuard drain(q);
    // The geometry_rows overload places its physical scale plane at W + N*K and uses
    // geometry_rows only as a reduction-geometry selector. Its fixture must therefore
    // allocate weight_rows == N physical rows so scale plane size is N*K/32*2 bytes.
    if (which_overload == 1) {
        if (weight_rows != N) {
            throw std::invalid_argument("geometry fixture requires weight_rows == N (physical scale plane at W + N*K)");
        }
        if (geometry_rows < N) {
            throw std::invalid_argument("geometry fixture requires geometry_rows >= N");
        }
    }

    const int scale_offset_rows = (which_overload == 1) ? N : weight_rows;
    Q8pBuffers b = make_buffers(weight_rows, N, K, M, seed, use_bias, add_to_y);
    const std::vector<float> ref = cpu_ref_q8p(b, scale_offset_rows);
    const std::vector<float> wrong_ref = cpu_ref_q8p(b, N); // wrong N*K scale offset control

    std::vector<float> outs[2];
    Usm uW(q, b.w.size());
    Usm uX(q, b.x.size() * sizeof(float));
    Usm uY(q, static_cast<size_t>(M) * N * sizeof(float));
    Usm uBias(q, b.bias.empty() ? 1u : b.bias.size() * sizeof(float));
    uint8_t* dW = uW.as<uint8_t>();
    float* dX = uX.as<float>();
    float* dY = uY.as<float>();
    float* dBias = b.bias.empty() ? nullptr : uBias.as<float>();

    const size_t case_base = out_cases.size();
    for (int mode = 0; mode < 2; ++mode) {
        const bool use_null = (mode == 0);
        g_emit_calls = 0;
        q.memcpy(dW, b.w.data(), b.w.size()).wait_and_throw();
        q.memcpy(dX, b.x.data(), b.x.size() * sizeof(float)).wait_and_throw();
        if (dBias) q.memcpy(dBias, b.bias.data(), b.bias.size() * sizeof(float)).wait_and_throw();
        // Poison Y (or init_y for add_to_y cases).
        std::vector<float> y0(static_cast<size_t>(M) * N);
        for (size_t i = 0; i < y0.size(); ++i) y0[i] = b.add_to_y ? b.init_y[i] : -123456.0f;
        q.memcpy(dY, y0.data(), y0.size() * sizeof(float)).wait_and_throw();

        const int expected_launches = (M + 7) / 8;
        bool ok_launch = false;
        if (which_overload == 0) {
            ok_launch = b70::q8p_dpas::launch_q8p_dpas_m8(
                q, b70::GGML_Q8_0_P, dW, dX, dY, N, K, M, dBias, b.add_to_y,
                weight_rows, use_null ? static_cast<b70::ProfEmitFn>(nullptr) : &counting_prof_emit);
        } else {
            sycl::event out_ev;
            ok_launch = b70::q8p_dpas::launch_q8p_dpas_m8(
                q, b70::GGML_Q8_0_P, dW, dX, dY, N, K, M, dBias, b.add_to_y,
                &out_ev, geometry_rows, use_null ? static_cast<b70::ProfEmitFn>(nullptr) : &counting_prof_emit);
            // Check launch success / out_ev completion BEFORE draining the rest of the queue.
            if (ok_launch) {
                out_ev.wait_and_throw();
                if (out_ev.get_info<sycl::info::event::command_execution_status>() !=
                    sycl::info::event_command_status::complete) {
                    ok_launch = false;
                }
            }
        }
        q.wait_and_throw();
        const long long calls = g_emit_calls;

        outs[mode].assign(static_cast<size_t>(M) * N, 0.0f);
        q.memcpy(outs[mode].data(), dY, outs[mode].size() * sizeof(float)).wait_and_throw();

        CaseReport cr;
        cr.contract = which_overload == 0 ? "shortlist" : "geometry";
        cr.overload = which_overload == 0 ? "weight_rows" : "geometry_rows";
        cr.weight_rows = weight_rows;
        cr.scale_offset_rows = scale_offset_rows;
        cr.geometry_rows = which_overload == 0 ? 0 : geometry_rows;
        cr.N = N;
        cr.K = K;
        cr.M = M;
        cr.use_bias = use_bias;
        cr.add_to_y = add_to_y;
        cr.emit_null = use_null;
        cr.ok_launch = ok_launch;
        cr.fixture_weight_rows_matches_N = (which_overload != 1 || weight_rows == N);
        cr.callback_calls = calls;
        cr.expected_launches = expected_launches;
        cr.bit_exact_vs_ref = ok_launch && bit_equal(outs[mode], ref);
        cr.bit_identical_to_peer = true; // filled after both modes run
        // N*K wrong-offset control only applies to the shortlist weight_rows contract;
        // on geometry_rows (and full-shard weight_rows == N) the two offsets intentionally coincide.
        cr.wrong_offset_distinct = (which_overload == 0 && weight_rows != N)
            ? !bit_equal(outs[mode], wrong_ref) : true;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(outs[mode][i])) {
                cr.bit_exact_vs_ref = false;
            } else {
                cr.max_abs_err = std::max(cr.max_abs_err, static_cast<double>(std::fabs(outs[mode][i] - ref[i])));
            }
        }
        cr.pass = cr.ok_launch && cr.fixture_weight_rows_matches_N && cr.bit_exact_vs_ref &&
                  cr.wrong_offset_distinct &&
                  (use_null ? (calls == 0) : (calls > 0 && calls == expected_launches));
        out_cases.push_back(cr);
    }

    const bool peers_equal = (out_cases.size() == case_base + 2) &&
                             bit_equal(outs[0], outs[1]);
    for (size_t i = case_base; i < out_cases.size(); ++i) {
        out_cases[i].bit_identical_to_peer = peers_equal;
        out_cases[i].pass = out_cases[i].pass && peers_equal;
    }
    q.wait_and_throw();
}

} // namespace

int main(int argc, char** argv) {
    int device_idx = 0;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (a == "--device" && i + 1 < argc) {
            device_idx = std::atoi(argv[++i]);
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--device <idx>] [--json <path>]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    try {
        auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
        std::vector<sycl::device> gpus;
        for (const auto& d : all) {
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
        }
        if (gpus.empty()) gpus = all;
        if (gpus.empty() || device_idx < 0 || device_idx >= static_cast<int>(gpus.size())) {
            std::fprintf(stderr, "ERROR: invalid --device %d (found %zu GPUs)\n", device_idx, gpus.size());
            return 2;
        }
        sycl::device dev = gpus[static_cast<size_t>(device_idx)];
        sycl::context ctx(dev);
        sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
        QueueDrainGuard q_drain(q);

        std::vector<CaseReport> cases;
        // (a) weight_rows overload: N=256 < weight_rows=1024, physical scale plane at W + weight_rows*K.
        uint64_t seed = 0x123456789abcdef0ULL;
        for (int M : {1, 4, 8}) {
            run_pair_case(q, 0, 1024, 1024, 256, 512, M, seed + static_cast<uint64_t>(M), false, false, cases);
        }
        // Multi-slice (M=12 -> 2 slices -> 2 callback calls) and dyadic bias/add_to_y variants.
        run_pair_case(q, 0, 1024, 1024, 256, 512, 12, seed + 101u, false, false, cases);
        run_pair_case(q, 0, 1024, 1024, 256, 512, 4, seed + 102u, true, true, cases);
        run_pair_case(q, 0, 2048, 2048, 128, 512, 8, seed + 103u, true, false, cases);

        // (b) geometry_rows overload: complete N-row planar weights (physical weight_rows == N,
        // scale plane at W + N*K), geometry_rows selects reduction geometry only.
        for (int M : {1, 4, 8}) {
            run_pair_case(q, 1, 256, 1024, 256, 512, M, seed + 200u + static_cast<uint64_t>(M), false, false, cases);
        }
        run_pair_case(q, 1, 256, 256, 256, 512, 4, seed + 301u, false, false, cases);
        run_pair_case(q, 1, 256, 256, 256, 640, 4, seed + 302u, true, false, cases);
        // Fixed fixture: weight_rows=64 == N=64 (scale plane 64*512 B = 32768 B), geometry_rows=1024 selector.
        run_pair_case(q, 1, 64, 1024, 64, 512, 8, seed + 303u, false, true, cases);
        run_pair_case(q, 1, 256, 1024, 256, 512, 4, seed + 304u, true, true, cases);
        // Multi-slice geometry_rows case (M=12 -> 2 slices -> 2 callback calls).
        run_pair_case(q, 1, 256, 1024, 256, 512, 12, seed + 305u, false, false, cases);

        std::vector<size_t> shortlist_idx, geometry_idx;
        int n_pass = 0, shortlist_pass = 0, geometry_pass = 0;
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto& c = cases[i];
            if (c.pass) ++n_pass;
            if (std::strcmp(c.contract, "shortlist") == 0) {
                shortlist_idx.push_back(i);
                if (c.pass) ++shortlist_pass;
            } else if (std::strcmp(c.contract, "geometry") == 0) {
                geometry_idx.push_back(i);
                if (c.pass) ++geometry_pass;
            }
        }
        const bool shortlist_overall = !shortlist_idx.empty() &&
            shortlist_pass == static_cast<int>(shortlist_idx.size());
        const bool geometry_overall = !geometry_idx.empty() &&
            geometry_pass == static_cast<int>(geometry_idx.size());
        const bool overall = shortlist_overall && geometry_overall &&
            (cases.size() == shortlist_idx.size() + geometry_idx.size());

        auto write_case_json = [](std::ostringstream& os, const CaseReport& c, bool last) {
            os << "    {\"contract\": " << json_escape(c.contract)
               << ", \"overload\": " << json_escape(c.overload)
               << ", \"weight_rows\": " << c.weight_rows
               << ", \"scale_offset_rows\": " << c.scale_offset_rows
               << ", \"geometry_rows\": " << c.geometry_rows
               << ", \"N\": " << c.N << ", \"K\": " << c.K << ", \"M\": " << c.M
               << ", \"use_bias\": " << (c.use_bias ? "true" : "false")
               << ", \"add_to_y\": " << (c.add_to_y ? "true" : "false")
               << ", \"emit_null\": " << (c.emit_null ? "true" : "false")
               << ", \"ok_launch\": " << (c.ok_launch ? "true" : "false")
               << ", \"fixture_weight_rows_matches_N\": " << (c.fixture_weight_rows_matches_N ? "true" : "false")
               << ", \"callback_calls\": " << c.callback_calls
               << ", \"expected_launches\": " << c.expected_launches
               << ", \"bit_exact_vs_ref\": " << (c.bit_exact_vs_ref ? "true" : "false")
               << ", \"bit_identical_to_peer\": " << (c.bit_identical_to_peer ? "true" : "false")
               << ", \"wrong_offset_distinct\": " << (c.wrong_offset_distinct ? "true" : "false")
               << ", \"max_abs_err\": " << c.max_abs_err
               << ", \"pass\": " << (c.pass ? "true" : "false") << "}" << (last ? "" : ",") << "\n";
        };

        std::ostringstream os;
        os.imbue(std::locale::classic());
        os << "{\n";
        os << "  \"test\": \"test_ikc_phase1_q8p_shortlist_gpu\",\n";
        os << "  \"device_index\": " << device_idx << ",\n";
        os << "  \"device_name\": " << json_escape(dev.get_info<sycl::info::device::name>()) << ",\n";
        os << "  \"cases_total\": " << cases.size() << ",\n";
        os << "  \"cases_passed\": " << n_pass << ",\n";
        os << "  \"shortlist_summary\": {\"total\": " << shortlist_idx.size()
           << ", \"passed\": " << shortlist_pass
           << ", \"pass\": " << (shortlist_overall ? "true" : "false") << "},\n";
        os << "  \"geometry_summary\": {\"total\": " << geometry_idx.size()
           << ", \"passed\": " << geometry_pass
           << ", \"pass\": " << (geometry_overall ? "true" : "false") << "},\n";
        os << "  \"shortlist_cases\": [\n";
        for (size_t i = 0; i < shortlist_idx.size(); ++i) {
            write_case_json(os, cases[shortlist_idx[i]], i + 1 == shortlist_idx.size());
        }
        os << "  ],\n  \"geometry_cases\": [\n";
        for (size_t i = 0; i < geometry_idx.size(); ++i) {
            write_case_json(os, cases[geometry_idx[i]], i + 1 == geometry_idx.size());
        }
        os << "  ],\n  \"cases\": [\n";
        for (size_t i = 0; i < cases.size(); ++i) {
            write_case_json(os, cases[i], i + 1 == cases.size());
        }
        os << "  ],\n  \"pass\": " << (overall ? "true" : "false") << "\n}\n";

        for (const std::string& group : {std::string("shortlist"), std::string("geometry")}) {
            std::printf("== %s ==\n", group.c_str());
            for (const auto& c : cases) {
                if (group != c.contract) continue;
                std::printf("%-14s N=%4d K=%4d M=%2d wr=%d scale_off=%d geom=%d emit=%s calls=%lld/%lld "
                            "launch=%d 0ulp=%d wrong_off_diff=%d %s\n",
                            c.overload, c.N, c.K, c.M, c.weight_rows, c.scale_offset_rows, c.geometry_rows,
                            c.emit_null ? "null" : "cb",
                            c.callback_calls, c.expected_launches, c.ok_launch ? 1 : 0,
                            c.bit_exact_vs_ref ? 1 : 0, c.wrong_offset_distinct ? 1 : 0,
                            c.pass ? "PASS" : "FAIL");
            }
        }
        std::printf("shortlist PASS=%d/%zu geometry PASS=%d/%zu total PASS=%d/%zu OVERALL %s\n",
                    shortlist_pass, shortlist_idx.size(), geometry_pass, geometry_idx.size(),
                    n_pass, cases.size(), overall ? "PASS" : "FAIL");

        if (!json_path.empty()) {
            const std::filesystem::path jp(json_path);
            if (jp.has_parent_path()) std::filesystem::create_directories(jp.parent_path());
            std::ofstream f(json_path, std::ios::binary | std::ios::trunc);
            if (!f) throw std::runtime_error("cannot open --json path: " + json_path);
            f << os.str();
            if (!f) throw std::runtime_error("failed writing --json file: " + json_path);
        }
        return overall ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 2;
    }
}
