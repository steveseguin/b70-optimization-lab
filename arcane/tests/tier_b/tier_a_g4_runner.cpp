// G4 Tier A reference runner: the SYCL functors of tier_b_v0_kernels.hpp, the same cores the .zebin exports.
// Writes the reference results (raw little-endian float32, laid out as host::Section) and the launch costs that
// tier_b_g4_runner is compared with.
//
//   tier_a_g4_runner --expect-bdf <bdf> [--dump-out <path>] [--json <path>] [--iters N] [--reps R]
//
// Exit code: 0 all checks passed, 1 a check failed, 2 bad usage or a runtime error, 4 the queue could not be drained
// or memory not freed. After 4 the card may still be busy: start nothing else on it.
#include "../../include/kernels/tier_b/tier_b_v0_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tb = tier_b_v0;
namespace fx = tier_b_v0::host;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kSingleSamples = 100;
constexpr int kExitTeardown = 4;
bool teardown_failed = false;  // set on every path, also while an exception unwinds, and read last by main

struct Options {
    std::string bdf, dump, json;
    int iters = 200, reps = 15;
};

int positive(const std::string& flag, const std::string& text) {
    char* end = nullptr;
    const long v = std::strtol(text.c_str(), &end, 10);
    if (text.empty() || *end || v < 1 || v > 100000) throw std::invalid_argument(flag + " needs 1..100000");
    return static_cast<int>(v);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value or unknown option: " + flag);
        const std::string value = argv[++i];
        if (flag == "--expect-bdf") o.bdf = value;
        else if (flag == "--dump-out") o.dump = value;
        else if (flag == "--json") o.json = value;
        else if (flag == "--iters") o.iters = positive(flag, value);
        else if (flag == "--reps") o.reps = positive(flag, value);
        else throw std::invalid_argument("unknown option: " + flag);
    }
    if (o.bdf.empty()) throw std::invalid_argument("--expect-bdf is required: never run on an unnamed card");
    return o;
}

sycl::device find_device(const std::string& bdf) {
    std::string seen;
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (d.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        if (!d.has(sycl::aspect::ext_intel_pci_address)) continue;
        const std::string have = d.get_info<sycl::ext::intel::info::device::pci_address>();
        if (have == bdf) return d;
        seen += " " + have;
    }
    throw std::runtime_error("no Level Zero GPU at " + bdf + "; visible:" + (seen.empty() ? " none" : seen));
}

double micros(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

double median(std::vector<double> v) {
    if (v.empty()) throw std::logic_error("median of nothing");
    std::sort(v.begin(), v.end());
    const size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

struct Timing {
    const char* op;
    int launches;
    double single_us, submit_us, wall_us;  // per operation; an operation is `launches` launches
};

// The queue is in order, so a burst is a serial chain like the Tier B runner's event chain.
Timing measure(sycl::queue& q, const Options& o, const char* name, int launches,
               const std::function<sycl::event()>& launch) {
    for (int i = 0; i < o.iters; ++i) launch();  // warm up clocks and the kernel handle
    q.wait_and_throw();
    std::vector<double> single, submit, wall;
    for (int i = 0; i < kSingleSamples; ++i) {
        const auto t0 = Clock::now();
        launch().wait();
        single.push_back(micros(t0, Clock::now()));
    }
    for (int r = 0; r < o.reps; ++r) {
        const auto t0 = Clock::now();
        for (int i = 0; i < o.iters; ++i) launch();
        const auto t1 = Clock::now();
        q.wait();
        const auto t2 = Clock::now();
        submit.push_back(micros(t0, t1) / o.iters);
        wall.push_back(micros(t0, t2) / o.iters);
    }
    q.wait_and_throw();
    return {name, launches, median(single), median(submit), median(wall)};
}

std::string quoted(const std::string& s) {
    std::string r = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        r += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
    }
    return r + '"';
}

void write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

// Drains the queue, asynchronous errors included, then frees. After a failed drain the GPU may still use the memory,
// so it is left to process exit.
void drain_and_free(sycl::queue q, const sycl::context& ctx, float* memory) noexcept {
    if (teardown_failed) return;
    try {
        q.wait_and_throw();
        sycl::free(memory, ctx);
        return;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "teardown: drain or free failed: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "teardown: drain or free failed\n");
    }
    teardown_failed = true;
}

int run(const Options& o) {
    const sycl::device dev = find_device(o.bdf);
    const sycl::context ctx(dev);
    const auto rethrow = [](sycl::exception_list list) {
        for (const auto& e : list) std::rethrow_exception(e);
    };
    sycl::queue q(ctx, dev, rethrow, sycl::property::queue::in_order{});

    // Drains before every free, also when an exception unwinds.
    using Usm = std::unique_ptr<float, std::function<void(float*)>>;
    const auto alloc = [&](size_t n, bool host) {
        float* p = host ? sycl::aligned_alloc_host<float>(tb::kBufferAlign, n, ctx)
                        : sycl::aligned_alloc_device<float>(tb::kBufferAlign, n, dev, ctx);
        if (!p) throw std::runtime_error("USM allocation failed");
        return Usm(p, [q, ctx](float* m) { drain_and_free(q, ctx, m); });
    };
    // Inputs in one block: x, rx, ry, gamma.
    constexpr size_t N = fx::kVecN, K = fx::kK, R = fx::kResultFloats, kInputs = 3 * N + K;
    Usm h_in = alloc(kInputs, true), h_out = alloc(R, true), d_in = alloc(kInputs, false), d_out = alloc(R, false);
    float *const hx = h_in.get(), *const hrx = hx + N, *const hry = hx + 2 * N, *const hgamma = hx + 3 * N;
    fx::fill_inputs(hx, hgamma, hrx, hry);
    std::vector<float> expected(R);
    fx::run_oracles(hx, hgamma, hrx, hry, expected.data());
    // All outputs become NaN, so a launch that did not run cannot pass, neither the first time nor in the repeat.
    const auto poison = [&] {
        std::fill_n(h_out.get(), R, std::numeric_limits<float>::quiet_NaN());
        q.memcpy(d_out.get(), h_out.get(), R * sizeof(float));
        q.wait_and_throw();
    };
    q.memcpy(d_in.get(), h_in.get(), kInputs * sizeof(float));
    poison();

    const float *const x = d_in.get(), *const rx = x + N, *const ry = x + 2 * N, *const gamma = x + 3 * N;
    const auto out = [&](fx::Section s) { return d_out.get() + size_t{s} * N; };
    const tb::RmsNormRow rms_kernel{x, gamma, out(fx::kRmsOut), fx::kEps, fx::kK};
    const tb::VecScaleAdd vec_kernel{rx, ry, out(fx::kVecOut), fx::kAlpha};
    const tb::RmsNormRow chain_kernel{out(fx::kVecOut), gamma, out(fx::kChainOut), fx::kEps, fx::kK};
    const tb::FusedResidualRmsNorm fused_kernel{
        rx, ry, gamma, out(fx::kFusedY), out(fx::kFusedOut), fx::kAlpha, fx::kEps, fx::kK};
    const sycl::nd_range<1> rows(size_t{fx::kRows} * tb::kRmsLanes, tb::kRmsLanes);
    const sycl::nd_range<1> tiles(fx::kVecN / tb::kVecTile, tb::kVecWg);
    const auto launch = [&q](const sycl::nd_range<1>& range, const auto& kernel) {
        return q.submit([&](sycl::handler& cgh) { cgh.parallel_for(range, kernel); });
    };
    const std::function<sycl::event()> rms = [&] { return launch(rows, rms_kernel); };
    const std::function<sycl::event()> vec = [&] { return launch(tiles, vec_kernel); };
    const std::function<sycl::event()> unfused = [&] {
        launch(tiles, vec_kernel);
        return launch(rows, chain_kernel);
    };
    const std::function<sycl::event()> fused = [&] { return launch(rows, fused_kernel); };
    const auto read_back = [&] {
        q.memcpy(h_out.get(), d_out.get(), R * sizeof(float));
        q.wait_and_throw();
        return std::vector<float>(h_out.get(), h_out.get() + R);
    };

    const auto run_all = [&] {
        rms();
        unfused();
        fused();
        return read_back();
    };
    const std::vector<float> first = run_all();
    const Timing timings[] = {measure(q, o, "rms_norm_row", 1, rms), measure(q, o, "vec_scale_add", 1, vec),
                              measure(q, o, "unfused_vec_then_rms", 2, unfused),
                              measure(q, o, "fused_residual_rms_norm", 1, fused)};
    const std::vector<float> timed = read_back();  // what the last timed launches left
    poison();
    const std::vector<float> last = run_all();

    // Everything is released before the verdict, so a queue that cannot be drained is part of it.
    for (Usm* m : {&h_in, &h_out, &d_in, &d_out}) m->reset();
    const bool torn_down = !teardown_failed;

    const auto oracle = fx::compare_bits(first.data(), expected.data(), R);
    const size_t repeat_wrong =
        fx::compare_bits(first.data(), timed.data(), R).total + fx::compare_bits(first.data(), last.data(), R).total;
    const size_t fused_wrong = fx::compare_bits(first.data() + fx::kFusedY * N, first.data() + fx::kVecOut * N, N).total +
                               fx::compare_bits(first.data() + fx::kFusedOut * N, first.data() + fx::kChainOut * N, N).total;
    const bool ok = !oracle.total && !repeat_wrong && !fused_wrong && torn_down;
    if (!o.dump.empty()) write_file(o.dump, first.data(), R * sizeof(float));

    std::ostringstream js;
    js << "{\n  \"tier\": \"A\", \"ok\": " << (ok ? "true" : "false") << ", \"bdf\": " << quoted(o.bdf)
       << ", \"device\": " << quoted(dev.get_info<sycl::info::device::name>())
       << ", \"driver\": " << quoted(dev.get_info<sycl::info::device::driver_version>())
       << ",\n  \"ordering\": \"in_order_queue\", \"single_samples\": " << kSingleSamples << ", \"iters\": " << o.iters
       << ", \"reps\": " << o.reps << ",\n  \"output_floats\": " << R << ", \"oracle_bit_mismatches\": " << oracle.total
       << ", \"oracle_signed_zero_mismatches\": " << oracle.signed_zero
       << ", \"oracle_nan_payload_mismatches\": " << oracle.nan_payload << ",\n  \"repeat_bit_mismatches\": "
       << repeat_wrong << ", \"fused_vs_unfused_bit_mismatches\": " << fused_wrong
       << ", \"teardown_ok\": " << (torn_down ? "true" : "false") << ",\n  \"ops\": [";
    const char* sep = "\n";
    for (const Timing& t : timings) {
        js << sep << "    {\"op\": \"" << t.op << "\", \"launches\": " << t.launches << ", \"single_us\": " << t.single_us
           << ", \"burst_submit_us_per_op\": " << t.submit_us << ", \"burst_submit_us_per_launch\": "
           << t.submit_us / t.launches << ", \"burst_wall_us_per_op\": " << t.wall_us << "}";
        sep = ",\n";
    }
    js << "\n  ]\n}\n";
    const std::string text = js.str();
    std::fputs(text.c_str(), stdout);
    if (!o.json.empty()) write_file(o.json, text.data(), text.size());
    if (oracle.total) std::fprintf(stderr, "FAIL: %zu values differ from the oracle, first at %zu\n", oracle.total, oracle.first);
    if (!ok) std::fprintf(stderr, "FAIL: see the JSON\n");
    return !torn_down ? kExitTeardown : ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tier_a_g4_runner: %s\n", e.what());
        return teardown_failed ? kExitTeardown : 2;
    }
}
