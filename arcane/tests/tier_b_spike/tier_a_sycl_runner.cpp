// Tier A reference runner: ordinary SYCL functor kernels over the cores in tier_b_spike_kernels.hpp.
// Writes the reference output (raw little-endian float32: rms_norm_row, then vec_scale_add) and the
// launch costs that tier_b_l0_runner is compared with.
//
//   tier_a_sycl_runner --expect-bdf <bdf> [--dump-out <path>] [--json <path>] [--iters N] [--reps R]
//
// Exit code: 0 all checks passed, 1 a check failed, 2 bad usage or a runtime error.
#include "tier_b_spike_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace spike = tier_b_spike;
using Clock = std::chrono::steady_clock;

struct RmsNormRowA {
    const float* x;
    const float* gamma;
    float* out;
    float eps;
    uint32_t k;

    auto get(spike::syclexp::properties_tag) const {
        return spike::syclexp::properties{
            spike::syclexp::work_group_size<spike::kRmsLanes>, spike::syclexp::sub_group_size<32>,
            spike::intelexp::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        float (&slm)[spike::kRmsLanes] =
            *sycl::ext::oneapi::group_local_memory_for_overwrite<float[spike::kRmsLanes]>(it.get_group());
        spike::rms_norm_row_core(it, slm, x, gamma, out, eps, k);
    }
};

struct VecScaleAddA {
    const float* x;
    const float* y;
    float* out;
    float alpha;

    auto get(spike::syclexp::properties_tag) const {
        return spike::syclexp::properties{
            spike::syclexp::work_group_size<spike::kVecWg>, spike::syclexp::sub_group_size<1>,
            spike::intelexp::grf_size<128>};
    }
    // The attribute behind fp_control<kFpMode>: the runtime headers refuse the property itself on functor
    // kernels, ESIMD included. Tier B sets the same attribute through fp_control.
    [[__sycl_detail__::add_ir_attributes_function("sycl-floating-point-control", spike::kFpMode)]]
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        spike::vec_scale_add_core(it.get_global_id(0), x, y, out, alpha);
    }
};

namespace {

constexpr int kSingleSamples = 100;

struct Options {
    std::string bdf, dump, json;
    int iters = 200, reps = 15;
};

int positive(const char* flag, const char* text) {
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (end == text || *end || v < 1 || v > 100000) throw std::invalid_argument(std::string(flag) + " needs 1..100000");
    return static_cast<int>(v);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value or unknown option: " + flag);
        const char* value = argv[++i];
        if (flag == "--expect-bdf") o.bdf = value;
        else if (flag == "--dump-out") o.dump = value;
        else if (flag == "--json") o.json = value;
        else if (flag == "--iters") o.iters = positive("--iters", value);
        else if (flag == "--reps") o.reps = positive("--reps", value);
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
    double single_us = 0, submit_us = 0, wall_us = 0, device_us = 0;
};

// Both queues are in order, so a burst is a serial chain like the Tier B runner's event chain.
template <class Launch>
Timing measure(sycl::queue& q, sycl::queue& profiled, const Options& o, Launch launch) {
    for (int i = 0; i < o.iters; ++i) launch(q);  // warm up clocks and the kernel handle
    q.wait_and_throw();

    Timing t;
    std::vector<double> single, submit, wall, device;
    for (int i = 0; i < kSingleSamples; ++i) {
        const auto t0 = Clock::now();
        launch(q).wait();
        single.push_back(micros(t0, Clock::now()));
    }
    for (int r = 0; r < o.reps; ++r) {
        const auto t0 = Clock::now();
        for (int i = 0; i < o.iters; ++i) launch(q);
        const auto t1 = Clock::now();
        q.wait();
        const auto t2 = Clock::now();
        submit.push_back(micros(t0, t1) / o.iters);
        wall.push_back(micros(t0, t2) / o.iters);
    }
    q.wait_and_throw();
    // Timestamps come from their own queue, so profiling never touches the host numbers.
    std::vector<sycl::event> events;
    for (int i = 0; i < o.iters; ++i) events.push_back(launch(profiled));
    profiled.wait_and_throw();
    for (const auto& e : events) {
        const auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
        const auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
        device.push_back(static_cast<double>(end - start) * 1e-3);
    }
    t.single_us = median(single);
    t.submit_us = median(submit);
    t.wall_us = median(wall);
    t.device_us = median(device);
    return t;
}

std::string quoted(const std::string& s) {
    std::string r = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        r += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
    }
    return r + '"';
}

void write_file(const std::string& path, const char* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(data, static_cast<std::streamsize>(bytes));
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

// Waits for a queue whichever way the scope is left. USM declared after a guard is freed before the guard's own
// destructor runs, so the USM deleter in run() calls drain() too.
class QueueDrain {
public:
    explicit QueueDrain(const sycl::queue& q) : q_(q) {}
    QueueDrain(const QueueDrain&) = delete;
    QueueDrain& operator=(const QueueDrain&) = delete;
    ~QueueDrain() { drain(); }
    // False when the queue could not be drained: the GPU may then still use the buffers.
    bool drain() noexcept {
        try {
            q_.wait();
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "queue drain failed: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "queue drain failed\n");
        }
        return false;
    }

private:
    sycl::queue q_;
};

int run(const Options& o) {
    const sycl::device dev = find_device(o.bdf);
    const sycl::context ctx(dev);
    const auto rethrow = [](sycl::exception_list list) {
        for (const auto& e : list) std::rethrow_exception(e);
    };
    sycl::queue q(ctx, dev, rethrow, sycl::property::queue::in_order{});
    QueueDrain q_drain(q);
    sycl::queue profiled(ctx, dev, rethrow,
                         {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    QueueDrain profiled_drain(profiled);

    // Both queues use every buffer. After a failed drain the memory is left to process exit.
    const auto free_usm = [&](float* p) {
        const bool idle = q_drain.drain(), profiled_idle = profiled_drain.drain();
        if (idle && profiled_idle) sycl::free(p, ctx);
    };
    using Usm = std::unique_ptr<float, std::function<void(float*)>>;
    const auto alloc = [&](size_t n, bool host) {
        float* p = host ? sycl::aligned_alloc_host<float>(spike::kBufferAlign, n, ctx)
                        : sycl::aligned_alloc_device<float>(spike::kBufferAlign, n, dev, ctx);
        if (!p) throw std::runtime_error("USM allocation failed");
        return Usm(p, free_usm);
    };
    constexpr size_t R = spike::kRmsFloats, K = spike::kRmsK, N = spike::kVecN, D = spike::kDumpFloats;
    // One staging block: rms x, gamma, vec x, vec y. The outputs start as NaN, so a kernel that did
    // not run cannot pass.
    const Usm in_host = alloc(R + K + 2 * N, true), out_host = alloc(D, true);
    const Usm in_dev = alloc(R + K + 2 * N, false), out_dev = alloc(D, false);
    float* h = in_host.get();
    for (uint32_t r = 0; r < spike::kRmsRows; ++r)
        for (uint32_t j = 0; j < spike::kRmsK; ++j) h[size_t{r} * K + j] = spike::host::rms_x(r, j);
    for (uint32_t j = 0; j < spike::kRmsK; ++j) h[R + j] = spike::host::rms_gamma(j);
    for (uint32_t i = 0; i < spike::kVecN; ++i) {
        h[R + K + i] = spike::host::vec_x(i);
        h[R + K + N + i] = spike::host::vec_y(i);
    }
    std::fill_n(out_host.get(), D, std::numeric_limits<float>::quiet_NaN());
    q.memcpy(in_dev.get(), h, (R + K + 2 * N) * sizeof(float));
    q.memcpy(out_dev.get(), out_host.get(), D * sizeof(float));
    q.wait_and_throw();

    const RmsNormRowA rms{in_dev.get(), in_dev.get() + R, out_dev.get(), spike::kRmsEps, spike::kRmsK};
    const VecScaleAddA vec{in_dev.get() + R + K, in_dev.get() + R + K + N, out_dev.get() + R, spike::kVecAlpha};
    const auto launch_rms = [&](sycl::queue& queue) {
        return queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::nd_range<1>(size_t{spike::kRmsRows} * spike::kRmsLanes, spike::kRmsLanes), rms);
        });
    };
    const auto launch_vec = [&](sycl::queue& queue) {
        return queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::nd_range<1>(spike::kVecN / spike::kVecTile, spike::kVecWg), vec);
        });
    };
    const auto read_back = [&] {
        q.memcpy(out_host.get(), out_dev.get(), D * sizeof(float));
        q.wait_and_throw();
        return std::vector<float>(out_host.get(), out_host.get() + D);
    };

    launch_rms(q);
    launch_vec(q);
    const std::vector<float> first = read_back();
    const Timing t_rms = measure(q, profiled, o, launch_rms);
    const Timing t_vec = measure(q, profiled, o, launch_vec);
    const std::vector<float> last = read_back();

    std::vector<float> ref(D);
    for (uint32_t r = 0; r < spike::kRmsRows; ++r)
        spike::host::rms_norm_row_ref(h + r * K, h + R, ref.data() + r * K, spike::kRmsEps, spike::kRmsK);
    spike::host::vec_scale_add_ref(h + R + K, h + R + K + N, ref.data() + R, spike::kVecAlpha, spike::kVecN);

    const auto repeat = spike::host::compare_bits(first.data(), last.data(), D);
    const auto rms_ref = spike::host::compare_bits(first.data(), ref.data(), R);
    const auto vec_ref = spike::host::compare_bits(first.data() + R, ref.data() + R, N);
    const bool ok = !repeat.total && !rms_ref.total && !vec_ref.total;

    if (!o.dump.empty())
        write_file(o.dump, reinterpret_cast<const char*>(first.data()), D * sizeof(float));

    std::ostringstream js;
    const auto kernel = [&](const char* name, const Timing& t, const spike::host::BitDiff& d) {
        js << "    {\"kernel\": \"" << name << "\", \"oracle_bit_mismatches\": " << d.total
           << ", \"oracle_signed_zero_mismatches\": " << d.signed_zero
           << ", \"oracle_nan_payload_mismatches\": " << d.nan_payload
           << ",\n     \"single_submit_wait_us_median\": " << t.single_us
           << ", \"burst_host_submit_us_per_kernel\": " << t.submit_us
           << ", \"burst_wall_us_per_kernel\": " << t.wall_us << ", \"device_kernel_us\": " << t.device_us << "}";
    };
    js << "{\n  \"tier\": \"A\", \"ok\": " << (ok ? "true" : "false") << ", \"bdf\": " << quoted(o.bdf)
       << ",\n  \"device\": " << quoted(dev.get_info<sycl::info::device::name>())
       << ", \"driver\": " << quoted(dev.get_info<sycl::info::device::driver_version>())
       << ",\n  \"single_samples\": " << kSingleSamples << ", \"iters\": " << o.iters << ", \"reps\": " << o.reps
       << ", \"ordering\": \"in_order_queue\""
       << ",\n  \"output_floats\": " << D << ", \"repeat_bit_mismatches\": " << repeat.total
       << ",\n  \"kernels\": [\n";
    kernel("rms_norm_row", t_rms, rms_ref);
    js << ",\n";
    kernel("vec_scale_add", t_vec, vec_ref);
    js << "\n  ]\n}\n";
    const std::string text = js.str();
    std::fputs(text.c_str(), stdout);
    if (!o.json.empty()) write_file(o.json, text.data(), text.size());
    if (!ok) std::fprintf(stderr, "FAIL: output differs from the host oracle or between runs\n");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tier_a_sycl_runner: %s\n", e.what());
        return 2;
    }
}
