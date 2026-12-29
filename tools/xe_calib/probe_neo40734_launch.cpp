// SPDX-License-Identifier: MIT-0
//
// Launch-latency probe: what does one kernel launch cost through SYCL and through plain Level Zero, with and without
// profiling, when every path runs the same compiled kernels?
//
// Build (AOT, so every driver under test runs the same ISA):
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -fp-model=precise -fsycl-targets=intel_gpu_bmg_g31
//        tools/xe_calib/probe_neo40734_launch.cpp -lze_loader -o <out>          (one line)
//
// Run:
//   probe_neo40734_launch [--mode all|sycl_only|l0_only] [--label <str>] [--out <path>] [--reps N] [--warmup N]
//                         [--device <idx>]
//   JSON goes to --out or stdout, progress to stderr.
//
// Exit code: 0 ok, 1 a check or a cell failed (the JSON holds what was measured), 2 bad usage or unwritable output,
// 4 the device could not be drained: the card may still be busy, start nothing else on it.
//
// Ordering: the SYCL queues are in order, so the Level Zero lists are created with the IN_ORDER flag. Without it, and
// without events, launches could overlap and a burst would not be the same work.
//
// UR_L0_USE_IMMEDIATE_COMMANDLISTS only affects the sycl_* rows, and an adapter may ignore it. Each sycl_* row
// therefore reports the native handle its queue really had (sycl_native_queue), and "loaded_libraries" names the
// adapter and the driver in use.

#include <level_zero/ze_api.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace neo40734 {

using Clock = std::chrono::steady_clock;
constexpr auto kL0 = sycl::backend::ext_oneapi_level_zero;

constexpr int kBurstSizes[] = {1, 200, 500};
constexpr int kPrewarm = 200;  // launches before each cell, so that N=1 is not measured at idle clocks
constexpr uint64_t kWaitNs = 30'000'000'000ull;
constexpr int kExitBusy = 4;

constexpr uint32_t kRmsD = 4096;
constexpr uint32_t kRmsWg = 256;
constexpr uint32_t kRmsSg = 32;
constexpr float kRmsEps = 1.0e-6f;
constexpr double kRmsTolerance = 1.0e-5;  // relative, against a double-precision reference

// ---- kernels ------------------------------------------------------------------------------------

// The same kernel as xe_calib.cpp, launched the same way: one work-item.
struct EmptyKernel {
    void operator()(sycl::nd_item<1>) const {}
};

// out[j] = x[j] / sqrt(mean(x^2) + eps) * gamma[j] for one row, in one work-group.
// Exactly three pointer members: they become kernel arguments 0, 1, 2, which the Level Zero path sets by index.
struct RmsNormRowKernel {
    const float* x;
    const float* gamma;
    float* out;

    [[sycl::reqd_work_group_size(kRmsWg)]] [[sycl::reqd_sub_group_size(kRmsSg)]]
    void operator()(sycl::nd_item<1> it) const {
        using Partials = float[kRmsWg / kRmsSg];
        Partials& partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<Partials>(it.get_group());
        const sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = static_cast<uint32_t>(it.get_local_id(0));

        float acc = 0.0f;
        for (uint32_t j = lane; j < kRmsD; j += kRmsWg) acc += x[j] * x[j];
        const float part = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) partial[sg.get_group_linear_id()] = part;
        it.barrier(sycl::access::fence_space::global_and_local);

        float sum = 0.0f;
        for (uint32_t i = 0; i < kRmsWg / kRmsSg; ++i) sum += partial[i];
        const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(kRmsD) + kRmsEps);
        for (uint32_t j = lane; j < kRmsD; j += kRmsWg) out[j] = x[j] * inv * gamma[j];
    }
};

// ---- small helpers ------------------------------------------------------------------------------

bool g_teardown_ok = true;

// Freeing memory or handles the GPU still uses is worse than leaking them to process exit.
[[noreturn]] void abandon(const char* why) {
    std::fprintf(stderr, "FATAL: %s; leaving without cleanup, the card may still be busy\n", why);
    std::fflush(nullptr);
    std::_Exit(kExitBusy);
}

void ze(ze_result_t r, const char* what) {
    if (r == ZE_RESULT_SUCCESS) return;
    char code[32];
    std::snprintf(code, sizeof code, " failed: 0x%x", static_cast<unsigned>(r));
    throw std::runtime_error(what + std::string(code));
}
#define ZE_CALL(fn, ...) ::neo40734::ze(fn(__VA_ARGS__), #fn)

void ze_teardown(ze_result_t r, const char* what) noexcept {
    if (r == ZE_RESULT_SUCCESS) return;
    std::fprintf(stderr, "teardown: %s failed: 0x%x\n", what, static_cast<unsigned>(r));
    g_teardown_ok = false;
}

template <class T>
T described(ze_structure_type_t type) {
    T t{};
    t.stype = type;
    return t;
}

double micros(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

double percentile(const std::vector<double>& sorted, double p) {
    const double pos = p * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - static_cast<double>(lo));
}

double median(std::vector<double> v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    return percentile(v, 0.5);
}

std::string quoted(const std::string& s) {
    std::string r = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        r += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
    }
    return r + '"';
}

std::string number(double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4) << v;
    return os.str();
}

std::string stats_json(std::vector<double> v) {
    if (v.empty()) return "null";
    std::sort(v.begin(), v.end());
    return "{\"n\": " + std::to_string(v.size()) + ", \"min\": " + number(v.front()) +
           ", \"median\": " + number(percentile(v, 0.5)) + ", \"p90\": " + number(percentile(v, 0.9)) +
           ", \"max\": " + number(v.back()) + "}";
}

std::string raw_json(const std::vector<double>& v) {
    if (v.empty()) return "null";
    std::string r = "[";
    for (size_t i = 0; i < v.size(); ++i) r += (i ? ", " : "") + number(v[i]);
    return r + "]";
}

const char* json_bool(bool b) { return b ? "true" : "false"; }

// ---- options ------------------------------------------------------------------------------------

struct Options {
    std::string mode = "all", label, out;
    int reps = 15, warmup = 5, device = 0;
};

int integer(const std::string& flag, const std::string& text, long lo, long hi) {
    char* end = nullptr;
    const long v = std::strtol(text.c_str(), &end, 10);
    if (text.empty() || *end != '\0' || v < lo || v > hi)
        throw std::invalid_argument(flag + " needs " + std::to_string(lo) + ".." + std::to_string(hi));
    return static_cast<int>(v);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value or unknown option: " + flag);
        const std::string value = argv[++i];
        if (flag == "--mode") o.mode = value;
        else if (flag == "--label") o.label = value;
        else if (flag == "--out") o.out = value;
        else if (flag == "--reps") o.reps = integer(flag, value, 1, 10000);
        else if (flag == "--warmup") o.warmup = integer(flag, value, 0, 10000);
        else if (flag == "--device") o.device = integer(flag, value, 0, 1000);
        else throw std::invalid_argument("unknown option: " + flag);
    }
    if (o.mode != "all" && o.mode != "sycl_only" && o.mode != "l0_only")
        throw std::invalid_argument("--mode needs all, sycl_only or l0_only");
    return o;
}

// ---- report -------------------------------------------------------------------------------------

struct Cell {
    std::string config, kernel;
    int n = 0;
    std::vector<double> submit, wall, append;  // us per launch, one value per repetition
    std::vector<double> dur, gap;              // us, pooled over all kernels of all repetitions
    size_t expected_timestamps = 0;            // 0: this configuration reads none
    size_t invalid_timestamps = 0;             // query failed or end < start; left out of dur and gap
    size_t zero_durations = 0, nonpositive_gaps = 0;  // kept in dur and gap; xe_calib.cpp drops these
    std::string native_queue;                  // SYCL rows only

    void add_duration(double us) {
        zero_durations += us == 0.0;
        dur.push_back(us);
    }
    void add_gap(double us) {
        nonpositive_gaps += us <= 0.0;
        gap.push_back(us);
    }
};

struct Verification {
    std::string path;
    size_t nonfinite;
    double max_rel_err;
    bool ok;
};

struct KernelFacts {
    std::string name;
    ze_kernel_properties_t props;
};

struct TimestampClock {
    uint32_t valid_bits = 0;
    uint64_t resolution_ns = 0;   // timerResolution as whole ns per tick, which is rounded
    uint64_t cycles_per_sec = 0;  // timerResolution from DEVICE_PROPERTIES_1_2, exact
    double ns_per_tick = 0.0;

    uint64_t mask() const { return valid_bits >= 64 ? ~uint64_t{0} : (uint64_t{1} << valid_bits) - 1; }
    double duration_us(uint64_t start, uint64_t end) const {
        const uint64_t ticks = ((end & mask()) - (start & mask())) & mask();
        return static_cast<double>(ticks) * ns_per_tick / 1000.0;
    }
    // Signed, so that overlapping kernels show as a negative gap and not as almost one whole wrap.
    double gap_us(uint64_t previous_end, uint64_t start) const {
        const uint32_t unused = valid_bits >= 64 ? 0 : 64 - valid_bits;
        const uint64_t delta = (start & mask()) - (previous_end & mask());
        const int64_t ticks = static_cast<int64_t>(delta << unused) >> unused;
        return static_cast<double>(ticks) * ns_per_tick / 1000.0;
    }
};

struct Report {
    std::string error;
    std::string device_name, bdf, sycl_driver_version;
    uint32_t driver_version = 0, vendor_id = 0, device_id = 0;
    ze_api_version_t api_version{};
    TimestampClock clock;
    double global_timestamps_call_us = 0.0;
    std::vector<KernelFacts> kernels;
    std::vector<Verification> checks;
    std::vector<Cell> cells;
    std::set<std::string> libraries;
};

// The libraries really mapped into this process: proves which UR adapter and which NEO build were measured.
std::set<std::string> loaded_libraries() {
    std::set<std::string> found;
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);) {
        const size_t slash = line.find('/');
        if (slash == std::string::npos) continue;
        const std::string path = line.substr(slash);
        for (const char* key : {"libur_", "libze_", "libsycl.so"})
            if (path.find(key) != std::string::npos) found.insert(path);
    }
    return found;
}

// ---- device -------------------------------------------------------------------------------------

struct Env {
    sycl::device dev;
    sycl::context ctx;
    ze_driver_handle_t ze_driver = nullptr;
    ze_device_handle_t ze_dev = nullptr;
    ze_context_handle_t ze_ctx = nullptr;
    uint32_t ordinal = 0;  // first compute queue group
    TimestampClock clock{};
};

sycl::device pick_device(int index) {
    std::vector<sycl::device> found;
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (d.get_backend() == kL0) found.push_back(d);
    if (static_cast<size_t>(index) >= found.size())
        throw std::runtime_error("--device " + std::to_string(index) + ": only " + std::to_string(found.size()) +
                                 " Level Zero GPUs are visible");
    return found[static_cast<size_t>(index)];
}

uint32_t compute_ordinal(ze_device_handle_t device) {
    uint32_t n = 0;
    ZE_CALL(zeDeviceGetCommandQueueGroupProperties, device, &n, nullptr);
    std::vector<ze_command_queue_group_properties_t> groups(
        n, described<ze_command_queue_group_properties_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES));
    ZE_CALL(zeDeviceGetCommandQueueGroupProperties, device, &n, groups.data());
    for (uint32_t i = 0; i < n; ++i)
        if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) return i;
    throw std::runtime_error("no compute queue group");
}

Env open_device(const Options& o, Report& report) {
    const sycl::device dev = pick_device(o.device);
    Env env{dev, sycl::context(dev)};
    ZE_CALL(zeInit, ZE_INIT_FLAG_GPU_ONLY);  // SYCL did this already; repeating it is allowed
    env.ze_driver = sycl::get_native<kL0>(dev.get_platform());
    env.ze_dev = sycl::get_native<kL0>(dev);
    env.ze_ctx = sycl::get_native<kL0>(env.ctx);
    env.ordinal = compute_ordinal(env.ze_dev);

    auto drv = described<ze_driver_properties_t>(ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES);
    ZE_CALL(zeDriverGetProperties, env.ze_driver, &drv);
    ZE_CALL(zeDriverGetApiVersion, env.ze_driver, &report.api_version);
    auto in_ns = described<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
    ZE_CALL(zeDeviceGetProperties, env.ze_dev, &in_ns);
    auto in_hz = described<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2);
    ZE_CALL(zeDeviceGetProperties, env.ze_dev, &in_hz);

    TimestampClock& c = env.clock;
    c.valid_bits = in_ns.kernelTimestampValidBits;
    c.resolution_ns = in_ns.timerResolution;
    // A driver that ignores the 1_2 request would answer in ns again, a two or three digit number.
    if (in_hz.timerResolution >= 1'000'000) c.cycles_per_sec = in_hz.timerResolution;
    c.ns_per_tick = c.cycles_per_sec ? 1.0e9 / static_cast<double>(c.cycles_per_sec)
                                     : static_cast<double>(c.resolution_ns);
    if (c.valid_bits == 0 || c.valid_bits > 64 || c.ns_per_tick <= 0.0)
        throw std::runtime_error("the driver reports no usable kernel timestamp clock");

    report.clock = c;
    report.driver_version = drv.driverVersion;
    report.vendor_id = in_ns.vendorId;
    report.device_id = in_ns.deviceId;
    report.device_name = dev.get_info<sycl::info::device::name>();
    report.sycl_driver_version = dev.get_info<sycl::info::device::driver_version>();
    report.bdf = dev.has(sycl::aspect::ext_intel_pci_address)
                     ? dev.get_info<sycl::ext::intel::info::device::pci_address>()
                     : "unknown";
    return env;
}

// Supplementary: the cost of one correlated host/device clock read, which a runtime may do per profiled launch.
double global_timestamps_cost(const Env& env) {
    std::vector<double> us;
    for (int i = 0; i < 200; ++i) {
        uint64_t host = 0, device = 0;
        const auto t0 = Clock::now();
        ZE_CALL(zeDeviceGetGlobalTimestamps, env.ze_dev, &host, &device);
        us.push_back(micros(t0, Clock::now()));
    }
    return median(us);
}

// ---- kernels as both paths see them -------------------------------------------------------------

struct L0Kernel {
    ze_kernel_handle_t handle = nullptr;
    uint32_t wg = 1;
    std::vector<const void*> args;
};

template <class Kernel>
struct KernelCase {
    const char* name;
    Kernel functor;
    sycl::nd_range<1> range;
    sycl::kernel owner;  // keeps l0.handle alive
    L0Kernel l0;
};

template <class Kernel>
sycl::kernel native_kernel(const Env& env) {
    const std::vector<sycl::device> devices{env.dev};
    const std::vector<sycl::kernel_id> ids{sycl::get_kernel_id<Kernel>()};
    const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(env.ctx, devices, ids);
    return bundle.get_kernel(ids.front());
}

template <class Kernel>
KernelCase<Kernel> make_case(const Env& env, const char* name, const Kernel& functor, uint32_t wg,
                             std::vector<const void*> args, Report& report) {
    sycl::kernel owner = native_kernel<Kernel>(env);
    L0Kernel l0{sycl::get_native<kL0>(owner), wg, std::move(args)};

    auto props = described<ze_kernel_properties_t>(ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES);
    ZE_CALL(zeKernelGetProperties, l0.handle, &props);
    report.kernels.push_back({name, props});
    if (props.numKernelArgs != l0.args.size())
        throw std::runtime_error(std::string(name) + ": the compiled kernel takes " +
                                 std::to_string(props.numKernelArgs) + " arguments, expected " +
                                 std::to_string(l0.args.size()));
    if (props.spillMemSize != 0 || props.privateMemSize != 0)
        throw std::runtime_error(std::string(name) + ": the compiled kernel uses spill or private memory");
    return {name, functor, sycl::nd_range<1>(sycl::range<1>(wg), sycl::range<1>(wg)), std::move(owner), std::move(l0)};
}

// SYCL may share this handle and leaves its own launch state on it, so this runs before every Level Zero use.
void bind(const L0Kernel& k) {
    ZE_CALL(zeKernelSetGroupSize, k.handle, k.wg, 1, 1);
    for (uint32_t i = 0; i < k.args.size(); ++i)
        ZE_CALL(zeKernelSetArgumentValue, k.handle, i, sizeof(void*), &k.args[i]);
}

// ---- SYCL paths ---------------------------------------------------------------------------------

struct SyclDrain {
    sycl::queue& q;
    ~SyclDrain() {
        try {
            q.wait();
        } catch (...) {
            abandon("a SYCL queue could not be drained");
        }
    }
};

const auto rethrow_async = [](sycl::exception_list list) {
    for (const auto& e : list) std::rethrow_exception(e);
};

enum class SyclMode { prof_off, prof_on, prof_on_no_store };

void read_sycl_timestamps(const std::vector<sycl::event>& evs, Cell& cell) {
    namespace ep = sycl::info::event_profiling;
    bool have_previous = false;
    int64_t previous_end = 0;
    for (const sycl::event& e : evs) {
        ++cell.expected_timestamps;
        int64_t start = 0, end = -1;
        try {
            start = static_cast<int64_t>(e.get_profiling_info<ep::command_start>());
            end = static_cast<int64_t>(e.get_profiling_info<ep::command_end>());
        } catch (const sycl::exception&) {
            end = start - 1;  // counted as invalid below
        }
        if (end < start) {
            ++cell.invalid_timestamps;
            have_previous = false;
            continue;
        }
        cell.add_duration(static_cast<double>(end - start) / 1000.0);
        if (have_previous) cell.add_gap(static_cast<double>(start - previous_end) / 1000.0);
        have_previous = true;
        previous_end = end;
    }
}

template <class Kernel>
void run_sycl(const Env& env, const KernelCase<Kernel>& k, SyclMode mode, const Options& o, Cell& cell) {
    namespace qp = sycl::property::queue;
    const sycl::property_list props = mode == SyclMode::prof_off
                                          ? sycl::property_list{qp::in_order{}}
                                          : sycl::property_list{qp::in_order{}, qp::enable_profiling{}};
    sycl::queue q(env.ctx, env.dev, rethrow_async, props);
    const SyclDrain drain{q};

    for (int i = 0; i < kPrewarm; ++i) q.parallel_for(k.range, k.functor);
    q.wait_and_throw();

    for (int r = -o.warmup; r < o.reps; ++r) {
        std::vector<sycl::event> evs;  // new for every burst, as in xe_calib.cpp
        Clock::time_point t0, t1;
        if (mode == SyclMode::prof_on) {
            evs.reserve(static_cast<size_t>(cell.n));
            t0 = Clock::now();
            for (int i = 0; i < cell.n; ++i) evs.push_back(q.parallel_for(k.range, k.functor));
            t1 = Clock::now();
        } else {
            t0 = Clock::now();
            for (int i = 0; i < cell.n; ++i) q.parallel_for(k.range, k.functor);
            t1 = Clock::now();
        }
        q.wait();
        const auto t2 = Clock::now();
        if (r < 0) continue;
        cell.submit.push_back(micros(t0, t1) / cell.n);
        cell.wall.push_back(micros(t0, t2) / cell.n);
        read_sycl_timestamps(evs, cell);
    }
    q.wait_and_throw();

    // Asked last: taking the native handle may change how the runtime treats the queue.
    const auto native = sycl::get_native<kL0>(q);
    cell.native_queue =
        std::holds_alternative<ze_command_list_handle_t>(native) ? "immediate_command_list" : "command_queue";
}

// ---- Level Zero paths ---------------------------------------------------------------------------

// One in-order compute command list, immediate or regular, and optionally one timestamp event per launch.
class Lane {
public:
    explicit Lane(bool immediate) : immediate_(immediate) {}
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    ~Lane() {
        const bool started = immediate_ ? list_ != nullptr : queue_ != nullptr;
        if (started && drain() != ZE_RESULT_SUCCESS) abandon("a Level Zero command list could not be drained");
        for (ze_event_handle_t e : events_) ze_teardown(zeEventDestroy(e), "zeEventDestroy");
        if (pool_) ze_teardown(zeEventPoolDestroy(pool_), "zeEventPoolDestroy");
        if (list_) ze_teardown(zeCommandListDestroy(list_), "zeCommandListDestroy");
        if (queue_) ze_teardown(zeCommandQueueDestroy(queue_), "zeCommandQueueDestroy");
    }

    void create(const Env& env, uint32_t events) {
        auto qd = described<ze_command_queue_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC);
        qd.ordinal = env.ordinal;
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        if (immediate_) {
            qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;  // valid for immediate lists only
            ZE_CALL(zeCommandListCreateImmediate, env.ze_ctx, env.ze_dev, &qd, &list_);
        } else {
            ZE_CALL(zeCommandQueueCreate, env.ze_ctx, env.ze_dev, &qd, &queue_);
            auto ld = described<ze_command_list_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC);
            ld.commandQueueGroupOrdinal = env.ordinal;
            ld.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
            ZE_CALL(zeCommandListCreate, env.ze_ctx, env.ze_dev, &ld, &list_);
        }
        if (events == 0) return;

        auto pd = described<ze_event_pool_desc_t>(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC);
        pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
        pd.count = events;
        ze_device_handle_t device = env.ze_dev;
        ZE_CALL(zeEventPoolCreate, env.ze_ctx, &pd, 1, &device, &pool_);
        events_.reserve(events);
        for (uint32_t i = 0; i < events; ++i) {
            auto ed = described<ze_event_desc_t>(ZE_STRUCTURE_TYPE_EVENT_DESC);
            ed.index = i;
            // As in tier_b_g4_runner.cpp: only the end of a burst makes kernel writes visible to the host.
            if (i + 1 == events) ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
            ze_event_handle_t e = nullptr;
            ZE_CALL(zeEventCreate, pool_, &ed, &e);
            events_.push_back(e);
        }
    }

    // Not timed. The previous burst has completed, so the list and its events are idle.
    void begin() const {
        if (!immediate_) ZE_CALL(zeCommandListReset, list_);
        for (ze_event_handle_t e : events_) ZE_CALL(zeEventHostReset, e);
    }
    void append(const L0Kernel& k, ze_event_handle_t signal) const {
        const ze_group_count_t groups{1, 1, 1};
        ZE_CALL(zeCommandListAppendLaunchKernel, list_, k.handle, &groups, signal, 0, nullptr);
    }
    void submit() const {
        if (immediate_) return;
        ZE_CALL(zeCommandListClose, list_);
        ze_command_list_handle_t l = list_;
        ZE_CALL(zeCommandQueueExecuteCommandLists, queue_, 1, &l, nullptr);
    }
    void wait() const { ze(drain(), "waiting for the command list"); }

    // `count` launches without events.
    void run_plain(const L0Kernel& k, int count) const {
        begin();
        for (int i = 0; i < count; ++i) append(k, nullptr);
        submit();
        wait();
    }

    bool immediate() const { return immediate_; }
    const std::vector<ze_event_handle_t>& events() const { return events_; }

private:
    ze_result_t drain() const {
        return immediate_ ? zeCommandListHostSynchronize(list_, kWaitNs) : zeCommandQueueSynchronize(queue_, kWaitNs);
    }

    bool immediate_;
    ze_command_list_handle_t list_ = nullptr;
    ze_command_queue_handle_t queue_ = nullptr;  // regular lists only
    ze_event_pool_handle_t pool_ = nullptr;
    std::vector<ze_event_handle_t> events_;
};

void read_l0_timestamps(const TimestampClock& clock, const std::vector<ze_event_handle_t>& events, Cell& cell) {
    uint64_t previous_end = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        ++cell.expected_timestamps;
        ze_kernel_timestamp_result_t ts{};
        ZE_CALL(zeEventQueryKernelTimestamp, events[i], &ts);  // NOT_READY after a completed wait is an error
        cell.add_duration(clock.duration_us(ts.global.kernelStart, ts.global.kernelEnd));
        if (i > 0) cell.add_gap(clock.gap_us(previous_end, ts.global.kernelStart));
        previous_end = ts.global.kernelEnd;
    }
}

void run_l0(const Env& env, const L0Kernel& k, bool immediate, bool profiling, const Options& o, Cell& cell) {
    bind(k);
    Lane lane(immediate);
    lane.create(env, profiling ? static_cast<uint32_t>(cell.n) : 0u);
    lane.run_plain(k, kPrewarm);

    const std::vector<ze_event_handle_t> signals =
        profiling ? lane.events() : std::vector<ze_event_handle_t>(static_cast<size_t>(cell.n), nullptr);
    for (int r = -o.warmup; r < o.reps; ++r) {
        lane.begin();
        const auto t0 = Clock::now();
        for (ze_event_handle_t signal : signals) lane.append(k, signal);
        const auto appended = Clock::now();
        lane.submit();
        const auto t1 = Clock::now();
        lane.wait();
        const auto t2 = Clock::now();
        if (r < 0) continue;
        cell.submit.push_back(micros(t0, t1) / cell.n);
        cell.wall.push_back(micros(t0, t2) / cell.n);
        // On an immediate list the append is the submission, so there is nothing to separate.
        if (!immediate) cell.append.push_back(micros(t0, appended) / cell.n);
        if (profiling) read_l0_timestamps(env.clock, lane.events(), cell);
    }
}

// ---- correctness, once per launch path before anything is timed ---------------------------------

struct Usm {
    float* p;
    sycl::context ctx;
    Usm(float* memory, const sycl::context& c) : p(memory), ctx(c) {
        if (!p) throw std::runtime_error("USM allocation failed");
    }
    Usm(const Usm&) = delete;
    Usm& operator=(const Usm&) = delete;
    ~Usm() { sycl::free(p, ctx); }
};

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
float unit_float(uint64_t& state) { return static_cast<float>(splitmix64(state) >> 40) * 0x1p-24f; }  // [0, 1)

struct RmsData {
    std::vector<float> x, gamma;
    std::vector<double> expected;

    RmsData() : x(kRmsD), gamma(kRmsD), expected(kRmsD) {
        uint64_t seed = 40734;
        double sum = 0.0;
        for (uint32_t j = 0; j < kRmsD; ++j) {
            x[j] = 6.0f * unit_float(seed) - 3.0f;
            gamma[j] = 0.5f + unit_float(seed);
            sum += static_cast<double>(x[j]) * x[j];
        }
        const double inv = 1.0 / std::sqrt(sum / kRmsD + static_cast<double>(kRmsEps));
        for (uint32_t j = 0; j < kRmsD; ++j) expected[j] = x[j] * inv * gamma[j];
    }
};

// Fills the output with NaN, runs `launch` once (it returns when the kernel is done) and compares.
template <class Launch>
void verify_rms(sycl::queue& q, const RmsData& data, float* d_out, const std::string& path, const Launch& launch,
                Report& report) {
    std::vector<float> host(kRmsD, std::numeric_limits<float>::quiet_NaN());
    q.memcpy(d_out, host.data(), kRmsD * sizeof(float));
    q.wait_and_throw();
    launch();
    q.memcpy(host.data(), d_out, kRmsD * sizeof(float));
    q.wait_and_throw();

    Verification v{path, 0, 0.0, false};
    for (uint32_t j = 0; j < kRmsD; ++j) {
        // By bits: std::isfinite is folded away when the file is built with fast math.
        if ((std::bit_cast<uint32_t>(host[j]) & 0x7f800000u) == 0x7f800000u) {
            ++v.nonfinite;
            continue;
        }
        const double err = std::abs(static_cast<double>(host[j]) - data.expected[j]);
        v.max_rel_err = std::max(v.max_rel_err, err / std::max(std::abs(data.expected[j]), 1.0e-30));
    }
    v.ok = v.nonfinite == 0 && v.max_rel_err <= kRmsTolerance;
    report.checks.push_back(v);
    if (!v.ok) throw std::runtime_error("rms_norm_row gives wrong output through " + path);
}

// ---- the matrix ---------------------------------------------------------------------------------

void print_cell(const Cell& c) {
    std::fprintf(stderr, "%-13s %-21s N=%-4d submit %8.3f  wall %8.3f", c.kernel.c_str(), c.config.c_str(), c.n,
                 median(c.submit), median(c.wall));
    if (!c.append.empty()) std::fprintf(stderr, "  append %8.3f", median(c.append));
    if (!c.dur.empty()) std::fprintf(stderr, "  gpu %8.3f", median(c.dur));
    if (!c.gap.empty()) std::fprintf(stderr, "  gap %8.3f", median(c.gap));
    std::fprintf(stderr, " us\n");
}

template <class Kernel>
void run_matrix(const Env& env, const KernelCase<Kernel>& k, const Options& o, Report& report) {
    const auto measure = [&](const char* config, const auto& body) {
        for (const int n : kBurstSizes) {
            Cell cell;
            cell.config = config;
            cell.kernel = k.name;
            cell.n = n;
            body(cell);
            print_cell(cell);
            report.cells.push_back(std::move(cell));
        }
    };
    if (o.mode != "l0_only") {
        measure("sycl_prof_off", [&](Cell& c) { run_sycl(env, k, SyclMode::prof_off, o, c); });
        measure("sycl_prof_on", [&](Cell& c) { run_sycl(env, k, SyclMode::prof_on, o, c); });
        measure("sycl_prof_on_no_store", [&](Cell& c) { run_sycl(env, k, SyclMode::prof_on_no_store, o, c); });
    }
    if (o.mode != "sycl_only") {
        measure("l0_imm_prof_off", [&](Cell& c) { run_l0(env, k.l0, true, false, o, c); });
        measure("l0_imm_prof_on", [&](Cell& c) { run_l0(env, k.l0, true, true, o, c); });
        measure("l0_reg_prof_off", [&](Cell& c) { run_l0(env, k.l0, false, false, o, c); });
        measure("l0_reg_prof_on", [&](Cell& c) { run_l0(env, k.l0, false, true, o, c); });
    }
}

void probe(const Options& o, Report& report) {
    const Env env = open_device(o, report);
    std::fprintf(stderr, "%s at %s, driver %s\n", report.device_name.c_str(), report.bdf.c_str(),
                 report.sycl_driver_version.c_str());

    const RmsData data;
    const Usm d_x(sycl::malloc_device<float>(kRmsD, env.dev, env.ctx), env.ctx);
    const Usm d_gamma(sycl::malloc_device<float>(kRmsD, env.dev, env.ctx), env.ctx);
    const Usm d_out(sycl::malloc_device<float>(kRmsD, env.dev, env.ctx), env.ctx);

    const auto empty = make_case(env, "empty_kernel", EmptyKernel{}, 1, {}, report);
    const auto rms = make_case(env, "rms_norm_row", RmsNormRowKernel{d_x.p, d_gamma.p, d_out.p}, kRmsWg,
                               {d_x.p, d_gamma.p, d_out.p}, report);
    {
        sycl::queue q(env.ctx, env.dev, rethrow_async, sycl::property_list{sycl::property::queue::in_order{}});
        const SyclDrain drain{q};
        q.memcpy(d_x.p, data.x.data(), kRmsD * sizeof(float));
        q.memcpy(d_gamma.p, data.gamma.data(), kRmsD * sizeof(float));
        q.wait_and_throw();
        if (o.mode != "l0_only")
            verify_rms(q, data, d_out.p, "sycl", [&] {
                q.parallel_for(rms.range, rms.functor);
                q.wait_and_throw();
            }, report);
        if (o.mode != "sycl_only")
            for (const bool immediate : {true, false})
                verify_rms(q, data, d_out.p, immediate ? "l0_imm" : "l0_reg", [&] {
                    bind(rms.l0);
                    Lane lane(immediate);
                    lane.create(env, 0);
                    lane.run_plain(rms.l0, 1);
                }, report);
    }

    report.global_timestamps_call_us = global_timestamps_cost(env);
    run_matrix(env, empty, o, report);
    run_matrix(env, rms, o, report);
}

// ---- output -------------------------------------------------------------------------------------

std::string env_json() {
    std::string r = "{";
    const char* sep = "";
    for (const char* name :
         {"ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR", "UR_L0_USE_IMMEDIATE_COMMANDLISTS",
          "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS", "UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH",
          "SYCL_UR_USE_LEVEL_ZERO_V2", "ZE_ENABLE_PCI_ID_DEVICE_ORDER", "LD_LIBRARY_PATH"}) {
        const char* value = std::getenv(name);
        r += std::string(sep) + "\n      \"" + name + "\": " + (value ? quoted(value) : "null");
        sep = ",";
    }
    return r + "\n    }";
}

std::string cell_json(const Cell& c) {
    std::ostringstream js;
    js << "    {\"config\": " << quoted(c.config) << ", \"kernel\": " << quoted(c.kernel) << ", \"n\": " << c.n
       << ", \"sycl_native_queue\": " << (c.native_queue.empty() ? "null" : quoted(c.native_queue))
       << ",\n     \"host_submit_us_per_op\": " << stats_json(c.submit)
       << ",\n     \"append_only_us_per_op\": " << stats_json(c.append)
       << ",\n     \"burst_wall_us_per_op\": " << stats_json(c.wall)
       << ",\n     \"gpu_kernel_dur_us\": " << stats_json(c.dur)
       << ",\n     \"gpu_inter_kernel_gap_us\": " << stats_json(c.gap)
       << ",\n     \"timestamps_expected\": " << c.expected_timestamps
       << ", \"timestamps_invalid\": " << c.invalid_timestamps << ", \"zero_durations\": " << c.zero_durations
       << ", \"nonpositive_gaps\": " << c.nonpositive_gaps
       << ",\n     \"raw_host_submit_us_per_op\": " << raw_json(c.submit)
       << ",\n     \"raw_burst_wall_us_per_op\": " << raw_json(c.wall) << "}";
    return js.str();
}

std::string report_json(const Options& o, const Report& r, bool ok) {
    std::ostringstream js;
    js << "{\n  \"probe\": \"neo40734_launch\", \"label\": " << quoted(o.label) << ", \"ok\": " << json_bool(ok)
       << ", \"error\": " << (r.error.empty() ? "null" : quoted(r.error))
       << ", \"teardown_ok\": " << json_bool(g_teardown_ok) << ",\n  \"provenance\": {\n    \"device\": "
       << quoted(r.device_name) << ", \"bdf\": " << quoted(r.bdf) << ", \"vendor_id\": " << r.vendor_id
       << ", \"device_id\": " << r.device_id << ",\n    \"sycl_driver_version\": " << quoted(r.sycl_driver_version)
       << ", \"ze_driver_version\": " << r.driver_version << ", \"ze_driver_version_decoded\": \""
       << (r.driver_version >> 24) << "." << ((r.driver_version >> 16) & 0xffu) << "." << (r.driver_version & 0xffffu)
       << "\", \"ze_api_version\": \"" << ZE_MAJOR_VERSION(r.api_version) << "." << ZE_MINOR_VERSION(r.api_version)
       << "\",\n    \"compiler\": " << quoted(__VERSION__) << ",\n    \"env\": " << env_json()
       << ",\n    \"loaded_libraries\": [";
    const char* sep = "";
    for (const std::string& lib : r.libraries) {
        js << sep << "\n      " << quoted(lib);
        sep = ",";
    }
    js << "]\n  },\n  \"settings\": {\"mode\": " << quoted(o.mode) << ", \"reps\": " << o.reps
       << ", \"warmup_bursts\": " << o.warmup << ", \"prewarm_launches\": " << kPrewarm << ", \"device_index\": "
       << o.device << ",\n    \"sycl_ordering\": \"in_order queue\", \"l0_ordering\": \"IN_ORDER command list flag, no "
          "wait events\",\n    \"l0_event_scope\": \"HOST on the last event of a burst, none on the others\"},\n"
       << "  \"timestamps\": {\"kernelTimestampValidBits\": " << r.clock.valid_bits
       << ", \"timerResolution_ns\": " << r.clock.resolution_ns
       << ", \"timerResolution_cycles_per_sec\": " << r.clock.cycles_per_sec
       << ", \"ns_per_tick_used\": " << number(r.clock.ns_per_tick)
       << ",\n    \"l0_duration_formula\": \"(((global.kernelEnd & mask) - (global.kernelStart & mask)) & mask) * "
          "ns_per_tick / 1000, mask = 2^kernelTimestampValidBits - 1\",\n"
       << "    \"l0_gap_formula\": \"sign_extend((global.kernelStart[i] & mask) - (global.kernelEnd[i-1] & mask), "
          "kernelTimestampValidBits) * ns_per_tick / 1000\",\n"
       << "    \"sycl_formula\": \"(command_end - command_start) / 1000 and (command_start[i] - command_end[i-1]) / "
          "1000, in the runtime's ns\",\n"
       << "    \"zeDeviceGetGlobalTimestamps_call_us\": " << number(r.global_timestamps_call_us)
       << "},\n  \"kernels\": [";
    sep = "";
    for (const KernelFacts& k : r.kernels) {
        js << sep << "\n    {\"name\": " << quoted(k.name) << ", \"num_args\": " << k.props.numKernelArgs
           << ", \"required_group_size_x\": " << k.props.requiredGroupSizeX
           << ", \"max_subgroup_size\": " << k.props.maxSubgroupSize << ", \"slm_bytes\": " << k.props.localMemSize
           << ", \"private_bytes\": " << k.props.privateMemSize << ", \"spill_bytes\": " << k.props.spillMemSize << "}";
        sep = ",";
    }
    js << "],\n  \"rms_norm_row_check\": [";
    sep = "";
    for (const Verification& v : r.checks) {
        js << sep << "\n    {\"path\": " << quoted(v.path) << ", \"ok\": " << json_bool(v.ok)
           << ", \"nonfinite\": " << v.nonfinite << ", \"max_rel_err\": " << std::scientific << std::setprecision(3)
           << v.max_rel_err << ", \"tolerance\": " << kRmsTolerance << std::defaultfloat << "}";
        sep = ",";
    }
    js << "],\n  \"cells\": [";
    sep = "\n";
    for (const Cell& c : r.cells) {
        js << sep << cell_json(c);
        sep = ",\n";
    }
    js << "\n  ]\n}\n";
    return js.str();
}

int run(const Options& o) {
    Report report;
    try {
        probe(o, report);
    } catch (const std::exception& e) {
        report.error = e.what();
        std::fprintf(stderr, "FAIL: %s\n", e.what());
    }
    report.libraries = loaded_libraries();
    bool any_invalid_ts = false;
    for (const Cell& c : report.cells) {
        if (c.invalid_timestamps > 0) {
            any_invalid_ts = true;
            break;
        }
    }
    if (any_invalid_ts && report.error.empty()) {
        report.error = "one or more timestamp queries failed";
    }
    const bool ok = report.error.empty() && g_teardown_ok;
    const std::string text = report_json(o, report, ok);
    if (o.out.empty()) {
        if (std::fputs(text.c_str(), stdout) == EOF || std::fflush(stdout) == EOF) {
            throw std::runtime_error("cannot write stdout");
        }
    } else {
        std::ofstream f(o.out, std::ios::trunc);
        f << text;
        f.close();
        if (!f) {
            std::fputs(text.c_str(), stdout);  // do not lose a finished measurement
            std::fflush(stdout);
            throw std::runtime_error("cannot write " + o.out);
        }
    }
    return ok ? 0 : 1;
}

}  // namespace neo40734

int main(int argc, char** argv) {
    try {
        return neo40734::run(neo40734::parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "probe_neo40734_launch: %s\n", e.what());
        return 2;
    }
}
