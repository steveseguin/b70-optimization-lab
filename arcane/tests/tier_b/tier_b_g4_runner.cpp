// G4 Tier B runner: drives libarcane_tier_b_v0.so on one card through plain Level Zero. It links neither libsycl nor
// libur; run_tier_b_g4.sh asserts that with ldd.
//
//   tier_b_g4_runner --zebin-simt <path> --zebin-esimd <path> --expect-bdf <bdf> [--list-mode imm|reg]
//                    [--compare-dump <tier_a_bin>] [--dump-out <path>] [--json <path>] [--iters N] [--reps R]
//   tier_b_g4_runner --check-only --zebin-simt <path> --zebin-esimd <path>    the facade's .zebin check, no driver call
//   tier_b_g4_runner --list-devices       one "<ordinal> <bdf>" line per visible GPU; runs nothing
//
// Checks: bad calls are refused by the live driver's answers, those with another context's list, event or buffer
// included; the explicit event chain vec_scale_add -> ev1 -> rms_norm_row -> ev2 gives the fused span's bits; and all
// outputs match the host oracles, Tier A and a repeat.
//
// Exit code: 0 all checks passed, 1 a check failed, 2 bad usage or a runtime error, 4 the command list could not be
// drained or an object not destroyed. After 4 the card may still be busy: start nothing else on it.
#ifndef TIER_B_V0_HOST_ONLY
#define TIER_B_V0_HOST_ONLY
#endif
#include "../../include/kernels/tier_b/tier_b_v0_kernels.hpp"
#include "../../include/tier_b/arcane_tier_b_v0.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fx = tier_b_v0::host;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kSingleSamples = 100;
constexpr int kExitTeardown = 4;
bool teardown_failed = false;  // set on every path, also while an exception unwinds, and read last by main
constexpr uint64_t kWaitNs = 30'000'000'000ull;  // a hung card must fail the run, not block it forever

void ze(ze_result_t r, const char* what) {
    if (r == ZE_RESULT_SUCCESS) return;
    char code[32];
    std::snprintf(code, sizeof code, " failed: 0x%x", static_cast<unsigned>(r));
    throw std::runtime_error(what + std::string(code));
}
#define ZE_CALL(fn, ...) ze(fn(__VA_ARGS__), #fn)
void facade(arcane_tb_status_t s, const char* what) {
    if (s != ARCANE_TB_OK) throw std::runtime_error(std::string(what) + ": " + arcane_tb_status_string(s));
}
#define TB_CALL(fn, ...) facade(fn(__VA_ARGS__), #fn)

template <class T>
T described(ze_structure_type_t type) {
    T t{};
    t.stype = type;
    return t;
}

// ---- device lookup ----------------------------------------------------------------------------

struct Card {
    ze_driver_handle_t driver;
    ze_device_handle_t device;
    std::string bdf;
};

std::string format_bdf(uint32_t domain, uint32_t bus, uint32_t dev, uint32_t fn) {
    char s[48];
    std::snprintf(s, sizeof s, "%04x:%02x:%02x.%x", domain, bus, dev, fn);
    return s;
}

std::vector<Card> list_cards() {
    ZE_CALL(zeInit, ZE_INIT_FLAG_GPU_ONLY);
    uint32_t nd = 0;
    ZE_CALL(zeDriverGet, &nd, nullptr);
    std::vector<ze_driver_handle_t> drivers(nd);
    ZE_CALL(zeDriverGet, &nd, drivers.data());
    std::vector<Card> cards;
    for (ze_driver_handle_t driver : drivers) {
        uint32_t n = 0;
        ZE_CALL(zeDeviceGet, driver, &n, nullptr);
        std::vector<ze_device_handle_t> devices(n);
        ZE_CALL(zeDeviceGet, driver, &n, devices.data());
        for (ze_device_handle_t device : devices) {
            auto props = described<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
            ZE_CALL(zeDeviceGetProperties, device, &props);
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;
            auto pci = described<ze_pci_ext_properties_t>(ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES);
            const bool known = zeDevicePciGetPropertiesExt(device, &pci) == ZE_RESULT_SUCCESS;
            const auto& a = pci.address;
            cards.push_back({driver, device, known ? format_bdf(a.domain, a.bus, a.device, a.function) : "unknown"});
        }
    }
    return cards;
}

Card find_card(const std::string& bdf) {
    std::string seen;
    for (const Card& c : list_cards()) {
        if (c.bdf == bdf) return c;
        seen += " " + c.bdf;
    }
    throw std::runtime_error("no Level Zero GPU at " + bdf + "; visible:" + (seen.empty() ? " none" : seen));
}

struct Queues {
    uint32_t compute = 0;
    int copy_only = -1;  // -1: the device has none
};
Queues find_queues(ze_device_handle_t device) {
    uint32_t n = 0;
    ZE_CALL(zeDeviceGetCommandQueueGroupProperties, device, &n, nullptr);
    std::vector<ze_command_queue_group_properties_t> groups(
        n, described<ze_command_queue_group_properties_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES));
    ZE_CALL(zeDeviceGetCommandQueueGroupProperties, device, &n, groups.data());
    Queues q;
    bool found = false;
    for (uint32_t i = 0; i < n; ++i) {
        const bool compute = groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
        if (compute && !std::exchange(found, true)) q.compute = i;
        if (!compute && q.copy_only < 0) q.copy_only = static_cast<int>(i);
    }
    if (!found) throw std::runtime_error("no compute queue group");
    return q;
}

// ---- harness ----------------------------------------------------------------------------------

// Destroys handles in reverse order of creation. A failed step stops the rest: after a failed drain the
// GPU may still use them, and process exit is the safe way to release them.
class Teardown {
public:
    void add(const char* what, std::function<bool()> fn) { steps_.push_back({what, std::move(fn)}); }
    bool run() {
        while (!steps_.empty()) {
            const auto [what, fn] = std::move(steps_.back());
            steps_.pop_back();
            if (!fn()) {
                std::fprintf(stderr, "teardown: %s failed\n", what);
                steps_.clear();
                teardown_failed = true;
            }
        }
        return !teardown_failed;
    }
    ~Teardown() { run(); }

private:
    struct Step {
        const char* what;
        std::function<bool()> fn;
    };
    std::vector<Step> steps_;
};

struct Options {
    std::string simt, esimd, bdf, compare, dump, json;
    bool immediate = true, list_devices = false, check_only = false;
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
        if (flag == "--list-devices") {
            o.list_devices = true;
            continue;
        }
        if (flag == "--check-only") {
            o.check_only = true;
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value or unknown option: " + flag);
        const std::string value = argv[++i];
        if (flag == "--zebin-simt") o.simt = value;
        else if (flag == "--zebin-esimd") o.esimd = value;
        else if (flag == "--expect-bdf") o.bdf = value;
        else if (flag == "--compare-dump") o.compare = value;
        else if (flag == "--dump-out") o.dump = value;
        else if (flag == "--json") o.json = value;
        else if (flag == "--iters") o.iters = positive(flag, value);
        else if (flag == "--reps") o.reps = positive(flag, value);
        else if (flag == "--list-mode" && (value == "imm" || value == "reg")) o.immediate = value == "imm";
        else throw std::invalid_argument("unknown option or value: " + flag + " " + value);
    }
    if (!o.list_devices && (o.simt.empty() || o.esimd.empty() || (o.bdf.empty() && !o.check_only)))
        throw std::invalid_argument("--zebin-simt, --zebin-esimd and --expect-bdf are required");
    return o;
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

std::string quoted(const std::string& s) {
    std::string r = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        r += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
    }
    return r + '"';
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> v((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f || v.empty()) throw std::runtime_error("cannot read " + path);
    return v;
}
void write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

// An event pool and the devices it was created for. The driver reports a pool's context but not its devices, so they are
// stated here, by the same list that goes to zeEventPoolCreate, and checked before the events are used on a device.
struct EventPool {
    ze_event_pool_handle_t handle = nullptr;
    ze_context_handle_t context = nullptr;
    std::vector<ze_device_handle_t> devices;
    std::vector<ze_event_handle_t> events;

    void require_member(ze_context_handle_t c, ze_device_handle_t device) const {
        ze_context_handle_t owner = nullptr;
        ZE_CALL(zeEventPoolGetContextHandle, handle, &owner);
        if (owner != c || context != c) throw std::runtime_error("the event pool belongs to another context");
        if (std::find(devices.begin(), devices.end(), device) == devices.end())
            throw std::runtime_error("the event pool was not created for this device");
        for (ze_event_handle_t e : events) {
            ze_event_pool_handle_t pool = nullptr;
            ZE_CALL(zeEventGetEventPool, e, &pool);
            if (pool != handle) throw std::runtime_error("an event is not from its declared pool");
        }
    }
};

// One compute command list, immediate or regular. Launch order comes only from events.
struct Lane {
    bool immediate = true;
    ze_command_list_handle_t list = nullptr;
    ze_command_queue_handle_t queue = nullptr;  // regular lists only

    void begin() const {
        if (!immediate) ZE_CALL(zeCommandListReset, list);
    }
    void submit() const {
        if (immediate) return;
        ZE_CALL(zeCommandListClose, list);
        ze_command_list_handle_t l = list;
        ZE_CALL(zeCommandQueueExecuteCommandLists, queue, 1, &l, nullptr);
    }
    ze_result_t drain() const {
        return immediate ? zeCommandListHostSynchronize(list, kWaitNs) : zeCommandQueueSynchronize(queue, kWaitNs);
    }
    void wait() const { ze(drain(), "waiting for the command list"); }
};

struct Timing {
    const char* op;
    int launches;
    double single_us, submit_us, wall_us;  // per operation; an operation is `launches` launches
};

// Records one operation: launch i waits for the event before it and signals events[i].
using Record = std::function<void(ze_event_handle_t before, ze_event_handle_t* events)>;

// Whether the two files hold exactly the kernels they should, each with the contract the facade expects.
int check_only(const Options& o) {
    const std::pair<const std::string&, uint32_t> files[] = {
        {o.simt, ARCANE_TB_KERNEL_RMS_NORM | ARCANE_TB_KERNEL_FUSED_RESIDUAL_RMS_NORM},
        {o.esimd, ARCANE_TB_KERNEL_VEC_SCALE_ADD}};
    int rc = 0;
    for (const auto& [path, want] : files) {
        const std::vector<uint8_t> zebin = read_file(path);
        uint32_t kernels = 0;
        const arcane_tb_status_t s = arcane_tb_zebin_check(zebin.data(), zebin.size(), &kernels);
        std::printf("%s: %s, kernels 0x%x, expected 0x%x\n", path.c_str(), arcane_tb_status_string(s), kernels, want);
        if (s != ARCANE_TB_OK || kernels != want) rc = 1;
    }
    return rc;
}

int run(const Options& o) {
    std::vector<float> tier_a;
    if (!o.compare.empty()) {
        const std::vector<uint8_t> raw = read_file(o.compare);
        if (raw.size() != fx::kResultFloats * sizeof(float))
            throw std::runtime_error(o.compare + " is not a result dump of " + std::to_string(fx::kResultFloats) + " floats");
        tier_a.resize(fx::kResultFloats);
        std::memcpy(tier_a.data(), raw.data(), raw.size());
    }
    const std::vector<uint8_t> simt = read_file(o.simt), esimd = read_file(o.esimd);
    const Card card = find_card(o.bdf);
    const ze_device_handle_t device = card.device;
    auto dp = described<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
    ZE_CALL(zeDeviceGetProperties, device, &dp);
    auto drv = described<ze_driver_properties_t>(ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES);
    ZE_CALL(zeDriverGetProperties, card.driver, &drv);
    const Queues queues = find_queues(device);

    Teardown teardown;
    const auto make_context = [&] {
        const auto cd = described<ze_context_desc_t>(ZE_STRUCTURE_TYPE_CONTEXT_DESC);
        ze_context_handle_t c = nullptr;
        ZE_CALL(zeContextCreate, card.driver, &cd, &c);
        teardown.add("zeContextDestroy", [c] { return zeContextDestroy(c) == ZE_RESULT_SUCCESS; });
        return c;
    };
    const ze_context_handle_t context = make_context(), other_context = make_context();

    // Buffers.
    const auto alloc = [&](size_t floats, bool host, ze_context_handle_t c) {
        const auto dd = described<ze_device_mem_alloc_desc_t>(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
        const auto hd = described<ze_host_mem_alloc_desc_t>(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC);
        void* p = nullptr;
        if (host) ZE_CALL(zeMemAllocHost, c, &hd, floats * sizeof(float), ARCANE_TB_BUFFER_ALIGN, &p);
        else ZE_CALL(zeMemAllocDevice, c, &dd, floats * sizeof(float), ARCANE_TB_BUFFER_ALIGN, device, &p);
        teardown.add("zeMemFree", [c, p] { return zeMemFree(c, p) == ZE_RESULT_SUCCESS; });
        return static_cast<float*>(p);
    };
    constexpr size_t N = fx::kVecN, K = fx::kK, R = fx::kResultFloats, kInputs = 3 * N + K;
    float* const h_in = alloc(kInputs, true, context);
    float* const h_out = alloc(R, true, context);
    float* const d_in = alloc(kInputs, false, context);
    float* const d_out = alloc(R, false, context);
    float* const foreign = alloc(N, false, other_context);
    const auto inputs = [](float* base) {
        struct { float *x, *rx, *ry, *gamma; } in{base, base + N, base + 2 * N, base + 3 * N};
        return in;
    };
    const auto h = inputs(h_in);
    const auto d = inputs(d_in);
    const auto out = [d_out](fx::Section s) { return d_out + size_t{s} * N; };
    fx::fill_inputs(h.x, h.gamma, h.rx, h.ry);
    std::vector<float> expected(R);
    fx::run_oracles(h.x, h.gamma, h.rx, h.ry, expected.data());

    // Modules and plans. The SIMT and ESIMD kernels live in separate .zebin files.
    const auto load = [&](const std::vector<uint8_t>& zebin) {
        arcane_tb_module_t* m = nullptr;
        TB_CALL(arcane_tb_module_create, nullptr, context, device, zebin.data(), zebin.size(), &m);
        teardown.add("arcane_tb_module_destroy", [m] { return arcane_tb_module_destroy(m) == ARCANE_TB_OK; });
        return m;
    };
    arcane_tb_module_t *const m_simt = load(simt), *const m_esimd = load(esimd);
    const auto keep = [&](arcane_tb_plan_t* p) {
        teardown.add("arcane_tb_plan_destroy", [p] { return arcane_tb_plan_destroy(p) == ARCANE_TB_OK; });
        size_t scratch = 1;
        TB_CALL(arcane_tb_plan_workspace_bytes, p, &scratch);
        if (scratch) throw std::runtime_error("a plan asks for scratch memory");
        return p;
    };
    arcane_tb_plan_t *p_rms = nullptr, *p_vec = nullptr, *p_fused = nullptr;
    TB_CALL(arcane_tb_plan_create_rms_norm, m_simt, fx::kRows, fx::kK, fx::kEps, &p_rms);
    keep(p_rms);
    TB_CALL(arcane_tb_plan_create_vec_scale_add, m_esimd, fx::kVecN, fx::kAlpha, &p_vec);
    keep(p_vec);
    TB_CALL(arcane_tb_plan_create_fused_residual_rms_norm, m_simt, fx::kRows, fx::kK, fx::kAlpha, fx::kEps, &p_fused);
    keep(p_fused);

    // Lists: a synchronous one for copies, the measured one, and idle ones for the refusal test.
    const auto destroy_list = [&](ze_command_list_handle_t l) {
        teardown.add("zeCommandListDestroy", [l] { return zeCommandListDestroy(l) == ZE_RESULT_SUCCESS; });
        return l;
    };
    const auto immediate_list = [&](ze_command_queue_mode_t mode) {
        auto qd = described<ze_command_queue_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC);
        qd.ordinal = queues.compute;
        qd.mode = mode;
        ze_command_list_handle_t l = nullptr;
        ZE_CALL(zeCommandListCreateImmediate, context, device, &qd, &l);
        return destroy_list(l);
    };
    const auto regular_list = [&](ze_context_handle_t c, uint32_t ordinal) {
        auto ld = described<ze_command_list_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC);
        ld.commandQueueGroupOrdinal = ordinal;
        ze_command_list_handle_t l = nullptr;
        ZE_CALL(zeCommandListCreate, c, device, &ld, &l);
        return destroy_list(l);
    };
    const ze_command_list_handle_t copies = immediate_list(ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS);
    const auto copy = [&](float* to, const float* from, size_t n) {
        ZE_CALL(zeCommandListAppendMemoryCopy, copies, to, from, n * sizeof(float), nullptr, 0, nullptr);
    };
    Lane lane;
    lane.immediate = o.immediate;
    if (o.immediate) {
        lane.list = immediate_list(ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS);
    } else {
        auto qd = described<ze_command_queue_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC);
        qd.ordinal = queues.compute;
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        ZE_CALL(zeCommandQueueCreate, context, device, &qd, &lane.queue);
        teardown.add("zeCommandQueueDestroy", [q = lane.queue] { return zeCommandQueueDestroy(q) == ZE_RESULT_SUCCESS; });
        lane.list = regular_list(context, queues.compute);
    }

    // Only the last event of a pool is read by the host, so only that one makes writes visible to it.
    const auto make_pool = [&](ze_context_handle_t c, uint32_t count) {
        auto pd = described<ze_event_pool_desc_t>(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC);
        pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        pd.count = count;
        EventPool pool;
        pool.context = c;
        ze_device_handle_t dev = device;
        ZE_CALL(zeEventPoolCreate, c, &pd, 1, &dev, &pool.handle);  // for exactly this one device, not for "all"
        pool.devices = {dev};
        teardown.add("zeEventPoolDestroy", [h = pool.handle] { return zeEventPoolDestroy(h) == ZE_RESULT_SUCCESS; });
        for (uint32_t i = 0; i < count; ++i) {
            auto ed = described<ze_event_desc_t>(ZE_STRUCTURE_TYPE_EVENT_DESC);
            ed.index = i;
            ed.signal = i + 1 == count ? ZE_EVENT_SCOPE_FLAG_HOST : 0;
            ze_event_handle_t e = nullptr;
            ZE_CALL(zeEventCreate, pool.handle, &ed, &e);
            teardown.add("zeEventDestroy", [e] { return zeEventDestroy(e) == ZE_RESULT_SUCCESS; });
            pool.events.push_back(e);
        }
        pool.require_member(c, device);
        return pool;
    };
    EventPool chain_pool = make_pool(context, 2), burst_pool = make_pool(context, 2 * static_cast<uint32_t>(o.iters));
    std::vector<ze_event_handle_t>&chain = chain_pool.events, &events = burst_pool.events;  // chain: ev1, ev2
    const ze_event_handle_t foreign_event = make_pool(other_context, 1).events[0];
    // Runs before everything above is destroyed: the GPU may still be using it.
    teardown.add("drain", [lane] { return lane.drain() == ZE_RESULT_SUCCESS; });

    // All outputs become NaN, so a launch that did not run cannot pass, neither the first time nor in the repeat.
    const auto poison = [&] {
        std::fill_n(h_out, R, std::numeric_limits<float>::quiet_NaN());
        copy(d_out, h_out, R);
    };
    copy(d_in, h_in, kInputs);
    poison();

    // ---- refusals on the live driver. The lists are never executed, so a call that slips through is counted and
    // cannot reach the GPU.
    const ze_command_list_handle_t idle = regular_list(context, queues.compute);
    int refusals = 0, refused = 0;
    const auto vec_call = [&](ze_command_list_handle_t list, const float* x, float* y_out, ze_event_handle_t signal) {
        return arcane_tb_append_vec_scale_add(p_vec, list, x, d.ry, y_out, signal, 0, nullptr);
    };
    const auto must_refuse = [&](const char* what, arcane_tb_status_t got, arcane_tb_status_t want) {
        ++refusals;
        if (got == want) ++refused;
        else
            std::fprintf(stderr, "refusal test: %s: got '%s', want '%s'\n", what, arcane_tb_status_string(got),
                         arcane_tb_status_string(want));
    };
    float* const y = out(fx::kVecOut);
    alignas(64) static float not_usm[16] = {};
    must_refuse("null list", vec_call(nullptr, d.rx, y, nullptr), ARCANE_TB_ERR_INVALID_ARG);
    must_refuse("misaligned", vec_call(idle, d.rx + 1, y, nullptr), ARCANE_TB_ERR_ALIGNMENT);
    must_refuse("overlap", vec_call(idle, d.rx, d.rx + 16, nullptr), ARCANE_TB_ERR_OVERLAP);
    must_refuse("ordinary memory", vec_call(idle, not_usm, y, nullptr), ARCANE_TB_ERR_AFFINITY);
    must_refuse("past the allocation", vec_call(idle, d.gamma, y, nullptr), ARCANE_TB_ERR_SHAPE);
    must_refuse("list of another context", vec_call(regular_list(other_context, queues.compute), d.rx, y, nullptr),
                ARCANE_TB_ERR_AFFINITY);
    must_refuse("event of another context", vec_call(idle, d.rx, y, foreign_event), ARCANE_TB_ERR_AFFINITY);
    if (queues.copy_only >= 0)
        must_refuse("copy queue", vec_call(regular_list(context, static_cast<uint32_t>(queues.copy_only)), d.rx, y, nullptr),
                    ARCANE_TB_ERR_AFFINITY);
    // Probe foreign-context device USM on the same device. Per-context-tracking drivers return ARCANE_TB_ERR_AFFINITY;
    // Intel NEO v1.x (verified on 17014558 / 26.44) tracks device USM driver-wide and returns ARCANE_TB_OK. Record the
    // observed behavior and fail only on unexpected error codes.
    const arcane_tb_status_t foreign_in = vec_call(idle, foreign, y, nullptr);
    const arcane_tb_status_t foreign_out = vec_call(idle, d.rx, foreign, nullptr);
    const bool foreign_refused = foreign_in == ARCANE_TB_ERR_AFFINITY && foreign_out == ARCANE_TB_ERR_AFFINITY;
    const bool foreign_probe_valid = foreign_refused || (foreign_in == ARCANE_TB_OK && foreign_out == ARCANE_TB_OK);
    if (!foreign_refused)
        std::fprintf(stderr, "note: driver tracks USM across contexts on same device (foreign_context_usm in='%s', out='%s'); caller-enforced on this driver\n",
                     arcane_tb_status_string(foreign_in), arcane_tb_status_string(foreign_out));

    // ---- the operations
    const auto rms = [&](const float* x, fx::Section to, ze_event_handle_t before, ze_event_handle_t after) {
        TB_CALL(arcane_tb_append_rms_norm, p_rms, lane.list, x, d.gamma, out(to), after, before ? 1 : 0, before ? &before : nullptr);
    };
    const auto vec = [&](ze_event_handle_t before, ze_event_handle_t after) {
        TB_CALL(arcane_tb_append_vec_scale_add, p_vec, lane.list, d.rx, d.ry, y, after, before ? 1 : 0, before ? &before : nullptr);
    };
    const Record r_rms = [&](ze_event_handle_t before, ze_event_handle_t* e) { rms(d.x, fx::kRmsOut, before, e[0]); };
    const Record r_vec = [&](ze_event_handle_t before, ze_event_handle_t* e) { vec(before, e[0]); };
    const Record r_unfused = [&](ze_event_handle_t before, ze_event_handle_t* e) {
        vec(before, e[0]);
        rms(y, fx::kChainOut, e[0], e[1]);
    };
    const Record r_fused = [&](ze_event_handle_t before, ze_event_handle_t* e) {
        TB_CALL(arcane_tb_append_fused_residual_rms_norm, p_fused, lane.list, d.rx, d.ry, d.gamma, out(fx::kFusedY),
                out(fx::kFusedOut), e[0], before ? 1 : 0, before ? &before : nullptr);
    };
    const auto reset = [](const std::vector<ze_event_handle_t>& all) {
        for (ze_event_handle_t e : all) ZE_CALL(zeEventHostReset, e);
    };
    const auto read_back = [&] {
        copy(h_out, d_out, R);
        return std::vector<float>(h_out, h_out + R);
    };

    // ---- the explicit chain: vec_scale_add signals ev1, rms_norm_row waits for ev1 and signals ev2. Its inputs are
    // still NaN, so running out of order would show.
    lane.begin();
    r_unfused(nullptr, chain.data());
    lane.submit();
    ZE_CALL(zeEventHostSynchronize, chain[1], kWaitNs);
    const ze_result_t ev1_status = zeEventQueryStatus(chain[0]);
    if (ev1_status != ZE_RESULT_NOT_READY) ze(ev1_status, "zeEventQueryStatus");
    lane.wait();
    const std::vector<float> after_chain = read_back();
    const size_t chain_wrong =
        fx::compare_bits(after_chain.data() + fx::kVecOut * N, expected.data() + fx::kFusedY * N, N).total +
        fx::compare_bits(after_chain.data() + fx::kChainOut * N, expected.data() + fx::kFusedOut * N, N).total;
    const bool chain_ok = ev1_status == ZE_RESULT_SUCCESS && chain_wrong == 0;

    const auto run_once = [&](const Record& record, ze_event_handle_t* e) {
        reset(chain);
        lane.begin();
        record(nullptr, e);
        lane.submit();
        ZE_CALL(zeEventHostSynchronize, chain[1], kWaitNs);
        lane.wait();
    };
    run_once(r_rms, &chain[1]);
    run_once(r_fused, &chain[1]);
    const std::vector<float> first = read_back();

    // ---- timing. A burst is a serial chain, like the Tier A in-order queue. It ends at the pool's last event, the
    // only one with host scope.
    const auto measure = [&](const char* name, int launches, const Record& record) {
        const auto burst = [&] {
            ze_event_handle_t* e = events.data() + events.size() - static_cast<size_t>(launches) * o.iters;
            for (int i = 0; i < o.iters; ++i, e += launches) record(i ? e[-1] : nullptr, e);
        };
        reset(events);
        lane.begin();
        burst();  // warm up clocks
        lane.submit();
        lane.wait();
        std::vector<double> single, submit, wall;
        for (int i = 0; i < kSingleSamples; ++i) {
            for (int l = 1; l <= launches; ++l) ZE_CALL(zeEventHostReset, events[events.size() - l]);
            const auto t0 = Clock::now();
            lane.begin();
            record(nullptr, events.data() + events.size() - launches);
            lane.submit();
            ZE_CALL(zeEventHostSynchronize, events.back(), kWaitNs);
            single.push_back(micros(t0, Clock::now()));
            lane.wait();
        }
        for (int r = 0; r < o.reps; ++r) {
            reset(events);
            lane.begin();
            const auto t0 = Clock::now();
            burst();
            lane.submit();
            const auto t1 = Clock::now();
            ZE_CALL(zeEventHostSynchronize, events.back(), kWaitNs);
            const auto t2 = Clock::now();
            lane.wait();
            submit.push_back(micros(t0, t1) / o.iters);
            wall.push_back(micros(t0, t2) / o.iters);
        }
        return Timing{name, launches, median(single), median(submit), median(wall)};
    };
    const Timing timings[] = {measure("rms_norm_row", 1, r_rms), measure("vec_scale_add", 1, r_vec),
                              measure("unfused_vec_then_rms", 2, r_unfused),
                              measure("fused_residual_rms_norm", 1, r_fused)};
    const std::vector<float> timed = read_back();  // what the last timed launches left
    poison();
    run_once(r_rms, &chain[1]);
    run_once(r_unfused, chain.data());
    run_once(r_fused, &chain[1]);
    const std::vector<float> last = read_back();

    const auto oracle = fx::compare_bits(first.data(), expected.data(), R);
    const size_t repeat_wrong =
        fx::compare_bits(first.data(), timed.data(), R).total + fx::compare_bits(first.data(), last.data(), R).total;
    fx::BitDiff versus_a;
    if (!tier_a.empty()) versus_a = fx::compare_bits(first.data(), tier_a.data(), R);
    // Fused against unfused, as measured on the card: the two output pairs.
    const size_t fused_wrong = fx::compare_bits(first.data() + fx::kFusedY * N, first.data() + fx::kVecOut * N, N).total +
                               fx::compare_bits(first.data() + fx::kFusedOut * N, first.data() + fx::kChainOut * N, N).total;
    if (!o.dump.empty()) write_file(o.dump, first.data(), R * sizeof(float));
    const bool torn_down = teardown.run();
    const bool ok = !oracle.total && !repeat_wrong && !versus_a.total && !fused_wrong && chain_ok &&
                    refused == refusals && foreign_probe_valid && torn_down;

    std::ostringstream js;
    const auto flag = [](bool b) { return b ? "true" : "false"; };
    js << "{\n  \"tier\": \"B\", \"ok\": " << flag(ok) << ", \"bdf\": " << quoted(card.bdf) << ", \"device\": "
       << quoted(dp.name) << ", \"driver_version\": " << drv.driverVersion << ",\n  \"zebin_simt\": " << quoted(o.simt)
       << ", \"zebin_esimd\": " << quoted(o.esimd) << ",\n  \"list_mode\": \"" << (o.immediate ? "imm" : "reg")
       << "\", \"ordering\": \"event_chain\", \"single_samples\": " << kSingleSamples << ", \"iters\": " << o.iters
       << ", \"reps\": " << o.reps << ",\n  \"output_floats\": " << R << ", \"compared_with_tier_a\": "
       << flag(!tier_a.empty()) << ", \"tier_a_bit_mismatches\": ";
    if (tier_a.empty()) js << "null";
    else js << versus_a.total;
    js << ",\n  \"oracle_bit_mismatches\": " << oracle.total << ", \"oracle_signed_zero_mismatches\": " << oracle.signed_zero
       << ", \"oracle_nan_payload_mismatches\": " << oracle.nan_payload << ", \"repeat_bit_mismatches\": " << repeat_wrong
       << ",\n  \"fused_vs_unfused_bit_mismatches\": " << fused_wrong << ", \"event_chain_ok\": " << flag(chain_ok)
       << ", \"event_chain_bit_mismatches\": " << chain_wrong << ",\n  \"bad_calls_refused\": " << refused
       << ", \"bad_calls\": " << refusals << ", \"foreign_context_usm\": " << quoted(arcane_tb_status_string(foreign_in))
       << ", \"foreign_context_usm_refused\": " << flag(foreign_refused)
       << ", \"teardown_ok\": " << flag(torn_down) << ",\n  \"ops\": [";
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
    if (versus_a.total) std::fprintf(stderr, "FAIL: %zu values differ from Tier A, first at %zu\n", versus_a.total, versus_a.first);
    if (!ok) std::fprintf(stderr, "FAIL: see the JSON\n");
    return !torn_down ? kExitTeardown : ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        if (o.list_devices) {
            int ordinal = 0;
            for (const Card& c : list_cards()) std::printf("%d %s\n", ordinal++, c.bdf.c_str());
            return ordinal ? 0 : 2;
        }
        return o.check_only ? check_only(o) : run(o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tier_b_g4_runner: %s\n", e.what());
        return teardown_failed ? kExitTeardown : 2;
    }
}
