#include "arcane_hybrid_runtime.hpp"
#include "ikc_q8_0_planar.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <numeric>
#include <sstream>

namespace {
using namespace arcane::hybrid;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #expr); } while (false)

constexpr uint32_t layers = 8, context = 256;
using Matrix = std::vector<float>;
using WaitTime = uint64_t (*)(ArcEvent);
using Snapshots = std::vector<std::vector<uint8_t>>;

ModelProfile model(uint32_t H) {
    ModelProfile profile;
    profile.hidden_size = H;
    profile.default_ctx_tokens = context;
    for (uint32_t i = 0; i < layers; ++i) {
        LayerProfile layer;
        layer.layer_idx = i;
        layer.weight_bytes = H * H / 32 * 34;
        // The final three layers have three times as many KV heads.
        layer.kv_bytes_per_token = (i < 5 ? 4 : 12) * 64 * 4;
        profile.layers.push_back(layer);
    }
    return profile;
}

// Only the deterministic weight seed/sequence is shared with the fixture.
// Construct the two planes directly, independently of the plugin's packer.
uint64_t advance(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}


std::vector<double> oracle(const Matrix& input, uint32_t H, uint32_t M) {
    std::vector<double> x(input.begin(), input.end()), y(input.size());
    const size_t blocks = H * H / 32;
    std::vector<uint8_t> planes(blocks * 34), raw(blocks * 34);
    for (uint32_t l = 0; l < layers; ++l) {
        uint64_t state = (l * 0x9e3779b1ULL) ^ (uint64_t{H} << 32) ^ 0x51ed270b;
        for (size_t b = 0; b < blocks; ++b) {
            state = advance(state + b);
            unsigned h = 0x2a00 + (state % 8) * 64;
            planes[H * H + 2 * b] = static_cast<uint8_t>(h);
            planes[H * H + 2 * b + 1] = static_cast<uint8_t>(h >> 8);
            for (unsigned j = 0; j < 32; ++j) {
                state = advance(state + 17 + j);
                planes[32 * b + j] = static_cast<uint8_t>(int((state >> 32) % 9) - 4);
            }
        }
        CHECK(ikc_q8_0_planar_unpack(planes.data(), raw.data(), H, H));
        for (unsigned m = 0; m < M; ++m) {
            for (unsigned n = 0; n < H; ++n) {
                double sum = 0;
                for (unsigned k = 0; k < H; ++k) {
                    const auto* block = raw.data() + 34 * ((n * H + k) / 32);
                    const int bits = block[0] + 256 * block[1];
                    const int exp = bits >> 10;
                    CHECK(exp > 0 && exp < 31); // all fixture scales are positive normals
                    const double scale = std::ldexp(1024 + (bits & 1023), exp - 25);
                    const int code = block[2 + k % 32];
                    sum += scale * (code < 128 ? code : code - 256) * x[m * H + k];
                }
                y[m * H + n] = sum;
            }
        }
        x.swap(y);
    }
    return x;
}

// The expected RMS gain of eight dense, unnormalized matvecs grows as H^4.
// Keep the same output scale across widths with an exact power-of-two input
// factor. Both oracles and both plugins receive the identical FP32 bytes.
float input_scale(uint32_t H) {
    return H == 128 ? 1.0f : 1.0f / 256.0f;
}

Matrix inputs(uint32_t H, uint32_t M) {
    Matrix x(H * M);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = input_scale(H) * static_cast<float>(std::sin(i * 0.17) + 0.25 * std::cos(i * 0.023));
    return x;
}

struct Error {
    double relative_L2 = 0, max_abs_err = 0;
    bool pass() const { return relative_L2 <= 1e-4 && max_abs_err <= 1e-3; }
};

template<class T>
Error compare(const Matrix& actual, const std::vector<T>& reference) {
    CHECK(actual.size() == reference.size());
    double max_abs = 0, diff2 = 0, norm2 = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double expected = reference[i];
        const double delta = actual[i] - expected;
        CHECK(std::isfinite(delta));
        max_abs = std::max(max_abs, std::abs(delta));
        diff2 += delta * delta;
        norm2 += expected * expected;
    }
    CHECK(norm2 > 0 && std::isfinite(norm2) && std::isfinite(diff2));
    return {std::sqrt(diff2 / norm2), max_abs};
}

// Independent [0,8) CPU run without planner, ring or executor.
struct CpuResources {
    const ArcBackendV1& v;
    ArcDevice dev{};
    ArcStream stream{};
    ArcEvent event{};
    ArcBuffer buf{};
    ArcKvPool pool{};
    ArcStage stage{};

    explicit CpuResources(const ArcBackendV1& api) : v(api) {}
    CpuResources(const CpuResources&) = delete;
    CpuResources& operator=(const CpuResources&) = delete;
    ~CpuResources() { release(); }

    bool release() {
        bool ok = true;
        if (stage && v.stage_close(std::exchange(stage, 0)) != ARC_OK) ok = false;
        if (pool && ok && v.kv_pool_destroy(std::exchange(pool, 0)) != ARC_OK) ok = false;
        if (buf && v.free(dev, std::exchange(buf, 0)) != ARC_OK) ok = false;
        if (event && v.event_destroy(std::exchange(event, 0)) != ARC_OK) ok = false;
        if (stream && v.stream_destroy(std::exchange(stream, 0)) != ARC_OK) ok = false;
        if (ok && dev && v.close(std::exchange(dev, 0)) != ARC_OK) ok = false;
        return ok;
    }
};

Matrix monolithic(const ArcBackendV1& v, const Matrix& input, uint32_t H, uint32_t M) {
    Matrix result(input.size());
    const size_t bytes = input.size() * sizeof(float);
    CpuResources r(v);
    CHECK(v.open(0, &r.dev) == ARC_OK);
    CHECK(v.stream_create(r.dev, &r.stream) == ARC_OK);
    CHECK(v.event_create(r.dev, &r.event) == ARC_OK);
    CHECK(v.alloc(r.dev, bytes, 64, &r.buf) == ARC_OK);
    ArcStageDesc d{};
    d.struct_size = sizeof(d);
    d.model_family = 0x494b43;
    d.layer_end = layers;
    d.hidden = H;
    d.max_rows = M;
    d.kv_tokens = context;
    d.slots = 1;
    d.kv_heads = 4;
    d.head_dim = 64;
    d.kv_dtype = ARC_DT_BF16;
    d.wire_dtype = ARC_DT_FP32;
    CHECK(v.kv_pool_create(r.dev, &d, &r.pool) == ARC_OK);
    ArcStageOpen args{};
    args.struct_size = sizeof(args);
    args.desc = &d;
    args.kv_pool = r.pool;
    CHECK(v.stage_open(r.dev, &args, &r.stage) == ARC_OK);
    CHECK(v.h2d_async(r.stream, r.buf, input.data(), bytes, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    CHECK(v.stage_forward(r.stage, r.buf, M, 0, 0, r.stream, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    CHECK(v.d2h_async(r.stream, result.data(), r.buf, bytes, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    CHECK(r.release());
    return result;
}

constexpr size_t warmups = 2, iterations = 10;
constexpr const char* metrics[] = {"stage0_gpu_ms", "boundary_ring_ms", "stage1_cpu_ms", "total_ms"};

struct Timing {
    double median = 0, mean = 0;
};

struct Result {
    uint32_t H, M;
    Error fp64{}, fp32{};
    std::array<Timing, 4> timings{};
    bool planned = false, compared = false, timed = false, exact = false;
    bool snapshots = false, cancelled = false, released = false;

    bool pass() const {
        return planned && compared && fp64.pass() && fp32.pass() && timed && exact &&
               snapshots && cancelled && released;
    }
};

uint64_t now_ns() {
    timespec ts{};
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

void run_case(PluginRegistry& registry, WaitTime wait_ns, Result& result) {
    const uint32_t H = result.H, M = result.M;
    auto input = inputs(H, M);
    const auto golden = oracle(input, H, M);
    const auto cpu = monolithic(*registry.table(1), input, H, M);
    Matrix output(input.size());
    const size_t bytes = input.size() * sizeof(float);
    arcane_activation_desc_t in{input.data(), bytes, M, H}, out{output.data(), bytes, M, H};

    // Exercise byte-buffer parsing at both pool creation and stage open.
    constexpr uint32_t manifest[] = {16, 0x4d434b49, 0, 0};
    alignas(uint32_t) uint8_t wire[sizeof(manifest) + 1]{};
    std::memcpy(wire + 1, manifest, sizeof(manifest));
    PlannerConfig cfg;
    cfg.allow_fewer_stages = false;
    cfg.activation_elem_bytes = sizeof(float);
    std::string error;
    std::atomic<bool> cancel{false};
    uint64_t gpu_end = 0;
    HybridPipelineExecutor exec;
    CHECK(exec.initialize(registry, model(H), cfg, [&](size_t i, const StagePlan&, ArcStageDesc& d) {
        if (i == 1) d.kv_heads = 12;
        d.weight_manifest = wire + 1;
        d.weight_manifest_bytes = sizeof(manifest);
    }, &error));
    const auto& plan = exec.plan_result().stages;
    CHECK(plan.size() == 2 && plan[0].device_idx == 0 && plan[1].device_idx == 1);
    CHECK(plan[0].vendor == ARCANE_VENDOR_INTEL_L0 && plan[1].vendor == ARCANE_VENDOR_MOCK);
    CHECK(plan[0].layer_begin == 0 && plan[0].layer_end == 5);
    CHECK(plan[1].layer_begin == 5 && plan[1].layer_end == layers);
    CHECK(plan[0].boundary_activation_bytes_per_tok == H * sizeof(float));
    CHECK(exec.boundary_ring_count() == 1);
    const auto& ring = *exec.boundary_ring(0);
    CHECK(ring.uses_plugin_pinned_memory() && ring.slot_data(0) != ring.slot_data(1));
    result.planned = true;

    auto bad = in;
    bad.row_stride_bytes = H * sizeof(float) - 1;
    CHECK(exec.run_forward(bad, out) == ARC_INVALID && !exec.completed_stages());
    bad = in;
    bad.dtype = ARC_DT_FP16;
    CHECK(exec.run_forward(bad, out) == ARC_INVALID && !exec.completed_stages());

    // Contiguous wall-clock intervals. Stage 0 includes input upload, the
    // ring interval ends at the producer DMA wait, and stage 1 includes
    // consuming the ring and returning the final activation to the caller.
    exec.set_progress_callback([&](size_t i) { if (!i) gpu_end = now_ns(); });
    std::array<std::array<double, iterations>, 4> samples{};
    for (size_t i = 0; i < warmups + iterations; ++i) {
        const auto start = now_ns();
        const auto status = exec.run_forward(in, out);
        const auto end = now_ns();
        CHECK(status == ARC_OK && exec.completed_stages() == 2);
        const auto slot = ring.slot_for_sequence(i + 1);
        CHECK(!ring.occupied(slot) && ring.sequence(slot) == i + 1 && ring.size_bytes(slot) == bytes);
        const auto ring_end = wait_ns(ring.producer_event(slot));
        CHECK(start <= gpu_end && gpu_end <= ring_end && ring_end <= end);
        if (i >= warmups) {
            const auto n = i - warmups;
            samples[0][n] = (gpu_end - start) / 1e6;
            samples[1][n] = (ring_end - gpu_end) / 1e6;
            samples[2][n] = (end - ring_end) / 1e6;
            samples[3][n] = (end - start) / 1e6;
        }
        result.fp64 = compare(output, golden);
        result.fp32 = compare(output, cpu);
        result.exact = std::memcmp(output.data(), cpu.data(), bytes) == 0;
        result.compared = true;
        CHECK(result.fp64.pass() && result.fp32.pass() && result.exact);
    }
    std::printf("H=%u M=%u layers=5+3 FP64 relative_L2=%.9g max_abs_err=%.9g FP32 byte-exact\n",
                H, M, result.fp64.relative_L2, result.fp64.max_abs_err);
    for (size_t i = 0; i < samples.size(); ++i) {
        auto& s = samples[i];
        std::sort(s.begin(), s.end());
        auto& t = result.timings[i];
        t.median = (s[iterations / 2 - 1] + s[iterations / 2]) / 2;
        t.mean = std::accumulate(s.begin(), s.end(), 0.0) / iterations;
        CHECK(std::isfinite(t.median) && std::isfinite(t.mean));
        std::printf("  %s median=%.6f mean=%.6f\n", metrics[i], t.median, t.mean);
    }
    result.timed = true;
    exec.set_progress_callback({});

    Snapshots saved, changed, restored;
    CHECK(exec.save_kv_snapshots(saved) == ARC_OK && saved.size() == 2);
    CHECK(saved[0].size() == 5 * context * 1024 && saved[1].size() == 3 * context * 3072);
    exec.set_kv_position(context - M);
    CHECK(exec.run_forward(in, out) == ARC_OK);
    CHECK(exec.save_kv_snapshots(changed) == ARC_OK && changed.size() == 2);
    CHECK(changed[0] != saved[0] && changed[1] != saved[1]);
    auto truncated = saved;
    truncated.back().pop_back();
    CHECK(exec.restore_kv_snapshots(truncated) == ARC_INVALID && exec.last_failed_stage() == 1);
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == changed);
    CHECK(exec.restore_kv_snapshots(saved) == ARC_OK);
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == saved);
    result.snapshots = true;

    exec.set_progress_callback([&](size_t i) {
        if (i == 0) cancel.store(true, std::memory_order_release);
    });
    std::fill(output.begin(), output.end(), -99.0f);
    CHECK(exec.run_forward(in, out, &cancel) == ARC_TIMEOUT && cancel.load());
    CHECK(exec.completed_stages() == 1 && exec.last_failed_stage() == 0);
    CHECK(exec.last_error().find("cancelled") != std::string::npos);
    CHECK(std::all_of(output.begin(), output.end(), [](float x) { return x == -99; }));
    CHECK(!ring.occupied(0) && !ring.occupied(1));
    CHECK(exec.save_kv_snapshots(restored) == ARC_INVALID && restored.empty());
    CHECK(exec.restore_kv_snapshots(saved) == ARC_OK);
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == saved);
    exec.set_progress_callback({});
    cancel.store(false);
    CHECK(exec.run_forward(in, out, &cancel) == ARC_OK);
    CHECK(!std::memcmp(output.data(), cpu.data(), bytes));
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == changed);
    result.cancelled = true;
    exec.teardown();
    CHECK(exec.last_status() == ARC_OK && !exec.stage_count() && !exec.boundary_ring_count());
    result.released = true;
}

struct Report {
    std::string device;
    uint64_t vram = 0;
    std::array<Result, 2> cases{{{128, 4}, {512, 8}}};
    bool unloaded = false;

    bool pass() const { return unloaded && cases[0].pass() && cases[1].pass(); }

    void write(const char* path) const {
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.imbue(std::locale::classic());
        file.open(path);
        file << std::boolalpha << std::setprecision(17)
             << "{\"device_name\":" << std::quoted(device) << ",\"vram_bytes\":" << vram
             << ",\"warmups\":" << warmups << ",\"iterations\":" << iterations
             << ",\"cases\":[";
        auto errors = [&](const Error& e, bool valid) {
            if (!valid) { file << "null"; return; }
            file << "{\"relative_L2\":" << e.relative_L2 << ",\"max_abs_err\":" << e.max_abs_err
                 << ",\"pass\":" << e.pass() << '}';
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            if (i) file << ',';
            const auto& r = cases[i];
            file << "{\"H\":" << r.H << ",\"M\":" << r.M << ",\"N_layers\":" << layers
                 << ",\"input_scale\":" << input_scale(r.H)
                 << ",\"split\":[5,3],\"split_verified\":" << r.planned << ",\"fp64_oracle\":";
            errors(r.fp64, r.compared);
            file << ",\"monolithic_cpu_fp32\":";
            errors(r.fp32, r.compared);
            file << ",\"fp32_byte_exact\":" << r.exact << ",\"kv_snapshot_pass\":" << r.snapshots
                 << ",\"cancel_pass\":" << r.cancelled << ",\"teardown_pass\":" << r.released
                 << ",\"timings\":";
            if (r.timed) {
                file << '{';
                for (size_t j = 0; j < r.timings.size(); ++j) {
                    if (j) file << ',';
                    file << '"' << metrics[j] << "\":{\"median\":" << r.timings[j].median
                         << ",\"mean\":" << r.timings[j].mean << '}';
                }
                file << '}';
            } else file << "null";
            file << ",\"pass\":" << r.pass() << '}';
        }
        file << "],\"unloaded\":" << unloaded << ",\"pass\":" << pass() << "}\n";
        file.close();
    }
};

void live(Report& report, char** argv) {
    // The planner partitions across every visible endpoint. Select one B70
    // before the plugin's first probe, including on a multi-B70 host.
    CHECK(setenv("ARCANE_IKC_OPENCL_DEVICE_NAME", "B70", 1) == 0);
    {
        PluginRegistry registry;
        CHECK(registry.load_plugin(argv[1]));
        CHECK(registry.load_plugin(argv[2]));
        CHECK(registry.backend_id(0) == "ikc_opencl" && registry.backend_id(1) == "ref_ikc_cpu");
        std::string error;
        auto devices = registry.probe_devices(error);
        CHECK(error.empty() && devices.size() == 2);
        CHECK(devices[0].plugin_index == 0 && devices[0].vendor == ARCANE_VENDOR_INTEL_L0);
        CHECK(devices[1].plugin_index == 1 && devices[1].vendor == ARCANE_VENDOR_MOCK);
        for (const auto& d : devices) {
            CHECK(d.info.capability_flags & ARCANE_CAP_KV_SNAPSHOT);
            CHECK(d.supported_layouts_mask & ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0));
        }
        const std::string name = devices[0].info.name;
        CHECK(name.find("Arc") != std::string::npos && name.find("Pro B70") != std::string::npos);
        // Only a printable device label enters the report. No loader diagnostics or paths.
        CHECK(std::all_of(name.begin(), name.end(), [](unsigned char c) {
            return c >= 32 && c <= 126 && c != '/' && c != '\\';
        }));
        report.device = name;
        report.vram = devices[0].info.vram_total;
        CHECK(report.vram > 0);
        std::printf("Stage 0 %s, %llu bytes (%.2f GiB) VRAM\n", name.c_str(),
                    static_cast<unsigned long long>(report.vram), double(report.vram) / kPlannerGiB);
        std::fflush(stdout);
        auto wait_ns = reinterpret_cast<WaitTime>(detail::find_library_symbol(
            devices[0].library->handle, "arcane_ikc_opencl_event_wait_ns"));
        CHECK(wait_ns);
        for (auto& r : report.cases) run_case(registry, wait_ns, r);
        devices.clear();
        registry.unload_all();
    }
#ifdef RTLD_NOLOAD
    for (int i = 2; i >= 1; --i) {
        void* module = dlopen(argv[i], RTLD_NOLOAD | RTLD_NOW);
        if (module) dlclose(module);
        CHECK(!module);
    }
#endif
    report.unloaded = true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fputs("usage: test_hybrid_b70_opencl_live <libikc_opencl.so> <libref_ikc_cpu.so> [json]\n", stderr);
        return 2;
    }
    Report report;
    try {
        live(report, argv);
    } catch (const std::runtime_error& e) {
        std::fprintf(stderr, "Live check failed: %s\n", e.what());
    } catch (...) {
        std::fputs("Live check failed\n", stderr);
    }
    if (argc == 4) {
        try {
            report.write(argv[3]);
        } catch (...) {
            std::fputs("Could not write JSON summary\n", stderr);
            return 1;
        }
    }
    if (!report.pass()) return 1;
    std::puts("PASS B70 OpenCL + CPU, KV snapshots, cancellation and unload");
    return 0;
}
