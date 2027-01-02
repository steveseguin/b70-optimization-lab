// Phase 1 host-only ABI, plugin lifecycle, 0-ULP PP forward parity, and planner tests.
// Build with C++20 + ASan/UBSan; links mock plugins via dlopen/dlsym only.
#include "arcane_backend_abi.h"
#include "arcane_pp_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #cond);     \
            return false;                                                              \
        }                                                                              \
    } while (0)

namespace {

using arcane::hybrid::DeviceProfile;
using arcane::hybrid::LayerProfile;
using arcane::hybrid::ModelProfile;
using arcane::hybrid::PlanResult;
using arcane::hybrid::PlannerConfig;
using arcane::hybrid::StagePlan;

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr uint64_t timeout = 1000000000;

struct PluginLib {
    void* handle = nullptr;
    const ArcBackendV1* vt = nullptr;
    bool safe_to_unload = true;

    PluginLib() = default;
    PluginLib(const PluginLib&) = delete;
    PluginLib& operator=(const PluginLib&) = delete;
    bool unload() {
        if (!safe_to_unload) return false;
        vt = nullptr;
        return !handle || dlclose(std::exchange(handle, nullptr)) == 0;
    }
    ~PluginLib() { unload(); }
};

bool load_plugin(PluginLib& p, const char* path) {
    p.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!p.handle) {
        const char* msg = dlerror();
        std::fprintf(stderr, "dlopen failed for %s: %s\n", path, msg ? msg : "unknown error");
        return false;
    }
    dlerror();
    // POSIX specifies this function-pointer conversion for dlsym.
    auto get = reinterpret_cast<arcane_backend_get_table_fn>(
        dlsym(p.handle, ARCANE_BACKEND_GET_TABLE_SYMBOL));
    CHECK(!dlerror() && get);
    CHECK(!get(0) && !get(2) && !get(UINT32_MAX));
    p.vt = get(ARCANE_BACKEND_ABI_V1);
    CHECK(arcane_backend_validate_table(p.vt, 1));
    CHECK(!arcane_backend_validate_table(p.vt, 2));
    CHECK(!arcane_backend_validate_table(nullptr, 1));
    auto bad = *p.vt;
    bad.abi_version = 2;
    CHECK(!arcane_backend_validate_table(&bad, 1) && !arcane_backend_validate_table(&bad, 2));
    bad = *p.vt;
    --bad.struct_size;
    CHECK(!arcane_backend_validate_table(&bad, 1));
    bad.struct_size += 2;
    CHECK(!arcane_backend_validate_table(&bad, 1));
    auto rejects_missing = [&](auto member) {
        auto copy = *p.vt;
        copy.*member = nullptr;
        return !arcane_backend_validate_table(&copy, 1);
    };
    CHECK(rejects_missing(&ArcBackendV1::backend_id));
    CHECK(rejects_missing(&ArcBackendV1::probe));
    CHECK(rejects_missing(&ArcBackendV1::device_info));
    CHECK(rejects_missing(&ArcBackendV1::open));
    CHECK(rejects_missing(&ArcBackendV1::close));
    CHECK(rejects_missing(&ArcBackendV1::mem_info));
    CHECK(rejects_missing(&ArcBackendV1::alloc));
    CHECK(rejects_missing(&ArcBackendV1::free));
    CHECK(rejects_missing(&ArcBackendV1::host_pin_alloc));
    CHECK(rejects_missing(&ArcBackendV1::host_pin_free));
    CHECK(rejects_missing(&ArcBackendV1::h2d_async));
    CHECK(rejects_missing(&ArcBackendV1::d2h_async));
    CHECK(rejects_missing(&ArcBackendV1::stream_create));
    CHECK(rejects_missing(&ArcBackendV1::stream_destroy));
    CHECK(rejects_missing(&ArcBackendV1::event_create));
    CHECK(rejects_missing(&ArcBackendV1::event_destroy));
    CHECK(rejects_missing(&ArcBackendV1::event_record));
    CHECK(rejects_missing(&ArcBackendV1::stream_wait_event));
    CHECK(rejects_missing(&ArcBackendV1::event_wait));
    CHECK(rejects_missing(&ArcBackendV1::synchronize));
    CHECK(rejects_missing(&ArcBackendV1::kv_pool_create));
    CHECK(rejects_missing(&ArcBackendV1::kv_pool_destroy));
    CHECK(rejects_missing(&ArcBackendV1::stage_open));
    CHECK(rejects_missing(&ArcBackendV1::stage_close));
    CHECK(rejects_missing(&ArcBackendV1::stage_forward));
    CHECK(rejects_missing(&ArcBackendV1::query_capabilities));
    CHECK(rejects_missing(&ArcBackendV1::last_error));
    return true;
}

ArcStageDesc descriptor(uint32_t begin, uint32_t end) {
    ArcStageDesc d{};
    d.struct_size = sizeof(d);
    d.layer_begin = begin;
    d.layer_end = end;
    d.hidden = 128;
    d.max_rows = 8;
    d.kv_heads = d.head_dim = 1;
    d.slots = 2;
    d.kv_tokens = 256;
    d.kv_dtype = ARC_DT_BF16;
    d.wire_dtype = ARC_DT_FP32;
    return d;
}

// CHECK can exit at any point. Drain before releasing dependents. On failed
// teardown, quarantine the library and never attempt that release again.
struct Session {
    PluginLib& lib;
    const ArcBackendV1* t;
    ArcDevice dev{};
    ArcStream stream{};
    ArcEvent event{};
    ArcBuffer buffer{};
    void* pin{};
    ArcKvPool pool{};
    ArcStage stage{};
    static constexpr size_t bytes = 8 * 128 * sizeof(float);

    explicit Session(PluginLib& p) : lib(p), t(p.vt) {}
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    bool start() {
        CHECK(t->open(0, &dev) == ARC_OK && dev);
        CHECK(t->stream_create(dev, &stream) == ARC_OK && stream);
        CHECK(t->event_create(dev, &event) == ARC_OK && event);
        CHECK(t->alloc(dev, bytes, 64, &buffer) == ARC_OK && buffer);
        CHECK(t->host_pin_alloc(dev, bytes, &pin) == ARC_OK && pin);
        return true;
    }

    bool open_stage(const ArcStageDesc& d) {
        CHECK(!pool && !stage);
        CHECK(t->kv_pool_create(dev, &d, &pool) == ARC_OK && pool);
        ArcStageOpen args{sizeof(args), "mock", "synthetic", pool, &d};
        CHECK(t->stage_open(dev, &args, &stage) == ARC_OK && stage);
        return true;
    }

    bool clean(ArcStatus status) {
        if (status != ARC_OK) lib.safe_to_unload = false;
        return lib.safe_to_unload;
    }

    bool end_stage() {
        CHECK(lib.safe_to_unload);
        if (stream) CHECK(clean(t->synchronize(stream, timeout)));
        if (stage) CHECK(clean(t->stage_close(std::exchange(stage, 0))));
        if (pool) CHECK(clean(t->kv_pool_destroy(std::exchange(pool, 0))));
        return true;
    }

    bool finish() {
        CHECK(end_stage());
        if (pin) CHECK(clean(t->host_pin_free(dev, std::exchange(pin, nullptr))));
        if (buffer) CHECK(clean(t->free(dev, std::exchange(buffer, 0))));
        if (event) CHECK(clean(t->event_destroy(std::exchange(event, 0))));
        if (stream) CHECK(clean(t->stream_destroy(std::exchange(stream, 0))));
        if (dev) CHECK(clean(t->close(std::exchange(dev, 0))));
        return true;
    }

    ~Session() { if (lib.safe_to_unload) finish(); }

    bool run(uint32_t begin, uint32_t end, uint32_t rows) {
        CHECK(open_stage(descriptor(begin, end)));
        const size_t n = rows * 128 * sizeof(float);
        CHECK(t->h2d_async(stream, buffer, pin, n, event) == ARC_OK);
        CHECK(t->event_wait(event, timeout) == ARC_OK);
        CHECK(t->stage_forward(stage, buffer, rows, 1, 256 - rows, stream, event) == ARC_OK);
        CHECK(t->stream_wait_event(stream, event) == ARC_OK);
        CHECK(t->event_wait(event, timeout) == ARC_OK);
        std::memset(pin, 0, n);
        CHECK(t->d2h_async(stream, pin, buffer, n, event) == ARC_OK);
        CHECK(t->event_wait(event, timeout) == ARC_OK);
        CHECK(end_stage());
        return true;
    }
};

bool test_plugin_device_and_kv(PluginLib& p, uint32_t expected_vendor) {
    const auto* t = p.vt;
    uint32_t count{};
    CHECK(t->probe(&count) == ARC_OK && count == 1);
    ArcDeviceInfo info{};
    for (int delta : {-1, 1}) {
        info.struct_size = static_cast<uint32_t>(sizeof(info)) + delta;
        CHECK(t->device_info(0, &info) == ARC_INVALID);
    }
    info.struct_size = sizeof(info);
    CHECK(t->device_info(1, &info) == ARC_INVALID);
    CHECK(t->device_info(0, &info) == ARC_OK && info.device_index == 0);
    CHECK(info.name && *info.name && info.pci_bdf && *info.pci_bdf);
    CHECK(info.vram_free && info.vram_free <= info.vram_total);
    CHECK((info.capability_flags & ARCANE_CAP_STAGE_FORWARD) &&
          (info.capability_flags & ARCANE_CAP_PINNED_HOST));
    Session s(p);
    CHECK(t->open(99, &s.dev) == ARC_INVALID);
    CHECK(t->last_error() && *t->last_error());
    CHECK(s.start());
    uint32_t n{}, vendor{};
    CHECK(t->query_capabilities(s.dev, "vendor", nullptr, &n) == ARC_OK && n == sizeof(vendor));
    --n;
    CHECK(t->query_capabilities(s.dev, "vendor", &vendor, &n) == ARC_INVALID);
    CHECK(n == sizeof(vendor) && !vendor);
    CHECK(t->query_capabilities(s.dev, "vendor", &vendor, &n) == ARC_OK && vendor == expected_vendor);
    CHECK(t->query_capabilities(s.dev, "missing", nullptr, &n) == ARC_UNSUPPORTED);
    CHECK(t->event_wait(s.event, 0) == ARC_INVALID);
    CHECK(t->event_record(s.stream, s.event) == ARC_OK);
    CHECK(t->event_wait(s.event, timeout) == ARC_OK);
    CHECK(t->h2d_async(s.stream, s.buffer, s.pin, s.bytes + 1, s.event) == ARC_INVALID);
    CHECK(t->d2h_async(s.stream, s.pin, s.buffer, UINT64_MAX, s.event) == ARC_INVALID);
    CHECK(t->free(s.dev, s.event) == ARC_INVALID);
    CHECK(t->close(s.dev) == ARC_INVALID);
    ArcBuffer buf{};
    CHECK(t->alloc(s.dev, UINT64_MAX, 64, &buf) == ARC_OOM);
    CHECK(t->alloc(s.dev, 4, 3, &buf) == ARC_INVALID);
    CHECK(t->alloc(s.dev, 4, 4, &buf) == ARC_OK && buf);
    CHECK(t->free(s.dev, buf) == ARC_OK);
    CHECK(t->free(s.dev, buf) == ARC_INVALID);
    uint64_t total{}, avail{};
    CHECK(t->mem_info(s.dev, &total, &avail) == ARC_OK && total == info.vram_total);
    CHECK(avail == info.vram_free - s.bytes);

    std::vector<unsigned char> expected(s.bytes);
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = static_cast<unsigned char>((i * 131u + 17u) & 0xffu);
    std::memcpy(s.pin, expected.data(), s.bytes);
    CHECK(t->h2d_async(s.stream, s.buffer, s.pin, s.bytes, s.event) == ARC_OK);
    CHECK(t->event_wait(s.event, timeout) == ARC_OK);
    std::memset(s.pin, 0, s.bytes);
    CHECK(t->d2h_async(s.stream, s.pin, s.buffer, s.bytes, s.event) == ARC_OK);
    CHECK(t->event_wait(s.event, timeout) == ARC_OK);
    CHECK(!std::memcmp(s.pin, expected.data(), s.bytes));

    auto d = descriptor(0, 8);
    for (int delta : {-1, 1}) {
        auto bad = d;
        bad.struct_size = static_cast<uint32_t>(sizeof(d)) + delta;
        CHECK(t->kv_pool_create(s.dev, &bad, &s.pool) == ARC_INVALID);
    }
    auto bad = descriptor(10, 5);
    CHECK(t->kv_pool_create(s.dev, &bad, &s.pool) == ARC_INVALID);
    bad = d;
    bad.kv_dtype = ARC_DT_FP32;
    CHECK(t->kv_pool_create(s.dev, &bad, &s.pool) == ARC_UNSUPPORTED);
    bad = d;
    bad.wire_dtype = ARC_DT_FP16;
    CHECK(t->kv_pool_create(s.dev, &bad, &s.pool) == ARC_UNSUPPORTED);
    bad = d;
    bad.kv_tokens = UINT64_MAX;
    CHECK(t->kv_pool_create(s.dev, &bad, &s.pool) == ARC_OOM);
    CHECK(s.open_stage(d));
    ArcStageOpen args{sizeof(args), "mock", "synthetic", s.pool, &bad};
    ArcStage other{};
    CHECK(t->stage_open(s.dev, &args, &other) == ARC_INVALID);
    args.desc = &d;
    for (int delta : {-1, 1}) {
        args.struct_size = static_cast<uint32_t>(sizeof(args)) + delta;
        CHECK(t->stage_open(s.dev, &args, &other) == ARC_INVALID);
    }
    CHECK(t->kv_pool_destroy(s.pool) == ARC_INVALID);
    for (uint32_t rows : {0u, 9u, UINT32_MAX})
        CHECK(t->stage_forward(s.stage, s.buffer, rows, 0, 0, s.stream, s.event) == ARC_INVALID);
    CHECK(t->stage_forward(s.stage, s.buffer, 1, 2, 0, s.stream, s.event) == ARC_INVALID);
    CHECK(t->stage_forward(s.stage, s.buffer, 2, 0, 255, s.stream, s.event) == ARC_INVALID);
    CHECK(t->stage_forward(s.stage, s.buffer, 1, 0, UINT64_MAX, s.stream, s.event) == ARC_INVALID);

    ArcKvSnapshotV1 snap{};
    n = sizeof(snap);
    CHECK(t->query_capabilities(s.dev, "kv_snapshot_v1", &snap, &n) == ARC_OK);
    CHECK(n == sizeof(snap) && snap.struct_size == n && snap.abi_version == 1 &&
          snap.bytes && snap.save && snap.restore);
    uint64_t bytes{};
    CHECK(snap.bytes(s.pool, &bytes) == ARC_OK && bytes == 16384);
    CHECK(t->mem_info(s.dev, &total, &avail) == ARC_OK && avail == info.vram_free - s.bytes - bytes);
    std::vector<unsigned char> baseline(bytes), pattern(bytes), restored(bytes);
    CHECK(snap.save(s.pool, baseline.data(), bytes) == ARC_OK);
    for (size_t i = 0; i < pattern.size(); ++i)
        pattern[i] = static_cast<unsigned char>(((i / 7u) ^ (i * 3u)) & 0xffu);
    for (const auto* data : {pattern.data(), baseline.data()}) {
        CHECK(snap.restore(s.pool, data, bytes) == ARC_OK);
        CHECK(snap.save(s.pool, restored.data(), bytes) == ARC_OK);
        CHECK(std::memcmp(data, restored.data(), bytes) == 0);
    }
    CHECK(snap.save(s.pool, restored.data(), bytes - 1) == ARC_INVALID);
    CHECK(snap.restore(s.pool, restored.data(), bytes - 1) == ARC_INVALID);
    CHECK(s.finish());
    CHECK(t->device_info(0, &info) == ARC_OK && info.vram_free == avail + bytes + s.bytes);
    return true;
}

bool test_two_stage_pp_parity(PluginLib& cuda_lib, PluginLib& hip_lib) {
    Session a(cuda_lib), b(hip_lib);
    CHECK(a.start() && b.start());
    CHECK(a.t->event_record(a.stream, b.event) == ARC_INVALID);
    CHECK(a.t->stream_destroy(b.stream) == ARC_INVALID);
    CHECK(a.t->free(a.dev, b.buffer) == ARC_INVALID);
    CHECK(a.t->host_pin_free(a.dev, b.pin) == ARC_INVALID);
    CHECK(a.t->close(b.dev) == ARC_INVALID);
    CHECK(a.t->h2d_async(a.stream, b.buffer, a.pin, a.bytes, a.event) == ARC_INVALID);
    CHECK(a.t->h2d_async(a.stream, a.buffer, b.pin, a.bytes, a.event) == ARC_INVALID);

    constexpr uint32_t layers = 40;
    for (uint32_t rows : {1u, 2u, 8u}) {
        const size_t elems = rows * 128;
        const size_t bytes = elems * sizeof(float);
        std::vector<float> input(elems), ref(elems);
        for (size_t i = 0; i < elems; ++i)
            input[i] = static_cast<float>(static_cast<int>((i * 37u) % 101u) - 50) * 0.03125f;
        std::memcpy(a.pin, input.data(), bytes);
        CHECK(a.run(0, layers, rows));
        std::memcpy(ref.data(), a.pin, bytes);
        CHECK(ref != input);
        auto cpu = input;
        for (uint32_t l = 0; l < layers; ++l) {
            const float scale = 1.0f + 0.0005f * static_cast<float>((l % 9u) + 1u);
            const float bias = 0.0078125f * static_cast<float>(static_cast<int>(l % 7u) - 3);
            for (float& v : cpu) {
                volatile float product = v * scale;
                v = product + bias;
            }
            if (l + 1 == layers) break;
            const uint32_t k = l + 1;
            std::memcpy(a.pin, input.data(), bytes);
            CHECK(a.run(0, k, rows));
            CHECK(std::memcmp(a.pin, cpu.data(), bytes) == 0);
            std::memcpy(b.pin, a.pin, bytes);
            CHECK(b.run(k, layers, rows));
            CHECK(std::memcmp(ref.data(), b.pin, bytes) == 0);
        }
        CHECK(std::memcmp(ref.data(), cpu.data(), bytes) == 0);
        std::printf("  M=%u CUDA->HIP splits 1..39 including 23/17: memcmp==0, 0 ULP\n", rows);
    }
    CHECK(a.finish() && b.finish());
    return true;
}

bool coverage_and_reserve_ok(const PlanResult& r, const ModelProfile& m,
                             const std::vector<DeviceProfile>& devs, uint32_t expect_stages,
                             const PlannerConfig& cfg = {}) {
    if (!r.ok || r.stages.size() != expect_stages) return false;
    uint32_t expected_begin = 0;
    for (size_t s = 0; s < r.stages.size(); ++s) {
        const StagePlan& sp = r.stages[s];
        if (sp.layer_begin != expected_begin || sp.layer_end <= sp.layer_begin) return false;
        expected_begin = sp.layer_end;
        if (sp.has_embedding != (s == 0)) return false;
        if (sp.has_lm_head != (s + 1 == r.stages.size())) return false;
        if (sp.device_idx < 0 || static_cast<size_t>(sp.device_idx) >= devs.size()) return false;
        const DeviceProfile& d = devs[sp.device_idx];
        const uint64_t reserve =
            std::max(cfg.min_vram_reserve_bytes,
                     static_cast<uint64_t>(std::ceil(d.usable_vram_bytes * cfg.vram_reserve_fraction)));
        if (sp.total_bytes + reserve > d.usable_vram_bytes) return false;
        if (sp.headroom_bytes != d.usable_vram_bytes - reserve - sp.total_bytes) return false;
        if (sp.weight_bytes == 0 && sp.layer_end > sp.layer_begin) return false;
    }
    return expected_begin == m.layers.size();
}

bool test_planner() {
    using namespace arcane::hybrid;

    DeviceProfile b70_0;
    b70_0.id = 0;
    b70_0.vendor = ARCANE_VENDOR_INTEL_L0;
    b70_0.pci_bdf = "0000:03:00.0";
    b70_0.usable_vram_bytes = 32 * kGiB;
    b70_0.mem_bandwidth_gbps = 500.0;
    b70_0.peak_fp16_tflops = 60.0;
    b70_0.pcie_link_gbps = 25.0;

    DeviceProfile titan = b70_0;
    titan.id = 1;
    titan.vendor = ARCANE_VENDOR_NVIDIA_CUDA;
    titan.pci_bdf = "0000:e1:00.0";
    titan.usable_vram_bytes = 24 * kGiB;
    titan.mem_bandwidth_gbps = 600.0;
    titan.peak_fp16_tflops = 32.0;
    titan.pcie_link_gbps = 16.0;

    // 1. Mistral 5 Nano 95B: fails single B70, passes asymmetric B70 + TITAN RTX.
    {
        ModelProfile m = make_mistral5_nano_95b_profile();
        const PlanResult single = plan_asymmetric_pp(m, {b70_0});
        CHECK(!single.ok && !single.error.empty());
        const PlanResult two = plan_asymmetric_pp(m, {b70_0, titan});
        CHECK(coverage_and_reserve_ok(two, m, {b70_0, titan}, 2));
        CHECK(two.stages[0].vendor == ARCANE_VENDOR_INTEL_L0);
        CHECK(two.stages[1].vendor == ARCANE_VENDOR_NVIDIA_CUDA);
        CHECK(two.stages[0].boundary_activation_bytes_per_tok == m.hidden_size * 2);
        CHECK(two.stages[1].boundary_activation_bytes_per_tok == 0);
        CHECK(two.total_model_bytes > 40ULL * kGiB);
        const PlanResult two_again = plan_asymmetric_pp(m, {b70_0, titan});
        CHECK(two_again.ok && two_again.stages[0].layer_end == two.stages[0].layer_end &&
              two_again.estimated_decode_ms_per_tok == two.estimated_decode_ms_per_tok);
        std::printf("  Mistral5 Nano 95B: split [0,%u)+[%u,%u), decode est=%.3f ms, imbalance=%.3f\n",
                    two.stages[0].layer_end, two.stages[0].layer_end,
                    two.stages[1].layer_end, two.estimated_decode_ms_per_tok, two.imbalance_ratio);
    }

    // 2. DeepSeek V4.1: multi-vendor Intel + NVIDIA + AMD pool, MoE active-byte modeling.
    {
        DeviceProfile amd = b70_0;
        amd.id = 2;
        amd.vendor = ARCANE_VENDOR_AMD_HIP;
        amd.pci_bdf = "0000:83:00.0";
        amd.mem_bandwidth_gbps = 800.0;
        amd.peak_fp16_tflops = 60.0;
        DeviceProfile b70_1 = b70_0;
        b70_1.id = 3;
        b70_1.pci_bdf = "0000:a3:00.0";
        std::vector<DeviceProfile> pool = {b70_0, titan, amd, b70_1};
        ModelProfile m = make_deepseek_v41_profile();
        const PlanResult r = plan_asymmetric_pp(m, pool);
        CHECK(coverage_and_reserve_ok(r, m, pool, 4));
        CHECK(r.imbalance_ratio < 2.0);
        uint64_t sum_kv = 0, sum_w = 0;
        for (const auto& sp : r.stages) {
            sum_kv += sp.kv_bytes;
            sum_w += sp.weight_bytes;
        }
        CHECK(sum_w > 80ULL * kGiB && sum_kv > 0);

        ModelProfile all_active = m;
        for (auto& l : all_active.layers) l.active_bytes_per_token = l.weight_bytes;
        const PlanResult r_all_active = plan_asymmetric_pp(all_active, pool);
        CHECK(r_all_active.ok);
        CHECK(r.estimated_decode_ms_per_tok < r_all_active.estimated_decode_ms_per_tok);
        std::printf("  DeepSeek V4.1: 4-stage 3-vendor MoE decode est=%.3f ms (all-experts-active=%.3f ms), imbalance=%.3f\n",
                    r.estimated_decode_ms_per_tok, r_all_active.estimated_decode_ms_per_tok, r.imbalance_ratio);
    }

    // 3. Gemma 4 26B: SWA ring KV savings vs full attention.
    {
        ModelProfile m = make_gemma4_26b_profile();
        std::vector<DeviceProfile> two = {b70_0, titan};
        const PlanResult r = plan_asymmetric_pp(m, two);
        CHECK(coverage_and_reserve_ok(r, m, two, 2));
        uint64_t planned_kv = 0;
        for (const auto& sp : r.stages) planned_kv += sp.kv_bytes;
        uint64_t expected_kv = 0;
        for (const auto& l : m.layers) {
            const uint32_t toks = l.is_swa ? std::min(m.default_ctx_tokens, l.swa_window_tokens)
                                           : m.default_ctx_tokens;
            expected_kv += static_cast<uint64_t>(toks) * m.default_slots * l.kv_bytes_per_token;
        }
        CHECK(planned_kv == expected_kv);

        ModelProfile full_attn = m;
        for (auto& l : full_attn.layers) l.is_swa = false;
        const PlanResult r_full = plan_asymmetric_pp(full_attn, two);
        CHECK(r_full.ok);
        uint64_t full_kv = 0;
        for (const auto& sp : r_full.stages) full_kv += sp.kv_bytes;
        CHECK(full_kv > 4ULL * planned_kv);

        // SWA model fits single B70 with long context; full-KV variant exceeds reserve budget.
        const PlanResult single_swa = plan_asymmetric_pp(m, {b70_0});
        const PlanResult single_full = plan_asymmetric_pp(full_attn, {b70_0});
        CHECK(single_swa.ok && !single_full.ok);
        std::printf("  Gemma 4 26B: SWA KV=%.2f GiB vs full KV=%.2f GiB (ring savings verified)\n",
                    planned_kv / double(kGiB), full_kv / double(kGiB));
    }

    // 4. MiniCPM-o 5.5: vision/audio towers assigned to capable devices with headroom.
    {
        DeviceProfile d0 = b70_0;
        d0.supports_vision_tower = true;
        d0.supports_audio_tower = false;
        DeviceProfile d1 = titan;
        d1.supports_vision_tower = true;
        d1.supports_audio_tower = true;
        DeviceProfile d2 = b70_0;
        d2.id = 2;
        d2.vendor = ARCANE_VENDOR_AMD_HIP;
        d2.mem_bandwidth_gbps = 900.0;
        d2.supports_vision_tower = true;
        d2.supports_audio_tower = true;
        std::vector<DeviceProfile> pool = {d0, d1, d2};
        ModelProfile m = make_minicpm_o55_profile();
        const PlanResult r = plan_asymmetric_pp(m, pool);
        CHECK(coverage_and_reserve_ok(r, m, pool, 3));
        CHECK(r.roles.vision_device_idx >= 0 && r.roles.vision_device_idx < 3);
        CHECK(r.roles.audio_device_idx >= 0 && r.roles.audio_device_idx < 3);
        CHECK(pool[r.roles.vision_device_idx].supports_vision_tower);
        CHECK(pool[r.roles.audio_device_idx].supports_audio_tower);
        CHECK(r.roles.audio_device_idx != 0); // device 0 lacks audio capability
        uint64_t expected_towers[3] = {0, 0, 0};
        expected_towers[r.roles.vision_device_idx] += m.vision_tower_bytes;
        expected_towers[r.roles.audio_device_idx] += m.audio_tower_bytes;
        for (size_t s = 0; s < r.stages.size(); ++s) {
            CHECK(r.stages[s].tower_bytes == expected_towers[r.stages[s].device_idx]);
        }

        std::vector<DeviceProfile> no_vision = pool;
        for (auto& d : no_vision) {
            d.supports_vision_tower = false;
            d.caps_mask = 0;
        }
        CHECK(!plan_asymmetric_pp(m, no_vision).ok);
        std::printf("  MiniCPM-o 5.5: vision on dev %d, audio on dev %d (capability + headroom verified)\n",
                    r.roles.vision_device_idx, r.roles.audio_device_idx);
    }

    // 5. Negative planner validation: empty inputs, tiny VRAM, overflow, fewer layers.
    {
        const ModelProfile mistral = make_mistral5_nano_95b_profile();
        CHECK(!plan_asymmetric_pp(mistral, {}).ok);
        ModelProfile empty_layers = mistral;
        empty_layers.layers.clear();
        CHECK(!plan_asymmetric_pp(empty_layers, {b70_0, titan}).ok);

        DeviceProfile tiny = b70_0;
        tiny.usable_vram_bytes = 1 * kGiB;
        DeviceProfile tiny2 = titan;
        tiny2.usable_vram_bytes = 1 * kGiB;
        CHECK(!plan_asymmetric_pp(mistral, {tiny, tiny2}).ok);
        CHECK(!plan_asymmetric_pp(mistral, {b70_0}, PlannerConfig{.vram_reserve_fraction = -0.01}).ok);
        CHECK(!plan_asymmetric_pp(mistral, {b70_0}, PlannerConfig{.vram_reserve_fraction = 1.5}).ok);

        ModelProfile ovf_w = mistral;
        ovf_w.layers[0].weight_bytes = UINT64_MAX - 10ULL;
        CHECK(!plan_asymmetric_pp(ovf_w, {b70_0, titan}).ok);
        ModelProfile ovf_kv = mistral;
        ovf_kv.layers[0].kv_bytes_per_token = UINT64_MAX / 2ULL;
        CHECK(!plan_asymmetric_pp(ovf_kv, {b70_0, titan}).ok);

        ModelProfile two_layer;
        two_layer.model_name = "tiny-2-layer";
        two_layer.hidden_size = 128;
        two_layer.default_ctx_tokens = 128;
        two_layer.default_slots = 1;
        two_layer.layers.resize(2);
        for (size_t i = 0; i < 2; ++i) {
            two_layer.layers[i].layer_idx = static_cast<uint32_t>(i);
            two_layer.layers[i].weight_bytes = 1024ULL * 1024ULL;
            two_layer.layers[i].kv_bytes_per_token = 256;
        }
        std::vector<DeviceProfile> four = {b70_0, titan, b70_0, titan};
        PlannerConfig strict_cfg;
        strict_cfg.allow_fewer_stages = false;
        CHECK(!plan_asymmetric_pp(two_layer, four, strict_cfg).ok);
        PlannerConfig fewer_cfg;
        fewer_cfg.allow_fewer_stages = true;
        const PlanResult fewer = plan_asymmetric_pp(two_layer, four, fewer_cfg);
        CHECK(fewer.ok && fewer.stages.size() == 2);
        CHECK(fewer.stages[0].layer_begin == 0 && fewer.stages[0].layer_end == 1 &&
              fewer.stages[1].layer_begin == 1 && fewer.stages[1].layer_end == 2);
    }
    return true;
}

} // namespace

bool run_tests(int argc, char** argv) {
    const char* cuda_path = argc > 1 ? argv[1] : "/tmp/hybrid_phase1_build/libmock_cuda.so";
    const char* hip_path = argc > 2 ? argv[2] : "/tmp/hybrid_phase1_build/libmock_hip.so";

    {
        PluginLib cuda_lib, hip_lib;
        CHECK(load_plugin(cuda_lib, cuda_path));
        CHECK(load_plugin(hip_lib, hip_path));
        CHECK(std::string(cuda_lib.vt->backend_id) != hip_lib.vt->backend_id);
        std::printf("[1/4] dlopen/dlsym + ABI v1 validation on both plugins: OK\n");

        CHECK(test_plugin_device_and_kv(cuda_lib, ARCANE_VENDOR_NVIDIA_CUDA));
        CHECK(test_plugin_device_and_kv(hip_lib, ARCANE_VENDOR_AMD_HIP));
        std::printf("[2/4] device/mem/stream/event/H2D/D2H/KV snapshot lifecycle: OK\n");

        CHECK(test_two_stage_pp_parity(cuda_lib, hip_lib));
        std::printf("[3/4] 0-ULP 2-stage PP forward parity across CUDA/HIP plugins: OK\n");
        CHECK(hip_lib.unload() && cuda_lib.unload());
    }

    CHECK(test_planner());
    std::printf("[4/4] planner positive, SWA/MoE/role-split, determinism & negative tests: OK\n");
    std::printf("ALL HYBRID ABI AND PLANNER TESTS PASSED\n");
    return true;
}

int main(int argc, char** argv) {
    return run_tests(argc, argv) ? 0 : 1;
}
