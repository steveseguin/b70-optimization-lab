#include "arcane_hybrid_runtime.hpp"
#include "ikc_q8_0_planar.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace arcane::hybrid;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #expr); } while (false)

constexpr uint32_t H = 128, M = 4, layers = 8, context = 256;
using Matrix = std::array<float, M * H>;
using Snapshots = std::vector<std::vector<uint8_t>>;

ModelProfile model() {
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

std::array<double, H * M> oracle(const Matrix& input) {
    std::array<double, H * M> x{}, y{};
    std::copy(input.begin(), input.end(), x.begin());
    constexpr size_t blocks = H * H / 32;
    std::array<uint8_t, blocks * 34> planes{}, raw{};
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

void check_profiles(PluginRegistry& registry) {
    std::string err;
    auto devices = registry.probe_devices(err);
    CHECK(err.empty() && devices.size() == 2 && registry.table(2) == nullptr);
    for (unsigned i = 0; i < 2; ++i) {
        const auto& device = devices[i];
        const auto profile = device.to_device_profile();
        CHECK(device.plugin_index == i && device.device_index == 0 && profile.id == int(i));
        CHECK(profile.vendor == (i ? ARCANE_VENDOR_AMD_HIP : ARCANE_VENDOR_NVIDIA_CUDA));
        CHECK(profile.usable_vram_bytes == (i ? 32 : 24) * kPlannerGiB);
        CHECK(profile.mem_bandwidth_gbps == (i ? 512 : 600));
        CHECK(profile.pci_bdf == (i ? "0000:83:00.0" : "0000:43:00.0"));
        CHECK(profile.caps_mask & ARCANE_CAP_KV_SNAPSHOT);
        CHECK(device.supported_layouts_mask & ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0));
        CHECK(registry.backend_id(i) == (i ? "ref_ikc_hip" : "ref_ikc_cuda"));
    }
}

// Drive a single [0,8) stage directly via V1, bypassing all executor code.
Matrix monolithic(const ArcBackendV1& v, const Matrix& input) {
    ArcDevice dev{};
    ArcStream stream{};
    ArcEvent event{};
    ArcBuffer buf{};
    ArcStage stage{};
    ArcKvPool pool{};
    CHECK(v.open(0, &dev) == ARC_OK);
    CHECK(v.stream_create(dev, &stream) == ARC_OK);
    CHECK(v.event_create(dev, &event) == ARC_OK);
    CHECK(v.alloc(dev, sizeof(input), 64, &buf) == ARC_OK);
    CHECK(v.close(dev) == ARC_INVALID);
    CHECK(v.stage_close(UINT64_MAX) == ARC_INVALID);
    CHECK(v.free(dev, event) == ARC_INVALID);
    CHECK(v.host_pin_free(dev, reinterpret_cast<void*>(uintptr_t{1})) == ARC_INVALID);
    {
        DoubleBufferedBoundaryRing ring;
        CHECK(!ring.initialize(&v, dev, UINT64_MAX));
        CHECK(!ring.initialize(&v, dev, 0));
        CHECK(ring.initialize(&v, dev, 64) && ring.uses_plugin_pinned_memory());
        CHECK(ring.slot_data(0) != ring.slot_data(1) && !ring.slot_data(2));
        for (unsigned seq = 0; seq < 6; ++seq) {
            size_t i = ring.slot_for_sequence(seq);
            CHECK(i == seq % 2);
            CHECK(!ring.write_slot(i, seq, input.data(), 65));
            CHECK(!ring.commit_slot(i, seq, 65) && !ring.occupied(i));
            CHECK(!ring.write_slot(2, seq, input.data(), 64));
            CHECK(ring.write_slot(i, seq, input.data(), 64));
            CHECK(!ring.write_slot(i, seq + 2, input.data() + 1, 64));
            CHECK(ring.record_producer_event(i, stream));
            CHECK(ring.sequence(i) == seq && ring.size_bytes(i) == 64 && ring.occupied(i));
            CHECK(std::memcmp(input.data(), ring.slot_data(i), 64) == 0);
            CHECK(ring.record_consumer_event(i, stream));
            CHECK(ring.consume_slot(i) && !ring.occupied(i));
        }
        auto* pin = static_cast<uint8_t*>(ring.slot_data(0));
        CHECK(v.h2d_async(stream, buf, pin + 63, 2, event) == ARC_INVALID);
        CHECK(v.d2h_async(stream, pin + 64, buf, 1, event) == ARC_INVALID);
        CHECK(ring.release() && !ring.initialized() && !ring.slot_data(0));
        CHECK(ring.initialize(nullptr, 0, 17) && !ring.uses_plugin_pinned_memory());
    }
    ArcStageDesc d{};
    d.struct_size = sizeof(d);
    d.layer_end = layers;
    d.max_rows = M + 1;
    d.kv_tokens = context;
    d.slots = 1;
    d.kv_heads = 4;
    d.head_dim = 64;
    d.kv_dtype = ARC_DT_BF16;
    d.wire_dtype = ARC_DT_FP32;
    d.hidden = 96;
    CHECK(v.kv_pool_create(dev, &d, &pool) == ARC_INVALID);
    d.hidden = H;
    d.wire_dtype = ARC_DT_FP16;
    CHECK(v.kv_pool_create(dev, &d, &pool) == ARC_INVALID);
    d.wire_dtype = ARC_DT_FP32;
    d.kv_dtype = ARC_DT_FP32;
    CHECK(v.kv_pool_create(dev, &d, &pool) == ARC_INVALID);
    d.kv_dtype = ARC_DT_BF16;
    // A manifest is a byte buffer. It need not have natural struct alignment.
    constexpr uint32_t manifest[] = {16, 0x4d434b49, 0, 0};
    alignas(uint32_t) uint8_t bytes[sizeof(manifest) + 1]{};
    std::memcpy(bytes + 1, manifest, sizeof(manifest));
    d.weight_manifest = bytes + 1;
    CHECK(v.kv_pool_create(dev, &d, &pool) == ARC_INVALID);
    d.weight_manifest_bytes = sizeof(manifest);
    CHECK(v.kv_pool_create(dev, &d, &pool) == ARC_OK);
    ArcStageOpen args{};
    args.struct_size = sizeof(args);
    args.desc = &d;
    args.kv_pool = pool;
    CHECK(v.stage_open(dev, &args, &stage) == ARC_OK);
    CHECK(v.kv_pool_destroy(pool) == ARC_INVALID);
    CHECK(v.stage_forward(stage, buf, M + 1, 0, 0, stream, event) == ARC_INVALID);
    CHECK(v.stage_forward(stage, buf, M, 0, UINT64_MAX, stream, event) == ARC_INVALID);
    CHECK(v.h2d_async(stream, buf, input.data(), sizeof(input), event) == ARC_OK);
    CHECK(v.event_wait(event, UINT64_MAX) == ARC_OK);
    CHECK(v.stage_forward(stage, buf, M, 0, 0, stream, event) == ARC_OK);
    CHECK(v.event_wait(event, UINT64_MAX) == ARC_OK);
    Matrix result{};
    CHECK(v.d2h_async(stream, result.data(), buf, sizeof(result), event) == ARC_OK);
    CHECK(v.event_wait(event, UINT64_MAX) == ARC_OK);
    CHECK(v.stage_close(stage) == ARC_OK);
    CHECK(v.kv_pool_destroy(pool) == ARC_OK);
    CHECK(v.free(dev, buf) == ARC_OK);
    CHECK(v.event_destroy(event) == ARC_OK);
    CHECK(v.stream_destroy(stream) == ARC_OK);
    CHECK(v.close(dev) == ARC_OK);
    return result;
}

void pipeline(PluginRegistry& registry) {
    HybridPipelineExecutor exec;
    std::string err;
    auto profile = model();
    PlannerConfig cfg;
    cfg.allow_fewer_stages = false;
    profile.hidden_size = 96;
    CHECK(!exec.initialize(registry, profile, cfg, err) && !err.empty());
    profile.hidden_size = H;
    CHECK(!exec.initialize(registry, profile, cfg, [](size_t i, const StagePlan&, ArcStageDesc& d) {
        if (i == 1) --d.layer_end;
    }, &err));
    CHECK(exec.last_failed_stage() == 1 && !exec.stage_count());
    check_profiles(registry);

    Matrix input{}, output{};
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(std::sin(i * 0.17) + 0.25 * std::cos(i * 0.023));
    auto mono = monolithic(*registry.table(0), input);
    auto golden = oracle(input);
    CHECK(exec.initialize(registry, profile, cfg, [](size_t i, const StagePlan&, ArcStageDesc& d) {
        if (i == 1) d.kv_heads = 12;
    }, &err));
    const auto& plan = exec.plan_result().stages;
    CHECK(plan.size() == 2 && plan[0].vendor != plan[1].vendor);
    CHECK(plan[0].layer_begin == 0 && plan[0].layer_end == 5);
    CHECK(plan[1].layer_begin == 5 && plan[1].layer_end == 8);
    CHECK(plan[0].boundary_activation_bytes_per_tok == H * sizeof(float));
    CHECK(exec.boundary_ring_count() == 1 && exec.boundary_ring(0)->uses_plugin_pinned_memory());
    // Drop the registry's references before any execution or destruction.
    registry.unload_all();
    CHECK(!registry.plugin_count());

    arcane_activation_desc_t in{input.data(), sizeof(input), M, H};
    arcane_activation_desc_t out{output.data(), sizeof(output), M, H};
    auto reject = [&](auto a, auto b) {
        CHECK(exec.run_forward(a, b) == ARC_INVALID && exec.completed_stages() == 0);
        CHECK(!exec.last_error().empty());
    };
    auto bad = in;
    bad.dtype = ARC_DT_FP16;
    reject(bad, out);
    bad = out;
    bad.dtype = ARCANE_DTYPE_UNKNOWN;
    reject(in, bad);
    bad = in;
    bad.row_stride_bytes = H * 4 - 4;
    reject(bad, out);
    bad.row_stride_bytes = H * 4 + 1;
    reject(bad, out);
    bad = out;
    bad.row_stride_bytes = H * 4 + 4;
    reject(in, bad);
    bad = in;
    --bad.size_bytes;
    reject(bad, out);
    exec.set_kv_slot(1);
    reject(in, out);
    exec.set_kv_slot(0);
    exec.set_kv_position(context - M + 1);
    reject(in, out);
    exec.set_kv_position(0);

    CHECK(exec.run_forward(in, out) == ARC_OK && exec.completed_stages() == 2);
    const auto& ring = *exec.boundary_ring(0);
    CHECK(ring.sequence(1) == 1 && !ring.occupied(1));
    CHECK(std::memcmp(output.data(), mono.data(), sizeof(output)) == 0);
    double max_abs = 0, diff2 = 0, norm2 = 0;
    for (size_t i = 0; i < output.size(); ++i) {
        const double delta = output[i] - golden[i];
        CHECK(std::isfinite(delta));
        max_abs = std::max(max_abs, std::abs(delta));
        diff2 += delta * delta;
        norm2 += golden[i] * golden[i];
    }
    const double rel_l2 = std::sqrt(diff2 / norm2);
    std::printf("5+3 vs FP64 max_abs=%.9g relative_L2=%.9g, monolithic FP32 0 ULP (%zu values)\n",
                max_abs, rel_l2, output.size());
    CHECK(norm2 > 1 && max_abs < 5e-5 && rel_l2 < 1e-6);

    Snapshots saved, changed, restored;
    CHECK(exec.save_kv_snapshots(saved) == ARC_OK && saved.size() == 2);
    CHECK(saved[0].size() == 5 * context * 1024 && saved[1].size() == 3 * context * 3072);
    constexpr unsigned pitch = H + 3;
    std::array<float, M * pitch> padded_in{}, padded_out{};
    padded_out.fill(-17);
    for (unsigned r = 0; r < M; ++r)
        std::copy_n(input.data() + r * H, H, padded_in.data() + r * pitch);
    arcane_activation_desc_t a{padded_in.data(), sizeof(padded_in), M, H, ARC_DT_FP32, pitch * 4};
    arcane_activation_desc_t b{padded_out.data(), sizeof(padded_out), 0, 0, ARC_DT_FP32, pitch * 4};
    exec.set_kv_position(M);
    CHECK(exec.run_forward(a, b) == ARC_OK && b.rows == M && b.cols == H);
    CHECK(ring.sequence(0) == 2 && !ring.occupied(0));
    for (unsigned r = 0; r < M; ++r) {
        CHECK(!std::memcmp(mono.data() + r * H, padded_out.data() + r * pitch, H * sizeof(float)));
        CHECK(padded_out[r * pitch + H] == -17);
    }
    CHECK(exec.save_kv_snapshots(changed) == ARC_OK);
    CHECK(changed[0] != saved[0] && changed[1] != saved[1]);
    auto truncated = saved;
    truncated.back().pop_back();
    CHECK(exec.restore_kv_snapshots(truncated) == ARC_INVALID && exec.last_failed_stage() == 1);
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == changed);
    CHECK(exec.restore_kv_snapshots(saved) == ARC_OK);
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == saved);

    std::atomic<bool> cancel{false};
    exec.set_progress_callback([&](size_t i) { if (!i) cancel.store(true, std::memory_order_release); });
    output.fill(-99);
    CHECK(exec.run_forward(in, out, &cancel) == ARC_TIMEOUT && cancel.load());
    CHECK(exec.completed_stages() == 1 && exec.last_failed_stage() == 0);
    CHECK(exec.last_error().find("cancelled") != std::string::npos);
    CHECK(std::all_of(output.begin(), output.end(), [](float x) { return x == -99; }));
    CHECK(exec.save_kv_snapshots(restored) == ARC_INVALID && restored.empty());
    CHECK(exec.restore_kv_snapshots(saved) == ARC_OK);
    exec.set_progress_callback({});
    cancel.store(false);
    CHECK(exec.run_forward(in, out, &cancel) == ARC_OK);
    CHECK(!std::memcmp(output.data(), mono.data(), sizeof(output)));
    // Destructor releases ring, both stages, all children and finally the modules.
}
} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 3 || argc == 6);
        PluginRegistry registry;
        std::string err;
        CHECK(!registry.load_plugin(std::string(argv[1]) + ".missing", err) && !err.empty());
        // Optional malformed fixtures in order: missing symbol, wrong ABI, null callbacks.
        for (int i = 3; i < argc; ++i) {
            constexpr const char* errors[] = {"missing required symbol", "abi_version mismatch", "corrupt"};
            CHECK(!registry.load_plugin(argv[i], err) && err.find(errors[i - 3]) != std::string::npos);
            CHECK(registry.plugin_count() == 0);
        }
        CHECK(registry.load_plugin(argv[1], err));
        CHECK(!registry.load_plugin(argv[1], err) && registry.plugin_count() == 1);
        CHECK(registry.load_plugin(argv[2], err));
        check_profiles(registry);
        pipeline(registry);
#ifdef RTLD_NOLOAD
        for (int i = 1; i <= 2; ++i) CHECK(!dlopen(argv[i], RTLD_NOLOAD | RTLD_NOW));
#endif
        std::puts("PASS hybrid runtime");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
