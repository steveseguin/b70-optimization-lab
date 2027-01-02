#ifndef ARCANE_HYBRID_RUNTIME_HPP
#define ARCANE_HYBRID_RUNTIME_HPP
// Header-only C++20 hybrid multi-vendor plugin registry, double-buffered
// host-pinned boundary ring, and multi-stage pipeline-parallel executor.
// Pure std headers + arcane_backend_abi.h + arcane_pp_planner.hpp + platform loader.

#include "arcane_backend_abi.h"
#include "arcane_pp_planner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
# include <malloc.h>
#else
# include <dlfcn.h>
#endif

namespace arcane::hybrid {

using arcane_device_info_t = ArcDeviceInfo;

// Host-side activation descriptor for pipeline boundaries.
// row_stride_bytes == 0 means tightly packed (cols * sizeof(float)).
struct arcane_activation_desc_t {
    void* data = nullptr;
    uint64_t size_bytes = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t dtype = ARCANE_DTYPE_F32;
    uint32_t row_stride_bytes = 0;
};

namespace detail {

inline void* open_shared_library(const std::string& path, std::string& err) {
#ifdef _WIN32
    HMODULE h = LoadLibraryA(path.c_str());
    if (!h) {
        err = "LoadLibraryA failed for " + path + " (win32 error " +
              std::to_string(static_cast<unsigned long>(GetLastError())) + ")";
        return nullptr;
    }
    return reinterpret_cast<void*>(h);
#else
    dlerror();
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char* m = dlerror();
        err = "dlopen failed for " + path + ": " + (m ? m : "unknown loader error");
        return nullptr;
    }
    return h;
#endif
}

inline void* find_library_symbol(void* handle, const char* name) {
    if (!handle || !name) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(handle), name));
#else
    dlerror();
    void* sym = dlsym(handle, name);
    if (dlerror() != nullptr) return nullptr;
    return sym;
#endif
}

inline void close_shared_library(void* handle) {
    if (!handle) return;
#ifdef _WIN32
    (void)FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
    (void)dlclose(handle);
#endif
}

// Keep plugin-owned strings and tables alive until every borrower is done.
struct Library {
    void* handle = nullptr;
    bool quarantined = false;
    ~Library() { if (!quarantined) close_shared_library(handle); }
};

inline std::string backend_error(const ArcBackendV1* vt) {
    const char* msg = vt && vt->last_error ? vt->last_error() : nullptr;
    return msg ? msg : "plugin error";
}

// Failed creations transfer nothing, even if they wrote the output.
template<class F, class... Args>
ArcStatus create_handle(uint64_t& handle, F create, Args... args) {
    uint64_t tmp = 0;
    ArcStatus st = create(args..., &tmp);
    if (st != ARC_OK) return st;
    if (!tmp) return ARC_DRIVER;
    handle = tmp;
    return ARC_OK;
}

inline void* aligned_host_alloc(size_t bytes) {
    constexpr size_t kAlign = 64;
    size_t rounded = (bytes + kAlign - 1u) / kAlign * kAlign;
    if (rounded == 0) rounded = kAlign;
#ifdef _WIN32
    return _aligned_malloc(rounded, kAlign);
#else
    return std::aligned_alloc(kAlign, rounded);
#endif
}

inline void aligned_host_free(void* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace detail

struct EnumeratedDevice {
    size_t plugin_index = 0;      // index of owning plugin in PluginRegistry
    uint32_t device_index = 0;    // device index inside that plugin
    uint64_t global_id = 0;       // stable unique id across this enumeration
    arcane_device_info_t info{};  // ArcDeviceInfo copy (strings plugin-owned)
    arcane_vendor_t vendor = ARCANE_VENDOR_UNKNOWN;
    uint64_t supported_layouts_mask = 0;

    std::shared_ptr<detail::Library> library;

    DeviceProfile to_device_profile() const {
        DeviceProfile d;
        d.id = static_cast<int>(global_id);
        d.vendor = vendor;
        d.pci_bdf = info.pci_bdf ? info.pci_bdf : "";
        d.usable_vram_bytes = info.vram_free;
        d.mem_bandwidth_gbps = info.vram_bandwidth_gbps ?
            static_cast<double>(info.vram_bandwidth_gbps) : 512.0;
        d.peak_fp16_tflops = 50.0;
        d.caps_mask = info.capability_flags;
        d.supports_vision_tower = (info.capability_flags & ARCANE_CAP_VISION_TOWER) != 0;
        d.supports_audio_tower = (info.capability_flags & ARCANE_CAP_AUDIO_TOWER) != 0;
        return d;
    }
};

class PluginRegistry {
public:
    PluginRegistry() = default;
    PluginRegistry(const PluginRegistry&) = delete;
    PluginRegistry& operator=(const PluginRegistry&) = delete;

    ~PluginRegistry() { unload_all(); }

    bool load_plugin(const std::string& path, std::string& out_error) {
        out_error.clear();
        if (path.empty() || path.find('\0') != std::string::npos) {
            out_error = "invalid plugin path";
            return false;
        }
        std::string lerr;
        auto library = std::make_shared<detail::Library>();
        void* handle = library->handle = detail::open_shared_library(path, lerr);
        if (!handle) {
            out_error = std::move(lerr);
            return false;
        }
        void* sym = detail::find_library_symbol(handle, ARCANE_BACKEND_GET_TABLE_SYMBOL);
        if (!sym) {
            out_error = "missing required symbol " + std::string(ARCANE_BACKEND_GET_TABLE_SYMBOL) +
                        " in " + path;
            return false;
        }
        auto get_table = reinterpret_cast<arcane_backend_get_table_fn>(sym);
        const ArcBackendV1* t = get_table(ARCANE_BACKEND_ABI_V1);
        if (!t) {
            out_error = "plugin returned NULL table for ABI v1 (ABI version mismatch) in " + path;
            return false;
        }
        if (t->abi_version != ARCANE_BACKEND_ABI_V1) {
            out_error = "plugin table abi_version mismatch in " + path;
            return false;
        }
        if (!arcane_backend_validate_table(t, ARCANE_BACKEND_ABI_V1)) {
            out_error = "corrupt ArcBackendV1 vtable (validation failed) in " + path;
            return false;
        }
        uint32_t count = 0;
        for (const auto& plugin : plugins_) {
            if (std::strcmp(plugin.table->backend_id, t->backend_id) == 0) {
                out_error = "duplicate backend ID in " + path;
                return false;
            }
        }
        if (t->probe(&count) != ARC_OK || !count || count > 64) {
            out_error = "plugin probe failed during load validation in " + path;
            return false;
        }
        plugins_.push_back(LoadedPlugin{std::move(library), t, path});
        return true;
    }

    bool load_plugin(const std::string& path) {
        std::string err;
        return load_plugin(path, err);
    }

    size_t plugin_count() const { return plugins_.size(); }
    bool any_quarantined() const {
        for (const auto& plugin : plugins_) {
            if (plugin.library && plugin.library->quarantined) return true;
        }
        return false;
    }

    const ArcBackendV1* table(size_t plugin_index) const {
        return plugin_index < plugins_.size() ? plugins_[plugin_index].table : nullptr;
    }

    std::string backend_id(size_t plugin_index) const {
        const ArcBackendV1* t = table(plugin_index);
        return t && t->backend_id ? t->backend_id : "";
    }

    std::vector<EnumeratedDevice> probe_devices(std::string* out_error = nullptr) const {
        std::vector<EnumeratedDevice> result;
        std::string first_error;
        for (size_t p = 0; p < plugins_.size(); ++p) {
            const ArcBackendV1* t = plugins_[p].table;
            uint32_t count = 0;
            if (plugins_[p].library->quarantined || t->probe(&count) != ARC_OK ||
                !count || count > 64 - result.size()) {
                if (first_error.empty()) first_error = "probe failed for plugin index " + std::to_string(p);
                continue;
            }
            for (uint32_t i = 0; i < count; ++i) {
                EnumeratedDevice ed;
                ed.info.struct_size = sizeof(ArcDeviceInfo);
                constexpr uint64_t required = ARCANE_CAP_ASYNC_DMA | ARCANE_CAP_STAGE_FORWARD |
                                              ARCANE_CAP_PINNED_HOST;
                if (t->device_info(i, &ed.info) != ARC_OK ||
                    ed.info.struct_size != sizeof(ArcDeviceInfo) || ed.info.device_index != i ||
                    !ed.info.pci_bdf || !*ed.info.pci_bdf || !ed.info.name || !*ed.info.name ||
                    ed.info.vram_free > ed.info.vram_total ||
                    (ed.info.capability_flags & required) != required ||
                    std::any_of(result.begin(), result.end(), [&](const auto& prev) {
                        return std::strcmp(prev.info.pci_bdf, ed.info.pci_bdf) == 0;
                    })) {
                    if (first_error.empty()) first_error = "device_info failed for plugin " + std::to_string(p);
                    continue;
                }
                ed.plugin_index = p;
                ed.device_index = i;
                ed.global_id = result.size();
                ArcDevice dev = 0;
                ed.library = plugins_[p].library;
                ArcStatus open_st = detail::create_handle(dev, t->open, i);
                if (open_st != ARC_OK) {
                    if (open_st == ARC_DRIVER || open_st == ARC_TIMEOUT) {
                        ed.library->quarantined = true;
                        if (first_error.empty()) first_error = "device open failed for plugin " + std::to_string(p);
                        break;
                    }
                    if (first_error.empty()) first_error = "device open failed for plugin " + std::to_string(p);
                    continue;
                }
                uint32_t vendor = 0, vbytes = sizeof(vendor);
                bool valid = t->query_capabilities(dev, "vendor", &vendor, &vbytes) == ARC_OK &&
                             vbytes == sizeof(vendor) && vendor != ARCANE_VENDOR_UNKNOWN;
                ed.vendor = vendor;
                uint64_t layouts = 0;
                uint32_t lbytes = sizeof(layouts);
                ArcStatus layout_st = t->query_capabilities(dev, "supported_layouts_mask", &layouts, &lbytes);
                if (layout_st == ARC_OK && lbytes == sizeof(layouts)) ed.supported_layouts_mask = layouts;
                else if (layout_st != ARC_UNSUPPORTED) valid = false;
                if (t->close(dev) != ARC_OK) {
                    ed.library->quarantined = true;
                    if (first_error.empty()) first_error = "probe device close failed";
                    break;
                }
                if (!valid) {
                    if (first_error.empty()) first_error = "invalid device capabilities";
                    continue;
                }
                result.push_back(ed);
            }
        }
        if (out_error) *out_error = first_error;
        return result;
    }

    std::vector<EnumeratedDevice> probe_devices(std::string& out_error) const {
        return probe_devices(&out_error);
    }

    void unload_all() {
        while (!plugins_.empty()) plugins_.pop_back();
    }

private:
    struct LoadedPlugin {
        std::shared_ptr<detail::Library> library;
        const ArcBackendV1* table = nullptr;
        std::string path;
    };
    std::vector<LoadedPlugin> plugins_;
};

// Two-slot ping-pong host-pinned boundary staging ring with slot occupancy,
// sequence ID, byte-size tracking and producer/consumer event handles.
class DoubleBufferedBoundaryRing {
public:
    DoubleBufferedBoundaryRing() = default;
    DoubleBufferedBoundaryRing(const DoubleBufferedBoundaryRing&) = delete;
    DoubleBufferedBoundaryRing& operator=(const DoubleBufferedBoundaryRing&) = delete;

    ~DoubleBufferedBoundaryRing() { release(); }

    bool initialize(const ArcBackendV1* vt, ArcDevice dev, uint64_t capacity_bytes,
                    bool force_fallback = false, std::string* out_error = nullptr,
                    const ArcBackendV1* consumer = nullptr, ArcDevice consumer_dev = 0) {
        if (!release()) {
            if (out_error) *out_error = "previous ring release failed";
            return false;
        }
        auto fail = [&](const std::string& msg) {
            release();
            if (out_error) *out_error = msg;
            return false;
        };
        if (capacity_bytes == 0 || capacity_bytes > SIZE_MAX / 2u)
            return fail("boundary ring capacity must be non-zero and representable");
        if (vt && !force_fallback &&
            (!dev || !arcane_backend_validate_table(vt, ARCANE_BACKEND_ABI_V1) ||
             (consumer && (!consumer_dev || !arcane_backend_validate_table(consumer, ARCANE_BACKEND_ABI_V1)))))
            return fail("invalid boundary ring backend or device");
        consumer_ = consumer ? consumer : vt;
        if (!consumer) consumer_dev = dev;
        capacity_ = capacity_bytes;
        vt_ = vt;
        dev_ = dev;
        use_plugin_ = (vt != nullptr && !force_fallback);
        for (size_t i = 0; i < 2; ++i) {
            if (use_plugin_) {
                void* p = nullptr;
                ArcStatus st = vt_->host_pin_alloc(dev_, capacity_bytes, &p);
                if (st != ARC_OK || !p) {
                    return fail(std::string("host_pin_alloc failed for boundary slot ") +
                                std::to_string(i) + ": " + backend_error());
                }
                slots_[i] = p;
            } else {
                void* p = detail::aligned_host_alloc(static_cast<size_t>(capacity_bytes));
                if (!p) return fail("aligned host fallback allocation failed for boundary slot");
                slots_[i] = p;
            }
            std::memset(slots_[i], 0, static_cast<size_t>(capacity_bytes));
            if (vt_ && dev_ && !force_fallback) {
                if (detail::create_handle(producer_events_[i], vt_->event_create, dev_) != ARC_OK ||
                    detail::create_handle(consumer_events_[i], consumer_->event_create, consumer_dev) != ARC_OK) {
                    return fail("event_create failed for boundary ring slot");
                }
            }
            occupied_[i] = false;
            seq_[i] = 0;
            size_[i] = 0;
        }
        initialized_ = true;
        return true;
    }

    // External DMA users must wait before releasing borrowed slot pointers.
    bool release() {
        for (size_t i = 2; i-- > 0;) {
            if (consumer_events_[i] && consumer_->event_destroy(consumer_events_[i]) != ARC_OK)
                release_failed_ = true;
            consumer_events_[i] = 0;
            if (producer_events_[i] && vt_->event_destroy(producer_events_[i]) != ARC_OK)
                release_failed_ = true;
            producer_events_[i] = 0;
            if (slots_[i]) {
                if (use_plugin_) {
                    if (vt_->host_pin_free(dev_, slots_[i]) != ARC_OK) release_failed_ = true;
                } else {
                    detail::aligned_host_free(slots_[i]);
                }
                slots_[i] = nullptr;
            }
            occupied_[i] = false;
            seq_[i] = 0;
            size_[i] = 0;
        }
        capacity_ = 0;
        initialized_ = false;
        use_plugin_ = false;
        vt_ = nullptr;
        dev_ = 0;
        consumer_ = nullptr;
        return !release_failed_;
    }

    bool initialized() const { return initialized_; }
    size_t capacity() const { return static_cast<size_t>(capacity_); }
    bool uses_plugin_pinned_memory() const { return initialized_ && use_plugin_; }
    static size_t slot_for_sequence(uint64_t seq) { return static_cast<size_t>(seq & 1u); }

    void* slot_data(size_t i) { return i < 2 ? slots_[i] : nullptr; }
    const void* slot_data(size_t i) const { return i < 2 ? slots_[i] : nullptr; }
    bool occupied(size_t i) const { return i < 2 && occupied_[i]; }
    uint64_t sequence(size_t i) const { return i < 2 ? seq_[i] : 0; }
    uint64_t size_bytes(size_t i) const { return i < 2 ? size_[i] : 0; }
    ArcEvent producer_event(size_t i) const { return i < 2 ? producer_events_[i] : 0; }
    ArcEvent consumer_event(size_t i) const { return i < 2 ? consumer_events_[i] : 0; }

    // Caller DMAs directly into slot_data(i), then commits metadata.
    bool commit_slot(size_t i, uint64_t seq, uint64_t bytes, std::string* err = nullptr) {
        if (!initialized_ || i >= 2 || occupied_[i] || i != slot_for_sequence(seq) || bytes > capacity_) {
            if (err) *err = "boundary ring commit out of bounds (slot or capacity)";
            return false;
        }
        occupied_[i] = true;
        seq_[i] = seq;
        size_[i] = bytes;
        return true;
    }

    bool write_slot(size_t i, uint64_t seq, const void* src, uint64_t bytes, std::string* err = nullptr) {
        if (!initialized_ || i >= 2 || occupied_[i] || i != slot_for_sequence(seq) || bytes > capacity_ || (bytes > 0 && !src)) {
            if (err) *err = "boundary ring write rejected (null source or capacity exceeded)";
            return false;
        }
        if (bytes > 0) std::memmove(slots_[i], src, static_cast<size_t>(bytes));
        return commit_slot(i, seq, bytes, err);
    }

    bool consume_slot(size_t i) {
        if (!initialized_ || i >= 2 || !occupied_[i]) return false;
        occupied_[i] = false;
        return true;
    }

    bool record_producer_event(size_t i, ArcStream producer_stream) {
        if (!initialized_ || i >= 2 || !vt_ || !producer_events_[i]) return false;
        return vt_->event_record(producer_stream, producer_events_[i]) == ARC_OK &&
               vt_->event_wait(producer_events_[i], UINT64_MAX) == ARC_OK;
    }

    bool record_consumer_event(size_t i, ArcStream consumer_stream) {
        if (!initialized_ || i >= 2 || !vt_ || !consumer_events_[i]) return false;
        return consumer_->event_record(consumer_stream, consumer_events_[i]) == ARC_OK &&
               consumer_->event_wait(consumer_events_[i], UINT64_MAX) == ARC_OK;
    }

private:
    friend class HybridPipelineExecutor;
    // Only used after a failed stream drain. These objects are plugin-owned
    // and must stay in the quarantined module while DMA may still be live.
    void quarantine() {
        producer_events_ = {};
        consumer_events_ = {};
        slots_ = {};
    }

    std::string backend_error() const {
        return detail::backend_error(vt_);
    }

    const ArcBackendV1* vt_ = nullptr;
    ArcDevice dev_ = 0;
    uint64_t capacity_ = 0;
    bool initialized_ = false;
    bool use_plugin_ = false;
    std::array<void*, 2> slots_{};
    const ArcBackendV1* consumer_ = nullptr;
    bool release_failed_ = false;
    std::array<ArcEvent, 2> producer_events_{};
    std::array<ArcEvent, 2> consumer_events_{};
    std::array<bool, 2> occupied_{};
    std::array<uint64_t, 2> seq_{};
    std::array<uint64_t, 2> size_{};
};

class HybridPipelineExecutor {
public:
    using StageConfigCallback = std::function<void(size_t stage_index, const StagePlan& plan,
                                                   ArcStageDesc& desc)>;
    using ProgressCallback = std::function<void(size_t completed_stage_index)>;

    HybridPipelineExecutor() = default;
    HybridPipelineExecutor(const HybridPipelineExecutor&) = delete;
    HybridPipelineExecutor& operator=(const HybridPipelineExecutor&) = delete;

    ~HybridPipelineExecutor() { teardown(); }

    bool initialize(PluginRegistry& registry, const ModelProfile& model,
                    const PlannerConfig& planner_cfg,
                    StageConfigCallback cb = StageConfigCallback{},
                    std::string* out_error = nullptr) {
        teardown();
        auto fail = [&](const std::string& msg) {
            last_error_ = msg;
            last_status_ = ARC_INVALID;
            last_failed_stage_ = -1;
            teardown();
            if (out_error) *out_error = last_error_;
            return false;
        };
        plan_ = {};
        if (model.hidden_size == 0) return fail("model hidden_size must be non-zero");

        std::string perr;
        enumerated_ = registry.probe_devices(&perr);
        if (!perr.empty()) return fail(perr);
        if (enumerated_.empty()) return fail("no devices enumerated from registry plugins");
        std::vector<DeviceProfile> profiles;
        profiles.reserve(enumerated_.size());
        for (const auto& ed : enumerated_) profiles.push_back(ed.to_device_profile());

        PlannerConfig cfg = planner_cfg;
        if (cfg.activation_elem_bytes != 2 && cfg.activation_elem_bytes != 4)
            return fail("invalid activation wire size");
        cfg.activation_elem_bytes = sizeof(float);  // executor wire is always FP32
        PlanResult plan = plan_asymmetric_pp(model, profiles, cfg);
        if (!plan.ok || plan.stages.empty())
            return fail("plan_asymmetric_pp failed: " + (plan.error.empty() ? "no stages" : plan.error));

        hidden_ = model.hidden_size;
        const uint32_t cfg_slots = planner_cfg.slots ? planner_cfg.slots : model.default_slots;
        const uint32_t cfg_ctx = planner_cfg.ctx_tokens ? planner_cfg.ctx_tokens :
                                 (model.default_ctx_tokens ? model.default_ctx_tokens : 4096u);
        if (cfg_slots > UINT32_MAX / 16u) return fail("slot count overflows max_rows");
        max_rows_ = std::max<uint32_t>(64u, cfg_slots ? cfg_slots * 16u : 64u);
        if (static_cast<uint64_t>(max_rows_) * hidden_ > SIZE_MAX / sizeof(float))
            return fail("activation buffer size overflow");
        const uint64_t act_bytes = static_cast<uint64_t>(max_rows_) * hidden_ * sizeof(float);
        if (hidden_ > UINT32_MAX / 4u || uint64_t{hidden_} * 4u > act_bytes)
            return fail("boundary activation size overflow");
        const uint64_t ring_capacity = act_bytes;

        plan_ = plan;
        stages_.reserve(plan.stages.size());
        uint32_t expected_begin = 0;
        for (size_t i = 0; i < plan.stages.size(); ++i) {
            const StagePlan& sp = plan.stages[i];
            if (sp.device_idx < 0 || static_cast<size_t>(sp.device_idx) >= enumerated_.size())
                return fail("planner produced out-of-range device_idx");
            const EnumeratedDevice& ed = enumerated_[static_cast<size_t>(sp.device_idx)];
            const ArcBackendV1* vt = registry.table(ed.plugin_index);
            if (!vt) return fail("enumerated device refers to unloaded plugin");

            StageResources sr;
            sr.vt = vt;
            sr.plugin_index = ed.plugin_index;
            sr.device_index = ed.device_index;
            stages_.push_back(sr);
            StageResources& s = stages_.back();

            ArcStatus st = detail::create_handle(s.dev, vt->open, ed.device_index);
            if (st != ARC_OK) {
                const std::string bmsg = plugin_last_error(vt);
                fail("device open failed: " + bmsg);
                last_status_ = st;
                last_failed_stage_ = static_cast<int>(i);
                return false;
            }

            uint32_t qb = sizeof(ArcKvSnapshotV1);
            ArcKvSnapshotV1 snap{};
            if (vt->query_capabilities(s.dev, "kv_snapshot_v1", &snap, &qb) == ARC_OK &&
                qb == sizeof(ArcKvSnapshotV1) && snap.struct_size == sizeof(ArcKvSnapshotV1) &&
                snap.abi_version == ARCANE_BACKEND_ABI_V1 && snap.bytes && snap.save && snap.restore) {
                s.snap = snap;
                s.has_snap = true;
            }

            if ((st = detail::create_handle(s.stream, vt->stream_create, s.dev)) != ARC_OK ||
                (st = detail::create_handle(s.event, vt->event_create, s.dev)) != ARC_OK ||
                (st = detail::create_handle(s.dma_event, vt->event_create, s.dev)) != ARC_OK) {
                const std::string bmsg = "stream/event create failed: " + plugin_last_error(vt);
                fail(bmsg);
                last_status_ = st;
                last_failed_stage_ = static_cast<int>(i);
                return false;
            }

            ArcStageDesc& d = s.desc;
            d.struct_size = sizeof(ArcStageDesc);
            d.model_family = 0x494B43u;
            d.layer_begin = sp.layer_begin;
            d.layer_end = sp.layer_end;
            d.hidden = hidden_;
            d.max_rows = max_rows_;
            d.kv_heads = 4;
            d.head_dim = 64;
            d.slots = cfg_slots ? cfg_slots : 1u;
            d.kv_dtype = ARC_DT_BF16;   // full 16-bit KV cache
            d.wire_dtype = ARC_DT_FP32; // FP32 activation wire
            d.kv_tokens = cfg_ctx ? cfg_ctx : 4096u;
            d.scratch_bytes = 0;
            if (cb) {
                const auto epoch = generation_;
                cb(i, sp, d);
                if (epoch != generation_) return fail("executor changed during stage configuration");
            }
            if (d.struct_size != sizeof(ArcStageDesc) || d.hidden != hidden_ || !d.max_rows || d.wire_dtype != ARC_DT_FP32 ||
                (d.kv_dtype != ARC_DT_BF16 && d.kv_dtype != ARC_DT_FP16) ||
                !d.kv_tokens || !d.slots) {
                fail("invalid stage geometry or dtype");
                last_failed_stage_ = static_cast<int>(i);
                return false;
            }
            if (d.layer_begin != expected_begin || d.layer_begin >= d.layer_end ||
                d.layer_begin != sp.layer_begin || d.layer_end != sp.layer_end) {
                fail("stage layer range is not contiguous from layer 0 at stage " + std::to_string(i));
                last_failed_stage_ = static_cast<int>(i);
                return false;
            }
            expected_begin = d.layer_end;
            if ((st = detail::create_handle(s.pool, vt->kv_pool_create, s.dev, &d)) != ARC_OK) {
                const std::string bmsg = "kv_pool_create failed: " + plugin_last_error(vt);
                fail(bmsg);
                last_status_ = st;
                last_failed_stage_ = static_cast<int>(i);
                return false;
            }
            ArcStageOpen sopen{};
            sopen.struct_size = sizeof(ArcStageOpen);
            sopen.kv_pool = s.pool;
            sopen.desc = &s.desc;
            if ((st = detail::create_handle(s.stage, vt->stage_open, s.dev, &sopen)) != ARC_OK) {
                const std::string bmsg = "stage_open failed: " + plugin_last_error(vt);
                fail(bmsg);
                last_status_ = st;
                last_failed_stage_ = static_cast<int>(i);
                return false;
            }
            if ((st = detail::create_handle(s.act_buf, vt->alloc, s.dev, act_bytes, 64)) != ARC_OK) {
                const std::string bmsg = "activation buffer alloc failed: " + plugin_last_error(vt);
                fail(bmsg);
                last_status_ = st;
                last_failed_stage_ = static_cast<int>(i);
                return false;
            }
            // A returned caller buffer must never remain a pending DMA target.
            if (i == 0 || i + 1 == plan.stages.size()) {
                void* host = nullptr;
                st = vt->host_pin_alloc(s.dev, act_bytes, &host);
                if (st != ARC_OK || !host) {
                    fail("host transfer allocation failed: " + plugin_last_error(vt));
                    last_failed_stage_ = static_cast<int>(i);
                    last_status_ = st == ARC_OK ? ArcStatus{ARC_DRIVER} : st;
                    return false;
                }
                s.host_buf = host;
            }
        }
        for (size_t b = 0; b + 1 < stages_.size(); ++b) {
            auto ring = std::make_unique<DoubleBufferedBoundaryRing>();
            std::string rerr;
            const StageResources& prod = stages_[b];
            const StageResources& dest = stages_[b + 1];
            if (!ring->initialize(prod.vt, prod.dev, ring_capacity, false, &rerr, dest.vt, dest.dev)) {
                if (!ring->release()) quarantine();
                fail("boundary ring initialize failed: " + rerr);
                return false;
            }
            rings_.push_back(std::move(ring));
        }

        kv_valid_ = true;
        next_seq_ = 1;
        position_ = 0;
        kv_slot_ = 0;
        completed_stages_.store(0, std::memory_order_relaxed);
        initialized_ = true;
        last_status_ = ARC_OK;
        last_error_.clear();
        last_failed_stage_ = -1;
        if (out_error) out_error->clear();
        return true;
    }

    bool initialize(PluginRegistry& registry, const ModelProfile& model,
                    const PlannerConfig& planner_cfg, std::string& out_error) {
        return initialize(registry, model, planner_cfg, StageConfigCallback{}, &out_error);
    }

    void set_progress_callback(ProgressCallback cb) { progress_cb_ = std::move(cb); }
    void set_kv_position(uint64_t position) { position_ = position; }
    void set_kv_slot(uint32_t slot) { kv_slot_ = slot; }

    uint32_t completed_stages() const { return completed_stages_.load(std::memory_order_relaxed); }
    ArcStatus last_status() const { return last_status_; }
    const std::string& last_error() const { return last_error_; }
    int last_failed_stage() const { return last_failed_stage_; }
    const PlanResult& plan_result() const { return plan_; }
    size_t stage_count() const { return stages_.size(); }
    size_t boundary_ring_count() const { return rings_.size(); }
    const DoubleBufferedBoundaryRing* boundary_ring(size_t i) const {
        return i < rings_.size() ? rings_[i].get() : nullptr;
    }

    ArcStatus run_forward(const arcane_activation_desc_t& input, arcane_activation_desc_t& output,
                          const std::atomic<bool>* cancel_flag = nullptr) {
        completed_stages_.store(0, std::memory_order_relaxed);
        if (!initialized_ || stages_.empty())
            return fail_forward(ARC_INVALID, -1, "executor is not initialized");

        if (!kv_valid_)
            return fail_forward(ARC_INVALID, -1, "restore KV after interrupted forward");
        const uint64_t position = position_;
        const uint32_t kv_slot = kv_slot_;
        const uint64_t packed_row = static_cast<uint64_t>(hidden_) * sizeof(float);
        const uint64_t in_stride = input.row_stride_bytes ? input.row_stride_bytes : packed_row;
        const uint64_t out_stride = output.row_stride_bytes ? output.row_stride_bytes : packed_row;

        if (input.dtype != ARCANE_DTYPE_F32)
            return fail_forward(ARC_INVALID, -1, "input dtype must be ARCANE_DTYPE_F32");
        if (input.cols != hidden_)
            return fail_forward(ARC_INVALID, -1, "input.cols does not match pipeline hidden_size");
        if (!input.rows || input.rows > max_rows_)
            return fail_forward(ARC_INVALID, -1, "input.rows outside [1, max_rows]");
        for (size_t i = 0; i < stages_.size(); ++i) {
            const auto& d = stages_[i].desc;
            if (input.rows > d.max_rows || input.rows > d.kv_tokens ||
                position > d.kv_tokens - input.rows || kv_slot >= d.slots)
                return fail_forward(ARC_INVALID, static_cast<int>(i), "rows, position or slot out of bounds");
        }
        if (in_stride < packed_row || in_stride % sizeof(float) != 0 || !input.data)
            return fail_forward(ARC_INVALID, -1, "invalid input row_stride_bytes or null data");
        if (input.rows > 1 && in_stride > (UINT64_MAX - packed_row) / (input.rows - 1))
            return fail_forward(ARC_INVALID, -1, "input stride size overflow");
        const uint64_t in_extent = (input.rows - 1ull) * in_stride + packed_row;
        if (input.size_bytes < in_extent || in_extent > UINTPTR_MAX - reinterpret_cast<uintptr_t>(input.data))
            return fail_forward(ARC_INVALID, -1, "input buffer size_bytes smaller than strided extent");

        if (!output.data || (output.cols != 0 && output.cols != hidden_) || output.dtype != ARCANE_DTYPE_F32 ||
            (output.rows && output.rows != input.rows))
            return fail_forward(ARC_INVALID, -1, "invalid output descriptor dtype/cols/data");
        if (out_stride < packed_row || out_stride % sizeof(float) != 0)
            return fail_forward(ARC_INVALID, -1, "invalid output row_stride_bytes");
        if (input.rows > 1 && out_stride > (UINT64_MAX - packed_row) / (input.rows - 1))
            return fail_forward(ARC_INVALID, -1, "output stride size overflow");
        const uint64_t out_extent = (input.rows - 1ull) * out_stride + packed_row;
        if (output.size_bytes < out_extent || out_extent > UINTPTR_MAX - reinterpret_cast<uintptr_t>(output.data))
            return fail_forward(ARC_INVALID, -1, "output buffer size_bytes smaller than strided extent");

        const uint64_t xfer_bytes = static_cast<uint64_t>(input.rows) * packed_row;
        if (xfer_bytes > static_cast<uint64_t>(max_rows_) * hidden_ * sizeof(float))
            return fail_forward(ARC_INVALID, -1, "activation transfer exceeds device buffer capacity");

        const uint64_t timeout_ns = 5ULL * 1000ULL * 1000ULL * 1000ULL; // 5 s
        // Keep DMA off caller-owned memory: even a failed drain cannot
        // leave the backend reading or writing a returned stack buffer.
        if (cancelled(cancel_flag))
            return fail_forward(ARC_TIMEOUT, -1, "cancelled before input");
        const uint64_t seq = next_seq_++;
        auto abort_submission = [&](ArcStatus code, size_t i, const char* op) {
            initialized_ = false;
            auto& st = stages_[i];
            const auto msg = plugin_last_error(st.vt);
            if (st.vt->synchronize(st.stream, timeout_ns) != ARC_OK) {
                // V1 forbids freeing or unloading memory still in use by unknown DMA.
                quarantine();
                for (auto& ring : rings_) ring->quarantine();
                stages_.clear();
                rings_.clear();
            }
            return fail_forward(code, static_cast<int>(i), std::string(op) + " failed: " + msg);
        };

        const size_t slot_idx = DoubleBufferedBoundaryRing::slot_for_sequence(seq);
        for (size_t s = 0; s < stages_.size(); ++s) {
            if (cancelled(cancel_flag)) {
                if (s) rings_[s - 1]->consume_slot(slot_idx);
                return fail_forward(ARC_TIMEOUT, static_cast<int>(s), "cancelled between stages");
            }

            StageResources& st = stages_[s];
            const void* h2d_ptr = nullptr;
            if (s == 0) {
                for (uint32_t r = 0; r < input.rows; ++r)
                    std::memcpy(static_cast<uint8_t*>(st.host_buf) + r * packed_row,
                                static_cast<const uint8_t*>(input.data) + r * in_stride,
                                static_cast<size_t>(packed_row));
                h2d_ptr = st.host_buf;
            } else {
                DoubleBufferedBoundaryRing& ring = *rings_[s - 1];
                if (!ring.occupied(slot_idx) || ring.sequence(slot_idx) != seq ||
                    ring.size_bytes(slot_idx) != xfer_bytes)
                    return fail_forward(ARC_DRIVER, static_cast<int>(s - 1),
                                        "boundary ring slot metadata mismatch before H2D");
                h2d_ptr = ring.slot_data(slot_idx);
            }

            const ArcEvent ready = s ? rings_[s - 1]->consumer_event(slot_idx) : st.dma_event;
            ArcStatus st_code = st.vt->h2d_async(st.stream, st.act_buf, h2d_ptr, xfer_bytes, ready);
            if (st_code == ARC_OK) st_code = st.vt->event_wait(ready, timeout_ns);
            if (st_code != ARC_OK) return abort_submission(st_code, s, "input H2D DMA");
            if (s) rings_[s - 1]->consume_slot(slot_idx);

            if (cancelled(cancel_flag))
                return fail_forward(ARC_TIMEOUT, static_cast<int>(s), "cancelled before stage forward");

            kv_valid_ = false; // only a complete forward or restore publishes all stages
            st_code = st.vt->stage_forward(st.stage, st.act_buf, input.rows, kv_slot, position,
                                           st.stream, st.event);
            if (st_code == ARC_OK) st_code = st.vt->event_wait(st.event, timeout_ns);
            if (st_code != ARC_OK)
                return abort_submission(st_code, s, "stage_forward");

            completed_stages_.fetch_add(1, std::memory_order_relaxed);
            if (progress_cb_) {
                const auto epoch = generation_;
                auto callback = progress_cb_;
                callback(s);
                if (epoch != generation_ || !initialized_ || kv_valid_)
                    return fail_forward(ARC_INVALID, static_cast<int>(s), "executor changed during forward");
            }

            if (cancelled(cancel_flag))
                return fail_forward(ARC_TIMEOUT, static_cast<int>(s), "cancelled after stage forward");

            if (s + 1 < stages_.size()) {
                DoubleBufferedBoundaryRing& ring = *rings_[s];
                if (ring.occupied(slot_idx) || xfer_bytes > ring.capacity())
                    return fail_forward(ARC_INVALID, static_cast<int>(s),
                                        "boundary activation exceeds ring slot capacity");
                const ArcEvent done = ring.producer_event(slot_idx);
                st_code = st.vt->d2h_async(st.stream, ring.slot_data(slot_idx), st.act_buf, xfer_bytes, done);
                if (st_code == ARC_OK) st_code = st.vt->event_wait(done, timeout_ns);
                if (st_code != ARC_OK) return abort_submission(st_code, s, "boundary D2H DMA");
                std::string rerr;
                if (!ring.commit_slot(slot_idx, seq, xfer_bytes, &rerr))
                    return fail_forward(ARC_DRIVER, static_cast<int>(s), rerr);
            }
        }

        StageResources& last = stages_.back();
        ArcStatus st_code = last.vt->d2h_async(last.stream, last.host_buf, last.act_buf, xfer_bytes, last.dma_event);
        if (st_code == ARC_OK) st_code = last.vt->event_wait(last.dma_event, timeout_ns);
        if (st_code != ARC_OK) return abort_submission(st_code, stages_.size() - 1, "output D2H DMA");
        for (uint32_t r = 0; r < input.rows; ++r)
            std::memcpy(static_cast<uint8_t*>(output.data) + r * out_stride,
                        static_cast<uint8_t*>(last.host_buf) + r * packed_row, static_cast<size_t>(packed_row));
        kv_valid_ = true;
        output.rows = input.rows;
        output.cols = hidden_;
        output.dtype = ARCANE_DTYPE_F32;
        last_status_ = ARC_OK;
        last_failed_stage_ = -1;
        last_error_.clear();
        return ARC_OK;
    }

    ArcStatus save_kv_snapshots(std::vector<std::vector<uint8_t>>& out_snapshots,
                                std::string* out_error = nullptr) {
        out_snapshots.clear();
        std::vector<std::vector<uint8_t>> pending;
        if (!initialized_ || !kv_valid_ || stages_.empty()) {
            last_status_ = ARC_INVALID;
            last_error_ = "save_kv_snapshots: executor or KV incomplete";
            if (out_error) *out_error = last_error_;
            return last_status_;
        }
        for (size_t i = 0; i < stages_.size(); ++i) {
            const StageResources& s = stages_[i];
            if (!s.has_snap) {
                last_failed_stage_ = static_cast<int>(i);
                last_status_ = ARC_UNSUPPORTED;
                last_error_ = "stage " + std::to_string(i) + " does not support kv_snapshot_v1";
                if (out_error) *out_error = last_error_;
                return last_status_;
            }
            uint64_t bytes = 0;
            ArcStatus st = s.snap.bytes(s.pool, &bytes);
            if (st != ARC_OK || !bytes || bytes > std::vector<uint8_t>().max_size()) {
                last_status_ = st != ARC_OK ? st : ArcStatus{ARC_INVALID};
                last_failed_stage_ = static_cast<int>(i);
                last_error_ = "snapshot bytes query failed at stage " + std::to_string(i) + ": " +
                              plugin_last_error(s.vt);
                if (out_error) *out_error = last_error_;
                return last_status_;
            }
            pending.emplace_back(static_cast<size_t>(bytes));
            st = s.snap.save(s.pool, pending.back().data(), bytes);
            if (st != ARC_OK) {
                last_status_ = st;
                last_failed_stage_ = static_cast<int>(i);
                last_error_ = "snapshot save failed at stage " + std::to_string(i) + ": " +
                              plugin_last_error(s.vt);
                if (out_error) *out_error = last_error_;
                return last_status_;
            }
        }
        out_snapshots.swap(pending);
        last_status_ = ARC_OK;
        last_failed_stage_ = -1;
        last_error_.clear();
        if (out_error) out_error->clear();
        return ARC_OK;
    }

    ArcStatus restore_kv_snapshots(const std::vector<std::vector<uint8_t>>& in_snapshots,
                                   std::string* out_error = nullptr) {
        if (!initialized_ || in_snapshots.size() != stages_.size() || stages_.empty()) {
            last_status_ = ARC_INVALID;
            last_error_ = "restore_kv_snapshots: snapshot count mismatch or uninitialized executor";
            if (out_error) *out_error = last_error_;
            return last_status_;
        }
        // Validate every stage size first so validation failures restore nothing.
        for (size_t i = 0; i < stages_.size(); ++i) {
            const StageResources& s = stages_[i];
            uint64_t bytes = 0;
            ArcStatus st = s.has_snap ? s.snap.bytes(s.pool, &bytes) : ArcStatus{ARC_UNSUPPORTED};
            if (st != ARC_OK || bytes != in_snapshots[i].size()) {
                last_status_ = st != ARC_OK ? st : ArcStatus{ARC_INVALID};
                last_failed_stage_ = static_cast<int>(i);
                last_error_ = "snapshot size mismatch at stage " + std::to_string(i) +
                              (s.has_snap ? ": " + plugin_last_error(s.vt) : " (no snapshot support)");
                if (out_error) *out_error = last_error_;
                return last_status_;
            }
        }
        kv_valid_ = false;
        for (size_t i = 0; i < stages_.size(); ++i) {
            const StageResources& s = stages_[i];
            ArcStatus st = s.snap.restore(s.pool, in_snapshots[i].data(), in_snapshots[i].size());
            if (st != ARC_OK) {
                last_status_ = st;
                last_failed_stage_ = static_cast<int>(i);
                last_error_ = "snapshot restore failed at stage " + std::to_string(i) + ": " +
                              plugin_last_error(s.vt);
                if (out_error) *out_error = last_error_;
                return last_status_;
            }
        }
        kv_valid_ = true;
        last_status_ = ARC_OK;
        last_failed_stage_ = -1;
        last_error_.clear();
        if (out_error) out_error->clear();
        return ARC_OK;
    }

    // Each submission has either completed its host wait or been drained.
    // Release in reverse acquisition order, with both modules still retained.
    void teardown() {
        ++generation_;
        initialized_ = false;
        bool clean = true;
        while (!rings_.empty()) {
            if (!rings_.back()->release()) clean = false;
            rings_.pop_back();
        }
        while (!stages_.empty()) {
            auto& s = stages_.back();
            if (s.host_buf && s.vt->host_pin_free(s.dev, s.host_buf) != ARC_OK) clean = false;
            if (s.act_buf && s.vt->free(s.dev, s.act_buf) != ARC_OK) clean = false;
            if (s.stage && s.vt->stage_close(s.stage) != ARC_OK) clean = false;
            else if (s.pool && s.vt->kv_pool_destroy(s.pool) != ARC_OK) clean = false;
            if (s.dma_event && s.vt->event_destroy(s.dma_event) != ARC_OK) clean = false;
            if (s.event && s.vt->event_destroy(s.event) != ARC_OK) clean = false;
            if (s.stream && s.vt->stream_destroy(s.stream) != ARC_OK) clean = false;
            if (clean && s.dev && s.vt->close(s.dev) != ARC_OK) clean = false;
            stages_.pop_back();
        }
        if (!clean) {
            quarantine();
            last_status_ = ARC_DRIVER;
            last_error_ = "plugin release failed";
        }
        while (!enumerated_.empty()) enumerated_.pop_back();
    }

private:
    void quarantine() {
        for (auto& ed : enumerated_) ed.library->quarantined = true;
    }

    struct StageResources {
        const ArcBackendV1* vt = nullptr;
        size_t plugin_index = 0;
        uint32_t device_index = 0;
        ArcDevice dev = 0;
        ArcStream stream = 0;
        ArcEvent event = 0;
        ArcEvent dma_event = 0;
        ArcKvPool pool = 0;
        ArcStage stage = 0;
        ArcBuffer act_buf = 0;
        void* host_buf = nullptr;
        ArcStageDesc desc{};
        ArcKvSnapshotV1 snap{};
        bool has_snap = false;
    };

    static std::string plugin_last_error(const ArcBackendV1* vt) {
        return detail::backend_error(vt);
    }

    static bool cancelled(const std::atomic<bool>* flag) {
        return flag && flag->load(std::memory_order_acquire);
    }

    ArcStatus fail_forward(ArcStatus st, int stage_idx, const std::string& msg) {
        last_status_ = st;
        last_failed_stage_ = stage_idx;
        last_error_ = (stage_idx >= 0 ? ("stage " + std::to_string(stage_idx) + ": ") : std::string()) + msg;
        return st;
    }

    bool initialized_ = false;
    bool kv_valid_ = false;
    uint32_t hidden_ = 0;
    uint32_t max_rows_ = 64;
    uint64_t position_ = 0;
    uint32_t kv_slot_ = 0;
    uint64_t generation_ = 0;
    uint64_t next_seq_ = 1;
    ProgressCallback progress_cb_;
    std::atomic<uint32_t> completed_stages_{0};
    ArcStatus last_status_ = ARC_OK;
    std::string last_error_;
    int last_failed_stage_ = -1;
    std::vector<EnumeratedDevice> enumerated_;
    PlanResult plan_;
    std::vector<StageResources> stages_;
    std::vector<std::unique_ptr<DoubleBufferedBoundaryRing>> rings_;
};

} // namespace arcane::hybrid

#endif // ARCANE_HYBRID_RUNTIME_HPP
