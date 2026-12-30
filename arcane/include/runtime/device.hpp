#pragma once
// shared/device.hpp — Shared Xe2 Per-Card SYCL Device Context, 512 MiB VRAM Reserve Guard,
// Bounded 16 MiB Host-Staged Uploader, Column/Row/Expert TP Sharding, & Copy-Engine Drain.
//
// Strict hardware safety contract (matches inkling2/src/device.hpp):
//   - Dedicated per-card sycl::context(d): a shared default context spills card memory into host RAM on Intel xe!
//     (A multi-card SYCL context costs host RAM 1:1 per card byte: notes/2026-11-09-dsv41-device-load-host-memory.md
//     §1. Peer reads therefore import a peer's buffer into this card's context via Level Zero IPC handles
//     (L0FastApi::ipc_ok), the DeepSeek engine's pattern, measured as fast as a shared native context on 2026-11-11.)
//   - Hard VRAM cap (total_mem - reserve, default 512 MiB) so xe never silently spills past 32 GiB into host RAM.
//   - B70_VRAM_CAP_MIB (opt-in) plans and enforces a smaller card than the hardware has. See parse_vram_cap_mib().
//   - 20 ms destructor drain after q.wait() + sycl::free() to prevent copy-engine resets on rapid exit.
//
// -DB70_SHARED_HOST_ONLY (or B70_DEVICE_VRAM_CAP_ONLY, for a SYCL build without the loaders on its include path)
// exposes only the SYCL-free VRAM cap parser and arithmetic below.

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "prof_timeline.hpp"
#include "dma_quarantine.hpp"

namespace b70 {

// ---- B70_VRAM_CAP_MIB: simulate smaller cards (e.g. 16 GiB on a 32 GiB one) -----------------------------------------
// One positive MiB count for every rank, or exactly n_ranks comma-separated counts in rank (--cards) order: entry r
// belongs to the r-th card listed, never to physical card r. Unset or empty -> no cap (empty result), whatever
// n_ranks is. A single value is expanded to n_ranks entries. Anything else throws std::invalid_argument: a non-digit,
// sign, space or empty token, 0, a value above kMaxVramCapMib, a count other than 1 or n_ranks, or n_ranks
// outside [1, 8].
inline constexpr uint32_t kMaxVramCapMib = 1u << 24;   // 16 TiB
inline constexpr size_t kMaxVramCapRanks = 8;

inline std::vector<uint32_t> parse_vram_cap_mib(const char* v, size_t n_ranks,
                                                const char* env_name = "B70_VRAM_CAP_MIB") {
    std::vector<uint32_t> caps;
    if (!v || !*v) return caps;
    const std::string name(env_name);
    if (n_ranks < 1 || n_ranks > kMaxVramCapRanks)
        throw std::invalid_argument(name + ": rank count outside [1, " + std::to_string(kMaxVramCapRanks) + "]");
    const char* const end = v + std::strlen(v);
    for (const char* p = v;;) {
        const char* const comma = std::find(p, end, ',');
        uint32_t x = 0;
        const auto [ptr, ec] = std::from_chars(p, comma, x);
        if (p == comma || ec != std::errc{} || ptr != comma || x == 0 || x > kMaxVramCapMib)
            throw std::invalid_argument(name + ": '" + std::string(p, comma) + "' is not a MiB count in [1, " +
                                        std::to_string(kMaxVramCapMib) + "]");
        caps.push_back(x);
        if (comma == end) break;
        p = comma + 1;
    }
    if (caps.size() != 1 && caps.size() != n_ranks)
        throw std::invalid_argument(name + ": " + std::to_string(caps.size()) + " values for " +
                                    std::to_string(n_ranks) + " ranks (give 1 or " + std::to_string(n_ranks) + ")");
    if (caps.size() == 1) caps.assign(n_ranks, caps[0]);
    return caps;
}

// The arithmetic behind DeviceContext's accessors, SYCL-free so a CPU test runs the production formulas.
// A cap at or above the hardware size (or 0) is no cap: 0.
inline size_t compute_vram_cap_bytes(uint32_t cap_mib, size_t hw_total) noexcept {
    const size_t req = static_cast<size_t>(cap_mib) << 20;
    return (req > 0 && req < hw_total) ? req : 0;
}
inline size_t compute_total_mem(size_t hw_total, size_t vram_cap_bytes) noexcept {
    return (vram_cap_bytes > 0 && vram_cap_bytes < hw_total) ? vram_cap_bytes : hw_total;
}
// Nothing may be allocated (0) when the reserve covers the whole (capped) card.
inline size_t compute_vram_limit(size_t total, size_t reserve) noexcept {
    return total > reserve ? total - reserve : 0;
}
// VmmKvPool compares its reserve with the hardware's free memory, so under a cap the reserve must also cover the
// capped-off part: hw - vram_limit(). Without a cap that is the plain reserve (0 for B70_MEM_RESERVE_MB=0).
inline size_t compute_vmm_reserve_bytes(size_t hw_total, size_t vram_limit) noexcept {
    return hw_total - std::min(hw_total, vram_limit);
}
// Free bytes a capped card would report: min(hw_free, cap - tracked use). extra_tracked is what the caller allocated
// outside DeviceContext::alloc_dev (VMM pages, pooled exchange buffers, ...).
inline size_t compute_effective_free_mem(size_t hw_free, size_t vram_cap_bytes, size_t total_vram_bytes,
                                         size_t extra_tracked = 0) noexcept {
    if (vram_cap_bytes == 0) return hw_free;
    const size_t used = extra_tracked > std::numeric_limits<size_t>::max() - total_vram_bytes
        ? std::numeric_limits<size_t>::max() : total_vram_bytes + extra_tracked;
    return std::min(hw_free, vram_cap_bytes > used ? vram_cap_bytes - used : size_t{0});
}
inline bool vram_alloc_fits(size_t vram_limit, size_t total_vram_bytes, size_t bytes) noexcept {
    return bytes <= vram_limit && total_vram_bytes <= vram_limit - bytes;
}

// caps_mib[r] goes to the r-th opened device (rank order). Empty = no cap. Device is DeviceContext outside tests.
template <class Device>
void apply_vram_caps(std::vector<Device>& devs, const std::vector<uint32_t>& caps_mib) {
    if (caps_mib.empty()) return;
    if (caps_mib.size() != devs.size())
        throw std::logic_error("apply_vram_caps: " + std::to_string(caps_mib.size()) + " caps for " +
                               std::to_string(devs.size()) + " devices");
    for (size_t r = 0; r < devs.size(); ++r) devs[r].set_vram_cap_mib(caps_mib[r]);
}
// Call right after opening the devices, before any free-memory query, allocation or KV sizing. Returns the caps.
template <class Device>
std::vector<uint32_t> apply_vram_caps_from_env(std::vector<Device>& devs, const char* env_name = "B70_VRAM_CAP_MIB") {
    auto caps = parse_vram_cap_mib(std::getenv(env_name), devs.size(), env_name);
    apply_vram_caps(devs, caps);
    return caps;
}
// The same for one device: `rank` of `n_ranks`. Returns its cap in MiB, 0 = none.
template <class Device>
uint32_t apply_vram_cap_from_env(Device& d, size_t rank, size_t n_ranks, const char* env_name = "B70_VRAM_CAP_MIB") {
    const auto caps = parse_vram_cap_mib(std::getenv(env_name), n_ranks, env_name);
    if (caps.empty()) return 0;
    d.set_vram_cap_mib(caps.at(rank));
    return caps[rank];
}

} // namespace b70

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_DEVICE_VRAM_CAP_ONLY)
#include "device_weight.hpp"
#include "gguf.hpp"
#include "prof_hook.hpp"
#include "prof_sink.hpp"
#include "safetensors.hpp"
#include "xebit4_ptr_meta.hpp"

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <sycl/sycl.hpp>
#include "pci_bdf.hpp"
#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include "ze_dyn_loader.hpp"
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define B70_HAS_L0_PCI_INTEROP 1
#if defined(__linux__)
#include <dlfcn.h>
#define B70_HAS_L0_BCS_INTEROP 1
#endif
#endif
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include "prof_timeline.hpp"
#include "dma_quarantine.hpp"

namespace b70 {

inline bool b70_prof_enabled() {
    static const bool on = env_flag("B70_PROF", false);
    return on;
}

// Opt-in zero-overhead GPU hardware-event + host-wall profiler (active ONLY when B70_PROF=1).
// Tracks exact GPU kernel busy time (command_end - command_start), GPU span (last_end - first_start),
// TP/sync stalls, inter-kernel idle gaps (span - busy), achieved GB/s, and host-side wall buckets.
struct ProfAccum {
    struct EvRec {
        const char* label = nullptr;
        sycl::event ev;
        std::optional<sycl::event> ev_start; // when set: duration = ev.end - ev_start.start (sync pair: D2H..H2D)
        double bytes = 0.0;
        bool count_in_busy = true;
        bool detail_only = false; // own row only: not in busy / tp_sync / span / gaps (a span row already covers it)
        bool is_span = false;     // elapsed barrier interval: tracked separately from kernel events / launch counts
    };
    using Row = prof::Row;
    struct HostRow {
        double ms = 0.0;
        long calls = 0;
    };
    using SpanRow = prof::SpanRow;
    using GapRow = prof::GapRow;

    bool on = false;
    std::string tag;
    std::vector<EvRec> pending;
    std::map<std::string, Row> rows;
    std::map<std::string, SpanRow> span_rows;
    std::map<std::string, HostRow> host_rows;
    std::map<std::string, GapRow> gap_rows;
    double busy_ms = 0.0;
    double sync_ms = 0.0;
    double busy_union_ms = 0.0;
    double sync_excl_ms = 0.0;
    double busy_overlap_ms = 0.0;
    double busy_sync_overlap_ms = 0.0;
    double span_ms = 0.0;
    double unclassified_span_ms = 0.0;
    double uncovered_gap_ms = 0.0;
    double wall_ms = 0.0;
    long steps = 0;
    long total_tokens = 0;

    ProfAccum() = default;
    explicit ProfAccum(std::string name, bool enable = b70_prof_enabled())
        : on(enable), tag(std::move(name)) {
        if (on) pending.reserve(2048);
    }

    void reset_all() {
        pending.clear();
        rows.clear();
        span_rows.clear();
        host_rows.clear();
        gap_rows.clear();
        busy_ms = 0.0;
        sync_ms = 0.0;
        busy_union_ms = 0.0;
        sync_excl_ms = 0.0;
        busy_overlap_ms = 0.0;
        busy_sync_overlap_ms = 0.0;
        span_ms = 0.0;
        unclassified_span_ms = 0.0;
        uncovered_gap_ms = 0.0;
        wall_ms = 0.0;
        steps = 0;
        total_tokens = 0;
    }

    void add_event(const char* label, sycl::event e, double bytes = 0.0, bool count_in_busy = true) {
        if (!on) return;
        pending.push_back(EvRec{label, std::move(e), std::nullopt, bytes, count_in_busy});
    }

    // Record a GPU-timeline span from first_ev.command_start() to last_ev.command_end() (e.g. D2H..H2D allreduce)
    void add_sync_pair(const char* label, sycl::event first_ev, sycl::event last_ev,
                       double bytes = 0.0, bool count_in_busy = false) {
        if (!on) return;
        pending.push_back(EvRec{label, std::move(last_ev), std::move(first_ev), bytes, count_in_busy});
    }

    // Record an elapsed barrier-to-barrier GPU span without counting it as a kernel launch or busy kernel time.
    void add_elapsed_span(const char* label, sycl::event first_ev, sycl::event last_ev) {
        if (!on) return;
        pending.push_back(EvRec{label, std::move(last_ev), std::move(first_ev), 0.0, false, true, true});
    }

    // A kernel already covered by a span row (e.g. the P2P reduce inside its tp_allreduce_* sync pair): its own row
    // shows its time and GB/s without counting it twice in busy / tp_sync.
    void add_event_detail(const char* label, sycl::event e, double bytes = 0.0) {
        if (!on) return;
        pending.push_back(EvRec{label, std::move(e), std::nullopt, bytes, false, true});
    }

    void add_host(const char* label, double ms) {
        if (!on) return;
        auto& hr = host_rows[label];
        hr.ms += ms;
        hr.calls++;
    }

    // Fold pending GPU events into summary buckets AFTER q.wait().
    void collect(double step_wall_ms, int step_tokens = 1) {
        if (!on) return;
        wall_ms += step_wall_ms;
        steps++;
        total_tokens += step_tokens;
        if (pending.empty()) return;

        std::vector<prof::TimelineSample> samples;
        samples.reserve(pending.size());
        for (auto& rec : pending) {
            uint64_t a = 0, b = 0;
            try {
                b = rec.ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                if (rec.ev_start.has_value()) {
                    a = rec.ev_start->get_profiling_info<sycl::info::event_profiling::command_start>();
                } else {
                    a = rec.ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                }
            } catch (...) {
                continue;
            }
            if (b < a) continue;
            samples.push_back(prof::TimelineSample{
                rec.label, a, b, rec.bytes, rec.count_in_busy, rec.detail_only, rec.is_span, true
            });
        }
        const prof::StepFoldResult folded = prof::fold_step_timeline(samples, rows, span_rows, gap_rows);
        busy_ms += folded.busy_ms;
        sync_ms += folded.sync_ms;
        busy_union_ms += folded.busy_union_ms;
        sync_excl_ms += folded.sync_excl_ms;
        busy_overlap_ms += folded.busy_overlap_ms;
        busy_sync_overlap_ms += folded.busy_sync_overlap_ms;
        span_ms += folded.span_ms;
        unclassified_span_ms += folded.unclassified_span_ms;
        uncovered_gap_ms += folded.uncovered_gap_ms;
        pending.clear();
    }

    void report(FILE* f) const {
        if (!on || steps <= 0) return;
        const double inv_s = 1.0 / static_cast<double>(steps);
        const double inv_t = total_tokens > 0 ? (1.0 / static_cast<double>(total_tokens)) : inv_s;
        long total_launches = 0;
        for (const auto& kv : rows) total_launches += kv.second.launches;

        std::vector<std::pair<std::string, Row>> sorted(rows.begin(), rows.end());
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            return a.second.ms > b.second.ms;
        });

        const std::string hdr = prof::format_summary_line(
            tag, steps, total_tokens, wall_ms, span_ms,
            busy_ms, sync_ms, busy_union_ms, sync_excl_ms,
            busy_overlap_ms, busy_sync_overlap_ms,
            unclassified_span_ms, uncovered_gap_ms,
            total_launches, !span_rows.empty()
        );
        std::fputs(hdr.c_str(), f);
        std::fprintf(
            f,
            "[B70_PROF:%s] %-24s %9s %9s %7s %8s %9s %9s\n",
            tag.c_str(), "bucket", "ms/step", "ms/tok", "%wall", "lnch/stp", "us/lnch", "GB/s"
        );
        for (const auto& [lbl, r] : sorted) {
            double ms_s = r.ms * inv_s;
            double ms_t = r.ms * inv_t;
            double pct = wall_ms > 0.0 ? (100.0 * r.ms / wall_ms) : 0.0;
            double lnch_s = static_cast<double>(r.launches) * inv_s;
            double us_l = r.launches > 0 ? (1e3 * r.ms / static_cast<double>(r.launches)) : 0.0;
            double gbps = (r.ms > 0.0 && r.bytes > 0.0) ? (r.bytes / (r.ms * 1e6)) : 0.0;
            std::fprintf(
                f,
                "[B70_PROF:%s] %-24s %9.3f %9.3f %6.2f%% %8.1f %9.2f %9.1f\n",
                tag.c_str(), lbl.c_str(), ms_s, ms_t, pct, lnch_s, us_l, gbps
            );
        }

        if (!span_rows.empty()) {
            std::vector<std::pair<std::string, SpanRow>> ssorted(span_rows.begin(), span_rows.end());
            std::sort(ssorted.begin(), ssorted.end(), [](const auto& a, const auto& b) {
                return a.second.ms > b.second.ms;
            });
            std::fprintf(f, "[B70_PROF:%s:spans] %-24s %9s %9s %8s %9s\n",
                         tag.c_str(), "span_bucket", "ms/step", "ms/tok", "span/stp", "us/span");
            for (const auto& [lbl, sr] : ssorted) {
                double ms_s = sr.ms * inv_s;
                double ms_t = sr.ms * inv_t;
                double c_s = static_cast<double>(sr.count) * inv_s;
                double us_c = sr.count > 0 ? (1e3 * sr.ms / static_cast<double>(sr.count)) : 0.0;
                std::fprintf(f, "[B70_PROF:%s:spans] %-24s %9.3f %9.3f %8.1f %9.2f\n",
                             tag.c_str(), lbl.c_str(), ms_s, ms_t, c_s, us_c);
            }
        }

        if (!host_rows.empty()) {
            std::vector<std::pair<std::string, HostRow>> hsorted(host_rows.begin(), host_rows.end());
            std::sort(hsorted.begin(), hsorted.end(), [](const auto& a, const auto& b) {
                return a.second.ms > b.second.ms;
            });
            std::fprintf(f, "[B70_PROF:%s:host] %-24s %9s %9s %8s %9s\n",
                         tag.c_str(), "host_bucket", "ms/step", "ms/tok", "call/stp", "us/call");
            for (const auto& [lbl, hr] : hsorted) {
                double ms_s = hr.ms * inv_s;
                double ms_t = hr.ms * inv_t;
                double c_s = static_cast<double>(hr.calls) * inv_s;
                double us_c = hr.calls > 0 ? (1e3 * hr.ms / static_cast<double>(hr.calls)) : 0.0;
                std::fprintf(f, "[B70_PROF:%s:host] %-24s %9.3f %9.3f %8.1f %9.2f\n",
                             tag.c_str(), lbl.c_str(), ms_s, ms_t, c_s, us_c);
            }
        }

        if (!gap_rows.empty()) {
            std::vector<std::pair<std::string, GapRow>> gsorted(gap_rows.begin(), gap_rows.end());
            std::sort(gsorted.begin(), gsorted.end(), [](const auto& a, const auto& b) {
                return a.second.ms > b.second.ms;
            });
            std::fprintf(f, "[B70_PROF:%s:gaps] Top GPU idle gaps between consecutive events:\n", tag.c_str());
            int shown = 0;
            for (const auto& [k, g] : gsorted) {
                if (shown++ >= 12) break;
                std::fprintf(f, "[B70_PROF:%s:gaps]   %-44s %8.3f ms/step (%5.1f/step, %7.2f us avg)\n",
                             tag.c_str(), k.c_str(), g.ms * inv_s,
                             static_cast<double>(g.count) * inv_s,
                             g.count > 0 ? (1e3 * g.ms / static_cast<double>(g.count)) : 0.0);
            }
        }
        std::fflush(f);
    }
};

// Installs an accumulator as the calling thread's event sink (prof_sub_sink(), runtime/prof_sink.hpp).
struct ScopedProfSink {
    ProfSubSink prev;
    bool active = false;
    ScopedProfSink(ProfAccum* acc, const char* lbl, double bytes = 0.0) {
        if (acc && acc->on) {
            active = true;
            auto& s = prof_sub_sink();
            prev = s;
            s.acc = acc;
            s.label = lbl;
            s.sub_label = nullptr;
            s.pending_bytes = bytes;
            s.add = [](ProfAccum& a, const char* label, sycl::event ev, double b) { a.add_event(label, std::move(ev), b); };
        }
    }
    ~ScopedProfSink() {
        if (active) prof_sub_sink() = prev;
    }
};

// Query the selected device, independent of the image(s) in the executable.
// Older backends may lack the optional architecture descriptor.
inline const char* device_arch_name(const sycl::device& dev) noexcept {
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    namespace exp = sycl::ext::oneapi::experimental;
    try {
        using Arch = exp::architecture;
        switch (dev.get_info<exp::info::device::architecture>()) {
            case Arch::intel_gpu_bmg_g31: return "BMG-G31";
            case Arch::intel_gpu_bmg_g21: return "BMG-G21";
            case Arch::intel_gpu_lnl_m:   return "LNL-M";
            case Arch::intel_gpu_arl_h:   return "ARL-H";
#ifdef B70_XE_LPG
            // ARL-S, ARL-U and MTL-U share the same SYCL architecture value.
            case Arch::intel_gpu_mtl_u:   return "Xe-LPG";
#endif
            case Arch::intel_gpu_acm_g10: return "ACM-G10";
            case Arch::intel_gpu_pvc:     return "PVC";
            default: break;
        }
    } catch (const sycl::exception&) {}
#else
    (void)dev;
#endif
    return "unknown";
}

// #332 / #340. Query the selected SYCL device, independent of PCI bus order.
// zeDeviceGetProperties alone has no PCI address. Leave the BDF empty on
// unsupported drivers or backends rather than guessing from an index.
inline std::string l0_device_pci_bdf(const sycl::device& dev) noexcept {
#if defined(B70_HAS_L0_PCI_INTEROP)
    try {
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return {};
        static const ZeDynLoader loader;
#if defined(ZE_PCI_PROPERTIES_EXT_NAME)
        using FnPciProps = decltype(&zeDevicePciGetPropertiesExt);
        ze_pci_ext_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
#else
        using FnPciProps = ze_result_t (ZE_APICALL *)(ze_device_handle_t, PciExtProps*);
        PciExtProps props{};
#endif
        static const auto get_pci = loader.symbol<FnPciProps>("zeDevicePciGetPropertiesExt");
        if (!get_pci) return {};
        const auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        if (get_pci(ze_dev, &props) == ZE_RESULT_SUCCESS) return format_pci_bdf(props);
    } catch (...) {}
#else
    (void)dev;
#endif
    return {};
}

struct DeviceContext {
    int card_idx = 0;
    bool prof_enabled = false;
    bool discard_events = false;
    sycl::device dev;
    std::string pci_bdf;
    sycl::context ctx;
    sycl::queue q;
    size_t total_vram_bytes = 0;
    size_t vram_cap_bytes = 0;   // B70_VRAM_CAP_MIB for this rank, 0 = none (set_vram_cap_mib)
    bool dma_completion_unknown = false; // Set if async DMA sync failed; teardown quarantines allocs instead of freeing.
    uint64_t quarantine_ctx_id = b70::dma::kAnyHostContextId;
    std::vector<void*> allocs;
    std::list<b70::dma::QuarantineEntry> quarantine_spare_nodes;

    void release_allocs_safe(bool sleep_drain, bool retire_on_fail = false) noexcept {
        if (allocs.empty() && quarantine_ctx_id == b70::dma::kAnyHostContextId) return;
        const auto res = b70::dma::release_device_allocs_safe(
            allocs, quarantine_spare_nodes, quarantine_ctx_id, dma_completion_unknown,
            [&] { q.wait(); },
            [&](void* p) {
                sycl::free(p, ctx);
                XeBit4MetaRegistry::instance().erase(p);
            },
            b70::dma::DmaQuarantine::global(),
            retire_on_fail);
        if (!res.synced && (res.quarantined_now > 0 || res.retired_now > 0)) {
            std::fprintf(stderr,
                         "[arcane] card=%d WARN: queue wait failed during teardown; quarantining %zu device allocation(s)%s to prevent DMA UAF\n",
                         card_idx, res.quarantined_now, retire_on_fail ? " (process-retired)" : "");
            return;
        }
        if (res.quarantined_now > 0) {
            std::fprintf(stderr,
                         "[arcane] card=%d WARN: sycl::free failed for %zu device allocation(s); retaining pointers in context-bound quarantine%s\n",
                         card_idx, res.quarantined_now, retire_on_fail ? " (process-retired)" : "");
        }
        if (res.synced && sleep_drain && (res.freed_live > 0 || res.freed_quarantined_retry > 0)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    static sycl::property_list make_queue_props(bool prof, bool discard_ev = false) {
        if (prof) {
            return sycl::property_list{
                sycl::property::queue::in_order{},
                sycl::property::queue::enable_profiling{}
            };
        }
        if (discard_ev) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
            return sycl::property_list{
                sycl::property::queue::in_order{},
                sycl::ext::oneapi::property::queue::discard_events{}
            };
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
        }
        return sycl::property_list{sycl::property::queue::in_order{}};
    }

    DeviceContext() = default;
    explicit DeviceContext(const sycl::device& d, int idx, bool discard_ev = false)
        : card_idx(idx), prof_enabled(b70_prof_enabled()),
          discard_events(!prof_enabled && discard_ev), dev(d), pci_bdf(l0_device_pci_bdf(d)), ctx(d),
          q(ctx, d, make_queue_props(prof_enabled, discard_events)),
          quarantine_ctx_id(b70::dma::next_context_id()) {
        record_created_rank_pci_bdf(pci_bdf);
        log_geometry();
    }
    // The same in an existing context of d (e.g. a process-owned one shared with an exchange-buffer pool).
    DeviceContext(const sycl::device& d, const sycl::context& c, int idx, bool discard_ev = false)
        : card_idx(idx), prof_enabled(b70_prof_enabled()),
          discard_events(!prof_enabled && discard_ev), dev(d), pci_bdf(l0_device_pci_bdf(d)), ctx(c),
          q(ctx, d, make_queue_props(prof_enabled, discard_events)),
          quarantine_ctx_id(b70::dma::next_context_id()) {
        record_created_rank_pci_bdf(pci_bdf);
        log_geometry();
    }

    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& o) noexcept
        : card_idx(o.card_idx), prof_enabled(o.prof_enabled), discard_events(o.discard_events),
          dev(std::move(o.dev)), pci_bdf(std::move(o.pci_bdf)), ctx(std::move(o.ctx)), q(std::move(o.q)),
          total_vram_bytes(o.total_vram_bytes), vram_cap_bytes(o.vram_cap_bytes),
          dma_completion_unknown(o.dma_completion_unknown),
          quarantine_ctx_id(o.quarantine_ctx_id),
          allocs(std::move(o.allocs)),
          quarantine_spare_nodes(std::move(o.quarantine_spare_nodes)) {
        o.allocs.clear();
        o.quarantine_spare_nodes.clear();
        o.quarantine_ctx_id = b70::dma::kAnyHostContextId;
        o.total_vram_bytes = 0;
        o.vram_cap_bytes = 0;
        o.dma_completion_unknown = false;
    }
    DeviceContext& operator=(DeviceContext&& o) noexcept {
        if (this != &o) {
            release_allocs_safe(/*sleep_drain=*/false, /*retire_on_fail=*/true);
            card_idx = o.card_idx;
            prof_enabled = o.prof_enabled;
            discard_events = o.discard_events;
            dev = std::move(o.dev);
            pci_bdf = std::move(o.pci_bdf);
            ctx = std::move(o.ctx);
            q = std::move(o.q);
            total_vram_bytes = o.total_vram_bytes;
            vram_cap_bytes = o.vram_cap_bytes;
            dma_completion_unknown = o.dma_completion_unknown;
            quarantine_ctx_id = o.quarantine_ctx_id;
            allocs = std::move(o.allocs);
            quarantine_spare_nodes = std::move(o.quarantine_spare_nodes);
            o.allocs.clear();
            o.quarantine_spare_nodes.clear();
            o.quarantine_ctx_id = b70::dma::kAnyHostContextId;
            o.total_vram_bytes = 0;
            o.vram_cap_bytes = 0;
            o.dma_completion_unknown = false;
        }
        return *this;
    }

    ~DeviceContext() {
        release_allocs_safe(/*sleep_drain=*/true, /*retire_on_fail=*/true);
    }

    size_t hw_total_mem() const { return dev.get_info<sycl::info::device::global_mem_size>(); }
    // Live free memory of the physical card, ignoring any cap. Needs aspect::ext_intel_free_memory.
    size_t hw_free_mem() const { return dev.get_info<sycl::ext::intel::info::device::free_memory>(); }

    // B70_VRAM_CAP_MIB: treat this card as `mib` MiB large from here on. 0 or a cap >= the hardware removes the cap.
    void set_vram_cap_mib(uint32_t mib) {
        const size_t hw = hw_total_mem(), prev = vram_cap_bytes;
        vram_cap_bytes = compute_vram_cap_bytes(mib, hw);
        if (vram_cap_bytes && vram_cap_bytes != prev)
            std::fprintf(stderr, "[arcane] card=%d vram_cap=%zu MiB (hw=%zu MiB)\n", card_idx, vram_cap_bytes >> 20,
                         hw >> 20);
    }
    // Card size every planner should use: the cap when one is set.
    size_t total_mem() const { return compute_total_mem(hw_total_mem(), vram_cap_bytes); }

    // Compute units are the backend's units, not a count of Xe cores.
    uint32_t max_compute_units() const { return dev.get_info<sycl::info::device::max_compute_units>(); }
    uint64_t local_mem_size() const { return dev.get_info<sycl::info::device::local_mem_size>(); }
    std::vector<size_t> sub_group_sizes() const { return dev.get_info<sycl::info::device::sub_group_sizes>(); }

    void log_geometry() const {
        if (!env_flag("B70_LOG_DEVICE", true)) return;
        try {
            std::string sizes;
            for (const auto n : sub_group_sizes()) {
                if (!sizes.empty()) sizes += ',';
                sizes += std::to_string(n);
            }
            std::fprintf(stderr,
                         "[arcane] card=%d name=%s arch=%s max_compute_units=%u "
                         "local_mem_size=%llu sub_group_sizes=[%s] global_mem_size=%zu%s%s\n",
                         card_idx, dev.get_info<sycl::info::device::name>().c_str(), device_arch_name(dev),
                         static_cast<unsigned>(max_compute_units()),
                         static_cast<unsigned long long>(local_mem_size()), sizes.c_str(), hw_total_mem(),
                         pci_bdf.empty() ? "" : " pci_bdf=", pci_bdf.c_str());
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "[arcane] card=%d device geometry unavailable: %s\n", card_idx, e.what());
        }
    }

    static size_t reserve_bytes() {
        static const size_t reserve = []() -> size_t {
            const char* raw = std::getenv("B70_MEM_RESERVE_MB");
            if (!raw || !*raw) raw = std::getenv("INK_MEM_RESERVE_MB");
            if (!raw || !*raw) return size_t{512} << 20;
            uint64_t mib = 0;
            const size_t len = std::strlen(raw);
            auto [end, ec] = std::from_chars(raw, raw + len, mib);
            if (ec != std::errc{} || end != raw + len || mib > kMaxVramCapMib) {
                throw std::invalid_argument(std::string("Invalid VRAM reserve MiB value: '") + raw + "'");
            }
            return static_cast<size_t>(mib) << 20;
        }();
        return reserve;
    }
    // Most this card may hold: total_mem() less the reserve, 0 (allocate nothing) when the reserve covers it all.
    size_t vram_limit() const { return compute_vram_limit(total_mem(), reserve_bytes()); }
    // The reserve to give VmmKvPool, which checks it against the hardware's free memory.
    size_t vmm_reserve_bytes() const { return compute_vmm_reserve_bytes(hw_total_mem(), vram_limit()); }
    // Free memory under the cap (the hardware's without one). Pass bytes allocated outside alloc_dev as extra_tracked.
    // Subtract total_mem() - vram_limit() from it for the reserve, never vmm_reserve_bytes().
    size_t effective_free_mem(size_t extra_tracked = 0) const {
        return compute_effective_free_mem(hw_free_mem(), vram_cap_bytes, total_vram_bytes, extra_tracked);
    }

    // Pre-reserve BOTH `allocs` and `quarantine_spare_nodes` BEFORE any USM allocation so
    // registering the pointer and emergency teardown quarantine splice are 0-alloc noexcept (#667).
    void reserve_alloc_slots(size_t extra = 1) {
        b70::dma::reserve_alloc_tracking_slots(allocs, quarantine_spare_nodes, extra);
    }

    // Transfer tracked USM allocations from another DeviceContext sharing the same sycl::context,
    // preserving matching `quarantine_spare_nodes` capacity BEFORE mutating either vector (#667).
    void adopt_allocs_from(DeviceContext& other) {
        b70::dma::adopt_alloc_tracking_slots(
            allocs, quarantine_spare_nodes, other.allocs, other.quarantine_spare_nodes);
        other.total_vram_bytes = 0;
    }

    template <typename T>
    T* alloc_dev(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::runtime_error("VRAM allocation size overflow on card " + std::to_string(card_idx));
        }
        size_t bytes = count * sizeof(T);
        size_t lim = vram_limit();
        if (!vram_alloc_fits(lim, total_vram_bytes, bytes) || (bytes == 0 && lim == 0)) {
            throw std::runtime_error(
                "VRAM reserve limit exceeded on card " + std::to_string(card_idx) +
                " (requested +" + std::to_string(bytes >> 20) + " MiB; in_use=" +
                std::to_string(total_vram_bytes >> 20) + " MiB, limit=" + std::to_string(lim >> 20) + " MiB)"
            );
        }
        // Pre-reserve tracking vector & quarantine std::list node BEFORE device allocation so
        // teardown/failure quarantine splice is strictly noexcept with 0 heap allocations.
        reserve_alloc_slots(1);
        T* p = static_cast<T*>(sycl::malloc_device(bytes ? bytes : 1, dev, ctx));
        if (!p) {
            throw std::runtime_error(
                "sycl::malloc_device OOM on card " + std::to_string(card_idx) +
                " (" + std::to_string(bytes) + " bytes; in_use=" +
                std::to_string(total_vram_bytes / (1024u * 1024u)) + " MiB)"
            );
        }
        allocs.push_back(p);
        total_vram_bytes += bytes;
        return p;
    }

    template <typename T>
    T* alloc_dev_aligned(size_t alignment, size_t count) {
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            throw std::invalid_argument("VRAM aligned allocation requires power-of-two alignment");
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::runtime_error("VRAM aligned allocation size overflow on card " + std::to_string(card_idx));
        }
        const size_t bytes = count * sizeof(T);
        const size_t lim = vram_limit();
        if (!vram_alloc_fits(lim, total_vram_bytes, bytes) || (bytes == 0 && lim == 0)) {
            throw std::runtime_error(
                "VRAM reserve limit exceeded on card " + std::to_string(card_idx) +
                " (requested +" + std::to_string(bytes >> 20) + " MiB; in_use=" +
                std::to_string(total_vram_bytes >> 20) + " MiB, limit=" + std::to_string(lim >> 20) + " MiB)"
            );
        }
        reserve_alloc_slots(1);
        void* raw = sycl::aligned_alloc_device(alignment, bytes ? bytes : alignment, dev, ctx);
        if (!raw) {
            throw std::runtime_error(
                "sycl::aligned_alloc_device OOM on card " + std::to_string(card_idx) +
                " (" + std::to_string(bytes) + " bytes; in_use=" +
                std::to_string(total_vram_bytes / (1024u * 1024u)) + " MiB)"
            );
        }
        allocs.push_back(raw);
        total_vram_bytes += bytes;
        return static_cast<T*>(raw);
    }

    template <typename T>
    T* alloc_host_pinned(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::runtime_error("Pinned host allocation size overflow on card " + std::to_string(card_idx));
        }
        reserve_alloc_slots(1);
        T* p = sycl::malloc_host<T>(count ? count : 1, q);
        if (!p) {
            throw std::runtime_error("sycl::malloc_host OOM on card " + std::to_string(card_idx));
        }
        allocs.push_back(p);
        return p;
    }

    void upload_bytes_staged(uint8_t* dst, const uint8_t* src, size_t nbytes,
                             std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        if (stage.empty()) stage.resize(std::min(nbytes, size_t{16} << 20));
        const size_t chunk_max = stage.size();
        size_t off = 0;
        while (off < nbytes) {
            size_t n = std::min(chunk_max, nbytes - off);
            std::memcpy(stage.data(), src + off, n);
            q.memcpy(dst + off, stage.data(), n);
            q.wait();
            if (mf) mf->release_pages(src + off, n);
            off += n;
        }
    }

    // Upload 2D dense weight [K, N] OR 3D packed MoE expert weight [K, N, n_experts]
    DevWeight upload_weight(const TensorInfo& ti, std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = static_cast<int>(ti.ne[1]);
        w.n_experts = (ti.n_dims >= 3 && ti.ne[2] > 1) ? static_cast<int>(ti.ne[2]) : 1;
        w.row_bytes = ggml_row_bytes(ti.type, ti.ne[0]);
        w.expert_bytes = w.row_bytes * static_cast<size_t>(w.N);
        w.nbytes = ti.nbytes;
        w.ptr = alloc_dev<uint8_t>(ti.nbytes);
        upload_bytes_staged(w.ptr, ti.host_ptr, ti.nbytes, stage, mf);
        return w;
    }

    // Upload contiguous slice of output rows [row0 .. row0 + n_rows - 1] (Column-parallel TP shard)
    DevWeight upload_weight_row_slice(const TensorInfo& ti, int row0, int n_rows,
                                      std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = n_rows;
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(ti.type, ti.ne[0]);
        w.expert_bytes = w.row_bytes * static_cast<size_t>(n_rows);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);
        const uint8_t* src = ti.host_ptr + static_cast<size_t>(row0) * w.row_bytes;
        upload_bytes_staged(w.ptr, src, w.nbytes, stage, mf);
        return w;
    }

    // Upload arbitrary list of output rows `row_ids[0..n_rows-1]` into a compact contiguous 2D weight
    // (e.g. MTP draft shortlist slice from output.weight, bounded 16 MiB pageable staging buffer).
    DevWeight upload_weight_row_indices(const TensorInfo& ti, const int32_t* row_ids, int n_rows,
                                        std::vector<uint8_t>& stage) {
        if (n_rows <= 0) throw std::runtime_error("upload_weight_row_indices: n_rows <= 0 for " + ti.name);
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = n_rows;
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(ti.type, ti.ne[0]);
        w.expert_bytes = w.row_bytes * static_cast<size_t>(n_rows);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const int64_t max_rows = static_cast<int64_t>(ti.ne[1]);
        const size_t max_rows_per_chunk = std::max<size_t>(1, stage.size() / std::max<size_t>(1, w.row_bytes));
        int off = 0;
        while (off < n_rows) {
            int cnt = static_cast<int>(std::min<size_t>(max_rows_per_chunk, static_cast<size_t>(n_rows - off)));
            for (int i = 0; i < cnt; ++i) {
                const int32_t rid = row_ids[off + i];
                if (rid < 0 || static_cast<int64_t>(rid) >= max_rows) {
                    throw std::out_of_range("upload_weight_row_indices: row id out of range for " + ti.name);
                }
                std::memcpy(stage.data() + static_cast<size_t>(i) * w.row_bytes,
                            ti.host_ptr + static_cast<size_t>(rid) * w.row_bytes,
                            w.row_bytes);
            }
            q.memcpy(w.ptr + static_cast<size_t>(off) * w.row_bytes,
                     stage.data(),
                     static_cast<size_t>(cnt) * w.row_bytes);
            q.wait();
            off += cnt;
        }
        return w;
    }

    // Upload 2D F32 weight as lossless GGML_BF16 iff certified 0-ULP exact ((bits & 0xFFFF) == 0 across all elements).
    // Falls back to upload_weight() unchanged if any element has non-zero lower 16 bits or tensor is not 2D F32.
    DevWeight upload_weight_bf16_if_exact(const TensorInfo& ti, std::vector<uint8_t>& stage,
                                          const MappedFile* mf = nullptr, bool* out_was_bf16 = nullptr) {
        if (out_was_bf16) *out_was_bf16 = false;
        if (ti.type != GGML_F32 || ti.n_dims != 2) {
            return upload_weight(ti, stage, mf);
        }
        const size_t n_elems = static_cast<size_t>(ti.ne[0]) * static_cast<size_t>(ti.ne[1]);
        if (!certify_f32_exact_bf16(ti.host_ptr, n_elems)) {
            return upload_weight(ti, stage, mf);
        }
        DevWeight w;
        w.type = GGML_BF16;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = static_cast<int>(ti.ne[1]);
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(GGML_BF16, ti.ne[0]);
        w.expert_bytes = w.row_bytes * static_cast<size_t>(w.N);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t chunk_elems = std::max<size_t>(1, stage.size() / sizeof(uint16_t));
        size_t off = 0;
        while (off < n_elems) {
            size_t cnt = std::min(chunk_elems, n_elems - off);
            pack_f32_to_bf16_exact(ti.host_ptr + off * 4u,
                                   reinterpret_cast<uint16_t*>(stage.data()),
                                   cnt);
            q.memcpy(w.ptr + off * 2u, stage.data(), cnt * 2u);
            q.wait();
            if (mf) mf->release_pages(ti.host_ptr + off * 4u, cnt * 4u);
            off += cnt;
        }
        if (out_was_bf16) *out_was_bf16 = true;
        return w;
    }

    // Upload contiguous slice of input columns [col0 .. col0 + n_cols - 1] per row (Row-parallel TP shard)
    DevWeight upload_weight_col_slice(const TensorInfo& ti, int col0, int n_cols,
                                      std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        DevWeight w;
        w.type = ti.type;
        w.K = n_cols;
        w.N = static_cast<int>(ti.ne[1]);
        w.n_experts = 1;
        size_t bl = ggml_block_elems(ti.type);
        if (col0 % static_cast<int>(bl) != 0 || n_cols % static_cast<int>(bl) != 0) {
            throw std::runtime_error("TP col slice not aligned to quant block size for " + ti.name);
        }
        size_t full_rb = ggml_row_bytes(ti.type, ti.ne[0]);
        size_t sub_rb = ggml_row_bytes(ti.type, n_cols);
        size_t col_byte_off = ggml_row_bytes(ti.type, col0);
        w.row_bytes = sub_rb;
        w.expert_bytes = sub_rb * static_cast<size_t>(w.N);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t max_rows_per_chunk = std::max<size_t>(1, stage.size() / std::max<size_t>(1, sub_rb));
        int r = 0;
        while (r < w.N) {
            int cnt = static_cast<int>(std::min<size_t>(max_rows_per_chunk, static_cast<size_t>(w.N - r)));
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* srow = ti.host_ptr + static_cast<size_t>(r + i) * full_rb + col_byte_off;
                std::memcpy(stage.data() + static_cast<size_t>(i) * sub_rb, srow, sub_rb);
            }
            q.memcpy(w.ptr + static_cast<size_t>(r) * sub_rb, stage.data(), static_cast<size_t>(cnt) * sub_rb);
            q.wait();
            if (mf) mf->release_pages(ti.host_ptr + static_cast<size_t>(r) * full_rb, static_cast<size_t>(cnt) * full_rb);
            r += cnt;
        }
        return w;
    }

    // Upload multiple contiguous column slices per row concatenated into [0 .. total_cols) (Grouped row-parallel TP shard)
    DevWeight upload_weight_col_slices(const TensorInfo& ti, const std::vector<std::pair<int, int>>& col_ranges,
                                       std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        DevWeight w;
        w.type = ti.type;
        w.N = static_cast<int>(ti.ne[1]);
        w.n_experts = 1;
        size_t bl = ggml_block_elems(ti.type);
        size_t full_rb = ggml_row_bytes(ti.type, ti.ne[0]);
        struct Seg { size_t src_off; size_t dst_off; size_t bytes; };
        std::vector<Seg> segs;
        segs.reserve(col_ranges.size());
        int total_cols = 0;
        size_t sub_rb = 0;
        for (const auto& [col0, n_cols] : col_ranges) {
            if (col0 < 0 || n_cols <= 0 || col0 + n_cols > static_cast<int>(ti.ne[0]) ||
                (col0 % static_cast<int>(bl) != 0) || (n_cols % static_cast<int>(bl) != 0)) {
                throw std::runtime_error("TP col slices invalid or not aligned to quant block size for " + ti.name);
            }
            size_t s_off = ggml_row_bytes(ti.type, col0);
            size_t s_bytes = ggml_row_bytes(ti.type, n_cols);
            segs.push_back(Seg{s_off, sub_rb, s_bytes});
            sub_rb += s_bytes;
            total_cols += n_cols;
        }
        w.K = total_cols;
        w.row_bytes = sub_rb;
        w.expert_bytes = sub_rb * static_cast<size_t>(w.N);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t max_rows_per_chunk = std::max<size_t>(1, stage.size() / std::max<size_t>(1, sub_rb));
        int r = 0;
        while (r < w.N) {
            int cnt = static_cast<int>(std::min<size_t>(max_rows_per_chunk, static_cast<size_t>(w.N - r)));
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* srow = ti.host_ptr + static_cast<size_t>(r + i) * full_rb;
                uint8_t* drow = stage.data() + static_cast<size_t>(i) * sub_rb;
                for (const auto& sg : segs) {
                    std::memcpy(drow + sg.dst_off, srow + sg.src_off, sg.bytes);
                }
            }
            q.memcpy(w.ptr + static_cast<size_t>(r) * sub_rb, stage.data(), static_cast<size_t>(cnt) * sub_rb);
            q.wait();
            if (mf) mf->release_pages(ti.host_ptr + static_cast<size_t>(r) * full_rb, static_cast<size_t>(cnt) * full_rb);
            r += cnt;
        }
        return w;
    }

    // Upload a contiguous slice of experts [exp0 .. exp0 + n_exp - 1] from 3D MoE tensor [K, N, E] (Expert-parallel TP!)
    DevWeight upload_weight_expert_slice(const TensorInfo& ti, int exp0, int n_exp,
                                         std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = static_cast<int>(ti.ne[1]);
        w.n_experts = n_exp;
        w.row_bytes = ggml_row_bytes(ti.type, ti.ne[0]);
        w.expert_bytes = w.row_bytes * static_cast<size_t>(w.N);
        w.nbytes = w.expert_bytes * static_cast<size_t>(n_exp);
        w.ptr = alloc_dev<uint8_t>(w.nbytes);
        const uint8_t* src = ti.host_ptr + static_cast<size_t>(exp0) * w.expert_bytes;
        upload_bytes_staged(w.ptr, src, w.nbytes, stage, mf);
        return w;
    }

    // Upload a 2D slice of experts [exp0 .. exp0 + n_exp) x output rows [row0 .. row0 + n_rows)
    // from 3D MoE tensor [K, N_full, E_full] (n_ff-split / 2x2 hybrid TP for ffn_gate_exps / ffn_up_exps!).
    DevWeight upload_weight_expert_row_slice(const TensorInfo& ti, int exp0, int n_exp,
                                             int row0, int n_rows,
                                             std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        if (exp0 < 0 || n_exp <= 0 || exp0 + n_exp > static_cast<int>(ti.ne[2]) ||
            row0 < 0 || n_rows <= 0 || row0 + n_rows > static_cast<int>(ti.ne[1])) {
            throw std::runtime_error("TP expert row slice out of bounds for " + ti.name);
        }
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = n_rows;
        w.n_experts = n_exp;
        w.row_bytes = ggml_row_bytes(ti.type, ti.ne[0]);
        const size_t full_exp_bytes = w.row_bytes * static_cast<size_t>(ti.ne[1]);
        const size_t row_byte_off   = w.row_bytes * static_cast<size_t>(row0);
        w.expert_bytes = w.row_bytes * static_cast<size_t>(n_rows);
        w.nbytes = w.expert_bytes * static_cast<size_t>(n_exp);
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t max_exp_per_chunk = std::max<size_t>(1, stage.size() / std::max<size_t>(1, w.expert_bytes));
        int e = 0;
        while (e < n_exp) {
            const int cnt = static_cast<int>(std::min<size_t>(max_exp_per_chunk, static_cast<size_t>(n_exp - e)));
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* src = ti.host_ptr + static_cast<size_t>(exp0 + e + i) * full_exp_bytes + row_byte_off;
                std::memcpy(stage.data() + static_cast<size_t>(i) * w.expert_bytes, src, w.expert_bytes);
            }
            q.memcpy(w.ptr + static_cast<size_t>(e) * w.expert_bytes, stage.data(),
                     static_cast<size_t>(cnt) * w.expert_bytes);
            q.wait();
            if (mf) {
                mf->release_pages(ti.host_ptr + static_cast<size_t>(exp0 + e) * full_exp_bytes,
                                  static_cast<size_t>(cnt) * full_exp_bytes);
            }
            e += cnt;
        }
        return w;
    }

    // Upload a 2D slice of fused gate_up MoE tensor [K, 2*FF_full, E_full]:
    // for each expert in [exp0 .. exp0+n_exp), packs gate[row0..row0+n_rows) followed by up[ff_full+row0..+n_rows).
    DevWeight upload_weight_expert_gate_up_row_slice(const TensorInfo& ti, int exp0, int n_exp,
                                                     int ff_full, int row0, int n_rows,
                                                     std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        if (exp0 < 0 || n_exp <= 0 || exp0 + n_exp > static_cast<int>(ti.ne[2]) ||
            row0 < 0 || n_rows <= 0 || row0 + n_rows > ff_full || 2 * ff_full > static_cast<int>(ti.ne[1])) {
            throw std::runtime_error("TP expert fused gate_up row slice out of bounds for " + ti.name);
        }
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = 2 * n_rows;
        w.n_experts = n_exp;
        w.row_bytes = ggml_row_bytes(ti.type, ti.ne[0]);
        const size_t full_exp_bytes = w.row_bytes * static_cast<size_t>(ti.ne[1]);
        const size_t half_bytes     = w.row_bytes * static_cast<size_t>(n_rows);
        const size_t gate_off       = w.row_bytes * static_cast<size_t>(row0);
        const size_t up_off         = w.row_bytes * static_cast<size_t>(ff_full + row0);
        w.expert_bytes = 2u * half_bytes;
        w.nbytes = w.expert_bytes * static_cast<size_t>(n_exp);
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t max_exp_per_chunk = std::max<size_t>(1, stage.size() / std::max<size_t>(1, w.expert_bytes));
        int e = 0;
        while (e < n_exp) {
            const int cnt = static_cast<int>(std::min<size_t>(max_exp_per_chunk, static_cast<size_t>(n_exp - e)));
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* esrc = ti.host_ptr + static_cast<size_t>(exp0 + e + i) * full_exp_bytes;
                uint8_t* edst = stage.data() + static_cast<size_t>(i) * w.expert_bytes;
                std::memcpy(edst,              esrc + gate_off, half_bytes);
                std::memcpy(edst + half_bytes, esrc + up_off,   half_bytes);
            }
            q.memcpy(w.ptr + static_cast<size_t>(e) * w.expert_bytes, stage.data(),
                     static_cast<size_t>(cnt) * w.expert_bytes);
            q.wait();
            if (mf) {
                mf->release_pages(ti.host_ptr + static_cast<size_t>(exp0 + e) * full_exp_bytes,
                                  static_cast<size_t>(cnt) * full_exp_bytes);
            }
            e += cnt;
        }
        return w;
    }

    // Upload a 2D slice of experts [exp0 .. exp0 + n_exp) x input columns [col0 .. col0 + n_cols)
    // from 3D MoE tensor [K_full, N, E_full] (lossless quant-block-aligned n_ff-split / 2x2 hybrid for ffn_down_exps!).
    DevWeight upload_weight_expert_col_slice(const TensorInfo& ti, int exp0, int n_exp,
                                             int col0, int n_cols,
                                             std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        const size_t bl = ggml_block_elems(ti.type);
        if (exp0 < 0 || n_exp <= 0 || exp0 + n_exp > static_cast<int>(ti.ne[2]) ||
            col0 < 0 || n_cols <= 0 || col0 + n_cols > static_cast<int>(ti.ne[0]) ||
            (col0 % static_cast<int>(bl) != 0) || (n_cols % static_cast<int>(bl) != 0)) {
            throw std::runtime_error("TP expert col slice invalid or not aligned to quant block size for " + ti.name);
        }
        DevWeight w;
        w.type = ti.type;
        w.K = n_cols;
        w.N = static_cast<int>(ti.ne[1]);
        w.n_experts = n_exp;
        const size_t full_rb        = ggml_row_bytes(ti.type, ti.ne[0]);
        const size_t sub_rb         = ggml_row_bytes(ti.type, n_cols);
        const size_t col_byte_off   = ggml_row_bytes(ti.type, col0);
        const size_t full_exp_bytes = full_rb * static_cast<size_t>(w.N);
        w.row_bytes = sub_rb;
        w.expert_bytes = sub_rb * static_cast<size_t>(w.N);
        w.nbytes = w.expert_bytes * static_cast<size_t>(n_exp);
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t max_exp_per_chunk = std::max<size_t>(1, stage.size() / std::max<size_t>(1, w.expert_bytes));
        int e = 0;
        while (e < n_exp) {
            const int cnt = static_cast<int>(std::min<size_t>(max_exp_per_chunk, static_cast<size_t>(n_exp - e)));
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* esrc = ti.host_ptr + static_cast<size_t>(exp0 + e + i) * full_exp_bytes + col_byte_off;
                uint8_t* edst = stage.data() + static_cast<size_t>(i) * w.expert_bytes;
                for (int row = 0; row < w.N; ++row) {
                    std::memcpy(edst + static_cast<size_t>(row) * sub_rb,
                                esrc + static_cast<size_t>(row) * full_rb, sub_rb);
                }
            }
            q.memcpy(w.ptr + static_cast<size_t>(e) * w.expert_bytes, stage.data(),
                     static_cast<size_t>(cnt) * w.expert_bytes);
            q.wait();
            if (mf) {
                mf->release_pages(ti.host_ptr + static_cast<size_t>(exp0 + e) * full_exp_bytes,
                                  static_cast<size_t>(cnt) * full_exp_bytes);
            }
            e += cnt;
        }
        return w;
    }

    float* upload_f32(const TensorInfo& ti, int elem_off = 0, int elem_cnt = -1) {
        size_t total = static_cast<size_t>(ti.ne[0] * ti.ne[1] * ti.ne[2] * ti.ne[3]);
        size_t off = static_cast<size_t>(elem_off);
        size_t count = (elem_cnt < 0) ? (total - off) : static_cast<size_t>(elem_cnt);
        float* p = alloc_dev<float>(count);
        if (ti.type == GGML_F32) {
            q.memcpy(p, ti.host_ptr + off * sizeof(float), count * sizeof(float));
            q.wait();
        } else if (ti.type == GGML_F16) {
            std::vector<float> tmp(count);
            for (size_t i = 0; i < count; ++i) {
                tmp[i] = f16_bits_to_f32(rd_u16(ti.host_ptr + 2 * (off + i)));
            }
            q.memcpy(p, tmp.data(), count * sizeof(float));
            q.wait();
        } else if (ti.type == GGML_BF16) {
            std::vector<float> tmp(count);
            for (size_t i = 0; i < count; ++i) {
                tmp[i] = bf16_bits_to_f32(rd_u16(ti.host_ptr + 2 * (off + i)));
            }
            q.memcpy(p, tmp.data(), count * sizeof(float));
            q.wait();
        } else {
            throw std::runtime_error("Expected F32/F16/BF16 vector tensor: " + ti.name);
        }
        return p;
    }

    // -------------------------------------------------------------------------
    // Lossless Native BF16 Safetensors Uploaders (1x / 2x / 4x TP, 4-way n_ff MoE)
    // -------------------------------------------------------------------------
    struct SfBF16NSegment {
        const SFTensorInfo* ti = nullptr;
        int row0 = 0;
        int n_rows = 0;
    };

    // Keep transfers batched, growing only when a single row or expert exceeds the usual stage.
    static size_t sf_stage_capacity(std::vector<uint8_t>& stage, size_t unit_bytes) {
        if (!unit_bytes) throw std::runtime_error("Cannot stage an empty row or expert");
        if (stage.size() < unit_bytes) stage.resize(unit_bytes);
        return stage.size() / unit_bytes;
    }

    float* upload_sf_f32(const SFTensorInfo& ti, float add_offset = 0.0f, bool neg_exp = false,
                         size_t elem_off = 0, size_t elem_cnt = 0) {
        const size_t esz = (ti.ggml_type == GGML_F32) ? 4u : 2u;
        if (ti.ggml_type != GGML_BF16 && ti.ggml_type != GGML_F16 && ti.ggml_type != GGML_F32) {
            throw std::runtime_error("upload_sf_f32: unsupported dtype " + ti.dtype + " for " + ti.name);
        }
        const size_t total = ti.nbytes / esz;
        if (elem_off > total) throw std::out_of_range("upload_sf_f32: elem_off out of range for " + ti.name);
        const size_t count = (elem_cnt == 0) ? (total - elem_off) : elem_cnt;
        if (count > total - elem_off) throw std::out_of_range("upload_sf_f32: slice out of range for " + ti.name);

        std::vector<float> tmp(count);
        for (size_t i = 0; i < count; ++i) {
            float v = 0.0f;
            if (ti.ggml_type == GGML_BF16) {
                v = bf16_bits_to_f32(rd_u16(ti.host_ptr + 2u * (elem_off + i)));
            } else if (ti.ggml_type == GGML_F16) {
                v = f16_bits_to_f32(rd_u16(ti.host_ptr + 2u * (elem_off + i)));
            } else {
                v = rd_f32(ti.host_ptr + 4u * (elem_off + i));
            }
            v += add_offset;
            if (neg_exp) v = -std::exp(v);
            tmp[i] = v;
        }
        float* p = alloc_dev<float>(count);
        q.memcpy(p, tmp.data(), count * sizeof(float));
        q.wait();
        return p;
    }

    DevWeight upload_sf_bf16_2d(
        const SFTensorInfo& ti,
        int row0, int n_rows,
        int col0, int n_cols,
        std::vector<uint8_t>& stage,
        const MappedFile* mf_release = nullptr
    ) {
        if (ti.ggml_type != GGML_BF16 || ti.shape.size() != 2) {
            throw std::runtime_error("upload_sf_bf16_2d: expected 2D BF16 tensor for " + ti.name);
        }
        const int N_full = static_cast<int>(ti.shape[0]);
        const int K_full = static_cast<int>(ti.shape[1]);
        if (row0 < 0 || row0 >= N_full || col0 < 0 || col0 >= K_full)
            throw std::out_of_range("Invalid BF16 slice origin: " + ti.name);
        if (n_rows <= 0) n_rows = N_full - row0;
        if (n_cols <= 0) n_cols = K_full - col0;
        if (n_rows > N_full - row0 || n_cols > K_full - col0)
            throw std::out_of_range("Invalid BF16 slice extent: " + ti.name);

        DevWeight w;
        w.type = GGML_BF16;
        w.N = n_rows;
        w.K = n_cols;
        w.n_experts = 1;
        w.row_bytes = static_cast<size_t>(n_cols) * 2u;
        w.expert_bytes = w.row_bytes * static_cast<size_t>(n_rows);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t src_rb = static_cast<size_t>(K_full) * 2u;
        const size_t col_off_b = static_cast<size_t>(col0) * 2u;
        const size_t max_rows = sf_stage_capacity(stage, w.row_bytes);
        for (int r = 0; r < n_rows; ) {
            const int cnt = static_cast<int>(std::min<size_t>(max_rows, static_cast<size_t>(n_rows - r)));
            if (col0 == 0 && n_cols == K_full) {
                const uint8_t* sp = ti.host_ptr + static_cast<size_t>(row0 + r) * src_rb;
                const size_t bytes = static_cast<size_t>(cnt) * w.row_bytes;
                std::memcpy(stage.data(), sp, bytes);
                q.memcpy(w.ptr + static_cast<size_t>(r) * w.row_bytes, stage.data(), bytes);
                q.wait();
            } else {
                for (int i = 0; i < cnt; ++i) {
                    const uint8_t* sp = ti.host_ptr + static_cast<size_t>(row0 + r + i) * src_rb + col_off_b;
                    std::memcpy(stage.data() + static_cast<size_t>(i) * w.row_bytes, sp, w.row_bytes);
                }
                q.memcpy(w.ptr + static_cast<size_t>(r) * w.row_bytes, stage.data(),
                         static_cast<size_t>(cnt) * w.row_bytes);
                q.wait();
            }
            if (mf_release && col0 == 0 && n_cols == K_full) {
                mf_release->release_pages(ti.host_ptr + static_cast<size_t>(row0 + r) * src_rb,
                                          static_cast<size_t>(cnt) * src_rb);
            }
            r += cnt;
        }
        if (mf_release && !(col0 == 0 && n_cols == K_full)) {
            mf_release->release_pages(ti.host_ptr + static_cast<size_t>(row0) * src_rb,
                                      static_cast<size_t>(n_rows) * src_rb);
        }
        return w;
    }

    DevWeight upload_sf_bf16_2d_concat_n(
        const std::vector<SfBF16NSegment>& segs,
        std::vector<uint8_t>& stage
    ) {
        if (segs.empty() || !segs[0].ti || segs[0].ti->shape.size() != 2)
            throw std::runtime_error("upload_sf_bf16_2d_concat_n: invalid segments");
        const int K_full = static_cast<int>(segs[0].ti->shape[1]);
        int N_total = 0;
        for (const auto& s : segs) {
            if (!s.ti || s.ti->ggml_type != GGML_BF16 || s.ti->shape.size() != 2 ||
                static_cast<int>(s.ti->shape[1]) != K_full) {
                throw std::runtime_error("upload_sf_bf16_2d_concat_n: shape/dtype mismatch");
            }
            if (s.row0 < 0 || s.n_rows <= 0 || s.n_rows > s.ti->shape[0] - s.row0 ||
                s.n_rows > std::numeric_limits<int>::max() - N_total) {
                throw std::out_of_range("upload_sf_bf16_2d_concat_n: row slice out of bounds");
            }
            N_total += s.n_rows;
        }

        DevWeight w;
        w.type = GGML_BF16;
        w.N = N_total;
        w.K = K_full;
        w.n_experts = 1;
        w.row_bytes = static_cast<size_t>(K_full) * 2u;
        w.expert_bytes = w.row_bytes * static_cast<size_t>(N_total);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t max_rows = sf_stage_capacity(stage, w.row_bytes);
        int dst_row = 0;
        for (const auto& s : segs) {
            for (int r = 0; r < s.n_rows; ) {
                const int cnt = static_cast<int>(std::min<size_t>(max_rows, static_cast<size_t>(s.n_rows - r)));
                const size_t bytes = static_cast<size_t>(cnt) * w.row_bytes;
                const uint8_t* sp = s.ti->host_ptr + static_cast<size_t>(s.row0 + r) * w.row_bytes;
                std::memcpy(stage.data(), sp, bytes);
                q.memcpy(w.ptr + static_cast<size_t>(dst_row + r) * w.row_bytes, stage.data(), bytes);
                q.wait();
                r += cnt;
            }
            dst_row += s.n_rows;
        }
        return w;
    }

    DevWeight upload_sf_bf16_2d_row_indices(
        const SFTensorInfo& ti,
        const int32_t* row_ids, int n_rows,
        std::vector<uint8_t>& stage
    ) {
        if (ti.ggml_type != GGML_BF16 || ti.shape.size() != 2 || n_rows <= 0) {
            throw std::runtime_error("upload_sf_bf16_2d_row_indices: invalid tensor or n_rows");
        }
        const int N_full = static_cast<int>(ti.shape[0]);
        const int K_full = static_cast<int>(ti.shape[1]);

        DevWeight w;
        w.type = GGML_BF16;
        w.N = n_rows;
        w.K = K_full;
        w.n_experts = 1;
        w.row_bytes = static_cast<size_t>(K_full) * 2u;
        w.expert_bytes = w.row_bytes * static_cast<size_t>(n_rows);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t max_rows = sf_stage_capacity(stage, w.row_bytes);
        for (int r = 0; r < n_rows; ) {
            const int cnt = static_cast<int>(std::min<size_t>(max_rows, static_cast<size_t>(n_rows - r)));
            for (int i = 0; i < cnt; ++i) {
                const int32_t rid = row_ids[r + i];
                if (rid < 0 || rid >= N_full) throw std::out_of_range("upload_sf_bf16_2d_row_indices: rid out of bounds");
                std::memcpy(stage.data() + static_cast<size_t>(i) * w.row_bytes,
                            ti.host_ptr + static_cast<size_t>(rid) * w.row_bytes, w.row_bytes);
            }
            q.memcpy(w.ptr + static_cast<size_t>(r) * w.row_bytes, stage.data(),
                     static_cast<size_t>(cnt) * w.row_bytes);
            q.wait();
            r += cnt;
        }
        return w;
    }

    // Lossless BF16 3D MoE uploader: supports pure 4-way n_ff-split (0.0% expert skew!)
    //   - gate_up_proj [E, 2*FF, K]: is_gate_up_split=true slices [ff0..ff0+ff_loc) + [ff_full+ff0..ff_full+ff0+ff_loc)
    //   - down_proj    [E, N, FF]:   is_gate_up_split=false, k0=ff0, k_cnt=ff_loc slices columns per row!
    DevWeight upload_sf_bf16_3d_moe(
        const SFTensorInfo& ti,
        int exp0, int exp_cnt,
        bool is_gate_up_split, int ff_full, int ff0, int ff_loc,
        int k0, int k_cnt,
        std::vector<uint8_t>& stage,
        const MappedFile* mf_release = nullptr
    ) {
        if (ti.ggml_type != GGML_BF16 || ti.shape.size() != 3) {
            throw std::runtime_error("upload_sf_bf16_3d_moe: expected 3D BF16 tensor for " + ti.name);
        }
        const int E_full = static_cast<int>(ti.shape[0]);
        const int N_full = static_cast<int>(ti.shape[1]);
        const int K_full = static_cast<int>(ti.shape[2]);
        if (exp0 < 0 || exp0 >= E_full || k0 < 0 || k0 >= K_full)
            throw std::out_of_range("Invalid BF16 expert slice origin: " + ti.name);
        if (exp_cnt <= 0) exp_cnt = E_full - exp0;
        if (k_cnt <= 0) k_cnt = K_full - k0;
        if (exp_cnt > E_full - exp0 || k_cnt > K_full - k0 ||
            (is_gate_up_split && (ff_full <= 0 || 2LL * ff_full != N_full ||
                                  ff0 < 0 || ff_loc <= 0 || ff_loc > ff_full - ff0)))
            throw std::out_of_range("Invalid BF16 expert slice: " + ti.name);
        const int N_out = is_gate_up_split ? (2 * ff_loc) : N_full;

        DevWeight w;
        w.type = GGML_BF16;
        w.N = N_out;
        w.K = k_cnt;
        w.n_experts = exp_cnt;
        w.row_bytes = static_cast<size_t>(k_cnt) * 2u;
        w.expert_bytes = w.row_bytes * static_cast<size_t>(N_out);
        w.nbytes = w.expert_bytes * static_cast<size_t>(exp_cnt);
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t src_rb = static_cast<size_t>(K_full) * 2u;
        const size_t src_exp_b = src_rb * static_cast<size_t>(N_full);
        const size_t col_off_b = static_cast<size_t>(k0) * 2u;
        const size_t max_e = sf_stage_capacity(stage, w.expert_bytes);

        for (int e = 0; e < exp_cnt; ) {
            const int cnt = static_cast<int>(std::min<size_t>(max_e, static_cast<size_t>(exp_cnt - e)));
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* esrc = ti.host_ptr + static_cast<size_t>(exp0 + e + i) * src_exp_b;
                uint8_t* edst = stage.data() + static_cast<size_t>(i) * w.expert_bytes;
                if (is_gate_up_split) {
                    const size_t half_b = static_cast<size_t>(ff_loc) * w.row_bytes;
                    std::memcpy(edst,          esrc + static_cast<size_t>(ff0) * src_rb,           half_b);
                    std::memcpy(edst + half_b, esrc + static_cast<size_t>(ff_full + ff0) * src_rb, half_b);
                } else if (k0 == 0 && k_cnt == K_full) {
                    std::memcpy(edst, esrc, w.expert_bytes);
                } else {
                    for (int n = 0; n < N_full; ++n) {
                        std::memcpy(edst + static_cast<size_t>(n) * w.row_bytes,
                                    esrc + static_cast<size_t>(n) * src_rb + col_off_b, w.row_bytes);
                    }
                }
            }
            q.memcpy(w.ptr + static_cast<size_t>(e) * w.expert_bytes, stage.data(),
                     static_cast<size_t>(cnt) * w.expert_bytes);
            q.wait();
            if (mf_release) {
                mf_release->release_pages(ti.host_ptr + static_cast<size_t>(exp0 + e) * src_exp_b,
                                          static_cast<size_t>(cnt) * src_exp_b);
            }
            e += cnt;
        }
        return w;
    }

    // -------------------------------------------------------------------------
    // Safetensors / XeBit4 Clean-Room Upload Helpers (1x / 2x / 4x TP)
    // -------------------------------------------------------------------------
    static inline uint16_t f32_to_f16_bits_host(float f) {
        sycl::half h = static_cast<sycl::half>(f);
        return sycl::bit_cast<uint16_t>(h);
    }

    static inline void quantize_bf16_rows_to_q8p(
        const uint8_t* src_bf16, int n_rows, int K,
        int8_t* dst_qs, uint16_t* dst_sc
    ) {
        const int nb = K / 32;
        auto worker = [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const uint8_t* row_p = src_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K) * 2u;
                int8_t* qr = dst_qs + static_cast<size_t>(r) * static_cast<size_t>(K);
                uint16_t* sr = dst_sc + static_cast<size_t>(r) * static_cast<size_t>(nb);
                for (int b = 0; b < nb; ++b) {
                    float vals[32];
                    float amax = 0.0f;
                    const uint8_t* bp = row_p + static_cast<size_t>(b) * 64u;
                    for (int i = 0; i < 32; ++i) {
                        const float v = bf16_bits_to_f32(rd_u16(bp + 2 * i));
                        vals[i] = v;
                        const float av = std::fabs(v);
                        if (av > amax) amax = av;
                    }
                    const float d = amax / 127.0f;
                    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    sr[b] = f32_to_f16_bits_host(d);
                    for (int i = 0; i < 32; ++i) {
                        int qv = static_cast<int>(std::lround(vals[i] * id));
                        if (qv > 127) qv = 127;
                        if (qv < -127) qv = -127;
                        qr[b * 32 + i] = static_cast<int8_t>(qv);
                    }
                }
            }
        };
        const int n_thr = (n_rows >= 512)
            ? std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())))
            : 1;
        if (n_thr <= 1) {
            worker(0, n_rows);
            return;
        }
        // Join any already-started workers even if a later thread cannot start.
        struct JoinWorkers {
            std::vector<std::thread> threads;
            ~JoinWorkers() {
                for (auto& th : threads) if (th.joinable()) th.join();
            }
        } group;
        group.threads.reserve(static_cast<size_t>(n_thr - 1));
        const int chunk = (n_rows + n_thr - 1) / n_thr;
        for (int t = 1; t < n_thr; ++t) {
            const int r0 = t * chunk;
            const int r1 = std::min(n_rows, r0 + chunk);
            if (r0 >= r1) break;
            try {
                group.threads.emplace_back(worker, r0, r1);
            } catch (const std::system_error& e) {
                if (e.code() != std::errc::resource_unavailable_try_again) throw;
                // Existing helpers own earlier chunks; finish this disjoint tail here.
                worker(r0, n_rows);
                break;
            }
        }
        worker(0, std::min(n_rows, chunk));
    }

    // Upload BF16 2D weight [N_tot, K] (row slice [row0, row0+n_rows)) either as BF16 or quantized to Q8_0_P.
    DevWeight upload_sf_2d_bf16_or_q8p(
        const SFTensorInfo& ti, bool to_q8p, int row0, int n_rows,
        std::vector<uint8_t>& stage, const MappedFile* mf = nullptr
    ) {
        if (ti.shape.size() != 2 || ti.ggml_type != GGML_BF16) {
            throw std::runtime_error("upload_sf_2d_bf16_or_q8p: expected 2D BF16 tensor " + ti.name);
        }
        const int N_tot = static_cast<int>(ti.shape[0]);
        const int K     = static_cast<int>(ti.shape[1]);
        if (row0 < 0 || row0 >= N_tot) throw std::out_of_range("Invalid BF16 row origin: " + ti.name);
        if (n_rows <= 0) n_rows = N_tot - row0;
        if (n_rows > N_tot - row0) throw std::out_of_range("Invalid BF16 row count: " + ti.name);
        DevWeight w;
        w.N = n_rows;
        w.K = K;
        w.n_experts = 1;
        if (!to_q8p || (K % 32 != 0)) {
            w.type = GGML_BF16;
            w.row_bytes = static_cast<size_t>(K) * 2u;
            w.expert_bytes = w.row_bytes * static_cast<size_t>(n_rows);
            w.nbytes = w.expert_bytes;
            w.ptr = alloc_dev<uint8_t>(w.nbytes);
            upload_bytes_staged(w.ptr, ti.host_ptr + static_cast<size_t>(row0) * w.row_bytes, w.nbytes, stage, mf);
            return w;
        }
        w.type = GGML_Q8_0_P;
        const size_t nb = static_cast<size_t>(K / 32);
        w.row_bytes = nb * 34u;
        w.expert_bytes = static_cast<size_t>(n_rows) * w.row_bytes;
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t qs_total_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(K);
        uint8_t* d_qs = w.ptr;
        uint8_t* d_sc = w.ptr + qs_total_bytes;

        const size_t max_chunk_rows = sf_stage_capacity(stage, w.row_bytes);
        int done = 0;
        while (done < n_rows) {
            const int cnt = static_cast<int>(std::min<size_t>(max_chunk_rows, static_cast<size_t>(n_rows - done)));
            const size_t q_bytes = static_cast<size_t>(cnt) * static_cast<size_t>(K);
            const size_t s_bytes = static_cast<size_t>(cnt) * nb * 2u;
            int8_t* h_qs = reinterpret_cast<int8_t*>(stage.data());
            uint16_t* h_sc = reinterpret_cast<uint16_t*>(stage.data() + q_bytes);
            const uint8_t* src_p = ti.host_ptr + static_cast<size_t>(row0 + done) * static_cast<size_t>(K) * 2u;
            quantize_bf16_rows_to_q8p(src_p, cnt, K, h_qs, h_sc);
            q.memcpy(d_qs + static_cast<size_t>(done) * static_cast<size_t>(K), h_qs, q_bytes);
            q.memcpy(d_sc + static_cast<size_t>(done) * nb * 2u, h_sc, s_bytes);
            q.wait();
            if (mf) mf->release_pages(src_p, static_cast<size_t>(cnt) * static_cast<size_t>(K) * 2u);
            done += cnt;
        }
        return w;
    }

    // Fuse two BF16 2D tensors [Na, K] (slice a0..a0+na) and [Nb, K] (slice b0..b0+nb) vertically into [na+nb, K] Q8_0_P or BF16.
    DevWeight upload_sf_2d_concat_bf16_or_q8p(
        const SFTensorInfo& ta, int a0, int na,
        const SFTensorInfo& tb, int b0, int nb_rows,
        bool to_q8p, std::vector<uint8_t>& stage,
        const MappedFile* mfa = nullptr, const MappedFile* mfb = nullptr
    ) {
        if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[1] != tb.shape[1] ||
            ta.ggml_type != GGML_BF16 || tb.ggml_type != GGML_BF16)
            throw std::runtime_error("upload_sf_2d_concat_bf16_or_q8p: shape/dtype mismatch");
        if (a0 < 0 || b0 < 0 || na <= 0 || nb_rows <= 0 || na > ta.shape[0] - a0 ||
            nb_rows > tb.shape[0] - b0 || na > std::numeric_limits<int>::max() - nb_rows)
            throw std::out_of_range("Invalid BF16 concatenation extent");
        const int K = static_cast<int>(ta.shape[1]);
        const int N_tot = na + nb_rows;
        DevWeight w;
        w.N = N_tot;
        w.K = K;
        w.n_experts = 1;
        if (!to_q8p || (K % 32 != 0)) {
            w.type = GGML_BF16;
            w.row_bytes = static_cast<size_t>(K) * 2u;
            w.expert_bytes = w.row_bytes * static_cast<size_t>(N_tot);
            w.nbytes = w.expert_bytes;
            w.ptr = alloc_dev<uint8_t>(w.nbytes);
            const size_t ba = static_cast<size_t>(na) * w.row_bytes;
            const size_t bb = static_cast<size_t>(nb_rows) * w.row_bytes;
            upload_bytes_staged(w.ptr,      ta.host_ptr + static_cast<size_t>(a0) * w.row_bytes, ba, stage, mfa);
            upload_bytes_staged(w.ptr + ba, tb.host_ptr + static_cast<size_t>(b0) * w.row_bytes, bb, stage, mfb);
            return w;
        }
        w.type = GGML_Q8_0_P;
        const size_t nblk = static_cast<size_t>(K / 32);
        w.row_bytes = nblk * 34u;
        w.expert_bytes = static_cast<size_t>(N_tot) * w.row_bytes;
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);
        uint8_t* d_qs = w.ptr;
        uint8_t* d_sc = w.ptr + static_cast<size_t>(N_tot) * static_cast<size_t>(K);

        auto upload_part = [&](const SFTensorInfo& ti, int r0, int cnt, int dst_row0, const MappedFile* mf) {
            const size_t max_r = sf_stage_capacity(stage, w.row_bytes);
            int done = 0;
            while (done < cnt) {
                const int c = static_cast<int>(std::min<size_t>(max_r, static_cast<size_t>(cnt - done)));
                const size_t qb = static_cast<size_t>(c) * static_cast<size_t>(K);
                const size_t sb = static_cast<size_t>(c) * nblk * 2u;
                int8_t* h_qs = reinterpret_cast<int8_t*>(stage.data());
                uint16_t* h_sc = reinterpret_cast<uint16_t*>(stage.data() + qb);
                const uint8_t* src_p = ti.host_ptr + static_cast<size_t>(r0 + done) * static_cast<size_t>(K) * 2u;
                quantize_bf16_rows_to_q8p(src_p, c, K, h_qs, h_sc);
                q.memcpy(d_qs + static_cast<size_t>(dst_row0 + done) * static_cast<size_t>(K), h_qs, qb);
                q.memcpy(d_sc + static_cast<size_t>(dst_row0 + done) * nblk * 2u, h_sc, sb);
                q.wait();
                if (mf) mf->release_pages(src_p, static_cast<size_t>(c) * static_cast<size_t>(K) * 2u);
                done += c;
            }
        };
        upload_part(ta, a0, na, 0, mfa);
        upload_part(tb, b0, nb_rows, na, mfb);
        return w;
    }

    // Upload 2D XeBit4 (q_pack[K/8, N], u_pack[K/64, N], d_row[N]) with optional row slice [n0..n0+n_cnt)
    // and optional Hadamard-block-aligned column slice [k0..k0+k_cnt).
    DevWeight upload_sf_xebit4_2d(
        const SFTensorInfo& q_ti, const SFTensorInfo& u_ti, const SFTensorInfo& d_ti,
        int had_seed, int had_block,
        int n0 = 0, int n_cnt = -1,
        int k0 = 0, int k_cnt = -1,
        std::vector<uint8_t>* stage_opt = nullptr,
        bool release = false
    ) {
        if (q_ti.shape.size() != 2 || u_ti.shape.size() != 2 || d_ti.shape.size() != 1) {
            throw std::runtime_error("upload_sf_xebit4_2d: rank mismatch for " + q_ti.name);
        }
        const int K_full = static_cast<int>(q_ti.shape[0]) * 8;
        const int N_full = static_cast<int>(q_ti.shape[1]);
        if (n0 < 0 || n0 >= N_full || k0 < 0 || k0 >= K_full)
            throw std::out_of_range("Invalid XeBit4 slice origin: " + q_ti.name);
        if (n_cnt < 0) n_cnt = N_full - n0;
        if (k_cnt < 0) k_cnt = K_full - k0;
        if (n_cnt <= 0 || n_cnt > N_full - n0 || k_cnt <= 0 || k_cnt > K_full - k0 ||
            (k0 % 64) != 0 || (k_cnt % 64) != 0) {
            throw std::runtime_error("upload_sf_xebit4_2d: invalid slice on " + q_ti.name);
        }

        DevWeight w;
        w.type = GGML_XEBIT4;
        w.N = n_cnt;
        w.K = k_cnt;
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(GGML_XEBIT4, static_cast<uint64_t>(k_cnt));
        w.expert_bytes = xebit4_expert_bytes(n_cnt, k_cnt);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t u_off = xebit4_u_offset(n_cnt, k_cnt);
        const size_t d_off = xebit4_d_offset(n_cnt, k_cnt);
        std::vector<uint8_t> local_stage;
        std::vector<uint8_t>& st = stage_opt ? *stage_opt : local_stage;
        if (st.size() < 4u * 1024u * 1024u) st.resize(4u * 1024u * 1024u);

        const int qr0 = k0 / 8, qr_cnt = k_cnt / 8;
        const int ur0 = k0 / 64, ur_cnt = k_cnt / 64;
        auto upload_component = [&](uint8_t* dst, const SFTensorInfo& ti, size_t offset, size_t count) {
            ti.check_span(offset, count);
            const MappedFile* owner = release ? ti.file_ptr : nullptr;
            const uint8_t* src = owner ? owner->data + ti.file_offset : ti.host_ptr;
            upload_bytes_staged(dst, src + offset, count, st, owner);
        };
        if (n0 == 0 && n_cnt == N_full) {
            const size_t q_row = static_cast<size_t>(N_full) * 4u;
            const size_t u_row = static_cast<size_t>(N_full) * 2u;
            upload_component(w.ptr, q_ti, qr0 * q_row, qr_cnt * q_row);
            upload_component(w.ptr + u_off, u_ti, ur0 * u_row, ur_cnt * u_row);
            upload_component(w.ptr + d_off, d_ti, 0, q_row);
        } else {
            // Row-sliced [n0..n0+n_cnt) across K/8 q_pack rows and K/64 u_pack rows
            const size_t q_row_dst_b = static_cast<size_t>(n_cnt) * 4u;
            const size_t q_row_src_b = static_cast<size_t>(N_full) * 4u;
            const size_t max_qr = sf_stage_capacity(st, q_row_dst_b);
            for (int r = 0; r < qr_cnt; ) {
                const int c = static_cast<int>(std::min<size_t>(max_qr, static_cast<size_t>(qr_cnt - r)));
                for (int i = 0; i < c; ++i) {
                    std::memcpy(st.data() + static_cast<size_t>(i) * q_row_dst_b,
                                q_ti.host_ptr + static_cast<size_t>(qr0 + r + i) * q_row_src_b + static_cast<size_t>(n0) * 4u,
                                q_row_dst_b);
                }
                q.memcpy(w.ptr + static_cast<size_t>(r) * q_row_dst_b, st.data(), static_cast<size_t>(c) * q_row_dst_b);
                q.wait();
                r += c;
            }
            const size_t u_row_dst_b = static_cast<size_t>(n_cnt) * 2u;
            const size_t u_row_src_b = static_cast<size_t>(N_full) * 2u;
            const size_t max_ur = sf_stage_capacity(st, u_row_dst_b);
            for (int r = 0; r < ur_cnt; ) {
                const int c = static_cast<int>(std::min<size_t>(max_ur, static_cast<size_t>(ur_cnt - r)));
                for (int i = 0; i < c; ++i) {
                    std::memcpy(st.data() + static_cast<size_t>(i) * u_row_dst_b,
                                u_ti.host_ptr + static_cast<size_t>(ur0 + r + i) * u_row_src_b + static_cast<size_t>(n0) * 2u,
                                u_row_dst_b);
                }
                q.memcpy(w.ptr + u_off + static_cast<size_t>(r) * u_row_dst_b, st.data(), static_cast<size_t>(c) * u_row_dst_b);
                q.wait();
                r += c;
            }
            if (release) {
                q_ti.release_pages(qr0 * q_row_src_b, qr_cnt * q_row_src_b);
                u_ti.release_pages(ur0 * u_row_src_b, ur_cnt * u_row_src_b);
            }
            upload_component(w.ptr + d_off, d_ti, static_cast<size_t>(n0) * 4u, static_cast<size_t>(n_cnt) * 4u);
        }

        XeBit4MetaRegistry::instance().set(w.ptr, XeBit4PtrMeta{had_seed, K_full, k0, had_block}, w.K);
        return w;
    }

    // Upload 2D XeBit4 gathering arbitrary output row indices row_ids[0..n_rows-1] (e.g. 80K MTP shortlist of lm_head_draft).
    DevWeight upload_sf_xebit4_2d_row_indices(
        const SFTensorInfo& q_ti, const SFTensorInfo& u_ti, const SFTensorInfo& d_ti,
        const int32_t* row_ids, int n_rows,
        int had_seed, int had_block, std::vector<uint8_t>& stage
    ) {
        if (q_ti.shape.size() != 2) throw std::runtime_error("Expected 2D XeBit4 shortlist: " + q_ti.name);
        const int K_full = static_cast<int>(q_ti.shape[0]) * 8;
        const int N_full = static_cast<int>(q_ti.shape[1]);
        if (n_rows <= 0 || !row_ids) throw std::out_of_range("Invalid XeBit4 row list");
        for (int i = 0; i < n_rows; ++i) {
            if (row_ids[i] < 0 || row_ids[i] >= N_full) throw std::out_of_range("XeBit4 row ID out of range");
        }
        const int qr_cnt = K_full / 8;
        const int ur_cnt = K_full / 64;
        DevWeight w;
        w.type = GGML_XEBIT4;
        w.N = n_rows;
        w.K = K_full;
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(GGML_XEBIT4, static_cast<uint64_t>(K_full));
        w.expert_bytes = xebit4_expert_bytes(n_rows, K_full);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t u_off = xebit4_u_offset(n_rows, K_full);
        const size_t d_off = xebit4_d_offset(n_rows, K_full);
        const uint32_t* q_src = reinterpret_cast<const uint32_t*>(q_ti.host_ptr);
        const uint16_t* u_src = reinterpret_cast<const uint16_t*>(u_ti.host_ptr);
        const float*    d_src = reinterpret_cast<const float*>(d_ti.host_ptr);

        const size_t q_row_b = static_cast<size_t>(n_rows) * 4u;
        const size_t max_qr = sf_stage_capacity(stage, q_row_b);
        for (int r = 0; r < qr_cnt; ) {
            const int c = static_cast<int>(std::min<size_t>(max_qr, static_cast<size_t>(qr_cnt - r)));
            for (int i = 0; i < c; ++i) {
                uint32_t* dst_r = reinterpret_cast<uint32_t*>(stage.data() + static_cast<size_t>(i) * q_row_b);
                const uint32_t* src_r = q_src + static_cast<size_t>(r + i) * static_cast<size_t>(N_full);
                for (int j = 0; j < n_rows; ++j) dst_r[j] = src_r[row_ids[j]];
            }
            q.memcpy(w.ptr + static_cast<size_t>(r) * q_row_b, stage.data(), static_cast<size_t>(c) * q_row_b);
            q.wait();
            r += c;
        }
        const size_t u_row_b = static_cast<size_t>(n_rows) * 2u;
        const size_t max_ur = sf_stage_capacity(stage, u_row_b);
        for (int r = 0; r < ur_cnt; ) {
            const int c = static_cast<int>(std::min<size_t>(max_ur, static_cast<size_t>(ur_cnt - r)));
            for (int i = 0; i < c; ++i) {
                uint16_t* dst_r = reinterpret_cast<uint16_t*>(stage.data() + static_cast<size_t>(i) * u_row_b);
                const uint16_t* src_r = u_src + static_cast<size_t>(r + i) * static_cast<size_t>(N_full);
                for (int j = 0; j < n_rows; ++j) dst_r[j] = src_r[row_ids[j]];
            }
            q.memcpy(w.ptr + u_off + static_cast<size_t>(r) * u_row_b, stage.data(), static_cast<size_t>(c) * u_row_b);
            q.wait();
            r += c;
        }
        std::vector<float> h_d(static_cast<size_t>(n_rows));
        for (int j = 0; j < n_rows; ++j) h_d[static_cast<size_t>(j)] = d_src[row_ids[j]];
        q.memcpy(w.ptr + d_off, h_d.data(), static_cast<size_t>(n_rows) * 4u);
        q.wait();

        XeBit4MetaRegistry::instance().set(w.ptr, XeBit4PtrMeta{had_seed, K_full, 0, had_block}, w.K);
        return w;
    }

    // Fuse multiple N-slices from 1 or more 2D XeBit4 tensors sharing the same K into ONE contiguous XeBit4 DevWeight!
    // Used to fuse (in_proj_qkv + in_proj_z) -> wqkv_z and (shared_expert.gate_proj + up_proj) -> w_gate_shexp (TP=1/2/4!).
    struct XeBit4NSegment {
        const SFTensorInfo* q_ti = nullptr;
        const SFTensorInfo* u_ti = nullptr;
        const SFTensorInfo* d_ti = nullptr;
        int n0 = 0;
        int n_cnt = 0;
    };
    DevWeight upload_sf_xebit4_2d_concat_n(
        const std::vector<XeBit4NSegment>& segs,
        int had_seed, int had_block, std::vector<uint8_t>& stage
    ) {
        if (segs.empty() || !segs[0].q_ti || segs[0].q_ti->shape.size() != 2)
            throw std::runtime_error("upload_sf_xebit4_2d_concat_n: invalid segments");
        const int K_full = static_cast<int>(segs[0].q_ti->shape[0]) * 8;
        int N_tot = 0;
        for (const auto& s : segs) {
            if (!s.q_ti || !s.u_ti || !s.d_ti || s.q_ti->shape.size() != 2 || s.q_ti->shape[0] != K_full / 8 || s.n0 < 0 ||
                s.n_cnt <= 0 || s.n_cnt > s.q_ti->shape[1] - s.n0 ||
                s.n_cnt > std::numeric_limits<int>::max() - N_tot)
                throw std::out_of_range("Invalid XeBit4 concatenation slice");
            N_tot += s.n_cnt;
        }
        const int qr_cnt = K_full / 8;
        const int ur_cnt = K_full / 64;

        DevWeight w;
        w.type = GGML_XEBIT4;
        w.N = N_tot;
        w.K = K_full;
        w.n_experts = 1;
        w.row_bytes = ggml_row_bytes(GGML_XEBIT4, static_cast<uint64_t>(K_full));
        w.expert_bytes = xebit4_expert_bytes(N_tot, K_full);
        w.nbytes = w.expert_bytes;
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t u_off = xebit4_u_offset(N_tot, K_full);
        const size_t d_off = xebit4_d_offset(N_tot, K_full);

        const size_t q_row_b = static_cast<size_t>(N_tot) * 4u;
        const size_t max_qr = sf_stage_capacity(stage, q_row_b);
        for (int r = 0; r < qr_cnt; ) {
            const int c = static_cast<int>(std::min<size_t>(max_qr, static_cast<size_t>(qr_cnt - r)));
            for (int i = 0; i < c; ++i) {
                uint8_t* dst = stage.data() + static_cast<size_t>(i) * q_row_b;
                size_t col_off_b = 0;
                for (const auto& s : segs) {
                    const size_t src_N = static_cast<size_t>(s.q_ti->shape[1]);
                    const size_t seg_b = static_cast<size_t>(s.n_cnt) * 4u;
                    std::memcpy(dst + col_off_b,
                                s.q_ti->host_ptr + static_cast<size_t>(r + i) * src_N * 4u + static_cast<size_t>(s.n0) * 4u,
                                seg_b);
                    col_off_b += seg_b;
                }
            }
            q.memcpy(w.ptr + static_cast<size_t>(r) * q_row_b, stage.data(), static_cast<size_t>(c) * q_row_b);
            q.wait();
            r += c;
        }

        const size_t u_row_b = static_cast<size_t>(N_tot) * 2u;
        const size_t max_ur = sf_stage_capacity(stage, u_row_b);
        for (int r = 0; r < ur_cnt; ) {
            const int c = static_cast<int>(std::min<size_t>(max_ur, static_cast<size_t>(ur_cnt - r)));
            for (int i = 0; i < c; ++i) {
                uint8_t* dst = stage.data() + static_cast<size_t>(i) * u_row_b;
                size_t col_off_b = 0;
                for (const auto& s : segs) {
                    const size_t src_N = static_cast<size_t>(s.u_ti->shape[1]);
                    const size_t seg_b = static_cast<size_t>(s.n_cnt) * 2u;
                    std::memcpy(dst + col_off_b,
                                s.u_ti->host_ptr + static_cast<size_t>(r + i) * src_N * 2u + static_cast<size_t>(s.n0) * 2u,
                                seg_b);
                    col_off_b += seg_b;
                }
            }
            q.memcpy(w.ptr + u_off + static_cast<size_t>(r) * u_row_b, stage.data(), static_cast<size_t>(c) * u_row_b);
            q.wait();
            r += c;
        }

        std::vector<uint8_t> h_d(static_cast<size_t>(N_tot) * 4u);
        size_t d_col_b = 0;
        for (const auto& s : segs) {
            const size_t seg_b = static_cast<size_t>(s.n_cnt) * 4u;
            std::memcpy(h_d.data() + d_col_b, s.d_ti->host_ptr + static_cast<size_t>(s.n0) * 4u, seg_b);
            d_col_b += seg_b;
        }
        q.memcpy(w.ptr + d_off, h_d.data(), h_d.size());
        q.wait();
        XeBit4MetaRegistry::instance().set(w.ptr, XeBit4PtrMeta{had_seed, K_full, 0, had_block}, w.K);
        return w;
    }

    // Upload 3D MoE XeBit4 (q_pack[E, K/8, N], u_pack[E, K/64, N], d_row[E, N]) with:
    //   - expert slice [exp0 .. exp0+exp_cnt)
    //   - optional gate+up paired row slice (when is_gate_up_split: takes [ff0..ff0+ff_loc) AND [ff_full+ff0..ff_full+ff0+ff_loc))
    //   - optional column slice [k0 .. k0+k_cnt) (for down_proj on TP>1 with moe_ff_ways>1)
    DevWeight upload_sf_xebit4_3d_moe(
        const SFTensorInfo& q_ti, const SFTensorInfo& u_ti, const SFTensorInfo& d_ti,
        int had_seed, int had_block,
        int exp0, int exp_cnt,
        bool is_gate_up_split, int ff_full, int ff0, int ff_loc,
        int k0, int k_cnt,
        std::vector<uint8_t>& stage,
        bool release = false
    ) {
        if (q_ti.shape.size() != 3 || u_ti.shape.size() != 3 || d_ti.shape.size() != 2) {
            throw std::runtime_error("upload_sf_xebit4_3d_moe: rank mismatch for " + q_ti.name);
        }
        const int E_full = static_cast<int>(q_ti.shape[0]);
        const int K_full = static_cast<int>(q_ti.shape[1]) * 8;
        const int N_full = static_cast<int>(q_ti.shape[2]);
        if (exp0 < 0 || exp0 >= E_full || k0 < 0 || k0 >= K_full)
            throw std::out_of_range("Invalid XeBit4 expert slice origin: " + q_ti.name);
        if (exp_cnt <= 0) exp_cnt = E_full - exp0;
        if (k_cnt <= 0) k_cnt = K_full - k0;
        if (exp_cnt > E_full - exp0 || k_cnt > K_full - k0 || k0 % 64 || k_cnt % 64 ||
            (is_gate_up_split && (ff_full <= 0 || 2LL * ff_full != N_full ||
                                  ff0 < 0 || ff_loc <= 0 || ff_loc > ff_full - ff0)))
            throw std::out_of_range("Invalid XeBit4 expert slice: " + q_ti.name);
        const int N_out = is_gate_up_split ? (2 * ff_loc) : N_full;

        DevWeight w;
        w.type = GGML_XEBIT4;
        w.N = N_out;
        w.K = k_cnt;
        w.n_experts = exp_cnt;
        w.row_bytes = ggml_row_bytes(GGML_XEBIT4, static_cast<uint64_t>(k_cnt));
        w.expert_bytes = xebit4_expert_bytes(N_out, k_cnt);
        w.nbytes = w.expert_bytes * static_cast<size_t>(exp_cnt);
        w.ptr = alloc_dev<uint8_t>(w.nbytes);

        const size_t u_off = xebit4_u_offset(N_out, k_cnt);
        const size_t d_off = xebit4_d_offset(N_out, k_cnt);
        const size_t q_exp_src_b = static_cast<size_t>(K_full / 8) * static_cast<size_t>(N_full) * 4u;
        const size_t u_exp_src_b = static_cast<size_t>(K_full / 64) * static_cast<size_t>(N_full) * 2u;
        const size_t d_exp_src_b = static_cast<size_t>(N_full) * 4u;

        const int qr0 = k0 / 8, qr_cnt = k_cnt / 8;
        const int ur0 = k0 / 64, ur_cnt = k_cnt / 64;
        const size_t max_e = sf_stage_capacity(stage, w.expert_bytes);
        for (int e = 0; e < exp_cnt; ) {
            const int cnt = static_cast<int>(std::min<size_t>(max_e, static_cast<size_t>(exp_cnt - e)));
            for (int i = 0; i < cnt; ++i) {
                const size_t eid = static_cast<size_t>(exp0 + e + i);
                uint8_t* edst = stage.data() + static_cast<size_t>(i) * w.expert_bytes;
                const uint8_t* qsrc = q_ti.host_ptr + eid * q_exp_src_b;
                const uint8_t* usrc = u_ti.host_ptr + eid * u_exp_src_b;
                const uint8_t* dsrc = d_ti.host_ptr + eid * d_exp_src_b;
                if (!is_gate_up_split) {
                    const size_t qb = static_cast<size_t>(qr_cnt) * static_cast<size_t>(N_full) * 4u;
                    const size_t ub = static_cast<size_t>(ur_cnt) * static_cast<size_t>(N_full) * 2u;
                    std::memcpy(edst,         qsrc + static_cast<size_t>(qr0) * static_cast<size_t>(N_full) * 4u, qb);
                    std::memcpy(edst + u_off, usrc + static_cast<size_t>(ur0) * static_cast<size_t>(N_full) * 2u, ub);
                    std::memcpy(edst + d_off, dsrc, d_exp_src_b);
                } else {
                    const size_t half_q_b = static_cast<size_t>(ff_loc) * 4u;
                    for (int r = 0; r < qr_cnt; ) {
                        uint8_t* dr = edst + static_cast<size_t>(r) * (2u * half_q_b);
                        const uint8_t* sr = qsrc + static_cast<size_t>(qr0 + r) * static_cast<size_t>(N_full) * 4u;
                        std::memcpy(dr,            sr + static_cast<size_t>(ff0) * 4u, half_q_b);
                        std::memcpy(dr + half_q_b, sr + static_cast<size_t>(ff_full + ff0) * 4u, half_q_b);
                        ++r;
                    }
                    const size_t half_u_b = static_cast<size_t>(ff_loc) * 2u;
                    for (int r = 0; r < ur_cnt; ++r) {
                        uint8_t* dr = edst + u_off + static_cast<size_t>(r) * (2u * half_u_b);
                        const uint8_t* sr = usrc + static_cast<size_t>(ur0 + r) * static_cast<size_t>(N_full) * 2u;
                        std::memcpy(dr,            sr + static_cast<size_t>(ff0) * 2u, half_u_b);
                        std::memcpy(dr + half_u_b, sr + static_cast<size_t>(ff_full + ff0) * 2u, half_u_b);
                    }
                    std::memcpy(edst + d_off,            dsrc + static_cast<size_t>(ff0) * 4u, half_q_b);
                    std::memcpy(edst + d_off + half_q_b, dsrc + static_cast<size_t>(ff_full + ff0) * 4u, half_q_b);
                }
            }
            q.memcpy(w.ptr + static_cast<size_t>(e) * w.expert_bytes, stage.data(),
                     static_cast<size_t>(cnt) * w.expert_bytes);
            q.wait();
            if (release) {
                const size_t first = static_cast<size_t>(exp0 + e);
                q_ti.release_pages(first * q_exp_src_b, cnt * q_exp_src_b);
                u_ti.release_pages(first * u_exp_src_b, cnt * u_exp_src_b);
                d_ti.release_pages(first * d_exp_src_b, cnt * d_exp_src_b);
            }
            e += cnt;
        }
        XeBit4MetaRegistry::instance().set(w.ptr, XeBit4PtrMeta{had_seed, K_full, k0, had_block}, w.K);
        return w;
    }
};

// Enumerate Intel Level Zero GPUs cleanly (filtering duplicate OpenCL entries)
inline std::vector<sycl::device> enumerate_intel_gpus() {
    std::vector<sycl::device> gpus;
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
    }
    if (gpus.empty()) gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    return gpus;
}

// #680: enumerate PCI BDF addresses in the exact runtime-visible ordinal order of enumerate_intel_gpus()
// used to open queues. Empty string marks a visible device whose backend/driver did not expose a PCI BDF.
inline std::vector<std::string> enumerate_intel_gpu_pci_bdfs() {
    const auto gpus = enumerate_intel_gpus();
    std::vector<std::string> bdfs;
    bdfs.reserve(gpus.size());
    for (const auto& d : gpus) bdfs.push_back(l0_device_pci_bdf(d));
    return bdfs;
}

// Construct an in-order SYCL queue bound directly to the device's dedicated hardware Blitter Copy
// Engine (BCS, copy-only command queue group) via Level Zero immediate-command-list interop.
// Works even when UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 is set process-wide (keeping primary
// compute queues on pure CCS for lowest decode AllReduce latency while enabling 100% hardware
// BCS || CCS concurrency on pipelined prefill!). Uses dlopen(RTLD_NOLOAD) so no extra link flag
// is required, and falls back cleanly to a standard SYCL in-order queue if unavailable.
inline sycl::queue make_bcs_copy_queue(const DeviceContext& dc, bool prof_on) {
#if defined(B70_HAS_L0_BCS_INTEROP)
    if (dc.dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        void* h = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h) h = dlopen("libze_loader.so", RTLD_LAZY | RTLD_NOLOAD);
        if (h) {
            using FnGetProps = ze_result_t (*)(ze_device_handle_t, uint32_t*,
                                               ze_command_queue_group_properties_t*);
            using FnCreateImm = ze_result_t (*)(ze_context_handle_t, ze_device_handle_t,
                                                const ze_command_queue_desc_t*,
                                                ze_command_list_handle_t*);
            auto fn_get_props = reinterpret_cast<FnGetProps>(
                dlsym(h, "zeDeviceGetCommandQueueGroupProperties"));
            auto fn_create_imm = reinterpret_cast<FnCreateImm>(
                dlsym(h, "zeCommandListCreateImmediate"));
            if (fn_get_props && fn_create_imm) {
                auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dc.dev);
                auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dc.ctx);
                uint32_t n_groups = 0;
                if (fn_get_props(ze_dev, &n_groups, nullptr) == ZE_RESULT_SUCCESS && n_groups > 0) {
                    std::vector<ze_command_queue_group_properties_t> props(n_groups);
                    for (auto& p : props) {
                        std::memset(&p, 0, sizeof(p));
                        p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
                    }
                    if (fn_get_props(ze_dev, &n_groups, props.data()) == ZE_RESULT_SUCCESS) {
                        uint32_t bcs_ord = UINT32_MAX;
                        for (uint32_t i = 0; i < n_groups; ++i) {
                            const bool is_copy =
                                (props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) != 0;
                            const bool is_comp =
                                (props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0;
                            if (is_copy && !is_comp) {
                                bcs_ord = i;
                                break;
                            }
                        }
                        if (bcs_ord != UINT32_MAX) {
                            ze_command_queue_desc_t qdesc{};
                            qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
                            qdesc.ordinal = bcs_ord;
                            qdesc.index = 0;
                            qdesc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
                            qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
                            qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
                            ze_command_list_handle_t ze_cl = nullptr;
                            if (fn_create_imm(ze_ctx, ze_dev, &qdesc, &ze_cl) == ZE_RESULT_SUCCESS &&
                                ze_cl != nullptr) {
                                sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::queue>
                                    bi{ze_cl, dc.dev,
                                       sycl::ext::oneapi::level_zero::ownership::transfer,
                                       DeviceContext::make_queue_props(prof_on)};
                                return sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
                                    bi, dc.ctx);
                            }
                        }
                    }
                }
            }
        }
    }
#endif
    return sycl::queue(dc.ctx, dc.dev, DeviceContext::make_queue_props(prof_on));
}

#if defined(B70_HAS_L0_BCS_INTEROP)
// Documented Level Zero C API fast-dispatch table (resolved via dlopen(RTLD_NOLOAD), zero extra link flags).
// Enables zero-SYCL-event, zero-UR-lock D2H/H2D memory copies and direct CCS <-> hardware BCS event handoff
// using strictly ordinary 4096B pageable host RAM (ZERO sycl::malloc_host / ZERO mlock). Wave-8K adds the optional
// peer-import set (ipc_ok) for the direct GPU peer-read allreduce (TPAllReduce::init_p2p).
struct L0FastApi {
    using FnAppendCopy  = ze_result_t (*)(ze_command_list_handle_t, void*, const void*, size_t,
                                          ze_event_handle_t, uint32_t, ze_event_handle_t*);
    using FnAppendBar   = ze_result_t (*)(ze_command_list_handle_t, ze_event_handle_t,
                                          uint32_t, ze_event_handle_t*);
    using FnAppendWait  = ze_result_t (*)(ze_command_list_handle_t, uint32_t, ze_event_handle_t*);
    using FnEvQuery     = ze_result_t (*)(ze_event_handle_t);
    using FnEvReset     = ze_result_t (*)(ze_event_handle_t);
    using FnEvSync      = ze_result_t (*)(ze_event_handle_t, uint64_t);
    using FnEvHostSig   = ze_result_t (*)(ze_event_handle_t);
    using FnPoolCreate  = ze_result_t (*)(ze_context_handle_t, const ze_event_pool_desc_t*,
                                          uint32_t, ze_device_handle_t*, ze_event_pool_handle_t*);
    using FnPoolDestroy = ze_result_t (*)(ze_event_pool_handle_t);
    using FnEvCreate    = ze_result_t (*)(ze_event_pool_handle_t, const ze_event_desc_t*,
                                          ze_event_handle_t*);
    using FnEvDestroy   = ze_result_t (*)(ze_event_handle_t);
    using FnGetProps    = ze_result_t (*)(ze_device_handle_t, uint32_t*,
                                          ze_command_queue_group_properties_t*);
    using FnCreateImm   = ze_result_t (*)(ze_context_handle_t, ze_device_handle_t,
                                          const ze_command_queue_desc_t*,
                                          ze_command_list_handle_t*);
    using FnDestroyCl   = ze_result_t (*)(ze_command_list_handle_t);
    using FnClSync      = ze_result_t (*)(ze_command_list_handle_t, uint64_t);
    // Wave-8K peer access (per-card contexts; a peer's buffer is imported into the reader's context by IPC handle).
    using FnCanPeer     = ze_result_t (*)(ze_device_handle_t, ze_device_handle_t, ze_bool_t*);
    using FnAddrRange   = ze_result_t (*)(ze_context_handle_t, const void*, void**, size_t*);
    using FnGetIpc      = ze_result_t (*)(ze_context_handle_t, const void*, ze_ipc_mem_handle_t*);
    using FnOpenIpc     = ze_result_t (*)(ze_context_handle_t, ze_device_handle_t, ze_ipc_mem_handle_t,
                                          ze_ipc_memory_flags_t, void**);
    using FnCloseIpc    = ze_result_t (*)(ze_context_handle_t, const void*);
    using FnPutIpc      = ze_result_t (*)(ze_context_handle_t, ze_ipc_mem_handle_t);
    using FnDriverProps = ze_result_t (*)(ze_driver_handle_t, ze_driver_properties_t*);

    FnAppendCopy  append_copy  = nullptr;
    FnAppendBar   append_bar   = nullptr;
    FnAppendWait  append_wait  = nullptr;
    FnEvQuery     ev_query     = nullptr;
    FnEvReset     ev_reset     = nullptr;
    FnEvSync      ev_sync      = nullptr;
    FnEvHostSig   ev_host_sig  = nullptr;
    FnPoolCreate  pool_create  = nullptr;
    FnPoolDestroy pool_destroy = nullptr;
    FnEvCreate    ev_create    = nullptr;
    FnEvDestroy   ev_destroy   = nullptr;
    FnGetProps    get_props    = nullptr;
    FnCreateImm   create_imm   = nullptr;
    FnDestroyCl   destroy_cl   = nullptr;
    FnClSync      cl_sync      = nullptr;
    FnCanPeer     can_peer     = nullptr;
    FnAddrRange   addr_range   = nullptr;
    FnGetIpc      get_ipc      = nullptr;
    FnOpenIpc     open_ipc     = nullptr;
    FnCloseIpc    close_ipc    = nullptr;
    FnPutIpc      put_ipc      = nullptr;
    FnDriverProps driver_props = nullptr;
    bool ok = false;
    bool ipc_ok = false; // the peer-import set above resolved (independent of `ok`)

    static const L0FastApi& get() noexcept {
        static const L0FastApi api = []() noexcept {
            L0FastApi a;
            void* h = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_NOLOAD);
            if (!h) h = dlopen("libze_loader.so", RTLD_LAZY | RTLD_NOLOAD);
            if (!h) return a;
            a.append_copy  = reinterpret_cast<FnAppendCopy>(dlsym(h, "zeCommandListAppendMemoryCopy"));
            a.append_bar   = reinterpret_cast<FnAppendBar>(dlsym(h, "zeCommandListAppendBarrier"));
            a.append_wait  = reinterpret_cast<FnAppendWait>(dlsym(h, "zeCommandListAppendWaitOnEvents"));
            a.ev_query     = reinterpret_cast<FnEvQuery>(dlsym(h, "zeEventQueryStatus"));
            a.ev_reset     = reinterpret_cast<FnEvReset>(dlsym(h, "zeEventHostReset"));
            a.ev_sync      = reinterpret_cast<FnEvSync>(dlsym(h, "zeEventHostSynchronize"));
            a.ev_host_sig  = reinterpret_cast<FnEvHostSig>(dlsym(h, "zeEventHostSignal"));
            a.pool_create  = reinterpret_cast<FnPoolCreate>(dlsym(h, "zeEventPoolCreate"));
            a.pool_destroy = reinterpret_cast<FnPoolDestroy>(dlsym(h, "zeEventPoolDestroy"));
            a.ev_create    = reinterpret_cast<FnEvCreate>(dlsym(h, "zeEventCreate"));
            a.ev_destroy   = reinterpret_cast<FnEvDestroy>(dlsym(h, "zeEventDestroy"));
            a.get_props    = reinterpret_cast<FnGetProps>(dlsym(h, "zeDeviceGetCommandQueueGroupProperties"));
            a.create_imm   = reinterpret_cast<FnCreateImm>(dlsym(h, "zeCommandListCreateImmediate"));
            a.destroy_cl   = reinterpret_cast<FnDestroyCl>(dlsym(h, "zeCommandListDestroy"));
            a.cl_sync      = reinterpret_cast<FnClSync>(dlsym(h, "zeCommandListHostSynchronize"));
            a.can_peer     = reinterpret_cast<FnCanPeer>(dlsym(h, "zeDeviceCanAccessPeer"));
            a.addr_range   = reinterpret_cast<FnAddrRange>(dlsym(h, "zeMemGetAddressRange"));
            a.get_ipc      = reinterpret_cast<FnGetIpc>(dlsym(h, "zeMemGetIpcHandle"));
            a.open_ipc     = reinterpret_cast<FnOpenIpc>(dlsym(h, "zeMemOpenIpcHandle"));
            a.close_ipc    = reinterpret_cast<FnCloseIpc>(dlsym(h, "zeMemCloseIpcHandle"));
            a.put_ipc      = reinterpret_cast<FnPutIpc>(dlsym(h, "zeMemPutIpcHandle"));
            a.driver_props = reinterpret_cast<FnDriverProps>(dlsym(h, "zeDriverGetProperties"));
            a.ok = a.append_copy && a.append_bar && a.append_wait &&
                   a.ev_query && a.ev_reset && a.ev_sync && a.ev_host_sig &&
                   a.pool_create && a.pool_destroy && a.ev_create && a.ev_destroy &&
                   a.get_props && a.create_imm && a.destroy_cl;
            a.ipc_ok = a.can_peer && a.addr_range && a.get_ipc && a.open_ipc && a.close_ipc;
            return a;
        }();
        return api;
    }

    static void check(ze_result_t rc, const char* op) {
        if (rc != ZE_RESULT_SUCCESS)
            throw std::runtime_error(std::string(op) + " failed (Level Zero " + std::to_string(rc) + ")");
    }

    template <class CheckAbort>
    void spin_event(ze_event_handle_t ev, int poll_us, CheckAbort check_abort) const {
        if (poll_us > 0) {
            auto rc = ev_query(ev);
            if (rc != ZE_RESULT_NOT_READY) return check(rc, "zeEventQueryStatus");
            const auto dl = std::chrono::steady_clock::now() + std::chrono::microseconds(poll_us);
            uint32_t it = 0;
            while (true) {
                rc = ev_query(ev);
                if (rc != ZE_RESULT_NOT_READY) return check(rc, "zeEventQueryStatus");
                if ((++it & 15u) == 0u) {
                    check_abort();
                    if (std::chrono::steady_clock::now() >= dl) break;
                }
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#else
                std::this_thread::yield();
#endif
            }
        }
        for (;;) {
            check_abort();
            const auto rc = ev_sync(ev, 1'000'000); // ns; recheck peers on timeout
            if (rc != ZE_RESULT_NOT_READY) return check(rc, "zeEventHostSynchronize");
        }
    }
};

inline ze_command_list_handle_t extract_l0_imm_cl(const sycl::queue& q) noexcept {
    try {
        if (q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero) return nullptr;
        auto nat = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q);
        if (std::holds_alternative<ze_command_list_handle_t>(nat)) {
            return std::get<ze_command_list_handle_t>(nat);
        }
    } catch (...) {}
    return nullptr;
}

inline ze_command_list_handle_t create_l0_bcs_imm_cl(const DeviceContext& dc) noexcept {
    const auto& api = L0FastApi::get();
    if (!api.ok) return nullptr;
    try {
        if (dc.dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return nullptr;
        auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dc.dev);
        auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dc.ctx);
        uint32_t n_groups = 0;
        if (api.get_props(ze_dev, &n_groups, nullptr) != ZE_RESULT_SUCCESS || n_groups == 0) return nullptr;
        std::vector<ze_command_queue_group_properties_t> props(n_groups);
        for (auto& p : props) {
            std::memset(&p, 0, sizeof(p));
            p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        }
        if (api.get_props(ze_dev, &n_groups, props.data()) != ZE_RESULT_SUCCESS) return nullptr;
        uint32_t bcs_ord = UINT32_MAX;
        for (uint32_t i = 0; i < n_groups; ++i) {
            const bool is_copy = (props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) != 0;
            const bool is_comp = (props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0;
            if (is_copy && !is_comp) { bcs_ord = i; break; }
        }
        if (bcs_ord == UINT32_MAX) return nullptr;
        ze_command_queue_desc_t qdesc{};
        qdesc.stype    = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qdesc.ordinal  = bcs_ord;
        qdesc.index    = 0;
        qdesc.flags    = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        qdesc.mode     = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        ze_command_list_handle_t ze_cl = nullptr;
        if (api.create_imm(ze_ctx, ze_dev, &qdesc, &ze_cl) == ZE_RESULT_SUCCESS && ze_cl != nullptr) {
            return ze_cl;
        }
    } catch (...) {}
    return nullptr;
}
#endif

// Check whether an Intel Level Zero NEO compute-runtime device is at least NEO 26.44.40734.8
// (the first verified release where the legacy NEO 26.22 ESIMD IOH WG<=8 lock contention is fixed).
// Fails closed (returns false) on unrecognized driver version formats.
inline bool l0_driver_at_least_neo_26_44(const sycl::device& dev) noexcept {
    constexpr uint32_t kNeo2644Build = 40734u;
#if defined(B70_HAS_L0_BCS_INTEROP)
    try {
        const auto& api = L0FastApi::get();
        if (api.driver_props && dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
            auto ze_drv = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev.get_platform());
            ze_driver_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
            if (api.driver_props(ze_drv, &props) == ZE_RESULT_SUCCESS && props.driverVersion != 0) {
                const uint32_t maj = (props.driverVersion >> 24) & 0xFFu;
                const uint32_t min = (props.driverVersion >> 16) & 0xFFu;
                const uint32_t bld = props.driverVersion & 0xFFFFu;
                // Intel NEO Level Zero packed version: (1, 3, build) — e.g. 26.22 = (1,3,38646), 26.44 = (1,3,40734).
                if (maj == 1u) return (min > 3u) || (min == 3u && bld >= kNeo2644Build);
                return (maj >= 2u && maj <= 10u);
            }
        }
    } catch (...) {}
#endif
    try {
        const std::string dv = dev.get_info<sycl::info::device::driver_version>();
        unsigned int a = 0, b = 0, c = 0;
        if (std::sscanf(dv.c_str(), "%u.%u.%u", &a, &b, &c) == 3) {
            if (a == 1u) return c >= kNeo2644Build;                      // L0-style "1.18.40734+8" vs "1.15.38646+7"
            if (a >= 24u && a <= 99u) return (a > 26u) || (a == 26u && b >= 44u); // Calendar-style "26.44.40734"
        }
    } catch (...) {}
    return false;
}

} // namespace b70
#endif // !B70_SHARED_HOST_ONLY && !B70_DEVICE_VRAM_CAP_ONLY
