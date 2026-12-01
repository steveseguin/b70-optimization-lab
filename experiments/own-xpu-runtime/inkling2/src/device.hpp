// device.hpp: one B70 card for the Inkling-2 engine. One SYCL context for this card only (a shared context spills
// card memory into host RAM on xe), one in-order queue. Weights go into arenas of at most ARENA bytes and are
// uploaded in PIECE-sized copies from a plain (not pinned) host buffer: single copies of 512 MiB or more read the
// runtime's temporary host mapping and faulted on these cards (lab note gpu-fault-20260916).
#pragma once
#include <filesystem>
#include <fstream>
#include <functional>
#include "gguf.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <sycl/sycl.hpp>
#include <thread>
#include <algorithm>
#include <map>
#include <tuple>
#include <unistd.h>
#include <vector>
#ifndef INK_WIDE_MULTI
#include <limits>
#endif
#ifdef INK_WIDE_MULTI
#include <exception>
#include <mutex>
#endif

namespace ink {

// per-label GPU time of the launches of a run (INK_PROF=1); add() is a no-op when off
struct Prof {
    bool on = std::getenv("INK_PROF") && std::atoi(std::getenv("INK_PROF"));
    std::vector<std::pair<std::string, sycl::event>> ev;
    struct Row { double ms = 0; long n = 0; };
    std::map<std::string, Row> rows;
    double busy_ms = 0, span_ms = 0;
    long steps = 0;
    void add(const std::string &label, sycl::event e) { if (on) ev.emplace_back(label, e); }
    void clear() { ev.clear(); }
    // fold the launches since the last collect into the table (after the queue has drained)
    void collect() {
        if (!on || ev.empty()) return;
        uint64_t first = UINT64_MAX, last = 0;
        // INK_PROF_GAPS=<n>: print this collect's n longest idle gaps between launches (with the labels on each side)
        static const int ngaps = std::getenv("INK_PROF_GAPS") ? std::atoi(std::getenv("INK_PROF_GAPS")) : 0;
        // INK_PROF_SEQ=<k>: print the k-th collect's launches in order (label, us, idle before)
        static const long seq = std::getenv("INK_PROF_SEQ") ? std::atol(std::getenv("INK_PROF_SEQ")) : -1;
        std::vector<std::tuple<uint64_t, uint64_t, const std::string *>> tl;
        for (auto &[l, e] : ev) {
            uint64_t a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
            uint64_t b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (b < a) b = a; // a copy that the runtime timed as empty (the writing steps' embedding rows) reports junk
            rows[l].ms += (b - a) * 1e-6; rows[l].n++;
            busy_ms += (b - a) * 1e-6;
            if (b > a) { first = std::min(first, a); last = std::max(last, b); }
            if ((ngaps > 0 || seq == steps) && b > a) tl.emplace_back(a, b, &l);
        }
        if (seq == steps && !tl.empty()) {
            std::sort(tl.begin(), tl.end());
            uint64_t end = std::get<0>(tl[0]);
            for (auto &[a, b, l] : tl) {
                std::fprintf(stderr, "[seq] %-24s %9.2f us  idle %7.2f\n", l->c_str(), (b - a) * 1e-3, a > end ? (a - end) * 1e-3 : 0.0);
                end = std::max(end, b);
            }
        }
        if (ngaps > 0 && tl.size() > 1) {
            std::sort(tl.begin(), tl.end());
            std::vector<std::tuple<double, size_t>> gaps; // (us, index of the launch after the gap)
            uint64_t end = std::get<1>(tl[0]);
            double total = 0;
            for (size_t i = 1; i < tl.size(); ++i) {
                const uint64_t a = std::get<0>(tl[i]);
                if (a > end) { gaps.emplace_back((a - end) * 1e-3, i); total += (a - end) * 1e-3; }
                end = std::max(end, std::get<1>(tl[i]));
            }
            std::sort(gaps.begin(), gaps.end(), [](auto &x, auto &y) { return std::get<0>(x) > std::get<0>(y); });
            std::fprintf(stderr, "[gaps] %zu launches, %zu gaps, %.1f us idle in all\n", tl.size(), gaps.size(), total);
            for (int k = 0; k < ngaps && k < (int)gaps.size(); ++k) {
                const size_t i = std::get<1>(gaps[k]);
                std::fprintf(stderr, "[gaps] %10.1f us  #%zu  %s -> %s\n", std::get<0>(gaps[k]), i,
                             std::get<2>(tl[i - 1])->c_str(), std::get<2>(tl[i])->c_str());
            }
        }
        span_ms += (last - first) * 1e-6;
        steps++;
        ev.clear();
    }
    void report(FILE *f) const {
        if (!steps) return;
        std::vector<std::pair<std::string, Row>> v(rows.begin(), rows.end());
        std::sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.second.ms > b.second.ms; });
        long launches = 0;
        for (auto &r : v) launches += r.second.n;
        std::fprintf(f, "[prof] %ld steps: span %.3f ms/step, kernels busy %.3f ms/step, %.1f launches/step\n", steps,
                     span_ms / steps, busy_ms / steps, (double)launches / steps);
        for (auto &[l, r] : v)
            std::fprintf(f, "[prof] %-28s %8.3f ms/step %6.1f launches/step %8.2f us each\n", l.c_str(), r.ms / steps,
                         (double)r.n / steps, 1e3 * r.ms / r.n);
    }
};

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the Level Zero GPUs only (the OpenCL backend lists the same cards a second time)
inline std::vector<sycl::device> cards() {
    std::vector<sycl::device> v;
    for (auto &d : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) v.push_back(d);
    return v;
}

struct Device {
    sycl::device dev;
    sycl::context ctx;
#ifdef INK_WIDE_MULTI
    // Declared before q so these members outlive queue destruction as well as the explicit destructor drain.
    std::mutex async_mutex;
    std::exception_ptr async_error;
    // Consume the first latched asynchronous error. Recovery must call this after wait_and_throw(), which can itself
    // trigger the handler, on both devices before either queue can be considered cleanly drained.
    std::exception_ptr take_async_error() {
        std::lock_guard<std::mutex> lock(async_mutex);
        std::exception_ptr error = async_error;
        async_error = {};
        return error;
    }
    void rethrow_async_error() {
        if (std::exception_ptr error = take_async_error()) std::rethrow_exception(error);
    }
#endif
    sycl::queue q;
    int index = -1;
    std::string pci;
    std::vector<void *> owned;
    std::vector<size_t> owned_bytes; // the size of each owned allocation
    std::map<uintptr_t, size_t> owned_spans; // live (base -> byte_size) index for O(log N) owned_rem()
    size_t allocated = 0;            // bytes in use (alloc minus release)

    explicit Device(int idx) : index(idx) {
        auto all = cards();
        if (idx < 0 || idx >= (int)all.size())
            throw std::runtime_error("device: card " + std::to_string(idx) + " not found (" + std::to_string(all.size()) + " GPUs)");
        dev = all[idx];
        ctx = sycl::context(dev);
        // INK_PROF=1: kernel timestamps for the profiler (the queue stays in order)
#ifdef INK_WIDE_MULTI
        const bool profile = std::getenv("INK_PROF") && std::atoi(std::getenv("INK_PROF"));
        // Only the opted-in decode pipeline changes queue error handling. The handler retains the first asynchronous
        // error until the coordinator's throwing completion fences can join it to the original cohort failure.
        if (std::getenv("INK_SPLIT_PIPE") && std::string(std::getenv("INK_SPLIT_PIPE")) == "1") {
            auto handler = [this](sycl::exception_list errors) {
                std::lock_guard<std::mutex> lock(async_mutex);
                for (const auto &error : errors) if (!async_error) async_error = error;
            };
            if (profile)
                q = sycl::queue(ctx, dev, handler, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
            else
                q = sycl::queue(ctx, dev, handler, sycl::property_list{sycl::property::queue::in_order{}});
        } else if (profile)
            q = sycl::queue(ctx, dev, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        else
            q = sycl::queue(ctx, dev, sycl::property::queue::in_order{});
#else
        if (std::getenv("INK_PROF") && std::atoi(std::getenv("INK_PROF")))
            q = sycl::queue(ctx, dev, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        else
            q = sycl::queue(ctx, dev, sycl::property::queue::in_order{});
#endif
        if (dev.has(sycl::aspect::ext_intel_pci_address)) pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    }
    // the queue drained before its memory is freed (an exception can leave work queued), then 20 ms before the process
    // goes on (and ends): other B70 projects saw copy-engine resets when a process exited within ~2 ms of its last copy
    // (0 of 15 with a 20 ms wait; notes/2026-11-25-ideas-from-recent-b70-repos.md, pick 1)
    ~Device() {
        try { q.wait(); } catch (...) {}
        for (void *p : owned) sycl::free(p, ctx);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;

    std::string name() const { return dev.get_info<sycl::info::device::name>(); }
    size_t total_mem() const { return dev.get_info<sycl::info::device::global_mem_size>(); }
    // the card's energy counter in joules (hwmon energy1_input of its PCI device, read-only), -1 if there is none. Under
    // the card's power limit (~275 W, clock 2.3-2.8 GHz) a long run's speed follows energy per result, not stalls
    double energy_j() const {
        static const std::string path = [this] {
            if (!dev.has(sycl::aspect::ext_intel_pci_address)) return std::string();
            const std::string dir = "/sys/bus/pci/devices/" + dev.get_info<sycl::ext::intel::info::device::pci_address>() + "/hwmon";
            std::error_code ec;
            for (const auto &e : std::filesystem::directory_iterator(dir, ec))
                if (std::filesystem::exists(e.path() / "energy1_input")) return (e.path() / "energy1_input").string();
            return std::string();
        }();
        if (path.empty()) return -1.0;
        std::ifstream f(path);
        unsigned long long uj = 0;
        return (f >> uj) ? (double)uj * 1e-6 : -1.0;
    }
    // Distinguishes a real measured 0 free bytes (returns true, out = 0) from unavailable/unsupported query (returns false).
    bool free_mem_opt(size_t &out) const {
        try {
            if (!dev.has(sycl::aspect::ext_intel_free_memory)) return false;
            out = dev.get_info<sycl::ext::intel::info::device::free_memory>();
            return true;
        } catch (...) {
            return false;
        }
    }
    // free card memory; needs ZES_ENABLE_SYSMAN=1, else returns 0
    size_t free_mem() const {
        size_t out = 0;
        return free_mem_opt(out) ? out : 0;
    }

    // xe does not fail an allocation past the card's memory: it moves memory out to host RAM. alloc() refuses to go
    // past the card's size minus INK_MEM_RESERVE_MB (default 512; was 1024) instead. The runtime itself holds ~0.26 GiB
    // beside our allocations (driver free memory at the end of runs from 3K to 515K positions, with and without the
    // drafter), so 512 MiB leaves ~0.25 GiB untouched (515K needle prompt: 0.50 GiB free at the end)
    size_t limit() const {
        static const size_t reserve = (size_t)(std::getenv("INK_MEM_RESERVE_MB") ? std::atol(std::getenv("INK_MEM_RESERVE_MB")) : 512) << 20;
        return total_mem() > reserve ? total_mem() - reserve : 0;
    }
    // hold: bytes alloc() keeps free as well while something is sized to what fits (ink_run: the drafter's room while
    // the engine tries a step size above 512); limit() (the engine's score-row sizing) does not count it
    size_t hold = 0;
    // the allocations made since mark() (the number of owned allocations then), freed newest first
    size_t mark() const { return owned.size(); }
    void release_to(size_t m) {
        while (owned.size() > m) release(owned.back());
    }
    template <class T = uint8_t> T *alloc(size_t count) {
        size_t bytes = count * sizeof(T);
        const size_t limit = this->limit();
        if (allocated + bytes + hold > limit)
            throw std::runtime_error("device: " + std::to_string(bytes >> 20) + " MiB more would pass the card's memory (" +
                                     std::to_string(allocated >> 20) + " MiB in use, limit " + std::to_string(limit >> 20) +
                                     " MiB" + (hold ? ", " + std::to_string(hold >> 20) + " MiB held" : std::string()) + ")");
        owned.reserve(owned.size() + 1);
        owned_bytes.reserve(owned_bytes.size() + 1);
        void *p = sycl::malloc_device(bytes ? bytes : 1, dev, ctx);
        if (!p) throw std::runtime_error("device: allocation of " + std::to_string(bytes) + " bytes failed");
        static const long log_mib = std::getenv("INK_MEM_LOG") ? std::atol(std::getenv("INK_MEM_LOG")) : -1; // allocations >= this many MiB
        if (log_mib >= 0 && (long)(bytes >> 20) >= log_mib)
            std::fprintf(stderr, "[mem] %8.1f MiB  (in use %8.1f MiB)\n", bytes / 1048576.0, (allocated + bytes) / 1048576.0);
        try {
            if (bytes > 0) owned_spans[reinterpret_cast<uintptr_t>(p)] = bytes;
        } catch (...) {
            sycl::free(p, ctx);
            throw;
        }
        owned.push_back(p);
        owned_bytes.push_back(bytes);
        allocated += bytes;
        return (T *)p;
    }
    template <class T = uint8_t> T *alloc_aligned(size_t align, size_t count) {
        if (!align || (align & (align - 1))) throw std::runtime_error("device: invalid alignment");
        if (count && sizeof(T) > SIZE_MAX / count) throw std::runtime_error("device: allocation byte overflow");
        size_t bytes = count * sizeof(T);
        const size_t limit = this->limit();
        if (allocated + bytes + hold > limit)
            throw std::runtime_error("device: " + std::to_string(bytes >> 20) + " MiB more would pass the card's memory (" +
                                     std::to_string(allocated >> 20) + " MiB in use, limit " + std::to_string(limit >> 20) +
                                     " MiB" + (hold ? ", " + std::to_string(hold >> 20) + " MiB held" : std::string()) + ")");
        owned.reserve(owned.size() + 1);
        owned_bytes.reserve(owned_bytes.size() + 1);
        void *p = sycl::aligned_alloc_device(align, bytes ? bytes : 1, dev, ctx);
        if (!p) throw std::runtime_error("device: aligned allocation of " + std::to_string(bytes) + " bytes failed");
        static const long log_mib = std::getenv("INK_MEM_LOG") ? std::atol(std::getenv("INK_MEM_LOG")) : -1;
        if (log_mib >= 0 && (long)(bytes >> 20) >= log_mib)
            std::fprintf(stderr, "[mem] %8.1f MiB  (in use %8.1f MiB)\n", bytes / 1048576.0, (allocated + bytes) / 1048576.0);
        try {
            if (bytes > 0) owned_spans[reinterpret_cast<uintptr_t>(p)] = bytes;
        } catch (...) {
            sycl::free(p, ctx);
            throw;
        }
        owned.push_back(p);
        owned_bytes.push_back(bytes);
        allocated += bytes;
        return (T *)p;
    }
    // O(log N) live remaining extent from p inside any active owned allocation (always consistent across alloc/release/snapshots)
    size_t owned_rem(const void *p) const {
        if (!p || owned_spans.empty()) return 0;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        auto it = owned_spans.upper_bound(addr);
        if (it == owned_spans.begin()) return 0;
        --it;
        const uintptr_t lo = it->first;
        const size_t nb = it->second;
        return (addr >= lo && addr - lo < nb) ? (nb - (addr - lo)) : 0;
    }
    // free one allocation made by alloc()
    void release(void *p) {
        auto it = std::find(owned.begin(), owned.end(), p);
        if (it == owned.end()) throw std::runtime_error("device: release of a pointer it does not own");
        sycl::free(p, ctx);
        owned_spans.erase(reinterpret_cast<uintptr_t>(p));
        allocated -= owned_bytes[it - owned.begin()];
        owned_bytes.erase(owned_bytes.begin() + (it - owned.begin()));
        owned.erase(it);
    }
    template <class T> T *alloc_zero(size_t count) {
        T *p = alloc<T>(count);
        q.memset(p, 0, count * sizeof(T)).wait();
        return p;
    }
    template <class T> void put(T *dst, const T *src, size_t count) { q.memcpy(dst, src, count * sizeof(T)).wait(); }
#ifndef INK_WIDE_MULTI
    // Optional latching async-error checker wired before GPU setup (e.g. INK_TP2); checked on every Device::get() / readback fence.
    std::function<void()> async_check;
    void check_async() const { if (async_check) async_check(); }
#endif
    template <class T> void get(T *dst, const T *src, size_t count) {
#ifndef INK_WIDE_MULTI
        if (async_check) {
            q.memcpy(dst, src, count * sizeof(T)).wait_and_throw();
            check_async();
            return;
        }
#endif
        q.memcpy(dst, src, count * sizeof(T)).wait();
    }
};

#ifndef INK_WIDE_MULTI
struct TensorSlice {
    uint64_t byte_off = 0;      // byte offset within tensor's file payload (contiguous mode)
    uint64_t byte_len = 0;      // byte length to read (> 0 when sliced; == desc.bytes)
    bool strided = false;       // true for 2D/3D strided-sliced tensors (e.g. Q8_0 attn_output or n_ff-split MoE)
    uint64_t nrows = 0;         // row count when strided
    uint64_t src_row_bytes = 0; // source file bytes per row when strided
    uint64_t col_byte_off = 0;  // per-row byte offset when strided
    uint64_t dst_row_bytes = 0; // per-row byte length to copy when strided
    Tensor desc{};              // sliced descriptor (desc.bytes == byte_len)
};
using SliceFn = std::function<bool(const Tensor &, TensorSlice &)>;
#endif

// Weights on the card: every tensor of the GGUF in arenas, at 256-byte aligned offsets.
struct Weights {
    static constexpr size_t ARENA = (size_t)1 << 30;  // bytes per arena allocation
    static constexpr size_t PIECE = (size_t)32 << 20; // bytes per host-to-card copy
    std::map<std::string, uint8_t *> ptr;
#ifndef INK_WIDE_MULTI
    std::map<std::string, Tensor> sliced_desc; // stable Tensor descriptors for sliced TP=2 uploads
    const Tensor &desc_of(const Tensor &t) const {
        auto it = sliced_desc.find(t.name);
        return it != sliced_desc.end() ? it->second : t;
    }
    struct CopyItem {
        uint64_t file_off = 0;
        uint64_t bytes = 0;
        uint8_t *dst = nullptr;
    };
    struct StridedCopyItem {
        uint64_t file_off = 0;
        uint64_t nrows = 0;
        uint64_t src_row_bytes = 0;
        uint64_t col_byte_off = 0;
        uint64_t dst_row_bytes = 0;
        uint8_t *dst = nullptr;
    };
#endif
    size_t bytes = 0;
    double seconds = 0;

    // skip: tensors left in the file (their card layout is made elsewhere from fetch(), e.g. planarize's decode copies)
#ifndef INK_WIDE_MULTI
    void upload(Device &d, const GGUF &g, bool verbose = true, const std::function<bool(const Tensor &)> &skip = {},
                const SliceFn &slice_fn = {}) {
#else
    void upload(Device &d, const GGUF &g, bool verbose = true, const std::function<bool(const Tensor &)> &skip = {}) {
#endif
        double t0 = now_s();
        // place tensors into arenas in file order
#ifndef INK_WIDE_MULTI
        struct Slot {
            const Tensor *t;
            uint64_t byte_off, byte_len;
            bool strided;
            uint64_t nrows, src_row_bytes, col_byte_off, dst_row_bytes;
            size_t arena, off;
        };
#else
        struct Slot { const Tensor *t; size_t arena, off; };
#endif
        std::vector<Slot> slots;
        std::vector<size_t> arena_sz;
        size_t nskip = 0, skipped = 0;
        for (auto &t : g.tensors) {
            if (skip && skip(t)) { ++nskip; skipped += t.bytes; continue; }
#ifndef INK_WIDE_MULTI
            uint64_t boff = 0, blen = t.bytes;
            bool strided = false;
            uint64_t nrows = 0, src_rb = 0, col_off = 0, dst_rb = 0;
            if (slice_fn) {
                TensorSlice sl{};
                if (slice_fn(t, sl)) {
                    auto mul64 = [](uint64_t a, uint64_t b, uint64_t &r) noexcept -> bool {
                        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
                        r = a * b;
                        return true;
                    };
                    if (sl.strided) {
                        uint64_t src_tot = 0, dst_tot = 0;
                        if (sl.nrows == 0 || sl.src_row_bytes == 0 || sl.dst_row_bytes == 0 ||
                            sl.col_byte_off > sl.src_row_bytes || sl.dst_row_bytes > sl.src_row_bytes - sl.col_byte_off ||
                            !mul64(sl.nrows, sl.src_row_bytes, src_tot) || src_tot != t.bytes ||
                            !mul64(sl.nrows, sl.dst_row_bytes, dst_tot) || dst_tot != sl.byte_len ||
                            sl.desc.bytes != sl.byte_len)
                            throw std::runtime_error("weights: invalid strided TensorSlice for " + t.name);
                        strided = true;
                        nrows = sl.nrows; src_rb = sl.src_row_bytes;
                        col_off = sl.col_byte_off; dst_rb = sl.dst_row_bytes;
                        boff = 0; blen = sl.byte_len;
                    } else {
                        if (sl.byte_len == 0 || sl.byte_off > t.bytes || sl.byte_len > t.bytes - sl.byte_off ||
                            sl.desc.bytes != sl.byte_len)
                            throw std::runtime_error("weights: invalid TensorSlice for " + t.name);
                        boff = sl.byte_off;
                        blen = sl.byte_len;
                    }
                    sliced_desc[t.name] = sl.desc;
                }
            }
            if (blen > std::numeric_limits<size_t>::max() - 255u)
                throw std::runtime_error("weights: tensor size overflow: " + t.name);
            size_t padded = ((size_t)blen + 255) & ~(size_t)255;
            if (padded > ARENA) throw std::runtime_error("weights: tensor larger than an arena: " + t.name);
            if (arena_sz.empty() || arena_sz.back() + padded > ARENA) arena_sz.push_back(0);
            slots.push_back({&t, boff, blen, strided, nrows, src_rb, col_off, dst_rb, arena_sz.size() - 1, arena_sz.back()});
#else
            size_t padded = (t.bytes + 255) & ~(size_t)255;
            if (padded > ARENA) throw std::runtime_error("weights: tensor larger than an arena: " + t.name);
            if (arena_sz.empty() || arena_sz.back() + padded > ARENA) arena_sz.push_back(0);
            slots.push_back({&t, arena_sz.size() - 1, arena_sz.back()});
#endif
            arena_sz.back() += padded;
        }
        std::vector<uint8_t *> arenas;
        for (size_t s : arena_sz) arenas.push_back(d.alloc<uint8_t>(s));
#ifndef INK_WIDE_MULTI
        if (slice_fn) {
            std::vector<CopyItem> list;
            std::vector<StridedCopyItem> slist;
            list.reserve(slots.size());
            for (auto &s : slots) {
                if (g.data_off > std::numeric_limits<uint64_t>::max() - s.t->off ||
                    g.data_off + s.t->off > std::numeric_limits<uint64_t>::max() - s.byte_off)
                    throw std::runtime_error("weights: file offset overflow: " + s.t->name);
                if (s.strided) {
                    slist.push_back({g.data_off + s.t->off, s.nrows, s.src_row_bytes, s.col_byte_off, s.dst_row_bytes,
                                     arenas[s.arena] + s.off});
                } else {
                    list.push_back({g.data_off + s.t->off + s.byte_off, s.byte_len, arenas[s.arena] + s.off});
                }
            }
            if (!list.empty()) copy_items(d, g, list);
            if (!slist.empty()) copy_strided_items(d, g, slist);
        } else {
            std::vector<std::pair<const Tensor *, uint8_t *>> list;
            for (auto &s : slots) list.push_back({s.t, arenas[s.arena] + s.off});
            copy_in(d, g, list);
        }
#else
        std::vector<std::pair<const Tensor *, uint8_t *>> list;
        for (auto &s : slots) list.push_back({s.t, arenas[s.arena] + s.off});
        copy_in(d, g, list);
#endif
        for (auto &s : slots) ptr[s.t->name] = arenas[s.arena] + s.off;
        seconds = now_s() - t0;
        if (verbose)
            std::fprintf(stderr, "[ink] uploaded %zu tensors, %.2f GB in %zu arenas, %.1f s (%.2f GB/s)%s\n", slots.size(),
                         bytes / 1e9, arenas.size(), seconds, bytes / 1e9 / seconds,
                         nskip ? (", " + std::to_string(nskip) + " tensors (" + std::to_string(skipped / 1000000) +
                                  " MB) left for their own layout").c_str() : "");
    }
    // one tensor's file bytes to dst on the card (waits)
    void fetch(Device &d, const GGUF &g, const Tensor &t, uint8_t *dst) { copy_in(d, g, {{&t, dst}}); }
#ifndef INK_WIDE_MULTI
    void fetch_slice(Device &d, const GGUF &g, const Tensor &t, uint64_t byte_off, uint64_t byte_len, uint8_t *dst) {
        if (byte_len == 0 || byte_off > t.bytes || byte_len > t.bytes - byte_off ||
            g.data_off > std::numeric_limits<uint64_t>::max() - t.off ||
            g.data_off + t.off > std::numeric_limits<uint64_t>::max() - byte_off)
            throw std::runtime_error("weights: fetch_slice out of bounds for " + t.name);
        copy_items(d, g, {{g.data_off + t.off + byte_off, byte_len, dst}});
    }
    void fetch_strided_slice(Device &d, const GGUF &g, const Tensor &t, const TensorSlice &sl, uint8_t *dst) {
        auto mul64 = [](uint64_t a, uint64_t b, uint64_t &r) noexcept -> bool {
            if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
            r = a * b;
            return true;
        };
        uint64_t src_tot = 0, dst_tot = 0;
        if (!sl.strided || !dst || sl.nrows == 0 || sl.src_row_bytes == 0 || sl.dst_row_bytes == 0 ||
            sl.col_byte_off > sl.src_row_bytes || sl.dst_row_bytes > sl.src_row_bytes - sl.col_byte_off ||
            !mul64(sl.nrows, sl.src_row_bytes, src_tot) || src_tot != t.bytes ||
            !mul64(sl.nrows, sl.dst_row_bytes, dst_tot) || dst_tot != sl.byte_len ||
            sl.desc.bytes != sl.byte_len ||
            g.data_off > std::numeric_limits<uint64_t>::max() - t.off ||
            g.data_off + t.off > std::numeric_limits<uint64_t>::max() - src_tot)
            throw std::runtime_error("weights: fetch_strided_slice out of bounds for " + t.name);
        copy_strided_items(d, g, {{g.data_off + t.off, sl.nrows, sl.src_row_bytes, sl.col_byte_off, sl.dst_row_bytes, dst}});
    }
    void copy_items(Device &d, const GGUF &g, const std::vector<CopyItem> &list) {
        uint8_t *stage[2] = {(uint8_t *)aligned_alloc(4096, PIECE + 8192), (uint8_t *)aligned_alloc(4096, PIECE + 8192)};
        if (!stage[0] || !stage[1]) {
            free(stage[0]); free(stage[1]);
            throw std::runtime_error("weights: staging allocation failed");
        }
        int dfd = ::open(g.path.c_str(), O_RDONLY | O_DIRECT);
        sycl::event pending[2];
        int cur = 0;
        try {
            for (const auto &it : list) {
                const uint64_t fbase = it.file_off;
                for (uint64_t done = 0; done < it.bytes;) {
                    size_t n = (size_t)std::min<uint64_t>(PIECE, it.bytes - done);
                    pending[cur].wait();
                    uint64_t fo = fbase + done, a0 = fo & ~(uint64_t)4095;
                    size_t lead = (size_t)(fo - a0), want = (lead + n + 4095) & ~(size_t)4095;
                    bool ok = false;
                    if (dfd >= 0) {
                        ssize_t got = ::pread(dfd, stage[cur], want, (off_t)a0);
                        ok = got >= (ssize_t)(lead + n);
                    }
                    if (!ok) { g.read_at(stage[cur], n, fo); lead = 0; }
                    pending[cur] = d.q.memcpy(it.dst + done, stage[cur] + lead, n);
                    done += n;
                    bytes += n;
                    cur ^= 1;
                }
            }
            pending[0].wait_and_throw();
            pending[1].wait_and_throw();
            d.check_async();
        } catch (...) {
            try { pending[0].wait(); } catch (...) {}
            try { pending[1].wait(); } catch (...) {}
            if (dfd >= 0) ::close(dfd);
            free(stage[0]); free(stage[1]);
            throw;
        }
        if (dfd >= 0) ::close(dfd);
        free(stage[0]); free(stage[1]);
    }
    void copy_strided_items(Device &d, const GGUF &g, const std::vector<StridedCopyItem> &list) {
        // Win #55D: Double-buffered async H2D strided loader (100% main-thread, ZERO mmap, ZERO ephemeral SYCL threads).
        //   - Fast Path A (dst_row_bytes >= 64 KiB, hits all 24 gate_up MoE tensors = 67% of MoE bytes):
        //       Direct sub-row pread of ONLY [col_byte_off, +dst_row_bytes) into stage[cur], eliminating (1 - 1/tp_world)
        //       redundant disk reads AND the CPU raw->packed memcpy, overlapped with pending[cur^1] async H2D.
        //   - Fast Path B (dst_row_bytes < 64 KiB, hits all 24 down MoE tensors + attn_output):
        //       Chunked <= PIECE (32 MiB) pread + row-pack into stage[cur], overlapped with pending[cur^1] async H2D.
        static constexpr uint64_t DIRECT_MIN_ROW = 65536u;
        std::vector<uint8_t> raw;
        std::vector<uint8_t> stage[2];
        sycl::event pending[2];
        struct DrainGuard {
            sycl::event (&ev)[2];
            bool armed = true;
            ~DrainGuard() {
                if (!armed) return;
                try { ev[0].wait(); } catch (...) {}
                try { ev[1].wait(); } catch (...) {}
            }
        } guard{pending, true};

        int cur = 0;
        for (const auto &it : list) {
            if (!it.dst || it.nrows == 0 || it.src_row_bytes == 0 || it.dst_row_bytes == 0 ||
                it.col_byte_off > it.src_row_bytes || it.dst_row_bytes > it.src_row_bytes - it.col_byte_off ||
                it.nrows > std::numeric_limits<size_t>::max() / it.src_row_bytes ||
                it.nrows > std::numeric_limits<size_t>::max() / it.dst_row_bytes)
                throw std::runtime_error("weights: invalid strided copy geometry");
            const uint64_t src_tot = it.nrows * it.src_row_bytes;
            if (it.file_off > std::numeric_limits<uint64_t>::max() - src_tot)
                throw std::runtime_error("weights: strided copy file offset overflow");

            if (it.dst_row_bytes >= DIRECT_MIN_ROW) {
                const uint64_t chunk_rows =
                    std::max<uint64_t>(1u, std::min<uint64_t>(it.nrows, (uint64_t)PIECE / it.dst_row_bytes));
                const bool full_row = (it.dst_row_bytes == it.src_row_bytes);
                for (uint64_t r0 = 0; r0 < it.nrows; r0 += chunk_rows) {
                    const uint64_t nr = std::min<uint64_t>(chunk_rows, it.nrows - r0);
                    const size_t dst_b = (size_t)(nr * it.dst_row_bytes);
                    pending[cur].wait_and_throw();
                    if (stage[cur].size() < dst_b) stage[cur].resize(dst_b);
                    if (full_row) {
                        g.read_at(stage[cur].data(), dst_b, it.file_off + r0 * it.src_row_bytes);
                    } else {
                        for (uint64_t r = 0; r < nr; ++r) {
                            g.read_at(stage[cur].data() + (size_t)(r * it.dst_row_bytes),
                                      (size_t)it.dst_row_bytes,
                                      it.file_off + (r0 + r) * it.src_row_bytes + it.col_byte_off);
                        }
                    }
                    pending[cur] = d.q.memcpy(it.dst + (size_t)(r0 * it.dst_row_bytes), stage[cur].data(), dst_b);
                    bytes += dst_b;
                    cur ^= 1;
                }
            } else {
                const uint64_t chunk_rows =
                    std::max<uint64_t>(1u, std::min<uint64_t>(it.nrows, (uint64_t)PIECE / it.src_row_bytes));
                const size_t raw_need = (size_t)(chunk_rows * it.src_row_bytes);
                if (raw.size() < raw_need) raw.resize(raw_need);
                for (uint64_t r0 = 0; r0 < it.nrows; r0 += chunk_rows) {
                    const uint64_t nr = std::min<uint64_t>(chunk_rows, it.nrows - r0);
                    const size_t src_b = (size_t)(nr * it.src_row_bytes);
                    const size_t dst_b = (size_t)(nr * it.dst_row_bytes);
                    g.read_at(raw.data(), src_b, it.file_off + r0 * it.src_row_bytes);
                    pending[cur].wait_and_throw();
                    if (stage[cur].size() < dst_b) stage[cur].resize(dst_b);
                    for (uint64_t r = 0; r < nr; ++r) {
                        std::memcpy(stage[cur].data() + (size_t)(r * it.dst_row_bytes),
                                    raw.data() + (size_t)(r * it.src_row_bytes + it.col_byte_off),
                                    (size_t)it.dst_row_bytes);
                    }
                    pending[cur] = d.q.memcpy(it.dst + (size_t)(r0 * it.dst_row_bytes), stage[cur].data(), dst_b);
                    bytes += dst_b;
                    cur ^= 1;
                }
            }
        }
        pending[0].wait_and_throw();
        pending[1].wait_and_throw();
        guard.armed = false;
        d.check_async();
    }
#endif
    // file bytes of each tensor to its card address: two staging buffers so a read overlaps the previous copy
    void copy_in(Device &d, const GGUF &g, const std::vector<std::pair<const Tensor *, uint8_t *>> &list) {
        uint8_t *stage[2] = {(uint8_t *)aligned_alloc(4096, PIECE + 8192), (uint8_t *)aligned_alloc(4096, PIECE + 8192)};
        if (!stage[0] || !stage[1]) throw std::runtime_error("weights: staging allocation failed");
        int dfd = ::open(g.path.c_str(), O_RDONLY | O_DIRECT); // bulk reads bypass the page cache when possible
        sycl::event pending[2];
        int cur = 0;
        for (auto &[t, dst] : list) {
            uint64_t fbase = g.data_off + t->off;
            for (size_t done = 0; done < t->bytes;) {
                size_t n = std::min(PIECE, (size_t)t->bytes - done);
                pending[cur].wait(); // the buffer we are about to fill is free again
                uint64_t fo = fbase + done, a0 = fo & ~(uint64_t)4095;
                size_t lead = (size_t)(fo - a0), want = (lead + n + 4095) & ~(size_t)4095;
                bool ok = false;
                if (dfd >= 0) {
                    ssize_t got = ::pread(dfd, stage[cur], want, (off_t)a0);
                    ok = got >= (ssize_t)(lead + n);
                }
                if (!ok) { g.read_at(stage[cur], n, fo); lead = 0; }
                pending[cur] = d.q.memcpy(dst + done, stage[cur] + lead, n);
                done += n;
                bytes += n;
                cur ^= 1;
            }
        }
        pending[0].wait();
        pending[1].wait();
        if (dfd >= 0) ::close(dfd);
        free(stage[0]);
        free(stage[1]);
    }
    uint8_t *operator[](const std::string &n) const {
        auto it = ptr.find(n);
        if (it == ptr.end()) throw std::runtime_error("weights: not on the card: " + n);
        return it->second;
    }
    bool has(const std::string &n) const { return ptr.count(n) != 0; }
};

} // namespace ink
