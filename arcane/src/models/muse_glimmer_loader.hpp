#pragma once
// Cold-startup asynchronous pinned double-buffered weight loader for Muse Glimmer.
//
// Pure-CPU helpers (parse_fast_load, CpuWorkerPool, pread_parallel, split_rows_fast,
// split_rows_parallel, chunk planners) compile with plain host g++ and zero SYCL when
// B70_SHARED_HOST_ONLY is defined (or <sycl/sycl.hpp> is unavailable).
// SYCL FastLoader (2x 32 MiB malloc_host staging, 8-thread persistent pool, per-slot events)
// is compiled only for BMG SYCL builds and lives only for the constructor's load scope:
// 0 B steady-state VRAM, 0 B steady-state pinned host RAM, 0 GPU kernels, byte-exact layout.

#include "platform.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace b70::muse {

namespace loader_detail {
template <class F>
void pool_task_thunk(void* p, size_t i) { (*static_cast<F*>(p))(i); }
} // namespace loader_detail

inline constexpr size_t kFastLoadStageBytes = size_t(32) << 20;

// B70_MUSE_FAST_LOAD = auto | 1 | 0 (empty, "auto" or unrecognized -> default_on; default_on=true on BMG).
inline bool parse_fast_load(const char* value, bool default_on = true) noexcept {
    if (!value) return default_on;
    std::string_view s(value);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
    if (s.empty() || s == "auto") return default_on;
    if (s == "1" || s == "true" || s == "on") return true;
    if (s == "0" || s == "false" || s == "off") return false;
    return default_on;
}

inline bool parse_fast_load_env(bool default_on = true) noexcept {
    return parse_fast_load(std::getenv("B70_MUSE_FAST_LOAD"), default_on);
}

inline unsigned default_load_workers() noexcept {
    return std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
}

// Persistent CPU worker pool. Each worker observes each dispatched generation once; the
// calling thread executes tasks too and waits for every worker to finish before returning.
// Worker (and caller-task) exceptions are captured per task slot and rethrown in task-index
// order once all threads have finished, so buffers are never reused while work is in flight.
class CpuWorkerPool {
public:
    explicit CpuWorkerPool(unsigned workers = default_load_workers()) {
        workers_.reserve(workers);
        try {
            for (unsigned i = 0; i < workers; ++i) {
                workers_.emplace_back([this] { worker_loop(0); });
            }
        } catch (...) {
            // Keep whatever threads already started; join them if none could start and zero remain below.
            if (workers_.empty()) throw;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            nworkers_ = workers_.size();
        }
    }

    CpuWorkerPool(const CpuWorkerPool&) = delete;
    CpuWorkerPool& operator=(const CpuWorkerPool&) = delete;

    ~CpuWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    size_t size() const noexcept { return nworkers_; }

    template <class F>
    void run(size_t ntasks, F&& fn) {
        if (ntasks == 0) return;
        std::lock_guard<std::mutex> serial(run_m_);
        if (nworkers_ == 0) {
            for (size_t i = 0; i < ntasks; ++i) fn(i);
            return;
        }
        using FnT = std::remove_reference_t<F>;
        Thunk const th = &loader_detail::pool_task_thunk<FnT>;
        void* const ctx = static_cast<void*>(std::addressof(fn));
        job_errs_.assign(ntasks, std::exception_ptr{});
        job_next_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(m_);
            done_workers_ = 0;
            job_thunk_ = th;
            job_ctx_ = ctx;
            job_ntasks_ = ntasks;
            ++gen_;
        }
        cv_.notify_all();
        exec_tasks(th, ctx, ntasks);
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [&] { return done_workers_ == nworkers_; });
        job_thunk_ = nullptr;
        job_ctx_ = nullptr;
        lk.unlock();
        for (const auto& ep : job_errs_) {
            if (ep) std::rethrow_exception(ep);
        }
    }

private:
    using Thunk = void (*)(void*, size_t);

    void exec_tasks(Thunk thunk, void* ctx, size_t ntasks) noexcept {
        for (;;) {
            const size_t i = job_next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= ntasks) break;
            try {
                thunk(ctx, i);
            } catch (...) {
                job_errs_[i] = std::current_exception();
            }
        }
    }

    void worker_loop(uint64_t seen_gen) {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || gen_ != seen_gen; });
            if (stop_) return;
            seen_gen = gen_;
            Thunk thunk = job_thunk_;
            void* ctx = job_ctx_;
            const size_t ntasks = job_ntasks_;
            lk.unlock();
            exec_tasks(thunk, ctx, ntasks);
            lk.lock();
            ++done_workers_;
            done_cv_.notify_one();
        }
    }

    mutable std::mutex m_;
    std::mutex run_m_;
    std::condition_variable cv_, done_cv_;
    std::vector<std::thread> workers_;
    size_t nworkers_ = 0;
    bool stop_ = false;
    uint64_t gen_ = 0;
    size_t done_workers_ = 0;
    Thunk job_thunk_ = nullptr;
    void* job_ctx_ = nullptr;
    size_t job_ntasks_ = 0;
    std::atomic<size_t> job_next_{0};
    std::vector<std::exception_ptr> job_errs_;
};

// True when mf exposes a valid POSIX fd suitable for pread().
inline bool can_read_at(const MappedFile* mf) noexcept {
#ifndef _WIN32
    return mf && mf->fd >= 0;
#else
    (void)mf;
    return false;
#endif
}

// True when src[0 .. nbytes) lies inside mf's fd-backed mmap (and fd is still valid).
// Uses integer addresses so pointers into unrelated host allocations never trigger pointer UB.
// Throws std::out_of_range if src begins inside the mapping but extends past its end.
inline bool mapped_file_range_ok(const MappedFile* mf, const uint8_t* src, size_t nbytes) {
    if (!can_read_at(mf) || !mf->data || !src || nbytes == 0) return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(mf->data);
    const uintptr_t p = reinterpret_cast<uintptr_t>(src);
    if (p < base) return false;
    const size_t off = static_cast<size_t>(p - base);
    if (off >= mf->size) return false;
    if (nbytes > mf->size - off)
        throw std::out_of_range("mapped_file_range_ok: span begins inside mapping but exceeds file size");
    return true;
}

// Parallel read into dst from [file_off, file_off + nbytes) of mf via mf->read_at (direct pread,
// zero mmap page faults) when mf != nullptr and mf supports pread(); otherwise parallel memcpy from src.
// Returns only after all worker writes to dst have completed.
inline void pread_parallel(CpuWorkerPool& pool, void* dst, size_t nbytes,
                           const MappedFile* mf, size_t file_off, const uint8_t* src) {
    if (nbytes == 0) return;
    if (!dst) throw std::invalid_argument("pread_parallel: null destination");
    uint8_t* const out = static_cast<uint8_t*>(dst);
    const bool use_pread = can_read_at(mf);
    if (use_pread) {
        if (file_off > mf->size || nbytes > mf->size - file_off)
            throw std::out_of_range("pread_parallel: range exceeds mapped file size");
    } else if (!src) {
        throw std::invalid_argument("pread_parallel: null memcpy source");
    }

    const size_t workers = std::max<size_t>(1, pool.size());
    size_t ntasks = 1;
    if (nbytes >= size_t(512) << 10) {
        ntasks = std::min<size_t>(workers, (nbytes + (size_t(256) << 10) - 1) / (size_t(256) << 10));
        const size_t approx = (nbytes / ntasks + 4095) & ~size_t(4095);
        if (approx) ntasks = std::min(ntasks, (nbytes + approx - 1) / approx);
        ntasks = std::max<size_t>(ntasks, 1);
    }
    pool.run(ntasks, [&](size_t t) {
        const size_t b0 = ((nbytes * t) / ntasks) & ~size_t(4095);
        const size_t b1 = (t + 1 == ntasks) ? nbytes : (((nbytes * (t + 1)) / ntasks) & ~size_t(4095));
        if (b1 <= b0) return;
        const size_t len = b1 - b0;
#ifndef _WIN32
        if (use_pread) {
            mf->read_at(out + b0, len, uint64_t(file_off) + uint64_t(b0));
            return;
        }
#endif
        std::memcpy(out + b0, src + b0, len);
    });
}

// Convenience overload: preads when src lies inside mf, else parallel memcpy from src.
inline void pread_parallel(CpuWorkerPool& pool, void* dst, const uint8_t* src,
                           size_t nbytes, const MappedFile* mf) {
    if (mapped_file_range_ok(mf, src, nbytes)) {
        const size_t file_off = static_cast<size_t>(reinterpret_cast<uintptr_t>(src) -
                                                    reinterpret_cast<uintptr_t>(mf->data));
        pread_parallel(pool, dst, nbytes, mf, file_off, src);
    } else {
        pread_parallel(pool, dst, nbytes, nullptr, 0, src);
    }
}

// Byte-exact Q8_0 rows -> planar [codes][scales] block slices. Vectorized via fixed-size
// 32B/2B copies (compiled to AVX/SSE unaligned loads + contiguous stores, alignment-safe).
inline void split_rows_fast(const uint8_t* raw, size_t rows, int K,
                            uint8_t* codes, uint8_t* scales) noexcept {
    const size_t rb = size_t(K / 32);
    const size_t kbytes = rb * 32, sbytes = rb * 2, rbytes = rb * 34;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* const in = raw + r * rbytes;
        uint8_t* const cd = codes + r * kbytes;
        uint8_t* const sc = scales + r * sbytes;
        size_t b = 0;
        for (; b + 4 <= rb; b += 4) {
            std::memcpy(cd + b * 32, in + b * 34 + 2, 32);
            std::memcpy(cd + (b + 1) * 32, in + (b + 1) * 34 + 2, 32);
            std::memcpy(cd + (b + 2) * 32, in + (b + 2) * 34 + 2, 32);
            std::memcpy(cd + (b + 3) * 32, in + (b + 3) * 34 + 2, 32);
            std::memcpy(sc + b * 2, in + b * 34, 2);
            std::memcpy(sc + (b + 1) * 2, in + (b + 1) * 34, 2);
            std::memcpy(sc + (b + 2) * 2, in + (b + 2) * 34, 2);
            std::memcpy(sc + (b + 3) * 2, in + (b + 3) * 34, 2);
        }
        for (; b < rb; ++b) {
            std::memcpy(cd + b * 32, in + b * 34 + 2, 32);
            std::memcpy(sc + b * 2, in + b * 34, 2);
        }
    }
}

// Parallel row-sliced split_rows_fast; workers join before returning, so disjoint contiguous
// slices of codes/scales are fully written and reusable immediately.
inline void split_rows_parallel(CpuWorkerPool& pool, const uint8_t* raw, size_t rows, int K,
                                uint8_t* codes, uint8_t* scales) {
    if (rows == 0) return;
    if (K <= 0 || K % 32 != 0) throw std::invalid_argument("split_rows_parallel: K must be a positive multiple of 32");
    if (!raw || !codes || !scales) throw std::invalid_argument("split_rows_parallel: null pointer");
    const size_t ntasks = std::min<size_t>(std::max<size_t>(1, pool.size() + 1), std::max<size_t>(1, rows / 4));
    pool.run(ntasks, [&](size_t t) {
        const size_t r0 = (rows * t) / ntasks;
        const size_t r1 = (rows * (t + 1)) / ntasks;
        if (r1 <= r0) return;
        const size_t krow = size_t(K / 32) * 32, srow = size_t(K / 32) * 2, rrow = size_t(K / 32) * 34;
        split_rows_fast(raw + r0 * rrow, r1 - r0, K, codes + r0 * krow, scales + r0 * srow);
    });
}

// Max whole rows per chunk so raw_row_bytes * rows <= max_bytes and packed_row_bytes * rows <= max_bytes.
inline size_t rows_per_chunk(size_t raw_row_bytes, size_t packed_row_bytes, size_t max_bytes = kFastLoadStageBytes) noexcept {
    const size_t lim = std::max(raw_row_bytes, packed_row_bytes);
    if (lim == 0 || max_bytes == 0) return 1;
    return std::max<size_t>(1, max_bytes / lim);
}

// Contiguous [row_start, row_count) chunks covering [0, total_rows). Interior chunks are
// multiples of align_rows (and total_rows must be a multiple of align_rows for the tail to be too).
inline std::vector<std::pair<size_t, size_t>> plan_row_chunks(size_t total_rows, size_t raw_row_bytes,
                                                             size_t max_bytes = kFastLoadStageBytes,
                                                             size_t align_rows = 1) {
    align_rows = std::max<size_t>(1, align_rows);
    const size_t max_any = rows_per_chunk(raw_row_bytes, 0, max_bytes);
    size_t per = (max_any / align_rows) * align_rows;
    if (per == 0) per = align_rows;
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t r = 0; r < total_rows;) {
        size_t n = std::min(per, total_rows - r);
        const size_t aligned_n = (n / align_rows) * align_rows;
        if (aligned_n > 0) n = aligned_n;
        out.emplace_back(r, n);
        r += n;
    }
    return out;
}

// Rows per chunk for Q8_0_P planar chunks (raw row bytes == K + K/16 planar bytes).
inline size_t q8p_rows_per_chunk(int K, size_t max_bytes = kFastLoadStageBytes) noexcept {
    if (K <= 0 || K % 32 != 0) return 1;
    const size_t raw_row = size_t(K / 32) * 34;
    const size_t planar_row = size_t(K) + size_t(K / 16);
    return rows_per_chunk(raw_row, planar_row, max_bytes);
}

// ---- Exceptional DMA ownership & quarantine state machine (issue #667) ----
// Compiled in BOTH host-only CPU builds and BMG SYCL builds so the CPU-only injected
// queue/event/allocation fixture exercises the exact production cleanup & quarantine logic.
struct DmaQuarantine {
    struct Entry {
        void* ptr = nullptr;
        bool is_source = true;
        bool free_failed = false;
    };

    void retain(void* ptr, bool is_source, bool free_failed) noexcept {
        if (!ptr) return;
        try {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& e : entries_) {
                if (e.ptr == ptr && e.is_source == is_source) {
                    e.free_failed = e.free_failed || free_failed;
                    return;
                }
            }
            entries_.push_back(Entry{ptr, is_source, free_failed});
        } catch (...) {}
    }

    template <class T>
    void retain_host_owner(std::shared_ptr<T> owner) noexcept {
        if (!owner) return;
        try {
            std::lock_guard<std::mutex> lk(mu_);
            host_owners_.push_back(std::move(owner));
        } catch (...) {}
    }

    // Attempt to release quarantined entries after completion is established via wait_fn().
    // Removes an entry ONLY when free_fn(ptr, is_source) succeeds without throwing;
    // failed frees remain retained with free_failed=true so ownership is never forgotten.
    template <class WaitFn, class FreeFn>
    size_t try_release(WaitFn&& wait_fn, FreeFn&& free_fn) noexcept {
        try {
            wait_fn();
        } catch (...) {
            return 0;
        }
        std::vector<Entry> pending;
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending.swap(entries_);
            host_owners_.clear();
        }
        size_t freed = 0;
        std::vector<Entry> keep;
        for (auto& e : pending) {
            try {
                free_fn(e.ptr, e.is_source);
                ++freed;
            } catch (...) {
                e.free_failed = true;
                keep.push_back(e);
            }
        }
        if (!keep.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            entries_.insert(entries_.end(), keep.begin(), keep.end());
        }
        return freed;
    }

    size_t count(bool is_source) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : entries_) if (e.is_source == is_source) ++n;
        return n;
    }

    size_t failed_free_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& e : entries_) if (e.free_failed) ++n;
        return n;
    }

    size_t total_entries() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    size_t host_owner_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return host_owners_.size();
    }

    bool contains(const void* ptr, bool is_source) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
            if (e.ptr == ptr && e.is_source == is_source) return true;
        }
        return false;
    }

    static DmaQuarantine& global() {
        static DmaQuarantine q;
        return q;
    }

private:
    mutable std::mutex mu_;
    std::vector<Entry> entries_;
    std::vector<std::shared_ptr<void>> host_owners_;
};

// Shared 2-slot double-buffered DMA lifetime & cleanup state machine.
// Backend provides:
//   using Event;
//   uint8_t* alloc_host(size_t bytes);
//   void free_host(uint8_t* p);
//   Event memcpy_async(uint8_t* dst, const uint8_t* src, size_t n);
//   Event memcpy_dep_async(uint8_t* dst, const uint8_t* src, size_t n, const Event& dep);
//   void wait_event(Event& ev);
//   void wait_queue();
//   void mark_dest_unknown(void* dst) noexcept;
template <class Backend>
class FastLoaderLifetime {
public:
    using Event = typename Backend::Event;

    explicit FastLoaderLifetime(Backend backend, DmaQuarantine* quarantine = &DmaQuarantine::global())
        : backend_(std::move(backend)), quarantine_(quarantine ? quarantine : &DmaQuarantine::global()) {}

    FastLoaderLifetime(const FastLoaderLifetime&) = delete;
    FastLoaderLifetime& operator=(const FastLoaderLifetime&) = delete;

    ~FastLoaderLifetime() { teardown_noexcept(); }

    bool init_buffers(size_t stage_bytes) noexcept {
        try {
            for (int i = 0; i < 2; ++i) {
                buf_[i] = backend_.alloc_host(stage_bytes);
                if (!buf_[i]) throw std::bad_alloc();
            }
            active_ = true;
            return true;
        } catch (...) {
            active_ = false;
            // Nothing was submitted yet; free any already-allocated slot safely (quarantining on failed free).
            for (int i = 0; i < 2; ++i) free_slot_safe(i);
            return false;
        }
    }

    bool active() const noexcept { return active_; }
    bool completion_unknown() const noexcept { return completion_unknown_; }
    bool slot_busy(int i) const noexcept { return busy_[i]; }
    uint8_t* slot_buf(int i) const noexcept { return buf_[i]; }
    void* slot_dst(int i) const noexcept { return dst_[i]; }
    const Event& slot_event(int i) const noexcept { return ev_[i]; }
    Backend& backend() noexcept { return backend_; }
    const Backend& backend() const noexcept { return backend_; }

    int acquire_slot() {
        if (completion_unknown_)
            throw std::runtime_error("FastLoader: DMA completion unknown; refusing buffer reuse");
        const int slot = slot_;
        slot_ = (slot_ + 1) & 1;
        if (busy_[slot]) wait_slot_or_throw(slot);
        return slot;
    }

    void submit_one(int slot, uint8_t* dst, size_t dst_off, size_t n, void* dest_owner = nullptr) {
        if (completion_unknown_)
            throw std::runtime_error("FastLoader: DMA completion unknown; refusing submission");
        auto ev = backend_.memcpy_async(dst + dst_off, buf_[slot], n);
        ev_[slot] = std::move(ev);
        dst_[slot] = dest_owner ? dest_owner : static_cast<void*>(dst);
        busy_[slot] = true;
        had_submission_ = true;
    }

    // Two dependent copies from one slot (Q8_0_P codes then scales).
    // Preserves the first copy's event/busy/dst if the second submission throws.
    void submit_two_q8p(int slot, uint8_t* dst_codes, size_t code_bytes,
                        uint8_t* dst_scales, size_t scale_bytes, void* dest_owner) {
        if (completion_unknown_)
            throw std::runtime_error("FastLoader: DMA completion unknown; refusing submission");
        auto ev1 = backend_.memcpy_async(dst_codes, buf_[slot], code_bytes);
        ev_[slot] = std::move(ev1);
        dst_[slot] = dest_owner ? dest_owner : static_cast<void*>(dst_codes);
        busy_[slot] = true;
        had_submission_ = true;
        auto ev2 = backend_.memcpy_dep_async(dst_scales, buf_[slot] + code_bytes, scale_bytes, ev_[slot]);
        ev_[slot] = std::move(ev2);
    }

    void drain() {
        if (completion_unknown_)
            throw std::runtime_error("FastLoader: DMA completion unknown");
        std::exception_ptr first_err;
        for (int i = 0; i < 2; ++i) {
            if (!busy_[i]) continue;
            try {
                backend_.wait_event(ev_[i]);
                busy_[i] = false;
                dst_[i] = nullptr;
            } catch (...) {
                if (!first_err) first_err = std::current_exception();
                // Do not clear busy_[i] yet; establish completion via fallback queue.wait().
            }
        }
        if (first_err) {
            try {
                backend_.wait_queue();
                // Fallback queue wait established completion for all submitted copies.
                for (int i = 0; i < 2; ++i) {
                    busy_[i] = false;
                    dst_[i] = nullptr;
                }
            } catch (...) {
                // Both event wait and fallback queue wait failed: completion is NOT established.
                completion_unknown_ = true;
                for (int i = 0; i < 2; ++i) {
                    if (busy_[i] && dst_[i]) backend_.mark_dest_unknown(dst_[i]);
                }
            }
            std::rethrow_exception(first_err);
        }
    }

    void teardown_noexcept() noexcept {
        bool any_busy = busy_[0] || busy_[1];
        for (int i = 0; i < 2; ++i) {
            if (!busy_[i]) continue;
            try {
                backend_.wait_event(ev_[i]);
                busy_[i] = false;
                dst_[i] = nullptr;
            } catch (...) {
                // Keep busy_[i]=true until fallback queue.wait() establishes completion.
            }
        }
        any_busy = busy_[0] || busy_[1];
        if (any_busy || (had_submission_ && (buf_[0] || buf_[1]))) {
            try {
                backend_.wait_queue();
                for (int i = 0; i < 2; ++i) {
                    busy_[i] = false;
                    dst_[i] = nullptr;
                }
                completion_unknown_ = false;
            } catch (...) {
                completion_unknown_ = true;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (!buf_[i]) continue;
            if (busy_[i] || (completion_unknown_ && had_submission_)) {
                // Completion not established: quarantine source AND associated destination without freeing.
                quarantine_->retain(buf_[i], /*is_source=*/true, /*free_failed=*/false);
                if (dst_[i]) {
                    backend_.mark_dest_unknown(dst_[i]);
                    quarantine_->retain(dst_[i], /*is_source=*/false, /*free_failed=*/false);
                }
                buf_[i] = nullptr;
                dst_[i] = nullptr;
                busy_[i] = false;
            } else {
                free_slot_safe(i);
            }
        }
        active_ = false;
    }

private:
    void wait_slot_or_throw(int slot) {
        try {
            backend_.wait_event(ev_[slot]);
            busy_[slot] = false;
            dst_[slot] = nullptr;
        } catch (...) {
            auto err = std::current_exception();
            try {
                backend_.wait_queue();
                // Fallback queue wait established completion for all in-flight slots.
                for (int i = 0; i < 2; ++i) {
                    busy_[i] = false;
                    dst_[i] = nullptr;
                }
            } catch (...) {
                completion_unknown_ = true;
                for (int i = 0; i < 2; ++i) {
                    if (busy_[i] && dst_[i]) backend_.mark_dest_unknown(dst_[i]);
                }
            }
            std::rethrow_exception(err);
        }
    }

    void free_slot_safe(int i) noexcept {
        if (!buf_[i]) return;
        try {
            backend_.free_host(buf_[i]);
            buf_[i] = nullptr;
        } catch (...) {
            // Never silently forget ownership on a failed free: move pointer into quarantine.
            quarantine_->retain(buf_[i], /*is_source=*/true, /*free_failed=*/true);
            buf_[i] = nullptr;
        }
        busy_[i] = false;
        dst_[i] = nullptr;
    }

    Backend backend_;
    DmaQuarantine* quarantine_;
    uint8_t* buf_[2] = {nullptr, nullptr};
    Event ev_[2]{};
    void* dst_[2] = {nullptr, nullptr};
    bool busy_[2] = {false, false};
    int slot_ = 0;
    bool active_ = false;
    bool had_submission_ = false;
    bool completion_unknown_ = false;
};

// Shared destination-allocation cleanup logic mirroring DeviceContext::release_allocs_safe().
template <class DestBackend>
inline void release_device_allocs_safe(std::vector<void*>& allocs, bool& completion_unknown,
                                       DestBackend& backend, DmaQuarantine& quarantine) noexcept {
    if (allocs.empty()) return;
    bool synced = false;
    try {
        backend.wait_queue();
        synced = true;
    } catch (...) {
        synced = false;
    }
    if (!synced) {
        completion_unknown = true;
        for (void* p : allocs) quarantine.retain(p, /*is_source=*/false, /*free_failed=*/false);
        allocs.clear();
        return;
    }
    completion_unknown = false;
    for (void* p : allocs) {
        try {
            backend.free_device(p);
        } catch (...) {
            quarantine.retain(p, /*is_source=*/false, /*free_failed=*/true);
        }
    }
    allocs.clear();
}

// Guards a heap-owned host source buffer (e.g. copy_df2_short_head base.ids) against premature
// destruction during stack unwind if both primary wait_and_throw() and fallback queue.wait() fail.
template <class WaitQueueFn, class T>
class HostSourceCopyGuard {
public:
    HostSourceCopyGuard(std::shared_ptr<T> src, WaitQueueFn wait_q,
                        bool* dest_unknown = nullptr,
                        DmaQuarantine* quarantine = &DmaQuarantine::global())
        : src_(std::move(src)), wait_q_(std::move(wait_q)), dest_unknown_(dest_unknown),
          quarantine_(quarantine ? quarantine : &DmaQuarantine::global()) {}

    HostSourceCopyGuard(const HostSourceCopyGuard&) = delete;
    HostSourceCopyGuard& operator=(const HostSourceCopyGuard&) = delete;

    void mark_submitted() noexcept { submitted_ = true; }
    void mark_completed() noexcept { completed_ = true; }

    ~HostSourceCopyGuard() {
        if (!submitted_ || completed_ || !src_) return;
        bool synced = false;
        try {
            wait_q_();
            synced = true;
        } catch (...) {
            synced = false;
        }
        if (!synced) {
            if (dest_unknown_) *dest_unknown_ = true;
            quarantine_->retain_host_owner(std::move(src_));
        }
    }

private:
    std::shared_ptr<T> src_;
    WaitQueueFn wait_q_;
    bool* dest_unknown_ = nullptr;
    DmaQuarantine* quarantine_;
    bool submitted_ = false;
    bool completed_ = false;
};

} // namespace b70::muse

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#if __has_include(<sycl/sycl.hpp>)
#define B70_MUSE_FAST_LOADER_SYCL 1
#include <sycl/sycl.hpp>
#include "muse_glimmer_iquant_fast.hpp"
#include "muse_glimmer_k23_fast.hpp"
#include "muse_glimmer_q4k_raw_fast.hpp"
#endif
#endif

namespace b70::muse {

#ifdef B70_MUSE_FAST_LOADER_SYCL

class FastLoader {
    struct SyclBackend {
        using Event = sycl::event;
        sycl::queue q;
        bool* dest_unknown = nullptr;

        uint8_t* alloc_host(size_t bytes) {
            return static_cast<uint8_t*>(sycl::aligned_alloc_host(64, bytes, q));
        }
        void free_host(uint8_t* p) { sycl::free(p, q); }
        Event memcpy_async(uint8_t* dst, const uint8_t* src, size_t n) {
            return q.memcpy(dst, src, n);
        }
        Event memcpy_dep_async(uint8_t* dst, const uint8_t* src, size_t n, const Event& dep) {
            return q.memcpy(dst, src, n, dep);
        }
        void wait_event(Event& ev) { ev.wait_and_throw(); }
        void wait_queue() { q.wait(); }
        void mark_dest_unknown(void*) noexcept {
            if (dest_unknown) *dest_unknown = true;
        }
    };

public:
    static constexpr size_t kStageBytes = kFastLoadStageBytes;

    explicit FastLoader(sycl::queue& q, bool enabled = parse_fast_load_env(true),
                        bool* dest_completion_unknown = nullptr)
        : life_(SyclBackend{q, dest_completion_unknown}), pool_() {
        if (!enabled) return;
        try {
            pool_ = std::make_unique<CpuWorkerPool>(default_load_workers());
            raw_scratch_.resize(kStageBytes);
            if (!life_.init_buffers(kStageBytes)) throw std::bad_alloc();
        } catch (...) {
            raw_scratch_.reset();
            pool_.reset();
        }
    }

    FastLoader(const FastLoader&) = delete;
    FastLoader& operator=(const FastLoader&) = delete;
    FastLoader(FastLoader&&) = delete;
    FastLoader& operator=(FastLoader&&) = delete;

    // Drains in-flight DMA before freeing pinned memory; quarantines source & destination if completion is unknown.
    ~FastLoader() {
        life_.teardown_noexcept();
        pool_.reset();
    }

    bool active() const noexcept { return life_.active(); }
    bool completion_unknown() const noexcept { return life_.completion_unknown(); }

    void drain() { life_.drain(); }

    // Raw contiguous upload of [src, src + nbytes) into device dst (same bytes).
    void upload_raw(uint8_t* dst, const uint8_t* src, size_t nbytes,
                    const MappedFile* mf = nullptr, bool release = false) {
        if (nbytes == 0) return;
        if (!dst || !src) throw std::invalid_argument("FastLoader::upload_raw: null pointer");
        const bool in_map = mapped_file_range_ok(mf, src, nbytes);
        size_t off = 0;
        while (off < nbytes) {
            const size_t n = std::min(kStageBytes, nbytes - off);
            const int slot = life_.acquire_slot();
            pread_parallel(*pool_, life_.slot_buf(slot), src + off, n, in_map ? mf : nullptr);
            if (release && in_map) mf->release_pages(src + off, n);
            life_.submit_one(slot, dst, off, n, dst);
            off += n;
        }
    }

    // Raw Q8_0 [N, K] rows -> planar GGML_Q8_0_P on card: codes [N*K] then scales [N*K/16].
    void upload_q8p(uint8_t* dst, const uint8_t* raw, int N, int K,
                    const MappedFile* mf = nullptr, bool release = false) {
        if (N < 0) throw std::invalid_argument("FastLoader::upload_q8p: negative N");
        if (N == 0) return;
        if (!dst || !raw || K <= 0 || K % 32 != 0)
            throw std::invalid_argument("FastLoader::upload_q8p: invalid arguments");
        const size_t raw_row = size_t(K / 32) * 34;
        if (size_t(N) > SIZE_MAX / raw_row) throw std::overflow_error("FastLoader::upload_q8p: size overflow");
        const bool in_map = mapped_file_range_ok(mf, raw, size_t(N) * raw_row);
        const size_t per = q8p_rows_per_chunk(K, kStageBytes);
        size_t r0 = 0;
        while (r0 < size_t(N)) {
            const size_t rows = std::min(per, size_t(N) - r0);
            const size_t raw_bytes = rows * raw_row;
            const size_t code_bytes = rows * size_t(K);
            const size_t scale_bytes = rows * size_t(K / 16);
            if (raw_bytes > kStageBytes || code_bytes + scale_bytes > kStageBytes)
                throw std::logic_error("FastLoader::upload_q8p: row chunk exceeds 32 MiB staging");

            const int slot = life_.acquire_slot();
            pread_parallel(*pool_, raw_scratch_.data(), raw + r0 * raw_row, raw_bytes, in_map ? mf : nullptr);
            if (release && in_map) mf->release_pages(raw + r0 * raw_row, raw_bytes);
            split_rows_parallel(*pool_, raw_scratch_.data(), rows, K, life_.slot_buf(slot), life_.slot_buf(slot) + code_bytes);

            life_.submit_two_q8p(slot,
                                 dst + r0 * size_t(K), code_bytes,
                                 dst + size_t(N) * size_t(K) + r0 * size_t(K / 16), scale_bytes,
                                 dst);
            r0 += rows;
        }
    }

    // Q4_K VNNI pack + upload in chunks of multiple-of-16 rows. pack_fn has the signature
    // bool(const uint8_t* raw, int rows, int K, uint8_t* out) and returns false on uniformity failure.
    // Throws std::runtime_error on any pack/uniformity failure after all pack workers join.
    template <class PackFn>
    void upload_q4k_vnni(uint8_t* dst, const uint8_t* src, int N, int K,
                         size_t raw_row, size_t packed_row_bytes, PackFn pack_fn,
                         const MappedFile* mf = nullptr, bool release = false) {
        if (N < 0) throw std::invalid_argument("FastLoader::upload_q4k_vnni: negative N");
        if (N == 0) return;
        if (!dst || !src || K <= 0 || K % 256 != 0 || N % 16 != 0 || raw_row == 0 || packed_row_bytes == 0)
            throw std::invalid_argument("FastLoader::upload_q4k_vnni: invalid arguments");
        if (size_t(N) > SIZE_MAX / raw_row || size_t(N) > SIZE_MAX / packed_row_bytes)
            throw std::overflow_error("FastLoader::upload_q4k_vnni: size overflow");
        const bool in_map = mapped_file_range_ok(mf, src, size_t(N) * raw_row);
        size_t per = rows_per_chunk(raw_row, packed_row_bytes, kStageBytes) & ~size_t(15);
        if (per == 0) per = 16;

        size_t r0 = 0;
        while (r0 < size_t(N)) {
            const size_t rows = std::min(per, size_t(N) - r0);
            const size_t raw_bytes = rows * raw_row;
            const size_t packed_bytes = rows * packed_row_bytes;
            if (raw_bytes > kStageBytes || packed_bytes > kStageBytes)
                throw std::logic_error("FastLoader::upload_q4k_vnni: row chunk exceeds 32 MiB staging");

            const int slot = life_.acquire_slot();
            pread_parallel(*pool_, raw_scratch_.data(), src + r0 * raw_row, raw_bytes, in_map ? mf : nullptr);
            if (release && in_map) mf->release_pages(src + r0 * raw_row, raw_bytes);

            // Partition by 16-row units so every pack_fn call gets N_i % 16 == 0 and a 64B-aligned
            // out pointer, with <= 62 tile-rows per task so packers do not spawn nested threads.
            const size_t units = rows / 16;
            const size_t max_tasks = std::min<size_t>(pool_->size() + 1, 16);
            const size_t cap_tasks = std::min<size_t>(max_tasks, units);
            const size_t ntasks = std::max<size_t>(1, std::min(units, std::max(cap_tasks, (units + 61) / 62)));
            pool_->run(ntasks, [&](size_t t) {
                const size_t u0 = (units * t) / ntasks;
                const size_t u1 = (units * (t + 1)) / ntasks;
                if (u1 <= u0) return;
                const size_t row_begin = u0 * 16, cnt = (u1 - u0) * 16;
                uint8_t* const out_chunk = life_.slot_buf(slot) + row_begin * packed_row_bytes;
                const uint8_t* const in_chunk = raw_scratch_.data() + row_begin * raw_row;
                if (!pack_fn(in_chunk, int(cnt), K, out_chunk))
                    throw std::runtime_error("FastLoader: Q4_K VNNI pack/uniformity check failed");
            });

            life_.submit_one(slot, dst, r0 * packed_row_bytes, packed_bytes, dst);
            r0 += rows;
        }
    }

private:
    // Generic 16-row-band halfword permute + upload: raw bytes are pread into raw_scratch_, then each 16-row band
    // is permuted on the CPU into buf_[slot] in place of its GGUF halfwords (same byte count, bijection, where
    // map[i] is the halfword offset within its 16-row raw band of tiled halfword i), then DMA'd asynchronously.
    void upload_banded_permuted(uint8_t* dst, const uint8_t* src, size_t bhw,
                                const std::vector<uint32_t>& map, int N, int K,
                                const MappedFile* mf, bool release, const char* tag) {
        const std::string who = std::string("FastLoader::") + ((tag && *tag) ? tag : "upload_banded_permuted");
        if (N < 0) throw std::invalid_argument(who + ": negative N");
        if (N == 0) return;
        if (!life_.active()) throw std::logic_error(who + ": loader inactive");
        if (bhw == 0 || bhw > SIZE_MAX / 32) throw std::invalid_argument("FastLoader: invalid bhw");
        if (!dst || !src || K <= 0 || K % 256 != 0 || N % 16 != 0 || map.size() != 16 * bhw)
            throw std::invalid_argument(who + ": invalid arguments");
        const size_t nb = size_t(K / 256);
        if (nb == 0 || bhw > SIZE_MAX / (16 * nb) ||
            size_t(K / 256) > SIZE_MAX / (bhw * 32))
            throw std::invalid_argument(who + ": invalid arguments");
        const size_t map_limit = 16 * nb * bhw;
        for (uint32_t m : map)
            if (size_t(m) >= map_limit) throw std::invalid_argument(who + ": band map entry out of range");
        const size_t raw_row = nb * bhw * 2;
        if (size_t(N) > SIZE_MAX / raw_row) throw std::overflow_error(who + ": size overflow");
        const bool in_map = mapped_file_range_ok(mf, src, size_t(N) * raw_row);
        size_t per = rows_per_chunk(raw_row, raw_row, kStageBytes) & ~size_t(15);
        if (per == 0) per = 16;

        size_t r0 = 0;
        while (r0 < size_t(N)) {
            const size_t rows = std::min(per, size_t(N) - r0);
            const size_t bytes = rows * raw_row;
            if (bytes > kStageBytes)
                throw std::logic_error(who + ": row chunk exceeds 32 MiB staging");

            const int slot = life_.acquire_slot();
            pread_parallel(*pool_, raw_scratch_.data(), src + r0 * raw_row, bytes, in_map ? mf : nullptr);
            if (release && in_map) mf->release_pages(src + r0 * raw_row, bytes);

            // Same 16-row band task partition as upload_q4k_vnni: disjoint output slices, no nested threads.
            const size_t units = rows / 16;
            const size_t max_tasks = std::min<size_t>(pool_->size() + 1, 16);
            const size_t cap_tasks = std::min<size_t>(max_tasks, units);
            const size_t ntasks = std::max<size_t>(1, std::min(units, std::max(cap_tasks, (units + 61) / 62)));
            const size_t map_n = map.size();
            pool_->run(ntasks, [&](size_t t) {
                const size_t u0 = (units * t) / ntasks;
                const size_t u1 = (units * (t + 1)) / ntasks;
                for (size_t u = u0; u < u1; ++u) {
                    const size_t off = u * 16 * raw_row;
                    const uint8_t* const in_band = raw_scratch_.data() + off;
                    uint8_t* const out_band = life_.slot_buf(slot) + off;
                    for (size_t b = 0; b < nb; ++b) {
                        const size_t raw_base = b * bhw, tiled_base = b * map_n;
                        for (size_t i = 0; i < map_n; ++i)
                            std::memcpy(out_band + 2 * (tiled_base + i), in_band + 2 * (raw_base + map[i]), 2);
                    }
                }
            });

            life_.submit_one(slot, dst, r0 * raw_row, bytes, dst);
            r0 += rows;
        }
    }

public:
    // I-quant band permute + upload via upload_banded_permuted (no ConvertKernel, no 64 MiB device staging spike).
    void upload_iq_permuted(uint8_t* dst, const uint8_t* src, uint32_t type, int N, int K,
                            const MappedFile* mf = nullptr, bool release = false) {
        if (N < 0) throw std::invalid_argument("FastLoader::upload_iq_permuted: negative N");
        if (N == 0) return;
        if (!life_.active()) throw std::logic_error("FastLoader::upload_iq_permuted: loader inactive");
        if (!dst || !src || !iqfast::valid_shape(type, N, K))
            throw std::invalid_argument("FastLoader::upload_iq_permuted: invalid arguments");
        upload_banded_permuted(dst, src, iqfast::block_hw(type), iqfast::band_map(type, K),
                               N, K, mf, release, "upload_iq_permuted");
    }

    // Q3_K / Q2_K band permute + upload (0 B LUT VRAM). Rejects non-K23 types and unaligned shapes.
    void upload_k23_permuted(uint8_t* dst, const uint8_t* src, uint32_t type, int N, int K,
                             const MappedFile* mf = nullptr, bool release = false) {
        if (N < 0) throw std::invalid_argument("FastLoader::upload_k23_permuted: negative N");
        if (N == 0) return;
        if (!life_.active()) throw std::logic_error("FastLoader::upload_k23_permuted: loader inactive");
        if (!dst || !src || !k23fast::valid_shape(type, N, K))
            throw std::invalid_argument("FastLoader::upload_k23_permuted: invalid arguments");
        upload_banded_permuted(dst, src, k23fast::block_hw(type), k23fast::band_map(type, K),
                               N, K, mf, release, "upload_k23_permuted");
    }

    // Q4_K raw fallback band permute + upload (muse_glimmer_q4k_raw_fast.hpp, 0 B LUT VRAM). Opt-in only:
    // caller guarantees target_q4k_pack() == nullptr and mutual exclusivity with every other packed layout.
    void upload_q4k_raw_permuted(uint8_t* dst, const uint8_t* src, uint32_t type, int N, int K,
                                 const MappedFile* mf = nullptr, bool release = false) {
        if (N < 0) throw std::invalid_argument("FastLoader::upload_q4k_raw_permuted: negative N");
        if (N == 0) return;
        if (!life_.active()) throw std::logic_error("FastLoader::upload_q4k_raw_permuted: loader inactive");
        if (!dst || !src || !q4kraw::valid_shape(type, N, K))
            throw std::invalid_argument("FastLoader::upload_q4k_raw_permuted: invalid arguments");
        upload_banded_permuted(dst, src, q4kraw::block_hw(type), q4kraw::band_map(type, K),
                               N, K, mf, release, "upload_q4k_raw_permuted");
    }

private:
    FastLoaderLifetime<SyclBackend> life_;
    PageAlignedBuffer<uint8_t> raw_scratch_;
    std::unique_ptr<CpuWorkerPool> pool_;
};

#else
class FastLoader;
#endif

} // namespace b70::muse
