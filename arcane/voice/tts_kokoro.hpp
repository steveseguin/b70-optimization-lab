#pragma once
// arcane/voice/tts_kokoro.hpp
// Clean-room Kokoro-82M (StyleTTS2 + ALBERT PLBERT + iSTFTNet) text-to-speech on CPU.
// Zero third-party dependencies: C++20 STL + POSIX + local arcane/voice headers.
//
//   text -> g2p_en IPA -> Kokoro vocab ids -> [0, ids..., 0]
//        -> PLBERT -> prosody (durations, F0, energy) + text encoder
//        -> decoder -> iSTFTNet generator -> 24 kHz mono float PCM
//
// Tensors are channel-major [C][T] with zeroed margins around every row, so convolution
// padding needs no copies. Every dense op (linear, conv, attention, strided / transposed
// conv, short DFT) runs through one 4x24 AVX2+FMA microkernel with a scalar equivalent.
// Work is split so that results do not depend on the number of threads.
//
// The one stochastic part of the model, the excitation noise in the generator source, uses
// a seeded generator: a given (text, voice, speed, seed) always yields the same samples, but
// they are not sample-identical to a PyTorch run, which draws from its own global RNG.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "g2p_en.hpp"
#include "simd_avx2.hpp"
#include "weights.hpp"

namespace arcane::voice::tts {

namespace detail {

inline constexpr double kPi = 3.14159265358979323846;

inline void cpu_relax() noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    _mm_pause();
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// ---------------------------------------------------------------------------
// Fork-join thread pool. parallel_for(n, fn) runs fn(i) for i in [0, n) with dynamic
// scheduling; the caller takes part. The first exception is rethrown on the caller.
// Not reentrant: one parallel_for at a time, never from inside a worker.
// ---------------------------------------------------------------------------
class ThreadPool {
public:
    explicit ThreadPool(size_t threads) {
        const size_t extra = threads > 1 ? threads - 1 : 0;
        workers_.reserve(extra);
        try {
            for (size_t i = 0; i < extra; ++i) workers_.emplace_back([this] { worker_loop(); });
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~ThreadPool() { shutdown(); }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t size() const noexcept { return workers_.size() + 1; }

    template <class F>
    void parallel_for(size_t count, F&& fn) {
        if (count == 0) return;
        if (count == 1 || workers_.empty()) {
            for (size_t i = 0; i < count; ++i) fn(i);
            return;
        }
        using Fn = std::remove_reference_t<F>;
        call_ = [](void* ctx, size_t i) { (*static_cast<Fn*>(ctx))(i); };
        ctx_ = const_cast<void*>(static_cast<const void*>(&fn));
        count_ = count;
        next_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        error_ = nullptr;
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_.notify_all();
        }
        run_items();
        for (size_t spins = 0; done_.load(std::memory_order_acquire) != workers_.size(); ++spins) {
            if (spins < 20000) cpu_relax(); else std::this_thread::yield();
        }
        if (error_) std::rethrow_exception(error_);
    }

private:
    void run_items() noexcept {
        for (;;) {
            const size_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count_) return;
            try {
                call_(ctx_, i);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!error_) error_ = std::current_exception();
            }
        }
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            // Regions are microseconds apart during synthesis: spin briefly, then sleep.
            for (int s = 0; s < 3000 && epoch_.load(std::memory_order_acquire) == seen; ++s) cpu_relax();
            if (epoch_.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&] { return epoch_.load(std::memory_order_seq_cst) != seen; });
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
            }
            ++seen; // the caller waits for every worker, so epochs are never skipped
            if (stop_.load(std::memory_order_acquire)) return;
            run_items();
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
        workers_.clear();
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<bool> stop_{false};
    std::atomic<size_t> sleepers_{0};
    void (*call_)(void*, size_t) = nullptr;
    void* ctx_ = nullptr;
    size_t count_ = 0;
    alignas(64) std::atomic<size_t> next_{0};
    alignas(64) std::atomic<size_t> done_{0};
    std::exception_ptr error_;
};

inline size_t physical_core_count() noexcept {
#ifdef _WIN32
    DWORD len = 0;
    ::GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0 && ::GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        std::vector<uint8_t> buf(len);
        if (::GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
            size_t cores = 0;
            size_t off = 0;
            while (off < len) {
                const auto* info =
                    reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (info->Size == 0) break;
                if (info->Relationship == RelationProcessorCore) ++cores;
                off += info->Size;
            }
            if (cores > 0) return cores;
        }
    }
#endif
    const size_t hw = std::thread::hardware_concurrency();
    return hw > 1 ? hw / 2 : 1;
}

inline size_t default_threads() {
    return std::clamp<size_t>(physical_core_count(), 1, 16);
}

// ---------------------------------------------------------------------------
// Row-major [C][T] matrix with zeroed margins on both sides of each row.
// Scoped MatCache recycles large aligned buffers across a synthesis/encode pass
// so Windows does not VirtualAlloc/VirtualFree and zero-fault multi-MB slabs.
// ---------------------------------------------------------------------------
inline constexpr size_t kLeft = 32;   // >= largest conv padding (kernel 11, dilation 5 -> 25)
inline constexpr size_t kRight = 64;  // >= kLeft + one 24-wide strip of over-read

class MatCache {
public:
    static constexpr size_t kMaxCachedFloats = 24 * 1024 * 1024; // 96 MiB cap per model instance

    MatCache() = default;
    ~MatCache() { clear(); }
    MatCache(const MatCache&) = delete;
    MatCache& operator=(const MatCache&) = delete;

    float* acquire(size_t n, size_t& out_cap) {
        size_t best = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            const size_t c = slots_[i].cap;
            if (c >= n && c <= n + (n >> 1) + 4096) {
                if (best == slots_.size() || c < slots_[best].cap) best = i;
            }
        }
        if (best < slots_.size()) {
            const Slot s = slots_[best];
            slots_[best] = slots_.back();
            slots_.pop_back();
            cached_floats_ -= s.cap;
            out_cap = s.cap;
            return s.ptr;
        }
        out_cap = n;
        return static_cast<float*>(::operator new[](n * sizeof(float), std::align_val_t{64}));
    }

    bool release(float* p, size_t cap) noexcept {
        if (!p || cap == 0 || cap > kMaxCachedFloats || cached_floats_ + cap > kMaxCachedFloats) {
            return false;
        }
        try {
            slots_.push_back({p, cap});
            cached_floats_ += cap;
            return true;
        } catch (...) {
            return false;
        }
    }

    void clear() noexcept {
        for (const Slot& s : slots_) {
            ::operator delete[](s.ptr, std::align_val_t{64});
        }
        slots_.clear();
        cached_floats_ = 0;
    }

private:
    struct Slot {
        float* ptr = nullptr;
        size_t cap = 0;
    };
    std::vector<Slot> slots_;
    size_t cached_floats_ = 0;
};

inline MatCache*& thread_mat_cache() noexcept {
    static thread_local MatCache* cache = nullptr;
    return cache;
}

struct ScopedMatCache {
    MatCache* prev;
    explicit ScopedMatCache(MatCache& c) noexcept : prev(thread_mat_cache()) { thread_mat_cache() = &c; }
    ~ScopedMatCache() noexcept { thread_mat_cache() = prev; }
    ScopedMatCache(const ScopedMatCache&) = delete;
    ScopedMatCache& operator=(const ScopedMatCache&) = delete;
};

class Mat {
public:
    Mat() = default;
    Mat(size_t channels, size_t length) : c_(channels), t_(length) {
        constexpr size_t kMax = std::numeric_limits<size_t>::max() / sizeof(float);
        if (length > kMax / 2) throw std::length_error("kokoro: matrix too long");
        // An odd number of cache lines per row avoids set conflicts between channels.
        size_t lines = (kLeft + length + kRight + 15) / 16;
        lines |= 1;
        stride_ = lines * 16;
        if (channels != 0 && stride_ > kMax / channels) throw std::length_error("kokoro: matrix too large");
        const size_t n = std::max<size_t>(1, channels * stride_);
        if (MatCache* cache = thread_mat_cache()) {
            buf_ = cache->acquire(n, cap_);
        } else {
            buf_ = static_cast<float*>(::operator new[](n * sizeof(float), std::align_val_t{64}));
            cap_ = n;
        }
#if defined(ARCANE_VOICE_POISON_BUFFERS)
        std::fill(buf_, buf_ + n, std::numeric_limits<float>::quiet_NaN());
#endif
        for (size_t c = 0; c < channels; ++c) {
            float* base = buf_ + c * stride_;
            std::fill(base, base + kLeft, 0.0f);
            std::fill(base + kLeft + length, base + stride_, 0.0f);
        }
    }

    ~Mat() { reset_buf(); }
    Mat(const Mat&) = delete;
    Mat& operator=(const Mat&) = delete;

    Mat(Mat&& other) noexcept
        : c_(std::exchange(other.c_, 0)),
          t_(std::exchange(other.t_, 0)),
          stride_(std::exchange(other.stride_, 0)),
          cap_(std::exchange(other.cap_, 0)),
          buf_(std::exchange(other.buf_, nullptr)) {}
    Mat& operator=(Mat&& other) noexcept {
        if (this != &other) {
            reset_buf();
            c_ = std::exchange(other.c_, 0);
            t_ = std::exchange(other.t_, 0);
            stride_ = std::exchange(other.stride_, 0);
            cap_ = std::exchange(other.cap_, 0);
            buf_ = std::exchange(other.buf_, nullptr);
        }
        return *this;
    }

    size_t channels() const noexcept { return c_; }
    size_t length() const noexcept { return t_; }
    size_t stride() const noexcept { return stride_; }
    float* data() noexcept { return buf_; }
    const float* data() const noexcept { return buf_; }
    float* row(size_t c) noexcept { return buf_ + c * stride_ + kLeft; }
    const float* row(size_t c) const noexcept { return buf_ + c * stride_ + kLeft; }

private:
    void reset_buf() noexcept {
        if (!buf_) return;
        MatCache* cache = thread_mat_cache();
        if (!cache || !cache->release(buf_, cap_)) {
            ::operator delete[](buf_, std::align_val_t{64});
        }
        buf_ = nullptr;
        cap_ = 0;
    }

    size_t c_ = 0, t_ = 0, stride_ = 0, cap_ = 0;
    float* buf_ = nullptr;
};

// ---------------------------------------------------------------------------
// Microkernel: 4 output channels x 24 time steps.
//   out[r][t] = bias[r] + sum_{c,j} w[c][j][r] * in[c][t + j * dilation]
// ---------------------------------------------------------------------------
inline constexpr size_t kMR = 4;
inline constexpr size_t kNR = 24;

inline void ukernel_scalar(const float* in, size_t in_stride, size_t channels, size_t kernel,
                           size_t dilation, const float* w, const float* bias, float* out,
                           size_t out_stride) {
    float acc[kMR][kNR];
    for (size_t r = 0; r < kMR; ++r) std::fill(acc[r], acc[r] + kNR, bias[r]);
    for (size_t c = 0; c < channels; ++c) {
        const float* p = in + c * in_stride;
        for (size_t j = 0; j < kernel; ++j, p += dilation, w += kMR) {
            for (size_t r = 0; r < kMR; ++r) {
                const float wv = w[r];
                for (size_t t = 0; t < kNR; ++t) acc[r][t] += wv * p[t];
            }
        }
    }
    for (size_t r = 0; r < kMR; ++r) std::copy(acc[r], acc[r] + kNR, out + r * out_stride);
}

#if ARCANE_VOICE_SIMD_X86
ARCANE_VOICE_INLINE_AVX2 void ukernel_avx2_k1(const float* in, size_t in_stride, size_t channels,
                                              const float* w, const float* bias, float* out,
                                              size_t out_stride) {
    __m256 a0 = _mm256_set1_ps(bias[0]), a1 = a0, a2 = a0;
    __m256 b0 = _mm256_set1_ps(bias[1]), b1 = b0, b2 = b0;
    __m256 c0 = _mm256_set1_ps(bias[2]), c1 = c0, c2 = c0;
    __m256 d0 = _mm256_set1_ps(bias[3]), d1 = d0, d2 = d0;
    const float* p = in;
    for (size_t c = 0; c < channels; ++c, p += in_stride, w += kMR) {
        const __m256 x0 = _mm256_loadu_ps(p);
        const __m256 x1 = _mm256_loadu_ps(p + 8);
        const __m256 x2 = _mm256_loadu_ps(p + 16);
        __m256 wv = _mm256_broadcast_ss(w);
        a0 = _mm256_fmadd_ps(wv, x0, a0);
        a1 = _mm256_fmadd_ps(wv, x1, a1);
        a2 = _mm256_fmadd_ps(wv, x2, a2);
        wv = _mm256_broadcast_ss(w + 1);
        b0 = _mm256_fmadd_ps(wv, x0, b0);
        b1 = _mm256_fmadd_ps(wv, x1, b1);
        b2 = _mm256_fmadd_ps(wv, x2, b2);
        wv = _mm256_broadcast_ss(w + 2);
        c0 = _mm256_fmadd_ps(wv, x0, c0);
        c1 = _mm256_fmadd_ps(wv, x1, c1);
        c2 = _mm256_fmadd_ps(wv, x2, c2);
        wv = _mm256_broadcast_ss(w + 3);
        d0 = _mm256_fmadd_ps(wv, x0, d0);
        d1 = _mm256_fmadd_ps(wv, x1, d1);
        d2 = _mm256_fmadd_ps(wv, x2, d2);
    }
    _mm256_storeu_ps(out, a0); _mm256_storeu_ps(out + 8, a1); _mm256_storeu_ps(out + 16, a2);
    out += out_stride;
    _mm256_storeu_ps(out, b0); _mm256_storeu_ps(out + 8, b1); _mm256_storeu_ps(out + 16, b2);
    out += out_stride;
    _mm256_storeu_ps(out, c0); _mm256_storeu_ps(out + 8, c1); _mm256_storeu_ps(out + 16, c2);
    out += out_stride;
    _mm256_storeu_ps(out, d0); _mm256_storeu_ps(out + 8, d1); _mm256_storeu_ps(out + 16, d2);
}

ARCANE_VOICE_INLINE_AVX2 void ukernel_avx2(const float* in, size_t in_stride, size_t channels,
                                           size_t kernel, size_t dilation, const float* w,
                                           const float* bias, float* out, size_t out_stride) {
    __m256 a0 = _mm256_set1_ps(bias[0]), a1 = a0, a2 = a0;
    __m256 b0 = _mm256_set1_ps(bias[1]), b1 = b0, b2 = b0;
    __m256 c0 = _mm256_set1_ps(bias[2]), c1 = c0, c2 = c0;
    __m256 d0 = _mm256_set1_ps(bias[3]), d1 = d0, d2 = d0;
    for (size_t c = 0; c < channels; ++c) {
        const float* p = in + c * in_stride;
        for (size_t j = 0; j < kernel; ++j, p += dilation, w += kMR) {
            const __m256 x0 = _mm256_loadu_ps(p);
            const __m256 x1 = _mm256_loadu_ps(p + 8);
            const __m256 x2 = _mm256_loadu_ps(p + 16);
            __m256 wv = _mm256_broadcast_ss(w);
            a0 = _mm256_fmadd_ps(wv, x0, a0);
            a1 = _mm256_fmadd_ps(wv, x1, a1);
            a2 = _mm256_fmadd_ps(wv, x2, a2);
            wv = _mm256_broadcast_ss(w + 1);
            b0 = _mm256_fmadd_ps(wv, x0, b0);
            b1 = _mm256_fmadd_ps(wv, x1, b1);
            b2 = _mm256_fmadd_ps(wv, x2, b2);
            wv = _mm256_broadcast_ss(w + 2);
            c0 = _mm256_fmadd_ps(wv, x0, c0);
            c1 = _mm256_fmadd_ps(wv, x1, c1);
            c2 = _mm256_fmadd_ps(wv, x2, c2);
            wv = _mm256_broadcast_ss(w + 3);
            d0 = _mm256_fmadd_ps(wv, x0, d0);
            d1 = _mm256_fmadd_ps(wv, x1, d1);
            d2 = _mm256_fmadd_ps(wv, x2, d2);
        }
    }
    _mm256_storeu_ps(out, a0); _mm256_storeu_ps(out + 8, a1); _mm256_storeu_ps(out + 16, a2);
    out += out_stride;
    _mm256_storeu_ps(out, b0); _mm256_storeu_ps(out + 8, b1); _mm256_storeu_ps(out + 16, b2);
    out += out_stride;
    _mm256_storeu_ps(out, c0); _mm256_storeu_ps(out + 8, c1); _mm256_storeu_ps(out + 16, c2);
    out += out_stride;
    _mm256_storeu_ps(out, d0); _mm256_storeu_ps(out + 8, d1); _mm256_storeu_ps(out + 16, d2);
}

ARCANE_VOICE_TARGET_AVX2 inline void conv_region_avx2(const float* in, size_t in_stride, size_t in_ch,
                                                      size_t kernel, size_t dilation, const float* packed,
                                                      const float* bias, size_t out_ch, float* out,
                                                      size_t out_stride, size_t g0, size_t g1, size_t t0,
                                                      size_t t1) {
    constexpr size_t kBlock = 8 * kNR; // keep the active input window inside L2
    const size_t group = in_ch * kernel * kMR;
    static constexpr float kZeroBias[kMR] = {0.0f, 0.0f, 0.0f, 0.0f};
    alignas(32) float tmp[kMR * kNR];
    if (kernel == 1) {
        for (size_t tb = t0; tb < t1; tb += kBlock) {
            const size_t te = std::min(t1, tb + kBlock);
            for (size_t g = g0; g < g1; ++g) {
                const float* w = packed + g * group;
                const float* b = bias ? bias + g * kMR : kZeroBias;
                const size_t rows = std::min(kMR, out_ch - g * kMR);
                for (size_t t = tb; t < te; t += kNR) {
                    const size_t cols = std::min(kNR, te - t);
                    float* o = out + g * kMR * out_stride + t;
                    if (rows == kMR && cols == kNR) {
                        ukernel_avx2_k1(in + t, in_stride, in_ch, w, b, o, out_stride);
                    } else {
                        ukernel_avx2_k1(in + t, in_stride, in_ch, w, b, tmp, kNR);
                        for (size_t r = 0; r < rows; ++r) {
                            std::copy(tmp + r * kNR, tmp + r * kNR + cols, o + r * out_stride);
                        }
                    }
                }
            }
        }
        return;
    }
    for (size_t tb = t0; tb < t1; tb += kBlock) {
        const size_t te = std::min(t1, tb + kBlock);
        for (size_t g = g0; g < g1; ++g) {
            const float* w = packed + g * group;
            const float* b = bias ? bias + g * kMR : kZeroBias;
            const size_t rows = std::min(kMR, out_ch - g * kMR);
            for (size_t t = tb; t < te; t += kNR) {
                const size_t cols = std::min(kNR, te - t);
                float* o = out + g * kMR * out_stride + t;
                if (rows == kMR && cols == kNR) {
                    ukernel_avx2(in + t, in_stride, in_ch, kernel, dilation, w, b, o, out_stride);
                } else {
                    ukernel_avx2(in + t, in_stride, in_ch, kernel, dilation, w, b, tmp, kNR);
                    for (size_t r = 0; r < rows; ++r) {
                        std::copy(tmp + r * kNR, tmp + r * kNR + cols, o + r * out_stride);
                    }
                }
            }
        }
    }
}
#endif

// Computes output channels [4*g0, min(4*g1, out_ch)) for times [t0, t1). `in` addresses the
// input sample that kernel tap 0 sees at t = 0; t0 must be a multiple of kNR.
inline void conv_region(const float* in, size_t in_stride, size_t in_ch, size_t kernel, size_t dilation,
                        const float* packed, const float* bias, size_t out_ch, float* out,
                        size_t out_stride, size_t g0, size_t g1, size_t t0, size_t t1) {
#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) {
        conv_region_avx2(in, in_stride, in_ch, kernel, dilation, packed, bias, out_ch, out, out_stride,
                         g0, g1, t0, t1);
        return;
    }
#endif
    constexpr size_t kBlock = 8 * kNR; // keep the active input window inside L2
    const size_t group = in_ch * kernel * kMR;
    static constexpr float kZeroBias[kMR] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tmp[kMR * kNR];
    for (size_t tb = t0; tb < t1; tb += kBlock) {
        const size_t te = std::min(t1, tb + kBlock);
        for (size_t g = g0; g < g1; ++g) {
            const float* w = packed + g * group;
            const float* b = bias ? bias + g * kMR : kZeroBias;
            const size_t rows = std::min(kMR, out_ch - g * kMR);
            for (size_t t = tb; t < te; t += kNR) {
                const size_t cols = std::min(kNR, te - t);
                float* o = out + g * kMR * out_stride + t;
                if (rows == kMR && cols == kNR) {
                    ukernel_scalar(in + t, in_stride, in_ch, kernel, dilation, w, b, o, out_stride);
                } else {
                    ukernel_scalar(in + t, in_stride, in_ch, kernel, dilation, w, b, tmp, kNR);
                    for (size_t r = 0; r < rows; ++r) {
                        std::copy(tmp + r * kNR, tmp + r * kNR + cols, o + r * out_stride);
                    }
                }
            }
        }
    }
}

// Dense conv1d / linear layer with weights packed for the microkernel. Stride 1.
class Conv {
public:
    Conv() = default;
    // weight: [out_ch][in_ch][kernel]; bias: [out_ch] or null.
    Conv(const float* weight, const float* bias, size_t out_ch, size_t in_ch, size_t kernel = 1,
         size_t dilation = 1, size_t pad = 0)
        : in_(in_ch), out_(out_ch), k_(kernel), dil_(dilation), pad_(pad) {
        if (in_ == 0 || out_ == 0 || k_ == 0 || dil_ == 0 || pad_ > kLeft) {
            throw std::invalid_argument("kokoro: unsupported convolution geometry");
        }
        const size_t groups = (out_ + kMR - 1) / kMR;
        w_.assign(groups * kMR * in_ * k_, 0.0f);
        b_.assign(groups * kMR, 0.0f);
        for (size_t o = 0; o < out_; ++o) {
            float* dst = w_.data() + (o / kMR) * kMR * in_ * k_ + o % kMR;
            const float* src = weight + o * in_ * k_;
            for (size_t i = 0; i < in_ * k_; ++i) dst[i * kMR] = src[i];
            if (bias) b_[o] = bias[o];
        }
    }

    size_t in_channels() const noexcept { return in_; }
    size_t out_channels() const noexcept { return out_; }

    size_t out_length(size_t in_len) const {
        const size_t span = (k_ - 1) * dil_;
        if (in_len + 2 * pad_ <= span) throw std::invalid_argument("kokoro: conv input shorter than kernel");
        return in_len + 2 * pad_ - span;
    }

    Mat operator()(ThreadPool& pool, const Mat& x) const {
        Mat y(out_, out_length(x.length()));
        apply(pool, x, y);
        return y;
    }

    void apply(ThreadPool& pool, const Mat& x, Mat& y) const {
        const size_t len = out_length(x.length());
        if (x.channels() != in_ || y.channels() != out_ || y.length() != len) {
            throw std::invalid_argument("kokoro: conv shape mismatch");
        }
        const size_t groups = (out_ + kMR - 1) / kMR;
        const size_t strips = (len + kNR - 1) / kNR;
        // Split over time first; split output channels too when the signal is short.
        const size_t want = pool.size() == 1 ? 1 : 4 * pool.size();
        const size_t nt = std::min(strips, want);
        const size_t ng = std::min(groups, (want + nt - 1) / nt);
        const float* in = x.row(0) - pad_;
        pool.parallel_for(nt * ng, [&](size_t job) {
            const size_t a = job % nt, g = job / nt;
            conv_region(in, x.stride(), in_, k_, dil_, w_.data(), b_.data(), out_, y.row(0), y.stride(),
                        groups * g / ng, groups * (g + 1) / ng, strips * a / nt * kNR,
                        std::min(len, strips * (a + 1) / nt * kNR));
        });
    }

private:
    size_t in_ = 0, out_ = 0, k_ = 0, dil_ = 1, pad_ = 0;
    std::vector<float> w_, b_;
};

// Strided conv1d: gathers each kernel window into channels, then runs a 1x1 Conv.
class StridedConv {
public:
    StridedConv() = default;
    StridedConv(const float* weight, const float* bias, size_t out_ch, size_t in_ch, size_t kernel,
                size_t stride, size_t pad)
        : in_(in_ch), k_(kernel), s_(stride), pad_(pad), conv_(weight, bias, out_ch, in_ch * kernel) {
        if (pad > kLeft || stride == 0) throw std::invalid_argument("kokoro: unsupported strided conv");
    }
    Mat operator()(ThreadPool& pool, const Mat& x) const {
        if (x.channels() != in_ || x.length() + 2 * pad_ < k_) {
            throw std::invalid_argument("kokoro: strided conv shape mismatch");
        }
        const size_t len = (x.length() + 2 * pad_ - k_) / s_ + 1;
        Mat cols(in_ * k_, len);
        pool.parallel_for(in_, [&](size_t c) {
            const float* src = x.row(c) - pad_;
            for (size_t j = 0; j < k_; ++j) {
                float* dst = cols.row(c * k_ + j);
                for (size_t t = 0; t < len; ++t) dst[t] = src[t * s_ + j];
            }
        });
        return conv_(pool, cols);
    }

private:
    size_t in_ = 0, k_ = 0, s_ = 1, pad_ = 0;
    Conv conv_;
};

// Transposed conv1d as `stride` interleaved ordinary convolutions (polyphase form).
class ConvTranspose {
public:
    ConvTranspose() = default;
    // weight: [in_ch][out_ch][kernel] (PyTorch ConvTranspose1d layout).
    ConvTranspose(const std::vector<float>& weight, const std::vector<float>& bias, size_t in_ch,
                  size_t out_ch, size_t kernel, size_t stride, size_t pad)
        : in_(in_ch), out_(out_ch), k_(kernel), s_(stride), pad_(pad) {
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        if (in_ch == 0 || out_ch == 0 || kernel == 0 || stride == 0 || kernel > kMax - (stride - 1)) {
            throw std::invalid_argument("kokoro: invalid ConvTranspose geometry");
        }
        const size_t taps = (kernel + stride - 1) / stride;
        if (in_ch > kMax / out_ch || stride > kMax / out_ch) {
            throw std::invalid_argument("kokoro: ConvTranspose geometry overflows size_t");
        }
        const size_t io = in_ch * out_ch, ph_out = stride * out_ch;
        if (io > kMax / kernel || ph_out > kMax / in_ch || taps > kMax / (ph_out * in_ch) ||
            io * kernel != weight.size() || bias.size() != out_ch) {
            throw std::invalid_argument("kokoro: ConvTranspose weight/bias size mismatch");
        }
        std::vector<float> w(ph_out * in_ch * taps, 0.0f), b(ph_out);
        for (size_t ph = 0; ph < stride; ++ph) {
            for (size_t o = 0; o < out_ch; ++o) {
                b[ph * out_ch + o] = bias[o];
                for (size_t i = 0; i < in_ch; ++i) {
                    for (size_t q = 0; q < taps; ++q) {
                        const size_t j = ph + (taps - 1 - q) * stride;
                        if (j < kernel) {
                            w[((ph * out_ch + o) * in_ch + i) * taps + q] =
                                weight[(i * out_ch + o) * kernel + j];
                        }
                    }
                }
            }
        }
        conv_ = Conv(w.data(), b.data(), ph_out, in_ch, taps, 1, taps - 1);
    }

    // With reflect_left, one sample is prepended by reflection (ReflectionPad1d((1, 0))).
    Mat operator()(ThreadPool& pool, const Mat& x, bool reflect_left = false) const {
        if (in_ == 0 || out_ == 0 || k_ == 0 || s_ == 0) {
            throw std::logic_error("kokoro: uninitialized ConvTranspose");
        }
        if (x.channels() != in_ || x.length() == 0) {
            throw std::invalid_argument("kokoro: ConvTranspose input shape mismatch");
        }
        if (x.length() - 1 > (std::numeric_limits<size_t>::max() - k_) / s_) {
            throw std::length_error("kokoro: ConvTranspose output too large");
        }
        const size_t full = (x.length() - 1) * s_ + k_;
        if (pad_ > (full - 1) / 2) throw std::invalid_argument("kokoro: ConvTranspose padding too large");
        const size_t len = full - 2 * pad_;
        const size_t lead = reflect_left ? 1 : 0;
        if (reflect_left && len < 2) throw std::invalid_argument("kokoro: signal too short to reflect");
        const Mat phases = conv_(pool, x);
        Mat y(out_, len + lead);
        pool.parallel_for(out_, [&](size_t o) {
            float* dst = y.row(o) + lead;
            for (size_t ph = 0; ph < s_; ++ph) {
                const float* src = phases.row(ph * out_ + o);
                size_t n = pad_ > ph ? (pad_ - ph + s_ - 1) / s_ : 0;
                for (size_t t = ph + n * s_ - pad_; t < len; t += s_, ++n) dst[t] = src[n];
            }
            if (reflect_left) dst[-1] = dst[1];
        });
        return y;
    }

private:
    size_t in_ = 0, out_ = 0, k_ = 0, s_ = 1, pad_ = 0;
    Conv conv_;
};

// ---------------------------------------------------------------------------
// Element-wise and normalization kernels
// ---------------------------------------------------------------------------
enum class Act { none, leaky, snake };

// Population mean and variance of one row.
inline void mean_var_scalar(const float* x, size_t n, double& mean, double& var) {
    double s = 0.0, q = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(x[i]);
    mean = s / static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(x[i]) - mean;
        q += d * d;
    }
    var = q / static_cast<double>(n);
}

// y = act((x - mean) * scale + shift). `param` is the leaky slope or the snake alpha.
inline void affine_act_scalar(const float* x, float* y, size_t n, float mean, float scale, float shift,
                              Act act, float param) {
    for (size_t i = 0; i < n; ++i) {
        float v = (x[i] - mean) * scale + shift;
        if (act == Act::leaky) {
            v = v < 0.0f ? v * param : v;
        } else if (act == Act::snake) {
            const float safe_a = (std::abs(param) < 1e-6f) ? 1e-6f : param;
            const float s = std::sin(safe_a * v);
            v += s * s / safe_a;
        }
        y[i] = v;
    }
}

#if ARCANE_VOICE_SIMD_X86
// Float lanes are folded into doubles every 256 samples to keep long rows accurate.
ARCANE_VOICE_TARGET_AVX2 inline void mean_var_avx2(const float* x, size_t n, double& mean, double& var) {
    const size_t n8 = n & ~size_t{7};
    double s = 0.0, q = 0.0;
    for (size_t i = 0; i < n8;) {
        const size_t e = std::min(n8, i + 256);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (; i + 32 <= e; i += 32) {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(x + i));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(x + i + 8));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(x + i + 16));
            a3 = _mm256_add_ps(a3, _mm256_loadu_ps(x + i + 24));
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        for (; i < e; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(x + i));
        s += static_cast<double>(simd::simd_detail::hsum256_ps(acc));
    }
    for (size_t i = n8; i < n; ++i) s += static_cast<double>(x[i]);
    mean = s / static_cast<double>(n);
    const __m256 m = _mm256_set1_ps(static_cast<float>(mean));
    for (size_t i = 0; i < n8;) {
        const size_t e = std::min(n8, i + 256);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (; i + 32 <= e; i += 32) {
            const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), m);
            const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(x + i + 8), m);
            const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(x + i + 16), m);
            const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(x + i + 24), m);
            a0 = _mm256_fmadd_ps(d0, d0, a0);
            a1 = _mm256_fmadd_ps(d1, d1, a1);
            a2 = _mm256_fmadd_ps(d2, d2, a2);
            a3 = _mm256_fmadd_ps(d3, d3, a3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        for (; i < e; i += 8) {
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), m);
            acc = _mm256_fmadd_ps(d, d, acc);
        }
        q += static_cast<double>(simd::simd_detail::hsum256_ps(acc));
    }
    for (size_t i = n8; i < n; ++i) {
        const double d = static_cast<double>(x[i]) - mean;
        q += d * d;
    }
    var = q / static_cast<double>(n);
}

// sin(x)^2 has period pi, so reduce to [-pi/2, pi/2] and ignore the sign.
ARCANE_VOICE_INLINE_AVX2 __m256 sin_squared_avx2(__m256 x) {
    const __m256 j = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.318309886183790672f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(j, _mm256_set1_ps(3.14159274101257324f), x);
    r = _mm256_fmadd_ps(j, _mm256_set1_ps(8.74227765734758577e-8f), r);
    const __m256 r2 = _mm256_mul_ps(r, r);
    __m256 p = _mm256_set1_ps(-2.50521083854417188e-8f);
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(2.75573192239858907e-6f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-1.98412698412698413e-4f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(8.33333333333333333e-3f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-1.66666666666666667e-1f));
    const __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(p, r2), r, r);
    __m256 res = _mm256_mul_ps(s, s);
    // Large |x| loses float range-reduction precision (and Inf/NaN follow std::sin).
    const __m256 abs_x = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    if (_mm256_movemask_ps(_mm256_cmp_ps(abs_x, _mm256_set1_ps(1e5f), _CMP_LT_OQ)) == 0xFF) {
        return res;
    }
    alignas(32) float in_lanes[8];
    alignas(32) float out_lanes[8];
    _mm256_store_ps(in_lanes, x);
    _mm256_store_ps(out_lanes, res);
    for (int k = 0; k < 8; ++k) {
        if (!(std::abs(in_lanes[k]) < 1e5f)) {
            const double sv = std::sin(static_cast<double>(in_lanes[k]));
            out_lanes[k] = static_cast<float>(sv * sv);
        }
    }
    return _mm256_load_ps(out_lanes);
}

ARCANE_VOICE_TARGET_AVX2 inline void affine_act_avx2(const float* x, float* y, size_t n, float mean,
                                                     float scale, float shift, Act act, float param) {
    const float safe_p = (act == Act::snake && std::abs(param) < 1e-6f) ? 1e-6f : param;
    const __m256 vm = _mm256_set1_ps(mean), vs = _mm256_set1_ps(scale), vo = _mm256_set1_ps(shift);
    const __m256 vp = _mm256_set1_ps(safe_p), vinv = _mm256_set1_ps(act == Act::snake ? 1.0f / safe_p : 0.0f);
    size_t i = 0;
    if (act == Act::snake) {
        for (; i + 16 <= n; i += 16) {
            __m256 v0 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm), vs, vo);
            __m256 v1 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vm), vs, vo);
            v0 = _mm256_fmadd_ps(sin_squared_avx2(_mm256_mul_ps(vp, v0)), vinv, v0);
            v1 = _mm256_fmadd_ps(sin_squared_avx2(_mm256_mul_ps(vp, v1)), vinv, v1);
            _mm256_storeu_ps(y + i, v0);
            _mm256_storeu_ps(y + i + 8, v1);
        }
    } else if (act == Act::leaky) {
        for (; i + 16 <= n; i += 16) {
            __m256 v0 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm), vs, vo);
            __m256 v1 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vm), vs, vo);
            v0 = _mm256_blendv_ps(v0, _mm256_mul_ps(v0, vp), v0);
            v1 = _mm256_blendv_ps(v1, _mm256_mul_ps(v1, vp), v1);
            _mm256_storeu_ps(y + i, v0);
            _mm256_storeu_ps(y + i + 8, v1);
        }
    } else {
        for (; i + 16 <= n; i += 16) {
            __m256 v0 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm), vs, vo);
            __m256 v1 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vm), vs, vo);
            _mm256_storeu_ps(y + i, v0);
            _mm256_storeu_ps(y + i + 8, v1);
        }
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm), vs, vo);
        if (act == Act::leaky) {
            v = _mm256_blendv_ps(v, _mm256_mul_ps(v, vp), v);
        } else if (act == Act::snake) {
            v = _mm256_fmadd_ps(sin_squared_avx2(_mm256_mul_ps(vp, v)), vinv, v);
        }
        _mm256_storeu_ps(y + i, v);
    }
    if (i < n) {
        alignas(32) float lanes[8] = {};
        const size_t m = n - i;
        for (size_t k = 0; k < m; ++k) lanes[k] = x[i + k];
        __m256 v = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_load_ps(lanes), vm), vs, vo);
        if (act == Act::leaky) {
            v = _mm256_blendv_ps(v, _mm256_mul_ps(v, vp), v);
        } else if (act == Act::snake) {
            v = _mm256_fmadd_ps(sin_squared_avx2(_mm256_mul_ps(vp, v)), vinv, v);
        }
        _mm256_store_ps(lanes, v);
        for (size_t k = 0; k < m; ++k) y[i + k] = lanes[k];
    }
}

ARCANE_VOICE_TARGET_AVX2 inline void exp_avx2(const float* x, float* y, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, simd::simd_detail::exp256_ps(_mm256_loadu_ps(x + i)));
    for (; i < n; ++i) y[i] = std::exp(x[i]);
}

ARCANE_VOICE_TARGET_AVX2 inline void add_row_avx2(float* p, const float* q, size_t n, float scale) {
    size_t t = 0;
    if (scale == 1.0f) {
        for (; t + 16 <= n; t += 16) {
            _mm256_storeu_ps(p + t, _mm256_add_ps(_mm256_loadu_ps(p + t), _mm256_loadu_ps(q + t)));
            _mm256_storeu_ps(p + t + 8, _mm256_add_ps(_mm256_loadu_ps(p + t + 8), _mm256_loadu_ps(q + t + 8)));
        }
        for (; t + 8 <= n; t += 8) {
            _mm256_storeu_ps(p + t, _mm256_add_ps(_mm256_loadu_ps(p + t), _mm256_loadu_ps(q + t)));
        }
        for (; t < n; ++t) p[t] = p[t] + q[t];
    } else {
        const __m256 vs = _mm256_set1_ps(scale);
        for (; t + 16 <= n; t += 16) {
            _mm256_storeu_ps(p + t, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(p + t), _mm256_loadu_ps(q + t)), vs));
            _mm256_storeu_ps(p + t + 8,
                             _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(p + t + 8), _mm256_loadu_ps(q + t + 8)), vs));
        }
        for (; t + 8 <= n; t += 8) {
            _mm256_storeu_ps(p + t, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(p + t), _mm256_loadu_ps(q + t)), vs));
        }
        for (; t < n; ++t) p[t] = (p[t] + q[t]) * scale;
    }
}
#endif

inline void mean_var(const float* x, size_t n, double& mean, double& var) {
#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) { mean_var_avx2(x, n, mean, var); return; }
#endif
    mean_var_scalar(x, n, mean, var);
}

inline void affine_act(const float* x, float* y, size_t n, float mean, float scale, float shift, Act act,
                       float param) {
#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) { affine_act_avx2(x, y, n, mean, scale, shift, act, param); return; }
#endif
    affine_act_scalar(x, y, n, mean, scale, shift, act, param);
}

inline void vexp(const float* x, float* y, size_t n) {
#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) { exp_avx2(x, y, n); return; }
#endif
    for (size_t i = 0; i < n; ++i) y[i] = std::exp(x[i]);
}

inline void leaky_relu(ThreadPool& pool, Mat& x, float slope) {
    pool.parallel_for(x.channels(), [&](size_t c) {
        affine_act(x.row(c), x.row(c), x.length(), 0.0f, 1.0f, 0.0f, Act::leaky, slope);
    });
}

// Layer norm across channels at each time step: y = norm(x) * scale[c] + shift[c].
inline void layer_norm(ThreadPool& pool, Mat& x, const float* scale, const float* shift, double eps) {
    constexpr size_t kChunk = 64;
    const size_t ch = x.channels(), len = x.length();
    pool.parallel_for((len + kChunk - 1) / kChunk, [&](size_t job) {
        const size_t t0 = job * kChunk, n = std::min(kChunk, len - t0);
        double mean[kChunk] = {}, var[kChunk] = {};
        for (size_t c = 0; c < ch; ++c) {
            const float* p = x.row(c) + t0;
            for (size_t i = 0; i < n; ++i) mean[i] += static_cast<double>(p[i]);
        }
        for (size_t i = 0; i < n; ++i) mean[i] /= static_cast<double>(ch);
        for (size_t c = 0; c < ch; ++c) {
            const float* p = x.row(c) + t0;
            for (size_t i = 0; i < n; ++i) {
                const double d = static_cast<double>(p[i]) - mean[i];
                var[i] += d * d;
            }
        }
        float m[kChunk], inv[kChunk];
        for (size_t i = 0; i < n; ++i) {
            m[i] = static_cast<float>(mean[i]);
            inv[i] = static_cast<float>(1.0 / std::sqrt(var[i] / static_cast<double>(ch) + eps));
        }
        for (size_t c = 0; c < ch; ++c) {
            float* p = x.row(c) + t0;
            for (size_t i = 0; i < n; ++i) p[i] = (p[i] - m[i]) * inv[i] * scale[c] + shift[c];
        }
    });
}

inline void add_in_place(ThreadPool& pool, Mat& a, const Mat& b, float scale = 1.0f) {
    if (a.channels() != b.channels() || a.length() != b.length()) {
        throw std::invalid_argument("kokoro: add shape mismatch");
    }
    const size_t len = a.length();
#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) {
        pool.parallel_for(a.channels(), [&](size_t c) { add_row_avx2(a.row(c), b.row(c), len, scale); });
        return;
    }
#endif
    pool.parallel_for(a.channels(), [&](size_t c) {
        float* p = a.row(c);
        const float* q = b.row(c);
        for (size_t t = 0; t < len; ++t) p[t] = (p[t] + q[t]) * scale;
    });
}

inline Mat concat_channels(ThreadPool& pool, std::initializer_list<const Mat*> parts) {
    size_t ch = 0;
    const size_t len = (*parts.begin())->length();
    std::vector<const float*> rows;
    for (const Mat* m : parts) {
        if (m->length() != len) throw std::invalid_argument("kokoro: concat length mismatch");
        ch += m->channels();
        for (size_t c = 0; c < m->channels(); ++c) rows.push_back(m->row(c));
    }
    Mat y(ch, len);
    pool.parallel_for(ch, [&](size_t c) { std::copy(rows[c], rows[c] + len, y.row(c)); });
    return y;
}

// Repeats column t of x `reps[t]` times (the duration alignment matrix product).
inline Mat repeat_columns(ThreadPool& pool, const Mat& x, const std::vector<size_t>& reps, size_t total) {
    if (reps.size() != x.length()) throw std::invalid_argument("kokoro: repeat_columns rep count mismatch");
    size_t sum = 0;
    for (size_t r : reps) {
        if (r > total || sum > total - r) throw std::invalid_argument("kokoro: repeat_columns total mismatch");
        sum += r;
    }
    if (sum != total) throw std::invalid_argument("kokoro: repeat_columns total mismatch");
    Mat y(x.channels(), total);
    pool.parallel_for(x.channels(), [&](size_t c) {
        const float* src = x.row(c);
        float* dst = y.row(c);
        for (size_t t = 0; t < reps.size(); ++t) dst = std::fill_n(dst, reps[t], src[t]);
    });
    return y;
}

// ---------------------------------------------------------------------------
// Bidirectional single-layer LSTM (PyTorch gate order: input, forget, cell, output)
// ---------------------------------------------------------------------------
class BiLstm {
public:
    static constexpr size_t kPanel = 64;

    struct Direction {
        Conv input;            // W_ih x + (b_ih + b_hh), evaluated for all steps at once
        std::vector<float> hh; // [rows / kPanel][hidden][kPanel]
    };

    BiLstm() = default;
    BiLstm(Direction fwd, Direction bwd, size_t hidden)
        : dir_{std::move(fwd), std::move(bwd)}, hidden_(hidden) {}

    static Direction make_direction(const std::vector<float>& w_ih, const std::vector<float>& w_hh,
                                    const std::vector<float>& b_ih, const std::vector<float>& b_hh,
                                    size_t in, size_t hidden) {
        const size_t rows = 4 * hidden;
        if (rows % kPanel != 0) throw std::invalid_argument("kokoro: LSTM hidden size must be a multiple of 16");
        std::vector<float> bias(rows);
        for (size_t i = 0; i < rows; ++i) bias[i] = b_ih[i] + b_hh[i];
        Direction d;
        d.input = Conv(w_ih.data(), bias.data(), rows, in);
        d.hh.resize(rows * hidden);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < hidden; ++c) {
                d.hh[(r / kPanel) * kPanel * hidden + c * kPanel + r % kPanel] = w_hh[r * hidden + c];
            }
        }
        return d;
    }

    // [in][T] -> [2 * hidden][T]
    Mat operator()(ThreadPool& pool, const Mat& x) const {
        const size_t len = x.length();
        const Mat gates[2] = {dir_[0].input(pool, x), dir_[1].input(pool, x)};
        Mat y(2 * hidden_, len);
        pool.parallel_for(2, [&](size_t d) {
#if ARCANE_VOICE_SIMD_X86
            if (simd::has_avx2_fma_f16c()) {
                run_dir_avx2(dir_[d].hh.data(), gates[d], y, d, hidden_, len);
                return;
            }
#endif
            run_dir_scalar(dir_[d].hh.data(), gates[d], y, d, hidden_, len);
        });
        return y;
    }

private:
    static void run_dir_scalar(const float* hh, const Mat& gates, Mat& y, size_t d, size_t hidden, size_t len) {
        std::vector<float> h(hidden, 0.0f), c(hidden, 0.0f), g(4 * hidden), e(4 * hidden);
        for (size_t step = 0; step < len; ++step) {
            const size_t t = d == 0 ? step : len - 1 - step;
            for (size_t r = 0; r < g.size(); ++r) g[r] = gates.row(r)[t];
            for (size_t r = 0; r < g.size(); r += kPanel) {
                const float* w = hh + r * hidden;
                float* dst = g.data() + r;
                for (size_t col = 0; col < hidden; ++col, w += kPanel) {
                    for (size_t rr = 0; rr < kPanel; ++rr) dst[rr] += w[rr] * h[col];
                }
            }
            for (size_t r = 0; r < g.size(); ++r) g[r] = r / hidden == 2 ? 2.0f * g[r] : -g[r];
            for (size_t r = 0; r < e.size(); ++r) e[r] = std::exp(g[r]);
            for (size_t i = 0; i < hidden; ++i) {
                c[i] = c[i] / (1.0f + e[hidden + i]) +
                       (1.0f - 2.0f / (1.0f + e[2 * hidden + i])) / (1.0f + e[i]);
                g[i] = 2.0f * c[i];
            }
            for (size_t i = 0; i < hidden; ++i) g[i] = std::exp(g[i]);
            for (size_t i = 0; i < hidden; ++i) {
                h[i] = (1.0f - 2.0f / (1.0f + g[i])) / (1.0f + e[3 * hidden + i]);
                y.row(d * hidden + i)[t] = h[i];
            }
        }
    }
#if ARCANE_VOICE_SIMD_X86
    ARCANE_VOICE_INLINE_AVX2 static void add_panel_avx2(const float* w, const float* h, size_t cols, float* y) {
        __m256 a[8];
        for (size_t i = 0; i < 8; ++i) a[i] = _mm256_loadu_ps(y + 8 * i);
        for (size_t c = 0; c < cols; ++c, w += kPanel) {
            const __m256 hv = _mm256_broadcast_ss(h + c);
            for (size_t i = 0; i < 8; ++i) a[i] = _mm256_fmadd_ps(hv, _mm256_loadu_ps(w + 8 * i), a[i]);
        }
        for (size_t i = 0; i < 8; ++i) _mm256_storeu_ps(y + 8 * i, a[i]);
    }
    ARCANE_VOICE_TARGET_AVX2 static void run_dir_avx2(const float* hh, const Mat& gates, Mat& y, size_t d,
                                                      size_t hidden, size_t len) {
        std::vector<float> h(hidden, 0.0f), c(hidden, 0.0f), g(4 * hidden), e(4 * hidden);
        for (size_t step = 0; step < len; ++step) {
            const size_t t = d == 0 ? step : len - 1 - step;
            for (size_t r = 0; r < g.size(); ++r) g[r] = gates.row(r)[t];
            for (size_t r = 0; r < g.size(); r += kPanel) {
                add_panel_avx2(hh + r * hidden, h.data(), hidden, g.data() + r);
            }
            for (size_t r = 0; r < g.size(); ++r) g[r] = r / hidden == 2 ? 2.0f * g[r] : -g[r];
            for (size_t r = 0; r + 8 <= e.size(); r += 8) {
                _mm256_storeu_ps(e.data() + r, simd::simd_detail::exp256_ps(_mm256_loadu_ps(g.data() + r)));
            }
            for (size_t i = 0; i < hidden; ++i) {
                c[i] = c[i] / (1.0f + e[hidden + i]) +
                       (1.0f - 2.0f / (1.0f + e[2 * hidden + i])) / (1.0f + e[i]);
                g[i] = 2.0f * c[i];
            }
            for (size_t i = 0; i + 8 <= hidden; i += 8) {
                _mm256_storeu_ps(g.data() + i, simd::simd_detail::exp256_ps(_mm256_loadu_ps(g.data() + i)));
            }
            for (size_t i = 0; i < hidden; ++i) {
                h[i] = (1.0f - 2.0f / (1.0f + g[i])) / (1.0f + e[3 * hidden + i]);
                y.row(d * hidden + i)[t] = h[i];
            }
        }
    }
#endif

    std::array<Direction, 2> dir_;
    size_t hidden_ = 0;
};

// ---------------------------------------------------------------------------
// Style-conditioned blocks
// ---------------------------------------------------------------------------

// Linear(style) -> per-channel (gamma, beta).
struct StyleAffine {
    std::vector<float> weight, bias; // [2C][S], [2C]
    size_t channels = 0, style_dim = 0;

    std::vector<float> operator()(const float* style) const {
        std::vector<float> gb = bias;
        simd::gemv_f32(weight.data(), style, gb.data(), 2 * channels, style_dim, true);
        return gb;
    }
};

// Instance norm over time, style affine, then activation (in == out is allowed).
inline void adain_act(ThreadPool& pool, const StyleAffine& fc, const float* style, const Mat& in, Mat& out,
                      Act act, float slope, const std::vector<float>* alpha = nullptr) {
    if (in.channels() != fc.channels || out.channels() != in.channels() || out.length() != in.length()) {
        throw std::invalid_argument("kokoro: adain shape mismatch");
    }
    const std::vector<float> gb = fc(style);
    const size_t ch = fc.channels;
    pool.parallel_for(ch, [&](size_t c) {
        double mean = 0.0, var = 0.0;
        mean_var(in.row(c), in.length(), mean, var);
        const float scale = static_cast<float>((1.0 + static_cast<double>(gb[c])) / std::sqrt(var + 1e-5));
        affine_act(in.row(c), out.row(c), in.length(), static_cast<float>(mean), scale, gb[ch + c], act,
                   alpha ? (*alpha)[c] : slope);
    });
}

// AdaIN residual block with LeakyReLU(0.2), optional 2x upsampling and learned shortcut.
struct AdainResBlock {
    StyleAffine norm1, norm2;
    Conv conv1, conv2, shortcut;
    bool has_shortcut = false;
    std::vector<float> pool_w, pool_b; // depthwise ConvTranspose1d(k=3, s=2, p=1, op=1): [C][3], [C]

    Mat operator()(ThreadPool& pool, const Mat& x, const float* style) const {
        const bool up = !pool_w.empty();
        Mat r(x.channels(), x.length());
        adain_act(pool, norm1, style, x, r, Act::leaky, 0.2f);
        Mat skip;
        if (up) {
            const size_t n = x.length();
            Mat r2(x.channels(), 2 * n), x2(x.channels(), 2 * n);
            pool.parallel_for(x.channels(), [&](size_t c) {
                const float *w = pool_w.data() + 3 * c, *p = r.row(c), *q = x.row(c);
                float *rd = r2.row(c), *xd = x2.row(c);
                for (size_t t = 0; t < n; ++t) {
                    rd[2 * t] = pool_b[c] + w[1] * p[t];
                    rd[2 * t + 1] = pool_b[c] + w[2] * p[t] + (t + 1 < n ? w[0] * p[t + 1] : 0.0f);
                    xd[2 * t] = xd[2 * t + 1] = q[t];
                }
            });
            r = std::move(r2);
            skip = std::move(x2);
        }
        r = conv1(pool, r);
        adain_act(pool, norm2, style, r, r, Act::leaky, 0.2f);
        r = conv2(pool, r);
        const Mat& base = up ? skip : x;
        constexpr float kInvSqrt2 = 0.70710678118654752f;
        if (has_shortcut) add_in_place(pool, r, shortcut(pool, base), kInvSqrt2);
        else add_in_place(pool, r, base, kInvSqrt2);
        return r;
    }
};

// iSTFTNet residual block: 3x (AdaIN, Snake, dilated conv, AdaIN, Snake, conv) + skip.
struct SnakeResBlock {
    struct Stage {
        StyleAffine norm1, norm2;
        std::vector<float> alpha1, alpha2;
        Conv conv1, conv2;
    };
    std::array<Stage, 3> stages;

    Mat operator()(ThreadPool& pool, const Mat& in, const float* style) const {
        Mat x, a(in.channels(), in.length()), b(in.channels(), in.length());
        const Mat* cur = &in;
        for (const Stage& s : stages) {
            adain_act(pool, s.norm1, style, *cur, a, Act::snake, 0.0f, &s.alpha1);
            s.conv1.apply(pool, a, b);
            adain_act(pool, s.norm2, style, b, b, Act::snake, 0.0f, &s.alpha2);
            if (cur == &in) {
                x = s.conv2(pool, b);
                add_in_place(pool, x, in);
                cur = &x;
            } else {
                s.conv2.apply(pool, b, a);
                add_in_place(pool, x, a);
            }
        }
        return x;
    }
};

// ---------------------------------------------------------------------------
// Deterministic Gaussian noise: SplitMix64 + Box-Muller, seeded per block so the stream
// does not depend on how blocks are scheduled over threads.
// ---------------------------------------------------------------------------
class NoiseGen {
public:
    explicit NoiseGen(uint64_t seed, uint64_t stream = 0) : s_(mix(seed ^ mix(stream + 0x9E3779B97F4A7C15ull))) {}

    double uniform() { // [0, 1)
        s_ += 0x9E3779B97F4A7C15ull;
        return static_cast<double>(mix(s_) >> 11) * 0x1.0p-53;
    }
    float gaussian() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double r = std::sqrt(-2.0 * std::log(1.0 - uniform()));
        const double a = 2.0 * kPi * uniform();
        spare_ = static_cast<float>(r * std::sin(a));
        has_spare_ = true;
        return static_cast<float>(r * std::cos(a));
    }

private:
    static uint64_t mix(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint64_t s_;
    float spare_ = 0.0f;
    bool has_spare_ = false;
};

// ---------------------------------------------------------------------------
// Tensor loading: exact-shape reads that remember which tensors were consumed.
// ---------------------------------------------------------------------------
class TensorBag {
public:
    explicit TensorBag(const std::string& path) : st_(path) {}

    std::vector<float> get(const std::string& name, const std::vector<int64_t>& shape) {
        const weights::TensorView v = st_.tensor(name, shape);
        if (v.dtype() != weights::DType::F32) throw std::invalid_argument("kokoro: expected F32 tensor: " + name);
        std::vector<float> out = v.read_f32();
        for (float f : out) {
            if (!std::isfinite(f)) throw std::invalid_argument("kokoro: non-finite value in tensor: " + name);
        }
        used_.insert(name);
        return out;
    }

    // Weight norm over dim 0, fused at load time: w = g * v / max(||v||, 1e-12).
    // Throws if a derived weight is not a finite float, even though every stored value is.
    std::vector<float> get_weight_norm(const std::string& prefix, const std::vector<int64_t>& shape) {
        std::vector<float> v = get(prefix + ".weight_v", shape);
        const std::vector<float> g = get(prefix + ".weight_g", {shape[0], 1, 1});
        const size_t per = v.size() / g.size();
        for (size_t o = 0; o < g.size(); ++o) {
            float* row = v.data() + o * per;
            double ss = 0.0;
            for (size_t i = 0; i < per; ++i) ss += static_cast<double>(row[i]) * static_cast<double>(row[i]);
            constexpr double kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
            const double scale_d = static_cast<double>(g[o]) / std::max(std::sqrt(ss), 1e-12);
            bool ok = true;
            if (std::isfinite(scale_d) && std::abs(scale_d) <= kFloatMax) {
                const float scale = static_cast<float>(scale_d);
                for (size_t i = 0; i < per; ++i) {
                    const float w = row[i] * scale;
                    ok = ok && std::isfinite(w);
                    row[i] = w;
                }
            } else {
                // A tiny or zero row: only the scale is out of float range, the product need not be.
                for (size_t i = 0; i < per && ok; ++i) {
                    const double wd = static_cast<double>(row[i]) * scale_d;
                    ok = std::isfinite(wd) && std::abs(wd) <= kFloatMax; // checked before narrowing
                    if (!ok) break;
                    const float w = static_cast<float>(wd);
                    ok = std::isfinite(w);
                    row[i] = w;
                }
            }
            if (!ok) {
                throw std::invalid_argument("kokoro: weight norm gives a non-finite or unrepresentable weight: " + prefix +
                                            " (row " + std::to_string(o) + ")");
            }
        }
        ++weight_norm_pairs_;
        return v;
    }

    size_t total() const noexcept { return st_.size(); }
    size_t used() const noexcept { return used_.size(); }
    size_t weight_norm_pairs() const noexcept { return weight_norm_pairs_; }
    std::vector<std::string> unused() const {
        std::vector<std::string> out;
        for (auto& n : st_.names()) if (!used_.count(n)) out.push_back(n);
        std::sort(out.begin(), out.end());
        return out;
    }

private:
    weights::SafeTensorsFile st_;
    std::unordered_set<std::string> used_;
    size_t weight_norm_pairs_ = 0;
};

inline weights::json_detail::JsonValue read_json_file(const std::string& path) {
    constexpr std::streamoff kMaxJsonBytes = 16 * 1024 * 1024;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("kokoro: cannot open " + path);
    const std::streamoff size = static_cast<std::streamoff>(f.tellg());
    if (size <= 0 || size > kMaxJsonBytes) {
        throw std::runtime_error("kokoro: json file empty, unreadable, or larger than 16 MiB: " + path);
    }
    f.seekg(0, std::ios::beg);
    std::string s(static_cast<size_t>(size), '\0');
    f.read(s.data(), static_cast<std::streamsize>(size));
    if (f.bad() || f.fail() || f.gcount() != static_cast<std::streamsize>(size)) {
        throw std::runtime_error("kokoro: failed reading json file: " + path);
    }
    weights::json_detail::Parser p(s.data(), s.data() + s.size());
    return p.parse_root();
}

// Excitation source constants matching hexgrad/kokoro SourceModuleHnNSF + SineGen defaults.
inline constexpr float kSourceAmp = 0.1f;
inline constexpr float kSourceVoicedNoiseStd = 0.003f; // SourceModuleHnNSF add_noise_std
inline constexpr float kSourceVoicedHz = 10.0f;
inline constexpr size_t kSourceHarmonics = 9;

inline float source_noise_std(bool voiced) noexcept {
    return voiced ? kSourceVoicedNoiseStd : (kSourceAmp / 3.0f);
}

// Unwrapped SineGen phase_low in cycles at each F0 frame i, matching upstream
// istftnet.py SineGen._f02sine:
//   rad = fmod(hz * (h+1) / sr, 1); rad[0] += rand_ini (h >= 1);
//   phase_low[i] = sum_{k<=i} rad_low[k] * upsample_scale.
// `phase_low` is intentionally NEVER wrapped modulo 1: linear interpolation between
// adjacent frames must never interpolate backwards across a cycle boundary.
inline std::vector<std::array<double, kSourceHarmonics>> sine_phase_low(const float* hz, size_t n, uint64_t seed,
                                                                        uint32_t sample_rate = 24000,
                                                                        double upsample_scale = 300.0) {
    std::vector<std::array<double, kSourceHarmonics>> phase_low(n);
    std::array<double, kSourceHarmonics> cur{}, rand_ini{};
    NoiseGen init(seed, ~uint64_t{0});
    for (size_t h = 1; h < kSourceHarmonics; ++h) rand_ini[h] = init.uniform();
    for (size_t i = 0; i < n; ++i) {
        for (size_t h = 0; h < kSourceHarmonics; ++h) {
            double r = std::fmod(static_cast<double>(hz[i]) * static_cast<double>(h + 1) /
                                     static_cast<double>(sample_rate),
                                 1.0);
            if (r < 0.0) r += 1.0;
            if (i == 0) r += rand_ini[h];
            cur[h] += r * upsample_scale;
            phase_low[i][h] = cur[h];
        }
    }
    return phase_low;
}

// PyTorch F.interpolate(..., mode='linear', align_corners=False) phase lookup at audio sample t.
inline double sine_cycles_at(const std::vector<std::array<double, kSourceHarmonics>>& phase_low, size_t t,
                             size_t h, size_t upsample_scale = 300) noexcept {
    const size_t n = phase_low.size();
    const double pos = (static_cast<double>(t) + 0.5) / static_cast<double>(upsample_scale) - 0.5;
    if (n == 0 || pos <= 0.0 || n == 1) return n == 0 ? 0.0 : phase_low[0][h];
    if (pos >= static_cast<double>(n - 1)) return phase_low[n - 1][h];
    const size_t i0 = static_cast<size_t>(std::floor(pos));
    const double f = pos - static_cast<double>(i0);
    return phase_low[i0][h] * (1.0 - f) + phase_low[i0 + 1][h] * f;
}

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace detail

// ---------------------------------------------------------------------------
// IPA -> Kokoro token ids, driven by the `vocab` table in config.json.
// ---------------------------------------------------------------------------
class KokoroTokenizer {
public:
    struct Encoded {
        std::vector<int> ids;             // no boundary padding
        std::vector<std::string> dropped; // symbols with no entry in the vocab
    };

    KokoroTokenizer() = default;

    explicit KokoroTokenizer(const weights::json_detail::JsonValue& vocab, size_t n_token = 178) {
        using Kind = weights::json_detail::JsonValue::Kind;
        if (vocab.kind != Kind::Object || vocab.obj.empty()) {
            throw std::runtime_error("kokoro: config vocab must be a non-empty object");
        }
        for (const auto& [sym, id] : vocab.obj) {
            const uint64_t v = id.as_u64();
            if (v == 0 || v >= n_token) throw std::runtime_error("kokoro: vocab id out of range for '" + sym + "'");
            ids_[sym] = static_cast<int>(v);
        }
    }

    size_t size() const noexcept { return ids_.size(); }
    int id(const std::string& symbol) const {
        const auto it = ids_.find(symbol);
        return it == ids_.end() ? -1 : it->second;
    }

    // Rewrites g2p_en output into the phoneme alphabet Kokoro was trained on: diphthongs
    // are single symbols, rhotic vowels are vowel + ɹ, and punctuation attaches to the
    // preceding word. g2p_en already emits Kokoro's single-token affricates (ʧ, ʤ) and OY
    // (Y) at the ARPAbet token level, so multi-codepoint sequences left here are genuine
    // cross-phone boundaries (T SH -> "tʃ" as two phones; AO + IH -> "ɔɪ" as two vowels)
    // and MUST NOT be collapsed into ʧ/ʤ/Y.
    static std::string to_kokoro_phonemes(std::string_view ipa) {
        static constexpr std::pair<std::string_view, std::string_view> kRules[] = {
            {"t͡ʃ", "ʧ"}, {"d͡ʒ", "ʤ"},
            {"eɪ", "A"}, {"aɪ", "I"}, {"oʊ", "O"}, {"aʊ", "W"}, {"əʊ", "Q"},
            {"ɝ", "ɜɹ"}, {"ɚ", "əɹ"}, {"g", "ɡ"},
        };
        std::string out;
        for (size_t i = 0; i < ipa.size();) {
            const std::string_view rest = ipa.substr(i);
            bool matched = false;
            for (const auto& [from, to] : kRules) {
                if (rest.starts_with(from)) {
                    out += to;
                    i += from.size();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            const size_t n = utf8_len(rest);
            const std::string_view sym = rest.substr(0, n);
            if (n == 1 && std::string_view(".,!?;:").find(sym[0]) != std::string_view::npos) {
                while (!out.empty() && out.back() == ' ') out.pop_back();
            } else if (sym == "\n" || sym == "\t" || sym == "\r") {
                out += ' ';
                i += n;
                continue;
            }
            out += sym;
            i += n;
        }
        return out;
    }

    Encoded encode(std::string_view ipa) const {
        const std::string ph = to_kokoro_phonemes(ipa);
        Encoded e;
        for (size_t i = 0; i < ph.size();) {
            const size_t n = utf8_len(std::string_view(ph).substr(i));
            const std::string sym = ph.substr(i, n);
            const int v = id(sym);
            if (v >= 0) e.ids.push_back(v);
            else e.dropped.push_back(sym);
            i += n;
        }
        // Leading / trailing spaces carry no content.
        const int space = id(" ");
        while (!e.ids.empty() && e.ids.back() == space) e.ids.pop_back();
        while (!e.ids.empty() && e.ids.front() == space) e.ids.erase(e.ids.begin());
        return e;
    }

    // Splits a long sequence into chunks of at most `max_ids`, preferring sentence ends,
    // then clause punctuation, then word boundaries.
    std::vector<std::vector<int>> split(const std::vector<int>& ids, size_t max_ids) const {
        if (max_ids == 0) throw std::invalid_argument("kokoro: max_ids must be > 0");
        const int space = id(" ");
        const std::array<std::vector<int>, 3> levels = {
            std::vector<int>{id("."), id("!"), id("?")}, std::vector<int>{id(","), id(";"), id(":")},
            std::vector<int>{space}};
        std::vector<std::vector<int>> out;
        size_t pos = 0;
        while (pos < ids.size()) {
            size_t end = std::min(ids.size(), pos + max_ids);
            if (end < ids.size()) {
                bool found = false;
                for (const auto& stops : levels) {
                    for (size_t e = end; e > pos && !found; --e) {
                        if (std::find(stops.begin(), stops.end(), ids[e - 1]) != stops.end()) {
                            end = e;
                            found = true;
                        }
                    }
                    if (found) break;
                }
            }
            size_t a = pos, b = end;
            while (a < b && ids[a] == space) ++a;
            while (b > a && ids[b - 1] == space) --b;
            if (b > a) {
                out.emplace_back(ids.begin() + static_cast<std::ptrdiff_t>(a),
                                 ids.begin() + static_cast<std::ptrdiff_t>(b));
            }
            pos = end;
        }
        return out;
    }

private:
    static size_t utf8_len(std::string_view s) noexcept {
        const auto c = static_cast<unsigned char>(s[0]);
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        return std::min(n, s.size());
    }

    std::unordered_map<std::string, int> ids_;
};

struct KokoroOptions {
    size_t threads = 0; // 0 = one per physical core, up to 16
};

struct SynthOptions {
    float speed = 1.0f;
    uint64_t seed = 0; // excitation noise seed
};

struct StageTimings {
    double bert_ms = 0, prosody_ms = 0, decoder_ms = 0, generator_ms = 0, total_ms = 0;
};

struct SynthResult {
    std::vector<float> samples; // mono, 24 kHz
    uint32_t sample_rate = 24000;
    std::vector<int> durations;        // decoder frames per token, including both pad tokens
    std::vector<std::string> dropped;  // phoneme symbols the vocab does not cover
    std::string phonemes;
    size_t tokens = 0;
    StageTimings timings;

    double seconds() const noexcept { return static_cast<double>(samples.size()) / sample_rate; }
};

// ---------------------------------------------------------------------------
// Kokoro-82M model. Loading either yields a complete model or throws. A single instance
// runs one synthesis at a time; it is not safe to call synthesize() concurrently.
// ---------------------------------------------------------------------------
class KokoroTTS {
public:
    static constexpr uint32_t kSampleRate = 24000;
    static constexpr size_t kMaxTokens = 510;      // 512 positions minus the two pad tokens
    static constexpr size_t kSamplesPerFrame = 600; // 25 ms per duration unit
    static constexpr size_t kMaxFrames = 12000;     // 5 min per chunk, bounds memory
    static constexpr size_t kVoiceRows = 510;
    static constexpr size_t kStyle = 128;

    explicit KokoroTTS(const std::string& model_dir, KokoroOptions opt = {})
        : dir_(model_dir), pool_(opt.threads ? std::clamp<size_t>(opt.threads, 1, 256)
                                           : detail::default_threads()) {
        check_config();
        detail::TensorBag bag(dir_ + "/kokoro-v1_0.safetensors");
        load_bert(bag);
        load_predictor(bag);
        load_text_encoder(bag);
        load_decoder(bag);
        load_generator(bag);
        tensors_total_ = bag.total();
        tensors_used_ = bag.used();
        weight_norm_pairs_ = bag.weight_norm_pairs();
        unused_tensors_ = bag.unused();
    }

    const KokoroTokenizer& tokenizer() const noexcept { return tokenizer_; }
    size_t threads() const noexcept { return pool_.size(); }
    size_t tensors_total() const noexcept { return tensors_total_; }
    size_t tensors_used() const noexcept { return tensors_used_; }
    size_t weight_norm_pairs() const noexcept { return weight_norm_pairs_; }
    const std::vector<std::string>& unused_tensors() const noexcept { return unused_tensors_; }

    // Loads voices/<name>.safetensors on first use and caches it.
    void load_voice(const std::string& name) {
        if (voices_.count(name)) return;
        const bool safe = !name.empty() && std::all_of(name.begin(), name.end(), [](unsigned char c) {
            return std::isalnum(c) || c == '_' || c == '-';
        });
        if (!safe) throw std::invalid_argument("kokoro: invalid voice name '" + name + "'");
        const weights::SafeTensorsFile st(dir_ + "/voices/" + name + ".safetensors");
        const weights::TensorView view = st.tensor("voice", {static_cast<int64_t>(kVoiceRows), 1, 256});
        if (view.dtype() != weights::DType::F32) {
            throw std::invalid_argument("kokoro: expected F32 voice tensor: " + name);
        }
        std::vector<float> v = view.read_f32();
        for (float f : v) {
            if (!std::isfinite(f)) throw std::runtime_error("kokoro: non-finite value in voice " + name);
        }
        voices_[name] = std::move(v);
    }

    SynthResult synthesize_text(const g2p::G2P& g2p, const std::string& text, const std::string& voice,
                                const SynthOptions& opt = {}) {
        return synthesize_ipa(g2p.text_to_ipa(text), voice, opt);
    }

    // Long inputs are split into chunks at punctuation and the audio is concatenated.
    SynthResult synthesize_ipa(const std::string& ipa, const std::string& voice, const SynthOptions& opt = {}) {
        const auto t0 = std::chrono::steady_clock::now();
        const KokoroTokenizer::Encoded enc = tokenizer_.encode(ipa);
        if (enc.ids.empty()) throw std::invalid_argument("kokoro: nothing to speak (no known phonemes)");
        SynthResult all;
        for (const auto& chunk : tokenizer_.split(enc.ids, kMaxTokens)) {
            SynthResult r = synthesize_ids(chunk, voice, opt);
            all.samples.insert(all.samples.end(), r.samples.begin(), r.samples.end());
            all.durations.insert(all.durations.end(), r.durations.begin(), r.durations.end());
            all.tokens += r.tokens;
            all.timings.bert_ms += r.timings.bert_ms;
            all.timings.prosody_ms += r.timings.prosody_ms;
            all.timings.decoder_ms += r.timings.decoder_ms;
            all.timings.generator_ms += r.timings.generator_ms;
        }
        all.dropped = enc.dropped;
        all.phonemes = KokoroTokenizer::to_kokoro_phonemes(ipa);
        all.timings.total_ms = detail::ms_since(t0);
        return all;
    }

    // One chunk of 1..510 unpadded phoneme ids in [1, 177] (0 is reserved for the internal
    // boundary pads, which synthesize_ids adds on both sides itself).
    SynthResult synthesize_ids(const std::vector<int>& ids, const std::string& voice, const SynthOptions& opt = {}) {
        using namespace detail;
        if (ids.empty() || ids.size() > kMaxTokens) {
            throw std::invalid_argument("kokoro: token count must be in [1, 510]");
        }
        for (int id : ids) {
            if (id <= 0 || static_cast<size_t>(id) >= kVocab) {
                throw std::invalid_argument("kokoro: token id must be in [1, 177] (unpadded, nonzero)");
            }
        }
        if (!(opt.speed >= 0.25f && opt.speed <= 4.0f)) {
            throw std::invalid_argument("kokoro: speed must be in [0.25, 4.0]");
        }
        load_voice(voice);
        ScopedMatCache mat_cache_guard(mat_cache_);
        const float* ref = voices_.at(voice).data() + std::min(ids.size() - 1, kVoiceRows - 1) * 2 * kStyle;
        const float* s_dec = ref;           // first half: decoder / timbre style
        const float* s_pred = ref + kStyle; // second half: prosody style

        std::vector<int> tokens;
        tokens.reserve(ids.size() + 2);
        tokens.push_back(0);
        tokens.insert(tokens.end(), ids.begin(), ids.end());
        tokens.push_back(0);

        SynthResult res;
        res.tokens = ids.size();
        const auto t0 = std::chrono::steady_clock::now();
        const Mat d_en = bert_proj_(pool_, run_bert(tokens));
        res.timings.bert_ms = ms_since(t0);

        // Prosody: durations, then pitch and energy at two values per frame.
        const auto t1 = std::chrono::steady_clock::now();
        const Mat d = run_duration_encoder(d_en, s_pred);
        const std::vector<size_t> dur = predict_durations(d, opt.speed);
        size_t frames = 0;
        for (size_t v : dur) frames += v;
        if (frames > kMaxFrames) throw std::runtime_error("kokoro: predicted audio is too long");
        const Mat shared = shared_lstm_(pool_, repeat_columns(pool_, d, dur, frames));
        const Mat f0 = run_curve(f0_blocks_, f0_proj_, shared, s_pred);
        const Mat energy = run_curve(n_blocks_, n_proj_, shared, s_pred);
        const Mat asr = repeat_columns(pool_, run_text_encoder(tokens), dur, frames);
        res.timings.prosody_ms = ms_since(t1);

        const auto t2 = std::chrono::steady_clock::now();
        Mat x = run_decoder(asr, f0, energy, s_dec);
        res.timings.decoder_ms = ms_since(t2);

        const auto t3 = std::chrono::steady_clock::now();
        res.samples = run_generator(std::move(x), f0, s_dec, opt.seed);
        res.timings.generator_ms = ms_since(t3);
        for (float v : res.samples) {
            if (!std::isfinite(v)) throw std::runtime_error("kokoro: non-finite output sample");
        }
        res.durations.assign(dur.begin(), dur.end());
        res.timings.total_ms = ms_since(t0);
        return res;
    }

private:
    using Mat = detail::Mat;
    using Conv = detail::Conv;
    using Bag = detail::TensorBag;

    static constexpr size_t kVocab = 178;
    static constexpr size_t kBert = 768, kBertEmb = 128, kBertFfn = 2048, kHeads = 12, kBertLayers = 12;
    static constexpr size_t kHidden = 512;
    static constexpr size_t kMaxDur = 50;
    static constexpr size_t kNfft = 20, kHop = 5, kBins = kNfft / 2 + 1;
    static constexpr size_t kF0Upsample = 300; // F0 values are 80 Hz, audio is 24 kHz
    static constexpr size_t kHarmonics = 9;
    static constexpr std::array<size_t, 2> kUpRates = {10, 6}, kUpKernels = {20, 12};
    static constexpr std::array<size_t, 3> kResKernels = {3, 7, 11}, kResDilations = {1, 3, 5};

    // ---- Loading ----------------------------------------------------------

    void check_config() {
        const auto cfg = detail::read_json_file(dir_ + "/config.json");
        auto expect = [](const weights::json_detail::JsonValue& o, const char* key, uint64_t want) {
            const uint64_t got = o.at(key).as_u64();
            if (got != want) {
                throw std::runtime_error(std::string("kokoro: unsupported config ") + key + "=" + std::to_string(got));
            }
        };
        auto expect_list = [](const weights::json_detail::JsonValue& o, const char* key, const auto& want) {
            const auto& a = o.at(key).arr;
            bool ok = a.size() == want.size();
            for (size_t i = 0; ok && i < want.size(); ++i) ok = a[i].as_u64() == want[i];
            if (!ok) throw std::runtime_error(std::string("kokoro: unsupported config ") + key);
        };
        expect(cfg, "n_token", kVocab);
        expect(cfg, "hidden_dim", kHidden);
        expect(cfg, "style_dim", kStyle);
        expect(cfg, "n_layer", 3);
        expect(cfg, "max_dur", kMaxDur);
        expect(cfg, "text_encoder_kernel_size", 5);
        const auto& pl = cfg.at("plbert");
        expect(pl, "hidden_size", kBert);
        expect(pl, "num_attention_heads", kHeads);
        expect(pl, "intermediate_size", kBertFfn);
        expect(pl, "num_hidden_layers", kBertLayers);
        expect(pl, "max_position_embeddings", kMaxTokens + 2);
        const auto& net = cfg.at("istftnet");
        expect(net, "gen_istft_n_fft", kNfft);
        expect(net, "gen_istft_hop_size", kHop);
        expect_list(net, "upsample_rates", kUpRates);
        expect_list(net, "upsample_kernel_sizes", kUpKernels);
        expect_list(net, "resblock_kernel_sizes", kResKernels);
        expect(net, "upsample_initial_channel", 512);
        const auto& dils = net.at("resblock_dilation_sizes");
        bool dils_ok = dils.kind == weights::json_detail::JsonValue::Kind::Array && dils.arr.size() == 3;
        for (size_t i = 0; dils_ok && i < 3; ++i) {
            const auto& row = dils.arr[i];
            dils_ok = row.kind == weights::json_detail::JsonValue::Kind::Array && row.arr.size() == 3 &&
                      row.arr[0].as_u64() == 1 && row.arr[1].as_u64() == 3 && row.arr[2].as_u64() == 5;
        }
        if (!dils_ok) throw std::runtime_error("kokoro: unsupported config resblock_dilation_sizes");
        tokenizer_ = KokoroTokenizer(cfg.at("vocab"), kVocab);
    }

    static std::vector<int64_t> dims(std::initializer_list<size_t> d) {
        std::vector<int64_t> v;
        for (size_t x : d) v.push_back(static_cast<int64_t>(x));
        return v;
    }

    static Conv linear(Bag& b, const std::string& p, size_t in, size_t out) {
        const auto w = b.get(p + ".weight", dims({out, in}));
        return Conv(w.data(), b.get(p + ".bias", dims({out})).data(), out, in);
    }

    // Weight-normalized Conv1d with "same" padding.
    static Conv conv_wn(Bag& b, const std::string& p, size_t in, size_t out, size_t k, size_t dil = 1,
                        bool bias = true) {
        const auto w = b.get_weight_norm(p, dims({out, in, k}));
        const auto bv = bias ? b.get(p + ".bias", dims({out})) : std::vector<float>(out, 0.0f);
        return Conv(w.data(), bv.data(), out, in, k, dil, (k - 1) * dil / 2);
    }

    static detail::StyleAffine style_affine(Bag& b, const std::string& p, size_t ch) {
        detail::StyleAffine a;
        a.channels = ch;
        a.style_dim = kStyle;
        a.weight = b.get(p + ".fc.weight", dims({2 * ch, kStyle}));
        a.bias = b.get(p + ".fc.bias", dims({2 * ch}));
        return a;
    }

    static detail::BiLstm lstm(Bag& b, const std::string& p, size_t in, size_t hidden = kHidden / 2) {
        auto dir = [&](const std::string& sfx) {
            const auto wi = b.get(p + ".weight_ih_l0" + sfx, dims({4 * hidden, in}));
            const auto wh = b.get(p + ".weight_hh_l0" + sfx, dims({4 * hidden, hidden}));
            const auto bi = b.get(p + ".bias_ih_l0" + sfx, dims({4 * hidden}));
            const auto bh = b.get(p + ".bias_hh_l0" + sfx, dims({4 * hidden}));
            return detail::BiLstm::make_direction(wi, wh, bi, bh, in, hidden);
        };
        auto fwd = dir("");
        auto bwd = dir("_reverse");
        return detail::BiLstm(std::move(fwd), std::move(bwd), hidden);
    }

    static detail::AdainResBlock adain_block(Bag& b, const std::string& p, size_t in, size_t out, bool up) {
        detail::AdainResBlock r;
        r.norm1 = style_affine(b, p + ".norm1", in);
        r.norm2 = style_affine(b, p + ".norm2", out);
        r.conv1 = conv_wn(b, p + ".conv1", in, out, 3);
        r.conv2 = conv_wn(b, p + ".conv2", out, out, 3);
        r.has_shortcut = in != out;
        if (r.has_shortcut) r.shortcut = conv_wn(b, p + ".conv1x1", in, out, 1, 1, false);
        if (up) {
            r.pool_w = b.get_weight_norm(p + ".pool", dims({in, 1, 3}));
            r.pool_b = b.get(p + ".pool.bias", dims({in}));
        }
        return r;
    }

    static detail::SnakeResBlock snake_block(Bag& b, const std::string& p, size_t ch, size_t k) {
        detail::SnakeResBlock r;
        for (size_t i = 0; i < 3; ++i) {
            const std::string n = "." + std::to_string(i);
            auto& s = r.stages[i];
            s.norm1 = style_affine(b, p + ".adain1" + n, ch);
            s.norm2 = style_affine(b, p + ".adain2" + n, ch);
            s.alpha1 = b.get(p + ".alpha1" + n, dims({1, ch, 1}));
            s.alpha2 = b.get(p + ".alpha2" + n, dims({1, ch, 1}));
            s.conv1 = conv_wn(b, p + ".convs1" + n, ch, ch, k, kResDilations[i]);
            s.conv2 = conv_wn(b, p + ".convs2" + n, ch, ch, k);
        }
        return r;
    }

    void load_bert(Bag& b) {
        const std::string e = "bert.module.embeddings.";
        const std::string l = "bert.module.encoder.albert_layer_groups.0.albert_layers.0.";
        emb_word_ = b.get(e + "word_embeddings.weight", dims({kVocab, kBertEmb}));
        emb_pos_ = b.get(e + "position_embeddings.weight", dims({kMaxTokens + 2, kBertEmb}));
        emb_type_ = b.get(e + "token_type_embeddings.weight", dims({2, kBertEmb}));
        emb_ln_w_ = b.get(e + "LayerNorm.weight", dims({kBertEmb}));
        emb_ln_b_ = b.get(e + "LayerNorm.bias", dims({kBertEmb}));
        bert_in_ = linear(b, "bert.module.encoder.embedding_hidden_mapping_in", kBertEmb, kBert);
        bert_q_ = linear(b, l + "attention.query", kBert, kBert);
        bert_k_ = linear(b, l + "attention.key", kBert, kBert);
        bert_v_ = linear(b, l + "attention.value", kBert, kBert);
        bert_o_ = linear(b, l + "attention.dense", kBert, kBert);
        attn_ln_w_ = b.get(l + "attention.LayerNorm.weight", dims({kBert}));
        attn_ln_b_ = b.get(l + "attention.LayerNorm.bias", dims({kBert}));
        bert_ffn_ = linear(b, l + "ffn", kBert, kBertFfn);
        bert_ffn_out_ = linear(b, l + "ffn_output", kBertFfn, kBert);
        ffn_ln_w_ = b.get(l + "full_layer_layer_norm.weight", dims({kBert}));
        ffn_ln_b_ = b.get(l + "full_layer_layer_norm.bias", dims({kBert}));
        bert_proj_ = linear(b, "bert_encoder.module", kBert, kHidden);
    }

    void load_predictor(Bag& b) {
        const std::string p = "predictor.module.";
        for (size_t i = 0; i < 3; ++i) {
            dur_lstm_[i] = lstm(b, p + "text_encoder.lstms." + std::to_string(2 * i), kHidden + kStyle);
            dur_norm_[i] = style_affine(b, p + "text_encoder.lstms." + std::to_string(2 * i + 1), kHidden);
        }
        pred_lstm_ = lstm(b, p + "lstm", kHidden + kStyle);
        dur_proj_ = linear(b, p + "duration_proj.linear_layer", kHidden, kMaxDur);
        shared_lstm_ = lstm(b, p + "shared", kHidden + kStyle);
        auto curve = [&](const std::string& n, std::array<detail::AdainResBlock, 3>& blocks, Conv& proj) {
            blocks[0] = adain_block(b, p + n + ".0", kHidden, kHidden, false);
            blocks[1] = adain_block(b, p + n + ".1", kHidden, kHidden / 2, true);
            blocks[2] = adain_block(b, p + n + ".2", kHidden / 2, kHidden / 2, false);
            const auto w = b.get(p + n + "_proj.weight", dims({1, kHidden / 2, 1}));
            proj = Conv(w.data(), b.get(p + n + "_proj.bias", dims({1})).data(), 1, kHidden / 2);
        };
        curve("F0", f0_blocks_, f0_proj_);
        curve("N", n_blocks_, n_proj_);
    }

    void load_text_encoder(Bag& b) {
        const std::string p = "text_encoder.module.";
        text_emb_ = b.get(p + "embedding.weight", dims({kVocab, kHidden}));
        for (size_t i = 0; i < 3; ++i) {
            const std::string c = p + "cnn." + std::to_string(i);
            text_conv_[i] = conv_wn(b, c + ".0", kHidden, kHidden, 5);
            text_ln_w_[i] = b.get(c + ".1.gamma", dims({kHidden}));
            text_ln_b_[i] = b.get(c + ".1.beta", dims({kHidden}));
        }
        text_lstm_ = lstm(b, p + "lstm", kHidden);
    }

    void load_decoder(Bag& b) {
        const std::string p = "decoder.module.";
        auto halver = [&](const std::string& n) {
            const auto w = b.get_weight_norm(p + n, dims({1, 1, 3}));
            return detail::StridedConv(w.data(), b.get(p + n + ".bias", dims({1})).data(), 1, 1, 3, 2, 1);
        };
        f0_down_ = halver("F0_conv");
        n_down_ = halver("N_conv");
        asr_res_ = conv_wn(b, p + "asr_res.0", kHidden, 64, 1);
        dec_encode_ = adain_block(b, p + "encode", kHidden + 2, 1024, false);
        for (size_t i = 0; i < 4; ++i) {
            dec_blocks_[i] = adain_block(b, p + "decode." + std::to_string(i), 1024 + 64 + 2,
                                         i == 3 ? 512 : 1024, i == 3);
        }
    }

    void load_generator(Bag& b) {
        const std::string p = "decoder.module.generator.";
        src_w_ = b.get(p + "m_source.l_linear.weight", dims({1, kHarmonics}));
        src_b_ = b.get(p + "m_source.l_linear.bias", dims({1}))[0];
        for (size_t i = 0; i < 2; ++i) {
            const std::string n = "." + std::to_string(i);
            const size_t in = 512 >> i, ch = 256 >> i, rate = kUpRates[i], k = kUpKernels[i];
            // Noise branch: strided down to this stage's rate, or 1x1 at the final rate.
            const size_t ds = i == 0 ? kUpRates[1] : 1, nk = i == 0 ? 2 * ds : 1, np = i == 0 ? (ds + 1) / 2 : 0;
            const auto nw = b.get(p + "noise_convs" + n + ".weight", dims({ch, 2 * kBins, nk}));
            const auto nb = b.get(p + "noise_convs" + n + ".bias", dims({ch}));
            noise_convs_[i] = detail::StridedConv(nw.data(), nb.data(), ch, 2 * kBins, nk, ds, np);
            noise_res_[i] = snake_block(b, p + "noise_res" + n, ch, i == 0 ? 7 : 11);
            const auto uw = b.get_weight_norm(p + "ups" + n, dims({in, ch, k}));
            ups_[i] = detail::ConvTranspose(uw, b.get(p + "ups" + n + ".bias", dims({ch})), in, ch, k, rate,
                                            (k - rate) / 2);
            for (size_t j = 0; j < 3; ++j) {
                res_blocks_[i][j] = snake_block(b, p + "resblocks." + std::to_string(3 * i + j), ch, kResKernels[j]);
            }
        }
        conv_post_ = conv_wn(b, p + "conv_post", 128, 2 * kBins, 7);

        // 20-point windowed DFT bases for the forward STFT and inverse STFT.
        const std::vector<float> win = simd::hann_window(kNfft);
        std::vector<float> fwd(2 * kBins * kNfft), inv(kNfft * 2 * kBins);
        for (size_t k = 0; k < kBins; ++k) {
            const bool edge = k == 0 || k == kNfft / 2; // DC and Nyquist are purely real
            for (size_t n = 0; n < kNfft; ++n) {
                const double a = 2.0 * detail::kPi * static_cast<double>(k * n % kNfft) / kNfft;
                const double w = static_cast<double>(win[n]);
                fwd[k * kNfft + n] = static_cast<float>(w * std::cos(a));
                fwd[(kBins + k) * kNfft + n] = edge ? 0.0f : static_cast<float>(-w * std::sin(a));
                const double c = w * (edge ? 1.0 : 2.0) / kNfft;
                inv[n * 2 * kBins + k] = static_cast<float>(c * std::cos(a));
                inv[n * 2 * kBins + kBins + k] = edge ? 0.0f : static_cast<float>(-c * std::sin(a));
            }
        }
        stft_ = detail::StridedConv(fwd.data(), nullptr, 2 * kBins, 1, kNfft, kHop, 0);
        istft_ = Conv(inv.data(), nullptr, kNfft, 2 * kBins);
        for (size_t n = 0; n < kNfft; ++n) win_sq_[n] = win[n] * win[n];
    }

    // ---- Forward passes ----------------------------------------------------

    Mat run_bert(const std::vector<int>& tokens) {
        using namespace detail;
        const size_t len = tokens.size();
        Mat e(kBertEmb, len);
        for (size_t c = 0; c < kBertEmb; ++c) {
            float* r = e.row(c);
            for (size_t t = 0; t < len; ++t) {
                r[t] = emb_word_[static_cast<size_t>(tokens[t]) * kBertEmb + c] + emb_pos_[t * kBertEmb + c] +
                       emb_type_[c];
            }
        }
        layer_norm(pool_, e, emb_ln_w_.data(), emb_ln_b_.data(), 1e-12);
        Mat h = bert_in_(pool_, e);
        Mat ctx(kBert, len), ffn(kBertFfn, len);
        for (size_t layer = 0; layer < kBertLayers; ++layer) {
            self_attention(h, ctx);
            add_in_place(pool_, h, bert_o_(pool_, ctx));
            layer_norm(pool_, h, attn_ln_w_.data(), attn_ln_b_.data(), 1e-12);
            bert_ffn_.apply(pool_, h, ffn);
            // PLBERT (HF AlbertConfig default hidden_act="gelu") uses exact erf GELU, not tanh approx.
            pool_.parallel_for(kBertFfn, [&](size_t c) {
                float* f = ffn.row(c);
                for (size_t t = 0; t < len; ++t) {
                    f[t] = 0.5f * f[t] * (1.0f + std::erff(f[t] * 0.7071067811865475244f));
                }
            });
            add_in_place(pool_, h, bert_ffn_out_(pool_, ffn));
            layer_norm(pool_, h, ffn_ln_w_.data(), ffn_ln_b_.data(), 1e-12);
        }
        return h;
    }

    void self_attention(const Mat& h, Mat& ctx) {
        using namespace detail;
        constexpr size_t dh = kBert / kHeads;
        const size_t len = h.length();
        const Mat q = bert_q_(pool_, h), k = bert_k_(pool_, h), v = bert_v_(pool_, h);
        Mat att(kHeads * len, len); // per head: [key][query], softmax over keys
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        pool_.parallel_for(kHeads, [&](size_t head) {
            const size_t base = head * dh;
            const size_t key_groups = (len + kMR - 1) / kMR, ctx_groups = dh / kMR;
            std::vector<float> pk(key_groups * kMR * dh, 0.0f), pv(ctx_groups * kMR * len);
            for (size_t c = 0; c < dh; ++c) {
                const float* kr = k.row(base + c);
                for (size_t t = 0; t < len; ++t) pk[(t / kMR) * kMR * dh + c * kMR + t % kMR] = kr[t] * scale;
                const float* vr = v.row(base + c);
                for (size_t t = 0; t < len; ++t) pv[(c / kMR) * kMR * len + t * kMR + c % kMR] = vr[t];
            }
            float* a = att.row(head * len);
            const size_t as = att.stride();
            conv_region(q.row(base), q.stride(), dh, 1, 1, pk.data(), nullptr, len, a, as, 0, key_groups, 0, len);
            std::vector<float> peak(a, a + len), sum(len, 0.0f);
            for (size_t i = 1; i < len; ++i) {
                for (size_t t = 0; t < len; ++t) peak[t] = std::max(peak[t], a[i * as + t]);
            }
            for (size_t i = 0; i < len; ++i) {
                float* r = a + i * as;
                for (size_t t = 0; t < len; ++t) r[t] -= peak[t];
                vexp(r, r, len);
                for (size_t t = 0; t < len; ++t) sum[t] += r[t];
            }
            for (size_t t = 0; t < len; ++t) sum[t] = 1.0f / sum[t];
            for (size_t i = 0; i < len; ++i) {
                for (size_t t = 0; t < len; ++t) a[i * as + t] *= sum[t];
            }
            conv_region(a, as, len, 1, 1, pv.data(), nullptr, dh, ctx.row(base), ctx.stride(), 0, ctx_groups, 0, len);
        });
    }

    static Mat append_style(const Mat& x, const float* style) {
        Mat y(x.channels() + kStyle, x.length());
        for (size_t c = 0; c < x.channels(); ++c) std::copy(x.row(c), x.row(c) + x.length(), y.row(c));
        for (size_t c = 0; c < kStyle; ++c) std::fill_n(y.row(x.channels() + c), x.length(), style[c]);
        return y;
    }

    // 3x (BiLSTM, AdaLayerNorm), with the style re-appended after each stage -> [640][T].
    Mat run_duration_encoder(const Mat& d_en, const float* style) {
        Mat x = append_style(d_en, style);
        for (size_t i = 0; i < 3; ++i) {
            Mat y = dur_lstm_[i](pool_, x);
            std::vector<float> gb = dur_norm_[i](style);
            for (size_t c = 0; c < kHidden; ++c) gb[c] += 1.0f;
            detail::layer_norm(pool_, y, gb.data(), gb.data() + kHidden, 1e-5);
            x = append_style(y, style);
        }
        return x;
    }

    std::vector<size_t> predict_durations(const Mat& d, float speed) {
        const Mat logits = dur_proj_(pool_, pred_lstm_(pool_, d));
        std::vector<size_t> dur(d.length());
        for (size_t t = 0; t < dur.size(); ++t) {
            float s = 0.0f;
            for (size_t c = 0; c < kMaxDur; ++c) {
                const float lg = logits.row(c)[t];
                if (!std::isfinite(lg)) throw std::runtime_error("kokoro: non-finite duration logit");
                s += 1.0f / (1.0f + std::exp(-lg));
            }
            if (!std::isfinite(s)) throw std::runtime_error("kokoro: non-finite duration");
            const float rounded = std::nearbyint(s / speed);
            if (!std::isfinite(rounded)) throw std::runtime_error("kokoro: non-finite rounded duration");
            dur[t] = static_cast<size_t>(std::max(1.0f, rounded));
        }
        return dur;
    }

    Mat run_curve(const std::array<detail::AdainResBlock, 3>& blocks, const Conv& proj, const Mat& shared,
                  const float* style) {
        Mat x = blocks[0](pool_, shared, style);
        x = blocks[1](pool_, x, style);
        x = blocks[2](pool_, x, style);
        return proj(pool_, x);
    }

    Mat run_text_encoder(const std::vector<int>& tokens) {
        const size_t len = tokens.size();
        Mat x(kHidden, len);
        for (size_t c = 0; c < kHidden; ++c) {
            for (size_t t = 0; t < len; ++t) x.row(c)[t] = text_emb_[static_cast<size_t>(tokens[t]) * kHidden + c];
        }
        for (size_t i = 0; i < 3; ++i) {
            x = text_conv_[i](pool_, x);
            detail::layer_norm(pool_, x, text_ln_w_[i].data(), text_ln_b_[i].data(), 1e-5);
            detail::leaky_relu(pool_, x, 0.2f);
        }
        return text_lstm_(pool_, x);
    }

    Mat run_decoder(const Mat& asr, const Mat& f0, const Mat& energy, const float* style) {
        const Mat f = f0_down_(pool_, f0), n = n_down_(pool_, energy);
        const Mat res = asr_res_(pool_, asr);
        Mat x = dec_encode_(pool_, detail::concat_channels(pool_, {&asr, &f, &n}), style);
        for (const auto& block : dec_blocks_) {
            x = block(pool_, detail::concat_channels(pool_, {&x, &res, &f, &n}), style);
        }
        return x;
    }

public:
    // Harmonic + noise excitation, mixed down to one channel: 300 samples per F0 value.
    // Row 0 carries kNfft/2 reflected samples on each side, ready for the centered STFT.
    // Public so tests can inspect the SineGen phase and voiced/unvoiced noise levels
    // directly (`add_noise=false` yields the deterministic noiseless excitation).
    Mat make_source(const Mat& f0, uint64_t seed, bool add_noise = true) {
        using namespace detail;
        if (f0.channels() != 1 || f0.length() == 0) {
            throw std::invalid_argument("kokoro: make_source expects a non-empty 1-channel F0 curve");
        }
        const size_t n = f0.length(), len = n * kF0Upsample, pad = kNfft / 2;
        std::vector<float> hz(n);
        for (size_t i = 0; i < n; ++i) {
            hz[i] = f0.row(0)[i];
            if (!std::isfinite(hz[i])) throw std::invalid_argument("kokoro: non-finite F0 in make_source");
        }
        const auto phase_low = sine_phase_low(hz.data(), n, seed, kSampleRate, kF0Upsample);
        // The model adds independent noise to all 9 channels before the linear mix. Their
        // weighted sum is Gaussian with std ||w||, so one draw per sample is equivalent.
        double w2 = 0.0;
        for (float w : src_w_) w2 += static_cast<double>(w) * static_cast<double>(w);
        const float mix_std = static_cast<float>(std::sqrt(w2));
        Mat src(1, len + 2 * pad);
        float* out = src.row(0) + pad;
        pool_.parallel_for(n, [&](size_t i) {
            const bool voiced = static_cast<double>(hz[i]) > static_cast<double>(kSourceVoicedHz);
            const float noise = add_noise ? source_noise_std(voiced) * mix_std : 0.0f;
            NoiseGen rng(seed, i);
            for (size_t j = 0; j < kF0Upsample; ++j) {
                const size_t t = i * kF0Upsample + j;
                float v = src_b_ + noise * rng.gaussian();
                if (voiced) {
                    for (size_t h = 0; h < kHarmonics; ++h) {
                        const double p = sine_cycles_at(phase_low, t, h, kF0Upsample);
                        v += src_w_[h] * kSourceAmp * static_cast<float>(std::sin(2.0 * kPi * p));
                    }
                }
                out[t] = std::tanh(v);
            }
        });
        for (size_t i = 1; i <= pad; ++i) {
            out[-static_cast<std::ptrdiff_t>(i)] = out[i];
            out[len - 1 + i] = out[len - 1 - i];
        }
        return src;
    }

private:

    std::vector<float> run_generator(Mat x, const Mat& f0, const float* style, uint64_t seed) {
        using namespace detail;
        // Excitation as [magnitude | phase] of a 20-point STFT.
        Mat har = stft_(pool_, make_source(f0, seed));
        const size_t spec_frames = har.length();
        pool_.parallel_for(kBins, [&](size_t k) {
            float *re = har.row(k), *im = har.row(kBins + k);
            const bool edge = k == 0 || k == kBins - 1;
            for (size_t t = 0; t < spec_frames; ++t) {
                const float a = re[t], b = edge ? 0.0f : im[t];
                re[t] = std::sqrt(a * a + b * b);
                im[t] = std::atan2(b, a);
            }
        });

        for (size_t i = 0; i < 2; ++i) {
            leaky_relu(pool_, x, 0.1f);
            Mat y = ups_[i](pool_, x, i == 1);
            add_in_place(pool_, y, noise_res_[i](pool_, noise_convs_[i](pool_, har), style));
            x = res_blocks_[i][0](pool_, y, style);
            add_in_place(pool_, x, res_blocks_[i][1](pool_, y, style));
            add_in_place(pool_, x, res_blocks_[i][2](pool_, y, style), 1.0f / 3.0f);
        }
        leaky_relu(pool_, x, 0.01f);
        Mat spec = conv_post_(pool_, x);

        // mag = exp(a), phase = sin(b) -> real / imaginary -> overlap-add inverse STFT.
        const size_t frames = spec.length();
        pool_.parallel_for(kBins, [&](size_t k) {
            float *re = spec.row(k), *im = spec.row(kBins + k);
            vexp(re, re, frames);
            for (size_t t = 0; t < frames; ++t) {
                const float mag = re[t], ph = std::sin(im[t]);
                re[t] = mag * std::cos(ph);
                im[t] = mag * std::sin(ph);
            }
        });
        const Mat seg = istft_(pool_, spec);
        const size_t full = (frames - 1) * kHop + kNfft;
        std::vector<float> acc(full, 0.0f), env(full, 0.0f);
        for (size_t n = 0; n < kNfft; ++n) {
            const float* s = seg.row(n);
            for (size_t f = 0; f < frames; ++f) {
                acc[f * kHop + n] += s[f];
                env[f * kHop + n] += win_sq_[n];
            }
        }
        const size_t trim = kNfft / 2;
        std::vector<float> out(full - 2 * trim);
        for (size_t i = 0; i < out.size(); ++i) out[i] = acc[i + trim] / env[i + trim];
        return out;
    }

    std::string dir_;
    detail::ThreadPool pool_;
    detail::MatCache mat_cache_;
    KokoroTokenizer tokenizer_;
    std::unordered_map<std::string, std::vector<float>> voices_;

    std::vector<float> emb_word_, emb_pos_, emb_type_, emb_ln_w_, emb_ln_b_;
    std::vector<float> attn_ln_w_, attn_ln_b_, ffn_ln_w_, ffn_ln_b_;
    Conv bert_in_, bert_q_, bert_k_, bert_v_, bert_o_, bert_ffn_, bert_ffn_out_, bert_proj_;

    std::array<detail::BiLstm, 3> dur_lstm_;
    std::array<detail::StyleAffine, 3> dur_norm_;
    detail::BiLstm pred_lstm_, shared_lstm_, text_lstm_;
    Conv dur_proj_, f0_proj_, n_proj_;
    std::array<detail::AdainResBlock, 3> f0_blocks_, n_blocks_;

    std::vector<float> text_emb_;
    std::array<Conv, 3> text_conv_;
    std::array<std::vector<float>, 3> text_ln_w_, text_ln_b_;

    detail::StridedConv f0_down_, n_down_;
    Conv asr_res_;
    detail::AdainResBlock dec_encode_;
    std::array<detail::AdainResBlock, 4> dec_blocks_;

    std::vector<float> src_w_;
    float src_b_ = 0.0f;
    std::array<detail::StridedConv, 2> noise_convs_;
    std::array<detail::SnakeResBlock, 2> noise_res_;
    std::array<detail::ConvTranspose, 2> ups_;
    std::array<std::array<detail::SnakeResBlock, 3>, 2> res_blocks_;
    Conv conv_post_;
    detail::StridedConv stft_;
    Conv istft_;
    std::array<float, kNfft> win_sq_{};

    size_t tensors_total_ = 0, tensors_used_ = 0, weight_norm_pairs_ = 0;
    std::vector<std::string> unused_tensors_;
};

} // namespace arcane::voice::tts
