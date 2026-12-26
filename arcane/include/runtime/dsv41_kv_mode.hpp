#pragma once
// Wave-31 Track B: process-level opt-in bridge for DeepSeek-V4.1 FP4 KV cache.
// SYCL-free and header-only so b70_engine / UniversalEngine can pass --kv fp4 into
// make_deepseek41_graph without changing its 5-argument factory ABI.

#include <atomic>

namespace b70 {

inline std::atomic<bool>& dsv41_kv_fp4_flag() noexcept {
    static std::atomic<bool> f{false};
    return f;
}

inline void set_dsv41_kv_fp4(bool on) noexcept {
    dsv41_kv_fp4_flag().store(on, std::memory_order_seq_cst);
}

inline bool dsv41_kv_fp4_requested() noexcept {
    return dsv41_kv_fp4_flag().load(std::memory_order_acquire);
}

struct Dsv41KvFp4Scope {
    bool previous;

    explicit Dsv41KvFp4Scope(bool on) noexcept : previous(dsv41_kv_fp4_requested()) {
        set_dsv41_kv_fp4(on);
    }
    ~Dsv41KvFp4Scope() { set_dsv41_kv_fp4(previous); }

    Dsv41KvFp4Scope(const Dsv41KvFp4Scope&) = delete;
    Dsv41KvFp4Scope& operator=(const Dsv41KvFp4Scope&) = delete;
};

}  // namespace b70
