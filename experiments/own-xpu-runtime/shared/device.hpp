#pragma once
// shared/device.hpp — Shared Xe2 Per-Card SYCL Device Context, 512 MiB VRAM Reserve Guard,
// Bounded 16 MiB Host-Staged Uploader, Column/Row/Expert TP Sharding, & Copy-Engine Drain.
//
// Strict hardware safety contract (matches inkling2/src/device.hpp):
//   - Dedicated per-card sycl::context(d): a shared default context spills card memory into host RAM on Intel xe!
//   - Hard VRAM cap (total_mem - reserve, default 512 MiB) so xe never silently spills past 32 GiB into host RAM.
//   - 20 ms destructor drain after q.wait() + sycl::free() to prevent copy-engine resets on rapid exit.

#include "gguf.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace b70 {

struct DevWeight {
    uint8_t* ptr = nullptr;
    uint32_t type = 0;
    int N = 0;          // out rows (ne[1])
    int K = 0;          // in cols  (ne[0])
    int n_experts = 1;  // 1 for dense 2D, >1 for 3D packed MoE [K, N, n_experts]
    size_t row_bytes = 0;
    size_t expert_bytes = 0;
    size_t nbytes = 0;
};

struct DeviceContext {
    int card_idx = 0;
    sycl::device dev;
    sycl::context ctx;
    sycl::queue q;
    size_t total_vram_bytes = 0;
    std::vector<void*> allocs;

    DeviceContext() = default;
    explicit DeviceContext(const sycl::device& d, int idx)
        : card_idx(idx), dev(d), ctx(d), q(ctx, d, sycl::property::queue::in_order{}) {}

    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& o) noexcept
        : card_idx(o.card_idx), dev(std::move(o.dev)), ctx(std::move(o.ctx)), q(std::move(o.q)),
          total_vram_bytes(o.total_vram_bytes), allocs(std::move(o.allocs)) {
        o.allocs.clear();
        o.total_vram_bytes = 0;
    }
    DeviceContext& operator=(DeviceContext&& o) noexcept {
        if (this != &o) {
            if (!allocs.empty()) {
                try { q.wait(); } catch (...) {}
                for (void* p : allocs) sycl::free(p, ctx);
            }
            card_idx = o.card_idx;
            dev = std::move(o.dev);
            ctx = std::move(o.ctx);
            q = std::move(o.q);
            total_vram_bytes = o.total_vram_bytes;
            allocs = std::move(o.allocs);
            o.allocs.clear();
            o.total_vram_bytes = 0;
        }
        return *this;
    }

    ~DeviceContext() {
        if (!allocs.empty()) {
            try { q.wait(); } catch (...) {}
            for (void* p : allocs) sycl::free(p, ctx);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    size_t total_mem() const { return dev.get_info<sycl::info::device::global_mem_size>(); }

    size_t vram_limit() const {
        static const size_t reserve = static_cast<size_t>(
            env_int("B70_MEM_RESERVE_MB", env_int("INK_MEM_RESERVE_MB", 512))
        ) << 20;
        size_t tot = total_mem();
        return tot > reserve ? (tot - reserve) : tot;
    }

    template <typename T>
    T* alloc_dev(size_t count) {
        size_t bytes = count * sizeof(T);
        size_t lim = vram_limit();
        if (lim > 0 && total_vram_bytes + bytes > lim) {
            throw std::runtime_error(
                "VRAM reserve limit exceeded on card " + std::to_string(card_idx) +
                " (requested +" + std::to_string(bytes >> 20) + " MiB; in_use=" +
                std::to_string(total_vram_bytes >> 20) + " MiB, limit=" + std::to_string(lim >> 20) + " MiB)"
            );
        }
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

    void upload_bytes_staged(uint8_t* dst, const uint8_t* src, size_t nbytes,
                             std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        const size_t chunk_max = stage.empty() ? (16u * 1024u * 1024u) : stage.size();
        size_t off = 0;
        while (off < nbytes) {
            size_t n = std::min(chunk_max, nbytes - off);
            std::memcpy(stage.data(), src + off, n);
            q.memcpy(dst + off, stage.data(), n).wait();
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
            q.memcpy(w.ptr + static_cast<size_t>(r) * sub_rb, stage.data(), static_cast<size_t>(cnt) * sub_rb).wait();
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

    float* upload_f32(const TensorInfo& ti, int elem_off = 0, int elem_cnt = -1) {
        size_t total = static_cast<size_t>(ti.ne[0] * ti.ne[1] * ti.ne[2] * ti.ne[3]);
        size_t off = static_cast<size_t>(elem_off);
        size_t count = (elem_cnt < 0) ? (total - off) : static_cast<size_t>(elem_cnt);
        float* p = alloc_dev<float>(count);
        if (ti.type == GGML_F32) {
            q.memcpy(p, ti.host_ptr + off * sizeof(float), count * sizeof(float)).wait();
        } else if (ti.type == GGML_F16) {
            std::vector<float> tmp(count);
            for (size_t i = 0; i < count; ++i) {
                tmp[i] = f16_bits_to_f32(rd_u16(ti.host_ptr + 2 * (off + i)));
            }
            q.memcpy(p, tmp.data(), count * sizeof(float)).wait();
        } else if (ti.type == GGML_BF16) {
            std::vector<float> tmp(count);
            for (size_t i = 0; i < count; ++i) {
                tmp[i] = bf16_bits_to_f32(rd_u16(ti.host_ptr + 2 * (off + i)));
            }
            q.memcpy(p, tmp.data(), count * sizeof(float)).wait();
        } else {
            throw std::runtime_error("Expected F32/F16/BF16 vector tensor: " + ti.name);
        }
        return p;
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

} // namespace b70
