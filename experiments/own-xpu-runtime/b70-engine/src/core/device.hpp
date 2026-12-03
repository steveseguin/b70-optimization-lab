#pragma once
// core/device.hpp — Shared Xe2 GPU device context, bounded 16 MiB host-staged uploader,
// column/row Tensor Parallelism sharding, and multi-card AllReduce collective (1x / 2x / 4x B70).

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
    int N = 0; // out rows (ne[1])
    int K = 0; // in cols  (ne[0])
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
    // Dedicated per-card sycl::context(d): a shared default context spills card memory into host RAM on Intel xe!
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

    template <typename T>
    T* alloc_dev(size_t count) {
        size_t bytes = count * sizeof(T);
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

    DevWeight upload_weight(const TensorInfo& ti, std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = static_cast<int>(ti.ne[1]);
        w.nbytes = ti.nbytes;
        w.ptr = alloc_dev<uint8_t>(ti.nbytes);
        upload_bytes_staged(w.ptr, ti.host_ptr, ti.nbytes, stage, mf);
        return w;
    }

    // Upload a contiguous slice of output rows [row0 .. row0 + n_rows - 1] (Column-parallel TP shard)
    DevWeight upload_weight_row_slice(const TensorInfo& ti, int row0, int n_rows,
                                      std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        DevWeight w;
        w.type = ti.type;
        w.K = static_cast<int>(ti.ne[0]);
        w.N = n_rows;
        size_t rb = ggml_row_bytes(ti.type, ti.ne[0]);
        w.nbytes = rb * static_cast<size_t>(n_rows);
        w.ptr = alloc_dev<uint8_t>(w.nbytes);
        const uint8_t* src = ti.host_ptr + static_cast<size_t>(row0) * rb;
        upload_bytes_staged(w.ptr, src, w.nbytes, stage, mf);
        return w;
    }

    // Upload a contiguous slice of input columns [col0 .. col0 + n_cols - 1] per row (Row-parallel TP shard)
    DevWeight upload_weight_col_slice(const TensorInfo& ti, int col0, int n_cols,
                                      std::vector<uint8_t>& stage, const MappedFile* mf = nullptr) {
        DevWeight w;
        w.type = ti.type;
        w.K = n_cols;
        w.N = static_cast<int>(ti.ne[1]);
        size_t bl = ggml_block_elems(ti.type);
        if (col0 % static_cast<int>(bl) != 0 || n_cols % static_cast<int>(bl) != 0) {
            throw std::runtime_error("TP col slice not aligned to quant block size for " + ti.name);
        }
        size_t full_rb = ggml_row_bytes(ti.type, ti.ne[0]);
        size_t sub_rb = ggml_row_bytes(ti.type, n_cols);
        size_t col_byte_off = ggml_row_bytes(ti.type, col0);
        w.nbytes = sub_rb * static_cast<size_t>(w.N);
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
                size_t idx = off + i;
                uint16_t h = static_cast<uint16_t>(ti.host_ptr[2 * idx]) | (static_cast<uint16_t>(ti.host_ptr[2 * idx + 1]) << 8);
                tmp[i] = static_cast<float>(sycl::bit_cast<sycl::half>(h));
            }
            q.memcpy(p, tmp.data(), count * sizeof(float)).wait();
        } else {
            throw std::runtime_error("Expected F32/F16 vector tensor: " + ti.name);
        }
        return p;
    }
};

// Enumerate Intel Level Zero GPUs cleanly
inline std::vector<sycl::device> enumerate_intel_gpus() {
    std::vector<sycl::device> gpus;
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
    }
    if (gpus.empty()) gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    return gpus;
}

// Shared zero-P2P, zero-pinned-RAM TP AllReduce-Sum + residual add across 2 or 4 B70 cards:
// Sums partial_dev[r] (length count) from all ranks r=0..tp-1, adds to residual x_dev[r] on every rank!
struct TPAllReduce {
    int tp = 1;
    std::vector<std::vector<float>> host_partials;
    std::vector<float> host_sum;

    void init(int tp_world, size_t max_elems) {
        tp = tp_world;
        host_partials.resize(tp);
        for (int r = 0; r < tp; ++r) host_partials[r].resize(max_elems);
        host_sum.resize(max_elems);
    }

    // Read partial[r] from each card in parallel, sum on CPU in deterministic rank order (0-ULP reproducible!),
    // write reduced result to partial[r] on each card, then add into x_dev[r] on GPU!
    void sum_and_add_residual(
        std::vector<DeviceContext>& devs,
        const std::vector<float*>& partial_dev,
        const std::vector<float*>& x_dev,
        size_t count
    ) {
        if (tp == 1) return;
        // 1. Issue parallel D2H copies across all TP cards
        std::vector<sycl::event> evs(tp);
        for (int r = 0; r < tp; ++r) {
            evs[r] = devs[r].q.memcpy(host_partials[r].data(), partial_dev[r], count * sizeof(float));
        }
        for (int r = 0; r < tp; ++r) evs[r].wait();

        // 2. Deterministic rank-order sum (exact 0-ULP reproducibility!)
        const float* p0 = host_partials[0].data();
        const float* p1 = host_partials[1].data();
        if (tp == 2) {
            for (size_t i = 0; i < count; ++i) host_sum[i] = p0[i] + p1[i];
        } else {
            for (size_t i = 0; i < count; ++i) {
                float s = p0[i] + p1[i];
                for (int r = 2; r < tp; ++r) s += host_partials[r][i];
                host_sum[i] = s;
            }
        }

        // 3. Issue parallel H2D copies + GPU residual add on every rank
        const int wg = 256;
        const size_t glob = ((count + wg - 1) / wg) * wg;
        for (int r = 0; r < tp; ++r) {
            float* pd = partial_dev[r];
            float* xd = x_dev[r];
            devs[r].q.memcpy(pd, host_sum.data(), count * sizeof(float));
            devs[r].q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
                size_t i = it.get_global_id(0);
                if (i < count) xd[i] += pd[i];
            });
        }
    }
};

} // namespace b70
