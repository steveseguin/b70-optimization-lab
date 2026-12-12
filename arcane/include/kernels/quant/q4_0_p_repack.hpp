#pragma once
// Lossless Q4_0 repacking for the Qwen drafter, independent of model headers.
#include "gguf.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <vector>

namespace b70 {

// ---- Wave-12B: GGUF Q4_0 -> GGML_Q4_0_P (pageable host staging only; exact same dequant values) ----
// Q4_0 block (18 B): fp16 d, qs[16]; element j = (qs[j] & 15) - 8, element j + 16 = (qs[j] >> 4) - 8.
// Q4_0_P (launch_gemv_q40p_esimd): plane 1 = [K/32][2 h][2 sub][N] dwords whose byte j packs elements
// h*16 + sub*8 + j (low nibble) and + 4 (high nibble), offset-8 nibbles; plane 2 = [K/32][N] fp16 scales.
inline bool q40p_eligible(const TensorInfo& ti) {
    return ti.type == GGML_Q4_0 && ti.n_dims == 2 && ti.host_ptr && ti.ne[0] >= 256 && ti.ne[0] % 256 == 0 &&
           ti.ne[1] >= 32 && ti.ne[1] % 32 == 0;
}
inline void q40_rows_to_q40p(const TensorInfo& ti, int dst_row0, int N, uint8_t* dst) {
    const int K = static_cast<int>(ti.ne[0]);
    const int n_rows = static_cast<int>(ti.ne[1]);
    const int nb = K / 32;
    uint8_t* qs = dst;
    uint8_t* sc = dst + static_cast<size_t>(N) * static_cast<size_t>(K / 2);
    for (int r = 0; r < n_rows; ++r) {
        const int gr = dst_row0 + r;
        const uint8_t* row = ti.host_ptr + static_cast<size_t>(r) * static_cast<size_t>(nb) * 18u;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
            uint8_t qv[32];
            for (int i = 0; i < 16; ++i) {
                qv[i] = static_cast<uint8_t>(blk[2 + i] & 15u);
                qv[i + 16] = static_cast<uint8_t>(blk[2 + i] >> 4);
            }
            const size_t si = (static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(gr)) * 2u;
            sc[si] = blk[0];
            sc[si + 1] = blk[1];
            for (int h = 0; h < 2; ++h) {
                for (int sub = 0; sub < 2; ++sub) {
                    const size_t qi = (static_cast<size_t>((b * 2 + h) * 2 + sub) * static_cast<size_t>(N) +
                                       static_cast<size_t>(gr)) * 4u;
                    for (int j = 0; j < 4; ++j) {
                        const int base = h * 16 + sub * 8 + j;
                        qs[qi + static_cast<size_t>(j)] = static_cast<uint8_t>(qv[base] | (qv[base + 4] << 4));
                    }
                }
            }
        }
    }
}
#ifndef B70_SHARED_HOST_ONLY
// One Q4_0_P weight from one or more Q4_0 tensors with the same K, stacked by output rows.
inline DevWeight upload_q40p(DeviceContext& dev, const std::vector<const TensorInfo*>& parts,
                             std::vector<uint8_t>& stage) {
    const int K = static_cast<int>(parts.front()->ne[0]);
    int N = 0;
    for (const TensorInfo* t : parts) N += static_cast<int>(t->ne[1]);
    DevWeight w;
    w.type = GGML_Q4_0_P;
    w.N = N;
    w.K = K;
    w.n_experts = 1;
    w.row_bytes = ggml_row_bytes(w.type, static_cast<uint64_t>(K));
    w.expert_bytes = w.row_bytes * static_cast<size_t>(N);
    w.nbytes = w.expert_bytes;
    if (stage.size() < w.nbytes) stage.resize(w.nbytes);
    int row0 = 0;
    for (const TensorInfo* t : parts) {
        q40_rows_to_q40p(*t, row0, N, stage.data());
        row0 += static_cast<int>(t->ne[1]);
    }
    w.ptr = dev.alloc_dev<uint8_t>(w.nbytes);
    dev.q.memcpy(w.ptr, stage.data(), w.nbytes).wait();   // pageable source: wait before the stage is reused
    return w;
}
#endif

} // namespace b70
