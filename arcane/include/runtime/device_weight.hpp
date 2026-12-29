// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/device_weight.hpp — plain descriptor of one weight tensor on a card. It owns nothing.

#include <cstddef>
#include <cstdint>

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

} // namespace b70
