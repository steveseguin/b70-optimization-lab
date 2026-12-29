// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/xebit4_signs.hpp — deterministic XeBit4 HadAutoNoPerm sign vector generator.
// Env-free and SYCL-free, shared by loaders/safetensors.hpp and runtime/xebit4_scratch_pool.hpp.

#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

inline std::vector<int8_t> xebit4_generate_signs(int K, int had_seed = 101) {
    if (K <= 0 || (K % 64) != 0) {
        throw std::runtime_error("xebit4_generate_signs: K must be positive multiple of 64, got " + std::to_string(K));
    }
    const uint32_t seed = static_cast<uint32_t>(static_cast<uint64_t>(had_seed) * 100003ull + static_cast<uint64_t>(K));
    std::mt19937 gen(seed);
    std::vector<int8_t> out(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        out[static_cast<size_t>(i)] = (gen() & 1u) ? int8_t(1) : int8_t(-1);
    }
    return out;
}

} // namespace b70
