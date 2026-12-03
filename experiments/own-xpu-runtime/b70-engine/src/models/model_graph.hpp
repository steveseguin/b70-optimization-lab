#pragma once
// models/model_graph.hpp — Thin common interface implemented by every architecture graph.

#include <cstddef>
#include <cstdint>

namespace b70 {

class ModelGraph {
public:
    virtual ~ModelGraph() = default;
    virtual void reset() = 0;
    virtual int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) = 0;
    virtual int current_pos() const = 0;
    virtual size_t total_vram_bytes() const = 0;
};

} // namespace b70
