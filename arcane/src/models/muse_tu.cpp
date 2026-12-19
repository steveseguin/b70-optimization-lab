#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"

namespace b70 {

std::unique_ptr<ModelGraphBase> make_muse_glimmer_graph(const GGUFFile& gguf, const std::vector<int>& cards,
                                                       int ctx_limit, bool use_q8_kv, int num_slots) {
    return std::make_unique<MuseGlimmerGraph>(gguf, cards, ctx_limit, use_q8_kv, num_slots);
}

} // namespace b70
