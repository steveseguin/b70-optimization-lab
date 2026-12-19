// Wave-23G Track A: exercise the graph's actual configuration helpers without SYCL.
#include "../src/models/deepseek41_graph.hpp"
#include "../src/models/deepseek41_dspark_core.hpp"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace graph = b70::dsv41_graph_detail;
namespace ds = b70::dsv41_dspark;

static_assert(ds::kTreeMaxConfDefault == 0.70f);
static_assert(ds::kTreeMinAltProbDefault == 0.20f);

int main() {
    assert(graph::parse_dsv41_ddtree_override(nullptr) == -1);
    assert(graph::parse_dsv41_ddtree_override("") == -1);
    assert(graph::parse_dsv41_ddtree_override("0") == 0);
    assert(graph::parse_dsv41_ddtree_override("1") == 1);
    for (bool offload : {false, true}) {
        assert(graph::resolve_dsv41_ddtree_enabled(nullptr, offload) == !offload);
        assert(graph::resolve_dsv41_ddtree_enabled("", offload) == !offload);
        assert(!graph::resolve_dsv41_ddtree_enabled("0", offload));
        assert(graph::resolve_dsv41_ddtree_enabled("1", offload));
        // Wave-23K: auto DDTree is Balanced / Speed only; Lossless runs the plain chain unless forced.
        for (bool bal : {false, true}) {
            assert(graph::resolve_dsv41_ddtree_enabled(nullptr, offload, bal) == (!offload && bal));
            assert(graph::resolve_dsv41_ddtree_enabled("", offload, bal) == (!offload && bal));
            assert(!graph::resolve_dsv41_ddtree_enabled("0", offload, bal));
            assert(graph::resolve_dsv41_ddtree_enabled("1", offload, bal));
        }
        for (const char* raw : {"2", "-1", "true", " 1", "01"}) {
            try {
                (void)graph::resolve_dsv41_ddtree_enabled(raw, offload);
                std::fprintf(stderr, "DDTree accepted '%s' with offload=%d\n", raw, int(offload));
                return 1;
            } catch (const std::invalid_argument& e) {
                assert(std::string_view(e.what()) == "DeepSeek41: B70_DSV41_DDTREE must be 0 or 1");
            }
        }
    }
    std::printf("bf16_dense_xmx=%d\n", int(graph::bf16_dense_xmx_enabled()));
}
