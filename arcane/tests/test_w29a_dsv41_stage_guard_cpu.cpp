// Wave-29A (host only): the built-in EP6 placement gives way to identity when a routed expert exceeds the loader stage.
//   g++ -O2 -std=c++20 -DB70_SHARED_HOST_ONLY -Iinclude/runtime -Iinclude/loaders -Isrc/models <this file>
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "deepseek41_graph.hpp"
#include "gguf.hpp"
#include <cstdio>
using namespace b70;
using namespace b70::dsv41_graph_detail;
int main() {
    int checks = 0, failures = 0;
    const auto check = [&](bool ok, const char* what) { ++checks; if (!ok) { ++failures; std::printf("FAIL %s\n", what); } };
    constexpr size_t stage = size_t{16} << 20;
    constexpr int kEmbd = dsv41_ep::kEmbd, kFf = 2304;
    const auto expert = [](uint32_t type) { return size_t(ggml_row_bytes(type, kEmbd)) * size_t(kFf); };
    using P = EpPlaceMode;
    for (uint32_t t : {GGML_F16, GGML_BF16, GGML_F32})
        check(expert(t) > stage && ep_place_fits_stage(P::Auto, expert(t), stage) == P::Identity, "wide types fall back");
    for (uint32_t t : {GGML_IQ2_XXS, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K})
        check(expert(t) <= stage && ep_place_fits_stage(P::Auto, expert(t), stage) == P::Auto, "quantized types keep the table");
    check(ep_place_fits_stage(P::Auto, stage, stage) == P::Auto && ep_place_fits_stage(P::Auto, stage + 1, stage) == P::Identity, "bound");
    // A file is the user's explicit choice: the loader still reports an expert that does not fit.
    check(ep_place_fits_stage(P::File, 2 * stage, stage) == P::File && ep_place_fits_stage(P::Identity, 2 * stage, stage) == P::Identity,
          "other modes unchanged");
    std::printf("%s stage guard: %d checks, %d failed\n", failures ? "FAILED" : "OK", checks, failures);
    return failures != 0;
}
