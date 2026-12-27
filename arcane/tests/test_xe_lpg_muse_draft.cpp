// Test-only Windows Xe-LPG probe. Run with the publisher's target and DFlash-2 GGUFs.
// See the Windows Xe-LPG notes for the standalone build command. No production linkage.
#if !defined(_WIN32) || !defined(B70_XE_LPG)
#error "Use the Windows Xe-LPG test toolchain"
#endif
#define ARCANE_MUSE_TEST_PROBE
#include "model_factories.hpp"
#include "muse_glimmer_graph.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace b70 {
// Exercise a nonzero offset, a short final read and a staging buffer that
// splits quantization blocks. Use the same file mapping as the graph.
static void check_upload(const GGUFFile& file, const GGUFFile& other) {
    DeviceContext device(sycl::device(sycl::gpu_selector_v), 0);
    const auto& tensor = file.require("blk.0.ffn_gate.weight");
    const size_t stride = ggml_row_bytes(tensor.type, tensor.ne[0]);
    const int first = int(tensor.ne[1]) - 3;
    std::vector<uint8_t> stage(997), bytes(3 * stride);
    DevWeight weight;
    auto upload = [&](int start, int count) {
        return xe_lpg_muse::upload_rows(device, tensor, tensor.file_ptr, start, count, stage, weight);
    };
    if (first <= 0 || tensor.type != GGML_Q4_K ||
        xe_lpg_muse::upload_rows(device, tensor, &other.file, first, 3, stage, weight) ||
        !upload(first, 3) || weight.row_bytes != stride || weight.nbytes != bytes.size() ||
        weight.N != 3 || weight.K != tensor.ne[0] || weight.type != tensor.type)
        throw std::runtime_error("Unexpected Xe-LPG row upload or metadata");
    device.q.memcpy(bytes.data(), weight.ptr, bytes.size()).wait_and_throw();
    if (std::memcmp(bytes.data(), tensor.host_ptr + size_t(first) * stride, bytes.size()))
        throw std::runtime_error("Wrong bytes after Windows staged upload");
    for (int start : {-1, first + 1}) {
        try {
            upload(start, 3);
            throw std::runtime_error("Invalid row range accepted");
        } catch (const std::invalid_argument&) {}
    }
    std::puts("PASS: Windows Muse row ranges, owner and staged bytes");
}

struct MuseGlimmerProbe {
    static constexpr int vocab = 202048;
    static constexpr int limit = 32;
    // --tokenize-only --prompt "The first four planets in order from the Sun are"
    static constexpr int32_t prompt[] = {200000, 954, 1660, 3544, 59279, 310, 2621, 610, 290, 10895, 583};
    std::vector<int32_t> ids;
    std::vector<float> reference;

    void run(const GGUFFile& file, const GGUFFile* assistant, int depth) {
        MuseGlimmerGraph g(file, {0}, 512, false, 1, assistant, depth, true);
        if (!g.uniform_q4k_ || g.cfg_.vocab_size != vocab || g.verify_rows() < depth + 1 ||
            g.quality_.mode != QualityMode::Lossless || g.mtp_draft_count() != depth)
            throw std::runtime_error("Unexpected checkpoint, quality or speculative depth");
        std::vector<float> row(vocab);
        int generated = 0, proposed = 0, accepted = 0, rejected = 0, followed = 0;
        bool rollback = false;
        auto check = [&](int32_t id, int offset) {
            g.devs_[0].q.memcpy(row.data(), g.logits_ + size_t(offset) * vocab, vocab * sizeof(float)).wait_and_throw();
            if (depth == 0) {
                for (float x : row)
                    if (!std::isfinite(x)) throw std::runtime_error("Nonfinite score");
                ids.push_back(id);
                reference.insert(reference.end(), row.begin(), row.end());
            } else {
                if (id != ids.at(generated)) throw std::runtime_error("Greedy ID mismatch at " + std::to_string(generated));
                const auto gold = reference.data() + size_t(generated) * vocab;
                if (std::memcmp(row.data(), gold, vocab * sizeof(float))) {
                    int i = 0;
                    while (i < vocab && !std::memcmp(&row[i], gold + i, sizeof(float))) ++i;
                    throw std::runtime_error("Logit mismatch at row " + std::to_string(generated) +
                                             " vocabulary index " + std::to_string(i));
                }
            }
            ++generated;
        };
        int32_t current = g.forward_chunk(prompt, int(std::size(prompt)), true);
        check(current, 0);
        while (generated < limit) {
            const int before = g.pos_;
            if (!depth) {
                current = g.forward_chunk(&current, 1, true);
                check(current, 0);
                continue;
            }
            int n = 0, kept = 0;
            std::vector<int32_t> out;
            g.decode_step_mtp(current, limit - generated, out, &n, &kept, nullptr);
            if (n < 0 || n > depth || kept < 0 || kept > n || int(out.size()) != kept + 1 ||
                int(out.size()) > limit - generated || g.pos_ != before + kept + 1)
                throw std::runtime_error("Invalid acceptance or KV position");
            for (int i = 0; i <= kept; ++i) check(out[i], i);
            current = out.back();
            followed += rollback;
            rollback = kept < n;
            rejected += rollback;
            proposed += n;
            accepted += kept;
        }
        std::printf("depth=%d rows=%d logits=%d device_bytes=%zu accepted=%d/%d rejections=%d "
                    "post_rejection_steps=%d\n", depth, generated, generated * vocab, g.total_vram_bytes(),
                    accepted, proposed, rejected, followed);
        std::fflush(stdout);
        if (depth && (!proposed || !followed)) throw std::runtime_error("Rejection rollback was not exercised");
    }
};
} // namespace b70

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    b70::GGUFFile target(argv[1]), assistant(argv[2], b70::GGUFFile::SingleFileOnly{});
    b70::check_upload(target, assistant);
    b70::MuseGlimmerProbe test;
    test.run(target, nullptr, 0);
    for (int depth : {1, 2, 3}) test.run(target, &assistant, depth);
    std::puts("PASS: all target logits, greedy IDs and committed positions match");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
