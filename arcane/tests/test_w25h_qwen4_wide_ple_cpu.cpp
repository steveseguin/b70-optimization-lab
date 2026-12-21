// Host only. Compile with C++20 and -Iarcane/include/runtime.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/qwen4_graph.hpp"
#include "../include/kernels/norm_hc/xe2_ops.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

namespace {
namespace ple = b70::wide_ple;
constexpr int heads = 16, eos = 2, ngram = 3;

// Use the model's hash for both paths. Small vocabularies force repeated table
// rows, including hits shared between different slots and phases.
void hash_rows(const int32_t* seq, int pos, int count, int32_t* out) {
    constexpr uint64_t mult[] = {31, 257, 65537};
    uint32_t base[heads], vocab[heads];
    for (int h = 0; h < heads; ++h) {
        base[h] = 1024 * h;
        vocab[h] = h == 0 ? 1 : 503 + h;
    }
    b70::ple_compute_ngram_rows(seq, pos, count, ngram, heads / 2, eos, mult, base, vocab, out);
}

// Stand in for dequantized table rows. Include signed zero and NaN payloads
// so float comparisons or a numeric conversion cannot mask a byte change.
void fetch(int32_t id, float* dst, int dim) {
    for (int d = 0; d < dim; ++d) {
        uint32_t bits = d == 0 ? 0x80000000u : d == 1 ? 0x7fc00000u | uint32_t(id)
                                                       : uint32_t(id) * 2654435761u + d;
        std::memcpy(dst + d, &bits, sizeof(bits));
    }
}

void check(int B, int mask, int pattern, int parts, int dim) {
    std::array<int32_t, 8> budget{}, pos{}, slot{}, count{};
    std::array<int, 9> offsets{};
    std::array<std::array<int32_t, 16>, 8> seq{};
    int active = 0;
    for (int b = 0; b < B; ++b) {
        slot[b] = (5 * b + 3) % 8;
        pos[b] = (slot[b] + pattern) % 6;
        auto& s = seq[slot[b]];
        for (int i = 0; i < 16; ++i)
            s[i] = (i + b + pattern) % 7 == 0 ? eos : 100 * (slot[b] + 1) + i;
        const int depth = pattern < 8 ? (pattern + b) % 8 : pattern == 8 ? 7 : 0;
        count[b] = (mask & (1 << b)) ? depth + 1 : 0;
        // A positive budget does not imply a proposal, even if there is room.
        budget[b] = count[b] && (b + pattern) % 2 ? 8 : count[b];
        offsets[b + 1] = offsets[b] + count[b];
        active += budget[b] > 0;
    }
    const int n = offsets[B] * heads;
    std::vector<int32_t> ref_ids(n), ids(n, -1);
    std::vector<float> ref(n * dim), buf(n * dim);
    std::vector<int> writes(n);
    int next = 0;
    for (int b = 0; b < B; ++b) {
        if (!budget[b]) continue;
        hash_rows(seq[slot[b]].data(), pos[b], count[b], ref_ids.data() + next);
        next += count[b] * heads;
    }
    for (int i = 0; i < n; ++i) fetch(ref_ids[i], ref.data() + i * dim, dim);

    const int packed = ple::pack_anchors(budget.data(), B, [&](int b, int dst) {
        assert(budget[b] && dst < active);
        hash_rows(seq[slot[b]].data(), pos[b], 1, ids.data() + dst * heads);
        for (int i = dst * heads; i < (dst + 1) * heads; ++i)
            fetch(ids[i], buf.data() + i * dim, dim);
    });
    assert(packed == active);
    ple::scatter_anchors(ids.data(), heads, offsets.data(), B, packed);
    ple::scatter_anchors(buf.data(), heads * dim, offsets.data(), B, packed);
    for (int b = 0; b < B; ++b) {
        if (!budget[b]) continue;
        const int first = offsets[b] * heads;
        assert(std::memcmp(buf.data() + first * dim, ref.data() + first * dim,
                           heads * dim * sizeof(float)) == 0);
        std::fill_n(writes.data() + first, heads, 1);
        if (count[b] == 1) continue;
        int32_t win[16];
        const auto* s = seq[slot[b]].data();
        const std::vector<int32_t> history(s, s + pos[b]);
        const std::vector<int32_t> tokens(s + pos[b], s + pos[b] + count[b]);
        const int pre = ple::suffix_window(win, history.data(), pos[b], tokens.data(), count[b], 1, ngram);
        hash_rows(win, pre, count[b] - 1, ids.data() + first + heads);
    }
    assert(ids == ref_ids);
    // Reverse worker order also covers empty parts and splits inside a token.
    for (int p = parts - 1; p >= 0; --p) {
        ple::suffix_ranges(offsets.data(), B, packed, heads, p, parts, [&](int lo, int hi) {
            assert(0 <= lo && lo < hi && hi <= n);
            for (int i = lo; i < hi; ++i) {
                assert(writes[i] == 0);
                ++writes[i];
                fetch(ids[i], buf.data() + i * dim, dim);
            }
        });
    }
    for (int w : writes) assert(w == 1);
    assert(!n || std::memcmp(buf.data(), ref.data(), buf.size() * sizeof(float)) == 0);
}
} // namespace

int main() {
    int cases = 0;
    for (int B = 1; B <= 8; ++B)
        for (int mask = 0; mask < (1 << B); ++mask)
            for (int pattern = 0; pattern < 10; ++pattern) {
                check(B, mask, pattern, 1, 5);
                check(B, mask, pattern, 2 + (mask + pattern) % 17, 5);
                cases += 2;
            }
    check(8, 255, 8, 12, 128);
    check(8, 0xad, 1, 7, 128);
    std::printf("W25H_QWEN4_WIDE_PLE_CPU_PASS cases=%d\n", cases + 2);
}
