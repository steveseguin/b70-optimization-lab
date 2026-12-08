// Standalone host test: c++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY this-file.cpp
#include "../../shared/safetensors.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <numeric>

using b70::PleShardedTable;
using Key = std::pair<int, uint64_t>;

static Key key(const PleShardedTable& table, int32_t row) {
    Key k;
    if (!table.resolve_row(row, k.first, k.second)) std::abort();
    return k;
}

static PleShardedTable fixture(int parts, bool uniform, bool interleaved, bool reverse_offsets) {
    PleShardedTable t;
    t.row_bytes = 256;
    t.uniform_rows_per_shard = uniform ? 32768 : 0;
    const int files = (parts+1)/2;
    t.file_paths.resize(files);
    for (int p=0; p<parts; ++p) {
        const uint64_t base = (1ull<<54) + 16384;
        const int f = interleaved ? p % files : p / 2;
        const bool second = interleaved ? p >= files : p % 2;
        const int64_t n = 32768 + (uniform ? 0 : p * 31);
        const uint64_t offset = base + ((second != reverse_offsets) ? (1ull<<24) : 0);
        t.shards.push_back({f, offset, t.total_rows, n});
        t.total_rows += n;
    }
    return t;
}

static void compare(const PleShardedTable& t, const std::vector<int32_t>& rows,
                    bool faster, size_t& cached) {
    std::vector<int> orig(rows.size()), changed;
    std::iota(orig.begin(), orig.end(), 0);
    changed = orig;
    auto physical = [&](int a, int b) { return key(t, rows[a]) < key(t, rows[b]); };
    std::sort(orig.begin(), orig.end(), physical);
    if (faster) std::sort(changed.begin(), changed.end(), [&](int a, int b) { return rows[a] < rows[b]; });
    else std::sort(changed.begin(), changed.end(), physical);
    assert(orig == changed);
    cached += orig.size();
}

static void bench(const PleShardedTable& t, int n, std::mt19937& rng) {
    std::vector<int32_t> rows(n);
    std::vector<int> indices(n);
    std::vector<double> ms[2];
    for (int i=0; i<100; ++i) {
        for (auto& row : rows) row = rng() % t.total_rows;
        for (int j : {i % 2, 1-i % 2}) {
            std::iota(indices.begin(), indices.end(), 0);
            const auto start = std::chrono::steady_clock::now();
            if (j == 0) {
                std::sort(indices.begin(), indices.end(), [&](int a, int b) {
                    return key(t, rows[a]) < key(t, rows[b]);
                });
            } else {
                std::sort(indices.begin(), indices.end(), [&](int a, int b) { return rows[a] < rows[b]; });
            }
            auto stop = std::chrono::steady_clock::now();
            for (int k=1; k<n; ++k) assert(rows[indices[k-1]] <= rows[indices[k]]);
            ms[j].push_back(std::chrono::duration<double, std::micro>(stop-start).count());
        }
    }
    for (auto& arm : ms) std::sort(arm.begin(), arm.end());
    std::cout << n << " misses: " << ms[0][50] << " -> " << ms[1][50] << " us median" << '\n';
}

int main(int argc, char**) {
    std::mt19937 rng(923849);
    size_t entries=0;
    for (bool uniform : {true,false}) {
        for (int parts : {4,16,32}) {
            for (bool interleaved : {false,true}) {
                for (bool reverse : {false,true}) {
                    auto t=fixture(parts,uniform,interleaved,reverse);
                    const bool fast=t.physical_order_matches_rows();
                    assert(fast == !(interleaved || reverse));
                    for (int i=0; i<25; ++i) {
                        std::vector<int32_t> rows(i ? 1+rng()%4096 : 64);
                        for (size_t j = 0; j < rows.size(); ++j) {
                            // A mixture of boundary rows, duplicates and uniformly random misses.
                            const auto& span = t.shards[rng()%t.shards.size()];
                            rows[j] = (j%7==0) ? span.row_start :
                                      (j%7==1) ? span.row_start+span.n_rows-1 :
                                      (j%7==2) ? rows[j-1] : rng()%t.total_rows;
                        }
                        compare(t,rows,fast,entries);
                    }
                }
            }
        }
    }
    auto t=fixture(4,true,false,false);
    assert(t.physical_order_matches_rows());
    t.shards[1].file_offset=t.shards[0].file_offset+(t.shards[0].n_rows-1)*t.row_bytes;
    assert(!t.physical_order_matches_rows());  // equal boundary key
    t=fixture(4,true,false,false);
    t.shards.back().file_offset=std::numeric_limits<uint64_t>::max()-12;
    assert(!t.physical_order_matches_rows());  // key wrap
    t=fixture(4,false,false,false);
    ++t.shards[1].row_start;
    assert(!t.physical_order_matches_rows());  // logical gap
    std::cout << "600 sort cases, " << entries << " slots exact" << '\n';
    if (argc > 1) for (bool uniform : {true,false}) {
        std::cout << (uniform ? "uniform\n" : "ragged\n");
        for (int n : {256,1024,4096}) bench(fixture(32,uniform,false,false),n,rng);
    }
}
