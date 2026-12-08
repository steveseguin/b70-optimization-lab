#include "../../shared/safetensors.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <numeric>
using namespace b70;
struct Key { uint64_t offset; int file; };
static bool before(Key a, Key b) {return a.file != b.file ? a.file < b.file : a.offset < b.offset;}
static Key resolve(const PleShardedTable& t, int row) {
    Key k;
    if (!t.resolve_row(row, k.file, k.offset)) std::abort();
    return k;
}
static PleShardedTable layout(bool ragged) {
    PleShardedTable t;
    t.row_bytes=256; t.uniform_rows_per_shard=ragged?0:1250000;
    t.file_paths.resize(12);
    for (int f=0;f<12;++f) {
        const int start=f*11, end=std::min(128,start+11);
        std::vector<int> order(end-start); std::iota(order.begin(),order.end(),start);
        std::sort(order.begin(),order.end(),[](int a,int b) {
            return std::to_string(a)+".weight" < std::to_string(b)+".weight";
        });
        uint64_t cursor=4096; std::vector<uint64_t> offsets(order.size());
        for (int i:order) {
            offsets[i-start]=cursor;
            cursor+=t.row_bytes*(1250000+(ragged?97*i:0));
        }
        for (int i=start;i<end;++i) {
            int64_t n=1250000+(ragged?97*i:0);
            t.shards.push_back({f,offsets[i-start],t.total_rows,n});
            t.total_rows+=n;
        }
    }
    return t;
}
int main() {
    std::mt19937 rng(54919);
    size_t slots=0;
    for(bool ragged : {false,true}) {
        auto t=layout(ragged);
        assert(!t.physical_order_matches_rows());
        for (int n : {8,16,32,64,128,256,1024,4096}) {
            for (int stride : {1,4,8}) {
                std::vector<double> results[2];
                const int cnt=n*stride, start_slot=13;
                std::vector<int32_t> rows(start_slot+cnt);
                std::vector<int> a(n), b(n);
                for (int r=0;r<100;++r) {
                    for (int i=start_slot;i<start_slot+cnt;++i) rows[i]=i%7==1?rows[i-1]:rng()%t.total_rows;
                    for (int i=0;i<n;++i) a[i]=b[i]=start_slot+i*stride;
                    for (int arm : {r%2,1-r%2}) {
                        auto start=std::chrono::steady_clock::now();
                        if(!arm) {
                            std::sort(a.begin(),a.end(),[&](int x,int y) {
                                return before(resolve(t,rows[x]),resolve(t,rows[y]));
                            });
                        } else {
                            t.sort_miss_slots(rows.data(), b.data(), n, start_slot, cnt);
                        }
                        auto end=std::chrono::steady_clock::now();
                        results[arm].push_back(std::chrono::duration<double,std::micro>(end-start).count());
                    }
                    assert(a==b);
                    slots+=n;
                }
                for(auto& x:results) std::sort(x.begin(),x.end());
                std::cout<<(ragged?"ragged":"uniform")<<" misses "<<n<<" stride "<<stride<<" "<<results[0][50]<<" -> "<<results[1][50]<<" us\n";
            }
        }
    }
    std::cout<<"matched "<<slots<<" slots\n";
}
