#pragma once
// M7. Coarse-to-fine top-512 concept from xe-serve v0.9.0 and TensorFold
// #7350. Arcane positive keys and one merged, ascending-ID emission.
#include <bit>
#include <cstdint>
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_qsa_decode.hpp"
#endif

namespace b70::m7::qsa {
using U = uint32_t;
constexpr int WG = 256, SG = 16, NSG = WG / SG, cap = 2048, top = 512;
constexpr int hist = 0, keys = 2048, ids = keys + cap, counts = ids + cap;
constexpr int state = counts + 2 * NSG, words = state + 3;
static_assert(NSG == SG && words * sizeof(U) == 24716);
constexpr int start(int n, int s) { return (n * s) / NSG; }
constexpr U key(float x) { return x > 0.0f ? std::bit_cast<U>(x) : 0u; }
constexpr bool eligible(int rows, int pos, int kpool, int k, int stride) {
    return rows > 0 && rows <= 2048 && pos >= 0 && kpool == 4 && k == top &&
           (int64_t(pos) + 1) / 4 > 32768 && (int64_t(pos) + rows) / 4 <= stride &&
           int64_t(pos) + rows <= 1048576;
}
constexpr U bin(U x, int shift) { return (x >> shift) & (shift == 20 ? 2047u : 1023u); }
constexpr U before_ties(U earlier, U budget) { return earlier < budget ? earlier : budget; }

#ifndef B70_SHARED_HOST_ONLY
struct LongSelect {
    const float* scores;
    int32_t* result;
    int pos, stride;
    sycl::local_accessor<U,1> a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    using Atom = sycl::atomic_ref<U, sycl::memory_order::relaxed,
        sycl::memory_scope::work_group, sycl::access::address_space::local_space>;

    // Aggregate consecutive matching bins in each lane (in particular zeros).
    void add(U b, U& prev, U& run) const {
        if (run && b != prev) { Atom(a[hist+prev]).fetch_add(run); run = 0; }
        prev = b;
        ++run;
    }
    void clear(sycl::nd_item<1> it, int n) const {
        for (int b = int(it.get_local_linear_id()); b < n; b += WG) a[hist+b] = 0;
        it.barrier(sycl::access::fence_space::local_space);
    }
    // Each lane owns 4 or 8 descending bins. Exactly one lane publishes.
    void cut(sycl::nd_item<1> it, U prefix, U rank, int shift) const {
        it.barrier(sycl::access::fence_space::local_space);
        const int width = shift == 20 ? 8 : 4;
        const int high = (WG - int(it.get_local_linear_id())) * width - 1;
        U mine = 0;
        for (int i = 0; i < width; ++i) mine += a[hist+high-i];
        const U prior = sycl::exclusive_scan_over_group(it.get_group(), mine, sycl::plus<U>());
        if (prior < rank && prior + mine >= rank) {
            U need = rank - prior;
            for (int i = 0; i < width; ++i) {
                const U size = a[hist+high-i];
                if (need <= size) {
                    a[state] = prefix | (U(high-i) << shift);
                    a[state+1] = need;
                    if (shift == 20) a[state+2] = top - need + size;
                    break;
                }
                need -= size;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
    }
    // One consecutive interval per subgroup, stepped in strips of 16. No
    // assumption that SYCL subgroup IDs follow work-item linear numbering.
    U earlier(sycl::sub_group sg, int base) const {
        const U v = a[base + sg.get_local_linear_id()];
        const U x = sycl::exclusive_scan_over_group(sg, v, sycl::plus<U>());
        return sycl::select_from_group(sg, x, sg.get_group_linear_id());
    }

    void operator()(sycl::nd_item<1> it) const {
        const int row = int(it.get_group(0)), tid = int(it.get_local_linear_id());
        const int n = (pos + row + 1) / 4;
        const auto sg = it.get_sub_group();
        const int s = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const float* src = scores + size_t(row) * stride;
        int32_t* out = result + size_t(row) * top;
        U prev = 0, run = 0;
        clear(it, 2048);
        for (int i = tid; i < n; i += WG) add(bin(key(src[i]),20), prev, run);
        if (run) Atom(a[hist+prev]).fetch_add(run);
        cut(it, 0, top, 20);
        const U coarse = a[state], rank1 = a[state+1], kept = a[state+2];
        const bool compact = kept <= cap;
        const int begin = start(n,s), end = start(n,s+1);
        clear(it, 1024);
        U local = 0;
        run = 0;
        for (int i = begin+lane; i < end; i += SG) {
            const U x = key(src[i]);
            local += x >= coarse;
            if ((x >> 20) == (coarse >> 20)) add(bin(x,10), prev, run);
        }
        if (run) Atom(a[hist+prev]).fetch_add(run);
        const U count = sycl::reduce_over_group(sg, local, sycl::plus<U>());
        if (!lane) a[counts+s] = count;
        cut(it, coarse, rank1, 10);
        const U mid = a[state], rank2 = a[state+1];
        U cursor = compact ? earlier(sg,counts) : 0u;
        clear(it, 1024);
        run = 0;
        for (int i = begin; i < end; i += SG) {
            const bool valid = i + lane < end;
            const U x = valid ? key(src[i+lane]) : 0;
            if (valid && (x >> 10) == (mid >> 10)) add(bin(x,0), prev, run);
            if (compact) {
                const U hit = valid && x >= coarse;
                if (sycl::any_of_group(sg, hit != 0)) {
                    const U offset = sycl::exclusive_scan_over_group(sg, hit, sycl::plus<U>());
                    if (hit) {
                        a[keys+cursor+offset] = x;
                        a[ids+cursor+offset] = U(i+lane);
                    }
                    cursor += sycl::reduce_over_group(sg, hit, sycl::plus<U>());
                }
            }
        }
        if (run) Atom(a[hist+prev]).fetch_add(run);
        cut(it, mid, rank2, 0);
        const U threshold = a[state], budget = a[state+1];

        // At overflow, both passes below read the original row. Never truncate
        // a cutoff bin. The compact slab is already in original block order.
        const int len = compact ? int(kept) : n;
        const int lo = start(len,s), hi = start(len,s+1);
        U gt = 0, eq = 0;
        for (int i = lo+lane; i < hi; i += SG) {
            const U x = compact ? a[keys+i] : key(src[i]);
            gt += x > threshold;
            eq += x == threshold;
        }
        gt = sycl::reduce_over_group(sg, gt, sycl::plus<U>());
        eq = sycl::reduce_over_group(sg, eq, sycl::plus<U>());
        if (!lane) { a[counts+s] = gt; a[counts+NSG+s] = eq; }
        it.barrier(sycl::access::fence_space::local_space);
        U greater = earlier(sg,counts), equal = earlier(sg,counts+NSG);
        for (int i = lo; i < hi; i += SG) {
            const int id = i + lane;
            const bool valid = id < hi;
            const U x = valid ? (compact ? a[keys+id] : key(src[id])) : 0;
            const U g = valid && x > threshold, e = valid && x == threshold;
            if (sycl::any_of_group(sg, g || (e && equal < budget))) {
                const U pg = greater + sycl::exclusive_scan_over_group(sg, g, sycl::plus<U>());
                const U pe = equal + sycl::exclusive_scan_over_group(sg, e, sycl::plus<U>());
                if (g || (e && pe < budget))
                    out[pg + before_ties(pe,budget)] = compact ? int(a[ids+id]) : id;
                greater += sycl::reduce_over_group(sg, g, sycl::plus<U>());
                equal += sycl::reduce_over_group(sg, e, sycl::plus<U>());
            }
        }
    }
};

inline bool try_launch(sycl::queue& q, const float* scores, int32_t* out,
                       int rows, int pos, int kpool, int k, int stride) {
    static const bool enabled = env_flag("B70_M7_LONG_QSA", false);
    if (!enabled || !qsa_decode::fast_on() || !qsa_decode::topk_fast_on() ||
        !q.is_in_order() || !scores || !out || !eligible(rows,pos,kpool,k,stride)) return false;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<U,1> slm(words,h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows)*WG, WG),
                       LongSelect{scores,out,pos,stride,slm});
    }));
    return true;
}
#endif
} // namespace b70::m7::qsa
