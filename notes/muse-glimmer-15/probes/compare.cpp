// Compare the previous fixed-rank vector copy with the constant-rank kernel.
// Local device memory only. No peer traffic or model throughput is timed.
#include "tp_row_gather.hpp"
#include <chrono>
#include <cstdio>
#include <random>

using namespace b70;
template<int TP>
struct VectorColumns {
    const sycl::uint4* in[4];
    sycl::uint4* out;
    TpColumnPlan plan;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    // A dynamic index into all three arrays places an 88-byte private
    // copy per lane in memory on Xe2 at TP4. Keep the rank constant at
    // each load, including on the uneven four-way feed-forward split.
    template<int R>
    sycl::uint4 column(size_t m, int i) const {
        return in[R][m * (plan.width[R] / 4) + (i - plan.offset[R] / 4)];
    }
    void operator()(sycl::nd_item<2> it) const {
        const size_t m = it.get_global_id(0);
        const int i = int(it.get_global_id(1));
        if (i >= plan.total / 4) return;
        auto& dst = out[m * (plan.total / 4) + i];
        if constexpr (TP == 4) {
            if (i >= plan.offset[2] / 4) {
                dst = i < plan.offset[3] / 4 ? column<2>(m, i) : column<3>(m, i);
                return;
            }
        }
        dst = i < plan.offset[1] / 4 ? column<0>(m, i) : column<1>(m, i);
    }
};

static size_t compare(sycl::queue& q, const std::array<int, 4>& widths, int m, std::mt19937& rng) {
    const TpColumnPlan plan(4, widths);
    const size_t count = size_t(m) * plan.total;
    std::vector<uint32_t> host(count), gold(count), raw(count);
    for (auto& x : host)
        x = rng();
    auto* in = sycl::malloc_device<sycl::uint4>(count / 4, q);
    auto* out = sycl::malloc_device<sycl::uint4>(count / 4, q);
    auto* src = sycl::malloc_device<float>(count, q);
    auto* dst = sycl::malloc_device<float>(count, q);
    if (!in || !out || !src || !dst)
        throw std::bad_alloc();
    q.memcpy(in, host.data(), count * 4).wait_and_throw();
    q.memcpy(src, host.data(), count * 4).wait_and_throw();
    VectorColumns<4> old{{}, out, plan};
    TpGatherColumns<4> now{{}, dst, plan};
    for (int r = 0; r < 4; ++r) {
        old.in[r] = in + size_t(m) * plan.offset[r] / 4;
        now.in[r] = src + size_t(m) * plan.offset[r];
        for (int row = 0; row < m; ++row)
            std::copy_n(host.data() + size_t(m) * plan.offset[r] + size_t(row) * widths[r], widths[r],
                        gold.data() + size_t(row) * plan.total + plan.offset[r]);
    }
    const size_t span = ((size_t(plan.total) / 4 + 63) / 64) * 64;
    sycl::nd_range<2> grid({size_t(m), span}, {1, 64});
    auto run = [&](int which, int n) {
        auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < n; ++j) {
            if (which)
                q.parallel_for(grid, now);
            else
                q.parallel_for(grid, old);
        }
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / n;
    };
    double trials[2][8];
    for (int k = 0; k < 2; ++k) {
        void* result = k ? static_cast<void*>(dst) : static_cast<void*>(out);
        q.memset(result, 0, count * 4).wait_and_throw();
        run(k, 4);
        q.memcpy(raw.data(), result, count * 4).wait_and_throw();
        if (gold != raw)
            throw std::runtime_error("gather mismatch");
    }
    for (int i = 0; i < 8; ++i)
        for (int a = 0; a < 2; ++a) {
            const int k = a ^ (i & 1);
            trials[k][i] = run(k, m < 32 ? 512 : 64);
        }
    for (auto& t : trials)
        std::sort(t, t + 8);
    std::printf("COLS width=%d m=%d exact=%zu uint4_us=%.4f bytes_us=%.4f\n", plan.total, m, count,
                (trials[0][3] + trials[0][4]) / 2, (trials[1][3] + trials[1][4]) / 2);
    sycl::free(dst, q);
    sycl::free(src, q);
    sycl::free(out, q);
    sycl::free(in, q);
    return count;
}

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    const auto d = enumerate_intel_gpus().at(std::stoul(argv[1]));
    sycl::queue q(sycl::context(d), d, sycl::property::queue::in_order{});
    std::mt19937 rng(1214);
    size_t checked = 0;
    for (int m : {1, 4, 8, 33, 128, 256}) {
        checked += compare(q, {1024, 1024, 1024, 1024}, m, rng);
        checked += compare(q, {5120, 5120, 4864, 4864}, m, rng);
        checked += compare(q, {1664, 1664, 1664, 1664}, m, rng);
        checked += compare(q, {4, 64, 64, 4}, m, rng);
    }
    std::printf("GATHER_OK %zu\n", checked);
}
