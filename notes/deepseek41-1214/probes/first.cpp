// Diagnostic only. Uses the production pool, original GGUF byte extents and copy queue.
#include "device.hpp"
#include "dsv41_expert_tier.hpp"
#include <chrono>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
using namespace b70;
namespace tier = b70::dsv41_tier;
namespace {
using tick = std::chrono::steady_clock;
double us(tick::time_point start, tick::time_point end = tick::now()) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}
std::atomic<uint64_t> read_ns;
ssize_t tracked_read(int fd, void* dst, size_t n, off_t off) {
    auto start = tick::now();
    ssize_t got = ::pread(fd, dst, n, off);
    int saved = errno;
    read_ns.fetch_add(uint64_t(us(start) * 1000), std::memory_order_relaxed);
    errno = saved;
    return got;
}
struct Slice {
    tier::WeightSlice slice;
    const uint8_t* ref;
};
struct Batch {
    std::array<std::array<Slice, 3>, 8> rows;
};
struct Work {
    std::mutex mu;
    sycl::queue& q;
    std::array<uint8_t*, 3> base;
    tick::time_point begin{};
    double first = 0, copy = 0, wait = 0;
    size_t bytes = 0;
    int count = 0;
    Work(sycl::queue& cq, DeviceContext& d) : q(cq) {
        for (auto& b : base)
            b = d.alloc_dev<uint8_t>(8 * slot);
    }
    static constexpr size_t slot = 8u << 20;
    void reset() {
        first = copy = wait = 0;
        count = 0;
        bytes = 0;
        read_ns.store(0, std::memory_order_relaxed);
        begin = tick::now();
    }
};
struct Destination {
    Work* work;
    std::array<uint8_t*, 3> dst;
    std::array<size_t, 3> sizes;
    static int consume(void* ctx, size_t, int p, size_t, size_t, std::span<const uint8_t> bytes) noexcept {
        const auto& d = *static_cast<Destination*>(ctx);
        if (p < 0 || p > 2 || d.sizes[p] != bytes.size())
            return EINVAL;
        try {
            Work& w = *d.work;
            auto before = tick::now();
            std::lock_guard lock(w.mu);
            auto acquired = tick::now();
            if (!w.count)
                w.first = us(w.begin, acquired);
            w.q.memcpy(d.dst[p], bytes.data(), bytes.size());
            w.q.wait_and_throw();
            w.copy += us(acquired);
            w.wait += us(before, acquired);
            w.count++;
            w.bytes += bytes.size();
            return 0;
        } catch (...) {
            return EIO;
        }
    }
};
struct Measurement {
    double wall, first, copy, wait, read;
    size_t bytes;
};
struct Experiment {
    int pieces;
    std::vector<tier::ExpertDesc> descs;
    std::vector<Destination> consumers;
    std::vector<tier::FetchSliceRequest> requests;
    std::unique_ptr<tier::Dsv41TieredExpertPool> pool;
    explicit Experiment(int cuts, const std::vector<Batch>& batches, const std::vector<std::string>& paths,
                        Work& work)
        : pieces(cuts) {
        consumers.reserve(batches.size() * 8 * pieces);
        for (int b = 0; b < int(batches.size()); ++b) {
            for (int i = 0; i < 8; ++i)
                for (int c = 0; c < pieces; ++c) {
                    Destination d{&work, {}, {}};
                    auto sub = [&](int part) {
                        auto s = batches[b].rows[i][part].slice;
                        auto boundary = [&](int k) -> size_t {
                            if (!k)
                                return 0;
                            if (k == pieces)
                                return s.byte_len;
                            return (s.byte_len * k / pieces + tier::frame_head(s)) / 4096 * 4096 -
                                   tier::frame_head(s);
                        };
                        size_t first = boundary(c), end = boundary(c + 1);
                        if (end < first + 4096 || end > s.byte_len || s.byte_len > Work::slot)
                            throw std::runtime_error("bad extent");
                        s.byte_len = end - first;
                        s.file_offset += first;
                        d.dst[part] = work.base[part] + i * Work::slot + first;
                        d.sizes[part] = s.byte_len;
                        return s;
                    };
                    size_t index = descs.size();
                    descs.push_back({uint32_t(b), uint32_t(i * pieces + c), sub(0), sub(1), sub(2)});
                    consumers.push_back(d);
                    requests.push_back({index, &consumers.back(), &Destination::consume});
                }
        }
        pool = std::make_unique<tier::Dsv41TieredExpertPool>(descs, paths, 0, 0, 0, 4, tracked_read);
        if (pool->plan().tier2_experts != descs.size())
            throw std::runtime_error("expected all Tier 2");
    }
    Measurement run(Work& work, const Batch& b, int at, int count, bool check) {
        auto jobs = std::span<const tier::FetchSliceRequest>(requests).subspan(at * 8 * pieces, count * pieces);
        if (check)
            for (auto p : work.base)
                work.q.memset(p, 0x5a, count * Work::slot).wait_and_throw();
        auto a = pool->tier2_stats();
        work.reset();
        int rc = pool->fetch_tier2_batch_slices(jobs);
        work.q.wait_and_throw();
        double wall = us(work.begin);
        auto z = pool->tier2_stats();
        if (rc || work.count != count * pieces * 3 || z.direct_reads - a.direct_reads != size_t(work.count) ||
            z.buffered_reads || z.fallback_events)
            throw std::runtime_error("direct reads failed");
        size_t bytes = 0;
        std::vector<uint8_t> result;
        for (int i = 0; i < count; ++i)
            for (int p = 0; p < 3; ++p) {
                auto item = b.rows[i][p];
                bytes += item.slice.byte_len;
                if (check) {
                    result.resize(item.slice.byte_len);
                    work.q.memcpy(result.data(), work.base[p] + i * Work::slot, result.size()).wait_and_throw();
                    if (std::memcmp(item.ref, result.data(), result.size()) != 0)
                        throw std::runtime_error("incorrect bytes");
                }
            }
        if (bytes != work.bytes)
            throw std::runtime_error("incomplete copy");
        return {wall, work.first, work.copy, work.wait, read_ns.load() * 0.001, bytes};
    }
};
} // namespace
int main(int argc, char** argv) try {
    if (argc != 4)
        throw std::invalid_argument("FILE CARD ROUNDS-OR-0");
    int card = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
    if (rounds < 0 || rounds > 16)
        throw std::invalid_argument("rounds");
    auto devs = enumerate_intel_gpus();
    DeviceContext d(devs.at(card), card);
    sycl::queue q = make_bcs_copy_queue(d, false);
    std::cout << "COPY_QUEUE in_order=" << q.is_in_order() << std::endl;
    Work work(q, d);
    GGUFFile g(argv[1]);
    std::vector<Batch> batches;
    std::vector<std::string> paths;
    for (int layer : {0, 3, 7, 10, 15, 19, 23, 26, 29, 33, 36, 39}) {
        auto& b = batches.emplace_back();
        for (int p : {0, 1, 2}) {
            std::string n = "blk." + std::to_string(layer) + ".ffn_" +
                            (p == 0   ? "gate"
                             : p == 1 ? "up"
                                      : "down") +
                            "_exps.weight";
            const auto& t = g.require(n);
            auto f = t.file_ptr;
            if (!f || !f->data || t.host_ptr < f->data || t.ne[2] != 384 || t.nbytes % 384)
                throw std::runtime_error("shape");
            auto it = std::find(paths.begin(), paths.end(), f->path);
            size_t shard = it - paths.begin();
            if (it == paths.end())
                paths.push_back(f->path);
            for (int i = 0; i < 8; ++i) {
                size_t size = t.nbytes / 384;
                const auto* ref = t.host_ptr + ((layer * 23 + i * 11 + 17) % 384) * size;
                b.rows[i][p] = {{shard, uint64_t(ref - f->data), size}, ref};
            }
        }
    }
    std::vector<Experiment> experiments;
    for (int cuts : {1, 2, 4, 8})
        experiments.emplace_back(cuts, batches, paths, work);
    for (int count : {1, 2, 8}) {
        size_t checked = 0;
        for (int b = 0; b < int(batches.size()); ++b) {
            for (auto& e : experiments)
                checked += e.run(work, batches[b], b, count, true).bytes;
        }
        std::cout << "CHECKED count=" << count << " bytes=" << checked << std::endl;
        for (int r = 0; r < rounds; ++r) {
            for (int b = 0; b < int(batches.size()); ++b)
                for (int j = 0; j < 4; ++j) {
                    int arm = (b + r) % 2 ? 3 - j : j;
                    auto& e = experiments[arm];
                    auto t = e.run(work, batches[b], b, count, false);
                    std::printf("TIMES %d %d %d %d %zu %.2f %.2f %.2f %.2f %.2f\n", count, e.pieces, r, b,
                                t.bytes, t.wall, t.first, t.copy, t.wait, t.read);
                }
            std::fflush(stdout);
        }
    }
    for (auto& e : experiments) {
        auto t = e.pool->tier2_stats();
        std::cout << "READS " << e.pieces << " " << t.direct_reads << " " << t.direct_bytes << " "
                  << t.buffered_reads << " " << t.fallback_events << std::endl;
    }
    std::cout << "EXPERT_SLICE_PASS" << std::endl;
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
}
