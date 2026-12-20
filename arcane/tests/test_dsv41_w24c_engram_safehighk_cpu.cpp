// Linux host only. Compile with -std=c++20 -pthread -Iarcane/include/runtime.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY
#endif
#include "../src/models/deepseek41_engram.hpp"
#include "../src/models/deepseek41_graph.hpp"
#include "dsv41_ep.hpp"

#include <numeric>
#include <unistd.h>

namespace {
namespace eg = b70::dsv41_engram;
namespace ep = b70::dsv41_ep;
namespace graph = b70::dsv41_graph_detail;
using Reader = eg::DeepSeek41EngramReader;
using b70::QualityMode;
using graph::SafeHighKPolicy;
using graph::apply_safe_highk_policy;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); std::abort(); \
} } while (0)

constexpr auto cache_mb = "B70_DSV41_ENGRAM_CACHE_MB";
constexpr size_t mib = 1u << 20;
using Output = std::array<float, eg::kCols * eg::kWidth>;

struct Fixture {
    int fd;
    eg::EngramTable table{};
    explicit Fixture(uint32_t type) {
        auto path = (std::filesystem::temp_directory_path() / "w24c-XXXXXX").string();
        fd = ::mkstemp(path.data());
        CHECK(fd >= 0);
        const size_t rb = eg::engram_row_bytes(type);
        CHECK(!::ftruncate(fd, off_t(4096 + eg::kRows * rb)));
        table = {std::make_shared<const b70::MappedFile>(path, true), 4096, type, rb};
        CHECK(!::unlink(path.c_str()));
    }
    ~Fixture() { ::close(fd); }

    void write(int row, int seed) {
        std::vector<uint8_t> raw(table.row_bytes);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t((seed + i * 13) % 120 + 1);
        CHECK(::pwrite(fd, raw.data(), raw.size(), table.table_base_off + row * raw.size()) == ssize_t(raw.size()));
    }
};

Output lookup(Reader& reader, int module, int row) {
    std::array<int32_t, eg::kCols> rows;
    rows.fill(row);
    Output out;
    reader.consume_or_read(0, module, rows.data(), 1, out.data());
    return out;
}

bool exact(const Output& a, const Output& b) {
    return !std::memcmp(a.data(), b.data(), sizeof(a));
}

void cache_tests() {
    CHECK(!::unsetenv("B70_DSV41_ENGRAM_CACHE_MIB"));
    CHECK(!::unsetenv(cache_mb));
    Fixture f(eg::kTypeMxfp8);
    const auto def = Reader(f.table, 1, 1).cache_stats();
    CHECK(def.bytes_used > 32 * mib && def.bytes_used <= 64 * mib);
    CHECK(!::setenv(cache_mb, "9999999999999999999999999", 1));
    const auto cap = Reader(f.table, 1, 1).cache_stats();
    CHECK(cap.bytes_used > 256 * mib && cap.bytes_used <= 512 * mib);

    for (auto type : {eg::kTypeMxfp8, eg::kTypeQ8_0, eg::kTypeQ2K, eg::kTypeQ3K,
                      eg::kTypeQ4K, eg::kTypeQ5K, eg::kTypeIq4Nl, eg::kTypeBf16}) {
        Fixture a(type), b(type);
        a.write(0, 3);
        b.write(0, 67);
        for (int fast : {0, 1}) {
            CHECK(!::setenv(cache_mb, "0", 1));
            Reader plain(a.table, fast, 2);
            auto ref = lookup(plain, 0, 0);
            CHECK(exact(ref, lookup(plain, 0, 0)));
            auto off = plain.cache_stats();
            CHECK(!off.bytes_used && !off.capacity_rows && !off.hits && !off.misses);
            CHECK(!::setenv(cache_mb, "1", 1));
            Reader cached(a.table, fast, 2), other(b.table, fast, 2);
            CHECK(exact(ref, lookup(cached, 0, 0)));
            CHECK(cached.cache_stats().misses == 1 && !cached.cache_stats().hits);
            CHECK(exact(ref, lookup(cached, 0, 0)));
            CHECK(exact(ref, lookup(cached, 1, 0)));
            CHECK(cached.cache_stats().hits == 1 && cached.cache_stats().misses == 2);
            CHECK(!exact(ref, lookup(other, 0, 0)));
            CHECK(other.cache_stats().misses == 1);
        }
    }

    Reader rd(f.table, 1, 4);
    const auto stats = rd.cache_stats();
    CHECK(stats.bytes_used <= mib && std::has_single_bit(stats.capacity_rows / 4));
    const int stride = int(stats.capacity_rows / 4);
    for (int i = 0; i < 8; ++i) f.write(i * stride, i * 7);
    std::array<Output, 8> refs;
    auto probe = [&](int i, bool hit) {
        const auto before = rd.cache_stats();
        const auto out = lookup(rd, 0, i * stride);
        const auto after = rd.cache_stats();
        CHECK(after.hits == before.hits + hit && after.misses == before.misses + !hit);
        if (hit) CHECK(exact(out, refs[i]));
        else refs[i] = out;
    };
    for (int i = 0; i < 4; ++i) probe(i, false);
    probe(0, true);
    probe(4, false); // evicts 1, FIFO would evict 0
    probe(0, true);
    probe(1, false); // evicts 2
    probe(3, true);
    probe(2, false); // evicts 4
    CHECK(rd.cache_stats().evictions == 3);
    for (int i = 5; i < 8; ++i) probe(i, false);
    std::array<std::thread, 4> threads;
    for (int t = 0; t < 4; ++t) threads[t] = std::thread([&, t] {
        for (int i = 0; i < 100; ++i) {
            const int j = (i + t) % 8;
            CHECK(exact(lookup(rd, t % 2, j * stride), refs[j]));
        }
    });
    for (auto& t : threads) t.join();

    // Invalidate an outstanding ticket, change the file size and contents, then reopen.
    std::array<int32_t, eg::kCols> zeros{};
    const auto stale = rd.start_prefetch(0, zeros.data(), 1);
    rd.invalidate_pending();
    CHECK(!::ftruncate(f.fd, off_t(f.table.file->size + 1)));
    f.write(0, 98);
    Output changed;
    rd.consume_or_read(stale, 0, zeros.data(), 1, changed.data());
    CHECK(!exact(changed, refs[0]));
    Reader fresh(f.table, 1, 1);
    CHECK(exact(changed, lookup(fresh, 0, 0)) && fresh.cache_stats().misses == 1);
    std::puts("PASS Engram 8 formats, budgets, LRU, module/table isolation, reset, 4 concurrent callers");
}

using Ids = std::array<int32_t, 48>;
using Weights = std::array<float, 48>;

void exchange_tests(const Ids& ids, const Weights& weights) {
    // Compare the actual host planners and reconstruct ordered slots after padding/scatter.
    const auto six = ep::build_ep6_route_plan(ids.data(), weights.data(), 8, nullptr, true);
    Weights reference{};
    for (int r = 0; r < 6; ++r) {
        for (auto h : six.rank_hits[r]) {
            const int i = h.token_idx * 6 + h.slot_idx;
            CHECK(h.weight && ids[i] == 64 * r + h.local_expert);
            reference[i] = h.weight;
        }
    }
    CHECK(reference == weights);
    auto padded = ids;
    const size_t holes = graph::pad_safe_highk_epn(padded.data(), weights.data(), padded.size());
    CHECK(holes > 0 && holes + six.total_hits() == ids.size());
    for (int n = 1; n <= 8; ++n) {
        auto place = ep::Dsv41PlacementPlan::make_uniform(n);
        auto plan = ep::build_epn_route_plan(place, padded.data(), weights.data(), 8, false);
        CHECK(plan.total_hits() == 48);
        Weights actual{};
        size_t active = 0;
        for (int r = 0; r < n; ++r) {
            const auto& hits = plan.rank_hits[r];
            if (hits.empty()) continue;
            ep::EpRankHit kept[48];
            uint16_t rows[48];
            int count = graph::compact_safe_highk_hits(hits.data(), int(hits.size()), kept, rows);
            CHECK(count > 0);
            active += count;
            for (int j = 0; j < count; ++j) {
                const auto& h = hits.at(rows[j]);
                const int i = h.token_idx * 6 + h.slot_idx;
                CHECK(h.weight && kept[j].weight == h.weight && kept[j].token_idx == h.token_idx);
                CHECK(ids[i] == place.target_exp_offset[r] + kept[j].local_expert);
                CHECK(!actual[i]);
                actual[i] = kept[j].weight;
            }
        }
        CHECK(active == six.total_hits() && actual == reference);
    }
    std::puts("PASS EP6 and EP-N (1..8) identical active experts, weights and slot order");
}

void routing_tests() {
    constexpr auto flag = "B70_DSV41_SAFE_HIGHK";
    constexpr auto budget = "B70_DSV41_SAFE_HIGHK_BUDGET";
    CHECK(!::unsetenv(flag) && !::unsetenv(budget));
    const auto policy = SafeHighKPolicy::from_env();
    constexpr Ids ids{0,64,128,192,256,320, 10,11,12,13,14,0, 11,64,13,15,16,14, 13,20,21,22,16,12,
                      22,21,23,24,25,20, 25,30,11,12,14,13, 32,33,34,35,36,37, 33,38,39,40,41,42};
    constexpr float values[]{.125f, .5f, .25f, .25f, .3125f, .0625f};
    Weights native;
    for (size_t i = 0; i < native.size(); ++i) native[i] = values[i % 6];
    auto w = native;
    auto inactive = [&](const SafeHighKPolicy& p, QualityMode mode, int M, int verify) {
        CHECK(!apply_safe_highk_policy(p, mode, M, verify, ids.data(), w.data()));
        CHECK(!std::memcmp(native.data(), w.data(), sizeof(w)));
    };
    inactive(policy, QualityMode::Balanced, 8, 8);
    inactive(policy, QualityMode::Speed, 8, 8); // resident (!offload_active) stays off by default
    inactive(policy, QualityMode::Speed, 1, 1);
    inactive(policy, QualityMode::Speed, 4, 0);
    inactive(policy, QualityMode::Speed, 9, 9);
    inactive(policy, QualityMode::Speed, 9, 0);
    CHECK(!apply_safe_highk_policy(policy, QualityMode::Speed, 1, 1, ids.data(), w.data(), true));
    CHECK(!apply_safe_highk_policy(policy, QualityMode::Balanced, 8, 8, ids.data(), w.data(), true));
    CHECK(!::setenv(flag, "0", 1));
    CHECK(!apply_safe_highk_policy(SafeHighKPolicy::from_env(), QualityMode::Speed, 8, 8, ids.data(), w.data(), true));
    CHECK(!::setenv(flag, "1", 1));
    const auto opt = SafeHighKPolicy::from_env();
    for (int m = 1; m <= 8; ++m) {
        inactive(opt, QualityMode::Lossless, m, m);
        CHECK(!apply_safe_highk_policy(opt, QualityMode::Lossless, m, m, ids.data(), w.data(), true));
    }

    CHECK(apply_safe_highk_policy(policy, QualityMode::Speed, 8, 8, ids.data(), w.data(), true));
    CHECK(!std::memcmp(w.data(), native.data(), 6 * sizeof(float)));
    // Slot 1 is strongest, then 4, then 2 and 3 tie. ID 13 dropped on row 1
    // must cost a slot on row 2. Reused experts remain free even after the budget runs out.
    constexpr const char* masks[]{"111111", "011011", "111011", "111011", "010011", "111111", "010000", "110000"};
    for (int m = 0; m < 8; ++m) {
        double retained = 0;
        for (int k = 0; k < 6; ++k)
            if (masks[m][k] == '1') retained += values[k];
        double mass = 0;
        for (int k = 0; k < 6; ++k) {
            const auto got = w[m * 6 + k];
            CHECK(got == (masks[m][k] == '1' ? float(1.5 * values[k] / retained) : 0.f));
            mass += got;
        }
        CHECK(std::abs(mass - 1.5) <= 1.e-7);
    }
    exchange_tests(ids, w);
    auto twice = w;
    CHECK(apply_safe_highk_policy(policy, QualityMode::Speed, 8, 8, ids.data(), twice.data(), true));
    CHECK(!std::memcmp(twice.data(), w.data(), sizeof(w)));
    for (int m = 2; m <= 8; ++m) {
        auto again = native;
        CHECK(apply_safe_highk_policy(opt, QualityMode::Balanced, m, m, ids.data(), again.data()));
        CHECK(!std::memcmp(again.data(), w.data(), m * 6 * sizeof(float)));
        CHECK(std::equal(again.begin() + m * 6, again.end(), native.begin() + m * 6));
    }

    // Reject a malformed late row before partially pruning the packet.
    auto invalid = native;
    std::fill_n(invalid.data() + 42, 6, 0.f);
    auto unchanged = invalid;
    try {
        apply_safe_highk_policy(policy, QualityMode::Speed, 8, 8, ids.data(), invalid.data(), true);
        CHECK(false);
    } catch (const std::runtime_error&) {}
    CHECK(invalid == unchanged);

    Ids disjoint;
    std::iota(disjoint.begin(), disjoint.end(), 0);
    w.fill(.25f);
    CHECK(apply_safe_highk_policy(policy, QualityMode::Speed, 8, 8, disjoint.data(), w.data(), true));
    constexpr int counts[]{6,3,2,2,1,1,1,1};
    for (int m = 0; m < 8; ++m) {
        const float* row = w.data() + m * 6;
        CHECK(std::accumulate(row, row + 6, 0.f) == 1.5f);
        for (int k = 0; k < 6; ++k) CHECK(row[k] == (k < counts[m] ? 1.5f / counts[m] : 0.f));
    }
    exchange_tests(disjoint, w); // all hits owned by one rank, even on eight cards

    CHECK(!::setenv(budget, "0,6,1,0", 1));
    auto custom = SafeHighKPolicy::from_env();
    CHECK((custom.budget == std::array<int, 4>{0,6,1,0}));
    w = native;
    CHECK(apply_safe_highk_policy(custom, QualityMode::Balanced, 8, 8, disjoint.data(), w.data()));
    for (int m = 1; m < 8; ++m) {
        for (int k = 0; k < 6; ++k)
            CHECK(w[6 * m + k] == (m == 2 ? values[k] : (k == 1 ? 1.5f : 0.f)));
    }
    w = native;
    CHECK(apply_safe_highk_policy(custom, QualityMode::Speed, 2, 2, ids.data(), w.data(), true));
    CHECK(w[11] == 1.5f && !w[7]); // zero budget with free reuse
    for (const char* bad : {"3,2", "7,2,2,1", "3,2,,1", "-1,2,2,1", "3,2,2,1,"}) {
        CHECK(!::setenv(budget, bad, 1));
        try {
            (void)SafeHighKPolicy::from_env();
            CHECK(false);
        } catch (const std::invalid_argument&) {}
    }
    std::puts("PASS SafeHighK modes, widths, decay, free reuse, proportional scale, idempotence and overrides");
}
} // namespace

int main() {
    cache_tests();
    routing_tests();
}
