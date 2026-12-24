// Wave-28V: DeepSeek41EngramReader raw_out (MXFP8 file rows, decoded on the device). Linux host only, sparse table.
// g++ -std=c++20 -O2 -pthread -ffp-contract=off -DB70_SHARED_HOST_ONLY -Wall -Wextra -Werror
//     -Iinclude -Iinclude/runtime -Iinclude/loaders tests/test_dsv41_w28v_engram_raw_cpu.cpp
#include "../src/models/deepseek41_engram.hpp"

#include <cstdio>
#include <numeric>
#include <random>
#include <thread>
#include <unistd.h>

namespace {
namespace eg = b70::dsv41_engram;
using Reader = eg::DeepSeek41EngramReader;
using Rows = std::vector<int32_t>;
constexpr size_t kBase = 4160, kData = 8192;
constexpr int32_t kLast = int32_t(eg::kRows - 1);
constexpr auto kCacheEnv = "B70_DSV41_ENGRAM_CACHE_MIB";
size_t compared = 0;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); std::abort(); \
} } while (0)

template<class E, class F> void rejects(F f) {
    try { f(); } catch (const E&) { return; }
    CHECK(false);
}

struct Fixture {
    std::string name;
    int fd;
    size_t rb;
    std::vector<uint8_t> bytes;
    eg::EngramTable table{};
    explicit Fixture(uint32_t type) : rb(eg::engram_row_bytes(type)), bytes(kData * rb) {
        name = (std::filesystem::temp_directory_path() / "w28v-XXXXXX").string();
        fd = ::mkstemp(name.data());
        CHECK(fd >= 0);
        CHECK(::ftruncate(fd, off_t(kBase + eg::kRows * rb)) == 0);
        table = {std::make_shared<const b70::MappedFile>(name, true), kBase, type, rb};
        std::mt19937 rng(2828 + type);
        for (auto& b : bytes) b = uint8_t(rng());
        write();
    }
    ~Fixture() {
        ::close(fd);
        if (!name.empty()) ::unlink(name.c_str());
    }
    void write() {
        CHECK(::pwrite(fd, bytes.data(), bytes.size(), kBase) == ssize_t(bytes.size()));
        CHECK(::pwrite(fd, bytes.data() + rb, rb, off_t(kBase + size_t(kLast) * rb)) == ssize_t(rb));
    }
    const uint8_t* row(int32_t r) const { return bytes.data() + (r == kLast ? 1 : size_t(r)) * rb; }
};

Rows random_rows(std::mt19937& rng, size_t n_pos, int32_t range) {
    Rows r(n_pos * eg::kCols);
    for (auto& v : r) v = int32_t(rng() % uint32_t(range));
    return r;
}

// Raw bytes against the file, and their CPU decode against the FP32 reader.
void check(Reader& raw, Reader& plain, const Fixture& f, int module, const Rows& rows, uint64_t ticket) {
    const size_t n = rows.size();
    std::vector<uint8_t> out(n * f.rb + 64, 0xa5);
    uint64_t wait = ~uint64_t{0};
    raw.consume_or_read_raw(ticket, module, rows.data(), n / eg::kCols, out.data(), &wait);
    CHECK(wait != ~uint64_t{0});
    for (size_t i = 0; i < n; ++i) CHECK(!std::memcmp(out.data() + i * f.rb, f.row(rows[i]), f.rb));
    for (size_t i = n * f.rb; i < out.size(); ++i) CHECK(out[i] == 0xa5);
    std::vector<float> ref(n * eg::kWidth), dec(eg::kWidth);
    plain.consume_or_read(0, module, rows.data(), n / eg::kCols, ref.data());
    for (size_t i = 0; i < n; ++i) {
        eg::mxfp8_dequant_row(out.data() + i * f.rb, dec.data());
        CHECK(!std::memcmp(dec.data(), ref.data() + i * eg::kWidth, eg::kWidth * sizeof(float)));
    }
    compared += n;
}

void raw_mode(const char* budget, int workers) {
    CHECK(::setenv(kCacheEnv, budget, 1) == 0);
    Fixture f(eg::kTypeMxfp8);
    Reader raw(f.table, 1, workers, true), plain(f.table, 1, workers);
    CHECK(raw.raw_out() && !plain.raw_out());
    std::mt19937 rng(7);

    // The two consume calls are exclusive, and a refused call leaves the pending batch usable.
    const Rows first = random_rows(rng, 3, 64);
    std::vector<float> f32(first.size() * eg::kWidth);
    std::vector<uint8_t> bytes(first.size() * f.rb);
    const auto t0 = raw.start_prefetch(0, first.data(), 3);
    rejects<std::logic_error>([&] { raw.consume_or_read(t0, 0, first.data(), 3, f32.data()); });
    rejects<std::logic_error>([&] { plain.consume_or_read_raw(0, 0, first.data(), 3, bytes.data()); });
    rejects<std::invalid_argument>([&] { raw.consume_or_read_raw(t0, 0, first.data(), 3, nullptr); });
    const Rows bad(eg::kCols, -1);
    rejects<std::out_of_range>([&] { raw.consume_or_read_raw(0, 0, bad.data(), 1, bytes.data()); });
    check(raw, plain, f, 0, first, t0);

    // Heavy duplicates, all distinct rows, one repeated row, the last table row; with and without a prefetch.
    for (size_t n_pos : {size_t{1}, size_t{2}, size_t{17}, size_t{64}, size_t{256}, size_t{512}})
        for (int32_t range : {1, 40, int32_t(kData)})
            for (int module = 0; module < 2; ++module) {
                Rows r = random_rows(rng, n_pos, range);
                r[r.size() / 2] = kLast;
                check(raw, plain, f, module, r, module ? raw.start_prefetch(module, r.data(), n_pos) : 0);
            }

    // Carry-forward: grow, shrink and shift a pending batch without consuming it.
    for (int round = 0; round < 40; ++round) {
        Rows a = random_rows(rng, 1 + rng() % 96, 3000), b = a;
        const uint64_t ta = raw.start_prefetch(0, a.data(), a.size() / eg::kCols);
        CHECK(ta && raw.start_prefetch(0, a.data(), a.size() / eg::kCols) == ta);   // the same rows keep the ticket
        if (round & 1) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const Rows more = random_rows(rng, 1 + rng() % 96, 3000);
        if (round % 3 == 0) b.insert(b.end(), more.begin(), more.end());
        else if (round % 3 == 1) b.resize((b.size() / eg::kCols + 1) / 2 * eg::kCols);
        else for (size_t i = 0; i < b.size(); i += 5) b[i] = more[i % more.size()];
        const uint64_t tb = raw.start_prefetch(0, b.data(), b.size() / eg::kCols);
        check(raw, plain, f, 0, b, tb);
    }

    // Every row carried: no worker runs, the bytes come from the previous slab.
    Rows a = random_rows(rng, 32, 500), sub(a.begin(), a.begin() + 8 * eg::kCols);
    (void)raw.start_prefetch(1, a.data(), 32);
    while (true) {
        try { (void)raw.read_counts(1); break; } catch (const std::logic_error&) { std::this_thread::yield(); }
    }
    const auto before = raw.cache_stats();
    const uint64_t ts = raw.start_prefetch(1, sub.data(), 8);
    const auto after = raw.cache_stats();
    CHECK(before.hits == after.hits && before.misses == after.misses);
    check(raw, plain, f, 1, sub, ts);

    // Rollback drops the ticket; the next consume reads again.
    const uint64_t dead = raw.start_prefetch(0, a.data(), 32);
    raw.invalidate_pending();
    check(raw, plain, f, 0, a, dead);

    // A rewritten table must not serve carried or cached bytes.
    (void)raw.start_prefetch(0, a.data(), 32);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    for (auto& v : f.bytes) v = uint8_t(v * 5 + 3);
    f.write();
    Rows moved = a;
    moved[0] = (moved[0] + 1) % 500;
    check(raw, plain, f, 0, moved, 0);
}

// Unsupported requests keep the FP32 reader.
void fallback() {
    CHECK(::setenv(kCacheEnv, "8", 1) == 0);
    std::mt19937 rng(9);
    for (uint32_t type : {eg::kTypeQ5K, eg::kTypeBf16, eg::kTypeQ8_0, eg::kTypeIq4Nl, eg::kTypeMxfp8}) {
        Fixture f(type);
        const int fast = type == eg::kTypeMxfp8 ? 0 : 1;   // MXFP8: the legacy reader
        Reader rd(f.table, fast, 4, true);
        CHECK(!rd.raw_out());
        const Rows r = random_rows(rng, 20, 200);
        std::vector<float> out(r.size() * eg::kWidth), ref(eg::kWidth);
        std::vector<uint8_t> bytes(r.size() * f.rb);
        rejects<std::logic_error>([&] { rd.consume_or_read_raw(0, 0, r.data(), 20, bytes.data()); });
        rd.consume_or_read(rd.start_prefetch(0, r.data(), 20), 0, r.data(), 20, out.data());
        for (size_t i = 0; i < r.size(); ++i) {
            eg::engram_dequant_row(type, f.row(r[i]), ref.data());
            CHECK(!std::memcmp(ref.data(), out.data() + i * eg::kWidth, eg::kWidth * sizeof(float)));
        }
        compared += r.size();
    }
}
} // namespace

int main() {
    raw_mode("0", 4);
    raw_mode("8", 32);
    CHECK(::setenv("B70_DSV41_ENGRAM_URING_DIRECT", "0", 1) == 0);
    raw_mode("1", 7);
    fallback();
    std::printf("PASS w28v raw Engram reader: %zu rows compared\n", compared);
}
