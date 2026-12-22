// Linux CPU only. From repo root (TMPDIR must support sparse files and O_DIRECT):
// g++ -std=c++20 -O1 -g -pthread -DB70_SHARED_HOST_ONLY=1 -ffp-contract=off -no-pie
//   -fsanitize=address,undefined -fno-sanitize-recover=all -DW25Q_INJECT -Wl,--wrap=syscall
//   arcane/tests/test_w25q_engram_uring_cpu.cpp -o /tmp/w25q_trackB/unit
// Run with an optional real MXFP8 sidecar as argv[1].
#include "../src/models/deepseek41_engram.hpp"

#include <cstdarg>
#include <random>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); std::abort(); \
} } while (0)

using namespace b70::dsv41_engram;
using Reader = DeepSeek41EngramReader;
using Rows = std::vector<int32_t>;
constexpr auto flag = "B70_DSV41_ENGRAM_URING_DIRECT";
constexpr auto queue_depth = "B70_DSV41_ENGRAM_URING_QD";

#ifdef W25Q_INJECT
// Only this TU's raw syscall calls are wrapped. Forward actual reads to the
// kernel, including the first SQE of a deliberately partial submission.
enum Fault { none, deny_setup, interrupt_setup, interrupt_enter, partial, reject, invalid, hold };
static std::atomic<Fault> fault{none};
static std::atomic<unsigned> submits{}, interrupts{};
static std::atomic<bool> blocked{};
extern "C" long __real_syscall(long, ...);
extern "C" long __wrap_syscall(long nr, ...) {
    va_list args;
    va_start(args, nr);
    if (nr == SYS_io_uring_setup) {
        const unsigned n = va_arg(args, unsigned);
        auto* params = va_arg(args, io_uring_params*);
        va_end(args);
        if (fault == deny_setup) { errno = EPERM; return -1; }
        if (fault == interrupt_setup) { fault = interrupt_enter; ++interrupts; errno = EINTR; return -1; }
        return __real_syscall(nr, n, params);
    }
    CHECK(nr == SYS_io_uring_enter);
    const int fd = va_arg(args, int);
    unsigned n = va_arg(args, unsigned);
    const unsigned wait = va_arg(args, unsigned);
    va_end(args);
    if (n) {
        if (fault == interrupt_enter) { fault = none; ++interrupts; errno = EINTR; return -1; }
        if (fault == invalid) { fault = none; errno = EINVAL; return -1; }
        if (fault == reject) { fault = none; errno = EOPNOTSUPP; return -1; }
        if (fault == partial) {
            CHECK(n > 1);
            n = 1;
            fault = reject;
        }
        submits += n;
    }
    long rc = __real_syscall(nr, fd, n, wait, wait ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
    if (n && fault == hold) {
        blocked = true;
        while (fault == hold) std::this_thread::yield();
    }
    return rc;
}
#endif

struct Fixture {
    std::string path = (std::filesystem::temp_directory_path() / "w25q-XXXXXX").string();
    int fd = ::mkstemp(path.data());
    EngramTable table{};
    explicit Fixture(uint32_t type) {
        CHECK(fd >= 0);
        const size_t rb = engram_row_bytes(type);
        constexpr size_t base = 4096 - 32; // row zero spans two pages for every format
        std::mt19937 rng(25 + type);
        std::vector<uint8_t> bytes(2048 * rb);
        for (auto& b : bytes) b = uint8_t(rng());
        CHECK(::pwrite(fd, bytes.data(), bytes.size(), base) == ssize_t(bytes.size()));
        CHECK(::pwrite(fd, bytes.data() + 31, rb, base + (kRows - 1) * rb) == ssize_t(rb));
        table = {std::make_shared<const b70::MappedFile>(path, true), base, type, rb};
    }
    ~Fixture() { ::close(fd); if (!path.empty()) ::unlink(path.c_str()); }
};

static std::vector<float> get(Reader& reader, const Rows& rows, int module = 0) {
    std::vector<float> out(rows.size() * kWidth);
    reader.consume_or_read(0, module, rows.data(), rows.size() / kCols, out.data());
    return out;
}

static void parity(Reader& reader, const EngramTable& table, const Rows& rows) {
    const auto actual = get(reader, rows);
    uint8_t raw[Reader::kMaxRowBytes];
    float expected[kWidth];
    for (size_t i = 0; i < rows.size(); ++i) {
        table.file->read_at(raw, table.row_bytes, table.table_base_off + uint64_t(rows[i]) * table.row_bytes);
        engram_dequant_row(table.tensor_type, raw, expected);
        CHECK(!std::memcmp(expected, actual.data() + i * kWidth, sizeof(expected)));
    }
}

static Rows sample() {
    Rows rows(24 * 32);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = int32_t(i);
    rows[1] = kRows - 1;
    rows[2] = rows[3];
    return rows;
}

static void formats() {
    const Rows rows = sample();
    for (auto type : {kTypeQ8_0, kTypeQ2K, kTypeQ3K, kTypeQ4K, kTypeQ5K, kTypeIq4Nl, kTypeBf16, kTypeMxfp8}) {
        Fixture f(type);
        for (int fast : {0, 1}) {
            Reader reader(f.table, fast, 4);
            const unsigned depth = fast ? 64 : 32;
            CHECK(reader.direct_depth() == depth);
            parity(reader, f.table, rows);
            CHECK(reader.direct_depth() == depth && reader.cache_stats().misses == rows.size() - 1);
#ifdef W25Q_INJECT
            const auto before = submits.load();
#endif
            parity(reader, f.table, rows);
            CHECK(reader.cache_stats().hits == rows.size() - 1);
#ifdef W25Q_INJECT
            CHECK(submits == before);
#endif
            get(reader, rows, 1);
            CHECK(reader.cache_stats().misses == 2 * (rows.size() - 1));
            Reader extra(f.table, fast, 2);
            CHECK(!extra.direct_depth()); // 256 two-page slots already allocated
        }
    }
    std::puts("PASS 8 formats, fast + legacy, 4/8 KiB frames, EOF, hits, duplicates, 2 MiB cap");
}

static void failures() {
    Fixture f(kTypeMxfp8);
    auto rows = sample();
    ::setenv(flag, "0", 1);
    {
        Reader buffered(f.table);
        CHECK(!buffered.direct_depth());
        parity(buffered, f.table, rows);
    }
    ::setenv(flag, "1", 1);
#ifdef W25Q_INJECT
    {
        fault = deny_setup;
        Reader buffered(f.table, 1, 1);
        CHECK(!buffered.direct_depth());
        parity(buffered, f.table, rows);
        fault = interrupt_setup;
        Reader reader(f.table, 1, 1);
        parity(reader, f.table, rows);
        CHECK(interrupts == 2 && reader.direct_depth() == 256);
    }
    for (auto mode : {partial, reject, invalid}) {
        Reader reader(f.table, 1, 1);
        fault = mode;
        parity(reader, f.table, rows);
        CHECK(fault == none && !reader.direct_depth());
    }
    {
        Reader reader(f.table, 1, 1);
        fault = hold;
        const auto before = submits.load();
        CHECK(reader.start_prefetch(0, rows.data(), rows.size() / kCols));
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!blocked && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        CHECK(blocked);
        reader.invalidate_pending();
        fault = none;
        parity(reader, f.table, rows);
        CHECK(reader.direct_depth() && submits - before == 256 + rows.size() - 1);
    }
    std::puts("PASS setup denial, EINTR, partial submit, EINVAL, EOPNOTSUPP, in-flight cancellation and reuse");
#else
    std::puts("SKIPPED syscall injection (build with -DW25Q_INJECT -Wl,--wrap=syscall)");
#endif
    {
        Reader reader(f.table, 1, 1);
        CHECK(reader.direct_depth());
        const auto size = f.table.file->size;
        CHECK(!::ftruncate(f.fd, size - 1));
        bool threw = false;
        try { get(reader, rows); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw && !reader.direct_depth());
        CHECK(!::ftruncate(f.fd, size));
        parity(reader, f.table, rows);
    }
    CHECK(!::unlink(f.path.c_str()));
    f.path.clear();
    Reader missing(f.table);
    CHECK(!missing.direct_depth());
    parity(missing, f.table, rows);
    std::puts("PASS short payload, exception and recovery, opt-out and direct open failure");
}

static void real(const char* path) {
    auto t = EngramTable::open(path);
    CHECK(t.tensor_type == kTypeMxfp8 && t.table_base_off + kRows * t.row_bytes == t.file->size);
    std::mt19937_64 rng(25021);
    Rows rows(2048 * kCols);
    for (auto& x : rows) x = std::uniform_int_distribution<int32_t>(0, kRows - 1)(rng);
    rows.front() = 0;
    rows.back() = kRows - 1;
    unsigned crossing = 0;
    for (auto x : rows) crossing += (t.table_base_off + x * t.row_bytes) % 4096 + t.row_bytes > 4096;
    {
        Reader reader(t);
        parity(reader, t, rows);
        CHECK(crossing && reader.direct_depth() == 8);
    }
    // Compare bytes as well as decoded floats (different encodings can
    // represent the same value). The preceding reader has released its budget.
    detail::DirectRows ring;
    CHECK(ring.setup(*t.file, 1));
    uint64_t offsets[detail::DirectRows::max_depth];
    uint8_t expected[kRowBytesMxfp8];
    for (size_t j = 0; j < rows.size(); j += ring.depth()) {
        const unsigned n = unsigned(std::min<size_t>(ring.depth(), rows.size() - j));
        for (unsigned i = 0; i < n; ++i)
            offsets[i] = t.table_base_off + rows[j + i] * t.row_bytes;
        CHECK(ring.read(0, offsets, n, t.row_bytes));
        for (unsigned i = 0; i < n; ++i) {
            t.file->read_at(expected, t.row_bytes, offsets[i]);
            CHECK(!std::memcmp(expected, ring.row(0, i, offsets[i]), t.row_bytes));
        }
    }
    std::printf("PASS real MXFP8 rows=%zu crossing=%u start=0 last=%d raw + FP32 memcmp 0 ULP\n",
                rows.size(), crossing, rows.back());
}

int main(int argc, char** argv) {
    ::unsetenv(flag);
    ::unsetenv("B70_DSV41_ENGRAM_WORKERS");
    ::unsetenv("B70_DSV41_ENGRAM_FAST");
    ::setenv(queue_depth, "999999", 1);
    ::setenv("B70_DSV41_ENGRAM_CACHE_MB", "4", 1);
    formats();
    failures();
    ::unsetenv(queue_depth);
    ::unsetenv(flag);
    if (argc == 2) real(argv[1]);
    else std::puts("SKIPPED real MXFP8 (supply sidecar path)");
}
