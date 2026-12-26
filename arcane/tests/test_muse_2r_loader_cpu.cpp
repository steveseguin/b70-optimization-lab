// Host-only CPU test for muse_glimmer_loader.hpp (zero SYCL, ASan+UBSan clean).
// Build: g++ -O2 -std=c++20 -fsanitize=address,undefined -pthread with includes arcane/include,
// arcane/include/loaders, arcane/include/runtime, arcane/src, arcane/src/models and -DB70_SHARED_HOST_ONLY.
#include "muse_glimmer_loader.hpp"

#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <random>
#include <set>
#include <thread>
#include <unistd.h>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);
    }
}

struct TempFile {
    std::string path;
    int fd = -1;
    TempFile() {
        char tmpl[] = "/tmp/muse_2r_loader_XXXXXX";
        fd = ::mkstemp(tmpl);
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        path = tmpl;
    }
    ~TempFile() {
        if (fd >= 0) ::close(fd);
        if (!path.empty()) ::unlink(path.c_str());
    }
};

struct FdSaver {
    b70::MappedFile& mf;
    int saved;
    explicit FdSaver(b70::MappedFile& m) : mf(m), saved(m.fd) {}
    ~FdSaver() { mf.fd = saved; }
};

void ref_split(const uint8_t* raw, size_t rows, int K, uint8_t* codes, uint8_t* scales) {
    for (size_t b = 0, blocks = rows * size_t(K / 32); b < blocks; ++b) {
        std::memcpy(scales + b * 2, raw + b * 34, 2);
        std::memcpy(codes + b * 32, raw + b * 34 + 2, 32);
    }
}

void fill_pattern(uint8_t* p, size_t n, uint64_t seed) {
    uint64_t s = seed ? seed : 0x9e3779b97f4a7c15ull;
    size_t i = 0;
    while (i < n) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        for (int k = 0; k < 8 && i < n; ++k, ++i) p[i] = uint8_t((s >> (k * 8)) & 0xff);
    }
}

void test_parse_fast_load() {
    check(b70::muse::parse_fast_load(nullptr, true), "parse_fast_load nullptr default true");
    check(!b70::muse::parse_fast_load(nullptr, false), "parse_fast_load nullptr default false");
    check(b70::muse::parse_fast_load("", true), "parse_fast_load empty default true");
    check(!b70::muse::parse_fast_load("", false), "parse_fast_load empty default false");
    check(b70::muse::parse_fast_load("auto", true), "parse_fast_load auto true");
    check(!b70::muse::parse_fast_load("auto", false), "parse_fast_load auto default false");
    check(b70::muse::parse_fast_load("1", false), "parse_fast_load 1 overrides false");
    check(!b70::muse::parse_fast_load("0", true), "parse_fast_load 0 overrides true");
    check(b70::muse::parse_fast_load("invalid_value", true), "parse_fast_load invalid -> default true");
    check(!b70::muse::parse_fast_load("invalid_value", false), "parse_fast_load invalid -> default false");
    check(b70::muse::parse_fast_load(" 1\n", false), "parse_fast_load whitespace 1");

    const char* prev = std::getenv("B70_MUSE_FAST_LOAD");
    const std::string saved = prev ? prev : "";
    const bool had = prev != nullptr;
    ::setenv("B70_MUSE_FAST_LOAD", "0", 1);
    check(!b70::muse::parse_fast_load_env(true), "parse_fast_load_env reads 0");
    ::setenv("B70_MUSE_FAST_LOAD", "auto", 1);
    check(b70::muse::parse_fast_load_env(true), "parse_fast_load_env auto default true");
    if (had) ::setenv("B70_MUSE_FAST_LOAD", saved.c_str(), 1);
    else ::unsetenv("B70_MUSE_FAST_LOAD");
}

void test_worker_pool() {
    b70::muse::CpuWorkerPool pool;
    check(pool.size() >= 1 && pool.size() <= 8, "pool size capped at 8 and >= 1");

    // Parallel execution across multiple distinct threads.
    std::mutex ids_m;
    std::set<std::thread::id> tids;
    pool.run(32, [&](size_t) {
        {
            std::lock_guard<std::mutex> lk(ids_m);
            tids.insert(std::this_thread::get_id());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    });
    check(tids.size() >= 2, "worker pool uses multiple worker threads");

    // Exceptions propagate by task-index order after all tasks settle.
    bool caught_rt = false;
    try {
        pool.run(16, [](size_t i) {
            if (i == 11) throw std::logic_error("later");
            if (i == 3) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                throw std::runtime_error("boom3");
            }
        });
    } catch (const std::runtime_error& e) {
        caught_rt = std::string(e.what()) == "boom3";
    }
    check(caught_rt, "worker pool rethrows first task-index exception");

    bool caught_int = false;
    try {
        pool.run(8, [](size_t i) { if (i == 5) throw int(42); });
    } catch (int v) {
        caught_int = (v == 42);
    }
    check(caught_int, "worker pool propagates non-std exceptions via exception_ptr");

    // Pool remains healthy after exceptions.
    std::atomic<int> count{0};
    for (int round = 0; round < 20; ++round) pool.run(100, [&](size_t) { count.fetch_add(1, std::memory_order_relaxed); });
    check(count.load() == 2000, "worker pool reuse after exceptions runs every task once");

    // Explicit 0-worker pool runs inline on caller and propagates directly.
    b70::muse::CpuWorkerPool inline_pool(0);
    check(inline_pool.size() == 0, "0-worker pool reports size 0");
    int sum = 0;
    inline_pool.run(10, [&](size_t i) { sum += int(i); });
    check(sum == 45, "0-worker pool runs inline");
    bool inline_threw = false;
    try {
        inline_pool.run(4, [](size_t i) { if (i == 2) throw std::runtime_error("inline"); });
    } catch (const std::runtime_error&) {
        inline_threw = true;
    }
    check(inline_threw, "0-worker pool propagates exception");
}

void test_pread_parallel() {
    TempFile tf;
    const size_t file_size = (size_t(36) << 20) + 77777;  // > 32 MiB to cover multi-chunk reads
    std::vector<uint8_t> expected(file_size);
    fill_pattern(expected.data(), expected.size(), 0x123456789abcdef0ull);
    size_t written = 0;
    while (written < file_size) {
        ssize_t w = ::write(tf.fd, expected.data() + written, file_size - written);
        if (w < 0) throw std::runtime_error("write temp file failed");
        written += size_t(w);
    }
    ::fsync(tf.fd);

    b70::MappedFile mf(tf.path);
    b70::muse::CpuWorkerPool pool;

    struct Case { size_t off, len; };
    const std::vector<Case> cases = {
        {0, file_size},
        {0, (size_t(32) << 20) + 4097},
        {4093, (size_t(5) << 20) + 13},
        {0, 1},
        {17, 17},
        {12345, 0},
        {file_size - 12345, 12345},
        {file_size - 1, 1},
    };
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto [off, len] = cases[ci];
        std::vector<uint8_t> dst(len + 64, 0xA5);
        // Convenience overload: src inside mmap -> parallel pread.
        b70::muse::pread_parallel(pool, dst.data(), mf.data + off, len, &mf);
        bool guard_ok = true;
        for (size_t i = len; i < len + 64; ++i) if (dst[i] != 0xA5) guard_ok = false;
        check(len == 0 || std::memcmp(dst.data(), expected.data() + off, len) == 0, "pread_parallel byte-exact mmap case");
        check(guard_ok, "pread_parallel dst canary intact");

        // Explicit overload with file_off and src = nullptr.
        std::vector<uint8_t> dst2(len, 0x33);
        b70::muse::pread_parallel(pool, dst2.data(), len, &mf, off, nullptr);
        check(len == 0 || std::memcmp(dst2.data(), expected.data() + off, len) == 0, "pread_parallel explicit file_off byte-exact");
    }

    // Out-of-bounds file offset throws cleanly.
    bool oob = false;
    try {
        uint8_t buf[16];
        b70::muse::pread_parallel(pool, buf, sizeof(buf), &mf, mf.size - 4, nullptr);
    } catch (const std::out_of_range&) {
        oob = true;
    }
    check(oob, "pread_parallel rejects out-of-range file read");

    // Fallback 1: heap src outside mmap with valid mf -> parallel memcpy.
    const size_t fb_len = (size_t(7) << 20) + 321;
    std::vector<uint8_t> heap_src(fb_len), fb_dst(fb_len + 32, 0x77);
    fill_pattern(heap_src.data(), fb_len, 0xdeadbeefcafebabeull);
    check(!b70::muse::mapped_file_range_ok(&mf, heap_src.data(), fb_len), "heap src outside mf detected");
    b70::muse::pread_parallel(pool, fb_dst.data(), heap_src.data(), fb_len, &mf);
    bool fb_guard = true;
    for (size_t i = fb_len; i < fb_len + 32; ++i) if (fb_dst[i] != 0x77) fb_guard = false;
    check(std::memcmp(fb_dst.data(), heap_src.data(), fb_len) == 0 && fb_guard, "fallback memcpy for src outside mmap");

    // Fallback 2: mf == nullptr -> memcpy.
    std::fill(fb_dst.begin(), fb_dst.end(), 0x11);
    b70::muse::pread_parallel(pool, fb_dst.data(), heap_src.data(), fb_len, nullptr);
    check(std::memcmp(fb_dst.data(), heap_src.data(), fb_len) == 0, "fallback memcpy when mf null");

    // Fallback 3: mf->fd < 0 -> memcpy from mmap src.
    {
        FdSaver saver(mf);
        mf.fd = -1;
        const size_t off = 4097, n = (size_t(2) << 20) + 333;
        std::fill(fb_dst.begin(), fb_dst.begin() + n, 0x22);
        check(!b70::muse::mapped_file_range_ok(&mf, mf.data + off, n), "fd < 0 disables pread");
        b70::muse::pread_parallel(pool, fb_dst.data(), mf.data + off, n, &mf);
        check(std::memcmp(fb_dst.data(), expected.data() + off, n) == 0, "fallback memcpy when mf fd < 0 (convenience)");
        b70::muse::pread_parallel(pool, fb_dst.data(), n, &mf, off, mf.data + off);
        check(std::memcmp(fb_dst.data(), expected.data() + off, n) == 0, "fallback memcpy when mf fd < 0 (explicit)");
    }
}

void test_split_rows_and_planner() {
    b70::muse::CpuWorkerPool pool;
    const std::vector<int> ks = {1024, 4096, 6656, 19968};
    const std::vector<size_t> row_sets = {1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 65, 129};

    for (int K : ks) {
        const size_t rrow = size_t(K / 32) * 34;
        const size_t krow = size_t(K), srow = size_t(K / 16);
        const size_t max_rows = *std::max_element(row_sets.begin(), row_sets.end());
        std::vector<uint8_t> raw(max_rows * rrow);
        fill_pattern(raw.data(), raw.size(), 0x5555aaaabbbbccccull ^ uint64_t(K));

        for (size_t rows : row_sets) {
            std::vector<uint8_t> ref_c(rows * krow), ref_s(rows * srow);
            ref_split(raw.data(), rows, K, ref_c.data(), ref_s.data());

            std::vector<uint8_t> got(rows * krow + 128, 0xEE);
            std::vector<uint8_t> gets(rows * srow + 128, 0xEE);
            uint8_t* gc = got.data();
            uint8_t* gs = gets.data();
            b70::muse::split_rows_fast(raw.data(), rows, K, gc, gs);
            check(std::memcmp(gc, ref_c.data(), rows * krow) == 0, "split_rows_fast codes exact");
            check(std::memcmp(gs, ref_s.data(), rows * srow) == 0, "split_rows_fast scales exact");
            bool canary = true;
            for (size_t i = rows * krow; i < got.size(); ++i) if (got[i] != 0xEE) canary = false;
            for (size_t i = rows * srow; i < gets.size(); ++i) if (gets[i] != 0xEE) canary = false;
            check(canary, "split_rows_fast canaries intact");

            std::fill(got.begin(), got.end(), 0xDD);
            std::fill(gets.begin(), gets.end(), 0xDD);
            b70::muse::split_rows_parallel(pool, raw.data(), rows, K, gc, gs);
            check(std::memcmp(gc, ref_c.data(), rows * krow) == 0, "split_rows_parallel codes exact");
            check(std::memcmp(gs, ref_s.data(), rows * srow) == 0, "split_rows_parallel scales exact");
            canary = true;
            for (size_t i = rows * krow; i < got.size(); ++i) if (got[i] != 0xDD) canary = false;
            for (size_t i = rows * srow; i < gets.size(); ++i) if (gets[i] != 0xDD) canary = false;
            check(canary, "split_rows_parallel canaries intact");
        }
    }

    // Multi-chunk partial-chunk test with a row count not divisible by rows-per-chunk (> 32 MiB).
    {
        const int K = 1024;
        const size_t rrow = size_t(K / 32) * 34, krow = size_t(K), srow = size_t(K / 16);
        const size_t per = b70::muse::q8p_rows_per_chunk(K, b70::muse::kFastLoadStageBytes);
        const size_t total_rows = per * 2 + 37;  // forces 3 chunks, odd tail of 37 rows
        std::vector<uint8_t> raw(total_rows * rrow);
        fill_pattern(raw.data(), raw.size(), 0x7777888899990000ull);
        std::vector<uint8_t> ref_c(total_rows * krow), ref_s(total_rows * srow);
        ref_split(raw.data(), total_rows, K, ref_c.data(), ref_s.data());

        std::vector<uint8_t> all_c(total_rows * krow, 0), all_s(total_rows * srow, 0);
        const auto chunks = b70::muse::plan_row_chunks(total_rows, rrow, b70::muse::kFastLoadStageBytes, 1);
        size_t expected_at = 0, chunk_bytes_sum = 0;
        for (const auto& [r0, n] : chunks) {
            check(r0 == expected_at && n > 0, "chunk planner contiguous non-empty coverage");
            expected_at += n;
            check(b70::muse::q8p_rows_per_chunk(K, b70::muse::kFastLoadStageBytes) >= n, "chunk planner respects max rows");
            check(n * (krow + srow) <= b70::muse::kFastLoadStageBytes && n * rrow <= b70::muse::kFastLoadStageBytes,
                  "chunk fits both raw scratch and pinned planar staging");

            std::vector<uint8_t> cb(n * krow), sb(n * srow);
            b70::muse::split_rows_parallel(pool, raw.data() + r0 * rrow, n, K, cb.data(), sb.data());
            std::memcpy(all_c.data() + r0 * krow, cb.data(), cb.size());
            std::memcpy(all_s.data() + r0 * srow, sb.data(), sb.size());
            chunk_bytes_sum += n;
        }
        check(expected_at == total_rows && chunk_bytes_sum == total_rows && chunks.size() >= 3,
              "chunk planner full coverage with partial tail");
        check(std::memcmp(all_c.data(), ref_c.data(), ref_c.size()) == 0, "multi-chunk planar codes exact");
        check(std::memcmp(all_s.data(), ref_s.data(), ref_s.size()) == 0, "multi-chunk planar scales exact");

        // Q4_K 16-row aligned chunk planner.
        const size_t q4k_row = size_t(19968 / 256) * 144;
        const auto q4k_chunks = b70::muse::plan_row_chunks(997, q4k_row, size_t(1) << 20, 16);
        size_t at = 0;
        bool aligned_ok = true;
        for (size_t i = 0; i < q4k_chunks.size(); ++i) {
            if (q4k_chunks[i].first != at || q4k_chunks[i].second == 0) aligned_ok = false;
            if (i + 1 < q4k_chunks.size() && q4k_chunks[i].second % 16 != 0) aligned_ok = false;
            at += q4k_chunks[i].second;
        }
        check(aligned_ok && at == 997, "Q4_K 16-row aligned chunk planner exact");
    }
}

} // namespace

int main() {
    try {
        test_parse_fast_load();
        test_worker_pool();
        test_pread_parallel();
        test_split_rows_and_planner();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNEXPECTED EXCEPTION: %s\n", e.what());
        ++g_failures;
    } catch (...) {
        std::fprintf(stderr, "UNEXPECTED NON-STD EXCEPTION\n");
        ++g_failures;
    }
    if (g_failures == 0) {
        std::printf("CPU_MUSE_2R_LOADER PASS checks=%d failures=%d\n", g_checks, g_failures);
        return 0;
    }
    std::printf("CPU_MUSE_2R_LOADER FAIL checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
