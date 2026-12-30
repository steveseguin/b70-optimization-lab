// Host-only CPU test for muse_glimmer_loader.hpp (zero SYCL, ASan+UBSan clean).
// Build: g++ -O2 -std=c++20 -fsanitize=address,undefined -pthread with includes arcane/include,
// arcane/include/loaders, arcane/include/runtime, arcane/src, arcane/src/models and -DB70_SHARED_HOST_ONLY.
#include "muse_glimmer_loader.hpp"

#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <map>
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

// ---- Issue #667: CPU-only injected queue/event/allocation fixture for FastLoader & DeviceContext DMA ownership ----
struct FakeDmaEnv {
    struct FakeEvent {
        int id = 0;
    };

    struct CopyOp {
        int id = 0;
        const uint8_t* src = nullptr;
        uint8_t* dst = nullptr;
        size_t bytes = 0;
        int dep_id = 0;
        bool completed = false;
        bool waited = false;
        bool throw_on_wait = false;
    };

    std::map<uint8_t*, std::vector<uint8_t>> host_allocs;
    std::map<void*, std::vector<uint8_t>> dev_allocs;
    std::map<void*, int> host_free_counts;
    std::map<void*, int> dev_free_counts;
    std::vector<CopyOp> ops;
    std::set<void*> marked_unknown_dests;

    int next_op_id = 1;
    int host_alloc_calls = 0;
    int memcpy_calls = 0;
    int dep_memcpy_calls = 0;
    int wait_queue_calls = 0;
    int host_free_calls = 0;
    int dev_free_calls = 0;
    int premature_free_violations = 0;

    // Fault-injection knobs (0 = disabled).
    int fail_host_alloc_on_call = 0;
    bool return_null_host_alloc = false;
    int fail_memcpy_on_call = 0;
    int fail_dep_memcpy_on_call = 0;
    bool new_op_starts_completed = true;
    bool new_op_throws_on_wait = false;
    bool fail_wait_queue = false;
    int fail_host_free_on_call = 0;
    int fail_dev_free_on_call = 0;

    bool has_pending_for(const void* ptr, bool is_source) const {
        for (const auto& op : ops) {
            if (!op.completed && ((is_source && op.src == ptr) || (!is_source && op.dst == ptr)))
                return true;
        }
        return false;
    }

    uint8_t* alloc_dev(size_t bytes, std::vector<void*>& tracked) {
        auto buf = std::vector<uint8_t>(bytes ? bytes : 1, 0);
        uint8_t* raw = buf.data();
        // Heap-allocate a stable backing block so map node moves never relocate data().
        auto* p = new uint8_t[bytes ? bytes : 1]();
        (void)raw;
        dev_allocs[p] = {};
        tracked.push_back(p);
        return p;
    }

    uint8_t* alloc_host(size_t bytes) {
        ++host_alloc_calls;
        if (fail_host_alloc_on_call && host_alloc_calls == fail_host_alloc_on_call) {
            if (return_null_host_alloc) return nullptr;
            throw std::bad_alloc();
        }
        auto* p = new uint8_t[bytes ? bytes : 1]();
        host_allocs[p] = {};
        return p;
    }

    void free_host(uint8_t* p) {
        ++host_free_calls;
        if (has_pending_for(p, /*is_source=*/true)) ++premature_free_violations;
        if (fail_host_free_on_call && host_free_calls == fail_host_free_on_call)
            throw std::runtime_error("injected host free failure");
        auto it = host_allocs.find(p);
        check(it != host_allocs.end(), "free_host called on live allocation (no double-free)");
        if (it != host_allocs.end()) {
            delete[] it->first;
            host_allocs.erase(it);
        }
        ++host_free_counts[p];
    }

    void free_device(void* p) {
        ++dev_free_calls;
        if (has_pending_for(p, /*is_source=*/false)) ++premature_free_violations;
        if (fail_dev_free_on_call && dev_free_calls == fail_dev_free_on_call)
            throw std::runtime_error("injected device free failure");
        auto it = dev_allocs.find(p);
        check(it != dev_allocs.end(), "free_device called on live allocation (no double-free)");
        if (it != dev_allocs.end()) {
            delete[] static_cast<uint8_t*>(it->first);
            dev_allocs.erase(it);
        }
        ++dev_free_counts[p];
    }

    FakeEvent memcpy_async(uint8_t* dst, const uint8_t* src, size_t n) {
        ++memcpy_calls;
        if (fail_memcpy_on_call && memcpy_calls == fail_memcpy_on_call)
            throw std::runtime_error("injected memcpy submit failure");
        const int id = next_op_id++;
        ops.push_back(CopyOp{id, src, dst, n, 0, new_op_starts_completed, false, new_op_throws_on_wait});
        if (new_op_starts_completed && dst && src && n) std::memcpy(dst, src, n);
        return FakeEvent{id};
    }

    FakeEvent memcpy_dep_async(uint8_t* dst, const uint8_t* src, size_t n, const FakeEvent& dep) {
        ++dep_memcpy_calls;
        if (fail_dep_memcpy_on_call && dep_memcpy_calls == fail_dep_memcpy_on_call)
            throw std::runtime_error("injected second Q8P submit failure");
        const int id = next_op_id++;
        ops.push_back(CopyOp{id, src, dst, n, dep.id, new_op_starts_completed, false, new_op_throws_on_wait});
        if (new_op_starts_completed && dst && src && n) std::memcpy(dst, src, n);
        return FakeEvent{id};
    }

    void wait_event(FakeEvent& ev) {
        for (auto& op : ops) {
            if (op.id == ev.id) {
                op.waited = true;
                if (op.throw_on_wait) throw std::runtime_error("injected async event error");
                op.completed = true;
                return;
            }
        }
    }

    void wait_queue() {
        ++wait_queue_calls;
        if (fail_wait_queue) throw std::runtime_error("injected queue.wait failure");
        for (auto& op : ops) op.completed = true;
    }

    void mark_dest_unknown(void* dst) noexcept {
        if (dst) marked_unknown_dests.insert(dst);
    }

    ~FakeDmaEnv() {
        // Release any intentionally quarantined test allocations at test scope end so ASan stays clean.
        for (auto& kv : host_allocs) delete[] kv.first;
        for (auto& kv : dev_allocs) delete[] static_cast<uint8_t*>(kv.first);
    }
};

struct FakeLoaderBackend {
    using Event = FakeDmaEnv::FakeEvent;
    FakeDmaEnv* env = nullptr;
    uint8_t* alloc_host(size_t bytes) { return env->alloc_host(bytes); }
    void free_host(uint8_t* p) { env->free_host(p); }
    Event memcpy_async(uint8_t* dst, const uint8_t* src, size_t n) { return env->memcpy_async(dst, src, n); }
    Event memcpy_dep_async(uint8_t* dst, const uint8_t* src, size_t n, const Event& dep) {
        return env->memcpy_dep_async(dst, src, n, dep);
    }
    void wait_event(Event& ev) { env->wait_event(ev); }
    void wait_queue() { env->wait_queue(); }
    void mark_dest_unknown(void* dst) noexcept { env->mark_dest_unknown(dst); }
};

struct FakeDestBackend {
    FakeDmaEnv* env = nullptr;
    void wait_queue() { env->wait_queue(); }
    void free_device(void* p) { env->free_device(p); }
};

void test_fast_loader_dma_ownership_and_quarantine() {
    using b70::muse::DmaQuarantine;
    using b70::muse::FastLoaderLifetime;
    using b70::muse::HostSourceCopyGuard;
    using b70::muse::release_device_allocs_safe;

    // 1. Ordinary normal completion frees both staging buffers and destination exactly once; zero quarantined.
    {
        FakeDmaEnv env;
        DmaQuarantine quar;
        std::vector<void*> dev_allocs;
        bool dev_unknown = false;
        uint8_t* dst = env.alloc_dev(1024, dev_allocs);
        uint8_t* s0 = nullptr;
        uint8_t* s1 = nullptr;
        {
            FastLoaderLifetime<FakeLoaderBackend> fl(FakeLoaderBackend{&env}, &quar);
            check(fl.init_buffers(256), "#667 normal: init_buffers ok");
            s0 = fl.slot_buf(0);
            s1 = fl.slot_buf(1);
            for (int c = 0; c < 4; ++c) {
                const int slot = fl.acquire_slot();
                std::memset(fl.slot_buf(slot), 0x30 + c, 256);
                fl.submit_one(slot, dst, size_t(c) * 256, 256, dst);
            }
            fl.drain();
            check(!fl.completion_unknown(), "#667 normal: completion known");
        }
        FakeDestBackend db{&env};
        release_device_allocs_safe(dev_allocs, dev_unknown, db, quar);
        check(env.host_allocs.empty() && env.dev_allocs.empty(), "#667 normal: all allocs freed");
        check(env.host_free_counts[s0] == 1 && env.host_free_counts[s1] == 1 && env.dev_free_counts[dst] == 1,
              "#667 normal: each buffer freed exactly once");
        check(quar.total_entries() == 0 && env.premature_free_violations == 0, "#667 normal: zero quarantine & UAF");
    }

    // 2. Constructor partial allocation failure frees first slot once and keeps active()==false.
    {
        FakeDmaEnv env;
        DmaQuarantine quar;
        env.fail_host_alloc_on_call = 2;
        env.return_null_host_alloc = true;
        {
            FastLoaderLifetime<FakeLoaderBackend> fl(FakeLoaderBackend{&env}, &quar);
            check(!fl.init_buffers(256), "#667 partial-alloc: init_buffers returns false");
            check(!fl.active(), "#667 partial-alloc: inactive");
        }
        check(env.host_alloc_calls == 2 && env.host_free_calls == 1 && env.host_allocs.empty(),
              "#667 partial-alloc: first slot freed once");
        check(quar.total_entries() == 0 && env.premature_free_violations == 0, "#667 partial-alloc: clean");
    }

    // 3. Async error from wait_and_throw() AFTER completed event + successful fallback queue.wait() -> frees once.
    {
        FakeDmaEnv env;
        DmaQuarantine quar;
        std::vector<void*> dev_allocs;
        bool dev_unknown = false;
        uint8_t* dst = env.alloc_dev(512, dev_allocs);
        env.new_op_starts_completed = true;
        env.new_op_throws_on_wait = true;
        env.fail_wait_queue = false;
        bool caught = false;
        uint8_t* s0 = nullptr;
        uint8_t* s1 = nullptr;
        {
            FastLoaderLifetime<FakeLoaderBackend> fl(FakeLoaderBackend{&env}, &quar);
            check(fl.init_buffers(256), "#667 async-err-fallback-ok: init ok");
            s0 = fl.slot_buf(0);
            s1 = fl.slot_buf(1);
            const int slot = fl.acquire_slot();
            fl.submit_one(slot, dst, 0, 256, dst);
            try {
                fl.drain();
            } catch (const std::runtime_error&) {
                caught = true;
            }
            check(caught, "#667 async-err-fallback-ok: drain fails closed");
            check(!fl.completion_unknown(), "#667 async-err-fallback-ok: fallback wait established completion");
        }
        FakeDestBackend db{&env};
        release_device_allocs_safe(dev_allocs, dev_unknown, db, quar);
        check(env.host_free_counts[s0] == 1 && env.host_free_counts[s1] == 1 && env.dev_free_counts[dst] == 1,
              "#667 async-err-fallback-ok: source and dest freed once");
        check(quar.total_entries() == 0 && env.premature_free_violations == 0, "#667 async-err-fallback-ok: clean");
    }

    // 4. Failed second Q8P submission preserves first copy's recorded event, waits on it, and cleans up safely.
    {
        FakeDmaEnv env;
        DmaQuarantine quar;
        std::vector<void*> dev_allocs;
        bool dev_unknown = false;
        uint8_t* dst = env.alloc_dev(512, dev_allocs);
        env.new_op_starts_completed = false;
        env.fail_dep_memcpy_on_call = 1;
        bool caught = false;
        int first_ev_id = 0;
        {
            FastLoaderLifetime<FakeLoaderBackend> fl(FakeLoaderBackend{&env}, &quar);
            check(fl.init_buffers(256), "#667 q8p-2nd-fail: init ok");
            const int slot = fl.acquire_slot();
            try {
                fl.submit_two_q8p(slot, dst, 128, dst + 256, 64, dst);
            } catch (const std::runtime_error&) {
                caught = true;
            }
            check(caught, "#667 q8p-2nd-fail: throws on 2nd submit");
            check(fl.slot_busy(slot), "#667 q8p-2nd-fail: slot remains busy");
            first_ev_id = fl.slot_event(slot).id;
            check(first_ev_id == 1 && fl.slot_dst(slot) == dst,
                  "#667 q8p-2nd-fail: first copy event and dest preserved");
        }
        check(env.ops.size() == 1 && env.ops[0].waited && env.ops[0].completed,
              "#667 q8p-2nd-fail: teardown waited on first copy event before freeing");
        FakeDestBackend db{&env};
        release_device_allocs_safe(dev_allocs, dev_unknown, db, quar);
        check(env.host_allocs.empty() && env.dev_allocs.empty() && env.premature_free_violations == 0,
              "#667 q8p-2nd-fail: freed safely after event completion");
    }

    // 5 & 6. Both event wait AND fallback queue.wait fail (completion unknown):
    //        NEITHER source NOR associated destination may be freed; fail closed;
    //        then once completion is later established, delayed release frees each exactly once.
    {
        FakeDmaEnv env;
        DmaQuarantine quar;
        std::vector<void*> dev_allocs;
        bool dev_unknown = false;
        uint8_t* dst = env.alloc_dev(512, dev_allocs);
        env.new_op_starts_completed = false;
        env.new_op_throws_on_wait = true;
        env.fail_wait_queue = true;
        uint8_t* s0 = nullptr;
        uint8_t* s1 = nullptr;
        bool drain_threw = false;
        bool reuse_refused = false;
        {
            FastLoaderLifetime<FakeLoaderBackend> fl(FakeLoaderBackend{&env}, &quar);
            check(fl.init_buffers(256), "#667 unknown-comp: init ok");
            s0 = fl.slot_buf(0);
            s1 = fl.slot_buf(1);
            const int slot = fl.acquire_slot();
            fl.submit_one(slot, dst, 0, 256, dst);
            try {
                fl.drain();
            } catch (const std::runtime_error&) {
                drain_threw = true;
            }
            check(drain_threw && fl.completion_unknown(), "#667 unknown-comp: drain fails closed with unknown state");
            try {
                (void)fl.acquire_slot();
            } catch (const std::runtime_error&) {
                reuse_refused = true;
            }
            check(reuse_refused, "#667 unknown-comp: buffer reuse refused once completion unknown");
        }
        // Now DeviceContext unwinds while queue.wait still fails.
        FakeDestBackend db{&env};
        release_device_allocs_safe(dev_allocs, dev_unknown, db, quar);
        check(dev_unknown, "#667 unknown-comp: destination device marked unknown");
        check(env.marked_unknown_dests.count(dst) == 1, "#667 unknown-comp: associated dest notified");
        check(env.host_free_calls == 0 && env.dev_free_calls == 0,
              "#667 unknown-comp: neither source nor destination freed while completion unknown");
        check(env.premature_free_violations == 0, "#667 unknown-comp: zero premature frees");
        check(quar.contains(s0, true) && quar.contains(s1, true) && quar.contains(dst, false),
              "#667 unknown-comp: both source staging buffers and destination retained in quarantine");

        // Delayed completion: while wait still fails, try_release frees nothing.
        const size_t freed_early = quar.try_release([&] { env.wait_queue(); }, [&](void* p, bool is_src) {
            if (is_src) env.free_host(static_cast<uint8_t*>(p));
            else env.free_device(p);
        });
        check(freed_early == 0 && quar.total_entries() == 3, "#667 delayed-release: stays quarantined while wait fails");

        // Once queue.wait succeeds, delayed release frees each retained allocation exactly once.
        env.fail_wait_queue = false;
        const size_t freed_later = quar.try_release([&] { env.wait_queue(); }, [&](void* p, bool is_src) {
            if (is_src) env.free_host(static_cast<uint8_t*>(p));
            else env.free_device(p);
        });
        check(freed_later == 3 && quar.total_entries() == 0, "#667 delayed-release: released all 3 once");
        check(env.host_free_counts[s0] == 1 && env.host_free_counts[s1] == 1 && env.dev_free_counts[dst] == 1,
              "#667 delayed-release: exact 1x free per buffer");
        check(env.host_allocs.empty() && env.dev_allocs.empty() && env.premature_free_violations == 0,
              "#667 delayed-release: clean accounting");
    }

    // 7. Failed free must NEVER silently forget ownership (both host pinned free and device dest free).
    {
        FakeDmaEnv env;
        DmaQuarantine quar;
        std::vector<void*> dev_allocs;
        bool dev_unknown = false;
        uint8_t* dst = env.alloc_dev(256, dev_allocs);
        env.fail_host_free_on_call = 1;
        env.fail_dev_free_on_call = 1;
        uint8_t* s0 = nullptr;
        {
            FastLoaderLifetime<FakeLoaderBackend> fl(FakeLoaderBackend{&env}, &quar);
            check(fl.init_buffers(128), "#667 failed-free: init ok");
            s0 = fl.slot_buf(0);
            const int slot = fl.acquire_slot();
            fl.submit_one(slot, dst, 0, 128, dst);
            fl.drain();
        }
        FakeDestBackend db{&env};
        release_device_allocs_safe(dev_allocs, dev_unknown, db, quar);
        check(quar.contains(s0, true) && quar.contains(dst, false) && quar.failed_free_count() == 2,
              "#667 failed-free: failed host & device frees retained with free_failed=true");
        check(env.host_allocs.size() == 1 && env.dev_allocs.size() == 1,
              "#667 failed-free: neither allocation leaked silently");

        // Retry after free succeeds releases both exactly once.
        env.fail_host_free_on_call = 0;
        env.fail_dev_free_on_call = 0;
        const size_t freed = quar.try_release([&] { env.wait_queue(); }, [&](void* p, bool is_src) {
            if (is_src) env.free_host(static_cast<uint8_t*>(p));
            else env.free_device(p);
        });
        check(freed == 2 && quar.total_entries() == 0 && env.host_allocs.empty() && env.dev_allocs.empty(),
              "#667 failed-free: retry freed both once");
    }

    // 8. Bounded fake pending copy for HostSourceCopyGuard (copy_df2_short_head base.ids pattern, #667 comment).
    {
        FakeDmaEnv env;
        DmaQuarantine quar;
        std::vector<void*> dev_allocs;
        bool dev_unknown = false;
        uint8_t* dst_ids = env.alloc_dev(64, dev_allocs);
        env.new_op_starts_completed = false;
        env.fail_wait_queue = true;

        std::weak_ptr<std::vector<uint32_t>> weak_ids;
        {
            auto ids_src = std::make_shared<std::vector<uint32_t>>(16, 42u);
            weak_ids = ids_src;
            HostSourceCopyGuard guard(ids_src, [&] { env.wait_queue(); }, &dev_unknown, &quar);
            env.memcpy_async(dst_ids, reinterpret_cast<const uint8_t*>(ids_src->data()), 64);
            guard.mark_submitted();
            // Simulate wait_and_throw() throwing before mark_completed(), with fallback wait_queue() also throwing.
        }
        FakeDestBackend db{&env};
        release_device_allocs_safe(dev_allocs, dev_unknown, db, quar);
        check(!weak_ids.expired() && quar.host_owner_count() == 1,
              "#667 short-head: host base.ids vector retained alive while completion unknown");
        check(dev_unknown && quar.contains(dst_ids, false) && env.dev_free_calls == 0,
              "#667 short-head: device dest also retained while completion unknown");
        check(env.premature_free_violations == 0, "#667 short-head: zero premature frees");

        // Once completion is established, both host ids vector and device dest release cleanly.
        env.fail_wait_queue = false;
        const size_t freed = quar.try_release([&] { env.wait_queue(); }, [&](void* p, bool is_src) {
            if (!is_src) env.free_device(p);
        });
        check(freed == 1 && weak_ids.expired() && quar.host_owner_count() == 0 && env.dev_allocs.empty(),
              "#667 short-head: host source & device dest released once completion established");
    }
}

} // namespace

int main() {
    try {
        test_parse_fast_load();
        test_worker_pool();
        test_pread_parallel();
        test_split_rows_and_planner();
        test_fast_loader_dma_ownership_and_quarantine();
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
