// test_strided_loader.cpp: Tier-0 CPU-only ASan+UBSan test for Win #55D (Weights::copy_strided_items fast paths).
// Exercises the exact double-buffered Fast Path A (dst_row_bytes >= 65536 direct sub-row pread) & Fast Path B
// (dst_row_bytes < 65536 chunked pread + row-pack) algorithm from src/device.hpp:
//   - Boundary dst_row_bytes in {16, 4096, 65535, 65536, 373248, 912384}
//   - piece < src_row_bytes and piece < dst_row_bytes (chunk_rows == 1)
//   - dst_row_bytes == src_row_bytes (full-row contiguous read)
//   - Multi-item heterogeneous batching (mixing Fast Path A and Fast Path B in a single list!)
//   - Real ::pread on a temp file (verifying GGUF::read_at offset math & byte-for-byte identity vs apply_strided_slice)
//   - Async DMA hazard detector (verifies stage[cur] is NEVER overwritten or freed while a pending DMA references it,
//     including exception-path RAII DrainGuard when read_at fails or pending.wait_and_throw() throws!)
//   - 64-bit overflow and geometry rejection tests.

#define INK_NFFSP_HOST_ONLY 1
#include "../src/nff_split_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const char *msg) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct StridedCopyItem {
    uint64_t file_off = 0;
    uint64_t nrows = 0;
    uint64_t src_row_bytes = 0;
    uint64_t col_byte_off = 0;
    uint64_t dst_row_bytes = 0;
    uint8_t *dst = nullptr;
};

// Mock async DMA event that delays the actual host->device memcpy until wait()/wait_and_throw()
// so ANY premature overwrite, resize, or free of stage[cur] is immediately caught by data corruption or ASan!
struct MockEvent {
    uint8_t *dst = nullptr;
    const uint8_t *src = nullptr;
    size_t len = 0;
    bool in_flight = false;
    bool throw_on_wait = false;
    int *live_counter = nullptr;
    std::vector<uint8_t> expected_snapshot; // verifies src was NOT mutated while in flight!

    void arm(uint8_t *d, const uint8_t *s, size_t n, int *lc, bool fail_wait = false) {
        if (in_flight) throw std::runtime_error("mock_dma: overwriting armed event without wait!");
        dst = d;
        src = s;
        len = n;
        in_flight = true;
        throw_on_wait = fail_wait;
        live_counter = lc;
        expected_snapshot.assign(s, s + n);
        if (live_counter) ++(*live_counter);
    }

    void complete(bool allow_throw) {
        if (!in_flight) return;
        // Verify host staging buffer was neither mutated nor freed while DMA was in flight (ASan checks liveness too!)
        if (std::memcmp(src, expected_snapshot.data(), len) != 0) {
            in_flight = false;
            if (live_counter) --(*live_counter);
            throw std::runtime_error("mock_dma: host staging buffer mutated while DMA in flight!");
        }
        std::memcpy(dst, src, len);
        in_flight = false;
        if (live_counter) --(*live_counter);
        if (allow_throw && throw_on_wait) throw std::runtime_error("mock_dma: injected wait_and_throw failure");
    }

    void wait() { complete(false); }
    void wait_and_throw() { complete(true); }
};

struct MockFileReader {
    const uint8_t *mem = nullptr;
    size_t mem_sz = 0;
    int fd = -1;
    uint64_t bytes_read = 0;
    int fail_after_calls = -1;
    int calls = 0;

    void read_at(void *dst, size_t n, uint64_t off) {
        ++calls;
        if (fail_after_calls >= 0 && calls > fail_after_calls)
            throw std::runtime_error("mock_file: injected read failure");
        if (fd >= 0) {
            uint8_t *d = static_cast<uint8_t *>(dst);
            size_t rem = n;
            uint64_t cur = off;
            while (rem) {
                ssize_t got = ::pread(fd, d, rem, static_cast<off_t>(cur));
                if (got <= 0) throw std::runtime_error("mock_file: pread failed/EOF");
                d += got;
                rem -= static_cast<size_t>(got);
                cur += static_cast<uint64_t>(got);
            }
            bytes_read += n;
            return;
        }
        if (off > mem_sz || n > mem_sz - off) throw std::runtime_error("mock_file: OOB read");
        std::memcpy(dst, mem + off, n);
        bytes_read += n;
    }
};

// Exact mirror of Weights::copy_strided_items (src/device.hpp) parameterized by PIECE for boundary stress testing.
void run_copy_strided_items(MockFileReader &g, const std::vector<StridedCopyItem> &list,
                            size_t piece, size_t &bytes_out, int &live_dma,
                            int inject_wait_throw_on_submit = -1) {
    static constexpr uint64_t DIRECT_MIN_ROW = 65536u;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> stage[2];
    MockEvent pending[2];
    struct DrainGuard {
        MockEvent (&ev)[2];
        bool armed = true;
        ~DrainGuard() {
            if (!armed) return;
            try { ev[0].wait(); } catch (...) {}
            try { ev[1].wait(); } catch (...) {}
        }
    } guard{pending, true};

    int cur = 0;
    int submits = 0;
    for (const auto &it : list) {
        if (!it.dst || it.nrows == 0 || it.src_row_bytes == 0 || it.dst_row_bytes == 0 ||
            it.col_byte_off > it.src_row_bytes || it.dst_row_bytes > it.src_row_bytes - it.col_byte_off ||
            it.nrows > std::numeric_limits<size_t>::max() / it.src_row_bytes ||
            it.nrows > std::numeric_limits<size_t>::max() / it.dst_row_bytes)
            throw std::runtime_error("weights: invalid strided copy geometry");
        const uint64_t src_tot = it.nrows * it.src_row_bytes;
        if (it.file_off > std::numeric_limits<uint64_t>::max() - src_tot)
            throw std::runtime_error("weights: strided copy file offset overflow");

        if (it.dst_row_bytes >= DIRECT_MIN_ROW) {
            const uint64_t chunk_rows =
                std::max<uint64_t>(1u, std::min<uint64_t>(it.nrows, (uint64_t)piece / it.dst_row_bytes));
            const bool full_row = (it.dst_row_bytes == it.src_row_bytes);
            for (uint64_t r0 = 0; r0 < it.nrows; r0 += chunk_rows) {
                const uint64_t nr = std::min<uint64_t>(chunk_rows, it.nrows - r0);
                const size_t dst_b = (size_t)(nr * it.dst_row_bytes);
                pending[cur].wait_and_throw();
                if (stage[cur].size() < dst_b) stage[cur].resize(dst_b);
                if (full_row) {
                    g.read_at(stage[cur].data(), dst_b, it.file_off + r0 * it.src_row_bytes);
                } else {
                    for (uint64_t r = 0; r < nr; ++r) {
                        g.read_at(stage[cur].data() + (size_t)(r * it.dst_row_bytes),
                                  (size_t)it.dst_row_bytes,
                                  it.file_off + (r0 + r) * it.src_row_bytes + it.col_byte_off);
                    }
                }
                const bool fail_w = (inject_wait_throw_on_submit == submits);
                ++submits;
                pending[cur].arm(it.dst + (size_t)(r0 * it.dst_row_bytes), stage[cur].data(), dst_b, &live_dma, fail_w);
                bytes_out += dst_b;
                cur ^= 1;
            }
        } else {
            const uint64_t chunk_rows =
                std::max<uint64_t>(1u, std::min<uint64_t>(it.nrows, (uint64_t)piece / it.src_row_bytes));
            const size_t raw_need = (size_t)(chunk_rows * it.src_row_bytes);
            if (raw.size() < raw_need) raw.resize(raw_need);
            for (uint64_t r0 = 0; r0 < it.nrows; r0 += chunk_rows) {
                const uint64_t nr = std::min<uint64_t>(chunk_rows, it.nrows - r0);
                const size_t src_b = (size_t)(nr * it.src_row_bytes);
                const size_t dst_b = (size_t)(nr * it.dst_row_bytes);
                g.read_at(raw.data(), src_b, it.file_off + r0 * it.src_row_bytes);
                pending[cur].wait_and_throw();
                if (stage[cur].size() < dst_b) stage[cur].resize(dst_b);
                for (uint64_t r = 0; r < nr; ++r) {
                    std::memcpy(stage[cur].data() + (size_t)(r * it.dst_row_bytes),
                                raw.data() + (size_t)(r * it.src_row_bytes + it.col_byte_off),
                                (size_t)it.dst_row_bytes);
                }
                const bool fail_w = (inject_wait_throw_on_submit == submits);
                ++submits;
                pending[cur].arm(it.dst + (size_t)(r0 * it.dst_row_bytes), stage[cur].data(), dst_b, &live_dma, fail_w);
                bytes_out += dst_b;
                cur ^= 1;
            }
        }
    }
    pending[0].wait_and_throw();
    pending[1].wait_and_throw();
    guard.armed = false;
}

std::vector<uint8_t> make_pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>((i * 131u + seed * 37u + (i >> 8)) & 0xFFu);
    return v;
}

std::vector<uint8_t> ref_slice(const uint8_t *file, const StridedCopyItem &it) {
    std::vector<uint8_t> out((size_t)(it.nrows * it.dst_row_bytes));
    for (uint64_t r = 0; r < it.nrows; ++r) {
        std::memcpy(out.data() + (size_t)(r * it.dst_row_bytes),
                    file + (size_t)(it.file_off + r * it.src_row_bytes + it.col_byte_off),
                    (size_t)it.dst_row_bytes);
    }
    return out;
}

void test_boundaries_and_paths() {
    // Boundary dst_row_bytes: 16, 4096, 65535 (Fast Path B), 65536, 373248, 912384 (Fast Path A)
    struct Case {
        uint64_t nrows, src_rb, col_off, dst_rb;
        size_t piece;
        bool expect_direct_io_savings;
    };
    const Case cases[] = {
        {17, 64, 16, 16, 256, false},              // tiny Fast Path B, multi-chunk
        {9, 8192, 4096, 4096, 16384, false},       // 4 KiB Fast Path B
        {5, 131072, 65537, 65535, 200000, false},  // 65535 B exact boundary (Fast Path B)
        {5, 131072, 32768, 65536, 131072, true},   // 65536 B exact boundary (Fast Path A)
        {7, 1492992, 373248, 373248, 1000000, true}, // TP4 NVFP4 gate_up row size (373,248 B), multi-chunk
        {4, 1824768, 912384, 912384, 500000, true},  // TP2 Q5_K gate_up row size (912,384 B), piece < dst_row_bytes!
        {6, 70000, 0, 70000, 140000, true},        // Fast Path A full_row (dst == src)
        {6, 1024, 0, 1024, 512, false},            // Fast Path B piece < src_row_bytes (chunk_rows == 1)
    };

    int ci = 0;
    for (const auto &c : cases) {
        const uint64_t foff = 123u + (uint64_t)ci * 17u; // intentionally non-4K aligned offset!
        const size_t file_sz = (size_t)(foff + c.nrows * c.src_rb + 64u);
        const std::vector<uint8_t> file = make_pattern(file_sz, (uint32_t)(ci + 1));
        std::vector<uint8_t> dst((size_t)(c.nrows * c.dst_rb), 0xEEu);
        StridedCopyItem it{foff, c.nrows, c.src_rb, c.col_off, c.dst_rb, dst.data()};

        MockFileReader reader{file.data(), file.size(), -1, 0, -1, 0};
        size_t bytes_out = 0;
        int live_dma = 0;
        run_copy_strided_items(reader, {it}, c.piece, bytes_out, live_dma);

        const std::vector<uint8_t> exp = ref_slice(file.data(), it);
        check(dst == exp, "boundary slice byte-exact");
        check(bytes_out == exp.size(), "boundary bytes_out exact");
        check(live_dma == 0, "boundary all DMAs drained");
        if (c.expect_direct_io_savings) {
            check(reader.bytes_read == exp.size(), "Fast Path A reads ONLY dst_bytes (zero wasted disk I/O!)");
        } else {
            check(reader.bytes_read == c.nrows * c.src_rb, "Fast Path B reads whole src chunks");
        }
        ++ci;
    }
}

void test_heterogeneous_batch_and_real_pread() {
    // Mix Fast Path A (gate_up) and Fast Path B (down + attn_output) in one list over a real temp file via ::pread!
    char tmpl[] = "/tmp/test_strided_loader_XXXXXX";
    int fd = ::mkstemp(tmpl);
    check(fd >= 0, "mkstemp created");
    if (fd < 0) return;

    const size_t file_sz = 4u * 1024u * 1024u;
    const std::vector<uint8_t> file = make_pattern(file_sz, 0x55Du);
    size_t wdone = 0;
    while (wdone < file_sz) {
        ssize_t w = ::write(fd, file.data() + wdone, file_sz - wdone);
        if (w <= 0) break;
        wdone += static_cast<size_t>(w);
    }
    check(wdone == file_sz, "temp file written");

    std::vector<uint8_t> d0(6u * 70000u, 0xAAu), d1(400u * 180u, 0xBBu), d2(5u * 120000u, 0xCCu), d3(300u * 512u, 0xDDu);
    std::vector<StridedCopyItem> list = {
        {137u, 6u, 140000u, 70000u, 70000u, d0.data()},         // Fast Path A
        {1000000u, 400u, 648u, 180u, 180u, d1.data()},          // Fast Path B (NVFP4 down)
        {1500000u, 5u, 240000u, 60000u, 120000u, d2.data()},    // Fast Path A (grows stage)
        {3000000u, 300u, 1024u, 256u, 512u, d3.data()},         // Fast Path B
    };

    MockFileReader reader{nullptr, 0, fd, 0, -1, 0};
    size_t bytes_out = 0;
    int live_dma = 0;
    run_copy_strided_items(reader, list, 131072u, bytes_out, live_dma);

    check(d0 == ref_slice(file.data(), list[0]), "pread batch item 0 exact");
    check(d1 == ref_slice(file.data(), list[1]), "pread batch item 1 exact");
    check(d2 == ref_slice(file.data(), list[2]), "pread batch item 2 exact");
    check(d3 == ref_slice(file.data(), list[3]), "pread batch item 3 exact");
    check(live_dma == 0, "pread batch all DMAs drained");
    check(bytes_out == d0.size() + d1.size() + d2.size() + d3.size(), "pread batch bytes_out exact");

    ::close(fd);
    ::unlink(tmpl);
}

void test_nffsp_integration() {
    // Verify nffsp::slice_moe_nff_bounds outputs work byte-for-byte through run_copy_strided_items for TP=2 & TP=4!
    using namespace ink::nffsp;
    constexpr int E = 2304, NFF = 1152, NE = 4; // 4 experts = realistic full-width rows (src_rb = 1.49 MiB for GU, 648 B for DN!)
    for (int tw : {2, 4}) {
        const NffSplitPlan pl = NffSplitPlan::make({NFF, tw, 64});
        // Gate-Up (Fast Path A!)
        const uint64_t gu_rb = gguf_row_bytes(MoEFormat::NVFP4, E);
        const std::vector<uint8_t> gu_file = make_pattern((size_t)(2u * NE * NFF * gu_rb), 0x100u + (uint32_t)tw);
        for (int r = 0; r < tw; ++r) {
            const StridedSliceSpec sl = slice_moe_nff_bounds(
                "blk.0.ffn_gate_up_exps.weight", MoEFormat::NVFP4, 3, E, 2 * NFF, NE, 1,
                gu_file.size(), E, NE, pl, r);
            std::vector<uint8_t> dst((size_t)sl.out_bytes, 0x55u);
            StridedCopyItem it{0u, sl.nrows, sl.src_row_bytes, sl.col_byte_off, sl.dst_row_bytes, dst.data()};
            MockFileReader reader{gu_file.data(), gu_file.size(), -1, 0, -1, 0};
            size_t bo = 0;
            int live = 0;
            run_copy_strided_items(reader, {it}, 1024u * 1024u, bo, live);
            const std::vector<uint8_t> ref = apply_strided_slice(gu_file.data(), gu_file.size(), sl);
            check(dst == ref && live == 0 && reader.bytes_read == sl.out_bytes,
                  "nffsp NVFP4 gate_up Fast Path A exact + zero extra disk read");
        }
        // Down (Fast Path B!)
        const uint64_t dn_rb = gguf_row_bytes(MoEFormat::NVFP4, NFF);
        const std::vector<uint8_t> dn_file = make_pattern((size_t)(NE * E * dn_rb), 0x200u + (uint32_t)tw);
        for (int r = 0; r < tw; ++r) {
            const StridedSliceSpec sl = slice_moe_nff_bounds(
                "blk.0.ffn_down_exps.weight", MoEFormat::NVFP4, 3, NFF, E, NE, 1,
                dn_file.size(), E, NE, pl, r);
            std::vector<uint8_t> dst((size_t)sl.out_bytes, 0x55u);
            StridedCopyItem it{0u, sl.nrows, sl.src_row_bytes, sl.col_byte_off, sl.dst_row_bytes, dst.data()};
            MockFileReader reader{dn_file.data(), dn_file.size(), -1, 0, -1, 0};
            size_t bo = 0;
            int live = 0;
            run_copy_strided_items(reader, {it}, 512u * 1024u, bo, live);
            const std::vector<uint8_t> ref = apply_strided_slice(dn_file.data(), dn_file.size(), sl);
            check(dst == ref && live == 0, "nffsp NVFP4 down Fast Path B exact");
        }
    }
}

void test_exception_drain_and_overflow() {
    const std::vector<uint8_t> file = make_pattern(2u * 1024u * 1024u, 0x99u);
    std::vector<uint8_t> dst(1024u * 1024u, 0u);

    // 1. Injected read failure mid-stream while pending[cur^1] is in flight -> DrainGuard MUST drain live_dma to 0!
    for (int path : {0, 1}) {
        const StridedCopyItem it = (path == 0)
            ? StridedCopyItem{0u, 8u, 140000u, 0u, 70000u, dst.data()} // Fast Path A
            : StridedCopyItem{0u, 512u, 1024u, 0u, 512u, dst.data()};  // Fast Path B
        MockFileReader reader{file.data(), file.size(), -1, 0, 2, 0};
        size_t bo = 0;
        int live_dma = 0;
        bool threw = false;
        try {
            run_copy_strided_items(reader, {it}, 70000u, bo, live_dma);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw && live_dma == 0, "read_at throw drains in-flight DMA before freeing stage[]");
    }

    // 2. Injected wait_and_throw() failure on pending[0] while pending[1] is STILL in flight -> DrainGuard drains pending[1]!
    {
        const StridedCopyItem it{0u, 6u, 140000u, 0u, 70000u, dst.data()};
        MockFileReader reader{file.data(), file.size(), -1, 0, -1, 0};
        size_t bo = 0;
        int live_dma = 0;
        bool threw = false;
        try {
            run_copy_strided_items(reader, {it}, 70000u, bo, live_dma, 2);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw && live_dma == 0, "pending.wait_and_throw() failure drains sibling in-flight DMA");
    }

    // 3. 64-bit file_off + src_tot overflow and invalid geometry rejected cleanly
    {
        MockFileReader reader{file.data(), file.size(), -1, 0, -1, 0};
        size_t bo = 0;
        int live_dma = 0;
        auto expect_err = [&](const StridedCopyItem &bad, const char *msg) {
            bool threw = false;
            try { run_copy_strided_items(reader, {bad}, 65536u, bo, live_dma); }
            catch (const std::runtime_error &) { threw = true; }
            check(threw && live_dma == 0, msg);
        };
        expect_err(StridedCopyItem{std::numeric_limits<uint64_t>::max() - 10u, 4u, 16u, 0u, 8u, dst.data()},
                   "64-bit file_off overflow rejected");
        expect_err(StridedCopyItem{0u, 0u, 16u, 0u, 8u, dst.data()}, "zero nrows rejected");
        expect_err(StridedCopyItem{0u, 4u, 16u, 12u, 8u, dst.data()}, "col_byte_off + dst_row_bytes > src_row_bytes rejected");
        expect_err(StridedCopyItem{0u, 4u, 16u, 0u, 8u, nullptr}, "null dst rejected");
        expect_err(StridedCopyItem{0u, std::numeric_limits<size_t>::max() / 2u, 16u, 0u, 8u, dst.data()},
                   "nrows * src_row_bytes overflow rejected");
    }
}

} // namespace

int main() {
    test_boundaries_and_paths();
    test_heterogeneous_batch_and_real_pread();
    test_nffsp_integration();
    test_exception_drain_and_overflow();
    std::printf("[test_strided_loader] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
