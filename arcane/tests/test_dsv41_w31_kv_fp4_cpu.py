#!/usr/bin/env python3
"""Wave-31 CPU contract gate for DeepSeek-V4.1 --kv fp4 CLI/serve bridge (Track B) and KV FP4 graph markers (Track A).

Wave stamp: models: opus=W31 kimi=W31 astra=W31 carbon=W31

Pure host Python + g++ -std=c++20 -O1 ASan+UBSan (no GPU, no icpx, no SYCL, no engine build):
1. Always strict (Track B + geometry/isolation oracles):
   - dsv41_kv_mode.hpp set/get/reset, default false, RAII scope restore on scope exit and on exception, atomic threads.
   - Exact-890 SoA geometry (256+32+64+4 = 356 B/row, align64 planes, <=192 B total padding). When the standalone
     xe2_dsv41_kv_fp4.hpp header is present, compile against its real Fp4SlabLayout / plane accessors / quant_row and
     static_assert its literal constants equal the exact-890 contract.
   - hc_key() bit 24 (`k.quality_mode |= (1 << 24)`) vs FP16: distinct HostCacheKey, quality_mode >= 0, bit 31 clear,
     exhaustive zero collision with bits 0..1 and 8..23.
   - hc_visit byte-count simulation: 4 plane spans per live row sum to live_rows * 356 with sequential host-blob offsets
     and no slab/host-blob overrun (memcpy verified by ASan+UBSan), including odd-pair and multi-source layouts.
   - Real b70::HostPrefixCache FP4 save/restore payload match and FP4<->FP16 cross-format lookup miss isolation.
   - Unconditional Track B source contracts (header, b70_engine flags/guards/exit 2/banner, engine.hpp guards/kv_name,
     universal_server.py fp4 choices/guards, unchanged 5-arg make_deepseek41_graph ABI in model_factories.hpp/pack_abi.hpp).
2. Track A markers (strict under --require-track-a or W31_REQUIRE_TRACK_A=1; non-blocking note otherwise):
   - `k.quality_mode |= (1 << 24)` inside DeepSeek41Graph::hc_key().
   - `dsv41_kv_fp4_requested()` used by deepseek41_graph.hpp.
   - `Fp4SlabLayout` and `xe2_dsv41_kv_fp4.hpp` wired into deepseek41_graph.hpp.
   - `clear_restore_tail` present/used for tail hygiene after restore.
   - `xe2_dsv41_lossless_mla_fast.hpp` byte-identical to baseline commit (fallback HEAD) and clean in worktree.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_INC = ROOT / "arcane" / "include" / "runtime"
QUANT_INC = ROOT / "arcane" / "include" / "kernels" / "quant"
MODELS = ROOT / "arcane" / "src" / "models"
FP4_MODE_HEADER = RUNTIME_INC / "dsv41_kv_mode.hpp"
FP4_KERNEL_HEADER = QUANT_INC / "xe2_dsv41_kv_fp4.hpp"
LOSSLESS_MLA_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_fast.hpp"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"
ENGINE_HPP = ROOT / "arcane" / "src" / "engine.hpp"
ENGINE_CPP = ROOT / "arcane" / "tools" / "b70_engine.cpp"
SERVER_PY = ROOT / "arcane" / "serve" / "universal_server.py"
MODEL_FACTORIES = MODELS / "model_factories.hpp"
PACK_ABI = ROOT / "arcane" / "include" / "runtime" / "pack_abi.hpp"
LOSSLESS_MLA_REPO_PATH = "arcane/include/kernels/attention/xe2_dsv41_lossless_mla_fast.hpp"
# The Dsv41Plan change in Wave-73C: same bytes that the w46, w48 and w49 tests pin.
BASE_COMMIT = "6040586077"


def strip_cpp_comments(text: str) -> str:
    pattern = r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|/\*.*?\*/|//[^\n]*'
    return re.sub(pattern, lambda m: m.group(1) if m.group(1) is not None else " ", text, flags=re.S)


def norm_code(text: str) -> str:
    return re.sub(r"\s+", " ", strip_cpp_comments(text)).strip()


def extract_block(text: str, anchor: str) -> str:
    code = strip_cpp_comments(text)
    at = code.find(anchor)
    if at < 0:
        raise AssertionError(f"anchor not found: {anchor!r}")
    start = code.find("{", at)
    if start < 0:
        raise AssertionError(f"opening brace not found after anchor: {anchor!r}")
    depth = 0
    for i in range(start, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return code[at:i + 1]
    raise AssertionError(f"unbalanced braces for anchor: {anchor!r}")


def py_func_source(path: Path, name: str) -> str:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node) or ""
    raise AssertionError(f"python function {name!r} not found in {path}")


CPP_SIMULATION = r'''
#include "dsv41_kv_mode.hpp"
#include "xe2_host_cache.hpp"
#ifdef W31_WITH_FP4_KERNEL_HEADER
#include "xe2_dsv41_kv_fp4.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

size_t align64_ref(size_t x) { return (x + 63u) & ~size_t(63u); }

struct RefLayout {
    size_t rows;
    size_t comp_data_offset;
    size_t comp_scale_offset;
    size_t idx_data_offset;
    size_t idx_scale_offset;
    size_t total_bytes;
    size_t padding_bytes;
};

RefLayout ref_layout(size_t n) {
    RefLayout l{};
    l.rows = n;
    l.comp_data_offset = 0;
    l.comp_scale_offset = align64_ref(n * 256u);
    l.idx_data_offset = align64_ref(l.comp_scale_offset + n * 32u);
    l.idx_scale_offset = align64_ref(l.idx_data_offset + n * 64u);
    l.total_bytes = l.idx_scale_offset + n * 4u;
    l.padding_bytes = l.total_bytes - n * 356u;
    return l;
}

void check_flag_bridge() {
    require(!b70::dsv41_kv_fp4_requested(), "dsv41_kv_fp4 must default to false");
    b70::set_dsv41_kv_fp4(true);
    require(b70::dsv41_kv_fp4_requested() && b70::dsv41_kv_fp4_flag().load(), "set true failed");
    b70::set_dsv41_kv_fp4(false);
    require(!b70::dsv41_kv_fp4_requested(), "set false failed");
    {
        b70::Dsv41KvFp4Scope outer(true);
        require(b70::dsv41_kv_fp4_requested(), "outer scope on failed");
        {
            b70::Dsv41KvFp4Scope inner(false);
            require(!b70::dsv41_kv_fp4_requested(), "inner scope off failed");
        }
        require(b70::dsv41_kv_fp4_requested(), "inner scope did not restore outer true");
    }
    require(!b70::dsv41_kv_fp4_requested(), "outer scope did not restore default false");

    try {
        b70::Dsv41KvFp4Scope guard(true);
        require(b70::dsv41_kv_fp4_requested(), "exception scope on failed");
        throw std::runtime_error("expected test throw");
    } catch (const std::runtime_error&) {
    }
    require(!b70::dsv41_kv_fp4_requested(), "scope did not restore false during exception unwind");

    // Atomic visibility under concurrent readers (joins deterministically, leaves flag false).
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&] {
            uint64_t n = 0;
            do {
                (void)b70::dsv41_kv_fp4_requested();
                ++n;
            } while (!stop.load(std::memory_order_relaxed));
            reads.fetch_add(n, std::memory_order_relaxed);
        });
    }
    for (int i = 0; i < 500; ++i) {
        b70::set_dsv41_kv_fp4((i & 1) != 0);
    }
    b70::set_dsv41_kv_fp4(false);
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();
    require(reads.load(std::memory_order_relaxed) > 0, "readers made no observations");
    require(!b70::dsv41_kv_fp4_requested(), "final flag reset to false failed");
}

void check_geometry_and_hc_visit() {
    static_assert(256 + 32 + 64 + 4 == 356, "exact-890 row byte sum");
    const std::vector<size_t> ns = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                                    127, 128, 129, 890, 1024, 4097, 16384, 65536};
    for (size_t n : ns) {
        const RefLayout l = ref_layout(n);
        require(l.comp_data_offset % 64 == 0 && l.comp_scale_offset % 64 == 0 &&
                l.idx_data_offset % 64 == 0 && l.idx_scale_offset % 64 == 0, "plane offsets align64");
        require(l.comp_scale_offset >= n * 256u, "comp scale overlap");
        require(l.idx_data_offset >= l.comp_scale_offset + n * 32u, "idx data overlap");
        require(l.idx_scale_offset >= l.idx_data_offset + n * 64u, "idx scale overlap");
        require(l.total_bytes == l.idx_scale_offset + n * 4u, "total bytes excludes tail pad");
        require(l.padding_bytes <= 192u, "total inter-plane padding <= 192 B");
        if (n % 16 == 0) require(l.padding_bytes == 0, "multiple of 16 rows has zero padding");

#ifdef W31_WITH_FP4_KERNEL_HEADER
        namespace kf = b70::dsv41_kv_fp4;
        static_assert(kf::kCompDims == 512 && kf::kIdxDims == 128, "640 exact-890 dims");
        static_assert(kf::kCompDataBytes == 256 && kf::kCompScaleBytes == 32 &&
                      kf::kIdxDataBytes == 64 && kf::kIdxScaleBytes == 4, "256/32/64/4 B/row");
        static_assert(kf::kFp4RowBytes == 356 && kf::align64(65) == 128, "356 B/row + align64");
        const kf::Fp4SlabLayout hl(n);
        require(hl.comp_data_offset == l.comp_data_offset &&
                hl.comp_scale_offset == l.comp_scale_offset &&
                hl.idx_data_offset == l.idx_data_offset &&
                hl.idx_scale_offset == l.idx_scale_offset &&
                hl.total_bytes == l.total_bytes && hl.padding_bytes == l.padding_bytes,
                "header Fp4SlabLayout matches exact-890 reference");
        if (n > 0) {
            std::vector<uint8_t> slab(l.total_bytes, 0);
            for (size_t r = 0; r < n; ++r) {
                *kf::comp_data(slab.data(), hl, r) = uint8_t(r);
                *kf::comp_scales(slab.data(), hl, r) = uint8_t(r + 1);
                *kf::idx_data(slab.data(), hl, r) = uint8_t(r + 2);
                *kf::idx_scales(slab.data(), hl, r) = uint32_t(r + 3);
            }
            require(*kf::comp_data(slab.data(), hl, n - 1) == uint8_t(n - 1) &&
                    *kf::idx_scales(slab.data(), hl, n - 1) == uint32_t(n + 2),
                    "plane accessors write/read exact rows");
        }
#endif
    }

#ifdef W31_WITH_FP4_KERNEL_HEADER
    {
        namespace kf = b70::dsv41_kv_fp4;
        constexpr size_t rows = 4;
        const kf::Fp4SlabLayout l(rows);
        std::vector<uint16_t> src(rows * (kf::kCompDims + kf::kIdxDims));
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = uint16_t(0x2000u + ((i * 131u) & 0x0fffu)); // finite positive FP16 pattern
        std::vector<uint8_t> slab(l.total_bytes, 0);
        for (size_t r = 0; r < rows; ++r) kf::quant_row(src.data(), slab.data(), l, r);
        float comp[kf::kCompDims], idx[kf::kIdxDims];
        for (size_t r = 0; r < rows; ++r) {
            kf::dequant_row(slab.data(), l, r, comp, idx);
            for (int i = 0; i < kf::kCompDims; ++i) require(std::isfinite(comp[i]), "finite fp4 comp value");
            for (int i = 0; i < kf::kIdxDims; ++i) require(std::isfinite(idx[i]), "finite fp4 idx value");
        }
    }
#endif

    // hc_visit byte-count simulation: per KV source, the 4 FP4 plane spans hold live_rows*256/32/64/4 bytes
    // (payload sum live_rows*356). hc_visit's callback receives sequential host-blob offsets `off` and returns
    // total bytes copied; memcpy into the host blob and into a restored blob checks slab and blob bounds under ASan.
    for (int pos : {0, 1, 2, 3, 127, 128, 129, 1024, 1025, 4097}) {
        const std::vector<int> ratios = {2, 4, 16};
        size_t fp4_kv_bytes = 0, fp16_kv_bytes = 0;
        for (int ratio : ratios) {
            fp4_kv_bytes += size_t(pos / ratio) * 356u;
            fp16_kv_bytes += size_t(pos / ratio) * 1280u;
        }
        for (bool odd_pair : {false, true}) {
            const int P = pos + (odd_pair ? 1 : 0);
            (void)P;
            const size_t pending_bytes = odd_pair ? (2 * 128 * sizeof(float)) : 0;
            const size_t fixed_bytes = 128u * 256u * 2u; // SWA ring stub for one owned block
            const size_t expected_blob = fixed_bytes + fp4_kv_bytes + pending_bytes;
            std::vector<uint8_t> host_blob(expected_blob, 0);
            std::vector<uint8_t> restored_blob(expected_blob, 0);
            size_t off = 0;
            auto emit = [&](const std::vector<uint8_t>& src, size_t bytes) {
                if (bytes == 0) return;
                require(src.size() == bytes, "simulated device span size");
                require(off + bytes <= host_blob.size(), "hc_visit host blob overflow");
                std::memcpy(host_blob.data() + off, src.data(), bytes);
                off += bytes;
            };

            std::vector<std::vector<uint8_t>> non_slab_fixed;
            non_slab_fixed.emplace_back(fixed_bytes, 0x11);
            emit(non_slab_fixed.back(), fixed_bytes);

            size_t simulated_fp4_sum = 0;
            for (int ratio : ratios) {
                const size_t live_rows = size_t(std::max(pos, 0) / ratio);
                const RefLayout l = ref_layout(live_rows);
                const size_t plane_offs[4] = {l.comp_data_offset, l.comp_scale_offset, l.idx_data_offset, l.idx_scale_offset};
                const size_t plane_bytes[4] = {live_rows * 256u, live_rows * 32u, live_rows * 64u, live_rows * 4u};
                std::vector<uint8_t> slab(std::max<size_t>(l.total_bytes, 1), 0);
                uint8_t seed = uint8_t(live_rows + ratio);
                for (size_t i = 0; i < l.total_bytes; ++i) slab[i] = uint8_t(seed + uint8_t(i * 7u));
                size_t payload_sum = 0;
                size_t prev_end = 0;
                for (int p = 0; p < 4; ++p) {
                    require(plane_offs[p] >= prev_end || p == 0, "plane order non-overlapping");
                    require(plane_offs[p] + plane_bytes[p] <= slab.size(), "plane span inside slab total_bytes");
                    payload_sum += plane_bytes[p];
                    prev_end = plane_offs[p] + plane_bytes[p];
                    std::vector<uint8_t> span(plane_bytes[p], 0);
                    if (plane_bytes[p]) std::memcpy(span.data(), slab.data() + plane_offs[p], plane_bytes[p]);
                    emit(span, plane_bytes[p]);
                }
                require(payload_sum == live_rows * 356u, "4 plane spans sum to live_rows * 356");
                simulated_fp4_sum += payload_sum;
            }
            if (pending_bytes) {
                std::vector<uint8_t> pend(pending_bytes, 0x7E);
                emit(pend, pending_bytes);
            }
            require(simulated_fp4_sum == fp4_kv_bytes, "simulated fp4 source sum");
            require(off == expected_blob && off == host_blob.size(), "hc_visit total bytes == blob.count");

            // Simulate restore reading every host-blob slice back out without touching past bounds.
            size_t roff = 0;
            while (roff < host_blob.size()) {
                const size_t chunk = std::min<size_t>(357, host_blob.size() - roff);
                std::memcpy(restored_blob.data() + roff, host_blob.data() + roff, chunk);
                roff += chunk;
            }
            require(restored_blob == host_blob, "simulated restore roundtrip bytes identical");
        }
        require(fp4_kv_bytes < fp16_kv_bytes || (fp4_kv_bytes == 0 && fp16_kv_bytes == 0),
                "fp4 KV source bytes < fp16 KV source bytes whenever live_rows > 0");
    }
}

HostCacheKey_marker_placeholder

void check_hc_key_bit24_and_host_cache() {
    const int kFp4Bit = (1 << 24);
    const uint32_t kExistingQualityMask = 0x3u | 0x00FFFF00u; // bits 0..1 and 8..23
    require((uint32_t(kFp4Bit) & kExistingQualityMask) == 0, "bit 24 disjoint from bits 0..1 and 8..23");
    require((uint32_t(kFp4Bit) & 0x80000000u) == 0, "bit 24 keeps sign bit clear");

    size_t cases = 0;
    for (int lo = 0; lo <= 2; ++lo) {
        for (uint32_t mid = 0; mid < 65536u; ++mid) {
            b70::HostCacheKey k16{};
            k16.quality_mode = int(lo | (mid << 8));
            b70::HostCacheKey k4 = k16;
            k4.quality_mode |= (1 << 24);
            require(k4 != k16, "fp4 HostCacheKey distinct from fp16");
            require(k4.quality_mode >= 0, "fp4 k.quality_mode non-negative int");
            require((uint32_t(k4.quality_mode) & 0x80000000u) == 0, "fp4 k.quality_mode bit 31 clear");
            require((uint32_t(k4.quality_mode) & ~uint32_t(kFp4Bit)) == uint32_t(k16.quality_mode),
                    "fp4 key differs only by bit 24");
            ++cases;
        }
    }
    require(cases == 3u * 65536u, "exhaustive bits 0..1 x 8..23 combinations checked");

    // Real HostPrefixCache: FP16 save -> FP4 lookup misses; FP4 save -> both coexist and restore exact payloads.
    b70::HostPrefixCache cache(true, 16u * 1024u * 1024u, 16);
    std::vector<int32_t> toks(128);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = 1000 + int(i);

    auto make_entry = [&](const b70::HostCacheKey& key, uint8_t tag, int32_t next_tok, size_t row_bytes) {
        b70::HostCacheEntry e;
        e.key = key;
        e.tokens = toks;
        e.next_tok = next_tok;
        e.rank_blobs.resize(2);
        for (size_t r = 0; r < 2; ++r) {
            const size_t count = toks.size() * row_bytes + r * 64u;
            e.rank_blobs[r].resize(count);
            for (size_t b = 0; b < count; ++b)
                e.rank_blobs[r].data()[b] = uint8_t(tag + uint8_t((r * 31 + b) & 0x3fu));
        }
        return e;
    };

    b70::HostCacheKey k16{};
    k16.quality_mode = 1; // Balanced FP16
    b70::HostCacheKey k4 = k16;
    k4.quality_mode |= (1 << 24); // Balanced FP4

    require(cache.prepare_slot(k16, toks.data(), toks.size(), 128u * 1280u * 2u, 42, 0), "prepare fp16 slot");
    require(cache.insert(make_entry(k16, 0x16, 42, 1280), 0), "insert fp16 snapshot");
    require(cache.find_longest_prefix(k4, toks.data(), toks.size(), true, false) == nullptr,
            "FP4 key must MISS FP16 snapshot (cross-format isolation)");
    const b70::HostCacheEntry* h16 = cache.find_longest_prefix(k16, toks.data(), toks.size(), true, false);
    require(h16 != nullptr && h16->key == k16 && h16->next_tok == 42, "FP16 key hits FP16 snapshot");

    require(cache.prepare_slot(k4, toks.data(), toks.size(), 128u * 356u * 2u, 99, 0), "prepare fp4 slot");
    require(cache.insert(make_entry(k4, 0xF4, 99, 356), 0), "insert fp4 snapshot");
    require(cache.entry_count() == 2, "FP16 and FP4 snapshots coexist without overwriting each other");

    const b70::HostCacheEntry* h4 = cache.find_longest_prefix(k4, toks.data(), toks.size(), true, false);
    require(h4 != nullptr && h4->key == k4 && h4->next_tok == 99 && h4->tokens == toks,
            "FP4 exact replay hits FP4 snapshot");
    require(h4->rank_blobs.size() == 2, "fp4 rank blobs present");
    for (size_t r = 0; r < 2; ++r) {
        const size_t count = toks.size() * 356u + r * 64u;
        require(h4->rank_blobs[r].count == count, "fp4 replay blob byte count matches");
        for (size_t b = 0; b < count; ++b)
            require(h4->rank_blobs[r].data()[b] == uint8_t(0xF4 + uint8_t((r * 31 + b) & 0x3fu)),
                    "fp4 replay blob bytes exact");
    }
    h16 = cache.find_longest_prefix(k16, toks.data(), toks.size(), true, false);
    require(h16 != nullptr && h16->next_tok == 42 && h16->key.quality_mode == 1,
            "FP16 key still hits FP16 after FP4 insert (no cross-format restore)");
    require(h16->rank_blobs[0].data()[0] == 0x16, "FP16 blob payload not cross-contaminated");
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        check_flag_bridge();
        std::printf("FP4_FLAG_BRIDGE ok\n");
        check_geometry_and_hc_visit();
        std::printf("FP4_EXACT890_LAYOUT_AND_HC_VISIT ok\n");
        check_hc_key_bit24_and_host_cache();
        std::printf("FP4_HC_KEY_BIT24_AND_HOST_CACHE ok\n");
        b70::set_dsv41_kv_fp4(false);
        std::printf("W31_KV_FP4_CPP_ASAN_UBSAN PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "W31 CPP check FAILED: %s\n", e.what());
        return 1;
    }
}
'''
CPP_SIMULATION = CPP_SIMULATION.replace("HostCacheKey_marker_placeholder", "")


class DeepSeek41W31KvFp4CpuTests(unittest.TestCase):
    def test_track_b_source_contracts(self) -> None:
        mode_src = FP4_MODE_HEADER.read_text(encoding="utf-8")
        mode_norm = norm_code(mode_src)
        self.assertIn("#include <atomic>", mode_src)
        for sym in ("dsv41_kv_fp4_flag", "set_dsv41_kv_fp4", "dsv41_kv_fp4_requested", "Dsv41KvFp4Scope"):
            self.assertIn(sym, mode_norm)
        self.assertRegex(mode_norm, r"std::atomic<bool>\s+\w+\s*\{\s*false\s*\}")
        self.assertRegex(mode_norm, r"memory_order_(seq_cst|acquire|acq_rel)")

        cpp_norm = norm_code(ENGINE_CPP.read_text(encoding="utf-8"))
        self.assertIn("bool fp4_kv = false;", cpp_norm)
        self.assertIn('else if (kv == "fp4") { fp4_kv = true; q8_kv = false; }', cpp_norm)
        self.assertIn("unknown --kv value", cpp_norm)
        m_q8 = re.search(r'else if \(kv == "q8"[^}]*\}', cpp_norm)
        self.assertIsNotNone(m_q8)
        self.assertIn("fp4_kv = false;", m_q8.group(0))
        self.assertNotIn('"fp4"', m_q8.group(0))
        self.assertIn("deepseek41 requires FP16 KV (no --kv q8_0)", cpp_norm)

        lossless_at = cpp_norm.find("if (fp4_kv && quality == b70::QualityMode::Lossless)")
        self.assertGreaterEqual(lossless_at, 0, "b70_engine rejects fp4_kv with QualityMode::Lossless")
        self.assertIn("return 2;", cpp_norm[lossless_at:lossless_at + 400])
        self.assertIn("--mode lossless", cpp_norm[lossless_at:lossless_at + 400])

        arch_at = cpp_norm.find('if (fp4_kv && (tokenize_only || detected_arch != "deepseek41"))')
        self.assertGreaterEqual(arch_at, 0, "b70_engine rejects fp4_kv on non-deepseek41 arch")
        self.assertIn("return 2;", cpp_norm[arch_at:arch_at + 400])
        self.assertIn("--kv fp4 is supported for deepseek41 only", cpp_norm[arch_at:arch_at + 400])

        set_flag = "b70::set_dsv41_kv_fp4(fp4_kv && detected_arch == \"deepseek41\");"
        self.assertIn(set_flag, cpp_norm)
        self.assertLess(cpp_norm.index(set_flag), cpp_norm.index("b70::UniversalEngine eng("))

        ehpp_norm = norm_code(ENGINE_HPP.read_text(encoding="utf-8"))
        self.assertIn("dsv41_kv_mode.hpp", ehpp_norm)
        self.assertIn("bool fp4_kv = false;", ehpp_norm)
        self.assertNotIn("kv_fp4_scope_", ehpp_norm,
                         "member Dsv41KvFp4Scope must not clear the flag before dsv41_kv_fp4_requested() reads it")
        self.assertIn("set_dsv41_kv_fp4(fp4_kv);", ehpp_norm)
        call_re = r"make_deepseek41_graph\)\(gguf, cards, max_ctx, q8_kv, (?:wide_slots|std::max\(1, num_slots\))\)"
        m_call = re.search(call_re, ehpp_norm)
        self.assertIsNotNone(m_call, "make_deepseek41_graph call not found in engine.hpp")
        self.assertLess(ehpp_norm.index("set_dsv41_kv_fp4(fp4_kv);"), m_call.start())
        self.assertIn('return fp4_kv ? "fp4" : (q8_kv ? "q8_0" : "f16");', ehpp_norm)
        self.assertIn("QualityMode::Lossless) && (q8_kv || fp4_kv)", ehpp_norm)

        srv_src = SERVER_PY.read_text(encoding="utf-8")
        srv_tree = ast.parse(srv_src)
        kv_choices = []
        for node in ast.walk(srv_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--kv":
                    for kw in node.keywords:
                        if kw.arg == "choices":
                            kv_choices = [c.value for c in kw.value.elts if isinstance(c, ast.Constant)]
        self.assertIn("fp4", kv_choices)
        self.assertIn("f16", kv_choices)
        rmk = py_func_source(SERVER_PY, "resolve_mode_kv")
        self.assertIn("fp4", rmk)
        self.assertIn("deepseek41", rmk)
        self.assertIn("lossless", rmk)

        # 5-argument factory ABI unchanged in model_factories.hpp and pack_abi.hpp.
        mf_norm = norm_code(MODEL_FACTORIES.read_text(encoding="utf-8"))
        sig_m = re.search(
            r"make_deepseek41_graph\s*\(\s*const GGUFFile&\s*\w+\s*,\s*"
            r"const std::vector<int>&\s*\w+\s*,\s*int\s+\w+\s*,\s*bool\s+\w+\s*,\s*int\s+\w+\s*\)",
            mf_norm,
        )
        self.assertIsNotNone(sig_m, "make_deepseek41_graph keeps its 5-argument signature")
        self.assertEqual(mf_norm.count("make_deepseek41_graph"), 1)
        pabi_norm = norm_code(PACK_ABI.read_text(encoding="utf-8"))
        self.assertIn("ARCANE_OP(make_deepseek41_graph);", pabi_norm)
        self.assertNotIn("dsv41_kv_fp4", pabi_norm)

        if FP4_KERNEL_HEADER.is_file():
            hdr = FP4_KERNEL_HEADER.read_text(encoding="utf-8")
            for name, val in (("kCompDataBytes", 256), ("kCompScaleBytes", 32), ("kIdxDataBytes", 64),
                              ("kIdxScaleBytes", 4), ("kFp4RowBytes", 356)):
                m = re.search(rf"\b{name}\s*=\s*(\d+)", hdr)
                self.assertIsNotNone(m, f"{name} literal in xe2_dsv41_kv_fp4.hpp")
                self.assertEqual(int(m.group(1)), val, f"{name} == {val}")
        print("W31 Track-B source contracts PASS", flush=True)

    def test_cpp_asan_ubsan_simulation(self) -> None:
        with_header = FP4_KERNEL_HEADER.is_file()
        flags = [
            "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
            "-pthread", "-no-pie", "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
            f"-I{RUNTIME_INC}", f"-I{QUANT_INC}",
        ]
        if with_header:
            flags.append("-DW31_WITH_FP4_KERNEL_HEADER=1")
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        with tempfile.TemporaryDirectory(prefix="w31-kv-fp4-cpu-") as tmp:
            tmp_path = Path(tmp)
            env["TMPDIR"] = tmp
            src = tmp_path / "w31_kv_fp4_sim.cpp"
            exe = tmp_path / "w31_kv_fp4_sim"
            src.write_text(CPP_SIMULATION, encoding="utf-8")
            r = subprocess.run(["g++", *flags, str(src), "-o", str(exe)],
                               capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(r.returncode, 0, f"W31 C++ sim compile failed:\n{r.stdout}\n{r.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=60)
            print(run.stdout.strip(), flush=True)
            self.assertEqual(run.returncode, 0, f"W31 C++ sim run failed:\n{run.stdout}\n{run.stderr}")
            for marker in ("FP4_FLAG_BRIDGE ok", "FP4_EXACT890_LAYOUT_AND_HC_VISIT ok",
                           "FP4_HC_KEY_BIT24_AND_HOST_CACHE ok", "W31_KV_FP4_CPP_ASAN_UBSAN PASS"):
                self.assertIn(marker, run.stdout)

    def test_track_a_markers(self) -> None:
        strict = ("--require-track-a" in sys.argv
                  or os.environ.get("W31_REQUIRE_TRACK_A") == "1")
        graph_raw = GRAPH_HEADER.read_text(encoding="utf-8")
        hc_key_norm = norm_code(extract_block(graph_raw, "HostCacheKey hc_key()"))
        graph_norm = norm_code(graph_raw)

        lossless_ok = False
        lossless_detail = ""
        if not LOSSLESS_MLA_HEADER.is_file():
            lossless_detail = "xe2_dsv41_lossless_mla_fast.hpp missing"
        else:
            ref = BASE_COMMIT
            r = subprocess.run(["git", "rev-parse", "--verify", f"{BASE_COMMIT}^{{commit}}"],
                               cwd=ROOT, capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                ref = "HEAD"
            show = subprocess.run(["git", "show", f"{ref}:{LOSSLESS_MLA_REPO_PATH}"],
                                  cwd=ROOT, capture_output=True, text=False, timeout=30)
            clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", LOSSLESS_MLA_REPO_PATH],
                                   cwd=ROOT, timeout=30)
            lossless_ok = (show.returncode == 0 and
                           LOSSLESS_MLA_HEADER.read_bytes() == show.stdout and clean.returncode == 0)
            lossless_detail = f"ref={ref}, worktree_clean={clean.returncode == 0}"

        checks = [
            ("k.quality_mode |= (1 << 24) in hc_key()",
             bool(re.search(r"k\.quality_mode\s*\|=\s*\(\s*1u?\s*<<\s*24\s*\)", hc_key_norm))),
            ("dsv41_kv_fp4_requested() used in deepseek41_graph.hpp",
             "dsv41_kv_fp4_requested()" in graph_norm),
            ("Fp4SlabLayout used in deepseek41_graph.hpp and xe2_dsv41_kv_fp4.hpp present",
             "Fp4SlabLayout" in graph_norm and FP4_KERNEL_HEADER.is_file()),
            ("xe2_dsv41_kv_fp4.hpp included/referenced by deepseek41_graph.hpp",
             "xe2_dsv41_kv_fp4.hpp" in graph_raw or "dsv41_kv_fp4::" in graph_norm),
            ("clear_restore_tail present in deepseek41_graph.hpp",
             "clear_restore_tail" in graph_norm),
            (f"xe2_dsv41_lossless_mla_fast.hpp untouched ({lossless_detail})", lossless_ok),
        ]
        failures = []
        for name, ok in checks:
            print(f"[W31 track-a-marker] {'OK' if ok else 'PENDING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W31 Track-A markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_A_PENDING_NOTE: {name}", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W31_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W31KvFp4CpuTests)
    )
    if result.wasSuccessful():
        print("W31_KV_FP4_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
