// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// Standalone CPU negative/regression tests for IKC Phase 0a Track 0a-3.
// Build (CPU only, no SYCL, no Level Zero loader, no GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined,leak -Iarcane/include
//   arcane/tests/test_ikc_phase0a_cpp_negatives.cpp arcane/src/tier_b/arcane_tier_b_v0.cpp -ldl -o /tmp/neg
#ifndef TIER_B_V0_HOST_ONLY
#define TIER_B_V0_HOST_ONLY
#endif
#include "kernels/registry/xetile16_v0.hpp"
#include "tier_b/arcane_tier_b_v0.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <string_view>
#include <vector>

// ---- Global allocation counter (malloc/free pairing keeps ASan/LSan tracking exact) ---------------
namespace {
std::atomic<size_t> g_alloc_calls{0};
std::atomic<bool> g_track_allocs{false};
int g_checks = 0, g_fails = 0;
}  // namespace

void* operator new(std::size_t n) {
    if (g_track_allocs.load(std::memory_order_relaxed))
        g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return operator new(n); }
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "line %d: FAILED: %s\n", line, what);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

namespace xt = b70::kernels::registry::xetile16_v0;

uint64_t fnv1a64(const uint8_t* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

void fill_nonperiodic(std::vector<uint8_t>& v, uint64_t seed) {
    uint64_t s = seed;
    for (size_t off = 0; off < v.size(); off += 8) {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z = z ^ (z >> 31);
        for (size_t j = 0; j < 8 && off + j < v.size(); ++j) v[off + j] = static_cast<uint8_t>(z >> (8 * j));
    }
}

// Frozen independent expected FNV-1a-64 hashes of packed output (computed by an external reference
// permutation script from the format specification — never by calling convert_cpu/pack_cpu).
struct FrozenPack {
    uint32_t type;
    uint64_t k256, k1024, kmax;
};
constexpr FrozenPack kFrozenPacks[] = {
    {10, 0x14110e0c1aaace86ULL, 0x70a48a67858dde74ULL, 0x92b9d48c6220d148ULL},
    {11, 0x4a48fa94f956e957ULL, 0xbb1551ad08f5c155ULL, 0x8d9a51ff426271acULL},
    {12, 0x96b8a024657a2ce2ULL, 0x649ad961476bafbfULL, 0xf907de7a3c4928c1ULL},
    {16, 0xeeb03c23d34e0505ULL, 0xa580b964fde1c94bULL, 0x36037f28cfdc0701ULL},
    {17, 0xd392a83b8776ad34ULL, 0x84e70283fda2a816ULL, 0x3d390a294543f29bULL},
    {18, 0xcc234c7737e909c1ULL, 0x097673ba97af6e0eULL, 0x714d232eafd56eeeULL},
    {19, 0xa4e84d045d2411d7ULL, 0xe93d98c610c0c6caULL, 0x4c0582c30239af01ULL},
    {21, 0x1197c3d519ef6235ULL, 0x1583858ba954fbc6ULL, 0x6fa3137ba5488c87ULL},
    {22, 0x2a36f4de335a60ceULL, 0x40812425ff23b917ULL, 0x71d2edf3d415abd6ULL},
    {23, 0xd9f4c24f9e1b6ef2ULL, 0x5aeb88e5ef37d47aULL, 0xd426295ebf9f67fdULL},
    {29, 0x3a02f1748592e409ULL, 0x10442d69770ad1a3ULL, 0xdb369c5da3f1f089ULL},
    {42, 0x64af3438d0046e38ULL, 0x9a0008f56d8afb3cULL, 0xd4a8cd1cee0a4be7ULL},
    {39, 0x10dbe06467a88e76ULL, 0x5e3335be26a616edULL, 0xd890340d6ed01704ULL},
};

uint64_t expected_pack_hash(uint32_t t, int K) {
    for (const FrozenPack& fp : kFrozenPacks) {
        if (fp.type != t) continue;
        if (K == 256) return fp.k256;
        if (K == 1024) return fp.k1024;
        if (K == xt::kMaxK) return fp.kmax;
    }
    return 0;
}

// ---- xetile16_v0: zero heap allocation, frozen goldens, scratch bounds + overlap rejection --------
void test_xetile16_scratch_and_overlap() {
    const int ks[] = {256, 1024, xt::kMaxK};  // includes maximum K (1 << 20)
    for (const FrozenPack& fp : kFrozenPacks) {
        const uint32_t t = fp.type;
        for (const int K : ks) {
            const int N = 32;
            const size_t band_hw = xt::required_scratch_hw(t, K);
            const size_t band_bytes = band_hw * 2;
            const size_t data_bytes = size_t(N / xt::kTileRows) * band_bytes;
            std::vector<uint8_t> orig(data_bytes), buf(data_bytes), ref(data_bytes);
            // Nonperiodic PRNG byte stream (exact seed formula used to freeze the hashes above).
            fill_nonperiodic(orig, 0x123456789abcdef0ull ^ (uint64_t(t) * 0x9e3779b97f4a7c15ull) ^ uint64_t(K));
            std::vector<uint16_t> scratch(band_hw, 0x7777u);
            const uint64_t golden_hash = expected_pack_hash(t, K);
            CHECK(golden_hash != 0);

            // Convenience pack_cpu checked directly against frozen independent golden hash.
            ref = orig;
            CHECK(xt::pack_cpu(t, ref.data(), N, K));
            CHECK(fnv1a64(ref.data(), ref.size()) == golden_hash);

            buf = orig;
            asm volatile("" ::: "memory");
            g_alloc_calls.store(0, std::memory_order_relaxed);
            g_track_allocs.store(true, std::memory_order_relaxed);
            asm volatile("" ::: "memory");
            const bool ok_pack = xt::convert_cpu<false>(t, buf.data(), N, K, scratch.data(), band_hw);
            asm volatile("" ::: "memory");
            const size_t allocs_pack = g_alloc_calls.load(std::memory_order_relaxed);
            const uint64_t packed_hash = fnv1a64(buf.data(), buf.size());
            const bool ok_unpack = xt::convert_cpu<true>(t, buf.data(), N, K, scratch.data(), band_hw);
            asm volatile("" ::: "memory");
            const size_t allocs_total = g_alloc_calls.load(std::memory_order_relaxed);
            g_track_allocs.store(false, std::memory_order_relaxed);

            CHECK(ok_pack && ok_unpack);
            CHECK(allocs_pack == 0);  // zero heap allocation during caller-scratch pack
            CHECK(allocs_total == 0); // zero heap allocation across pack + unpack
            CHECK(packed_hash == golden_hash);  // caller-scratch pack matches frozen golden
            CHECK(buf == orig);       // bit-exact round trip

            // Undersized scratch (band_hw - 1) -> rejected, data and scratch untouched.
            buf = orig;
            std::vector<uint16_t> small_scratch(band_hw + 8, 0x5a5au);
            CHECK(!xt::convert_cpu<false>(t, buf.data(), N, K, small_scratch.data(), band_hw - 1));
            CHECK(buf == orig);
            CHECK(small_scratch == std::vector<uint16_t>(band_hw + 8, 0x5a5au));

            // Oversized scratch (band_hw + 64) -> accepted, packed output matches golden, tail untouched.
            std::vector<uint16_t> big_scratch(band_hw + 64, 0x3c3cu);
            CHECK(xt::convert_cpu<false>(t, buf.data(), N, K, big_scratch.data(), band_hw + 64));
            CHECK(fnv1a64(buf.data(), buf.size()) == golden_hash);
            for (size_t i = band_hw; i < band_hw + 64; ++i) CHECK(big_scratch[i] == 0x3c3cu);

            // Absurdly large scratch_hw that would overflow byte size -> rejected before touching anything.
            buf = orig;
            const std::vector<uint16_t> big_before = big_scratch;
            CHECK(!xt::convert_cpu<false>(t, buf.data(), N, K, big_scratch.data(), SIZE_MAX));
            CHECK(buf == orig);
            CHECK(big_scratch == big_before);

            // Explicit empty-interval overlap semantics (pure integer, no dereference).
            CHECK(!xt::ranges_overlap_or_wrap(buf.data() + 8, 0, buf.data(), data_bytes));  // empty inside other
            CHECK(!xt::ranges_overlap_or_wrap(buf.data(), data_bytes, buf.data() + 8, 0));  // other length zero
            CHECK(!xt::ranges_overlap_or_wrap(buf.data(), 0, buf.data(), data_bytes));      // same start, len 0
            CHECK(!xt::ranges_overlap_or_wrap(buf.data() + data_bytes, 0, buf.data(), data_bytes));
            CHECK(xt::ranges_overlap_or_wrap(buf.data(), data_bytes, buf.data(), data_bytes));  // control: non-zero
            CHECK(xt::ranges_overlap_or_wrap(reinterpret_cast<void*>(uintptr_t(-16)), 32, buf.data(), 0));  // wrap first

            // Identical base address overlap -> rejected without any byte mutation.
            buf = orig;
            CHECK(!xt::convert_cpu<false>(t, buf.data(), N, K,
                                          reinterpret_cast<uint16_t*>(buf.data()), band_hw));
            CHECK(buf == orig);

            // Scratch starts inside data -> rejected without mutation of data or scratch.
            CHECK(band_bytes > 64);
            CHECK(!xt::convert_cpu<false>(t, buf.data(), N, K,
                                          reinterpret_cast<uint16_t*>(buf.data() + 64), band_hw));
            CHECK(buf == orig);

            // Data starts inside scratch (caller arena covers both spans) -> rejected, untouched.
            std::vector<uint8_t> arena(data_bytes + 64, 0x5c);
            const std::vector<uint8_t> arena_orig = arena;
            CHECK(!xt::convert_cpu<false>(t, arena.data() + 64, N, K,
                                          reinterpret_cast<uint16_t*>(arena.data()), band_hw));
            CHECK(arena == arena_orig);

            // Partial tail overlap (2 bytes inside the end of data, scratch extends past it) -> rejected.
            CHECK(!xt::convert_cpu<false>(t, buf.data(), N, K,
                                          reinterpret_cast<uint16_t*>(buf.data() + data_bytes - 2), band_hw));
            CHECK(buf == orig);

            // Touching half-open intervals [data, data+data_bytes) and [end, end+scratch_bytes) do NOT overlap.
            std::vector<uint8_t> adj(data_bytes + band_bytes, 0x3b);
            std::memcpy(adj.data(), orig.data(), data_bytes);
            CHECK(xt::convert_cpu<false>(
                t, adj.data(), N, K, reinterpret_cast<uint16_t*>(adj.data() + data_bytes), band_hw));
            CHECK(std::memcmp(adj.data(), ref.data(), data_bytes) == 0);

            // Overflowing / wrapping address intervals must fail closed BEFORE dereferencing anything.
            void* wrap_data = reinterpret_cast<void*>(static_cast<uintptr_t>(-32));
            std::vector<uint16_t> clean_scratch(band_hw, 0x7777u);
            CHECK(!xt::convert_cpu<false>(t, wrap_data, N, K, clean_scratch.data(), band_hw));
            CHECK(clean_scratch == std::vector<uint16_t>(band_hw, 0x7777u));
            uint16_t* wrap_scratch = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(-32));
            CHECK(!xt::convert_cpu<false>(t, buf.data(), N, K, wrap_scratch, band_hw));
            CHECK(buf == orig);
        }
    }
}

// ---- Synthetic .ze_info + ELF builders -------------------------------------------------------------
enum Kind { kRmsKind, kVecKind, kFusedKind };

std::string kernel_block(Kind kind) {
    const bool esimd = kind == kVecKind;
    const char* name = kind == kRmsKind ? "__sycl_kernel_arcane_tb_rms_norm_row"
                       : kind == kVecKind ? "__sycl_kernel_arcane_tb_vec_scale_add"
                                         : "__sycl_kernel_arcane_tb_fused_residual_rms_norm";
    const int pointers = kind == kFusedKind ? 5 : 3;
    const int scalars = kind == kFusedKind ? 3 : (kind == kRmsKind ? 2 : 1);
    std::string s = std::string("  - name:            ") + name + "\n";
    if (!esimd) s += "    user_attributes:\n      reqd_work_group_size: [ 32, 1, 1 ]\n";
    s += "    execution_env:\n      grf_count:       128\n      has_no_stateless_write: true\n";
    if (!esimd) s += "      required_work_group_size: [ 32, 1, 1 ]\n      slm_size:        128\n";
    s += "      simd_size:       " + std::string(esimd ? "1" : "32") + "\n    payload_arguments:\n";
    int at = esimd ? 24 : 0, index = 0;
    const auto entry = [&](const char* type, int offset, int size, const std::string& more) {
        s += "      - arg_type:        " + std::string(type) + "\n        offset:          " +
             std::to_string(offset) + "\n        size:            " + std::to_string(size) + "\n" + more;
    };
    for (int i = 0; i < pointers; ++i) {
        entry("arg_bypointer", at, 8,
              "        arg_index:       " + std::to_string(index++) +
                  "\n        addrmode:        stateless\n        addrspace:       global\n"
                  "        access_type:     readwrite\n");
        at += 8;
    }
    for (int i = 0; i < scalars; ++i) {
        entry("arg_byvalue", at, 4,
              "        arg_index:       " + std::to_string(index++) +
                  (esimd ? "\n        source_offset:   0\n" : "\n"));
        at += 4;
    }
    if (esimd) {
        entry("local_size", 0, 12, "");
        entry("private_base_stateless", 16, 8, "");
    }
    s += "    per_thread_payload_arguments:\n";
    if (esimd) entry("packed_local_ids", 0, 6, "");
    else entry("local_id", 0, 64, "");
    return s;
}

std::string full_ze_info(Kind kind) {
    return "---\nversion:         '1.73'\nkernels:\n" + kernel_block(kind) +
           "kernels_misc_info:\n  - name:            other\n    args_info:\n      - index:           0\n"
           "        type_name:       'float*;8'\n...\n";
}

struct ElfSpec {
    uint16_t e_shnum = 3;
    uint16_t e_shstrndx = 1;
    uint64_t s0_sh_size = 0;
    uint32_t s0_sh_link = 0;
    bool use_custom_shoff = false;
    uint64_t custom_shoff = 0;
    bool drop_last_shdr = false;
    bool duplicate_ze_info = false;
    bool section0_as_ze_info = false;
};

std::vector<uint8_t> make_elf(const std::string& text, const ElfSpec& spec = {}) {
    const std::string names("\0.strtab\0.ze_info\0", 18);
    std::vector<uint8_t> b(64);
    const auto put_at = [&](size_t at, auto v) { std::memcpy(b.data() + at, &v, sizeof v); };
    std::memcpy(b.data(), "\x7f" "ELF\x02\x01\x01", 7);
    put_at(18, uint16_t{205});
    put_at(20, uint32_t{1});
    const uint64_t names_at = b.size();
    b.insert(b.end(), names.begin(), names.end());
    const uint64_t text_at = b.size();
    b.insert(b.end(), text.begin(), text.end());
    const uint64_t table = b.size();
    const size_t total_sh = spec.duplicate_ze_info ? 4 : 3;
    b.resize(table + (spec.drop_last_shdr ? (total_sh - 1) * 64 : total_sh * 64));
    put_at(40, spec.use_custom_shoff ? spec.custom_shoff : table);
    put_at(58, uint16_t{64});
    put_at(60, spec.e_shnum);
    put_at(62, spec.e_shstrndx);

    const auto sh = [&](size_t i, uint32_t sh_name, uint64_t off, uint64_t sz) {
        const size_t base = static_cast<size_t>(table) + i * 64;
        if (base + 64 > b.size()) return;
        put_at(base + 0, sh_name);
        put_at(base + 4, uint32_t{1});
        put_at(base + 24, off);
        put_at(base + 32, sz);
    };
    sh(1, 1, names_at, names.size());
    sh(2, 9, text_at, text.size());
    if (spec.duplicate_ze_info) {
        sh(3, 9, text_at, text.size());
        if (spec.e_shnum != 0) put_at(60, uint16_t{4});
    }
    // sh[0] extended numbering fields (offsets are within sh[0]).
    if (table + 64 <= b.size()) {
        put_at(static_cast<size_t>(table) + 32, spec.s0_sh_size);
        put_at(static_cast<size_t>(table) + 40, spec.s0_sh_link);
        if (spec.section0_as_ze_info) {
            put_at(static_cast<size_t>(table) + 0, uint32_t{9});       // sh[0].sh_name = ".ze_info"
            put_at(static_cast<size_t>(table) + 24, text_at);          // sh[0].sh_offset
            put_at(static_cast<size_t>(table) + 32, uint64_t{text.size()});  // sh[0].sh_size
        }
    }
    return b;
}

// Synthetic ELF where sh[0] itself looks like a string table containing ".ze_info\0" at byte offset 48
// (using 82 sections so an extended sh_link=0 or e_shstrndx=0 bug treats sh[0].sh_size=82 as string byte length).
std::vector<uint8_t> make_section0_string_table_elf(const std::string& text, bool extended) {
    ElfSpec spec;
    if (extended) {
        spec.e_shnum = 0;
        spec.e_shstrndx = 0xffff;
        spec.s0_sh_size = 82;
        spec.s0_sh_link = 0;  // attacker-controlled / corrupt sh[0].sh_link = 0
    } else {
        spec.e_shnum = 82;
        spec.e_shstrndx = 0;  // ordinary e_shstrndx = SHN_UNDEF
    }
    std::vector<uint8_t> b = make_elf(text, spec);
    uint64_t table = 0;
    std::memcpy(&table, b.data() + 40, sizeof table);
    b.resize(static_cast<size_t>(table) + 82 * 64, 0);
    // Place ".ze_info\0" at file offset 48 (e_flags..e_phnum — none of the validated ELF header fields).
    const char ze_name[9] = {'.', 'z', 'e', '_', 'i', 'n', 'f', 'o', '\0'};
    std::memcpy(b.data() + 48, ze_name, sizeof ze_name);
    const auto set64 = [&](uint64_t at, uint64_t v) { std::memcpy(b.data() + at, &v, sizeof v); };
    const auto set32 = [&](uint64_t at, uint32_t v) { std::memcpy(b.data() + at, &v, sizeof v); };
    const auto set16 = [&](uint64_t at, uint16_t v) { std::memcpy(b.data() + at, &v, sizeof v); };
    set64(table + 24, 0);   // sh[0].sh_offset = 0 -> section(0) is bytes [0, sh[0].sh_size) of file
    set32(table + 2 * 64 + 0, 48);  // sh[2].sh_name = 48 (points to ".ze_info\0" inside section 0)
    if (extended) {
        set64(table + 32, 82);  // sh[0].sh_size = 82 (extended count AND fake string-table length)
        set32(table + 40, 0);   // sh[0].sh_link = 0
        set16(60, 0);
        set16(62, 0xffff);
    } else {
        set16(60, 82);
        set16(62, 0);
    }
    return b;
}

arcane_tb_status_t check_zebin_bytes(const std::vector<uint8_t>& b, uint32_t* mask = nullptr) {
    return arcane_tb_zebin_check(b.data(), b.size(), mask);
}
arcane_tb_status_t check_text(const std::string& text) {
    return check_zebin_bytes(make_elf(text));
}
std::string replace_once(std::string s, const std::string& from, const std::string& to, bool& ok) {
    const size_t at = s.find(from);
    ok = at != std::string::npos;
    return ok ? s.replace(at, from.size(), to) : s;
}

void test_extended_elf() {
    const std::string text = full_ze_info(kRmsKind);

    // Baseline ordinary ELF section header.
    uint32_t mask = 0;
    CHECK(check_zebin_bytes(make_elf(text), &mask) == ARCANE_TB_OK);
    CHECK(mask == ARCANE_TB_KERNEL_RMS_NORM);

    // Extended e_shnum == 0 (count in sh[0].sh_size) and e_shstrndx == 0xffff (sh[0].sh_link), together & alone.
    ElfSpec both;
    both.e_shnum = 0;
    both.e_shstrndx = 0xffff;
    both.s0_sh_size = 3;
    both.s0_sh_link = 1;
    CHECK(check_zebin_bytes(make_elf(text, both)) == ARCANE_TB_OK);

    ElfSpec only_count = both;
    only_count.e_shstrndx = 1;
    CHECK(check_zebin_bytes(make_elf(text, only_count)) == ARCANE_TB_OK);

    ElfSpec only_names = both;
    only_names.e_shnum = 3;
    CHECK(check_zebin_bytes(make_elf(text, only_names)) == ARCANE_TB_OK);

    // Extended count of 0 or smaller than the string-table index must fail closed.
    ElfSpec zero_ext_count = both;
    zero_ext_count.s0_sh_size = 0;
    CHECK(check_zebin_bytes(make_elf(text, zero_ext_count)) == ARCANE_TB_ERR_ABI_MISMATCH);
    zero_ext_count.s0_sh_size = 1;  // names index 1 is not < count 1
    CHECK(check_zebin_bytes(make_elf(text, zero_ext_count)) == ARCANE_TB_ERR_ABI_MISMATCH);

    // Overflowing section table size: count * stride overflows uint64 or exceeds file bytes.
    for (const uint64_t huge : {UINT64_MAX, UINT64_MAX / 64 + 1, UINT64_MAX / 64, uint64_t{1} << 40}) {
        ElfSpec over = both;
        over.s0_sh_size = huge;
        CHECK(check_zebin_bytes(make_elf(text, over)) == ARCANE_TB_ERR_ABI_MISMATCH);
    }

    // Out-of-range sh[0].sh_link string table index.
    for (const uint32_t bad_link : {0u, 3u, 65535u, 0xffffffffu}) {
        ElfSpec bad = both;
        bad.s0_sh_link = bad_link;
        CHECK(check_zebin_bytes(make_elf(text, bad)) == ARCANE_TB_ERR_ABI_MISMATCH);
    }

    // Truncated section table: sh[0] present but sh[2] missing, and table too small even for sh[0].
    ElfSpec trunc_sh = both;
    trunc_sh.drop_last_shdr = true;
    CHECK(check_zebin_bytes(make_elf(text, trunc_sh)) == ARCANE_TB_ERR_ABI_MISMATCH);
    {
        std::vector<uint8_t> b = make_elf(text, both);
        // Force table near end of file with < 64 bytes left so reading sh[0] would go OOB without bounds check.
        uint64_t tiny_off = b.size() - 16;
        std::memcpy(b.data() + 40, &tiny_off, sizeof tiny_off);
        CHECK(check_zebin_bytes(b) == ARCANE_TB_ERR_ABI_MISMATCH);
    }

    // sh[0].sh_link == 0 (extended) and e_shstrndx == 0 must fail closed even when section 0's bytes
    // literally contain a ".ze_info\0" string matching another section's sh_name (82-section repro).
    CHECK(check_zebin_bytes(make_section0_string_table_elf(text, true)) == ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(check_zebin_bytes(make_section0_string_table_elf(text, false)) == ARCANE_TB_ERR_ABI_MISMATCH);

    // Ordinary e_shstrndx == 0 (without extended numbering) rejected directly too.
    {
        ElfSpec s0names = both;
        s0names.e_shnum = 3;
        s0names.e_shstrndx = 0;
        CHECK(check_zebin_bytes(make_elf(text, s0names)) == ARCANE_TB_ERR_ABI_MISMATCH);
    }

    // Missing section header table (e_shoff == 0), with normal or extended e_shnum, must fail closed.
    for (const bool ext_count : {false, true}) {
        ElfSpec missing = both;
        missing.e_shnum = ext_count ? 0 : 3;
        missing.s0_sh_size = ext_count ? 3 : 0;
        missing.use_custom_shoff = true;
        missing.custom_shoff = 0;
        CHECK(check_zebin_bytes(make_elf(text, missing)) == ARCANE_TB_ERR_ABI_MISMATCH);
    }

    // Duplicate .ze_info sections rejected immediately (ordinary and extended numbering).
    {
        ElfSpec dup;
        dup.duplicate_ze_info = true;  // make_elf bumps e_shnum to 4
        CHECK(check_zebin_bytes(make_elf(text, dup)) == ARCANE_TB_ERR_ABI_MISMATCH);

        ElfSpec dup_ext = both;
        dup_ext.duplicate_ze_info = true;
        dup_ext.s0_sh_size = 4;
        CHECK(check_zebin_bytes(make_elf(text, dup_ext)) == ARCANE_TB_ERR_ABI_MISMATCH);
    }

    // A section named .ze_info at index 0 is skipped during lookup: with one real .ze_info at index 2
    // there is exactly one non-zero-section hit and the ELF is accepted.
    {
        ElfSpec s0named;
        s0named.section0_as_ze_info = true;
        CHECK(check_zebin_bytes(make_elf(text, s0named)) == ARCANE_TB_OK);
    }
}

void test_strict_abi_fields() {
    const std::string rms = full_ze_info(kRmsKind), vec = full_ze_info(kVecKind);
    bool ok = false;

    // Baseline valid payloads for both SIMT and ESIMD, plus readonly hint accepted.
    CHECK(check_text(rms) == ARCANE_TB_OK);
    CHECK(check_text(vec) == ARCANE_TB_OK);
    CHECK(check_text(replace_once(rms, "access_type:     readwrite", "access_type:     readonly", ok)) ==
          ARCANE_TB_OK);
    CHECK(ok);

    // Strict access_type: unknown value, empty value, missing field, non-pointer arg access_type.
    CHECK(check_text(replace_once(rms, "access_type:     readwrite", "access_type:     invalid_mode", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, "access_type:     readwrite\n", "access_type:\n", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, "        access_type:     readwrite\n", "", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(vec, "access_type:     readwrite", "access_type:     rw", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    // access_type smuggled onto a byvalue scalar entry (first scalar arg_index 3 on rms).
    CHECK(check_text(replace_once(rms, "        arg_index:       3\n",
                                  "        arg_index:       3\n        access_type:     readwrite\n", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);

    // Unknown user_attributes rejected.
    CHECK(check_text(replace_once(rms, "      reqd_work_group_size: [ 32, 1, 1 ]\n",
                                  "      reqd_work_group_size: [ 32, 1, 1 ]\n      unknown_attribute: 1\n", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, "      reqd_work_group_size: [ 32, 1, 1 ]\n",
                                  "      reqd_work_group_size: [ 32, 1, 1 ]\n"
                                  "      intel_reqd_workgroup_walk_order: [ 0, 1, 2 ]\n", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);

    // Per-thread payload: missing section entirely, empty, bad kind, bad size/offset, extra arg_index, duplicate.
    const std::string simt_pt = "    per_thread_payload_arguments:\n"
                                "      - arg_type:        local_id\n"
                                "        offset:          0\n"
                                "        size:            64\n";
    CHECK(rms.find(simt_pt) != std::string::npos);
    CHECK(check_text(replace_once(rms, simt_pt, "", ok)) == ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, simt_pt, "    per_thread_payload_arguments:\n", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, "arg_type:        local_id", "arg_type:        global_id", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, "size:            64", "size:            6", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, "size:            64", "size:            0", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, "offset:          0\n        size:            64",
                                  "offset:          8\n        size:            64", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, "        size:            64\n",
                                  "        size:            64\n        arg_index:       0\n", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(rms, simt_pt, simt_pt + simt_pt, ok)) == ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
    CHECK(check_text(replace_once(vec, "arg_type:        packed_local_ids", "arg_type:        local_id", ok)) ==
          ARCANE_TB_ERR_ABI_MISMATCH);
    CHECK(ok);
}

// ---- Mock Level Zero table for module_create vtable tests ------------------------------------------
int g_dummy_module_handle = 0, g_dummy_k_rms = 0, g_dummy_k_vec = 0, g_dummy_k_fused = 0;

ze_result_t m_module_create(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t*,
                            ze_module_handle_t* out, ze_module_build_log_handle_t*) {
    *out = reinterpret_cast<ze_module_handle_t>(&g_dummy_module_handle);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_module_destroy(ze_module_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t m_kernel_create(ze_module_handle_t, const ze_kernel_desc_t* d, ze_kernel_handle_t* out) {
    const char* n = d->pKernelName ? d->pKernelName : "";
    if (std::strcmp(n, "__sycl_kernel_arcane_tb_rms_norm_row") == 0)
        *out = reinterpret_cast<ze_kernel_handle_t>(&g_dummy_k_rms);
    else if (std::strcmp(n, "__sycl_kernel_arcane_tb_vec_scale_add") == 0)
        *out = reinterpret_cast<ze_kernel_handle_t>(&g_dummy_k_vec);
    else
        *out = reinterpret_cast<ze_kernel_handle_t>(&g_dummy_k_fused);
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_kernel_destroy(ze_kernel_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t m_kernel_props(ze_kernel_handle_t h, ze_kernel_properties_t* p) {
    if (h == reinterpret_cast<ze_kernel_handle_t>(&g_dummy_k_vec)) {
        p->numKernelArgs = 4;
        p->requiredGroupSizeX = 0;
        p->requiredGroupSizeY = 0;
        p->requiredGroupSizeZ = 0;
    } else if (h == reinterpret_cast<ze_kernel_handle_t>(&g_dummy_k_fused)) {
        p->numKernelArgs = 8;
        p->requiredGroupSizeX = 32;
        p->requiredGroupSizeY = 1;
        p->requiredGroupSizeZ = 1;
    } else {
        p->numKernelArgs = 5;
        p->requiredGroupSizeX = 32;
        p->requiredGroupSizeY = 1;
        p->requiredGroupSizeZ = 1;
    }
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_group_size(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) { return ZE_RESULT_SUCCESS; }
ze_result_t m_set_arg(ze_kernel_handle_t, uint32_t, size_t, const void*) { return ZE_RESULT_SUCCESS; }
ze_result_t m_queue_props(ze_device_handle_t, uint32_t* n, ze_command_queue_group_properties_t* p) {
    if (p) p[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
    *n = 1;
    return ZE_RESULT_SUCCESS;
}
ze_result_t m_list_ctx(ze_command_list_handle_t, ze_context_handle_t*) { return ZE_RESULT_SUCCESS; }
ze_result_t m_list_dev(ze_command_list_handle_t, ze_device_handle_t*) { return ZE_RESULT_SUCCESS; }
ze_result_t m_list_ord(ze_command_list_handle_t, uint32_t*) { return ZE_RESULT_SUCCESS; }
ze_result_t m_launch(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t*,
                     ze_event_handle_t, uint32_t, ze_event_handle_t*) { return ZE_RESULT_SUCCESS; }
ze_result_t m_ev_pool(ze_event_handle_t, ze_event_pool_handle_t*) { return ZE_RESULT_SUCCESS; }
ze_result_t m_pool_ctx(ze_event_pool_handle_t, ze_context_handle_t*) { return ZE_RESULT_SUCCESS; }
ze_result_t m_mem_props(ze_context_handle_t, const void*, ze_memory_allocation_properties_t*,
                        ze_device_handle_t*) { return ZE_RESULT_SUCCESS; }
ze_result_t m_mem_range(ze_context_handle_t, const void*, void**, size_t*) { return ZE_RESULT_SUCCESS; }

arcane_tb_l0_ops_t make_ops_table() {
    return arcane_tb_l0_ops_t{
        sizeof(arcane_tb_l0_ops_t), m_module_create, m_module_destroy, m_kernel_create, m_kernel_destroy,
        m_kernel_props, m_group_size, m_set_arg, m_queue_props, m_list_ctx, m_list_dev, m_list_ord, m_launch,
        m_ev_pool, m_pool_ctx, m_mem_props, m_mem_range};
}

void test_vtable_prefix_extensible() {
    const std::vector<uint8_t> z = make_elf(full_ze_info(kRmsKind));
    int dummy_ctx = 0, dummy_dev = 0;
    const auto context = reinterpret_cast<ze_context_handle_t>(&dummy_ctx);
    const auto device = reinterpret_cast<ze_device_handle_t>(&dummy_dev);
    arcane_tb_l0_ops_t base = make_ops_table();

    arcane_tb_module_t* m = nullptr;
    CHECK(arcane_tb_module_create(&base, context, device, z.data(), z.size(), &m) == ARCANE_TB_OK);
    CHECK(m != nullptr);
    CHECK(arcane_tb_module_destroy(m) == ARCANE_TB_OK);

    // Future appended fields after the known prefix: accepted and never touched by the library.
    struct ExtendedOps {
        arcane_tb_l0_ops_t base;
        uint64_t future_fn_or_field0;
        uint64_t future_fn_or_field1;
    } ext{};
    static_assert(sizeof(ExtendedOps) > sizeof(arcane_tb_l0_ops_t));
    std::memcpy(&ext.base, &base, sizeof base);
    ext.base.struct_size = sizeof(ExtendedOps);
    ext.future_fn_or_field0 = 0xdeadbeefdeadbeefull;
    ext.future_fn_or_field1 = 0xffffffffffffffffull;
    m = nullptr;
    CHECK(arcane_tb_module_create(&ext.base, context, device, z.data(), z.size(), &m) == ARCANE_TB_OK);
    CHECK(m != nullptr);
    CHECK(arcane_tb_module_destroy(m) == ARCANE_TB_OK);

    // Also accept struct_size slightly larger than sizeof by one byte.
    ext.base.struct_size = sizeof(arcane_tb_l0_ops_t) + 1;
    m = nullptr;
    CHECK(arcane_tb_module_create(&ext.base, context, device, z.data(), z.size(), &m) == ARCANE_TB_OK);
    CHECK(arcane_tb_module_destroy(m) == ARCANE_TB_OK);

    // Smaller struct_size rejected cleanly (ABI_MISMATCH), *out_module == NULL.
    for (const size_t small_size :
         {size_t{0}, sizeof(size_t), sizeof(arcane_tb_l0_ops_t) - 1, sizeof(arcane_tb_l0_ops_t) - sizeof(void*)}) {
        arcane_tb_l0_ops_t small = base;
        small.struct_size = small_size;
        m = nullptr;
        CHECK(arcane_tb_module_create(&small, context, device, z.data(), z.size(), &m) ==
              ARCANE_TB_ERR_ABI_MISMATCH);
        CHECK(m == nullptr);
    }

    // Null required function pointers still rejected with INVALID_ARG even when struct_size is large enough.
    {
        ExtendedOps broken = ext;
        broken.base.struct_size = sizeof(ExtendedOps);
        broken.base.zeMemGetAddressRange = nullptr;
        m = nullptr;
        CHECK(arcane_tb_module_create(&broken.base, context, device, z.data(), z.size(), &m) ==
              ARCANE_TB_ERR_INVALID_ARG);
        CHECK(m == nullptr);
    }
}

}  // namespace

int main() {
    test_xetile16_scratch_and_overlap();
    test_extended_elf();
    test_strict_abi_fields();
    test_vtable_prefix_extensible();
    std::printf("test_ikc_phase0a_cpp_negatives: checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
