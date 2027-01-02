#!/usr/bin/env python3
"""CPU-only tests for R6 (a)-(f), M2 LCO rejection and qwen35 aliases.

Runs Python unittest checks plus host-only g++ harnesses that exercise the real
GGUFFile reader, GGUFTokenizer chat formatting, ModelGraphBase::supports_host_cache,
and the exact b70_engine.cpp policy snippets. Never invokes SYCL/icpx/ocloc/build.sh.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ARCANE = Path(__file__).resolve().parents[1]
ROOT = ARCANE.parent
sys.path.insert(0, str(ARCANE / "serve"))
sys.path.insert(0, str(ARCANE / "tests"))

import universal_server as srv  # noqa: E402
from arcane_include import include_flags  # noqa: E402

LCO_MSG = (
    "Unsupported LCO expert-major packed GGUF format (les.moe.layout=moe.expert_major_packed_v1 / "
    "*.moe_exps_packed.weight); use standard GGUF quantizations."
)


def _str_kv(key: str, value: str) -> bytes:
    kb, vb = key.encode("utf-8"), value.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb


def _u32_kv(key: str, value: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 4) + struct.pack("<I", value)


def _u32_arr_kv(key: str, values: list[int]) -> bytes:
    kb = key.encode("utf-8")
    payload = struct.pack("<IQ", 4, len(values)) + b"".join(struct.pack("<I", int(v)) for v in values)
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 9) + payload


def _str_arr_kv(key: str, values: list[str]) -> bytes:
    kb = key.encode("utf-8")
    parts = []
    for v in values:
        vb = v.encode("utf-8")
        parts.append(struct.pack("<Q", len(vb)) + vb)
    payload = struct.pack("<IQ", 8, len(values)) + b"".join(parts)
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 9) + payload


def write_gguf_v3(
    path: Path,
    *,
    arch: str = "qwen35",
    meta: dict[str, object] | None = None,
    tensors: list[tuple[str, int, int, int]] | None = None,
    pad_weights: int = 4096,
    chat_template: str | None = None,
    with_tokens: bool = False,
) -> Path:
    """Write a small GGUF v3 file. Tensor tuples are (name, type_id, ne0, ne1)."""
    kv_map: dict[str, bytes] = {}

    def put_str(k: str, v: str) -> None:
        kv_map[k] = _str_kv(k, v)

    def put_u32(k: str, v: int) -> None:
        kv_map[k] = _u32_kv(k, v)

    put_str("general.architecture", arch)
    put_u32(f"{arch}.block_count", 6)
    put_u32(f"{arch}.context_length", 8192)
    put_u32(f"{arch}.embedding_length", 1024)
    put_u32(f"{arch}.attention.head_count", 8)
    put_u32(f"{arch}.attention.head_count_kv", 2)
    put_u32(f"{arch}.attention.key_length", 128)
    put_u32(f"{arch}.attention.value_length", 128)
    put_u32(f"{arch}.full_attention_interval", 2)
    if chat_template is not None:
        put_str("tokenizer.chat_template", chat_template)
    if with_tokens:
        toks = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "hello"]
        kv_map["tokenizer.ggml.tokens"] = _str_arr_kv("tokenizer.ggml.tokens", toks)
        kv_map["tokenizer.ggml.token_type"] = _u32_arr_kv("tokenizer.ggml.token_type", [2, 3, 3, 3, 3, 3, 3, 1])
        put_u32("tokenizer.ggml.bos_token_id", 1)
        put_u32("tokenizer.ggml.eos_token_id", 2)
    for k, v in (meta or {}).items():
        if isinstance(v, str):
            put_str(k, v)
        elif isinstance(v, int):
            put_u32(k, v)
        elif isinstance(v, list):
            kv_map[k] = _u32_arr_kv(k, v)
        else:
            raise TypeError(f"unsupported GGUF meta value for {k}: {type(v)}")
    kvs = list(kv_map.values())

    tlist = list(tensors or [])
    tbytes = bytearray()
    tinfos = bytearray()
    for name, type_id, ne0, ne1 in tlist:
        nb = name.encode("utf-8")
        tinfos.extend(struct.pack("<Q", len(nb)) + nb)
        tinfos.extend(struct.pack("<IQQIQ", 2, ne0, ne1, type_id, 0))
        # F32 (type 0) needs ne0*ne1*4 bytes; I8/type-24 LCO tensors throw before size validation.
        nbytes = max(128, ne0 * ne1 * (4 if type_id == 0 else 1))
        tbytes.extend(b"\x00" * nbytes)

    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tlist), len(kvs)))
    header.extend(b"".join(kvs))
    header.extend(tinfos)
    align = 32
    aligned_len = (len(header) + align - 1) // align * align
    header.extend(b"\x00" * (aligned_len - len(header)))
    header.extend(tbytes)
    if len(header) < pad_weights:
        header.extend(b"\x00" * (pad_weights - len(header)))
    path.write_bytes(header)
    return path


def _extract(src: str, start: str, end_marker: str = "\n}\n") -> str:
    i = src.index(start)
    j = src.index(end_marker, i) + len(end_marker)
    return src[i:j]


def guard_probe_source(engine_src: str, *, dynamic_packs: bool, strong_hook: bool) -> str:
    guard_fn = _extract(engine_src, "static bool check_capped_vram_min_kv_for_engine(const b70::UniversalEngine& eng)")
    weak_decl = ""
    if dynamic_packs:
        w0 = engine_src.index("#if defined(ARCANE_DYNAMIC_PACKS) && defined(__GNUC__) && !defined(_WIN32)")
        w1 = engine_src.index("#endif", w0) + len("#endif")
        weak_decl = engine_src[w0:w1]
    strong_def = ""
    if strong_hook:
        strong_def = """
namespace b70 {
bool check_capped_vram_min_kv(const ModelConfig&, const std::vector<int>&, bool, bool, const std::vector<size_t>&) {
    return true;
}
}  // namespace b70
"""
    dyn_define = "#define ARCANE_DYNAMIC_PACKS 1\n" if dynamic_packs else ""
    return f"""
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
{dyn_define}namespace b70 {{
struct ModelConfig {{}};
struct GraphStub {{ size_t min_uncommitted_kv_bytes_per_rank(size_t = 0) const {{ return 0; }} }};
struct UniversalEngine {{
    ModelConfig cfg;
    std::vector<int> cards;
    bool q8_kv = false;
    bool fp4_kv = false;
    GraphStub* graph = nullptr;
}};
}}
{weak_decl}
{strong_def}
{guard_fn}
int main(int argc, char** argv) {{
    (void)argc; (void)argv;
    b70::UniversalEngine eng;
    return check_capped_vram_min_kv_for_engine(eng) ? 0 : 1;
}}
"""


def kv_math_source(engine_src: str, other_src: str, eng_h_src: str) -> str:
    p0 = other_src.index("constexpr size_t kCappedKvVmmPageBytes")
    p1 = other_src.index("\n} // namespace", p0)
    helpers = other_src[p0:p1]

    pat = re.compile(
        r"if \(ctx_limit > cfg\.max_ctx_train\)\s*"
        r"std::fprintf\(stderr, \"\[b70_engine\] WARN: --ctx %d clamped to model context_length=%d\\n\",\s*"
        r"ctx_limit, cfg\.max_ctx_train\);\s*"
        r"max_ctx = std::min\(ctx_limit > 0 \? ctx_limit : 8192, cfg\.max_ctx_train\);"
    )
    matches = list(pat.finditer(eng_h_src))
    assert len(matches) == 3, f"expected 3 engine.hpp ctx clamp sites, got {len(matches)}"
    ctx_fns = []
    for i, m in enumerate(matches):
        ctx_fns.append(
            f"int run_ctx_site_{i}(int ctx_limit, int train) {{\n"
            "    struct Cfg { int max_ctx_train; } cfg{train};\n"
            "    int max_ctx = 0;\n"
            f"{m.group(0)}\n"
            "    return max_ctx;\n}\n"
        )

    s0 = engine_src.index("#if defined(__linux__) && !defined(B70_XE_LPG)\n    // R3 --ple-vram:")
    s1 = engine_src.index("    // Wave-8E mode <-> KV resolution.", s0)
    sysman_block = engine_src[s0:s1]

    return r'''
#define B70_SHARED_HOST_ONLY
#define B70_GGUF_METADATA_ONLY
#include "gguf.hpp"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace b70 {
bool qwen4_ple_vram_requested() { return false; }
namespace {
''' + helpers + r'''
}
}
using namespace b70;

''' + "\n".join(ctx_fns) + r'''
static int run_min_kv(const char* arch, int n_layers, int n_embd, int n_kvh, int hd, bool q8_kv, int cards_n) {
    b70::ModelConfig cfg;
    cfg.arch = arch;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.n_kv_heads = n_kvh;
    cfg.head_dim = hd;
    return int(capped_kv_min_uncommitted_per_rank(
        cfg, q8_kv, q8_kv ? 1.0625L : 2.0L, static_cast<size_t>(cards_n)) / (1ULL << 20));
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    constexpr size_t MiB = size_t{1} << 20;
    constexpr size_t Page = size_t{2} << 20;

    if (mode == "ctx") {
        const int ctx_limit = std::atoi(argv[2]);
        const int train = std::atoi(argv[3]);
        int m0 = run_ctx_site_0(ctx_limit, train);
        int m1 = run_ctx_site_1(ctx_limit, train);
        int m2 = run_ctx_site_2(ctx_limit, train);
        std::cout << m0 << "," << m1 << "," << m2 << "\n";
        return 0;
    }
    if (mode == "sysman") {
        std::string ple_vram_mode;
        unsetenv("ZES_ENABLE_SYSMAN");
''' + sysman_block + r'''
        const char* v = std::getenv("ZES_ENABLE_SYSMAN");
        std::cout << (v ? v : "<unset>") << "\n";
        return 0;
    }
    if (mode == "math") {
        // Page rounding & saturation.
        if (capped_kv_page_round_2mib(1) != Page) return 1;
        if (capped_kv_page_round_2mib(Page) != Page) return 2;
        if (capped_kv_page_round_2mib(Page + 1) != 2 * Page) return 3;
        if (capped_kv_page_round_2mib(std::numeric_limits<size_t>::max()) !=
            std::numeric_limits<size_t>::max()) return 4;

        // Eager static KV: min uncommitted == 1 byte (only *headroom > 0 required, never subtract kv256).
        b70::ModelConfig llama;
        llama.arch = "llama";
        if (capped_kv_is_vmm_lazy(llama, false, 1)) return 5;
        if (capped_kv_min_uncommitted_per_rank(llama, false, 2.0L, 1) != 1) return 6;

        // Qwen35 27B VMM: only FP16 KV, <=2 cards, n_embd == 5120.
        b70::ModelConfig q35;
        q35.arch = "qwen35"; q35.n_layers = 64; q35.n_embd = 5120;
        q35.n_kv_heads = 4; q35.head_dim = 256; q35.full_attn_interval = 4;
        if (!capped_kv_is_vmm_lazy(q35, false, 1)) return 7;
        if (capped_kv_is_vmm_lazy(q35, true, 1)) return 8;             // q8_kv -> eager
        if (capped_kv_is_vmm_lazy(q35, false, 4)) return 9;            // TP4 -> eager
        q35.n_embd = 4096;
        if (capped_kv_is_vmm_lazy(q35, false, 1)) return 11;           // 9B -> eager
        q35.n_embd = 5120;
        // 16 full-attn layers * 2 K/V planes * round_up_2MiB(0.5 MiB) = 64 MiB on TP1 and TP2.
        if (run_min_kv("qwen35", 64, 5120, 4, 256, false, 1) != 64) return 12;
        if (run_min_kv("qwen35", 64, 5120, 4, 256, false, 2) != 64) return 13;
        q35.full_attn_interval = 3;   // 21 full-attn layers * 2 planes * 2 MiB = 84 MiB
        const size_t odd_q35 = capped_kv_min_uncommitted_per_rank(q35, false, 2.0L, 1);
        if (odd_q35 != 84 * MiB || odd_q35 % Page != 0 || odd_q35 < 8 * MiB) return 14;

        // Aliases minicpmo5_5 / zyxt follow the qwen35 27B rule.
        if (run_min_kv("minicpmo5_5", 64, 5120, 4, 256, false, 1) != 64) return 15;
        if (run_min_kv("zyxt", 64, 5120, 4, 256, false, 1) != 64) return 16;
        b70::ModelConfig alias_cfg;
        alias_cfg.arch = "minicpmo5_5"; alias_cfg.n_embd = 5120;
        if (capped_kv_min_uncommitted_per_rank(alias_cfg, true, 1.0625L, 1) != 1) return 17;

        // Gemma4: only non-SWA global layers are budgeted (each K/V plane rounded separately to 2 MiB, min 8 MiB floor).
        b70::ModelConfig g4;
        g4.arch = "gemma4"; g4.n_layers = 12; g4.n_kv_heads = 4; g4.head_dim = 512;
        g4.layer_is_swa = std::vector<bool>{true, true, true, true, true, false,
                                           true, true, true, true, true, false};
        g4.layer_kv_heads = std::vector<int>{4,4,4,4,4,1, 4,4,4,4,4,1};
        if (!capped_kv_is_vmm_lazy(g4, true, 1)) return 18;
        // 2 global layers * 2 planes * round_up_2MiB(0.5 MiB) = 8 MiB.
        if (capped_kv_min_uncommitted_per_rank(g4, false, 2.0L, 1) != 8 * MiB) return 19;
        g4.layer_is_swa = std::vector<bool>{true, false, true, false, true, false,
                                           true, false, true, false, true, false};   // 6 global layers
        g4.layer_kv_heads.assign(12, 3);   // 6 global * 2 planes * round_up_2MiB(0.75 MiB) = 24 MiB
        if (capped_kv_min_uncommitted_per_rank(g4, false, 2.0L, 1) != 24 * MiB) return 20;

        // DeepSeek41 / Muse: VMM-lazy, >= 8 MiB and 2 MiB page multiple.
        for (const char* arch : {"deepseek41", "muse-glimmer"}) {
            b70::ModelConfig m;
            m.arch = arch; m.n_layers = 40; m.n_kv_heads = 8; m.head_dim = 128;
            const size_t min_kv = capped_kv_min_uncommitted_per_rank(m, false, 2.0L, 4);
            if (!capped_kv_is_vmm_lazy(m, false, 4) || min_kv < 8 * MiB || min_kv % Page != 0) return 21;
        }
        std::printf("KV_MATH_OK\n");
        return 0;
    }
    return 99;
}
'''


TU1_SOURCE = r'''
#define B70_SHARED_HOST_ONLY
#define B70_GGUF_METADATA_ONLY
#define ARCANE_DYNAMIC_PACKS
#define ARCANE_PACK_ABI_ID "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
#include "gguf.hpp"
#include "tokenizer.hpp"
#include "models/model_graph.hpp"
#include "src/pack_registry.hpp"

#include <iostream>
#include <sstream>

static_assert(arcane::family_for_arch("qwen35") == arcane::Family::qwen35);
static_assert(arcane::family_for_arch("qwen35moe") == arcane::Family::qwen35);
static_assert(arcane::family_for_arch("minicpmo5_5") == arcane::Family::qwen35);
static_assert(arcane::family_for_arch("zyxt") == arcane::Family::qwen35);
static_assert(b70::is_qwen35_family_arch("minicpmo5_5"));
static_assert(b70::is_qwen35_family_arch("zyxt"));
static_assert(!b70::is_qwen35_family_arch("qwen3"));

namespace {
struct BaseStub : b70::ModelGraphBase {
    void reset() override {}
    int32_t forward_chunk(const int32_t*, int, bool) override { return 0; }
    int current_pos() const override { return 0; }
    size_t total_vram_bytes() const override { return 0; }
};
struct OverrideStub : BaseStub {
    int supports_host_cache() const override { return 1; }
};
struct ZeroStub : BaseStub {
    int supports_host_cache() const override { return 0; }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 99;
    const std::string mode = argv[1];
    try {
        if (mode == "vtable") {
            BaseStub b;
            OverrideStub o;
            ZeroStub z;
            b70::ModelGraphBase* pb = &b;
            b70::ModelGraphBase* po = &o;
            b70::ModelGraphBase* pz = &z;
            std::cout << "base=" << pb->supports_host_cache()
                      << " override=" << po->supports_host_cache()
                      << " zero=" << pz->supports_host_cache() << "\n";
            return 0;
        }
        if (mode == "inspect" && argc >= 3) {
            b70::GGUFFile g(argv[2]);
            std::ostringstream rec;
            for (size_t i = 0; i < g.cfg.layer_is_recurrent.size(); ++i) {
                if (i) rec << ',';
                rec << (g.cfg.layer_is_recurrent[i] ? 1 : 0);
            }
            std::cout << "arch=" << g.cfg.arch << "\n"
                      << "n_layers=" << g.cfg.n_layers << "\n"
                      << "n_embd=" << g.cfg.n_embd << "\n"
                      << "ctx=" << g.cfg.max_ctx_train << "\n"
                      << "rope_neox=" << (g.cfg.rope_neox ? 1 : 0) << "\n"
                      << "nextn=" << g.cfg.nextn_predict_layers << "\n"
                      << "interval=" << g.cfg.full_attn_interval << "\n"
                      << "rec=" << rec.str() << "\n"
                      << "orig_block=" << (g.meta_i.count(g.cfg.arch + ".block_count") ? 1 : 0) << "\n";
            return 0;
        }
        if (mode == "chat" && argc >= 4) {
            auto tok = b70::GGUFTokenizer::from_gguf(argv[2]);
            const bool think = std::string(argv[3]) == "1";
            std::cout << tok.format_chat({{"user", "hello"}}, think) << "\n";
            return 0;
        }
        return 98;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
'''


def tu2_source(engine_src: str, factories_src: str) -> str:
    headroom_fn = _extract(factories_src, "inline std::optional<size_t> capped_vram_kv_headroom_bytes(")
    hc_fn = _extract(engine_src, "static bool serve_host_cache_active(const b70::UniversalEngine& eng)")
    kv_start = engine_src.index("    if (kv_explicit) {\n        if ((q8_kv || fp4_kv) && !mode_explicit) {")
    q_pos = engine_src.index("q8_kv = (quality != b70::QualityMode::Lossless);", kv_start)
    kv_block = engine_src[kv_start:engine_src.index("\n    }", q_pos) + len("\n    }")]
    notice_fn = _extract(engine_src, "    if (kv_auto_balanced_notice) {", end_marker="\n    }\n")
    notice_block = notice_fn.strip()
    guard_start = engine_src.index(
        "    if (kv_explicit && q8_kv && mode_explicit && mode_requested == b70::QualityMode::Lossless) {")
    guard_block = engine_src[guard_start:engine_src.index("\n    }", guard_start) + len("\n    }")]
    return fr'''
#define B70_SHARED_HOST_ONLY
#include "device.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

static bool g_hc_env = false;
namespace b70 {{
enum class QualityMode {{ Lossless = 0, Balanced = 1, Speed = 2 }};
struct HostCacheEnvConfig {{ bool enabled; }};
inline HostCacheEnvConfig parse_host_cache_env(int, bool) {{ return {{g_hc_env}}; }}
struct MockGraph {{
    virtual ~MockGraph() = default;
    virtual int supports_host_cache() const {{ return -1; }}
    virtual bool supports_host_prefill() const {{ return false; }}
}};
struct UniversalEngine {{
    std::unique_ptr<MockGraph> graph;
    int wide_slots = 1;
}};
}}  // namespace b70

{headroom_fn}

{hc_fn}

namespace {{
struct FakeGraph : b70::MockGraph {{
    int hc;
    bool hp;
    FakeGraph(int h, bool p) : hc(h), hp(p) {{}}
    int supports_host_cache() const override {{ return hc; }}
    bool supports_host_prefill() const override {{ return hp; }}
}};

int run_kv_mode(bool kv_explicit, bool q8_kv, bool fp4_kv, bool mode_explicit, b70::QualityMode quality,
                bool is_inkling) {{
    const b70::QualityMode mode_requested = quality;
    bool kv_auto_balanced_notice = false;
{kv_block}
    if (!is_inkling) {{
{notice_block}
    }}
{guard_block}
    return static_cast<int>(quality);
}}
}}  // namespace

int main(int argc, char** argv) {{
    if (argc >= 2 && std::string(argv[1]) == "kv_mode" && argc == 8) {{
        return run_kv_mode(std::atoi(argv[2]) != 0, std::atoi(argv[3]) != 0, std::atoi(argv[4]) != 0,
                           std::atoi(argv[5]) != 0, static_cast<b70::QualityMode>(std::atoi(argv[6])),
                           std::atoi(argv[7]) != 0);
    }}
    constexpr size_t MiB = size_t{{1}} << 20;
    const size_t hw = 32640 * MiB;
    // Capped 3584 MiB with 512 MiB reserve -> vram_limit 3072 MiB, vmm_reserve 29568 MiB.
    auto tight = capped_vram_kv_headroom_bytes(hw, 17000 * MiB, 3584, 512 * MiB);
    auto roomy = capped_vram_kv_headroom_bytes(hw, 30500 * MiB, 3584, 512 * MiB);
    auto no_cap = capped_vram_kv_headroom_bytes(hw, 30500 * MiB, 0, 512 * MiB);
    auto big_cap = capped_vram_kv_headroom_bytes(hw, 30500 * MiB, 65536, 512 * MiB);
    auto over_res = capped_vram_kv_headroom_bytes(hw, 30500 * MiB, 512, 512 * MiB);
    if (!tight.has_value() || !roomy.has_value() || !over_res.has_value()) return 1;
    if (*tight != 0 || *roomy != 932 * MiB || *over_res != 0) return 2;
    // cap_mib == 0 and cap >= hw return nullopt (optional disengaged).
    if (no_cap.has_value() || big_cap.has_value()) return 3;

    b70::UniversalEngine eng;
    // Unknown (-1) falls back to supports_host_prefill() && parse_host_cache_env(...).enabled.
    eng.wide_slots = 2;
    g_hc_env = true;
    eng.graph = std::make_unique<FakeGraph>(-1, true);
    if (!serve_host_cache_active(eng)) return 4;    // unknown + prefill + env on -> host_cache=1
    eng.graph = std::make_unique<FakeGraph>(-1, false);
    if (serve_host_cache_active(eng)) return 5;     // unknown + no prefill -> host_cache=0
    eng.graph = std::make_unique<FakeGraph>(-1, true);
    g_hc_env = false;
    if (serve_host_cache_active(eng)) return 8;     // unknown + env off -> host_cache=0
    // Explicit 1 / 0 overrides win over prefill support and HPC env.
    eng.graph = std::make_unique<FakeGraph>(1, false);
    if (!serve_host_cache_active(eng)) return 9;    // override 1 wins over env off / prefill false
    g_hc_env = true;
    eng.graph = std::make_unique<FakeGraph>(0, true);
    if (serve_host_cache_active(eng)) return 10;    // override 0 wins over env on / prefill true
    eng.graph.reset();
    if (serve_host_cache_active(eng)) return 6;
    eng.wide_slots = 1;
    eng.graph = std::make_unique<FakeGraph>(1, true);
    if (!serve_host_cache_active(eng)) return 7;
    std::printf("SELF_OK\n");
    return 0;
}}
'''


class R6CliServerM2CpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_obj = tempfile.TemporaryDirectory(prefix="r6_m2_cpu_")
        cls.addClassCleanup(cls.tmp_obj.cleanup)
        cls.tmp = Path(cls.tmp_obj.name)
        cls.engine_src = (ARCANE / "tools/b70_engine.cpp").read_text(encoding="utf-8")
        cls.factories_src = (ARCANE / "src/models/model_factories.hpp").read_text(encoding="utf-8")
        cls.other_tu_src = (ARCANE / "src/models/other_models_tu.cpp").read_text(encoding="utf-8")

        inc = include_flags()
        cls.tu1 = cls.tmp / "m2_probe"
        cls._compile(cls.tu1, TU1_SOURCE, [
            "-I" + str(ARCANE), "-I" + str(ARCANE / "src"), *inc, "-ldl",
        ])
        cls.tu2 = cls.tmp / "engine_policy_probe"
        cls._compile(cls.tu2, tu2_source(cls.engine_src, cls.factories_src), [
            "-I" + str(ARCANE / "include/runtime"),
        ])
        cls.tu_guard_dyn = cls.tmp / "cap_guard_dyn"
        cls._compile(cls.tu_guard_dyn, guard_probe_source(cls.engine_src, dynamic_packs=True, strong_hook=False), [])
        cls.tu_guard_dyn_hook = cls.tmp / "cap_guard_dyn_hook"
        cls._compile(
            cls.tu_guard_dyn_hook,
            guard_probe_source(cls.engine_src, dynamic_packs=True, strong_hook=True),
            [],
        )
        cls.tu_guard_static = cls.tmp / "cap_guard_static"
        cls._compile(
            cls.tu_guard_static,
            guard_probe_source(cls.engine_src, dynamic_packs=False, strong_hook=True),
            [],
        )
        cls.tu_kv_math = cls.tmp / "kv_math_probe"
        cls._compile(
            cls.tu_kv_math,
            kv_math_source(
                cls.engine_src,
                cls.other_tu_src,
                (ARCANE / "src/engine.hpp").read_text(encoding="utf-8"),
            ),
            ["-I" + str(ARCANE), "-I" + str(ARCANE / "src"), *inc, "-ldl"],
        )

    @staticmethod
    def _compile(out: Path, source: str, extra: list[str]) -> None:
        proc = subprocess.run(
            ["g++", "-std=c++20", "-O1", "-Wall", "-Wextra", *extra,
             "-x", "c++", "-", "-o", str(out), "-pthread"],
            input=source, text=True, capture_output=True, timeout=90,
        )
        if proc.returncode != 0:
            raise AssertionError(f"g++ failed for {out.name} (rc={proc.returncode}):\n{proc.stderr[-6000:]}")

    # --- R6 (a) & (f): VRAM estimator native ring and B70_MEM_RESERVE_MB -----------------------------------
    def _gemma4_meta_gguf(self, name: str = "g4.gguf") -> Path:
        return write_gguf_v3(
            self.tmp / name,
            arch="gemma4",
            meta={
                "gemma4.block_count": 12,
                "gemma4.embedding_length": 2048,
                "gemma4.attention.head_count": 8,
                "gemma4.attention.head_count_kv": 4,
                "gemma4.attention.key_length": 256,
                "gemma4.attention.value_length": 256,
                "gemma4.attention.key_length_swa": 256,
                "gemma4.attention.value_length_swa": 256,
                "gemma4.attention.sliding_window": 1024,
                "gemma4.attention.sliding_window_pattern": [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0],
            },
            tensors=[("token_embd.weight", 0, 32, 4)],
            pad_weights=65536,
        )

    def test_native_ring_w_plus_256_all_slots_tp1(self):
        gguf = self._gemma4_meta_gguf()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("B70_MEM_RESERVE_MB", None)
            os.environ.pop("INK_MEM_RESERVE_MB", None)
            est = srv.estimate_model_vram_budget(gguf, ctx=8192, slots=4, kv="f16", tp=1, swa_ring=True)
            self.assertIsNotNone(est)
            assert est is not None
            # 12 layers, default pattern: 10 SWA (kvh=4, kd+vd=512) + 2 global.
            row_bytes = 4 * 512 * 2
            expected_kv = (10 * 4 * (1024 + 256) * row_bytes + 2 * 4 * 8192 * row_bytes) / (1024 ** 3)
            self.assertEqual(est["swa_ring_rows_per_slot"], 1024 + 256)  # NOT 2*next_pow2 (4096)
            self.assertAlmostEqual(est["kv_gib"], round(expected_kv, 3), places=6)

            single = srv.estimate_model_vram_budget(gguf, ctx=8192, slots=1, kv="f16", tp=1, swa_ring=True)
            assert single is not None
            self.assertEqual(single["swa_ring_rows_per_slot"], 1280)  # never Muse's 2*2048=4096

            tp2 = srv.estimate_model_vram_budget(gguf, ctx=8192, slots=4, kv="f16", tp=2, swa_ring=True)
            assert tp2 is not None
            self.assertEqual(tp2["swa_ring_rows_per_slot"], 0)  # native ring is tp == 1 only

            off = srv.estimate_model_vram_budget(gguf, ctx=8192, slots=4, kv="f16", tp=1, swa_ring=False)
            assert off is not None
            self.assertEqual(off["swa_ring_rows_per_slot"], 0)

    def test_muse_mirrored_formula_stays_muse_only(self):
        muse = write_gguf_v3(
            self.tmp / "muse.gguf",
            arch="muse-glimmer",
            meta={
                "muse-glimmer.attention.head_count": 8,
                "muse-glimmer.attention.head_count_kv": 4,
                "muse-glimmer.attention.key_length": 128,
                "muse-glimmer.attention.value_length": 128,
                "muse-glimmer.attention.sliding_window": 1024,
                "muse-glimmer.attention.sliding_window_pattern": [1, 1, 1, 0, 1, 1],
            },
            tensors=[("t", 0, 32, 4)],
            pad_weights=65536,
        )
        m1 = srv.estimate_model_vram_budget(muse, ctx=8192, slots=1, kv="f16", tp=1, swa_ring=True)
        m4 = srv.estimate_model_vram_budget(muse, ctx=8192, slots=4, kv="f16", tp=1, swa_ring=True)
        assert m1 is not None and m4 is not None
        self.assertEqual(m1["swa_ring_rows_per_slot"], 2 * 2048)  # 2 * next_pow2(1280) = 4096
        self.assertEqual(m4["swa_ring_rows_per_slot"], 0)

    def test_mem_reserve_in_required_and_headroom(self):
        gguf = self._gemma4_meta_gguf("g4_reserve.gguf")
        env = {"B70_MEM_RESERVE_MB": "1024"}
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("INK_MEM_RESERVE_MB", None)
            est1 = srv.estimate_model_vram_budget(gguf, ctx=8192, slots=2, kv="f16", tp=1, swa_ring=True)
        clean_env = {k: v for k, v in os.environ.items() if k not in ("B70_MEM_RESERVE_MB", "INK_MEM_RESERVE_MB")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            est0 = srv.estimate_model_vram_budget(gguf, ctx=8192, slots=2, kv="f16", tp=1, swa_ring=True)
        assert est1 is not None and est0 is not None
        self.assertEqual(est1["mem_reserve_gib"], 1.0)
        self.assertEqual(est0["mem_reserve_gib"], 0.5)
        self.assertAlmostEqual(est1["required_per_card_gib"] - est0["required_per_card_gib"], 0.5, places=2)

        budget = est1["required_per_card_gib"]
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("INK_MEM_RESERVE_MB", None)
            ok = srv.check_vram_budget(
                gguf, ctx=8192, slots=2, kv="f16", tp=1, swa_ring=True, vram_budget_gib=budget)
            self.assertIsNotNone(ok)
            with self.assertRaises(srv.VramBudgetExceededError) as cm:
                srv.check_vram_budget(
                    gguf, ctx=8192, slots=2, kv="f16", tp=1, swa_ring=True, vram_budget_gib=budget - 0.05)
            self.assertIn("reserve=1.00 GiB", str(cm.exception))
            self.assertLess(cm.exception.estimate["max_fitting_slots"], 2)

    def test_engine_worker_default_ring_flag_for_gemma4(self):
        g4 = self._gemma4_meta_gguf("g4_worker.gguf")
        q35 = write_gguf_v3(self.tmp / "q35_worker.gguf", arch="qwen35", tensors=[("t", 0, 32, 4)])
        base_env = {k: v for k, v in os.environ.items()
                    if k not in ("B70_GEMMA4_SWA_KV_RING", "B70_VRAM_CAP_MIB", "B70_VRAM_BUDGET_MIB")}
        for model, override, want in (
            (g4, {}, True),
            (g4, {"B70_GEMMA4_SWA_KV_RING": "0"}, False),
            (q35, {}, False),
        ):
            env = {**base_env, "B70_VRAM_BUDGET_MIB": "4096", **override}
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch.object(srv, "check_vram_budget", wraps=srv.check_vram_budget) as chk:
                    with mock.patch.object(srv.subprocess, "Popen", side_effect=RuntimeError("stop-after-preflight")):
                        with self.assertRaisesRegex(RuntimeError, "stop-after-preflight"):
                            srv.EngineWorker(
                                engine_bin="fake_b70_engine", gguf=str(model), card=0, cards="",
                                ctx=4096, kv="f16", slots=4, on_card="", env_override={})
                    self.assertEqual(chk.call_count, 1)
                    self.assertEqual(chk.call_args.kwargs["swa_ring"], want)

    # --- R6 (b): B70_VRAM_CAP_MIB load-time min-KV guard ---------------------------------------------------
    def test_vram_cap_min_kv_guard_arithmetic_and_wiring(self):
        proc = subprocess.run([str(self.tu2)], capture_output=True, text=True, timeout=5)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("SELF_OK", proc.stdout)

        src = self.engine_src
        self.assertNotIn("device.hpp", src)
        self.assertNotIn("sycl::", src)
        self.assertNotIn("runtime/device.hpp", src)
        other = self.other_tu_src
        self.assertIn("if (!raw || !*raw) return true;   // normal non-capped loads are untouched", other)
        self.assertIn("capped vram_limit=", other)
        self.assertIn("[b70_engine] FATAL: card %d has an active B70_VRAM_CAP_MIB cap", other)
        self.assertIn("ext_intel_free_memory", other)
        for bpe in ("0.5625L", "1.0625L", "2.0L"):
            self.assertIn(bpe, other)
        guard_pos = src.rindex("if (!check_capped_vram_min_kv_for_engine(eng)) {")
        run_pos = src.rindex("return run_loaded(eng, tok.get());")
        self.assertLess(guard_pos, run_pos, "load-time guard must run before run_loaded emits @@READY")
        self.assertIn("return 1;", src[guard_pos:run_pos])
        self.assertIn("return b70::check_capped_vram_min_kv(eng.cfg, eng.cards, eng.q8_kv, eng.fp4_kv, min_uncommitted);", src)
        self.assertIn('setenv("ZES_ENABLE_SYSMAN", "1", 0)', src)

        # P1 #5: weak hook unavailable under dynamic packs fails closed (returns false -> process exit 1).
        w_start = src.index("    if (!b70::check_capped_vram_min_kv) {")
        w_block = src[w_start:src.index("\n    }", w_start) + len("\n    }")]
        self.assertIn("FATAL: B70_VRAM_CAP_MIB load-time check unavailable with dynamic packs", w_block)
        self.assertIn("return false;", w_block)
        self.assertNotIn("return true;", w_block)

        env_cap = {k: v for k, v in os.environ.items() if k != "B70_VRAM_CAP_MIB"}
        env_cap["B70_VRAM_CAP_MIB"] = "4096"
        r_missing = subprocess.run(
            [str(self.tu_guard_dyn)], capture_output=True, text=True, env=env_cap, timeout=5)
        self.assertEqual(r_missing.returncode, 1, r_missing.stderr)
        self.assertIn(
            "[b70_engine] FATAL: B70_VRAM_CAP_MIB load-time check unavailable with dynamic packs; "
            "use static arcane binary or unset B70_VRAM_CAP_MIB",
            r_missing.stderr,
        )
        r_unset = subprocess.run(
            [str(self.tu_guard_dyn)], capture_output=True, text=True,
            env={k: v for k, v in os.environ.items() if k != "B70_VRAM_CAP_MIB"}, timeout=5,
        )
        self.assertEqual(r_unset.returncode, 0, r_unset.stderr)
        for exe in (self.tu_guard_dyn_hook, self.tu_guard_static):
            r_strong = subprocess.run([str(exe)], capture_output=True, text=True, env=env_cap, timeout=5)
            self.assertEqual(r_strong.returncode, 0, r_strong.stderr)

        # P1 #6: per-plane 2 MiB rounding + per-rank exact graph hook (incl. rank-0 drafter bank) + fail-closed.
        self.assertIn("have_graph_exact", other)
        self.assertIn("const bool fits = vmm_lazy ? (*headroom >= min_kv_bytes) : (*headroom > 0);", other)
        self.assertIn("(kCappedKvVmmPageBytes - 1)", other)
        self.assertIn("return false;\n            }", other)
        q35_g = (ARCANE / "src/models/qwen35_kv_growth.hpp").read_text(encoding="utf-8")
        self.assertIn("size_t min_uncommitted_bytes(int rank, int tokens) const", q35_g)
        self.assertIn("if (b.rank != rank || !b.pool || b.slots <= 0) continue;", q35_g)
        self.assertIn("if (b.rank != rank", q35_g)
        g4_src = (ARCANE / "src/models/gemma4_graph.hpp").read_text(encoding="utf-8")
        self.assertIn("size_t min_uncommitted_kv_bytes_per_rank(size_t rank = 0) const override", g4_src)
        self.assertIn("if (wide_dma_guarded_)", g4_src)
        self.assertIn("run_layers(tokens, slots, pos_arr, B, true);", g4_src)
        for p in ("qwen4_graph.hpp", "lfm3_graph.hpp", "inkling2_graph.hpp"):
            txt = (ARCANE / "src/models" / p).read_text(encoding="utf-8")
            self.assertIn("size_t min_uncommitted_kv_bytes_per_rank(size_t rank = 0) const override", txt, p)
        r_math = subprocess.run([str(self.tu_kv_math), "math"], capture_output=True, text=True, timeout=5)
        self.assertEqual(r_math.returncode, 0, f"{r_math.returncode}: {r_math.stderr}")
        self.assertIn("KV_MATH_OK", r_math.stdout)

        # P2: ZES_ENABLE_SYSMAN hoisted before --pci-cards engine_card_bdfs({}) and UniversalEngine construction.
        sysman_cap_pos = src.index("if (const char* cap_env = std::getenv(\"B70_VRAM_CAP_MIB\"); cap_env && *cap_env)")
        ple_sysman_pos = src.index("if (b70::qwen4_ple_vram_requested()) {")
        self.assertLess(ple_sysman_pos, sysman_cap_pos)
        self.assertLess(sysman_cap_pos, src.index("visible_bdfs = b70::engine_card_bdfs({});"))
        self.assertLess(sysman_cap_pos, src.index("b70::UniversalEngine eng("))
        for cap_val, want in (("2048", "1"), ("", "<unset>"), (None, "<unset>")):
            env_s = {k: v for k, v in os.environ.items() if k != "B70_VRAM_CAP_MIB"}
            if cap_val is not None:
                env_s["B70_VRAM_CAP_MIB"] = cap_val
            r_s = subprocess.run(
                [str(self.tu_kv_math), "sysman"], capture_output=True, text=True, env=env_s, timeout=5)
            self.assertEqual(r_s.returncode, 0, r_s.stderr)
            self.assertEqual(r_s.stdout.strip(), want, cap_val)

    def test_engine_ctx_clamp_warn_before_graph_construction(self):
        eng_h = (ARCANE / "src/engine.hpp").read_text(encoding="utf-8")
        needle = "[b70_engine] WARN: --ctx %d clamped to model context_length=%d\\n"
        self.assertEqual(eng_h.count(needle), 3)
        for site in (
            eng_h.index("max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);"),
        ):
            self.assertGreater(site, eng_h.index("WARN: --ctx %d clamped"))
        # Behavior of all 3 extracted sites: warn iff ctx_limit > max_ctx_train; clamp; default 8192.
        r = subprocess.run([str(self.tu_kv_math), "ctx", "16384", "4096"], capture_output=True, text=True, timeout=5)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "4096,4096,4096")
        self.assertEqual(r.stderr, ("[b70_engine] WARN: --ctx 16384 clamped to model context_length=4096\n") * 3)

        r_small = subprocess.run([str(self.tu_kv_math), "ctx", "2048", "4096"], capture_output=True, text=True, timeout=5)
        self.assertEqual(r_small.returncode, 0, r_small.stderr)
        self.assertEqual(r_small.stdout.strip(), "2048,2048,2048")
        self.assertEqual(r_small.stderr, "")

        r_default = subprocess.run([str(self.tu_kv_math), "ctx", "0", "16384"], capture_output=True, text=True, timeout=5)
        self.assertEqual(r_default.returncode, 0, r_default.stderr)
        self.assertEqual(r_default.stdout.strip(), "8192,8192,8192")
        self.assertEqual(r_default.stderr, "")

    # --- R6 (c): Qwen3 --think / --no-think -----------------------------------------------------------------
    def test_qwen3_think_detection_from_gguf_template(self):
        think_tpl = (
            "{% if enable_thinking is defined and enable_thinking %}"
            "<|im_start|>assistant\n<think>\n{% endif %}"
        )
        for arch in ("qwen3", "qwen3moe"):
            gguf = write_gguf_v3(
                self.tmp / f"{arch}_think.gguf", arch=arch, chat_template=think_tpl, with_tokens=True)
            on = subprocess.run([str(self.tu1), "chat", str(gguf), "1"], capture_output=True, text=True, check=True)
            off = subprocess.run([str(self.tu1), "chat", str(gguf), "0"], capture_output=True, text=True, check=True)
            self.assertIn("<think>\n", on.stdout, arch)
            self.assertIn("<think>\n\n</think>", off.stdout, arch)

        # Qwen3 template mentioning enable_thinking without a literal opening tag still honors --think.
        flag_tpl = "{% if enable_thinking %}REASONING_ON{% endif %}<|im_start|>assistant\n"
        gguf_flag = write_gguf_v3(
            self.tmp / "qwen3_flag.gguf", arch="qwen3", chat_template=flag_tpl, with_tokens=True)
        fon = subprocess.run([str(self.tu1), "chat", str(gguf_flag), "1"], capture_output=True, text=True, check=True)
        foff = subprocess.run([str(self.tu1), "chat", str(gguf_flag), "0"], capture_output=True, text=True, check=True)
        self.assertIn("<think>\n", fon.stdout)
        self.assertIn("</think>", foff.stdout)

        # Non-thinking Qwen3-Instruct template must stay untouched.
        plain_tpl = "<|im_start|>{{ role }}\n{{ content }}<|im_end|>\n"
        for arch in ("qwen3", "qwen3moe"):
            gguf_plain = write_gguf_v3(
                self.tmp / f"{arch}_plain.gguf", arch=arch, chat_template=plain_tpl, with_tokens=True)
            for think in ("0", "1"):
                res = subprocess.run(
                    [str(self.tu1), "chat", str(gguf_plain), think], capture_output=True, text=True, check=True)
                self.assertNotIn("<think>", res.stdout, (arch, think))
                self.assertIn("<|im_start|>assistant\n", res.stdout)

        # Non-Qwen3 thinking arches keep their existing unconditional behavior.
        q35 = write_gguf_v3(
            self.tmp / "q35_think.gguf", arch="qwen35", chat_template=plain_tpl, with_tokens=True)
        q35_off = subprocess.run([str(self.tu1), "chat", str(q35), "0"], capture_output=True, text=True, check=True)
        self.assertIn("</think>", q35_off.stdout)

    # --- R6 (d): @@CAP host_cache from graph active HPC -----------------------------------------------------
    def test_host_cache_capability_and_serve_host_cache_active(self):
        proc = subprocess.run([str(self.tu1), "vtable"], capture_output=True, text=True, check=True)
        self.assertEqual(proc.stdout.strip(), "base=-1 override=1 zero=0")

        mg = (ARCANE / "src/models/model_graph.hpp").read_text(encoding="utf-8")
        pos = mg.index("virtual int supports_host_cache() const { return -1; }")
        self.assertLess(pos, mg.index("protected:", mg.index("class ModelGraphBase")))
        self.assertGreater(pos, mg.index("prefill_slots_batch("))

        self.assertIn("if constexpr (requires { eng.graph->supports_host_cache(); })", self.engine_src)
        self.assertIn("const int ov = eng.graph->supports_host_cache();", self.engine_src)
        self.assertIn("if (ov >= 0) return ov != 0;", self.engine_src)

    # --- R6 (e): --kv q8_0 vs --mode ------------------------------------------------------------------------
    def test_kv_mode_notice_and_lossless_fail_closed(self):
        def run(kv_explicit, q8, fp4, mode_exp, quality, is_inkling=0):
            return subprocess.run(
                [str(self.tu2), "kv_mode", str(kv_explicit), str(q8), str(fp4), str(mode_exp), str(quality),
                 str(is_inkling)],
                capture_output=True, text=True, timeout=5,
            )

        # Implicit mode + --kv q8_0 -> auto-balanced with clear stderr NOTICE (quality 1 = Balanced).
        auto = run(1, 1, 0, 0, 0)
        self.assertEqual(auto.returncode, 1, auto.stderr)  # harness returns final quality enum value
        self.assertIn("NOTICE:", auto.stderr)
        self.assertIn("mode=balanced", auto.stderr)
        self.assertIn("auto-selected", auto.stderr)

        # P2: Inkling --kv q8_0 without --mode resolves to Lossless FP16 KV -> must NOT announce Balanced.
        ink = run(1, 1, 0, 0, 0, is_inkling=1)
        self.assertNotIn("NOTICE:", ink.stderr)
        self.assertNotIn("mode=balanced", ink.stderr)
        src = self.engine_src
        ink_pos = src.index("if (is_inkling2_arch(detected_arch)) {")
        notice_pos = src.index("    if (kv_auto_balanced_notice) {")
        guard_pos = src.index(
            "    if (kv_explicit && q8_kv && mode_explicit && mode_requested == b70::QualityMode::Lossless) {")
        self.assertLess(ink_pos, notice_pos)
        self.assertLess(notice_pos, guard_pos)
        self.assertIn("WARN: --kv q8_0 ignored (FP16 KV); Inkling-2 requires wide decoding", src[ink_pos:notice_pos])

        # Explicit --mode lossless (0) + --kv q8_0 -> process returns 2 from the extracted guard.
        # Patch guard return 2 is literal `return 2` from production; harness returns quality only if guard passes,
        # so here run_kv_mode itself returns 2 (same numeric as exit code).
        bad = run(1, 1, 0, 1, 0)
        self.assertEqual(bad.returncode, 2, bad.stderr)
        self.assertIn("ERROR: --mode lossless", bad.stderr)
        self.assertIn("--kv q8_0", bad.stderr)
        self.assertNotIn("running --mode balanced", bad.stderr)

        # Explicit --mode balanced + --kv q8_0 stays balanced (no error, no NOTICE needed).
        ok = run(1, 1, 0, 1, 1)
        self.assertEqual(ok.returncode, 1, ok.stderr)
        self.assertEqual(ok.stderr, "")

        # Explicit --mode lossless + --kv f16 (q8_kv=0) passes the guard (quality 0).
        f16 = run(1, 0, 0, 1, 0)
        self.assertEqual(f16.returncode, 0, f16.stderr)
        self.assertEqual(f16.stderr, "")

    # --- P1 #7: SWA pattern honesty, strict reserve MiB parsing, proc_env ring flag -----------------------
    def test_swa_pattern_absent_or_ineligible_disables_swa_and_ring(self):
        no_pat = write_gguf_v3(
            self.tmp / "g4_no_pat.gguf",
            arch="gemma4",
            meta={
                "gemma4.block_count": 12,
                "gemma4.embedding_length": 2048,
                "gemma4.attention.head_count": 8,
                "gemma4.attention.head_count_kv": 4,
                "gemma4.attention.key_length": 256,
                "gemma4.attention.value_length": 256,
                "gemma4.attention.key_length_swa": 256,
                "gemma4.attention.value_length_swa": 256,
                "gemma4.attention.sliding_window": 1024,
            },
            tensors=[("t", 0, 32, 4)],
            pad_weights=65536,
        )
        est = srv.estimate_model_vram_budget(no_pat, ctx=8192, slots=2, kv="f16", tp=1, swa_ring=True)
        self.assertIsNotNone(est)
        assert est is not None
        self.assertEqual(est["swa_owner_layers"], 0)
        self.assertEqual(est["global_owner_layers"], 12)
        self.assertEqual(est["swa_ring_rows_per_slot"], 0)
        self.assertEqual(est["swa_linear_waste_gib"], 0.0)
        # Linear KV is allocated for all 12 layers at full ctx (not guessed % 6 windowed).
        row_bytes = 4 * (256 + 256) * 2
        expected_kv = (12 * 2 * 8192 * row_bytes) / (1024 ** 3)
        self.assertAlmostEqual(est["kv_gib"], round(expected_kv, 3), places=6)

        # swa_pat present but all global (swa_owner_count == 0) -> ring ineligible.
        all_global = write_gguf_v3(
            self.tmp / "g4_all_global.gguf", arch="gemma4",
            meta={
                "gemma4.attention.sliding_window": 1024,
                "gemma4.attention.sliding_window_pattern": [0] * 12,
            },
            tensors=[("t", 0, 32, 4)], pad_weights=65536,
        )
        est_g = srv.estimate_model_vram_budget(all_global, ctx=8192, slots=2, swa_ring=True)
        assert est_g is not None
        self.assertEqual(est_g["swa_owner_layers"], 0)
        self.assertEqual(est_g["swa_ring_rows_per_slot"], 0)

        # swa_window < 2 -> ring ineligible even with SWA owners.
        w1 = write_gguf_v3(
            self.tmp / "g4_w1.gguf", arch="gemma4",
            meta={
                "gemma4.attention.sliding_window": 1,
                "gemma4.attention.sliding_window_pattern": [1] * 12,
            },
            tensors=[("t", 0, 32, 4)], pad_weights=65536,
        )
        est_w1 = srv.estimate_model_vram_budget(w1, ctx=8192, slots=2, swa_ring=True)
        assert est_w1 is not None
        self.assertGreater(est_w1["swa_owner_layers"], 0)
        self.assertEqual(est_w1["swa_ring_rows_per_slot"], 0)

        # swa_window == 2 (>= 2) with SWA owners -> ring eligible when ctx > W + 256.
        w2 = write_gguf_v3(
            self.tmp / "g4_w2.gguf", arch="gemma4",
            meta={
                "gemma4.attention.sliding_window": 2,
                "gemma4.attention.key_length_swa": 256,
                "gemma4.attention.value_length_swa": 256,
                "gemma4.attention.sliding_window_pattern": [1] * 12,
            },
            tensors=[("t", 0, 32, 4)], pad_weights=65536,
        )
        est_w2 = srv.estimate_model_vram_budget(w2, ctx=8192, slots=2, swa_ring=True)
        assert est_w2 is not None
        self.assertEqual(est_w2["swa_ring_rows_per_slot"], 258)

    def test_vram_mem_reserve_gib_strict_unsigned_decimal(self):
        self.assertEqual(srv._vram_mem_reserve_gib({}), 0.5)
        self.assertEqual(srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": "1024"}), 1.0)
        self.assertEqual(srv._vram_mem_reserve_gib({"INK_MEM_RESERVE_MB": "256"}), 0.25)
        self.assertEqual(srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": "0"}), 0.0)
        self.assertEqual(srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": str(1 << 24)}), float(1 << 24) / 1024.0)
        # Unset/empty B70_MEM_RESERVE_MB falls back to INK_MEM_RESERVE_MB then 0.5 GiB; whitespace-only raises.
        self.assertEqual(
            srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": "", "INK_MEM_RESERVE_MB": "768"}), 0.75)
        self.assertEqual(
            srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": "", "INK_MEM_RESERVE_MB": ""}), 0.5)
        # Explicit env mapping is used instead of parent os.environ.
        with mock.patch.dict(os.environ, {"B70_MEM_RESERVE_MB": "4096"}, clear=True):
            self.assertEqual(srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": "512"}), 0.5)
            self.assertEqual(srv._vram_mem_reserve_gib(), 4.0)
        # check_vram_budget must use est["mem_reserve_gib"] and never touch invalid parent os.environ.
        g4_res = self._gemma4_meta_gguf("g4_reserve_no_parent_env.gguf")
        with mock.patch.dict(os.environ, {"B70_MEM_RESERVE_MB": "invalid"}, clear=True):
            est_ok = srv.check_vram_budget(g4_res, ctx=4096, slots=1, kv="f16", tp=1,
                                           vram_budget_gib=32.0, reserve_gib=0.0)
            assert est_ok is not None
            self.assertEqual(est_ok["mem_reserve_gib"], 0.0)

        for bad in (" ", " \t", "1.5", "-1", "+512", "512 ", " 512", "0x200", "1e3", "abc", "512MiB", str((1 << 24) + 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": bad})
                # Non-empty invalid B70_MEM_RESERVE_MB must not fall through to INK_MEM_RESERVE_MB.
                with self.assertRaises(ValueError):
                    srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": bad, "INK_MEM_RESERVE_MB": "512"})
        with self.assertRaises(ValueError):
            srv._vram_mem_reserve_gib({"B70_MEM_RESERVE_MB": "", "INK_MEM_RESERVE_MB": "bogus"})

        # EngineWorker refuses invalid reserve MiB BEFORE spawning the child.
        g4 = self._gemma4_meta_gguf("g4_bad_reserve.gguf")
        with mock.patch.object(srv.subprocess, "Popen") as popen_mock:
            with self.assertRaises(ValueError):
                srv.EngineWorker(
                    engine_bin="fake_b70_engine", gguf=str(g4), card=0, cards="",
                    ctx=4096, kv="f16", slots=1, on_card="",
                    env_override={"B70_MEM_RESERVE_MB": "1.5", "B70_VRAM_BUDGET_MIB": "4096"},
                )
            popen_mock.assert_not_called()

    def test_swa_ring_flag_reads_proc_env_not_parent_os_environ(self):
        g4 = self._gemma4_meta_gguf("g4_proc_env_ring.gguf")
        self.assertTrue(srv._env_flag_enabled("B70_GEMMA4_SWA_KV_RING", True, env={"B70_GEMMA4_SWA_KV_RING": "1"}))
        self.assertFalse(srv._env_flag_enabled("B70_GEMMA4_SWA_KV_RING", True, env={"B70_GEMMA4_SWA_KV_RING": "0"}))
        self.assertTrue(srv._env_flag_enabled("B70_GEMMA4_SWA_KV_RING", True, env={}))
        self.assertTrue(srv._gemma4_ring_flag_enabled({"B70_GEMMA4_SWA_KV_RING": "true"}))
        self.assertTrue(srv._gemma4_ring_flag_enabled({"B70_GEMMA4_SWA_KV_RING": "on"}))
        self.assertTrue(srv._gemma4_ring_flag_enabled({"B70_GEMMA4_SWA_KV_RING": ""}))
        self.assertFalse(srv._gemma4_ring_flag_enabled({"B70_GEMMA4_SWA_KV_RING": "off"}))
        self.assertFalse(srv._gemma4_ring_flag_enabled({"B70_GEMMA4_SWA_KV_RING": "FALSE"}))
        self.assertFalse(srv._gemma4_ring_flag_enabled({"B70_GEMMA4_SWA_KV_RING": "0"}))
        # Scalar sliding_window_pattern, unsupported SWA head_dim, and swa_window > 2^26 disable native ring.
        scalar_p = write_gguf_v3(
            self.tmp / "g4_scalar_pat.gguf", arch="gemma4",
            meta={"gemma4.attention.sliding_window": 1024, "gemma4.attention.sliding_window_pattern": 6},
            tensors=[("t", 0, 32, 4)], pad_weights=65536,
        )
        est_scalar = srv.estimate_model_vram_budget(scalar_p, ctx=8192, slots=2, swa_ring=True)
        assert est_scalar is not None
        self.assertEqual(est_scalar["swa_owner_layers"], 0)
        self.assertEqual(est_scalar["swa_ring_rows_per_slot"], 0)
        bad_hd = write_gguf_v3(
            self.tmp / "g4_hd128.gguf", arch="gemma4",
            meta={
                "gemma4.attention.sliding_window": 1024,
                "gemma4.attention.key_length_swa": 128,
                "gemma4.attention.value_length_swa": 128,
                "gemma4.attention.sliding_window_pattern": [1] * 12,
            },
            tensors=[("t", 0, 32, 4)], pad_weights=65536,
        )
        est_hd = srv.estimate_model_vram_budget(bad_hd, ctx=8192, slots=2, swa_ring=True)
        assert est_hd is not None
        self.assertEqual(est_hd["swa_ring_rows_per_slot"], 0)
        huge_w = write_gguf_v3(
            self.tmp / "g4_huge_w.gguf", arch="gemma4",
            meta={
                "gemma4.attention.sliding_window": (1 << 26) + 1,
                "gemma4.attention.sliding_window_pattern": [1] * 12,
            },
            tensors=[("t", 0, 32, 4)], pad_weights=65536,
        )
        est_hw = srv.estimate_model_vram_budget(huge_w, ctx=(1 << 27), slots=1, swa_ring=True)
        assert est_hw is not None
        self.assertEqual(est_hw["swa_ring_rows_per_slot"], 0)

        for parent_flag, override_flag, want in (
            ("1", "0", False),
            ("0", "1", True),
            ("1", None, True),
            (None, "0", False),
        ):
            parent_env = {
                k: v for k, v in os.environ.items()
                if k not in ("B70_GEMMA4_SWA_KV_RING", "B70_VRAM_CAP_MIB", "B70_VRAM_BUDGET_MIB")
            }
            if parent_flag is not None:
                parent_env["B70_GEMMA4_SWA_KV_RING"] = parent_flag
            override = {"B70_VRAM_BUDGET_MIB": "4096"}
            if override_flag is not None:
                override["B70_GEMMA4_SWA_KV_RING"] = override_flag
            with mock.patch.dict(os.environ, parent_env, clear=True):
                with mock.patch.object(srv, "check_vram_budget", wraps=srv.check_vram_budget) as chk:
                    with mock.patch.object(srv.subprocess, "Popen", side_effect=RuntimeError("stop-after-preflight")):
                        with self.assertRaisesRegex(RuntimeError, "stop-after-preflight"):
                            srv.EngineWorker(
                                engine_bin="fake_b70_engine", gguf=str(g4), card=0, cards="",
                                ctx=4096, kv="f16", slots=4, on_card="", env_override=override)
                    self.assertEqual(chk.call_count, 1)
                    self.assertEqual(chk.call_args.kwargs["swa_ring"], want, (parent_flag, override_flag))

    # --- P1 #8: minicpmo5_5 / zyxt in Qwen3.5 ChatML, audio and draft predicates --------------------------
    def test_minicpmo55_and_zyxt_qwen35_family_predicates_preserve_alias_thinking(self):
        msgs = [{"role": "user", "content": "  hello world  "}]
        for arch in ("minicpmo5_5", "zyxt"):
            self.assertIn(arch, srv.QWEN35_FAMILY_ARCHS)
            self.assertIn(arch, srv.DRAFT_ARCHS)
            for think in (False, True):
                segs, stops, started = srv.format_chat_segments(arch, msgs, "m", enable_thinking=think)
                joined = "".join(t for t, _ in segs)
                self.assertIn("<|im_start|>user\n  hello world  <|im_end|>\n", joined, (arch, think))
                self.assertTrue(joined.endswith("<|im_start|>assistant\n"), (arch, think))
                self.assertNotIn("<think>", joined, (arch, think))
                self.assertFalse(started, (arch, think))
                self.assertEqual(stops, ["<|im_end|>", "<|endoftext|>"])
            # Alias thinking stays opt-out of Qwen3.5 auto-thinking in server resolution as well.
            self.assertFalse(srv._resolve_thinking(arch, {"enable_thinking": True}, "m"))
            # Audio / TTS / token2wav flags accept aliases (matching b70_engine.cpp is_qwen35_family_arch).
            for kw in ({"audio": "a.gguf"}, {"tts": "t.gguf", "token2wav": "tw"}, {}):
                if not kw:
                    continue
                srv.validate_minicpmo_omni_args(
                    kw.get("audio", ""), kw.get("tts", ""), kw.get("token2wav", ""),
                    arch=arch, slots=1,
                )
            with self.assertRaises(ValueError):
                srv.validate_minicpmo_omni_args("a.gguf", "", "", arch=arch, slots=2)
            # Draft arch and single-card multi-slot draft clamp path accepted.
            srv.validate_draft_arch("mtp-qwen35.gguf", arch)
            srv.validate_inkling_args(
                "mtp-qwen35.gguf", "", "", 2, -1, slots=2, spec_max=4, arch=arch, cards_per_replica=1)
            with self.assertRaises(ValueError):
                srv.validate_inkling_args(
                    "mtp-qwen35.gguf", "", "", 2, -1, slots=2, spec_max=4, arch=arch, cards_per_replica=2)

        # Non-family archs still rejected.
        for arch in ("qwen3", "qwen3moe", "llama"):
            with self.assertRaises(ValueError):
                srv.validate_draft_arch("mtp.gguf", arch)
        with self.assertRaises(ValueError):
            srv.validate_minicpmo_omni_args("a.gguf", "", "", arch="qwen3", slots=1)

        # Qwen3.5 proper keeps its thinking tags & framing behavior (unchanged by alias addition).
        segs35, _, started35 = srv.format_chat_segments("qwen35", msgs, "m", enable_thinking=False)
        self.assertIn("<think>", "".join(t for t, _ in segs35))
        self.assertFalse(started35)
        segs35_on, _, started35_on = srv.format_chat_segments("qwen35", msgs, "m", enable_thinking=True)
        self.assertIn("<think>\n", "".join(t for t, _ in segs35_on))
        self.assertTrue(started35_on)

    # --- M2: LCO rejection and minicpmo5_5 / zyxt aliases ---------------------------------------------------
    def test_lco_rejected_by_metadata_and_tensor_suffix(self):
        m_lco = write_gguf_v3(
            self.tmp / "lco_meta.gguf", arch="minicpm",
            meta={"les.moe.layout": "moe.expert_major_packed_v1"},
            tensors=[("blk.0.attn_q.weight", 0, 32, 1)],
        )
        t_lco = write_gguf_v3(
            self.tmp / "lco_tensor.gguf", arch="minicpm",
            tensors=[("blk.0.moe_exps_packed.weight", 24, 32, 16)],
        )
        both_lco = write_gguf_v3(
            self.tmp / "lco_both.gguf", arch="minicpm",
            meta={"les.moe.layout": "moe.expert_major_packed_v1"},
            tensors=[("blk.0.moe_exps_packed.weight", 24, 32, 16)],
        )
        for path in (m_lco, t_lco, both_lco):
            proc = subprocess.run([str(self.tu1), "inspect", str(path)], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0, path.name)
            self.assertIn(LCO_MSG, proc.stderr, path.name)
            self.assertNotIn("Unsupported GGML tensor type: 24", proc.stderr)

        # Normal GGUF with other I8-looking names or non-LCO layouts is not rejected by the LCO rule.
        ok_gguf = write_gguf_v3(
            self.tmp / "non_lco.gguf", arch="qwen35",
            meta={"les.moe.layout": "moe.standard_v1"},
            tensors=[("blk.0.ffn_down.weight", 0, 32, 2)],
        )
        ok = subprocess.run([str(self.tu1), "inspect", str(ok_gguf)], capture_output=True, text=True, check=True)
        self.assertIn("arch=qwen35", ok.stdout)

    def test_qwen35_aliases_preserve_metadata_prefix(self):
        def make(arch: str) -> Path:
            # Include a blk.5 nextn tensor and no blk.5.attn_norm.weight to exercise L692's nextn inference.
            return write_gguf_v3(
                self.tmp / f"alias_{arch}.gguf",
                arch=arch,
                meta={},
                tensors=[
                    ("token_embd.weight", 0, 32, 2),
                    (f"blk.5.nextn.eh_proj.weight", 0, 32, 1),
                ],
            )

        ref = subprocess.run([str(self.tu1), "inspect", str(make("qwen35"))],
                             capture_output=True, text=True, check=True).stdout
        ref_fields = dict(line.split("=", 1) for line in ref.strip().splitlines())
        self.assertEqual(ref_fields["nextn"], "1")

        for alias in ("minicpmo5_5", "zyxt"):
            proc = subprocess.run([str(self.tu1), "inspect", str(make(alias))],
                                  capture_output=True, text=True, check=True)
            fields = dict(line.split("=", 1) for line in proc.stdout.strip().splitlines())
            self.assertEqual(fields["arch"], alias, "cfg.arch must stay the original alias")
            for key in ("n_layers", "n_embd", "ctx", "rope_neox", "nextn", "interval", "rec", "orig_block"):
                self.assertEqual(fields[key], ref_fields[key], (alias, key, fields, ref_fields))
            self.assertEqual(fields["orig_block"], "1")

    # --- Source-contract checks for M2 dispatch sites & PR #539 block ---------------------------------------
    def test_m2_dispatch_alias_sites_source_contract(self):
        pack = (ARCANE / "src/pack_registry.hpp").read_text(encoding="utf-8")
        self.assertIn('arch == "minicpmo5_5" || arch == "zyxt"', pack)
        eng_h = (ARCANE / "src/engine.hpp").read_text(encoding="utf-8")
        self.assertIn("is_qwen35_family_arch(cfg.arch)", eng_h)
        self.assertIn("is_qwen35_alias_arch(cfg.arch)", eng_h)
        src = self.engine_src
        self.assertIn('return is({"qwen35", "qwen35moe", "minicpmo5_5", "zyxt"', src)
        self.assertIn("b70::is_qwen35_family_arch(arch)", src)
        self.assertIn("const bool is_qwen35_family = b70::is_qwen35_family_arch(detected_arch);", src)

    def test_pr539_block_hash_intact(self):
        text = (ARCANE / "serve/universal_server.py").read_text(encoding="utf-8")
        anchor = (
            "                    max_slice_nums=max_slice_nums,\n"
            "                    locked=True,\n"
            "                )\n"
        )
        self.assertEqual(text.count(anchor), 1)
        lines = text.splitlines(True)
        start_idx = text.index(anchor)
        line_idx = text[:start_idx].count("\n")
        block = "".join(lines[line_idx:line_idx + 467])
        self.assertEqual(len(lines[line_idx:line_idx + 467]), 467)
        self.assertTrue(block.endswith('    eff_kv = "q8" if kv == "q8_0" else kv\n'), repr(block[-120:]))
        self.assertEqual(hashlib.sha256(block.encode("utf-8")).hexdigest()[:16], "0dd155e26657060e")


if __name__ == "__main__":
    unittest.main()
