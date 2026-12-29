#!/usr/bin/env python3
"""Wave-16U Track B host test (pure CPU, no SYCL, no GPU).

Checks the B70_VIT_FAST_FP16 switch in include/runtime/dispatch_m.hpp and the picture-cache identities of the
three Xe2 ViT encoders (qwen35_vision.hpp: Qwen3.5/3.8, Qwen4, Ornith; inkling2_vision.hpp; lfm3_vision.hpp):

  * default off; set_vit_fast_fp16() toggles it live (`O mode 0 -> 1 -> 0`) when the env is unset/empty/auto;
  * B70_VIT_FAST_FP16=1|true|on|yes forces on, 0|false|off|no (or anything else) forces off, ignoring the switch;
  * projector_identity() (the production method text, compiled into host stubs) is bit-for-bit the untagged
    identity whenever the 1-pass GEMM is off or the encoder is not on XMX, and a distinct tagged identity otherwise;
  * the source keeps the exact 2-pass GEMM path and the engine wiring (lossless off, balanced / speed on).
"""
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ARCANE = Path(__file__).resolve().parents[1]
MODELS = ARCANE / "src/models"
TAG = 0x5649545F46503136
MASK = (1 << 64) - 1
BASE64 = 0x0123456789ABCDEF
BASE32 = bytes(range(0x10, 0x30))


def method(source, first):
    """The text of a member function from its first line to its closing four-space brace."""
    begin = source.rindex("\n", 0, source.index(first)) + 1
    end = source.index("\n    }\n", begin) + len("\n    }\n")
    return source[begin:end]


def line_with(source, text):
    begin = source.rindex("\n", 0, source.index(text)) + 1
    return source[begin:source.index("\n", begin) + 1]


CPP = r"""
#include "dispatch_m.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct Qwen35Stub {
    bool use_xmx;
    uint64_t identity;
@QWEN35@
};

struct InklingStub {
    bool xmx;
    uint64_t projector_id;
@INKLING@
};

struct Lfm3Stub {
    bool use_xmx;
    std::array<uint8_t, 32> identity{}, identity_fast{};
    Lfm3Stub(bool x, const std::array<uint8_t, 32>& id) : use_xmx(x), identity(id) {
@LFM3_CTOR@
    }
@LFM3@
};

static void ids(const char* label) {
    std::array<uint8_t, 32> base{};
    for (int i = 0; i < 32; ++i) base[size_t(i)] = uint8_t(0x10 + i);
    for (int x = 0; x < 2; ++x) {
        const Qwen35Stub q{x != 0, @BASE64@ull};
        const InklingStub k{x != 0, @BASE64@ull};
        const Lfm3Stub l(x != 0, base);
        std::printf("%s.xmx%d.qwen35=%016llx\n", label, x, (unsigned long long)q.projector_identity());
        std::printf("%s.xmx%d.inkling=%016llx\n", label, x, (unsigned long long)k.projector_identity());
        std::printf("%s.xmx%d.lfm3=", label, x);
        for (uint8_t b : l.projector_identity()) std::printf("%02x", unsigned(b));
        std::printf("\n");
    }
}

int main() {
    std::printf("override=%d\n", ::b70::vit_fast_fp16_env_override());
    std::printf("initial=%d\n", int(::b70::vit_fast_fp16_enabled()));
    ids("lossless0");
    ::b70::set_vit_fast_fp16(true);    // O mode 1 (balanced)
    std::printf("mode1=%d\n", int(::b70::vit_fast_fp16_enabled()));
    ids("balanced");
    ::b70::set_vit_fast_fp16(true);    // O mode 2 (speed)
    std::printf("mode2=%d\n", int(::b70::vit_fast_fp16_enabled()));
    ::b70::set_vit_fast_fp16(false);   // O mode 0 (lossless) again
    std::printf("mode0=%d\n", int(::b70::vit_fast_fp16_enabled()));
    ids("lossless1");
    static_assert(::b70::kVitFastFp16IdentityTag != 0, "a zero tag would not isolate anything");
    static_assert(::b70::vit_fast_fp16_identity(::b70::vit_fast_fp16_identity(uint64_t(42))) == 42, "involution");
    return 0;
}
"""


def build(tmp):
    qwen = (MODELS / "qwen35_vision.hpp").read_text(encoding="utf-8")
    ink = (MODELS / "inkling2_vision.hpp").read_text(encoding="utf-8")
    lfm = (MODELS / "lfm3_vision.hpp").read_text(encoding="utf-8")
    cpp = (CPP.replace("@QWEN35@", method(qwen, "uint64_t projector_identity() const"))
           .replace("@INKLING@", method(ink, "uint64_t projector_identity() const"))
           .replace("@LFM3@", method(lfm, "const std::array<uint8_t, 32>& projector_identity() const"))
           .replace("@LFM3_CTOR@", line_with(lfm, "identity_fast = ::b70::vit_fast_fp16_identity(identity);"))
           .replace("@BASE64@", f"0x{BASE64:016x}"))
    src, exe = Path(tmp) / "vit_fast_fp16.cpp", Path(tmp) / "vit_fast_fp16"
    src.write_text(cpp, encoding="utf-8")
    subprocess.run(shlex.split(os.environ.get("CXX", "g++"))
                   + ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                      "-DB70_SHARED_HOST_ONLY", f"-I{ARCANE / 'include/runtime'}"]
                   + shlex.split(os.environ.get("CXXFLAGS", "")) + [str(src), "-o", str(exe)], check=True)
    return exe


def run(exe, env_value):
    env = dict(os.environ)
    env.pop("B70_VIT_FAST_FP16", None)
    if env_value is not None:
        env["B70_VIT_FAST_FP16"] = env_value
    out = subprocess.run([str(exe)], env=env, capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines())


def expected_ids(label, fast):
    tagged64 = f"{BASE64 ^ TAG:016x}"
    tagged32 = bytes(b ^ ((TAG >> (8 * i)) & 0xFF) if i < 8 else b for i, b in enumerate(BASE32)).hex()
    exp = {}
    for x in (0, 1):
        on = fast and x == 1
        exp[f"{label}.xmx{x}.qwen35"] = tagged64 if on else f"{BASE64:016x}"
        exp[f"{label}.xmx{x}.inkling"] = tagged64 if on else f"{BASE64:016x}"
        exp[f"{label}.xmx{x}.lfm3"] = tagged32 if on else BASE32.hex()
    return exp


def check_run(r, env_value, forced):
    """forced: None (auto: follows the switch), True or False (env override)."""
    want_override = {None: -1, True: 1, False: 0}[forced]
    assert int(r["override"]) == want_override, (env_value, r["override"])
    seq = [r["initial"], r["mode1"], r["mode2"], r["mode0"]]
    want = ["0", "1", "1", "0"] if forced is None else [str(int(forced))] * 4
    assert seq == want, (env_value, seq, want)
    for label, fast in (("lossless0", want[0] == "1"), ("balanced", want[1] == "1"), ("lossless1", want[3] == "1")):
        for key, value in expected_ids(label, fast).items():
            assert r[key] == value, (env_value, key, r[key], value)


def check_sources():
    ops = (ARCANE / "include/kernels/dpas/xe2_vit_ops.hpp").read_text(encoding="utf-8")
    assert "template<class WT, bool FAST_FP16 = false>\nstruct Gemm" in ops
    assert "static constexpr bool one_pass = FAST_FP16 && !std::is_same_v<WT, float>;" in ops
    # The exact path is the original hi/lo split with two DPAS per sub-tile, in the original order.
    exact = re.search(r"ah\[m\] = es::convert<operand>\(a\);\s*if constexpr \(!one_pass\)\s*"
                      r"al\[m\] = es::convert<operand>\(a - es::convert<float>\(ah\[m\]\)\);", ops)
    assert exact, "exact hi/lo split changed"
    dpas = re.search(r"acc\[m\]\[r\] = xmx::dpas<8, 8, float>\(acc\[m\]\[r\], b, ah\[m\]\);\s*"
                     r"if constexpr \(!one_pass\)\s*"
                     r"acc\[m\]\[r\] = xmx::dpas<8, 8, float>\(acc\[m\]\[r\], b, al\[m\]\);", ops)
    assert dpas, "exact two-DPAS accumulation changed"
    # The F32-weight branch keeps its four exact DPAS and is never instantiated 1-pass.
    assert ops.count("xmx::dpas<8, 8, float>(acc[0][0], ") == 4
    launch = ops[ops.index("inline sycl::event matmul("):]
    launch = launch[:launch.index("if (activation == Activation::none)")]
    guard = launch.index("if constexpr (!std::is_same_v<WT, float>)")
    assert launch.count("Gemm<WT, true>") == 1 and launch.index("Gemm<WT, true>") > guard
    # The launcher takes the mode from its caller; every model hands it the switch on each 16-bit GEMM.
    assert "bool fast_fp16 = false)" in launch and "if (fast_fp16)" in launch
    for name, calls in (("qwen35_vision.hpp", 1), ("inkling2_vision.hpp", 2), ("lfm3_vision.hpp", 1)):
        text = re.sub(r"//[^\n]*", "", (MODELS / name).read_text(encoding="utf-8"))
        launches = re.findall(r"vit_xe2::matmul(?:<WT>)?\(q,[^;]*;", text)
        assert len(launches) == calls, (name, len(launches))
        assert all("::b70::vit_fast_fp16_enabled())" in c for c in launches), name
    assert "grf_size<128>" in ops and "sub_group_size<1>" in ops

    engine = (ARCANE / "src/engine.hpp").read_text(encoding="utf-8")
    apply = engine[engine.index("bool apply_quality_mode(QualityMode m"):]
    apply = apply[:apply.index("\n    }\n")]
    assert "ARCANE_ENGINE_OP(set_vit_fast_fp16)(m != QualityMode::Lossless);" in apply

    for name, member in (("qwen35_vision.hpp", "use_xmx"), ("inkling2_vision.hpp", "xmx"),
                         ("lfm3_vision.hpp", "use_xmx")):
        text = (MODELS / name).read_text(encoding="utf-8")
        assert f"({member} && ::b70::vit_fast_fp16_enabled())" in text, name


def main():
    check_sources()
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(tmp)
        cases = [(None, None), ("", None), ("auto", None), ("AUTO", None),
                 ("1", True), ("true", True), ("on", True), ("yes", True), ("YES", True),
                 ("0", False), ("false", False), ("off", False), ("no", False),
                 ("2", False), ("bogus", False), ("autoauto", False)]
        for env_value, forced in cases:
            check_run(run(exe, env_value), env_value, forced)
    print(f"test_vit_fast_fp16: {len(cases)} env cases, live O mode 0->1->2->0 switching, "
          "3 encoder identities and source guards passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
