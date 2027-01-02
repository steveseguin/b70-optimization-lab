#!/usr/bin/env python3
"""Run the real CLI parser and generation report with a CPU-only stand-in for the model."""
import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import ARCANE, include_flags
from test_muse_glimmer_dflash_cpu import fixture as muse_draft_fixture
from test_muse_glimmer_stage1_cpu import fixture as muse_target_fixture


def flags_in(tree, *names):
    """Read literal options in the named Python command builders, excluding help text."""
    flags = set()
    for path in names:
        node = tree
        for name in path.split("."):
            node = next(child for child in node.body if getattr(child, "name", None) == name)
        flags.update(n.value for n in ast.walk(node) if isinstance(n, ast.Constant)
                     and isinstance(n.value, str) and re.fullmatch(r"--[\w-]+", n.value))
    return flags


def host_source():
    src = (ARCANE / "tools/b70_engine.cpp").read_text()
    # Omit the serve/benchmark functions and stop before model or device setup.
    end = src.index("#if defined(__linux__)", src.index("std::vector<int32_t> cli_tokens"))
    # Keep the production dynamic-pack engine_kv_name overload compiled against a test-local engine stand-in.
    kv_start = src.index("static const char* engine_kv_name(const CliInklingEngine& eng)")
    kv_end = src.index("static bool serve_host_cache_active", kv_start)
    kv_probe = (
        "#ifndef ARCANE_DYNAMIC_PACKS\n"
        "namespace b70 {\n"
        "std::vector<std::string> engine_card_bdfs(const std::vector<int>&) noexcept { return {}; }\n"
        "}\n"
        "#endif\n"
        "#ifdef ARCANE_DYNAMIC_PACKS\n"
        "struct TestInklingEngine {\n"
        "    bool q8_kv = false;\n"
        "    int wide_slots = 1;\n"
        "    const char* kv_name() const { return q8_kv ? \"q8_0\" : \"f16\"; }\n"
        "};\n"
        + src[kv_start:kv_end].replace("const CliInklingEngine&", "const TestInklingEngine&")
        + "\n#endif\n"
    )
    parser = (src[:src.index("static bool serve_host_cache_active")] + kv_probe
              + src[src.index("static std::string path_basename"):end])
    # Muse validates the original slot request even when a wide benchmark expands it.
    slot_start = src.index("const int requested_slots = slots;")
    slot_setup = src[slot_start:src.index("std::string cards_joined;", slot_start)]
    # Keep the real Speed defaults that the dispatch report references, without loading a model.
    speed_start = src.index("int speed_topk_cfg =")
    speed_end = src.index(";", src.index("float speed_delta_cfg =", speed_start)) + 1
    speed_defaults = src[speed_start:speed_end]
    # Dispatch also uses the EP policy state declared before the omitted serve lambda.
    ep_start = src.index("b70::dsv41_ep::EpP2pMode dsv41_ep_mode =")
    ep_default = src[ep_start:src.index(";", ep_start) + 1]
    mode_start = src.index("const b70::QualityMode mode_requested =")
    mode_default = src[mode_start:src.index(";", mode_start) + 1]
    ink_arch_start = src.index("    if (is_inkling2_arch(detected_arch)) {")
    ink_pd = src.index("        if (print_dispatch) {", ink_arch_start)
    ink_pd_end = src.index("            return 0;\n        }", ink_pd) + len("            return 0;\n        }")
    ink_dispatch = src[ink_arch_start:ink_pd_end] + "\n    return 2;\n    }\n"
    lookup_check = src[src.index("const bool lfm ="):src.index("\n#ifndef B70_XE_LPG\n    if (is_inkling2_arch")]
    # The slot rule of --vision (without the file checks before it) and the tensor-parallel rule of Gemma 4.
    vision_start = src.index("        // Gemma 4 on one card: pictures go to slot 0")
    vision_check = ("    if (!vision_path.empty()) {\n"
                    + src[vision_start:src.index("    if (!cache_load.empty() || !cache_save.empty()) {", vision_start)])
    tp_start = src.index('    if (detected_arch == "gemma4" && cards.size() > 1) {')
    slot_checks = vision_check + src[tp_start:src.index("    int speed_topk_cfg =", tp_start)]
    # Match the top-level policy. The nested Xe-LPG vision check leaves unmatched #endifs here.
    muse_start = src.index('\n    if (detected_arch == "muse-glimmer") {') + 1
    muse_check = src[muse_start:src.index("    // Wave-13B: Gemma-4 tensor parallel", muse_start)]
    dsv41_check = src[src.index("int dsv41_spec_k = 0;"):src.index("#if defined(__linux__)\n        // Live free VRAM")] + "    }\n"
    dispatch_check = src[src.index("int gemma_mtp_k = 0;"):src.index("#if defined(__linux__)\n    if (mtp_min_nd_cli > 0)")]
    start = src.index("auto t0 =", src.index("auto run_loaded ="))
    generation = src[start:src.index('std::printf("TOKENS ', start)]
    # Echo the prompt's first token so a prompt of 2 gives immediate EOS. Each timed interval is 10 ms.
    return parser + "\n    " + ep_default + "\n    " + mode_default + r"""
    if (const char* ta = std::getenv("TEST_DETECTED_ARCH"); ta && *ta) {
        const std::string detected_arch(ta);
        """ + slot_setup + r"""const std::string cards_joined = "0";
        std::string pci_cards_joined;
        for (size_t i = 0; i < resolved_pci_bdfs.size(); ++i) {
            if (i) pci_cards_joined += ",";
            pci_cards_joined += resolved_pci_bdfs[i];
        }
        """ + speed_defaults + "\n" + lookup_check + "\n" + slot_checks + "\n" + muse_check + "\n" + dsv41_check + "\n" + r"""    if (print_dispatch && is_inkling2_arch(detected_arch)) {
    """ + ink_dispatch + "}\n" + dispatch_check + r"""
    }
    if (cli_tokens.empty()) return 0;
#ifdef ARCANE_DYNAMIC_PACKS
    const char* probe_arch = std::getenv("TEST_DETECTED_ARCH");
    if (probe_arch && std::string_view(probe_arch) == "inkling2" && (serve || wide_bench > 0) && !print_dispatch) {
        // Mirror NativeInklingEngine's live borrowed fields for wide vs flat launches (inkling2_tu.cpp).
        const bool probe_wide = force_wide || (wide_bench > 0) || (slots > 1);
        const b70::QualityMode probe_req = mode_explicit ? mode_requested : b70::QualityMode::Lossless;
        TestInklingEngine probe;
        probe.q8_kv = probe_wide && probe_req != b70::QualityMode::Lossless && (!kv_explicit || q8_kv);
        probe.wide_slots = probe_wide ? std::max(slots, wide_bench) : 1;
        if (serve) {
            std::printf("@@READY arch=inkling2 kv=%s slots=%d\n", engine_kv_name(probe), probe.wide_slots);
            return 0;
        }
        std::printf("WIDE_DECODE B=%d [kv=%s, slots=%d]\n", wide_bench, engine_kv_name(probe), probe.wide_slots);
        return 0;
    }
#endif
    const auto& prompt = cli_tokens;
    const std::vector<int32_t> chat_stops;
    struct {
        struct { int eos_id = 2, eot_id = -1; } cfg;
        b70::PrefillCacheStats last_prefill;
        int cur_pos = 1, max_ctx = 8192;
        int prefill(const std::vector<int32_t>& ids) { return ids.front(); }
        int decode_step(int id) { return id; }
        void decode_step_mtp(int, int, std::vector<int32_t>&, int*, int*, const std::vector<int32_t>*) {
            std::abort();
        }
        int mtp_draft_count() { return 0; }
        bool mtp_is_adaptive() { return false; }
        const char* spec_kind() { return "none"; }
        const char* kv_name() const { return "f16"; }
        std::string quality_desc(const char*) { return "mode=lossless"; }
        std::string wire_desc(const char*) { return ""; }
    } eng;
    auto engine_kv_name = [](const auto& e) { return e.kv_name(); };
    auto now = [tick = 0]() mutable { return std::chrono::milliseconds(10 * ++tick); };
    """ + generation.replace("std::chrono::steady_clock::now()", "now()") + "\n}\n"


class EngineCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cxx = os.environ.get("CXX_HOST", "c++")
        common = [cxx, "-std=c++20", "-DB70_SHARED_HOST_ONLY", *include_flags(),
                  f"-I{ARCANE / 'src'}", f"-I{ARCANE / 'tools'}", "-x", "c++", "-"]
        cls.exe = Path(tmp.name) / "engine-cli"
        subprocess.run([*common, "-o", str(cls.exe)], input=host_source(), text=True, check=True)
        # Issue #614: the ARCANE_DYNAMIC_PACKS host CLI must validate Muse drafts itself, with no pack DSO.
        cls.dynamic_exe = Path(tmp.name) / "engine-cli-dynamic"
        subprocess.run([*common, "-DARCANE_DYNAMIC_PACKS=1",
                        '-DARCANE_PACK_ABI_ID="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"',
                        "-o", str(cls.dynamic_exe)], input=host_source(), text=True, check=True)

    def cli(self, *args, code=0, env=None, binary=None):
        proc = subprocess.run([str(binary or self.exe), "--model", "fake.gguf", *args],
                              env=env or {}, capture_output=True, text=True, timeout=5)
        self.assertEqual(proc.returncode, code, proc.stderr)
        return proc

    def test_version(self):
        for flag in ("-V", "--version"):
            for binary in (self.exe, self.dynamic_exe):
                proc = self.cli(flag, binary=binary)
                self.assertRegex(proc.stdout, r"\AArcane v\d[\w.-]*\n\Z")
                self.assertEqual(proc.stderr, "")

    def test_drafter_and_vision_slots(self):
        """P0-3: what --draft and --vision accept with --slots > 1."""
        def run(arch, *args, code=0):
            return self.cli(*args, "--print-dispatch", code=code, env={"TEST_DETECTED_ARCH": arch})
        draft, vision = ("--draft", "d.gguf"), ("--vision", "/etc/hosts")
        for flags in (draft, vision, (*draft, *vision)):
            self.assertIn(" slots=12 ", run("gemma4", *flags, "--slots", "12").stdout)
            run("gemma4", *flags, "--slots", "12", "--wide-bench", "4", code=2)
            run("gemma4", *flags, "--wide-bench", "4", code=2)
            run("gemma4", *flags, "--slots", "2", "--cards", "0,1", code=2)
        for arch in ("qwen35", "qwen35moe"):
            q = run(arch, *draft, "--slots", "4")
            self.assertIn("--slots 4 is clamped to 1", q.stderr)
            self.assertIn(" slots=1 ", q.stdout)
            self.assertNotIn("clamped", run(arch, *draft).stderr)
            self.assertIn("does not support --wide-bench", run(arch, *draft, "--wide-bench", "2", code=2).stderr)
            self.assertIn("multi-card --slots > 1", run(arch, *draft, "--slots", "4", "--cards", "0,1", code=2).stderr)
            self.assertIn("--vision runs one sequence", run(arch, *vision, "--slots", "2", code=2).stderr)

    def test_qwen35_wide_mode_fail_fast(self):
        """qwen35 family runs one sequence: --wide-bench (non-serve) and --wide exit 2 before dispatch or weight load."""
        for arch in ("qwen35", "qwen35moe", "minicpmo5_5", "zyxt"):
            env = {"TEST_DETECTED_ARCH": arch}
            for binary in (self.exe, self.dynamic_exe):
                for flags in (
                    ("--wide-bench", "1"),
                    ("--wide-bench", "2"),
                    ("--wide",),
                    ("--wide", "--serve"),
                ):
                    for extra in ((), ("--print-dispatch",)):
                        with self.subTest(arch=arch, binary=binary.name, flags=flags, extra=extra):
                            p = self.cli(*flags, *extra, code=2, env=env, binary=binary)
                            self.assertIn("does not support wide-batch mode", p.stderr)
                            self.assertIn(arch, p.stderr)
                            self.assertNotIn("DISPATCH", p.stdout)

    def test_gemma4_default_mtp_depth(self):
        p4 = self.cli("--draft", "d.gguf", "--print-dispatch", env={"TEST_DETECTED_ARCH": "gemma4"})
        self.assertIn(" spec=4 ", p4.stdout)
        p3 = self.cli("--draft", "d.gguf", "--spec", "3", "--print-dispatch", env={"TEST_DETECTED_ARCH": "gemma4"})
        self.assertIn(" spec=3 ", p3.stdout)
        p2 = self.cli("--draft", "d.gguf", "--mtp", "2", "--print-dispatch", env={"TEST_DETECTED_ARCH": "gemma4"})
        self.assertIn(" spec=2 ", p2.stdout)
        self.cli("--draft", "d.gguf", "--spec", "5", "--print-dispatch", code=2, env={"TEST_DETECTED_ARCH": "gemma4"})
        pq = self.cli("--draft", "d.gguf", "--print-dispatch", env={"TEST_DETECTED_ARCH": "qwen35"})
        self.assertIn(" spec=3 ", pq.stdout)

    def test_deepseek41_lookup_dispatch(self):
        env = {"TEST_DETECTED_ARCH": "deepseek41"}
        ok = self.cli("--cards", "0,1,2,3,4,5", "--lookup", "5", "--print-dispatch", env=env)
        self.assertIn(" lookup=5", ok.stdout)
        self.cli("--cards", "0,1,2,3,4,5", "--lookup", "6", "--print-dispatch", code=2, env=env)
        self.cli("--cards", "0,1,2,3,4,5", "--lookup", "3", "--draft", "/etc/hosts", "--print-dispatch", code=2, env=env)

    def test_deepseek41_ep_p2p_policy(self):
        """Issue #505: --print-dispatch reports the transport DeepSeek41Graph resolves (dsv41_ep_p2p_policy.hpp).

        The deepseek41 DISPATCH line keeps p2p=auto|off for callers and adds ep_p2p=auto|1|0|require (the canonical
        B70_DSV41_EP_P2P spelling; 0 and off both print 0). Precedence: explicit --p2p / --no-p2p, then
        B70_TP_P2P=0, then B70_DSV41_EP_P2P. An invalid value exits 2 before any load.
        """
        cards = ("--cards", "0,1,2,3,4,5")

        def dispatch(*args, env=None, code=0):
            proc = self.cli(*cards, *args, "--print-dispatch", code=code,
                            env={"TEST_DETECTED_ARCH": "deepseek41", **(env or {})})
            return proc.stdout.split(), proc.stderr

        cases = [
            ({}, (), "auto", "auto"),
            ({"B70_DSV41_EP_P2P": ""}, (), "auto", "auto"),
            ({"B70_DSV41_EP_P2P": "auto"}, (), "auto", "auto"),
            ({"B70_DSV41_EP_P2P": "0"}, (), "off", "0"),
            ({"B70_DSV41_EP_P2P": "off"}, (), "off", "0"),
            ({"B70_DSV41_EP_P2P": "1"}, (), "auto", "1"),
            ({"B70_DSV41_EP_P2P": "require"}, (), "auto", "require"),
            # Explicit CLI wins over both variables, including an invalid B70_DSV41_EP_P2P.
            ({"B70_DSV41_EP_P2P": "0"}, ("--p2p", "auto"), "auto", "auto"),
            ({"B70_DSV41_EP_P2P": "of"}, ("--p2p=auto",), "auto", "auto"),
            ({"B70_DSV41_EP_P2P": "require", "B70_TP_P2P": "0"}, ("--p2p", "auto"), "auto", "auto"),
            ({"B70_DSV41_EP_P2P": "require"}, ("--p2p", "off"), "off", "0"),
            ({"B70_DSV41_EP_P2P": "1", "B70_TP_P2P": "1"}, ("--no-p2p",), "off", "0"),
            ({"B70_DSV41_EP_P2P": "of"}, ("--no-p2p",), "off", "0"),
            # B70_TP_P2P=0 wins over B70_DSV41_EP_P2P (which is then not parsed).
            ({"B70_TP_P2P": "0"}, (), "off", "0"),
            ({"B70_TP_P2P": "0", "B70_DSV41_EP_P2P": "require"}, (), "off", "0"),
            ({"B70_TP_P2P": "0", "B70_DSV41_EP_P2P": "of"}, (), "off", "0"),
            ({"B70_TP_P2P": "1", "B70_DSV41_EP_P2P": "0"}, (), "off", "0"),
        ]
        for env, args, p2p, ep in cases:
            with self.subTest(env=env, args=args):
                out, _ = dispatch(*args, env=env)
                self.assertIn(f"p2p={p2p}", out)
                self.assertIn(f"ep_p2p={ep}", out)
                self.assertEqual(sum(t.startswith("ep_p2p=") for t in out), 1)
        for bad in ("of", "on", "2", "yes", "required", "AUTO"):
            with self.subTest(bad=bad):
                out, err = dispatch(env={"B70_DSV41_EP_P2P": bad}, code=2)
                self.assertNotIn("DISPATCH", out)
                self.assertIn(f"B70_DSV41_EP_P2P must be auto, 1, 0, off or require (got '{bad}')", err)
        # Other architectures never parse B70_DSV41_EP_P2P and print no ep_p2p field.
        other = self.cli("--cards", "0,1", "--print-dispatch",
                         env={"TEST_DETECTED_ARCH": "qwen35", "B70_DSV41_EP_P2P": "of"})
        self.assertIn("p2p=auto", other.stdout.split())
        self.assertNotIn("ep_p2p=", other.stdout)

    def test_muse_print_dispatch_rejects_target_as_draft(self):
        """Issue #614: a Muse target GGUF is not a DFlash-2 assistant, in static or dynamic builds."""
        env = {"TEST_DETECTED_ARCH": "muse-glimmer"}
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "muse-target.gguf"
            muse_target_fixture(target)
            for binary in (self.exe, self.dynamic_exe):
                with self.subTest(binary=binary.name):
                    proc = self.cli("--draft", str(target), "--print-dispatch", code=2,
                                    env=env, binary=binary)
                    self.assertNotIn("DISPATCH", proc.stdout)
                    self.assertIn("ERROR: muse-glimmer --draft:", proc.stderr)
                    self.assertIn("Muse DFlash-2: incompatible architecture", proc.stderr)

            # A non-GGUF file and a corrupt draft header also fail closed with exit 2, not a crash.
            bad = Path(work) / "not-a-draft.bin"
            bad.write_bytes(b"GGUF" + b"\x00" * 4)
            proc = self.cli("--draft", str(bad), "--print-dispatch", code=2, env=env, binary=self.dynamic_exe)
            self.assertNotIn("DISPATCH", proc.stdout)
            self.assertIn("ERROR: muse-glimmer --draft:", proc.stderr)

    def test_muse_wide_benchmark_requires_explicit_capacity(self):
        env = {"TEST_DETECTED_ARCH": "muse-glimmer"}
        for binary in (self.exe, self.dynamic_exe):
            with self.subTest(binary=binary.name):
                for slots in (1, 2):
                    p = self.cli("--slots", str(slots), "--wide-bench", "4", "--print-dispatch",
                                 env=env, code=2, binary=binary)
                    self.assertIn("muse-glimmer needs", p.stderr)
                    self.assertNotIn("DISPATCH ", p.stdout)
                p = self.cli("--slots", "4", "--wide-bench", "4", "--print-dispatch", env=env, binary=binary)
                self.assertIn("DISPATCH ", p.stdout)

    def test_muse_print_dispatch_accepts_valid_dflash_draft(self):
        env = {"TEST_DETECTED_ARCH": "muse-glimmer"}
        with tempfile.TemporaryDirectory() as work:
            draft = Path(work) / "dflash-draft.gguf"
            muse_draft_fixture(draft)
            for binary in (self.exe, self.dynamic_exe):
                with self.subTest(binary=binary.name):
                    proc = self.cli("--draft", str(draft), "--print-dispatch", env=env, binary=binary)
                    self.assertIn("DISPATCH ", proc.stdout)
                    self.assertIn(f"dflash={draft} ", proc.stdout)
                    self.assertNotIn("ERROR", proc.stderr)

    def test_muse_multislot_rejects_non_greedy_sampling(self):
        """Issue #712: Muse Phase A (--slots > 1) is greedy-only and fails before dispatch/load."""
        env = {"TEST_DETECTED_ARCH": "muse-glimmer"}
        non_greedy = [
            ("--temp", "0.7"),
            ("--temp", "0.05", "--top-p", "0.9"),
            ("--repeat-penalty", "1.15"),
            ("--temp", "0", "--repeat-penalty", "1.2"),
        ]
        for binary in (self.exe, self.dynamic_exe):
            with self.subTest(binary=binary.name):
                for flags in non_greedy:
                    for slots in (2, 4, 8):
                        with self.subTest(flags=flags, slots=slots, mode="print-dispatch"):
                            p = self.cli("--slots", str(slots), *flags, "--print-dispatch",
                                         code=2, env=env, binary=binary)
                            self.assertNotIn("DISPATCH", p.stdout)
                            self.assertIn(f"--slots {slots} (Phase A)", p.stderr)
                            self.assertIn("greedy decoding only", p.stderr)
                        with self.subTest(flags=flags, slots=slots, mode="serve-preload"):
                            # fake.gguf does not exist: exit 2 with this guard proves rejection before weight load.
                            p = self.cli("--slots", str(slots), *flags, "--serve",
                                         code=2, env=env, binary=binary)
                            self.assertNotIn("DISPATCH", p.stdout)
                            self.assertIn(f"--slots {slots} (Phase A)", p.stderr)
                            self.assertIn("greedy decoding only", p.stderr)

                # Single-slot Muse (explicit --slots 1 and default slots) keeps legitimate sampling.
                for slot_args in (("--slots", "1"), ()):
                    p = self.cli(*slot_args, "--temp", "0.7", "--top-p", "0.9", "--print-dispatch",
                                 env=env, binary=binary)
                    self.assertIn("DISPATCH ", p.stdout)
                    self.assertIn(" slots=1 ", p.stdout)
                    self.assertNotIn("ERROR", p.stderr)

                # Multi-slot Muse with default / greedy / neutral sampling stays allowed.
                for slots in (2, 4, 8):
                    for neutral in ((), ("--temp", "0"), ("--temp", "0", "--top-p", "1", "--repeat-penalty", "1"),
                                    ("--temp", "0", "--repeat-penalty", "1.3", "--repeat-last-n", "0")):
                        with self.subTest(slots=slots, neutral=neutral):
                            p = self.cli("--slots", str(slots), *neutral, "--print-dispatch",
                                         env=env, binary=binary)
                            self.assertIn("DISPATCH ", p.stdout)
                            self.assertIn(f" slots={slots} ", p.stdout)
                            self.assertNotIn("greedy decoding only", p.stderr)

                # Non-greedy sampling on other architectures is untouched by the Muse guard.
                p = self.cli("--temp", "0.7", "--print-dispatch",
                             env={"TEST_DETECTED_ARCH": "qwen3"}, binary=binary)
                self.assertIn("DISPATCH ", p.stdout)

        # Xe-LPG keeps its --slots 1 ceiling (most_slots = 1) before the Phase A sampling guard.
        src = (ARCANE / "tools/b70_engine.cpp").read_text()
        muse_block = src[src.index('\n    if (detected_arch == "muse-glimmer") {') + 1:]
        muse_block = muse_block[:muse_block.index("    // Wave-13B: Gemma-4 tensor parallel")]
        self.assertIn("constexpr int most_slots = 1;", muse_block)
        self.assertLess(muse_block.index("constexpr int most_slots = 1;"),
                        muse_block.index("supports greedy decoding only"))

    def test_caller_flags(self):
        planner = ast.parse((ARCANE.parent / "cli/b70_cli/planner.py").read_text())
        server = ast.parse((ARCANE / "serve/universal_server.py").read_text())
        planned = flags_in(planner, "Inkling2Adapter._plan_universal", "B70UniversalAdapter.plan",
                           "_maybe_native_tokenizer_helper", "serving_flags", "build_launch_plan")
        worker = flags_in(server, "EngineWorker.__init__", "_deepseek41_offload_args")
        # The planner invokes the HTTP server. Only EngineWorker builds b70_engine argv.
        self.assertLessEqual(planned, flags_in(server, "build_arg_parser"))
        self.assertTrue({"--replica-cards", "--cards", "--model"} <= planned)
        values = {
            "--model": "a.gguf", "--card": "1", "--cards": "0,1", "--ctx": "512", "--kv": "f16",
            "--serve": None, "--ple": "p.gguf", "--mtp-weights": "m.gguf", "--mode": "lossless",
            "--speed-topk": "6", "--speed-delta": "0.5", "--decode-wire": "f32", "--p2p": "off",
            "--mtp": "2", "--lookup": "1", "--mtp-adaptive": None, "--mtp-tau": "0.9",
            "--mtp-tau-cum": "0.8", "--slots": "2", "--dflash": "draft", "--spec": "3",
            "--draft": "d.gguf", "--vision": "v.gguf", "--lora": "l.gguf:0.5",
            "--prefix-cache-dir": "cache", "--prefix-cache-max-bytes": "536870912",
            "--embed-host": None, "--no-embed-host": None, "--moe-host-gb": "auto",
            "--xeh": "auto", "--prefill-borrow": None, "--no-prefill-borrow": None,
            "--audio": "a.gguf", "--tts": "t.gguf", "--token2wav": "t2w",
        }
        self.assertEqual(worker, set(values))
        for flag, value in values.items():
            with self.subTest(flag=flag):
                setup = []
                if flag.startswith("--prefix-cache-"):
                    setup = ["--serve"]
                    if flag == "--prefix-cache-max-bytes":
                        setup += ["--prefix-cache-dir", values["--prefix-cache-dir"]]
                self.cli(*setup, flag, *([] if value is None else [value]))

    def test_prefix_cache_budget_requires_directory(self):
        proc = self.cli("--serve", "--prefix-cache-max-bytes", "536870912", code=2)
        self.assertIn("--prefix-cache-max-bytes needs --prefix-cache-dir", proc.stderr)

    def test_unknown_option(self):
        for flag in ("--bogus-flag", "--bogus-flag=1"):
            proc = self.cli("--serve", flag, code=2)
            self.assertIn(f"unknown option: {flag}", proc.stderr)
        self.cli("--prompt", "--bogus-flag", "--ple-vram=partial", "--p2p=off")

    def test_replica_cards(self):
        self.cli("--replica-cards", "00,01;02,3")
        for groups in ("1;01", "0,001;2,1", "01,1"):
            proc = self.cli("--replica-cards", groups, code=2)
            self.assertIn("--replica-cards", proc.stderr)
            self.assertIn("card 1 is listed twice", proc.stderr)

    def test_inkling_q4_kv_dispatch_and_labels(self):
        """Issue #612: B70_INK_WIDE_KV_Q4=1 must report q4 on wide Q8 KV only, never on lossless or f16."""
        base = {"TEST_DETECTED_ARCH": "inkling2"}
        cases = [
            (("B70_INK_WIDE_KV_Q4", "0"), ("--slots", "4", "--mode", "balanced", "--kv", "q8_0"), "q8_0"),
            (("B70_INK_WIDE_KV_Q4", "1"), ("--slots", "4", "--mode", "balanced", "--kv", "q8_0"), "q4"),
            (("B70_INK_WIDE_KV_Q4", "1"), ("--slots", "4", "--mode", "balanced"), "q4"),
            (("B70_INK_WIDE_KV_Q4", "0"), ("--slots", "4", "--mode", "lossless"), "f16"),
            (("B70_INK_WIDE_KV_Q4", "1"), ("--slots", "4", "--mode", "lossless"), "f16"),
            (("B70_INK_WIDE_KV_Q4", "1"), ("--slots", "4", "--mode", "balanced", "--kv", "f16"), "f16"),
            (("B70_INK_WIDE_KV_Q4", "1"), ("--mode", "balanced", "--kv", "q8_0"), "f16"),
            (("B70_INK_WIDE_KV_Q4", "1"), ("--slots", "4", "--mode", "speed", "--kv", "q8_0"), "q4"),
            (("B70_INK_WIDE_KV_Q4", "true"), ("--slots", "4", "--mode", "balanced", "--kv", "q8_0"), "q8_0"),
        ]
        for (ek, ev), flags, expected in cases:
            with self.subTest(env=(ek, ev), flags=flags):
                p = self.cli(*flags, "--print-dispatch", env={**base, ek: ev})
                self.assertIn(f" kv={expected} ", p.stdout)
        # Handshake, WIDE_DECODE and single-stream reports all read the effective engine_kv_name().
        engine_src = (ARCANE / "tools/b70_engine.cpp").read_text()
        self.assertIn('const char* kv_str = engine_kv_name(eng);', engine_src)
        self.assertIn('engine_kv_name(eng), eng.cards.size()', engine_src)
        self.assertNotIn('if constexpr (std::is_same_v<Engine, CliInklingEngine>) kv_str =', engine_src)
        self.assertNotIn('return e.q8_kv ? "q8_0" : "f16";', engine_src)

    def test_inkling_forced_wide_1slot_kv_labels(self):
        """Issue #625: forced-wide 1-slot dynamic workers report Q4 KV from live q8_kv, not wide_slots > 1."""
        base = {"TEST_DETECTED_ARCH": "inkling2"}
        serve_cases = [
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide", "--slots", "1", "--mode", "balanced", "--kv", "q8_0"), "q4"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide", "--slots", "1", "--mode", "balanced"), "q4"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide", "--slots", "1", "--mode", "speed", "--kv", "q8_0"), "q4"),
            ({"B70_INK_WIDE_KV_Q4": "0"}, ("--wide", "--slots", "1", "--mode", "balanced", "--kv", "q8_0"), "q8_0"),
            ({"B70_INK_WIDE_KV_Q4": "true"}, ("--wide", "--slots", "1", "--mode", "balanced", "--kv", "q8_0"), "q8_0"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide", "--slots", "1", "--mode", "balanced", "--kv", "f16"), "f16"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide", "--slots", "1", "--mode", "lossless", "--kv", "q8_0"), "f16"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide", "--slots", "1", "--mode", "lossless"), "f16"),
            # Ordinary flat single-sequence (--slots 1 without --wide) keeps FP16 KV.
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--slots", "1", "--mode", "balanced", "--kv", "q8_0"), "f16"),
        ]
        for extra_env, flags, expected in serve_cases:
            with self.subTest(kind="serve", env=extra_env, flags=flags):
                p = self.cli(*flags, "--serve", "--tokens", "2",
                             env={**base, **extra_env}, binary=self.dynamic_exe)
                ready = [line for line in p.stdout.splitlines() if line.startswith("@@READY ")]
                self.assertEqual(len(ready), 1, p.stdout)
                self.assertIn(f" kv={expected} ", ready[0] + " ")
                self.assertIn(" slots=1 ", ready[0] + " ")

        bench_cases = [
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide-bench", "1", "--mode", "balanced", "--kv", "q8_0"), "q4"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide", "--wide-bench", "1", "--slots", "1", "--mode", "balanced"), "q4"),
            ({"B70_INK_WIDE_KV_Q4": "0"}, ("--wide-bench", "1", "--mode", "balanced", "--kv", "q8_0"), "q8_0"),
            ({"B70_INK_WIDE_KV_Q4": "yes"}, ("--wide-bench", "1", "--mode", "balanced", "--kv", "q8_0"), "q8_0"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide-bench", "1", "--mode", "balanced", "--kv", "f16"), "f16"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide-bench", "1", "--mode", "lossless"), "f16"),
            ({"B70_INK_WIDE_KV_Q4": "1"}, ("--wide-bench", "4", "--mode", "balanced", "--kv", "q8_0"), "q4"),
        ]
        for extra_env, flags, expected in bench_cases:
            with self.subTest(kind="wide-bench", env=extra_env, flags=flags):
                p = self.cli(*flags, "--tokens", "2", env={**base, **extra_env}, binary=self.dynamic_exe)
                lines = [line for line in p.stdout.splitlines() if line.startswith("WIDE_DECODE ")]
                self.assertEqual(len(lines), 1, p.stdout)
                self.assertIn(f"[kv={expected},", lines[0])

        # Source guard: the dynamic overload keys off live q8_kv and env, never wide_slots > 1.
        engine_src = (ARCANE / "tools/b70_engine.cpp").read_text()
        self.assertNotIn("eng.wide_slots > 1 && ink_wide_q4_kv_env", engine_src)

    def test_decode_rate(self):
        for count, first, emitted, rate in [(0, 7, 0, "0.00"), (1, 7, 1, "0.00"),
                                            (8, 2, 1, "0.00"), (4, 7, 4, "300.00")]:
            with self.subTest(gen=count, first=first):
                proc = self.cli("--tokens", str(first), "--gen", str(count))
                self.assertIn(f"DECODE  {emitted} tok in 10.00 ms ({rate} tok/s) "
                              "[kv=f16, tp=1, slots=1, mtp=0, mode=lossless]", proc.stdout.splitlines())


if __name__ == "__main__":
    unittest.main()
