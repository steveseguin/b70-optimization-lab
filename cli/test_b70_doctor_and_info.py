"""Offline checks for doctor and the single-sequence memory estimates."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock

from b70_cli import catalog, hardware, main, planner


GIB = 1024**3


def gpu(index=0, **kwargs):
    return hardware.GpuInfo(index, f"0000:{index:02x}:00.0", "0x8086", "0xe223", "B70", True, 32, **kwargs)


def write_gguf(path, arch, **fields):
    """Small header with scalar and per-layer array metadata, no tensor payload."""
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    with path.open("wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1 + len(fields)))
        f.write(string("general.architecture") + struct.pack("<I", 8) + string(arch))
        for key, value in fields.items():
            f.write(string(f"{arch}.{key}"))
            if isinstance(value, list):
                f.write(struct.pack("<IIQ", 9, 4, len(value)))
                f.write(struct.pack(f"<{len(value)}I", *value))
            else:
                f.write(struct.pack("<II", 4, value))
    return path


class OfflineCase(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(hardware.os.environ, {"B70_HOME": str(self.root)}, clear=True))
        for name in ("sample_gpus_with_telemetry", "read_gpu_telemetry"):
            self.patch(hardware, name, side_effect=AssertionError("live telemetry"))

    def patch(self, module, name, **kwargs):
        return self.enterContext(mock.patch.object(module, name, **kwargs))

    def cli(self, *argv, error=False):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main.main(list(map(str, argv)))
        self.assertEqual(code, int(error), stderr.getvalue())
        if error:
            self.assertEqual(stdout.getvalue(), "")
            return stderr.getvalue()
        self.assertEqual(stderr.getvalue(), "")
        return json.loads(stdout.getvalue()) if "--json" in argv else stdout.getvalue()


class TestPassiveDoctor(OfflineCase):
    def setUp(self):
        super().setUp()
        self.patch(hardware, "PCI_DEVICES", new=self.root / "pci")
        self.patch(hardware, "get_locks_dir", return_value=self.root / "locks")
        self.patch(hardware, "ONEAPI_LIB_CANDIDATES", new=())
        self.patch(hardware, "parse_glibc_version", return_value=("2.39", True))
        self.server_python = self.patch(hardware, "find_server_python", return_value="/python")
        self.patch(hardware, "find_llama_server", return_value=None)
        self.patch(hardware, "find_ctxkeeper", return_value=None)
        self.patch(hardware.shutil, "disk_usage", return_value=SimpleNamespace(free=80 * GIB))
        self.which = self.patch(hardware.shutil, "which", return_value=None)
        self.loader = self.patch(subprocess, "check_output", return_value="")
        self.process = self.patch(subprocess, "run", return_value=SimpleNamespace(stdout=""))
        self.inkling = self.patch(main, "find_installed_inkling2_engine", return_value=None)
        self.bundle = self.patch(main, "find_installed_universal_engine", return_value=None)
        self.memory = self.patch(hardware, "_read_meminfo_gib", return_value={
            "MemTotal": 16, "MemAvailable": 8, "SwapFree": 0, "SwapTotal": 0,
        })
        self.slot = hardware.PCI_DEVICES / gpu().pci_slot
        self.slot.mkdir(parents=True)
        for name, value in (("vendor", "0x8086"), ("device", "0xe223"), ("class", "0x030000")):
            (self.slot / name).write_text(value)

    def _inkling_bundle(self, *, native):
        self.inkling.return_value = self.bundle.return_value = self.root
        for name in ("bin/b70_engine", "server.py", "serve/universal_server.py"):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.touch()
        (self.root / "manifest.json").write_text(json.dumps({"inkling_native_serve": native}))

    def test_fresh_and_native_doctor_skip_legacy_python_install(self):
        self.patch(hardware, "_neo_version", return_value=None)
        self.server_python.return_value = None
        for state in ("fresh", "native"):
            with self.subTest(state=state):
                if state == "native":
                    self._inkling_bundle(native=True)
                status = self.cli("doctor", "--fix", "--json")
                self.assertIsNone(status["server_python"])
                self.assertEqual(status["warnings"], [])
                self.assertEqual(status["fixes"], [])
                self.assertIn("Python standard library", self.cli("doctor"))
                self.process.assert_not_called()

    def test_legacy_unified_bundle_warns_and_can_fix_python(self):
        self.patch(hardware, "_neo_version", return_value=None)
        self.server_python.return_value = None
        self._inkling_bundle(native=False)
        status = self.cli("doctor", "--json")
        self.assertIn("aiohttp", status["warnings"][0])
        self.assertIn("venv", status["fixes"][0])
        self.process.assert_not_called()
        self.server_python.side_effect = [None, "/fixed/python"]
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(StringIO()):
            self.assertEqual(main.main(["doctor", "--fix", "--json"]), 0)
        self.assertEqual(self.process.call_count, 2)
        self.assertIn("venv", self.process.call_args_list[0].args[0])
        self.assertIn("aiohttp", self.process.call_args_list[1].args[0])
        fixed = json.loads(output.getvalue())
        self.assertEqual(fixed["server_python"], "/fixed/python")
        self.assertEqual(fixed["warnings"], [])
        self.assertEqual(fixed["fixes"], [])

    def test_bar_resources_are_only_statted_once_and_largest_wins(self):
        original_stat, original_open = Path.stat, Path.open
        calls = []

        def stat(path, *args, **kwargs):
            if path.name.startswith("resource"):
                calls.append(path.name)
                return SimpleNamespace(st_size={"resource0": 16 << 20, "resource2": 32 * GIB}[path.name])
            return original_stat(path, *args, **kwargs)

        def guarded_open(path, *args, **kwargs):
            self.assertFalse(path.name.startswith("resource"))
            self.assertFalse({"fdinfo", "hwmon"}.intersection(path.parts))
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, "stat", stat), mock.patch.object(Path, "open", guarded_open):
            result = self.cli("doctor", "--json")
        self.assertEqual(calls, ["resource0", "resource2"])
        self.assertEqual(result["gpus"][0]["rebar"], {"aperture_bytes": 32 * GIB, "full_vram": True})
        self.assertEqual(result["free_b70_cards"], [0])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["fixes"], [])
        self.assertFalse(result["level_zero"]["ok"])
        self.assertFalse(result["ffmpeg"]["ok"])
        self.assertFalse(result["asr_helper"]["ok"])
        self.memory.assert_called_once()

    def test_filtered_doctor_identifies_inventory_and_keeps_pci_address(self):
        for key in ("ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR", "SYCL_DEVICE_FILTER"):
            with self.subTest(key=key), mock.patch.dict(hardware.os.environ, {key: "filter-value"}):
                result = self.cli("doctor", "--json")
                warning = next(w for w in result["warnings"] if "GPU filters" in w)
                self.assertIn(key, warning)
                self.assertNotIn("filter-value", warning)
                self.assertEqual(result["gpus"][0]["pci_slot"], self.slot.name)
                self.assertEqual(result["free_b70_cards"], [0])
                output = self.cli("doctor")
                self.assertIn("PCI inventory IDs (not verified runtime ordinals)", output)
                self.assertIn(warning, output)

    def test_windows_level_zero_indices_are_not_pci_inventory_ids(self):
        self.patch(hardware, "WINDOWS", new=True)
        self.patch(main, "WINDOWS", new=True)
        self.patch(hardware, "msvcrt", new=None, create=True)
        self.loader.return_value = "[level_zero:gpu:3] Intel(R) Level-Zero, Intel(R) Arc(TM) Pro B70 [0xe223]"
        self.patch(hardware, "read_mem_gib", return_value=(16, 8))
        with mock.patch.dict(hardware.os.environ, {"SYCL_DEVICE_FILTER": "filter-value"}):
            output = self.cli("doctor")
        self.assertIn("[3] level_zero:3", output)
        self.assertNotIn("PCI inventory IDs (not verified runtime ordinals)", output)
        self.assertIn("SYCL_DEVICE_FILTER", output)

    def test_small_aperture_and_low_headroom(self):
        with (self.slot / "resource0").open("wb") as f:
            f.truncate(256 << 20)
        self.memory.return_value.update(MemAvailable=1.5, SwapTotal=4.0, SwapFree=0.1)
        result = self.cli("doctor", "--json")
        self.assertEqual(result["ram_gib"], {"total": 16, "available": 1.5})
        self.assertEqual(result["swap_gib"], {"total": 4, "free": 0.1})
        self.assertFalse(result["gpus"][0]["rebar"]["full_vram"])
        for label in ("PCI inventory ID 0", "Resizable BAR", "RAM", "swap"):
            self.assertIn(label, " ".join(result["warnings"]))
        text = self.cli("doctor")
        self.assertIn("0.25 GiB (limited)", text)
        self.assertIn("0.1 GiB free", text)

    def test_no_intel_cards_preserves_driver_advice_and_swap_disabled(self):
        (self.slot / "vendor").write_text("0x1234")
        with mock.patch.object(hardware, "read_bar_aperture_bytes") as bar:
            result = self.cli("doctor", "--json")
        bar.assert_not_called()
        self.assertEqual(result["gpus"], [])
        self.assertEqual(result["b70_count"], 0)
        self.assertIn("No Intel Arc Pro B70", result["warnings"][0])
        self.assertIn("Level Zero", result["fixes"][0])
        self.assertIn("Host swap     : disabled", self.cli("doctor"))

    def test_library_path_without_loader_cache_and_invalid_asr_override(self):
        self.loader.side_effect = FileNotFoundError
        hardware.os.environ["LD_LIBRARY_PATH"] = str(self.root)
        for library in ("libze_loader.so.1", "libze_intel_gpu.so"):
            (self.root / library).touch()
        self.bundle.return_value = self.root
        (self.root / "serve").mkdir()
        (self.root / "serve/audio_helper_server.py").touch()
        hardware.os.environ["ARCANE_ASR_PYTHON"] = "/missing"
        result = self.cli("doctor", "--json")
        self.assertTrue(result["level_zero"]["ok"])
        self.assertFalse(result["asr_helper"]["ok"])
        self.assertIn("interpreter", result["asr_helper"]["detail"])
        self.assertEqual(result["warnings"], [])
        self.process.assert_called_once()

    def test_missing_permissions_or_packages_are_unknown(self):
        self.loader.side_effect = FileNotFoundError
        self.process.side_effect = subprocess.TimeoutExpired("dpkg-query", 3)
        self.memory.return_value = {}
        result = self.cli("doctor", "--json")
        self.assertIsNone(result["gpus"][0]["rebar"]["full_vram"])
        self.assertIsNone(result["level_zero"]["neo_version"])
        self.assertIsNone(result["swap_gib"]["free"])
        self.assertEqual(result["warnings"], [])
        text = self.cli("doctor")
        for label in ("Level Zero", "NEO package unknown", "FFmpeg", "ASR helper", "Resizable BAR"):
            self.assertIn(label, text)

    def test_runtime_paths_neo_and_asr_dependencies_without_gpu_imports(self):
        self.loader.return_value = ("libze_loader.so.1 (libc6) => /test/libze_loader.so.1\n"
                                    "libze_intel_gpu.so.1 => /test/libze_intel_gpu.so.1\n")
        self.bundle.return_value = self.root
        (self.root / "serve").mkdir()
        (self.root / "serve/audio_helper_server.py").touch()
        hardware.os.environ["ARCANE_ASR_PYTHON"] = "asr-python"
        self.which.side_effect = lambda name: "/test/" + name
        self.process.side_effect = [
            SimpleNamespace(stdout="libze-intel-gpu1 installed 26.22.1\n", returncode=1),
            SimpleNamespace(stdout="\n"),
        ]
        result = self.cli("doctor", "--json")
        self.assertEqual(result["level_zero"], {
            "ok": True, "loader": "/test/libze_loader.so.1",
            "intel_gpu": "/test/libze_intel_gpu.so.1", "neo_version": "26.22.1",
        })
        self.assertEqual(result["ffmpeg"], {"ok": True, "path": "/test/ffmpeg", "ffprobe": "/test/ffprobe"})
        self.assertTrue(result["asr_helper"]["ok"])
        self.loader.assert_called_once()
        probe = self.process.call_args.args[0]
        self.assertEqual(probe[0], "/test/asr-python")
        self.assertIn("find_spec", probe[-1])
        self.assertNotIn("import torch", probe[-1])
        self.process.side_effect = [SimpleNamespace(stdout=""), SimpleNamespace(stdout="transformers\n")]
        missing = self.cli("doctor", "--json")
        self.assertFalse(missing["asr_helper"]["ok"])
        self.assertIn("transformers", missing["asr_helper"]["detail"])
        self.assertEqual(missing["warnings"], [])


class TestMemorySnapshot(TestCase):
    def test_meminfo_snapshot_includes_swap_and_keeps_ram_contract(self):
        with mock.patch.object(Path, "read_text", return_value=(
            "MemTotal: 16777216 kB\nMemAvailable: 4194304 kB\nSwapFree: 1048576 kB\nSwapTotal: 2097152 kB\n"
        )) as read:
            snapshot = hardware._read_meminfo_gib()
            self.assertEqual(hardware.read_mem_gib(snapshot), (16, 4))
            self.assertEqual((snapshot["SwapTotal"], snapshot["SwapFree"]), (2, 1))
            read.assert_called_once()

    def test_bad_or_missing_meminfo(self):
        with mock.patch.object(Path, "read_text", return_value="MemTotal: unknown\nSwapFree:\n"):
            self.assertEqual(hardware._read_meminfo_gib(), {})
        with mock.patch.object(Path, "read_text", side_effect=PermissionError):
            self.assertEqual(hardware.read_mem_gib(), (0, 0))


class TestModelInfo(OfflineCase):
    def setUp(self):
        super().setUp()
        self.cards = self.patch(planner, "detect_intel_gpus", return_value=[
            gpu(0, busy=True), gpu(1), gpu(2), gpu(3), gpu(4),
        ])
        self.patch(catalog, "get_model_search_dirs", return_value=[self.root])
        for module, names in (
            (main, ("_ensure_model_present", "pull_model", "build_launch_plan", "start_worker", "run_doctor")),
            (planner, ("find_installed_inkling2_engine", "find_installed_universal_engine",
                       "install_inkling2_release", "install_universal_release", "find_llama_server")),
            (subprocess, ("Popen",)),
        ):
            for name in names:
                self.patch(module, name, side_effect=AssertionError(f"info called {name}"))

    def info(self, model, *options):
        result = self.cli("info", model, *options, "--json")
        # A suggested command must round-trip through the real launch parser.
        argv = shlex.split(result["launch_command"])
        self.assertEqual(argv[:2], ["b70", "run"])
        parsed = main.build_parser().parse_args(argv[1:])
        self.assertEqual(parsed.model, str(model))
        opts = main._opts_from_args(parsed)
        self.assertEqual((opts.quality, opts.ctx), (result["mode"], result["ctx"]))
        self.assertEqual(opts.cards or [], result["cards"])
        return result

    def test_grouped_query_kv_noncontiguous_ranks_and_quoted_path(self):
        model = write_gguf(self.root / "Bob's $model.gguf", "llama", **{
            "block_count": 32, "embedding_length": 4096, "attention.head_count": 32,
            "attention.head_count_kv": 8, "context_length": 65536,
        })
        result = self.info(model, "--cards", "4, 2", "--ctx", "64k")
        self.assertEqual(result["recommended_cards"], 1)
        self.assertEqual(result["cards"], [4, 2])
        self.assertEqual(result["kv_dtype"], "FP16")
        self.assertEqual(result["kv_per_rank_gib"], 4)
        self.assertTrue(result["fits_vram"])
        self.assertAlmostEqual(result["weights_per_rank_gib"], model.stat().st_size / (2 * GIB))
        self.assertEqual(result["headroom_per_rank_gib"], 28 - result["weights_per_rank_gib"])
        self.assertEqual(result["drafter"]["kind"], "PromptLookup")
        self.assertIn("--lookup", result["launch_command"])
        text = self.cli("info", model, "--cards", "4,2", "--ctx", "64k")
        self.assertIn("Headroom    28.00 GiB before workspace reserve", text)
        for label in ("Weights", "KV cache", "Headroom", "Recommended", "PromptLookup", result["launch_command"]):
            self.assertIn(label, text)

    def test_filtered_info_marks_command_unchecked_without_changing_estimate(self):
        for options in ((), ("--cards", "4",)):
            expected = self.info("qwen4", *options)
            with self.subTest(options=options), mock.patch.dict(hardware.os.environ, {
                "ZE_AFFINITY_MASK": "4", "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu",
            }):
                result = self.info("qwen4", *options)
                warning = result["warnings"].pop()
                self.assertIn("ZE_AFFINITY_MASK, ONEAPI_DEVICE_SELECTOR", warning)
                self.assertIn("suggested command has not been checked", warning)
                self.assertIn(warning, self.cli("info", "qwen4", *options))
                self.assertEqual(result, expected)

    def test_catalog_offline_defaults_no_cards_and_mode(self):
        self.cards.return_value = []
        result = self.info("inkling")
        self.assertEqual((result["ctx"], result["mode"]), (65536, "lossless"))
        self.assertFalse(result["model"]["installed"])
        self.assertEqual(result["cards"], [])
        self.assertEqual(result["weights_per_rank_gib"], 15733755232 / GIB)
        self.assertEqual(result["kv_per_rank_gib"], 2 + 160 / 1024)
        self.assertEqual(result["drafter"]["kind"], "DFlash-2")
        self.assertNotIn("--draft", result["launch_command"])
        long = self.info("inkling", "--ctx", "1m", "--mode", "balanced")
        self.assertEqual(long["kv_dtype"], "FP16")
        self.assertEqual(long["recommended_cards"], 2)
        self.assertIn("--gpus 2", long["launch_command"])
        self.assertIn("Catalog", " ".join(long["warnings"]))

    def test_catalog_split_sizes_and_manual_deficit(self):
        result = self.info("qwen4", "--cards", "3", "--mode", "speed")
        self.assertEqual(result["rank_count"], 1)
        self.assertEqual(result["recommended_cards"], 2)
        self.assertEqual(result["weights_per_rank_gib"], (24719106144 + 11520258240) / GIB)
        self.assertLess(result["headroom_per_rank_gib"], 0)
        self.assertFalse(result["fits_vram"])
        self.assertEqual(result["kv_dtype"], "Q8_0")
        self.assertEqual(result["drafter"]["kind"], "MTP")
        self.assertNotIn("--draft", result["launch_command"])
        self.assertEqual(self.info("qwen4")["cards"], [1, 2])

    def test_context_moves_recommendation_through_supported_rank_counts(self):
        path = write_gguf(self.root / "gqa.gguf", "llama", **{
            "block_count": 32, "attention.head_count_kv": 8, "attention.key_length": 128,
            "context_length": 1048576,
        })
        for ctx, recommended in (("128k", 1), ("384k", 2), ("768k", 4), ("2m", None)):
            with self.subTest(ctx=ctx):
                result = self.info(path, "--ctx", ctx)
                self.assertEqual(result["recommended_cards"], recommended)
                self.assertEqual(result["fits_vram"], recommended is not None)
        self.assertLess(result["headroom_per_rank_gib"], 0)
        self.assertIn("No supported card count", " ".join(result["warnings"]))

    def test_qwen4_only_excludes_a_confirmed_streamed_embedding_shard(self):
        first = write_gguf(self.root / "q4-00001-of-00002.gguf", "qwen4exp")
        second = self.root / "q4-00002-of-00002.gguf"
        for name in (b"per_layer_token_embd.weight", b"token_embd.weight"):
            second.write_bytes(struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
                               + struct.pack("<IQIQ", 1, 16, 1, 0))
            result = self.info(first)
            size = first.stat().st_size
            if name == b"token_embd.weight":
                size += second.stat().st_size
            self.assertEqual(result["weights_per_rank_gib"], size / GIB)

    def test_safetensors_nested_text_config_and_recurrent_layers(self):
        path = self.root / "Qwen4 model"
        path.mkdir()
        (path / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe", "text_config": {
                "model_type": "qwen4_moe_text", "num_hidden_layers": 4, "num_key_value_heads": 2,
                "head_dim": 256, "max_position_embeddings": 8192, "mtp_num_hidden_layers": 1,
                "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            },
        }))
        for i in (1, 2):
            (path / f"model-{i}.safetensors").write_bytes(b"x" * i)
        vision = path / "mmproj-BF16.gguf"
        vision.touch()
        result = self.info(path, "--ctx", "8k", "--mode", "balanced")
        self.assertEqual(result["vision_path"], str(vision))
        self.assertEqual(result["weights_per_rank_gib"], 3 / GIB)
        self.assertEqual(result["kv_per_rank_gib"], 2 * 2 * 2 * 8 * 34 * 8192 / GIB)
        self.assertEqual(result["context_length"], 8192)
        self.assertEqual(result["drafter"]["kind"], "MTP")
        self.assertEqual(result["cards"], [1])
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "missing"}}))
        self.assertIn("Incomplete safetensors", self.cli("info", path, error=True))

    def test_gguf_split_shards_and_missing_companion(self):
        first = write_gguf(self.root / "model-00001-of-00002.gguf", "qwen3")
        second = self.root / "model-00002-of-00002.gguf"
        self.assertIn("missing", self.cli("info", first, error=True))
        second.write_bytes(b"small")
        result = self.info(first)
        self.assertEqual(result["weights_per_rank_gib"], (first.stat().st_size + 5) / GIB)
        self.assertIsNone(result["kv_per_rank_gib"])
        self.assertIsNone(result["headroom_per_rank_gib"])
        self.assertIsNone(result["fits_vram"])
        self.assertIn("unknown", self.cli("info", first))

    def test_inkling_windowed_kv_and_companions(self):
        path = write_gguf(self.root / "Inkling-2-Mini.gguf", "inkling2", **{
            "block_count": 2, "attention.head_count_kv": [4, 2], "attention.key_length": 128,
            "attention.value_length": 64, "attention.sliding_window": 1024,
            "attention.sliding_window_pattern": [1, 0], "attention.key_length_swa": 64,
            "attention.value_length_swa": 64,
        })
        draft = self.root / "dflash2-Inkling-2-Mini-Q8_0.gguf"
        proj = self.root / "mmproj-BF16.gguf"
        draft.write_bytes(b"draft")
        proj.write_bytes(b"projector")
        result = self.info(path, "--cards", "1,3", "--ctx", "515k", "--mode", "speed")
        self.assertEqual(result["ctx"], 515000)
        self.assertEqual(result["kv_per_rank_gib"], (1024 * 2 * 128 + 515000 * 192) * 2 / GIB)
        self.assertEqual(result["companions_gib"], 14 / GIB)
        self.assertEqual(result["vision_path"], str(proj))
        self.assertEqual(result["drafter"]["path"], str(draft))
        self.assertIn(str(draft), shlex.split(result["launch_command"]))

    def test_matching_mtp_only_and_embedded_precedence(self):
        path = write_gguf(self.root / "Qwen3.8-27B-Q8_0.gguf", "qwen35")
        (self.root / "mtp-Qwen3.8-9B-Q8_0.gguf").touch()
        self.assertNotIn("--draft", self.info(path)["launch_command"])
        draft = self.root / "mtp-Qwen3.8-27B-Q4_0.gguf"
        draft.touch()
        self.assertIn(str(draft), shlex.split(self.info(path)["launch_command"]))
        write_gguf(path, "qwen35", nextn_predict_layers=1)
        embedded = self.info(path)
        self.assertEqual(embedded["drafter"]["source"], "embedded")
        self.assertNotIn("--draft", embedded["launch_command"])

    def test_single_card_only_fallback_and_unknown_sizes(self):
        lfm = write_gguf(self.root / "lfm.gguf", "lfm2", **{
            "block_count": 3, "attention.head_count_kv": [0, 8, 0], "attention.key_length": 64,
        })
        result = self.info(lfm, "--cards", "2,3", "--mode", "speed")
        self.assertEqual(result["cards"], [2])
        self.assertEqual(result["kv_per_rank_gib"], 8192 * 8 * 2 * 2 * 34 / GIB)
        self.assertIn("balanced", " ".join(result["warnings"]))
        remote = self.info("hf:example/repo:unknown.gguf", "--mode", "speed")
        self.assertIsNone(remote["weights_per_rank_gib"])
        self.assertIsNone(remote["drafter"]["kind"])
        self.assertEqual(remote["kv_dtype"], "Q4_0")
        self.assertIn("CPU", " ".join(remote["warnings"]))

    def test_invalid_inputs(self):
        for flag, arg in (("--ctx", "0"), ("--ctx", "-1"), ("--ctx", "bad"), ("--cards", "1,1"),
                          ("--cards", "1,,2"), ("--cards", "-1"), ("--cards", "a")):
            with self.subTest(flag=flag, arg=arg):
                self.assertIn(flag, self.cli("info", "inkling", flag, arg, error=True))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main.build_parser().parse_args(["info", "inkling", "--mode", "turbo"])
        self.assertIn("Unknown model", self.cli("info", "no-such-model", error=True))

    def test_bad_headers_and_inconsistent_dimensions_fail_cleanly(self):
        path = self.root / "bad.gguf"
        path.write_bytes(b"oops")
        self.assertIn("bad magic", self.cli("info", path, "--json", error=True))
        write_gguf(path, "llama", **{
            "block_count": 2, "attention.head_count_kv": [8], "attention.key_length": 128,
        })
        self.assertIn("Incomplete layer metadata", self.cli("info", path, "--json", error=True))
