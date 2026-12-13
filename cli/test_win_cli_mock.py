"""Offline regression tests for Windows CLI behavior and Intel GPU sizing."""
import contextlib
import ctypes
import errno
import importlib
import io
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

CLI = Path(__file__).resolve().parent

SYCL = """[opencl:cpu] Intel CPU
[opencl:gpu] Intel(R) Arc Pro B70 [0xe223]
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero V2, Intel(R) Graphics [0xe20b] 20.2.0 [1.15.37833+4]
[level_zero:gpu][level_zero:2] Intel(R) Level-Zero, Intel(R) Arc(TM) Pro B70 [0xe223]
[level_zero:gpu:3] Intel(R) Level-Zero, Intel(R) Arc(TM) Pro B70 [0xe223]
"""


class WindowsCLI(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.home = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.bin = self.home / "one API"
        self.bin.mkdir()
        stack.enter_context(mock.patch.dict(os.environ, {
            "B70_HOME": str(self.home), "INK_LOCKS": str(self.home),
            "USERPROFILE": str(self.home), "HOME": str(self.home),
            "PATH": f'{self.home};"{self.bin}"',
        }, clear=True))
        self.crt = mock.Mock(LK_NBLCK=2, LK_UNLCK=0)
        # Force a cold package import. Keep the real host subprocess module loaded.
        stack.enter_context(mock.patch.object(sys, "platform", "win32"))
        stack.enter_context(mock.patch.object(sys, "path", [str(CLI), *sys.path]))
        stack.enter_context(mock.patch.dict(sys.modules, {
            "msvcrt": self.crt, "fcntl": None, "termios": None, "pwd": None,
            "grp": None, "resource": None, "posix": None, "tty": None,
        }))
        for key in list(sys.modules):
            if key == "b70_cli" or key.startswith("b70_cli."):
                del sys.modules[key]
        self.probe = stack.enter_context(mock.patch.object(subprocess, "check_output", return_value=SYCL))
        self.run = stack.enter_context(mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=1)))
        self.popen = stack.enter_context(mock.patch.object(subprocess, "Popen", side_effect=AssertionError("real child")))
        self.kill = stack.enter_context(mock.patch.object(os, "kill"))
        for name in ("killpg", "getpgid", "confstr"):
            stack.enter_context(mock.patch.object(os, name, create=True, side_effect=AssertionError(name)))
        self.main = importlib.import_module("b70_cli.main")
        self.hw = importlib.import_module("b70_cli.hardware")
        # On native Windows platform.release() can run "ver" through the GPU probe mock.
        stack.enter_context(mock.patch.object(self.hw.platform, "release", return_value="11"))
        stack.enter_context(mock.patch.object(self.hw.shutil, "which", return_value=None))
        self.dl = importlib.import_module("b70_cli.downloader")
        self.plan = importlib.import_module("b70_cli.planner")
        self.daemon = importlib.import_module("b70_cli.daemon")
        self.assertEqual(Path(self.main.__file__).resolve().parent, CLI / "b70_cli")
        self.assertTrue(self.hw.WINDOWS)

    def invoke(self, *args, rc=0):
        with mock.patch.object(sys, "argv", ["b70", *args]), contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_:
            runpy.run_path(str(CLI / "b70"), run_name="__main__")
        self.assertEqual(exit_.exception.code, rc, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_cold_import_all_and_entrypoint(self):
        for file in (CLI / "b70_cli").glob("*.py"):
            importlib.import_module("b70_cli." + file.stem)
        self.assertRegex(self.invoke("--version")[0], r"b70 \d+\.\d+")
        self.assertIn("doctor", self.invoke("--help")[0])
        self.assertTrue(json.loads(self.invoke("list", "--json")[0]))
        self.probe.assert_not_called()

    def test_doctor_windows_dll_search_memory_and_level_zero_order(self):
        for dll in ("sycl9.dll", "ze_loader.dll", "ze_intel_gpu64.dll"):
            (self.bin / dll).touch()
        def memory(pointer):
            status = pointer._obj
            self.assertEqual(status.length, 64)
            status.total, status.available = 32 << 30, 15 << 30
            return 1
        fake = mock.Mock()
        fake.kernel32.GlobalMemoryStatusEx.side_effect = memory
        with mock.patch.object(ctypes, "windll", fake, create=True):
            report = json.loads(self.invoke("doctor", "--json")[0])
        self.assertEqual(report["free_b70_cards"], [2, 3])
        self.assertEqual(report["ram_gib"], {"available": 15, "total": 32})
        self.assertEqual([g["device"] for g in report["gpus"]], ["0xe20b", "0xe223", "0xe223"])
        self.assertEqual([g["gpu_profile"] for g in report["gpus"]], ["b580", "b70", "b70"])
        self.assertEqual([g["safe_vram_gib"] for g in report["gpus"]], [10.5, 28, 28])
        self.assertTrue(all(g["rebar"]["full_vram"] is None for g in report["gpus"]))
        self.assertEqual(report["sycl_runtime"]["path"], str(self.bin / "sycl9.dll"))
        self.assertTrue(report["level_zero"]["ok"])
        self.assertEqual(self.probe.call_args.args[0], ["sycl-ls"])
        self.assertGreater(self.probe.call_args.kwargs["timeout"], 0)
        text = self.invoke("doctor")[0]
        self.assertNotIn("glibc", text)
        self.assertNotIn("auto-download", text)
        self.assertIn("2 Arc Pro B70", text)

    def test_multi_gpu_sizing_uses_selected_profile_and_preserves_indices(self):
        auto = json.loads(self.invoke("info", "qwen4", "--json")[0])
        self.assertEqual((auto["cards"], auto["gpu_profile"]), ([2, 3], "b70"))
        selected = json.loads(self.invoke("info", "qwen4", "--cards", "0", "--json")[0])
        self.assertEqual((selected["gpu_profile"], selected["build_target"]), ("b580", "intel_gpu_bmg_g21"))
        self.assertEqual(selected["safe_budget_per_rank_gib"], 10.5)
        self.assertFalse(selected["fits_vram"])
        self.assertEqual(selected["model_suggestions"][0]["id"], "qwen3.5-9b")

    def test_plain_sycl_name_and_pci_priority(self):
        self.probe.return_value = ("[level_zero:gpu] Intel Arc Pro B70\n"
                                   "[level_zero:gpu] Intel Arc Pro B70 [0xe211]\n")
        self.assertEqual([(g.index, g.is_b70) for g in self.hw.detect_intel_gpus()], [(0, True), (1, False)])

    def test_cim_fallback_never_selects_display_order(self):
        self.probe.side_effect = [subprocess.TimeoutExpired("sycl-ls", 8),
                                  "PCI\\VEN_8086&DEV_E223&SUBSYS_01\nPCI\\VEN_1234&DEV_E223"]
        data = json.loads(self.invoke("doctor", "--json")[0])
        self.assertEqual(data["b70_count"], 1)
        self.assertEqual(data["free_b70_cards"], [])
        self.assertIn("CIM", str(data["warnings"]))
        self.assertEqual(self.probe.call_args.args[0][0], "powershell.exe")

    def test_missing_tools_clean_result_without_msvcrt(self):
        with mock.patch.dict(sys.modules, {"msvcrt": None}):
            importlib.reload(self.hw)
            self.probe.side_effect = FileNotFoundError()
            report = json.loads(self.invoke("doctor", "--json")[0])
            self.assertEqual(report["gpus"], [])
            self.assertIn("msvcrt", str(report["warnings"]))
            dest = self.home / "local.gguf"
            dest.touch()
            self.assertEqual(self.dl.download_file("unused", dest), dest)
            (self.home / "card0.lock").touch()
            self.assertTrue(self.hw._is_card_locked(self.home, 0)[0])

    def test_existing_card_lock_contention_owner_and_release(self):
        (self.home / "card2.lock").touch()
        (self.home / "card2.owner").write_text("local test", encoding="utf-8")
        self.crt.locking.side_effect = [PermissionError(errno.EACCES, "busy"), None, None]
        self.assertEqual(self.hw._is_card_locked(self.home, 2), (True, "local test"))
        self.assertEqual(self.hw._is_card_locked(self.home, 2), (False, ""))
        self.assertEqual([a.args[1:] for a in self.crt.locking.call_args_list], [(2, 1), (2, 1), (0, 1)])

    def test_download_waits_and_unlocks_same_byte_on_exception(self):
        dest = self.home / "local.gguf"
        (self.home / "local.gguf.lock").write_bytes(b"old")
        events = []
        def locking(fd, mode, count):
            events.append((mode, count, os.lseek(fd, 0, os.SEEK_CUR)))
            if len(events) == 1:
                raise PermissionError(errno.EACCES, "busy")
        self.crt.locking.side_effect = locking
        with mock.patch.object(self.hw.time, "sleep") as sleep, \
                mock.patch.object(self.dl, "_download_file_locked", side_effect=ValueError("bad SHA")):
            with self.assertRaisesRegex(ValueError, "bad SHA"):
                self.dl.download_file("unused", dest)
        self.assertEqual(events, [(2, 1, 0), (2, 1, 0), (0, 1, 0)])
        sleep.assert_called_once()
        self.crt.locking.side_effect = OSError(errno.EBADF, "bad descriptor")
        with self.assertRaises(OSError):
            self.dl.download_file("unused", dest)

    def test_windows_home_model_paths_and_environment(self):
        catalog = importlib.import_module("b70_cli.catalog")
        del os.environ["B70_HOME"]
        os.environ.update(LOCALAPPDATA=str(self.home), B70_MODELS_DIR=r"C:\Models;D:\Extra Models")
        self.assertEqual(self.hw.get_b70_home(), self.home / "b70")
        with mock.patch.object(catalog, "load_config", return_value={}), mock.patch.object(Path, "is_dir", return_value=True):
            self.assertEqual(catalog.get_model_search_dirs()[:2], [Path(r"C:\Models"), Path(r"D:\Extra Models")])
        env = self.hw.build_sycl_env({"PATH": "old"})
        self.hw.add_runtime_path(env, self.bin)
        self.assertEqual(env["PATH"], str(self.bin) + ";old")
        self.assertNotIn("LD_LIBRARY_PATH", env)

    def test_local_windows_executables_and_launch_plan(self):
        for name in ("bin/b70_engine.exe", "scripts/on-card.sh", "bin/arcane_tokenizer.exe",
                     "serve/universal_server.py", "model.gguf"):
            file = self.home / name
            file.parent.mkdir(exist_ok=True)
            file.touch()
        (self.home / "serve/universal_server.py").write_text('parser.add_argument("--native-tokenizer-helper")')
        (self.home / "lib").mkdir()
        os.environ["B70_ENGINE_DIR"] = str(self.home)
        with mock.patch.object(os, "access", return_value=True):
            entry = self.main.resolve_model("qwen4-35b-a3b")
            entry.local_path = str(self.home / "model.gguf")
            plan = self.plan.build_launch_plan(entry, self.plan.LaunchOptions(), [2])
        self.assertIn(str(self.home / "bin/b70_engine.exe"), plan.command)
        self.assertIn(str(self.home / "bin/arcane_tokenizer.exe"), plan.command)
        self.assertNotIn("on-card.sh", " ".join(plan.command))
        self.assertTrue(plan.env["PATH"].startswith(str(self.home / "lib") + ";"))

        primary = self.home / "bin/arcane.exe"
        legacy = self.home / "bin/b70_engine.exe"
        primary.touch()
        with mock.patch.object(os, "access", return_value=True):
            for layout in ("both", "arcane only"):
                with self.subTest(layout=layout):
                    if layout == "arcane only":
                        legacy.unlink()
                    plan = self.plan.build_launch_plan(entry, self.plan.LaunchOptions(), [2])
                    self.assertIn(str(primary), plan.command)
                    self.assertNotIn(str(legacy), plan.command)

    def test_linux_download_is_not_offered_on_windows(self):
        with mock.patch.object(self.dl, "download_file") as dl:
            self.assertIn("Linux-only", self.invoke("pull", "--engine-only", rc=1)[1])
            dl.assert_not_called()

    def test_doctor_fix_uses_scripts(self):
        self.invoke("doctor", "--fix", "--json")
        commands = [call.args[0] for call in self.run.call_args_list]
        self.assertIn(str(self.home / "venv/Scripts/pip.exe"), [cmd[0] for cmd in commands])

    def test_background_launch_options_and_search_path(self):
        self.popen.side_effect = None
        proc = self.popen.return_value
        proc.pid, proc.poll.return_value = 909, None
        os.environ["PYTHONPATH"] = r"C:\other"
        with mock.patch.object(self.main, "_http_json", return_value={"daemon": {"pid": 909}}):
            self.invoke("serve", "--daemon")
        opts = self.popen.call_args.kwargs
        self.assertNotIn("start_new_session", opts)
        self.assertEqual(opts["creationflags"], 0x200)
        self.assertEqual(opts["env"]["PYTHONPATH"], str(CLI) + r";C:\other")

    def test_worker_break_then_bounded_fallback(self):
        proc = mock.Mock(pid=4321)
        proc.poll.return_value = None
        with mock.patch.object(signal, "CTRL_BREAK_EVENT", 1, create=True):
            self.plan._terminate_pg(proc)
            self.kill.assert_called_once_with(4321, 1)
            proc.terminate.assert_not_called()
            self.kill.side_effect = OSError("no console")
            proc.wait.side_effect = [subprocess.TimeoutExpired("worker", 1), 0]
            self.plan._terminate_pg(proc, 1)
            proc.terminate.assert_called_once()
            proc.kill.assert_called_once()
        proc.poll.return_value = 0
        self.plan._terminate_pg(proc)
        self.assertEqual(self.kill.call_count, 2)

    def test_windows_process_identity_and_handle_cleanup(self):
        kernel = mock.Mock()
        kernel.OpenProcess.return_value = 2**36
        kernel.GetProcessTimes.side_effect = lambda h, creation, *a: setattr(creation._obj, "value", 2**55) or 1
        kernel.GetExitCodeProcess.side_effect = lambda h, status: setattr(status._obj, "value", 259) or 1
        with mock.patch.object(ctypes, "WinDLL", return_value=kernel, create=True):
            self.assertEqual(self.daemon.process_start_ticks(99), 2**55)
            self.assertEqual(kernel.CloseHandle.call_args.args[0].value, 2**36)
            kernel.GetExitCodeProcess.side_effect = lambda h, status: 1
            with self.assertRaises(ProcessLookupError):
                self.daemon.process_start_ticks(99)
        self.assertEqual(kernel.CloseHandle.call_count, 2)

    def test_stop_checks_identity_and_requests_graceful_shutdown(self):
        self.daemon._write_daemon_state({"pid": 98765, "start_ticks": 20, "port": 9000})
        request = self.daemon.windows_stop_path(98765, 20)
        with mock.patch.object(self.main, "process_start_ticks", return_value=21):
            self.assertIn("reused", self.invoke("stop", "--port", "9000", rc=1)[1])
            self.assertFalse(request.exists())
        with mock.patch.object(self.main.time, "sleep"), \
                mock.patch.object(self.main, "process_start_ticks", side_effect=[20, ProcessLookupError()]):
            self.invoke("stop", "--port", "9000")
        self.assertTrue(request.exists())
        self.kill.assert_not_called()
        self.assertFalse(self.daemon.daemon_state_path(9000).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
