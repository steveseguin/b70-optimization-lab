#!/usr/bin/env python3
"""Offline CPU tests for MiniCPM-o 5.5 catalog, runtime pin and `b70 pull` omni flags."""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_DIR = REPO_ROOT / "cli"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

from b70_cli import catalog, downloader, main  # noqa: E402

HF_REPO = "openbmb/MiniCPM-o-5_5-gguf"
HF_REV = "002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b"
ASSET_SHA256 = "d1c71ad0a0db77ddd4aa9979aa44559125b522e95beafb6ef2eeef2ba42e87c8"
V29_CAPS_KEY = ("arcane-v2.9-universal", "f35dd83ce9a90460a37bf7cb74609cf2d85235ebe665b84887813f8e5e37bf8c")

# (filename, bytes, sha256, role, hf_subdir)
EXPECTED_FILES = [
    ("MiniCPM-o-5_5-Q4_K_M.gguf", 21166323776,
     "20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b", "main", ""),
    ("MiniCPM-o-5_5-vision-F16.gguf", 1106898496,
     "f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b", "vision", "vision"),
    ("MiniCPM-o-5_5-audio-F16.gguf", 630791392,
     "b7e0f0c105a0acfd4da33c858c50e69a2bb57f68f81d8fdf89f26cd386f45cef", "audio", "audio"),
    ("MiniCPM-o-5_5-tts-F16.gguf", 837197888,
     "124ecc2d496e5cd44a694bb47db9fbc2247d73be987e77ce979591f9be03f521", "tts", "tts"),
    ("MiniCPM-o-5_5-projector-F16.gguf", 4331808,
     "3e60e7ecb957016c24c502f23358af95127116e6010445439ef063176f7353fd", "tts", "tts"),
    ("encoder.gguf", 151338848,
     "b8184d7a78d5bc40ae88aee946fdec898f4dd07f10fc966258dc951dc5db93b8", "token2wav", "token2wav-gguf"),
    ("flow_matching.gguf", 458250144,
     "f8d710a1bd986f2a4e8e826df42580f10b7f700150a653c4f6534d0bb8b00ad7", "token2wav", "token2wav-gguf"),
    ("flow_extra.gguf", 13663232,
     "df73ff4e43f7b1f96b8ffcf546c5d0fc49fa177c3d9f6d5c4b9acfe9e61c4905", "token2wav", "token2wav-gguf"),
    ("causal_hift.gguf", 83079104,
     "9bbba4ea8d102c6c31d20d889c054c3845eb99c5180959acd8b5f234a8415a73", "token2wav", "token2wav-gguf"),
    ("prompt_cache.gguf", 211612928,
     "419aeed1da6d65e37453b93e3f71637176ac3fc04900f59151b8dd0aa6ed3486", "token2wav", "token2wav-gguf"),
]


def _catalog_entry() -> catalog.ModelEntry:
    return next(e for e in catalog.built_in_catalog() if e.id == "minicpm-o-5.5")


def _expected_dest(dest_dir: Path, spec: catalog.ModelFileSpec) -> Path:
    if spec.role in ("audio", "tts", "token2wav") and spec.hf_subdir:
        return dest_dir / spec.hf_subdir / spec.filename
    return dest_dir / spec.filename


class TestRuntimeReleasePin(unittest.TestCase):
    def test_b70_runtime_release_v210_pin(self):
        rel = catalog.B70_RUNTIME_RELEASE
        self.assertEqual(rel["tag"], "arcane-v2.10-universal")
        self.assertEqual(rel["version"], "v2.10-universal")
        self.assertEqual(rel["asset_name"], "arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64.tar.gz")
        self.assertEqual(
            rel["asset_url"],
            "https://github.com/steveseguin/b70-optimization-lab/releases/download/"
            "arcane-v2.10-universal/arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64.tar.gz",
        )
        self.assertEqual(rel["asset_sha256"], ASSET_SHA256)
        self.assertEqual(rel["asset_bytes"], 96690255)
        self.assertEqual(
            rel["manifest_url"],
            "https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.10-universal/manifest.json",
        )
        self.assertEqual(
            rel["checksums_url"],
            "https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.10-universal/SHA256SUMS.txt",
        )
        self.assertIs(catalog.B70_UNIVERSAL_RELEASE, rel)
        self.assertIs(catalog.INKLING2_RELEASE, rel)

    def test_archive_caps_v210_and_prior_entries(self):
        key = ("arcane-v2.10-universal", ASSET_SHA256)
        self.assertIn(key, catalog.ARCANE_ARCHIVE_CAPS)
        self.assertEqual(catalog.ARCANE_ARCHIVE_CAPS[key], catalog.ARCANE_ARCHIVE_CAPS[V29_CAPS_KEY])
        self.assertIn(V29_CAPS_KEY, catalog.ARCANE_ARCHIVE_CAPS)
        self.assertIn("arcane-v2.1-universal", {k[0] for k in catalog.ARCANE_ARCHIVE_CAPS})


class TestMiniCpmo55Catalog(unittest.TestCase):
    def test_catalog_entry_fields(self):
        e = _catalog_entry()
        self.assertEqual(e.name, "MiniCPM-o 5.5 (Q4_K_M + Omni)")
        self.assertEqual(e.architecture, "qwen35moe")
        self.assertEqual(e.aliases, ["minicpm-o", "minicpmo", "minicpmo55", "minicpm-o-5.5-q4km"])
        self.assertEqual(e.min_b70_cards, 1)
        self.assertEqual(e.hf_repo, HF_REPO)
        self.assertIs(e.release, catalog.B70_RUNTIME_RELEASE)
        self.assertEqual(e.modality, "omni")
        self.assertEqual(e.size_bytes, 21166323776)
        self.assertEqual(sum(f.bytes_size for f in e.files), 24663487616)
        self.assertIn("SNAP/REWIND", e.summary)
        self.assertIn("129.3-141.2", e.verified_tps)

        self.assertEqual(len(e.files), 10)
        for spec, (fname, size, sha, role, subdir) in zip(e.files, EXPECTED_FILES):
            with self.subTest(file=fname):
                self.assertEqual(spec.filename, fname)
                self.assertEqual(spec.hf_repo, HF_REPO)
                self.assertEqual(spec.revision, HF_REV)
                self.assertEqual(spec.bytes_size, size)
                self.assertEqual(spec.sha256, sha)
                self.assertEqual(spec.role, role)
                self.assertEqual(spec.hf_subdir, subdir)
                self.assertTrue(spec.supported)

    def test_resolve_model_id_and_aliases(self):
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[]):
            for query in ["minicpm-o-5.5", "minicpm-o", "minicpmo", "minicpmo55", "minicpm-o-5.5-q4km", "MINICPM-O-5.5"]:
                with self.subTest(query=query):
                    e = catalog.resolve_model(query)
                    self.assertEqual(e.id, "minicpm-o-5.5")
                    self.assertIsNone(e.local_path)
                    self.assertEqual(e.size_bytes, 21166323776)
                    self.assertEqual(catalog.embedded_mtp_layers(e), 0)

    def test_hf_download_urls(self):
        e = _catalog_entry()
        for spec, (fname, _, _, _, subdir) in zip(e.files, EXPECTED_FILES):
            expected_path = f"{subdir}/{fname}" if subdir else fname
            self.assertEqual(
                downloader.hf_download_url(spec),
                f"https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/{expected_path}?download=true",
            )

    def test_selected_model_files_combinations(self):
        e = _catalog_entry()
        cases = [
            ({}, [EXPECTED_FILES[0][0]]),
            ({"include_vision": True}, [EXPECTED_FILES[0][0], EXPECTED_FILES[1][0]]),
            ({"include_audio": True}, [EXPECTED_FILES[0][0], EXPECTED_FILES[2][0]]),
            ({"include_tts": True}, [f[0] for f in EXPECTED_FILES if f[3] != "vision" and f[3] != "audio"]),
            ({"include_vision": True, "include_audio": True},
             [f[0] for f in EXPECTED_FILES if f[3] not in ("tts", "token2wav")]),
            ({"include_vision": True, "include_tts": True},
             [f[0] for f in EXPECTED_FILES if f[3] != "audio"]),
            ({"include_vision": True, "include_audio": True, "include_tts": True},
             [f[0] for f in EXPECTED_FILES]),
        ]
        self.assertEqual(len(cases[3][1]), 8)
        for kwargs, expected_names in cases:
            with self.subTest(kwargs=kwargs):
                got = list(downloader.selected_model_files(e, **kwargs))
                self.assertEqual([s.filename for s in got], expected_names)


class TestMiniCpmo55PullAndSidecars(unittest.TestCase):
    def _pull(self, tmp: Path, **kwargs) -> tuple[catalog.ModelEntry, list[Path], Path]:
        entry = _catalog_entry()
        fetched: list[Path] = []

        def fake_download(url, dest, *, expected_sha256="", headers=None):
            self.assertTrue(url.startswith(f"https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/"))
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"gguf")
            fetched.append(dest)
            return dest

        with mock.patch.object(downloader, "download_file", side_effect=fake_download):
            with contextlib.redirect_stderr(io.StringIO()):
                downloader.pull_model(entry, models_dir=tmp, include_engine=False, **kwargs)
        dest_dir = tmp / HF_REPO.replace("/", "--")
        return entry, fetched, dest_dir

    def test_pull_model_default_and_vision(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            entry, fetched, dest_dir = self._pull(tmp / "default")
            self.assertEqual(fetched, [dest_dir / "MiniCPM-o-5_5-Q4_K_M.gguf"])
            self.assertEqual(entry.local_path, str(dest_dir / "MiniCPM-o-5_5-Q4_K_M.gguf"))
            self.assertIsNone(entry.vision_path)

            entry, fetched, dest_dir = self._pull(tmp / "vision", include_vision=True)
            expected = [dest_dir / "MiniCPM-o-5_5-Q4_K_M.gguf", dest_dir / "MiniCPM-o-5_5-vision-F16.gguf"]
            self.assertEqual(fetched, expected)
            self.assertEqual(entry.vision_path, str(expected[1]))

    def test_pull_model_audio_tts_omni_subdir_layouts(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, fetched, dest_dir = self._pull(tmp / "audio", include_audio=True)
            self.assertEqual(
                fetched,
                [dest_dir / "MiniCPM-o-5_5-Q4_K_M.gguf",
                 dest_dir / "audio" / "MiniCPM-o-5_5-audio-F16.gguf"],
            )

            _, fetched, dest_dir = self._pull(tmp / "tts", include_tts=True)
            self.assertEqual(len(fetched), 8)
            self.assertEqual(fetched[0], dest_dir / "MiniCPM-o-5_5-Q4_K_M.gguf")
            self.assertTrue(all(p.parent == dest_dir / "tts" for p in fetched[1:3]))
            self.assertTrue(all(p.parent == dest_dir / "token2wav-gguf" for p in fetched[3:]))
            self.assertEqual(
                {p.relative_to(dest_dir).as_posix() for p in fetched},
                {"MiniCPM-o-5_5-Q4_K_M.gguf", "tts/MiniCPM-o-5_5-tts-F16.gguf", "tts/MiniCPM-o-5_5-projector-F16.gguf",
                 "token2wav-gguf/encoder.gguf", "token2wav-gguf/flow_matching.gguf", "token2wav-gguf/flow_extra.gguf",
                 "token2wav-gguf/causal_hift.gguf", "token2wav-gguf/prompt_cache.gguf"},
            )

            entry, fetched, dest_dir = self._pull(
                tmp / "omni", include_vision=True, include_audio=True, include_tts=True,
            )
            self.assertEqual(len(fetched), 10)
            for spec in entry.files:
                self.assertEqual(_expected_dest(dest_dir, spec).read_bytes(), b"gguf")
            # Vision stays flat on pull; _gguf_sidecars finds the flat vision file.
            _, vision = catalog._gguf_sidecars(Path(entry.local_path), entry.architecture, entry.files)
            self.assertEqual(vision, str(dest_dir / "MiniCPM-o-5_5-vision-F16.gguf"))

    def test_local_sidecar_discovery_subdir_and_flat(self):
        e = _catalog_entry()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            main_gguf = root / "MiniCPM-o-5_5-Q4_K_M.gguf"
            main_gguf.write_bytes(b"main")
            sub_vision = root / "vision" / "MiniCPM-o-5_5-vision-F16.gguf"
            sub_vision.parent.mkdir(parents=True)
            sub_vision.write_bytes(b"vision")

            self.assertEqual(catalog._gguf_sidecars(main_gguf, "qwen35moe", e.files), (None, str(sub_vision)))
            self.assertEqual(catalog._gguf_sidecars(main_gguf, "qwen35moe"), (None, None))

            flat_vision = root / "MiniCPM-o-5_5-vision-F16.gguf"
            flat_vision.write_bytes(b"vision")
            self.assertEqual(catalog._gguf_sidecars(main_gguf, "qwen35moe", e.files), (None, str(flat_vision)))

        # discover_models matches the catalog entry by main GGUF and resolves subdir and flat vision projectors.
        for use_subdir in (True, False):
            with self.subTest(use_subdir=use_subdir), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                main_gguf = root / "MiniCPM-o-5_5-Q4_K_M.gguf"
                main_gguf.write_bytes(b"main")
                vision_file = (
                    root / "vision" / "MiniCPM-o-5_5-vision-F16.gguf"
                    if use_subdir else root / "MiniCPM-o-5_5-vision-F16.gguf"
                )
                vision_file.parent.mkdir(parents=True, exist_ok=True)
                vision_file.write_bytes(b"vision")
                with mock.patch.object(catalog, "get_model_search_dirs", return_value=[root]), \
                     mock.patch.object(catalog, "read_gguf_meta", return_value={"architecture": "qwen35moe"}):
                    found = next(m for m in catalog.discover_models() if m.id == "minicpm-o-5.5")
                self.assertEqual(found.local_path, str(main_gguf))
                self.assertEqual(found.vision_path, str(vision_file))


class TestPullCliFlags(unittest.TestCase):
    def test_parser_flags(self):
        parser = main.build_parser()
        args = parser.parse_args(["pull", "minicpm-o-5.5"])
        self.assertFalse(args.audio)
        self.assertFalse(args.tts)
        self.assertFalse(args.omni)
        self.assertFalse(args.vision)

        args = parser.parse_args(["pull", "minicpm-o-5.5", "--audio"])
        self.assertTrue(args.audio)
        self.assertFalse(args.tts)
        self.assertFalse(args.omni)

        args = parser.parse_args(["pull", "minicpm-o-5.5", "--tts"])
        self.assertTrue(args.tts)
        self.assertFalse(args.audio)

        args = parser.parse_args(["pull", "minicpm-o-5.5", "--omni"])
        self.assertTrue(args.omni)
        self.assertFalse(args.vision)  # --omni implies vision in cmd_pull without mutating parsed flags

    def test_cmd_pull_dispatch_kwargs(self):
        cases = [
            (["pull", "minicpm-o-5.5", "--no-engine"],
             {"include_vision": False}),
            (["pull", "minicpm-o-5.5", "--vision", "--no-engine"],
             {"include_vision": True}),
            (["pull", "minicpm-o-5.5", "--audio", "--no-engine"],
             {"include_vision": False, "include_audio": True}),
            (["pull", "minicpm-o-5.5", "--tts", "--no-engine"],
             {"include_vision": False, "include_tts": True}),
            (["pull", "minicpm-o-5.5", "--omni", "--no-engine"],
             {"include_vision": True, "include_audio": True, "include_tts": True}),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv):
                args = main.build_parser().parse_args(argv)
                entry = _catalog_entry()
                with mock.patch.object(main, "resolve_model", return_value=entry), \
                     mock.patch.object(main, "pull_model", return_value=entry) as pull_mock, \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main.cmd_pull(args), 0)
                kwargs = pull_mock.call_args.kwargs
                for key in ("include_audio", "include_tts"):
                    if key in expected:
                        self.assertIs(kwargs[key], expected[key])
                    else:
                        self.assertNotIn(key, kwargs)
                self.assertIs(kwargs["include_vision"], expected["include_vision"])
                self.assertIs(kwargs["include_engine"], False)

    def test_engine_discovery_prefers_v210_over_v29(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            engines = home / "engines"
            for name in ("arcane-v2.9-universal-bmg_g31", "arcane-v2.10-universal-bmg_g31"):
                d = engines / name
                (d / "bin").mkdir(parents=True)
                (d / "serve").mkdir(parents=True)
                b = d / "bin" / "arcane"
                b.write_text("#!/bin/sh\n", encoding="utf-8")
                b.chmod(0o755)
                (d / "bin" / "b70_engine").symlink_to("arcane")
                (d / "serve" / "universal_server.py").write_text(
                    'INKLING2_ARCHS = ()\n"--draft"\n', encoding="utf-8"
                )
            with mock.patch.object(downloader, "get_b70_home", return_value=home), \
                 mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    downloader.find_installed_universal_engine(),
                    engines / "arcane-v2.10-universal-bmg_g31",
                )
                self.assertEqual(
                    downloader.find_installed_inkling2_engine(),
                    engines / "arcane-v2.10-universal-bmg_g31",
                )


if __name__ == "__main__":
    unittest.main()
