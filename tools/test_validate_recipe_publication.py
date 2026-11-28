#!/usr/bin/env python3
"""Focused tests for validate-recipe-publication.py."""

from __future__ import annotations

import importlib.util
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
from urllib.error import HTTPError
import zipfile


SCRIPT = Path(__file__).with_name("validate-recipe-publication.py")
SPEC = importlib.util.spec_from_file_location("validate_recipe_publication", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RecipePublicationValidationTest(unittest.TestCase):
    def test_native_video_draft_cannot_bypass_publication_or_hash_gates(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            evidence = repo / 'receipt.json'
            evidence.write_text('{}\n')
            subprocess.run(['git', '-C', str(repo), 'add', 'receipt.json'], check=True)
            manifest = {
                'publication_status': 'draft', 'missing': ['Exact fit producer absent'],
                'release': {'assets': [], 'remote_verified_at': None},
                'validation': dict(clean_source_build=False, runtime_smoke=False, quality_gate=False),
                'evidence': [{'path': 'receipt.json', 'sha256': hashlib.sha256(evidence.read_bytes()).hexdigest()}],
            }
            self.assertEqual(MODULE._validate_native_video_draft(repo, manifest, 'draft'), [])
            manifest['publication_status'] = 'published'
            self.assertTrue(any('cannot certify' in x for x in MODULE._validate_native_video_draft(repo, manifest, 'draft')))
            manifest['publication_status'] = 'draft'
            manifest['validation']['quality_gate'] = True
            self.assertTrue(any('must remain false' in x for x in MODULE._validate_native_video_draft(repo, manifest, 'draft')))
            manifest['validation']['quality_gate'] = False
            evidence.write_text('{"changed":true}\n')
            self.assertTrue(any('digest mismatch' in x for x in MODULE._validate_native_video_draft(repo, manifest, 'draft')))
            manifest['release']['remote_verified_at'] = '2026-10-10T00:00:00Z'
            self.assertTrue(any('cannot claim' in x for x in MODULE._validate_native_video_draft(repo, manifest, 'draft')))

    def test_native_text_lab_replay_checks_sources_and_cannot_certify(self):
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            for name, content in {'README.md': '# Replay\n', 'build.py': '# source build\n',
                                  'main.cpp': '// native source\n', 'receipt.json': '{}\n'}.items():
                (repo / name).write_text(content)
            paths = ['README.md', 'build.py', 'main.cpp', 'receipt.json']
            subprocess.run(['git', '-C', str(repo), 'add', '--', *paths], check=True)
            subprocess.run(['git', '-C', str(repo), '-c', 'user.name=test', '-c',
                            'user.email=test@example.invalid', 'commit', '-qm', 'fixture',
                            '--', *paths], check=True)
            commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
            binding = lambda name: {'path': name, 'sha256': MODULE._sha256(repo / name)}
            manifest = {
                'format': MODULE.FORMAT, 'runtime_kind': 'native-text-lab-replay',
                'publication_status': 'draft', 'guide': 'README.md',
                'missing': ['Pristine public source build and binary assets remain pending'],
                'release': {'assets': [], 'remote_verified_at': None},
                'validation': dict(clean_source_build=False, runtime_smoke=False, quality_gate=False),
                'evidence': [binding('receipt.json')],
                'repository': {'source_commit': commit, 'build_scripts': [binding('build.py')],
                               'immutable_inputs': [binding('main.cpp')]},
            }
            manifest_path = repo / 'publication-manifest.json'
            manifest_path.write_text(json.dumps(manifest))
            subprocess.run(['git', '-C', str(repo), 'add', '--', manifest_path.name], check=True)

            def validate(remote=False):
                manifest_path.write_text(json.dumps(manifest))
                return MODULE.validate_manifest(repo, manifest_path, check_remote=remote)

            self.assertEqual(validate(), [])
            with mock.patch.object(MODULE, 'urlopen', side_effect=AssertionError('draft has no release')):
                self.assertEqual(validate(remote=True), [])
            for field, bad, fragment in (
                ('publication_status', 'published', 'cannot certify'),
                ('missing', [], 'requires explicit missing gates'),
                ('release', {'assets': [{'name': 'fake'}], 'remote_verified_at': None}, 'cannot claim'),
                ('evidence', [], 'requires hash-bound evidence'),
            ):
                saved = manifest[field]
                manifest[field] = bad
                self.assertTrue(any(fragment in x for x in validate()), field)
                manifest[field] = saved
            for gate in manifest['validation']:
                manifest['validation'][gate] = True
                self.assertTrue(any('must remain false' in x for x in validate()), gate)
                manifest['validation'][gate] = False
            manifest['repository']['source_commit'] = commit[:10]
            self.assertTrue(any('full 40-character' in x for x in validate()))
            manifest['repository']['source_commit'] = 'f' * 40
            self.assertTrue(any('unavailable in this clone' in x for x in validate()))
            manifest['repository']['source_commit'] = commit
            for field in ('build_scripts', 'immutable_inputs'):
                saved = manifest['repository'][field]
                manifest['repository'][field] = []
                self.assertTrue(any('non-empty list' in x for x in validate()), field)
                manifest['repository'][field] = saved
            (repo / 'build.py').write_text('# changed source build\n')
            self.assertTrue(any('repository artifact digest mismatch' in x for x in validate()))
            script = manifest['repository']['build_scripts'][0]
            snapshot = repo / 'frozen-build.py'
            snapshot.write_text('# source build\n')
            script['snapshot_path'] = snapshot.name
            self.assertTrue(any('not tracked' in x for x in validate()))
            subprocess.run(['git', '-C', str(repo), 'add', '--', snapshot.name], check=True)
            self.assertEqual(validate(), [])
            snapshot.write_text('# changed source build\n')
            self.assertTrue(any('repository artifact digest mismatch' in x for x in validate()))
            script['sha256'] = binding('build.py')['sha256']
            self.assertTrue(any('source-commit artifact digest mismatch' in x for x in validate()))
            script['snapshot_path'] = '../outside'
            self.assertTrue(any('must stay inside' in x for x in validate()))
            alias = repo / 'alias.py'
            alias.symlink_to(snapshot.name)
            subprocess.run(['git', '-C', str(repo), 'add', '--', alias.name], check=True)
            script['snapshot_path'] = alias.name
            self.assertTrue(any('must not use symlinks' in x for x in validate()))
            manifest['repository']['build_scripts'] = [binding('build.py')]
            self.assertTrue(any('source-commit artifact digest mismatch' in x for x in validate()))
            (repo / 'new.py').write_text('# untracked\n')
            manifest['repository']['build_scripts'] = [binding('new.py')]
            errors = validate()
            self.assertTrue(any('not tracked' in x for x in errors))
            self.assertTrue(any('absent from source commit' in x for x in errors))
            manifest['repository']['build_scripts'] = [{'path': '../outside', 'sha256': '0' * 64}]
            self.assertTrue(any('must stay inside' in x for x in validate()))
            (repo / 'receipt.json').write_text('{"changed": true}\n')
            self.assertTrue(any('evidence digest mismatch' in x for x in validate()))

    def test_rejects_build_script_digest_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "repro/example").mkdir(parents=True)
            (repo / "patches").mkdir()
            patch = repo / "patches/example.patch"
            patch.write_text("actual patch\n")
            build = repo / "repro/example/build.sh"
            build.write_text(
                "#!/usr/bin/env bash\n"
                "patch_file=${repo_root}/patches/example.patch\n"
                f"patch_file_sha256={'0' * 64}\n"
            )
            subprocess.run(
                ["git", "-C", str(repo), "add", "patches/example.patch", "repro/example/build.sh"],
                check=True,
            )
            errors: list[str] = []
            MODULE._validate_build_script(repo, build, errors)
            self.assertTrue(any("digest contract failed" in error for error in errors))

    def test_rejects_untracked_script_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "repro/example").mkdir(parents=True)
            build = repo / "repro/example/build.sh"
            helper = repo / "repro/example/helper.sh"
            build.write_text('#!/usr/bin/env bash\n"${script_dir}/helper.sh"\n')
            helper.write_text("#!/usr/bin/env bash\ntrue\n")
            subprocess.run(["git", "-C", str(repo), "add", "repro/example/build.sh"], check=True)
            errors: list[str] = []
            MODULE._validate_build_script(repo, build, errors)
            self.assertTrue(any("is not tracked" in error for error in errors))

    def test_accepts_script_directory_root_navigation(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "repro/example").mkdir(parents=True)
            build = repo / "repro/example/build.sh"
            build.write_text(
                '#!/usr/bin/env bash\nrepo_root=${script_dir}/../..\ntrue\n'
            )
            subprocess.run(["git", "-C", str(repo), "add", "repro/example/build.sh"], check=True)
            errors: list[str] = []
            MODULE._validate_build_script(repo, build, errors)
            self.assertEqual(errors, [])

    def test_rejects_published_manifest_without_required_binary_assets(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "repro/example").mkdir(parents=True)
            guide = repo / "repro/example/README.md"
            build = repo / "repro/example/build.sh"
            patch = repo / "repro/example/example.patch"
            evidence = repo / "repro/example/result.json"
            guide.write_text("# Example\n")
            build.write_text("#!/usr/bin/env bash\ntrue\n")
            patch.write_text("patch\n")
            evidence.write_text("{}\n")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            manifest = self._manifest(MODULE._sha256(patch))
            manifest_path = repo / "repro/example/publication-manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            errors = MODULE.validate_manifest(repo, manifest_path)
            self.assertTrue(any("lacks release kinds" in error for error in errors))

    def test_chain_release_assets_are_validated_and_remote_checked(self) -> None:
        good = {
            "name": "lib.so",
            "kind": "gdn-library",
            "url": "https://example.invalid/download/tag/lib.so",
            "sha256": hashlib.sha256(b"payload").hexdigest(),
            "size": 7,
        }
        errors: list[str] = []
        valid = MODULE._validate_chain_release(
            "m.chains['r139']",
            {"tag": "t", "url": "https://example.invalid/tag", "remote_verified_at": "2026-09-03T00:00:00Z", "assets": [good]},
            errors,
        )
        self.assertEqual(errors, [])
        self.assertEqual(valid, [good])
        errors = []
        bad = dict(good, url="https://example.invalid/download/tag/other.so", sha256="xyz")
        valid = MODULE._validate_chain_release(
            "m.chains['r139']",
            {"tag": "", "url": "http://insecure", "remote_verified_at": "yesterday", "assets": [bad]},
            errors,
        )
        self.assertEqual(valid, [])
        self.assertTrue(any("basename does not match" in e for e in errors))
        self.assertTrue(any("sha256" in e for e in errors))
        self.assertTrue(any("release.tag" in e for e in errors))
        self.assertTrue(any("remote_verified_at" in e for e in errors))
        errors = []
        with mock.patch.object(MODULE, "urlopen", return_value=io.BytesIO(b"changed")):
            MODULE._validate_remote_asset(good, errors)
        self.assertTrue(any("SHA-256" in e for e in errors))

    def test_rejects_missing_remote_asset(self) -> None:
        asset = {
            "name": "missing.so",
            "url": "https://example.invalid/missing.so",
            "sha256": "0" * 64,
            "size": 1,
        }
        errors: list[str] = []
        failure = HTTPError(asset["url"], 404, "not found", {}, None)
        with mock.patch.object(MODULE, "urlopen", side_effect=failure):
            MODULE._validate_remote_asset(asset, errors)
        self.assertTrue(any("cannot download" in error for error in errors))

    def test_rejects_changed_remote_asset(self) -> None:
        payload = b"changed"
        asset = {
            "name": "changed.so",
            "url": "https://example.invalid/changed.so",
            "sha256": hashlib.sha256(b"expected").hexdigest(),
            "size": len(payload),
        }
        errors: list[str] = []
        with mock.patch.object(MODULE, "urlopen", return_value=io.BytesIO(payload)):
            MODULE._validate_remote_asset(asset, errors)
        self.assertTrue(any("downloaded" in error and "SHA-256" in error for error in errors))

    def test_rejects_checksum_manifest_without_complete_asset_closure(self) -> None:
        assets = [
            {"name": "one.bin", "kind": "wheel", "sha256": "1" * 64},
            {"name": "two.so", "kind": "xpu-extension", "sha256": "2" * 64},
            {"name": "SHA256SUMS", "kind": "checksum-manifest", "sha256": "3" * 64},
        ]
        with tempfile.TemporaryDirectory() as raw:
            checksum = Path(raw) / "SHA256SUMS"
            checksum.write_text(f"{'1' * 64}  one.bin\n")
            errors: list[str] = []
            MODULE._verify_checksum_manifest(checksum, assets, errors)
        self.assertTrue(any("closure mismatch" in error for error in errors))

    def test_rejects_wheel_whose_embedded_binary_differs_from_release_asset(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            wheel = Path(raw) / "example.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("package/_xpu_C.abi3.so", b"wrong")
            errors: list[str] = []
            MODULE._verify_wheel_binary_closure(
                wheel,
                {"_xpu_C.abi3.so": {"sha256": hashlib.sha256(b"right").hexdigest()}},
                errors,
            )
        self.assertTrue(any("does not match standalone asset" in error for error in errors))

    def test_rejects_unbound_build_scripts_and_quality_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "repro/example").mkdir(parents=True)
            for name, content in (
                ("README.md", "# Example\n"),
                ("build.sh", "#!/usr/bin/env bash\ntrue\n"),
                ("example.patch", "patch\n"),
                ("result.json", "{}\n"),
            ):
                (repo / "repro/example" / name).write_text(content)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture"],
                check=True,
            )
            patch = repo / "repro/example/example.patch"
            manifest = self._manifest(MODULE._sha256(patch))
            manifest["repository"]["source_commit"] = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip()
            manifest_path = repo / "repro/example/publication-manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            subprocess.run(["git", "-C", str(repo), "add", str(manifest_path)], check=True)
            errors = MODULE.validate_manifest(repo, manifest_path)
        self.assertTrue(any("must bind path and sha256" in error for error in errors))

    @staticmethod
    def _manifest(patch_sha256: str) -> dict[str, object]:
        return {
            "format": MODULE.FORMAT,
            "recipe_id": "example",
            "publication_status": "published",
            "guide": "repro/example/README.md",
            "repository": {
                "source_commit": "0" * 40,
                "build_scripts": ["repro/example/build.sh"],
                "immutable_inputs": [{
                    "path": "repro/example/example.patch",
                    "sha256": patch_sha256,
                }],
            },
            "source_repositories": [{
                "url": "https://example.com/source.git",
                "commit": "0" * 40,
            }],
            "release": {
                "tag": "example-v1",
                "url": "https://example.com/releases/example-v1",
                "remote_verified_at": "2026-09-01T00:00:00Z",
                "assets": [{
                    "name": "build.log",
                    "kind": "build-log",
                    "url": "https://example.com/build.log",
                    "sha256": "1" * 64,
                    "size": 1,
                }],
            },
            "binary_sections": {
                "missing.so": {
                    "runpath": "$ORIGIN",
                    "sections": {
                        ".text": "2" * 64,
                        ".rodata": "3" * 64,
                        ".data": "4" * 64,
                        "OFFLOAD_DEVICE_CODE": "5" * 64,
                    },
                }
            },
            "validation": {
                "clean_source_build": True,
                "runtime_smoke": True,
                "quality_gate": True,
                "quality_evidence": ["repro/example/result.json"],
            },
        }


if __name__ == "__main__":
    unittest.main()
