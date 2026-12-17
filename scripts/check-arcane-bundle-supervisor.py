#!/usr/bin/env python3
"""Run the CPU-only replica supervisor gate on an extracted, trusted Arcane bundle.

Run with Python 3.11+ in isolated mode, after verifying the release archive:
  python3 -I -B scripts/check-arcane-bundle-supervisor.py /path/to/extracted/bundle

The source checkout supplies only the test harness. This does not run the
bundled engine, the managed wrapper, a model, or a supervisor service.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="root with manifest.json and serve/")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not sys.flags.isolated:
        parser.error("use Python 3.11+ with -I")
    sys.dont_write_bytecode = True
    root = args.bundle.resolve()
    serve = root / "serve"
    expected_modules = {
        "server": ("universal_entrypoint", serve / "universal_server.py"),
        "audio_server": ("audio_helper", serve / "audio_helper_server.py"),
    }
    digests = {}
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format"] != "b70-runtime-release-v1":
            raise ValueError("not a b70-runtime-release-v1 manifest")
        tag = manifest["tag"]
        if not isinstance(tag, str) or not tag:
            raise ValueError("missing release tag")
        for name, (key, path) in expected_modules.items():
            if not path.is_file() or path.resolve() != path:
                raise ValueError(f"expected a regular bundled file: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            item = manifest["server"][key]
            if item["path"] != path.relative_to(root).as_posix() or item["sha256"] != digest:
                raise ValueError(f"manifest does not match {path.name}")
            digests[name] = digest
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Bundle check: {exc}\n")

    # run_path loads the test harness without adding its checkout to sys.path.
    sys.path.insert(0, str(serve))
    harness = Path(__file__).resolve().parents[1] / "arcane/serve/test_universal_server.py"
    tests = runpy.run_path(str(harness))
    for name, (_, path) in expected_modules.items():
        if Path(tests[name].__file__).resolve() != path:
            parser.exit(1, f"Bundle check: {name} was not imported from {serve}\n")
    if "--exit-on-replica-exhaustion" not in tests["server"].build_arg_parser().format_help():
        parser.exit(1, f"Bundle check: {tag} does not expose --exit-on-replica-exhaustion\n")

    print(f"Testing {tag}: standalone server SHA-256 {digests['server']}", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(tests["ReplicaSupervisorExitTest"])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.testsRun and result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
