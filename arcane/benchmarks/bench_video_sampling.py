#!/usr/bin/env python3
"""CPU-only probe for repeat-preserving one-pass video sampling (#330).

Requires FFmpeg, FFprobe, Pillow and libx264. Uses only generated local clips.
Not part of the serving path and not a peak-memory benchmark.
"""
import argparse
from fractions import Fraction
import hashlib
import io
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

from PIL import Image

INPUT = (
    "-protocol_whitelist", "file,pipe", "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi",
)
PNG_OUT = ("-f", "image2pipe", "-vcodec", "png", "-")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def run(*cmd):
    try:
        return subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.decode(errors="replace").strip().splitlines()[-8:]) from exc


def rgb_receipts(pngs):
    pos = 0
    while pos < len(pngs):
        if pngs[pos:pos + 8] != PNG_MAGIC:
            raise ValueError("expected a PNG image")
        end = pos + 8
        while True:
            if end + 12 > len(pngs):
                raise ValueError("truncated PNG chunk")
            size = int.from_bytes(pngs[end:end + 4], "big")
            kind = pngs[end + 4:end + 8]
            end += size + 12
            if end > len(pngs):
                raise ValueError("truncated PNG payload")
            if kind == b"IEND":
                break
        with Image.open(io.BytesIO(pngs[pos:end])) as image:
            yield (image.size, hashlib.sha256(image.convert("RGB").tobytes()).hexdigest())
        pos = end


def repeated_seeks(path, targets):
    out = []
    for target in targets:
        data = run("ffmpeg", "-v", "error", *INPUT, "-ss", target, "-i", str(path),
                   "-frames:v", "1", *PNG_OUT).stdout
        receipt = list(rgb_receipts(data))
        if len(receipt) > 1:
            raise ValueError("unexpected multi-frame seek")
        out.extend((target, frame) for frame in receipt)
    return out


def one_decode(path, targets):
    # Emit a frame once if its PTS crosses any requested threshold. The first
    # frame can satisfy targets before the video starts. prev_t tracks all
    # decoded frames, not just those sent to the output.
    select = "+".join(f"gte(t,{t})*if(isnan(prev_t),1,lt(prev_t,{t}))" for t in targets)
    proc = run("ffmpeg", "-v", "info", *INPUT, "-i", str(path),
               "-vf", f"select='gt({select},0)',showinfo", "-fps_mode", "passthrough", *PNG_OUT)
    log = proc.stderr.decode(errors="replace")
    tbs = set(re.findall(r"Parsed_showinfo[^\n]*config in time_base: (\d+/\d+)", log))
    ticks = re.findall(r"Parsed_showinfo[^\n]*\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", log)
    frames = list(rgb_receipts(proc.stdout))
    if len(tbs) != 1 or len(ticks) != len(frames):
        raise ValueError("ambiguous frame timestamps")
    tb = Fraction(tbs.pop())
    times = [int(t) * tb for t in ticks]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("ambiguous presentation order")
    out = []
    target_index = 0
    for pt, frame in zip(times, frames):
        # Repeat the selected pixels for every seek that would hit this PTS.
        while target_index < len(targets) and Fraction(targets[target_index]) <= pt:
            out.append((targets[target_index], frame))
            target_index += 1
    return out, len(frames)


def build(root):
    outputs = []
    for name, src, filters, count in (
        ("gop120", "testsrc2=size=1920x1080:rate=30:duration=4", [], 8),
        ("sparse7", "testsrc2=size=320x216:rate=7:duration=1.25", [], 16),
        ("vfr", "testsrc2=size=320x216:rate=30:duration=3",
         ["-vf", "select='not(mod(n,2))+not(mod(n,7))'", "-fps_mode", "vfr"], 8),
        ("cfr-ntsc", "testsrc2=size=322x218:rate=30000/1001:duration=2", [], 64),
    ):
        dest = root / f"{name}.mp4"
        run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", src, *filters,
            "-c:v", "libx264", "-g", "120", "-keyint_min", "120", "-sc_threshold", "0", "-threads", "4",
            str(dest))
        outputs.append((dest, count))
    shifted = root / "offset-vfr.mp4"
    run("ffmpeg", "-v", "error", "-i", str(root / "vfr.mp4"),
        "-c", "copy", "-output_ts_offset", "2", str(shifted))
    outputs.append((shifted, 8))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=3, choices=range(1, 8))
    args = parser.parse_args()
    failed = False
    with tempfile.TemporaryDirectory(prefix="arcane-video-probe-") as scratch:
        for path, count in build(Path(scratch)):
            duration = float(run("ffprobe", "-v", "error", *INPUT, "-show_entries",
                                 "format=duration", "-of", "csv=p=0", str(path)).stdout)
            targets = [f"{duration * (2 * i + 1) / (2 * count):.3f}" for i in range(count)]
            timings = [[], []]
            for rep in range(args.reps if path.stem == "gop120" else 1):
                rows = [None, None]
                for i in (0, 1) if rep % 2 == 0 else (1, 0):
                    start = time.perf_counter()
                    if i == 0:
                        rows[0] = repeated_seeks(path, targets)
                    else:
                        rows[1], unique = one_decode(path, targets)
                    timings[i].append((time.perf_counter() - start) * 1_000)
                repeated = len(rows[1]) - unique
                matched = bool(rows[0]) and rows[0] == rows[1]
                if path.stem == "sparse7" and repeated <= 0:
                    raise RuntimeError("sparse fixture did not exercise duplicate sample timestamps")
                failed |= not matched
                first_delta = next((a[0] for a, b in zip(rows[0], rows[1]) if a != b), None)
                if first_delta is None and len(rows[0]) != len(rows[1]):
                    first_delta = max(rows, key=len)[min(map(len, rows))][0]
                print(f"{path.stem}: requested={count} legacy={len(rows[0])} candidate={len(rows[1])} "
                      f"unique={unique} repeated={repeated} exact={matched} first_delta={first_delta}", flush=True)
            print("  median seek/one-decode ms: " +
                  " / ".join(f"{statistics.median(ts):.1f}" for ts in timings), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
