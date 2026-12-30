"""Live Windows single-card gate. Two fresh workers, clean PATH, no prompt cache."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))
from universal_server import _PipeWriter


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def clean_env():
    win = Path(os.environ["SystemRoot"])
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("ONEAPI", "B70_", "SYCL", "ZE_", "UR_", "DPCPP", "ARCANE_"))}
    env["PATH"] = f"{win / 'System32'};{win}"
    return env


def peaks(process):
    from ctypes.wintypes import DWORD, HANDLE

    class Counters(ctypes.Structure):
        _fields_ = [("cb", DWORD), ("faults", DWORD)] + [
            (field, ctypes.c_size_t) for field in
            ("peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "page", "peak_page")]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(HANDLE(int(process._handle)), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return dict(peakWorkingSet=counters.peak_ws, peakCommit=counters.peak_page)


def digest(tokens):
    return hashlib.sha256(",".join(map(str, tokens)).encode("ascii")).hexdigest()


def check(args, index):
    env = clean_env()
    if args.abba:
        env["B70_XE_LPG_MUSE_TILES"] = "0110"[index]
    cmd = [args.engine, "--serve", "--model", args.model, "--card", "0", "--mode", "lossless",
           "--kv", "f16", "--ctx", str(args.ctx), "--slots", "1", "--temp", "0"]
    log = args.out / f"{index}.log"
    start = time.perf_counter()
    lines = queue.Queue()
    with log.open("xb") as diagnostics:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostics, bufsize=0)
        writer = None

        def pump():
            try:
                for line in proc.stdout:
                    lines.put(line.rstrip(b"\r\n").decode("utf-8", "replace"))
            finally:
                lines.put(None)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()

        def send(command):
            writer.write((command + "\n").encode("utf8"), time.monotonic() + 5)

        def read(prefix="@@", command=None):
            if command:
                send(command)
            try:
                line = lines.get(timeout=args.timeout)
            except queue.Empty:
                raise TimeoutError(f"{prefix} timed out, see {log}") from None
            require(line and line.startswith(prefix) and not line.startswith("@@ERR"), (prefix, line, log))
            return line

        try:
            writer = _PipeWriter(proc.stdin.fileno())
            cap = read("@@CAP ")
            ready = read("@@READY ")
            load = time.perf_counter() - start
            fields = dict(t.split("=", 1) for t in ready.split() if "=" in t)
            expect = dict(ctx=str(args.ctx), kv="f16", spec="none", mode="lossless", tp="1", slots="1", mtp="0")
            require("g2=1" in cap and all(fields.get(k) == v for k, v in expect.items()), (cap, ready))
            arch = fields["arch"]

            if args.abba:
                require(arch == "muse-glimmer" and b"uniform (verified)" in log.read_bytes(), log)
                banner = b"verified Xe-LPG tiles" in log.read_bytes()
                require(banner == (env["B70_XE_LPG_MUSE_TILES"] == "1"), "unexpected Muse prefill route")

            def encode(text, special=False):
                return read("@@IDS ", ("E " if special else "E0 ") + text.encode().hex())[6:]

            stops = fields["eos"]
            if args.length:
                ids = encode(args.prompt).split()
                require(len(ids) >= args.length, f"need longer input ({len(ids)})")
                prompt = " ".join(ids[:args.length])
            elif "native_text_chat" in fields:
                effort = "low" if arch == "muse-glimmer" else "0"
                _, stops, prompt = read("@@CHAT ", f"TC {effort} user:" + args.prompt.encode().hex()).split(" ", 2)
                stops = "" if stops == "-" else stops.replace(",", " ")
            elif arch == "gemma4":
                prompt = " ".join([encode("<bos>", True), encode("<|turn>", True), encode("user\n"),
                                   encode(args.prompt), encode("<turn|>", True), encode("\n"),
                                   encode("<|turn>", True), encode("model\n")])
                stops += " " + encode("<turn|>", True)
            elif arch in ("qwen2", "qwen3", "lfm2"):
                prompt = encode("<|im_start|>user\n" + args.prompt + "<|im_end|>\n<|im_start|>assistant\n", True)
            else:
                raise RuntimeError(ready)
            before = time.perf_counter()
            fed = read("@@FED ", "F " + prompt).split()
            n = int(fed[1])
            require(n == len(prompt.split()) and "restored=0" in fed and f"eval={n}" in fed, fed)
            send(f"G2 {args.limit} {stops}")
            tokens = []
            eos = None
            while True:
                line = read()
                if line.startswith("@@TOK "):
                    if not tokens:
                        first = time.perf_counter()
                    tokens.append(int(line.split()[1]))
                elif line.startswith("@@EOS "):
                    eos = int(line.split()[1])
                else:
                    require(line.startswith("@@DONE ") and int(line.split()[1]) == len(tokens), line)
                    break
            require("reason=" not in line and (len(tokens) == args.limit or eos is not None), line)
            steps = len(tokens) - 1 + int(eos is not None)
            require(steps > 0, (line, tokens))
            pre_ms, dec_ms = float(fed[3]), float(line.split()[2])
            row = dict(arch=arch, pid=proc.pid, cap=cap, ready=ready, load_s=round(load, 4),
                       muse_tiles=env.get("B70_XE_LPG_MUSE_TILES", "default"),
                       prompt_ids=list(map(int, prompt.split())), ids=tokens, sha256=digest(tokens),
                       n=n, eos=eos, pre_ms=pre_ms, decode_ms=dec_ms, steps=steps, ttft_s=round(first-before, 4),
                       pre_tps=round(1000*n/pre_ms, 3), decode_tps=round(1000*steps/dec_ms, 3), **peaks(proc))
            if args.cancel:
                require("cancel=1" in cap, cap)
                read("@@OK", "R")
                read("@@FED ", "F " + prompt)
                send("G2 1024 " + stops)
                read("@@TOK ")
                send("X")
                while True:
                    msg = read()
                    if msg.startswith("@@DONE "):
                        require("reason=cancelled" in msg and int(msg.split()[1]) < 1024, msg)
                        row["cancel"] = msg
                        break
                read("@@OK", "R")
                require(encode(args.prompt), "tokenizer unavailable after X")
            read("@@BYE", "Q")
            require(proc.wait(timeout=30) == 0, proc.returncode)
            reader.join(5)
            require(not reader.is_alive() and lines.get(timeout=2) is None, "expected EOF after Q")
            return row
        finally:
            if proc.poll() is None:
                try:
                    if writer:
                        send("X\nQ")
                except OSError:
                    pass
            if writer:
                writer.close()
            proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
            proc.stdout.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path, help="new directory")
    parser.add_argument("--ctx", default=32768, type=int)
    parser.add_argument("--limit", default=32, type=int)
    parser.add_argument("--length", type=int, help="raw prompt prefix in tokens instead of chat")
    parser.add_argument("--prompt", default="Write a short Python function that merges two sorted lists. Include a test.")
    parser.add_argument("--timeout", default=360, type=int)
    parser.add_argument("--cancel", action="store_true", help="also exercise X during a separate generation")
    parser.add_argument("--abba", action="store_true", help="compare the two Windows Muse dispatch paths")
    opts = parser.parse_args()
    opts.out.mkdir(parents=True)
    require(b"Xe-LPG SIMD" in subprocess.check_output([opts.engine, "--help"], env=clean_env()), opts.engine)
    rows = []
    for index in range(4 if opts.abba else 2):
        row = check(opts, index)
        rows.append(row)
        (opts.out / "runs.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")
        print(index, row["arch"], row["n"], row["pre_tps"], row["decode_tps"], row["sha256"], flush=True)
        for key in ("prompt_ids", "ids", "steps", "eos", "ready"):
            require(row[key] == rows[0][key], f"drift in {key}")
