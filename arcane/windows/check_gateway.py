"""Exercise a Windows loopback gateway and its real Xe-LPG worker in two fresh processes."""
import argparse
import base64
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from check_worker import clean_env, digest, require

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://socialstream.ninja"


def trace_gateway(path, args):
    # Capture only protocol metadata for these synthetic requests. Keep partial
    # lines until the native read returns the rest. Do not change pipe framing.
    sys.path.insert(0, str(ROOT / "serve"))
    import universal_server as api

    read = api.EngineWorker._read_pipe
    with Path(path).open("xb") as trace:
        def receive(worker, size):
            data = read(worker, size)
            parts = (getattr(worker, "_probe_remainder", b"") + data).split(b"\n")
            worker._probe_remainder = parts.pop()
            for line in parts:
                if line.startswith((b"@@CAP ", b"@@READY ", b"@@TOK ", b"@@EOS ", b"@@DONE ", b"@@IMG ", b"@@FED ")):
                    trace.write(line.rstrip() + b"\n")
            return data

        api.EngineWorker._read_pipe = receive
        return api.main(args)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def process_group(cmd, env, out):
    # Own the test tree only. Normal shutdown always uses Ctrl+Break and Q.
    # A job lets a failed test reap a stranded isolated worker by handle, even
    # if the gateway itself has already exited. Do not signal unrelated jobs.
    from ctypes.wintypes import DWORD, HANDLE

    class Accounting(ctypes.Structure):
        _fields_ = [("times", ctypes.c_int64 * 4), ("faults", DWORD),
                    ("total", DWORD), ("active", DWORD), ("terminated", DWORD)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = HANDLE
    job = HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    proc = None
    assigned = False
    try:
        proc = subprocess.Popen(cmd, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                                stdout=out, stderr=out)
        assigned = kernel.AssignProcessToJobObject(job, HANDLE(int(proc._handle)))
        if not assigned:
            raise ctypes.WinError(ctypes.get_last_error())
        yield proc
    finally:
        try:
            if proc is not None:
                if proc.poll() is None:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                    proc.wait(timeout=90)
                require(proc.returncode == 0, (out.name, proc.returncode))
                acc = Accounting()
                if not kernel.QueryInformationJobObject(job, 1, ctypes.byref(acc), ctypes.sizeof(acc), None):
                    raise ctypes.WinError(ctypes.get_last_error())
                require(acc.active == 0, f"{acc.active} unreaped test processes")
        except BaseException:
            if assigned:
                kernel.TerminateJobObject(job, 1)
            elif proc is not None and proc.poll() is None:
                proc.kill()
            if proc is not None:
                proc.wait(timeout=10)
            raise
        finally:
            kernel.CloseHandle(job)


@contextmanager
def service(cmd, port, env, log):
    url = f"http://127.0.0.1:{port}"
    with log.open("xb") as out:
        with process_group(cmd, env, out) as proc:
            deadline = time.monotonic() + 180
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as r:
                        r.read()
                    break
                except OSError:
                    time.sleep(.15)
            else:
                raise RuntimeError(f"Startup failed, see {log}")
            yield url


def vision_check(url, temp):
    def user(prompt, color=None):
        parts = []
        if color:
            rgb = {"red": b"\xff\0\0", "blue": b"\0\0\xff"}[color]
            data = base64.b64encode(b"P6\n224 224\n255\n" + rgb * (224*224)).decode()
            parts.append({"type": "image_url", "image_url": {"url": "data:image/x-portable-pixmap;base64," + data}})
        parts.append({"type": "text", "text": prompt})
        return {"role": "user", "content": parts}

    with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
        model = json.load(r)["data"][0]["id"]

    def answer(history):
        body = dict(model=model, messages=history, temperature=0, max_tokens=24)
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            result = json.load(r)
        value = result["choices"][0]["message"]["content"]
        require(not list(temp.glob("arcane-img-*")), "staged RGB file still present")
        print(value, result["usage"], flush=True)
        return {"role": "assistant", "content": value}

    for color in ("red", "blue"):
        first = user("What color is this image? Answer in one word.", color)
        reply = answer([first])
        follow = answer([first, reply, user("Repeat the color of the image in one word.")])
        for item in (reply, follow):
            require(item["content"].strip().rstrip(".").lower() == color, item)


def check_trace(path, vision):
    tokens, rows, images, eos = [], [], set(), None
    lines = path.read_bytes().splitlines()
    ready = [line.split() for line in lines if line.startswith(b"@@READY ")]
    require(len(ready) == 1 and {b"mode=lossless", b"kv=f16", b"slots=1", b"spec=none"} <= set(ready[0]), ready)
    require(any(s.startswith(b"@@CAP ") and (b"vision=1" if vision else b"vision=0") in s for s in lines), path)
    for line in lines:
        if line.startswith(b"@@IMG "):
            images.add(int(line.split()[1]))
        if line.startswith(b"@@TOK "):
            tokens.append(int(line.split()[1]))
        if line.startswith(b"@@EOS "):
            require(eos is None, line)
            eos = int(line.split()[1])
        if line.startswith(b"@@DONE "):
            require(b"reason=context" not in line, line)
            require(len(tokens) == int(line.split()[1]) > 0, line)
            rows.append((tokens, b"reason=cancelled" in line, eos))
            tokens, eos = [], None
    require(not tokens and eos is None, "generation ended without DONE")
    if vision:
        require(len(images) == 2 and len(rows) == 4 and not any(cancel for _, cancel, _ in rows), rows)
    else:
        require(len(rows) == 3 and not rows[0][1] and rows[0][2] is not None, rows)
        require(all(cancel and eos is None for _, cancel, eos in rows[1:]), "expected two interrupted turns")
    return rows


def trial(args, index):
    folder = (args.out / str(index)).resolve()
    folder.mkdir(parents=True)
    env = clean_env()
    env["TEMP"] = env["TMP"] = str(folder)
    env["PYTHONUTF8"] = "1"
    port = free_port()
    trace = folder / "protocol.txt"
    command = [sys.executable, "-B", "-S", __file__, "--record", trace, "--engine-bin", args.engine]
    if args.vision:
        command += ["--host", "127.0.0.1", "--port", str(port), "--model", args.model, "--card", "0",
                    "--mode", "lossless", "--kv", "f16", "--ctx", "4096", "--vision", args.vision]
        with service(command, port, env, folder / "engine.log") as url:
            vision_check(url, folder)
    else:
        vport = free_port()
        env["ARCANE_STUDIO_TOKEN"] = secrets.token_hex(24)
        config = json.loads((ROOT / "serve/examples/arcane-studio.phase3.example.json").read_bytes())
        config.update(host="127.0.0.1", port=port, voice_server=f"http://127.0.0.1:{vport}")
        config["auth"].pop("token_file", None)
        config["cors"] = dict(origins=[SITE], allow_private_network=True)
        config["models"] = [dict(id="qwen25", kind="llm", roles=["main"], model_path=str(args.model.resolve()),
                                 card="0", ctx=32768, mode="lossless", kv="f16", slots=1, pin=True, idle_ttl_s=0,
                                 vram_est_mib=1472, host_ram_est_mib=2048, default_lane="interactive", env={})]
        cfg = folder / "studio.json"
        cfg.write_text(json.dumps(config), encoding="utf8")
        command += ["--studio-config", cfg]
        voice = [args.voice, "--weights-dir", args.weights, "--serve", "--threads", "6",
                 "--host", "127.0.0.1", "--port", str(vport)]
        with service(voice, vport, env, folder / "voice.log"):
            with service(command, port, env, folder / "engine.log") as url:
                # Complete an ordinary greedy turn before interrupting longer replies.
                request = dict(model="qwen25", temperature=0, max_tokens=24, messages=[
                    dict(role="user", content="What is 9 times 7? Answer with just the number.")])
                req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(request).encode(), {
                    "Content-Type": "application/json", "Origin": SITE,
                    "Authorization": "Bearer " + env["ARCANE_STUDIO_TOKEN"]})
                with urllib.request.urlopen(req, timeout=60) as response:
                    answer = json.load(response)["choices"][0]["message"]["content"]
                    require(answer.strip() == "63", answer)
                subprocess.run([sys.executable, "-B", "-S", ROOT / "windows/voice/check_live.py", "--port", str(port),
                                "--model", "qwen25", "--out", folder / "live.json"], env=env, timeout=280, check=True)
    return check_trace(trace, args.vision)


def main():
    if sys.argv[1:2] == ["--record"]:
        return trace_gateway(sys.argv[2], sys.argv[3:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=Path)
    p.add_argument("model", type=Path, help="Qwen2.5 0.5B Q8 for Studio or LFM2-VL 1.6B Q8 for vision")
    p.add_argument("out", type=Path, help="new directory")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--vision", type=Path)
    group.add_argument("--voice", type=Path)
    p.add_argument("--weights", type=Path, default=ROOT / "build/voice-data")
    args = p.parse_args()
    require(os.name == "nt" and ctypes.windll.kernel32.GetConsoleCP(), "use a Windows console for CTRL_BREAK_EVENT")
    require(b"Xe-LPG SIMD" in subprocess.check_output([args.engine, "--help"], env=clean_env()), args.engine)
    args.out.mkdir(parents=True)
    a, b = trial(args, 0), trial(args, 1)
    require(len(a) == len(b), "generation count drift")
    for (x, cx, ex), (y, cy, ey) in zip(a, b):
        n = min(len(x), len(y))
        require(cx == cy and ex == ey and (cx or len(x) == len(y)) and x[:n] == y[:n], (x, y))
        print("cancelled prefix" if cx else "complete", len(x), len(y), digest(x[:n]))


if __name__ == "__main__":
    raise SystemExit(main())
