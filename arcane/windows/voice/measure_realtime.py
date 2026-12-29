"""Windows loopback Studio probe. Use only synthetic input and a dedicated local worker."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import secrets
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_gateway import ROOT, SITE, clean_env, digest, free_port, require, service, trace_gateway
from check_live import Studio, recv, send, wait

sys.path.insert(0, str(ROOT / "serve"))

clock = time.perf_counter  # shared Windows QPC epoch across client and server
QUESTIONS = ("How does a bicycle work?", "Why does it need brakes?", "What makes it go faster?")
INSTRUCTION = ("Answer in English, in one short conversational sentence. Speak naturally. "
               "No lists, headings, code, introductions, or reasoning. Answer the question directly.")


def record(out, args):
    # Observe existing boundaries without adding extra requests, changing queueing,
    # recording credentials, or sending internal timing data through the public API.
    import realtime_bridge as bridge
    import universal_server as api
    events = []

    def observe(cls, name, stage, predicate=None, after=False):
        original = getattr(cls, name)

        def call(obj, *a, **kw):
            enabled = predicate is None or predicate(*a, **kw)
            if enabled and not after:
                events.append((stage, clock()))
            result = original(obj, *a, **kw)
            if enabled and after:
                events.append((stage, clock()))
            return result
        setattr(cls, name, call)

    observe(bridge.RealtimeSession, "_on_stt_event", "vad", lambda e: e.get("state") == "speech_end")
    observe(bridge.RealtimeSession, "_emit", "final",
            lambda k, **kw: k == "conversation.item.input_audio_transcription.completed")
    observe(api._RealtimeTurn, "generate", "submit")
    observe(api._RealtimeTurn, "prompt", "encoded", after=True)
    observe(bridge.ClauseSplitter, "push", "content", lambda text: bool(text.strip()))
    observe(bridge.HttpTts, "open", "tts")
    observe(bridge._TtsCall, "read", "pcm", after=True)
    try:
        return trace_gateway(out / "protocol", args)
    finally:
        (out / "events.json").write_text(json.dumps(events), encoding="utf8")


def paced(c, pcm, result, stop):
    # Mark end of the last 10 ms frame with peak at least -40 dBFS.
    end = 0
    for i in range(0, len(pcm), 480):
        if max(map(abs, memoryview(pcm[i:i+480]).cast('h'))) >= 328:
            end = i + 480
    require(end, "silent input")
    buf = pcm + bytes(62400)
    start = clock()
    for i in range(0, len(buf), 960):
        deadline = start + (i + 960) / 48000
        if stop.wait(max(0, deadline-clock())):
            return
        if i < end <= i+960:
            result["end"] = clock() - (i+960-end)/48000
        send(c, "input_audio_buffer.append", audio=base64.b64encode(buf[i:i+960]).decode("ascii"))


def conversation(client, clips, limit, hold):
    results = []
    with client.dial("/v1/realtime?model=voice-test") as c:
        wait(c, "session.created")
        config = dict(instructions=INSTRUCTION, temperature=0, max_response_output_tokens=limit,
                      input_audio_sample_rate=24000, voice="af_heart")
        if hold is not None:
            config["turn_detection"] = dict(type="server_vad", silence_duration_ms=hold)
        send(c, "session.update", session=config)
        vad = wait(c, "session.updated")["session"]["turn_detection"]
        require(vad["create_response"] and vad["interrupt_response"], vad)
        for question, pcm in clips:
            row = dict(question=question, input_sha=hashlib.sha256(pcm).hexdigest(),
                       hold=vad["silence_duration_ms"], start=clock())
            stop = threading.Event()
            writer = threading.Thread(target=paced, args=(c, pcm, row, stop), daemon=True)
            writer.start()
            try:
                while True:
                    ev = recv(c, row["start"] + 90)
                    kind = ev["type"]
                    if kind == "input_audio_buffer.speech_stopped":
                        stop.set()
                    elif kind == "conversation.item.input_audio_transcription.completed":
                        row["transcript"] = ev["transcript"]
                    elif kind == "response.audio_transcript.delta":
                        row.setdefault("first_clause", ev["delta"])
                    elif kind == "response.audio.delta" and "client" not in row:
                        row["client"] = clock()
                        require(base64.b64decode(ev["delta"], validate=True), "empty audio")
                    elif kind == "response.done":
                        require(ev["response"]["status"] == "completed", ev)
                        break
            finally:
                stop.set()
                writer.join(3)
            require("end" in row and row.get("transcript"), row)
            if "client" not in row:
                print("NO AUDIO", row["transcript"], flush=True)
                results.append(row)
                continue
            print("turn", len(results)+1, row["transcript"], repr(row["first_clause"]),
                  round(1000*(row["client"]-row["end"]), 1), flush=True)
            results.append(row)
    return results


def run(args, out):
    out.mkdir(parents=True)
    env = clean_env()
    env["TEMP"] = env["TMP"] = str(out)
    env["PYTHONUTF8"] = "1"
    port, vport = free_port(), free_port()
    env["ARCANE_STUDIO_TOKEN"] = secrets.token_hex(24)
    config = json.loads((ROOT / "serve/examples/arcane-studio.phase3.example.json").read_bytes())
    config.update(host="127.0.0.1", port=port, voice_server=f"http://127.0.0.1:{vport}")
    config["auth"].pop("token_file", None)
    config["cors"] = dict(origins=[SITE], allow_private_network=True)
    config["models"] = [dict(id="voice-test", kind="llm", roles=["main"], model_path=str(args.model.resolve()),
                             card="0", ctx=32768, mode="lossless", kv="f16", slots=1, pin=True, idle_ttl_s=0,
                             vram_est_mib=8192, host_ram_est_mib=8192, default_lane="interactive", env={})]
    cfg = out / "studio.json"
    cfg.write_text(json.dumps(config), encoding="utf8")
    voice = [args.voice, "--weights-dir", args.weights, "--serve", "--threads", str(args.threads),
             "--host", "127.0.0.1", "--port", str(vport)]
    command = [sys.executable, "-B", "-S", __file__, "--record", out, "--engine-bin", args.engine,
               "--studio-config", cfg]
    with service(voice, vport, env, out / "voice.log"):
        with service(command, port, env, out / "engine.log"):
            client = Studio(port, "voice-test")
            client.token = env["ARCANE_STUDIO_TOKEN"]
            clips = [(q, client.speech(q)[1]) for q in QUESTIONS]
            rows = conversation(client, clips, args.limit, args.hold)
            if args.interrupt:
                for label, vad in (("manual", False), ("vad", True)):
                    sample = client.realtime(vad)
                    print(label, sample["cancel_ms"], "ms, stale", sample["post_cancel_deltas"], flush=True)
                    (out / (label + ".json")).write_text(json.dumps(sample, indent=2), encoding="utf8")
    events = json.loads((out / "events.json").read_bytes())
    lines = (out / "protocol").read_text().splitlines()
    ready = next(s for s in lines if s.startswith("@@READY "))
    require({"mode=lossless", "kv=f16", "slots=1", "ctx=32768"} <= set(ready.split()), ready)
    ids, turns, fed = [], [], None
    cancelled = []
    for line in lines:
        if line.startswith("@@FED "):
            require(fed is None, "second prefill before completion")
            fed = line
        elif line.startswith(("@@TOK ", "@@EOS ")):
            ids.append(int(line.split()[1]))
        elif line.startswith("@@DONE "):
            require(fed and ids, line)
            if "reason=cancelled" in line:
                cancelled.append(ids)
            else:
                turns.append((fed, ids))
            ids, fed = [], None
    require(not ids and fed is None and len(turns) == len(rows), turns)
    require(len(cancelled) == (2 if args.interrupt else 0), "incomplete cancellation checks")
    if args.expect_reuse:
        for fed, _ in turns[1:]:
            fields = dict(t.split("=", 1) for t in fed.split() if "=" in t)
            require(int(fields.get("restored", 0)) > 0, "prefix missed: " + fed)
    for row, (fed, tokens) in zip(rows, turns):
        if "client" not in row:
            row.update(fed=fed, ids=tokens, sha256=digest(tokens), total=None)
            continue
        for name, t in events:
            if row["start"] <= t <= row["client"]:
                row.setdefault(name, t)
        stages = ["end", "vad", "final", "content", "tts", "pcm", "client"]
        row.update(fed=fed, ids=tokens, sha256=digest(tokens),
                   submit_ms=round(1000*(row["submit"]-row["final"]), 3),
                   encode_ms=round(1000*(row["encoded"]-row["submit"]), 3),
                   ms=[round(1000*(row[b]-row[a]),3) for a,b in zip(stages, stages[1:])],
                   total=round(1000*(row["client"]-row["end"]),3))
        print(row["ms"], row["total"], fed, flush=True)
    (out / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    require(all(row["total"] is not None for row in rows), "a turn ended without any audio")
    return [(r["input_sha"], r["transcript"], r["ids"]) for r in rows], cancelled


if __name__ == "__main__":
    if sys.argv[1:2] == ["--record"]:
        raise SystemExit(record(Path(sys.argv[2]), sys.argv[3:]))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=Path)
    p.add_argument("voice", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=ROOT / "build/voice-data")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--hold", type=int)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--expect-reuse", action="store_true", help="require a warm prefix on both follow-ups")
    p.add_argument("--interrupt", action="store_true", help="also check manual and spoken interruption")
    opts = p.parse_args()
    first, second = (run(opts, opts.out.resolve() / str(i)) for i in range(2))
    require(first[0] == second[0], "input, transcript or greedy ID drift between workers")
    for x, y in zip(first[1], second[1]):
        n = min(len(x), len(y))
        require(n and x[:n] == y[:n], "interrupted prefix drift")
