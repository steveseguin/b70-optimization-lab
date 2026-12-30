"""Client-only native speech checks. Requires an existing local Arcane Studio gateway."""

import argparse
import base64
import collections
import contextlib
import hashlib
import http.client as http_client
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import wave
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "serve"))
import ws_stdlib as ws

ORIGIN = "https://socialstream.ninja"
SAMPLE = "Hello world, this is Arcane Voice running completely bare metal."
clock = time.perf_counter


def ms(t0):
    return round((clock() - t0) * 1000, 2)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def score(reference, hypothesis):
    """Word error rate for the fixed English test sentence, ignoring punctuation."""
    x, y = [re.findall("[a-z']+", s.lower()) for s in (reference, hypothesis)]
    row = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        nxt = [i]
        for j, b in enumerate(y, 1):
            nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j - 1] + int(a != b)))
        row = nxt
    return round(row[-1] / max(1, len(x)), 4)


def send(c, kind, **kw):
    c.send(json.dumps(dict(type=kind, **kw)))


def recv(c, end):
    rem = end - clock()
    if rem <= 0:
        raise TimeoutError("WS deadline")
    event = json.loads(c.recv(rem))
    if event["type"] == "error":
        err = event.get("error") or {}
        raise ValueError("WS error " + str(err)[:300])
    return event


def wait(c, kind, timeout=10):
    end = clock() + timeout
    while True:
        ev = recv(c, end)
        if ev["type"] == kind:
            return ev


def append(c, pcm):
    """Feed 100 ms of 24 kHz mono s16le per message without a playback clock."""
    for at in range(0, len(pcm), 4800):
        send(c, "input_audio_buffer.append", audio=base64.b64encode(pcm[at : at + 4800]).decode("ascii"))


class Studio:
    def __init__(self, port, model):
        self.port = port
        self.model = model
        self.token = os.environ.get("ARCANE_STUDIO_TOKEN", "")
        self.sample = b""

    def http(self, method, path, body=None, headers=None):
        h = {"Origin": ORIGIN, **(headers or {})}
        if self.token and method != "OPTIONS":
            h["Authorization"] = "Bearer " + self.token
        if isinstance(body, dict):
            body = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        c = http_client.HTTPConnection("127.0.0.1", self.port, timeout=75)
        try:
            t = clock()
            c.request(method, path, body, h)
            r = c.getresponse()
            raw = r.read()
            elapsed = ms(t)
            check(r.status in (200, 204), f"{method} {path} returned status {r.status}")
            return raw, elapsed, r.headers
        finally:
            c.close()

    @contextlib.contextmanager
    def dial(self, path):
        protos = ["realtime"]
        if self.token:
            protos.append("arcane-token." + self.token)
        c = ws.ws_connect(
            f"ws://127.0.0.1:{self.port}" + path, protocols=protos, headers={"Origin": ORIGIN}, timeout=20
        )
        try:
            yield c
        finally:
            c.close(timeout=1)

    def health(self):
        h = json.loads(self.http("GET", "/health")[0])
        caps = h["capabilities"]
        check(caps.get("realtime") and caps.get("stt_stream_ws"), "voice unavailable")
        return {k: caps.get(k) for k in ("realtime", "stt_stream_ws")}

    def preflight(self):
        _, _, h = self.http(
            "OPTIONS",
            "/v1/audio/speech",
            headers={
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        check(
            h.get("Access-Control-Allow-Origin") == ORIGIN
            and h.get("Access-Control-Allow-Private-Network") == "true"
            and "POST" in {s.strip().upper() for s in h.get("Access-Control-Allow-Methods", "").split(",")}
            and {"authorization", "content-type"}
            <= {s.strip().lower() for s in h.get("Access-Control-Allow-Headers", "").split(",")}
            and "origin" in h.get("Vary", "").lower(),
            "missing browser preflight permission",
        )
        return dict(origin=ORIGIN, pna=True)

    def voices(self):
        ids = [v["id"] for v in json.loads(self.http("GET", "/v1/audio/voices")[0])["voices"]]
        check({"af_heart", "af_bella", "am_adam"} <= set(ids), "missing Kokoro voices")
        return dict(ids=ids)

    def speech(self, s):
        raw, tts, h = self.http(
            "POST",
            "/v1/audio/speech",
            {"voice": "af_heart", "input": s, "response_format": "wav", "stream": False},
        )
        with wave.open(io.BytesIO(raw)) as wav:
            check((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000), "WAV format")
            pcm = wav.readframes(wav.getnframes())
        check(len(pcm) > 4800 and any(pcm), "missing synthesized audio")
        return raw, pcm, tts

    def roundtrip(self):
        raw, pcm, tts = self.speech(SAMPLE)
        self.sample = pcm
        body, stt, _ = self.http("POST", "/v1/audio/transcriptions", raw, {"Content-Type": "audio/wav"})
        s = json.loads(body)["text"]
        wer = score(SAMPLE, s)
        duration = round(len(pcm) / 48, 2)
        check(wer <= 0.25, "HTTP WER " + str((wer, s)))
        return dict(
            audio_ms=duration,
            pcm_sha256=hashlib.sha256(pcm).hexdigest(),
            tts_ms=tts,
            tts_rtf=round(tts / duration, 4),
            stt_ms=stt,
            stt_rtf=round(stt / duration, 4),
            text=s,
            wer=wer,
        )

    def stream(self, paced):
        pcm = self.sample
        check(pcm, "Missing Kokoro sample from HTTP check")
        with self.dial("/v1/audio/transcriptions/stream") as c:
            wait(c, "ready")
            send(c, "config", vad="silero", sample_rate=24000, encoding="pcm_s16le")
            t = clock()
            first = partial = final = None
            out = ""
            events = collections.Counter()
            # 20 ms at 24 kHz. Include silence so VAD can close the utterance.
            step = 960
            data = pcm + bytes(48000)
            pos = 0
            end = t + 40
            while final is None:
                if pos < len(data) and (not paced or clock() >= t + pos / 48000):
                    c.send(data[pos : pos + step])
                    pos += step
                    if not paced:
                        continue
                deadline = end if pos >= len(data) else min(end, t + pos / 48000)
                try:
                    e = recv(c, deadline)
                except TimeoutError:
                    if clock() >= end:
                        raise
                    continue
                kind = e["type"]
                events[kind] += 1
                if kind == "vad" and e.get("state") == "speech_start" and first is None:
                    first = ms(t)
                if kind in ("partial", "stable") and partial is None:
                    partial = ms(t)
                if kind == "final":
                    final = ms(t)
                    out = e.get("text", "")
            ack = []
            for seq in (101, 102):
                send(c, "reset", seq=seq)
            for _ in range(2):
                ack.append(wait(c, "reset_ack")["seq"])
            wer = score(SAMPLE, out)
            check(
                ack == [101, 102] and first is not None and partial is not None and wer <= 0.4,
                "WS VAD/partial/word-error/reset " + str((dict(events), out, ack, wer)),
            )
            return dict(
                paced=paced,
                events=dict(events),
                onset_ms=first,
                partial_ms=partial,
                final_ms=final,
                text=out,
                wer=wer,
                ack=ack,
                audio_ms=round(len(pcm) / 48, 2),
                final_relative_to_clip_end_ms=round(final - len(pcm) / 48, 2) if paced else None,
                rtf=round(final / (len(pcm) / 48), 4),
            )

    def realtime(self, vad):
        question = (
            "Explain in detail how a bicycle works. Describe each moving part."
            if vad
            else "Explain in detail how suspension bridges work. Describe each part and give three examples."
        )
        _, prompt, _ = self.speech(question)
        if vad:
            _, interrupt, _ = self.speech("Wait a moment. I have a different question.")
        path = "/v1/realtime" + (("?" + urlencode({"model": self.model})) if self.model else "")
        completed = "conversation.item.input_audio_transcription.completed"
        with self.dial(path) as c:
            wait(c, "session.created")
            detector = {
                "type": "server_vad",
                "silence_duration_ms": 480,
                "interrupt_response": True,
                "create_response": False,
            }
            send(
                c,
                "session.update",
                session={
                    "voice": "af_heart",
                    "input_audio_sample_rate": 24000,
                    "turn_detection": detector if vad else None,
                    "temperature": 0,
                    "max_response_output_tokens": 256,
                    "instructions": "Answer in English. Use eight full sentences.",
                },
            )
            sess = wait(c, "session.updated")["session"]
            check(sess["input_audio_sample_rate"] == 24000, "session update")
            append(c, prompt)
            t = clock()
            if vad:
                append(c, bytes(48000))
            else:
                send(c, "input_audio_buffer.commit")
            transcript = wait(c, completed, 35)["transcript"]
            transcription_ms = ms(t)
            check(transcript.strip(), "empty transcript")
            tcreate = clock()
            send(c, "response.create")
            ev = wait(c, "response.audio.delta", 90)
            first_ms = ms(t)
            create_ms = ms(tcreate)
            rid = ev["response_id"]
            iid = ev["item_id"]
            data = base64.b64decode(ev["delta"], validate=True)
            check(len(data) > 0 and len(data) % 2 == 0, "reply PCM missing")
            # Count deltas already on the wire separately from stale audio after response.done.
            cancel = clock()
            if vad:
                append(c, interrupt)
            else:
                send(c, "response.cancel", response_id=rid)
            end = cancel + 12
            in_flight = after = 0
            vad_onset_ms = None
            second = None
            done = None
            while done is None:
                e = recv(c, end)
                k = e["type"]
                if k == "input_audio_buffer.speech_started":
                    vad_onset_ms = ms(cancel)
                if k == completed:
                    second = e["transcript"]
                if k == "response.audio.delta" and e["response_id"] == rid:
                    in_flight += 1
                if k == "response.done" and e["response"]["id"] == rid:
                    done = e["response"]
                    cancel_ms = ms(cancel)
            reason = (done.get("status_details") or {}).get("reason")
            check(
                done["status"] == "cancelled" and reason == ("turn_detected" if vad else "client_cancelled"),
                "interruption failed " + str((done["status"], reason)),
            )
            heard_ms = len(data) // 48
            send(c, "conversation.item.truncate", item_id=iid, content_index=0, audio_end_ms=heard_ms)
            if vad:
                append(c, bytes(48000))
            truncated = False
            end = clock() + 20
            while not truncated or (vad and second is None):
                e = recv(c, end)
                k = e["type"]
                if k == "conversation.item.truncated":
                    check(e["item_id"] == iid and e["audio_end_ms"] == heard_ms, "wrong truncate")
                    truncated = True
                if k == completed:
                    second = e["transcript"]
                if k == "response.audio.delta" and e["response_id"] == rid:
                    after += 1
            send(c, "input_audio_buffer.clear")
            end = clock() + 8
            while True:
                e = recv(c, end)
                if e["type"] == "response.audio.delta" and e["response_id"] == rid:
                    after += 1
                if e["type"] == "input_audio_buffer.cleared":
                    break
            check(after == 0, "post-cancellation audio")
            check(
                not vad or (vad_onset_ms is not None and second and second.strip()),
                "VAD did not recognize follow-up speech",
            )
            return dict(
                transcript=transcript,
                transcription_ms=transcription_ms,
                create_to_audio_ms=create_ms,
                input_end_to_audio_ms=first_ms,
                first_pcm_bytes=len(data),
                audio_input="accelerated PCM",
                input_vad_ms=vad_onset_ms,
                cancel_ms=cancel_ms,
                reason=reason,
                done=done["status"],
                truncated_ms=heard_ms,
                in_flight_deltas=in_flight,
                post_cancel_deltas=after,
                follow_up_transcript=second,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="")
    p.add_argument(
        "--barge",
        help="Select explicit cancellation, spoken interruption, both, or audio checks only",
        choices=("manual", "vad", "both", "none"),
        default="both",
    )
    p.add_argument("--no-paced", help="Skip the real-time-paced transcription check", action="store_true")
    args = p.parse_args()
    if not 1 <= args.port <= 65535:
        p.error("--port must be 1 to 65535")
    studio = Studio(args.port, args.model)
    tests = {
        "health": studio.health,
        "preflight": studio.preflight,
        "voices": studio.voices,
        "http": studio.roundtrip,
        "stream_fast": lambda: studio.stream(False),
    }
    if not args.no_paced:
        tests["stream_paced"] = lambda: studio.stream(True)
    if args.barge in ("manual", "both"):
        tests["manual"] = lambda: studio.realtime(False)
    if args.barge in ("vad", "both"):
        tests["vad"] = lambda: studio.realtime(True)
    tests["after"] = studio.health
    result = {}
    for name, fn in tests.items():
        t = clock()
        try:
            item = {"ok": True, **fn()}
        except Exception as exc:
            msg = f"{type(exc).__name__} {exc}"
            item = {"ok": False, "error": msg.replace(studio.token, "[redacted]") if studio.token else msg}
        item["elapsed_ms"] = ms(t)
        print(name, json.dumps(item), flush=True)
        result[name] = item
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return int(not all(r["ok"] for r in result.values()))


if __name__ == "__main__":
    raise SystemExit(main())
