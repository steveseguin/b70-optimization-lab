#!/usr/bin/env python3
"""Inkling-2-Mini on one Arc Pro B70 card: an OpenAI-compatible LAN server around our own engine (ink_run INK_SERVE=1).

Adapted from /home/steve/dsv41-serve (the DeepSeek server): one engine process holds the model and one conversation.
A request whose conversation extends the held one is read from where the engine stopped; any other conversation
starts over in the engine (milliseconds), from the longest saved prompt in the library that it starts with (a long
document loads in seconds), else from position 0. Answers are the model's greedy text (guessing only makes them
faster and never changes them), so temperature and the other sampling settings are accepted and ignored.

The model always writes a thinking part first; "reasoning_effort" (none / minimal / low / medium / high / xhigh / max
or 0-0.99) sets how much (the chat template's "Thinking effort level"; default 0.9, the template's own), and the
"-chat" model name uses "none". Earlier answers' thinking stays in the conversation (the template renders it), which
is what lets a follow-up turn continue the held conversation instead of reading everything again.

Config: config.json next to this file. Logs: logs/. Health: GET /health. Library: POST /admin/save {"name": ...}
saves what the engine has read; GET /admin/library lists the saved prompts.
"""
import asyncio
import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import jinja2
from aiohttp import web

HERE = Path(__file__).resolve().parent
CFG = json.loads(Path(os.environ.get("INK_SERVE_CONFIG") or (HERE / "config.json")).read_text())
LOG_DIR = HERE / "logs"
LOG_DIR.mkdir(exist_ok=True)
MODEL = CFG.get("model_name", "inkling-2-mini")
LIB = Path(CFG.get("library", "/mnt/fast-ai/inkling-cache/lib"))

# special tokens (the GGUF's vocabulary)
EOS = 200006         # <|content_model_end_sampling|>: the end of the model's turn
MSG_MODEL = 200001   # <|message_model|>
C_TEXT = 200004      # <|content_text|>
C_THINK = 200008     # <|content_thinking|>
END_MSG = 200010     # <|end_message|>
C_TOOL_JSON = 200049 # <|content_invoke_tool_json|>
C_TOOL_TEXT = 200057 # <|content_invoke_tool_text|>


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG_DIR / "server.log", "a") as f:
        f.write(line + "\n")


def jerr(cls, msg, typ="invalid_request_error", code=None):
    e = {"message": msg, "type": typ}
    if code:
        e["code"] = code
    return cls(text=json.dumps({"error": e}), content_type="application/json")


# ---------------------------------------------------------------------------------------------- tokenizer
class Tokenizer:
    """llama.cpp's tokenizer for this model (bin/tokhelper, vocabulary only; Unsloth's b12588-mix release)."""

    def __init__(self):
        import subprocess
        self.p = subprocess.Popen([str(HERE / "bin" / "tokhelper"), CFG["gguf"]], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)
        self.lock = threading.Lock()
        self.p.stdin.write(b"V\n")
        self.p.stdin.flush()
        n = int(self.p.stdout.readline().split()[1])
        self.pieces = [bytes.fromhex(self.p.stdout.readline().strip().decode()) for _ in range(n)]

    def encode(self, text_bytes: bytes):
        with self.lock:
            self.p.stdin.write(b"T " + text_bytes.hex().encode() + b"\n")
            self.p.stdin.flush()
            r = self.p.stdout.readline().split()
        if not r or r[0] != b"I":
            raise RuntimeError("tokenizer failed")
        return [int(x) for x in r[1:]]

    def bytes_of(self, ids):
        return b"".join(self.pieces[i] for i in ids)


# ---------------------------------------------------------------------------------------------- pictures
# A picture in a message is decoded here (Pillow: RGB, alpha dropped, like the reference's stb_image), resized only
# when it would give more than image_max_rows rows (the reference's size rule and Pillow's bicubic filter), saved as
# raw RGB under image_dir, and stands in the rendered prompt as <|image:<sha256>|> in place of the template's
# <|unused_200054|>. Tokenized, it becomes its rows' ids: 2^30 + (key + r) mod (2^30 - 1), key = 30 bits of the
# hash (the engine registers the rows under those ids from a V line). (notes/inkling2-vision.md)
IMG_DIR = Path(CFG.get("image_dir", "/mnt/fast-ai/inkling-cache/img"))
IMG_MAX_ROWS = int(CFG.get("image_max_rows", 4096))
IMG_MAX_BYTES = int(CFG.get("image_max_bytes", 32 << 20))
IMAGES = {}      # sha -> {"w", "h", "key", "rows", "path"}
FIRST_ROW = {}   # the first row id of each picture -> sha
XID0, XSPAN = 1 << 30, (1 << 30) - 1
PLACEHOLDER = "<|unused_200054|>"
IMG_MARK = re.compile(rb"<\|image:([0-9a-f]{64})\|>")


def _f32(x):
    import struct
    return struct.unpack("f", struct.pack("f", x))[0]


def _align40(v):
    return (v + 39) // 40 * 40


def picture_rows(w, h):
    return (_align40(w) // 40) * (_align40(h) // 40)


def _fit_size(w, h):
    """The reference's size for a picture above the cap (mtmd-image.cpp calc_size_preserved_ratio, float math)."""
    import math
    maxp = IMG_MAX_ROWS * 1600

    def rnd(x):  # std::round: half away from zero
        return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))
    wb = max(40, rnd(_f32(_f32(float(w)) / 40.0)) * 40)
    hb = max(40, rnd(_f32(_f32(float(h)) / 40.0)) * 40)
    if hb * wb > maxp:
        beta = _f32(math.sqrt(_f32(_f32(_f32(float(h)) * _f32(float(w))) / _f32(float(maxp)))))
        hb = max(40, int(math.floor(_f32(_f32(_f32(float(h)) / beta) / 40.0))) * 40)
        wb = max(40, int(math.floor(_f32(_f32(_f32(float(w)) / beta) / 40.0))) * 40)
    return wb, hb


def load_picture(data: bytes):
    """Picture file bytes -> its sha (registered in IMAGES, RGB file written)."""
    import io
    from PIL import Image
    if len(data) > IMG_MAX_BYTES:
        raise jerr(web.HTTPBadRequest, f"picture too large ({len(data)} bytes, at most {IMG_MAX_BYTES})")
    Image.MAX_IMAGE_PIXELS = 64_000_000
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            im = im.point(lambda v: v * (1 / 256)).convert("L")
        im = im.convert("RGB")
    except Exception as ex:
        raise jerr(web.HTTPBadRequest, f"cannot read the picture: {str(ex)[:200]}")
    w, h = im.size
    if _align40(w) * _align40(h) > IMG_MAX_ROWS * 1600:
        im = im.resize(_fit_size(w, h), Image.BICUBIC)
        w, h = im.size
    rgb = im.tobytes()
    dg = hashlib.sha256(rgb + f"{w}x{h}".encode()).digest()
    sha = dg.hex()
    path = IMG_DIR / f"{sha}.rgb"
    if not path.exists():
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(rgb)
        os.replace(tmp, path)
    key = int.from_bytes(dg[:4], "little") & ((1 << 30) - 1)
    IMAGES[sha] = {"w": w, "h": h, "key": key, "rows": picture_rows(w, h), "path": str(path)}
    FIRST_ROW[XID0 + key % XSPAN] = sha
    return sha


def picture_bytes(part):
    """The bytes of an image content part: OpenAI image_url (data: URL), Responses input_image, Anthropic base64."""
    import base64
    url = None
    if part.get("type") == "image" and isinstance(part.get("source"), dict):
        src = part["source"]
        if src.get("type") == "base64":
            return base64.b64decode(src.get("data", ""), validate=False)
        url = src.get("url")
    iu = part.get("image_url")
    if isinstance(iu, dict):
        url = iu.get("url")
    elif isinstance(iu, str):
        url = iu
    if not url and isinstance(part.get("url"), str):
        url = part["url"]
    if isinstance(url, str) and url.startswith("data:"):
        head, _, body = url.partition(",")
        if ";base64" not in head:
            raise jerr(web.HTTPBadRequest, "picture data: URLs must be base64")
        return base64.b64decode(body, validate=False)
    raise jerr(web.HTTPBadRequest, "pictures must come as base64 data (a data: URL or a base64 source); web addresses are not fetched")


def picture_ids(sha):
    info = IMAGES.get(sha)
    if info is None:
        raise jerr(web.HTTPBadRequest, "unknown picture " + sha[:12])
    return [XID0 + (info["key"] + r) % XSPAN for r in range(info["rows"])]


def encode_marked(b: bytes):
    """Prompt bytes (with picture marks) -> ids."""
    out, pos = [], 0
    for m in IMG_MARK.finditer(b):
        if m.start() > pos:
            out += TOK.encode(b[pos:m.start()])
        out += picture_ids(m.group(1).decode())
        pos = m.end()
    if pos < len(b):
        out += TOK.encode(b[pos:])
    return out


def bytes_of_marked(ids):
    out, i = [], 0
    while i < len(ids):
        t = ids[i]
        if t >= XID0:
            sha = FIRST_ROW.get(t)
            if sha is None:
                raise RuntimeError("picture rows without their picture")
            out.append(f"<|image:{sha}|>".encode())
            i += IMAGES[sha]["rows"]
        else:
            out.append(TOK.pieces[t])
            i += 1
    return b"".join(out)


def pictures_in(b: bytes):
    seen = []
    for m in IMG_MARK.finditer(b):
        sha = m.group(1).decode()
        if sha not in seen:
            seen.append(sha)
    return seen


def render_marked(messages, effort, tools=None) -> str:
    """render() with each picture's mark in place of the template's placeholder, in message order."""
    text = render(messages, effort, tools)
    shas = [p["sha"] for m in messages if isinstance(m.get("content"), list)
            for p in m["content"] if isinstance(p, dict) and p.get("type") == "image"]
    pieces = text.split(PLACEHOLDER)
    if len(pieces) != len(shas) + 1:
        raise jerr(web.HTTPBadRequest, "the pictures and the template's picture places do not match")
    out = [pieces[0]]
    for sha, rest in zip(shas, pieces[1:]):
        out += [f"<|image:{sha}|>", rest]
    return "".join(out)


class StreamText:
    """Token bytes in, whole UTF-8 text out (a character split over tokens waits for its last byte)."""

    def __init__(self):
        self.buf = b""

    def add(self, b: bytes) -> str:
        self.buf += b
        for cut in range(len(self.buf), max(-1, len(self.buf) - 4), -1):
            try:
                s = self.buf[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.buf = self.buf[cut:]
            return s
        return ""

    def flush(self) -> str:
        s = self.buf.decode("utf-8", "replace")
        self.buf = b""
        return s


# ---------------------------------------------------------------------------------------------- template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_jenv = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_jenv.filters["tojson"] = _tojson
_jenv.globals["raise_exception"] = _raise
# (the {% generation %} marks are a training-time extension; they change nothing in the text)
_TPL = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", (HERE / "chat_template.jinja").read_text())
TEMPLATE = _jenv.from_string(_TPL)
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def render(messages, effort, tools=None) -> str:
    kw = dict(messages=messages)
    if effort is not None:
        kw["reasoning_effort"] = effort
    if tools:
        kw["tools"] = tools
    return TEMPLATE.render(**kw)


# ---------------------------------------------------------------------------------------------- answers
class Parts:
    """The model's turn as it is written, by its special tokens: <|message_model|>[name]<|content_...|> ...
    <|end_message|> parts (thinking, text, tool calls), then the end token."""

    def __init__(self):
        self.kind = None        # None (between parts), "head", "think", "text", "tool", "tooltext", "other"
        self.head = b""
        self.reasoning = ""
        self.content = ""
        self.calls = []         # OpenAI tool calls
        self.raw_calls = []     # (name, json text) as written
        self.tool_buf = b""
        self.rt, self.ct = StreamText(), StreamText()
        self.ended = False

    def take(self, toks, pieces):
        """Returns (new reasoning text, new content text)."""
        r, c = "", ""
        for t in toks:
            if t == EOS:
                self.ended = True
                r += self.rt.flush()
                c += self.ct.flush()
                continue
            if t == MSG_MODEL:
                self.kind, self.head = "head", b""
                continue
            if t == C_THINK:
                self.kind = "think"
                continue
            if t == C_TEXT:
                self.kind = "text"
                continue
            if t in (C_TOOL_JSON, C_TOOL_TEXT):
                self.kind, self.tool_buf = ("tool" if t == C_TOOL_JSON else "tooltext"), b""
                continue
            if t == END_MSG:
                if self.kind == "think":
                    r += self.rt.flush()
                elif self.kind == "text":
                    c += self.ct.flush()
                elif self.kind in ("tool", "tooltext"):
                    self._call(self.head.decode("utf-8", "replace"), self.tool_buf.decode("utf-8", "replace"))
                self.kind = None
                continue
            b = pieces[t]
            if self.kind == "head":
                self.head += b
            elif self.kind == "think":
                r += self.rt.add(b)
            elif self.kind == "text":
                c += self.ct.add(b)
            elif self.kind in ("tool", "tooltext"):
                self.tool_buf += b
        self.reasoning += r
        self.content += c
        return r, c

    def _call(self, name, text):
        self.raw_calls.append((name, text))
        args = {}
        try:
            j = json.loads(text)
            if isinstance(j, dict):
                name = j.get("name", name) or name
                a = j.get("args", j.get("arguments", {}))
                args = a if isinstance(a, dict) else {"arguments": a}
        except ValueError:
            args = {"arguments": text}
        self.calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                           "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})


# ---------------------------------------------------------------------------------------------- engine
class EngineError(Exception):
    pass


def _parse_int_cfg(name, val):
    if isinstance(val, bool) or val is None:
        raise SystemExit(f"config.json: {name} must be an integer (got {val!r})")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s[0] in "+-" and len(s) > 1 and s[1:].isdigit())):
            return int(s)
    raise SystemExit(f"config.json: {name} must be an integer (got {val!r})")


# B70 host-side allocation ledger. Keep these byte counts synchronized with multi_plan.hpp: auto mode must make the
# same choice before spawning either a single-card or split engine (the split's worst resident allocation is its tail).
B70_BYTES = int(31.89 * (1 << 30))
DP_RESIDENT_BYTES = 15_329_512_448
SPLIT_RESIDENT_BYTES = 11_706_444_800
FIXED_WORKSPACE_BYTES = 611_967_416
RING9_STAGING_BYTES = 8_388_608
RING9_BASE_UBATCH = 512
RING9_MAX_UBATCH = 896
RING9_WORKSPACE_BYTES_PER_TOKEN = 1 << 20
RING9_REPACK_PEAK_BYTES = 512 << 20
SWA_WINDOW = 1024
SWA_PVB = 128
GIB = 1 << 30


def estimate_ring9(seqs, ctx, split=False, ubatch=RING9_BASE_UBATCH, ring_enabled=True, vt=True,
                   available_bytes=B70_BYTES):
    """Pre-upload ledger using the effective K/V lengths; available_bytes is the limiting live-free budget."""
    resident = SPLIT_RESIDENT_BYTES if split else DP_RESIDENT_BYTES
    aligned_ctx = (ctx + 15) // 16 * 16 if vt else ctx
    kv_lengths = ctx + aligned_ctx
    full = (8192 if split else 16384) * kv_lengths
    swa_k = ((ctx * 2048 + 4095) // 4096) * 4096
    swa_v = ((aligned_ctx * 2048 + 4095) // 4096) * 4096
    full_swa = (20 if split else 40) * (swa_k + swa_v)
    workspace = (FIXED_WORKSPACE_BYTES + 2304 * seqs + 98304 * max(15, seqs)
                 + 804096 * max(8, seqs) + 4 * ctx
                 + 12480 * max(16, seqs) * (ctx // 128 + 2) + 512 * max(0, seqs - 8)
                 + max(0, ubatch - RING9_BASE_UBATCH) * RING9_WORKSPACE_BYTES_PER_TOKEN)
    ring_width = split_ring_width(ubatch)
    ring_active = vt and ring_enabled and ring_width < ctx
    standard_ring = ring_width if ring_active else 0  # zero prices full-context SWA slabs
    ring9_valid = (ring_active and 1 <= ubatch <= 896 and ring_width == 2048 and 1 <= SWA_WINDOW <= 1024)

    def total(ring):
        swa = (20 if split else 40) * 4096 * ring if ring else full_swa
        per_slot = swa + full + 7_667_712
        return (resident + workspace + RING9_REPACK_PEAK_BYTES + seqs * per_slot
                + (RING9_STAGING_BYTES if ring == 1152 else 0))

    standard_total = total(standard_ring)
    ring9_total = total(1152)
    standard_headroom = available_bytes - standard_total
    ring9_headroom = available_bytes - ring9_total
    standard_required = standard_headroom >= 2 * GIB
    ring9_required = ring9_valid and ring9_headroom >= 2 * GIB
    fits = standard_required or ring9_required
    return {"fit": "fits" if fits else "no_fit", "available_bytes": available_bytes, "standard_total": standard_total,
            "ring9_total": ring9_total, "standard_headroom": standard_headroom,
            "ring9_headroom": ring9_headroom, "standard_required": standard_required,
            "ring9_required": ring9_required, "standard_preferred": standard_headroom >= 4 * GIB,
            "standard_ring": standard_ring, "ring9_valid": ring9_valid}


def choose_ring9(seqs, ctx, split=False, value=None, ubatch=RING9_BASE_UBATCH, ring_enabled=True, vt=True,
                 available_bytes=B70_BYTES):
    """Return the wide-engine Ring9 choice; auto rejects explicitly when neither valid layout has required headroom."""
    if value is None:
        value = "auto"
    value = str(value)
    if value not in ("0", "1", "auto"):
        raise SystemExit("INK_RING9: expected exactly 0, 1 or auto")
    if value == "0":
        return False
    if value == "1":
        return True
    estimate = estimate_ring9(seqs, ctx, split, ubatch, ring_enabled, vt, available_bytes)
    if estimate["fit"] == "no_fit":
        tight = (f"headroom={estimate['ring9_headroom']:+d} B" if estimate["ring9_valid"] else "geometry=invalid")
        raise SystemExit(f"INK_RING9=auto: no_fit; standard R={estimate['standard_ring']} "
                         f"headroom={estimate['standard_headroom']:+d} B, tight R=1152 {tight}, "
                         f"required reserve={2 * GIB} B")
    return estimate["ring9_required"] and not estimate["standard_preferred"]


def _strict_env_bool(env, name, default):
    value = env.get(name)
    if value is None:
        return default
    if value not in ("0", "1"):
        raise SystemExit(f"{name}: expected exactly 0 or 1")
    return value == "1"


def split_ring_width(ubatch, sliding_window=SWA_WINDOW):
    if ubatch < 1 or sliding_window < 1:
        raise SystemExit("INK_SPLIT: invalid effective SWA ring inputs")
    ring = 128
    need = sliding_window + ubatch + SWA_PVB
    while ring < need:
        ring <<= 1
    return ring


def validate_wide_admission(seqs, ctx, ubatch, split, ring9_on, env):
    """Mirror ink_run.cpp/multi_plan.hpp before the subprocess can upload either stage's weights."""
    if split and not (2 <= seqs <= ubatch <= 896):
        raise SystemExit("config.json: split-wide needs 2 <= seqs_per_card <= INK_UBATCH <= 896")
    if split:
        for name in ("INK_PLANAR", "INK_DEC", "INK_Q6K_SKIP", "INK_EMBD_HOST", "INK_VT", "INK_FLASH",
                     "INK_FLASH_DEC", "INK_DEC_ATTN", "INK_ATT_WINF", "INK_MIX_TAB"):
            if not _strict_env_bool(env, name, True):
                raise SystemExit(f"config.json: split-wide requires {name}=1")
        if _strict_env_bool(env, "INK_MIX_V1", False):
            raise SystemExit("config.json: split-wide requires INK_MIX_V1=0")
    # Parse these for split even in standard mode; for Ring9 they determine whether the incumbent ring really exists.
    if split or ring9_on:
        vt = _strict_env_bool(env, "INK_VT", True)
        ring_enabled = _strict_env_bool(env, "INK_RING", True)
        ring_width = split_ring_width(ubatch)
        ring = vt and ring_enabled and ring_width < ctx
        if ring9_on and (not ring or ring_width != 2048 or not 1 <= SWA_WINDOW <= 1024):
            raise SystemExit(f"config.json: INK_RING9 needs an active incumbent 2,048-position ring at 1 <= sliding_window <= 1,024 "
                             f"(ctx={ctx}, INK_UBATCH={ubatch}, effective ring={ring_width}, active={ring})")


def resolve_wide_admission(seqs, ctx, split, ring9_val, worker_env, ub=None, ub_src="seq_ubatch",
                           available_bytes=B70_BYTES):
    """Validate wide ubatch and Ring9 admission; when ub is None (unset), try 896 (512 if ctx <= 512) and fall back to 512."""
    def _admit(cand_ub, src):
        if cand_ub < seqs:
            raise SystemExit(f"config.json: {src} ({cand_ub}) must be at least seqs_per_card ({seqs})")
        if split and cand_ub > RING9_MAX_UBATCH:
            raise SystemExit(f"config.json: split-wide requires {src} ({cand_ub}) <= 896, including INK_RING9=0")
        ring9_on = choose_ring9(seqs, ctx, split, ring9_val, cand_ub,
                                ring_enabled=_strict_env_bool(worker_env, "INK_RING", True),
                                vt=_strict_env_bool(worker_env, "INK_VT", True),
                                available_bytes=available_bytes)
        if ring9_on and cand_ub > RING9_MAX_UBATCH:
            raise SystemExit(f"config.json: {src} ({cand_ub}) must be at most 896 when tight SWA ring9 is active "
                             f"(seqs_per_card {seqs}, seq_ctx {ctx})")
        validate_wide_admission(seqs, ctx, cand_ub, split, ring9_on, worker_env)
        return cand_ub, ring9_on

    if ub is not None:
        return _admit(ub, ub_src)
    auto_cap = RING9_BASE_UBATCH if ctx <= RING9_BASE_UBATCH else RING9_MAX_UBATCH
    if auto_cap <= RING9_BASE_UBATCH:
        return _admit(auto_cap, ub_src)
    try:
        return _admit(auto_cap, ub_src)
    except SystemExit:
        return _admit(RING9_BASE_UBATCH, ub_src)


def _parse_card_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SystemExit(f"config.json: {name} must be a non-negative integer card id (got {value!r})")
    return value


class Engine:
    def __init__(self, card):
        # a card, or a list of cards: the model split over them ("split": the applications where each next card's part
        # starts, e.g. "24" for two cards; the engine's rows pass through host memory). The engine runs on the last card
        # (its logs, its lock), the others' parts before it; every card's lock is held while it runs (on-card.sh)
        raw_tp2 = CFG.get("tp2", False)
        raw_tp4 = CFG.get("tp4", False)
        if not isinstance(raw_tp2, bool):
            raise SystemExit(f"config.json: tp2 must be a JSON boolean true or false (got {raw_tp2!r})")
        if not isinstance(raw_tp4, bool):
            raise SystemExit(f"config.json: tp4 must be a JSON boolean true or false (got {raw_tp4!r})")
        if raw_tp2 and raw_tp4:
            raise SystemExit("config.json: tp2 and tp4 are mutually exclusive")
        cards = [_parse_card_int("cards", c) for c in card] if isinstance(card, list) else [_parse_card_int("cards", card)]
        self.tp2_cards = []
        if raw_tp2 or raw_tp4:
            want_n = 4 if raw_tp4 else 2
            mode_name = "tp4" if raw_tp4 else "tp2"
            if CFG.get("split"):
                raise SystemExit(f"config.json: {mode_name} and split are mutually exclusive")
            if not isinstance(card, list) or len(cards) != want_n or len(set(cards)) != want_n:
                raise SystemExit(f"config.json: {mode_name} requires {want_n} distinct non-negative cards (got {card!r})")
            self.tp2_cards = list(cards)
            self.card = cards[0]
            self.split_cards = []
            self.wide_split = False
        else:
            self.card = cards[-1]
            self.split_cards = cards[:-1]
            self.wide_split = cards == [0, 1] and str(CFG.get("split", "")) == "24"
            if self.split_cards and len(str(CFG.get("split", "")).split(",")) != len(self.split_cards):
                raise SystemExit(f"config.json: cards {cards} need \"split\" with {len(self.split_cards)} cut(s)")
        self.proc = None
        self.state = "stopped"  # stopped | loading | ready | fault
        self.detail = ""
        self.queues = {}
        self.reader = None
        self.starts = []
        # context sizes the engine runs at (ctx_tiers): the smallest that holds the conversation and its answer. A
        # smaller context takes bigger prompt steps (4,096 tokens up to 64K, 2,048 to 128K, 1,024 to 300K, else 512);
        # a conversation that outgrows the size is saved, the engine restarted larger, and the save loaded back
        self.tiers = sorted(int(t) for t in (CFG.get("ctx_tiers") or [CFG["max_ctx"]]))
        if self.split_cards and CFG.get("split_ctx_tiers"):  # (a split engine's own sizes, e.g. up to 1,048,576)
            self.tiers = sorted(int(t) for t in CFG["split_ctx_tiers"])
        # several conversations per card (seqs_per_card > 1): one engine (INK_SEQS) holds them all at one context size
        # (seq_ctx, default the smallest tier, or 8K for the wide engine), so it never grows; prompts in steps of
        # seq_ubatch (default 896 for narrow <= 8; 896 with fallback to 512 for wide 9..32) tokens
        raw_seqs = CFG["seqs_per_card"] if "seqs_per_card" in CFG else 1
        self.seqs = max(1, _parse_int_cfg("seqs_per_card", raw_seqs))
        if self.tp2_cards and self.seqs > 1:
            raise SystemExit(f"config.json: tp{len(self.tp2_cards)} requires seqs_per_card 1")
        split_pipe_env = {} if self.tp2_cards else dict(os.environ)
        configured_env = CFG.get("engine_env") or {}
        if not self.tp2_cards and "INK_SPLIT_PIPE" in configured_env:
            configured_value = configured_env["INK_SPLIT_PIPE"]
            if configured_value is None:
                split_pipe_env.pop("INK_SPLIT_PIPE", None)
            else:
                split_pipe_env["INK_SPLIT_PIPE"] = str(configured_value)
        self.split_pipe_setting = split_pipe_env.get("INK_SPLIT_PIPE")
        self.split_pipe = _strict_env_bool(split_pipe_env, "INK_SPLIT_PIPE", False)
        if self.split_pipe and not (self.wide_split and self.seqs > 8):
            raise SystemExit("config.json: INK_SPLIT_PIPE=1 requires wide cards [[0,1]] and split 24")
        self.engine_bin = CFG["engine_bin"]
        self.wide_ubatch = None
        self.wide_ubatch_explicit = False
        if self.seqs > 8:
            if self.seqs > 32:
                raise SystemExit(f"config.json: seqs_per_card must be at most 32 (got {self.seqs})")
            if self.split_cards and not self.wide_split:
                raise SystemExit("config.json: wide split requires cards [[0,1]] and split 24 (head 0, tail 1)")
            raw_bin = CFG.get("engine_multi_bin")
            cand = Path(str(raw_bin)) if raw_bin else Path(CFG["engine_bin"]).with_name("ink_run_multi")
            resolved = cand if cand.is_absolute() else (HERE / cand)
            if not resolved.is_file() or not os.access(resolved, os.X_OK):
                raise SystemExit(f"config.json: seqs_per_card {self.seqs} needs executable {resolved}; "
                                 "set engine_multi_bin or install ink_run_multi beside engine_bin")
            self.engine_bin = str(resolved)
            raw_ctx = CFG["seq_ctx"] if "seq_ctx" in CFG else 8192
            wide_ctx = _parse_int_cfg("seq_ctx", raw_ctx)
            if wide_ctx < 18:
                raise SystemExit(f"config.json: seq_ctx must be at least 18 for wide serving (got {wide_ctx})")
            self.tiers = [wide_ctx]
            eenv = CFG.get("engine_env") or {}
            if "INK_UBATCH" in eenv and eenv["INK_UBATCH"] is not None:
                explicit_ub, ub_src = _parse_int_cfg("engine_env.INK_UBATCH", eenv["INK_UBATCH"]), "engine_env.INK_UBATCH"
            elif "INK_UBATCH" not in eenv and "INK_UBATCH" in os.environ:
                explicit_ub, ub_src = _parse_int_cfg("INK_UBATCH", os.environ["INK_UBATCH"]), "INK_UBATCH"
            elif "seq_ubatch" in CFG:
                explicit_ub, ub_src = _parse_int_cfg("seq_ubatch", CFG["seq_ubatch"]), "seq_ubatch"
            else:
                explicit_ub, ub_src = None, "seq_ubatch"
            self.wide_ubatch_explicit = explicit_ub is not None
            ring9_val = eenv.get("INK_RING9", os.environ.get("INK_RING9"))
            worker_env = self._spawn_environment()
            # HTTP uses the conservative B70 budget; the worker repeats this admission with live free memory on both cards.
            ub, _ring9_on = resolve_wide_admission(self.seqs, wide_ctx, self.wide_split, ring9_val, worker_env,
                                                   ub=explicit_ub, ub_src=ub_src)
            self.wide_ubatch = ub
        elif self.seqs > 1:
            self.tiers = [int(CFG.get("seq_ctx", self.tiers[0]))]
        self.max_ctx = self.tiers[-1]
        self.ctx = self.tiers[0]
        self.gen = 0  # starts so far: a conversation held by an earlier start is gone
        self.start_lock = asyncio.Lock()
        self.load_s = None
        self.errlog = None
        self.last_fatal = ""

    def _spawn_environment(self):
        env = dict(os.environ)
        for k, v in CFG["engine_env"].items():
            if v is None:
                env.pop(k, None)  # JSON null means unset, never the literal string "None"
            else:
                env[k] = str(v)
        # Inherited or engine_env topology must never override the selected config.json worker/oracle shape.
        for key in list(env):
            if key.startswith("INK_SPLIT") or key in ("INK_TP2", "INK_TP4"):
                env.pop(key, None)
        if self.tp2_cards:
            if self.seqs > 1:
                raise SystemExit(f"config.json: tp{len(self.tp2_cards)} currently requires seqs_per_card 1")
            for k in ("INK_VISION", "INK_SERVE_CACHES", "INK_LOAD_CACHE", "INK_SAVE_CACHE",
                      "INK_SHARD", "INK_SHARD_SERVE", "INK_SHARD_MIN", "INK_SHARD_COPY",
                      "INK_SHARD_SPLIT", "INK_SHARD_END", "INK_P_MB", "INK_DUMP",
                      "INK_SEQS", "INK_SEQS_TEST"):
                env.pop(k, None)
            tp_key = "INK_TP4" if len(self.tp2_cards) == 4 else "INK_TP2"
            env[tp_key] = ",".join(str(c) for c in self.tp2_cards)
            env.setdefault("ZES_ENABLE_SYSMAN", "1")
        if self.seqs > 1:  # (no guessing, drafter or saved prompts with several conversations)
            for k in ("INK_DRAFT", "INK_SPEC", "INK_SERVE_CACHES", "INK_LOAD_CACHE"):
                env.pop(k, None)
            env["INK_SEQS"] = str(self.seqs)
            if self.seqs > 8:
                env.setdefault("ZES_ENABLE_SYSMAN", "1")
            if self.wide_ubatch is not None:
                if self.wide_ubatch_explicit:
                    env["INK_UBATCH"] = str(self.wide_ubatch)
                else:
                    env.pop("INK_UBATCH", None)
            elif self.seqs > 8:
                env.pop("INK_UBATCH", None)
            else:
                env.setdefault("INK_UBATCH", str(CFG.get("seq_ubatch", 896)))
        if self.split_cards:  # (no pictures with a split; wide permits only head 0, tail 1, cut 24)
            wide_split_active = self.wide_split and self.seqs > 8
            if wide_split_active:
                for k in ("INK_SHARD", "INK_SHARD_COPY", "INK_SHARD_SERVE", "INK_SAVE_CACHE"):
                    env.pop(k, None)
            env.pop("INK_VISION", None)
            env["INK_SPLIT"] = str(CFG["split"])
            env["INK_SPLIT_CARDS"] = ",".join(str(c) for c in self.split_cards)
        if self.split_pipe_setting is not None and self.wide_split and self.seqs > 8:
            env["INK_SPLIT_PIPE"] = self.split_pipe_setting
        return env

    async def start(self):
        self.last_fatal = ""
        now = time.time()
        self.starts = [t for t in self.starts if now - t < 900] + [now]
        if len(self.starts) > CFG.get("max_starts_15min", 4):
            self.state, self.detail = "fault", "the engine was started too often in 15 minutes; see logs/ (restart the service after checking)"
            raise EngineError(self.detail)
        env = self._spawn_environment()
        if self.split_cards and self.seqs > 1 and not (self.wide_split and self.seqs > 8):
            raise SystemExit("config.json: a split engine holds one conversation (seqs_per_card 1)")
        ts = time.strftime("%Y%m%dT%H%M%S")
        for old in sorted(LOG_DIR.glob(f"engine-c{self.card}-*.log"))[:-30]:
            old.unlink(missing_ok=True)
        if self.errlog:
            self.errlog.close()
        self.errlog = open(LOG_DIR / f"engine-c{self.card}-{ts}.log", "w")
        self.state, self.detail = "loading", "loading the model"
        t0 = time.time()
        card = str(self.card)
        if self.tp2_cards:
            where = f"cards {self.tp2_cards} tp{len(self.tp2_cards)}"
        elif self.split_cards:
            where = f"cards {self.split_cards + [self.card]} split at {CFG['split']}"
        else:
            where = f"card {card}"
        log(f"engine start ({where}, context {self.ctx}), log engine-c{card}-{ts}.log")
        self.proc = await asyncio.create_subprocess_exec(
            CFG["on_card"], card, self.engine_bin, CFG["gguf"], card, "/dev/null", "0", str(self.ctx),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=self.errlog, env=env, cwd=str(HERE),
            limit=1 << 24, start_new_session=True)
        async def startup_line():
            try:
                line = await asyncio.wait_for(self.proc.stdout.readline(), timeout=CFG.get("load_timeout_s", 300))
            except asyncio.TimeoutError:
                await self.kill()
                self.state, self.detail = "stopped", "the engine did not load in time"
                raise EngineError(self.detail)
            if not line:
                rc = await self.proc.wait()
                self.proc = None
                self.errlog.flush()
                try:
                    txt = (LOG_DIR / f"engine-c{self.card}-{ts}.log").read_text(errors="replace").splitlines()
                    fat = [l for l in txt if l.startswith("error:") or l.startswith("on-card:")]
                    self.last_fatal = fat[-1] if fat else ""
                except OSError:
                    self.last_fatal = ""
                self.state, self.detail = "stopped", f"the engine exited while loading (code {rc}): {self.last_fatal or f'see logs/engine-c{self.card}-{ts}.log'}"
                raise EngineError(self.detail)
            return line

        while True:
            line = await startup_line()
            if line.startswith(b"@@READY"):
                break
        if self.split_pipe:
            ack = await startup_line()
            if ack.strip() != b"@@SPLIT_PIPE 1":
                await self.kill()
                self.state, self.detail = "stopped", "the engine did not acknowledge split-pipe capability (@@SPLIT_PIPE 1)"
                raise EngineError(self.detail)
        if self.tp2_cards:
            tp_tag = f"@@TP{len(self.tp2_cards)}"
            expected_tp = f"{tp_tag} {' '.join(str(c) for c in self.tp2_cards)}".encode()
            ack = await startup_line()
            if ack.strip() != expected_tp:
                await self.kill()
                self.state, self.detail = "stopped", f"the engine did not acknowledge TP={len(self.tp2_cards)} attachment ({expected_tp.decode()})"
                raise EngineError(self.detail)
        self.load_s = time.time() - t0
        self.gen += 1
        self.state, self.detail = "ready", ""
        log(f"engine on card {self.card} ready in {self.load_s:.1f} s")
        self.reader = asyncio.create_task(self._read(self.proc))

    async def _read(self, proc):
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            if not line.startswith(b"@@"):
                continue
            parts = line.decode(errors="replace").split()
            kind, rid = parts[0][2:], parts[1] if len(parts) > 1 else "-"
            q = self.queues.get(rid)
            if q is not None:
                q.put_nowait((kind, parts[2:]))
        rc = await proc.wait()
        if self.proc is proc:  # (not a stop we asked for)
            self.proc = None
            if self.state != "fault":
                self.state, self.detail = "stopped", f"the engine exited (code {rc})"
            log(f"engine on card {self.card} exited with code {rc}; see the newest logs/engine-c{self.card}-*.log")
            for q in self.queues.values():
                q.put_nowait(("X", [str(rc)]))

    async def stop(self):
        proc = self.proc
        if not proc:
            return
        reader = self.reader
        try:
            proc.stdin.write(b"Q\n")
            await proc.stdin.drain()
            proc.stdin.close()
        except Exception:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=60)
        except asyncio.TimeoutError:
            log("engine did not quit in 60 s: terminating it")
            await self._kill_proc(proc)
        # Keep self.proc bound until _read has observed EOF, delivered X to every active request and cleared it.
        # Clearing first would suppress exactly the terminal notification that explicit shutdown must deliver.
        if reader:
            await asyncio.gather(reader)
        elif self.proc is proc:
            self.proc = None
        self.state = "stopped"
        log(f"engine on card {self.card} stopped")

    async def _kill_proc(self, proc):
        import signal
        def _sig_group(sig):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
            except Exception:
                if sig == signal.SIGTERM:
                    proc.terminate()
                else:
                    proc.kill()
        try:
            _sig_group(signal.SIGTERM)
            await asyncio.wait_for(proc.wait(), timeout=60)
        except Exception:
            try:
                _sig_group(signal.SIGKILL)
                await proc.wait()
            except Exception:
                pass

    async def kill(self):
        if self.proc:
            p, self.proc = self.proc, None
            await self._kill_proc(p)

    async def send(self, line: str):
        if not self.proc:
            raise EngineError("the engine is not running")
        self.proc.stdin.write(line.encode() + b"\n")
        await self.proc.stdin.drain()


TOK = None
STATS = {"waiting": 0, "requests": 0, "new_conversations": 0, "context_changes": 0}


class Session:
    """What the engine holds: the token ids (the last answer token included) and the conversation behind them."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.ids = []
        self.raw = b""
        self.mode = None
        self.gen = -1  # the engine start that holds it


class Slot:
    """One conversation place: a card's engine (or one of its sequences, seqs_per_card > 1), the conversation it
    holds, and a lock (one request at a time per place)."""

    def __init__(self, engine, seq=0):
        self.engine = engine
        self.seq = seq
        self.session = Session()
        self.lock = asyncio.Lock()
        self.last_used = 0.0
        self.requests = 0
        self.pending = 0  # requests routed here that have not taken the lock yet


ENGINES = [Engine(c) for c in (CFG.get("cards") or [CFG["card"]])]
_seen_cards = set()
for _en in ENGINES:
    _owned = set(_en.tp2_cards) if _en.tp2_cards else set(_en.split_cards + [_en.card])
    for _c in _owned:
        if _c in _seen_cards:
            raise SystemExit(f"config.json: card {_c} is assigned to more than one engine")
    _seen_cards.update(_owned)
SLOTS = [Slot(en, s) for s in range(ENGINES[0].seqs) for en in ENGINES]  # (sequence 0 of every card first)
MAX_CTX = max(en.max_ctx for en in ENGINES)
MIN_CTX = min(en.max_ctx for en in ENGINES)  # (engines of different sizes: a long conversation goes to one that holds it)


def _common_len(a: bytes, b: bytes) -> int:
    """Length of the longest common start of a and b (binary search over memcmp-speed slice compares)."""
    lo, hi = 0, min(len(a), len(b))
    ma, mb = memoryview(a), memoryview(b)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ma[:mid] == mb[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def pick_slot(raw_msgs, mode, make_prompt):
    """The card for a request: the one whose held conversation this one extends (the longest), else a free card
    (an empty one first, then the one holding the shortest conversation, the least recently used among those), else
    the least busy. Returns (slot, messages, prompt) with our exact earlier answers merged in for that card's
    conversation."""
    msgs = merge_known(raw_msgs, mode) if raw_msgs is not None else None
    prompt = make_prompt(msgs)
    pb = prompt.encode()
    # engines of different sizes (a split engine beside one-card ones): a prompt of more bytes than the smallest
    # engine's context (a token is at least one byte, so a shorter one fits anywhere) is counted, and only engines
    # that hold it (and 4,096 tokens of answer) are candidates
    need = len(encode_marked(pb)) if MIN_CTX < MAX_CTX and len(pb) + 4096 + 16 >= MIN_CTX else 0
    has_pic = IMG_MARK.search(pb) is not None
    if has_pic and all(en.split_cards or en.tp2_cards for en in ENGINES):
        raise jerr(web.HTTPBadRequest, "images are not supported on split or TP engines")
    pics = has_pic and any(en.split_cards or en.tp2_cards for en in ENGINES) and any(not en.split_cards and not en.tp2_cards for en in ENGINES)
    fits = lambda sl: (need + 4096 + 16 <= sl.engine.max_ctx or sl.engine.max_ctx == MAX_CTX) and not (pics and (sl.engine.split_cards or sl.engine.tp2_cards))
    best = None
    for sl in SLOTS:
        ss = sl.session
        if ss.mode != mode or not ss.ids or sl.engine.state == "fault" or ss.gen != sl.engine.gen or not fits(sl):
            continue
        if pb.startswith(ss.raw) and len(pb) > len(ss.raw) and (best is None or len(ss.raw) > len(best.session.raw)):
            best = sl
    if best is None:
        # no card holds a conversation this one extends. The engine keeps a copy of its state at its last request's
        # start, so a request that shares a long start with a card's conversation (a regenerated answer, an edited last
        # message, another question after the same document) reads only the rest there: the card with the longest
        # shared start when it is free and the start is worth ~5 s of reading, or even busy when it is worth minutes
        ok = [sl for sl in SLOTS if sl.engine.state != "fault" and fits(sl)] or [sl for sl in SLOTS if fits(sl)]
        share, cand = max(((_common_len(pb, sl.session.raw), sl) for sl in ok if sl.session.ids),
                          key=lambda x: x[0], default=(0, None))
        busy = cand is not None and (cand.pending + cand.lock.locked()) > 0
        if cand is not None and share >= CFG.get("share_min_bytes", 16384) and (
                not busy or share >= CFG.get("share_wait_bytes", 262144)):
            best = cand
    if best is None:
        # a free card: an empty one first, else the one whose held conversation is the cheapest to read again (the
        # shortest, in 8,192-token steps), the least recently used among those: a long document's card stays held
        # while short chats come and go
        best = min(ok, key=lambda x: (x.pending + x.lock.locked(), bool(x.session.ids), len(x.session.ids) // 8192, x.last_used))
    best.pending += 1
    return best, msgs, prompt


def _text_of(c):
    if isinstance(c, list):
        return "".join(b.get("text", "") for b in c if isinstance(b, dict))
    return c or ""


def _calls_key(tcs):
    out = []
    for tc in tcs or []:
        fn = tc.get("function", tc)
        a = fn.get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                pass
        out.append((fn.get("name"), json.dumps(a, sort_keys=True, ensure_ascii=False)))
    return out


# Our recent answers, exact (thinking, text, tool calls), keyed by the conversation before them as the client sends it
# and the part of the answer the client saw. Clients often drop the thinking, trim the text or re-encode tool calls;
# putting ours back makes a follow-up render the same on any card, whether or not a card still holds the conversation,
# so an answer depends only on its conversation, never on the order requests came in.
KNOWN = OrderedDict()
KNOWN_CHARS = [0]
KNOWN_MAX_CHARS = int(CFG.get("known_answers_max_chars", 64_000_000))


def _msg_key(m):
    return [m.get("role"), _text_of(m.get("content")).strip(), _calls_key(m.get("tool_calls")), m.get("name") or ""]


def _known_key(mode, before, visible, calls):
    h = hashlib.sha256(json.dumps([list(mode), [_msg_key(m) for m in before], (visible or "").strip(),
                                   _calls_key(calls)], ensure_ascii=False, default=str).encode())
    return h.hexdigest()


def remember_answer(mode, raw_msgs, ours):
    k = _known_key(mode, raw_msgs, ours["visible"], ours.get("visible_calls"))
    size = len(ours.get("content") or "") + len(ours.get("reasoning_content") or "") + 200
    old = KNOWN.pop(k, None)
    if old is not None:
        KNOWN_CHARS[0] -= old[1]
    KNOWN[k] = (ours, size)
    KNOWN_CHARS[0] += size
    while KNOWN and KNOWN_CHARS[0] > KNOWN_MAX_CHARS:
        _, (_, sz) = KNOWN.popitem(last=False)
        KNOWN_CHARS[0] -= sz


def merge_known(raw_msgs, mode):
    """The request's messages with our exact earlier answers put back."""
    out = list(raw_msgs)
    for i, m in enumerate(raw_msgs):
        if m.get("role") != "assistant":
            continue
        hit = KNOWN.get(_known_key(mode, raw_msgs[:i], _text_of(m.get("content")), m.get("tool_calls")))
        if hit is not None:
            out[i] = hit[0]  # (the template reads only role, content, reasoning_content and tool_calls)
    return out


async def _engine_job(slot, prompt_bytes: bytes, mode, max_new: int, on_event, ctl, samp=None, think_budget=None):
    ENGINE, SESSION, LOCK = slot.engine, slot.session, slot.lock
    STATS["waiting"] += 1
    try:
        await LOCK.acquire()
    finally:
        STATS["waiting"] -= 1
        slot.pending = max(0, slot.pending - 1)
    try:
        if not ctl["alive"]():
            raise EngineError("the client left before its turn")
        if ENGINE.state == "fault":
            raise EngineError(ENGINE.detail)
        STATS["requests"] += 1
        slot.requests += 1
        slot.last_used = time.time()
        loop = asyncio.get_running_loop()
        extend = bool(SESSION.mode == mode and SESSION.ids and ENGINE.state == "ready" and SESSION.gen == ENGINE.gen and
                      prompt_bytes.startswith(SESSION.raw) and len(prompt_bytes) > len(SESSION.raw))
        if extend:
            tail = await loop.run_in_executor(None, encode_marked, prompt_bytes[len(SESSION.raw):])
            ids = SESSION.ids + tail
        else:
            ids = await loop.run_in_executor(None, encode_marked, prompt_bytes)
        room = ENGINE.max_ctx - 16 - len(ids)
        if room < 1:
            raise jerr(web.HTTPBadRequest, f"the conversation ({len(ids)} tokens) does not fit the context "
                       f"({ENGINE.max_ctx} tokens)", code="context_length_exceeded")
        max_new = max(1, min(max_new, room))
        tier = next(t for t in ENGINE.tiers if t >= len(ids) + max_new + 16)
        # Background warmup can change readiness and context under this lock.
        # Recheck both before selecting a worker for the already-admitted request.
        async with ENGINE.start_lock:
            if ENGINE.state == "fault":
                raise EngineError(ENGINE.detail)
            if ENGINE.state == "ready" and tier > ENGINE.ctx:
                t_g = time.time()
                # TP=2 cannot save prompt caches; the new worker reads the complete assembled token list below.
                if extend and not ENGINE.tp2_cards:  # otherwise save the prefix so the new worker can reuse it
                    kind, data = await _engine_save(slot, LIB / f"_held-c{ENGINE.card}.inkc")
                    if kind != "W":
                        log("could not save the held conversation before growing: " + " ".join(data))
                await ENGINE.stop()
                log(f"card {ENGINE.card}: context {ENGINE.ctx} -> {tier} for a conversation of {len(ids)} + {max_new} tokens")
                ENGINE.ctx = tier
                await ENGINE.start()
                STATS["context_changes"] += 1
                log(f"context change took {time.time() - t_g:.1f} s before the request")
            elif ENGINE.state == "ready" and not extend and tier < ENGINE.ctx and len(ids) >= CFG.get("shrink_min_prompt", 8192):
                await ENGINE.stop()
                log(f"card {ENGINE.card}: context {ENGINE.ctx} -> {tier} for a new conversation of {len(ids)} tokens")
                ENGINE.ctx = tier
                STATS["context_changes"] += 1
            if not extend:
                SESSION.clear()
            if ENGINE.state != "ready":
                SESSION.clear()
                ENGINE.ctx = tier
                await ENGINE.start()
        gen = []
        t0 = time.time()
        st = {"stopped": False}

        async def one_g(ids_g, mx):
            """One G line: the answer's tokens go to gen and on_event; returns the engine's D fields."""
            rid = uuid.uuid4().hex[:12]
            q = asyncio.Queue()
            ENGINE.queues[rid] = q
            try:
                return await _one_g(rid, q, ids_g, mx)
            finally:
                ENGINE.queues.pop(rid, None)

        async def _one_g(rid, q, ids_g, mx):
            ids = ids_g
            max_new = mx
            stopped = st["stopped"]
            if ENGINE.seqs > 1:
                await ENGINE.send(f"C {rid} {slot.seq}")
            if samp and samp["temperature"] > 0:
                await ENGINE.send(f"P {rid} {samp['temperature']!r} {samp['top_p']!r} {samp['top_k']} {samp['min_p']!r} {samp['seed']}")
            await ENGINE.send(f"G {rid} {max_new} 1 {EOS} {len(ids)} " + " ".join(map(str, ids)))
            done = None
            while done is None:
                kind, data = await q.get()
                if kind in ("T", "P"):
                    vals = [int(x) for x in data] if kind == "T" else data
                    if kind == "T":
                        gen.extend(vals)
                    if not stopped:
                        try:
                            if not ctl["alive"]():
                                raise ConnectionResetError
                            want_stop = await on_event(kind, vals)
                        except (ConnectionResetError, RuntimeError, asyncio.CancelledError):
                            want_stop = True
                        if want_stop:
                            stopped = True
                            await ENGINE.send(f"S {rid}")
                elif kind == "R":
                    STATS["new_conversations"] += 1
                elif kind == "D":
                    done = data
                elif kind == "E":
                    SESSION.clear()
                    raise EngineError("the engine refused the request: " + " ".join(data))
                elif kind == "X":
                    SESSION.clear()
                    raise EngineError("the engine stopped during the request (code " + data[0] + "); it restarts with the next request")
            st["stopped"] = stopped
            return done

        # the conversation's pictures, registered on this engine (encoded unless it holds them)
        pic_s, pic_n = 0.0, 0
        for sha in pictures_in(prompt_bytes):
            info = IMAGES[sha]
            vid = uuid.uuid4().hex[:12]
            vq = asyncio.Queue()
            ENGINE.queues[vid] = vq
            try:
                await ENGINE.send(f"V {vid} {info['key']} {info['w']} {info['h']} {info['path']}")
                kind, data = await vq.get()
            finally:
                ENGINE.queues.pop(vid, None)
            if kind == "E":
                why = " ".join(data[1:]) if data and data[0] == "image" else " ".join(data)
                if "no-image-encoder" in why:
                    why = f"no room for the image encoder beside a {ENGINE.ctx}-token context"
                raise jerr(web.HTTPBadRequest, "picture: " + why)
            if kind != "V" or int(data[0]) != info["rows"]:
                raise EngineError(f"picture: unexpected engine reply {kind} {data[:3]}")
            if len(data) < 3:
                STATS["pictures_encoded"] = STATS.get("pictures_encoded", 0) + 1
                pic_s += float(data[1])
                pic_n += 1
        # a thinking budget: the first part stops after the budget's thinking tokens (the answer's head <|message_model|>
        # <|content_thinking|> is 2 more); still thinking there, the end of the thinking part and the head of a text
        # part are added and the answer goes on (the engine reads those 3 tokens). Parts of any size give the same
        # tokens as one, so below the budget nothing changes
        cut = think_budget is not None and think_budget + 2 < max_new
        done = await one_g(ids, think_budget + 2 if cut else max_new)
        thinking_cut = False
        if cut and done[0] == "max" and not st["stopped"]:
            in_think = False
            for t in gen:
                if t == C_THINK:
                    in_think = True
                elif t in (END_MSG, MSG_MODEL, EOS):
                    in_think = False
            if in_think:
                inject = [END_MSG, MSG_MODEL, C_TEXT]
                gen.extend(inject)
                thinking_cut = True
                try:
                    if await on_event("T", inject):
                        st["stopped"] = True
                except (ConnectionResetError, RuntimeError, asyncio.CancelledError):
                    st["stopped"] = True
            rest = max_new - len(gen)
            if rest >= 1 and not st["stopped"]:
                d1 = done
                done = await one_g(ids + gen, rest)
                done = [done[0], str(int(d1[1]) + int(done[1])), done[2], str(float(d1[3]) + float(done[3])),
                        str(float(d1[4]) + float(done[4])), str(int(d1[5]) + int(done[5])), str(int(d1[6]) + int(done[6])),
                        str(int(d1[7]) + int(done[7]))] + list(done[8:])
        SESSION.ids = ids + gen
        SESSION.raw = bytes_of_marked(SESSION.ids)
        SESSION.mode = mode
        SESSION.gen = ENGINE.gen
        tm = {"prompt_tokens": len(ids), "read_tokens": int(done[1]), "read_s": float(done[3]), "answer_tokens": len(gen),
              "answer_s": float(done[4]), "rounds": int(done[5]), "guesses": int(done[6]), "kept_guesses": int(done[7]),
              "context_used": int(done[8]), "total_s": round(time.time() - t0, 3)}
        tm["sampling"] = dict(samp) if samp and samp["temperature"] > 0 else {"temperature": 0}
        if think_budget is not None:
            tm["thinking_budget"] = think_budget
            tm["thinking_cut"] = thinking_cut
        tm["answer_tok_per_s"] = round(max(0, len(gen) - 1) / max(1e-6, tm["answer_s"]), 2)
        tm["read_tok_per_s"] = round(tm["read_tokens"] / max(1e-6, tm["read_s"]), 1)
        if pic_n:
            tm["pictures_encoded"], tm["picture_s"] = pic_n, round(pic_s, 3)
        log(f"card {ENGINE.card}: conversation {len(ids)} tokens, read {tm['read_tokens']} in {tm['read_s']:.2f} s, "
            f"answered {len(gen)} in {tm['answer_s']:.2f} s ({tm['answer_tok_per_s']} tok/s), end {done[0]}")
        return done[0], gen, tm
    finally:
        LOCK.release()


async def run_request(request, slot, prompt_bytes: bytes, mode, max_new: int, on_event, samp=None, think_budget=None):
    """Runs the engine job as its own task: a client that leaves stops the answer at the next round, and the
    conversation the engine holds stays consistent."""
    ctl = {"alive": lambda: request.transport is not None and not request.transport.is_closing()}
    job = asyncio.create_task(_engine_job(slot, prompt_bytes, mode, max_new, on_event, ctl, samp, think_budget))
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        ctl["alive"] = lambda: False
        raise


def finish_reason(r, has_calls=False):
    if has_calls:
        return "tool_calls"
    return {"eos": "stop", "max": "length", "stop": "stop"}.get(r, "stop")


def parse_sampling(body):
    """temperature / top_p / top_k / min_p / seed of a request; unset ones take config.json "sampling" (default: the
    model file's general.sampling values, temperature 1.0, top_p 1.0, top_k 0, min_p 0.0). temperature 0: the most
    likely token. The engine samples token by token from the exact scores, with a number drawn from (seed, position),
    so the same conversation, settings and seed give the same answer, with or without guessing; without a seed each
    request gets a random one (returned in timings.sampling)."""
    d = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
    d.update(CFG.get("sampling") or {})
    try:
        t = float(body["temperature"]) if body.get("temperature") is not None else float(d["temperature"])
        tp = float(body["top_p"]) if body.get("top_p") is not None else float(d["top_p"])
        tk = int(body["top_k"]) if body.get("top_k") is not None else int(d["top_k"])
        mp = float(body["min_p"]) if body.get("min_p") is not None else float(d["min_p"])
        seed = int(body["seed"]) & ((1 << 63) - 1) if body.get("seed") is not None else int.from_bytes(os.urandom(8), "little") >> 1
    except (TypeError, ValueError):
        raise jerr(web.HTTPBadRequest, "temperature, top_p, top_k, min_p and seed must be numbers")
    if not (0.0 <= t <= 100.0) or not (0.0 < tp <= 1.0) or tk < 0 or not (0.0 <= mp < 1.0):
        raise jerr(web.HTTPBadRequest, "need 0 <= temperature <= 100, 0 < top_p <= 1, top_k >= 0, 0 <= min_p < 1")
    if t < 1e-3:
        t = 0.0
    return {"temperature": t, "top_p": tp, "top_k": tk if tk < 201024 else 0, "min_p": mp, "seed": seed}


def parse_think_budget(body):
    """At most this many thinking tokens, then the answer: "thinking_budget" (also in chat_template_kwargs),
    "max_thinking_tokens", or Anthropic-style "thinking": {"type": "enabled", "budget_tokens": N}; default config.json
    "thinking_budget" (none: the model decides)."""
    kw = body.get("chat_template_kwargs") or {}
    v = body.get("thinking_budget", kw.get("thinking_budget", body.get("max_thinking_tokens")))
    th = body.get("thinking")
    if v is None and isinstance(th, dict) and th.get("budget_tokens") is not None:
        v = th["budget_tokens"]
    if v is None:
        v = CFG.get("thinking_budget")
    if v is None:
        return None
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise jerr(web.HTTPBadRequest, "thinking_budget must be a whole number of tokens")
    if v < 0:
        raise jerr(web.HTTPBadRequest, "thinking_budget must be 0 or more")
    return v


def parse_effort(body):
    kw = body.get("chat_template_kwargs") or {}
    effort = kw.get("reasoning_effort", body.get("reasoning_effort"))
    if isinstance(body.get("reasoning"), dict) and body["reasoning"].get("effort"):
        effort = body["reasoning"]["effort"]
    off = body.get("enable_thinking") is False or kw.get("enable_thinking") is False or body.get("thinking") is False or \
        (isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled")
    if off or str(body.get("model", "")).endswith("-chat"):
        effort = "none"
    if isinstance(effort, str) and effort.strip() in EFFORTS:
        return effort.strip()
    if isinstance(effort, (int, float)) and not isinstance(effort, bool) and 0.0 <= float(effort) <= 0.99:
        return float(effort)
    return None  # the template's default (0.9)


def norm_messages(msgs):
    out = []
    for m in msgs:
        if not isinstance(m, dict) or "role" not in m:
            raise jerr(web.HTTPBadRequest, "each message needs a role")
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            pics = any(isinstance(b, dict) and b.get("type") in ("image_url", "image", "input_image") for b in c)
            parts = []
            for b in c:
                if isinstance(b, dict) and b.get("type") in ("image_url", "image", "input_image"):
                    if all(en.split_cards or en.tp2_cards for en in ENGINES):
                        raise jerr(web.HTTPBadRequest, "images are not supported on split or TP engines")
                    if m.get("role") not in ("user", "tool"):
                        raise jerr(web.HTTPBadRequest, "pictures go in user or tool messages")
                    parts.append({"type": "image", "sha": load_picture(picture_bytes(b))})
                elif isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text"):
                    parts.append({"type": "text", "text": b.get("text", "")} if pics else b.get("text", ""))
                elif isinstance(b, str):
                    parts.append({"type": "text", "text": b} if pics else b)
            # (text only: one text part, as before; with pictures each part keeps its place)
            m["content"] = parts if pics else "\n\n".join(parts)
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function", tc))
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        fn["arguments"] = json.loads(a) if a.strip() else {}
                    except ValueError:
                        fn["arguments"] = {"arguments": a}
                tcs.append(dict(tc, function=fn))
            m["tool_calls"] = tcs
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def sse(obj):
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


async def chat_completions(request: web.Request):
    try:
        body = await request.json()
    except Exception:
        raise jerr(web.HTTPBadRequest, "invalid JSON")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise jerr(web.HTTPBadRequest, "messages required")
    effort = parse_effort(body)
    tools = body.get("tools") or None
    if body.get("tool_choice") == "none":
        tools = None
    mode = (str(effort), json.dumps(tools, sort_keys=True))
    if any(isinstance(m, dict) and isinstance(m.get("content"), list) for m in msgs):
        raw_msgs = await asyncio.get_running_loop().run_in_executor(None, norm_messages, msgs)  # (pictures decode here)
    else:
        raw_msgs = norm_messages(msgs)
    try:
        max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or CFG.get("default_max_tokens", 32768))
    except (TypeError, ValueError):
        raise jerr(web.HTTPBadRequest, "max_tokens must be an integer")
    samp = parse_sampling(body)
    think_budget = parse_think_budget(body)
    stops = body.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    stops = [s for s in stops if isinstance(s, str) and s]
    stream = bool(body.get("stream"))
    try:
        slot, msgs, prompt = pick_slot(raw_msgs, mode, lambda m: render_marked(m, effort, tools))
    except jinja2.exceptions.TemplateError as e:
        raise jerr(web.HTTPBadRequest, f"template: {e}")
    cid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    parts = Parts()
    st = {"content": "", "sent": 0, "stop_hit": False}
    resp = None
    hold = max(len(s) for s in stops) if stops else 0

    want_token_ids = bool(body.get("return_token_ids"))

    def chunk(delta, fin=None, token_ids=None):
        ch = {"index": 0, "delta": delta, "finish_reason": fin}
        if token_ids is not None:
            ch["token_ids"] = token_ids
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                "choices": [ch]}

    def take(toks):
        r, c = parts.take(toks, TOK.pieces)
        if not st["stop_hit"]:
            st["content"] += c
            for s in stops:
                j = st["content"].find(s)
                if j >= 0:
                    st["content"] = st["content"][:j]
                    st["stop_hit"] = True
        return r

    def visible_upto():
        c = st["content"]
        if st["stop_hit"] or not hold:
            return len(c)
        return max(st["sent"], len(c) - hold)

    async def on_event(kind, data):
        if kind != "T":
            return False
        r = take(data)
        if stream:
            tids = list(data) if want_token_ids else None
            sent_tids = False
            if r:
                await resp.write(sse(chunk({"reasoning_content": r}, token_ids=tids)))
                sent_tids = True
            n = visible_upto()
            if n > st["sent"]:
                await resp.write(sse(chunk({"content": st["content"][st["sent"]:n]},
                                           token_ids=None if sent_tids else tids)))
                st["sent"] = n
                sent_tids = True
            if tids is not None and not sent_tids:
                await resp.write(sse(chunk({}, token_ids=tids)))
        return st["stop_hit"]

    if stream:
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                           "X-Accel-Buffering": "no"})
        await resp.prepare(request)
        await resp.write(sse(chunk({"role": "assistant", "content": ""})))
    try:
        reason, gen, tm = await run_request(request, slot, prompt.encode(), mode, max_new, on_event, samp, think_budget)
    except EngineError as e:
        log(f"error: {e}")
        if stream:
            try:
                await resp.write(sse({"error": {"message": str(e), "type": "server_error"}}))
                await resp.write(b"data: [DONE]\n\n")
            except Exception:
                pass
            return resp
        raise jerr(web.HTTPServiceUnavailable, str(e), "server_error")
    except web.HTTPException as e:
        if stream:
            try:
                await resp.write(sse(json.loads(e.text)))
                await resp.write(b"data: [DONE]\n\n")
            except Exception:
                pass
            return resp
        raise
    content, calls = st["content"], parts.calls
    # our exact answer, kept so the next turn continues the held conversation (see merge_known): the template
    # renders an answer as its thinking part, its text part, its tool calls, then the end token
    if not st["stop_hit"] and reason == "eos":
        ours = {"role": "assistant", "content": parts.content, "visible": content, "visible_calls": calls}
        if parts.reasoning:
            ours["reasoning_content"] = parts.reasoning
        if calls:
            ours["tool_calls"] = [dict(c, function=dict(c["function"], arguments=json.loads(c["function"]["arguments"])))
                                  for c in calls]
        remember_answer(mode, raw_msgs, ours)
    usage = {"prompt_tokens": tm["prompt_tokens"], "completion_tokens": len(gen),
             "total_tokens": tm["prompt_tokens"] + len(gen),
             "prompt_tokens_details": {"cached_tokens": tm["prompt_tokens"] - tm["read_tokens"]}}
    fin = "stop" if st["stop_hit"] else finish_reason(reason, bool(calls))
    if stream:
        try:
            if len(content) > st["sent"]:
                await resp.write(sse(chunk({"content": content[st["sent"]:]})))
            if calls:
                await resp.write(sse(chunk({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]})))
            await resp.write(sse(chunk({}, fin)))
            if (body.get("stream_options") or {}).get("include_usage"):
                await resp.write(sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                                      "choices": [], "usage": usage, "timings": tm}))
            await resp.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, RuntimeError):
            pass
        return resp
    msg = {"role": "assistant", "content": content if (content or not calls) else None,
           "reasoning_content": parts.reasoning}
    if calls:
        msg["tool_calls"] = calls
    return web.json_response({"id": cid, "object": "chat.completion", "created": created, "model": MODEL,
                              "choices": [{"index": 0, "message": msg, "finish_reason": fin}], "usage": usage,
                              "timings": tm}, dumps=lambda o: json.dumps(o, ensure_ascii=False))


async def completions(request: web.Request):
    try:
        body = await request.json()
    except Exception:
        raise jerr(web.HTTPBadRequest, "invalid JSON")
    prompt = body.get("prompt")
    if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""
    if not isinstance(prompt, str) or not prompt:
        raise jerr(web.HTTPBadRequest, "prompt (text) required")
    max_new = int(body.get("max_tokens") or 256)
    sampling = parse_sampling(body)
    slot, _, _ = pick_slot(None, ("raw",), lambda m: prompt)
    text = StreamText()
    acc = []
    stream = bool(body.get("stream"))
    cid = "cmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    resp = None
    if stream:
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        try:
            await resp.prepare(request)
        except BaseException:
            slot.pending = max(0, slot.pending - 1)
            raise

    async def on_event(kind, data):
        if kind != "T":
            return False
        s = "".join(text.add(TOK.pieces[t]) for t in data if t != EOS)
        acc.append(s)
        if stream and s:
            await resp.write(sse({"id": cid, "object": "text_completion", "created": created, "model": MODEL,
                                  "choices": [{"index": 0, "text": s, "finish_reason": None}]}))
        return False

    try:
        reason, gen, tm = await run_request(request, slot, prompt.encode(), ("raw",), max_new, on_event, sampling)
    except EngineError as e:
        if stream:
            await resp.write(sse({"error": {"message": str(e), "type": "server_error"}}))
            await resp.write(b"data: [DONE]\n\n")
            return resp
        raise jerr(web.HTTPServiceUnavailable, str(e), "server_error")
    acc.append(text.flush())
    usage = {"prompt_tokens": tm["prompt_tokens"], "completion_tokens": len(gen), "total_tokens": tm["prompt_tokens"] + len(gen)}
    if stream:
        await resp.write(sse({"id": cid, "object": "text_completion", "created": created, "model": MODEL,
                              "choices": [{"index": 0, "text": "", "finish_reason": finish_reason(reason)}], "usage": usage}))
        await resp.write(b"data: [DONE]\n\n")
        return resp
    return web.json_response({"id": cid, "object": "text_completion", "created": created, "model": MODEL,
                              "choices": [{"index": 0, "text": "".join(acc), "finish_reason": finish_reason(reason)}],
                              "usage": usage, "timings": tm}, dumps=lambda o: json.dumps(o, ensure_ascii=False))


# ---------------------------------------------------------------------------------------------- library
def _lib_path(body):
    name = re.sub(r"[^A-Za-z0-9._-]", "_", str(body.get("name") or time.strftime("conv-%Y%m%dT%H%M%S")))[:80]
    return LIB / (name + ".inkc")


async def _engine_save(slot, path):
    """W (the caller holds slot.lock): the engine saves what it has read (the held conversation without its last
    token, which is decided but not read). Written beside the library and renamed when complete, so the other cards'
    engines (which pick saved prompts from the same folder) never see a half-written file."""
    LIB.mkdir(parents=True, exist_ok=True)
    part = path.parent / (path.name + ".part")
    rid = uuid.uuid4().hex[:12]
    q = asyncio.Queue()
    slot.engine.queues[rid] = q
    try:
        await slot.engine.send(f"W {rid} {part}")
        kind, data = await q.get()
    finally:
        slot.engine.queues.pop(rid, None)
    if kind == "W":
        os.replace(part, path)
    elif slot.engine.seqs > 1:
        data = ["saving is not available with several conversations per card (seqs_per_card)"]
    else:
        part.unlink(missing_ok=True)
    return kind, data


async def _save_held(slot, path, expect_ids=None):
    if slot.engine.tp2_cards:
        raise jerr(web.HTTPBadRequest, f"saving prompt caches is not supported on TP={len(slot.engine.tp2_cards)} engines")
    async with slot.lock:
        sess = slot.session
        if slot.engine.state != "ready" or not sess.ids:
            raise jerr(web.HTTPConflict, "the engine holds no conversation")
        if expect_ids is not None and sess.ids[:len(expect_ids)] != expect_ids:
            raise jerr(web.HTTPConflict, "another conversation came in first; try again")
        kind, data = await _engine_save(slot, path)
        n = len(sess.ids) - 1
    if kind != "W":
        raise jerr(web.HTTPInternalServerError, "save failed: " + " ".join(data), "server_error")
    log(f"card {slot.engine.card}: saved {n} tokens to {path} ({int(data[0]) / 1e9:.2f} GB in {float(data[1]):.1f} s)")
    return web.json_response({"path": str(path), "tokens": n, "bytes": int(data[0]), "seconds": float(data[1]),
                              "card": slot.engine.card})


async def admin_save(request):
    """Saves a held conversation as a library prompt: a later conversation that starts with it loads in seconds.
    Body: {"name", ["card"]} (default: the card used last)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if body.get("card") is not None:
        cand = [sl for sl in SLOTS if sl.engine.card == int(body["card"])]
        if not cand:
            raise jerr(web.HTTPBadRequest, f"no engine on card {body['card']}")
        slot = cand[0]
    else:
        slot = max(SLOTS, key=lambda x: x.last_used)
    return await _save_held(slot, _lib_path(body))


async def admin_prefill(request):
    """Reads messages (e.g. a system message holding a long document) and saves the result as a library prompt, so
    every later conversation that starts with the same messages (and the same reasoning_effort / tools) reads only
    what follows them, on any card. Body: {"name", "messages", ["reasoning_effort" | "model", "tools"]}."""
    try:
        body = await request.json()
    except Exception:
        raise jerr(web.HTTPBadRequest, "invalid JSON")
    if all(en.tp2_cards for en in ENGINES):
        tp_n = len(ENGINES[0].tp2_cards)
        raise jerr(web.HTTPBadRequest, f"saving prompt caches is not supported on TP={tp_n} engines")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise jerr(web.HTTPBadRequest, "messages required")
    effort = parse_effort(body)
    tools = body.get("tools") or None
    mode = (str(effort), json.dumps(tools, sort_keys=True))
    try:
        slot, _, prompt = pick_slot(norm_messages(msgs), mode, lambda m: render_marked(m, effort, tools))
    except jinja2.exceptions.TemplateError as e:
        raise jerr(web.HTTPBadRequest, f"template: {e}")
    if slot.engine.tp2_cards:
        slot.pending = max(0, slot.pending - 1)
        raise jerr(web.HTTPBadRequest, f"saving prompt caches is not supported on TP={len(slot.engine.tp2_cards)} engines")

    async def on_event(kind, data):
        return False

    try:
        _, gen, tm = await run_request(request, slot, prompt.encode(), mode, 1, on_event)
    except EngineError as e:
        raise jerr(web.HTTPServiceUnavailable, str(e), "server_error")
    r = await _save_held(slot, _lib_path(body), slot.session.ids[:tm["prompt_tokens"]])
    log(f"prefill: read {tm['read_tokens']} of {tm['prompt_tokens']} tokens in {tm['read_s']:.1f} s")
    return r


async def admin_library(request):
    items = []
    for p in sorted(LIB.glob("*.inkc")):
        try:
            with open(p, "rb") as f:
                hd = f.read(16)
            n = int.from_bytes(hd[8:16], "little") if hd[:8] == b"INKC0001" else None
        except OSError:
            n = None
        items.append({"name": p.stem, "tokens": n, "bytes": p.stat().st_size})
    return web.json_response({"library": str(LIB), "prompts": items})


async def tokenize(request):
    body = await request.json()
    text = body.get("prompt") if body.get("prompt") is not None else body.get("content", "")
    ids = await asyncio.get_running_loop().run_in_executor(None, TOK.encode, str(text).encode())
    return web.json_response({"tokens": ids, "count": len(ids)})


async def models(request):
    return web.json_response({"object": "list", "data": [
        {"id": MODEL, "object": "model", "owned_by": "local", "context_length": MAX_CTX, "max_model_len": MAX_CTX},
        {"id": MODEL + "-chat", "object": "model", "owned_by": "local", "context_length": MAX_CTX, "max_model_len": MAX_CTX}]})


async def health(request):
    cards = [{"card": sl.engine.card, "seq": sl.seq, "status": sl.engine.state, "detail": sl.engine.detail, "context": sl.engine.ctx,
              "held_conversation_tokens": len(sl.session.ids), "busy": sl.lock.locked(), "routed": sl.pending,
              "requests": sl.requests,
              "last_load_s": sl.engine.load_s} for sl in SLOTS]
    sts = {c["status"] for c in cards}
    status = "ready" if "ready" in sts else ("fault" if sts == {"fault"} else cards[0]["status"])
    return web.json_response({"status": status, "model": MODEL, "max_context": MAX_CTX, "cards": cards,
                              "waiting": STATS["waiting"], "requests": STATS["requests"],
                              "new_conversations": STATS["new_conversations"],
                              "context_changes": STATS["context_changes"]})


async def index(request):
    return web.FileResponse(HERE / "chat.html")


async def on_startup(app):
    global TOK
    TOK = Tokenizer()
    def _en_label(en):
        if en.tp2_cards:
            return f"{en.tp2_cards} (tp{len(en.tp2_cards)})"
        if en.split_cards:
            return str(en.split_cards + [en.card])
        return str(en.card)
    log(f"server up on {CFG.get('host', '0.0.0.0')}:{CFG.get('port', 8001)}, model {MODEL}, cards {[en.card for en in ENGINES]}, {ENGINES[0].seqs} conversation(s) per card, contexts "
        f"{'; '.join(f'{_en_label(en)}: {en.tiers}' for en in ENGINES)}")
    if CFG.get("load_at_start", True):
        async def first():  # one engine at a time (host memory and disk reads at load)
            for en in ENGINES:
                async with en.start_lock:
                    if en.state == "ready":
                        continue
                    try:
                        await en.start()
                    except EngineError as e:
                        log(f"engine start on card {en.card} failed: {e}")
        app["first"] = asyncio.create_task(first())


async def on_shutdown(app):
    log("server stopping")
    await asyncio.gather(*(en.stop() for en in ENGINES))


def main():
    app = web.Application(client_max_size=512 << 20)
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/v1/completions", completions)
    app.router.add_post("/tokenize", tokenize)
    app.router.add_post("/admin/save", admin_save)
    app.router.add_post("/admin/prefill", admin_prefill)
    app.router.add_get("/admin/library", admin_library)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    web.run_app(app, host=CFG.get("host", "0.0.0.0"), port=int(CFG.get("port", 8001)), access_log=None,
                handle_signals=True, shutdown_timeout=5)


if __name__ == "__main__":
    main()
