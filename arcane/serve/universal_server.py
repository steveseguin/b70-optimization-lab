#!/usr/bin/env python3
"""universal_server.py — Zero-dependency (Python 3 stdlib only!) OpenAI-compatible HTTP server
wrapping b70_engine --serve (with native built-in GGUF BPE tokenizer — zero llama.cpp/tokhelper required!)
for qwen4exp / qwen35 / qwen35moe / gemma4 / llama / qwen2 / qwen3 / phi3 GGUF models on Intel Arc Pro B70.

Supports:
  - Single-slot ultra-low-latency MTP fast path (--slots 1, --mtp 0..7, --mtp-adaptive, --mtp-tau, --mtp-tau-cum)
  - Continuous wide batching with W prompt steps and verified multi-token WM decode on capable engines
  - Multi-Replica Data-Parallel Proxy (--replicas N / --replica-cards "0;1;2;3;4;5" or "0,1;2,3;4,5")
    with prefix affinity among idle workers and least-in-flight routing under load
"""
from __future__ import annotations

import argparse
from array import array
import ast
import base64
import bisect
import codecs
import collections
import concurrent.futures
from contextlib import ExitStack, closing, contextmanager, nullcontext, suppress
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import html
import math
import http.client
import io
import ipaddress
import itertools
import json
import json.encoder
import mmap
import operator
import os
import queue
import re
import secrets
import select
import selectors
import shutil
import signal
import socket
import ssl
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
from urllib.parse import parse_qs, parse_qsl, unquote_to_bytes, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import url2pathname
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as _ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping


_FORCE_NON_SELECT_PIPES = False
# A Windows supervisor can target a CREATE_NEW_PROCESS_GROUP server with
# CTRL_BREAK_EVENT. Popen.terminate() skips Python cleanup on that platform.
_SHUTDOWN_SIGNALS = (signal.SIGTERM, signal.SIGINT) + ((signal.SIGBREAK,) if os.name == "nt" else ())


def _ensure_serve_dir_on_sys_path() -> None:
    """Ensure universal_server.py's directory is importable even under `python3 -I` isolated mode."""
    if not __package__:
        serve_dir = str(Path(__file__).resolve().parent)
        if serve_dir not in sys.path:
            sys.path.insert(0, serve_dir)


def _residency() -> Any:
    """Studio, pairing-token and private-network support, imported on first use.

    Existing bundles ship this server without residency.py, and single-model serving must keep working there.
    """
    if __package__:
        from . import residency
    else:
        _ensure_serve_dir_on_sys_path()
        import residency
    return residency


def _voice_bridge() -> tuple[Any, Any]:
    """(ws_stdlib, realtime_bridge), imported only for --voice-server: existing bundles ship without them."""
    if __package__:
        from . import realtime_bridge, ws_stdlib
    else:
        _ensure_serve_dir_on_sys_path()
        import realtime_bridge
        import ws_stdlib
    return ws_stdlib, realtime_bridge


def _vision_shm_ring_module() -> Any | None:
    """Lazy loader for vision_shm_ring; returns None in minimal single-file bundles."""
    try:
        if __package__:
            from . import vision_shm_ring
        else:
            _ensure_serve_dir_on_sys_path()
            import vision_shm_ring
        return vision_shm_ring
    except ImportError:
        return None


def _omni_vision_policy_module() -> Any | None:
    """Lazy loader for omni_vision_policy; returns None in minimal single-file bundles."""
    try:
        if __package__:
            from . import omni_vision_policy
        else:
            _ensure_serve_dir_on_sys_path()
            import omni_vision_policy
        return omni_vision_policy
    except ImportError:
        return None


def _voice_server_url(value: str) -> str:
    """Normalized http://HOST:PORT of an `arcane-voice --serve` on this computer.

    The pairing token is sent there in the clear, so only loopback is accepted. Errors never quote the value: a
    mistyped URL can contain credentials.
    """
    try:
        parts = urlsplit(value.strip())
        host, port = parts.hostname or "", parts.port
        local = host == "localhost"
        if not local and "%" not in host:
            address = ipaddress.ip_address(host)
            # arcane-voice compares the Host header as text, so it must get [::1] for [0:0:0:0:0:0:0:1].
            local, host = address.is_loopback, str(address)
    except ValueError:
        local, port = False, None
    if not (local and port and parts.scheme == "http" and parts.path in ("", "/") and "@" not in parts.netloc
            and not parts.query and not parts.fragment):
        raise ValueError("the voice server must be a loopback URL of the form http://HOST:PORT, "
                         "for example http://127.0.0.1:8002")
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _use_non_select_pipes() -> bool:
    return os.name == "nt" or _FORCE_NON_SELECT_PIPES


_TOOL_FRAMES = {
    "chatml_qwen": ("<tool_call>", "</tool_call>"),
    "gemma4": ("<|tool_call>", "<tool_call|>"),
    "inkling2": ("<|content_invoke_tool_json|>", "<|end_message|>"),
    "lfm3": ("<|tool_call_start|>", "<|tool_call_end|>"),
    "muse_atem": ("<atem:function_calls>", "</atem:function_calls>"),
    "mistral_deepseek": ("[TOOL_CALLS]", ""),
    "generic_json": ("", ""),
}
_DEEPSEEK_FRAME = ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>")
_DEEPSEEK_GROUP = ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>")
# DeepSeek-V4.1 DSML grammar, verbatim from its chat_template.jinja: fullwidth U+FF5C bars, then one ASCII space
# before the tag word. ｜DSML｜ is a single vocabulary token.
_DSML = "｜DSML｜"
_DSML_CALLS = ("<｜DSML｜ calls>", "</｜DSML｜ calls>")
_DSML_INVOKE = ('<｜DSML｜ invoke name="', "</｜DSML｜ invoke>")
_DSML_PARAMETER = ('<｜DSML｜ parameter name="', "</｜DSML｜ parameter>")
_TOOL_FRAMES["deepseek_dsml"] = _DSML_CALLS


_ATEM_INVOKE = ("<atem:invoke", "</atem:invoke>")


def detect_tool_dialect(template: str, arch: str = "") -> str:
    """Use the template grammar, including native Muse bundles without a template."""
    if arch == "muse-glimmer" or _TOOL_FRAMES["muse_atem"][0] in template or _ATEM_INVOKE[0] in template:
        return "muse_atem"
    if _DSML in template:
        return "deepseek_dsml"
    if "<|content_invoke_tool_json|>" in template or "<|message_system|>tool_declare" in template:
        return "inkling2"
    if "<|tool_call_start|>" in template:
        return "lfm3"
    if "[TOOL_CALLS]" in template or _DEEPSEEK_FRAME[0] in template:
        return "mistral_deepseek"
    if "<|tool_call|>" in template or "<|tool_call>" in template or "<|call>" in template:
        return "gemma4"
    if "<tool_call>" in template or ("<|im_start|>" in template and re.search(r"\btools\b", template)):
        return "chatml_qwen"
    if re.search(r"(?<!\w)call:", template):
        return "gemma4"
    return "none"


ARCANE_API_VERSION = "0.5.0-arcane"  # reported by /api/version and /health

_GGUF_INTEGER_KINDS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}


def _gguf_metadata(path: Path, keys: tuple[str, ...]) -> dict[str, str | int]:
    """Walk GGUF v2/v3 metadata for scalar string/integer keys; stop once all are found.

    Skips all weight data and avoids copying the vocabulary. A malformed or
    oversized (>4 MiB) wanted string ends the walk with what was found so far.
    """
    scalar_sizes = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
    read_length = struct.Struct("<Q").unpack_from
    short_words = None
    wanted_keys = {key.encode(): key for key in keys}
    found: dict[str, str | int] = {}
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[:4] != b"GGUF":
            return found
        version, _, fields = struct.unpack_from("<IQQ", data, 4)
        if version not in (2, 3):
            return found
        pos = 24
        for _ in range(fields):
            if len(found) == len(wanted_keys):
                return found
            size, = read_length(data, pos)
            pos += 8
            wanted = wanted_keys.get(data[pos:pos + size]) if size <= 64 else None
            pos += size
            kind, = struct.unpack_from("<I", data, pos)
            pos += 4
            count = 1
            if kind == 9:  # array of a scalar type or variable-length strings
                kind, count = struct.unpack_from("<IQ", data, pos)
                pos += 12
                wanted = None
            if wanted is not None and kind in _GGUF_INTEGER_KINDS:
                found[wanted], = struct.unpack_from(_GGUF_INTEGER_KINDS[kind], data, pos)
            if kind == 8:
                if wanted is not None:
                    length, = read_length(data, pos)
                    pos += 8
                    if length > 4 * 1024 * 1024 or length > len(data) - pos:
                        return found
                    found[wanted] = data[pos:pos + length].decode("utf-8")
                    pos += length
                    continue
                # Large vocabulary/merge arrays usually contain short words.
                # Match 256 complete length-prefixed strings in C at a time.
                # Bound header scanning to 64 MiB and 2M entries so corrupt GGUF counts never walk tensor pages.
                max_meta_end = min(len(data), 64 * 1024 * 1024)
                if count > 2_000_000:
                    return found
                while count:
                    if pos >= max_meta_end:
                        return found
                    batch = min(count, 256)
                    if batch == 256:
                        if short_words is None:
                            forms = [re.escape(struct.pack("<Q", n)) + b".{%d}" % n for n in range(101)]
                            short_words = re.compile(b"(?:" + b"|".join(forms) + b"){256}", re.S)
                        block = short_words.match(data, pos)
                        if block and block.end() <= max_meta_end:
                            pos = block.end()
                            count -= batch
                            continue
                    for _ in range(batch):
                        if pos + 8 > max_meta_end:
                            return found
                        length, = read_length(data, pos)
                        if length > max_meta_end - (pos + 8):
                            return found
                        pos += 8 + length
                    count -= batch
            elif kind < len(scalar_sizes) and scalar_sizes[kind]:
                pos += count * scalar_sizes[kind]
            else:
                return found
    return found


def _gguf_chat_template(path: Path) -> str:
    value = _gguf_metadata(path, ("tokenizer.chat_template",)).get("tokenizer.chat_template", "")
    return value if isinstance(value, str) else ""


def _checkpoint_eot_id(model_path: str | Path) -> int:
    """Recover a distinct end-of-turn ID when @@READY only reports EOS."""
    if not model_path:
        return -1
    path = Path(model_path)
    try:
        if path.suffix.lower() == ".gguf":
            key = "tokenizer.ggml.eot_token_id"
            value = _gguf_metadata(path, (key,)).get(key)
        elif path.is_dir():
            # The safetensors loader prefers the tokenizer's endoftext ID over
            # the second generation_config EOS. The template also supplies it.
            tokenizer = path / "tokenizer_config.json"
            if tokenizer.is_file():
                added = json.loads(tokenizer.read_text(encoding="utf-8")).get("added_tokens_decoder", {})
                for tid, entry in added.items():
                    if isinstance(entry, dict) and entry.get("content") == "<|endoftext|>":
                        return int(tid)
            config = json.loads((path / "generation_config.json").read_text(encoding="utf-8"))
            ids = config.get("eos_token_id")
            value = ids[1] if isinstance(ids, list) and len(ids) > 1 else None
        else:
            return -1
        return value if type(value) is int else -1
    except (OSError, ValueError, TypeError, AttributeError, struct.error, OverflowError):
        return -1


# llama.cpp llama_ftype -> Ollama-style quantization label (general.file_type).
_GGUF_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
    11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S",
    17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
    29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4",
}
# A quant tag in the file name is more specific than general.file_type
# (Unsloth's UD-Q4_K_XL reports file_type Q4_K_M).
_QUANT_NAME = re.compile(
    r"(?<![A-Za-z0-9])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|FP8|MXFP4|NVFP4|INT[48]))(?![A-Za-z0-9])",
    re.I)
_PARAM_NAME = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?[BM])(?![A-Za-z0-9])", re.I)


_GGUF_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)


def _checkpoint_weight_files(path: Path) -> tuple[list[Path], str]:
    """Return the sorted weight files belonging to one checkpoint and its format label."""
    if path.is_dir():
        idx = path / "model.safetensors.index.json"
        if idx.is_file():
            try:
                wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map")
                if isinstance(wmap, dict) and wmap:
                    names = sorted({v for v in wmap.values() if isinstance(v, str)})
                    files = [path / n for n in names if (path / n).is_file()]
                    if files:
                        return files, "safetensors"
            except (OSError, ValueError, TypeError):
                pass
        st_files = sorted(f for f in path.iterdir() if f.is_file() and f.suffix.lower() == ".safetensors")
        if st_files:
            return st_files, "safetensors"
        bin_files = sorted(f for f in path.iterdir() if f.is_file() and f.suffix.lower() in (".bin", ".gguf"))
        if bin_files:
            fmt = "gguf" if bin_files[0].suffix.lower() == ".gguf" else "bin"
            return bin_files, fmt
        return sorted(f for f in path.iterdir() if f.is_file()), "safetensors"
    m = _GGUF_SHARD.match(path.name)
    if m:
        prefix, total = m.group(1), m.group(3)
        pat = re.compile(r"^" + re.escape(prefix) + r"-(\d{5})-of-" + re.escape(total) + r"\.gguf$", re.I)
        siblings = sorted(f for f in path.parent.iterdir() if f.is_file() and pat.match(f.name))
        if siblings:
            return siblings, "gguf"
    fmt = "gguf" if path.suffix.lower() == ".gguf" else (path.suffix.lower().lstrip(".") or "gguf")
    return [path], fmt


def _model_native_context_length(model_path: str | Path, arch: str) -> int | None:
    """Read the checkpoint's native context length without substituting runtime --ctx."""
    if not model_path:
        return None
    path = Path(model_path)
    try:
        if path.is_file() and path.suffix.lower() == ".gguf":
            keys = [f"{arch}.context_length", "general.architecture"]
            meta = _gguf_metadata(path, tuple(keys))
            val = meta.get(f"{arch}.context_length")
            if isinstance(val, int) and val > 0:
                return val
            ga = meta.get("general.architecture")
            if isinstance(ga, str) and ga and ga != arch:
                val2 = _gguf_metadata(path, (f"{ga}.context_length",)).get(f"{ga}.context_length")
                if isinstance(val2, int) and val2 > 0:
                    return val2
        elif path.is_dir():
            cfg_p = path / "config.json"
            if cfg_p.is_file():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                for key in ("max_position_embeddings", "max_seq_len", "n_positions"):
                    v = cfg.get(key)
                    if isinstance(v, int) and v > 0:
                        return v
                tc = cfg.get("text_config")
                if isinstance(tc, dict):
                    v = tc.get("max_position_embeddings")
                    if isinstance(v, int) and v > 0:
                        return v
    except (OSError, ValueError, TypeError, struct.error, OverflowError, UnicodeDecodeError):
        return None
    return None


def ollama_model_details(model_path: str | Path, arch: str) -> tuple[dict[str, Any], int, str]:
    """Ollama /api/tags `details`, the on-disk size and a stable digest for one served model.

    The digest is a SHA-256 of the resolved checkpoint file paths, byte sizes and mtimes:
    a cheap identity that changes when any shard changes, not a content hash of the weights.
    """
    details: dict[str, Any] = {"format": "gguf", "family": arch, "families": [arch],
                               "parameter_size": "", "quantization_level": ""}
    path = Path(model_path) if model_path else None
    size = 0
    file_entries: list[tuple[Path, int, int]] = []
    try:
        if path is None or not path.exists():
            raise OSError("no model path")
        files, fmt = _checkpoint_weight_files(path)
        details["format"] = fmt
        for f in files:
            st = f.stat()
            size += st.st_size
            file_entries.append((f.resolve(), st.st_size, st.st_mtime_ns))
    except OSError:
        path = None
        size = 0
        file_entries = []
    meta: dict[str, str | int] = {}
    if path is not None and path.suffix.lower() == ".gguf":
        try:
            meta = _gguf_metadata(path, ("general.size_label", "general.file_type"))
        except (OSError, ValueError, struct.error, OverflowError, UnicodeDecodeError):
            meta = {}
    name = path.name if path is not None else ""
    quant = _QUANT_NAME.search(name)
    file_type = meta.get("general.file_type")
    details["quantization_level"] = (quant.group(1).upper() if quant
                                     else _GGUF_FILE_TYPES.get(file_type, "") if isinstance(file_type, int) else "")
    label = meta.get("general.size_label")
    params = _PARAM_NAME.search(name)
    details["parameter_size"] = (label if isinstance(label, str) and label
                                 else params.group(1).upper() if params else "")
    digest = ""
    if path is not None:
        h = hashlib.sha256()
        h.update(os.fsencode(path.resolve()))
        for fpath, fsz, fmtime in file_entries:
            h.update(b"\0")
            h.update(os.fsencode(fpath))
            h.update(f"\0{fsz}\0{fmtime}".encode("ascii"))
        digest = h.hexdigest()
    return details, size, digest


def read_model_chat_template(model_path: str | Path) -> str:
    path = Path(model_path)
    try:
        if path.suffix.lower() == ".gguf":
            return _gguf_chat_template(path)
        directory = path if path.is_dir() else path.parent
        config = directory / "tokenizer_config.json"
        if config.is_file():
            template = json.loads(config.read_text(encoding="utf-8")).get("chat_template")
            if isinstance(template, list):
                template = {entry["name"]: entry["template"] for entry in template}
            if isinstance(template, dict):
                template = template.get("tool_use") or template.get("default")
            if isinstance(template, str) and template:
                return template
        return (directory / "chat_template.jinja").read_text(encoding="utf-8")
    except (OSError, ValueError, TypeError, AttributeError, KeyError, struct.error, OverflowError):
        return ""


# Issue #327: a Qwen safetensors pack (e.g. xebit4-qwen4, arch=qwen4exp) may ship without
# chat_template.jinja or tokenizer_config.json["chat_template"]. Prompts for these archs are always
# encoded by format_chat_segments; the template text decides tool-dialect detection
# (chatml_qwen + <function=...> XML calls) and what /api/show reports, so an empty one silently
# disabled tools. These built-ins follow the official templates' text-only grammar.
_QWEN_CHATML_MACROS = r"""{%- macro render_content(content) -%}
    {%- if content is string -%}{{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}{{- item -}}
            {%- elif item.get('type') == 'text' -%}{{- item.get('text', '') | default('', true) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}{{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tools -%}{{- (tool | tojson) ~ '\n' -}}{%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n' -}}
    {{- '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- set fn = tool_call.function if tool_call.function is mapping else tool_call -%}
        {{- '<tool_call>\n<function=' ~ fn.get('name', '') ~ '>\n' -}}
        {%- if fn.get('arguments') is mapping -%}
            {%- for arg_name, arg_value in fn.get('arguments') | items -%}
                {{- '<parameter=' ~ arg_name ~ '>\n' ~ (arg_value if arg_value is string else arg_value | tojson) ~ '\n</parameter>\n' -}}
            {%- endfor -%}
        {%- endif -%}
        {{- '</function>\n</tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}
"""

BUILTIN_QWEN4_CHAT_TEMPLATE = r"""{#- Arcane built-in Qwen4 ChatML template (issue #327 fallback; the model shipped none). -#}
""" + _QWEN_CHATML_MACROS + r"""{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'off' -%}
{%- elif enable_thinking -%}
    {%- set effort = reasoning_effort if reasoning_effort not in (none, 'off') else 'high' -%}
{%- else -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' ~ effort ~ '.' -}}
{%- if tools -%}{{- '\n\n' ~ render_tools(tools) -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' ~ role ~ '\n' ~ render_content(message.get('content')) ~ '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- set reasoning = message.get('reasoning_content') or message.get('reasoning') or '' -%}
        {{- '<|im_start|>assistant\n<think>' ~ (reasoning | trim) ~ '</think>' ~ (render_content(message.get('content')) | trim) -}}
        {%- if message.get('tool_calls') -%}{{- render_tool_calls(message['tool_calls']) -}}{%- endif -%}
        {{- '<|im_end|>\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' ~ render_content(message.get('content')) ~ '\n<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}
"""

BUILTIN_QWEN35_CHAT_TEMPLATE = r"""{#- Arcane built-in Qwen3.5 ChatML template (issue #327 fallback; the model shipped none). -#}
""" + _QWEN_CHATML_MACROS + r"""{%- if tools -%}
    {{- '<|im_start|>system\n' ~ render_tools(tools) ~ '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {{- '<|im_start|>' ~ role ~ '\n' ~ render_content(message.get('content')) -}}
    {%- if role == 'assistant' and message.get('tool_calls') -%}{{- render_tool_calls(message['tool_calls']) -}}{%- endif -%}
    {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- set effort = reasoning_effort | default('') | string | trim | lower -%}
    {%- if enable_thinking | default(effort in ('low', 'medium', 'high', 'on', 'true', '1')) -%}{{- '<think>\n' -}}
    {%- else -%}{{- '<think>\n\n</think>\n\n' -}}{%- endif -%}
{%- endif -%}
"""

_BUILTIN_CHAT_TEMPLATES = {
    "qwen4exp": ("Qwen4 ChatML", BUILTIN_QWEN4_CHAT_TEMPLATE),
    "qwen35": ("Qwen3.5 ChatML", BUILTIN_QWEN35_CHAT_TEMPLATE),
    "qwen35moe": ("Qwen3.5 ChatML", BUILTIN_QWEN35_CHAT_TEMPLATE),
}


def resolve_chat_template(model_path: str | Path, arch: str) -> tuple[str, str]:
    """(template, source): the model's own chat template, else the built-in for a Qwen ChatML arch.

    source is "model" for a template read from the GGUF / tokenizer_config.json / chat_template.jinja,
    "builtin:<name>" for the #327 fallback, and "" when neither exists.
    """
    template = read_model_chat_template(model_path)
    if template:
        return template, "model"
    builtin = _BUILTIN_CHAT_TEMPLATES.get(arch)
    if builtin is None:
        return "", ""
    return builtin[1], "builtin:" + builtin[0]


def tool_markers(dialect: str, template: str = "") -> tuple[str, str]:
    if dialect == "mistral_deepseek" and _DEEPSEEK_FRAME[0] in template:
        return _DEEPSEEK_FRAME
    if dialect == "gemma4" and "<|call>" in template and "<|tool_call>" not in template:
        return "<|call>", "<call|>"
    return _TOOL_FRAMES.get(dialect, ("", ""))


_XML_FUNCTION = re.compile(r"<function=[ \t]*([^<>\s]+)[ \t]*>")
_XML_PARAMETER = re.compile(r"<parameter=[ \t]*([^<>\s]+)[ \t]*>")
_JSON_DECODER = json.JSONDecoder()


def _skip_space(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _reject_json_constant(name: str) -> Any:
    raise ValueError("non-finite JSON constant " + name)


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict:
    """object_pairs_hook: reject repeated keys and lone surrogates, which a plain dict would overwrite unseen."""
    result = {}
    for key, value in pairs:
        (key + value if isinstance(value, str) else key).encode("utf-8", "strict")
        if key in result:
            raise ValueError("duplicate JSON key " + repr(key))
        result[key] = value
    return result


def _strict_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant, object_pairs_hook=_reject_dup_keys)


def _schema_is_string(schema: Any, depth: int = 0) -> bool:
    """True when a JSON schema admits a string: "type" "string" (alone or in a list), or an
    anyOf/oneOf/allOf branch that does (e.g. a nullable string). Such a value stays literal text."""
    if not isinstance(schema, dict) or depth > 8:
        return False
    kinds = schema.get("type")
    if kinds == "string" or (isinstance(kinds, list) and "string" in kinds):
        return True
    return any(_schema_is_string(branch, depth + 1)
               for key in ("anyOf", "oneOf", "allOf") if isinstance(schema.get(key), list)
               for branch in schema[key])


def _xml_parameter_value(raw: str, schema: Any = None) -> Any:
    """Decode one <parameter=...> body.

    Only the single framing newline on each side belongs to the markup, so code
    indentation and inner blank lines survive. A parameter that its declared
    schema types as a string stays the literal text; otherwise a complete,
    finite JSON value is decoded and anything else stays a string.
    """
    for newline in ("\r\n", "\n"):
        if raw.startswith(newline):
            raw = raw[len(newline):]
            break
    for newline in ("\r\n", "\n"):
        if raw.endswith(newline):
            raw = raw[:-len(newline)]
            break
    if _schema_is_string(schema):
        return raw
    try:
        value = json.loads(raw, parse_constant=_reject_json_constant)
        json.dumps(value, allow_nan=False)  # 1e999 decodes to inf
    except (ValueError, RecursionError):
        return raw
    return value


def _xml_function_call(body: str, pos: int = 0, schemas: dict | None = None,
                       closed: bool = True) -> tuple[dict, int]:
    """Decode one <function=name> block starting at pos; return the call and the end offset.

    Arguments are either <parameter=key>value</parameter> blocks or one JSON
    object. When the enclosing frame was explicitly closed (closed=True), the
    body end also ends a last block whose </function> or </parameter> was
    omitted, and a </parameter> missing before the next <parameter= or
    </function> is tolerated. A frame the model never closed (closed=False,
    natural-stop recovery) needs every </parameter> and </function> written
    out. Everything else is rejected.
    """
    head = _XML_FUNCTION.match(body, pos)
    if not head:
        raise ValueError("invalid function tag")
    name, pos = head[1], head.end()
    # Some checkpoints (e.g. MiniCPM-o 5.5) occasionally stutter the identical
    # opening <function=NAME> header immediately before the first parameter.
    while True:
        next_pos = _skip_space(body, pos)
        dup = _XML_FUNCTION.match(body, next_pos)
        if dup and dup[1] == name:
            pos = dup.end()
            continue
        break
    params = (schemas or {}).get(name) or {}
    args: dict[str, Any] = {}
    json_args = False
    while True:
        pos = _skip_space(body, pos)
        if body.startswith("</function>", pos):
            return {"name": name, "arguments": args}, pos + len("</function>")
        if pos == len(body):
            if closed:
                return {"name": name, "arguments": args}, pos
            raise ValueError("unterminated function block")
        if json_args:
            raise ValueError("text after JSON function arguments")
        if not args and body[pos] == "{":
            args, pos = _JSON_DECODER.raw_decode(body, pos)
            if not isinstance(args, dict):
                raise ValueError("function arguments must be an object")
            json_args = True
            continue
        param = _XML_PARAMETER.match(body, pos)
        if not param:
            raise ValueError("invalid parameter block")
        key, start = param[1], param.end()
        if key in args:
            raise ValueError("duplicate parameter " + key)
        close = body.find("</parameter>", start)
        following = _XML_PARAMETER.search(body, start)
        if close >= 0 and (following is None or close < following.start()):
            value, pos = body[start:close], close + len("</parameter>")
        else:
            if not closed:
                raise ValueError("unterminated parameter block")
            stops = [i for i in (following.start() if following else -1, body.find("</function>", start)) if i >= 0]
            pos = min(stops) if stops else len(body)
            value = body[start:pos]
        args[key] = _xml_parameter_value(value, params.get(key) if isinstance(params, dict) else None)


def _chatml_calls(body: str, schemas: dict | None = None, closed: bool = True) -> list:
    """Decode a chatml_qwen <tool_call> body: any sequence of Hermes JSON payloads and
    <function=name> blocks. A stray repeated <tool_call>/</tool_call> marker between
    whole calls is markup, not content, and is skipped."""
    items: list = []
    pos = 0
    while True:
        pos = _skip_space(body, pos)
        if pos == len(body):
            return items
        for marker in ("<tool_call>", "</tool_call>"):
            if body.startswith(marker, pos):
                pos += len(marker)
                break
        else:
            if body.startswith("<function=", pos):
                call, pos = _xml_function_call(body, pos, schemas, closed)
                items.append(call)
                continue
            value, pos = _JSON_DECODER.raw_decode(body, pos)
            if isinstance(value, dict) and "tool_calls" in value:
                value = value["tool_calls"]
            items.extend(value if isinstance(value, list) else [value])


_DSML_INVOKE_HEAD = re.compile(re.escape(_DSML_INVOKE[0]) + r'([^"<>\s]+)">')
_DSML_PARAMETER_HEAD = re.compile(re.escape(_DSML_PARAMETER[0]) + r'([^"]+)"(?: string="(true|false)")?>')
_DSML_STRUCT_TAG = re.compile(
    r"(?P<inv_open>" + re.escape(_DSML_INVOKE[0]) + r'([^"<>\s]+)">)'
    r"|(?P<inv_close>" + re.escape(_DSML_INVOKE[1]) + r")"
    r"|(?P<param_open>" + re.escape(_DSML_PARAMETER[0]) + r'([^"]+)"(?: string="(true|false)")?>)'
    r"|(?P<param_close>" + re.escape(_DSML_PARAMETER[1]) + r")"
)
_DSML_DEFER_BOUNDARIES = (_DSML_PARAMETER[1], _DSML_INVOKE[1], _DSML_CALLS[0])
_DSML_DEFER_BOUNDARY = re.compile("|".join(map(re.escape, _DSML_DEFER_BOUNDARIES)))
_DSML_MAX_TAGS = 4096
_DSML_MAX_DEFERRED_CHARS = 262144


class _DsmlDuplicateParameterError(ValueError):
    """Raised when a DSML invoke repeats a parameter name (never recovered as literal text)."""


def _dsml_parameter_value(raw: str, string: str | None, schema: Any = None) -> Any:
    """Decode one DSML parameter body as chat_template.jinja wrote it.

    string="true": the literal text, byte for byte. string="false": one complete, finite JSON value (numbers,
    booleans, null, arrays, objects); text that is not one stays a string rather than failing the call. A parameter
    without the attribute follows the declared schema like a <parameter=...> body.
    """
    if string == "true":
        return raw
    if string is None:
        return _xml_parameter_value(raw, schema)
    try:
        value = json.loads(raw, parse_constant=_reject_json_constant)
        json.dumps(value, allow_nan=False)  # 1e999 decodes to inf
    except (ValueError, RecursionError):
        return raw
    return value


def _dsml_calls_strict(body: str, schemas: dict | None = None) -> list[dict]:
    """Fast linear pass for ordinary DSML frames with no literal closing tags inside parameter values."""
    calls: list[dict] = []
    pos = 0
    while True:
        pos = _skip_space(body, pos)
        if pos == len(body):
            if not calls:
                raise ValueError("empty DSML calls block")
            return calls
        head = _DSML_INVOKE_HEAD.match(body, pos)
        if not head:
            raise ValueError("invalid DSML invoke tag")
        name, pos = head[1], head.end()
        params = (schemas or {}).get(name) or {}
        args: dict[str, Any] = {}
        while True:
            pos = _skip_space(body, pos)
            if body.startswith(_DSML_INVOKE[1], pos):
                pos += len(_DSML_INVOKE[1])
                break
            param = _DSML_PARAMETER_HEAD.match(body, pos)
            if not param:
                raise ValueError("invalid or unterminated DSML invoke block")
            key = param[1]
            if key in args:
                raise _DsmlDuplicateParameterError("duplicate parameter " + key)
            close = body.find(_DSML_PARAMETER[1], param.end())
            if close < 0:
                raise ValueError("unterminated DSML parameter")
            args[key] = _dsml_parameter_value(body[param.end():close], param[2],
                                              params.get(key) if isinstance(params, dict) else None)
            pos = close + len(_DSML_PARAMETER[1])
        calls.append({"name": name, "arguments": args})


def _dsml_calls_literal_safe(body: str, schemas: dict | None = None) -> list[dict]:
    """O(n) non-backtracking DP parser preserving literal DSML delimiter/closing tags inside parameter values (#679).

    Every invoke and parameter must still be explicitly closed, parameter names are unique per invoke, and
    only whitespace may appear between structural tags. A literal </｜DSML｜ parameter> inside a parameter body
    is skipped when it cannot lead to a valid complete frame to len(body).
    """
    events: list[tuple[int, int, str, re.Match[str]]] = []
    for m in _DSML_STRUCT_TAG.finditer(body):
        kind = m.lastgroup
        if kind is not None:
            events.append((m.start(), m.end(), kind, m))
            if len(events) > _DSML_MAX_TAGS:
                raise ValueError("DSML structural tag limit exceeded")
    if not events:
        raise ValueError("empty or invalid DSML calls block")

    n_body = len(body)
    can_inv: dict[int, bool] = {}
    can_param: dict[int, bool] = {}
    chosen_close: dict[int, int] = {}
    nearest_valid_pclose = -1

    # Single right-to-left sweep: O(K) with zero recursion or exponential backtracking.
    for i in range(len(events) - 1, -1, -1):
        start, end, kind, _ = events[i]
        if kind == "inv_close":
            nxt = _skip_space(body, end)
            can_param[start] = (nxt == n_body) or can_inv.get(nxt, False)
        elif kind == "param_close":
            nxt = _skip_space(body, end)
            if can_param.get(nxt, False):
                nearest_valid_pclose = i
        elif kind == "param_open":
            if nearest_valid_pclose >= 0:
                can_param[start] = True
                chosen_close[start] = nearest_valid_pclose
        elif kind == "inv_open":
            nxt = _skip_space(body, end)
            can_inv[start] = can_param.get(nxt, False)

    pos = _skip_space(body, 0)
    if pos == n_body or not can_inv.get(pos, False):
        raise ValueError("invalid or unterminated DSML calls block")

    event_idx_at = {ev[0]: idx for idx, ev in enumerate(events)}
    calls: list[dict] = []
    while pos < n_body:
        inv_idx = event_idx_at.get(pos)
        if inv_idx is None or events[inv_idx][2] != "inv_open":
            raise ValueError("invalid DSML invoke tag")
        _, pos, _, head = events[inv_idx]
        name = head.group(2)
        params = (schemas or {}).get(name) or {}
        args: dict[str, Any] = {}
        while True:
            pos = _skip_space(body, pos)
            p_idx = event_idx_at.get(pos)
            if p_idx is None:
                raise ValueError("invalid or unterminated DSML invoke block")
            ev = events[p_idx]
            if ev[2] == "inv_close":
                pos = _skip_space(body, ev[1])
                break
            if ev[2] != "param_open":
                raise ValueError("invalid or unterminated DSML invoke block")
            p_start, p_end, _, param = ev
            key = param.group(5)
            if key in args:
                raise _DsmlDuplicateParameterError("duplicate parameter " + key)
            c_idx = chosen_close.get(p_start)
            if c_idx is None:
                raise ValueError("unterminated DSML parameter")
            inner_depth = 0
            saw_unmatched_close = False
            for inner_ev in events[p_idx + 1:c_idx]:
                if inner_ev[2] == "param_open":
                    inner_depth += 1
                elif inner_ev[2] == "param_close":
                    if inner_depth > 0:
                        inner_depth -= 1
                    else:
                        saw_unmatched_close = True
            if saw_unmatched_close and inner_depth > 0:
                raise ValueError("ambiguous or malformed text between DSML parameters")
            c_start, c_end, _, _ = events[c_idx]
            args[key] = _dsml_parameter_value(body[p_end:c_start], param.group(6),
                                              params.get(key) if isinstance(params, dict) else None)
            pos = c_end
        calls.append({"name": name, "arguments": args})
    if not calls:
        raise ValueError("empty DSML calls block")
    return calls


def _dsml_calls(body: str, schemas: dict | None = None) -> list[dict]:
    """Decode the inside of one <｜DSML｜ calls> frame.

    The frame holds whitespace-separated <｜DSML｜ invoke name="..."> blocks, each holding whitespace-separated
    <｜DSML｜ parameter name="..." string="true|false">value</｜DSML｜ parameter> blocks. Every invoke and parameter
    must be closed, a parameter name may appear once per call, and nothing but whitespace may sit between blocks;
    literal DSML closing tags inside parameter values are preserved via bounded O(n) boundary matching.
    """
    try:
        return _dsml_calls_strict(body, schemas)
    except _DsmlDuplicateParameterError:
        raise
    except ValueError:
        if _DSML_PARAMETER[1] not in body:
            raise
        return _dsml_calls_literal_safe(body, schemas)


def _dsml_body_valid(body: str, schemas: dict | None = None) -> bool:
    """True when a candidate DSML frame body is already complete and decodable."""
    stripped = body.strip()
    if not stripped or not stripped.endswith(_DSML_INVOKE[1]):
        return False
    try:
        _dsml_calls(stripped, schemas)
        return True
    except ValueError:
        return False


def _schema_json_types(schema: Any) -> set[str]:
    """Collect declared JSON type names, including anyOf/oneOf/allOf nullable wrappers."""
    if not isinstance(schema, dict):
        return set()
    out: set[str] = set()
    t = schema.get("type")
    if isinstance(t, str):
        out.add(t)
    elif isinstance(t, list):
        out.update(k for k in t if isinstance(k, str))
    for comb in ("anyOf", "oneOf", "allOf"):
        items = schema.get(comb)
        if isinstance(items, list):
            for sub in items:
                out.update(_schema_json_types(sub))
    return out


def _atem_value(raw: str, schema: Any) -> Any:
    """ATEM has no framing newlines or string flag. Only convert a declared, matching JSON type."""
    if not isinstance(schema, dict) or _schema_is_string(schema):
        return raw
    kinds = _schema_json_types(schema)
    if not kinds:
        return raw
    try:
        value = json.loads(raw, parse_constant=_reject_json_constant)
        json.dumps(value, allow_nan=False)
    except (ValueError, RecursionError):
        return raw
    # bool is an int subclass, but JSON booleans are never numbers.
    kind = {int: "integer", float: "number", bool: "boolean", type(None): "null",
            list: "array", dict: "object"}.get(type(value))
    if kind in kinds or (kind == "integer" and "number" in kinds):
        return value
    return raw


_ATEM_INVOKE_HEAD = re.compile(r'<atem:invoke\s+name="([^"<>]+)"\s*>')
_ATEM_PARAM_HEAD = re.compile(r'<atem:parameter\s+name="([^"<>]*)"\s*>')
_ATEM_PARAM_END = "</atem:parameter>"


def _atem_call(body: str, schemas: dict | None) -> dict:
    """One complete invoke per ATEM message. Attribute escaping does not apply to values."""
    head = _ATEM_INVOKE_HEAD.match(body)
    if not head:
        raise ValueError("invalid ATEM invoke")
    name = html.unescape(head[1])
    props = (schemas or {}).get(name, {})
    args = {}
    pos = _skip_space(body, head.end())
    while not body.startswith(_ATEM_INVOKE[1], pos):
        param = _ATEM_PARAM_HEAD.match(body, pos)
        if not param:
            raise ValueError("invalid ATEM parameter")
        key = html.unescape(param[1])
        end = body.find(_ATEM_PARAM_END, param.end())
        if end < 0 or key in args:
            raise ValueError("unterminated or duplicate ATEM parameter")
        raw = body[param.end():end]
        if "<atem:parameter" in raw or _ATEM_INVOKE[1] in raw:
            raise ValueError("nested ATEM markup")
        args[key] = _atem_value(raw, props.get(key))
        pos = _skip_space(body, end + len(_ATEM_PARAM_END))
    if pos + len(_ATEM_INVOKE[1]) != len(body):
        raise ValueError("unexpected text after ATEM invoke")
    return {"name": name, "arguments": args}


def _gemma_function_call(body: str) -> dict:
    match = re.fullmatch(r"call:\s*([\w.-]+)\s*(\{.*\})", body, re.S)
    if not match:
        raise ValueError("invalid Gemma call")
    # Convert Gemma's delimited strings and bare dictionary keys. Leave JSON
    # string contents untouched, even when they include commas or colons.
    def json_token(token):
        if token[1] is not None:
            return json.dumps(token[1], ensure_ascii=False)
        return token[0] if token[0].startswith('"') else json.dumps(token[0])

    args = re.sub(r'<\|"\|>(.*?)<\|"\|>|"(?:\\.|[^"\\])*"|[\w.-]+(?=\s*:)',
                  json_token, match[2], flags=re.S)
    return {"name": match[1], "arguments": json.loads(args)}


_LFM_TAG_NAME = "<|tool_call_name|>"
_LFM_TAG_ARGS = ("<|tool_call_argument|>", "<|tool_call_arguments|>")
_LFM_TAG_INDEX_RE = re.compile(r"<\|tool_call_index\|?>\s*\d+\s*")
_LFM_TAG_IDENT_RE = re.compile(r"[\w.-]+")


def _lfm_tagged_calls(body: str) -> list[dict]:
    """Parse LFM2.5 tag-framed tool calls: <|tool_call_name|>fn [<|tool_call_argument|>{...JSON...}]."""
    decoder = json.JSONDecoder()
    calls: list[dict] = []
    pos, n = 0, len(body)
    while pos < n:
        pos = _skip_space(body, pos)
        if pos >= n:
            break
        idx_m = _LFM_TAG_INDEX_RE.match(body, pos)
        if idx_m is not None:
            pos = _skip_space(body, idx_m.end())
        if not body.startswith(_LFM_TAG_NAME, pos):
            raise ValueError("expected <|tool_call_name|> in tagged LFM tool call")
        pos = _skip_space(body, pos + len(_LFM_TAG_NAME))
        name_m = _LFM_TAG_IDENT_RE.match(body, pos)
        if name_m is None:
            raise ValueError("missing function name after <|tool_call_name|>")
        name = name_m.group(0)
        pos = _skip_space(body, name_m.end())
        arg_tag = next((t for t in _LFM_TAG_ARGS if body.startswith(t, pos)), None)
        if arg_tag is not None:
            pos = _skip_space(body, pos + len(arg_tag))
            if pos >= n or body.startswith(_LFM_TAG_NAME, pos) or _LFM_TAG_INDEX_RE.match(body, pos):
                raise ValueError("missing JSON argument object after <|tool_call_argument|>")
            args, pos = decoder.raw_decode(body, pos)
            if not isinstance(args, dict):
                raise ValueError("LFM tool arguments must be a JSON object")
        elif pos >= n or body.startswith(_LFM_TAG_NAME, pos) or _LFM_TAG_INDEX_RE.match(body, pos):
            args = {}
        else:
            raise ValueError("unexpected text after LFM tool name")
        calls.append({"name": name, "arguments": args})
    if not calls:
        raise ValueError("empty tagged LFM tool call block")
    return calls


def _lfm_function_calls(body: str) -> list:
    # Support both Liquid LFM2.5 tag-framed calls (<|tool_call_name|>...<|tool_call_argument|>{...})
    # and the legacy Python-literal form [fn(key=literal), ...].
    if _LFM_TAG_NAME in body:
        return _lfm_tagged_calls(body)
    expr = ast.parse(body, mode="eval").body
    nodes = expr.elts if isinstance(expr, ast.List) else [expr]
    calls = []
    for node in nodes:
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)) or node.args:
            raise ValueError("expected a named call with keyword arguments")
        args = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                raise ValueError("expanded arguments are unsupported")
            args[keyword.arg] = ast.literal_eval(keyword.value)
        calls.append({"name": node.func.id, "arguments": args})
    return calls


_MISTRAL_ARGS = "[ARGS]"
# mistral_common v15 call head: [TOOL_CALLS]<name>[ARGS]{...}. Older templates write [TOOL_CALLS][{...}].
_MISTRAL_V15_HEAD = re.compile(r"([\w.-]{1,256})\[ARGS\]")


def _tool_call_functions(dialect: str, body: str, schemas: dict | None = None,
                        closed: bool = True, *, allow_mistral_v15: bool = False) -> list[dict]:
    """Decode one complete native payload; reject the whole block if any call is invalid.

    allow_mistral_v15 admits a <name>[ARGS]{...} body, which is a call only after [TOOL_CALLS].
    """
    raw, body = body, body.strip()
    if dialect == "chatml_qwen":
        # Unstripped: _chatml_calls skips the whitespace between items itself, and the
        # trailing whitespace of a last, implicitly closed parameter is part of its value.
        payload = _chatml_calls(raw, schemas, closed)
    elif dialect == "deepseek_dsml":
        payload = _dsml_calls(body, schemas)
    elif dialect == "muse_atem":
        payload = _atem_call(body, schemas)
    elif dialect == "gemma4" and body.startswith("call:"):
        payload = _gemma_function_call(body)
    elif dialect == "mistral_deepseek" and body.startswith(_DEEPSEEK_FRAME[0]):
        functions = []
        while body:
            begin, end = _DEEPSEEK_FRAME
            part, found, tail = body[len(begin):].partition(end)
            if not body.startswith(begin) or not found:
                raise ValueError("incomplete DeepSeek tool group")
            functions.extend(_tool_call_functions(dialect, part, allow_mistral_v15=False))
            body = tail.strip()
        return functions
    elif dialect == "mistral_deepseek" and allow_mistral_v15 and (head := _MISTRAL_V15_HEAD.match(body)):
        # One <name>[ARGS]{...}; _strict_json rejects anything after the object.
        args = _strict_json(body[head.end():])
        if not isinstance(args, dict):
            raise ValueError("Mistral tool arguments must be a JSON object")
        payload = {"name": head[1], "arguments": args}
    elif dialect == "mistral_deepseek" and "<｜tool▁sep｜>" in body:
        match = re.fullmatch(r"function<｜tool▁sep｜>([\w.-]+)\s*```json\s*(.*?)\s*```", body, re.S)
        if not match:
            raise ValueError("invalid DeepSeek function call")
        payload = {"name": match[1], "arguments": _strict_json(match[2])}
    else:
        try:
            payload = _strict_json(body)
        except ValueError:
            if dialect != "lfm3":
                raise
            payload = _lfm_function_calls(body)
    if isinstance(payload, dict) and "tool_calls" in payload:
        payload = payload["tool_calls"]
    result = []
    for item in payload if isinstance(payload, list) else [payload]:
        fn = item.get("function", item) if isinstance(item, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
            raise ValueError("tool call needs a function name")
        # Hermes/Llama/Inkling JSON calls usually nest args under "arguments", "args", or "parameters".
        # Avoid silently dropping arguments to {} when a model uses an alias wrapper ("params", "input",
        # "tool_args", "kwargs") or flat schema-declared argument keys alongside "name".
        arg_key = next((key for key in ("arguments", "args", "parameters") if key in fn), None)
        if arg_key is not None:
            args = fn[arg_key]
        else:
            schema_props = schemas.get(fn["name"]) if isinstance(schemas, dict) else None
            extra = {k: v for k, v in fn.items() if k not in ("name", "type", "id", "call_id", "tool_call_id", "index")}
            if (
                len(extra) == 1
                and next(iter(extra)) in ("params", "input", "tool_args", "kwargs")
                and (not schema_props or next(iter(extra)) not in schema_props)
                and isinstance(next(iter(extra.values())), (dict, str))
            ):
                args = next(iter(extra.values()))
            elif extra and isinstance(schema_props, dict) and schema_props and set(extra).issubset(schema_props):
                args = extra
            elif extra:
                raise ValueError(f"unrecognized tool call argument fields: {sorted(extra)}")
            else:
                args = {}
        if isinstance(args, str):
            args = _strict_json(args)
        if not isinstance(args, dict):
            raise ValueError("tool arguments must be an object")
        canonical = json.dumps(args, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        try:
            (fn["name"] + canonical).encode("utf-8", "strict")
        except UnicodeEncodeError as exc:  # an escaped lone surrogate has no UTF-8 form to send to the client
            raise ValueError("tool arguments contain invalid Unicode surrogate") from exc
        result.append({"name": fn["name"], "arguments": canonical})
    if not result:
        raise ValueError("empty tool call list")
    return result


_BARE_FUNCTION = ("<function=", "</function>")
_BARE_FUNCTION_NAME = re.compile(r"[\w.-]+>")
_BARE_NAME_CHARS = re.compile(r"[\w.-]*")
_BARE_NAME_LIMIT = 256
# What may follow a bare <function=name> head (after whitespace) for it to be a call.
_BARE_ARGS_STARTS = ("<parameter=", "</function>", "{")
_BARE_ARGS_SPACE_LIMIT = 4096
_MD_SPECIAL = re.compile(r"[`~\\\n]")
_PARAMETER_BOUNDARIES = ("</parameter>", "</function>", "<tool_call>", "<function=")
_PARAMETER_BOUNDARY = re.compile("|".join(map(re.escape, _PARAMETER_BOUNDARIES)))


class MarkdownCodeTracker:
    """Incremental Markdown code-context tracker over emitted prose: O(1) state, O(n) total work.

    Fenced blocks: a line that starts (after optional spaces/tabs, > blockquote markers and list-item
    markers) with a run of three or more backticks or tildes opens one; a line holding a run of the
    same character at least as long, indented less than four columns inside the container, and nothing
    else, closes it, as does a line that leaves its blockquote or list item.
    Backticks inside a backtick fence's info string mean the line was an inline span after all.
    Inline code spans: a backtick run of length n opens one and the next run of exactly n closes it.
    A blank line or a fence line ends an open inline span (a paragraph or block break, as in
    CommonMark). Outside code a backslash escapes the next character. An unmatched span counts as
    code: a bare call is never recognized inside ambiguous markup. Runs split across chunks are
    carried over.
    """

    def __init__(self) -> None:
        self.bol = True          # only spaces/tabs so far on this line
        self.run_char = ""       # pending run of ` or ~ (may continue in the next chunk)
        self.run_len = 0
        self.run_bol = False
        self.fence: tuple[str, int] | None = None
        self.fence_line = False  # still on the opening line (info string) of the open fence
        self.closing = False     # a closing run was seen at line start; the fence closes at end of line
        self.span = 0            # backtick length of the open inline span; 0 = none
        self.quotes = 0          # blockquote markers (>) that start this line
        self.fence_quotes = 0    # the same for the opening line of the open fence
        self.col = 0             # column reached in this line's leading markers and whitespace
        self.base = 0            # column where the content of the innermost blockquote starts
        self.quote_gap = False   # just after a >, whose one following space belongs to the marker
        self.mark = 0            # list marker being read: digits so far, -1 = complete; 0 = none
        self.item = 0            # column after this line's last list marker, from base; 0 = none
        self.fence_item = 0      # content column of the list item opened on the fence's own line; 0 = none
        self.fence_indent = 0    # column a closing fence's indentation is measured from
        self.escape = False      # a backslash outside code escapes the next character

    def _span_run(self, n: int) -> None:
        if not self.span:
            self.span = n
        elif self.span == n:
            self.span = 0

    def _leave_container(self) -> None:
        """At the first other character of a line: a fence ends with the blockquote or list item that holds it."""
        if self.bol and self.fence and (self.quotes < self.fence_quotes or self.col - self.base < self.fence_item):
            self.fence = None

    def _end_run(self) -> None:
        c, n, at_bol = self.run_char, self.run_len, self.run_bol
        self.run_char, self.run_len = "", 0
        if self.fence:
            fc, fl = self.fence
            if self.fence_line:
                if fc == "`" and c == "`":
                    self.fence, self.fence_line, self.span = None, False, fl
                    self._span_run(n)
            elif at_bol and c == fc and n >= fl:
                self.closing = True
        elif at_bol and n >= 3:
            self.fence, self.fence_line, self.span = (c, n), True, 0
            self.fence_quotes = self.quotes
            indent = self.col - self.base
            self.fence_item = indent if self.item else 0
            # Four or more columns without a marker: the fence sits in a list item opened on an earlier line.
            self.fence_indent = indent if self.item or indent >= 4 else 0
        elif c == "`":
            self._span_run(n)

    def feed(self, text: str) -> None:
        i, size = 0, len(text)
        while i < size:
            ch = text[i]
            if self.run_char:
                if ch == self.run_char:
                    j = i + 1
                    while j < size and text[j] == ch:
                        j += 1
                    self.run_len += j - i
                    i = j
                    continue
                self._end_run()
            if self.escape:
                self.escape = False
                if ch != "\n":
                    i += 1
                    continue
            if self.mark:
                if self.mark > 0 and (ch in ".)" or (ch in "0123456789" and self.mark < 9)):
                    self.mark = -1 if ch in ".)" else self.mark + 1
                    self.col += 1
                    i += 1
                    continue
                if self.mark < 0 and ch in " \t":
                    self.item = self.col - self.base
                else:
                    self.bol = False  # ordinary text after all
                self.mark = 0
            if ch not in " \t\r\n" and not (ch == ">" and self.quotes < self.fence_quotes):
                self._leave_container()
            if ch == "\n":
                if self.closing or (self.bol and self.quotes < self.fence_quotes):
                    self.fence = None
                if self.bol and not self.fence and not self.item:
                    self.span = 0  # blank line
                self.closing = self.fence_line = self.quote_gap = False
                self.bol = True
                self.quotes = self.col = self.base = self.item = 0
                i += 1
            elif ch == ">" and self.bol and (not self.fence or self.quotes < self.fence_quotes):
                self.quotes += 1
                self.col += 1
                self.base, self.item, self.quote_gap = self.col, 0, True
                i += 1
            elif self.bol and not self.fence and ch in "-*+0123456789":
                self.mark = 1 if ch in "0123456789" else -1
                self.col += 1
                self.quote_gap = False
                i += 1
            elif ch in "`~":
                self.closing = False
                indent = self.col - self.base - (self.fence_indent if self.fence else self.item)
                # Under four columns of indentation closes a fence; up to four may follow a list marker.
                self.run_char, self.run_len = ch, 1
                self.run_bol = self.bol and (indent < 4 if self.fence else not self.item or indent <= 4)
                self.bol = False
                i += 1
            elif ch in " \t\r":
                if self.bol and ch != "\r":
                    self.col += 4 - self.col % 4 if ch == "\t" else 1
                    self.base += self.quote_gap
                    self.quote_gap = False
                i += 1
            else:
                self.bol = self.closing = False
                if ch == "\\" and not self.fence and not self.span:
                    self.escape = True
                    i += 1
                    continue
                match = _MD_SPECIAL.search(text, i + 1)
                i = match.start() if match else size

    def in_code(self) -> bool:
        """Whether the next (non-backtick, non-tilde) character lands inside a code span or fence."""
        if self.run_char:
            self._end_run()
        if self.mark:
            self.mark, self.bol = 0, False
        self._leave_container()
        self.escape = False
        return self.fence is not None or self.span > 0


class ToolCallParser:
    """Incremental framing shared by both HTTP response modes. Invalid frames round-trip as text.

    chatml_qwen also accepts a bare <function=name>...</function> block outside
    <tool_call> markers. Such a block is a call only when it is not inside a
    Markdown code span or fence, names a declared tool (when the tool list is
    known), is followed by arguments or </function>, and decodes completely.
    The name and the start of the arguments are checked as soon as they arrive,
    so an opener that fails either is released as text at once and never
    swallows a later call. An empty marker pair immediately before a bare
    function is framing only if that function actually decodes and is allowed.
    A stray </tool_call> that follows a decoded call,
    separated only by whitespace, is dropped as markup. Inside a name-tag
    <tool_call>, a </tool_call> met while a <parameter=...> value is still open
    is taken as value text when that value later closes (</parameter> or
    </function>) before another call opens;
    otherwise that </tool_call> was the close (at the natural end of the
    turn, or when the next <tool_call> shows up), and the text after it is
    parsed again.

    mistral_deepseek accepts both [TOOL_CALLS][{"name": ..., "arguments": ...}] and the
    Mistral v15 [TOOL_CALLS]name[ARGS]{...}. What follows the marker selects the form; a
    head that is neither is released as text at once and the rest is scanned again. Any
    frame, DeepSeek ones included, inside a Markdown code span or fence is an example and
    stays text. After [ARGS], a JSON array or a "..." or '...' string is released whole,
    so a marker inside it never opens a call; an object still open at an unquoted
    [TOOL_CALLS] is released up to that marker.
    """

    def __init__(self, dialect: str, template: str = "", tools: list | None = None, *,
                 parallel_tool_calls: bool = True, strict_required: bool = False):
        self.dialect = dialect
        self.parallel_tool_calls = parallel_tool_calls
        self.strict_required = bool(strict_required)
        self.count = 0
        self.rejected = 0
        self.filtered = 0
        self.missing_required_calls = 0
        self.missing_required_details: list[dict[str, Any]] = []
        self.frames = {}
        if dialect == "generic_json":
            self.frames = {"{": "", "[": ""}
        elif dialect in _TOOL_FRAMES:
            self.frames = dict([tool_markers(dialect, template)])
        if dialect == "muse_atem":
            self.frames.update([_ATEM_INVOKE])
            if tools is not None:
                tools = _muse_call_tools(tools)
        if dialect == "mistral_deepseek":
            self.frames.update([_TOOL_FRAMES[dialect], _DEEPSEEK_FRAME, _DEEPSEEK_GROUP])
        if dialect == "gemma4":
            self.frames.update([_TOOL_FRAMES[dialect], ("<|tool_call|>", "<|tool_call|>"), ("<|call>", "<call|>")])
        self.stray_close = ""
        self.markdown: MarkdownCodeTracker | None = None
        if dialect == "chatml_qwen":
            self.frames.update([_BARE_FUNCTION])
            self.stray_close = _TOOL_FRAMES[dialect][1]
        if dialect in ("chatml_qwen", "mistral_deepseek"):
            self.markdown = MarkdownCodeTracker()
        self.starts = [*self.frames, *filter(None, [self.stray_close])]
        # The selected schemas also define the allowed names for every dialect.
        # Standalone parsing without a tool list has no name restriction.
        self.restrict_names = tools is not None
        self.schemas: dict[str, dict] = {}
        self.required: dict[str, tuple[str, ...]] = {}
        for tool in tools or []:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                params = fn.get("parameters")
                props = params.get("properties") if isinstance(params, dict) else None
                self.schemas[fn["name"]] = props if isinstance(props, dict) else {}
                req_fields = params.get("required") if isinstance(params, dict) else None
                if isinstance(req_fields, list):
                    self.required[fn["name"]] = tuple(
                        str(k) for k in req_fields if isinstance(k, str) and k
                    )
                else:
                    self.required[fn["name"]] = ()
        # None before the first decoded call; afterwards True while only whitespace followed it.
        self.after_call: bool | None = None
        self.empty_marker = ""
        self.qwen_tag = ""
        self.pending = ""
        self.start = ""
        self.bare = ""         # bare <function= frame phase: "name", "args" or "body"
        # [TOOL_CALLS] frame phase: "name", "args", the bracket pair of the v15 value being scanned, or "" for the
        # older JSON form.
        self.mistral = ""
        self.deferred = None   # index in parts of an ambiguous </tool_call>
        self.dsml_deferred: int | None = None  # earliest deferred </｜DSML｜ calls> index in parts
        self.dsml_await_boundary = False
        self.dsml_deferred_chars = 0
        self.parameter_scan = 0  # skip text through the last resolved parameter boundary
        self.parts = []
        self.depth = 0
        self.quoted = self.escaped = False
        self.json_frame = None

    @staticmethod
    def _suffix(text: str, markers) -> int:
        """Length of longest proper marker prefix at the end of text."""
        size = 0
        for marker in markers:
            for n in range(min(len(text), len(marker) - 1), size, -1):
                if text.endswith(marker[:n]):
                    size = n
                    break
        return size

    def _content(self, text: str, markup: str | None = None) -> dict:
        """Emit text. markup, when given, is what the Markdown tracker sees in its place."""
        if self.empty_marker:
            self.rejected += 1
            text = self.empty_marker + text
            self.empty_marker = ""
        if self.markdown is not None:
            self.markdown.feed(text if markup is None else markup)
        if self.after_call and text and not text.isspace():
            self.after_call = False
        return {"content": text}

    def warning(self) -> str | None:
        if self.rejected:
            return f"{self.rejected} tool-call frame(s) could not be decoded and were returned as text"
        if self.filtered:
            return f"{self.filtered} tool call(s) excluded by tools or tool_choice"
        return None

    def _json_end(self, text: str, opens: str = "[{", closes: str = "]}") -> int | None:
        """Find the end of one untagged JSON value across arbitrary chunks. Only opens/closes count as nesting.

        A Mistral frame may be a malformed Python-style dict. Its '...' strings are skipped too, so that a bracket
        or marker inside one never ends the frame; decoding then rejects the frame whole.
        """
        for index, ch in enumerate(text):
            if self.quoted:
                if self.escaped:
                    self.escaped = False
                elif ch == "\\":
                    self.escaped = True
                elif ch == self.quoted:
                    self.quoted = False
                    if not self.depth:
                        return index + 1  # a bare string
            elif ch == '"' or (ch == "'" and (self.depth or ch in opens) and self.dialect == "mistral_deepseek"):
                self.quoted = ch  # the character that ends the string
            elif ch in opens:
                self.depth += 1
            elif ch in closes:
                self.depth -= 1
                if self.depth <= 0:
                    return index + 1
            elif not self.depth and not ch.isspace():
                return index + 1  # malformed opening, release immediately
        return None

    def _inside_string(self, fragment: str) -> bool:
        # A closing marker inside a JSON string is argument data. In a Qwen
        # group, JSON can also begin after a name tag or a complete XML call.
        qwen = self.dialect == "chatml_qwen"
        if not qwen and self.json_frame is None:
            first = fragment.lstrip()
            if not first:
                return False
            self.json_frame = first[0] in "{["
        if not qwen and not self.json_frame:
            return False
        for char in fragment:
            if qwen and self.depth == 0:
                if char == "<":
                    self.qwen_tag = "<"
                    continue
                if self.qwen_tag:
                    # Remember only the tag prefix across chunks. Never interpret
                    # quotes or braces in a raw XML parameter as JSON framing.
                    if char == ">":
                        can_start = self.qwen_tag == "</function" or (
                            self.json_frame is not False and self.qwen_tag in ("<function=", "<tool_call"))
                        self.json_frame = None if can_start else False
                        self.qwen_tag = ""
                    elif len(self.qwen_tag) < len("<function="):
                        self.qwen_tag += char
                    continue
                if self.json_frame is False or char.isspace():
                    continue
                self.json_frame = char in "{["
                if not self.json_frame:
                    continue
            if self.escaped:
                self.escaped = False
            elif self.quoted and char == "\\":
                self.escaped = True
            elif char == '"':
                self.quoted = not self.quoted
            elif qwen and not self.quoted:
                if char in "{[":
                    self.depth += 1
                elif char in "}]":
                    self.depth -= 1
        return self.quoted

    @staticmethod
    def _open_parameter(body: str) -> bool:
        """True when a name-tag body ends inside a <parameter=...> value (no </parameter> or </function> since)."""
        last = None
        for last in _XML_PARAMETER.finditer(body):
            pass
        if last is None:
            return False
        return max(body.rfind("</parameter>"), body.rfind("</function>")) < last.start()

    @staticmethod
    def _parts_end_with_stripped(parts: list[str], extra: str, suffix: str) -> bool:
        """O(len(suffix)) check for whether (''.join(parts) + extra).rstrip().endswith(suffix)."""
        need = len(suffix)
        tail_chunks: list[str] = []
        collected = 0
        skipping_ws = True
        for chunk in [extra, *reversed(parts)]:
            if not chunk:
                continue
            if skipping_ws:
                stripped = chunk.rstrip()
                if not stripped:
                    continue
                skipping_ws = False
                chunk = stripped
            take = min(len(chunk), need - collected)
            tail_chunks.append(chunk[len(chunk) - take:])
            collected += take
            if collected >= need:
                break
        if collected < need:
            return False
        return "".join(reversed(tail_chunks)) == suffix

    def _decode(self, prefix: str, body: str, end: str, closed: bool) -> list[dict]:
        if self.dialect == "muse_atem" and prefix == _ATEM_INVOKE[0]:
            body = prefix + body + end
        if self.dialect == "generic_json":
            return _tool_call_functions(self.dialect, prefix + body)
        if self.dialect == "chatml_qwen" and prefix == _BARE_FUNCTION[0]:
            if not _BARE_FUNCTION_NAME.match(body):
                raise ValueError("invalid bare function name")
            return _tool_call_functions(self.dialect, prefix + body + end, self.schemas, True)
        return _tool_call_functions(self.dialect, body, self.schemas, closed,
                                    allow_mistral_v15=prefix == _TOOL_FRAMES["mistral_deepseek"][0])

    def _complete(self, end: str, closed: bool = True) -> list[dict]:
        prefix = self.start
        body = "".join(self.parts)
        # The ```json fence of a DeepSeek frame and the strings of a JSON one are frame data: returned as text,
        # they must not open Markdown code that hides a later call.
        markup = prefix if self.dialect == "mistral_deepseek" and not self.mistral else None
        self.start = self.bare = self.mistral = ""
        self.deferred = None
        self.dsml_deferred = None
        self.dsml_await_boundary = False
        self.dsml_deferred_chars = 0
        self.parts.clear()
        if (self.dialect == "chatml_qwen" and prefix == "<tool_call>" and closed
                and len(body) <= _BARE_ARGS_SPACE_LIMIT and not body.strip()):
            self.empty_marker = prefix + body + end
            return []
        try:
            functions = self._decode(prefix, body, end, closed)
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            if prefix != _BARE_FUNCTION[0] or self.dialect != "chatml_qwen":
                self.rejected += 1
            if self.dialect == "inkling2" and prefix == _TOOL_FRAMES["inkling2"][0]:
                # Drop trailing malformed/placeholder invoke wrappers once a valid call already decoded;
                # otherwise fall back to the raw body without leaking <|content_invoke_tool_json|> / <|end_message|>.
                if self.count > 0:
                    return []
                return [self._content(body)] if body else []
            return [self._content(prefix + body + end, markup)]
        if self.restrict_names:
            selected = [fn for fn in functions if fn["name"] in self.schemas]
            self.filtered += len(functions) - len(selected)
            if not selected:
                if self.dialect == "inkling2" and prefix == _TOOL_FRAMES["inkling2"][0]:
                    return [] if self.count > 0 else ([self._content(body)] if body else [])
                return [self._content(prefix + body + end, markup)]
            functions = selected
        checked_missing: list[dict[str, Any]] = []
        for fn in functions:
            req_keys = self.required.get(fn["name"], ())
            if req_keys:
                try:
                    parsed_args = json.loads(fn["arguments"])
                except ValueError:
                    parsed_args = {}
                if isinstance(parsed_args, dict):
                    missing = tuple(k for k in req_keys if k not in parsed_args)
                    if missing:
                        checked_missing.append({"name": fn["name"], "missing": missing})
        if checked_missing:
            self.missing_required_calls += len(checked_missing)
            self.missing_required_details.extend(checked_missing)
            if self.strict_required:
                self.rejected += 1
                if self.dialect == "inkling2" and prefix == _TOOL_FRAMES["inkling2"][0]:
                    return [self._content(body)] if body else []
                return [self._content(prefix + body + end, markup)]
        self.empty_marker = ""
        self.after_call = True
        # Apply the limit across frames, before assigning IDs or emitting any SSE delta.
        if not self.parallel_tool_calls:
            if self.count:
                return []
            functions = functions[:1]
        calls = []
        for fn in functions:
            calls.append({"index": self.count, "id": "call_" + uuid.uuid4().hex,
                          "type": "function", "function": fn})
            self.count += 1
        return [{"tool_calls": calls}]

    def _release_bare(self, text: str) -> dict:
        """A bare <function= opener that is not a call: return what was held as text."""
        held = self.start + "".join(self.parts) + text
        self.start = self.bare = ""
        self.parts.clear()
        return self._content(held)

    def _mistral_head(self, text: str) -> tuple[str | None, list[dict]]:
        """Judge what follows [TOOL_CALLS]: (text still to process or None to wait for more, events)."""
        marker = self.start
        if self.mistral == "name":
            text = "".join(self.parts) + text
            self.parts.clear()
            lead = _skip_space(text, 0)
            again = text.startswith(marker, lead)
            if lead < len(text) and not again and marker.startswith(text[lead:]):
                self.parts.append(text)
                return None, []
            if lead < len(text) and text[lead] in "{[" and not again:
                self.mistral = ""  # the JSON form
                return text, []
            stop = _BARE_NAME_CHARS.match(text, lead).end()
            if lead <= _BARE_ARGS_SPACE_LIMIT and stop - lead <= _BARE_NAME_LIMIT:
                if stop > lead and text.startswith(_MISTRAL_ARGS, stop):
                    stop += len(_MISTRAL_ARGS)
                    self.parts.append(text[:stop])
                    self.mistral = "args"
                    return text[stop:], []
                if stop == len(text) or (stop > lead and _MISTRAL_ARGS.startswith(text[stop:])):
                    self.parts.append(text)
                    return None, []
        else:
            first = _skip_space(text, 0)
            if first == len(text) or marker.startswith(text[first:]) and text[first:] != marker:
                self.parts.append(text[:first])
                self.pending = text[first:]
                return None, []
            pair = {"{": "{}", "[": "[]", '"': '""', "'": "''"}.get(text[first])
            if pair and not text.startswith(marker, first):
                self.mistral = pair
                return text, []
        # Neither form: return the held text and rescan what follows it for a later call.
        self.mistral = ""
        self.rejected += 1
        return text, [self._release_bare("")]

    def _mistral_value(self, text: str) -> tuple[str | None, list[dict]]:
        """Scan the JSON value after [ARGS]; returns as _mistral_head does."""
        marker, pair = self.start, self.mistral
        cut = len(text)
        if pair == "{}":  # only an object is a call, and only its frame can end early
            cut = text.find(marker)
            if cut < 0:
                cut = len(text) - self._suffix(text, (marker,))
        end = self._json_end(text[:cut], *pair)
        if end is not None:
            self.parts.append(text[:end])
            if pair == "{}":
                return text[end:], self._complete("")
        else:
            self.parts.append(text[:cut])
            piece = text[cut:cut + len(marker)]
            if not piece:
                return None, []
            if self.quoted:
                # Argument text: inside a JSON string, or a '...' string of a Python-style dict.
                self._json_end(piece, *pair)
                self.parts.append(piece)
                return text[cut + len(piece):], []
            if piece != marker:
                self.pending = piece
                return None, []
            end = cut
        self.mistral = ""
        self.rejected += 1
        return text[end:], [self._release_bare("")]

    def feed(self, text: str) -> list[dict]:
        text, self.pending = self.pending + text, ""
        events = []
        while text:
            if not self.start:
                if self.empty_marker:
                    # Hold only a bounded gap and partial opener. If the bare
                    # call fails, _content restores the pair and gap verbatim.
                    gap = _skip_space(text, 0)
                    opener = _BARE_FUNCTION[0]
                    if len(self.empty_marker) + gap <= _BARE_ARGS_SPACE_LIMIT:
                        self.empty_marker += text[:gap]
                        text = text[gap:]
                        if len(text) < len(opener) and opener.startswith(text):
                            self.pending = text
                            break
                    if not text.startswith(opener):
                        events.append(self._content(""))
                matches = [(text.find(m), m) for m in self.starts]
                pos, start = min(((i, m) for i, m in matches if i >= 0), default=(-1, ""))
                if pos < 0:
                    keep = self._suffix(text, self.starts)
                    if len(text) > keep:
                        events.append(self._content(text[:len(text) - keep]))
                    self.pending = text[len(text) - keep:]
                    break
                if pos:
                    events.append(self._content(text[:pos]))
                text = text[pos + len(start):]
                if start == self.stray_close:
                    if not self.after_call:
                        events.append(self._content(start))
                    continue
                if self.markdown is not None and self.markdown.in_code():
                    events.append(self._content(start))
                    continue
                if self.dialect == "chatml_qwen" and start == _BARE_FUNCTION[0]:
                    self.bare = "name"
                if self.dialect == "mistral_deepseek" and start == _TOOL_FRAMES["mistral_deepseek"][0]:
                    self.mistral = "name"
                self.start = start
                self.depth = int(self.dialect == "generic_json")
                self.quoted = self.escaped = False
                self.json_frame = None
                self.qwen_tag = ""
                self.deferred = None
                self.dsml_deferred = None
                self.dsml_await_boundary = False
                self.dsml_deferred_chars = 0
                self.parameter_scan = 0
                continue
            if self.bare == "name":
                # Judge the name as soon as its terminator arrives; parts holds at most the name so far.
                text = "".join(self.parts) + text
                self.parts.clear()
                size = _BARE_NAME_CHARS.match(text).end()
                if size == len(text) and size <= _BARE_NAME_LIMIT:
                    self.parts.append(text)
                    break
                name = text[:size]
                if (0 < size <= _BARE_NAME_LIMIT and text[size:size + 1] == ">"
                        and (not self.restrict_names or name in self.schemas)):
                    self.parts.append(text[:size + 1])
                    self.bare = "args"
                    text = text[size + 1:]
                    continue
                size += size < len(text) and text[size] == ">"  # an undeclared <function=NAME> is text in full
                events.append(self._release_bare(text[:size]))
                text = text[size:]
                continue
            if self.bare == "args":
                # The head must be followed by arguments or </function>; otherwise it is text.
                text = "".join(self.parts[1:]) + text
                del self.parts[1:]
                rest = text.lstrip()
                if len(text) - len(rest) > _BARE_ARGS_SPACE_LIMIT:
                    events.append(self._release_bare(""))
                    continue
                if not rest and len(text) <= _BARE_ARGS_SPACE_LIMIT:
                    self.parts.append(text)
                    break
                if rest.startswith(_BARE_ARGS_STARTS):
                    self.bare = "body"
                    continue
                if rest and any(s.startswith(rest) for s in _BARE_ARGS_STARTS):
                    self.parts.append(text)
                    break
                events.append(self._release_bare(""))
                continue  # rescan what followed the head
            if self.mistral:
                head = self.mistral in ("name", "args")
                rest, released = self._mistral_head(text) if head else self._mistral_value(text)
                events.extend(released)
                if rest is None:
                    break
                text = rest
                continue
            if self.dialect == "muse_atem" and self.start == _ATEM_INVOKE[0] and not self.parts and text:
                if not text[0].isspace():
                    start = self.start
                    self.start = ""
                    events.append(self._content(start))
                    continue
            end = self.frames[self.start]
            if self.deferred is not None:
                # The preceding </tool_call> could be either data or an implicit parameter
                # close. Inspect only new text until an inner closer or a new frame decides.
                boundary = _PARAMETER_BOUNDARY.search(text)
                if boundary is None:
                    keep = self._suffix(text, _PARAMETER_BOUNDARIES)
                    self.parts.append(text[:len(text) - keep])
                    self.pending = text[len(text) - keep:]
                    break
                if boundary[0] in ("<tool_call>", "<function="):
                    tail = "".join(self.parts[self.deferred + 1:])
                    del self.parts[self.deferred:]
                    events.extend(self._complete(end))
                    text = tail + text
                    continue
                self.parts.append(text[:boundary.end()])
                self.parameter_scan = len(self.parts)
                self.deferred = None
                text = text[boundary.end():]
                continue
            if self.dsml_await_boundary and self.dsml_deferred is not None:
                # A preceding </｜DSML｜ calls> may be literal text inside a parameter or the end of a
                # malformed/nested frame. Inspect only new text until an inner closer or a new calls opener decides.
                boundary = _DSML_DEFER_BOUNDARY.search(text)
                if boundary is None:
                    keep = self._suffix(text, _DSML_DEFER_BOUNDARIES)
                    frag = text[:len(text) - keep]
                    self.parts.append(frag)
                    self.dsml_deferred_chars += len(frag)
                    self.pending = text[len(text) - keep:]
                    if self.dsml_deferred_chars > _DSML_MAX_DEFERRED_CHARS:
                        tail = "".join(self.parts[self.dsml_deferred + 1:]) + self.pending
                        del self.parts[self.dsml_deferred:]
                        self.pending = ""
                        events.extend(self._complete(end))
                        text = tail
                        continue
                    break
                if boundary[0] == _DSML_CALLS[0]:
                    tail = "".join(self.parts[self.dsml_deferred + 1:])
                    del self.parts[self.dsml_deferred:]
                    events.extend(self._complete(end))
                    text = tail + text
                    continue
                frag = text[:boundary.end()]
                self.parts.append(frag)
                self.dsml_deferred_chars += len(frag)
                self.dsml_await_boundary = False
                text = text[boundary.end():]
                continue
            if end:
                close_markers = (
                    ("<|tool_call|>", "<tool_call|>")
                    if self.dialect == "gemma4" and self.start in ("<|tool_call|>", "<|tool_call>")
                    else (end,)
                )
                pos, matched_end = min(
                    ((i, m) for m in close_markers if (i := text.find(m)) >= 0),
                    default=(-1, end),
                )
                if pos < 0:
                    keep = self._suffix(text, close_markers)
                    fragment = text[:len(text) - keep]
                    self._inside_string(fragment)
                    self.parts.append(fragment)
                    if self.dsml_deferred is not None:
                        self.dsml_deferred_chars += len(fragment)
                        if self.dsml_deferred_chars > _DSML_MAX_DEFERRED_CHARS:
                            tail = "".join(self.parts[self.dsml_deferred + 1:]) + text[len(text) - keep:]
                            del self.parts[self.dsml_deferred:]
                            events.extend(self._complete(end))
                            text = tail
                            continue
                    self.pending = text[len(text) - keep:]
                    break
                end = matched_end
                if self._inside_string(text[:pos]):
                    self.parts.append(text[:pos + len(end)])
                    text = text[pos + len(end):]
                    continue
                if self.dialect == "deepseek_dsml" and self.start == _DSML_CALLS[0]:
                    duplicate_err = False
                    valid_now = False
                    body_len = sum(map(len, self.parts)) + pos
                    if self._parts_end_with_stripped(self.parts, text[:pos], _DSML_INVOKE[1]):
                        candidate = "".join(self.parts) + text[:pos]
                        nested_open = candidate.count(_DSML_CALLS[0]) > candidate.count(_DSML_CALLS[1])
                        if not nested_open:
                            stripped = candidate.strip()
                            try:
                                _dsml_calls(stripped, self.schemas)
                                valid_now = True
                            except _DsmlDuplicateParameterError:
                                duplicate_err = True
                            except ValueError:
                                pass
                    if not valid_now and not duplicate_err and body_len <= _DSML_MAX_DEFERRED_CHARS:
                        self.parts.append(text[:pos])
                        if self.dsml_deferred is None:
                            self.dsml_deferred = len(self.parts)
                        self.parts.append(end)
                        self.dsml_await_boundary = True
                        self.dsml_deferred_chars = 0
                        text = text[pos + len(end):]
                        continue
                if self.dialect == "chatml_qwen" and self.start == _TOOL_FRAMES["chatml_qwen"][0] \
                        and not self.json_frame:
                    body = "".join(self.parts[self.parameter_scan:]) + text[:pos]
                    if self._open_parameter(body):
                        self.parts.append(text[:pos])
                        self.deferred = len(self.parts)
                        self.parts.append(end)
                        text = text[pos + len(end):]
                        continue
            else:
                pos = self._json_end(text)
                if pos is None:
                    self.parts.append(text)
                    break
            self.parts.append(text[:pos])
            events.extend(self._complete(end))
            text = text[pos + len(end):]
        return events

    def finish(self, finish_reason: str | None = None) -> list[dict]:
        """Flush at end of generation.

        A chatml_qwen <tool_call> or deepseek_dsml <｜DSML｜ calls> left open when
        the model stopped on its own (not on the length limit) is decoded if its
        body is complete: every function/invoke and parameter block explicitly
        closed. An ambiguous </tool_call>
        still awaiting an inner closer ends the frame, and the following text is
        parsed again. Anything else is returned as text.
        """
        events = []
        while self.dialect == "deepseek_dsml" and self.start == _DSML_CALLS[0]:
            if self.dsml_deferred is None:
                if finish_reason != "length":
                    # A natural stop right after the last </｜DSML｜ invoke>: decode only when every block closed.
                    self.parts.append(self.pending)
                    self.pending = ""
                    events.extend(self._complete("", closed=False))
                    return events
                break
            if finish_reason != "length":
                full_body = "".join(self.parts) + self.pending
                if _dsml_body_valid(full_body, self.schemas):
                    self.parts.append(self.pending)
                    self.pending = ""
                    events.extend(self._complete("", closed=False))
                    return events
            dsml_close = _DSML_CALLS[1]
            tail = "".join(self.parts[self.dsml_deferred + 1:]) + self.pending
            del self.parts[self.dsml_deferred:]
            self.pending = ""
            events.extend(self._complete(dsml_close))
            events.extend(self.feed(tail))
        close = _TOOL_FRAMES["chatml_qwen"][1]
        while (self.dialect == "chatml_qwen" and self.start == _TOOL_FRAMES["chatml_qwen"][0]
               and finish_reason != "length"):
            if self.deferred is None:
                self.parts.append(self.pending)
                self.pending = ""
                events.extend(self._complete("", closed=False))
                return events
            tail = "".join(self.parts[self.deferred + 1:]) + self.pending
            del self.parts[self.deferred:]
            self.pending = ""
            events.extend(self._complete(close))
            events.extend(self.feed(tail))
        if self.dialect == "inkling2" and self.start == _TOOL_FRAMES["inkling2"][0]:
            if finish_reason != "length":
                self.parts.append(self.pending)
                self.pending = ""
                events.extend(self._complete("", closed=False))
                return events
            # Length-truncated Inkling invoke: never leak raw <|content_invoke_tool_json|> control token.
            tail = "".join(self.parts) + self.pending
            self.parts.clear()
            self.pending = self.start = self.bare = ""
            if tail and self.count == 0:
                events.append(self._content(tail))
            return events
        tail = self.start + "".join(self.parts) + self.pending
        self.parts.clear()
        self.pending = self.start = self.bare = self.mistral = ""
        self.deferred = None
        self.dsml_deferred = None
        self.dsml_await_boundary = False
        self.dsml_deferred_chars = 0
        if tail or self.empty_marker:
            events.append(self._content(tail))
        return events


class Utf8StreamDecoder:
    """Incremental UTF-8 byte-stream decoder (cleanly buffers split multi-byte chars across tokens)."""

    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._clean = True

    def is_clean(self) -> bool:
        return self._clean

    def push(self, raw: bytes) -> str:
        if not raw:
            return ""
        out = self._dec.decode(raw, final=False)
        self._clean = not self._dec.getstate()[0]
        return out

    def flush(self) -> str:
        self._clean = True
        return self._dec.decode(b"", final=True)


class _ReasoningTokenCounter:
    """Count the tokens that belong to returned reasoning, tags included, from the raw piece of every token.

    It runs its own splitter, so text that a stop string holds back or joins does not change the count.
    """

    def __init__(self, splitter: Any) -> None:
        self.count = 0
        self._opener_tokens = 0  # uncounted tokens of an opening tag the splitter still holds
        self._splitter = splitter
        self._utf8 = Utf8StreamDecoder()

    def _inside(self) -> bool:
        sp = self._splitter
        inside = sp.in_think if isinstance(sp, ThinkStreamSplitter) else getattr(sp, "kind", None) == "think"
        return inside and not sp.suppress_thinking

    def add(self, piece: bytes) -> None:
        was_inside = self._inside()
        held = getattr(self._splitter, "_lead_buf", "").lstrip()
        text = self._utf8.push(piece)
        reasoning, _ = self._splitter.push(text)
        counted = bool(was_inside or self._inside() or reasoning)
        if counted and held and (held + text).startswith(self._splitter._open_tag or "\0"):
            self.count += self._opener_tokens
        self.count += counted
        now = getattr(self._splitter, "_lead_buf", "").lstrip()
        if not held or now != held + text:
            self._opener_tokens = 0  # no tag, or another one, is held now
        self._opener_tokens += bool(now) and not counted


class _StopStrings:
    """Hold a possible stop prefix until the following token resolves it."""

    def __init__(self, stops: list[str]) -> None:
        self.stops: list[tuple[bytes, str | None]] = [(s.encode("utf-8"), s) for s in stops]
        self.pending = b""
        self.matched = False
        self.stop_sequence: str | None = None

    def add_delimiter(self, text: str) -> None:
        # Template delimiters end the turn without reporting a client stop sequence.
        self.stops.append((text.encode("utf-8"), None))

    def push(self, piece: bytes) -> bytes:
        data = self.pending + piece
        keep_from = len(data)
        for stop, sequence in self.stops:
            pos = data.find(stop)
            if 0 <= pos < keep_from:
                keep_from = pos
                self.matched = True
                self.stop_sequence = sequence
        if self.matched:
            self.pending = b""
            return data[:keep_from]

        for stop, _ in self.stops:
            # Only a proper prefix at the end can complete in a later token.
            start = max(0, len(data) - len(stop) + 1)
            pos = data.find(stop[:1], start, keep_from)
            while pos >= 0:
                if stop.startswith(data[pos:]):
                    keep_from = pos
                    break
                pos = data.find(stop[:1], pos + 1, keep_from)
        self.pending = data[keep_from:]
        return data[:keep_from]


def _strip_leading_close_think(text: str) -> str:
    """Strip a stray leading </think> emitted after a prompt that already closed thinking."""
    stripped = text.lstrip()
    if stripped.startswith("</think>"):
        return stripped[len("</think>"):].lstrip("\n")
    return text


class ThinkStreamSplitter:
    """Splits streaming assistant output around </think> into (reasoning_content, content) deltas.

    end_tag replaces </think>. With open_tag, a thinking block may also open as the first non-space text of the
    output or after an earlier block. suppress_thinking drops the reasoning instead of returning it.
    """

    def __init__(self, in_think: bool, *, strip_leading_close: bool = False, open_tag: str | None = None,
                 end_tag: str = "</think>", suppress_thinking: bool = False) -> None:
        self.in_think = in_think
        self.suppress_thinking = suppress_thinking
        self._buf = ""
        self._open_tag = open_tag
        self._end_tag = end_tag
        self._trim_answer_start = False
        self._strip_close = strip_leading_close
        self._leading_close = strip_leading_close and not in_think
        self._leading_open = open_tag is not None and not in_think
        self._lead_buf = ""

    def can_emit_plain_piece(self) -> bool:
        return not (self.in_think or self._trim_answer_start or self._leading_close or self._leading_open)

    def _answer(self, text: str) -> str:
        if self._trim_answer_start:
            text = text.lstrip("\n")
            if text:
                self._trim_answer_start = False
        return text

    def _consume_leading(self, chunk: str, answer: list[str]) -> str:
        """Hold leading whitespace and a possible tag until a stray close, an opener or answer text decides.

        Returns the text that follows a tag. Whitespace beyond a bound joins answer while the tag is awaited.
        """
        buf = self._lead_buf + chunk
        self._lead_buf = ""
        rest = buf.lstrip()  # any Unicode whitespace
        excess = len(buf) - len(rest) - _BARE_ARGS_SPACE_LIMIT
        if self._leading_open and excess > 0:
            answer.append(self._answer(buf[:excess]))
            buf = buf[excess:]
        if self._leading_close and rest.startswith(self._end_tag):
            self._leading_close = self._leading_open  # an opener or another stray close may still follow
            self._trim_answer_start = True
            return rest[len(self._end_tag):]
        if self._leading_open and rest.startswith(self._open_tag):
            self._leading_close = self._leading_open = self._trim_answer_start = False
            self.in_think = True
            return rest[len(self._open_tag):]
        if rest:
            waiting = ((self._leading_close and self._end_tag.startswith(rest))
                       or (self._leading_open and self._open_tag.startswith(rest)))
        else:
            waiting = self._leading_open or len(buf) < 16
        if waiting:
            self._lead_buf = buf
        else:
            self._leading_close = self._leading_open = False
            answer.append(self._answer(buf))
        return ""

    def push(self, chunk: str) -> tuple[str, str]:
        reasoning: list[str] = []
        answer: list[str] = []
        while chunk:
            if self.in_think:
                thought, closed, chunk = (self._buf + chunk).partition(self._end_tag)
                self._buf = ""
                if closed:
                    self.in_think = False
                    # Match the non-streaming split even when the separator spans tokens.
                    self._trim_answer_start = True
                    self._leading_open = self._open_tag is not None  # another block may follow
                    self._leading_close = self._leading_open and self._strip_close
                else:
                    # Keep up to len(end_tag) - 1 trailing chars in case the tag spans two tokens
                    keep = len(self._end_tag) - 1
                    thought, self._buf = thought[:-keep], thought[-keep:]
                if not self.suppress_thinking:
                    reasoning.append(thought)
            elif self._leading_close or self._leading_open:
                chunk = self._consume_leading(chunk, answer)
            else:
                answer.append(self._answer(chunk))
                break
        return "".join(reasoning), "".join(answer)

    def flush(self) -> tuple[str, str]:
        if self._lead_buf:
            rem = self._lead_buf
            self._lead_buf = ""
            self._leading_close = self._leading_open = False
            return "", self._answer(rem)
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        if self.in_think:
            return "" if self.suppress_thinking else rem, ""
        return "", rem


NEMOCHONK_MARKERS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", _MISTRAL_ARGS)


def _make_nemochonk_splitter(started_in_think: bool, suppress_thinking: bool = False) -> ThinkStreamSplitter:
    """NemoChonk output: an optional leading [THINK]...[/THINK] (opened by the prompt or the model), then the answer."""
    return ThinkStreamSplitter(started_in_think, strip_leading_close=True, open_tag="[THINK]", end_tag="[/THINK]",
                               suppress_thinking=suppress_thinking)


INKLING_MARKERS = (
    "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>",
    "<|content_model_end_sampling|>", "<|content_invoke_tool_json|>",
)


class InklingStreamSplitter:
    """Routes Inkling-2-Mini output by its structural markers, like the pre-M9 server.py Parts parser:
    <|message_model|>[name]<|content_thinking|>...<|end_message|> -> reasoning_content and
    <|content_text|>...<|end_message|> -> content. No <|...|> marker ever reaches either field; the role head
    (optional name after <|message_model|>) and text between parts are dropped; text written before the first marker
    is kept as content so no output is lost. Markers are matched in the decoded text (the handler maps the marker
    token ids to their marker strings) and may span pieces."""

    _MARKER_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>")
    _PARTIAL_RE = re.compile(r"<(\|[A-Za-z0-9_]*\|?)?$")

    def __init__(self, tool_calls: bool = False, *, suppress_thinking: bool = False) -> None:
        self.kind: str | None = "lead"  # "lead" (before any marker), None (between parts), "head", "think", "text", "other"
        self.tool_calls = tool_calls
        self.suppress_thinking = bool(suppress_thinking)
        self._buf = ""
        self._invoke_quoted = False
        self._invoke_escaped = False

    def _track_invoke_json_quotes(self, text: str) -> None:
        """Track JSON string quote state inside an invoke body so embedded <|end_message|> doesn't truncate it."""
        for ch in text:
            if self._invoke_escaped:
                self._invoke_escaped = False
            elif self._invoke_quoted and ch == "\\":
                self._invoke_escaped = True
            elif ch == '"':
                self._invoke_quoted = not self._invoke_quoted

    def can_emit_plain_piece(self) -> bool:
        return False  # every piece goes through marker routing

    def _route(self, text: str) -> tuple[str, str]:
        if self.kind == "think":
            return ("", "") if self.suppress_thinking else (text, "")
        if self.kind in ("text", "other", "lead", "invoke"):
            return "", text
        return "", ""

    def _marker(self, m: str) -> None:
        if m == "<|message_model|>":
            self.kind = "head"
        elif m == "<|content_thinking|>":
            self.kind = "think"
        elif m == "<|content_text|>":
            self.kind = "text"
        elif m in ("<|end_message|>", "<|content_model_end_sampling|>") or m.startswith("<|message_"):
            self.kind = None
        elif m.startswith("<|content_"):
            # Other parts (e.g. tool calls) are not parsed here yet: keep their text visible, never the marker.
            self.kind = "other"
        # Any other <|...|> special token is dropped without changing state.

    def _scan(self, chunk: str):
        """Yield text and the marker immediately following it, holding partial markers."""
        self._buf += chunk
        pos = 0
        for m in self._MARKER_RE.finditer(self._buf):
            yield self._buf[pos:m.start()], m.group(0)
            pos = m.end()
        rest = self._buf[pos:]
        pm = self._PARTIAL_RE.search(rest)
        self._buf = rest[pm.start():] if pm else ""
        yield rest[:len(rest) - len(self._buf)], ""

    def push(self, chunk: str) -> tuple[str, str]:
        rc, txt = [], []
        for text, marker in self._scan(chunk):
            if self.kind == "invoke" and text:
                self._track_invoke_json_quotes(text)
            r, t = self._route(text)
            rc.append(r)
            txt.append(t)
            if not marker:
                break
            if self.kind == "invoke" and self._invoke_quoted:
                txt.append(marker)
            elif self.tool_calls and marker == "<|content_invoke_tool_json|>":
                self.kind = "invoke"
                self._invoke_quoted = False
                self._invoke_escaped = False
                txt.append(marker)
            elif (
                self.kind == "invoke"
                and marker != "<|end_message|>"
                and marker != "<|content_model_end_sampling|>"
                and not marker.startswith("<|message_")
            ):
                txt.append(marker)
            else:
                if self.kind == "invoke" and marker == "<|end_message|>":
                    txt.append(marker)
                self._invoke_quoted = False
                self._invoke_escaped = False
                self._marker(marker)
        return "".join(rc), "".join(txt)

    def flush(self) -> tuple[str, str]:
        rem, self._buf = self._buf, ""
        return self._route(rem)


class MuseStreamSplitter(InklingStreamSplitter):
    """Reuse the streaming marker scanner for ATEM's per-message recipients."""

    def __init__(self, *, suppress_thinking: bool = False) -> None:
        super().__init__(suppress_thinking=suppress_thinking)
        self.kind = "head"  # The prompt already includes <|start|>assistant.
        self.header: list[str] = []

    def _route(self, text: str) -> tuple[str, str]:
        if self.kind == "head" and text:
            # The scanner holds a lone '<' until it can distinguish ATEM from a control token.
            if not self.header:
                text = text.lstrip()
            if not self.header and text.startswith("<"):
                self.kind = "text"  # Headerless ATEM.
            elif text:
                if sum(len(p) for p in self.header) + len(text) > 512:
                    self.header.clear()
                    self.kind = None
                else:
                    self.header.append(text)
        rc = "" if self.suppress_thinking else (text if self.kind == "think" else "")
        return (rc, text if self.kind == "text" else "")

    def _marker(self, m: str) -> None:
        if m == "<|start|>":
            self.header.clear()
            self.kind = "head"
        elif m == "<|message|>" and self.kind == "head":
            recipient = "".join(self.header).strip().removeprefix("assistant").strip()
            self.header.clear()
            self.kind = "think" if recipient == "to=self" else "text"
        elif m in ("<|eom|>", "<|eot|>", "<|end_of_text|>"):
            self.kind = None

    def tool_deltas(self, chunk: str, parser: ToolCallParser) -> list[dict]:
        """Keep reasoning out of ATEM and never join partial frames across messages.

        finish() releases incomplete markup but preserves call indices and the parallel limit.
        """
        events = []
        for text, marker in self._scan(chunk):
            reasoning, visible = self._route(text)
            if reasoning:
                events.append({"reasoning_content": reasoning})
            if visible:
                events.extend(parser.feed(visible))
            if marker:
                if marker in ("<|start|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"):
                    events.extend(parser.finish())
                self._marker(marker)
        return events


def inkling_marker_ids(tok: Any, worker: Any = None) -> dict[int, str]:
    """Token id -> marker string for the Inkling structural markers that encode to one special token."""
    out: dict[int, str] = {}
    for mk in INKLING_MARKERS:
        try:
            if isinstance(tok, NativeEngineTokenizer):
                ids = tok.encode(mk, parse_special=True, worker=worker)
            else:
                ids = tok.encode(mk, parse_special=True)
        except Exception:
            continue
        if len(ids) == 1:
            out[ids[0]] = mk
    return out


def split_inkling_output(text: str, tool_calls: bool = False, *, suppress_thinking: bool = False) -> tuple[str, str]:
    """Non-streaming Inkling split: (reasoning_content, content) with every marker removed."""
    sp = InklingStreamSplitter(tool_calls, suppress_thinking=suppress_thinking)
    r1, t1 = sp.push(text)
    r2, t2 = sp.flush()
    return r1 + r2, t1 + t2


class Gemma4StreamSplitter:
    """Splits Gemma 4 `<|channel>thought\\n...<channel|>` blocks into (reasoning_content, content).

    Empty or whitespace-only `<|channel>thought\\n<channel|>` headers are stripped cleanly without
    emitting empty reasoning blocks or leaking raw channel markers; non-empty thought content is
    routed to reasoning_content unless suppress_thinking is set.
    """

    _OPEN = "<|channel>"
    _CLOSE = "<channel|>"
    _THOUGHT = "thought"

    def __init__(self, *, suppress_thinking: bool = False) -> None:
        self.suppress_thinking = bool(suppress_thinking)
        self.kind: str = "text"  # "text" | "header" | "think_lead" | "think"
        self._buf = ""
        self._header_buf = ""

    def can_emit_plain_piece(self) -> bool:
        return False

    @staticmethod
    def _suffix(text: str, marker: str) -> int:
        for n in range(min(len(text), len(marker) - 1), 0, -1):
            if text.endswith(marker[:n]):
                return n
        return 0

    def push(self, chunk: str) -> tuple[str, str]:
        if not chunk:
            return "", ""
        rc_parts: list[str] = []
        txt_parts: list[str] = []
        data = self._buf + chunk
        self._buf = ""

        while data:
            if self.kind == "text":
                idx = data.find(self._OPEN)
                if idx < 0:
                    keep = self._suffix(data, self._OPEN)
                    if len(data) > keep:
                        txt_parts.append(data[:len(data) - keep])
                    self._buf = data[len(data) - keep:]
                    break
                if idx > 0:
                    txt_parts.append(data[:idx])
                data = data[idx + len(self._OPEN):]
                self.kind = "header"
                self._header_buf = ""
                continue

            if self.kind == "header":
                self._header_buf += data
                data = ""
                if self._header_buf.startswith(self._THOUGHT):
                    rest = self._header_buf[len(self._THOUGHT):]
                    if not rest:
                        break
                    if rest.startswith(("\n", "\r", " ", "\t", "<")):
                        if rest.startswith("\r\n"):
                            rest = rest[2:]
                        elif rest.startswith("\n"):
                            rest = rest[1:]
                        self._header_buf = ""
                        self.kind = "think_lead"
                        data = rest
                        continue
                    txt_parts.append(self._OPEN + self._header_buf)
                    self._header_buf = ""
                    self.kind = "text"
                    break
                if self._THOUGHT.startswith(self._header_buf):
                    break
                txt_parts.append(self._OPEN + self._header_buf)
                self._header_buf = ""
                self.kind = "text"
                break

            idx = data.find(self._CLOSE)
            if idx >= 0:
                seg = data[:idx]
                if self.kind == "think_lead":
                    if seg.strip():
                        self.kind = "think"
                        if not self.suppress_thinking:
                            rc_parts.append(seg.lstrip("\r\n"))
                else:
                    if seg and not self.suppress_thinking:
                        rc_parts.append(seg)
                self.kind = "text"
                data = data[idx + len(self._CLOSE):]
                continue

            keep = self._suffix(data, self._CLOSE)
            emit = data[:len(data) - keep]
            self._buf = data[len(data) - keep:]
            data = ""
            if emit:
                if self.kind == "think_lead":
                    if emit.strip():
                        self.kind = "think"
                        if not self.suppress_thinking:
                            rc_parts.append(emit.lstrip("\r\n"))
                elif not self.suppress_thinking:
                    rc_parts.append(emit)
            break

        return "".join(rc_parts), "".join(txt_parts)

    def flush(self) -> tuple[str, str]:
        rc, txt = "", ""
        if self.kind == "text":
            txt = self._buf
        elif self.kind == "header":
            if not self._THOUGHT.startswith(self._header_buf) and self._header_buf != self._THOUGHT:
                txt = self._OPEN + self._header_buf
            self._header_buf = ""
        elif self.kind == "think_lead":
            if self._buf.strip() and not self.suppress_thinking:
                rc = self._buf.lstrip("\r\n")
        elif self.kind == "think":
            if self._buf and not self.suppress_thinking:
                rc = self._buf
        self._buf = ""
        self.kind = "text"
        return rc, txt


def split_gemma4_output(text: str, *, suppress_thinking: bool = False) -> tuple[str, str]:
    """Non-streaming Gemma 4 channel split: (reasoning_content, content) with thought tags stripped."""
    sp = Gemma4StreamSplitter(suppress_thinking=suppress_thinking)
    r1, t1 = sp.push(text)
    r2, t2 = sp.flush()
    return r1 + r2, t1 + t2


class TokHelper:
    """Optional legacy tokenizer subprocess wrapper (only used when explicitly requested)."""

    def __init__(self, tok_bin: str, gguf_path: str):
        self.p = subprocess.Popen(
            [tok_bin, gguf_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.lock = threading.Lock()
        try:
            assert self.p.stdin and self.p.stdout
            self.p.stdin.write(b"V\n")
            self.p.stdin.flush()
            hdr = self.p.stdout.readline().split()
            if len(hdr) < 2 or hdr[0] not in (b"N", b"V"):
                raise RuntimeError(f"tokhelper failed to initialize vocabulary (got {hdr!r})")
            n = int(hdr[1])
            self.pieces = []
            for tid in range(n):
                line = self.p.stdout.readline()
                if not line.endswith(b"\n"):
                    raise RuntimeError(f"tokhelper vocabulary ended before piece {tid} of {n}")
                self.pieces.append(bytes.fromhex(line.strip().decode()))
        except BaseException:
            # A caller may fall back to native tokenization. The helper is
            # not yet available to that caller's shutdown code.
            try:
                self.close()
            except Exception:
                pass  # Keep the original startup failure.
            raise

    def encode(self, text: str, parse_special: bool = True, worker: Any = None) -> list[int]:
        del parse_special, worker
        command = b"T " + text.encode("utf-8").hex().encode("ascii") + b"\n"
        # This lock only owns the helper's pipes, independent of every decode worker.
        with self.lock:
            assert self.p.stdin and self.p.stdout
            self.p.stdin.write(command)
            self.p.stdin.flush()
            reply = self.p.stdout.readline()
        # EOF after a partial token list is not a complete protocol reply.
        # Never forward a truncated prompt or IDs outside the vocabulary.
        if not reply.endswith(b"\n"):
            raise RuntimeError("tokhelper encode reply ended before newline")
        r = reply.split()
        if not r or r[0] != b"I":
            raise RuntimeError("tokhelper encode failed")
        ids = []
        for x in r[1:]:
            if x.startswith(b"-") and len(x) > 1 and x[1:].isascii() and x[1:].isdigit():
                raise RuntimeError("tokhelper encode reply ID outside vocabulary")
            if not (x.isascii() and x.isdigit()):
                raise RuntimeError("tokhelper encode reply contains non-integer IDs")
            tid = int(x)
            if tid >= len(self.pieces):
                raise RuntimeError("tokhelper encode reply ID outside vocabulary")
            ids.append(tid)
        return ids

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid] if 0 <= tid < len(self.pieces) else b""

    def close(self) -> None:
        try:
            if self.p.poll() is None:
                self.p.terminate()
                try:
                    self.p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.p.kill()
                    self.p.wait()
        finally:
            for pipe in (self.p.stdin, self.p.stdout):
                if pipe is not None:
                    pipe.close()


class NativeTokenizerSidecar:
    """Optional local Arcane tokenizer process; a failed helper is retired for this server lifetime."""

    def __init__(self, binary: str, model: str, pieces: list[bytes], timeout: float = 15.0):
        # This experiment uses nonblocking Unix pipes. Never start a child on an unsupported host.
        if os.name != "posix":
            raise OSError("native tokenizer helper requires POSIX pipes")
        self.timeout = timeout
        self.pieces_count = len(pieces)
        self.lock = threading.Lock()
        self.buf = bytearray()
        tok_env = dict(os.environ)
        _prepend_bundled_lib_dir(tok_env, binary)
        self.proc = subprocess.Popen([str(Path(binary).resolve()), model], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=tok_env, bufsize=0)
        try:
            self.in_fd = self.proc.stdin.fileno()
            self.out_fd = self.proc.stdout.fileno()
            os.set_blocking(self.in_fd, False)
            os.set_blocking(self.out_fd, False)
            deadline = time.monotonic() + self.timeout
            with selectors.DefaultSelector() as sel:
                if self._readline(sel, deadline) != b"@@READY tokenizer":
                    raise ValueError("unexpected tokenizer readiness marker")
                self._write(sel, b"V\n", deadline)
                if self._readline(sel, deadline) != f"@@VOCAB {len(pieces)}".encode():
                    raise ValueError("different tokenizer vocabulary size")
                for piece in pieces:
                    if bytes.fromhex(self._readline(sel, deadline).decode("ascii")) != piece:
                        raise ValueError("different tokenizer vocabulary piece")
        except BaseException:
            self.close()
            raise

    @property
    def active(self):
        # Health reports a liveness snapshot, not tokenizer-pipe availability.
        # Encoding or shutdown owns pipe cleanup and may hold the lock for seconds.
        proc = self.proc
        return proc is not None and proc.poll() is None

    @staticmethod
    def _wait(sel, fd, event, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("tokenizer pipe timed out")
        sel.register(fd, event)
        try:
            if not sel.select(remaining):
                raise TimeoutError("tokenizer pipe timed out")
        finally:
            sel.unregister(fd)

    def _write(self, sel, wire, deadline):
        data = memoryview(wire)
        while data:
            self._wait(sel, self.in_fd, selectors.EVENT_WRITE, deadline)
            try:
                n = os.write(self.in_fd, data)
            except BlockingIOError:
                continue
            if not n:
                raise EOFError("tokenizer input closed")
            data = data[n:]

    def _readline(self, sel, deadline):
        scanned = 0
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("tokenizer reply timed out")
            nl = self.buf.find(b"\n", scanned)
            if nl >= 0:
                out = bytes(self.buf[:nl])
                del self.buf[:nl + 1]
                return out
            if len(self.buf) >= 16 * 1024 * 1024:
                raise ValueError("tokenizer reply is too long")
            self._wait(sel, self.out_fd, selectors.EVENT_READ, deadline)
            try:
                c = os.read(self.out_fd, 65536)
            except BlockingIOError:
                continue
            if not c:
                raise EOFError("tokenizer reply ended early")
            scanned = len(self.buf)
            self.buf.extend(c)

    def encode_texts(self, items: list[tuple[str, bool]]) -> list[list[int]] | None:
        wires = [((b"E " if special else b"E0 ") + text.encode("utf-8").hex().encode("ascii") + b"\n")
                 for text, special in items]
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                if self.proc is not None:
                    self._close_locked()
                return None
            deadline = time.monotonic() + self.timeout
            try:
                with selectors.DefaultSelector() as sel:
                    out = []
                    for wire in wires:
                        self._write(sel, wire, deadline)
                        row = self._readline(sel, deadline).split()
                        if not row or row[0] != b"@@IDS":
                            raise ValueError("unexpected tokenizer reply")
                        ids = [int(i) for i in row[1:]]
                        if any(i < 0 or i >= self.pieces_count for i in ids):
                            raise ValueError("unexpected tokenizer ID")
                        out.append(ids)
                    return out
            except (OSError, EOFError, ValueError):
                self._close_locked()
                print("[universal_server] native CPU tokenizer stopped; reverting to worker tokenizer",
                      file=sys.stderr, flush=True)
                return None

    def encode_chat_wire(self, command: bytes) -> tuple[list[int], list[int]] | None:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                if self.proc is not None:
                    self._close_locked()
                return None
            deadline = time.monotonic() + self.timeout
            try:
                with selectors.DefaultSelector() as sel:
                    self._write(sel, command, deadline)
                    parts = self._readline(sel, deadline).split()
                    if len(parts) < 2 or parts[0] != b"@@CHAT":
                        raise ValueError("unexpected tokenizer chat reply")
                    stops = [] if parts[1] == b"-" else [int(t) for t in parts[1].split(b",")]
                    ids = [int(t) for t in parts[2:]]
                    if any(i < 0 or i >= self.pieces_count for i in ids) or any(
                            s < 0 or s >= self.pieces_count for s in stops):
                        raise ValueError("unexpected tokenizer chat ID")
                    return ids, stops
            except (OSError, EOFError, ValueError):
                self._close_locked()
                print("[universal_server] native CPU tokenizer stopped; reverting to worker tokenizer",
                      file=sys.stderr, flush=True)
                return None

    def _close_locked(self):
        proc, self.proc = self.proc, None
        self.buf.clear()
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            proc.stdin.close()
            proc.stdout.close()

    def close(self):
        with self.lock:
            self._close_locked()


class NativeEngineTokenizer:
    """Zero-dependency tokenizer backed directly by b70_engine --serve (V / E / E0 commands)."""

    def __init__(self, worker: "EngineWorker"):
        self.worker = worker
        self.cpu_helper: NativeTokenizerSidecar | None = None
        self.pieces: list[bytes] = worker.load_vocab_pieces()
        self._short_cache: dict[tuple[str, bool, str | None], tuple[int, ...]] = {}
        self._short_cache_lock = threading.Lock()
        # Pre-encode standalone UTF-8 pieces as JSON strings once at startup (zero per-token json.dumps!).
        _enc_str = json.encoder.encode_basestring
        json_pieces: list[bytes | None] = [None] * len(self.pieces)
        for tid, raw in enumerate(self.pieces):
            if not raw:
                continue
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if s:
                json_pieces[tid] = _enc_str(s).encode("utf-8")
        self.piece_json_bytes: list[bytes | None] = json_pieces

    def encode(
        self,
        text: str,
        parse_special: bool = True,
        worker: "EngineWorker | None" = None,
        *, framing: str | None = None,
    ) -> list[int]:
        if not text:
            return []
        if len(text) <= 64:
            key = (text, parse_special, framing)
            with self._short_cache_lock:
                cached = self._short_cache.get(key)
            if cached is not None:
                return list(cached)
            target = worker if worker is not None else self.worker
            ids = self._encode_one(target, text, parse_special)
            with self._short_cache_lock:
                if len(self._short_cache) < 4096:
                    self._short_cache[key] = tuple(ids)
            return ids
        target = worker if worker is not None else self.worker
        return self._encode_one(target, text, parse_special)

    def _encode_one(self, target, text: str, parse_special: bool) -> list[int]:
        helper = getattr(self, "cpu_helper", None)
        rows = helper.encode_texts([(text, parse_special)]) if helper is not None else None
        return rows[0] if rows is not None else target.encode_text(text, parse_special=parse_special)

    @property
    def on_cpu_helper(self) -> bool:
        helper = getattr(self, "cpu_helper", None)
        return helper is not None and helper.active

    def encode_many(
        self,
        items: list[tuple[str, bool]],
        worker: "EngineWorker | None" = None,
        *, framing: str | None = None,
    ) -> list[list[int]]:
        """Encode several (text, parse_special) pieces with ONE hold of the engine pipe (#130).

        Per-piece E commands each re-acquire worker.lock. A single-slot worker holds that lock for a whole
        generation and the wide scheduler re-takes it every step, so a chat prompt of N segments could wait behind
        up to N other generations or step convoys before its first token. Short pieces still come from the cache."""
        out: list[list[int] | None] = [None] * len(items)
        misses: list[int] = []
        for i, (text, parse_special) in enumerate(items):
            if not text:
                out[i] = []
                continue
            cached = None
            if len(text) <= 64:
                with self._short_cache_lock:
                    cached = self._short_cache.get((text, parse_special, framing))
            if cached is not None:
                out[i] = list(cached)
            else:
                misses.append(i)
        if misses:
            target = worker if worker is not None else self.worker
            batch = [items[i] for i in misses]
            helper = getattr(self, "cpu_helper", None)
            encoded = helper.encode_texts(batch) if helper is not None else None
            if encoded is None:
                # Retry the whole batch before publishing any IDs or caching any short piece.
                encoded = target.encode_texts(batch)
            new_short = {}
            for i, ids in zip(misses, encoded):
                out[i] = ids
                if len(items[i][0]) <= 64:
                    new_short[(*items[i], framing)] = tuple(ids)
            if new_short:
                with self._short_cache_lock:
                    for key, ids in new_short.items():
                        if len(self._short_cache) >= 4096:
                            break
                        self._short_cache[key] = ids
        return [ids if ids is not None else [] for ids in out]

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid] if 0 <= tid < len(self.pieces) else b""

    def close(self) -> None:
        helper = getattr(self, "cpu_helper", None)
        if helper is not None:
            helper.close()


def parse_replica_card_groups(
    card: int = 0,
    cards: str = "",
    replicas: int = 1,
    replica_cards: str = "",
) -> list[str]:
    """Resolve replica card assignments into disjoint comma-separated card specs.

    Examples:
      - replica_cards="0;1;2;3;4;5" -> ["0", "1", "2", "3", "4", "5"]
      - replica_cards="0,1;2,3;4,5" -> ["0,1", "2,3", "4,5"]
      - cards="0,1,2,3,4,5", replicas=3 -> ["0,1", "2,3", "4,5"]
      - card=0, replicas=2 -> ["0", "1"]
      - card=0, cards="", replicas=1 -> ["0"]
    """
    if replicas < 1:
        raise ValueError(f"--replicas must be >= 1 (got {replicas})")

    rc_clean = replica_cards.strip()
    if rc_clean:
        groups: list[str] = []
        for raw_grp in rc_clean.split(";"):
            parts = [c.strip() for c in raw_grp.split(",") if c.strip()]
            if parts:
                groups.append(",".join(parts))
        if not groups:
            raise ValueError(f"Empty --replica-cards specification: {replica_cards!r}")
        if replicas > 1 and len(groups) != replicas:
            raise ValueError(
                f"--replicas ({replicas}) does not match --replica-cards group count ({len(groups)})"
            )
    elif replicas > 1:
        card_list = [c.strip() for c in cards.split(",") if c.strip()]
        if card_list:
            if len(card_list) < replicas:
                raise ValueError(
                    f"--replicas {replicas} requires at least {replicas} cards in --cards (got {card_list}); "
                    "or pass explicit --replica-cards"
                )
            if len(card_list) % replicas != 0:
                raise ValueError(
                    f"--cards count ({len(card_list)}) must be divisible by --replicas ({replicas}); "
                    "or pass explicit --replica-cards"
                )
            tp = len(card_list) // replicas
            groups = [",".join(card_list[i * tp : (i + 1) * tp]) for i in range(replicas)]
        else:
            groups = [str(card + i) for i in range(replicas)]
    else:
        spec = cards.strip() if cards.strip() else str(card)
        parts = [c.strip() for c in spec.split(",") if c.strip()]
        groups = [",".join(parts) if parts else str(card)]

    # Compare the indices the engine will use, so e.g. 1 and 01 cannot overlap.
    seen: set[int] = set()
    canonical = []
    for group in groups:
        indices = []
        for raw in group.split(","):
            if not raw.isascii() or not raw.isdecimal():
                raise ValueError(f"Expected a nonnegative card index, got {raw!r}")
            index = int(raw)
            if index in seen:
                raise ValueError(
                    f"Duplicate card '{index}' across replica groups {groups}; each replica must use disjoint cards"
                )
            seen.add(index)
            indices.append(str(index))
        canonical.append(",".join(indices))
    return canonical


# Wave-16C: LFM2.5 dense (lfm2) and MoE (lfm2moe) GGUFs run the native LFM3 graph (one card, one slot)
# and the engine's native text-chat encoder (@@READY native_text_chat=lfm2).
LFM_NATIVE_ARCHS = ("lfm3", "lfm2", "lfm2moe")
NATIVE_THINKING_FAMILIES = ("lfm3", "lfm2", "minicpm5")
NATIVE_TEXT_CHAT_FAMILIES = NATIVE_THINKING_FAMILIES + ("smollm", "muse-glimmer")


def lfm2_template_opens_think(template: str) -> bool:
    """True when the LFM2 template's generation prompt always opens <think> (LFM2.5); mirrors tokenizer.hpp."""
    return "<|im_start|>assistant\\n<think>" in template or "<|im_start|>assistant\n<think>" in template


def _qwen3_hybrid_no_think_template(template: str) -> bool:
    """True when a Qwen3 chat template declares the official enable_thinking=false empty-think branch."""
    return (template or "").replace("\r\n", "\n").rstrip().endswith(
        "{%- if add_generation_prompt %}\n"
        "    {{- '<|im_start|>assistant\\n' }}\n"
        "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
        "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
        "    {%- endif %}\n"
        "{%- endif %}")


def _parse_thinking_flag(value: Any, field: str) -> bool:
    """Parse a thinking/enable_thinking boolean or Anthropic-style {'type': 'enabled'|'disabled'|'adaptive'} dict."""
    if isinstance(value, dict):
        ttype = str(value.get("type") or "").strip().lower()
        if ttype == "disabled":
            return False
        if ttype in ("enabled", "adaptive"):
            return True
        raise ChatRequestError(f"Unsupported {field}.type {value.get('type')!r}; expected enabled, disabled or adaptive")
    return _parse_strict_bool(value, field)


_THINKING_EFFORT_OFF = frozenset({"none", "off", "disabled", "false", "no", "0"})
_THINKING_EFFORT_ON = frozenset({"minimal", "low", "medium", "high", "xhigh", "max", "on", "true", "yes", "1", "enabled"})


def _resolve_thinking(arch: str, req: dict[str, Any], model_name: str, *, default: bool = False) -> bool:
    """Determine whether the optional thinking template should be active."""
    native = arch in NATIVE_THINKING_FAMILIES
    if not native and arch not in ("qwen4exp", "qwen35", "qwen35moe"):
        return False
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("enable_thinking") is not None:
        return _parse_strict_bool(ctk["enable_thinking"], "enable_thinking")
    if req.get("enable_thinking") is not None:
        return _parse_strict_bool(req["enable_thinking"], "enable_thinking")
    if isinstance(ctk, dict) and ctk.get("thinking") is not None:
        return _parse_thinking_flag(ctk["thinking"], "thinking")
    if req.get("thinking") is not None:
        return _parse_thinking_flag(req["thinking"], "thinking")
    raw_effort: Any = None
    if isinstance(ctk, dict) and ctk.get("reasoning_effort") is not None:
        raw_effort = ctk.get("reasoning_effort")
    elif req.get("reasoning_effort") is not None:
        raw_effort = req.get("reasoning_effort")
    elif isinstance(req.get("reasoning"), dict) and req["reasoning"].get("effort") is not None:
        raw_effort = req["reasoning"].get("effort")
    if raw_effort is not None:
        if isinstance(raw_effort, bool):
            return raw_effort
        if isinstance(raw_effort, int):
            if raw_effort == 0:
                return False
            if raw_effort == 1:
                return True
            raise ChatRequestError(
                f"Unsupported reasoning_effort {raw_effort!r}; expected none/off/disabled/0 or minimal/low/medium/high/xhigh/max/on/1"
            )
        if isinstance(raw_effort, str):
            effort = raw_effort.strip().lower()
            if effort:
                if effort in _THINKING_EFFORT_OFF:
                    return False
                if effort in _THINKING_EFFORT_ON:
                    return True
                raise ChatRequestError(
                    f"Unsupported reasoning_effort {raw_effort!r}; expected none/off/disabled/0 or minimal/low/medium/high/xhigh/max/on/1"
                )
        else:
            raise ChatRequestError(
                f"Unsupported reasoning_effort {raw_effort!r}; expected none/off/disabled/0 or minimal/low/medium/high/xhigh/max/on/1"
            )
    req_model = str(req.get("model") or model_name).lower()
    if req_model.endswith("-chat"):
        return False
    return default


class ChatRequestError(ValueError):
    """A malformed chat request (unknown reasoning effort or message role): answered with HTTP 400."""


class UnsupportedInput(ChatRequestError):
    """A valid input type or option that the selected worker cannot serve."""


class ContextLengthExceeded(ChatRequestError):
    """The encoded prompt leaves no room for a completion."""


def _generation_room(engine: Any, prompt_tokens: int, *, wide: bool = False) -> int | None:
    # Legacy READY lines can omit ctx. Their requested launch size is only a hint.
    ctx = getattr(engine, "ctx", None)
    if not isinstance(ctx, int) or ctx <= 0 or (not wide and not getattr(engine, "has_native_ctx", True)):
        return None
    # F substitutes a single seed for an empty raw prompt. G/G2 already bound
    # MTP verification (including the draft rows) to the remaining output budget.
    room = ctx - max(1, prompt_tokens)
    if room <= 0:
        raise ContextLengthExceeded(
            f"Encoded prompt has {prompt_tokens} tokens, leaving no generation room "
            f"in this replica's effective context of {ctx} tokens."
        )
    return room


_MAX_GENERATION_TOKENS = (1 << 31) - 1


def _check_request_error(reply: bytes) -> None:
    fields = reply.split(None, 2)
    if len(fields) < 2 or fields[0] != b"@@ERR":
        return
    # Older engines may reject a prompt in F, or hit a graph guard in G/G2.
    lower = reply.lower()
    if any(marker in lower for marker in (
        b"context_length_exceeded", b"context limit exceeded", b"does not fit the context",
        b"exceeds slot context", b"rows exceed the context", b"kv exceeds context",
        b"context overflow", b"qwen35 kv context exceeded", b"is outside the context",
    )):
        raise ContextLengthExceeded("The request exceeds the worker's effective context length.")
    if fields[1] in (b"bad_request", b"bad_sampling", b"json_dead_end", b"prefix_ckpt_too_large"):
        raise ChatRequestError(reply.decode("utf-8", errors="replace").strip())


def _reply_needs_reset(reply: bytes) -> bool:
    """Whether an @@ERR left sequence state requiring R before reuse (pipe reply itself is terminal)."""
    fields = reply.split(None, 2)
    if len(fields) < 2 or fields[0] != b"@@ERR":
        return False
    code = fields[1].lower()
    if code in (b"needs_reset", b"json_dead_end"):
        return True
    return reply.lower().startswith((
        b"@@err failed kp:", b"@@err failed f:", b"@@err failed g:", b"@@err failed g2:",
    ))


TOOL_DIALECT_CHOICES = ("auto", "chatml_qwen", "gemma4", "inkling2", "lfm3", "muse_atem",
                        "mistral_deepseek", "deepseek_dsml", "generic_json", "off")

# DeepSeek-V4.1 chat_template.jinja render_tools text, verbatim. It is template text, so it is encoded with special
# tokens (｜DSML｜, <think>, </think>) recognized; the request's own schema JSON between them never is.
_DSML_TOOLS_HEADER = (
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
    'writing a "<｜DSML｜ calls>" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="$TOOL_NAME">\n'
    '<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n'
    '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="$TOOL_NAME2">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n'
    'String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, '
    'arrays, objects), pass the value in JSON format and set `string="false"`.\n\n'
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
    "<think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n")
_DSML_TOOLS_FOOTER = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"


def _template_tojson(value: Any) -> str:
    """The chat-template tojson filter (transformers / llama.cpp): ", " and ": " separators, no ASCII escaping."""
    return json.dumps(value, ensure_ascii=False)


def _dsml_tools_segments(tools: list) -> list[tuple[str, bool]]:
    """render_tools as it follows the system text: "\\n\\n" + header, schemas joined by "\\n", footer.

    Each schema is the function object as given (key order kept) without "namespace"; namespaced tool names
    ("ns::name") are not supported by this server and are rejected rather than renamed.
    """
    segs: list[tuple[str, bool]] = [("\n\n" + _DSML_TOOLS_HEADER, True)]
    for index, tool in enumerate(tools):
        fn = tool.get("function") if isinstance(tool, dict) and "function" in tool else tool
        if not isinstance(fn, dict):
            raise ChatRequestError("A function tool needs a function object")
        if (isinstance(tool, dict) and tool.get("namespace") is not None) or fn.get("namespace") is not None:
            raise ChatRequestError("Tool namespaces are not supported with the deepseek_dsml tool dialect")
        if index:
            segs.append(("\n", True))
        segs.append((_template_tojson({key: value for key, value in fn.items() if key != "namespace"}), False))
    segs.append((_DSML_TOOLS_FOOTER, True))
    return segs


def _dsml_calls_segments(calls: list[tuple[str, dict]]) -> list[tuple[str, bool]]:
    """An assistant turn's tool calls as chat_template.jinja appends them after its content:
    \\n\\n<｜DSML｜ calls>\\n<invoke>...</invoke>\\n...\\n</｜DSML｜ calls>. Strings are written as is with
    string="true"; every other value as template JSON with string="false". Names and values are never special."""
    segs: list[tuple[str, bool]] = [("\n\n" + _DSML_CALLS[0] + "\n", True)]
    for index, (name, args) in enumerate(calls):
        if index:
            segs.append(("\n", True))
        # The name passed _tool_function ([\w.-]+), so it cannot spell a control token.
        segs.append((_DSML_INVOKE[0] + name + '">\n', True))
        for position, (key, value) in enumerate(args.items()):
            literal = isinstance(value, str)
            if position:
                segs.append(("\n", True))
            segs += [(_DSML_PARAMETER[0], True), (str(key), False),
                     ('" string="' + ("true" if literal else "false") + '">', True),
                     (value if literal else _template_tojson(value), False), (_DSML_PARAMETER[1], True)]
        segs.append(("\n" + _DSML_INVOKE[1], True))
    segs.append(("\n" + _DSML_CALLS[1], True))
    return segs


def _tool_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _tool_function(tool: Any) -> dict:
    if not isinstance(tool, dict) or tool.get("type") != "function":
        raise ChatRequestError("Only function tools are supported")
    fn = tool.get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not re.fullmatch(r"[\w.-]+", fn["name"]):
        raise ChatRequestError("A function tool needs a valid name")
    return fn


def _history_arguments(fn: dict) -> dict:
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = _strict_json(args)
        except UnicodeEncodeError as exc:
            raise ChatRequestError("Tool call arguments contain an invalid Unicode surrogate") from exc
        except ValueError as exc:
            raise ChatRequestError("Tool call arguments must be a JSON object") from exc
    if not isinstance(args, dict):
        raise ChatRequestError("Tool call arguments must be a JSON object")
    try:
        json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8", "strict")
    except UnicodeEncodeError as exc:
        raise ChatRequestError("Tool call arguments contain an invalid Unicode surrogate") from exc
    except ValueError as exc:
        raise ChatRequestError("Tool call arguments contain a non-finite number") from exc
    return args


# Literal instructions from the Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf tokenizer.chat_template.
_MUSE_TOOL_INTRO = """In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:"""

_MUSE_TOOL_EXAMPLES = """Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."""


def _muse_function(tool: Any) -> dict:
    """ATEM also accepts unwrapped functions and escapes names in headers and attributes."""
    if not isinstance(tool, dict) or tool.get("type", "function") != "function":
        raise ChatRequestError("Expected a Muse function")
    fn = tool.get("function", tool)
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
        raise ChatRequestError("A Muse function needs a nonempty name")
    if fn.get("description") is not None and not isinstance(fn["description"], str):
        raise ChatRequestError("A Muse function description must be text")
    return fn


def _muse_groups(tools: list):
    """Yield the original namespace (if any) and its fully qualified function definitions."""
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            name, members = tool.get("name"), tool.get("tools", [])
            if not isinstance(name, str) or not name.strip() or not isinstance(members, list):
                raise ChatRequestError("A Muse namespace needs a name and a list of functions")
            if tool.get("description") is not None and not isinstance(tool["description"], str):
                raise ChatRequestError("A Muse namespace description must be text")
            yield tool, [{**fn, "name": name + "." + fn["name"]} for fn in map(_muse_function, members)]
        else:
            yield None, [_muse_function(tool)]


def _muse_call_tools(tools: list) -> list[dict]:
    return [{"type": "function", "function": fn} for _, group in _muse_groups(tools) for fn in group]


def _muse_esc(value: str) -> str:
    # Picture markers are opaque NUL-delimited strings. Only escape literal placeholders.
    return value.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def _muse_header(value: str) -> str:
    return _muse_esc(value).replace("\r", " ").replace("\n", " ")


def _muse_attr(value: str) -> str:
    return html.escape(_muse_header(value)).replace("&#x27;", "&#39;")


def _muse_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return _muse_esc(content)
    if not isinstance(content, list):
        raise ChatRequestError("Muse content must be text or a list of parts")
    parts = []
    for part in content:
        if (not isinstance(part, dict) or part.get("type") not in ("text", "input_text", "output_text")
                or not isinstance(part.get("text"), str)):
            raise ChatRequestError("Muse expects text parts after image registration")
        parts.append(_muse_esc(part["text"]))
    return "".join(parts)


def _muse_invoke(name: str, args: dict) -> str:
    lines = ["<atem:function_calls>", f'<atem:invoke name="{_muse_attr(name)}">']
    for key, value in args.items():
        raw = value if isinstance(value, str) else _template_tojson(value)
        lines.append(f'<atem:parameter name="{_muse_attr(key)}">{_muse_esc(raw)}</atem:parameter>')
    return "\n".join([*lines, "</atem:invoke>", "</atem:function_calls>"])


def _muse_tool_defs(tools: list) -> tuple[str, list[str]]:
    """Render metadata and schemas in declaration order, recipient patterns in code point order."""
    metadata, schemas = [], []
    recipients = set()
    loose = False
    for namespace, functions in _muse_groups(tools):
        deferred = bool(namespace and namespace.get("defer_loading"))
        if namespace:
            desc = namespace.get("description") or ""
            row = {"name": namespace["name"], "description": desc}
            if deferred:
                row["description"] = (f"{desc} " if desc else "") + "[deferred: use tool_search to discover functions]"
                row["has_deferred_functions"] = True
            metadata.append(_template_tojson(row))
            recipients.add(namespace["name"] + ".*")
        elif not loose:
            loose = True
            metadata.append('{"name": "", "description": ""}')
            recipients.add(f'[func_name] (e.g., {functions[0]["name"]})')
        # Only a mixed deferred namespace exposes its explicitly eager members.
        mixed = {fn.get("defer_loading") is False for fn in functions} == {True, False}
        for fn in functions:
            if deferred and not (mixed and fn.get("defer_loading") is False):
                continue
            row = {"name": fn["name"], "description": fn.get("description") or ""}
            if fn.get("defer_loading"):
                row["description"] += " [deferred: use tool_search to load full schema]"
                row["defer_loading"] = True
            else:
                params = dict(fn.get("parameters") or {"type": "object", "properties": {}})
                params.setdefault("additionalProperties", False)
                row["parameters"] = params
            schemas.append(_template_tojson(row))
    lines = [_MUSE_TOOL_INTRO, "// Tool metadata", *metadata, "// Function schemas", *schemas]
    return _muse_esc("\n".join(lines)) + "\n\n" + _MUSE_TOOL_EXAMPLES, sorted(recipients)


def _muse_recipients(names: list[str]) -> str:
    lines = [
        "Use the appropriate recipient for each message:\n",
        '- "self": private reasoning and tool planning.',
        '- "commentary": user-visible intermediate updates while the assistant will continue working, '
        'including messages sent to the user before or between tool calls.',
    ]
    if names:
        lines.append('- "tool" or "[tool name]": the name of the tool to call.')
    lines.append('- "user": messages that end the assistant turn, such as a completed response or clarification '
                 "question that waits for the user's reply; do not use for pre-tool updates or partial responses.")
    recipients = ", ".join(f'"{_muse_header(n)}"' for n in ["self", "commentary", *names, "user"])
    return "\n".join(lines) + "\n\n# Valid recipients: " + recipients + "."


def _needs_muse_segments(req: dict, messages: list[dict]) -> bool:
    """Plain text and images can use TC. ATEM declarations and recipient history need the full template."""
    if req.get("tools") is not None or req.get("tool_choice") is not None:
        return True
    for msg in messages:
        if msg.get("role") == "tool" or msg.get("tool_calls") is not None:
            return True
        if msg.get("role") == "assistant" and any(
                msg.get(key) is not None for key in ("reasoning_content", "reasoning", "recipient")):
            return True
    return False


def _format_muse_segments(messages: list[dict], tools: list | None = None, tool_choice: Any = None,
                          effort: str = "xhigh") -> list[tuple[str, bool]]:
    """Muse Glimmer 1.5 ATEM template. Only protocol delimiters may encode as special tokens."""
    segs = [("<|begin_of_text|>", True)]

    def turn(header: str, body: str, end: str = "<|eot|>") -> None:
        segs.extend([("<|start|>", True), (header, False), ("<|message|>", True), (body, False), (end, True)])

    parts = ["You are an open source large language model trained by Meta Superintelligence Labs",
             "Knowledge cutoff: 2026-02-28."]
    instructions = ""
    if messages and messages[0].get("role") in ("system", "developer"):
        instructions = _muse_content(messages[0].get("content"))
        messages = messages[1:]
        for old, new in (("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"),
                         ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")):
            instructions = instructions.replace(old, new)
        if instructions:
            parts.append(instructions)
    recipients = []
    if tools:
        definitions, recipients = _muse_tool_defs(tools)
        parts.append(definitions)
    if tool_choice == "required":
        parts.append("Call at least one of the listed functions.")
    elif tool_choice == "none":
        parts.append("Answer directly without calling a function.")
    elif isinstance(tool_choice, dict):
        parts.append("Call the function " + _muse_header(_muse_function(tool_choice)["name"]) + ".")
    if "reasoning strength:" not in instructions.lower():
        strength = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}[effort]
        parts.append(f"Reasoning strength: {strength}.")
    parts.append(_muse_recipients(recipients))
    turn("system", "\n\n".join(parts))

    id_names = {}
    for i, msg in enumerate(messages):
        role = msg.get("role")
        body = _muse_content(msg.get("content"))
        if role in ("system", "developer", "user"):
            turn(role, body)
        elif role == "tool":
            cid = msg.get("tool_call_id")
            name = msg.get("name") or id_names.get(cid) or cid
            if not name:
                raise ChatRequestError("A Muse tool result needs a name or tool_call_id")
            turn("tool " + _muse_header(name), f'<tool_output name="{_muse_attr(name)}">\n{body}\n</tool_output>')
        elif role == "assistant":
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning:
                if not isinstance(reasoning, str):
                    raise ChatRequestError("Muse reasoning must be text")
                turn("assistant to=self", _muse_esc(reasoning), "<|eom|>")
            calls = msg.get("tool_calls")
            if calls:
                if body:
                    turn("assistant to=commentary", body, "<|eom|>")
                continues = i + 1 < len(messages) and messages[i + 1].get("role") == role
                for j, call in enumerate(calls):
                    fn = _muse_function(call)
                    name = fn["name"]
                    if call.get("id"):
                        id_names[call["id"]] = name
                    end = "<|eom|>" if continues or j + 1 < len(calls) else "<|eot|>"
                    turn("assistant to=" + _muse_header(name), _muse_invoke(name, _history_arguments(fn)), end)
            elif body or not reasoning:
                recipient = msg.get("recipient") or "user"
                if not isinstance(recipient, str):
                    raise ChatRequestError("Muse recipient must be text")
                done = recipient == "user" or (recipient not in ("self", "commentary") and msg.get("end_turn"))
                turn("assistant to=" + _muse_header(recipient), body, "<|eot|>" if done else "<|eom|>")
        else:
            raise ChatRequestError("Unsupported Muse message role")
    segs.extend([("<|start|>", True), ("assistant", False)])
    return segs


_TOOL_MARK = "\x00ARCANEMARK"  # prefix of every ToolPrompt marker key


def _check_tool_history(req: dict, messages: list[dict]) -> bool:
    """Reject legacy function calls and misplaced tool fields. True if the messages have tool calls or results."""
    if req.get("functions") not in (None, []) or req.get("function_call") not in (None, "none"):
        raise ChatRequestError("Legacy functions/function_call is not supported; "
                               "use tools and tool_choice for chat function calls")
    history = False
    for m in messages:
        role = m.get("role")
        if role == "function" or m.get("function_call") is not None:
            raise ChatRequestError("Legacy function call history is not supported; use tool_calls and tool results")
        calls = m.get("tool_calls")
        if calls is not None and (role != "assistant" or not isinstance(calls, list)):
            raise ChatRequestError("tool_calls must be a list on an assistant message")
        if m.get("tool_call_id") is not None and role != "tool":
            raise ChatRequestError("tool_call_id belongs on a tool message")
        if calls or role == "tool":
            history = True
    return history


def _check_tool_result(m: dict) -> tuple[str | None, str | None]:
    """The validated (tool_call_id, name) of a tool message."""
    if m.get("content") is None:
        raise ChatRequestError("A tool result needs content")
    cid = m.get("tool_call_id")
    if cid is not None and (not isinstance(cid, str) or not cid):
        raise ChatRequestError("tool_call_id must be a nonempty string")
    name = m.get("name")
    if name is not None and not isinstance(name, str):
        raise ChatRequestError("Tool result name must be a string")
    return cid, name


def _precheck_tools(req: dict, messages: list[dict]) -> None:
    """Reject tool input that is invalid for every model, before a studio loads one for it.

    Names and namespaces follow the loosest dialect (ATEM). ToolPrompt.prepare still applies the model's own rules.
    """
    history = _check_tool_history(req, messages)
    tools, choice = req.get("tools"), req.get("tool_choice")
    if tools in (None, []) and choice in (None, "none") and not history:
        return
    if tools is not None and not isinstance(tools, list):
        raise ChatRequestError("tools must be a list of function definitions")

    def function(tool: Any) -> dict:
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            raise ChatRequestError("Only function tools are supported")
        fn = tool.get("function", tool)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
            raise ChatRequestError("A function tool needs a valid name")
        if fn.get("description") is not None and not isinstance(fn["description"], str):
            raise ChatRequestError("A function tool description must be text")
        return fn

    functions = []
    for tool in tools or []:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            functions += [fn for _, group in _muse_groups([tool]) for fn in group]
        else:
            functions.append(function(tool))
    names = [fn["name"] for fn in functions]
    if len(set(names)) != len(names):
        raise ChatRequestError("Tool names must be unique")
    if any(not isinstance(fn.get("parameters", {}), dict) for fn in functions):
        raise ChatRequestError("Tool parameters must be a JSON schema object")
    if isinstance(choice, dict):
        if function(choice)["name"] not in names:
            raise ChatRequestError("tool_choice names an undeclared function")
    elif choice not in (None, "auto", "none") and not (choice == "required" and names):
        raise ChatRequestError("tool_choice must select an available function, auto, required or none")
    for m in messages:
        for call in m.get("tool_calls") or []:
            _history_arguments(function(call))
            if not isinstance(call.get("id"), (str, type(None))):
                raise ChatRequestError("Tool call IDs must be strings")
        if m.get("role") == "tool":
            _check_tool_result(m)


def _order_tool_results(messages: list[dict], out: list[dict]) -> None:
    """Sort each run of tool results in out (parallel to messages) into the order of the calls they answer.

    [TOOL_RESULTS] carries no call ID, so order is the only thing that pairs a result with its call.
    """
    ids: list[Any] = []
    start = 0
    for _, group in itertools.groupby(messages, key=lambda m: m.get("role")):
        run = list(group)
        end = start + len(run)
        if run[0].get("role") == "assistant":
            ids = [call.get("id") for m in run for call in m.get("tool_calls") or []]
        elif run[0].get("role") == "tool":
            rank = {cid: i for i, cid in enumerate(ids) if cid}
            out[start:end] = sorted(out[start:end], key=lambda m: rank.get(m.get("tool_call_id"), len(ids)))
            ids = []
        start = end


class ToolPrompt:
    """Keep generated protocol delimiters separate from untrusted message and schema text."""

    def __init__(self, dialect: str, template: str):
        self.dialect = dialect
        self.template = template
        self.markers: dict[str, str] = {}
        self.call_tools: list[dict] = []
        self.inkling_tools = []
        self.muse_tools: list[dict] = []
        # deepseek_dsml on a deepseek41 worker: the declared tools that _format_deepseek41_segments renders itself.
        self.dsml_tools: list[dict] = []
        # mistral_deepseek on a nemochonk worker: the declared tools that format_chat_segments renders itself.
        self.mistral_tools: list[dict] | None = None

    def marker(self, text: str) -> str:
        if not text:
            return ""
        key = _TOOL_MARK + uuid.uuid4().hex + "\x00"
        self.markers[key] = text
        return key

    def marked(self, segments: list[tuple[str, bool]]) -> str:
        """Flatten (text, allow_special) pairs into message text, keeping the special parts as protocol markers."""
        return "".join(self.marker(text) if special else text for text, special in segments)

    def segments(self, segments: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
        if not self.markers:
            return segments
        pattern = re.compile("(" + "|".join(self.markers) + ")")
        return [(self.markers.get(part, part), part in self.markers or special)
                for text, special in segments for part in pattern.split(text) if part]

    def gemma_value(self, value: Any, mark: Callable[[str], str]) -> str:
        if isinstance(value, str):
            return mark('<|"|>') + value + mark('<|"|>')
        if isinstance(value, dict):
            return "{" + ",".join(key + ":" + self.gemma_value(v, mark) for key, v in value.items()) + "}"
        if isinstance(value, list):
            return "[" + ",".join(self.gemma_value(v, mark) for v in value) + "]"
        return _tool_json(value)

    def call(self, name: str, args: dict, *, example: bool = False) -> str:
        if self.dialect == "muse_atem":
            return _muse_invoke(name, args)
        left, right = tool_markers(self.dialect, self.template)
        mark = (lambda text: text) if example else self.marker
        body = _tool_json({"name": name, "arguments": args})
        if self.dialect == "gemma4":
            body = "call:" + name + self.gemma_value(args, mark)
        elif self.dialect == "lfm3":
            body = "[" + name + "(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")]"
        elif self.dialect == "inkling2":
            body = _tool_json({"name": name, "args": args})
        elif left == "[TOOL_CALLS]" and _MISTRAL_ARGS in self.template:
            body = name + mark(_MISTRAL_ARGS) + _tool_json(args)
        elif left == "[TOOL_CALLS]":
            body = "[" + body + "]"
        elif left == "<｜tool▁call▁begin｜>":
            body = "function" + mark("<｜tool▁sep｜>") + name + "\n```json\n" + _tool_json(args) + "\n```"
        elif self.dialect == "chatml_qwen" and "<function=" in self.template:
            params = "".join("\n<parameter=" + k + ">\n" + (v if isinstance(v, str) else _tool_json(v)) +
                             "\n</parameter>" for k, v in args.items())
            body = "\n<function=" + name + ">" + params + "\n</function>\n"
        return mark(left) + body + mark(right)

    def prepare(self, req: dict, messages: list[dict], *, native: bool, arch: str) -> list[dict]:
        tools = req.get("tools")
        choice = req.get("tool_choice")
        history = _check_tool_history(req, messages)
        if tools in (None, []) and choice in (None, "none") and not history:
            return messages
        if self.dialect in ("none", "off"):
            raise ChatRequestError("Tool calling is not supported: this model template has no recognized "
                                   "tool dialect or tool calling is off. "
                                   "Use --tool-dialect generic_json to enable JSON function calls.")
        if tools is not None and not isinstance(tools, list):
            raise ChatRequestError("tools must be a list of function definitions")
        atem = self.dialect == "muse_atem"
        muse_native = atem and arch == "muse-glimmer"
        function = _muse_function if atem else _tool_function
        if atem:
            self.muse_tools = list(tools or [])
            tools = _muse_call_tools(self.muse_tools)
        names = [function(t)["name"] for t in tools or []]
        if len(set(names)) != len(names):
            raise ChatRequestError("Tool names must be unique")
        for tool in tools or []:
            if not isinstance(tool["function"].get("parameters", {}), dict):
                raise ChatRequestError("Tool parameters must be a JSON schema object")
        if choice is None:
            choice = "auto" if names else "none"
        if isinstance(choice, dict):
            name = function(choice)["name"]
            if name not in names:
                raise ChatRequestError("tool_choice names an undeclared function")
            # Keep the original declaration, including its argument schema.
            tools = [tool for tool in tools if tool["function"]["name"] == name]
            instruction = "Call the function " + name + "."
        elif choice == "required" and names:
            instruction = "Call at least one of the listed functions."
        elif choice == "auto" and (names or muse_native):
            instruction = "Call a listed function when needed."
        elif choice == "none":
            instruction = "Answer directly without calling a function."
        else:
            raise ChatRequestError("tool_choice must select an available function, auto, required or none")
        self.call_tools = tools if choice != "none" else []
        inkling_native = self.dialect == "inkling2" and arch in INKLING2_ARCHS
        # DeepSeek-V4.1 renders tool calls, tool results and the tool list itself, exactly as chat_template.jinja
        # (merging and reordering tool results, see _format_deepseek41_segments). Other architectures driven with
        # --tool-dialect deepseek_dsml get the same DSML text inside their own turns.
        dsml = self.dialect == "deepseek_dsml"
        dsml_native = dsml and arch == "deepseek41"
        # Mistral v15 templates write [TOOL_CALLS]name[ARGS]{...} per call, not one JSON list. NemoChonk also gets
        # its tool list and results in the template's own turns, see _format_nemochonk_segments.
        mistral_v15 = self.dialect == "mistral_deepseek" and (_MISTRAL_ARGS in self.template or arch == "nemochonk")
        nemochonk_native = self.dialect == "mistral_deepseek" and arch == "nemochonk"
        out = []
        id_names = {}
        for msg in messages:
            m = dict(msg)
            calls = m.get("tool_calls")
            if calls is not None:
                rendered = []
                mistral_calls = []
                dsml_calls = []
                for call in calls:
                    fn = function(call)
                    args = _history_arguments(fn)
                    cid = call.get("id")
                    if cid is not None:
                        if not isinstance(cid, str):
                            raise ChatRequestError("Tool call IDs must be strings")
                        id_names[cid] = fn["name"]
                    if mistral_v15:
                        # The template writes an argument string as it is; args above only validated it.
                        raw = fn.get("arguments")
                        raw = raw if isinstance(raw, str) else _template_tojson(args)
                        try:
                            raw.encode("utf-8", "strict")
                        except UnicodeEncodeError as exc:
                            raise ChatRequestError("Tool call arguments contain an invalid Unicode surrogate") from exc
                        rendered.append(self.marker("[TOOL_CALLS]") + fn["name"] + self.marker(_MISTRAL_ARGS) + raw)
                    elif self.dialect == "mistral_deepseek" and tool_markers(self.dialect, self.template)[0] == "[TOOL_CALLS]":
                        entry = {"name": fn["name"], "arguments": args}
                        if cid is not None:
                            entry["id"] = cid
                        mistral_calls.append(entry)
                    elif dsml:
                        dsml_calls.append((fn["name"], args))
                    elif not inkling_native and not muse_native:
                        rendered.append(self.call(fn["name"], args))
                if not inkling_native and not dsml_native and not muse_native:
                    m.pop("tool_calls")
                    if mistral_calls:
                        rendered = [self.marker("[TOOL_CALLS]"), _tool_json(mistral_calls)]
                    elif dsml_calls:
                        rendered = [self.marked(_dsml_calls_segments(dsml_calls))]
                    elif rendered and self.dialect == "mistral_deepseek" and not mistral_v15:
                        rendered = [self.marker(_DEEPSEEK_GROUP[0]), *rendered, self.marker(_DEEPSEEK_GROUP[1])]
                    content = m.get("content") or ""
                    if isinstance(content, list):
                        m["content"] = [*content, {"type": "text", "text": "".join(rendered)}]
                    elif isinstance(content, str):
                        m["content"] = content + "".join(rendered)
                    else:
                        raise ChatRequestError("Assistant tool call history requires text or content parts")
            if m.get("role") == "tool":
                cid, name = _check_tool_result(m)
                name = name or id_names.get(cid)
                if muse_native:
                    if not (name or cid):
                        raise ChatRequestError("A Muse tool result needs a name or tool_call_id")
                    if not isinstance(m["content"], (str, list)):
                        raise ChatRequestError("A Muse tool result needs text or content parts")
                elif inkling_native:
                    m["name"] = name
                elif dsml_native:
                    pass  # a <tool_result> block of the merged user turn
                elif nemochonk_native:
                    # Bare [TOOL_RESULTS]content[/TOOL_RESULTS]. Text and content parts stay as sent; other JSON is
                    # written as JSON text.
                    content = m["content"]
                    if not isinstance(content, str) and not (isinstance(content, list) and all(
                            isinstance(p, str) or (isinstance(p, dict) and isinstance(p.get("type"), str))
                            for p in content)):
                        m["content"] = _template_tojson(content)
                elif dsml:
                    # The template's bare <tool_result>...</tool_result>, with no JSON envelope.
                    content = m.get("content")
                    left, right = self.marker("<tool_result>"), self.marker("</tool_result>")
                    if isinstance(content, list):
                        content = [{"type": "text", "text": left}, *content, {"type": "text", "text": right}]
                    else:
                        content = left + (content if isinstance(content, str) else _template_tojson(content)) + right
                    m = {"role": "user", "content": content}
                elif self.dialect == "gemma4" and arch == "gemma4" and not isinstance(m.get("content"), list):
                    content = m.get("content")
                    if isinstance(content, str):
                        try:
                            content = json.loads(content)
                        except ValueError:
                            pass
                    value = content if isinstance(content, dict) else {"value": content}
                    m = {"role": "tool", "content": self.marker("<|tool_response>") + "response:" +
                         (name or "") + self.gemma_value(value, self.marker) + self.marker("<tool_response|>")}
                else:
                    # Native TC and several architecture templates accept only user/assistant turns.
                    role = "tool" if (not native and arch.startswith("qwen") and self.dialect == "chatml_qwen") else "user"
                    tags = {"chatml_qwen": ("<tool_response>", "</tool_response>"),
                            "lfm3": ("<|tool_response_start|>", "<|tool_response_end|>"),
                            "gemma4": ("<|tool_response>", "<tool_response|>"),
                            "mistral_deepseek": ("[TOOL_RESULTS]", "[/TOOL_RESULTS]")}
                    left, right = tags.get(self.dialect, ("", ""))
                    if self.dialect == "mistral_deepseek" and "tool▁call▁begin" in self.template:
                        left, right = "<｜tool▁output▁begin｜>", "<｜tool▁output▁end｜>"
                    result = {"tool_call_id": cid, "name": name}
                    content = m.get("content")
                    if isinstance(content, list):
                        # Keep image parts intact for vision registration and place
                        # each returned token range alongside the text it belongs to.
                        content = [{"type": "text", "text": self.marker(left) + _tool_json(result) + "\n"},
                                   *content, {"type": "text", "text": self.marker(right)}]
                    else:
                        content = self.marker(left) + _tool_json({**result, "content": content}) + self.marker(right)
                    m = {"role": role, "content": content}
            out.append(m)
        if muse_native:
            return out  # Keep ATEM history and multimodal results structured until image marking.
        if nemochonk_native:
            _order_tool_results(messages, out)
            if names:
                self.mistral_tools = list(tools)
                if choice != "auto":  # The template has no tool_choice; the default renders the tool list alone.
                    head = out[0] if out and out[0].get("role") in ("system", "developer") else None
                    content = head.get("content") if head else None
                    if head is None:
                        out.insert(0, {"role": "system", "content": instruction})
                    elif isinstance(content, list):
                        out[0] = {**head, "content": [*content, {"type": "text", "text": "\n\n" + instruction}]}
                    else:
                        out[0] = {**head, "content": content + "\n\n" + instruction if content else instruction}
            return out
        if names and dsml:
            # The template has no tool_choice; the default (auto) renders the tool list alone.
            note = "" if choice == "auto" else instruction
            head = out[0] if out and out[0].get("role") in ("system", "developer") else None
            if dsml_native:
                self.dsml_tools = list(tools or [])
                text, extra = note, ("\n\n" + note if note else "")
            else:
                text = self.marked(_dsml_tools_segments(tools or [])) + ("\n\n" + note if note else "")
                extra = text
            if not text:
                return out
            if head is None:
                out.insert(0, {"role": "system", "content": text})
            elif isinstance(head.get("content"), list):
                out[0] = {**head, "content": [*head["content"], {"type": "text", "text": text}]}
            elif dsml_native and not head.get("content"):
                out[0] = {**head, "content": text}
            else:
                out[0] = {**head, "content": (head.get("content") or "") + extra}
            return out
        if names:
            if inkling_native:
                self.inkling_tools = tools
                system = instruction
            else:
                schemas = _tool_json(tools)
                if self.dialect == "chatml_qwen":
                    schemas = "<tools>\n" + schemas + "\n</tools>"
                elif self.dialect == "gemma4":
                    declarations = []
                    for tool in tools:
                        fn = tool["function"]
                        schema = {"description": fn.get("description", ""), "parameters": fn.get("parameters", {})}
                        declarations.append(self.marker("<|tool>") + "declaration:" + fn["name"] +
                                            self.gemma_value(schema, self.marker) + self.marker("<tool|>"))
                    schemas = "\n".join(declarations)
                elif self.dialect == "mistral_deepseek" and "tool▁call▁begin" not in self.template:
                    schemas = self.marker("[AVAILABLE_TOOLS]") + schemas + self.marker("[/AVAILABLE_TOOLS]")
                system = "Available functions:\n" + schemas + "\n" + instruction
            if self.call_tools:
                example_name = self.call_tools[0]["function"]["name"]
                system += "\nFunction call format:\n" + self.call(example_name, {}, example=True)
            if out and out[0].get("role") == "system" and isinstance(out[0].get("content"), str):
                out[0] = {**out[0], "content": out[0]["content"] + "\n\n" + system}
            else:
                out.insert(0, {"role": "system", "content": system})
        return out


def _non_greedy_params(req: dict[str, Any]) -> list[str]:
    requested = []
    for name, compare, neutral in (
        ("temperature", operator.gt, 0), ("top_p", operator.lt, 1),
        ("top_k", operator.gt, 0), ("min_p", operator.gt, 0),
        ("repetition_penalty", operator.ne, 1), ("presence_penalty", operator.ne, 0),
        ("frequency_penalty", operator.ne, 0),
    ):
        value = req.get(name)
        if value is None:
            continue
        if type(value) not in (int, float):
            raise ChatRequestError(f"{name} must be a number")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ChatRequestError(f"{name} must be a finite number")
        if compare(value, neutral):
            requested.append(name)
    if requested and req.get("seed") is not None:
        requested.append("seed")
    return requested


def _sampling_command(req: dict[str, Any]) -> bytes | None:
    """Validate a capable worker's request before sending HTTP/SSE headers."""
    def number(name: str, default: float) -> float:
        value = req.get(name)
        if value is None:
            return default
        max_float32 = float.fromhex("0x1.fffffep+127")
        if type(value) not in (float, int) or not -max_float32 <= value <= max_float32:
            raise ChatRequestError(f"{name} must be a finite float32 number")
        # strtof in the native command parser rejects underflow (ERANGE).
        if value and abs(value) < 2**-126:
            raise ChatRequestError(f"{name} is too small for the native sampler")
        return float(value)

    def integer(name: str, default: int, low: int, high: int) -> int:
        value = req.get(name)
        if value is None:
            return default
        if type(value) is not int or not low <= value <= high:
            raise ChatRequestError(f"{name} must be an integer between {low} and {high}")
        return value

    top_p = number("top_p", 1.0)
    top_k = integer("top_k", 0, -1, 2**31 - 1)
    min_p = number("min_p", 0.0)
    rep = number("repetition_penalty", 1.0)
    rep_n = integer("rep_n", 64, -1, 2**31 - 1)
    rep_n = integer("repetition_last_n", rep_n, -1, 2**31 - 1)
    if req.get("rep_n") is not None and req["rep_n"] != rep_n:
        raise ChatRequestError("rep_n and repetition_last_n must agree")
    seed = integer("seed", 0, 0, 2**64 - 1)
    if not 0 < top_p <= 1:
        raise ChatRequestError("top_p must be in (0, 1]")
    if not 0 <= min_p < 1 or struct.unpack("f", struct.pack("f", min_p))[0] == 1.0:
        raise ChatRequestError("min_p must be in [0, 1)")
    if rep <= 0:
        raise ChatRequestError("repetition_penalty must be positive")
    filters = top_p < 1 or top_k > 0 or min_p > 0 or rep != 1
    temp = number("temperature", 1.0 if filters else 0.0)
    if temp < 0:
        raise ChatRequestError("temperature must be nonnegative")
    if temp == 0 and rep == 1.0:
        return None
    if temp > 0 and req.get("seed") is None:
        seed = secrets.randbits(63)
    return (f"S temp={temp} top_p={top_p} top_k={top_k} min_p={min_p} "
            f"rep={rep} rep_n={rep_n} seed={seed}\n").encode("ascii")


def _worker_forbids_exclusive_f(engine: Any, scheduler: Any | None = None) -> bool:
    """True when a multi-slot worker rejects single-sequence exclusive F/G commands (#793).

    DeepSeek-V4.1's multi-slot graph (wide_slots_ > 1) enforces WC/W-only execution in
    check_chunk() and rejects exclusive F/G with an error that triggers worker recovery.
    Other wide graphs (Qwen4, Gemma4, Dense, Muse, Inkling2) support draining wide slots
    for exclusive F/G unless their @@CAP explicitly advertises exclusive_f=0.
    """
    caps = getattr(engine, "capabilities", None) or {}
    if caps.get("exclusive_f") == "0":
        return True
    slots = int(getattr(engine, "slots", 1) or 1)
    return (slots > 1 or scheduler is not None) and getattr(engine, "arch", "") == "deepseek41"


def _wide_sampling_available(engine: Any, scheduler: Any | None) -> bool:
    """True when non-greedy sampling runs natively on wide slots (WS) without exclusive F/G."""
    if scheduler is None:
        return False
    return bool(getattr(scheduler, "wide_sampling_enabled", False)
                or getattr(engine, "supports_wide_sampling", False))


def _worker_can_sample(engine: Any, scheduler: Any | None) -> bool:
    """True when a replica can actually execute non-greedy sampling without hitting a forbidden route."""
    if _worker_forbids_exclusive_f(engine, scheduler):
        return _wide_sampling_available(engine, scheduler)
    return bool(getattr(engine, "supports_sampling", False) or _wide_sampling_available(engine, scheduler))


def _exclusive_f_rejection_reason(
    engine: Any,
    scheduler: Any | None,
    *,
    has_sampling: bool = False,
    has_json: bool = False,
    has_images: bool = False,
) -> str | None:
    """Return a client-facing error when a request requires exclusive F/G on a worker that forbids it."""
    if not _worker_forbids_exclusive_f(engine, scheduler):
        return None
    reasons: list[str] = []
    if has_sampling and not _wide_sampling_available(engine, scheduler):
        reasons.append("non-greedy sampling (wide_sampling=0)")
    if has_json:
        reasons.append("constrained JSON/grammar output")
    if has_images:
        reasons.append("native image input")
    if not reasons:
        return None
    arch = getattr(engine, "arch", "this") or "this"
    slots = int(getattr(engine, "slots", 1) or 1)
    joined = ", ".join(reasons)
    return (
        f"This multi-slot {arch} worker (slots={slots}) cannot run exclusive single-sequence F/G decoding "
        f"required for {joined}; use greedy decoding on multi-slot workers or start the worker with --slots 1"
    )


# Qwen4 official reasoning efforts (chat_template.jinja: off | low | high | xhigh) and accepted aliases.
QWEN4_EFFORTS = ("off", "low", "high", "xhigh")
_QWEN4_EFFORT_ALIASES = {
    "none": "off", "off": "off", "disabled": "off", "false": "off", "0": "off", "no": "off",
    "minimal": "low", "low": "low",
    "medium": "high", "high": "high", "on": "high", "true": "high", "1": "high", "yes": "high", "enabled": "high",
    "xhigh": "xhigh", "max": "xhigh", "ultra": "xhigh",
}


def normalize_reasoning_effort(value: Any) -> str | None:
    """Map an OpenAI/HF reasoning_effort value onto off|low|high|xhigh (None = unset, ValueError = unknown)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "high" if value else "off"
    s = str(value).strip().lower()
    if not s:
        return None
    eff = _QWEN4_EFFORT_ALIASES.get(s)
    if eff is None:
        raise ChatRequestError(
            f"Unsupported reasoning_effort {value!r}; expected one of off, low, high, xhigh "
            "(aliases: none/disabled, minimal, medium, max/ultra)"
        )
    return eff


def _parse_strict_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "on", "yes"):
            return True
        if low in ("false", "0", "off", "no"):
            return False
    raise ChatRequestError(f"Unsupported boolean value for {field!r}: {value!r}")


def _thinking_explicitly_disabled(req: dict[str, Any]) -> bool:
    """True when the caller explicitly requested thinking=disabled / enable_thinking=False / reasoning.effort=none."""
    ctk = req.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    for source, key in ((ctk, "enable_thinking"), (req, "enable_thinking"), (ctk, "thinking"), (req, "thinking")):
        val = source.get(key)
        if val is not None:
            return not _parse_thinking_flag(val, key)
    raw_effort: Any = None
    for src in (ctk.get("reasoning_effort"), req.get("reasoning_effort")):
        if src is not None and str(src).strip():
            raw_effort = src
            break
    if raw_effort is None:
        reasoning = req.get("reasoning")
        if isinstance(reasoning, dict) and reasoning.get("effort") is not None:
            raw_effort = reasoning.get("effort")
    if raw_effort is None:
        return False
    if isinstance(raw_effort, bool):
        return not raw_effort
    if isinstance(raw_effort, (int, float)):
        return float(raw_effort) == 0.0
    if isinstance(raw_effort, str):
        return raw_effort.strip().lower() in _THINKING_EFFORT_OFF
    return False


def _resolve_reasoning_effort(req: dict[str, Any], *, muse: bool = False) -> str:
    """Wave-8G Qwen4 (qwen4exp) effort: off | low | high | xhigh, rendered as the official system turn.

    enable_thinking=False -> off; enable_thinking=True -> the explicit effort if it is not off, else high;
    reasoning_effort (chat_template_kwargs, top level, or OpenAI `reasoning.effort`) otherwise.
    Unspecified -> off, the same default as _resolve_thinking (never silently raised).
    """
    ctk = req.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    raw_effort: Any = None
    for src in (ctk.get("reasoning_effort"), req.get("reasoning_effort")):
        if src is not None and str(src).strip():
            raw_effort = src
            break
    if raw_effort is None:
        reasoning = req.get("reasoning")
        if isinstance(reasoning, dict) and reasoning.get("effort") is not None:
            raw_effort = reasoning.get("effort")
    # ATEM keeps medium distinct and defaults to xhigh. Its lowest strength is low.
    effort = "medium" if muse and str(raw_effort).strip().lower() == "medium" else normalize_reasoning_effort(raw_effort)

    thinking: Any = None
    thinking_field = "enable_thinking"
    for source, key in ((ctk, "enable_thinking"), (req, "enable_thinking"), (ctk, "thinking"), (req, "thinking")):
        if source.get(key) is not None:
            thinking = source[key]
            thinking_field = key
            break
    if thinking is not None:
        # An explicit enable_thinking/thinking switch wins on conflict (as _resolve_thinking always let it).
        if not _parse_thinking_flag(thinking, thinking_field):
            return "low" if muse else "off"
        return effort if effort not in (None, "off") else "high"
    if muse:
        if effort == "off" or (effort is None and str(req.get("model") or "").lower().endswith("-chat")):
            return "low"
        return effort or "xhigh"
    if effort is not None:
        return effort
    return "off"


# The efforts of the NemoChonk template's [MODEL_SETTINGS] block, and the accepted aliases.
_NEMOCHONK_EFFORTS = {
    "minimal": "low", "low": "low", "medium": "high", "high": "high", "on": "high", "enabled": "high", "true": "high",
    "yes": "high", "1": "high", "xhigh": "max", "max": "max",
}


def _resolve_nemochonk_thinking(req: dict[str, Any], json_cmd: bytes | None) -> tuple[str, str, bool]:
    """(mode, effort, suppress) for one chat request.

    mode is how the prompt ends: "open" ([THINK]), "closed" ([THINK][/THINK]) or "auto" (the bare template, where the
    model decides). effort is the low|high|max of [MODEL_SETTINGS]. suppress drops reasoning written anyway. An
    explicit enable_thinking/thinking switch wins over reasoning_effort, as in _resolve_reasoning_effort.

    With no switch and no effort, "auto" deliberately sends effort "low" where the template defaults to "high": it
    keeps ordinary coding and tool turns fast. Ask for "high" with reasoning_effort or enable_thinking.
    """
    closed = ("closed", "low", True)
    if json_cmd is not None:
        return closed
    ctk = req.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    reasoning = req.get("reasoning")
    enabled: bool | None = None
    for source, key in ((ctk, "enable_thinking"), (req, "enable_thinking"), (ctk, "thinking"), (req, "thinking")):
        if source.get(key) is not None:
            enabled = _parse_thinking_flag(source[key], key)
            break
    effort: str | None = None
    for raw in (ctk.get("reasoning_effort"), req.get("reasoning_effort"),
                reasoning.get("effort") if isinstance(reasoning, dict) else None):
        if raw is None or not str(raw).strip():
            continue
        level = str(raw).strip().lower()  # True/False and 0/1 spell the switch names
        if level in _THINKING_EFFORT_OFF:
            enabled = False if enabled is None else enabled
        elif level in _THINKING_EFFORT_ON:
            enabled = True if enabled is None else enabled
            effort = _NEMOCHONK_EFFORTS[level]
        else:
            raise ChatRequestError(f"Unsupported reasoning_effort {raw!r}; expected none/off/disabled/0 or "
                                   "minimal/low/medium/high/xhigh/max/on/1")
        break
    if enabled is None and str(req.get("model") or "").lower().endswith("-chat"):
        enabled = False
    if enabled is None:
        return "auto", "low", False
    return ("open", effort or "high", False) if enabled else closed


def _nemochonk_json_schema(json_cmd: bytes | None) -> dict[str, Any] | None:
    """The json_schema entry of [MODEL_SETTINGS] for a J command of _parse_structured_output, as in the template."""
    if json_cmd is None:
        return None
    schema = json_cmd.partition(b"J schema_hex ")[2]
    return json.loads(bytes.fromhex(schema.decode("ascii"))) if schema else {
        "anyOf": [{"type": "object"}, {"type": "array"}]}


def _resolve_preserve_thinking(req: dict[str, Any]) -> bool:
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("preserve_thinking") is not None:
        return _parse_strict_bool(ctk["preserve_thinking"], "preserve_thinking")
    return True


def _render_reasoning(value: Any) -> str:
    """chat_template.jinja render_reasoning: string, list of strings/{type: text} parts, else JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in (None, "text"):
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "".join(parts)
    return json.dumps(value, ensure_ascii=False)


def _format_qwen4_segments(
    messages: list[dict[str, Any]],
    effort: str,
    preserve_thinking: bool,
    msg_text: Any,
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """Official Qwen4 chat_template.jinja (text-only subset) as (segment_text, allow_special) pairs.

    <|im_start|>system\\nReasoning effort is set to {effort}.<|im_end|>\\n, then system/developer/user turns
    verbatim, assistant turns as <think>{reasoning}</think>{content} (both trimmed), tool turns with the
    template's trailing newline, and the generation prompt <|im_start|>assistant\\n<think> (+ </think> when
    effort is off). Role header + body share one allow_special=False segment so the ids equal the
    tokenization of the flat template string.
    """
    if effort not in QWEN4_EFFORTS:
        raise ChatRequestError(f"Unsupported Qwen4 reasoning effort {effort!r}")
    segs: list[tuple[str, bool]] = []

    def turn(body: str) -> None:
        segs.append(("<|im_start|>", True))
        segs.append((body, False))
        segs.append(("<|im_end|>", True))
        segs.append(("\n", False))

    turn(f"system\nReasoning effort is set to {effort}.")
    for m in messages:
        if not isinstance(m, dict):
            raise ChatRequestError("Each message must be a JSON object")
        raw_role = m.get("role")
        if not isinstance(raw_role, str) or not raw_role.strip():
            raise ChatRequestError(f"Unsupported or missing message role {raw_role!r}")
    last_user = -1
    if not preserve_thinking:
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                last_user = i
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "developer":
            role = "system"
        if role in ("system", "user"):
            turn(f"{role}\n{msg_text(m)}")
        elif role == "assistant":
            if not preserve_thinking and i < last_user:
                reasoning = ""
            elif "reasoning_content" in m:
                reasoning = _render_reasoning(m.get("reasoning_content")).strip()
            elif "reasoning" in m:
                reasoning = _render_reasoning(m.get("reasoning")).strip()
            else:
                reasoning = ""
            content = msg_text(m).strip()
            segs.append(("<|im_start|>", True))
            segs.append(("assistant\n", False))
            segs.append(("<think>", True))
            if reasoning:
                segs.append((reasoning, False))
            segs.append(("</think>", True))
            if content:
                segs.append((content, False))
            segs.append(("<|im_end|>", True))
            segs.append(("\n", False))
        elif role == "tool":
            turn(f"tool\n{msg_text(m)}\n")
        else:
            raise ChatRequestError(
                f"Unexpected message role {role!r}; supported roles are system, developer, user, assistant and tool"
            )
    segs.append(("<|im_start|>", True))
    segs.append(("assistant\n", False))
    segs.append(("<think>", True))
    started_in_think = effort != "off"
    if not started_in_think:
        segs.append(("</think>", True))
    return segs, ["<|im_end|>", "<|endoftext|>"], started_in_think


INKLING2_ARCHS = ("inkling2", "inkling2_loop")
# Inkling-2-Mini chat_template.jinja effort_map (the GGUF's tokenizer.chat_template); unset -> 0.9.
_INKLING_EFFORT_MAP = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
_INKLING_EFFORT_ALIASES = {"off": "none", "disabled": "none", "false": "none", "no": "none", "0": "none"}
_INKLING_ROLE_TOKEN = {"user": "<|message_user|>", "assistant": "<|message_model|>",
                       "system": "<|message_system|>", "tool": "<|message_tool|>"}


def _resolve_inkling_effort(req: dict[str, Any]) -> float:
    """Inkling-2 thinking effort in [0, 0.99], with the pre-M9 server.py precedence: thinking switched off
    (enable_thinking/thinking false, thinking.type=disabled) or a "<model>-chat" name -> none; else reasoning_effort
    (named or numeric; chat_template_kwargs, top level, or reasoning.effort); else the template default 0.9."""
    ctk = req.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    thinking = req.get("thinking")
    off = False
    for val, name in ((req.get("enable_thinking"), "enable_thinking"), (ctk.get("enable_thinking"), "enable_thinking"),
                      (thinking if not isinstance(thinking, dict) else None, "thinking")):
        if val is not None and not _parse_strict_bool(val, name):
            off = True
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        off = True
    if off or str(req.get("model") or "").endswith("-chat"):
        return 0.0
    raw: Any = ctk.get("reasoning_effort", req.get("reasoning_effort"))
    if isinstance(req.get("reasoning"), dict) and req["reasoning"].get("effort") is not None:
        raw = req["reasoning"]["effort"]
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 0.9
    if isinstance(raw, bool):
        raise ChatRequestError(f"Unsupported reasoning_effort {raw!r} for Inkling-2")
    if isinstance(raw, (int, float)):
        num = float(raw)
    else:
        key = str(raw).strip().lower()
        key = _INKLING_EFFORT_ALIASES.get(key, key)
        if key not in _INKLING_EFFORT_MAP:
            raise ChatRequestError(
                f"Unknown reasoning_effort {raw!r}; expected one of {', '.join(_INKLING_EFFORT_MAP)} or a number in [0, 0.99]"
            )
        num = _INKLING_EFFORT_MAP[key]
    if not (0.0 <= num <= 0.99):
        raise ChatRequestError("reasoning_effort must be in [0.0, 0.99]")
    return num


def _format_inkling2_segments(
    messages: list[dict[str, Any]], effort: float, tools: Any = None, *, tool_dialect: str = "none",
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """Inkling turns have no generation prompt. The model writes its own message head."""
    segs: list[tuple[str, bool]] = []
    if tools:
        if tool_dialect != "inkling2":
            raise ChatRequestError("Inkling tool declarations require an active Inkling tool dialect")
        specs = [{"description": fn.get("description", ""), "name": fn["name"],
                  "parameters": fn.get("parameters", {}), "type": "function"}
                 for fn in map(_tool_function, tools)]
        segs += [("<|message_system|>", True), ("tool_declare", False), ("<|content_xml|>", True),
                 (json.dumps(specs, sort_keys=True, separators=(",", ":")), False), ("<|end_message|>", True)]
    eff_txt = "0" if effort == 0.0 else repr(float(effort))

    def emit_effort() -> None:
        segs.append(("<|message_system|><|content_text|>", True))
        segs.append((f"Thinking effort level: {eff_txt}", False))
        segs.append(("<|end_message|>", True))

    effort_emitted = False
    for m in messages:
        role = str(m.get("role") or "")
        if role not in _INKLING_ROLE_TOKEN:
            raise ChatRequestError(f"Unknown message role: {role}")
        if not effort_emitted and role != "system":
            emit_effort()
            effort_emitted = True
        calls = m.get("tool_calls") if role == "assistant" else None
        if calls and tool_dialect != "inkling2":
            raise ChatRequestError("Assistant tool_calls require an active tool dialect")
        name = str(m.get("name") or "") if role in ("tool", "assistant") else ""
        if role == "tool" and not name and m.get("tool_call_id"):
            raise ChatRequestError("tool messages need a name for Inkling-2 in universal_server")

        def head(kind: str) -> None:
            segs.append((_INKLING_ROLE_TOKEN[role], True))
            if name:
                segs.append((name, False))
            segs.append((kind, True))

        rc = m.get("reasoning_content") if role == "assistant" else None
        if rc:
            head("<|content_thinking|>")
            segs.append((str(rc), False))
            segs.append(("<|end_message|>", True))
        content = m.get("content")
        if content is None:
            pass  # The template renders no text part for a missing/null content.
        elif isinstance(content, str):
            text = content
            if text or not (role == "assistant" and (rc or calls)):
                head("<|content_text|>")
                segs.append((text, False))
                segs.append(("<|end_message|>", True))
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    text = part
                elif isinstance(part, dict) and part.get("type", "text") in ("text", "input_text"):
                    text = part.get("text") if isinstance(part.get("text"), str) else ""
                elif isinstance(part, dict) and part.get("type") in ("image", "input_image", "image_url"):
                    raise ChatRequestError("Image parts must be prepared by a vision-enabled worker")
                else:
                    ptype = part.get("type") if isinstance(part, dict) else type(part).__name__
                    raise UnsupportedInput(f"Unsupported content part type: {ptype}")
                if isinstance(text, _PictureMarker) and role not in ("user", "tool"):
                    raise ChatRequestError("This chat template accepts images only in user and tool turns")
                head("<|content_image|>" if isinstance(text, _PictureMarker) else "<|content_text|>")
                segs.append((text, False))
                segs.append(("<|end_message|>", True))
        else:
            raise ChatRequestError("message content must be a string or a list of parts")
        for call in calls or []:
            fn = _tool_function(call)
            segs += [("<|message_model|>", True), (fn["name"], False), ("<|content_invoke_tool_json|>", True),
                     (_tool_json({"name": fn["name"], "args": _history_arguments(fn)}), False),
                     ("<|end_message|>", True)]
        if role == "assistant":
            segs.append(("<|content_model_end_sampling|>", True))
    if not effort_emitted:
        emit_effort()
    return segs, ["<|content_model_end_sampling|>"], False


# DeepSeek-V4.1 chat_template.jinja effort_map: the named OpenAI levels map like DeepSeek's Chat Completions adapter;
# an integer 1..100 is used as is; unset is "high". "none" also turns thinking off unless thinking is set explicitly.
DEEPSEEK41_EFFORT_MAP = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
_DEEPSEEK41_EFFORT_ALIASES = {"off": "none", "disabled": "none"}
_DS41_BOS, _DS41_EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
_DS41_IMAGE_TYPES = ("image", "image_url", "input_image")


def _deepseek41_effort(raw: Any) -> tuple[str | None, int]:
    """(named level or None, budget 1..100) for one reasoning_effort value; None or blank is high (75)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "high", DEEPSEEK41_EFFORT_MAP["high"]
    if isinstance(raw, str):
        key = raw.strip().lower()
        key = _DEEPSEEK41_EFFORT_ALIASES.get(key, key)
        if key in DEEPSEEK41_EFFORT_MAP:
            return key, DEEPSEEK41_EFFORT_MAP[key]
        if key.isascii() and key.isdecimal() and len(key) <= 3 and 1 <= int(key) <= 100:
            return None, int(key)
    elif type(raw) is int and 1 <= raw <= 100:
        return None, raw
    raise ChatRequestError(
        f"Unsupported reasoning_effort {raw!r} for DeepSeek-V4.1; expected none, minimal, low, medium, high, "
        "xhigh, max or an integer 1..100")


def _resolve_deepseek41_thinking(req: dict[str, Any]) -> tuple[bool, int, bool]:
    """(thinking, budget, drop_thinking) for one DeepSeek-V4.1 chat request, as its chat_template.jinja decides.

    Thinking: chat_template_kwargs thinking_mode ("thinking" | "chat"), else its thinking, else its enable_thinking;
    then the request's thinking (a boolean, or DeepSeek/Anthropic {"type": "enabled" | "disabled"}) and
    enable_thinking (also set by the Ollama think and Anthropic thinking adapters). Unset: on, unless the effort is
    "none". Effort: chat_template_kwargs reasoning_effort, else the request's reasoning_effort, else OpenAI
    reasoning.effort (see DEEPSEEK41_EFFORT_MAP). drop_thinking (chat_template_kwargs, default true) drops the
    reasoning of turns before the last user turn when no tools are declared.
    """
    ctk = req.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    raw: Any = None
    for src in (ctk.get("reasoning_effort"), req.get("reasoning_effort")):
        if src is not None and not (isinstance(src, str) and not src.strip()):
            raw = src
            break
    reasoning = req.get("reasoning")
    if raw is None and isinstance(reasoning, dict):
        raw = reasoning.get("effort")
    effort, budget = _deepseek41_effort(raw)
    thinking: bool | None = None
    mode = ctk.get("thinking_mode")
    if mode is not None:
        if mode not in ("thinking", "chat"):
            raise ChatRequestError(f'Invalid thinking_mode {mode!r}; expected "thinking" or "chat"')
        thinking = mode == "thinking"
    else:
        for source, key in ((ctk, "thinking"), (ctk, "enable_thinking"), (req, "thinking"), (req, "enable_thinking")):
            value = source.get(key)
            if value is None:
                continue
            if isinstance(value, dict):
                kind = value.get("type")
                if kind not in ("enabled", "disabled", "adaptive"):
                    raise ChatRequestError("thinking.type must be enabled, disabled or adaptive")
                thinking = kind != "disabled"
            else:
                thinking = _parse_strict_bool(value, key)
            break
    if thinking is None:
        thinking = effort != "none"
    drop = ctk.get("drop_thinking")
    return thinking, budget, (True if drop is None else _parse_strict_bool(drop, "drop_thinking"))


def _deepseek41_blocks(content: Any) -> list[tuple[str, str]]:
    """Message content as the template's content blocks: [(kind, text)] with kind text or other.

    A string (or null) is one text block. Image parts must already be placeholders from the vision path;
    other part types render as the template's "[Unsupported <type>]".
    """
    if content is None or isinstance(content, str):
        return [("text", content or "")]
    if not isinstance(content, list):
        raise ChatRequestError("message content must be a string or a list of parts")
    blocks = []
    for part in content:
        if isinstance(part, str):
            blocks.append(("text", part))
            continue
        kind = part.get("type", "text") if isinstance(part, dict) else type(part).__name__
        if kind in ("text", "input_text"):
            blocks.append(("text", str(part.get("text") or "")))
        elif kind in _DS41_IMAGE_TYPES:
            raise ChatRequestError("Image parts must be prepared by a vision-enabled worker")
        else:
            blocks.append(("other", f"[Unsupported {kind}]"))
    return blocks


def _deepseek41_joined_text(content: Any) -> str:
    """joined_text: the text blocks of a system/assistant message joined by blank lines (others dropped)."""
    return "\n\n".join(text for kind, text in _deepseek41_blocks(content) if kind == "text")


def _deepseek41_tool_result(content: Any) -> str:
    """A tool result body: a string as is, parts joined by blank lines, any other JSON value as template JSON."""
    if content is None or isinstance(content, (str, list)):
        return "\n\n".join(text for _, text in _deepseek41_blocks(content))
    return _template_tojson(content)


def _format_deepseek41_segments(
    messages: list[dict[str, Any]], *, thinking: bool = True, budget: int = DEEPSEEK41_EFFORT_MAP["high"],
    drop_thinking: bool = True, tools: list | None = None, has_tools: bool | None = None,
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """DeepSeek-V4.1 chat_template.jinja with add_generation_prompt, as (segment_text, allow_special) pairs.

    1. Tool results become <tool_result> blocks of a user turn; consecutive user turns and tool results merge into
       one user turn whose blocks are joined by blank lines. Declared tools attach to a leading system message (an
       empty one is created when absent) and render after its text. A developer message counts as system.
    2. Tool results in one merged turn follow the tool_calls order of the latest assistant message.
    3. <｜begin▁of▁sentence｜>; before the first message <｜System｜> (thinking or a system first message) and, when
       thinking, "Reasoning Effort: <budget> (...)\\n\\n"; user turns <｜User｜>; assistant turns
       [reasoning</think>]content[DSML calls]<｜end▁of▁sentence｜>. Assistant reasoning (reasoning_content, else
       thinking) is kept only when thinking and either drop_thinking is off, tools are declared, or the turn follows
       the last user turn. A user (or later system) turn followed by an assistant turn or the end gets
       <｜Assistant｜> then <think> (thinking) or </think> (chat).
    Template text (including the tool list and DSML framing) is special; message text, names of parameters, values
    and schema JSON never are. Returns (segments, stop strings, started_in_think).
    """
    if type(budget) is not int or not 1 <= budget <= 100:
        raise ChatRequestError("DeepSeek-V4.1 reasoning effort must be an integer 1..100")
    msgs: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            raise ChatRequestError("Each message must be a JSON object")
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role in ("tool", "user"):
            if role == "tool":
                blocks = [{"kind": "tool_result", "id": m.get("tool_call_id") or "",
                           "text": _deepseek41_tool_result(m.get("content"))}]
            else:
                blocks = [{"kind": kind, "text": text} for kind, text in _deepseek41_blocks(m.get("content"))]
            if msgs and msgs[-1]["role"] == "user":
                msgs[-1]["blocks"].extend(blocks)
            else:
                msgs.append({"role": "user", "blocks": blocks})
        elif role in ("system", "assistant", "latest_reminder"):
            msgs.append({**m, "role": role})
        else:
            raise ChatRequestError(f"Unexpected message role {role!r}; supported roles are system, developer, "
                                   "user, assistant and tool")
    if tools:
        if msgs and msgs[0]["role"] == "system":
            msgs[0] = {**msgs[0], "_tools": tools}
        else:
            msgs.insert(0, {"role": "system", "content": "", "_tools": tools})
    ids: list[Any] = []
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            ids = []
            for call in m["tool_calls"] if isinstance(m["tool_calls"], list) else []:
                call = call if isinstance(call, dict) else {}
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                ids.append(call.get("id") or fn.get("id", ""))
        elif m["role"] == "user" and sum(b["kind"] == "tool_result" for b in m["blocks"]) > 1:
            def order(block: dict, ids: list = ids) -> int:
                index = 0
                for i, call_id in enumerate(ids):
                    if call_id and call_id == block["id"]:
                        index = i
                return index
            ordered = iter(sorted((b for b in m["blocks"] if b["kind"] == "tool_result"), key=order))
            m["blocks"] = [next(ordered) if b["kind"] == "tool_result" else b for b in m["blocks"]]
    last_user = -1
    for i, m in enumerate(msgs):
        starts = m["role"] == "system" and i > 0
        if m["role"] == "user":
            starts = not m["blocks"] or any(b["kind"] == "text" for b in m["blocks"])
        if starts:
            last_user = i
    effective_drop = drop_thinking and not (bool(tools) if has_tools is None else has_tools)

    segs: list[tuple[str, bool]] = [(_DS41_BOS, True)]
    started_in_think = False
    for idx, m in enumerate(msgs):
        role = m["role"]
        if idx == 0:
            if thinking or role == "system":
                segs.append(("<｜System｜>", True))
            if thinking:
                segs.append((f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough "
                             "the reasoning)\n\n", True))
        if role == "system":
            if idx > 0:
                segs.append(("<｜System｜>", True))
            segs.append((_deepseek41_joined_text(m.get("content")), False))
            if m.get("_tools"):
                segs += _dsml_tools_segments(m["_tools"])
        elif role == "user":
            segs.append(("<｜User｜>", True))
            for i, block in enumerate(m["blocks"]):
                if i:
                    segs.append(("\n\n", False))
                if block["kind"] == "tool_result":
                    segs += [("<tool_result>", True), (block["text"], False), ("</tool_result>", True)]
                else:
                    segs.append((block["text"], False))
        elif role == "latest_reminder":
            segs.append(("<｜latest_reminder｜>", True))
            segs.append((_deepseek41_joined_text(m.get("content")), False))
        else:
            if thinking and (not effective_drop or idx > last_user):
                rc = m.get("reasoning_content")
                segs.append((_render_reasoning(rc if rc is not None else m.get("thinking")), False))
                segs.append(("</think>", True))
            segs.append((_deepseek41_joined_text(m.get("content")), False))
            calls = m.get("tool_calls")
            if calls:
                if not isinstance(calls, list):
                    raise ChatRequestError("tool_calls must be a list on an assistant message")
                pairs = []
                for call in calls:
                    fn = _tool_function(call)
                    pairs.append((fn["name"], _history_arguments(fn)))
                segs += _dsml_calls_segments(pairs)
            if not m.get("wo_eos", False):
                segs.append((_DS41_EOS, True))
        last = idx == len(msgs) - 1
        if (last or msgs[idx + 1]["role"] in ("assistant", "latest_reminder")) and (
                role == "user" or (role == "system" and idx > 0)):
            think = thinking and (not effective_drop or idx >= last_user)
            segs.append(("<｜Assistant｜>" + ("<think>" if think else "</think>"), True))
            started_in_think = think and last
    return [s for s in segs if s[0]], [_DS41_EOS], started_in_think


QWEN35_ARCHS = ("qwen35", "qwen35moe")
QWEN35_CHAT_FRAMINGS = ("preserve", "official_trim")


def _qwen35_chat_framing(value: str) -> str:
    # argparse checks choices on CLI options, but only applies type to string defaults from the environment.
    if value not in QWEN35_CHAT_FRAMINGS:
        raise argparse.ArgumentTypeError(
            f"invalid framing {value!r}, expected preserve or official_trim (env B70_QWEN35_CHAT_FRAMING)")
    return value


def _format_nemochonk_segments(
    messages: list[dict[str, Any]],
    effort: str,
    think_mode: str,
    tools: list[dict] | None,
    msg_text: Callable[[dict[str, Any]], str],
    json_schema: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """The NemoChonk GGUF's chat_template (mistral_common v15, text subset) as (text, allow_special) pairs.

    Consecutive user or assistant messages are one turn, their texts joined by a blank line; an assistant turn ends
    with all its tool calls and one </s>. Tool results stand outside [INST]. The tool list and [MODEL_SETTINGS]
    precede the first user turn. Adjacent texts share one segment, so the ids equal those of the flat string.
    The template has no generation prompt: think_mode "open" appends [THINK], "closed" an empty [THINK][/THINK].
    A final assistant message with prefix=true is continued instead: no </s> and no think tail follow it.
    """
    if think_mode not in ("open", "closed", "auto"):
        raise ValueError(f"unknown NemoChonk think mode {think_mode!r}")
    segs: list[tuple[str, bool]] = [("<s>", True)]

    def text(body: str) -> None:
        if body and not segs[-1][1]:
            segs[-1] = (segs[-1][0] + body, False)
        elif body:
            segs.append((body, False))

    def block(tag: str, body: str) -> None:
        segs.append((f"[{tag}]", True))
        text(body)
        segs.append((f"[/{tag}]", True))

    def role_of(m: dict[str, Any]) -> str:
        role = str(m.get("role") or "user")
        return "system" if role == "developer" else role

    first_user = True
    continued = in_think = False  # the prompt ends in an unfinished assistant turn / in its open [THINK]
    for role, group in itertools.groupby(messages, key=role_of):
        turn = list(group)
        continued = in_think = False
        if role == "system":
            for m in turn:
                block("SYSTEM_PROMPT", msg_text(m))
        elif role == "user":
            if first_user:
                first_user = False
                if tools:
                    specs = []
                    for tool in tools:
                        fn = tool.get("function", tool)
                        specs.append({"type": "function", "function": {
                            "name": fn["name"], "description": fn.get("description") or "",
                            "parameters": fn.get("parameters") or {}}})
                    block("AVAILABLE_TOOLS", "[" + ", ".join(map(_template_tojson, specs)) + "]")
                settings = {} if json_schema is None else {"json_schema": json_schema}
                block("MODEL_SETTINGS", _template_tojson({**settings, "reasoning_effort": effort}))
            block("INST", "\n\n".join(filter(None, map(msg_text, turn))))
        elif role == "assistant":
            # Runs of ["text", body] and ["think" | "open", thought] per message; "open" has no [/THINK].
            runs: list[list[list[str]]] = []
            calls = ""
            for m in turn:
                run: list[list[str]] = []
                thought = m.get("reasoning_content") or m.get("reasoning")
                if isinstance(thought, str) and thought:
                    run.append(["think", thought])
                content = m.get("content")
                for part in content if isinstance(content, list) else [content]:
                    if isinstance(part, dict) and part.get("type") == "thinking":
                        if not isinstance(part.get("thinking"), str):
                            raise ChatRequestError("A thinking content part needs a thinking string")
                        run.append(["think" if part.get("closed", True) else "open", part["thinking"]])
                        continue
                    # ToolPrompt appended this message's calls to its text. They belong at the end of the whole turn.
                    body, mark, call = msg_text({"content": [part] if isinstance(content, list) else part}).partition(
                        _TOOL_MARK)
                    calls += mark + call
                    if body and run and run[-1][0] == "text":
                        run[-1][1] += body
                    elif body:
                        run.append(["text", body])
                runs.append(run)
            flat = [item for run in runs for item in run]
            if flat and all(kind == "text" for kind, _ in flat):
                flat[-1][1] = flat[-1][1].rstrip(" ")
            after_text = False
            for run in runs:
                sep = "\n\n" if after_text else ""
                for kind, body in run:
                    after_text = kind == "text"
                    if after_text:
                        text(sep + body)
                    else:
                        segs.append(("[THINK]", True))
                        text(body)
                        if kind == "think":
                            segs.append(("[/THINK]", True))
                    sep = ""
            text(calls)
            continued = turn[-1].get("prefix") is True
            in_think = continued and not calls and bool(flat) and flat[-1][0] == "open"
            if not continued:
                segs.append(("</s>", True))
        elif role == "tool":
            for m in turn:
                block("TOOL_RESULTS", msg_text(m))
        else:
            raise ChatRequestError(f"Unsupported NemoChonk message role {role!r}")
    if continued:
        return segs, ["</s>"], in_think
    if think_mode != "auto":
        segs.append(("[THINK]", True))
        if think_mode == "closed":
            segs.append(("[/THINK]", True))
    return segs, ["</s>"], think_mode == "open"


def format_chat_segments(
    arch: str,
    messages: list[dict[str, Any]],
    model_name: str = "",
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = True,
    qwen35_chat_framing: str = "preserve",
    *,
    mistral_tools: list[dict] | None = None,
    nemochonk_think_mode: str = "auto",
    nemochonk_json_schema: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """Build architecture-accurate (segment_text, allow_special) pairs + stop strings + started_in_think.

    Keeping structural markers (allow_special=True) separate from message bodies (allow_special=False)
    prevents prompt injection via control tokens inside user content.
    qwen4exp follows the official Qwen4 chat_template.jinja; reasoning_effort (off|low|high|xhigh) wins over
    enable_thinking (True -> high, False -> off) there. Only the Qwen3.5 fallback uses qwen35_chat_framing, and only
    nemochonk uses mistral_tools and the nemochonk_* arguments (see _format_nemochonk_segments).
    """
    low = f"{arch} {model_name}".lower()
    segs: list[tuple[str, bool]] = []

    def _msg_text(m: dict[str, Any]) -> str:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                    parts.append(str(item.get("text") or ""))
            return "".join(parts)
        return str(c or "")

    if arch == "qwen4exp" and "deepseek" not in low:
        effort = normalize_reasoning_effort(reasoning_effort)
        if effort is None:
            effort = "high" if enable_thinking else "off"
        return _format_qwen4_segments(messages, effort, preserve_thinking, _msg_text)

    if arch in INKLING2_ARCHS:
        if reasoning_effort is None:
            num = 0.9 if enable_thinking else 0.0
        else:
            num = _resolve_inkling_effort({"reasoning_effort": reasoning_effort})
        return _format_inkling2_segments(messages, num)

    if arch == "deepseek41":
        # reasoning_effort wins over enable_thinking, as for qwen4exp; drop_thinking keeps the template default.
        thinking, budget, _ = _resolve_deepseek41_thinking(
            {"reasoning_effort": reasoning_effort} if reasoning_effort is not None
            else {"enable_thinking": bool(enable_thinking)})
        return _format_deepseek41_segments(messages, thinking=thinking, budget=budget)

    if arch == "nemochonk":
        level = _NEMOCHONK_EFFORTS.get(str(reasoning_effort or "").strip().lower(), "high" if enable_thinking else "low")
        return _format_nemochonk_segments(messages, level, nemochonk_think_mode, mistral_tools, _msg_text,
                                          nemochonk_json_schema)

    if arch == "phi3":
        for m in messages:
            role = str(m.get("role") or "user")
            segs.append((f"<|{role}|>", True))
            segs.append((_msg_text(m), False))
            segs.append(("<|end|>", True))
        segs.append(("<|assistant|>", True))
        return segs, ["<|end|>", "<|endoftext|>"], False

    if arch == "gemma4":
        segs.append(("<bos>", True))
        sys_txt = ""
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                sys_txt += content + "\n\n"
            elif role == "user":
                segs.append(("<|turn>", True))
                segs.append((f"user\n{sys_txt}{content}", False))
                segs.append(("<turn|>", True))
                segs.append(("\n", False))
                sys_txt = ""
            elif role == "assistant":
                segs.append(("<|turn>", True))
                segs.append((f"model\n{content}", False))
                segs.append(("<turn|>", True))
                segs.append(("\n", False))
            elif role == "tool":
                # Tool responses continue the model turn that requested them.
                if segs[-2:] == [("<turn|>", True), ("\n", False)]:
                    del segs[-2:]
                segs.append((content, False))
                segs.extend([("<turn|>", True), ("\n", False)])
        if messages and messages[-1].get("role") == "tool":
            del segs[-2:]
            return segs, ["<turn|>", "<eos>"], False
        segs.append(("<|turn>", True))
        segs.append(("model\n", False))
        return segs, ["<turn|>", "<eos>"], False

    if arch in ("qwen2", "qwen3", "qwen3moe", *QWEN35_ARCHS) and "deepseek" not in low:
        trim = arch in QWEN35_ARCHS and _qwen35_chat_framing(qwen35_chat_framing) == "official_trim"
        for m in messages:
            role = str(m.get("role") or "user")
            if role == "developer":
                role = "system"
            content = _msg_text(m)
            # Trim the rendered body once, leaving internal image/tool placeholders and payloads intact.
            # Keep the role and body as distinct E0 records: BPE can merge adjacent newlines (#284).
            if trim and role in ("system", "user", "assistant"):
                content = content.strip()
            segs.append(("<|im_start|>", True))
            segs.append((f"{role}\n", False))
            segs.append((content, False))
            segs.append(("<|im_end|>", True))
            segs.append(("\n", False))
        segs.append(("<|im_start|>", True))
        segs.append(("assistant\n", False))
        started_in_think = False
        if arch in QWEN35_ARCHS:
            if enable_thinking:
                segs.append(("<think>", True))
                segs.append(("\n", False))
                started_in_think = True
            else:
                segs.append(("<think>", True))
                segs.append(("\n\n", False))
                segs.append(("</think>", True))
                segs.append(("\n\n", False))
        return segs, ["<|im_end|>", "<|endoftext|>"], started_in_think

    if "deepseek" in low:
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                segs.append((content + "\n", False))
            elif role == "user":
                segs.append(("<｜User｜>", True))
                segs.append((content, False))
            elif role == "assistant":
                segs.append(("<｜Assistant｜>", True))
                segs.append((content, False))
                segs.append(("<｜end▁of▁sentence｜>", True))
        segs.append(("<｜Assistant｜>", True))
        return segs, ["<｜end▁of▁sentence｜>"], False

    if "mistral" in low:
        sys_txt = ""
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                sys_txt += ("\n" if sys_txt else "") + content
            elif role == "user":
                if sys_txt:
                    segs.extend([("[SYSTEM_PROMPT]", True), (sys_txt, False), ("[/SYSTEM_PROMPT]", True)])
                    sys_txt = ""
                segs.append(("[INST]", True))
                segs.append((content, False))
                segs.append(("[/INST]", True))
            elif role == "assistant":
                segs.append((content, False))
                segs.append(("</s>", True))
        return segs, ["</s>"], False

    # Default Llama-3 style
    segs.append(("<|begin_of_text|>", True))
    for m in messages:
        role = str(m.get("role") or "user")
        content = _msg_text(m)
        segs.append(("<|start_header_id|>", True))
        segs.append((role, False))
        segs.append(("<|end_header_id|>", True))
        segs.append((f"\n\n{content}", False))
        segs.append(("<|eot_id|>", True))
    segs.append(("<|start_header_id|>", True))
    segs.append(("assistant", False))
    segs.append(("<|end_header_id|>", True))
    segs.append(("\n\n", False))
    return segs, ["<|eot_id|>", "<|end_of_text|>"], False


def format_chat_prompt(
    arch: str,
    messages: list[dict[str, Any]],
    model_name: str = "",
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = True,
    qwen35_chat_framing: str = "preserve",
) -> tuple[str, list[str]]:
    """Clean, architecture-accurate flat chat prompt formatter (zero jinja2 dependency)."""
    segs, stops, _ = format_chat_segments(arch, messages, model_name, enable_thinking=enable_thinking,
                                          reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking,
                                          qwen35_chat_framing=qwen35_chat_framing)
    return "".join(t for t, _ in segs), stops


def encode_chat_segments(tok: Any, segs: list[tuple[str, bool]], worker: Any = None, *,
                         framing: str | None = None) -> list[int]:
    ids: list[int] = []
    if (worker is not None and isinstance(tok, NativeEngineTokenizer)
            and callable(getattr(worker, "encode_texts", None))):
        # One engine-pipe transaction for the whole prompt (#130), in segment order.
        for part in tok.encode_many([(text, allow_special) for text, allow_special in segs if text],
                                    worker=worker, framing=framing):
            ids.extend(part)
        return ids
    for text, allow_special in segs:
        if text:
            if isinstance(tok, NativeEngineTokenizer):
                ids.extend(tok.encode(text, parse_special=allow_special, worker=worker, framing=framing))
            else:
                ids.extend(tok.encode(text, parse_special=allow_special))
    return ids


def validate_decode_wire(decode_wire: str | None, mode: str) -> None:
    """Wave-8G TP decode wire: auto|f32|bf16; bf16 rounds the TP partial sums, so it never runs lossless."""
    if decode_wire is None:
        return
    if decode_wire not in ("auto", "f32", "bf16"):
        raise ValueError(f"Invalid --decode-wire {decode_wire!r}; expected auto, f32, or bf16")
    if decode_wire == "bf16" and mode == "lossless":
        raise ValueError("--decode-wire bf16 is lossy and cannot run --mode lossless; use --mode balanced or speed")


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    """Mirror b70::env_flag's atoi-style prefix for ordinary integer values."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    # Nonempty whitespace or a non-numeric prefix converts to zero.
    # Unlike int(), atoi accepts a numeric prefix and only ASCII digits.
    match = re.match(r"[ \t\n\r\v\f]*[+-]?([0-9]+)", raw)
    return bool(match and match[1].lstrip("0"))


def validate_p2p_mode(p2p: str | None) -> None:
    """Direct GPU P2P toggle: auto|off (None = defer to B70_TP_P2P / engine default auto)."""
    if p2p is None:
        return
    if p2p not in ("auto", "off"):
        raise ValueError(f"Invalid --p2p {p2p!r}; expected auto or off")


# Wave-18H: architectures whose b70_engine keeps a 16-bit KV cache by default in every mode. A balanced launch without
# --kv must not default them to Q8_0 (b70_engine refuses an explicit Q8_0 KV for them). DeepSeek-V4.1 also allows an
# explicit --kv fp4 opt-in in balanced/speed; /health then reports fp4 from @@READY.
FP16_KV_ONLY_ARCHS = ("deepseek41",)
# DeepSeek-V4.1-Flash: one engine expert-parallel over 1..8 cards, one sequence, lossless, balanced,
# or speed (XMX dense prefill, FP16 KV), DSpark block drafter --draft <dspark.gguf> [--spec 1..5] (b70_engine.cpp guard).
DEEPSEEK41_MAX_CARDS = 8
DEEPSEEK41_EP_RANGE = (1, DEEPSEEK41_MAX_CARDS)
MAX_SLOTS = 64
DEEPSEEK41_MAX_SLOTS = 128
DEEPSEEK41_MODES = ("lossless", "balanced", "speed")
DSPARK_SPEC_MAX = 5
# Wave-21X: prompt-lookup n-gram drafting (--lookup K, verified by the unchanged target) instead of a DSpark --draft.
DEEPSEEK41_LOOKUP_MAX = 5


def gguf_architecture(model_path: str | Path) -> str:
    """general.architecture of a GGUF file (lowercase), or "" when the path is not a readable GGUF file."""
    try:
        path = Path(model_path)
        if not path.is_file():
            return ""
        value = _gguf_metadata(path, ("general.architecture",)).get("general.architecture", "")
    except (OSError, ValueError, struct.error, UnicodeError):
        return ""
    return value.lower() if isinstance(value, str) else ""


_MINICPMO55_NAME_RE = re.compile(r"minicpm[-_]?o[-_]?5|minicpmo55", re.IGNORECASE)
MINICPMO_DEFAULT_MAX_SLICE_NUMS = 9
MINICPMO_MIN_SLICE_NUMS = 1
MINICPMO_MAX_SLICE_NUMS = 9


def is_minicpmo55_model(
    model_path: str | Path | None = None,
    vision_path: str | Path | None = None,
    model_name: str = "",
) -> bool:
    """Identify MiniCPM-o 5.5 from GGUF general.name, vision clip.projector_type, filename, or model_name."""
    if isinstance(model_name, str) and model_name and _MINICPMO55_NAME_RE.search(model_name):
        return True
    for candidate in (model_path, vision_path):
        if not candidate:
            continue
        try:
            path = Path(candidate)
        except TypeError:
            continue
        if _MINICPMO55_NAME_RE.search(path.name):
            return True
        try:
            if not path.is_file():
                continue
            meta = _gguf_metadata(path, ("general.name", "clip.projector_type"))
        except (OSError, ValueError, struct.error, UnicodeError):
            continue
        gname = meta.get("general.name", "")
        if isinstance(gname, str) and _MINICPMO55_NAME_RE.search(gname):
            return True
        proj = meta.get("clip.projector_type", "")
        if isinstance(proj, str) and proj.lower() == "minicpmo5":
            return True
    return False


def is_minicpmo55_vision_worker(engine: Any) -> bool:
    """True when an EngineWorker serves MiniCPM-o 5.5 vision (<image>/<slice> framing)."""
    if getattr(engine, "vision_framing", "") == "minicpmo5":
        return True
    caps = getattr(engine, "capabilities", None) or {}
    if caps.get("vision_chunks") == "1" or caps.get("vision_framing") == "minicpmo5":
        return True
    return is_minicpmo55_model(getattr(engine, "model_path", None), getattr(engine, "vision", None))


def is_minicpmo55_vision(engine: Any, pic_ids: Any = None) -> bool:
    """True when registered picture rows carry MiniCPM-o chunk metadata or belong to a MiniCPM-o 5.5 worker."""
    return bool(getattr(pic_ids, "chunks", ())) or is_minicpmo55_vision_worker(engine)


def parse_max_slice_nums(value: Any, *, default: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS) -> int:
    """Validate opt-in MiniCPM-o max_slice_nums (1..9, strict default 9 full-detail lossless)."""
    if value is None:
        if (isinstance(default, bool) or not isinstance(default, int)
                or not MINICPMO_MIN_SLICE_NUMS <= default <= MINICPMO_MAX_SLICE_NUMS):
            raise ChatRequestError("max_slice_nums must be an integer between 1 and 9")
        return default
    if (isinstance(value, bool) or not isinstance(value, int)
            or not MINICPMO_MIN_SLICE_NUMS <= value <= MINICPMO_MAX_SLICE_NUMS):
        raise ChatRequestError("max_slice_nums must be an integer between 1 and 9")
    return value


def _request_max_slice_nums(req: Mapping[str, Any], *, default: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS) -> int:
    """Resolve optional request-level max_slice_nums (top-level or nested extra_body)."""
    raw = req.get("max_slice_nums")
    extra = req.get("extra_body")
    has_extra = isinstance(extra, Mapping) and "max_slice_nums" in extra
    if raw is None:
        if has_extra:
            raw = extra.get("max_slice_nums")
        return parse_max_slice_nums(raw, default=default)
    top_val = parse_max_slice_nums(raw, default=default)
    if has_extra and extra.get("max_slice_nums") is not None:
        extra_val = parse_max_slice_nums(extra.get("max_slice_nums"), default=default)
        if top_val != extra_val:
            raise ChatRequestError("max_slice_nums and extra_body.max_slice_nums disagree")
    return top_val


def _worker_supports_max_slice_nums(engine: Any) -> bool:
    caps = getattr(engine, "capabilities", None) or {}
    if "max_slice_nums" in caps:
        return caps.get("max_slice_nums") == "1"
    return bool(getattr(engine, "supports_max_slice_nums", False))


def _worker_supports_shm_ring(engine: Any) -> bool:
    """True only when worker explicitly advertises shm_ring=1 (opt-in negotiation)."""
    caps = getattr(engine, "capabilities", None)
    if isinstance(caps, Mapping) and "shm_ring" in caps:
        return caps.get("shm_ring") == "1"
    return bool(getattr(engine, "supports_shm_ring", False))


_ENGINE_VIDEO_WIRE_LOCKS_LOCK = threading.Lock()
_WORKER_PICTURE_CACHES_LOCK = threading.Lock()
_WORKER_PICTURE_CACHES_FALLBACK: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_ACTIVE_VIDEO_ADAPTERS_LOCK = threading.Lock()
_ACTIVE_VIDEO_ADAPTERS: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()

DEFAULT_PICTURE_HOST_CACHE_BYTES = 256 * 1024 * 1024  # Mirrors C++ picture_host_cap_ (256 MiB)
DEFAULT_PICTURE_ROW_BYTES = 32768  # Conservative upper bound (>= 8192 * sizeof(float)) when n_embd is unknown
DEFAULT_MAX_OWNED_VIDEO_FRAME_BYTES = 16 * 1024 * 1024  # Bounded per-session retained RGB budget for eviction recovery


def _worker_picture_cache_cap_bytes(engine: Any) -> int:
    raw = getattr(engine, "picture_host_cache_bytes", None)
    if type(raw) is int and raw > 0:
        return raw
    for env_name in ("B70_QWEN35_VISION_HOST_MB", "B70_VISION_HOST_MB"):
        raw_env = os.environ.get(env_name)
        if raw_env:
            try:
                mb = int(raw_env.strip())
                if mb > 0:
                    return mb << 20
            except ValueError:
                pass
    return DEFAULT_PICTURE_HOST_CACHE_BYTES


def _worker_picture_cache_max_entries(engine: Any) -> int | None:
    raw = getattr(engine, "picture_host_cache_max_entries", None)
    return raw if type(raw) is int and raw > 0 else None


def _worker_picture_row_bytes(engine: Any) -> int:
    raw = getattr(engine, "picture_row_bytes", None)
    if type(raw) is int and raw > 0:
        return raw
    n_embd = getattr(engine, "n_embd", None)
    if type(n_embd) is int and n_embd > 0:
        return n_embd * 4
    return DEFAULT_PICTURE_ROW_BYTES


class _WorkerPictureCacheTracker:
    """Per-EngineWorker bounded LRU residency tracker for process-local picture rows (#796).

    Updated on every ``@@IMG`` registration across Realtime sessions AND stateless HTTP image/video
    requests so a Realtime turn detects same-worker LRU eviction before native prefill ever sees
    stale or overwritten row IDs.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[int, tuple[int, int, int]] = collections.OrderedDict()
        self._current_bytes: int = 0
        self._evictions: int = 0
        self._worker_pid: int | None = None
        self._worker_generation: int | None = None

    def _sync_generation_locked(self, engine: Any) -> None:
        ident = _engine_worker_identity(engine)
        pid, gen = ident["worker_pid"], ident["worker_generation"]
        if self._worker_pid is not None and (self._worker_pid != pid or self._worker_generation != gen):
            self._entries.clear()
            self._current_bytes = 0
        self._worker_pid = pid
        self._worker_generation = gen

    def _trim_locked(self, cap_bytes: int, max_entries: int | None, *, protect_key: int | None = None) -> int:
        evicted = 0
        while self._entries and (
            self._current_bytes > cap_bytes
            or (max_entries is not None and len(self._entries) > max_entries)
        ):
            oldest_key = next(iter(self._entries))
            if oldest_key == protect_key and len(self._entries) == 1:
                break
            _, _, old_bytes = self._entries.pop(oldest_key)
            self._current_bytes = max(0, self._current_bytes - old_bytes)
            self._evictions += 1
            evicted += 1
        return evicted

    def record_registration(
        self,
        engine: Any,
        *,
        picture_key: int,
        first_id: int,
        total_rows: int,
        cached: bool = False,
    ) -> int:
        _ = cached
        cap_bytes = _worker_picture_cache_cap_bytes(engine)
        max_entries = _worker_picture_cache_max_entries(engine)
        est_bytes = max(1, int(total_rows)) * _worker_picture_row_bytes(engine)
        with self._lock:
            self._sync_generation_locked(engine)
            existing = self._entries.get(picture_key)
            if existing is not None and existing[0] == first_id and existing[1] == total_rows:
                self._entries.move_to_end(picture_key)
                return self._trim_locked(cap_bytes, max_entries, protect_key=picture_key)
            if existing is not None:
                self._current_bytes = max(0, self._current_bytes - existing[2])
                del self._entries[picture_key]
            if est_bytes > cap_bytes:
                return self._trim_locked(cap_bytes, max_entries)
            self._entries[picture_key] = (int(first_id), int(total_rows), est_bytes)
            self._current_bytes += est_bytes
            return self._trim_locked(cap_bytes, max_entries, protect_key=picture_key)

    def is_resident(self, engine: Any, *, picture_key: int, first_id: int, total_rows: int) -> bool:
        with self._lock:
            self._sync_generation_locked(engine)
            entry = self._entries.get(picture_key)
            # Do NOT touch LRU on read: C++ prefill does not refresh picture_clock_ (only I/IS does).
            return entry is not None and entry[0] == first_id and entry[1] == total_rows

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entry_count": len(self._entries),
                "current_bytes": self._current_bytes,
                "evictions": self._evictions,
                "resident_keys": list(self._entries.keys()),
            }


def _engine_picture_cache_tracker(engine: Any) -> _WorkerPictureCacheTracker:
    with _WORKER_PICTURE_CACHES_LOCK:
        tracker = getattr(engine, "_picture_cache_tracker", None)
        if isinstance(tracker, _WorkerPictureCacheTracker):
            return tracker
        try:
            existing = _WORKER_PICTURE_CACHES_FALLBACK.get(engine)
            if isinstance(existing, _WorkerPictureCacheTracker):
                return existing
        except TypeError:
            pass
        tracker = _WorkerPictureCacheTracker()
        try:
            engine._picture_cache_tracker = tracker
        except AttributeError:
            try:
                _WORKER_PICTURE_CACHES_FALLBACK[engine] = tracker
            except TypeError:
                pass
        return tracker


def _record_worker_picture_residency(
    engine: Any,
    picture_key: int,
    first_id: int,
    total_rows: int,
    *,
    cached: bool = False,
) -> int:
    if engine is None:
        return 0
    return _engine_picture_cache_tracker(engine).record_registration(
        engine,
        picture_key=picture_key,
        first_id=first_id,
        total_rows=total_rows,
        cached=cached,
    )


def _is_worker_picture_resident(
    engine: Any,
    *,
    picture_key: int,
    first_id: int,
    total_rows: int,
) -> bool:
    if engine is None or not _worker_is_live(engine):
        return False
    return _engine_picture_cache_tracker(engine).is_resident(
        engine,
        picture_key=picture_key,
        first_id=first_id,
        total_rows=total_rows,
    )


def _assert_worker_pictures_resident(
    engine: Any,
    pics: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]],
) -> None:
    for picture_key, first_id, total_rows in pics:
        if not _is_worker_picture_resident(
            engine,
            picture_key=picture_key,
            first_id=first_id,
            total_rows=total_rows,
        ):
            raise WorkerUnavailable(
                f"Committed video picture rows (key={picture_key}, first_id={first_id}, rows={total_rows}) "
                "were evicted from the worker host picture cache (#796 fail-closed)"
            )


def _register_active_video_adapter(session_id: str, adapter: Any) -> None:
    with _ACTIVE_VIDEO_ADAPTERS_LOCK:
        _ACTIVE_VIDEO_ADAPTERS[session_id] = adapter


def _unregister_active_video_adapter(session_id: str, adapter: Any) -> None:
    with _ACTIVE_VIDEO_ADAPTERS_LOCK:
        if _ACTIVE_VIDEO_ADAPTERS.get(session_id) is adapter:
            _ACTIVE_VIDEO_ADAPTERS.pop(session_id, None)


def _get_active_video_adapter(session_id: str) -> Any | None:
    if not session_id:
        return None
    with _ACTIVE_VIDEO_ADAPTERS_LOCK:
        return _ACTIVE_VIDEO_ADAPTERS.get(session_id)


def _engine_worker_identity(engine: Any) -> dict[str, Any]:
    """Snapshot live process-local identity of an EngineWorker for picture-ID ownership (#796)."""
    explicit_id = getattr(engine, "worker_id", None)
    worker_id = str(explicit_id) if explicit_id is not None and str(explicit_id) else f"worker-{id(engine)}"
    proc = getattr(engine, "proc", None)
    raw_pid = getattr(proc, "pid", None) if proc is not None else getattr(engine, "pid", None)
    worker_pid = int(raw_pid) if type(raw_pid) is int else 0
    raw_gen = getattr(engine, "worker_generation", None)
    base_gen = int(raw_gen) if type(raw_gen) is int else 0
    resets = int(getattr(engine, "recovery_resets", 0) or 0)
    return {
        "worker_id": worker_id,
        "worker_pid": worker_pid,
        "worker_generation": base_gen + resets,
    }


def _worker_is_live(engine: Any) -> bool:
    """True when ``engine`` is alive, unbroken, ready, and its subprocess (if any) has not exited."""
    if engine is None or getattr(engine, "broken", False) is True:
        return False
    if getattr(engine, "ready", True) is False:
        return False
    proc = getattr(engine, "proc", None)
    if proc is not None and callable(getattr(proc, "poll", None)):
        if isinstance(proc.poll(), int):
            return False
    return True


def _worker_matches_identity(engine: Any, owner: Mapping[str, Any]) -> bool:
    """Strict process-local ownership check: worker_id, worker_pid, and worker_generation must all match."""
    if not _worker_is_live(engine):
        return False
    want_id = owner.get("worker_id")
    if not isinstance(want_id, str) or not want_id:
        return False
    live = _engine_worker_identity(engine)
    if live["worker_id"] != want_id:
        return False
    want_pid = owner.get("worker_pid")
    if want_pid is not None and live["worker_pid"] != int(want_pid):
        return False
    want_gen = owner.get("worker_generation")
    if want_gen is not None and live["worker_generation"] != int(want_gen):
        return False
    return True


def _pool_supports_pinned_video_ownership(target_pool: Any) -> bool:
    """Multi-replica pools must support acquire_pinned() so worker-local picture IDs never cross replicas."""
    if target_pool is None:
        return True
    replicas = getattr(target_pool, "replicas", None)
    if replicas is None:
        return True
    try:
        n_replicas = len(replicas)
    except TypeError:
        return False
    if n_replicas <= 1:
        return True
    return callable(getattr(target_pool, "acquire_pinned", None))


def _is_strict_minicpmo55_omni_video_worker(engine: Any) -> bool:
    """True strictly when engine has vision=1 AND explicit vision_framing=='minicpmo5' (W75M5M-Server)."""
    if engine is None or not _vision_enabled(engine):
        return False
    caps = getattr(engine, "capabilities", None) or {}
    framing = caps.get("vision_framing") or getattr(engine, "vision_framing", "")
    return framing == "minicpmo5"


def _has_wired_omni_video_callbacks(engine: Any, *, video_pipeline_factory: Any = None) -> bool:
    """True only when real session-bound native encoder + prefill callbacks are explicitly wired (#796)."""
    if callable(video_pipeline_factory):
        return True
    if engine is None:
        return False
    if callable(getattr(engine, "omni_video_pipeline_factory", None)):
        return True
    if (
        callable(getattr(engine, "omni_video_encode_frame", None))
        and callable(getattr(engine, "omni_video_prefill_frame", None))
    ):
        return True
    return (
        callable(getattr(engine, "omni_video_encode_slices", None))
        and callable(getattr(engine, "omni_video_prefill_chunk", None))
    )


def _engine_video_wire_lock(engine: Any) -> threading.Lock:
    """Fallback per-engine lock only when a mock worker lacks ``engine.lock``."""
    with _ENGINE_VIDEO_WIRE_LOCKS_LOCK:
        lock = getattr(engine, "_omni_video_wire_lock", None)
        if lock is None:
            lock = threading.Lock()
            try:
                engine._omni_video_wire_lock = lock
            except AttributeError:
                pass
        return lock


def _worker_wire_lock(engine: Any) -> Any:
    """Single shared per-worker lock serializing I/IS/V wire registration, shadow residency, and F/KP prefill."""
    lock = getattr(engine, "lock", None)
    if lock is not None and callable(getattr(lock, "__enter__", None)) and callable(getattr(lock, "__exit__", None)):
        return lock
    return _engine_video_wire_lock(engine)


class MiniCpmOEngineVideoAdapter:
    """Session-bound EngineWorker-backed OmniVideoCallbacks for MiniCPM-o 5.5 realtime video (W75M5M-Server).

    Dispatches raw RGB24 frames over the worker's SHM ring (``SR``/``IS``) when ``shm_ring=1``,
    falling back seamlessly to legacy ``I`` when ``shm_ring=0``; validates ``@@IMG ... chunks=...``
    against ``max_slice_nums`` (#795 fail-closed); and wraps the real registered picture IDs via
    ``_wrap_vision_ids()`` for injection into THAT session's subsequent LLM turn prompt.
    """

    _MAX_COMMITTED = 64

    def __init__(
        self,
        *,
        session_id: str,
        engine: Any,
        tok: Any,
        framing: str | None = None,
        max_owned_frame_bytes: int | None = None,
    ) -> None:
        ov = _omni_vision_policy_module()
        if ov is None:
            raise RuntimeError("omni_vision_policy module is unavailable")
        if not isinstance(session_id, str) or not session_id.strip() or session_id.strip().lower().startswith(
            ov.STATELESS_HTTP_SESSION_PREFIX
        ):
            raise ov.StatelessHttpCacheIsolationError(
                f"MiniCpmOEngineVideoAdapter requires a valid non-HTTP session_id, got {session_id!r}"
            )
        if not _is_strict_minicpmo55_omni_video_worker(engine):
            raise UnsupportedInput("MiniCpmOEngineVideoAdapter requires a MiniCPM-o 5.5 vision worker")
        if tok is None:
            raise UnsupportedInput("MiniCpmOEngineVideoAdapter requires a tokenizer")
        self.session_id = session_id
        self.engine = engine
        self.tok = tok
        self.framing = framing
        self._ov = ov
        self._lock = threading.Lock()
        self._wire_lock = _worker_wire_lock(engine)
        self._closed = False
        self._reset_epoch = 0
        self._committed: list[dict[str, Any]] = []
        if type(max_owned_frame_bytes) is int and max_owned_frame_bytes >= 0:
            owned_cap = max_owned_frame_bytes
        else:
            eng_cap = getattr(engine, "omni_video_max_owned_frame_bytes", None)
            owned_cap = eng_cap if type(eng_cap) is int and eng_cap >= 0 else DEFAULT_MAX_OWNED_VIDEO_FRAME_BYTES
        self._max_owned_frame_bytes: int = owned_cap
        self._owned_frames: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._owned_frame_bytes: int = 0
        self.reregistrations: int = 0
        self._img_delims: tuple[int, int] | None = None
        self._slice_delims: tuple[int, int] | None = None
        try:
            s_img = encode_chat_segments(tok, [("<image>", True)], worker=engine, framing=framing)
            e_img = encode_chat_segments(tok, [("</image>", True)], worker=engine, framing=framing)
            if len(s_img) == 1 and len(e_img) == 1:
                self._img_delims = (int(s_img[0]), int(e_img[0]))
            s_sl = encode_chat_segments(tok, [("<slice>", True)], worker=engine, framing=framing)
            e_sl = encode_chat_segments(tok, [("</slice>", True)], worker=engine, framing=framing)
            if len(s_sl) == 1 and len(e_sl) == 1:
                self._slice_delims = (int(s_sl[0]), int(e_sl[0]))
        except Exception:
            pass
        _register_active_video_adapter(session_id, self)

    def _wrap_minicpmo_ids_cached(self, pic: _RegisteredPicture, *, locked: bool = False) -> list[int]:
        """Wrap MiniCPM-o 5.5 picture rows using pre-cached delimiter IDs (never re-acquires worker.lock)."""
        raw_chunks = tuple(getattr(pic, "chunks", ()) or ())
        chunks = raw_chunks if raw_chunks else (len(pic),)
        if not pic or sum(chunks) != len(pic):
            raise RuntimeError("Invalid MiniCPM-o picture chunk layout")
        if self._img_delims is not None and (len(chunks) <= 1 or self._slice_delims is not None):
            total_len = len(pic) + 2 * len(chunks)
            if total_len > self.engine.ctx:
                raise ContextLengthExceeded("Encoded picture with vision delimiters exceeds the worker context")
            img_s, img_e = self._img_delims
            out: list[int] = []
            off = 0
            for idx, count in enumerate(chunks):
                span = list(pic[off:off + count])
                off += count
                if idx == 0:
                    out.append(img_s)
                    out.extend(span)
                    out.append(img_e)
                else:
                    sl_s, sl_e = self._slice_delims  # type: ignore[misc]
                    out.append(sl_s)
                    out.extend(span)
                    out.append(sl_e)
            return out
        if locked:
            raise ChatRequestError("minicpmo5 vision delimiters unavailable under locked eviction recovery")
        return _wrap_vision_ids(self.tok, self.engine, pic, framing=self.framing)

    def _validate_img_chunks(self, pic: _RegisteredPicture, *, max_slice_nums: int) -> tuple[int, ...]:
        chunks = tuple(getattr(pic, "chunks", ()) or ())
        caps = getattr(self.engine, "capabilities", None) or {}
        if max_slice_nums < MINICPMO_DEFAULT_MAX_SLICE_NUMS and not chunks:
            raise ChatRequestError(
                "Worker omitted chunks= in @@IMG reply under max_slice_nums < 9 (#795 fail-closed)"
            )
        if caps.get("vision_chunks") == "1" and not chunks:
            raise ChatRequestError(
                "Worker with vision_chunks=1 omitted chunks= in @@IMG reply (#795 fail-closed)"
            )
        if chunks:
            # MiniCPM-o 5.5: max_slice_nums=1 => overview-only (1 chunk); max_slice_nums=N => 1 overview + <=N slices.
            max_allowed_chunks = 1 if max_slice_nums == 1 else (max_slice_nums + 1)
            if len(chunks) > max_allowed_chunks:
                raise ChatRequestError(
                    f"Contradictory @@IMG reply: observed {len(chunks)} chunks "
                    f"(slices={len(chunks) - 1}) exceeds requested max_slice_nums={max_slice_nums}"
                )
        return chunks

    def _register_pixels_on_engine(
        self,
        *,
        key: int,
        width: int,
        height: int,
        pixels: bytes,
        max_slice_nums: int,
        expected_reset_epoch: int,
        expected_owner: Mapping[str, Any] | None = None,
        locked: bool = False,
        slice_cache: bool = False,
    ) -> tuple[_RegisteredPicture, str, dict[str, Any]]:
        transport = "legacy_i"
        pic: _RegisteredPicture | None = None
        worker_ident: dict[str, Any] = {}
        use_slice_cache = bool(slice_cache and _worker_supports_exact_slice_cache(self.engine))
        lock_ctx = nullcontext() if locked else self._wire_lock
        with lock_ctx:
            with self._lock:
                if self._closed or self._reset_epoch != expected_reset_epoch:
                    raise WorkerUnavailable("MiniCPM-o video session adapter was reset or closed")
            if not _worker_is_live(self.engine):
                raise WorkerUnavailable("MiniCPM-o engine worker is broken or restarting")
            worker_ident = _engine_worker_identity(self.engine)
            if expected_owner is not None and not _worker_matches_identity(self.engine, expected_owner):
                raise WorkerUnavailable(
                    "MiniCPM-o engine worker identity/generation changed before image re-registration"
                )
            if _worker_supports_shm_ring(self.engine):
                shm_pic = _register_image_via_shm_ring(
                    self.engine,
                    key,
                    width,
                    height,
                    pixels,
                    max_slice_nums=max_slice_nums,
                    locked=True,
                    slice_cache=use_slice_cache,
                )
                if shm_pic is not None:
                    pic = shm_pic
                    transport = "shm"
            if pic is None:
                def _wire_cmd(name: str) -> str:
                    parts = [f"I {key} {width} {height} {name}"]
                    if max_slice_nums != MINICPMO_DEFAULT_MAX_SLICE_NUMS:
                        parts.append(f"max_slices={max_slice_nums}")
                    if use_slice_cache:
                        parts.append("slice_cache=1")
                    return " ".join(parts) + "\n"

                pic = _stage_rgb_picture(
                    self.engine,
                    pixels,
                    "arcane-omni-img-",
                    _wire_cmd,
                    key=key,
                    what="picture",
                    max_slice_nums=max_slice_nums,
                    locked=True,
                )
                transport = "legacy_i"
            if not _worker_matches_identity(self.engine, worker_ident):
                raise WorkerUnavailable("MiniCPM-o engine worker restarted during image registration")
        return pic, transport, worker_ident

    def encode_frame(self, frame: Any, decision: Any) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise WorkerUnavailable("MiniCPM-o video session adapter is closed")
            start_reset_epoch = self._reset_epoch
        if not _worker_is_live(self.engine):
            raise WorkerUnavailable("MiniCPM-o engine worker is broken or restarting")

        ms = parse_max_slice_nums(decision.max_slice_nums)
        if ms != MINICPMO_DEFAULT_MAX_SLICE_NUMS and not _worker_supports_max_slice_nums(self.engine):
            raise UnsupportedInput(
                "Per-frame max_slice_nums < 9 requires a worker with max_slice_nums=1 capability "
                "(never silently drop slices)"
            )

        want_slice_cache = str(getattr(decision, "policy", "") or "").strip().lower() == "exact_slice_cache"
        engine_slice_cache_supported = _worker_supports_exact_slice_cache(self.engine)
        width, height, pixels = int(frame.width), int(frame.height), bytes(frame.rgb_bytes)
        # Distinct session + frame + slice-cap key: reduced-slice frames never collide with full-detail
        # frames, another session's frames, or stateless single-image HTTP keys (#795/#796/#797).
        key_prefix = f"omni:{self.session_id}:seq={frame.frame_seq}:{width}x{height}:ms={ms}:"
        digest = hashlib.sha256(key_prefix.encode("utf-8"))
        digest.update(pixels)
        key = (int.from_bytes(digest.digest()[:4], "big") & ((1 << 29) - 1)) or 1

        pic, transport, worker_ident = self._register_pixels_on_engine(
            key=key,
            width=width,
            height=height,
            pixels=pixels,
            max_slice_nums=ms,
            expected_reset_epoch=start_reset_epoch,
            slice_cache=want_slice_cache,
        )

        chunks = self._validate_img_chunks(pic, max_slice_nums=ms)
        total_rows = len(pic)
        if total_rows <= 0:
            raise ChatRequestError("Image encoder returned empty visual token range")
        first_id = int(pic[0])
        return {
            "session_id": self.session_id,
            "session_reset_epoch": start_reset_epoch,
            "worker_id": worker_ident["worker_id"],
            "worker_pid": worker_ident["worker_pid"],
            "worker_generation": worker_ident["worker_generation"],
            "picture_key": key,
            "first_id": first_id,
            "total_rows": total_rows,
            "chunks": chunks,
            "cached": bool(getattr(pic, "cached", False)),
            "encode_seconds": getattr(pic, "encode_seconds", None),
            "slice_hits": getattr(pic, "slice_hits", None),
            "slice_misses": getattr(pic, "slice_misses", None),
            "slice_total": getattr(pic, "slice_total", None),
            "slice_cache_ms": getattr(pic, "slice_cache_ms", None),
            "engine_slice_cache_supported": engine_slice_cache_supported,
            "transport": transport,
            "max_slice_nums": ms,
            "pic": pic,
        }

    def prefill_frame(self, encoded_pic: dict[str, Any], frame: Any, decision: Any) -> Any:
        with self._lock:
            if self._closed:
                raise WorkerUnavailable("MiniCPM-o video session adapter is closed")
            cur_reset_epoch = self._reset_epoch
        if not isinstance(encoded_pic, dict) or encoded_pic.get("session_id") != self.session_id:
            raise self._ov.StatelessHttpCacheIsolationError(
                f"Cross-session encoded picture rejected for session {self.session_id!r}"
            )
        if encoded_pic.get("session_reset_epoch", cur_reset_epoch) != cur_reset_epoch:
            raise WorkerUnavailable("Encoded video frame superseded by session clear/reset")
        if not _worker_matches_identity(self.engine, encoded_pic):
            raise WorkerUnavailable(
                "MiniCPM-o engine worker identity/generation changed between encode and prefill"
            )
        pic = encoded_pic.get("pic")
        if pic is None or len(pic) <= 0:
            raise ChatRequestError("Missing registered picture rows for MiniCPM-o video framing")

        wrapped_ids = _wrap_vision_ids(self.tok, self.engine, pic, framing=self.framing)
        if not wrapped_ids:
            raise ChatRequestError("_wrap_vision_ids returned empty visual token sequence")

        picture_key = int(encoded_pic["picture_key"])
        first_id = int(encoded_pic["first_id"])
        total_rows = int(encoded_pic["total_rows"])
        seen_ranges = getattr(self.engine, "_omni_video_seen_ranges", None)
        if not isinstance(seen_ranges, set):
            seen_ranges = set()
            try:
                setattr(self.engine, "_omni_video_seen_ranges", seen_ranges)
            except Exception:
                seen_ranges = None
        if isinstance(seen_ranges, set) and total_rows > 0:
            if len(seen_ranges) >= 4096:
                seen_ranges.clear()
            seen_ranges.add((first_id, first_id + total_rows))
        chunks = tuple(encoded_pic.get("chunks") or ())
        transport = str(encoded_pic.get("transport") or "legacy_i")
        cached = bool(encoded_pic.get("cached", False))
        ms = int(encoded_pic.get("max_slice_nums", decision.max_slice_nums))
        worker_id = str(encoded_pic["worker_id"])
        worker_pid = int(encoded_pic["worker_pid"])
        worker_generation = int(encoded_pic["worker_generation"])

        slice_ids_list: list[str] = []
        off = first_id
        for idx, count in enumerate(chunks or (total_rows,)):
            slice_ids_list.append(f"{self.session_id}:p{picture_key}:c{idx}:{off}+{count}")
            off += count

        frame_id = f"mco:{self.session_id}:f{frame.frame_seq}:k{picture_key}"
        image_id = f"img:{picture_key}:{first_id}:{total_rows}"
        meta = {
            "worker_id": worker_id,
            "worker_pid": worker_pid,
            "worker_generation": worker_generation,
            "adapter_reset_epoch": cur_reset_epoch,
            "picture_key": picture_key,
            "first_id": first_id,
            "total_rows": total_rows,
            "chunks": list(chunks),
            "effective_slice_count": max(0, len(chunks) - 1) if chunks else 0,
            "cached": cached,
            "slice_hits": encoded_pic.get("slice_hits"),
            "slice_misses": encoded_pic.get("slice_misses"),
            "slice_total": encoded_pic.get("slice_total"),
            "slice_cache_ms": encoded_pic.get("slice_cache_ms"),
            "engine_slice_cache_supported": encoded_pic.get("engine_slice_cache_supported"),
            "transport": transport,
            "max_slice_nums": ms,
            "wrapped_token_ids": list(wrapped_ids),
        }

        raw_rgb = bytes(frame.rgb_bytes)
        rgb_len = len(raw_rgb)
        with self._lock:
            if self._closed or self._reset_epoch != cur_reset_epoch:
                raise WorkerUnavailable("MiniCPM-o video session adapter was reset or closed before commit")
            self._committed.append({
                "frame_seq": frame.frame_seq,
                "frame_id": frame_id,
                "image_id": image_id,
                **meta,
            })
            if len(self._committed) > self._MAX_COMMITTED:
                del self._committed[:len(self._committed) - self._MAX_COMMITTED]
            # Retain bounded session-owned RGB pixels solely for same-worker LRU eviction recovery.
            if rgb_len <= self._max_owned_frame_bytes:
                old_owned = self._owned_frames.pop(frame_id, None)
                if old_owned is not None:
                    self._owned_frame_bytes = max(0, self._owned_frame_bytes - len(old_owned["rgb_bytes"]))
                while self._owned_frames and (
                    self._owned_frame_bytes + rgb_len > self._max_owned_frame_bytes
                    or len(self._owned_frames) >= self._MAX_COMMITTED
                ):
                    _, dropped = self._owned_frames.popitem(last=False)
                    self._owned_frame_bytes = max(0, self._owned_frame_bytes - len(dropped["rgb_bytes"]))
                self._owned_frames[frame_id] = {
                    "session_id": self.session_id,
                    "adapter_reset_epoch": cur_reset_epoch,
                    "frame_seq": frame.frame_seq,
                    "width": int(frame.width),
                    "height": int(frame.height),
                    "rgb_bytes": raw_rgb,
                    "max_slice_nums": ms,
                    "picture_key": picture_key,
                    "first_id": first_id,
                    "total_rows": total_rows,
                    "chunks": chunks,
                    "wrapped_token_ids": list(wrapped_ids),
                    "worker_id": worker_id,
                    "worker_pid": worker_pid,
                    "worker_generation": worker_generation,
                }
                self._owned_frame_bytes += rgb_len

        return self._ov.VideoCommitReceipt(
            session_id=self.session_id,
            frame_seq=frame.frame_seq,
            frame_id=frame_id,
            image_id=image_id,
            timestamp_ms=frame.timestamp_ms,
            committed_tokens=len(wrapped_ids),
            slice_ids=tuple(slice_ids_list),
            scope_label=decision.scope_label,
            policy=decision.policy,
            max_slice_nums=decision.max_slice_nums,
            cached_slices=decision.cached_slices,
            total_slices=len(chunks) if chunks else 1,
            cancel_epoch=frame.cancel_epoch,
            session_reset_epoch=cur_reset_epoch,
            worker_id=worker_id,
            worker_pid=worker_pid,
            worker_generation=worker_generation,
            metadata=meta,
        )

    def drop_owned_pixels(self, frame_id: str | None = None) -> None:
        """Explicitly release retained RGB snapshots (all or one frame_id)."""
        with self._lock:
            if frame_id is None:
                self._owned_frames.clear()
                self._owned_frame_bytes = 0
            else:
                removed = self._owned_frames.pop(frame_id, None)
                if removed is not None:
                    self._owned_frame_bytes = max(0, self._owned_frame_bytes - len(removed["rgb_bytes"]))

    def ensure_frame_resident(
        self,
        *,
        frame_id: str,
        expected_reset_epoch: int | None,
        expected_owner: Mapping[str, Any],
        locked: bool = False,
    ) -> tuple[list[int], int, int, int]:
        """Ensure ``frame_id`` is resident on ``self.engine``; re-register owned pixels if LRU-evicted, else fail closed."""
        with self._lock:
            if self._closed:
                raise WorkerUnavailable("MiniCPM-o video session adapter is closed")
            if expected_reset_epoch is not None and self._reset_epoch != expected_reset_epoch:
                raise WorkerUnavailable("Committed video frame superseded by session reset (#796 fail-closed)")
            owned = self._owned_frames.get(frame_id)
            if owned is None:
                raise WorkerUnavailable(
                    f"Committed video frame {frame_id!r} was evicted from worker host picture cache "
                    "and owned frame pixels are unavailable (#796 fail-closed)"
                )
            snap = dict(owned)
            cur_reset_epoch = self._reset_epoch

        if not _worker_matches_identity(self.engine, expected_owner):
            raise WorkerUnavailable("MiniCPM-o engine worker identity/generation changed (#796 fail-closed)")

        # If a prior turn already re-registered this exact frame and those fresh rows are still resident, reuse them.
        if _is_worker_picture_resident(
            self.engine,
            picture_key=snap["picture_key"],
            first_id=snap["first_id"],
            total_rows=snap["total_rows"],
        ):
            return (
                list(snap["wrapped_token_ids"]),
                int(snap["picture_key"]),
                int(snap["first_id"]),
                int(snap["total_rows"]),
            )

        # Re-register the session's own RGB pixels onto the pinned worker (honoring SHM/legacy I & #795 chunks).
        ms = int(snap["max_slice_nums"])
        key = int(snap["picture_key"])
        pic, _transport, _worker_ident = self._register_pixels_on_engine(
            key=key,
            width=int(snap["width"]),
            height=int(snap["height"]),
            pixels=bytes(snap["rgb_bytes"]),
            max_slice_nums=ms,
            expected_reset_epoch=cur_reset_epoch,
            expected_owner=expected_owner,
            locked=locked,
        )
        chunks = self._validate_img_chunks(pic, max_slice_nums=ms)
        total_rows = len(pic)
        if total_rows <= 0:
            raise ChatRequestError("Image encoder returned empty visual token range during eviction recovery")
        first_id = int(pic[0])
        wrapped_ids = self._wrap_minicpmo_ids_cached(pic, locked=locked)
        if not wrapped_ids:
            raise ChatRequestError("_wrap_vision_ids returned empty visual token sequence during eviction recovery")
        if not _is_worker_picture_resident(
            self.engine,
            picture_key=key,
            first_id=first_id,
            total_rows=total_rows,
        ):
            raise WorkerUnavailable(
                "Re-registered video frame does not fit in worker host picture cache (#796 fail-closed)"
            )

        with self._lock:
            if self._closed or self._reset_epoch != cur_reset_epoch:
                raise WorkerUnavailable("MiniCPM-o video session adapter was reset or closed during eviction recovery")
            live_owned = self._owned_frames.get(frame_id)
            if live_owned is not None:
                live_owned["first_id"] = first_id
                live_owned["total_rows"] = total_rows
                live_owned["chunks"] = chunks
                live_owned["wrapped_token_ids"] = list(wrapped_ids)
            self.reregistrations += 1
        return list(wrapped_ids), key, first_id, total_rows

    def on_reset(self, session_id: str) -> None:
        _ = session_id
        with self._lock:
            self._reset_epoch += 1
            self._committed.clear()
            self._owned_frames.clear()
            self._owned_frame_bytes = 0

    def on_close(self, session_id: str) -> None:
        _ = session_id
        with self._lock:
            self._closed = True
            self._reset_epoch += 1
            self._committed.clear()
            self._owned_frames.clear()
            self._owned_frame_bytes = 0
        _unregister_active_video_adapter(self.session_id, self)

    def as_callbacks(self) -> Any:
        return self._ov.OmniVideoCallbacks(
            encode_frame=self.encode_frame,
            prefill_frame=self.prefill_frame,
            session_id=self.session_id,
            on_reset=self.on_reset,
            on_close=self.on_close,
        )


def make_minicpmo_video_pipeline_factory(
    engine: Any,
    tok: Any,
    *,
    framing: str | None = None,
) -> Callable[[str], Any] | None:
    """Build a session-bound EngineWorker-backed OmniVideoCallbacks factory for MiniCPM-o 5.5, or None."""
    if not _is_strict_minicpmo55_omni_video_worker(engine):
        return None
    if tok is None or _omni_vision_policy_module() is None:
        return None
    if not (
        callable(getattr(engine, "_write_all", None))
        and callable(getattr(engine, "_readline_bytes", None))
        and hasattr(engine, "lock")
    ):
        return None
    # Verify tokenizer can encode MiniCPM-o 5.5 <image>/</image> single-token delimiters before advertising.
    try:
        img_s = encode_chat_segments(tok, [("<image>", True)], worker=engine, framing=framing)
        img_e = encode_chat_segments(tok, [("</image>", True)], worker=engine, framing=framing)
        if len(img_s) != 1 or len(img_e) != 1:
            return None
    except Exception:
        return None

    def _factory(session_id: str) -> Any:
        return MiniCpmOEngineVideoAdapter(
            session_id=session_id,
            engine=engine,
            tok=tok,
            framing=framing,
        ).as_callbacks()

    return _factory


def _resolve_omni_video_pipeline_factory(
    engine: Any,
    *,
    video_pipeline_factory: Any = None,
    tok: Any = None,
    framing: str | None = None,
) -> Any:
    """Return a session-bound ``(session_id) -> OmniVideoCallbacks`` factory if wired, else ``None``."""
    if video_pipeline_factory is False:
        return None
    if callable(video_pipeline_factory):
        import inspect

        try:
            n_pos = sum(
                1
                for p in inspect.signature(video_pipeline_factory).parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.default is inspect.Parameter.empty
            )
            has_varargs = any(
                p.kind is inspect.Parameter.VAR_POSITIONAL
                for p in inspect.signature(video_pipeline_factory).parameters.values()
            )
        except (TypeError, ValueError):
            n_pos, has_varargs = 1, False
        if n_pos >= 2 or has_varargs:
            return lambda session_id, _f=video_pipeline_factory, _e=engine: _f(session_id, _e)
        return video_pipeline_factory
    if engine is None:
        return None
    eng_factory = getattr(engine, "omni_video_pipeline_factory", None)
    if callable(eng_factory):
        return eng_factory
    enc_f = getattr(engine, "omni_video_encode_frame", None)
    pre_f = getattr(engine, "omni_video_prefill_frame", None)
    if callable(enc_f) and callable(pre_f):
        on_reset = getattr(engine, "omni_video_reset_session", None)
        on_close = getattr(engine, "omni_video_close_session", None)
        return lambda session_id, _ef=enc_f, _pf=pre_f, _rst=on_reset, _cls=on_close: {
            "session_id": session_id,
            "encode_frame": _ef,
            "prefill_frame": _pf,
            "on_reset": _rst if callable(_rst) else None,
            "on_close": _cls if callable(_cls) else None,
        }
    enc = getattr(engine, "omni_video_encode_slices", None)
    pre = getattr(engine, "omni_video_prefill_chunk", None)
    if callable(enc) and callable(pre):
        on_reset = getattr(engine, "omni_video_reset_session", None)
        on_close = getattr(engine, "omni_video_close_session", None)
        return lambda session_id, _enc=enc, _pre=pre, _rst=on_reset, _cls=on_close: {
            "session_id": session_id,
            "encode_slices": _enc,
            "prefill_chunk": _pre,
            "on_reset": _rst if callable(_rst) else None,
            "on_close": _cls if callable(_cls) else None,
        }
    return make_minicpmo_video_pipeline_factory(engine, tok, framing=framing)


def supports_omni_video(engine: Any, *, video_pipeline_factory: Any = None) -> bool:
    """True strictly when engine is a MiniCPM-o 5.5 vision worker (vision=1 & vision_framing=minicpmo5)
    AND real session-bound native encoder + prefill callbacks are wired (#796 / W75M5M-Server).

    Fails closed (returns ``False``) for non-MiniCPM-o workers and unwired engines, while preserving
    HTTP single-image ``client_capabilities.vision`` and ``#793`` contracts intact.
    """
    if not _is_strict_minicpmo55_omni_video_worker(engine):
        return False
    return _has_wired_omni_video_callbacks(engine, video_pipeline_factory=video_pipeline_factory)


def _deepseek41_slot_cap() -> tuple[int, str]:
    """The slot limit under B70_DSV41_WIDE64=0 / B70_DSV41_WIDE128=0 (exact "0"), as in b70_engine."""
    if os.environ.get("B70_DSV41_WIDE64") == "0":
        return 32, " (B70_DSV41_WIDE64=0)"
    if os.environ.get("B70_DSV41_WIDE128") == "0":
        return 64, " (B70_DSV41_WIDE128=0)"
    return DEEPSEEK41_MAX_SLOTS, ""


def max_slots_for(arch: str) -> int:
    if arch == "nemochonk":
        return 1  # NemoChonkGraph keeps one sequence; b70_engine refuses --slots > 1
    return _deepseek41_slot_cap()[0] if arch == "deepseek41" else MAX_SLOTS


def resolve_mode_kv(
    mode: str | None,
    kv: str | None,
    arch: str = "",
    *,
    minicpmo55: bool = False,
) -> tuple[str, str]:
    """Effective (--mode, --kv) for b70_engine: f16 for lossless, q8 for balanced/speed, and --kv q8 alone means
    balanced. An FP16-KV-only architecture keeps f16 by default and refuses an explicit Q8_0 KV; DeepSeek-V4.1
    additionally accepts explicit --kv fp4 in balanced/speed (never lossless) and only on arch=deepseek41.
    Muse Glimmer and MiniCPM-o 5.5 default to f16 in balanced/speed and allow explicit --kv q8/q8_0 opt-in."""
    eff_kv = "q8" if kv == "q8_0" else kv
    if eff_kv == "fp4" and arch != "deepseek41":
        raise ValueError(f"--kv fp4 is supported only on arch=deepseek41 (got arch={arch or 'unknown'})")
    if arch in FP16_KV_ONLY_ARCHS:
        if eff_kv == "q8":
            raise ValueError(f"arch={arch} keeps a 16-bit KV cache in every mode; b70_engine refuses --kv {kv} "
                             "(drop --kv or pass --kv f16)")
        eff_mode = mode if mode is not None else ("balanced" if eff_kv == "fp4" else "lossless")
        if arch == "deepseek41" and eff_mode not in DEEPSEEK41_MODES:
            raise ValueError(f"deepseek41 (DeepSeek-V4.1-Flash) runs --mode lossless, balanced, or speed with FP16 KV; "
                             f"--mode {eff_mode} is not implemented")
        if eff_kv == "fp4":
            if eff_mode == "lossless":
                raise ValueError("deepseek41 --kv fp4 is lossy and requires --mode balanced or speed "
                                 "(refused with --mode lossless)")
            if eff_mode not in ("balanced", "speed"):
                raise ValueError(f"deepseek41 --kv fp4 supports --mode balanced or speed, got --mode {eff_mode}")
            return eff_mode, "fp4"
        return eff_mode, "f16"
    if arch == "muse-glimmer" or minicpmo55 or arch == "minicpmo55":
        eff_mode = mode if mode is not None else ("balanced" if eff_kv == "q8" else "lossless")
        if eff_mode == "lossless" and eff_kv == "q8":
            label = "minicpmo55" if (minicpmo55 or arch == "minicpmo55") else f"arch={arch}"
            raise ValueError(f"{label} --mode lossless requires --kv f16")
        return eff_mode, ("f16" if eff_kv is None else eff_kv)
    eff_mode = mode if mode is not None else ("balanced" if eff_kv == "q8" else "lossless")
    if eff_kv is None:
        eff_kv = "f16" if eff_mode == "lossless" else "q8"
    return eff_mode, eff_kv


def _moe_host_gb(value: str) -> str:
    if value == "auto":
        return value
    if re.fullmatch(r"\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        gib = float(value)
        if math.isfinite(gib) and 0 <= gib <= 4096:
            return value
    raise argparse.ArgumentTypeError("expected 'auto' or a non-negative number of GiB (0..4096)")


def _xeh_path(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise argparse.ArgumentTypeError("expected a non-empty value ('auto', 'off', or file path)")
    if value in ("auto", "off"):
        return value
    return os.path.abspath(os.path.expanduser(value))


def validate_deepseek41_args(card_groups: list[str], slots: int, dflash: str, mtp: int, lookup: int | None,
                             draft: str, spec: int | None, xeh: str | None = None,
                             prefill_borrow: bool | None = None) -> None:
    """b70_engine's deepseek41 launch rules, checked before any worker starts loading 154 GiB of weights.

    Drafting is a DSpark --draft <dspark.gguf> [--spec 1..5], or prompt lookup --lookup 1..5 without --draft
    (--lookup 0 or omitted leaves it off); never both."""
    if xeh is not None:
        try:
            _xeh_path(xeh)
        except argparse.ArgumentTypeError as exc:
            raise ValueError(f"--xeh: {exc}") from exc
    if prefill_borrow is not None and not isinstance(prefill_borrow, bool):
        raise ValueError("--prefill-borrow must be a boolean")
    if not card_groups:
        raise ValueError("deepseek41 requires at least one card group")
    for group in card_groups:
        ids = [c.strip() for c in group.split(",")]
        if (not DEEPSEEK41_EP_RANGE[0] <= len(ids) <= DEEPSEEK41_EP_RANGE[1]
                or not all(c.isascii() and c.isdecimal() for c in ids)
                or len(set(map(int, ids))) != len(ids)):
            raise ValueError(f"deepseek41 requires 1..{DEEPSEEK41_MAX_CARDS} distinct non-negative card indices "
                             f"per replica, got {group!r}")
    max_slots, suffix = DEEPSEEK41_MAX_SLOTS, ""
    if os.environ.get("B70_DSV41_WIDE64") == "0":
        max_slots, suffix = 32, " (B70_DSV41_WIDE64=0)"
    elif os.environ.get("B70_DSV41_WIDE128") == "0":
        max_slots, suffix = 64, " (B70_DSV41_WIDE128=0)"
    if not 1 <= slots <= max_slots:
        raise ValueError(f"deepseek41 supports --slots 1..{max_slots} (got {slots}){suffix}")
    if slots > 1 and draft:
        raise ValueError("deepseek41 --draft requires --slots 1")
    if dflash or mtp > 0:
        raise ValueError(f"deepseek41 has no --dflash or --mtp drafter; use --draft <dspark.gguf> "
                         f"[--spec 1..{DSPARK_SPEC_MAX}] or --lookup 1..{DEEPSEEK41_LOOKUP_MAX}")
    if lookup:
        if isinstance(lookup, bool) or not isinstance(lookup, int) or not 1 <= lookup <= DEEPSEEK41_LOOKUP_MAX:
            raise ValueError(f"deepseek41 prompt lookup is --lookup 1..{DEEPSEEK41_LOOKUP_MAX} (0 turns it off); "
                             f"got {lookup!r}")
        if slots > 1:
            raise ValueError("deepseek41 --lookup requires --slots 1")
        if draft:
            raise ValueError(f"deepseek41 drafts with either --draft <dspark.gguf> or --lookup 1..{DEEPSEEK41_LOOKUP_MAX},"
                             " not both")
    if spec is not None:
        if not draft:
            raise ValueError("--spec needs --draft <dspark.gguf> with deepseek41")
        if not 1 <= spec <= DSPARK_SPEC_MAX:
            raise ValueError(f"--spec must be 1..{DSPARK_SPEC_MAX} with a deepseek41 DSpark --draft (got {spec})")


def _deepseek41_offload_args(embed_host: bool | None, moe_host_gb: str | None,
                             xeh: str | None, prefill_borrow: bool | None) -> list[str]:
    """Only explicit options override the worker's inherited environment."""
    flags = []
    if embed_host is not None:
        flags.append("--embed-host" if embed_host else "--no-embed-host")
    if moe_host_gb is not None:
        flags.extend(["--moe-host-gb", moe_host_gb])
    if xeh is not None:
        flags.extend([f"--xeh={xeh}"] if xeh.startswith("-") else ["--xeh", xeh])
    if prefill_borrow is not None:
        flags.append("--prefill-borrow" if prefill_borrow else "--no-prefill-borrow")
    return flags


def validate_dflash_args(dflash: str, dflash_spec: int, mtp: int, slots: int, mtp_weights: str | None = None) -> None:
    """Qwen4 DFlash-2 supports up to eight slots and one to seven drafts per slot."""
    if mtp_weights is not None and (not mtp_weights or mtp_weights.startswith("-")):
        raise ValueError("--mtp-weights needs a path that does not start with '-'")
    if not dflash:
        return
    if mtp_weights or os.environ.get("B70_MTP_WEIGHTS"):
        raise ValueError("--mtp-weights and --dflash are mutually exclusive")
    if not 1 <= slots <= 8:
        raise ValueError(f"--dflash requires --slots 1..8 (got {slots})")
    if mtp > 0:
        raise ValueError(f"--dflash and --mtp {mtp} are mutually exclusive (DFlash-2 replaces blk.40 MTP)")
    if dflash_spec is not None and (dflash_spec < 1 or dflash_spec > 7):
        raise ValueError(f"Invalid --dflash-spec {dflash_spec}; expected 1..7")


PROMPT_LOOKUP_MAX = 7  # b70_engine --lookup/--prompt-lookup K (0 disables)


def validate_lookup_args(lookup: Any, slots: int, dflash: str, draft: str, mtp: int) -> None:
    """--lookup K (prompt-lookup n-gram drafting, Wave-16F): None defers to B70_PROMPT_LOOKUP, 0 disables,
    1..7 is the draft depth. Verified by the unchanged target model; one sequence only and no other drafter."""
    if lookup is None:
        return
    if isinstance(lookup, bool) or not isinstance(lookup, int):
        raise ValueError(f"Invalid --lookup {lookup!r}; expected an integer 0..{PROMPT_LOOKUP_MAX}")
    if lookup < 0 or lookup > PROMPT_LOOKUP_MAX:
        raise ValueError(f"Invalid --lookup {lookup}; expected 0..{PROMPT_LOOKUP_MAX}")
    if lookup == 0:
        return
    if slots > 1:
        raise ValueError(f"--lookup {lookup} requires --slots 1 (got {slots})")
    if dflash:
        raise ValueError(f"--lookup {lookup} and --dflash are mutually exclusive")
    if draft:
        raise ValueError(f"--lookup {lookup} and --draft are mutually exclusive")
    if mtp > 0:
        raise ValueError(f"--lookup {lookup} and --mtp {mtp} are mutually exclusive")


DRAFT_MTP_MAX = 4  # Gemma-4 / Qwen3.5-3.8 MTP --draft depth (b70_engine: --mtp 0..4 or --spec 1..4)
MUSE_DFLASH_SPEC_MAX = 16  # Muse Glimmer DFlash-2 --draft depth (engine defaults bal_m16_q4k to 15; allow 1..16)


def validate_muse_args(card_groups: list[str], slots: int, dflash: str, mtp: int, mtp_adaptive: bool,
                       draft: str, spec: int | None, *, mtp_tau: float | None = None,
                       mtp_tau_cum: float | None = None, mtp_weights: str | None = None) -> None:
    """Admit one Muse target per replica and only the GGUF form of DFlash-2."""
    if not card_groups or any(len(group.split(",")) not in (1, 2, 4) for group in card_groups):
        raise ValueError("Muse Glimmer needs 1, 2 or 4 cards per replica")
    if type(slots) is not int or (slots != 1 and (not 2 <= slots <= 16 or draft or
                                                  any(len(group.split(",")) != 1 for group in card_groups))):
        raise ValueError("Muse Glimmer --slots 2..16 needs 1 card per replica and no --draft")
    if dflash or mtp not in (-1, 0) or mtp_adaptive or mtp_tau is not None or mtp_tau_cum is not None or mtp_weights:
        raise ValueError("Muse Glimmer uses --draft <DFlash-2.gguf>. Omit --dflash and MTP options.")
    if spec is not None and (not draft or type(spec) is not int or not 1 <= spec <= MUSE_DFLASH_SPEC_MAX):
        raise ValueError(f"Muse Glimmer --spec needs --draft and a depth in 1..{MUSE_DFLASH_SPEC_MAX}")


def validate_inkling_args(draft: str, vision: str, dflash: str, spec: int | None, mtp: int, slots: int,
                          *, spec_max: int = 7) -> None:
    """--draft <drafter.gguf> [--spec N | --mtp N] and --vision <mmproj.gguf>, one sequence only.

    --draft is the Inkling-2 DFlash-2 drafter (--spec 1..7), the Muse Glimmer DFlash-2 drafter (--spec 1..15), the
    Gemma-4 gemma4-assistant MTP drafter, the Qwen3.5/3.8 nextn MTP GGUF (depth --spec 1..4 or --mtp 0..4), the
    DeepSeek-V4.1 DSpark drafter (--spec 1..5, no --mtp) or the LFM2.5 MoE (lfm2moe) DSpark drafter (--spec 1..7,
    one card, one slot, no --vision). The depth is given once; b70_engine applies the arch-specific range (and
    ignores --mtp for Inkling-2, which has no MTP head)."""
    if draft:
        if dflash:
            raise ValueError("--draft (GGUF) and --dflash (Qwen4 DFlash-2 directory) are mutually exclusive")
        if slots != 1:
            raise ValueError(f"--draft requires --slots 1 (got {slots})")
        if mtp < -1 or mtp > DRAFT_MTP_MAX:
            raise ValueError(f"Invalid --mtp {mtp} with --draft; expected 0..{DRAFT_MTP_MAX} (or -1 auto) for MTP drafter depth")
        if spec is not None and mtp > 0:
            raise ValueError(f"--spec {spec} and --mtp {mtp} both set the --draft depth; pass only one")
        if spec is not None and (spec < 1 or spec > spec_max):
            raise ValueError(f"Invalid --spec {spec}; expected 1..{spec_max} with --draft")
    if vision and slots > 1:
        raise ValueError(f"--vision requires --slots 1 (got {slots}); the wide worker protocol has no image command")


def validate_minicpmo_omni_args(
    audio: str,
    tts: str,
    token2wav: str,
    *,
    arch: str = "",
    card_groups: list[str] | None = None,
    slots: int = 1,
    draft: str = "",
    dflash: str = "",
    dflash_spec: int | None = None,
    mtp: int = -1,
    lookup: int | None = None,
) -> None:
    """Validate MiniCPM-o 5.5 native omni tower flags (--audio, --tts, --token2wav) matching b70_engine.cpp."""
    if not (audio or tts or token2wav):
        return
    for flag, val in (("--audio", audio), ("--tts", tts), ("--token2wav", token2wav)):
        if val and val.startswith("-"):
            raise ValueError(f"{flag} needs a path that does not start with '-'")
    flag = "--audio" if audio else ("--tts" if tts else "--token2wav")
    if arch and arch not in ("qwen35", "qwen35moe"):
        raise ValueError(f"{flag} requires a qwen35 / qwen35moe (MiniCPM-o 5.5) model (got arch={arch})")
    if slots != 1:
        raise ValueError(f"{flag} requires --slots 1 (got {slots})")
    if (tts or token2wav) and card_groups and any(len(g.split(",")) > 1 for g in card_groups):
        tflag = "--tts" if tts else "--token2wav"
        raise ValueError(f"{tflag} runs on one card per replica (--card N)")
    if draft or dflash or dflash_spec is not None or mtp > 0 or (lookup is not None and lookup > 0):
        raise ValueError(
            f"{flag} cannot be combined with --draft, --dflash, --spec, --mtp > 0 or --lookup > 0"
        )


class _PictureMarker(str):
    """An internal image position, distinguishable from text supplied by the client."""


class _ImageSource(str):
    """An image URL carrying its OpenAI ``detail`` level (low | high | auto) and optional ``max_slice_nums``."""

    detail: str = "auto"
    max_slice_nums: int | None = None

    def __new__(cls, url: str, detail: str = "auto", max_slice_nums: int | None = None) -> "_ImageSource":
        obj = super().__new__(cls, url)
        obj.detail = detail
        obj.max_slice_nums = max_slice_nums
        return obj


# OpenAI image_url.detail caps on the longest side. auto/high keep 1080p browser screenshots crisp.
_DETAIL_MAX_SIDE = {"low": 512, "high": 1920, "auto": 1920}
_VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v")
_VIDEO_SUBTYPES = {"mp4": ".mp4", "webm": ".webm", "x-matroska": ".mkv", "mkv": ".mkv",
                   "quicktime": ".mov", "mov": ".mov", "x-msvideo": ".avi", "avi": ".avi",
                   "x-m4v": ".m4v", "m4v": ".m4v"}
# Restrict ffmpeg/ffprobe strictly to self-contained container demuxers (blocks hls/m3u8/concat/dash/sdp playlist LFI).
_FFMPEG_VIDEO_FORMAT_WHITELIST = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"
_AUDIO_FORMATS = ("wav", "mp3", "ogg", "flac", "m4a", "webm", "aac")
_AUDIO_BYTES = 32 * 1024 * 1024
_TRANSCRIPTION_BODY_BYTES = 64 * 1024 * 1024
_VOICE_TRANSCRIPTION_BODY_BYTES = 32 * 1024 * 1024 + 64 * 1024  # voice_server.hpp: kMaxTranscribeBodyBytes
_AUDIO_HELPER_HINT = (
    "Audio input requires --audio-helper asr (managed XPU/CPU Whisper or Qwen3-ASR), "
    "--audio-helper whisper:<model.bin>, or --audio-helper http://HOST:PORT/v1/audio/transcriptions"
)
# data:audio/<subtype> and URL suffixes -> the input_audio format name the helper receives.
_AUDIO_SUBTYPES = {"wav": "wav", "x-wav": "wav", "wave": "wav", "vnd.wave": "wav", "mpeg": "mp3", "mp3": "mp3",
                   "ogg": "ogg", "opus": "ogg", "flac": "flac", "x-flac": "flac", "mp4": "m4a", "m4a": "m4a",
                   "x-m4a": "m4a", "aac": "aac", "webm": "webm"}
_AUDIO_MIME = {"mp3": "audio/mpeg", "m4a": "audio/mp4", "wav": "audio/wav"}
_AUDIO_CACHE_SIZE = 128
_WAV_RATE = 16000


class _VideoSource(list):
    """Frame image URLs or private RGB views of one video that the worker encodes as a single native V temporal block."""


class _DecodedVideo(tuple):
    """(n_frames, width, height, concatenated RGB8 bytes or ordered RGB8 views) for one V command."""

    def __new__(cls, n_frames: int, width: int, height: int,
                pixels: bytes | tuple[memoryview, ...]) -> "_DecodedVideo":
        return super().__new__(cls, (n_frames, width, height, pixels))


def _vision_enabled(engine: Any) -> bool:
    # Pre-capability bundles supported I when started with a projector. An
    # explicit capability always takes precedence over the launch argument.
    caps = getattr(engine, "capabilities", {})
    return caps["vision"] == "1" if "vision" in caps else bool(getattr(engine, "vision", ""))


def _vision_hint(engine: Any) -> str:
    import shlex

    message = "Image input requires a worker with vision=1. "
    model = getattr(engine, "model_path", None)
    if model:
        path = Path(model).expanduser()
        folder = path if path.is_dir() else path.parent
        try:
            projector = min((p for p in folder.glob("*mmproj*.gguf") if p != path and p.is_file()), default=None)
        except OSError:
            projector = None
        if projector:
            return message + f"Pass --vision {shlex.quote(str(projector))} or launch via 'b70 serve <model>'."
    return message + "Run 'b70 pull <model> --vision' or pass --vision-helper qwen3.5-4b."


def _native_video_enabled(engine: Any) -> bool:
    """@@CAP video=1 (Track A: qwen4exp, qwen35, qwen35moe) on a vision worker; ARCANE_VIDEO_NATIVE=0 opts out."""
    caps = getattr(engine, "capabilities", {}) or {}
    return (caps.get("video") == "1" and _vision_enabled(engine)
            and os.environ.get("ARCANE_VIDEO_NATIVE", "1") != "0")


def _image_detail(part: dict) -> str:
    image_url = part.get("image_url")
    detail = image_url.get("detail") if isinstance(image_url, dict) else None
    if detail is None:
        detail = part.get("detail")
    if detail is None:
        return "auto"
    if detail not in _DETAIL_MAX_SIDE:
        raise ChatRequestError("image_url.detail must be one of low, high or auto")
    return detail


def _image_max_slice_nums(part: dict, *, default: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS) -> int:
    image_url = part.get("image_url")
    val = image_url.get("max_slice_nums") if isinstance(image_url, dict) else None
    if val is None:
        val = part.get("max_slice_nums")
    return parse_max_slice_nums(val, default=default)


def _video_max_frames() -> int:
    try:
        value = int(os.environ.get("ARCANE_VIDEO_MAX_FRAMES", "8"))
    except ValueError:
        value = 8
    return max(1, min(value, 64))


def _uniform_sample(items: list, limit: int) -> list:
    if len(items) <= limit:
        return list(items)
    return [items[(2 * i + 1) * len(items) // (2 * limit)] for i in range(limit)]


def _read_video_bytes(url: str) -> tuple[bytes, str]:
    if url.startswith("data:"):
        header, comma, body = url.partition(",")
        low = header.lower()
        if not comma or not low.startswith("data:video/") or not low.endswith(";base64") \
                or len(body) > 4 * ((_IMAGE_BYTES + 2) // 3):
            raise ChatRequestError("Expected a base64 video data URL of at most 32 MiB")
        subtype = low[len("data:video/"):-len(";base64")].split(";")[0]
        suffix = _VIDEO_SUBTYPES.get(subtype) if subtype else ".mp4"
        if suffix is None:
            raise ChatRequestError("Unsupported video format: send mp4/webm/mkv/mov/avi or a list of frame images")
        try:
            data = base64.b64decode(body, validate=True)
        except ValueError as exc:
            raise ChatRequestError("Video data URL is not valid base64") from exc
        return data, suffix
    parsed = urlsplit(url)
    suffix = Path(parsed.path).suffix.lower() or ".mp4"
    if suffix not in _VIDEO_EXTENSIONS:
        raise ChatRequestError("Unsupported video format: send mp4/webm/mkv/mov/avi or a list of frame images")
    try:
        if parsed.scheme in ("http", "https"):
            data = _fetch_image(url)
        elif not parsed.scheme or (parsed.scheme == "file" and parsed.netloc in ("", "localhost")):
            data = _read_local_image(url2pathname(parsed.path) if parsed.scheme else url)
        else:
            raise ChatRequestError("Expected a video data URL, HTTP(S) URL or local video file")
    except ChatRequestError:
        raise
    except (OSError, ValueError, OverflowError, http.client.HTTPException) as exc:
        raise ChatRequestError("Could not read video") from exc
    if len(data) > _IMAGE_BYTES:
        raise ChatRequestError("Video exceeds 32 MiB")
    return data, suffix


# Opt in while the single-pass path is qualified on more codecs and containers.
# 64 1080p RGB frames occupy just under 380 MiB. Budget the repeated frames too.
_VIDEO_RGB_BYTES = 384 * 1024 * 1024
_VIDEO_METADATA_BYTES = 64 * 1024
_VIDEO_TIMEOUT = 30


@dataclass(frozen=True)
class _RGBFrame:
    """A view into a private, unlinked RGB spool. Never accepted from the wire."""
    width: int
    height: int
    pixels: memoryview


class _PipeReaders:
    """One blocking reader per subprocess pipe; only the owner consumes the queue.

    Each reader owns a duplicate descriptor until its OS read returns. A
    descendant can keep a write handle open after the direct child is reaped.
    Retiring the parent must not wait indefinitely for that unrelated handle.
    """

    def __init__(self):
        self.chunks: queue.Queue[tuple[int, bytes | None | Exception]] = queue.Queue(maxsize=256)
        self.stopping = threading.Event()
        self.threads: list[threading.Thread] = []

    def start(self, fd: int) -> None:
        owned = os.dup(fd)
        try:
            thread = threading.Thread(target=self._read, args=(fd, owned), daemon=True,
                                      name="arcane-subprocess-reader")
            thread.start()
        except BaseException:
            os.close(owned)
            raise
        self.threads.append(thread)

    def _read(self, fd: int, owned: int) -> None:
        try:
            while not self.stopping.is_set():
                try:
                    chunk = os.read(owned, 65536) or None
                except Exception as exc:
                    chunk = exc
                # Keep the original descriptor as the queue label for the
                # consumer, not as a live descriptor to read or close.
                while not self.stopping.is_set():
                    try:
                        self.chunks.put((fd, chunk), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if not isinstance(chunk, bytes):
                    return
        finally:
            os.close(owned)

    def close(self) -> None:
        self.stopping.set()
        # Reaping the direct child normally releases every blocked reader.
        # Use one shared deadline: an inherited pipe handle need not produce EOF.
        deadline = time.monotonic() + 0.25
        for thread in self.threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))
        if any(thread.is_alive() for thread in self.threads):
            try:
                print("[universal_server] ERROR retired subprocess reader still blocked; "
                      "retaining private pipe descriptor until OS read returns",
                      file=sys.stderr, flush=True)
            except (OSError, ValueError):
                pass


class _PipeWriter:
    """One Windows blocking writer per worker; caller keeps the wire lock.

    The writer owns a duplicate descriptor until it exits. Even if a child
    fails to release the pipe during retirement, closing the parent's stream
    cannot recycle the descriptor under a pending write.
    """

    def __init__(self, fd: int, *, clock=None):
        self._fd = os.dup(fd)
        self._clock = clock
        self._last_write_finish_ts: float | None = None
        self._requests = queue.Queue(maxsize=1)
        self._stopping = threading.Event()
        self._poisoned = False
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="arcane-engine-stdin")
        try:
            self._thread.start()
        except BaseException:
            os.close(self._fd)
            raise

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def _run(self) -> None:
        try:
            while not self._stopping.is_set():
                item = self._requests.get()
                if item is None or self._stopping.is_set():
                    if item is not None:
                        _, reply, _ = item
                        with suppress(concurrent.futures.InvalidStateError):
                            reply.set_exception(BrokenPipeError("engine writer stopped"))
                    break
                data, reply, deadline = item
                remaining = None
                try:
                    if self._poisoned:
                        raise BrokenPipeError("engine stdin pipe corrupted after failed write")
                    remaining = memoryview(data)
                    while remaining:
                        if self._stopping.is_set():
                            raise BrokenPipeError("engine writer stopped")
                        if self._poisoned:
                            raise BrokenPipeError("engine stdin pipe corrupted after failed write")
                        if deadline is not None and self._now() >= deadline:
                            raise TimeoutError("engine stdin write timed out")
                        written = os.write(self._fd, remaining)
                        if written <= 0:
                            raise BrokenPipeError("engine stdin closed")
                        remaining = remaining[written:]
                    # Record actual writer completion timestamp immediately after final os.write (#571).
                    finish_ts = self._now()
                    self._last_write_finish_ts = finish_ts
                    if self._stopping.is_set():
                        raise BrokenPipeError("engine writer stopped")
                    if self._poisoned:
                        raise BrokenPipeError("engine stdin pipe corrupted after failed write")
                    if deadline is not None and finish_ts > deadline:
                        raise TimeoutError("engine stdin write timed out")
                except Exception as exc:
                    self._poisoned = True
                    with suppress(concurrent.futures.InvalidStateError):
                        reply.set_exception(exc)
                else:
                    with suppress(concurrent.futures.InvalidStateError):
                        reply.set_result(None)
                finally:
                    # Do not retain a cold long-context command while idle.
                    del item, data, reply, remaining
        finally:
            os.close(self._fd)

    def write(self, data: bytes, deadline: float | None) -> None:
        if self._stopping.is_set():
            raise BrokenPipeError("engine writer stopped")
        if self._poisoned:
            raise BrokenPipeError("engine stdin pipe corrupted after failed write")
        if deadline is not None and deadline <= self._now():
            raise TimeoutError("engine stdin write timed out")
        reply = concurrent.futures.Future()
        # EngineWorker's lock serializes every call. A full queue signals
        # that the wire is already unusable; do not wait for queue capacity.
        try:
            self._requests.put_nowait((data, reply, deadline))
        except queue.Full:
            raise BrokenPipeError("engine stdin writer already busy") from None
        while True:
            timeout = 0.2 if deadline is None else max(0.0, min(0.2, deadline - self._now()))
            try:
                reply.result(timeout=timeout)
                return
            except concurrent.futures.TimeoutError:
                if self._stopping.is_set():
                    raise BrokenPipeError("engine writer stopped") from None
                if deadline is not None and self._now() >= deadline:
                    self._poisoned = True
                    raise TimeoutError("engine stdin write timed out") from None

    def close(self) -> None:
        self._stopping.set()
        # Drop an abandoned command if its caller timed out before the
        # writer ever took it. No further submit can occur under the lock.
        with suppress(queue.Empty):
            abandoned = self._requests.get_nowait()
            if abandoned is not None:
                _, reply, _ = abandoned
                with suppress(concurrent.futures.InvalidStateError):
                    reply.set_exception(BrokenPipeError("engine writer stopped"))
        with suppress(queue.Full):
            self._requests.put_nowait(None)
        # The owner reaps the direct child first. Never let an inherited
        # handle keep the transaction lock held indefinitely. The daemon
        # retains its own fd until the outstanding OS write actually ends.
        self._thread.join(timeout=0.2)
        if self._thread.is_alive():
            print("[universal_server] ERROR retired engine stdin writer still blocked; "
                  "retaining its private pipe descriptor", file=sys.stderr, flush=True)


def _video_pipe(command: list[str], output: Any, limit: int) -> bytes:
    """Drain both pipes under one deadline, bounding the spool and the side channel."""
    meta = bytearray()
    deadline = time.monotonic() + _VIDEO_TIMEOUT

    def consume(stderr: bool, chunk: bytes) -> None:
        nonlocal limit
        if stderr:
            if len(meta) + len(chunk) > _VIDEO_METADATA_BYTES:
                raise ValueError("Excess video metadata")
            meta.extend(chunk)
        else:
            if len(chunk) > limit:
                raise ValueError("Excess video data")
            limit -= len(chunk)
            output.write(chunk)

    readers = _PipeReaders() if _use_non_select_pipes() else None
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0) as child:
        try:
            if readers is not None:
                stderr_fd = child.stderr.fileno()
                readers.start(child.stdout.fileno())
                readers.start(stderr_fd)
                pending = 2
                while pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, _VIDEO_TIMEOUT)
                    try:
                        fd, chunk = readers.chunks.get(timeout=remaining)
                    except queue.Empty:
                        raise subprocess.TimeoutExpired(command, _VIDEO_TIMEOUT) from None
                    if chunk is None:
                        pending -= 1
                    elif isinstance(chunk, Exception):
                        raise chunk
                    else:
                        consume(fd == stderr_fd, chunk)
            else:
                with selectors.DefaultSelector() as sel:
                    sel.register(child.stdout, selectors.EVENT_READ)
                    sel.register(child.stderr, selectors.EVENT_READ)
                    while sel.get_map():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not (events := sel.select(remaining)):
                            raise subprocess.TimeoutExpired(command, _VIDEO_TIMEOUT)
                        for key, _ in events:
                            chunk = os.read(key.fd, 65536)
                            if not chunk:
                                sel.unregister(key.fd)
                            else:
                                consume(key.fileobj is child.stderr, chunk)
            if child.wait(timeout=max(0, deadline - time.monotonic())):
                raise ValueError("Video decoder failed")
        except BaseException:
            child.kill()
            child.wait()
            raise
        finally:
            if readers is not None:
                readers.close()
    return bytes(meta)


def _video_rgb_stream(probe: dict) -> tuple[int, int, Fraction] | None:
    """Only fixed, unrotated, zero-origin H.264. Preserve PNG color handling elsewhere."""
    if not isinstance(probe, dict):
        return None
    streams = probe.get("streams")
    fmt = probe.get("format")
    if not isinstance(streams, list) or not isinstance(fmt, dict):
        return None
    if len(streams) != 1 or fmt.get("start_time") != "0.000000":
        return None
    stream = streams[0]
    if not isinstance(stream, dict):
        return None
    tags = stream.get("tags")
    if (stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p"
            or stream.get("start_pts") != 0 or stream.get("side_data_list")
            or (isinstance(tags, dict) and tags.get("rotate"))):
        return None
    w, h = stream.get("width"), stream.get("height")
    if (not isinstance(w, int) or isinstance(w, bool) or not isinstance(h, int) or isinstance(h, bool)
            or min(w, h) <= 0 or max(w, h) > _DETAIL_MAX_SIDE["auto"] or w * h > _IMAGE_PIXELS):
        return None
    tb_raw = stream.get("time_base")
    if not isinstance(tb_raw, str):
        return None
    try:
        tb = Fraction(tb_raw)
    except (ValueError, ZeroDivisionError):
        return None
    return (w, h, tb) if tb > 0 else None


def _sample_rgb(ffmpeg: str, inputs: list[str], path: str, geometry: tuple[int, int, Fraction],
                labels: list[float]) -> list[tuple[_RGBFrame, float]]:
    width, height, tb = geometry
    stride = width * height * 3
    budget = stride * len(labels)
    if budget > _VIDEO_RGB_BYTES:
        raise ValueError("Video RGB budget exceeded")
    # Match the original input -ss strings, including their millisecond rounding.
    # t=pts*TB can be just below the target at equality, e.g. 56832/15360.
    cuts = [math.ceil(Fraction(f"{at:.3f}") / tb) for at in labels]
    if cuts[-1] >= 2**53:
        raise ValueError("Video timestamps exceed exact integer range")
    crosses = "+".join(f"gte(pts,{c})*if(isnan(prev_pts),1,lt(prev_pts,{c}))" for c in dict.fromkeys(cuts))
    scale = f"{tb.numerator}/{tb.denominator}"
    # mux_pre is a packet receipt, not a human-readable showinfo log. Pin both
    # clocks and reject any diagnostics interleaved with the packet records.
    command = [ffmpeg, "-nostdin", "-v", "error", "-xerror", *inputs, "-i", path, "-map", "0:v:0",
               "-vf", f"settb={scale},select='gt({crosses},0)'", "-fps_mode", "passthrough",
               "-enc_time_base", scale, "-threads:v", "1", "-pix_fmt", "rgb24", "-c:v", "rawvideo",
               "-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "{n} {tb} {pts} {size}",
               "-f", "rawvideo", "pipe:1"]
    with tempfile.TemporaryFile() as spool:
        records = _video_pipe(command, spool, budget).splitlines()
        if not records or len(records) > len(labels) or spool.tell() != stride * len(records):
            raise ValueError("Missing or partial video frames")
        spool.flush()
        pixels = memoryview(mmap.mmap(spool.fileno(), 0, access=mmap.ACCESS_READ))
    frames = []
    previous = -1
    for i, record in enumerate(records):
        number, base, stamp, size = record.split()
        pts = int(stamp)
        if (int(number) != i or base != scale.encode() or int(size) != stride
                or not previous < pts < 2**53 or len(frames) >= len(cuts) or pts < cuts[len(frames)]):
            raise ValueError("Inconsistent video timestamp or frame size")
        previous = pts
        frame = _RGBFrame(width, height, pixels[i * stride:(i + 1) * stride])
        # Multiple midpoints can land on one frame. An unreached tail stays absent.
        while len(frames) < len(cuts) and cuts[len(frames)] <= pts:
            frames.append((frame, labels[len(frames)]))
    return frames


@contextmanager
def _staged_video_clip(data: bytes, suffix: str):
    """Keep a private path until the child exits, closing the writer before launch."""
    with tempfile.TemporaryDirectory(prefix="arcane-clip-", dir=_rgb_staging_dir()) as directory:
        clip_path = Path(directory) / ("input" + suffix)
        clip_path.write_bytes(data)
        yield str(clip_path)


def _extract_video_frames(url: str, limit: int,
                          clip: tuple[bytes, str] | None = None) -> list[tuple[str | _RGBFrame, float]]:
    """Uniformly sample (image URL or private RGB frame, original midpoint in seconds)."""
    import shutil

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise ChatRequestError("Video input requires ffmpeg/ffprobe on the server; "
                               "or send the video as a list of frame images")
    data, suffix = clip if clip is not None else _read_video_bytes(url)
    if suffix not in _VIDEO_EXTENSIONS:
        raise ChatRequestError("Unsupported video format: send mp4/webm/mkv/mov/avi or a list of frame images")
    if len(data) > _IMAGE_BYTES or not 1 <= limit <= 64:
        raise ChatRequestError("Video exceeds 32 MiB or invalid frame count")
    inputs = ["-protocol_whitelist", "file,pipe", "-format_whitelist", _FFMPEG_VIDEO_FORMAT_WHITELIST]
    with _staged_video_clip(data, suffix) as clip_path:
        try:
            info = io.BytesIO()
            _video_pipe([ffprobe, "-v", "error", *inputs, "-show_entries",
                         "format=duration,start_time:stream=codec_name,width,height,pix_fmt,time_base,start_pts"
                         ":stream_side_data=rotation:stream_tags=rotate", "-of", "json", clip_path],
                        info, _VIDEO_METADATA_BYTES)
            probe = json.loads(info.getvalue())
            duration = float(probe["format"]["duration"])
        except (subprocess.SubprocessError, KeyError, ValueError, OSError) as exc:
            raise ChatRequestError("Unsupported or unreadable video format") from exc
        if not 0 < duration < math.inf:
            raise ChatRequestError("Unsupported or unreadable video format")
        labels = [duration * (2 * i + 1) / (2 * limit) for i in range(limit)]
        if os.environ.get("ARCANE_VIDEO_SINGLE_DECODE") == "1" and suffix in (".mp4", ".m4v"):
            geometry = _video_rgb_stream(probe)
            if geometry is not None:
                try:
                    return _sample_rgb(ffmpeg, inputs, clip_path, geometry, labels)
                except (subprocess.SubprocessError, ValueError, OSError) as exc:
                    raise ChatRequestError("Could not extract frames from the video") from exc
        frames = []
        for at in labels:
            try:
                out = subprocess.run([ffmpeg, "-nostdin", "-v", "error", *inputs, "-ss", f"{at:.3f}",
                                      "-i", clip_path, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                                     stdin=subprocess.DEVNULL, capture_output=True, timeout=_VIDEO_TIMEOUT,
                                     check=True).stdout
            except (subprocess.SubprocessError, OSError) as exc:
                raise ChatRequestError("Could not extract frames from the video") from exc
            if out:
                frames.append(("data:image/png;base64," + base64.b64encode(out).decode(), at))
        if not frames:
            raise ChatRequestError("Could not extract frames from the video")
        return frames


def _fix_wav_sizes(wav: bytes) -> bytes:
    """ffmpeg cannot seek a pipe, so its RIFF/data sizes are placeholders; write the real ones."""
    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        return wav
    out = bytearray(wav)
    out[4:8] = (len(out) - 8).to_bytes(4, "little")
    pos = 12
    while pos + 8 <= len(out):
        size = int.from_bytes(out[pos + 4:pos + 8], "little")
        if out[pos:pos + 4] == b"data":
            out[pos + 4:pos + 8] = (len(out) - pos - 8).to_bytes(4, "little")
            break
        pos += 8 + size + (size & 1)
    return bytes(out)


def _extract_video_audio(data: bytes, suffix: str) -> bytes | None:
    """The clip's soundtrack as 16 kHz mono PCM16 WAV, or None when it has no audio track."""
    import shutil

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ChatRequestError("--video-audio requires ffmpeg on the server")
    if suffix not in _VIDEO_EXTENSIONS:
        raise ChatRequestError("Unsupported video format: send mp4/webm/mkv/mov/avi or a list of frame images")
    with _staged_video_clip(data, suffix) as clip_path:
        try:
            out = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                                  "-format_whitelist", _FFMPEG_VIDEO_FORMAT_WHITELIST,
                                  "-i", clip_path, "-vn", "-ar", str(_WAV_RATE),
                                  "-ac", "1", "-f", "wav", "pipe:1"],
                                 stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=True).stdout
        except (subprocess.SubprocessError, OSError):
            return None  # ffmpeg exits nonzero when the clip has no audio stream to map
    wav = _fix_wav_sizes(out)
    # A 44-byte header with no samples is a silent/empty track.
    return wav if len(wav) > 64 and wav[:4] == b"RIFF" else None


def _video_frames_and_audio(part: dict, want_audio: bool = False
                            ) -> tuple[list[tuple[str | _RGBFrame, float | None]], bytes | None]:
    """Sampled frames of a video part, plus its 16 kHz WAV soundtrack when ``want_audio`` (video files only)."""
    video = part.get("video_url", part.get("video"))
    if isinstance(video, dict):
        video = video.get("frames", video.get("url"))
    if not want_audio or not isinstance(video, str) or not video or video.lower().startswith("data:image/"):
        return _video_frames(part), None
    low = video.lower()
    if not (low.startswith("data:video/") or Path(urlsplit(video).path).suffix.lower() in _VIDEO_EXTENSIONS):
        return _video_frames(part), None
    clip = _read_video_bytes(video)
    frames = [(frame, at) for frame, at in _extract_video_frames(video, _video_max_frames(), clip=clip)]
    return frames, _extract_video_audio(*clip)


def _video_frames(part: dict) -> list[tuple[str | _RGBFrame, float | None]]:
    video = part.get("video_url", part.get("video"))
    if isinstance(video, dict):
        video = video.get("frames", video.get("url"))
    limit = _video_max_frames()
    if isinstance(video, list):
        if not video or any(not isinstance(f, str) or not f for f in video):
            raise ChatRequestError("video frames must be a nonempty list of image URLs")
        return [(frame, None) for frame in _uniform_sample(video, limit)]
    if not isinstance(video, str) or not video:
        raise ChatRequestError("video_url must contain a video URL, local path or a list of frame images")
    low = video.lower()
    if low.startswith("data:image/"):
        return [(video, None)]
    is_video = low.startswith("data:video/") or Path(urlsplit(video).path).suffix.lower() in _VIDEO_EXTENSIONS
    if not is_video:
        raise ChatRequestError("Unsupported video format: send mp4/webm/mkv/mov/avi or a list of frame images")
    return [(frame, at) for frame, at in _extract_video_frames(video, limit)]


def _mark_chat_images(messages: list[dict], engine: Any, vision_helper: Any = None,
                      audio_helper: Any = None, video_audio: bool = False, *,
                      default_max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS
                      ) -> tuple[list[dict], dict[str, _ImageSource | _RGBFrame | _VideoSource]]:
    images = {}
    marked = []
    # One native V block per video only when the worker encodes video itself; a --vision-helper or a
    # video=0 worker keeps the per-frame [Frame i/N] I-burst.
    native_video = vision_helper is None and _native_video_enabled(engine)
    owned_audio_helper = None
    if isinstance(audio_helper, str):
        audio_helper = AudioHelper.from_spec(audio_helper) if audio_helper else None
        owned_audio_helper = audio_helper
    try:
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                marked.append(message)
                continue
            parts = []
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind in ("input_audio", "audio_url", "audio"):
                    raise UnsupportedInput(_AUDIO_HELPER_HINT)
                if kind not in ("image_url", "input_image", "image", "video_url", "video"):
                    parts.append(part)
                    continue
                if not _vision_enabled(engine) and vision_helper is None:
                    raise UnsupportedInput(_vision_hint(engine))
                if kind in ("video_url", "video"):
                    frames, soundtrack = _video_frames_and_audio(part, want_audio=bool(video_audio and audio_helper))
                    if soundtrack is not None:
                        parts.append({"type": "text",
                                      "text": f"[Video Audio]: {audio_helper.transcribe(soundtrack, 'wav')}\n"})
                    frames = [(url if isinstance(url, _RGBFrame) else _ImageSource(url, "auto"), at)
                              for url, at in frames]
                    if native_video:
                        marker = _PictureMarker("\x00" + uuid.uuid4().hex + "\x00")
                        images[marker] = _VideoSource(url for url, _ in frames)
                        parts.append({"type": "text", "text": marker})
                        continue
                    for index, (url, at) in enumerate(frames, 1):
                        label = f"[Frame {index}/{len(frames)}" + (f" t={at:.2f}s]" if at is not None else "]")
                        parts.append({"type": "text", "text": label})
                        marker = _PictureMarker("\x00" + uuid.uuid4().hex + "\x00")
                        images[marker] = url
                        parts.append({"type": "text", "text": marker})
                    continue
                url = part.get("image_url", part.get("url"))
                if isinstance(url, dict):
                    url = url.get("url")
                if not isinstance(url, str) or not url:
                    raise ChatRequestError("image_url must contain an image URL or local path")
                marker = _PictureMarker("\x00" + uuid.uuid4().hex + "\x00")
                img_ms = _image_max_slice_nums(part, default=default_max_slice_nums)
                images[marker] = _ImageSource(url, _image_detail(part), img_ms)
                parts.append({"type": "text", "text": marker})
            marked.append({**message, "content": parts})
        return marked, images
    finally:
        if owned_audio_helper is not None:
            owned_audio_helper.close()


def _audio_magic_ok(data: bytes, fmt: str) -> bool:
    if fmt == "wav":
        return data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if fmt == "flac":
        return data[:4] == b"fLaC"
    if fmt == "ogg":
        return data[:4] == b"OggS"
    if fmt == "m4a":
        return data[4:8] == b"ftyp"
    if fmt == "webm":
        return data[:4] == b"\x1aE\xdf\xa3"
    if fmt == "aac":
        return data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xF6 == 0xF0)
    return data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0)


def _sniff_audio_format(data: bytes) -> str | None:
    for fmt in ("wav", "flac", "ogg", "m4a", "webm", "aac", "mp3"):
        if _audio_magic_ok(data, fmt):
            return fmt
    return None


def _is_wav_16k_mono_pcm16(data: bytes) -> bool:
    import wave

    try:
        with wave.open(io.BytesIO(data)) as wav:
            return wav.getframerate() == _WAV_RATE and wav.getnchannels() == 1 and wav.getsampwidth() == 2
    except (wave.Error, EOFError, ValueError, OSError):
        return False


def _normalize_audio_wav(data: bytes, fmt: str) -> tuple[bytes, str]:
    """16 kHz mono PCM16 WAV via ffmpeg; valid 16 kHz PCM16 WAV (or no ffmpeg) passes through unchanged."""
    import shutil

    if fmt == "wav" and _is_wav_16k_mono_pcm16(data):
        return data, "wav"
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return data, fmt
    try:
        out = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
                              "-i", "pipe:0", "-ar", str(_WAV_RATE), "-ac", "1",
                              "-f", "wav", "pipe:1"], input=data, capture_output=True, timeout=120, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        # The helper may still understand a stream ffmpeg could not; it decides, the bytes are never dropped.
        return data, fmt
    wav = _fix_wav_sizes(out)
    if len(wav) > _AUDIO_BYTES or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        return data, fmt
    return wav, "wav"


def _read_audio_part(part: dict) -> tuple[bytes, str]:
    """Decode an OpenAI input_audio part or an audio_url (data:audio/... or public HTTP(S)) part."""
    if part.get("type") == "input_audio":
        audio = part.get("input_audio")
        if not isinstance(audio, dict) or not isinstance(audio.get("data"), str):
            raise ChatRequestError("input_audio must contain base64 data and a format")
        fmt = str(audio.get("format") or "").lower()
        if fmt not in _AUDIO_FORMATS:
            raise ChatRequestError("input_audio.format must be one of " + ", ".join(_AUDIO_FORMATS))
        if len(audio["data"]) > 4 * ((_AUDIO_BYTES + 2) // 3):
            raise ChatRequestError("Audio exceeds 32 MiB")
        try:
            data = base64.b64decode(audio["data"], validate=True)
        except ValueError as exc:
            raise ChatRequestError("input_audio.data is not valid base64") from exc
        if not _audio_magic_ok(data, fmt):
            raise ChatRequestError(f"input_audio data is not a valid {fmt} stream")
        return data, fmt
    url = part.get("audio_url", part.get("audio"))
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url:
        raise ChatRequestError("audio_url must contain a base64 audio data URL or a public HTTP(S) URL")
    fmt = None
    if url.startswith("data:"):
        header, comma, body = url.partition(",")
        low = header.lower()
        if (not comma or not low.startswith("data:audio/") or not low.endswith(";base64")
                or len(body) > 4 * ((_AUDIO_BYTES + 2) // 3)):
            raise ChatRequestError("Expected a base64 audio data URL of at most 32 MiB")
        fmt = _AUDIO_SUBTYPES.get(low[len("data:audio/"):-len(";base64")].split(";")[0])
        try:
            data = base64.b64decode(body, validate=True)
        except ValueError as exc:
            raise ChatRequestError("Audio data URL is not valid base64") from exc
    elif urlsplit(url).scheme in ("http", "https"):
        try:
            # Same SSRF policy as images: public addresses only, DNS pinned per redirect hop.
            data = _fetch_image(url)
        except ChatRequestError:
            raise
        except (OSError, ValueError, OverflowError, http.client.HTTPException) as exc:
            raise ChatRequestError("Could not read audio") from exc
        fmt = _AUDIO_SUBTYPES.get(Path(urlsplit(url).path).suffix.lower().lstrip("."))
    else:
        raise ChatRequestError("audio_url must be a base64 audio data URL or a public HTTP(S) URL")
    if len(data) > _AUDIO_BYTES:
        raise ChatRequestError("Audio exceeds 32 MiB")
    sniffed = _sniff_audio_format(data)
    if fmt is None or not _audio_magic_ok(data, fmt):
        fmt = sniffed
    if fmt is None:
        raise ChatRequestError("audio_url is not a recognized " + "/".join(_AUDIO_FORMATS) + " stream")
    return data, fmt


def _transcribe_chat_audio(messages: list[dict], audio_helper: Any) -> list[dict]:
    """Replace input_audio/audio_url parts with [Audio Transcript] text via --audio-helper; never drop audio silently."""
    out = []
    owned_audio_helper = None
    try:
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list) or not any(
                    isinstance(p, dict) and p.get("type") in ("input_audio", "audio_url", "audio") for p in content):
                out.append(message)
                continue
            if isinstance(audio_helper, str):
                audio_helper = AudioHelper.from_spec(audio_helper) if audio_helper else None
                owned_audio_helper = audio_helper
            parts = []
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind not in ("input_audio", "audio_url", "audio"):
                    parts.append(part)
                    continue
                if not audio_helper:
                    raise UnsupportedInput(_AUDIO_HELPER_HINT)
                data, fmt = _read_audio_part(part)
                parts.append({"type": "text", "text": f"[Audio Transcript]: {audio_helper.transcribe(data, fmt)}"})
            out.append({**message, "content": parts})
        return out
    finally:
        if owned_audio_helper is not None:
            owned_audio_helper.close()


def _helper_base(url: str) -> str:
    base = url.rstrip("/").removesuffix("/audio/transcriptions")
    return base if base.endswith("/v1") else base + "/v1"


def _helper_opener():
    import urllib.request

    # Operator-configured helper endpoints are contacted directly, never through an environment proxy.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _audio_multipart(fields: tuple[tuple[str, str], ...], data: bytes, fmt: str) -> tuple[bytes, str]:
    boundary = "arcane-" + uuid.uuid4().hex
    body = io.BytesIO()
    for name, value in fields:
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
    body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.{fmt}\"\r\n"
               f"Content-Type: {_AUDIO_MIME.get(fmt, 'audio/' + fmt)}\r\n\r\n".encode())
    body.write(data)
    body.write(f"\r\n--{boundary}--\r\n".encode())
    return body.getvalue(), f"multipart/form-data; boundary={boundary}"


def _transcription_upload(body: bytes, content_type: str) -> tuple[bytes, str, str]:
    """Parse MIME headers only, keeping the uploaded audio binary and the filename off disk."""
    from email.message import Message
    from email.parser import BytesHeaderParser

    form = Message()
    form["Content-Type"] = content_type
    boundary = form.get_boundary()
    if (form.get_content_type() != "multipart/form-data" or not boundary
            or not re.fullmatch(r"[ -~]{1,70}", boundary)):
        raise ChatRequestError("Expected multipart/form-data with a boundary")
    delimiter = rb"(?:\A|\r\n)--" + re.escape(boundary.encode("ascii")) + rb"(--)?[ \t]*(?:\r\n|\Z)"
    start = None
    data = None
    fmt = None
    response_format = "json"
    for marker in re.finditer(delimiter, body):
        if start is not None:
            end = marker.start()
            split = body.find(b"\r\n\r\n", start, min(end, start + 16384))
            if split < 0:
                raise ChatRequestError("Malformed multipart headers")
            headers = BytesHeaderParser().parsebytes(body[start:split])
            name = headers.get_param("name", header="content-disposition")
            if name == "file":
                if data is not None:
                    raise ChatRequestError("Expected a single file upload")
                data = body[split + 4:end]
                suffix = Path(headers.get_filename() or "").suffix.lower().lstrip(".")
                fmt = (_AUDIO_SUBTYPES.get(suffix) or _AUDIO_SUBTYPES.get(headers.get_content_subtype())
                       or _sniff_audio_format(data))
            elif name == "response_format":
                response_format = body[split + 4:end].decode("utf-8").strip()
                if response_format not in ("json", "text", "verbose_json"):
                    raise ChatRequestError("response_format must be json, text or verbose_json")
        if marker.group(1):
            break
        start = marker.end()
    else:
        raise ChatRequestError("Missing multipart closing boundary")
    if not data:
        raise ChatRequestError("Expected a nonempty multipart 'file' upload")
    if not fmt:
        raise ChatRequestError("Unsupported audio format, expected " + ", ".join(_AUDIO_FORMATS))
    return data, fmt, response_format


class _AudioHelperUpstreamError(ChatRequestError):
    """HTTP 502 for transcription uploads, retaining HTTP 400 for chat audio."""


def _audio_request_error(exc: Exception) -> ChatRequestError:
    import urllib.error

    message = f"Audio helper request failed: {exc}"
    if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500:
        return ChatRequestError(message)
    return _AudioHelperUpstreamError(message)


def _transcript_text(raw: bytes, *, command_stdout: bool = False, require_json: bool = False) -> str:
    text = raw.decode("utf-8-sig", errors="replace").strip()
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        if require_json:
            raise
        return text
    if isinstance(reply, dict) and "error" in reply:
        raise _AudioHelperUpstreamError("Audio helper returned an error")
    if command_stdout:  # A command's stdout is the transcript, even if it looks like a JSON value.
        return text
    if not isinstance(reply, dict) or not isinstance(reply.get("text"), str):
        raise _AudioHelperUpstreamError("Audio helper returned no transcript")
    return reply["text"].strip()


def _whisper_inference(helper: str, data: bytes, fmt: str, timeout: float = 300.0) -> str:
    """whisper.cpp ``whisper-server``: POST /inference (multipart file) -> {"text": "..."}."""
    import urllib.request

    base = _helper_base(helper).removesuffix("/v1")
    body, ctype = _audio_multipart((("temperature", "0.0"), ("response_format", "json")), data, fmt)
    request = urllib.request.Request(base + "/inference", data=body, headers={"Content-Type": ctype})
    try:
        with _helper_opener().open(request, timeout=timeout) as response:
            raw = response.read(_AUDIO_BYTES)
    except (OSError, http.client.HTTPException) as exc:
        raise _audio_request_error(exc) from exc
    return _transcript_text(raw)


def _audio_helper_transcribe(helper: str, data: bytes, fmt: str, timeout: float = 300.0) -> str:
    """OpenAI /v1/audio/transcriptions; a 404/405 there falls back to whisper-server's /inference."""
    import urllib.error
    import urllib.request

    body, ctype = _audio_multipart((("model", "whisper-1"), ("response_format", "json")), data, fmt)
    request = urllib.request.Request(_helper_base(helper) + "/audio/transcriptions", data=body,
                                     headers={"Content-Type": ctype})
    try:
        with _helper_opener().open(request, timeout=timeout) as response:
            raw = response.read(_AUDIO_BYTES)
    except (OSError, http.client.HTTPException) as exc:
        if isinstance(exc, urllib.error.HTTPError) and exc.code in (404, 405):
            return _whisper_inference(helper, data, fmt, timeout=timeout)
        raise _audio_request_error(exc) from exc
    return _transcript_text(raw)


_IMAGE_BYTES = 32 * 1024 * 1024
_IMAGE_PIXELS = 16 * 1024 * 1024
_SVG_BYTES = 4 * 1024 * 1024


def _fetch_image(url: str) -> bytes:
    """Fetch an uncredentialed public URL, pinning DNS results for each redirect hop."""
    for _ in range(4):
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
            raise ChatRequestError("Expected a public HTTP(S) image URL without credentials")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
        for _, _, _, _, address in addresses:
            ip = ipaddress.ip_address(address[0])
            if not ip.is_global or ip.is_multicast or ip.is_reserved:
                raise ChatRequestError("Image URLs must resolve to public Internet addresses")
        # Connect to the inspected numeric address. Never resolve the name
        # a second time or delegate the request to a proxy.
        last_error = None
        for family, socktype, proto, _, address in addresses:
            sock = socket.socket(family, socktype, proto)
            try:
                sock.settimeout(10)
                sock.connect(address)
                break
            except OSError as exc:
                last_error = exc
                sock.close()
        else:
            raise ChatRequestError("Could not connect to the remote image host") from last_error
        with sock, closing(http.client.HTTPConnection(parsed.hostname, port, timeout=10)) as conn:
            conn.sock = (ssl.create_default_context().wrap_socket(sock, server_hostname=parsed.hostname)
                         if parsed.scheme == "https" else sock)
            path = urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
            conn.request("GET", path, headers={"Accept": "image/*", "Connection": "close"})
            with conn.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308) and response.getheader("Location"):
                    url = urljoin(url, response.getheader("Location"))
                    continue
                if response.status != 200:
                    raise ChatRequestError(f"Image server returned HTTP {response.status}")
                return response.read(_IMAGE_BYTES + 1)
    raise ChatRequestError("Too many redirects fetching the image")


def _supports_local_image_open() -> bool:
    return (os.open in os.supports_dir_fd and
            all(hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")))


def _read_local_image(name: str) -> bytes:
    if not _supports_local_image_open():
        raise ChatRequestError("Local image files are unsupported on this platform. Use an inline image data URL.")
    root = Path(os.environ.get("ARCANE_IMAGE_ROOT", ".")).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ChatRequestError("Local image paths must be under ARCANE_IMAGE_ROOT (default: server working directory)")
    parts = path.relative_to(root).parts
    if not parts:
        raise ChatRequestError("Image path must name a regular file")
    # Pin each directory while opening its child. A concurrent symlink swap
    # in a writable image directory must not escape the configured root.
    with ExitStack() as stack:
        flags = os.O_RDONLY | os.O_NOFOLLOW
        directory = os.open(root, flags | os.O_DIRECTORY)
        stack.callback(os.close, directory)
        for part in parts[:-1]:
            directory = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
            stack.callback(os.close, directory)
        fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=directory)
        stack.callback(os.close, fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ChatRequestError("Image path must name a regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            return stream.read(_IMAGE_BYTES + 1)


def _resize_rgb_nearest(width: int, height: int, pixels: bytes, new_w: int, new_h: int) -> bytes:
    """Stdlib-only nearest-neighbour downscale for the Pillow-less P6 path."""
    out = bytearray()
    cols = [(x * width // new_w) * 3 for x in range(new_w)]
    for y in range(new_h):
        row = (y * height // new_h) * width * 3
        for col in cols:
            out += pixels[row + col:row + col + 3]
    return bytes(out)


def _fit_side(width: int, height: int, max_side: int) -> tuple[int, int]:
    scale = max_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _rasterize_svg(data: bytes, max_side: int = 2048):
    """Render a self-contained UTF-8 SVG into a bounded white RGB canvas."""
    from xml.etree import ElementTree
    from PIL import Image

    if len(data) > _SVG_BYTES:
        raise ChatRequestError("SVG exceeds 4 MiB")
    text = data.decode("utf-8-sig")
    if re.search(r"<!\s*(?:ENTITY|DOCTYPE)|<\?xml-stylesheet|\x00", text, re.I):
        raise ChatRequestError("SVG entities, document types and external stylesheets are not allowed")
    # Give both XML readers the same UTF-8 document, regardless of a declared encoding.
    text = re.sub(r"\A<\?xml\s+.*?\?>", "", text, count=1, flags=re.S)
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise ChatRequestError("Invalid SVG document") from exc
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ChatRequestError("Expected an SVG document")
    # Inspect parsed values so character references and alternate namespace prefixes cannot hide a link.
    external_css = re.compile(r"""@import|url\s*\((?!\s*['"]?#)""", re.I)
    for node in root.iter():
        tag = node.tag.rsplit("}", 1)[-1].lower()
        if tag in {"script", "foreignobject"}:
            raise ChatRequestError("SVG scripts and foreign objects are not allowed")
        for name, value in node.items():
            attr = name.rsplit("}", 1)[-1].lower()
            if attr.startswith("on"):
                raise ChatRequestError("SVG event handlers are not allowed")
            # librsvg also interprets CSS escapes in presentation attributes such as fill.
            if (attr == "base" or (attr == "href" and not value.strip().startswith("#"))
                    or "\\" in value or external_css.search(value)):
                raise ChatRequestError("External SVG references are not allowed")
        if tag == "style":
            css = "".join(node.itertext())
            if external_css.search(css) or "\\" in css:
                raise ChatRequestError("External SVG references are not allowed")

    # Bound the decoder itself, before it allocates pixels. Use viewBox for scalable documents.
    box = re.split(r"[\s,]+", root.get("viewBox", "").strip())
    size = []
    for i, key in enumerate(("width", "height")):
        value = root.get(key, "").strip().removesuffix("px")
        if not value or value.endswith("%"):
            value = box[i + 2] if len(box) == 4 else "512"
        length = float(value)
        if not 0 < length < float("inf"):
            raise ChatRequestError("Invalid SVG dimensions")
        size.append(max(1, round(length)))
    width, height = size
    limit = min(2048, max_side)
    if max(size) > limit:
        width, height = _fit_side(width, height, limit)
    data = text.encode("utf-8")
    cmd = ["/usr/bin/ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
           "-f", "svg_pipe", "-frame_size", str(len(data)), "-c:v", "librsvg",
           "-width", str(width), "-height", str(height), "-keep_ar", "0", "-i", "pipe:0",
           "-frames:v", "1", "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]
    try:
        pixels = subprocess.run(cmd, input=data, capture_output=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ChatRequestError("Could not render SVG with ffmpeg/librsvg") from exc
    if len(pixels) != width * height * 4:
        raise ChatRequestError("Invalid SVG raster dimensions")
    # librsvg's Cairo output is premultiplied. Undo that before applying the alpha mask.
    layer = Image.frombytes("RGBa", (width, height), pixels).convert("RGBA")
    rgb = Image.new("RGB", layer.size, "white")
    rgb.paste(layer, mask=layer.getchannel("A"))
    return rgb


def _read_image(url: str, detail: str | None = None) -> tuple[int, int, bytes]:
    """Decode a bounded raster to packed 8-bit RGB, with P6 support on stdlib-only installs.

    ``detail`` (low | high | auto) caps the longest side per OpenAI image_url.detail; the
    default comes from a ``_ImageSource`` URL, else the image is returned at native size.
    """
    if detail is None:
        detail = getattr(url, "detail", None)
    max_side = _DETAIL_MAX_SIDE.get(detail) if detail else None
    try:
        if url.startswith("data:"):
            header, comma, body = url.partition(",")
            header = header.lower()
            svg = header.split(";", 1)[0] == "data:image/svg+xml"
            if svg and comma:
                if len(body) > 3 * _SVG_BYTES:
                    raise ChatRequestError("SVG exceeds 4 MiB")
                data = base64.b64decode(body, validate=True) if header.endswith(";base64") else unquote_to_bytes(body)
            elif (not comma or not header.startswith("data:image/") or not header.endswith(";base64")
                  or len(body) > 4 * ((_IMAGE_BYTES + 2) // 3)):
                raise ChatRequestError("Expected a base64 image data URL of at most 32 MiB")
            else:
                data = base64.b64decode(body, validate=True)
        else:
            parsed = urlsplit(url)
            svg = parsed.path.lower().endswith(".svg")
            if parsed.scheme in ("http", "https"):
                data = _fetch_image(url)
            elif not parsed.scheme or (parsed.scheme == "file" and parsed.netloc in ("", "localhost")):
                data = _read_local_image(url2pathname(parsed.path) if parsed.scheme else url)
            else:
                raise ChatRequestError("Expected an image data URL, HTTP(S) URL or local image file")
        if len(data) > _IMAGE_BYTES:
            raise ChatRequestError("Image exceeds 32 MiB")
        try:
            from PIL import Image
        except ImportError:
            header = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255(?:\r\n|\s)", data)
            if not header:
                raise ChatRequestError("This image format requires Pillow, or supply an 8-bit P6 PPM")
            width, height = map(int, header.groups())
            pixels = data[header.end():]
            if (width < 1 or height < 1 or width * height > _IMAGE_PIXELS
                    or len(pixels) != width * height * 3):
                raise ChatRequestError("Invalid PPM dimensions or pixel data")
            if max_side and max(width, height) > max_side:
                new_w, new_h = _fit_side(width, height, max_side)
                return new_w, new_h, _resize_rgb_nearest(width, height, pixels, new_w, new_h)
            return width, height, pixels
        try:
            if svg or data[:256].lstrip(b"\xef\xbb\xbf \r\n\t").startswith(b"<"):
                rgb = _rasterize_svg(data, max_side or 2048)
                return rgb.width, rgb.height, rgb.tobytes()
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "PPM", "GIF", "BMP", "WEBP", "TIFF")) as image:
                width, height = image.size
                if width * height > _IMAGE_PIXELS:
                    raise ChatRequestError("Image exceeds 16 megapixels")
                rgb = image.convert("RGB")
                if max_side and max(width, height) > max_side:
                    rgb = rgb.resize(_fit_side(width, height, max_side), getattr(Image, "Resampling", Image).BICUBIC)
                return rgb.width, rgb.height, rgb.tobytes()
        except Image.DecompressionBombError as exc:
            raise ChatRequestError("Image exceeds 16 megapixels") from exc
    except ChatRequestError:
        raise
    except (OSError, ValueError, OverflowError, http.client.HTTPException) as exc:
        raise ChatRequestError("Could not read or decode the image") from exc


def _rgb_staging_dir() -> str:
    """RAM-backed /dev/shm when writable, so a 6.2 MB 1080p RGB handoff never waits on disk."""
    shm = "/dev/shm"
    if os.path.isdir(shm) and os.access(shm, os.W_OK | os.X_OK):
        return shm
    return tempfile.gettempdir()


_DECODE_WORKERS = 4


def _resize_rgb(width: int, height: int, pixels: bytes, new_w: int, new_h: int) -> bytes:
    try:
        from PIL import Image
    except ImportError:
        return _resize_rgb_nearest(width, height, pixels, new_w, new_h)
    image = Image.frombytes("RGB", (width, height), pixels)
    return image.resize((new_w, new_h), getattr(Image, "Resampling", Image).BICUBIC).tobytes()


def _uniform_video(frames: list[tuple[int, int, bytes]]) -> _DecodedVideo:
    """Resize every frame to the first frame's (w, h) and concatenate RGB8 (n * w * h * 3 bytes)."""
    if not frames:
        raise ChatRequestError("A video needs at least one frame")
    width, height = frames[0][0], frames[0][1]
    # Join directly into immutable bytes instead of building a second full clip.
    pixels = b"".join(
        rgb if (w, h) == (width, height) else _resize_rgb(w, h, rgb, width, height)
        for w, h, rgb in frames
    )
    return _DecodedVideo(len(frames), width, height, pixels)


def _decode_source(source: Any) -> tuple[int, int, bytes] | _DecodedVideo:
    if isinstance(source, _RGBFrame):
        return source.width, source.height, bytes(source.pixels)
    if isinstance(source, _VideoSource):
        if source and isinstance(source[0], _RGBFrame):
            # All views come from one fixed-size stream. Keep repeats as references.
            return _DecodedVideo(len(source), source[0].width, source[0].height, tuple(f.pixels for f in source))
        return _uniform_video([_read_image(frame) for frame in source])
    return _read_image(source)


def _decode_images(images: dict[str, _ImageSource | _RGBFrame | _VideoSource]
                   ) -> dict[str, tuple[int, int, bytes] | _DecodedVideo]:
    """Fetch, decode and resize every request image (and video frame) concurrently, before any GPU lock is taken."""
    if not images:
        return {}
    keys = list(images)
    if len(keys) == 1:
        return {keys[0]: _decode_source(images[keys[0]])}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(_DECODE_WORKERS, len(keys))) as pool:
        decoded = list(pool.map(lambda k: _decode_source(images[k]), keys))
    return dict(zip(keys, decoded))


def _exchange_picture_registration(
    engine: Any,
    command: bytes,
    *,
    key: int,
    what: str,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    error_prefix: str = "Image encoder rejected the picture: ",
    locked: bool = False,
    on_shm_ack: Callable[[], None] | None = None,
    on_shm_abort: Callable[[], None] | None = None,
) -> _RegisteredPicture:
    """Run wire I/IS/V AND record shadow picture-cache residency atomically under the shared worker lock."""
    lock_ctx = nullcontext() if locked else _worker_wire_lock(engine)
    with lock_ctx:
        try:
            raw = _exchange_line_locked(engine, command)
        except Exception:
            if on_shm_abort is not None:
                with suppress(Exception):
                    on_shm_abort()
            raise
        reply = raw.split()
        if reply[:1] == [b"@@ERR"]:
            if on_shm_abort is not None:
                with suppress(Exception):
                    on_shm_abort()
            raise ChatRequestError(error_prefix + b" ".join(reply[1:]).decode(errors="replace"))
        if on_shm_ack is not None:
            try:
                on_shm_ack()
            except Exception:
                if on_shm_abort is not None:
                    with suppress(Exception):
                        on_shm_abort()
                raise
        return _picture_ids(engine, reply, key, what, max_slice_nums=max_slice_nums)


def _stage_rgb_command(engine: Any, pixels: bytes | tuple[memoryview, ...], prefix: str,
                       wire: Callable[[str], str]) -> list[bytes]:
    # The engine opens this file itself. Keep its private pathname alive
    # through @@IMG and unlink it even if the command or reply fails.
    fd, name = tempfile.mkstemp(suffix=".rgb", prefix=prefix, dir=_rgb_staging_dir())
    try:
        with os.fdopen(fd, "wb") as rgb:
            if isinstance(pixels, tuple):
                rgb.writelines(pixels)
            else:
                rgb.write(pixels)
        return _exchange_line(engine, wire(name).encode()).split()
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def _stage_rgb_picture(
    engine: Any,
    pixels: bytes | tuple[memoryview, ...],
    prefix: str,
    wire: Callable[[str], str],
    *,
    key: int,
    what: str,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    error_prefix: str = "Image encoder rejected the picture: ",
    locked: bool = False,
) -> _RegisteredPicture:
    """Stage RGB payload and atomically exchange I/V + record shadow picture-cache residency under worker.lock."""
    fd, name = tempfile.mkstemp(suffix=".rgb", prefix=prefix, dir=_rgb_staging_dir())
    try:
        with os.fdopen(fd, "wb") as rgb:
            if isinstance(pixels, tuple):
                rgb.writelines(pixels)
            else:
                rgb.write(pixels)
        return _exchange_picture_registration(
            engine,
            wire(name).encode(),
            key=key,
            what=what,
            max_slice_nums=max_slice_nums,
            error_prefix=error_prefix,
            locked=locked,
        )
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def _register_video(engine: Any, video: _DecodedVideo | _VideoSource) -> list[int]:
    """One native V temporal block: ``V <key> <n_frames> <w> <h> <concat_rgb_path>`` -> @@IMG rows."""
    n_frames, width, height, pixels = video if isinstance(video, _DecodedVideo) else _decode_source(video)
    digest = hashlib.sha256(f"video:{n_frames}:{width}x{height}:".encode())
    for block in pixels if isinstance(pixels, tuple) else (pixels,):
        digest.update(block)
    key = int.from_bytes(digest.digest()[:4], "big") & ((1 << 29) - 1)
    return _stage_rgb_picture(
        engine,
        pixels,
        "arcane-vid-",
        lambda name: f"V {key} {n_frames} {width} {height} {name}\n",
        key=key,
        what="video",
        error_prefix="Video encoder rejected the clip: ",
    )


def _worker_supports_exact_slice_cache(engine: Any) -> bool:
    """True when the engine explicitly advertises native Wave 7 per-slice temporal cache support."""
    caps = getattr(engine, "capabilities", None)
    if not isinstance(caps, Mapping):
        return False
    return caps.get("exact_slice_cache") == "1" or caps.get("video_slice_cache") == "1"


class _RegisteredPicture(list):
    """Registered vision token IDs carrying optional chunk/timing/slice-cache metadata from ``@@IMG ...``."""

    def __init__(
        self,
        iterable=(),
        *,
        chunks: tuple[int, ...] = (),
        cached: bool = False,
        encode_seconds: float | None = None,
        vit_gpu_ms: float | None = None,
        key: int = 0,
        max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
        slice_hits: int | None = None,
        slice_misses: int | None = None,
        slice_total: int | None = None,
        slice_cache_ms: float | None = None,
        slice_cache_supported: bool | None = None,
    ) -> None:
        super().__init__(iterable)
        self.chunks: tuple[int, ...] = tuple(chunks)
        self.cached: bool = bool(cached)
        self.encode_seconds: float | None = encode_seconds
        self.vit_gpu_ms: float | None = vit_gpu_ms
        self.key: int = int(key)
        self.max_slice_nums: int = int(max_slice_nums)
        self.slice_hits: int | None = slice_hits
        self.slice_misses: int | None = slice_misses
        self.slice_total: int | None = slice_total
        self.slice_cache_ms: float | None = slice_cache_ms
        self.slice_cache_supported: bool | None = slice_cache_supported


def _close_worker_shm_ring(engine: Any, *, send_close: bool = True) -> None:
    """Detach and unlink any negotiated SHM RGB ring attached to ``engine`` (idempotent)."""
    ring = getattr(engine, "_vision_shm_ring", None)
    if ring is None:
        return
    try:
        engine._vision_shm_ring = None
    except AttributeError:
        pass
    try:
        if send_close:
            mod = _vision_shm_ring_module()
            if mod is not None and not getattr(engine, "broken", False):
                cmd = mod.format_shm_close_command(ring).encode("ascii")
                writer = getattr(engine, "_write_all", None)
                if callable(writer):
                    with suppress(Exception):
                        writer(cmd)
    finally:
        with suppress(Exception):
            ring.close()


def _ensure_worker_shm_ring(engine: Any, *, locked: bool = False) -> Any | None:
    """Lazily negotiate a bounded SHM RGB ring when worker advertises ``shm_ring=1``.

    Returns the attached ``VisionShmRing`` on success, or ``None`` so the caller falls
    back cleanly to legacy pipe ``I`` without leaking shared memory.
    """
    if not _worker_supports_shm_ring(engine):
        return None
    if getattr(engine, "_vision_shm_ring_failed", False):
        return None
    existing = getattr(engine, "_vision_shm_ring", None)
    if existing is not None and not getattr(existing, "is_closed", False):
        return existing
    mod = _vision_shm_ring_module()
    if mod is None:
        return None
    neg = mod.parse_shm_ring_caps(engine)
    if not neg.supported:
        return None
    ring = None
    try:
        ring = mod.VisionShmRing.create(
            slot_count=neg.slot_count,
            slot_payload_bytes=neg.slot_payload_bytes,
        )
        attach_cmd = mod.format_shm_attach_command(ring).encode("ascii")
        raw = _exchange_line_locked(engine, attach_cmd) if locked else _exchange_line(engine, attach_cmd)
        reply = raw.split()
        if not mod.parse_shm_attach_reply(reply, ring):
            ring.close()
            try:
                engine._vision_shm_ring_failed = True
            except AttributeError:
                pass
            return None
        try:
            engine._vision_shm_ring = ring
        except AttributeError:
            pass
        return ring
    except Exception:
        if ring is not None:
            with suppress(Exception):
                ring.close()
        try:
            engine._vision_shm_ring_failed = True
        except AttributeError:
            pass
        return None


def _register_image_via_shm_ring(
    engine: Any,
    key: int,
    width: int,
    height: int,
    pixels: bytes | bytearray | memoryview | tuple[memoryview, ...],
    *,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    locked: bool = False,
    slice_cache: bool = False,
) -> list[int] | None:
    """Publish raw RGB24 through a negotiated SHM ring atomically under worker.lock, or return None to fall back to ``I``."""
    mod = _vision_shm_ring_module()
    if mod is None:
        return None
    lock_ctx = nullcontext() if locked else _worker_wire_lock(engine)
    with lock_ctx:
        ring = _ensure_worker_shm_ring(engine, locked=True)
        if ring is None:
            return None
        expected_bytes = width * height * 3
        if expected_bytes > ring.slot_payload_bytes:
            return None
        try:
            lease = ring.publish(
                pixels,
                width,
                height,
                frame_key=key,
                max_slice_nums=max_slice_nums,
            )
        except (mod.ShmRingFullError, mod.ShmRingClosedError):
            return None
        wire_cmd = mod.format_shm_image_command(lease, slice_cache=bool(slice_cache)).encode("ascii")
        return _exchange_picture_registration(
            engine,
            wire_cmd,
            key=key,
            what="picture",
            max_slice_nums=max_slice_nums,
            locked=True,
            on_shm_ack=lambda: ring.host_ack_after_wire_reply(lease.seq),
            on_shm_abort=lambda: ring.abort_in_flight(lease.seq),
        )


def _register_image(
    engine: Any,
    source: str | tuple[int, int, bytes],
    *,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
) -> list[int]:
    if isinstance(source, (_DecodedVideo, _VideoSource)):
        return _register_video(engine, source)
    ms = parse_max_slice_nums(max_slice_nums)
    if ms != MINICPMO_DEFAULT_MAX_SLICE_NUMS and not _worker_supports_max_slice_nums(engine):
        raise UnsupportedInput(
            "Per-request max_slice_nums < 9 requires a worker with max_slice_nums=1 capability "
            "(never silently drop slices)"
        )
    width, height, pixels = _read_image(source) if isinstance(source, str) else source
    key_prefix = f"{width}x{height}:" if ms == MINICPMO_DEFAULT_MAX_SLICE_NUMS else f"{width}x{height}:ms={ms}:"
    digest = hashlib.sha256(key_prefix.encode())
    digest.update(pixels)
    key = int.from_bytes(digest.digest()[:4], "big") & ((1 << 29) - 1)
    # Opt-in bounded SHM raw-RGB ring when worker explicitly advertises shm_ring=1;
    # seamless fallback to legacy pipe I whenever absent, unattached, full, or oversized.
    # Stateless single-image HTTP requests never touch temporal slice caches.
    if _worker_supports_shm_ring(engine):
        shm_pic = _register_image_via_shm_ring(
            engine, key, width, height, pixels, max_slice_nums=ms
        )
        if shm_pic is not None:
            return shm_pic
    wire = (
        (lambda name: f"I {key} {width} {height} {name}\n")
        if ms == MINICPMO_DEFAULT_MAX_SLICE_NUMS
        else (lambda name: f"I {key} {width} {height} {name} max_slices={ms}\n")
    )
    return _stage_rgb_picture(
        engine,
        pixels,
        "arcane-img-",
        wire,
        key=key,
        what="picture",
        max_slice_nums=ms,
    )


def _register_image_with_slices(engine: Any, source: Any, max_slice_nums: int) -> list[int]:
    if max_slice_nums == MINICPMO_DEFAULT_MAX_SLICE_NUMS:
        return _register_image(engine, source)
    return _register_image(engine, source, max_slice_nums=max_slice_nums)


def _picture_ids(
    engine: Any,
    reply: list[bytes],
    key: int,
    what: str,
    *,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
) -> _RegisteredPicture:
    if len(reply) < 4 or reply[0] != b"@@IMG" or int(reply[1]) != key:
        raise RuntimeError(f"Unexpected {what} encoder reply")
    rows, first = map(int, reply[2:4])
    if rows <= 0 or first < 0 or first + rows > 1 << 31:
        raise RuntimeError(f"Invalid {what} token range")
    if rows > engine.ctx:
        raise ContextLengthExceeded(f"Encoded {what} exceeds the worker context")
    encode_seconds: float | None = None
    if len(reply) >= 5 and reply[4] != b"cached" and b"=" not in reply[4]:
        try:
            sec = float(reply[4].decode("ascii"))
            if math.isfinite(sec) and sec >= 0.0:
                encode_seconds = sec
        except (ValueError, UnicodeDecodeError):
            encode_seconds = None
    cached = False
    chunks: tuple[int, ...] = ()
    seen_chunks = False
    vit_gpu_ms: float | None = None
    slice_hits: int | None = None
    slice_misses: int | None = None
    slice_total: int | None = None
    slice_cache_ms: float | None = None
    for token in reply[4:]:
        if token == b"cached":
            cached = True
        elif token.startswith(b"vit_ms=") or token.startswith(b"vit_gpu_ms="):
            raw_vit = token.split(b"=", 1)[1]
            try:
                vms = float(raw_vit.decode("ascii"))
                if math.isfinite(vms) and vms > 0.0:
                    vit_gpu_ms = vms
            except (ValueError, UnicodeDecodeError):
                vit_gpu_ms = None
        elif token.startswith(b"slice_hits="):
            raw_sh = token.split(b"=", 1)[1]
            if raw_sh.isascii() and raw_sh.isdigit():
                slice_hits = int(raw_sh)
        elif token.startswith(b"slice_misses="):
            raw_sm = token.split(b"=", 1)[1]
            if raw_sm.isascii() and raw_sm.isdigit():
                slice_misses = int(raw_sm)
        elif token.startswith(b"slice_total="):
            raw_st = token.split(b"=", 1)[1]
            if raw_st.isascii() and raw_st.isdigit() and int(raw_st) > 0:
                slice_total = int(raw_st)
        elif token.startswith(b"slice_cache_ms="):
            raw_scms = token.split(b"=", 1)[1]
            try:
                scms = float(raw_scms.decode("ascii"))
                if math.isfinite(scms) and scms >= 0.0:
                    slice_cache_ms = scms
            except (ValueError, UnicodeDecodeError):
                slice_cache_ms = None
        elif token.startswith(b"chunks="):
            if seen_chunks:
                raise RuntimeError(f"Duplicate chunks= field in {what} encoder reply")
            seen_chunks = True
            raw_chunks = token[len(b"chunks="):]
            if not raw_chunks:
                raise RuntimeError(f"Empty chunks= field in {what} encoder reply")
            parsed: list[int] = []
            for item in raw_chunks.split(b","):
                if not item or not item.isascii() or not item.isdigit():
                    raise RuntimeError(f"Invalid chunks= entry in {what} encoder reply")
                count = int(item)
                if count <= 0:
                    raise RuntimeError(f"Non-positive chunks= entry in {what} encoder reply")
                parsed.append(count)
            if sum(parsed) != rows:
                raise RuntimeError(
                    f"chunks= sum ({sum(parsed)}) does not match {what} row count ({rows})"
                )
            chunks = tuple(parsed)
    try:
        engine.last_picture_chunks = chunks
    except AttributeError:
        pass
    _record_worker_picture_residency(engine, key, first, rows, cached=cached)
    return _RegisteredPicture(
        range(first, first + rows),
        chunks=chunks,
        cached=cached,
        encode_seconds=encode_seconds,
        vit_gpu_ms=vit_gpu_ms,
        key=key,
        max_slice_nums=max_slice_nums,
        slice_hits=slice_hits,
        slice_misses=slice_misses,
        slice_total=slice_total,
        slice_cache_ms=slice_cache_ms,
        slice_cache_supported=_worker_supports_exact_slice_cache(engine),
    )


def _build_http_vision_telemetry(
    registered_pics: Sequence[Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build additive vision_meta and X-Arcane-Vision-* headers strictly from worker-observed pictures.

    Never fabricates timings or counts: any stage not emitted by the worker is None/omitted.
    """
    pics = [p for p in registered_pics if isinstance(p, _RegisteredPicture)]
    if not pics:
        return {}, {}

    per_image: list[dict[str, Any]] = []
    enc_ms_vals: list[float] = []
    vit_ms_vals: list[float] = []
    slice_hits_vals: list[int] = []
    slice_misses_vals: list[int] = []
    slice_cache_ms_vals: list[float] = []
    for p in pics:
        enc_ms = (
            round(float(p.encode_seconds) * 1000.0, 4)
            if isinstance(p.encode_seconds, (int, float))
            and not isinstance(p.encode_seconds, bool)
            and math.isfinite(float(p.encode_seconds))
            and float(p.encode_seconds) > 0.0
            else None
        )
        vit_ms = (
            round(float(p.vit_gpu_ms), 4)
            if isinstance(p.vit_gpu_ms, (int, float))
            and not isinstance(p.vit_gpu_ms, bool)
            and math.isfinite(float(p.vit_gpu_ms))
            and float(p.vit_gpu_ms) > 0.0
            else None
        )
        if enc_ms is not None:
            enc_ms_vals.append(enc_ms)
        if vit_ms is not None:
            vit_ms_vals.append(vit_ms)
        sh = p.slice_hits if type(p.slice_hits) is int and p.slice_hits >= 0 else None
        sm = p.slice_misses if type(p.slice_misses) is int and p.slice_misses >= 0 else None
        scms = (
            round(float(p.slice_cache_ms), 4)
            if isinstance(p.slice_cache_ms, (int, float))
            and not isinstance(p.slice_cache_ms, bool)
            and math.isfinite(float(p.slice_cache_ms))
            and float(p.slice_cache_ms) >= 0.0
            else None
        )
        if sh is not None:
            slice_hits_vals.append(sh)
        if sm is not None:
            slice_misses_vals.append(sm)
        if scms is not None:
            slice_cache_ms_vals.append(scms)
        per_image.append({
            "key": int(p.key),
            "effective_max_slice_nums": int(p.max_slice_nums),
            "rows": len(p),
            "chunks": list(p.chunks) if p.chunks else None,
            "cached": bool(p.cached),
            "vision_encode_ms": enc_ms,
            "vit_gpu_ms": vit_ms,
            "slice_hits": sh,
            "slice_misses": sm,
            "slice_cache_ms": scms,
        })

    total_rows = sum(len(p) for p in pics)
    all_cached = all(bool(p.cached) for p in pics)
    total_enc_ms = round(sum(enc_ms_vals), 4) if len(enc_ms_vals) == len(pics) else None
    total_vit_ms = round(sum(vit_ms_vals), 4) if len(vit_ms_vals) == len(pics) else None
    total_slice_hits = sum(slice_hits_vals) if slice_hits_vals else None
    total_slice_misses = sum(slice_misses_vals) if slice_misses_vals else None
    total_slice_cache_ms = round(sum(slice_cache_ms_vals), 4) if slice_cache_ms_vals else None
    single_chunks = list(pics[0].chunks) if len(pics) == 1 and pics[0].chunks else None
    eff_cap = int(pics[0].max_slice_nums) if len(pics) == 1 else max(int(p.max_slice_nums) for p in pics)

    # Truthful policy & #790 scope classification (never mislabel reduced or cached frames as fresh full-detail)
    if total_slice_hits is not None and total_slice_hits > 0:
        vision_policy = "exact_slice_cache"
        scope_label = "exact_slice_cache_lossless"
    elif eff_cap < MINICPMO_DEFAULT_MAX_SLICE_NUMS:
        vision_policy = "adaptive_overview" if eff_cap == 1 else "reduced_slice"
        scope_label = "overview_ms1" if eff_cap == 1 else "reduced_slice"
    else:
        vision_policy = "full"
        scope_label = "cached" if all_cached else "fresh_full_detail"

    vision_meta: dict[str, Any] = {
        "image_count": len(pics),
        "vision_policy": vision_policy,
        "scope_label": scope_label,
        "effective_max_slice_nums": eff_cap,
        "rows": total_rows,
        "chunks": single_chunks,
        "cached": all_cached,
        "vision_encode_ms": total_enc_ms,
        "vit_gpu_ms": total_vit_ms,
        "slice_cache_hits": total_slice_hits,
        "slice_cache_misses": total_slice_misses,
        "slice_cache_ms": total_slice_cache_ms,
        "images": per_image,
    }
    headers: dict[str, str] = {
        "X-Arcane-Max-Slice-Nums": str(eff_cap),
        "X-Arcane-Vision-Policy": vision_policy,
        "X-Arcane-Vision-Rows": str(total_rows),
        "X-Arcane-Vision-Cached": "1" if all_cached else "0",
    }
    if single_chunks is not None:
        headers["X-Arcane-Vision-Chunks"] = ",".join(str(c) for c in single_chunks)
    if total_enc_ms is not None:
        headers["X-Arcane-Vision-Encode-Ms"] = f"{total_enc_ms:.4f}"
    if total_vit_ms is not None:
        headers["X-Arcane-Vision-Vit-Ms"] = f"{total_vit_ms:.4f}"
    if total_slice_hits is not None:
        headers["X-Arcane-Vision-Slice-Hits"] = str(total_slice_hits)
    if total_slice_misses is not None:
        headers["X-Arcane-Vision-Slice-Misses"] = str(total_slice_misses)
    return vision_meta, headers


def _wrap_vision_ids(tok: Any, engine: Any, pic_ids: list[int], *, framing: str | None = None) -> list[int]:
    if is_minicpmo55_vision(engine, pic_ids):
        raw_chunks = tuple(getattr(pic_ids, "chunks", ()) or ())
        if raw_chunks:
            if (any(isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in raw_chunks)
                    or sum(raw_chunks) != len(pic_ids)):
                raise RuntimeError("Invalid MiniCPM-o picture chunk layout")
            chunks = raw_chunks
        else:
            if not pic_ids:
                raise RuntimeError("Invalid empty picture token range")
            chunks = (len(pic_ids),)
        img_start = encode_chat_segments(tok, [("<image>", True)], worker=engine, framing=framing)
        img_end = encode_chat_segments(tok, [("</image>", True)], worker=engine, framing=framing)
        if len(img_start) != 1 or len(img_end) != 1:
            raise ChatRequestError("minicpmo5 vision requires single-token <image> and </image> delimiters")
        slice_start: list[int] = []
        slice_end: list[int] = []
        if len(chunks) > 1:
            slice_start = encode_chat_segments(tok, [("<slice>", True)], worker=engine, framing=framing)
            slice_end = encode_chat_segments(tok, [("</slice>", True)], worker=engine, framing=framing)
            if len(slice_start) != 1 or len(slice_end) != 1:
                raise ChatRequestError("minicpmo5 vision requires single-token <slice> and </slice> delimiters")
        total_len = len(pic_ids) + 2 * len(chunks)
        if total_len > engine.ctx:
            raise ContextLengthExceeded("Encoded picture with vision delimiters exceeds the worker context")
        out: list[int] = []
        off = 0
        for idx, count in enumerate(chunks):
            span = list(pic_ids[off:off + count])
            off += count
            if idx == 0:
                out.extend(img_start)
                out.extend(span)
                out.extend(img_end)
            else:
                out.extend(slice_start)
                out.extend(span)
                out.extend(slice_end)
        return out
    arch = getattr(engine, "arch", "")
    if arch == "gemma4":
        begin, finish = "<|image>", "<image|>"
    elif arch in ("qwen35", "qwen35moe", "qwen4exp"):
        begin, finish = "<|vision_start|>", "<|vision_end|>"
    elif arch in ("lfm2", "lfm2moe", "lfm3", "muse-glimmer"):
        # Both families wrap registered image rows in single-token delimiters.
        begin, finish = "<|image_start|>", "<|image_end|>"
    else:
        return pic_ids
    start = encode_chat_segments(tok, [(begin, True)], worker=engine, framing=framing)
    end = encode_chat_segments(tok, [(finish, True)], worker=engine, framing=framing)
    if len(start) != 1 or len(end) != 1:
        if arch in ("lfm2", "lfm2moe", "lfm3"):
            # A future LFM3 vocab without single-ID image delimiters takes the bare picture rows.
            if len(pic_ids) > engine.ctx:
                raise ContextLengthExceeded("Encoded picture exceeds the worker context")
            return pic_ids
        raise ChatRequestError(f"{arch} vision requires single-token {begin} and {finish} delimiters")
    if len(pic_ids) + 2 > engine.ctx:
        raise ContextLengthExceeded("Encoded picture with vision delimiters exceeds the worker context")
    return start + pic_ids + end


def _encode_image_segments(
    tok,
    segs,
    engine,
    images,
    *,
    framing: str | None = None,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    image_max_slices: Mapping[str, int] | None = None,
    registered_out: list[Any] | None = None,
):
    marker_pattern = re.compile("(" + "|".join(map(re.escape, images)) + ")")
    ids = []
    seen = set()
    for text, special in segs:
        for fragment in marker_pattern.split(text):
            if fragment in images:
                ms = image_max_slices.get(fragment, max_slice_nums) if image_max_slices else max_slice_nums
                pic = _register_image_with_slices(engine, images[fragment], ms)
                if registered_out is not None:
                    registered_out.append(pic)
                ids.extend(_wrap_vision_ids(tok, engine, pic, framing=framing))
                seen.add(fragment)
            elif fragment:
                ids.extend(encode_chat_segments(tok, [(fragment, special)], worker=engine, framing=framing))
    if len(seen) != len(images):
        raise ChatRequestError("The chat template did not preserve every image position")
    return ids


def _splice_native_markers(tok, ids, engine, markers, resolve):
    """Replace internal placeholders in TC's encoded prompt, preserving adjacent model control IDs."""
    for marker, value in markers.items():
        pieces = [tok.piece_bytes(tid) for tid in ids]
        raw = b"".join(pieces)
        needle = marker.encode("utf-8")
        pos = raw.find(needle)
        if pos < 0 or raw.find(needle, pos + len(needle)) >= 0:
            raise ChatRequestError("The native chat template did not preserve a unique placeholder")
        offsets = [0]
        for piece in pieces:
            offsets.append(offsets[-1] + len(piece))
        end = pos + len(needle)
        left = bisect.bisect_right(offsets, pos) - 1
        right = bisect.bisect_left(offsets, end)
        # A BPE token may straddle a placeholder boundary. Recover just the
        # surrounding literal bytes, including any split UTF-8 characters.
        while left > 0 and raw[offsets[left]] & 0xc0 == 0x80:
            left -= 1
        while right < len(ids) and offsets[right] < len(raw) and raw[offsets[right]] & 0xc0 == 0x80:
            right += 1
        prefix = raw[offsets[left]:pos].decode("utf-8")
        suffix = raw[end:offsets[right]].decode("utf-8")
        before = encode_chat_segments(tok, [(prefix, False)], worker=engine)
        after = encode_chat_segments(tok, [(suffix, False)], worker=engine)
        ids[left:right] = before + resolve(value) + after
    return ids


DRAFT_ARCHS = INKLING2_ARCHS + ("gemma4", "qwen35", "qwen35moe", "deepseek41", "muse-glimmer", "lfm2moe", "nemochonk")
# Matches b70_engine.cpp's --spec 1..3 guard for nemochonk (NemoChonkGraph::kDefaultSpec = 3, kMaxSpec = 5 internally).
NEMOCHONK_MTP_SPEC_MAX = 3


def draft_spec_max(arch: str) -> int:
    """Largest --spec accepted with --draft (the spec_max of validate_inkling_args)."""
    return (MUSE_DFLASH_SPEC_MAX if arch == "muse-glimmer"
            else NEMOCHONK_MTP_SPEC_MAX if arch == "nemochonk" else 7)


def validate_draft_arch(draft: str, arch: str) -> None:
    """--draft is the Inkling-2 or Muse DFlash-2 drafter, the Gemma-4 gemma4-assistant MTP drafter, the Qwen3.5/3.8
    nextn MTP GGUF (--spec 1..4), the DeepSeek-V4.1 DSpark drafter (--spec 1..5, 1..8 cards, one slot), the
    LFM2.5 MoE (lfm2moe) DSpark drafter (--spec 1..7, one card, one slot) or the NemoChonk MTP GGUF (--spec 1..3,
    1, 2 or 4 cards, one slot)."""
    if draft and arch not in DRAFT_ARCHS:
        raise ValueError(
            f"--draft (Inkling-2 or Muse DFlash-2 / Gemma-4 / Qwen3.5-3.8 / NemoChonk MTP / DeepSeek-V4.1 or"
            f" LFM2.5 MoE DSpark drafter) requires an Inkling-2, Muse Glimmer, Gemma-4, Qwen3.5/3.8, DeepSeek-V4.1,"
            f" LFM2.5 MoE (lfm2moe) or NemoChonk model, but the engine loaded arch={arch!r} (use --dflash for Qwen4)"
        )


def validate_nemochonk_args(arch: str, draft: str, dflash: str, spec: int | None, mtp: int) -> None:
    """NemoChonk drafts only with --draft <mtp-NemoChonk-*.gguf> [--spec 1..3]; b70_engine refuses the rest."""
    if arch != "nemochonk":
        return
    if mtp > 0:
        raise ValueError(f"NemoChonk does not take --mtp {mtp}; use --draft <mtp-NemoChonk-*.gguf> [--spec 1..3]")
    if spec is not None and not (draft or dflash):
        raise ValueError(f"NemoChonk --spec {spec} needs --draft <mtp-NemoChonk-*.gguf>")


def spec_label(spec_kind: str, mtp: int, mtp_adaptive: bool = False, dflash_spec: int = 0) -> str:
    """The mtp= field of the Ready line: the speculative method and its depth."""
    if spec_kind == "dflash2":
        return f"dflash2(k={dflash_spec})"
    if spec_kind == "dspark":
        return f"dspark(k={mtp})"
    if spec_kind == "lookup":
        return f"lookup(k={mtp})"
    if spec_kind == "nemochonk-mtp":
        return f"nemochonk-mtp(k={mtp or dflash_spec})"
    return f"{mtp}{'+adaptive' if mtp_adaptive else ''}"


def fed_cached_tokens(fed: str, submitted_tokens: int) -> int | None:
    """Old workers do not reuse prefixes. New workers report restored and evaluated rows."""
    words = fed.split()
    if len(words) < 4 or words[0] != "@@FED":
        return None
    counts: dict[str, int] = {}
    for field in words[4:]:
        name, sep, value = field.partition("=")
        if name not in ("restored", "eval"):
            continue
        if not sep or name in counts or not value.isascii() or not value.isdecimal():
            return None
        # Counts cannot exceed the number of submitted tokens. Check length
        # before int() so even an invalid oversized count leaves the pipe usable.
        if len(value) > len(str(submitted_tokens)):
            return None
        counts[name] = int(value)
    if not counts:
        return None if any(x.partition("=")[0] == "restore_ms" for x in words[4:]) else 0
    if (words[1] != str(submitted_tokens) or counts.keys() != {"restored", "eval"}
            or counts["restored"] + counts["eval"] != submitted_tokens):
        return None
    return counts["restored"]


@dataclass
class _PrefillObserver:
    """Preserve the one-argument callback contract. Only this request sees its F/G receipt."""
    notify: Callable[[int | None], None]
    receipt: tuple[bytes, int | None, list[bytes]] | None = None

    def __call__(self, restored: int | None) -> None:
        self.notify(restored)


def _worker_ns(value: bytes) -> int:
    """Worker prints milliseconds. Reject missing, non-finite and sub-ns measurements."""
    if not re.fullmatch(rb"[0-9]{1,12}(?:\.[0-9]{1,6})?", value):
        return 0
    whole, _, frac = value.partition(b".")
    return int(whole) * 1_000_000 + int(frac.ljust(6, b"0"))


class WideMtpUnavailable(RuntimeError):
    """The engine rejected WM before advancing any slot."""


_BOOLEAN_CAPABILITIES = ("g2", "sampling", "vision", "host_cache")


# Reported as a boolean only when the engine advertises it, so older @@CAP lines keep their exact shape.
_OPTIONAL_BOOLEAN_CAPABILITIES = (
    "lookup", "video", "json_schema", "prefix_ckpt", "cancel", "fork_kv", "kv_layout",
    "vision_chunks", "max_slice_nums", "shm_ring",
)


def _parse_muse_global_fp4_env(env: dict[str, str] | None) -> tuple[bool, str | None]:
    """Mirror b70::muse::fp4kv::env_global_fp4() for fail-closed Muse Wave-2AO checks (#714)."""
    if not env:
        return False, None
    raw_switch = (env.get("B70_MUSE_GLOBAL_KV_FP4") or "").strip().lower()
    if raw_switch in ("", "0", "off", "false"):
        return False, None
    if raw_switch not in ("1", "on", "true"):
        raise ValueError(f"Muse: B70_MUSE_GLOBAL_KV_FP4={raw_switch}; 0 or 1 expected")
    raw_fmt = (env.get("B70_MUSE_GLOBAL_KV_FP4_FMT") or "").strip().lower()
    if raw_fmt in ("", "f16"):
        return True, "f16"
    if raw_fmt == "e8m0":
        return True, "e8m0"
    raise ValueError(f"Muse: B70_MUSE_GLOBAL_KV_FP4_FMT={raw_fmt}; f16 or e8m0 expected")


def _worker_kv_layout(worker: Any) -> str:
    """Actual KV layout confirmed by @@READY kv_layout=, or 'unknown' on older binaries (#714)."""
    layout = getattr(worker, "observed_kv_layout", None)
    return layout if isinstance(layout, str) and layout else "unknown"


def _worker_effective_kv(worker: Any) -> str:
    """Effective KV summary for /health: actual layout[:scale] when reported, else legacy kv (#612/#714)."""
    layout = getattr(worker, "observed_kv_layout", None)
    if isinstance(layout, str) and layout:
        scale = getattr(worker, "observed_kv_scale", None)
        return f"{layout}:{scale}" if isinstance(scale, str) and scale else layout
    return getattr(worker, "kv", "unknown")

_PREFIX_CACHE_DEFAULT_BYTES = 536870912


def _validate_prefix_cache(directory: str | None, budget: int | None) -> None:
    if directory is not None:
        if not directory.strip() or "\x00" in directory or (Path(directory).exists() and not Path(directory).is_dir()):
            raise ValueError("--prefix-cache-dir needs a non-empty directory path")
    if budget is not None:
        if directory is None:
            raise ValueError("--prefix-cache-max-bytes requires --prefix-cache-dir")
        if type(budget) is not int or not 0 < budget < 2**64:
            raise ValueError("--prefix-cache-max-bytes must be a positive unsigned 64-bit integer")


_SESSION_HEADERS: tuple[str, ...] = (
    "X-Arcane-Session",
    "X-Arcane-Session-Id",
    "X-Session-Id",
    "X-OpenAI-Session-Id",
)


def _session_id(value: Any) -> str:
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value)
            or value.endswith(".lock")):
        raise ChatRequestError("Invalid session id. Use 1–64 ASCII letters, digits, dots, underscores or "
                               "hyphens, starting with a letter or digit and without a .lock suffix.")
    return value


def _extract_request_session_id(headers: Any, req: Mapping[str, Any] | None = None) -> str:
    """Resolve and validate one canonical session id across the unified session header family + arcane_session.

    Accepts X-Arcane-Session, X-Arcane-Session-Id, X-Session-Id, X-OpenAI-Session-Id (deterministic
    precedence matching _SESSION_HEADERS) and body field `arcane_session`. Rejects duplicate copies of
    any single header, invalid session IDs, or conflicting values across headers/body.
    """
    session_id = ""
    src_name = ""
    if headers is not None:
        has_get_all = hasattr(headers, "get_all")
        lower_map = (
            {str(k).lower(): v for k, v in headers.items()}
            if (not has_get_all and hasattr(headers, "items"))
            else None
        )
        for hdr in _SESSION_HEADERS:
            if has_get_all:
                if hdr not in headers:
                    continue
                vals = headers.get_all(hdr)
            else:
                if lower_map is None or hdr.lower() not in lower_map:
                    continue
                vals = [lower_map[hdr.lower()]]
            if len(vals) != 1:
                raise ChatRequestError(f"Expected one {hdr} header")
            key = _session_id(vals[0])
            if session_id and session_id != key:
                raise ChatRequestError(f"{src_name} and {hdr} disagree")
            if not session_id:
                session_id, src_name = key, hdr
    if isinstance(req, Mapping) and "arcane_session" in req:
        key = _session_id(req["arcane_session"])
        if session_id and session_id != key:
            raise ChatRequestError(f"{src_name} and arcane_session disagree")
        session_id = key
    return session_id


def _health_capabilities(caps: dict[str, str]) -> dict[str, str | bool]:
    out: dict[str, str | bool] = {**caps, **{name: caps.get(name) == "1" for name in _BOOLEAN_CAPABILITIES}}
    for name in _OPTIONAL_BOOLEAN_CAPABILITIES:
        if name in caps:
            out[name] = caps[name] == "1"
    return out


def _exchange_line_locked(worker: "EngineWorker", command: bytes) -> bytes:
    """Exchange one command/reply on the shared engine pipe while caller already holds worker.lock."""
    if _exchange_line is not _DEFAULT_EXCHANGE_LINE:
        return _exchange_line(worker, command)
    worker._write_all(command)
    reply = worker._readline_bytes()
    if reply.startswith(b"@@ERR"):
        _check_request_error(reply)
    return reply


def _exchange_line(worker: "EngineWorker", command: bytes) -> bytes:
    """Own the shared engine pipes from the first command byte through its one-line reply."""
    with _worker_wire_lock(worker):
        return _exchange_line_locked(worker, command)


_DEFAULT_EXCHANGE_LINE = _exchange_line


class WorkerError(RuntimeError):
    """The engine rejected or failed a command independently of request validation."""


class WorkerUnavailable(WorkerError):
    """No healthy replica can accept this request."""


class WorkerPipeError(WorkerError):
    """A native engine pipe failed independently of the HTTP client socket."""


class _ClientCallbackError(BaseException):
    """Wrap a caller callback exception so transport cleanup never retires a healthy engine."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        super().__init__(str(error))


class _StartupCancelled(BaseException):
    """Unwind at a point where every launched child has a cleanup owner."""


def _check_startup(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise _StartupCancelled()


_DEFAULT_DRAIN_TIMEOUT = 30.0
_DEFAULT_STALL_TIMEOUT = 300.0
_DEFAULT_PREFILL_STALL_256K = 600.0
_DEFAULT_PREFILL_STALL_512K_PLUS = 1200.0


def default_prefill_stall_timeout(
    ctx: int | None,
    stall_timeout: float | None = _DEFAULT_STALL_TIMEOUT,
) -> float | None:
    """Context-aware single-slot prefill stall budget without relaxing decode/write stall protection.

    Standard contexts (ctx <= 128K) keep the caller's stall_timeout (300s default) so hangs fail promptly.
    Ultra-long contexts scale cleanly when using the default stall budget (>=600s for 262K..511K,
    >=1200s for >=512K, covering ~447s 1M cold prefill) while preserving tighter explicit stall_timeouts.
    """
    if stall_timeout is None:
        return None
    base = float(stall_timeout)
    if base < _DEFAULT_STALL_TIMEOUT:
        return base
    c = int(ctx) if isinstance(ctx, int) and not isinstance(ctx, bool) else 0
    if c >= 524288:
        return max(base, _DEFAULT_PREFILL_STALL_512K_PLUS)
    if c >= 262144:
        return max(base, _DEFAULT_PREFILL_STALL_256K)
    return base
_CANCEL_POLL_INTERVAL_S = 0.015
_CANCEL_DRAIN_CAP_S = 5.0
# "@@FED <rows> <next token or -1> <ms> ..." and "@@DONE [<tokens> <ms>] [key=value ...]", as b70_engine prints them.
_FED_FRAME = re.compile(rb"@@FED [0-9]{1,10} -?[0-9]{1,10} [0-9]+(?:\.[0-9]+)?(?: .*)?")
_DONE_FRAME = re.compile(rb"@@DONE(?: [0-9]{1,10} [0-9]+(?:\.[0-9]+)?)?(?: [^\s=]+=\S*)*")
_MAX_TOKEN_ID = 0x7FFFFFFF


_PARK_MS_RE = re.compile(rb"[0-9]+(?:\.[0-9]+)?")


def _validated_park_timeout(timeout_s: float) -> float:
    max_timeout = min(86400.0, threading.TIMEOUT_MAX)
    if isinstance(timeout_s, bool):
        raise ValueError(f"PARK/UNPARK timeout_s must be a number, not bool: {timeout_s!r}")
    try:
        ok = math.isfinite(timeout_s) and 0 <= timeout_s <= max_timeout
    except (TypeError, OverflowError):
        ok = False
    if not ok:
        raise ValueError(f"PARK/UNPARK timeout_s must be finite, >= 0 and <= {max_timeout}, got {timeout_s!r}")
    return float(timeout_s)


class EngineWorker:
    recovery_resets = 0
    has_g2 = False
    supports_cancel = False
    supports_sampling = False
    supports_wide_sampling = False
    _sampling_active = False
    supports_json_schema = False
    supports_prefix_ckpt = False
    supports_max_slice_nums = False
    supports_shm_ring = False
    _vision_shm_ring: Any = None
    _vision_shm_ring_failed: bool = False
    vision_framing: str = ""
    last_picture_chunks: tuple[int, ...] = ()
    _supports_park: bool = False
    _parked: bool = False
    _json_active = False
    _json_command: bytes | None = None
    broken = False
    _stdin_closed = False
    _cancel_sent = False
    _cancel_write_failed = False
    # Cancellable transactions, guarded by _tx_lock. The sequence never repeats, so a delayed send_cancel()
    # can tell the request it was aimed at from any later one.
    _tx_seq: int = 0
    _active_tx: int | None = None
    _retired = False
    # Signals this worker had to send its child, also recorded on self.proc.
    sigterm_sent = False
    sigkill_sent = False
    _drain_deadline: float | None = None
    _drain_timeout = _DEFAULT_DRAIN_TIMEOUT
    _stall_timeout: float | None = None
    _prefill_stall_timeout: float | None = None
    _reply_timeout_override: float | None = None
    _reply_phase: str = ""
    _reply_command: str = ""
    _reply_deadline: float | None = None
    _startup_cancel: threading.Event | None = None
    _pipe_readers: _PipeReaders | None = None
    _pipe_writer: _PipeWriter | None = None
    _pipe_tail: bytes | None = b""
    # Retirement from outside self.lock. `_aborted` ends the lock owner's pipe waits, and a byte in the pipe wakes one
    # that is already blocked: EOF may never come, because a grandchild can hold the engine's stdout open.
    _aborted = False
    _abort_r: int | None = None
    _abort_w: int | None = None
    _abort_lock = threading.Lock()  # shared by all workers: nobody may write to a descriptor that was just recycled
    _retire_lock_wait = 3.0
    _tx_close_wait = 0.1
    # Descriptors that another thread may still use when the worker is retired. Closing them would let their numbers be
    # reused under that thread: stdin waits for the owner of _tx_lock, stdout and the abort pipe for that of self.lock.
    _close_stdin_deferred = False
    _close_stdout_deferred = False
    _last_rx_line_at = 0.0  # when stdout last completed a line: a waiter can tell a busy engine from a silent one

    def __init__(
        self,
        engine_bin: str,
        on_card: str | None,
        card: int,
        cards: str,
        gguf: str,
        ctx: int,
        kv: str,
        mtp: int = -1,
        slots: int = 1,
        ple: str = "",
        mtp_adaptive: bool = False,
        mtp_tau: float | None = None,
        mtp_tau_cum: float | None = None,
        dflash: str = "",
        dflash_spec: int | None = None,
        mode: str = "lossless",
        speed_topk: int | None = None,
        speed_delta: float | None = None,
        decode_wire: str | None = None,
        p2p: str | None = None,
        draft: str = "",
        vision: str = "",
        audio: str = "",
        tts: str = "",
        token2wav: str = "",
        mtp_weights: str | None = None,
        lookup: int | None = None,
        startup_cancel: threading.Event | None = None,
        prefix_cache_dir: str | None = None,
        prefix_cache_max_bytes: int | None = None,
        drain_timeout: float = _DEFAULT_DRAIN_TIMEOUT,
        embed_host: bool | None = None,
        moe_host_gb: str | None = None,
        xeh: str | None = None,
        prefill_borrow: bool | None = None,
        extra_env: Mapping[str, str] | None = None,
        stall_timeout: float = _DEFAULT_STALL_TIMEOUT,
        prefill_stall_timeout: float | None = None,
        env_override: Mapping[str, str] | None = None,
        canonical_env: Mapping[str, str] | None = None,
    ):
        if not math.isfinite(stall_timeout) or stall_timeout <= 0:
            raise ValueError("--stall-timeout must be finite and greater than zero")
        if prefill_stall_timeout is not None and (not math.isfinite(prefill_stall_timeout) or prefill_stall_timeout <= 0):
            raise ValueError("--prefill-stall-timeout must be finite and greater than zero")
        if not math.isfinite(drain_timeout) or drain_timeout <= 0:
            raise ValueError("--drain-timeout must be finite and greater than zero")
        self._drain_timeout = drain_timeout
        if mtp < -1 or mtp > 7:
            raise ValueError(f"Invalid --mtp {mtp}; expected -1 (auto) or 0..7")
        max_slots = max_slots_for(gguf_architecture(gguf))
        if slots < 1 or slots > max_slots:
            raise ValueError(f"Invalid --slots {slots}; expected 1..{max_slots}")
        if mode not in ("lossless", "balanced", "speed"):
            raise ValueError(f"Invalid --mode {mode!r}; expected lossless, balanced, or speed")
        validate_decode_wire(decode_wire, mode)
        validate_p2p_mode(p2p)
        validate_dflash_args(dflash, dflash_spec, mtp, slots, mtp_weights)
        spec_max = draft_spec_max(gguf_architecture(gguf))
        validate_inkling_args(draft, vision, dflash, dflash_spec, mtp, slots, spec_max=spec_max)
        validate_nemochonk_args(gguf_architecture(gguf), draft, dflash, dflash_spec, mtp)
        validate_lookup_args(lookup, slots, dflash, draft, mtp)
        card_spec = cards.strip() if cards.strip() else str(card)
        validate_minicpmo_omni_args(
            audio, tts, token2wav,
            arch=gguf_architecture(gguf),
            card_groups=[card_spec],
            slots=slots,
            draft=draft,
            dflash=dflash,
            dflash_spec=dflash_spec,
            mtp=mtp,
            lookup=lookup,
        )

        card_list = [c.strip() for c in card_spec.split(",") if c.strip()]
        is_multi = len(card_list) > 1
        extra: list[str] = []
        _validate_prefix_cache(prefix_cache_dir, prefix_cache_max_bytes)
        if prefix_cache_dir is not None:
            extra.extend(["--prefix-cache-dir", prefix_cache_dir])
        if prefix_cache_max_bytes is not None:
            extra.extend(["--prefix-cache-max-bytes", str(prefix_cache_max_bytes)])
        if ple:
            extra.extend(["--ple", ple])
        if mtp_weights:
            extra.extend(["--mtp-weights", mtp_weights])
        extra.extend(["--mode", mode])
        if speed_topk is not None:
            extra.extend(["--speed-topk", str(speed_topk)])
        if speed_delta is not None:
            extra.extend(["--speed-delta", str(speed_delta)])
        if decode_wire is not None:
            extra.extend(["--decode-wire", decode_wire])
        if p2p is not None:
            extra.extend(["--p2p", p2p])
        extra.extend(_deepseek41_offload_args(embed_host, moe_host_gb, xeh, prefill_borrow))
        if mtp >= 0:
            extra.extend(["--mtp", str(mtp)])
        if lookup is not None:
            extra.extend(["--lookup", str(lookup)])
        if mtp_adaptive:
            extra.append("--mtp-adaptive")
        if mtp_tau is not None:
            extra.extend(["--mtp-tau", str(mtp_tau)])
        if mtp_tau_cum is not None:
            extra.extend(["--mtp-tau-cum", str(mtp_tau_cum)])
        if slots > 1:
            extra.extend(["--slots", str(slots)])
        if dflash:
            extra.extend(["--dflash", dflash, "--spec", str(7 if dflash_spec is None else dflash_spec)])
        if draft:
            extra.extend(["--draft", draft])
            if dflash_spec is not None:
                extra.extend(["--spec", str(dflash_spec)])
        if vision:
            extra.extend(["--vision", vision])
        if audio:
            extra.extend(["--audio", audio])
        if tts:
            extra.extend(["--tts", tts])
        if token2wav:
            extra.extend(["--token2wav", token2wav])

        if on_card and Path(on_card).is_file():
            if is_multi:
                # on-card.sh sets ONEAPI_DEVICE_SELECTOR="level_zero:c0;level_zero:c1;...", exposing 0..k-1 inside
                local_cards = ",".join(str(i) for i in range(len(card_list)))
                cmd = [on_card, card_spec, engine_bin, "--model", gguf, "--cards", local_cards, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
            else:
                # on-card.sh isolates ONEAPI_DEVICE_SELECTOR=level_zero:<card>, so device index inside is 0
                cmd = [on_card, card_spec, engine_bin, "--model", gguf, "--card", "0", "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
        else:
            if is_multi:
                cmd = [engine_bin, "--model", gguf, "--cards", card_spec, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
            else:
                cmd = [engine_bin, "--model", gguf, "--card", card_spec, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]

        proc_env = _build_worker_proc_env(
            os.environ,
            extra_env=extra_env,
            env_override=env_override,
            canonical_env=canonical_env,
            mtp_adaptive=mtp_adaptive,
            mtp_tau=mtp_tau,
            mtp_tau_cum=mtp_tau_cum,
            p2p=p2p,
            engine_bin=engine_bin,
            expected_arch=gguf_architecture(gguf),
        )

        self.cmd = cmd
        self.model_path = gguf
        self.card_spec = card_spec
        self._rx_buf = bytearray()
        self.lock = threading.Lock()
        self._tx_lock = threading.RLock()
        self._stdin_closed = False
        self._cancel_sent = False
        self._cancel_write_failed = False
        self._tx_seq = 0
        self._active_tx = None
        self._last_rx_line_at = time.monotonic()
        self.supports_cancel = False
        self.supports_fork_kv = False
        self._supports_park = False
        self._parked = False
        self.arch = "llama"
        self.ctx = ctx
        self.has_native_ctx = False
        self.native_text_chat = ""
        self.kv = kv
        self.requested_kv = kv
        self.observed_kv: str | None = None
        self.supports_kv_layout = False
        self.observed_kv_layout: str | None = None
        self.observed_kv_scale: str | None = None
        # Defer strict Muse FP4 env parsing until @@READY confirms arch == "muse-glimmer" (#714),
        # so malformed inherited Muse-only env vars never reject unrelated Qwen/DeepSeek workers.
        self._muse_fp4_env: dict[str, str] = {
            k: proc_env[k] for k in ("B70_MUSE_GLOBAL_KV_FP4", "B70_MUSE_GLOBAL_KV_FP4_FMT")
            if k in proc_env
        }
        self._requested_muse_global_fp4 = False
        self._requested_muse_global_fp4_fmt: str | None = None
        self.mode = mode
        self.requested_mode = mode
        self.wire = "f32"
        self.p2p = p2p
        self.eos_id = -1
        self.eot_id = -1
        self.mtp = max(0, mtp)
        self.wide_mtp = False
        self.wide_df2_prefill_window = 0
        self.mtp_adaptive = bool(mtp_adaptive)
        self.mtp_tau = mtp_tau
        self.mtp_tau_cum = mtp_tau_cum
        self.slots = max(1, slots)
        self.requested_tp = len(card_list) or 1
        self.observed_tp: int | None = None
        self.tp = self.requested_tp
        self.dflash = dflash
        self.draft = draft
        self.vision = vision
        self.audio = audio
        self.tts = tts
        self.token2wav = token2wav
        self.dflash_spec = (7 if (dflash and dflash_spec is None) else (dflash_spec or 0)) if (dflash or draft) else 0
        self.lookup = lookup
        self.spec_kind = ("dflash2" if (dflash or draft)
                          else ("lookup" if (lookup or 0) > 0 else ("mtp" if mtp > 0 else "none")))
        # Compatibility fields can fall back to requested settings. Keep native evidence separate.
        self.observed_spec_kind: str | None = None
        self.observed_spec_depth: int | None = None
        self.ep_p2p: str | None = None
        self.has_native_tok = False
        self.ready = False
        self._startup_cancel = startup_cancel
        _check_startup(startup_cancel)
        self._started_new_session = os.name != "nt"
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            env=proc_env,
            text=False,
            bufsize=0,
            # Only the gateway should receive console/process-group interrupts. The child
            # must stay alive to finish queued work and accept its Q command cleanly.
            **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}),
        )
        try:
            assert self.proc.stdin and self.proc.stdout
            self._in_fd = self.proc.stdin.fileno()
            self._out_fd = self.proc.stdout.fileno()
            if not _use_non_select_pipes():
                self._open_abort_pipe()
            self._wait_until_ready()
            self._startup_cancel = None
            # A long F or WC can exceed the pipe capacity. A writable fd alone
            # does not bound a blocking write of the entire command.
            if os.name == "nt":
                self._pipe_writer = _PipeWriter(self._in_fd)
            elif not _use_non_select_pipes() and isinstance(self.proc.stdin, io.FileIO):
                os.set_blocking(self._in_fd, False)
            if self.slots == 1:
                self._stall_timeout = stall_timeout
                self._prefill_stall_timeout = prefill_stall_timeout
        except BaseException:
            # The replica pool cannot close a worker whose constructor failed.
            try:
                self.close()
            except Exception as exc:
                print(f"[universal_server] engine startup cleanup failed: {exc}", file=sys.stderr, flush=True)
            raise

    def _wait_until_ready(self) -> None:
        self.capabilities: dict[str, str] = {}
        self._supports_park = False
        while True:
            raw_line = self._readline_bytes()
            if not raw_line:
                raise RuntimeError(f"b70_engine exited before @@READY (rc={self.proc.poll()})")
            line = raw_line.decode("utf-8", errors="replace").strip()
            fields = line.split()
            if fields and fields[0] == "@@CAP":
                for field in fields[1:]:
                    key, sep, value = field.partition("=")
                    if key and sep:
                        self.capabilities[key] = value
                continue
            if line.startswith("@@READY"):
                self._supports_park = self.capabilities.get("park") == "1"
                self.supports_g2 = self.has_g2 = self.capabilities.get("g2") == "1"
                self.supports_sampling = self.capabilities.get("sampling") == "1"
                self.supports_wide_sampling = self.capabilities.get("wide_sampling") == "1"
                self.supports_json_schema = self.capabilities.get("json_schema") == "1"
                self.supports_prefix_ckpt = self.capabilities.get("prefix_ckpt") == "1"
                self.supports_cancel = self.capabilities.get("cancel") == "1"
                self.supports_fork_kv = self.capabilities.get("fork_kv") == "1"
                self.supports_kv_layout = self.capabilities.get("kv_layout") == "1"
                self.supports_vision = _vision_enabled(self)
                self.supports_host_cache = self.capabilities.get("host_cache") == "1"
                self.supports_max_slice_nums = self.capabilities.get("max_slice_nums") == "1"
                self.supports_shm_ring = self.capabilities.get("shm_ring") == "1"
                self.vision_framing = (
                    "minicpmo5"
                    if (
                        self.capabilities.get("vision_framing") == "minicpmo5"
                        or self.capabilities.get("vision_chunks") == "1"
                        or is_minicpmo55_model(getattr(self, "model_path", None), getattr(self, "vision", None))
                    )
                    else self.capabilities.get("vision_framing", "")
                )
                reported_wide_mtp = None
                for tok in fields[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        if k == "arch":
                            self.arch = v
                        elif k == "ctx":
                            self.ctx = int(v)
                            self.has_native_ctx = self.ctx > 0
                        elif k == "kv":
                            self.kv = v
                            self.observed_kv = v
                        elif k == "kv_layout":
                            self.observed_kv_layout = v or None
                        elif k == "kv_scale":
                            self.observed_kv_scale = v or None
                        elif k == "mode":
                            self.mode = v
                        elif k == "wire":
                            self.wire = v
                        elif k == "eos":
                            self.eos_id = int(v)
                        elif k == "eot":
                            self.eot_id = int(v)
                        elif k == "mtp":
                            self.mtp = int(v)
                            # @@READY uses mtp= for the effective depth of either draft method.
                            self.observed_spec_depth = self.mtp
                            if self.draft and not self.dflash_spec:
                                self.dflash_spec = self.mtp
                        elif k == "mtp_adaptive":
                            self.mtp_adaptive = v in ("1", "true", "True")
                        elif k == "native_text_chat" and v in NATIVE_TEXT_CHAT_FAMILIES:
                            self.native_text_chat = v
                        elif k == "wide_mtp":
                            reported_wide_mtp = v in ("1", "true", "True")
                        elif k == "wide_df2_prefill_window":
                            self.wide_df2_prefill_window = int(v)
                        elif k == "slots":
                            self.slots = int(v)
                        elif k == "tp":
                            self.observed_tp = self.tp = int(v)
                        elif k == "tok":
                            self.has_native_tok = (v == "1")
                        elif k == "spec":
                            self.spec_kind = v
                            self.observed_spec_kind = v or None
                        elif k == "ep_p2p" and v in ("auto", "1", "0", "require"):
                            self.ep_p2p = v
                        elif k == "park":
                            self._supports_park = v == "1"
                # Wave-9D advertised the effective Qwen4 MTP depth before it had a
                # separate WM capability field. An explicit capability takes precedence.
                if reported_wide_mtp is None:
                    reported_wide_mtp = (self.arch == "qwen4exp" and self.slots <= 8
                                         and self.observed_spec_kind in (None, "mtp")
                                         and 0 < (self.observed_spec_depth or 0) <= 3)
                self.wide_mtp = self.slots > 1 and (self.mtp > 0 or bool(self.dflash)) and reported_wide_mtp
                # Called via the class: duck-typed test pipes reuse this loop without the helper.
                EngineWorker._require_lookup_support(self)
                EngineWorker._require_muse_support(self)
                EngineWorker._require_kv_support(self)
                if bdfs := self.capabilities.get("pci_bdfs"):
                    print(f"[universal_server] cards={self.card_spec} pci_bdfs={bdfs}",
                          file=sys.stderr, flush=True)
                self.ready = True
                break

    def _require_kv_support(self) -> None:
        """Fail closed when requested FP4 KV is unsupported or unconfirmed by @@READY."""
        if getattr(self, "requested_kv", None) == "fp4" and getattr(self, "observed_kv", None) != "fp4":
            raise RuntimeError(
                f"b70_engine did not confirm --kv fp4 (@@READY reported kv={getattr(self, 'observed_kv', None)!r}). "
                "Rebuild or update the worker."
            )
        # Wave-2AO (#714): Muse global FP4 KV opt-in (B70_MUSE_GLOBAL_KV_FP4=1) must fail closed on
        # malformed env values, unsupported modes/topologies, and older binaries omitting kv_layout/kv_scale,
        # scoped strictly to confirmed Muse arch so unrelated Qwen/DeepSeek workers ignore Muse-only env vars.
        if getattr(self, "arch", "") == "muse-glimmer":
            muse_env = getattr(self, "_muse_fp4_env", None)
            if muse_env is not None:
                req_fp4, req_fmt = _parse_muse_global_fp4_env(muse_env)
                self._requested_muse_global_fp4 = req_fp4
                self._requested_muse_global_fp4_fmt = req_fmt
        if getattr(self, "arch", "") == "muse-glimmer" and getattr(self, "_requested_muse_global_fp4", False):
            req_kv = getattr(self, "requested_kv", None)
            req_mode = getattr(self, "requested_mode", getattr(self, "mode", None))
            obs_mode = getattr(self, "mode", None)
            tp = getattr(self, "observed_tp", None) or getattr(self, "tp", 1)
            if req_kv not in ("q8", "q8_0"):
                raise RuntimeError(
                    f"Muse B70_MUSE_GLOBAL_KV_FP4=1 requires --kv q8_0 (requested kv={req_kv!r})."
                )
            if req_mode == "lossless" or obs_mode == "lossless":
                raise RuntimeError(
                    "Muse B70_MUSE_GLOBAL_KV_FP4=1 is lossy and cannot run with --mode lossless."
                )
            if tp != 1:
                raise RuntimeError(
                    f"Muse B70_MUSE_GLOBAL_KV_FP4=1 requires one card (tp={tp!r})."
                )
            obs_layout = getattr(self, "observed_kv_layout", None)
            obs_scale = getattr(self, "observed_kv_scale", None)
            want_scale = getattr(self, "_requested_muse_global_fp4_fmt", None) or "f16"
            if not obs_layout:
                raise RuntimeError(
                    "b70_engine did not report kv_layout in @@READY (actual layout is unknown; "
                    "older binary does not confirm Muse B70_MUSE_GLOBAL_KV_FP4=1). Rebuild or update the worker."
                )
            if "fp4" not in obs_layout:
                raise RuntimeError(
                    f"b70_engine did not confirm Muse global FP4 KV (@@READY reported kv_layout={obs_layout!r})."
                )
            if obs_scale != want_scale:
                raise RuntimeError(
                    f"b70_engine did not confirm Muse FP4 KV scale {want_scale!r} "
                    f"(@@READY reported kv_scale={obs_scale!r})."
                )

    def _require_muse_support(self) -> None:
        """Confirm the requested Muse topology and companions before serving."""
        if getattr(self, "arch", "") != "muse-glimmer":
            return
        if self.observed_tp != self.requested_tp:
            raise RuntimeError(f"b70_engine did not confirm Muse card count "
                               f"(@@READY reported tp={self.observed_tp!r}, requested {self.requested_tp}).")
        if getattr(self, "vision", "") and self.capabilities.get("vision") != "1":
            raise RuntimeError("b70_engine did not confirm Muse vision (@@CAP vision=1). "
                               "Rebuild with Muse vision support or omit --vision.")
        if not getattr(self, "draft", ""):
            return
        depth = self.observed_spec_depth
        if (self.observed_spec_kind == "dflash2" and depth
                and 1 <= depth <= MUSE_DFLASH_SPEC_MAX and depth == self.dflash_spec):
            return
        raise RuntimeError(
            f"b70_engine did not confirm Muse DFlash-2 (@@READY reported "
            f"spec={self.observed_spec_kind!r} mtp={depth!r}, requested {self.dflash_spec}). Rebuild the worker.")

    def _require_lookup_support(self) -> None:
        """Fail closed when --lookup K>0 was asked for but the engine never confirmed it.

        Pre-Wave-16F b70_engine builds ignore an unknown --lookup and serve plain decode; the request must
        not silently degrade. @@CAP advertises support; @@READY confirms the active mode and depth."""
        want = getattr(self, "lookup", None)
        if not want or want <= 0:
            return
        if self.observed_spec_kind == "lookup" and self.observed_spec_depth == want:
            return
        raise RuntimeError(
            f"b70_engine did not confirm --lookup {want} (@@READY reported "
            f"spec={self.observed_spec_kind!r} mtp={self.observed_spec_depth!r}); rebuild b70_engine with "
            "prompt-lookup support or drop --lookup")

    def _pipe_error(self, message: str) -> WorkerPipeError:
        # A partial command or reply leaves the untagged pipe unsafe for reuse.
        self.ready, self.broken = False, True
        return WorkerPipeError(message)

    def _retire_locked(self) -> None:
        # Queued callers may already hold reservations. Close the untagged
        # pipe before releasing the lock, even with supervisor exit disabled.
        # _pipe_error() marks the worker broken without closing anything, so
        # `broken` says nothing about whether this cleanup has already run.
        self.ready, self.broken = False, True
        if getattr(self, "proc", None) is not None and not self._retired:
            self._retired = True
            try:
                self._close_locked(abort=True)
            except Exception as cleanup:
                print(f"[universal_server] ERROR failed to close retired worker ({type(cleanup).__name__})",
                      file=sys.stderr, flush=True)
        elif self._close_stdin_deferred or self._close_stdout_deferred:
            self._close_pipes(reaped=self.proc.poll() is not None, tx_timeout=self._tx_close_wait)

    def _effective_prefill_stall_timeout(self) -> float | None:
        """Separate single-slot prefill stall budget (#568); scales cleanly for >=256K contexts when unset."""
        if self._stall_timeout is None:
            return None
        if self._prefill_stall_timeout is not None:
            return self._prefill_stall_timeout
        return default_prefill_stall_timeout(getattr(self, "ctx", 0), self._stall_timeout)

    @staticmethod
    def _wire_command_label(data: bytes) -> str:
        """Extract only the wire command opcode (never prompt or user text) for stall logs."""
        first_line = data.split(b"\n", 1)[0]
        opcode = first_line.split(b" ", 1)[0]
        if opcode and opcode.isascii() and len(opcode) <= 16:
            return opcode.decode("ascii", errors="replace")
        return ""

    def _stalled(self, operation: str, *, phase: str = "", command: str = "",
                 timeout: float | None = None) -> WorkerPipeError:
        effective = self._stall_timeout if timeout is None else timeout
        extra = ""
        if phase:
            extra += f" phase={phase}"
        if command:
            extra += f" cmd={command}"
        print(f"[universal_server] ERROR engine {operation} stalled for {effective}s{extra} "
              f"cards={self.card_spec} pid={self.proc.pid}, retiring worker", file=sys.stderr, flush=True)
        self._retire_locked()
        return WorkerPipeError(f"b70_engine {operation} timed out" + (f" ({phase})" if phase else ""))

    def _open_abort_pipe(self) -> None:
        self._abort_r, self._abort_w = os.pipe()
        os.set_blocking(self._abort_r, False)
        os.set_blocking(self._abort_w, False)

    def _signal_abort(self) -> None:
        """End every pipe wait of the owner of self.lock, now and later. Never blocks."""
        self._aborted = True
        with self._abort_lock:
            abort_w = getattr(self, "_abort_w", None)
            if abort_w is not None:
                with suppress(OSError):  # BlockingIOError: it is full, so it is readable
                    os.write(abort_w, b"x")
        if self._pipe_readers is not None:
            # Same form as an EOF, but the consumer looks at _aborted first. A full queue has nobody waiting on it.
            with suppress(queue.Full):
                self._pipe_readers.chunks.put_nowait((-1, None))
        if self._pipe_writer is not None:
            self._pipe_writer._stopping.set()

    def _wait_pipe(self, fd: int, event: int, timeout: float | None) -> bool:
        """Wait until `fd` is ready. False after `timeout`; WorkerPipeError once the worker is being retired."""
        abort_r = getattr(self, "_abort_r", None)
        aborted = False
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(fd, event)
                if abort_r is not None:
                    sel.register(abort_r, selectors.EVENT_READ)
                ready = sel.select(timeout)
                if abort_r is not None:
                    aborted = any(key.fd == abort_r for key, _ in ready)
        except (OSError, ValueError):
            if not getattr(self, "_aborted", False):  # else retirement closed the descriptors meanwhile
                raise
        if aborted or getattr(self, "_aborted", False):
            raise self._pipe_error("b70_engine retired")
        return bool(ready)

    def _get_tx_lock(self):
        tx_lock = getattr(self, "_tx_lock", None)
        if tx_lock is None:
            tx_lock = self._tx_lock = threading.RLock()
        return tx_lock

    def _write_all(self, data: bytes) -> None:
        # Serialize pipe writes independently of self.lock so send_cancel() from another
        # thread never blocks on a running transaction and never interleaves command bytes.
        # The wait for the lock and the write share one deadline.
        deadline, expired = limit = self._write_deadline(data)
        tx_lock = self._get_tx_lock()
        if not tx_lock.acquire(timeout=-1 if deadline is None else max(0.0, deadline - time.monotonic())):
            raise expired()
        try:
            self._write_all_guarded(data, limit)
        finally:
            self._release_tx(tx_lock)

    def _write_deadline(self, data: bytes) -> tuple[float | None, Callable[[], Exception]]:
        """The absolute limit for writing `data`, and what makes the error to raise once it has passed."""
        quit_deadline = getattr(self, "_quit_write_deadline", None) if data == b"Q\n" else None
        if quit_deadline is not None:
            return quit_deadline, lambda: TimeoutError("b70_engine quit write timed out (phase=quit cmd=Q)")
        if self._drain_deadline is not None:
            return self._drain_deadline, lambda: TimeoutError("Engine drain timed out")
        cmd_label = self._wire_command_label(data)
        return (None if self._stall_timeout is None else time.monotonic() + self._stall_timeout,
                lambda: self._stalled("stdin write", phase="write", command=cmd_label, timeout=self._stall_timeout))

    def _close_stdin(self) -> None:
        """Under _tx_lock."""
        self._close_stdin_deferred = False
        if getattr(self, "_stdin_pipe_closed", False):
            return
        self._stdin_pipe_closed = True
        stdin = getattr(self.proc, "stdin", None)
        if stdin is not None:
            with suppress(Exception):
                stdin.close()

    def _release_tx(self, tx_lock) -> None:
        """Release _tx_lock, and close stdin under it if a retirement could not wait for this thread."""
        tx_lock.release()
        # Look at the flag after the release. _close_pipes() sets it before it tries the lock again, so either that
        # attempt succeeds or the thread that made it fail sees the flag here.
        if self._close_stdin_deferred and tx_lock.acquire(blocking=False):
            try:
                self._close_stdin()
            finally:
                tx_lock.release()

    def send_cancel(self, timeout: float = 1.0, tx_id: int | None = None) -> bool:
        """Write X for the request that is active now, without self.lock; never retires from an external thread.

        `tx_id` names the request to cancel; by default it is the one active when this is called. One absolute
        deadline covers lock waits and the pipe write. False means that this call did not cancel anything:
        unsupported, retired, out of time, or the request ended before X could be written.
        """
        deadline = time.monotonic() + timeout
        # Read before the first lock wait. The request may end, and another one start, while this call waits.
        # With no transaction active on both sides X is an idle X, which names only finished commands.
        expected_tx = self._active_tx if tx_id is None else tx_id
        if not getattr(self, "supports_cancel", False):
            return False
        tx_lock = self._get_tx_lock()
        # A long prompt write holds _tx_lock for as long as the engine takes to read it.
        remaining = deadline - time.monotonic()
        if remaining <= 0.0 or not tx_lock.acquire(timeout=remaining):
            return False
        try:
            if (self._active_tx != expected_tx or getattr(self, "broken", False)
                    or getattr(self, "_stdin_closed", False)):
                return False
        finally:
            self._release_tx(tx_lock)
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                if proc.poll() is not None:
                    return False
            except Exception:
                return False
        remaining = deadline - time.monotonic()
        if remaining <= 0.0 or not tx_lock.acquire(timeout=remaining):
            return False
        try:
            if self._active_tx != expected_tx:
                return False
            return self._send_cancel_tx(deadline - time.monotonic())
        finally:
            self._release_tx(tx_lock)

    def _send_cancel_tx(self, timeout: float = 1.0) -> bool:
        """Transaction-latched cancel write under _tx_lock. True iff X is on the wire (at most once)."""
        deadline = time.monotonic() + timeout
        tx_lock = self._get_tx_lock()
        remaining = deadline - time.monotonic()
        if remaining <= 0.0 or not tx_lock.acquire(timeout=remaining):
            return False
        try:
            if getattr(self, "_cancel_sent", False):
                return True
            # After a failed write the state of the pipe is unknown. Only the lock owner may act on that.
            if (getattr(self, "_cancel_write_failed", False) or getattr(self, "broken", False)
                    or getattr(self, "_stdin_closed", False) or getattr(self, "_in_fd", None) is None):
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False   # nothing was written, so the pipe is still good
            if not self._write_cancel_bytes_locked(b"X\n", remaining):
                self._cancel_write_failed = True
                return False
            self._cancel_sent = True
            return True
        finally:
            self._release_tx(tx_lock)

    def _cancel_sent_flag(self) -> bool:
        with self._get_tx_lock():
            return bool(getattr(self, "_cancel_sent", False))

    def _cancel_write_failed_flag(self) -> bool:
        with self._get_tx_lock():
            return bool(getattr(self, "_cancel_write_failed", False))

    def _write_cancel_bytes_locked(self, data: bytes, timeout: float) -> bool:
        """Bounded raw write holding _tx_lock; ignores _drain_deadline and pipe error helpers."""
        deadline = time.monotonic() + timeout
        pipe_writer = getattr(self, "_pipe_writer", None)
        if pipe_writer is not None:
            try:
                pipe_writer.write(data, deadline)
                return True
            except Exception:
                return False
        fd = getattr(self, "_in_fd", None)
        if fd is None:
            return False
        mv = memoryview(data)
        total = 0
        while total < mv.nbytes:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(fd, selectors.EVENT_WRITE)
                    if not sel.select(left):
                        return False
            except (OSError, ValueError):
                return False
            try:
                written = os.write(fd, mv[total:])
            except BlockingIOError:
                continue
            except InterruptedError:
                continue
            except OSError:
                return False
            if written <= 0:
                return False
            total += written
        return True

    def _write_all_guarded(self, data: bytes,
                           limit: tuple[float | None, Callable[[], Exception]] | None = None) -> None:
        if getattr(self, "_stdin_closed", False) and data != b"Q\n":
            raise self._pipe_error("b70_engine stdin closed")
        if self.broken and data != b"Q\n":
            raise WorkerPipeError("Engine pipe lost synchronization, restart the worker")
        mv = memoryview(data)
        total = 0
        n = len(mv)
        deadline, expired = limit or self._write_deadline(data)
        if self._pipe_writer is not None:
            try:
                self._pipe_writer.write(data, deadline)
            except TimeoutError:
                raise expired() from None
            except OSError as exc:
                raise self._pipe_error("b70_engine stdin write failed") from exc
            return
        while total < n:
            if getattr(self, "_aborted", False):
                raise self._pipe_error("b70_engine retired")
            if deadline is not None and time.monotonic() >= deadline:
                raise expired()
            try:
                try:
                    written = os.write(self._in_fd, mv[total:])
                except BlockingIOError:
                    left = None if deadline is None else deadline - time.monotonic()
                    if (left is None or left > 0) and self._wait_pipe(self._in_fd, selectors.EVENT_WRITE, left):
                        continue
                    if left is None:  # an interrupted wait
                        continue
                    raise expired()
            except TimeoutError:
                raise
            except OSError as exc:
                raise self._pipe_error("b70_engine stdin write failed") from exc
            if written <= 0:
                raise self._pipe_error("b70_engine stdin closed")
            total += written

    def _read_threaded_pipe(self, size: int) -> bytes:
        # Start lazily under the transaction lock (or during construction).
        # Keep the same reader across startup, generation and recovery.
        if self._pipe_readers is None:
            self._pipe_readers = _PipeReaders()
            self._pipe_readers.start(self._out_fd)
        while True:
            _check_startup(self._startup_cancel)
            if getattr(self, "_aborted", False):
                raise self._pipe_error("b70_engine retired")
            timeout = None
            deadline = self._drain_deadline if self._drain_deadline is not None else self._reply_deadline
            if deadline is not None:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    raise TimeoutError("Engine drain timed out")
            if self._pipe_tail != b"":
                break
            if self._startup_cancel is not None:
                timeout = min(0.2, timeout) if timeout is not None else 0.2
            try:
                _, chunk = self._pipe_readers.chunks.get(timeout=timeout)
            except queue.Empty:
                if self._startup_cancel is not None:
                    continue
                raise TimeoutError("Engine drain timed out") from None
            _check_startup(self._startup_cancel)
            if getattr(self, "_aborted", False):
                raise self._pipe_error("b70_engine retired")
            if isinstance(chunk, Exception):
                raise self._pipe_error("b70_engine stdout read failed") from chunk
            self._pipe_tail = chunk
            break
        # EOF is sticky, including after a partial final startup line.
        if self._pipe_tail is None:
            return b""
        data, self._pipe_tail = self._pipe_tail[:size], self._pipe_tail[size:]
        return data

    def _read_direct_pipe(self, size: int) -> bytes:
        if getattr(self, "_aborted", False):
            raise self._pipe_error("b70_engine retired")
        # A signal is delivered to the main thread, even when a replica is
        # waiting for @@READY in a ThreadPoolExecutor thread.
        if self._startup_cancel is not None:
            while not self._wait_pipe(self._out_fd, selectors.EVENT_READ, 0.2):
                _check_startup(self._startup_cancel)
            _check_startup(self._startup_cancel)
        deadline = self._drain_deadline if self._drain_deadline is not None else self._reply_deadline
        try:
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0 or not self._wait_pipe(self._out_fd, selectors.EVENT_READ, left):
                    raise TimeoutError("Engine drain timed out")
            elif getattr(self, "_abort_r", None) is not None:
                while not self._wait_pipe(self._out_fd, selectors.EVENT_READ, None):
                    pass
        except TimeoutError:
            raise
        except OSError as exc:
            raise self._pipe_error("b70_engine stdout wait failed") from exc
        try:
            return os.read(self._out_fd, size)
        except OSError as exc:
            raise self._pipe_error("b70_engine stdout read failed") from exc

    def _read_pipe(self, size: int) -> bytes:
        # A process-free caller can supply synchronous reads until it needs a timed wait.
        timed = self._startup_cancel is not None or self._drain_deadline is not None
        # #565 / #568: the HTTP thread holds the only transaction lock even before
        # recovery. Time one complete reply, never the queue or the whole G.
        reply_budget = (self._reply_timeout_override
                        if self._reply_timeout_override is not None else self._stall_timeout)
        if reply_budget is not None and not timed and self._reply_deadline is None:
            self._reply_deadline = time.monotonic() + reply_budget
        try:
            if self._pipe_readers is not None or (_use_non_select_pipes() and (hasattr(self, "proc") or timed)):
                chunk = self._read_threaded_pipe(size)
            else:
                chunk = self._read_direct_pipe(size)
        except TimeoutError as exc:
            if self._drain_deadline is not None or self._reply_deadline is None:
                raise
            raise self._stalled("stdout reply", phase=self._reply_phase, command=self._reply_command,
                                timeout=reply_budget) from exc
        if b"\n" in chunk:
            self._reply_deadline = None
            if self._stall_timeout is None:  # else it has one slot and no scheduler, whose _wait_drained() reads this
                self._last_rx_line_at = time.monotonic()
        if not chunk:
            if self._drain_deadline is not None:
                raise EOFError("Engine terminated during drain")
            # Startup reports the exit code itself. Once ready, even a partial
            # final line (e.g. @@FED without a newline) is a lost reply. So it is
            # when a health check has cleared `ready` on a worker that broke.
            if getattr(self, "ready", False) or getattr(self, "broken", False):
                raise self._pipe_error("b70_engine stdout closed")
        return chunk

    def _readline_bytes(self) -> bytes:
        buf = self._rx_buf
        # Long native tokenizer replies put every ID on one line. Do not
        # rescan the prefix we already know has no newline after each read.
        scanned = 0
        while True:
            nl = buf.find(b"\n", scanned)
            if nl != -1:
                line = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return line
            chunk = self._read_pipe(65536)
            if not chunk:
                if buf:
                    line = bytes(buf)
                    buf.clear()
                    return line
                return b""
            scanned = len(buf)
            buf.extend(chunk)

    def _read_lines_batch(self) -> list[bytes]:
        """Read at least one newline-terminated line, draining all lines currently in the OS pipe."""
        buf = self._rx_buf
        scanned = 0
        while True:
            nl = buf.rfind(b"\n", scanned)
            if nl != -1:
                block = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return block.splitlines()
            chunk = self._read_pipe(4096)
            if not chunk:
                if buf:
                    rem = bytes(buf)
                    buf.clear()
                    return rem.splitlines()
                return []
            scanned = len(buf)
            buf.extend(chunk)

    def load_vocab_pieces(self) -> list[bytes]:
        with self.lock:
            self._write_all(b"V\n")
            hdr = self._readline_bytes().decode("ascii", errors="replace").strip().split()
            if not hdr or hdr[0] != "@@VOCAB":
                raise RuntimeError(f"b70_engine native vocab dump failed: {hdr!r}")
            n = int(hdr[1])
            pieces = []
            for tid in range(n):
                line = self._readline_bytes()
                # Blank lines encode empty special tokens. EOF is never a piece.
                if not line.endswith(b"\n"):
                    raise self._pipe_error(f"b70_engine native vocab truncated at piece {tid} of {n}")
                pieces.append(bytes.fromhex(line.decode("ascii")))
            return pieces

    def encode_text(self, text: str, parse_special: bool = True) -> list[int]:
        try:
            hx = text.encode("utf-8").hex()
        except UnicodeEncodeError as exc:
            raise ChatRequestError("Text contains invalid Unicode surrogates") from exc
        cmd = "E" if parse_special else "E0"
        command = f"{cmd} {hx}\n".encode("ascii")
        # Native tokenization shares R/F/G and W/WM stdin/stdout. Keep each
        # command and reply atomic, but prepare the wire and unpack IDs off-lock.
        reply = _exchange_line(self, command)
        parts = reply.split()
        if not parts or parts[0] != b"@@IDS":
            raise WorkerError(f"b70_engine native encode failed: {reply!r}")
        return [int(x) for x in parts[1:]]

    def encode_texts(self, items: list[tuple[str, bool]]) -> list[list[int]]:
        """Native E/E0 for several texts under one worker.lock hold (#130).

        Each command's reply is read before the next command is written, exactly like encode_text, so a long
        reply can never fill the stdout pipe while this side is still writing. All replies are read before any is
        parsed, so a rejected piece cannot leave a reply behind for the next request."""
        if not items:
            return []
        # Hex wires are prepared and replies parsed off-lock; only the pipe exchange is serialized.
        try:
            wires = [f"{'E' if special else 'E0'} {text.encode('utf-8').hex()}\n".encode("ascii")
                     for text, special in items]
        except UnicodeEncodeError as exc:
            raise ChatRequestError("Text contains invalid Unicode surrogates") from exc
        replies: list[bytes] = []
        with self.lock:
            for wire in wires:
                self._write_all(wire)
                replies.append(self._readline_bytes())
        out = []
        for reply in replies:
            if not reply.endswith(b"\n"):
                raise WorkerError(f"b70_engine native encode truncated: {reply!r}")
            parts = reply.split()
            if not parts or parts[0] != b"@@IDS":
                raise WorkerError(f"b70_engine native encode failed: {reply!r}")
            out.append([int(x) for x in parts[1:]])
        return out

    def encode_native_text_chat(
        self, messages: list[dict[str, Any]], thinking: bool, helper: Any = None, *, effort: str | None = None
    ) -> tuple[list[int], list[int]]:
        can_think = self.native_text_chat in NATIVE_THINKING_FAMILIES
        fields = ["TC", str(int(can_think and thinking))]
        if self.native_text_chat == "muse-glimmer" and effort is not None:
            if effort not in ("low", "medium", "high", "xhigh"):
                raise ChatRequestError("Invalid Muse reasoning effort")
            fields[1] = effort
        roles = ("system", "user", "assistant")
        if self.native_text_chat in ("minicpm5", "muse-glimmer"):
            roles += ("developer",)
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in roles:
                raise ChatRequestError("Native chat received an unsupported text turn role")
            role = message["role"]
            if message.get("tool_calls") or message.get("function_call") or message.get("tool_call_id"):
                raise ChatRequestError("Structured tool call history is not supported by the native text-only chat endpoint")
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        parts.append(part["text"])
                    else:
                        raise ChatRequestError("Native chat only supports text content")
                content = "".join(parts)
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise ChatRequestError("Native chat only supports text content")
            reasoning = message.get("reasoning_content")
            if can_think and role == "assistant" and reasoning:
                if not isinstance(reasoning, str):
                    raise ChatRequestError("reasoning_content must be text")
                if not content.startswith("<think>"):
                    content = "<think>" + reasoning + "</think>" + content
            try:
                encoded_content = content.encode("utf-8").hex()
            except UnicodeEncodeError as exc:
                raise ChatRequestError("Native chat text contains invalid Unicode surrogates") from exc
            fields.append(role + ":" + encoded_content)
        command = (" ".join(fields) + "\n").encode("ascii")
        if helper is not None and callable(getattr(helper, "encode_chat_wire", None)):
            via_helper = helper.encode_chat_wire(command)
            if via_helper is not None:
                return via_helper
        reply = _exchange_line(self, command)
        parts = reply.split()
        if len(parts) < 3 or parts[0] != b"@@CHAT":
            raise WorkerError(f"b70_engine native text chat encode failed: {reply!r}")
        stops = [] if parts[1] == b"-" else [int(t) for t in parts[1].split(b",")]
        return [int(t) for t in parts[2:]], stops

    def pc_command(self, verb: str, session_id: str = "") -> dict:
        """One PC exchange. The caller owns self.lock across the entire transaction."""
        if verb not in ("save", "load", "delete", "purge") or (verb == "purge" and session_id):
            raise ChatRequestError("Expected save, load, delete or purge")
        if self.broken:
            raise WorkerUnavailable("Checkpoint worker unavailable")
        args = [verb] if verb == "purge" else [verb, _session_id(session_id)]
        self._write_all(("PC " + " ".join(args) + "\n").encode("ascii"))
        reply = self._readline_bytes().strip()
        _check_request_error(reply)
        fields = reply.decode("utf-8", errors="replace").split()
        result = {"action": verb, "ok": True}
        if session_id:
            result["id"] = session_id
        try:
            if verb == "load" and len(fields) == 3 and fields[0] == "@@PCMISS":
                return {**result, "ok": False, "miss": fields[1], "ms": float(fields[2])}
            if fields[:1 + len(args)] == ["@@PCOK", *args]:
                for field in fields[1 + len(args):]:
                    key, value = field.split("=", 1)
                    if key in ("positions", "bytes", "evicted", "removed", "ms"):
                        result[key] = float(value) if key == "ms" else int(value)
                return result
        except ValueError as exc:
            raise WorkerError("Malformed checkpoint reply") from exc
        raise WorkerError(f"Checkpoint command failed: {reply.decode('utf-8', errors='replace')}")

    def supports_park(self) -> bool:
        proc = getattr(self, "proc", None)
        return bool(
            getattr(self, "_supports_park", False)
            and getattr(self, "ready", False)
            and not getattr(self, "broken", False)
            and not getattr(self, "_retired", False)
            and not getattr(self, "_parked", False)
            and proc is not None
            and proc.poll() is None
        )

    def _park_rpc(self, command: bytes, tag: bytes, nfields: int, timeout_s: float) -> tuple[int, float]:
        """One bounded PARK/UNPARK transaction under self.lock. All pipe I/O shares one deadline."""
        budget = _validated_park_timeout(timeout_s)
        deadline = time.monotonic() + budget
        label = command.strip().decode("ascii", errors="replace")
        if not self.lock.acquire(timeout=budget):
            raise TimeoutError(f"b70_engine {label} timed out waiting for worker lock")
        prev_drain = self._drain_deadline
        prev_reply = self._reply_deadline
        self._drain_deadline = deadline
        self._reply_deadline = None
        try:
            if tag == b"@@PARKOK":
                if self._parked:
                    raise RuntimeError("b70_engine PARK rejected: worker is already parked")
                if not self.ready or self.broken or self._retired:
                    raise RuntimeError("b70_engine PARK rejected: worker is not ready")
            elif not self._parked:
                raise RuntimeError("b70_engine UNPARK rejected: worker is not parked")
            elif self.broken or self._retired:
                raise RuntimeError("b70_engine UNPARK rejected: worker is not ready")
            if time.monotonic() >= deadline:
                # Nothing was written yet: the worker's pipe is still clean and in sync.
                raise TimeoutError(f"b70_engine {label} timed out before writing command")
            try:
                self._write_all(command)
                raw = self._readline_bytes()
                if not isinstance(raw, bytes) or not raw:
                    raise self._pipe_error(f"b70_engine {label} stdout closed")
                if not raw.endswith(b"\n"):
                    raise self._pipe_error(f"Unterminated {label} reply: {raw!r}")
                reply = raw[:-1]
                if reply.startswith(b"@@ERR"):
                    raise RuntimeError(f"b70_engine {label} failed: {reply.decode('utf-8', errors='replace')}")
                fields = reply.split(b" ")
                if any(not f for f in fields) or fields[0] != tag or len(fields) != nfields:
                    raise self._pipe_error(f"Malformed {label} reply: {reply!r}")
                try:
                    if tag == b"@@PARKOK":
                        if not fields[1].isdigit() or int(fields[1]) <= 0 or not _PARK_MS_RE.fullmatch(fields[2]):
                            raise ValueError("bad park numbers")
                        nbytes, ms = int(fields[1]), float(fields[2])
                    else:
                        if not _PARK_MS_RE.fullmatch(fields[1]):
                            raise ValueError("bad unpark ms")
                        nbytes, ms = 0, float(fields[1])
                    ok = math.isfinite(ms) and ms >= 0.0
                except (ValueError, OverflowError):
                    raise self._pipe_error(f"Malformed {label} numbers: {reply!r}") from None
                if not ok:
                    raise self._pipe_error(f"Malformed {label} values: {reply!r}")
                if not self.broken and not self._retired:
                    if tag == b"@@PARKOK":
                        self._parked = True
                        self.ready = False
                    else:
                        self._parked = False
                        self.ready = True
                return nbytes, ms
            except TimeoutError as exc:
                raise self._pipe_error(f"b70_engine {label} timed out: {exc}") from exc
            except EOFError as exc:
                raise self._pipe_error(f"b70_engine {label} closed stdout: {exc}") from exc
        finally:
            self._drain_deadline = prev_drain
            self._reply_deadline = prev_reply
            self.lock.release()

    def park(self, timeout_s: float = 30.0) -> tuple[int, float]:
        """Copy GPU weights into anonymous host RAM and release VRAM. Returns (bytes, ms)."""
        return self._park_rpc(b"PARK\n", b"@@PARKOK", 3, _validated_park_timeout(timeout_s))

    def unpark(self, timeout_s: float = 30.0) -> float:
        """Restore weights from anonymous host RAM without disk I/O. Returns elapsed ms."""
        _, ms = self._park_rpc(b"UNPARK\n", b"@@UNPARKOK", 2, _validated_park_timeout(timeout_s))
        return ms

    def reset(self) -> None:
        """Clear all sequences and restore unconstrained greedy decoding for wide slots.

        Always bounded, by the stall limit or, for a multi-slot worker, which has none, by the drain limit. A worker
        that does not answer in time is retired, and its lease can then end. The wait for the lock, the writes and the
        replies share one budget.
        """
        budget = self._drain_timeout if self._stall_timeout is None else self._stall_timeout
        deadline = time.monotonic() + budget
        if not self.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            self._retire_unresponsive()
            raise WorkerPipeError("b70_engine reset timed out: another command has no reply")
        try:
            if time.monotonic() >= deadline:
                self._retire_locked()
                raise WorkerPipeError("b70_engine reset timed out: no time left after another command")
            prev_deadline = self._drain_deadline
            self._drain_deadline = deadline
            try:
                self._reset_locked()
            except (TimeoutError, EOFError, WorkerPipeError) as exc:
                self._retire_locked()
                if isinstance(exc, WorkerPipeError):
                    raise
                raise WorkerPipeError(f"b70_engine reset got no reply ({type(exc).__name__})") from exc
            finally:
                self._drain_deadline = prev_deadline
        finally:
            self.lock.release()

    def _retire_unresponsive(self) -> None:
        """Retire without self.lock: its owner waits for a reply that does not come. Wake it, then end the engine.

        The worker is always retired when this returns. Its descriptors are closed too, except those that a stuck lock
        owner may still use: see _close_pipes().
        """
        self.broken = True
        self._signal_abort()
        for stop, sent in ((self.proc.terminate, "sigterm_sent"), (self.proc.kill, "sigkill_sent")):
            with suppress(OSError):
                stop()
                setattr(self, sent, True)
                setattr(self.proc, sent, True)
            if self.lock.acquire(timeout=self._retire_lock_wait):
                try:
                    self._retire_locked()
                finally:
                    self.lock.release()
                return
        # The owner of the lock is stuck outside the pipe, in a callback for example. It can no longer use the pipe:
        # everything that reads or writes looks at _aborted first.
        self._retired, self.ready = True, False
        with suppress(subprocess.TimeoutExpired, OSError):
            self.proc.wait(timeout=1)
        self._close_pipes(reaped=True, tx_timeout=1.0, lock_held=False)
        if self.lock.acquire(blocking=False):  # its owner has let go meanwhile
            try:
                self._retire_locked()
            finally:
                self.lock.release()

    def _reset_locked(self, deadline: float | None = None) -> None:
        """R plus the constraint resets. `deadline` is an absolute limit that can only shorten the current one."""
        prev_deadline = self._drain_deadline
        if deadline is not None:
            default_deadline = prev_deadline if prev_deadline is not None else time.monotonic() + self._drain_timeout
            self._drain_deadline = min(default_deadline, deadline)
        try:
            self._write_all(b"R\n")
            reply = self._readline_bytes().strip()
            if reply != b"@@OK":
                raise WorkerError(f"b70_engine reset failed: {reply!r}")
            self._set_json_locked(None)
            self._set_sampling_locked(None)
        finally:
            self._drain_deadline = prev_deadline

    def _set_json_locked(self, command: bytes | None) -> None:
        # R rewinds the JSON cursor but retains the compiled schema and its stop IDs.
        if command == self._json_command and self._json_active == (command is not None):
            return
        # A rejected change may have left the previous constraint installed. Do
        # not reuse its cached command or let text/wide decoding skip J reset.
        self._json_active, self._json_command = True, None
        self._write_all(command or b"J reset\n")
        reply = self._readline_bytes().strip()
        if reply != b"@@OK":
            if command is not None and reply.startswith(b"@@ERR"):
                raise ChatRequestError(reply.decode("utf-8", errors="replace"))
            raise WorkerError(f"b70_engine structured output configuration failed: {reply!r}")
        self._json_active, self._json_command = command is not None, command

    def _set_sampling_locked(self, command: bytes | None) -> None:
        if self.supports_sampling and (command is not None or self._sampling_active):
            # An error reply might have partially applied a change. Retry the reset
            # before any subsequent greedy request in that case.
            self._sampling_active = True
            self._write_all(command or b"S reset\n")
            reply = self._readline_bytes().strip()
            if reply != b"@@OK":
                _check_request_error(reply)
                raise WorkerError(f"b70_engine sampling configuration failed: {reply!r}")
            self._sampling_active = command is not None

    def _recover_request(self, *, f_pending: bool = False, g_pending: bool = False,
                         batch: list[bytes] | None = None, remaining_tokens: int = 0,
                         deadline: float | None = None) -> None:
        """Drain outstanding replies and reset a failed single-slot transaction under lock.

        `deadline` is an absolute limit from the caller. Nothing here may extend the drain past it."""
        def drain_deadline() -> float:
            fresh = time.monotonic() + self._drain_timeout
            return fresh if deadline is None else min(fresh, deadline)

        self._drain_deadline = drain_deadline()
        try:
            if f_pending and not self._readline_bytes():
                raise EOFError("Missing prefill reply")
            # A callback can fail in a batch that already includes the terminal line.
            while g_pending and not any(line.startswith((b"@@DONE", b"@@ERR")) for line in batch or ()):
                if time.monotonic() >= self._drain_deadline:
                    raise TimeoutError("Engine drain timed out")
                batch = self._read_lines_batch()
                if not batch:
                    raise EOFError("Missing generation reply")
                # G/G2 has no interrupt command. A healthy long generation
                # can outlast the drain interval after a client disconnect.
                # Only complete tokens within the request budget buy time.
                progress = sum(line.startswith(b"@@TOK ") and line[6:].isdigit() for line in batch)
                if 0 < progress <= remaining_tokens:
                    remaining_tokens -= progress
                    self._drain_deadline = drain_deadline()
            # The wide scheduler owns its own reset. For one slot, finish R
            # under the same lock and deadline, before even a queued E/TC.
            if getattr(self, "slots", 1) == 1:
                self._reset_locked()
                self.recovery_resets += 1
        except Exception as exc:
            # Preserve the original callback/request error. Never hand a partial reply to another client.
            print(f"[universal_server] ERROR engine drain failed ({type(exc).__name__}), worker needs restart",
                  file=sys.stderr, flush=True)
            self._retire_locked()
        finally:
            self._drain_deadline = None

    def hint_wide_prefill_end(self, slot: int, end: int) -> None:
        """Let the DFlash-2 graph skip prompt taps older than its attention window."""
        reply = _exchange_line(self, f"O wide_prefill_end_{slot} {end}\n".encode("ascii")).strip()
        if reply != b"@@OK":
            raise WorkerError(f"Unexpected wide prefill hint reply: {reply!r}")

    def wide_step(self, slot_pos_toks: list[tuple[int, int, int]]) -> list[int]:
        if not slot_pos_toks:
            return []
        tup_s = " ".join(f"{s}:{p}:{t}" for s, p, t in slot_pos_toks)
        reply = _exchange_line(self, f"W {len(slot_pos_toks)} {tup_s}\n".encode("ascii"))
        line = reply.decode("ascii", errors="replace").strip()
        if not line.startswith("@@WTOK"):
            raise WorkerError(f"Unexpected wide-batch reply: {line!r}")
        parts = line.split()[1:]
        if len(parts) < len(slot_pos_toks):
            raise WorkerError(f"Truncated wide-batch reply (expected {len(slot_pos_toks)} toks): {line!r}")
        # Trailing field is elapsed ms
        return [int(x) for x in parts[: len(slot_pos_toks)]]

    def wide_step_masked(self, entries: list[tuple[int, int, int, int]]) -> list[int]:
        """WN (Wave-14A #128 arm A): slot:pos:tok:need rows; a row with need 0 may come back as -1."""
        if not entries:
            return []
        args = " ".join(f"{slot}:{pos}:{tok}:{int(bool(need))}" for slot, pos, tok, need in entries)
        reply = _exchange_line(self, f"WN {len(entries)} {args}\n".encode("ascii"))
        line = reply.decode("ascii", errors="replace").strip()
        fields = line.split()
        if len(fields) != 3 or fields[0] != "@@WOK":
            raise WorkerError(f"Unexpected masked wide-batch reply: {line!r}")
        try:
            float(fields[2])  # elapsed milliseconds
            tokens = [int(t) for t in fields[1].split(",")]
        except ValueError as exc:
            raise WorkerError(f"Malformed masked wide-batch reply: {line!r}") from exc
        if len(tokens) != len(entries) or any(
                tok < -1 or (need and tok < 0) for tok, (_, _, _, need) in zip(tokens, entries)):
            raise WorkerError(f"Invalid masked wide-batch reply: {line!r}")
        return tokens

    def wide_chunk_step(self, slot: int, pos0: int, tokens: list[int], need: bool, future_tokens: int = 0) -> int:
        """WC (Wave-14A #128 arm B): contiguous prompt rows [pos0, pos0 + n) of one slot; -1 unless need.

        future_tokens (#641): prompt rows this slot still gets by WC. Sent only to an engine with wide_cone=1."""
        if not tokens:
            raise ValueError("WC needs at least one token")
        toks = ",".join(str(int(t)) for t in tokens)
        cone = self.capabilities.get("wide_cone") == "1"
        future = f" {max(0, int(future_tokens))}" if cone else ""
        reply = _exchange_line(self, f"WC {slot} {pos0} {int(bool(need))} {toks}{future}\n".encode("ascii"))
        line = reply.decode("ascii", errors="replace").strip()
        fields = line.split()
        if len(fields) != 3 or fields[0] != "@@WCOK":
            raise WorkerError(f"Unexpected slot-chunk reply: {line!r}")
        try:
            next_tok = int(fields[1])
            float(fields[2])  # elapsed milliseconds
        except ValueError as exc:
            raise WorkerError(f"Malformed slot-chunk reply: {line!r}") from exc
        if next_tok < -1 or (need and next_tok < 0):
            raise WorkerError(f"Invalid slot-chunk reply: {line!r}")
        return next_tok

    def wide_restore_prefix(self, slot: int, tokens: list[int], lcp_hint: int = 0) -> tuple[int, int]:
        """WR (Wave-25C): restore a wide slot's longest cached prefix and arm LCP checkpointing."""
        if len(tokens) < 2:
            raise ValueError("WR needs at least two tokens")
        toks = ",".join(str(int(t)) for t in tokens)
        hint = max(0, int(lcp_hint))
        reply = _exchange_line(self, f"WR {slot} {hint} {toks}\n".encode("ascii"))
        line = reply.decode("ascii", errors="replace").strip()
        fields = line.split()
        if len(fields) != 4 or fields[0] != "@@WROK":
            raise WorkerError(f"Unexpected wide-restore reply: {line!r}")
        try:
            restored = int(fields[1])
            lcp_target = int(fields[2])
            elapsed_ms = float(fields[3])
        except ValueError as exc:
            raise WorkerError(f"Malformed wide-restore reply: {line!r}") from exc
        if (not math.isfinite(elapsed_ms) or elapsed_ms < 0.0
                or restored < 0 or restored >= len(tokens)
                or lcp_target < 0 or lcp_target >= len(tokens)
                or (lcp_target > 0 and lcp_target <= restored)):
            raise WorkerError(f"Invalid wide-restore reply: {line!r}")
        return restored, lcp_target

    def wide_set_sampling(self, slot: int, sampling: bytes | None) -> None:
        """WS (Wave-P1B): sampling of one wide slot, from an `S ...` command line or None for greedy, until its next WS or R."""
        if sampling is None:
            command = f"WS {slot} reset\n".encode("ascii")
        elif (isinstance(sampling, bytes)
              and sampling.startswith(b"S ")
              and len(sampling) > 3
              and sampling.endswith(b"\n")
              and sampling.count(b"\n") == 1
              and b"\r" not in sampling
              and bool(sampling[2:-1].strip())):
            command = f"WS {slot} ".encode("ascii") + sampling[2:]
        else:
            raise ChatRequestError("WS needs exactly one newline-terminated S <nonempty-params> line")
        reply = _exchange_line(self, command).strip()
        if reply != b"@@OK":
            _check_request_error(reply)
            raise WorkerError(f"Unexpected slot-sampling reply: {reply!r}")

    def fork_slot_kv(self, src_slot: int, n_pos: int, dst_slots: list[int]) -> float:
        """FK: copy KV [0, n_pos) of src_slot into each destination wide slot. Returns engine ms."""
        if type(src_slot) is not int or src_slot < 0:
            raise ValueError("src_slot must be a non-negative integer")
        if type(n_pos) is not int or n_pos < 1:
            raise ValueError("n_pos must be a positive integer")
        if not isinstance(dst_slots, (list, tuple)) or not 1 <= len(dst_slots) <= 16:
            raise ValueError("dst_slots must contain 1..16 destination slots")
        dst_list = list(dst_slots)
        if any(type(d) is not int or d < 0 for d in dst_list):
            raise ValueError("destination slots must be non-negative integers")
        slots = getattr(self, "slots", 0) or 0
        if slots > 0 and (src_slot >= slots or any(d >= slots for d in dst_list)):
            raise ValueError("src_slot and destination slots must be within worker slot bounds")
        ctx = getattr(self, "ctx", 0) or 0
        if ctx > 0 and n_pos > ctx:
            raise ValueError("n_pos must not exceed worker context length")
        if any(d == src_slot for d in dst_list):
            raise ValueError("destination slots must differ from src_slot")
        if len(set(dst_list)) != len(dst_list):
            raise ValueError("destination slots must be unique")
        dst_csv = ",".join(str(d) for d in dst_list)
        try:
            reply = _exchange_line(self, f"FK {src_slot} {n_pos} {dst_csv}\n".encode("ascii")).strip()
        except ChatRequestError as exc:
            raise WorkerError(str(exc)) from exc
        fields = reply.split()
        if len(fields) != 4 or fields[0] != b"@@FKOK":
            raise WorkerError(f"Unexpected fork-KV reply: {reply!r}")
        if not fields[1].isdigit() or not fields[2].isdigit():
            raise WorkerError(f"Malformed fork-KV reply: {reply!r}")
        try:
            n_dst = int(fields[1])
            n_pos_out = int(fields[2])
            elapsed_ms = float(fields[3])
        except ValueError as exc:
            raise WorkerError(f"Malformed fork-KV reply: {reply!r}") from exc
        if n_dst != len(dst_list) or n_pos_out != n_pos or not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
            raise WorkerError(f"Invalid fork-KV reply: {reply!r}")
        return elapsed_ms

    def wide_mtp_step(self, entries: list[tuple[int, int, int, int]]) -> list[list[int]]:
        if not entries:
            return []
        args = " ".join(f"{slot}:{pos}:{tok}:{cap}" for slot, pos, tok, cap in entries)
        reply = _exchange_line(self, f"WM {len(entries)} {args}\n".encode("ascii"))
        line = reply.decode("ascii", errors="replace").strip()
        if line in ("@@ERR no_wide_mtp", "@@ERR unknown_cmd"):
            self.wide_mtp = False
            raise WideMtpUnavailable(line)
        fields = line.split()
        if len(fields) != len(entries) + 2 or fields[0] != "@@WMTOK":
            raise WorkerError(f"Unexpected wide MTP reply: {line!r}")
        try:
            float(fields[-1])  # elapsed milliseconds
            rows = [[int(t) for t in field.split(",")] for field in fields[1:-1]]
        except ValueError as exc:
            raise WorkerError(f"Malformed wide MTP reply: {line!r}") from exc
        if any(len(row) > cap or min(row) < 0 for row, (_, _, _, cap) in zip(rows, entries)):
            raise WorkerError(f"Invalid wide MTP token row: {line!r}")
        return rows

    def generate_with_reason(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Callable[[int], None],
        on_flush: Callable[[], None] | None = None,
        on_prefill: Callable[[int | None], None] | None = None,
        sampling: bytes | None = None,
        json_cmd: bytes | None = None,
        cancel_event: threading.Event | None = None,
        session_id: str = "",
        *,
        on_tx_id: Callable[[int], None] | None = None,
        prepare_prompt_locked: Callable[[list[int]], list[int]] | None = None,
    ) -> tuple[int, str]:
        """on_tx_id gets the ID that send_cancel() takes. A worker without engine cancellation never calls it."""
        if not 0 <= max_tokens <= _MAX_GENERATION_TOKENS:
            raise ChatRequestError(f"max_tokens must be between 0 and {_MAX_GENERATION_TOKENS}")
        room = _generation_room(self, len(prompt_ids))
        if room is not None:
            max_tokens = min(max_tokens, room)
        if max_tokens == 0 and json_cmd is None:
            return 0, "length"
        if not prompt_ids:
            prompt_ids = [0]
        stop_s = " ".join(str(s) for s in stop_ids)
        if json_cmd is not None:
            if not self.supports_json_schema:
                raise ChatRequestError("JSON constrained decoding is not supported by this worker (json_schema=0)")
            # Use the final G/G2 list, including any scheduler deduplication.
            if stop_s:
                json_cmd += b" stops=" + stop_s.replace(" ", ",").encode("ascii")
            json_cmd += b"\n"
        if getattr(self, "supports_cancel", False):
            return self._generate_cancellable(
                prompt_ids, max_tokens, stop_s, on_token, on_flush, on_prefill,
                sampling=sampling, json_cmd=json_cmd, cancel_event=cancel_event,
                session_id=session_id, on_tx_id=on_tx_id,
                prepare_prompt_locked=prepare_prompt_locked,
            )
        # Pipeline R + F + G in ONE single pipe write (zero intermediate IPC round-trips before TTFT!).
        # Build req_wire before acquiring self.lock so prompt serialization never holds the engine lock
        # unless prepare_prompt_locked re-registers an evicted video frame under self.lock.
        req_wire = (
            "R\nF "
            + " ".join(str(t) for t in prompt_ids)
            + f"\n{'G2' if self.has_g2 else 'G'} {max_tokens}"
            + (f" {stop_s}" if stop_s else "")
            + "\n"
        ).encode("ascii")
        # The engine has one untagged reply stream. Keep this entire R/F/G
        # transaction together through DONE so another request's E, TC, or I/IS
        # cannot interleave before F consumes registered picture rows.
        with self.lock:
            # Native tokenization and earlier generations can outlive the
            # waiting client. Check once before committing any R/F/G bytes.
            if isinstance(cancel_event, _StreamCancel):
                cancel_event.poll_client()
            if cancel_event is not None and cancel_event.is_set():
                raise concurrent.futures.CancelledError()
            if self.broken:
                raise WorkerPipeError("Engine pipe lost synchronization, restart the worker")
            if prepare_prompt_locked is not None:
                new_prompt_ids = prepare_prompt_locked(prompt_ids)
                if not new_prompt_ids:
                    new_prompt_ids = [0]
                if new_prompt_ids != prompt_ids:
                    prompt_ids = new_prompt_ids
                    room = _generation_room(self, len(prompt_ids))
                    if room is not None:
                        max_tokens = min(max_tokens, room)
                    if max_tokens == 0 and json_cmd is None:
                        return 0, "length"
                    req_wire = (
                        "R\nF "
                        + " ".join(str(t) for t in prompt_ids)
                        + f"\n{'G2' if self.has_g2 else 'G'} {max_tokens}"
                        + (f" {stop_s}" if stop_s else "")
                        + "\n"
                    ).encode("ascii")
            # Acknowledge engine-wide changes after R and before submitting F/G.
            configure = (bool(session_id) or json_cmd is not None or self._json_active or
                         (self.supports_sampling and (sampling is not None or self._sampling_active)))
            self._write_all(b"R\n" if configure else req_wire)
            ok = self._readline_bytes().decode("ascii", errors="replace").strip()
            if ok != "@@OK":
                self._recover_request(f_pending=not configure, g_pending=not configure)
                raise WorkerError(f"b70_engine reset failed: {ok!r}")
            if configure:
                try:
                    self._set_json_locked(json_cmd)
                    if max_tokens == 0:
                        return 0, "length"  # Validate the schema even for a zero-token request.
                    self._set_sampling_locked(sampling)
                    if session_id:
                        # R and J both disarm a staged file. Only F can confirm reuse.
                        self.pc_command("load", session_id)
                except Exception:
                    if not self.broken:
                        self._recover_request()
                    raise
                self._write_all(req_wire[2:])
            self._reply_timeout_override = self._effective_prefill_stall_timeout()
            self._reply_phase = "prefill"
            self._reply_command = "F"
            try:
                fed = self._readline_bytes().strip()
            finally:
                self._reply_timeout_override = None
                self._reply_phase = ""
                self._reply_command = ""
            if not fed.startswith(b"@@FED"):
                self._recover_request(g_pending=True)
                _check_request_error(fed)
                raise WorkerError(f"Unexpected prefill reply: {fed!r}")

            gen_n = 0
            first_id = None
            saw_eos = False
            context_limit = False
            json_incomplete = False
            done = False
            lines = []
            try:
                if on_prefill is not None:
                    on_prefill(fed_cached_tokens(fed.decode("ascii", errors="replace"), len(prompt_ids)))
                self._reply_phase = "decode"
                self._reply_command = "G2" if self.has_g2 else "G"
                while not done:
                    if cancel_event is not None and cancel_event.is_set():
                        raise concurrent.futures.CancelledError()
                    lines = self._read_lines_batch()
                    if not lines:
                        raise self._pipe_error("b70_engine stdout closed during generation")
                    if cancel_event is not None and cancel_event.is_set():
                        raise concurrent.futures.CancelledError()
                    batch_emitted = False
                    for raw in lines:
                        if raw.startswith(b"@@TOK "):
                            tid = int(raw[6:])
                            if not gen_n:
                                first_id = tid
                            gen_n += 1
                            on_token(tid)
                            batch_emitted = True
                        elif raw.startswith(b"@@EOS"):
                            saw_eos = True
                        elif raw.startswith(b"@@DONE"):
                            fields = raw.split()
                            if isinstance(on_prefill, _PrefillObserver):
                                on_prefill.receipt = fed, first_id, fields
                            context_limit = self.has_g2 and b"reason=context" in fields
                            json_incomplete = json_cmd is not None and b"json_complete=0" in fields
                            done = True
                            break
                        elif raw.startswith(b"@@ERR"):
                            _check_request_error(raw)
                            raise WorkerError(raw.decode("utf-8", errors="replace"))
                    if batch_emitted and on_flush is not None:
                        on_flush()
                if session_id:
                    try:
                        if cancel_event is None or not cancel_event.is_set():
                            self.pc_command("save", session_id)
                    except ChatRequestError:
                        # 1-token turns (cur_pos < 2), entries > --prefix-cache-max-bytes, or runtime
                        # mode blocks skip opportunistic session caching without failing the reply.
                        pass
                    finally:
                        self._reset_locked()
            except BaseException:
                if not self.broken:
                    self._recover_request(g_pending=True, batch=lines, remaining_tokens=max_tokens - gen_n)
                raise
            finally:
                self._reply_phase = ""
                self._reply_command = ""
            if session_id and cancel_event is not None and cancel_event.is_set():
                raise concurrent.futures.CancelledError()
            truncated = json_incomplete or (not saw_eos and (context_limit or gen_n >= max_tokens))
            return gen_n, "length" if truncated else "stop"

    @staticmethod
    def _cancel_requested(cancel_event: threading.Event | None) -> bool:
        if cancel_event is None:
            return False
        if isinstance(cancel_event, _StreamCancel):
            cancel_event.poll_client()
        return cancel_event.is_set()

    def _generate_cancellable(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_s: str,
        on_token: Callable[[int], None],
        on_flush: Callable[[], None] | None,
        on_prefill: Callable[[int | None], None] | None,
        *,
        sampling: bytes | None,
        json_cmd: bytes | None,
        cancel_event: threading.Event | None,
        session_id: str,
        on_tx_id: Callable[[int], None] | None = None,
        prepare_prompt_locked: Callable[[list[int]], list[int]] | None = None,
    ) -> tuple[int, str]:
        """Unpipelined KP -> G2 transaction with engine X cancellation and live VRAM prefix retention."""
        cancel_drain_budget = min(self._drain_timeout, _CANCEL_DRAIN_CAP_S)
        poll_interval = _CANCEL_POLL_INTERVAL_S
        with self.lock:
            prev_deadline = self._drain_deadline
            with self._get_tx_lock():
                idle_write_failed = self._cancel_write_failed
            if idle_write_failed:
                # An X sent between requests failed, so the state of the pipe is unknown.
                self._retire_locked()
                raise WorkerPipeError("prior idle cancel write failed; worker retired")
            if self.broken:
                raise WorkerPipeError("Engine pipe lost synchronization, restart the worker")
            if self._cancel_requested(cancel_event):
                raise concurrent.futures.CancelledError()
            if prepare_prompt_locked is not None:
                # Runs atomically under self.lock BEFORE arming active_tx or writing R/KP,
                # so no concurrent I/IS can evict picture rows and no external X can collide with re-registration.
                prompt_ids = prepare_prompt_locked(prompt_ids)
                if not prompt_ids:
                    prompt_ids = [0]
                room = _generation_room(self, len(prompt_ids))
                if room is not None:
                    max_tokens = min(max_tokens, room)
                if max_tokens == 0 and json_cmd is None:
                    return 0, "length"
            with self._get_tx_lock():
                idle_write_failed = self._cancel_write_failed
                if not idle_write_failed:
                    self._tx_seq += 1
                    tx_id = self._active_tx = self._tx_seq
                    self._cancel_sent = False
            if idle_write_failed:
                self._retire_locked()
                raise WorkerPipeError("prior idle cancel write failed; worker retired")
            pc_staged = False
            x_sent = False
            cancel_deadline: float | None = None
            callback_error: BaseException | None = None

            def start_local_cancel() -> bool:
                """Mark cancel started once, computing one absolute drain deadline (never reset)."""
                nonlocal x_sent, cancel_deadline
                if not x_sent:
                    x_sent = True
                    cancel_deadline = time.monotonic() + cancel_drain_budget
                return True

            def cancelled_exit() -> BaseException:
                """The caller's own callback error wins over the cancellation it caused."""
                if callback_error is not None:
                    return _ClientCallbackError(callback_error)
                return concurrent.futures.CancelledError()

            def check_cancel_write() -> None:
                """A failed X write (ours or an external one) leaves the pipe unusable: retire under self.lock."""
                if self._cancel_write_failed_flag():
                    self._retire_locked()
                    raise cancelled_exit()

            def callbacks_stopped() -> bool:
                """No client callback may start once the request is cancelled, even within one batch."""
                return (x_sent or callback_error is not None
                        or (cancel_event is not None and cancel_event.is_set())
                        or self._cancel_sent_flag() or self._cancel_write_failed_flag())

            def cancel_before_kp() -> BaseException:
                """A PC load staged after R stays armed until F/KP or R disarms it, so a cancel must send R."""
                if pc_staged:
                    start_local_cancel()
                    try:
                        self._reset_locked(deadline=cancel_deadline)
                    except Exception as exc:
                        print(f"[universal_server] ERROR reset after cancel failed ({type(exc).__name__}), "
                              "worker needs restart", file=sys.stderr, flush=True)
                        self._retire_locked()
                return concurrent.futures.CancelledError()

            def fail_protocol(kind: str, raw: bytes) -> WorkerPipeError:
                self._retire_locked()
                return self._pipe_error(f"malformed b70_engine {kind} reply: {raw!r}")

            try:
                if self.broken:
                    raise WorkerPipeError("Engine pipe lost synchronization, restart the worker")
                if on_tx_id is not None:
                    # Not under _tx_lock: the callback may take locks whose owners are in send_cancel().
                    try:
                        on_tx_id(tx_id)
                    except BaseException as exc:
                        raise _ClientCallbackError(exc) from None
                if self._cancel_requested(cancel_event):
                    raise concurrent.futures.CancelledError()
                configure = (bool(session_id) or json_cmd is not None or self._json_active or
                             (self.supports_sampling and (sampling is not None or self._sampling_active)))
                if configure:
                    self._write_all(b"R\n")
                    ok = self._readline_bytes().decode("ascii", errors="replace").strip()
                    if ok != "@@OK":
                        self._recover_request()
                        raise WorkerError(f"b70_engine reset failed: {ok!r}")
                    try:
                        self._set_json_locked(json_cmd)
                        if max_tokens == 0:
                            return 0, "length"
                        self._set_sampling_locked(sampling)
                        if session_id:
                            loaded = self.pc_command("load", session_id)
                            pc_staged = bool(loaded.get("ok", True))
                    except Exception:
                        if not self.broken:
                            self._recover_request()
                        raise
                check_cancel_write()
                if self._cancel_requested(cancel_event) or self._cancel_sent_flag():
                    raise cancel_before_kp()

                # Plain requests never send R here: KP reuses the live VRAM prefix (or the engine
                # resets / host-cache-restores internally). Never pipeline G2 with KP. Check the
                # cancel latch atomically with the KP write so external X cannot slip in between.
                kp_wire = ("KP " + " ".join(str(t) for t in prompt_ids) + "\n").encode("ascii")
                with self._get_tx_lock():
                    check_cancel_write()
                    if self._cancel_sent:
                        raise cancel_before_kp()
                    self._write_all_guarded(kp_wire)
                pc_staged = False  # KP consumes/drops any staged checkpoint regardless of outcome

                fed: bytes | None = None
                last_progress = time.monotonic()
                while True:
                    check_cancel_write()
                    if not x_sent and (self._cancel_sent_flag() or self._cancel_requested(cancel_event)):
                        if self._send_cancel_tx() or self._cancel_sent_flag():
                            start_local_cancel()
                        else:
                            self._retire_locked()
                            raise concurrent.futures.CancelledError()
                    if x_sent and cancel_deadline is not None and time.monotonic() >= cancel_deadline:
                        self._retire_locked()
                        raise concurrent.futures.CancelledError()
                    self._drain_deadline = (cancel_deadline if x_sent and cancel_deadline is not None
                                            else time.monotonic() + poll_interval)
                    try:
                        line = self._readline_bytes()
                    except TimeoutError:
                        if x_sent:
                            continue
                        prefill_budget = self._effective_prefill_stall_timeout()
                        if prefill_budget is not None and time.monotonic() - last_progress >= prefill_budget:
                            raise self._stalled("stdout reply", phase="prefill", command="KP", timeout=prefill_budget)
                        continue
                    except EOFError:
                        self._retire_locked()
                        raise self._pipe_error("b70_engine stdout closed during prefill") from None
                    finally:
                        self._drain_deadline = prev_deadline
                    if not line or not line.endswith(b"\n"):
                        self._retire_locked()
                        raise self._pipe_error("b70_engine stdout closed during prefill")
                    last_progress = time.monotonic()
                    stripped = line.strip()
                    if stripped.startswith(b"@@FED"):
                        if not _FED_FRAME.fullmatch(stripped):
                            raise fail_protocol("prefill", stripped)
                        fed = stripped
                        break
                    if stripped.startswith(b"@@ERR"):
                        # @@ERR is terminal for KP regardless of x_sent. Reset only when sequence
                        # state requires it; pipe framing is synced once the error line is consumed.
                        check_cancel_write()
                        if self._cancel_sent_flag() or self._cancel_requested(cancel_event):
                            start_local_cancel()
                        if _reply_needs_reset(stripped) and not self.broken:
                            # A cancelled request keeps its one deadline through the reset.
                            self._recover_request(deadline=cancel_deadline)
                        if x_sent or self._cancel_sent_flag() or self._cancel_requested(cancel_event):
                            raise concurrent.futures.CancelledError()
                        _check_request_error(stripped)
                        raise WorkerError(stripped.decode("utf-8", errors="replace"))

                assert fed is not None
                fed_fields = fed.split()
                cancel_requested = self._cancel_requested(cancel_event)   # polls the client socket
                check_cancel_write()
                cached_tokens = (
                    fed_cached_tokens(fed.decode("ascii", errors="replace"), len(prompt_ids))
                    if on_prefill is not None else None
                )
                if cancel_requested or b"cancelled=1" in fed_fields or callbacks_stopped():
                    # @@FED is KP's terminal line; G2 was never sent, so the pipe is synced and
                    # the evaluated prefix stays live in VRAM. Never send R here.
                    raise concurrent.futures.CancelledError()
                if on_prefill is not None:
                    try:
                        on_prefill(cached_tokens)
                    except BaseException as exc:
                        raise _ClientCallbackError(exc) from None
                if self._cancel_requested(cancel_event):
                    # Client went away after KP completed but before G2: engine is idle and pipe is synced.
                    raise concurrent.futures.CancelledError()

                g_wire = (
                    f"{'G2' if self.has_g2 else 'G'} {max_tokens}"
                    + (f" {stop_s}" if stop_s else "")
                    + "\n"
                ).encode("ascii")
                # Linearize external X vs G2 under _tx_lock: either X lands before G2 (and we skip
                # G2, leaving the idle pipe synced) or X lands after G2 and cancels that G2.
                with self._get_tx_lock():
                    check_cancel_write()
                    if self._cancel_sent:
                        raise concurrent.futures.CancelledError()
                    self._write_all_guarded(g_wire)

                gen_n = 0
                first_id = None
                saw_eos = False
                context_limit = False
                json_incomplete = False
                cancelled_reason = False
                done = False

                last_progress = time.monotonic()
                while not done:
                    if not x_sent:
                        check_cancel_write()
                        latched = self._cancel_sent_flag()
                        want_cancel = (callback_error is not None or latched
                                       or self._cancel_requested(cancel_event))
                        if want_cancel:
                            if latched:
                                start_local_cancel()
                            elif b"@@DONE" in self._rx_buf and callback_error is None:
                                # @@DONE already buffered; no idle X needed, drain local tail.
                                start_local_cancel()
                            elif self._send_cancel_tx():
                                start_local_cancel()
                            else:
                                self._retire_locked()
                                raise cancelled_exit()
                    if x_sent and cancel_deadline is not None and time.monotonic() >= cancel_deadline:
                        self._retire_locked()
                        raise cancelled_exit()
                    self._drain_deadline = (cancel_deadline if x_sent and cancel_deadline is not None
                                            else time.monotonic() + poll_interval)
                    try:
                        lines = self._read_lines_batch()
                    except TimeoutError:
                        if x_sent:
                            continue
                        if self._stall_timeout is not None and time.monotonic() - last_progress >= self._stall_timeout:
                            raise self._stalled("stdout reply", phase="decode",
                                                command="G2" if self.has_g2 else "G", timeout=self._stall_timeout)
                        continue
                    except EOFError:
                        self._retire_locked()
                        raise self._pipe_error("b70_engine stdout closed during generation") from None
                    finally:
                        self._drain_deadline = prev_deadline
                    last_progress = time.monotonic()
                    if not lines:
                        self._retire_locked()
                        raise self._pipe_error("b70_engine stdout closed during generation")
                    batch_emitted = False
                    for raw in lines:
                        if raw.startswith(b"@@TOK"):
                            # isdigit() also refuses a sign, so an ID is never negative. IDs are int32.
                            if not (raw.startswith(b"@@TOK ") and raw[6:].isdigit() and len(raw) <= 16
                                    and int(raw[6:]) <= _MAX_TOKEN_ID):
                                raise fail_protocol("token", raw)
                            tid = int(raw[6:])
                            # Nothing may come between this check and the callback.
                            if callbacks_stopped():
                                continue
                            try:
                                on_token(tid)
                            except BaseException as exc:
                                callback_error = exc
                            else:
                                batch_emitted = True
                            if not gen_n:
                                first_id = tid
                            gen_n += 1
                        elif raw.startswith(b"@@EOS"):
                            if not x_sent and callback_error is None:
                                saw_eos = True
                        elif raw.startswith(b"@@DONE"):
                            if not _DONE_FRAME.fullmatch(raw):
                                raise fail_protocol("completion", raw)
                            fields = raw.split()
                            if b"reason=cancelled" in fields:
                                cancelled_reason = True
                            if isinstance(on_prefill, _PrefillObserver):
                                on_prefill.receipt = fed, first_id, fields
                            context_limit = self.has_g2 and b"reason=context" in fields
                            json_incomplete = json_cmd is not None and b"json_complete=0" in fields
                            done = True
                            break
                        elif raw.startswith(b"@@ERR"):
                            check_cancel_write()
                            if (callback_error is not None or self._cancel_sent_flag()
                                    or self._cancel_requested(cancel_event)):
                                start_local_cancel()
                            if _reply_needs_reset(raw) and not self.broken:
                                self._recover_request(deadline=cancel_deadline)
                            if callback_error is not None:
                                raise _ClientCallbackError(callback_error)
                            if x_sent or self._cancel_sent_flag() or self._cancel_requested(cancel_event):
                                raise concurrent.futures.CancelledError()
                            _check_request_error(raw)
                            raise WorkerError(raw.decode("utf-8", errors="replace"))
                    if batch_emitted and on_flush is not None and not callbacks_stopped():
                        try:
                            on_flush()
                        except BaseException as exc:
                            callback_error = exc

                check_cancel_write()
                # Every exit below consumed @@DONE, so the pipe is synced and KV stays live.
                if callback_error is not None:
                    raise _ClientCallbackError(callback_error)
                if cancelled_reason or x_sent or self._cancel_sent_flag() or self._cancel_requested(cancel_event):
                    raise concurrent.futures.CancelledError()
                if session_id:
                    try:
                        self.pc_command("save", session_id)
                    except ChatRequestError:
                        pass
                    finally:
                        self._reset_locked()
                    check_cancel_write()
                truncated = json_incomplete or (not saw_eos and (context_limit or gen_n >= max_tokens))
                return gen_n, "length" if truncated else "stop"
            except _ClientCallbackError as exc:
                raise exc.error from None
            except (WorkerPipeError, OSError):
                # _pipe_error() already set `broken`; the process and its descriptors still need closing.
                self._retire_locked()
                raise
            finally:
                self._drain_deadline = prev_deadline
                with self._get_tx_lock():
                    write_failed = self._cancel_write_failed
                    self._active_tx = None
                    self._cancel_sent = False
                    self._cancel_write_failed = False
                if write_failed:
                    # An external X write failed after the last check above, on whichever path led here.
                    self._retire_locked()

    def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Callable[[int], None],
    ) -> int:
        gen_n, _ = self.generate_with_reason(prompt_ids, max_tokens, stop_ids, on_token)
        return gen_n

    def close(self) -> None:
        # The pipe is untagged. Let the current transaction consume DONE before
        # sending Q, and prevent queued callers from using recycled descriptors.
        with self.lock:
            # A failed drain may have closed the pipes even if wait timed out.
            abort = self.broken
            self.ready, self.broken = False, True
            self._close_locked(abort=abort)

    def _close_locked(self, *, abort: bool = False) -> None:
        try:
            if self.proc.poll() is None:
                cancelled = (self._pipe_readers is not None and self._startup_cancel is not None
                             and self._startup_cancel.is_set())
                if not (abort or cancelled):
                    try:
                        quit_timeout = max(5.0, float(os.environ.get("B70_WORKER_QUIT_TIMEOUT") or 20.0))
                        quit_write_budget = (
                            min(quit_timeout, self._stall_timeout)
                            if self._stall_timeout is not None
                            else quit_timeout
                        )
                        self._quit_write_deadline = time.monotonic() + quit_write_budget
                        try:
                            self._write_all(b"Q\n")
                        finally:
                            self._quit_write_deadline = None
                        # Signal EOF right after Q\n so the worker drains GPU queues and exits cleanly
                        # without waiting on an open stdin pipe before SIGTERM fallback.
                        tx_lock = self._get_tx_lock()
                        if tx_lock.acquire(timeout=self._tx_close_wait):
                            try:
                                self._stdin_closed = True
                                if self._pipe_writer is not None:
                                    self._pipe_writer.close()
                                self._close_stdin()
                            finally:
                                tx_lock.release()
                        self.proc.wait(timeout=quit_timeout)
                        return
                    except Exception:
                        pass
                self.proc.terminate()
                self.sigterm_sent = self.proc.sigterm_sent = True
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.sigkill_sent = self.proc.sigkill_sent = True
                    self.proc.wait(timeout=3)
        finally:
            _close_worker_shm_ring(self, send_close=False)
            # A failed terminate/wait can leave the child running and a reader blocked in os.read. Joining it
            # would hold the transaction lock forever, and closing stdout would break the pipe under a live child.
            # A later close() finishes the job once the child is reaped.
            self._close_pipes(reaped=self.proc.returncode is not None or self.proc.poll() is not None,
                              tx_timeout=self._tx_close_wait)

    def _close_pipes(self, *, reaped: bool, tx_timeout: float = -1, lock_held: bool = True) -> None:
        """Close what no other thread can be using. The rest is left to the lock owners, or to a later close().

        Without _tx_lock in time, its owner closes stdin in _release_tx(). Without self.lock (`lock_held` is false),
        its owner may be reading stdout or waiting on the abort pipe.
        """
        # Serialize descriptor closure with send_cancel(); flag closed BEFORE closing stdin.
        tx_lock = self._get_tx_lock()
        serialized = tx_lock.acquire(timeout=tx_timeout)
        try:
            self._stdin_closed = True
            if self._pipe_writer is not None:
                self._pipe_writer.close()
            if serialized:
                self._close_stdin()
            else:
                self._close_stdin_deferred = True
        finally:
            if serialized:
                tx_lock.release()
        if not serialized and tx_lock.acquire(blocking=False):  # released before its owner could see the flag
            self._release_tx(tx_lock)
        if self._pipe_readers is not None:
            if reaped:
                self._pipe_readers.close()
            else:
                self._pipe_readers.stopping.set()
        if not lock_held:
            self._close_stdout_deferred = True
            return
        stdout = getattr(self.proc, "stdout", None)
        if reaped:
            self._close_stdout_deferred = False
            if stdout is not None:
                with suppress(Exception):
                    stdout.close()
        with self._abort_lock:
            abort_fds = getattr(self, "_abort_r", None), getattr(self, "_abort_w", None)
            self._abort_r = self._abort_w = None
            for fd in abort_fds:
                if fd is not None:
                    with suppress(OSError):
                        os.close(fd)


class _StreamCancel(threading.Event):
    """Check the fully read HTTP request for EOF without consuming any bytes."""

    def __init__(self, client: socket.socket, server: Any = None, *, allow_half_close: bool = False):
        super().__init__()
        self.client = client
        self.server = server
        self.allow_half_close = allow_half_close
        self.disconnected = False

    def poll_client(self) -> None:
        # #609: a client that sent Content-Length bytes and called SHUT_WR has a read-side
        # EOF (POLLIN/POLLRDHUP) but still expects the HTTP response. Only single-slot
        # HTTP opts into half-close tolerance; wide slots, speech and live keep treating
        # clean EOF as a disconnect. Full closes surface as POLLERR/POLLHUP (AF_UNIX close
        # or TCP RST), nonzero SO_ERROR, OSError, or the HTTP write path itself.
        try:
            if self.allow_half_close and hasattr(select, "poll"):
                poller = select.poll()
                poller.register(
                    self.client,
                    select.POLLIN | select.POLLERR | select.POLLHUP
                    | select.POLLNVAL | getattr(select, "POLLRDHUP", 0),
                )
                events = poller.poll(0)
                flags = events[0][1] if events else 0
                if not flags & (select.POLLERR | select.POLLNVAL | select.POLLHUP):
                    if not flags & select.POLLIN or self.client.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)):
                        return
                    if self.client.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) == 0:
                        return
            elif self.allow_half_close:
                # Windows has no select.poll. The exceptional fd set can also mean
                # TCP urgent data, not a disconnect. Check SO_ERROR before treating
                # exceptional readiness as failure, and only peek on normal readability.
                # A clean EOF still permits SHUT_WR; writes detect full graceful closes.
                r, _, x = select.select([self.client], [], [self.client], 0)
                if x and self.client.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
                    pass  # Confirmed socket failure.
                elif not r or self.client.recv(1, socket.MSG_PEEK):
                    return
                elif self.client.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) == 0:
                    return
            elif not select.select([self.client], [], [], 0)[0] or self.client.recv(1, socket.MSG_PEEK):
                return
        except BlockingIOError:
            return
        except ValueError:
            return  # High descriptor numbers can exceed select's range.
        except OSError:
            pass
        if getattr(self.server, "closing_clients", False):
            return  # server_close uses SHUT_RD while active replies finish.
        self.disconnected = True
        self.set()

    def is_closing(self) -> bool:
        return bool(getattr(self.server, "closing_clients", False))

    def watch_speech(self, upstream: socket.socket) -> None:
        # The helper can be silent between sentences. Wake the blocking read
        # without waiting for another PCM chunk or draining the rest.
        while not self.wait(0.05):
            self.poll_client()
            if self.disconnected:
                with suppress(OSError):
                    upstream.shutdown(socket.SHUT_RDWR)
                return


class _QueueCancel(_StreamCancel):
    """A _StreamCancel for waits that only look at is_set()."""

    def is_set(self) -> bool:
        if not super().is_set():
            self.poll_client()
        return super().is_set()


class _LinkedCancel:
    """Child cancel event view: parent cancellation propagates, child set() stays local."""

    def __init__(self, child: threading.Event, parent: threading.Event) -> None:
        self.child = child
        self.parent = parent
        self._next_poll = 0.0
        self._owner_thread = threading.get_ident()

    def is_set(self) -> bool:
        if self.child.is_set():
            return True
        # Poll sockets only on the HTTP thread that owns this cancel view;
        # the scheduler thread checks is_set() and must not peek HTTP sockets
        # or advance the owner's poll throttle.
        if (isinstance(self.parent, _StreamCancel)
                and threading.get_ident() == self._owner_thread):
            now = time.monotonic()
            if now >= self._next_poll:
                self._next_poll = now + 0.05
                self.parent.poll_client()
        if self.parent.is_set():
            self.child.set()
            return True
        return self.child.is_set()

    def set(self) -> None:
        self.child.set()


@dataclass(eq=False)
class _ForkFanoutJob:
    """Exclusive shared-prefix KV fork + lockstep WN translation job run on the scheduler thread."""

    prefix_ids: list[int]
    suffix_ids: list[list[int]]
    langs: list[str]
    max_tokens: int = 128
    stop_ids: set[int] = field(default_factory=set)
    stop_strings: list[str] = field(default_factory=list)
    piece_bytes: Callable[[int], bytes] | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    out_queue: "queue.Queue[Any]" = field(default_factory=queue.Queue)
    done: threading.Event = field(default_factory=threading.Event)
    max_ctx: int = 0
    total_gen: int = 0
    stop_check: Callable[[], bool] | None = None
    cancelled: bool = False


@dataclass(eq=False)
class _BatchRequest:
    prompt_ids: list[int]
    max_tokens: int
    stop_ids: set[int]
    sampling: bytes | None = None
    requires_f: bool = False
    json_cmd: bytes | None = None
    out_queue: "queue.Queue[tuple[str, Any]]" = field(default_factory=queue.Queue)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    slot: int = -1
    pos: int = 0
    prompt_idx: int = 0
    cur_tok: int = -1
    gen_count: int = 0
    phase: str = "prefill"
    observer: _PrefillObserver | None = None
    wr_checked: bool = False
    lcp_target: int = 0
    restored_tokens: int = 0
    # `running` is set, under the scheduler's lock, when the scheduler thread takes the request, and `drained` once the
    # engine is done with it: its slot is free again, or its exclusive F/G has ended, and any reset after it as well.
    # on_tx_id gets the ID of the engine transaction, which only an exclusive request has.
    on_tx_id: Callable[[int], None] | None = None
    prepare_prompt_locked: Callable[[list[int]], list[int]] | None = None
    running: bool = False
    drained: threading.Event = field(default_factory=threading.Event)


class ContinuousBatchScheduler:
    """Advance prompt and single-token rows with W and eligible speculative decode rows with WM."""

    _MAX_ADMISSION_BYPASSES = 7
    _SHORT_PROMPT = 128
    _LONG_PROMPT = 256
    _BURST_LCP_MIN_PREFIX = 64
    _BURST_LCP_MIN_TAIL = 16
    _BURST_LCP_MAX_PEERS = 32
    _MAX_LEADER_STREAK = 32
    _CONE_MIN_CHUNK = 127

    def __init__(self, worker: EngineWorker) -> None:
        self.worker = worker
        self.max_slots = max(1, worker.slots)
        self.recovery_resets = 0
        self._cond = threading.Condition()
        self._waiting: collections.deque[_BatchRequest] = collections.deque()
        self._admission_bypasses = 0
        self._contended_prefill_ticks = 0
        self._free_slots: collections.deque[int] = collections.deque(range(self.max_slots))
        # Experimental: avoid touching cold high-ID KV slots during sparse traffic.
        self._pack_slots = (getattr(worker, "arch", None) == "qwen4exp"
                            and os.environ.get("B70_WIDE_PACK_SLOTS") == "1")
        self._active: dict[int, _BatchRequest] = {}
        self._fork_jobs: collections.deque[_ForkFanoutJob] = collections.deque()
        self._fork_yield_normal = False
        self._stopped = False
        # Wave-14A (#128): engine capabilities for masked W (WN) and one-slot prompt chunks (WC).
        caps = getattr(worker, "capabilities", None) or {}
        self._wide_mask = caps.get("wide_mask") == "1"
        explicit_chunk = False
        default_chunk = 512 if getattr(worker, "arch", None) in ("qwen4exp", "deepseek41") else 256
        raw_chunk = os.environ.get("B70_WIDE_PREFILL_CHUNK")
        if raw_chunk is None:
            chunk = default_chunk
        else:
            try:
                chunk = int(raw_chunk)
                explicit_chunk = True
            except ValueError:
                chunk = default_chunk
        self._prefill_chunk = max(0, chunk) if caps.get("slot_chunk") == "1" else 0
        raw_burst = os.environ.get("B70_WIDE_PREFILL_BURST_CHUNK")
        if self._prefill_chunk <= 0 or (explicit_chunk and raw_burst is None):
            self._prefill_burst_chunk = self._prefill_chunk
        else:
            # Opt-in only: 1024-token bursts lift solo WC 8K by +17-20%, while 512 keeps 6x1 multi-replica indep/ITL peak.
            default_burst = self._prefill_chunk
            try:
                burst_chunk = int(raw_burst) if raw_burst is not None else default_burst
            except ValueError:
                burst_chunk = self._prefill_chunk
            if burst_chunk < self._prefill_chunk:
                burst_chunk = self._prefill_chunk
            self._prefill_burst_chunk = burst_chunk
        self._wide_cache = caps.get("wide_cache") == "1" and self._prefill_chunk > 0
        # Wave-P1B: sampled requests share the wide batch. The engine keeps the parameters of each slot until WS or R;
        # slot_last_ws mirrors them (no entry: greedy).
        self._wide_sampling = caps.get("wide_sampling") == "1"
        self.slot_last_ws: dict[int, bytes] = {}
        try:
            streak = int(os.environ.get("B70_WIDE_MAX_LEADER_STREAK", str(self._MAX_LEADER_STREAK)))
        except ValueError:
            streak = self._MAX_LEADER_STREAK
        self._max_leader_streak = max(1, min(64, streak))
        try:
            coalesce_ms = float(os.environ.get("B70_WIDE_BURST_COALESCE_MS", "10.0"))
        except ValueError:
            coalesce_ms = 10.0
        if not math.isfinite(coalesce_ms):
            coalesce_ms = 10.0
        self._burst_coalesce_s = max(0.0, min(50.0, coalesce_ms)) / 1000.0
        try:
            coalesce_peers = int(os.environ.get("B70_WIDE_BURST_COALESCE_PEERS", "6"))
        except ValueError:
            coalesce_peers = 6
        self._burst_coalesce_peers = max(1, min(32, coalesce_peers))
        chunk_only_raw = os.environ.get("B70_WIDE_PREFILL_CHUNK_ONLY", "1").strip().lower()
        self._chunk_only_prefill = (
            self._prefill_chunk > 0 and chunk_only_raw not in ("0", "false", "off", "no")
        )
        # Wave-36 (#641): the engine may skip blocks of a non-final WC, and then refuses W / WN on that slot. So hint
        # only while multi-token prompts stay on WC, and only with chunks that refresh a whole 127-row window ring.
        self._wide_cone = (caps.get("wide_cone") == "1" and self._prefill_chunk >= self._CONE_MIN_CHUNK
                           and (self._chunk_only_prefill or self._wide_cache))
        # #677: track slots whose most recent WC used future_tokens > 0 (incomplete upper rings).
        self._cone_dirty_slots: set[int] = set()
        self._chunk_cursor = -1
        self._leader_streak = 0

        # Live telemetry (updated by scheduler thread, read under _cond)
        self.total_wide_steps = 0
        self.total_wide_tokens = 0
        self.total_wide_prefill_positions = 0
        self.total_wide_output_tokens = 0
        self.total_wide_mtp_steps = 0
        self.total_wide_mtp_rows = 0
        self.total_wide_mtp_tokens = 0
        self.total_wide_chunk_steps = 0
        self.total_wide_chunk_tokens = 0
        self.total_wide_cache_restored_tokens = 0
        self.max_batch_seen = 0
        self.max_wide_slot_id_seen = -1
        self.active_count = 0
        self.waiting_count = 0

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"wide-sched-{worker.card_spec}",
            daemon=True,
        )
        self._thread.start()

    @property
    def wide_cache_enabled(self) -> bool:
        return self._wide_cache

    @property
    def wide_sampling_enabled(self) -> bool:
        return self._wide_sampling

    def submit(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        cancel_event: threading.Event | None = None,
        sampling: bytes | None = None,
        requires_f: bool = False,
        json_cmd: bytes | None = None,
        on_tx_id: Callable[[int], None] | None = None,
        prepare_prompt_locked: Callable[[list[int]], list[int]] | None = None,
    ) -> _BatchRequest:
        req = _BatchRequest(
            prompt_ids=list(prompt_ids) if prompt_ids else [0],
            max_tokens=max(0, int(max_tokens)),
            stop_ids=set(stop_ids),
            sampling=sampling,
            json_cmd=json_cmd,
            requires_f=(requires_f or json_cmd is not None or prepare_prompt_locked is not None
                        or (sampling is not None and not self._wide_sampling)),
            cancel_event=cancel_event if cancel_event is not None else threading.Event(),
            on_tx_id=on_tx_id,
            prepare_prompt_locked=prepare_prompt_locked,
        )
        if req.max_tokens <= 0 and json_cmd is None:
            req.out_queue.put(("done", ("length", 0)))
            return req
        with self._cond:
            if req.requires_f:
                excl_err = _exclusive_f_rejection_reason(
                    self.worker,
                    self,
                    has_sampling=req.sampling is not None,
                    has_json=req.json_cmd is not None,
                    has_images=bool(requires_f and req.json_cmd is None and req.sampling is None),
                )
                if excl_err is None and _worker_forbids_exclusive_f(self.worker, self):
                    arch = getattr(self.worker, "arch", "this") or "this"
                    slots = int(getattr(self.worker, "slots", 1) or 1)
                    excl_err = (
                        f"This multi-slot {arch} worker (slots={slots}) cannot run exclusive single-sequence "
                        "F/G decoding; use greedy wide-batch decoding or start the worker with --slots 1"
                    )
                if excl_err is not None:
                    req.out_queue.put(("err", UnsupportedInput(excl_err)))
                    return req
            if (req.sampling is not None and req.requires_f and self._wide_sampling
                    and not getattr(self.worker, "supports_sampling", False)):
                # WS applies only to wide slots. An exclusive F/G transaction would skip S and run greedy.
                req.out_queue.put(("err", ChatRequestError(
                    "Exclusive F/G requests cannot use non-greedy sampling on a wide-sampling-only worker "
                    "(wide_sampling=1, sampling=0); omit sampling or use wide-batch decoding"
                )))
                return req
            if self._stopped:
                req.out_queue.put(("err", WorkerUnavailable("Continuous batch scheduler is stopped")))
                return req
            self._waiting.append(req)
            self.waiting_count = len(self._waiting) + len(self._fork_jobs)
            self._cond.notify_all()
        return req

    _FORK_MAX_DST = 16
    _FORK_PREFILL_CHUNK = 256

    def submit_fork_fanout(self, job: _ForkFanoutJob) -> _ForkFanoutJob:
        """Run an exclusive shared-prefix fork fan-out on the scheduler thread.

        Starts only after all active wide requests drain, so WC/FK/WN own slots 0..N-1
        without an R reset and never overlap other clients' wide steps.
        """
        with self._cond:
            if self._stopped:
                self._fail_fork_job_locked(job, WorkerUnavailable("Continuous batch scheduler is stopped"))
                return job
            self._fork_jobs.append(job)
            self.waiting_count = len(self._waiting) + len(self._fork_jobs)
            self._cond.notify_all()
        return job

    @staticmethod
    def _fail_fork_job_locked(job: _ForkFanoutJob, exc: Exception) -> None:
        job.cancelled = True
        try:
            job.out_queue.put({"lang": None, "delta": "", "done": True, "finish_reason": "error", "error": exc})
            job.out_queue.put(None)
        except Exception:
            pass
        finally:
            job.done.set()

    def generate_with_reason(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Callable[[int], None],
        cancel_event: threading.Event | None = None,
        sampling: bytes | None = None,
        on_prefill: Callable[[int | None], None] | None = None,
        requires_f: bool = False,
        json_cmd: bytes | None = None,
        *,
        on_tx_id: Callable[[int], None] | None = None,
        prepare_prompt_locked: Callable[[list[int]], list[int]] | None = None,
    ) -> tuple[int, str]:
        """Return, or raise, once the engine is done with the request, so that the caller's lease covers all of it.

        A cancelled request that still waits for its turn ends at once. In a wide batch it ends after the native step
        that is running, because the other slots share that step. The exception is an HTTP client that hung up.

        on_tx_id: see EngineWorker. It is called on the scheduler thread, and only for an exclusive request.
        """
        cancel = cancel_event if cancel_event is not None else threading.Event()
        req = self.submit(prompt_ids, max_tokens, stop_ids, cancel_event=cancel,
                          sampling=sampling, requires_f=requires_f, json_cmd=json_cmd, on_tx_id=on_tx_id,
                          prepare_prompt_locked=prepare_prompt_locked)
        gen_n = 0
        try:
            while True:
                if cancel.is_set():
                    raise concurrent.futures.CancelledError()
                try:
                    # An external event can fire while the scheduler is inside a native step.
                    kind, payload = req.out_queue.get(timeout=0.1 if cancel_event is not None else None)
                except queue.Empty:
                    # Poll only on the HTTP thread's existing idle wakeups,
                    # never in the scheduler or on the token delivery path.
                    if isinstance(cancel, _StreamCancel):
                        cancel.poll_client()
                    continue
                if kind == "tok":
                    if cancel.is_set():
                        raise concurrent.futures.CancelledError()
                    gen_n += 1
                    on_token(int(payload))
                elif kind == "prefill" and on_prefill is not None:
                    on_prefill(payload)
                elif kind == "done":
                    if req.observer is not None and isinstance(on_prefill, _PrefillObserver):
                        on_prefill.receipt = req.observer.receipt
                    finish_reason, _ = payload
                    return gen_n, finish_reason
                elif kind == "err":
                    raise payload
        except BaseException:
            cancel.set()
            with self._cond:
                if req in self._waiting:  # not started: do not wait for the requests before it
                    self._waiting.remove(req)
                    self.waiting_count = len(self._waiting) + len(self._fork_jobs)
                self._cond.notify_all()
            raise
        finally:
            cancel.set()
            # Also after success, because a reset can follow an exclusive request. But #438: an HTTP client that hung up
            # gives its permit back even during a long native step. (server_close() does not count as a hang-up.)
            hung_up = isinstance(cancel, _StreamCancel) and cancel.disconnected and not req.requires_f
            if req.running and not hung_up:
                self._wait_drained(req)

    def _wait_drained(self, req: _BatchRequest) -> None:
        """Wait until the engine is done with `req`. One that says nothing for the whole drain limit is retired.

        A multi-slot worker has no stall limit, so nothing else ends a step without a reply. Complete lines buy time: an
        engine without X may have to finish a long exclusive generation. Part of a line does not.
        """
        limit = getattr(self.worker, "_drain_timeout", _DEFAULT_DRAIN_TIMEOUT)
        wait_started = time.monotonic()
        while True:
            last_line = max(wait_started, getattr(self.worker, "_last_rx_line_at", wait_started))
            remaining = last_line + limit - time.monotonic()
            if req.drained.wait(timeout=max(0.0, remaining)):
                return
            if remaining <= 0:
                self.worker._retire_unresponsive()  # wakes the scheduler thread, which then releases the slot
                req.drained.wait(timeout=5.0)
                return

    def _release_slot(self, slot: int) -> None:
        req = self._active.pop(slot, None)
        self._free_slots.append(slot)
        if req is not None:
            req.drained.set()

    @staticmethod
    def _notify_cancelled(req: _BatchRequest) -> None:
        req.out_queue.put(("err", concurrent.futures.CancelledError()))

    def _cancel_active(self, slot: int) -> None:
        req = self._active[slot]
        self._release_slot(slot)
        self._notify_cancelled(req)
        with self._cond:
            self._cond.notify_all()

    def _next_waiting(self) -> _BatchRequest:
        # Preserve FIFO when everyone fits. Under contention the oldest request
        # can lose at most seven admissions, even if short requests keep arriving.
        if (len(self._waiting) > len(self._free_slots)
                and self._admission_bypasses < self._MAX_ADMISSION_BYPASSES):
            shortest = min(self._waiting, key=lambda req: len(req.prompt_ids))
            if shortest is not self._waiting[0] and not shortest.requires_f:
                self._waiting.remove(shortest)
                self._admission_bypasses += 1
                return shortest
        self._admission_bypasses = 0
        return self._waiting.popleft()

    def _prioritize_plain(self, plain: list[_BatchRequest]) -> list[_BatchRequest]:
        # Each W row advances just one position. Let latency-sensitive slots run
        # narrower batches, then include every long prefill on the shared tick.
        priority = [req for req in plain if req.phase == "decode" or len(req.prompt_ids) <= self._LONG_PROMPT]
        interval = 1
        if priority and len(priority) < len(plain):
            if any(req.phase == "prefill" and len(req.prompt_ids) <= self._SHORT_PROMPT for req in priority):
                interval = 4
            elif any(req.phase == "decode" for req in priority):
                interval = 2
        if interval == 1:
            self._contended_prefill_ticks = 0
            return plain
        self._contended_prefill_ticks += 1
        return priority if self._contended_prefill_ticks % interval else plain

    def _run_loop(self) -> None:
        while True:
            single = None
            fork_job = None
            # 1. Reap any cancelled active slots before building the batch
            for s in list(self._active.keys()):
                if self._active[s].cancel_event.is_set():
                    self._cancel_active(s)

            # 2. Wait for work when idle and admit waiting requests into any free slots
            with self._cond:
                while not self._active and not self._waiting and not self._fork_jobs and not self._stopped:
                    self.active_count = 0
                    self.waiting_count = 0
                    self._cond.wait(timeout=0.5)
                if self._stopped:
                    # Fail any remaining requests cleanly
                    while self._waiting:
                        w = self._waiting.popleft()
                        w.out_queue.put(("err", WorkerUnavailable("Server shutting down")))
                    for req in self._active.values():
                        req.out_queue.put(("err", WorkerUnavailable("Server shutting down")))
                        req.drained.set()
                    self._active.clear()
                    while self._fork_jobs:
                        self._fail_fork_job_locked(
                            self._fork_jobs.popleft(), WorkerUnavailable("Server shutting down"))
                    self.active_count = 0
                    self.waiting_count = 0
                    return

                # Reap any queued fork jobs cancelled while waiting behind active work.
                if self._fork_jobs:
                    kept_forks: collections.deque[_ForkFanoutJob] = collections.deque()
                    while self._fork_jobs:
                        fj = self._fork_jobs.popleft()
                        fj_cancel = getattr(fj, "cancel_event", None)
                        fj_stop = getattr(fj, "stop_check", None)
                        if ((fj_cancel is not None and fj_cancel.is_set())
                                or (fj_stop is not None and fj_stop())):
                            fj.cancelled = True
                            try:
                                fj.out_queue.put(None)
                            except Exception:
                                pass
                            finally:
                                fj.done.set()
                        else:
                            kept_forks.append(fj)
                    self._fork_jobs = kept_forks

                # Exclusive barrier with a bounded turn for queued normal requests: one fork
                # fan-out is never allowed to starve _waiting under a continuous fork stream.
                serve_normal = (bool(self._waiting) and bool(self._free_slots)
                                and (not self._fork_jobs or self._fork_yield_normal))
                if self._fork_jobs and not self._active and not serve_normal:
                    fork_job = self._fork_jobs.popleft()
                    self._fork_yield_normal = True
                elif not self._fork_jobs or serve_normal:
                    admitted = False
                    while self._free_slots and self._waiting:
                        # J and S address the whole engine and only F accepts picture
                        # tokens. Drain all W/WM slots before an exclusive R/F/G.
                        if self._waiting[0].requires_f:
                            if not self._active:
                                single = self._waiting.popleft()
                                single.running = True
                                admitted = True
                            break
                        req = self._next_waiting()
                        if req.cancel_event.is_set():
                            self._notify_cancelled(req)
                            continue
                        if self._pack_slots:
                            slot = min(self._free_slots)
                            self._free_slots.remove(slot)
                        else:
                            slot = self._free_slots.popleft()
                        req.slot = slot
                        req.pos = 0
                        req.prompt_idx = 0
                        req.cur_tok = -1
                        req.gen_count = 0
                        req.phase = "prefill"
                        req.running = True
                        self._active[slot] = req
                        admitted = True
                    if admitted:
                        self._fork_yield_normal = False

                self._cond.notify_all()
                self.active_count = len(self._active) + int(single is not None) + int(fork_job is not None)
                self.waiting_count = len(self._waiting) + len(self._fork_jobs)

            if single is not None:
                try:
                    self._run_single(single)
                finally:
                    single.drained.set()
                continue
            if fork_job is not None:
                self._run_fork_fanout(fork_job)
                continue
            if not self._active:
                continue

            plain: list[_BatchRequest] = []
            speculative: list[_BatchRequest] = []
            for slot in sorted(self._active.keys()):
                req = self._active[slot]
                if req.cancel_event.is_set():
                    self._cancel_active(slot)
                    continue
                if req.pos >= self.worker.ctx:
                    req.out_queue.put(("done", ("length", req.gen_count)))
                    self._release_slot(slot)
                    continue
                if (getattr(self.worker, "wide_mtp", False) and req.phase == "decode"
                        and min(req.max_tokens - req.gen_count, self.worker.ctx - req.pos) > 1):
                    speculative.append(req)
                else:
                    plain.append(req)

            chunk_req = self._pick_chunk(plain)
            if chunk_req is not None:
                plain.remove(chunk_req)
            if self._chunk_only_prefill or self._wide_cache:
                # Keep multi-token prefillers on WC so they do not waste 1-token WN ticks or advance past pos=0 before WR.
                plain = [req for req in plain
                         if not (req.phase == "prefill" and len(req.prompt_ids) - req.prompt_idx >= 2)]

            try:
                # R must succeed before J/S reset and the first wide command.
                if getattr(self.worker, "_sampling_active", False) or getattr(self.worker, "_json_active", False):
                    self._reset_worker()
                if self._wide_sampling and self._sync_slot_sampling():
                    speculative = [req for req in speculative if self._active.get(req.slot) is req]
                    plain = [req for req in plain if self._active.get(req.slot) is req]
                    if chunk_req is not None and self._active.get(chunk_req.slot) is not chunk_req:
                        chunk_req = None
                # All eligible decoders share one WM, then at most one slot's prompt
                # chunk (WC), then at most one W/WN before the next admission round.
                if speculative:
                    batch = [req for req in speculative if not req.cancel_event.is_set()]
                    if batch:
                        self._step(batch, True)
                if chunk_req is not None and not chunk_req.cancel_event.is_set():
                    self._chunk_step(chunk_req)
                if plain:
                    batch = [req for req in self._prioritize_plain(plain) if not req.cancel_event.is_set()]
                    if batch:
                        self._step(batch, False)
            except Exception as exc:
                # All slots share one engine reset, including a cohort that did not run yet.
                for req in self._active.values():
                    req.out_queue.put(("err", exc))
                self._recover_worker()
                for slot in list(self._active):  # not before the reset: it belongs to the leases of these requests
                    self._release_slot(slot)

    def _reset_worker(self) -> None:
        # R also makes every slot greedy. If it fails, the worker is retired or reset again.
        self.slot_last_ws.clear()
        self._cone_dirty_slots.clear()
        self.worker.reset()

    def _sync_slot_sampling(self) -> bool:
        """Give every active slot the sampling of its request, before its first WR, WC or W. True if a request was refused."""
        refused = False
        for slot, req in list(self._active.items()):
            if self.slot_last_ws.get(slot) == req.sampling or req.cancel_event.is_set():
                continue
            try:
                self.worker.wide_set_sampling(slot, req.sampling)
            except ChatRequestError as exc:
                # The engine kept the slot's previous parameters, and the other slots are not concerned.
                req.out_queue.put(("err", exc))
                self._release_slot(slot)
                refused = True
                continue
            if req.sampling is None:
                self.slot_last_ws.pop(slot, None)
            else:
                self.slot_last_ws[slot] = req.sampling
        return refused

    def _recover_worker(self) -> None:
        try:
            self._reset_worker()
            self.recovery_resets += 1
        except Exception as exc:
            self.worker.ready = False
            self.worker.broken = True
            print(f"[universal_server] ERROR wide worker reset failed ({type(exc).__name__})",
                  file=sys.stderr, flush=True)

    def _run_single(self, req: _BatchRequest) -> None:
        if req.cancel_event.is_set():
            self._notify_cancelled(req)
            return
        def on_token(token: int) -> None:
            if not req.cancel_event.is_set():
                req.out_queue.put(("tok", token))

        try:
            # Exclusive F/G may keep a live KP prefix without sending R. Reset per-slot WS state with
            # acknowledged WS commands before dropping the mirror so later greedy wide slots stay greedy.
            if (self._wide_sampling and getattr(self.worker, "ready", True)
                    and not getattr(self.worker, "broken", False)):
                for slot, params in list(self.slot_last_ws.items()):
                    if params is not None:
                        self.worker.wide_set_sampling(slot, None)
            self.slot_last_ws.clear()
            req.observer = _PrefillObserver(lambda restored: req.out_queue.put(("prefill", restored)))
            count, reason = self.worker.generate_with_reason(
                req.prompt_ids, req.max_tokens, sorted(req.stop_ids), on_token,
                sampling=req.sampling,
                **({"json_cmd": req.json_cmd} if req.json_cmd is not None else {}),
                on_prefill=req.observer, cancel_event=req.cancel_event,
                **({"on_tx_id": req.on_tx_id} if req.on_tx_id is not None else {}),
                **({"prepare_prompt_locked": req.prepare_prompt_locked}
                   if req.prepare_prompt_locked is not None else {}),
            )
            req.out_queue.put(("done", (reason, count)))
            if self._wide_cache or _vision_enabled(self.worker):
                # Clear prompt_had_picture_ (or any single-sequence state) before returning to wide WR/WC.
                try:
                    self._reset_worker()
                except Exception as reset_exc:
                    self.worker.ready = False
                    self.worker.broken = True
                    print(f"[universal_server] ERROR post-single reset failed ({type(reset_exc).__name__})",
                          file=sys.stderr, flush=True)
        except Exception as exc:
            # A failed native F/G marks the sequence unusable until R. Wide
            # peers have already drained, so recovery cannot erase their KV.
            self._recover_worker()
            req.out_queue.put(("err", exc))

    def _run_fork_fanout(self, job: _ForkFanoutJob) -> None:
        """Scheduler-thread body of an exclusive fork fan-out (slots 0..N-1)."""
        cancel = getattr(job, "cancel_event", None)
        out = getattr(job, "out_queue", None)
        gen_count: list[int] = []

        def safe_out(item: Any) -> None:
            if out is None:
                return
            try:
                out.put(item)
            except Exception:
                pass

        def cancelled() -> bool:
            if self._stopped or (cancel is not None and cancel.is_set()):
                return True
            stop_check = getattr(job, "stop_check", None)
            if stop_check is not None and stop_check():
                return True
            if isinstance(cancel, _StreamCancel):
                cancel.poll_client()
                return cancel.is_set()
            return False

        def stop_cancelled() -> None:
            job.cancelled = True

        worker_touched = False
        try:
            max_tokens = max(1, int(job.max_tokens))
            stop_ids = set(getattr(job, "stop_ids", ()) or ())
            stop_strings = list(getattr(job, "stop_strings", ()) or ())
            langs = list(job.langs)
            suf_ids = [list(s) for s in job.suffix_ids]
            prefix_ids = list(job.prefix_ids)
            n = len(suf_ids)
            if (not prefix_ids or n < 1 or n != len(langs) or n > self.max_slots
                    or any(not s for s in suf_ids)):
                raise ValueError("Invalid fork fan-out prefix, suffixes or language count")
            gen_count = [0] * n

            job_ctx = int(getattr(job, "max_ctx", 0) or 0)
            worker_ctx = int(getattr(self.worker, "ctx", 0) or 0)
            max_ctx = (min(job_ctx, worker_ctx) if job_ctx > 0 and worker_ctx > 0
                       else (job_ctx or worker_ctx))
            if max_ctx and len(prefix_ids) >= max_ctx:
                raise ContextLengthExceeded("Shared prefix leaves no context room in this replica")
            if max_ctx and any(len(prefix_ids) + len(s) >= max_ctx for s in suf_ids):
                raise ContextLengthExceeded("Translation suffix leaves no context room in this replica")
            # Same output budget as _generation_room: each generated token must fit below max_ctx.
            gen_budget = [
                min(max_tokens, max_ctx - (len(prefix_ids) + len(s))) if max_ctx else max_tokens
                for s in suf_ids
            ]

            suf_pos = [0] * n
            kv_pos = [len(prefix_ids)] * n
            in_suffix = [True] * n
            pending_tok: list[int | None] = [None] * n
            done = [False] * n
            decoders = [Utf8StreamDecoder() for _ in range(n)]
            matchers = [_StopStrings(stop_strings) if stop_strings else None for _ in range(n)]

            def emit_delta(i: int, text: str) -> None:
                if text:
                    safe_out({"lang": langs[i], "delta": text, "done": False, "finish_reason": None})

            def finish(i: int, reason: str, extra_bytes: bytes = b"") -> None:
                if done[i]:
                    return
                done[i] = True
                dec = decoders[i]
                tail = (dec.push(extra_bytes) if extra_bytes else "") + dec.flush()
                if tail:
                    safe_out({"lang": langs[i], "delta": tail, "done": False, "finish_reason": None})
                safe_out({"lang": langs[i], "delta": "", "done": True, "finish_reason": reason})

            def matcher_pending(i: int) -> bytes:
                m = matchers[i]
                if m is None or not m.pending:
                    return b""
                pending = m.pending
                m.pending = b""
                return pending

            def consume_generated(i: int, next_tok: int) -> bool:
                pending_tok[i] = next_tok
                if next_tok in stop_ids:
                    finish(i, "stop", matcher_pending(i))
                    return False
                gen_count[i] += 1
                raw = piece_bytes(next_tok)
                matcher = matchers[i]
                visible = matcher.push(raw) if matcher is not None else raw
                emit_delta(i, decoders[i].push(visible))
                if matcher is not None and matcher.matched:
                    finish(i, "stop")
                elif gen_count[i] >= gen_budget[i] or (max_ctx and kv_pos[i] >= max_ctx):
                    finish(i, "length", matcher_pending(i))
                return True

            if cancelled():
                stop_cancelled()
                return

            # Clear engine-wide J/S state before WC/FK/WN, and acknowledged per-slot WS before wide steps.
            if (getattr(self.worker, "ready", True) and not getattr(self.worker, "broken", False)
                    and (getattr(self.worker, "_sampling_active", False)
                         or getattr(self.worker, "_json_active", False))):
                worker_touched = True
                self._reset_worker()
            if (self._wide_sampling and getattr(self.worker, "ready", True)
                    and not getattr(self.worker, "broken", False)):
                for slot, params in list(self.slot_last_ws.items()):
                    if params is not None and not cancelled():
                        worker_touched = True
                        self.worker.wide_set_sampling(slot, None)
                        self.slot_last_ws.pop(slot, None)

            if cancelled():
                stop_cancelled()
                return
            if not getattr(self.worker, "ready", True) or getattr(self.worker, "broken", False):
                raise WorkerUnavailable("Wide worker is not ready for fork fan-out")
            piece_bytes = getattr(job, "piece_bytes", None)
            if piece_bytes is None:
                pieces = self.worker.load_vocab_pieces()
                piece_bytes = lambda tid: pieces[tid] if 0 <= tid < len(pieces) else b""

            # 1. Feed shared prefix once into slot 0 via <=256-token WC slices (need=0).
            pos0 = 0
            plen = len(prefix_ids)
            while pos0 < plen:
                if cancelled():
                    stop_cancelled()
                    return
                chunk = prefix_ids[pos0:pos0 + self._FORK_PREFILL_CHUNK]
                worker_touched = True
                self.worker.wide_chunk_step(0, pos0, chunk, False)
                n_chunk = len(chunk)
                with self._cond:
                    self.total_wide_steps += 1
                    self.total_wide_tokens += n_chunk
                    self.total_wide_prefill_positions += n_chunk
                    self.total_wide_chunk_steps += 1
                    self.total_wide_chunk_tokens += n_chunk
                    self.max_batch_seen = max(self.max_batch_seen, 1)
                    self.max_wide_slot_id_seen = max(self.max_wide_slot_id_seen, 0)
                pos0 += n_chunk
                if max_ctx and pos0 >= max_ctx and pos0 < plen:
                    raise ContextLengthExceeded("Shared prefix exceeds worker context")

            # 2. Fork slot 0's KV into slots 1..N-1 in batches of at most 16 destinations.
            if n > 1:
                dst_all = list(range(1, n))
                for start in range(0, len(dst_all), self._FORK_MAX_DST):
                    if cancelled():
                        stop_cancelled()
                        return
                    worker_touched = True
                    self.worker.fork_slot_kv(0, len(prefix_ids), dst_all[start:start + self._FORK_MAX_DST])

            # 3. Lockstep WN suffix-feed + decode.
            while not all(done):
                if cancelled():
                    stop_cancelled()
                    break
                entries: list[tuple[int, int, int, int]] = []
                live: list[int] = []
                for s in range(n):
                    if done[s]:
                        continue
                    if max_ctx and kv_pos[s] >= max_ctx:
                        finish(s, "length", matcher_pending(s))
                        continue
                    if in_suffix[s]:
                        tok = suf_ids[s][suf_pos[s]]
                        need = 1 if suf_pos[s] == len(suf_ids[s]) - 1 else 0
                    else:
                        tok = pending_tok[s]
                        need = 1
                    entries.append((s, kv_pos[s], int(tok), need))
                    live.append(s)
                if not live:
                    break
                worker_touched = True
                toks = self.worker.wide_step_masked(entries)
                if len(toks) != len(live):
                    raise WorkerError(f"Wide fan-out reply length {len(toks)} != live slots {len(live)}")
                prefill_positions = sum(in_suffix[s] for s in live)
                positions = len(live)
                max_slot_id = max(live)
                output_tokens = 0
                step_cancelled = cancelled()
                if not step_cancelled:
                    for s, next_tok in zip(live, toks):
                        if done[s]:
                            continue
                        if in_suffix[s]:
                            suf_pos[s] += 1
                            kv_pos[s] += 1
                            if suf_pos[s] < len(suf_ids[s]):
                                if max_ctx and kv_pos[s] >= max_ctx:
                                    finish(s, "length", matcher_pending(s))
                                continue
                            in_suffix[s] = False
                        else:
                            kv_pos[s] += 1
                        if consume_generated(s, next_tok):
                            output_tokens += 1
                with self._cond:
                    self.total_wide_steps += 1
                    self.total_wide_tokens += positions
                    self.total_wide_prefill_positions += prefill_positions
                    self.total_wide_output_tokens += output_tokens
                    self.max_batch_seen = max(self.max_batch_seen, len(live))
                    self.max_wide_slot_id_seen = max(self.max_wide_slot_id_seen, max_slot_id)
                if step_cancelled:
                    stop_cancelled()
                    break
        except concurrent.futures.CancelledError:
            stop_cancelled()
        except Exception as exc:
            if worker_touched:
                self._recover_worker()
            safe_out({"lang": None, "delta": "", "done": True, "finish_reason": "error", "error": exc})
        finally:
            try:
                job.total_gen = getattr(job, "total_gen", 0) + sum(gen_count)
            finally:
                safe_out(None)
                job.done.set()

    def _step(self, batch: list[_BatchRequest], use_mtp: bool) -> None:
        args = [(req.slot, req.pos, req.prompt_ids[req.prompt_idx] if req.phase == "prefill" else req.cur_tok)
                for req in batch]
        if use_mtp:
            draft_k = self.worker.dflash_spec if getattr(self.worker, "dflash", "") else self.worker.mtp
            entries = [(*arg, min(draft_k + 1, req.max_tokens - req.gen_count, self.worker.ctx - req.pos))
                       for arg, req in zip(args, batch)]
            try:
                rows = self.worker.wide_mtp_step(entries)
            except WideMtpUnavailable:
                # These replies explicitly guarantee that WM never advanced the engine.
                use_mtp = False
        if not use_mtp:
            if self._wide_cache:
                for req in batch:
                    if req.phase == "prefill" and not req.wr_checked:
                        req.wr_checked = True
                        req.out_queue.put(("prefill", 0))
            window = getattr(self.worker, "wide_df2_prefill_window", 0)
            if window > 0:
                for req in batch:
                    end = min(len(req.prompt_ids), self.worker.ctx)
                    if req.pos == 0 and end > window:
                        self.worker.hint_wide_prefill_end(req.slot, end)
            if self._wide_mask:
                # A non-final prompt row's next token is discarded: need 0 lets the engine skip its head.
                entries = [(*arg, int(req.phase != "prefill" or req.prompt_idx + 1 >= len(req.prompt_ids)))
                           for arg, req in zip(args, batch)]
                rows = [[token] for token in self.worker.wide_step_masked(entries)]
            else:
                rows = [[token] for token in self.worker.wide_step(args)]
            for req in batch:
                if req.pos == 0:
                    self._cone_dirty_slots.discard(req.slot)

        prefill_positions = sum(req.phase == "prefill" for req in batch)
        positions = sum(len(row) for row in rows)
        output_tokens = 0
        max_slot_id = -1
        for req, row in zip(batch, rows):
            max_slot_id = max(max_slot_id, req.slot)
            for next_tok in row:
                if req.cancel_event.is_set():
                    self._cancel_active(req.slot)
                    break
                req.pos += 1
                if req.phase == "prefill":
                    req.prompt_idx += 1
                    if req.prompt_idx < len(req.prompt_ids):
                        if req.pos >= self.worker.ctx:
                            req.out_queue.put(("done", ("length", req.gen_count)))
                            self._release_slot(req.slot)
                        break
                    req.phase = "decode"
                if next_tok in req.stop_ids:
                    req.out_queue.put(("done", ("stop", req.gen_count)))
                    self._release_slot(req.slot)
                    break
                req.cur_tok = next_tok
                req.gen_count += 1
                req.out_queue.put(("tok", next_tok))
                output_tokens += 1
                if req.gen_count >= req.max_tokens or req.pos >= self.worker.ctx:
                    req.out_queue.put(("done", ("length", req.gen_count)))
                    self._release_slot(req.slot)
                    break

        # Engine positions include verified suffixes discarded at a stop or disconnect.
        with self._cond:
            self.total_wide_steps += 1
            self.total_wide_tokens += positions
            self.total_wide_prefill_positions += prefill_positions
            self.total_wide_output_tokens += output_tokens
            self.max_batch_seen = max(self.max_batch_seen, len(batch))
            self.max_wide_slot_id_seen = max(self.max_wide_slot_id_seen, max_slot_id)
            if use_mtp:
                self.total_wide_mtp_steps += 1
                self.total_wide_mtp_rows += len(batch)
                self.total_wide_mtp_tokens += positions

    def _eligible_lcp_peer_count(self, req: _BatchRequest) -> int:
        # Called under self._cond; peers in _active and _waiting both share the burst.
        min_len = self._BURST_LCP_MIN_PREFIX
        count = 0
        for other in self._active.values():
            if (other is not req and not other.requires_f and not other.cancel_event.is_set()
                    and len(other.prompt_ids) >= min_len):
                count += 1
        for other in self._waiting:
            if (other is not req and not other.requires_f and not other.cancel_event.is_set()
                    and len(other.prompt_ids) >= min_len):
                count += 1
        return count

    def _has_started_active_slot(self, req: _BatchRequest) -> bool:
        # Called under self._cond; once any slot has started WR/prefill/decode, stop waiting.
        return any(
            other is not req and (other.wr_checked or other.pos > 0 or other.phase == "decode")
            for other in self._active.values()
        )

    def _compute_burst_lcp_hint(self, req: _BatchRequest) -> int:
        limit = min(len(req.prompt_ids), self.worker.ctx)
        max_hint = limit - self._BURST_LCP_MIN_TAIL
        if max_hint < self._BURST_LCP_MIN_PREFIX:
            return 0
        with self._cond:
            peers: list[list[int]] = []
            for other in self._active.values():
                if other is not req and not other.requires_f and not other.cancel_event.is_set():
                    peers.append(other.prompt_ids)
                    if len(peers) >= self._BURST_LCP_MAX_PEERS:
                        break
            if len(peers) < self._BURST_LCP_MAX_PEERS:
                for other in self._waiting:
                    if other is not req and not other.requires_f and not other.cancel_event.is_set():
                        peers.append(other.prompt_ids)
                        if len(peers) >= self._BURST_LCP_MAX_PEERS:
                            break
        mine = req.prompt_ids
        lcps: list[int] = []
        for peer in peers:
            n = min(max_hint, len(peer))
            if n < self._BURST_LCP_MIN_PREFIX:
                continue
            lcp = 0
            while lcp < n and mine[lcp] == peer[lcp]:
                lcp += 1
            if lcp >= self._BURST_LCP_MIN_PREFIX:
                lcps.append(lcp)
        if not lcps:
            return 0
        # Maximize L * count(lcp >= L) so a 1-2 token outlier tail cannot
        # checkpoint deeper than the prefix the whole burst can restore.
        lcps.sort(reverse=True)
        best_l = 0
        best_score = 0
        i = 0
        while i < len(lcps):
            length = lcps[i]
            j = i + 1
            while j < len(lcps) and lcps[j] == length:
                j += 1
            score = length * j
            if score > best_score or (score == best_score and length > best_l):
                best_score = score
                best_l = length
            i = j
        return min(best_l, max_hint) if best_l >= self._BURST_LCP_MIN_PREFIX else 0

    def _pick_chunk(self, plain: list[_BatchRequest]) -> _BatchRequest | None:
        """Give LCP leaders and late WR probes bounded priority over round-robin WC."""
        if self._prefill_chunk <= 0:
            return None
        candidates = [req for req in plain
                      if req.phase == "prefill" and not req.cancel_event.is_set()
                      and len(req.prompt_ids) - req.prompt_idx >= 2 and req.pos < self.worker.ctx]
        if not candidates:
            self._leader_streak = 0
            return None

        def round_robin(req: _BatchRequest) -> tuple[bool, int]:
            return req.slot <= self._chunk_cursor, req.slot

        priority = self._wide_cache and self._leader_streak < self._max_leader_streak
        if priority:
            leaders = [req for req in candidates if req.wr_checked and req.lcp_target > req.pos]
            if leaders:
                self._leader_streak += 1
                return min(leaders, key=lambda req: (-req.pos, req.slot))
        pick = min(candidates, key=round_robin)
        # A WR run before peers arrived cannot discover their shared prefix.
        # Let a new slot probe it. Charge only actual bypasses and leave the
        # cursor in place so continuous misses cannot starve a checked slot.
        if priority and pick.wr_checked and any(req.wr_checked and req.lcp_target == 0 for req in candidates):
            probe = min((req for req in candidates if not req.wr_checked), key=round_robin, default=None)
            if probe is not None:
                self._leader_streak += 1
                return probe
        self._leader_streak = 0
        self._chunk_cursor = pick.slot
        return pick

    def _cone_future_tokens(self, req: _BatchRequest, n: int) -> int:
        """Prompt rows of req that WC certainly still feeds after this chunk of n rows."""
        if not self._wide_cone:
            return 0
        # One row less than what remains: _pick_chunk leaves a single last prompt token to W / WN, so WC may stop there.
        end = min(len(req.prompt_ids), self.worker.ctx) - 1
        if req.lcp_target > req.pos:
            end = min(end, req.lcp_target)   # the checkpoint needs complete rings
        return max(0, end - (req.pos + n))

    def _chunk_step(self, req: _BatchRequest) -> None:
        if self._wide_cache and not req.wr_checked and req.pos == 0 and len(req.prompt_ids) >= 2:
            wr_tokens = req.prompt_ids[:self.worker.ctx]
            if len(wr_tokens) >= 2:
                if (len(req.prompt_ids) >= self._LONG_PROMPT
                        and self._burst_coalesce_s > 0.0
                        and not req.cancel_event.is_set() and not self._stopped):
                    with self._cond:
                        if (not self._has_started_active_slot(req)
                                and self._eligible_lcp_peer_count(req) < self._burst_coalesce_peers):
                            deadline = time.monotonic() + self._burst_coalesce_s
                            while True:
                                if (self._stopped or req.cancel_event.is_set()
                                        or self._has_started_active_slot(req)
                                        or self._eligible_lcp_peer_count(req) >= self._burst_coalesce_peers):
                                    break
                                rem = deadline - time.monotonic()
                                if rem <= 0:
                                    break
                                self._cond.wait(timeout=rem)
                if self._stopped:
                    return
                if req.cancel_event.is_set():
                    self._cancel_active(req.slot)
                    return
                lcp_hint = self._compute_burst_lcp_hint(req)
                try:
                    restored, lcp_target = self.worker.wide_restore_prefix(req.slot, wr_tokens, lcp_hint)
                except RuntimeError:
                    # #677 compatibility for older pre-b9cb55b Wave-36 engines that throw on WR miss
                    # when a recycled slot still has incomplete causal-cone rings: isolate and clear
                    # only this slot at pos 0, then retry WR once without resetting healthy siblings.
                    if req.slot not in self._cone_dirty_slots or getattr(self.worker, "broken", False):
                        raise
                    self.worker.wide_chunk_step(req.slot, 0, wr_tokens[:1], False)
                    self._cone_dirty_slots.discard(req.slot)
                    restored, lcp_target = self.worker.wide_restore_prefix(req.slot, wr_tokens, lcp_hint)
                self._cone_dirty_slots.discard(req.slot)
            else:
                restored, lcp_target = 0, 0
            req.wr_checked = True
            req.pos = restored
            req.prompt_idx = restored
            req.restored_tokens = restored
            req.lcp_target = lcp_target
            req.out_queue.put(("prefill", restored))
            if restored > 0:
                with self._cond:
                    self.total_wide_cache_restored_tokens += restored
            if req.cancel_event.is_set():
                self._cancel_active(req.slot)
                return
        remaining = len(req.prompt_ids) - req.prompt_idx
        with self._cond:
            has_active_decoder = any(
                r.phase == "decode" and not r.cancel_event.is_set()
                for r in self._active.values()
            )
        chunk_limit = self._prefill_chunk if has_active_decoder else self._prefill_burst_chunk
        n = min(chunk_limit, remaining, self.worker.ctx - req.pos)
        if req.lcp_target > req.pos:
            n = min(n, req.lcp_target - req.pos)
        if n < 1:
            return
        final = req.prompt_idx + n >= len(req.prompt_ids)
        window = getattr(self.worker, "wide_df2_prefill_window", 0)
        if window > 0 and req.pos == req.restored_tokens:
            end = min(len(req.prompt_ids), self.worker.ctx)
            if end > window:
                self.worker.hint_wide_prefill_end(req.slot, end)
        tokens = req.prompt_ids[req.prompt_idx:req.prompt_idx + n]
        future = self._cone_future_tokens(req, n)
        next_tok = self.worker.wide_chunk_step(req.slot, req.pos, tokens, final,
                                               **({"future_tokens": future} if future > 0 else {}))
        if future > 0:
            self._cone_dirty_slots.add(req.slot)
        else:
            self._cone_dirty_slots.discard(req.slot)
        req.pos += n
        req.prompt_idx += n
        output_tokens = 0
        if req.cancel_event.is_set():
            self._cancel_active(req.slot)
        elif not final:
            if req.pos >= self.worker.ctx:
                req.out_queue.put(("done", ("length", req.gen_count)))
                self._release_slot(req.slot)
        else:
            req.phase = "decode"
            if next_tok in req.stop_ids:
                req.out_queue.put(("done", ("stop", req.gen_count)))
                self._release_slot(req.slot)
            else:
                req.cur_tok = next_tok
                req.gen_count += 1
                req.out_queue.put(("tok", next_tok))
                output_tokens = 1
                if req.gen_count >= req.max_tokens or req.pos >= self.worker.ctx:
                    req.out_queue.put(("done", ("length", req.gen_count)))
                    self._release_slot(req.slot)
        with self._cond:
            self.total_wide_steps += 1
            self.total_wide_tokens += n
            self.total_wide_prefill_positions += n
            self.total_wide_output_tokens += output_tokens
            self.total_wide_chunk_steps += 1
            self.total_wide_chunk_tokens += n
            self.max_batch_seen = max(self.max_batch_seen, 1)
            self.max_wide_slot_id_seen = max(self.max_wide_slot_id_seen, req.slot)

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "active_slots": self.active_count,
                "waiting_requests": self.waiting_count,
                "wide_steps": self.total_wide_steps,
                # Legacy name: successful engine input positions, not completions.
                "wide_tokens": self.total_wide_tokens,
                "wide_prefill_positions": self.total_wide_prefill_positions,
                "wide_decode_positions": self.total_wide_tokens - self.total_wide_prefill_positions,
                "wide_output_tokens": self.total_wide_output_tokens,
                "wide_mtp": getattr(self.worker, "wide_mtp", False),
                "wide_mtp_steps": self.total_wide_mtp_steps,
                "wide_mtp_rows": self.total_wide_mtp_rows,
                "wide_mtp_tokens": self.total_wide_mtp_tokens,
                "wide_chunk_steps": self.total_wide_chunk_steps,
                "wide_chunk_tokens": self.total_wide_chunk_tokens,
                "wide_prefill_chunk": self._prefill_chunk,
                "wide_prefill_burst_chunk": self._prefill_burst_chunk,
                "wide_cache": self._wide_cache,
                "wide_cache_restored_tokens": self.total_wide_cache_restored_tokens,
                "wide_mask": self._wide_mask,
                "max_batch_seen": self.max_batch_seen,
                "wide_slot_packing": self._pack_slots,
                "max_wide_slot_id_seen": self.max_wide_slot_id_seen,
            }

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=5.0)


@dataclass
class ReplicaWorker:
    index: int
    card_spec: str
    engine: EngineWorker
    scheduler: ContinuousBatchScheduler | None
    in_flight: int = 0
    requests_total: int = 0
    tokens_generated: int = 0
    # A second image request can evict this one's registered picture rows.
    image_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Routing hints only. The engine alone decides whether a snapshot can be reused.
    prefixes: collections.OrderedDict[tuple[int, bytes], None] = field(
        default_factory=collections.OrderedDict, init=False, repr=False)

    def generate_with_reason(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Callable[[int], None],
        cancel_event: threading.Event | None = None,
        on_flush: Callable[[], None] | None = None,
        on_prefill: Callable[[int | None], None] | None = None,
        sampling: bytes | None = None,
        requires_f: bool = False,
        json_cmd: bytes | None = None,
        session_id: str = "",
        *,
        on_tx_id: Callable[[int], None] | None = None,
        prepare_prompt_locked: Callable[[list[int]], list[int]] | None = None,
    ) -> tuple[int, str]:
        """on_tx_id: see EngineWorker. Wide slots have no transaction of their own; there cancel_event cancels.

        A multi-slot worker runs some requests exclusively (sampling without wide_sampling, JSON, pictures). Those have
        a transaction and report it.
        """
        if self.scheduler is not None:
            # When wide_cache is enabled, ContinuousBatchScheduler emits ("prefill", restored) once WR runs.
            if ((sampling is None or getattr(self.scheduler, "wide_sampling_enabled", False))
                    and json_cmd is None and not requires_f and prepare_prompt_locked is None
                    and on_prefill is not None
                    and not getattr(self.scheduler, "wide_cache_enabled", False)):
                on_prefill(0)

            def _tok_and_flush(tid: int) -> None:
                on_token(tid)
                if on_flush is not None:
                    on_flush()
            return self.scheduler.generate_with_reason(
                prompt_ids, max_tokens, stop_ids, _tok_and_flush, cancel_event=cancel_event,
                sampling=sampling, on_prefill=on_prefill,
                requires_f=(requires_f or prepare_prompt_locked is not None), json_cmd=json_cmd,
                **({"on_tx_id": on_tx_id} if on_tx_id is not None else {}),
                **({"prepare_prompt_locked": prepare_prompt_locked}
                   if prepare_prompt_locked is not None else {}),
            )
        # Single-slot ultra-low-latency MTP fast path (batched pipe read + batched socket flush!)
        return self.engine.generate_with_reason(
            prompt_ids, max_tokens, stop_ids, on_token, on_flush=on_flush, on_prefill=on_prefill,
            **({"session_id": session_id} if session_id else {}),
            **({"cancel_event": cancel_event} if cancel_event is not None else {}),
            **({"sampling": sampling} if sampling is not None else {}),
            **({"json_cmd": json_cmd} if json_cmd is not None else {}),
            **({"on_tx_id": on_tx_id} if on_tx_id is not None else {}),
            **({"prepare_prompt_locked": prepare_prompt_locked}
               if prepare_prompt_locked is not None else {}),
        )

    def close(self) -> None:
        if self.scheduler is not None:
            self.scheduler.close()
        self.engine.close()


def _extract_dp_affinity_key(
    headers: Any,
    req: Mapping[str, Any] | None,
    *,
    is_chat: bool,
    framing: str | None = None,
) -> str | None:
    """Compute a deterministic session/prefix affinity key for multi-replica DP routing.

    Priority:
      1. Explicit session header (_SESSION_HEADERS: X-Arcane-Session / X-Arcane-Session-Id /
         X-Session-Id / X-OpenAI-Session-Id) or body field `arcane_session`.
      2. Leading conversation prefix (system/developer prompt + first user message) so multi-turn
         Turn 1 -> Turn 2 -> Turn 3 requests of the same conversation share one affinity key while
         concurrent users with distinct Turn-1 prompts spread evenly across replicas.
      3. Leading prompt prefix for raw /v1/completions requests.
    """
    if headers is not None:
        has_get_all = hasattr(headers, "get_all")
        lower_map = (
            {str(k).lower(): v for k, v in headers.items()}
            if (not has_get_all and hasattr(headers, "items"))
            else None
        )
        for hdr in _SESSION_HEADERS:
            raw = headers.get(hdr) if has_get_all else (lower_map.get(hdr.lower()) if lower_map is not None else None)
            if isinstance(raw, str):
                val = raw.strip()
                if val:
                    return f"hdr:{val[:256]}"
    if not isinstance(req, Mapping):
        return None
    raw_body_sess = req.get("arcane_session")
    if isinstance(raw_body_sess, str):
        val = raw_body_sess.strip()
        if val:
            return f"hdr:{val[:256]}"

    def _norm_content(content: Any) -> str:
        if isinstance(content, str):
            return content[:8192]
        if isinstance(content, list):
            parts: list[str] = []
            total = 0
            for item in content:
                if isinstance(item, str):
                    txt = item
                elif isinstance(item, Mapping):
                    txt = str(item.get("text") or item.get("content") or "")
                else:
                    txt = ""
                if txt:
                    take = txt[: max(0, 8192 - total)]
                    parts.append(take)
                    total += len(take)
                    if total >= 8192:
                        break
            return "\n".join(parts)
        return ""

    if is_chat:
        h = hashlib.blake2b(digest_size=12, person=(framing or "dp")[:16].encode("ascii", errors="ignore"))
        got_signal = False
        sys_top = req.get("system")
        if sys_top:
            h.update(b"S:")
            h.update(_norm_content(sys_top).encode("utf-8", errors="ignore"))
            got_signal = True
        msgs = req.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if not isinstance(msg, Mapping):
                    continue
                role = str(msg.get("role") or "").strip().lower()
                if role in ("system", "developer"):
                    h.update(b"|S:")
                    h.update(_norm_content(msg.get("content")).encode("utf-8", errors="ignore"))
                    got_signal = True
                elif role == "user":
                    h.update(b"|U:")
                    h.update(_norm_content(msg.get("content")).encode("utf-8", errors="ignore"))
                    got_signal = True
                    break
        return f"chat:{h.hexdigest()}" if got_signal else None

    prompt = req.get("prompt")
    if isinstance(prompt, str) and prompt:
        h = hashlib.blake2b(digest_size=12, person=(framing or "dp")[:16].encode("ascii", errors="ignore"))
        h.update(prompt[:512].encode("utf-8", errors="ignore"))
        return f"cmpl:{h.hexdigest()}"
    return None


class ReplicaPool:
    """Prefer a warm unsaturated worker for session/prefix affinity; fall back cleanly on saturation."""

    _PREFIX_LIMIT = 256
    _BLOCK_TOKENS = 32
    _AFFINITY_LIMIT = 4096

    def __init__(self, replicas: list[ReplicaWorker]) -> None:
        if not replicas:
            raise ValueError("ReplicaPool requires at least one replica")
        self.replicas = replicas
        self.lock = threading.Lock()
        self._parking = False
        self.last_unpark_was_retired: bool | None = None
        self._affinity_map: collections.OrderedDict[str, int] = collections.OrderedDict()
        self._sticky_hits: int = 0
        self._sticky_fallbacks: int = 0
        self.host_cache_budget: Any = None

    @property
    def primary(self) -> ReplicaWorker:
        return self.replicas[0]

    @staticmethod
    def _retired(replica: ReplicaWorker) -> bool:
        engine = replica.engine
        proc = getattr(engine, "proc", None)
        # Popen returns an integer for every exit, including success and signals.
        return getattr(engine, "broken", False) is True or (
            proc is not None and isinstance(proc.poll(), int)
        )

    @staticmethod
    def _usable(replica: ReplicaWorker) -> bool:
        """Poll under the pool lock. Keep retired workers for diagnostics and shutdown."""
        if ReplicaPool._retired(replica):
            replica.engine.ready, replica.engine.broken = False, True
            return False
        return bool(getattr(replica.engine, "ready", True))

    def all_retired(self) -> bool:
        """Not-ready alone is not terminal; an idle or recovering child may still become ready."""
        with self.lock:
            return all(self._retired(replica) for replica in self.replicas)

    @staticmethod
    def _prefix_keys(ids: list[int], ends: set[int], framing: str | None = None) -> list[tuple[int, bytes]]:
        """Hash cumulative token blocks in one pass, outside the pool lock."""
        if not ends:
            return []
        tokens = memoryview(array("i", ids))
        digest = hashlib.blake2b(digest_size=16, person=(framing or "").encode("ascii"))
        keys = []
        start = 0
        for end in sorted(ends):
            digest.update(tokens[start:end])
            keys.append((end, digest.digest()))
            start = end
        return keys

    def remember_prompt(self, replica: ReplicaWorker, prompt_ids: list[int], *, framing: str | None = None) -> None:
        if not prompt_ids or len(self.replicas) == 1:
            return
        # Keep the exact end even for a partial block. Sample longer prompts at
        # coarser block boundaries so one large context cannot evict the whole LRU.
        step = self._BLOCK_TOKENS
        while step * 64 < len(prompt_ids):
            step *= 2
        keys = self._prefix_keys(prompt_ids, {*range(step, len(prompt_ids), step), len(prompt_ids)}, framing)
        with self.lock:
            for key in keys:
                replica.prefixes[key] = None
                replica.prefixes.move_to_end(key)
                if len(replica.prefixes) > self._PREFIX_LIMIT:
                    replica.prefixes.popitem(last=False)

    def acquire(self, prompt_ids: list[int] | None = None, *,
                current: ReplicaWorker | None = None, framing: str | None = None,
                affinity_key: str | None = None) -> ReplicaWorker:
        """Acquire or atomically transfer the reservation used for native tokenization."""
        keys = []
        if prompt_ids and len(self.replicas) > 1:
            # Include previous partial blocks so a growing turn can match them.
            with self.lock:
                ends = {n for r in self.replicas for n, _ in r.prefixes if n <= len(prompt_ids)}
            keys = self._prefix_keys(prompt_ids, ends, framing)

        with self.lock:
            if getattr(self, "_parking", False):
                raise WorkerUnavailable("ReplicaPool is parking or unparking")
            affinity_map = getattr(self, "_affinity_map", None)
            preferred_idx: int | None = None
            if affinity_key and affinity_map is not None and len(self.replicas) > 1:
                preferred_idx = affinity_map.get(affinity_key)

            def rank(r: ReplicaWorker) -> tuple[int, int, int, int, int, int, int]:
                load = r.in_flight - int(r is current)
                cap = max(1, int(getattr(r.engine, "slots", 1) or 1))
                saturated = int(load >= cap)
                is_sticky = -1 if (preferred_idx is not None and r.index == preferred_idx and not saturated) else 0
                match = next((k[0] for k in reversed(keys) if k in r.prefixes), 0)
                unsaturated_match = -match if not saturated else 0
                return saturated, unsaturated_match, is_sticky, load, -match, r.requests_total - int(r is current), r.index

            chosen = min(
                (r for r in self.replicas if self._usable(r)),
                key=rank,
                default=None,
            )
            if chosen is None:
                raise WorkerUnavailable("No usable replicas remain, restart the worker")
            if current is not None:
                current.in_flight -= 1
                current.requests_total -= 1
            for key in reversed(keys):
                if key in chosen.prefixes:
                    chosen.prefixes.move_to_end(key)
                    break
            if affinity_key and affinity_map is not None and len(self.replicas) > 1:
                if preferred_idx is not None:
                    if current is None:
                        if chosen.index == preferred_idx:
                            self._sticky_hits = int(getattr(self, "_sticky_hits", 0)) + 1
                            affinity_map.move_to_end(affinity_key)
                        else:
                            self._sticky_fallbacks = int(getattr(self, "_sticky_fallbacks", 0)) + 1
                            # If the preferred replica retired, rebind affinity to the healthy replacement;
                            # if it was merely saturated, preserve its warm binding for the next turn.
                            pref_rep = next((r for r in self.replicas if r.index == preferred_idx), None)
                            if pref_rep is None or not self._usable(pref_rep):
                                affinity_map[affinity_key] = chosen.index
                                affinity_map.move_to_end(affinity_key)
                    elif chosen.index != preferred_idx:
                        # Post-tokenization prefix match moved this request to the actual warm replica:
                        # align the session binding without counting a fallback.
                        affinity_map[affinity_key] = chosen.index
                        affinity_map.move_to_end(affinity_key)
                else:
                    affinity_map[affinity_key] = chosen.index
                    affinity_map.move_to_end(affinity_key)
                    if len(affinity_map) > self._AFFINITY_LIMIT:
                        affinity_map.popitem(last=False)
            chosen.in_flight += 1
            chosen.requests_total += 1
            return chosen

    def acquire_pinned(
        self,
        worker_id: str,
        *,
        worker_pid: int | None = None,
        worker_generation: int | None = None,
        current: ReplicaWorker | None = None,
    ) -> ReplicaWorker:
        """Acquire or transfer a lease strictly to the replica owning process-local picture IDs (#796).

        Never silently falls back to a foreign replica when the owning replica is busy, retired,
        replaced, or restarted with a different PID or generation.
        """
        owner = {
            "worker_id": worker_id,
            "worker_pid": worker_pid,
            "worker_generation": worker_generation,
        }
        with self.lock:
            if getattr(self, "_parking", False):
                raise WorkerUnavailable("ReplicaPool is parking or unparking")
            chosen = next(
                (r for r in self.replicas if self._usable(r) and _worker_matches_identity(r.engine, owner)),
                None,
            )
            if chosen is None:
                raise WorkerUnavailable(
                    f"Pinned video worker {worker_id!r} (pid={worker_pid}, gen={worker_generation}) "
                    "is unavailable, retired, or restarted"
                )
            effective_load = chosen.in_flight - int(chosen is current)
            capacity = max(1, int(getattr(chosen.engine, "slots", 1) or 1))
            if effective_load >= capacity:
                raise WorkerUnavailable(
                    f"Pinned video worker {worker_id!r} is busy (in_flight={effective_load}, slots={capacity}); "
                    "refusing cross-replica fallback with foreign picture IDs"
                )
            if current is not None and current is not chosen:
                current.in_flight = max(0, current.in_flight - 1)
                current.requests_total = max(0, current.requests_total - 1)
            if chosen is not current:
                chosen.in_flight += 1
                chosen.requests_total += 1
            return chosen

    def release(self, replica: ReplicaWorker, gen_tokens: int = 0) -> None:
        with self.lock:
            replica.in_flight = max(0, replica.in_flight - 1)
            replica.tokens_generated += max(0, gen_tokens)

    def health_summary(self) -> dict[str, Any]:
        # A routed request can land on any replica. Advertise shared values
        # here and retain each worker's full advertisement in replica_status.
        with self.lock:
            rep_status = []
            live_caps = []
            total_in_flight = 0
            total_slots = 0
            for r in self.replicas:
                ready = self._usable(r)
                caps = getattr(r.engine, "capabilities", {})
                if ready:
                    live_caps.append(caps)
                    total_slots += r.engine.slots
                total_in_flight += r.in_flight
                st: dict[str, Any] = {
                    "index": r.index,
                    "cards": r.card_spec,
                    "ready": ready,
                    "capabilities": _health_capabilities(caps),
                    "kv_layout": _worker_kv_layout(r.engine),
                    "kv_scale": getattr(r.engine, "observed_kv_scale", None),
                    "slots": r.engine.slots,
                    "in_flight": r.in_flight,
                    "requests_total": r.requests_total,
                    "tokens_generated": r.tokens_generated,
                    "continuous_batching": r.scheduler is not None,
                }
                if r.scheduler is not None:
                    st.update(r.scheduler.stats())
                rep_status.append(st)
        common_caps = {k: v for k, v in live_caps[0].items()
                       if all(caps.get(k) == v for caps in live_caps[1:])} if live_caps else {}
        primary_eng = self.replicas[0].engine if self.replicas else None
        prefill_timeout_s = _worker_prefill_stall_timeout_s(primary_eng) if primary_eng is not None else None
        live_mem_available_mib = _read_mem_available_mib()
        host_cache_budget_payload: dict[str, Any] | None = None
        if getattr(self, "host_cache_budget", None) is not None:
            host_cache_budget_payload = self.host_cache_budget.to_dict()
            host_cache_budget_payload["live_mem_available_mib"] = live_mem_available_mib
        return {
            "capabilities": _health_capabilities(common_caps),
            "replicas": len(self.replicas),
            "ready_replicas": len(live_caps),
            "total_slots": total_slots,
            "in_flight": total_in_flight,
            "sticky_hits": int(getattr(self, "_sticky_hits", 0)),
            "sticky_fallbacks": int(getattr(self, "_sticky_fallbacks", 0)),
            "continuous_batching": any(st["ready"] and st["continuous_batching"] for st in rep_status),
            "wide_mtp": any(st["ready"] and st.get("wide_mtp", False) for st in rep_status),
            "wide_mtp_steps": sum(st.get("wide_mtp_steps", 0) for st in rep_status),
            "wide_mtp_rows": sum(st.get("wide_mtp_rows", 0) for st in rep_status),
            "wide_mtp_tokens": sum(st.get("wide_mtp_tokens", 0) for st in rep_status),
            "replica_status": rep_status,
            "prefill_stall_timeout_s": prefill_timeout_s,
            "live_mem_available_mib": live_mem_available_mib,
            **({"host_cache_budget": host_cache_budget_payload}
               if host_cache_budget_payload is not None else {}),
        }

    def _replica_supports_park(self, replica: ReplicaWorker) -> bool:
        engine = replica.engine
        if self._retired(replica) or getattr(engine, "broken", False):
            return False
        attr = getattr(engine, "supports_park", None)
        try:
            return bool(attr() if callable(attr) else attr)
        except Exception:
            return False

    def supports_park(self) -> bool:
        with self.lock:
            if not self.replicas or getattr(self, "_parking", False):
                return False
            return all(self._replica_supports_park(r) for r in self.replicas)

    def park(self, timeout_s: float = 30.0) -> tuple[int, float]:
        """Park every idle live worker into warm RAM. Rejects a pool with in-flight work."""
        budget = _validated_park_timeout(timeout_s)
        deadline = time.monotonic() + budget
        with self.lock:
            if getattr(self, "_parking", False):
                raise RuntimeError("ReplicaPool park/unpark already in progress")
            if any(r.in_flight > 0 for r in self.replicas):
                raise RuntimeError("cannot park a busy ReplicaPool with in-flight work")
            if not self.replicas or not all(self._replica_supports_park(r) for r in self.replicas):
                raise RuntimeError("ReplicaPool workers do not support PARK")
            self._parking = True
        total_bytes, total_ms = 0, 0.0
        try:
            for r in self.replicas:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError("ReplicaPool PARK timed out")
                nbytes, ms = r.engine.park(timeout_s=remaining)
                total_bytes += int(nbytes)
                total_ms += float(ms)
            return total_bytes, total_ms
        except BaseException as exc:
            # A half-parked pool splits state between VRAM and host RAM: close it best-effort.
            try:
                self.close()
            except BaseException as close_exc:
                print(f"[universal_server] ERROR closing ReplicaPool after PARK failure: {close_exc}",
                      file=sys.stderr, flush=True)
            if isinstance(exc, Exception):
                raise RuntimeError(f"ReplicaPool PARK failed: {exc}") from exc
            raise
        finally:
            with self.lock:
                self._parking = False

    def unpark(self, timeout_s: float = 30.0) -> float:
        """Unpark every non-retired worker back to VRAM. Returns total elapsed ms."""
        budget = _validated_park_timeout(timeout_s)
        deadline = time.monotonic() + budget
        with self.lock:
            if getattr(self, "_parking", False):
                raise RuntimeError("ReplicaPool park/unpark already in progress")
            if any(r.in_flight > 0 for r in self.replicas):
                raise RuntimeError("cannot unpark a busy ReplicaPool with in-flight work")
            live = [r for r in self.replicas if not self._retired(r)]
            if not live:
                raise RuntimeError("ReplicaPool has no live workers to unpark")
            if len(live) != len(self.replicas):
                retired_count = len(self.replicas) - len(live)
                raise RuntimeError(
                    f"ReplicaPool cannot unpark: {retired_count} of {len(self.replicas)} replicas are retired")
            self.last_unpark_was_retired = None
            self._parking = True
        total_ms = 0.0
        try:
            for r in live:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError("ReplicaPool UNPARK timed out")
                total_ms += float(r.engine.unpark(timeout_s=remaining))
            self.last_unpark_was_retired = None
            return total_ms
        except BaseException as exc:
            was_retired = self.all_retired()
            self.last_unpark_was_retired = was_retired
            try:
                self.close()
            except BaseException as close_exc:
                print(f"[universal_server] ERROR closing ReplicaPool after UNPARK failure: {close_exc}",
                      file=sys.stderr, flush=True)
            if isinstance(exc, Exception):
                raise RuntimeError(f"ReplicaPool UNPARK failed: {exc}") from exc
            raise
        finally:
            with self.lock:
                self._parking = False

    def close(self) -> None:
        for r in self.replicas:
            r.close()


def _read_mem_total_mib() -> int | None:
    try:
        with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return max(1, int(parts[1]) // 1024)
    except (OSError, ValueError):
        pass
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                return max(1, (pages * page_sz) // (1024 * 1024))
        except (OSError, ValueError):
            pass
    return None


def _is_qwen4_checkpoint(expected_arch: str, model_path: str | Path = "") -> bool:
    if expected_arch == "qwen4exp":
        return True
    if expected_arch or not model_path:
        return False
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return False
    if not isinstance(cfg, dict):
        return False
    top = str(cfg.get("model_type") or "").strip().lower()
    if top in ("qwen4exp", "qwen4_moe", "qwen4_moe_text"):
        return True
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        sub = str(tc.get("model_type") or "").strip().lower()
        if sub in ("qwen4exp", "qwen4_moe", "qwen4_moe_text"):
            return True
    return False


def _wide_slot_ctx_default_env(
    expected_arch: str,
    slots: int,
    ctx: int,
    environ: Mapping[str, str],
    model_path: str | Path = "",
) -> dict[str, str]:
    """Propagate --ctx as B70_WIDE_SLOT_CTX for wide Qwen4 replicas unless set explicitly."""
    if slots <= 1 or ctx <= 2048 or "B70_WIDE_SLOT_CTX" in environ:
        return {}
    if not _is_qwen4_checkpoint(expected_arch, model_path):
        return {}
    return {"B70_WIDE_SLOT_CTX": str(ctx)}


def _import_host_ram_module() -> Any:
    try:
        if __package__:
            from . import host_ram as _hr
        else:
            import host_ram as _hr  # type: ignore
        return _hr
    except ImportError:
        return None


def _build_worker_proc_env(
    base_env: Mapping[str, str],
    *,
    extra_env: Mapping[str, str] | None = None,
    env_override: Mapping[str, str] | None = None,
    canonical_env: Mapping[str, str] | None = None,
    expected_auto_caps: tuple[int, ...] | None = None,
    mtp_adaptive: bool = False,
    mtp_tau: float | None = None,
    mtp_tau_cum: float | None = None,
    p2p: str | None = None,
    engine_bin: str = "",
    expected_arch: str = "",
) -> dict[str, str]:
    """Build a child engine process environment with atomic host-cache env normalization (#804).

    When `canonical_env` is supplied (as by `_spawn_replicas`), uses that single pre-normalized
    effective mapping verbatim for all host-cache keys so `/health` and every spawned child worker
    are guaranteed 100% in lockstep (including bare inherited `planner_auto` overrides). Otherwise,
    applies `env_override` onto `base_env`, fills non-host-cache defaults from `extra_env`, and
    atomically normalizes `B70_HOST_CACHE_MB`, `B70_HOST_CACHE_SOURCE`, and
    `B70_HOST_CACHE_PLANNER_MB` via `host_ram.normalize_host_cache_env()`.
    """
    hc_keys = ("B70_HOST_CACHE_MB", "B70_HOST_CACHE_SOURCE", "B70_HOST_CACHE_PLANNER_MB")
    if canonical_env is not None:
        proc_env = dict(canonical_env)
        if extra_env:
            for k, v in extra_env.items():
                if k not in hc_keys:
                    proc_env.setdefault(k, v)
    else:
        proc_env = dict(base_env)
        if env_override:
            proc_env.update(env_override)

        auto_cap_mib: int | None = None
        if extra_env:
            for k, v in extra_env.items():
                if k not in hc_keys:
                    proc_env.setdefault(k, v)
            extra_mb = extra_env.get("B70_HOST_CACHE_MB")
            extra_src = str(extra_env.get("B70_HOST_CACHE_SOURCE", "")).strip().lower()
            if extra_mb is not None and extra_src in ("auto", "planner_auto", "default_auto"):
                try:
                    auto_cap_mib = int(str(extra_mb))
                except ValueError:
                    auto_cap_mib = None
            elif extra_mb is not None and proc_env.get("B70_HOST_CACHE_MB", "") == "":
                # Direct non-planner caller supplying an explicit extra_env default when unset/empty.
                proc_env["B70_HOST_CACHE_MB"] = str(extra_mb)

        _hr = _import_host_ram_module()
        if _hr is not None:
            proc_env = _hr.normalize_host_cache_env(
                proc_env,
                auto_cap_mib=auto_cap_mib,
                expected_auto_caps=expected_auto_caps,
            )
        elif auto_cap_mib is not None and proc_env.get("B70_HOST_CACHE_MB", "") == "":
            proc_env["B70_HOST_CACHE_MB"] = str(auto_cap_mib)
            proc_env["B70_HOST_CACHE_SOURCE"] = "planner_auto"
            proc_env["B70_HOST_CACHE_PLANNER_MB"] = str(auto_cap_mib)

    # Forward resolved/clamped #804 B70_HOST_CACHE_MB into Inkling INK_SNAP_MAX_MB / INK_SNAP=0
    # ONLY when launching an Inkling arch and the user did not explicitly set INK_SNAP_MAX_MB / INK_SNAP.
    if str(expected_arch or "").strip().lower() in INKLING2_ARCHS:
        _hr_snap = _import_host_ram_module()
        if _hr_snap is not None and hasattr(_hr_snap, "resolve_model_snapshot_env_forwarding"):
            snap_fwd, _ = _hr_snap.resolve_model_snapshot_env_forwarding(
                proc_env,
                arch=expected_arch,
                expected_auto_caps=expected_auto_caps,
            )
            for sk, sv in snap_fwd.items():
                if proc_env.get(sk, "") == "":
                    proc_env[sk] = sv

    # Forward adaptive MTP hints via env too for graceful compatibility with Wave-4A builds
    if mtp_adaptive:
        proc_env.setdefault("B70_MTP_ADAPTIVE", "1")
    if mtp_tau is not None:
        proc_env.setdefault("B70_MTP_TAU", str(mtp_tau))
    if mtp_tau_cum is not None:
        proc_env.setdefault("B70_MTP_TAU_CUM", str(mtp_tau_cum))
    if p2p is not None:
        proc_env["B70_TP_P2P"] = "0" if p2p == "off" else "1"
    if engine_bin:
        _prepend_bundled_lib_dir(proc_env, engine_bin)
    return proc_env


def _multi_replica_default_env(
    num_replicas: int,
    slots: int,
    environ: Mapping[str, str],
    mem_total_mib: int | None = None,
    *,
    mem_available_mib: int | None = None,
    floor_mib: int = 1024,
) -> dict[str, str]:
    """Scale unset per-replica host-RAM caches on low-RAM / tight-headroom hosts to avoid earlyoom kills.

    Matches native `xe2_host_cache.hpp:parse_host_cache_env()` verbatim:
      - `B70_HOST_CACHE` disables only on exact lowercased `"0"`, `"false"`, `"off"` (no strip, no `"no"`).
      - `B70_HOST_CACHE_MB` absent or exact `""` is treated as unset.
      - Non-empty `B70_HOST_CACHE_MB` (valid or invalid such as `"448 "` / `"   "`) is never overwritten.
    When `mem_available_mib` is provided, clamps the automatic unset `B70_HOST_CACHE_MB` strictly downward
    to `min(legacy_default, floor(max(0, mem_available_mib - floor_mib) / num_replicas))` (0 allowed),
    without ever altering explicit `B70_HOST_CACHE_MB` or `B70_HOST_CACHE` disable overrides (#804).
    """
    n_rep = max(1, int(num_replicas))
    total_mib = _read_mem_total_mib() if mem_total_mib is None else mem_total_mib
    low_ram_multi = n_rep >= 2 and total_mib is not None and total_mib < 32768
    out: dict[str, str] = {}
    if low_ram_multi and "B70_PLE_CACHE_ROWS" not in environ:
        out["B70_PLE_CACHE_ROWS"] = str(max(32768, 262144 // n_rep))
    _hr = _import_host_ram_module()
    if _hr is not None:
        host_cache_disabled = _hr.is_host_cache_disabled(environ)
    else:
        raw_flag = environ.get("B70_HOST_CACHE")
        host_cache_disabled = (raw_flag is not None and str(raw_flag).lower() in ("0", "false", "off"))
    raw_mb_val = environ.get("B70_HOST_CACHE_MB")
    host_cache_mb_unset = raw_mb_val is None or str(raw_mb_val) == ""
    if host_cache_mb_unset and not host_cache_disabled:
        legacy = min(448, max(256, (total_mib // 5) // n_rep)) if low_ram_multi else 1024
        if mem_available_mib is not None:
            remaining = max(0, mem_available_mib - max(0, floor_mib))
            clamped = min(legacy, remaining // n_rep)
            if low_ram_multi or clamped < legacy:
                out["B70_HOST_CACHE_MB"] = str(clamped)
        elif low_ram_multi:
            out["B70_HOST_CACHE_MB"] = str(legacy)
    return out


def _read_mem_available_mib() -> int | None:
    try:
        with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return max(0, int(parts[1]) // 1024)
    except (OSError, ValueError):
        return None
    return None


def _worker_prefill_stall_timeout_s(eng: Any) -> float | None:
    """Return the active effective prefill stall timeout (seconds) for /health telemetry."""
    if eng is None:
        return None
    fn = getattr(eng, "_effective_prefill_stall_timeout", None)
    if callable(fn):
        return fn()
    explicit = getattr(eng, "_prefill_stall_timeout", None)
    if explicit is not None:
        return float(explicit)
    ctx = getattr(eng, "ctx", 0)
    if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
        return default_prefill_stall_timeout(ctx, getattr(eng, "_stall_timeout", _DEFAULT_STALL_TIMEOUT))
    return None


def _plan_server_host_cache_budget(
    num_replicas: int,
    environ: Mapping[str, str],
    *,
    mem_available_mib: int | None = None,
    mem_total_mib: int | None = None,
    kv: str = "",
    ctx: int = 0,
    expected_arch: str = "",
    ep_ranks: int = 6,
) -> tuple[Any, dict[str, str]]:
    """Evaluate aggregate host KV cache budget (and advisory-only DSV4.1 1M FP4 guidance) via host_ram.py."""
    try:
        if __package__:
            from . import host_ram as _hr
        else:
            import host_ram as _hr  # type: ignore
    except ImportError:
        return None, {}
    avail = _read_mem_available_mib() if mem_available_mib is None else mem_available_mib
    total = _read_mem_total_mib() if mem_total_mib is None else mem_total_mib
    if num_replicas == 1 and str(expected_arch or "").strip().lower() == "deepseek41":
        return _hr.plan_deepseek41_host_cache_sizing(
            environ=environ,
            ctx_tokens=ctx,
            kv=kv,
            ep_ranks=max(1, ep_ranks),
            mem_available_mib=avail,
            mem_total_mib=total,
        )
    return _hr.plan_multi_replica_host_cache(
        num_replicas=max(1, num_replicas),
        environ=environ,
        mem_available_mib=avail,
        mem_total_mib=total,
        kv=kv,
        ctx_tokens=ctx,
        arch=expected_arch,
    ), {}


def _read_mem_available_gib() -> float | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def _replica_load_workers(num_replicas: int, mem_available_gib: float | None = None) -> int:
    """Bound concurrent replica startup to prevent host RAM spikes / earlyoom."""
    if num_replicas <= 1:
        return 1
    raw = os.environ.get("B70_REPLICA_LOAD_WORKERS", "").strip()
    if raw:
        try:
            n = int(raw)
        except ValueError as exc:
            raise ValueError(f"B70_REPLICA_LOAD_WORKERS must be a positive integer (got {raw!r})") from exc
        if n < 1:
            raise ValueError(f"B70_REPLICA_LOAD_WORKERS must be a positive integer (got {raw!r})")
        return min(num_replicas, n)
    if num_replicas <= 2:
        return num_replicas
    avail = _read_mem_available_gib() if mem_available_gib is None else mem_available_gib
    if avail is not None:
        if avail < 6.0:
            return 1
        if avail < 12.0:
            return 2
    return num_replicas


def _spawn_replicas(
    *,
    engine_bin: str,
    on_card: str | None,
    card_groups: list[str],
    gguf: str,
    ctx: int,
    kv: str,
    mtp: int,
    slots: int,
    ple: str,
    mtp_adaptive: bool,
    mtp_tau: float | None,
    mtp_tau_cum: float | None,
    dflash: str = "",
    dflash_spec: int = 7,
    mode: str = "lossless",
    speed_topk: int | None = None,
    speed_delta: float | None = None,
    decode_wire: str | None = None,
    p2p: str | None = None,
    draft: str = "",
    vision: str = "",
    audio: str = "",
    tts: str = "",
    token2wav: str = "",
    mtp_weights: str | None = None,
    lookup: int | None = None,
    startup_cancel: threading.Event | None = None,
    prefix_cache_dir: str | None = None,
    prefix_cache_max_bytes: int | None = None,
    drain_timeout: float = _DEFAULT_DRAIN_TIMEOUT,
    stall_timeout: float = _DEFAULT_STALL_TIMEOUT,
    prefill_stall_timeout: float | None = None,
    embed_host: bool | None = None,
    moe_host_gb: str | None = None,
    xeh: str | None = None,
    prefill_borrow: bool | None = None,
    expected_arch: str = "",
    env_override: Mapping[str, str] | None = None,
) -> ReplicaPool:
    environ = {**os.environ, **env_override} if env_override else os.environ
    avail_mib = _read_mem_available_mib()
    total_mib = _read_mem_total_mib()
    default_env = _multi_replica_default_env(
        len(card_groups),
        slots,
        environ,
        mem_total_mib=total_mib,
        mem_available_mib=avail_mib,
    )
    if default_env:
        summary = " ".join(f"{k}={v}" for k, v in sorted(default_env.items()))
        print(f"[universal_server] Multi-replica low-RAM defaults ({len(card_groups)} replicas): {summary}",
              file=sys.stderr, flush=True)
    auto_cap_mib: int | None = None
    if "B70_HOST_CACHE_MB" in default_env and (environ.get("B70_HOST_CACHE_MB") in (None, "")):
        auto_cap_mib = int(default_env["B70_HOST_CACHE_MB"])
        default_env["B70_HOST_CACHE_SOURCE"] = "planner_auto"
        default_env["B70_HOST_CACHE_PLANNER_MB"] = default_env["B70_HOST_CACHE_MB"]
    _hr = _import_host_ram_module()
    if _hr is not None:
        n_rep = max(1, len(card_groups))
        exp_caps = (
            _hr.default_multi_replica_host_cache_mib(n_rep, total_mib),
            _hr.default_multi_replica_host_cache_mib(n_rep, total_mib, mem_available_mib=avail_mib),
        )
        effective_cache_env = _hr.normalize_host_cache_env(
            environ, auto_cap_mib=auto_cap_mib, expected_auto_caps=exp_caps,
        )
    else:
        effective_cache_env = {**environ, **default_env} if auto_cap_mib is not None else dict(environ)
    eff_arch = expected_arch or gguf_architecture(gguf)
    ep_ranks = len([c for c in card_groups[0].split(",") if c.strip()]) if card_groups else 1
    host_cache_budget, _ = _plan_server_host_cache_budget(
        len(card_groups),
        effective_cache_env,
        mem_available_mib=avail_mib,
        mem_total_mib=total_mib,
        kv=kv,
        ctx=ctx,
        expected_arch=eff_arch,
        ep_ranks=ep_ranks,
    )
    if _hr is not None and hasattr(_hr, "resolve_model_snapshot_env_forwarding") and eff_arch in INKLING2_ARCHS:
        hc_cap_mib = (
            None
            if host_cache_budget is None or host_cache_budget.invalid_env_error is not None
            else host_cache_budget.per_replica_cap_mib
        )
        hc_disabled_flag = (
            None
            if host_cache_budget is None
            else (host_cache_budget.status == "disabled")
        )
        snap_fwd, _ = _hr.resolve_model_snapshot_env_forwarding(
            effective_cache_env,
            arch=eff_arch,
            resolved_per_replica_mib=hc_cap_mib,
            host_cache_disabled=hc_disabled_flag,
            cap_source=(host_cache_budget.cap_source if host_cache_budget is not None else None),
            expected_auto_caps=exp_caps,
        )
        if snap_fwd:
            effective_cache_env = dict(effective_cache_env)
            for sk, sv in snap_fwd.items():
                if effective_cache_env.get(sk, "") == "":
                    effective_cache_env[sk] = sv
            fwd_summary = " ".join(f"{k}={v}" for k, v in sorted(snap_fwd.items()))
            print(
                f"[universal_server] Inkling snapshot budget forwarded from #804 host cache: {fwd_summary}",
                file=sys.stderr,
                flush=True,
            )
    if host_cache_budget is not None and host_cache_budget.warning:
        print(f"[universal_server] WARNING: {host_cache_budget.warning}", file=sys.stderr, flush=True)
    wide_ctx_env = _wide_slot_ctx_default_env(expected_arch, slots, ctx, environ, model_path=gguf)
    if wide_ctx_env:
        default_env.update(wide_ctx_env)
        print(f"[universal_server] Wide Qwen4 default: B70_WIDE_SLOT_CTX={wide_ctx_env['B70_WIDE_SLOT_CTX']} "
              f"(slots={slots}, ctx={ctx}; set B70_WIDE_SLOT_CTX explicitly to override)",
              file=sys.stderr, flush=True)

    def _build_one(idx: int, cspec: str) -> ReplicaWorker:
        first_card = int(cspec.split(",")[0]) if cspec.split(",")[0].isdigit() else 0
        eng = EngineWorker(
            engine_bin,
            on_card,
            first_card,
            cspec,
            gguf,
            ctx,
            kv,
            mtp=mtp,
            slots=slots,
            ple=ple,
            mtp_weights=mtp_weights,
            mtp_adaptive=mtp_adaptive,
            mtp_tau=mtp_tau,
            mtp_tau_cum=mtp_tau_cum,
            dflash=dflash,
            dflash_spec=dflash_spec,
            mode=mode,
            speed_topk=speed_topk,
            speed_delta=speed_delta,
            decode_wire=decode_wire,
            p2p=p2p,
            embed_host=embed_host,
            moe_host_gb=moe_host_gb,
            xeh=xeh,
            prefill_borrow=prefill_borrow,
            draft=draft,
            vision=vision,
            audio=audio,
            tts=tts,
            token2wav=token2wav,
            lookup=lookup,
            startup_cancel=startup_cancel,
            prefix_cache_dir=prefix_cache_dir,
            prefix_cache_max_bytes=prefix_cache_max_bytes,
            drain_timeout=drain_timeout,
            stall_timeout=stall_timeout,
            prefill_stall_timeout=prefill_stall_timeout,
            **({"extra_env": default_env} if default_env else {}),
            **({"env_override": env_override} if env_override else {}),
            canonical_env=effective_cache_env,
        )
        try:
            # The GGUF determined the FP16 KV and draft options before
            # launch. Check each worker, including non-primary replicas.
            if expected_arch in ("deepseek41", "muse-glimmer") and eng.arch != expected_arch:
                raise RuntimeError(f"Replica {idx} on cards {cspec} did not confirm arch={expected_arch} "
                                   f"(@@READY reported {eng.arch!r}). Rebuild the worker.")
            sched = ContinuousBatchScheduler(eng) if eng.slots > 1 else None
        except BaseException:
            # A worker that never returned cannot be recovered from its future.
            try:
                eng.close()
            except Exception as exc:
                print(f"[universal_server] replica cleanup failed: {exc}", file=sys.stderr, flush=True)
            raise
        return ReplicaWorker(index=idx, card_spec=cspec, engine=eng, scheduler=sched)

    if len(card_groups) == 1:
        pool = ReplicaPool([_build_one(0, card_groups[0])])
        pool.host_cache_budget = host_cache_budget
        return pool

    replicas: list[ReplicaWorker | None] = [None] * len(card_groups)
    futs: dict[concurrent.futures.Future[ReplicaWorker], int] = {}
    load_workers = _replica_load_workers(len(card_groups))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=load_workers) as ex:
            for idx, group in enumerate(card_groups):
                futs[ex.submit(_build_one, idx, group)] = idx
            for fut in concurrent.futures.as_completed(futs):
                replicas[futs[fut]] = fut.result()
    except BaseException:
        # The executor has joined its threads. Some successful workers may
        # have completed after as_completed() stopped at the first failure.
        for fut in futs:
            if fut.cancelled() or fut.exception() is not None:
                continue
            try:
                fut.result().close()
            except Exception as exc:
                print(f"[universal_server] replica cleanup failed: {exc}", file=sys.stderr, flush=True)
        raise
    pool = ReplicaPool([r for r in replicas if r is not None])
    pool.host_cache_budget = host_cache_budget
    return pool


VISION_HELPER_MODES = ("auto", "ocr", "ui", "describe")
_HELPER_PROMPTS = {
    "ocr": ("Transcribe all visible text in this image verbatim, in reading order, preserving line breaks "
            "and table structure. Output only the transcribed text."),
    "ui": ("You are the eyes of a text-only assistant controlling a browser or desktop UI. This image is "
           "{w}x{h} pixels.\n1. OCR: transcribe all visible text verbatim in reading order.\n"
           "2. UI elements: list every interactive element (button, link, input, checkbox, tab, menu, icon) "
           "as `- <role> \"<label>\" at [x, y]`, where x, y is the element centre in image pixels.\n"
           "3. Summary: one sentence describing the screen and its state."),
    "describe": ("Describe this image in detail: subjects, objects, layout, colours, any visible text "
                 "(quoted verbatim) and anything notable."),
}


def _encode_helper_image(width: int, height: int, pixels: bytes) -> str:
    try:
        from PIL import Image
    except ImportError:
        ppm = f"P6\n{width} {height}\n255\n".encode() + pixels
        return "data:image/x-portable-pixmap;base64," + base64.b64encode(ppm).decode()
    buf = io.BytesIO()
    Image.frombytes("RGB", (width, height), pixels).save(buf, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _visible_card_count() -> int:
    raw = os.environ.get("ARCANE_B70_CARD_COUNT", "")
    if raw.isdigit():
        return int(raw)
    try:
        return len([n for n in os.listdir("/dev/dri") if n.startswith("renderD")])
    except OSError:
        return 0


def default_helper_card(card_groups: list[str]) -> int:
    """The lowest card index no primary replica uses (an explicit --vision-helper-card always wins)."""
    used = {int(c) for group in card_groups for c in group.split(",") if c.strip().isdigit()}
    count = _visible_card_count()
    for card in range(max(count, max(used, default=-1) + 2)):
        if card not in used and (count == 0 or card < count):
            return card
    raise ValueError("No unused card for the managed --vision-helper; pass --vision-helper-card")


def resolve_helper_spec(spec: str) -> tuple[str, str]:
    """Resolve '<model.gguf>::<mmproj.gguf>' or a b70 catalog ID (with a local mmproj) to two paths."""
    if "::" in spec:
        model, mmproj = (part.strip() for part in spec.split("::", 1))
    else:
        cli_dir = Path(__file__).resolve().parents[2] / "cli"
        try:
            if cli_dir.is_dir() and str(cli_dir) not in sys.path:
                sys.path.append(str(cli_dir))
            from b70_cli.catalog import discover_models  # type: ignore
        except ImportError as exc:
            raise ValueError(f"--vision-helper {spec!r}: pass <model.gguf>::<mmproj.gguf> or a helper URL") from exc
        low = spec.lower()
        entry = next((e for e in discover_models() if e.id == low or low in [a.lower() for a in e.aliases]), None)
        if entry is None or not entry.local_path or not entry.vision_path:
            raise ValueError(f"--vision-helper {spec!r}: catalog model with a local mmproj not found "
                             f"(run 'b70 pull {spec} --vision')")
        model, mmproj = entry.local_path, entry.vision_path
    for label, path in (("model", model), ("mmproj", mmproj)):
        if not path or not Path(path).expanduser().is_file():
            raise ValueError(f"--vision-helper {label} file not found: {path}")
    return str(Path(model).expanduser().resolve()), str(Path(mmproj).expanduser().resolve())


class VisionHelper:
    """A secondary OpenAI-compatible vision model that turns images into text for a text-only primary.

    ``url`` is an existing endpoint, or the loopback port of a managed child server (``process``) that
    this object owns: ``close()`` always reaps it.
    """

    def __init__(self, url: str, mode: str = "auto", model: str = "vision-helper",
                 process: subprocess.Popen | None = None, cache_size: int = 64,
                 max_tokens: int = 2048, timeout: float = 600.0) -> None:
        if mode not in VISION_HELPER_MODES:
            raise ValueError(f"--vision-helper-mode must be one of {', '.join(VISION_HELPER_MODES)}")
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("--vision-helper URL must be http(s)://host:port[/v1]")
        self.base = _helper_base(url)
        self.mode, self.model, self.process = mode, model, process
        self.cache_size, self.max_tokens, self.timeout = cache_size, max_tokens, timeout
        self._cache: collections.OrderedDict[tuple, str] = collections.OrderedDict()
        self._cache_lock = threading.Lock()
        self.hits = self.misses = 0

    @classmethod
    def managed(cls, spec: str, card: int, mode: str, *, engine_bin: str, on_card: str = "",
                tokhelper: str = "", native_tokenizer_helper: str = "", ctx: int = 8192,
                start_timeout: float | None = None, popen: Callable[..., Any] = subprocess.Popen,
                startup_cancel: threading.Event | None = None) -> "VisionHelper":
        model, mmproj = resolve_helper_spec(spec)
        port = _free_local_port()
        cmd = [sys.executable, str(Path(__file__).resolve()), "--engine-bin", engine_bin, "--model", model,
               "--vision", mmproj, "--card", str(card), "--ctx", str(ctx), "--host", "127.0.0.1",
               "--port", str(port), "--model-name", "vision-helper"]
        if on_card:
            cmd += ["--on-card", on_card]
        if tokhelper:
            cmd += ["--tokhelper", tokhelper]
        if native_tokenizer_helper:
            cmd += ["--native-tokenizer-helper", native_tokenizer_helper]
        # 2048 vision tokens keep a 1920x1080 browser screenshot at full OCR detail.
        env = {**os.environ, "B70_QWEN35_VISION_MAX_TOKENS": "2048"}
        _check_startup(startup_cancel)
        process = popen(cmd, env=env, stdin=subprocess.DEVNULL)
        helper = None
        try:
            helper = cls(f"http://127.0.0.1:{port}", mode=mode, process=process)
            helper.wait_ready(start_timeout if start_timeout is not None
                              else float(os.environ.get("ARCANE_VISION_HELPER_START_TIMEOUT", "900")),
                              startup_cancel)
            return helper
        except BaseException:
            if helper is not None:
                helper.close()
            else:
                cls._reap(process)
            raise

    def wait_ready(self, timeout: float, startup_cancel: threading.Event | None = None) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _check_startup(startup_cancel)
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(f"vision helper exited during startup (code {self.process.returncode})")
            try:
                with _helper_opener().open(self.base[:-len("/v1")] + "/health", timeout=5) as response:
                    if json.loads(response.read().decode("utf-8")).get("status") == "ready":
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError("vision helper did not become ready before the startup timeout")

    @staticmethod
    def _reap(process: Any) -> None:
        if process is None or process.poll() is not None:
            return
        # Give Python helpers a chance to unwind their own workers and flush
        # before escalating. A second signal can interrupt that cleanup.
        # Windows Popen rejects SIGINT and our children are not console groups.
        if os.name != "nt" and isinstance(process, subprocess.Popen):
            try:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=3)
                return
            except (OSError, subprocess.TimeoutExpired):
                pass
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=30)

    def close(self) -> None:
        process, self.process = self.process, None
        self._reap(process)

    def _query(self, width: int, height: int, pixels: bytes, mode: str) -> str:
        import urllib.request

        prompt = _HELPER_PROMPTS["ui" if mode == "auto" else mode].format(w=width, h=height)
        payload = {"model": self.model, "max_tokens": self.max_tokens, "temperature": 0, "stream": False,
                   "messages": [{"role": "user", "content": [
                       {"type": "text", "text": prompt},
                       {"type": "image_url", "image_url": {"url": _encode_helper_image(width, height, pixels),
                                                           "detail": "high"}}]}]}
        request = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with _helper_opener().open(request, timeout=self.timeout) as response:
                reply = json.loads(response.read().decode("utf-8"))
            text = reply["choices"][0]["message"].get("content") or ""
        except Exception as exc:
            raise RuntimeError(f"Vision helper request failed: {exc}") from exc
        return str(text).strip()

    def describe(self, images: dict[str, str], decoded: dict[str, tuple[int, int, bytes]]) -> dict[str, str]:
        """Helper text per marker; concurrent per unique (sha256, detail, mode), LRU-cached across requests."""
        keys: dict[str, tuple] = {}
        for marker, (width, height, pixels) in decoded.items():
            digest = hashlib.sha256(f"{width}x{height}:".encode())
            digest.update(pixels)
            keys[marker] = (digest.hexdigest(), getattr(images[marker], "detail", "auto"), self.mode)
        results: dict[tuple, str] = {}
        todo: dict[tuple, str] = {}
        with self._cache_lock:
            for marker, key in keys.items():
                if key in self._cache:
                    self._cache.move_to_end(key)
                    results[key] = self._cache[key]
                    self.hits += 1
                elif key not in todo:
                    todo[key] = marker
                    self.misses += 1
        if todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(_DECODE_WORKERS, len(todo))) as pool:
                futures = {key: pool.submit(self._query, *decoded[marker], self.mode) for key, marker in todo.items()}
                fresh = {key: future.result() for key, future in futures.items()}
            with self._cache_lock:
                for key, text in fresh.items():
                    self._cache[key] = text
                    self._cache.move_to_end(key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            results.update(fresh)
        return {marker: results[key] for marker, key in keys.items()}

    def splice(self, messages: list[dict], images: dict[str, str],
               decoded: dict[str, tuple[int, int, bytes]]) -> list[dict]:
        texts = self.describe(images, decoded)
        order = 0
        out = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                out.append(message)
                continue
            parts = []
            for part in content:
                text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
                if isinstance(text, _PictureMarker) and text in texts:
                    order += 1
                    width, height, _ = decoded[text]
                    part = {"type": "text", "text": (
                        f"\n[Image {order} ({width}x{height}) — Vision Helper OCR & UI Layout]\n"
                        f"{texts[text]}\n[/Image {order}]\n")}
                parts.append(part)
            out.append({**message, "content": parts})
        return out


_ASR_DEFAULT_MODEL = "whisper-tiny.en"
_ASR_PYTHON_CANDIDATES = ("/mnt/fast-ai/venvs/minimax-h3/bin/python3", "/home/steve/.venvs/vllm-xpu/bin/python3")


def _asr_python() -> str:
    """Interpreter for the managed ASR helper: $ARCANE_ASR_PYTHON, then the XPU venvs, then this Python."""
    import shutil

    override = os.environ.get("ARCANE_ASR_PYTHON", "").strip()
    if override:
        resolved = shutil.which(override) or override
        if not Path(resolved).is_file() or not os.access(resolved, os.X_OK):
            raise ValueError(f"ARCANE_ASR_PYTHON is not an executable Python: {override}")
        return resolved
    for candidate in _ASR_PYTHON_CANDIDATES:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return sys.executable


def parse_audio_helper_spec(spec: str) -> tuple[str, Any]:
    """Classify --audio-helper [live:]: ('http', url) | ('asr', (python, script, model, card)) |
    ('whisper', (server_bin, model)) | ('cmd', argv template)."""
    import shlex
    import shutil

    spec = (spec or "").strip().removeprefix("live:").strip()
    if not spec:
        raise ValueError("--audio-helper must not be empty")
    parsed = urlsplit(spec)
    if parsed.scheme in ("http", "https"):
        if not parsed.hostname:
            raise ValueError("--audio-helper URL must be http(s)://host:port[/v1]")
        return "http", spec
    if spec.lower() == "asr" or spec[:4].lower() == "asr:":
        model = spec[4:].strip() or _ASR_DEFAULT_MODEL
        local = Path(model).expanduser()
        if model.startswith(("/", "~", "./", "../")) or local.is_dir():
            if not local.is_dir():
                raise ValueError(f"--audio-helper asr model directory not found: {model}")
            model = str(local.resolve())
        script = Path(__file__).with_name("audio_helper_server.py")
        if not script.is_file():
            raise ValueError(f"--audio-helper asr needs {script.name} beside {Path(__file__).name}")
        card = os.environ.get("ARCANE_AUDIO_HELPER_CARD", "").strip()
        if card and not card.isdigit():
            raise ValueError(f"ARCANE_AUDIO_HELPER_CARD must be a card index (got {card!r})")
        return "asr", (_asr_python(), str(script), model, card)
    if spec.startswith("whisper:"):
        rest = spec[len("whisper:"):].strip()
        server_bin, sep, model = rest.partition("::")
        if not sep:
            server_bin, model = os.environ.get("ARCANE_WHISPER_SERVER", "") or shutil.which("whisper-server") or "", rest
        server_bin = shutil.which(server_bin) or server_bin if server_bin else ""
        if not model or not Path(model).expanduser().is_file():
            raise ValueError(f"--audio-helper whisper model file not found: {model or '(empty)'}")
        if not server_bin or not Path(server_bin).is_file() or not os.access(server_bin, os.X_OK):
            raise ValueError("--audio-helper whisper: needs whisper.cpp 'whisper-server' on PATH, "
                             "ARCANE_WHISPER_SERVER, or whisper:<server-bin>::<model.bin>")
        return "whisper", (server_bin, str(Path(model).expanduser().resolve()))
    template = spec[len("cmd:"):].strip() if spec.startswith("cmd:") else spec
    if spec.startswith("cmd:") or "{wav}" in template:
        try:
            argv = shlex.split(template)
        except ValueError as exc:
            raise ValueError(f"--audio-helper command template does not parse: {exc}") from exc
        if not argv:
            raise ValueError("--audio-helper cmd: template is empty")
        if not any("{wav}" in arg for arg in argv):
            argv.append("{wav}")
        return "cmd", argv
    path = Path(spec).expanduser()
    if path.is_file() and os.access(path, os.X_OK):
        return "cmd", [str(path.resolve()), "{wav}"]
    raise ValueError("--audio-helper must be an http(s) transcription URL, asr[:<model>], whisper:<model.bin>, "
                     "cmd:<template with {wav}> or an executable taking a WAV path")


def _audio_idle_ttl(value: str | float) -> float:
    seconds = float(value)
    if not 0 <= seconds <= threading.TIMEOUT_MAX:
        raise ValueError("Helper idle TTL must be a finite, nonnegative duration")
    return seconds


class _LiveCancel(threading.Event):
    """Interrupt only the current request, never a shared helper or a later turn."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._abort: Callable[[], None] | None = None

    def check(self) -> None:
        if self.is_set():
            raise RuntimeError("Live audio turn cancelled")

    @contextmanager
    def interruptible(self, abort: Callable[[], None]):
        with self._lock:
            self.check()
            self._abort = abort
        try:
            yield
        finally:
            with self._lock:
                self._abort = None

    def set(self) -> None:
        with self._lock:
            super().set()
            if self._abort is not None:
                with suppress(OSError):
                    self._abort()


class _AudioProcess:
    """Common child, idle timer and per-request command ownership for ASR and TTS."""

    def __init__(self, kind: str, target: Any, *, process: Any, timeout: float,
                 popen: Callable[..., Any]) -> None:
        self.kind, self.target, self.process = kind, target, process
        self.timeout, self._popen = timeout, popen
        self.idle_ttl = 0.0
        self._child_lock = threading.Lock()
        self._commands: set[subprocess.Popen] = set()
        self._idle_timer: threading.Timer | None = None
        self._active = 0
        self._closed = False

    def _start_child(self, startup_cancel: threading.Event | None = None) -> None:
        port = _free_local_port()
        if self.kind in ("asr", "tts"):
            py_bin, script, model, device = self._launch_target
            cmd = [py_bin, script, "--host", "127.0.0.1", "--port", str(port), "--model", model]
            if device:
                cmd += ["--device" if self.kind == "tts" else "--card", device]
        else:
            server_bin, model = self._launch_target
            cmd = [server_bin, "-m", model, "--host", "127.0.0.1", "--port", str(port)]
        self.target = f"http://127.0.0.1:{port}"
        _check_startup(startup_cancel)
        self.process = self._popen(cmd, stdin=subprocess.DEVNULL)
        try:
            self.wait_ready(self._start_timeout, startup_cancel)
        except BaseException:
            self._stop_child()
            raise

    def wait_ready(self, timeout: float, startup_cancel: threading.Event | None = None) -> None:
        """whisper-server: the port accepts connections. asr/tts: GET /health reports status "ready"."""
        parsed = urlsplit(self.target)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _check_startup(startup_cancel)
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(f"audio helper exited during startup (code {self.process.returncode})")
            if self.kind in ("asr", "tts"):
                try:
                    with _helper_opener().open(f"http://127.0.0.1:{parsed.port}/health", timeout=5) as response:
                        health = json.loads(response.read().decode("utf-8"))
                        if health.get("status") == "ready":
                            self._ready_health = health
                            return
                except Exception:
                    pass
                time.sleep(0.5)
                continue
            try:
                with socket.create_connection(("127.0.0.1", parsed.port), timeout=1):
                    return
            except OSError:
                time.sleep(0.25)
        raise RuntimeError("audio helper did not become ready before the startup timeout")

    def _stop_child(self) -> None:
        process, self.process = self.process, None
        VisionHelper._reap(process)

    def close(self) -> None:
        with self._child_lock:
            self._closed = True
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            self._stop_child()
            while self._commands:
                self._reap_command(self._commands.pop(), owns_pg=os.name == "posix")

    def _reap_idle(self) -> None:
        with self._child_lock:
            # A cancelled timer may already be waiting on this lock when the next clip arrives.
            if self._idle_timer is threading.current_thread():
                self._idle_timer = None
                self._stop_child()

    @contextmanager
    def _use_child(self):
        with self._child_lock:
            if self._closed:
                raise RuntimeError("Audio helper is closed")
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            if self.process is None:
                self._start_child()
            self._active += 1
        try:
            yield
        finally:
            with self._child_lock:
                self._active -= 1
                if self.idle_ttl and not self._active and not self._closed:
                    self._idle_timer = threading.Timer(self.idle_ttl, self._reap_idle)
                    self._idle_timer.daemon = True
                    self._idle_timer.start()

    @staticmethod
    def _reap_command(process: Any, owns_pg: bool = False) -> None:
        if process is None:
            return
        if owns_pg:
            # The session leader may already have exited while a grandchild
            # still owns the output pipes. Its PID remains the group's ID.
            try:
                os.killpg(process.pid, signal.SIGTERM)
                deadline = time.monotonic() + 0.5
                while True:
                    process.poll()  # Collect the leader if it exited.
                    os.killpg(process.pid, 0)
                    if time.monotonic() >= deadline:
                        os.killpg(process.pid, signal.SIGKILL)
                        break
                    time.sleep(0.02)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)
        elif process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)

    def _run_argv(self, argv: list[str], *, cancel: _LiveCancel | None = None,
                  env: dict[str, str] | None = None) -> bytes:
        owns_pg = os.name == "posix"
        with self._child_lock:
            if self._closed:
                raise RuntimeError("Audio helper is closed")
            if cancel is not None:
                cancel.check()
            try:
                process = self._popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, start_new_session=owns_pg,
                                      **({"env": env} if env is not None else {}))
            except OSError as exc:
                raise ChatRequestError(f"Audio helper command failed to start: {exc}") from exc
            self._commands.add(process)
        completed = False
        try:
            if cancel is None:
                out, err = process.communicate(timeout=self.timeout)
            else:
                def abort():
                    if owns_pg:
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()

                # A wrapper or its descendants can ignore TERM and hold a pipe.
                # Fall through to the ordinary group reaper in that case.
                with cancel.interruptible(abort):
                    deadline = time.monotonic() + self.timeout
                    while True:
                        try:
                            out, err = process.communicate(timeout=min(0.1, deadline - time.monotonic()))
                            break
                        except subprocess.TimeoutExpired:
                            cancel.check()
                            if time.monotonic() >= deadline:
                                raise
            completed = True
        except subprocess.TimeoutExpired as exc:
            raise ChatRequestError("Audio helper command timed out") from exc
        finally:
            reap_live = False
            with self._child_lock:
                if process in self._commands:
                    self._commands.remove(process)
                    reap_live = not completed and cancel is not None
                    if not completed and not reap_live:
                        self._reap_command(process, owns_pg=owns_pg)
            if reap_live:
                # A slow-to-exit cancelled group must not block the next turn's launch.
                self._reap_command(process, owns_pg=owns_pg)
            for pipe in (process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()
        if self._closed:
            raise RuntimeError("Audio helper is closed")
        if process.returncode != 0:
            detail = (err or b"").decode("utf-8", errors="replace").strip()[-200:]
            raise ChatRequestError(f"Audio helper command exited {process.returncode}: {detail}")
        return out or b""


class AudioHelper(_AudioProcess):
    """Transcribes audio for every Arcane model: 16 kHz mono WAV normalization + SHA-256 LRU transcript cache.

    Kinds: ``http`` (OpenAI /v1/audio/transcriptions, falling back to whisper-server /inference), ``asr`` (a
    managed loopback ``audio_helper_server.py`` child: Whisper / Qwen3-ASR on XPU/CPU, ready once ``/health``
    says so), ``whisper`` (a managed loopback whisper.cpp ``whisper-server`` child) and ``cmd`` (an argv
    template run once per clip with ``{wav}`` replaced by a private 16 kHz WAV path; stdout is the transcript).
    Prefix the spec with ``live:`` to also decode bounded turn snapshots without using the upload cache.
    Managed children are owned by this object: ``close()`` always reaps them.
    """

    def __init__(self, kind: str, target: Any, *, process: Any = None, cache_size: int = _AUDIO_CACHE_SIZE,
                 timeout: float = 300.0, popen: Callable[..., Any] = subprocess.Popen) -> None:
        if kind not in ("http", "asr", "whisper", "cmd"):
            raise ValueError(f"unknown audio helper kind {kind!r}")
        super().__init__(kind, target, process=process, timeout=timeout, popen=popen)
        self.supports_live_input = False
        self.cache_size = cache_size
        self._cache: collections.OrderedDict[str, str] = collections.OrderedDict()
        self._cache_lock = threading.Lock()
        self.hits = self.misses = 0

    @classmethod
    def from_spec(cls, spec: str, *, popen: Callable[..., Any] = subprocess.Popen,
                  start_timeout: float | None = None, idle_ttl: float | None = None,
                  startup_cancel: threading.Event | None = None) -> "AudioHelper":
        kind, target = parse_audio_helper_spec(spec)
        helper = cls(kind, target, popen=popen)
        helper.supports_live_input = spec.strip().startswith("live:")
        if kind not in ("whisper", "asr"):
            return helper
        helper._launch_target = target
        helper.idle_ttl = _audio_idle_ttl(os.environ.get("ARCANE_AUDIO_HELPER_IDLE_TTL", "0")
                                          if idle_ttl is None else idle_ttl)
        default_timeout = "900" if kind == "asr" else "300"
        helper._start_timeout = (start_timeout if start_timeout is not None
                                 else float(os.environ.get("ARCANE_AUDIO_HELPER_START_TIMEOUT", default_timeout)))
        if not helper.idle_ttl:
            helper._start_child(startup_cancel)
        return helper

    def __bool__(self) -> bool:
        return True

    def transcribe(self, data: bytes, fmt: str) -> str:
        """Transcript for raw audio bytes; a repeat of the same bytes is a 0 ms SHA-256 cache hit."""
        key = hashlib.sha256(data).hexdigest()
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.hits += 1
                return self._cache[key]
            self.misses += 1
        wav, wav_fmt = _normalize_audio_wav(data, fmt)
        if self.idle_ttl:
            with self._use_child():
                text = self._run(wav, wav_fmt)
        else:
            text = self._run(wav, wav_fmt)
        with self._cache_lock:
            self._cache[key] = text
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return text

    def _run(self, data: bytes, fmt: str) -> str:
        if self.kind in ("http", "asr"):
            if self.timeout == 300.0:
                return _audio_helper_transcribe(self.target, data, fmt)
            return _audio_helper_transcribe(self.target, data, fmt, timeout=self.timeout)
        if self.kind == "whisper":
            return _whisper_inference(self.target, data, fmt, timeout=self.timeout)
        return self._run_command(data, fmt)

    def transcribe_live(self, pcm: bytes, *, language: str | None, final: bool, cancel: _LiveCancel) -> str:
        """Decode the complete turn so a later partial can replace earlier words."""
        import wave

        cancel.check()
        clip = io.BytesIO()
        with wave.open(clip, "wb") as wav:
            wav.setparams((1, 2, _WAV_RATE, 0, "NONE", ""))
            wav.writeframes(pcm)
        if self.kind == "cmd":
            env = dict(os.environ, ARCANE_AUDIO_LANGUAGE=language or "", ARCANE_AUDIO_FINAL=str(int(final)))
            return self._run_command(clip.getvalue(), "wav", cancel=cancel, env=env)
        with ExitStack() as stack:
            if self.idle_ttl:
                stack.enter_context(self._use_child())
            # Retain the actual socket even when getresponse detaches a Connection: close reply.
            url = urlsplit(self.target)
            client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            base = _helper_base(url.path).removesuffix("/v1")
            endpoints = [("/inference", ("temperature", "0.0"))]
            if self.kind != "whisper":
                endpoints.insert(0, ("/v1/audio/transcriptions", ("model", "whisper-1")))
            for endpoint, option in endpoints:
                cancel.check()
                fields = (option, ("response_format", "json"))
                if language:
                    fields += (("language", language),)
                body, ctype = _audio_multipart(fields, clip.getvalue(), "wav")
                path = base + endpoint + ("?" + url.query if url.query else "")
                # TCP/TLS setup has no cancellable socket yet. Bound that phase separately.
                with closing(client(url.hostname, url.port, timeout=min(5, self.timeout))) as conn:
                    conn.connect()
                    sock = conn.sock
                    sock.settimeout(self.timeout)
                    with cancel.interruptible(lambda: sock.shutdown(socket.SHUT_RDWR)):
                        conn.request("POST", path, body, {"Content-Type": ctype,
                                                        "X-Arcane-Audio-Final": str(int(final))})
                        with conn.getresponse() as resp:
                            if resp.status in (404, 405) and endpoint != "/inference":
                                continue
                            if resp.status in (429, 503):
                                raise _LiveError(503, "Live audio helper busy")
                            if resp.status != 200:
                                raise _AudioHelperUpstreamError(f"Audio helper returned HTTP {resp.status}")
                            # Sized reads can return a truncated 200 without raising IncompleteRead.
                            raw = resp.read(65537)
                            if resp.length or len(raw) > 65536:
                                raise _AudioHelperUpstreamError("Invalid live transcript length")
                            strict = resp.headers.get_content_type() == "application/json"
                            return _transcript_text(raw, require_json=strict)

    def _run_command(self, data: bytes, fmt: str, *, cancel: _LiveCancel | None = None,
                     env: dict[str, str] | None = None) -> str:
        fd, name = tempfile.mkstemp(suffix="." + fmt, prefix="arcane-audio-", dir=_rgb_staging_dir())
        try:
            with os.fdopen(fd, "wb") as clip:
                clip.write(data)
            argv = [arg.replace("{wav}", name) for arg in self.target]
            return _transcript_text(self._run_argv(argv, cancel=cancel, env=env), command_stdout=True)
        finally:
            try:
                os.unlink(name)
            except FileNotFoundError:
                pass


_LIVE_PATH = "/v1/audio/live/sessions"
_LIVE_FORMAT = {"sample_rate": _WAV_RATE, "channels": 1, "encoding": "pcm_s16le"}
_LIVE_FRAME_BYTES = 2 * _WAV_RATE * 2
_LIVE_TURN_BYTES = 2 * _WAV_RATE * 30
_LIVE_IDLE_SECONDS = 60


class _LiveError(Exception):
    def __init__(self, status: int, message: str, **state):
        super().__init__(message)
        self.status = status
        error = {"message": message}
        if status == 503:
            error["code"] = "server_busy"
        elif status == 501:
            error["type"] = "unsupported"
        self.body = {"error": error, **state}


@dataclass
class _LiveTurn:
    default_language: str | None
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    seq: int = 0
    language: str | None = None
    pcm: bytearray = field(default_factory=bytearray)
    cancel: _LiveCancel = field(default_factory=_LiveCancel)
    decoding: threading.Lock = field(default_factory=threading.Lock)
    touched: float = field(default_factory=time.monotonic)

    def discard(self):
        self.pcm.clear()
        self.cancel.set()


class LiveAudioManager:
    """One current turn per session. Never wait for a helper under the session map lock."""

    def __init__(self, helper: AudioHelper, max_sessions: int):
        self.helper = helper
        # One spare permit lets a new turn start while an interrupted call unwinds.
        self.limits = {**_LIVE_FORMAT, "max_sessions": max_sessions, "max_decodes": max_sessions + 1,
                       "max_frame_bytes": _LIVE_FRAME_BYTES, "max_turn_bytes": _LIVE_TURN_BYTES,
                       "idle_seconds": _LIVE_IDLE_SECONDS}
        self._turns: dict[str, _LiveTurn] = {}
        self._lock = threading.Lock()
        self._active = 0
        self._closed = False

    def close(self):
        with self._lock:
            self._closed = True
            for turn in self._turns.values():
                turn.discard()
            self._turns.clear()

    def _sweep(self):
        cutoff = time.monotonic() - self.limits["idle_seconds"]
        for sid, turn in list(self._turns.items()):
            if not turn.decoding.locked() and turn.touched <= cutoff:
                self._turns.pop(sid).discard()

    def create(self, options: dict) -> dict:
        for key, value in _LIVE_FORMAT.items():
            supplied = options.get(key, value)
            if type(supplied) is not type(value) or supplied != value:
                raise _LiveError(400, f"{key} must be {value}")
        with self._lock:
            self._sweep()
            if self._closed or len(self._turns) >= self.limits["max_sessions"]:
                raise _LiveError(503, "Live audio session capacity is full")
            sid = uuid.uuid4().hex
            turn = self._turns[sid] = _LiveTurn(options.get("language"))
            return {"session_id": sid, "turn_id": turn.turn_id, "seq": 0,
                    **_LIVE_FORMAT, "limits": self.limits}

    def _current(self, sid: str, turn_id: str | None = None) -> _LiveTurn:
        turn = self._turns.get(sid)
        if turn is None:
            raise _LiveError(404, "Unknown live audio session")
        if turn_id is not None and turn.turn_id != turn_id:
            raise _LiveError(409, "Stale live audio turn", turn_id=turn.turn_id, seq=turn.seq)
        return turn

    def turn_id(self, sid: str) -> str:
        # Bind even an untagged request to the turn current before reading its body.
        with self._lock:
            self._sweep()
            return self._current(sid).turn_id

    def delete(self, sid: str) -> dict:
        with self._lock:
            self._sweep()
            self._current(sid)
            self._turns.pop(sid).discard()
            return {"session_id": sid, "closed": True}

    def cancel(self, sid: str, turn_id: str) -> dict:
        with self._lock:
            turn = self._current(sid, turn_id)
            cleared = len(turn.pcm)
            turn.discard()
            fresh = self._turns[sid] = _LiveTurn(turn.default_language)
            return {"session_id": sid, "cancelled_turn_id": turn.turn_id, "turn_id": fresh.turn_id,
                    "seq": 0, "type": "cancelled", "cleared_bytes": cleared}

    def _transcribe(self, sid: str, turn: _LiveTurn, pcm: bytes, language: str | None,
                    final: bool, client: _StreamCancel) -> str:
        def check_disconnect():
            client.poll_client()
            if client.disconnected:
                with self._lock:
                    if self._turns.get(sid) is turn:
                        self._turns.pop(sid).discard()

        def watch_disconnect():
            while not client.wait(0.05):
                check_disconnect()

        if not pcm.strip(b"\0"):  # Digital silence must never prompt a guess from the ASR.
            check_disconnect()
            return ""
        # Only a bounded, active live decode needs a watcher. No idle timers or work queue.
        watcher = threading.Thread(target=watch_disconnect, daemon=True)
        watcher.start()
        try:
            turn.cancel.check()
            return self.helper.transcribe_live(pcm, language=language, final=final, cancel=turn.cancel)
        finally:
            client.set()
            watcher.join()
            if not client.disconnected:
                check_disconnect()  # Even a fast decode may have lost its client.

    def decode(self, sid: str, turn_id: str, frame: bytes, language: str | None,
               final: bool, client: _StreamCancel) -> dict:
        with self._lock:
            turn = self._current(sid, turn_id)
            before = len(turn.pcm)
            if len(frame) > self.limits["max_frame_bytes"] or before + len(frame) > self.limits["max_turn_bytes"]:
                raise _LiveError(413, "Live audio frame or turn exceeds the byte limit")
            if len(frame) % 2 or (not frame and not final):
                raise _LiveError(400, "Supply whole, nonempty PCM16 samples")
            if final and not before and not frame:
                raise _LiveError(409, "No audio to commit", turn_id=turn.turn_id, seq=turn.seq)
            if self._active >= self.limits["max_decodes"] or not turn.decoding.acquire(blocking=False):
                raise _LiveError(503, "Live audio decode busy")
            self._active += 1
            turn.pcm.extend(frame)
            pcm = bytes(turn.pcm)
            language = language or turn.language or turn.default_language
        try:
            try:
                text = self._transcribe(sid, turn, pcm, language, final, client)
                if not isinstance(text, str):
                    raise ValueError("Expected a transcript")
            except Exception as exc:
                with self._lock:
                    self._current(sid, turn_id)  # An abort supersedes an upstream error.
                    del turn.pcm[before:]  # Retrying this frame must not duplicate it.
                if isinstance(exc, _LiveError):
                    raise
                raise _LiveError(502, "Live audio helper failed") from exc
            with self._lock:
                self._current(sid, turn_id)
                turn.cancel.check()
                turn.seq += 1
                turn.language = language
                result = {"session_id": sid, "turn_id": turn_id, "seq": turn.seq, "language": language,
                          "type": "final" if final else "partial", "text": text}
                if final:
                    turn.pcm.clear()
                    fresh = self._turns[sid] = _LiveTurn(turn.default_language)
                    result["next_turn_id"] = fresh.turn_id
                return result
        finally:
            with self._lock:
                turn.touched = time.monotonic()
                turn.decoding.release()
                self._active -= 1


_TTS_HELPER_HINT = ("Speech output requires --tts-helper tts[:<model>[@<device>]], "
                    "--tts-helper http://HOST:PORT/v1 or --tts-helper 'cmd:program {text} {wav}'")


def _tts_unavailable_hint(engine: Any) -> str:
    """Clarify native omni duplex speech towers vs standalone --tts-helper when /v1/audio/speech or /voices is called."""
    if engine is not None and (getattr(engine, "tts", "") or getattr(engine, "token2wav", "")):
        return (
            "Native omni speech towers (--tts/--token2wav) are loaded for turn-coupled/duplex voice "
            "(use /v1/realtime with --voice-server), not standalone /v1/audio/speech or /v1/audio/voices. "
            + _TTS_HELPER_HINT
        )
    return _TTS_HELPER_HINT


def _audio_transcription_unavailable_hint(engine: Any) -> str:
    """Clarify native omni --audio tower vs standalone --audio-helper when /v1/audio/transcriptions is called."""
    if engine is not None and getattr(engine, "audio", ""):
        return (
            "Native omni audio tower (--audio) is loaded for multimodal/duplex engine turns, "
            "not standalone /v1/audio/transcriptions. "
            + _AUDIO_HELPER_HINT
        )
    return _AUDIO_HELPER_HINT


_TTS_BODY_BYTES = 512 * 1024
_TTS_METADATA = ("sample_rate", "channels", "sample_format", "voices", "formats", "streaming",
                 "backend", "model", "device", "loaded", "load_ms", "vram_bytes")


def _tts_python() -> str:
    import shutil

    override = os.environ.get("ARCANE_TTS_PYTHON", "").strip()
    if override:
        resolved = shutil.which(override) or override
        if not Path(resolved).is_file() or not os.access(resolved, os.X_OK):
            raise ValueError(f"ARCANE_TTS_PYTHON is not an executable Python: {override}")
        return resolved
    candidates = ["/mnt/fast-ai/venvs/arcane-tts/bin/python3", *_ASR_PYTHON_CANDIDATES]
    if sys.platform == "win32" and (local := os.environ.get("LOCALAPPDATA")):
        candidates.append(str(Path(local) / "Programs/Arcane/tts-venv/Scripts/python.exe"))
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return sys.executable


def parse_tts_helper_spec(spec: str) -> tuple[str, Any]:
    spec = spec.strip()
    if spec == "tts" or spec.startswith("tts:"):
        model, sep, device = ("auto" if spec == "tts" else spec[4:]).partition("@")
        if not model.strip() or (sep and (not device.strip() or "@" in device)):
            raise ValueError("--tts-helper expects tts or tts:<model>[@<device>]")
        script = Path(__file__).with_name("tts_helper_server.py")
        return "tts", (_tts_python(), str(script), model.strip(), device.strip())
    if spec.startswith("cmd:"):
        import shlex

        argv = shlex.split(spec[4:])
        if not argv or not all(any(key in arg for arg in argv) for key in ("{text}", "{wav}")):
            raise ValueError("--tts-helper cmd: needs both {text} and {wav}")
        return "cmd", argv
    parsed = urlsplit(spec)
    if parsed.scheme in ("http", "https") and parsed.hostname and parsed.port != 0:
        return "http", spec
    raise ValueError(_TTS_HELPER_HINT)


class TtsHelper(_AudioProcess):
    """Speech synthesis on an independent HTTP connection per request."""

    def __init__(self, kind: str, target: Any, *, process: Any = None, timeout: float = 300.0,
                 popen: Callable[..., Any] = subprocess.Popen) -> None:
        if kind not in ("http", "tts", "cmd"):
            raise ValueError(f"unknown TTS helper kind {kind!r}")
        super().__init__(kind, target, process=process, timeout=timeout, popen=popen)
        self._ready_health: dict = {}
        if kind == "cmd":
            self._ready_health = {"backend": "cmd", "voices": [], "formats": ["wav"], "streaming": False}

    @classmethod
    def from_spec(cls, spec: str, *, popen: Callable[..., Any] = subprocess.Popen,
                  start_timeout: float = 900.0, idle_ttl: float = 0,
                  startup_cancel: threading.Event | None = None) -> "TtsHelper":
        kind, target = parse_tts_helper_spec(spec)
        helper = cls(kind, target, popen=popen)
        if kind == "tts":
            import atexit

            helper._launch_target = target
            helper._start_timeout = start_timeout
            helper.idle_ttl = _audio_idle_ttl(idle_ttl)
            # A lazy bundled helper accepts these formats before loading any voice weights.
            helper._ready_health = {"model": target[2], "device": target[3] or "auto", "loaded": False,
                                    "formats": ["wav", "pcm"], "streaming": True}
            if not helper.idle_ttl:
                helper._start_child(startup_cancel)
            atexit.register(helper.close)
        return helper

    def close(self) -> None:
        if self.kind == "tts":
            import atexit

            atexit.unregister(self.close)
        super().close()

    @contextmanager
    def _request(self, endpoint: str, body: bytes | None = None, *, timeout: float | None = None,
                 cancel: _StreamCancel | None = None):
        with ExitStack() as stack:
            if self.kind == "tts" and endpoint != "/health":
                stack.enter_context(self._use_child())
            url = urlsplit(self.target)
            root = url.path.rstrip("/").removesuffix("/audio/speech").removesuffix("/v1")
            path = root + endpoint + ("?" + url.query if url.query else "")
            client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            conn = client(url.hostname, url.port, timeout=timeout or self.timeout)
            try:
                conn.request("GET" if body is None else "POST", path, body,
                             {"Content-Type": "application/json"} if body is not None else {})
                if cancel is not None:
                    threading.Thread(target=cancel.watch_speech, args=(conn.sock,), daemon=True).start()
                # Also close the response's socket file on abort, even when the upstream sent Connection: close.
                with conn.getresponse() as response:
                    yield response
            finally:
                if cancel is not None:
                    cancel.set()
                conn.close()

    def metadata(self) -> dict:
        # Device choice can change on first synthesis. Polls must neither wake an idle child nor extend its TTL.
        process = self.process
        if self.kind == "http" or (process is not None and process.poll() is None):
            try:
                with self._request("/health", timeout=1) as response:
                    if response.status == 200:
                        data = json.load(response)
                        if (isinstance(data, dict) and data.get("status", "ready") == "ready"
                                and self.process is process):
                            self._ready_health = data
            except (OSError, http.client.HTTPException, ValueError, RecursionError):
                pass
        health = self._ready_health
        out = {"enabled": True, **{key: health[key] for key in _TTS_METADATA if key in health}}
        if self.kind == "tts" and (process is None or process.poll() is not None):
            out["loaded"] = False
            out.pop("vram_bytes", None)
        return out

    def voices(self) -> Any:
        if self.kind == "cmd":
            return {"voices": []}
        with self._request("/v1/audio/voices") as response:
            if response.status != 200:
                raise RuntimeError(f"voices returned HTTP {response.status}")
            return json.load(response)

    def speech(self, body: bytes, cancel: _StreamCancel | None = None):
        return self._request("/v1/audio/speech", body, cancel=cancel)

    def synthesize(self, request: dict) -> bytes:
        text = request.get("input")
        if not isinstance(text, str) or not text.strip() or "\0" in text:
            raise ChatRequestError("Speech input must be a nonempty string")
        if len(text.encode("utf-8")) > 65536:
            raise ChatRequestError("Command helper speech input exceeds 64 KiB")
        if request.get("stream") is True:
            raise UnsupportedInput("Command helpers do not support streaming")
        raw_fmt = request.get("response_format")
        fmt = ("wav" if raw_fmt in (None, "") else
               (raw_fmt.strip().lower() if isinstance(raw_fmt, str) else ""))
        if fmt != "wav":
            raise UnsupportedInput("Command helpers produce WAV only")
        with tempfile.TemporaryDirectory(prefix="arcane-tts-") as directory:
            wav = Path(directory) / "speech.wav"
            argv = []
            for idx, arg in enumerate(self.target):
                if arg == "{text}":
                    safe_text = (" " + text) if (text.startswith("-") and "--" not in self.target[:idx]) else text
                    argv.append(safe_text)
                else:
                    argv.append(arg.replace("{wav}", str(wav)).replace("{text}", text))
            try:
                self._run_argv(argv)
            except ChatRequestError as exc:
                raise RuntimeError("Speech command failed") from exc
            data = wav.read_bytes()
            if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                raise RuntimeError("Speech command did not produce WAV audio")
            return data


def _nonnegative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer (0 disables the limit)")
    return n


def _drain_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a number of seconds") from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return seconds


def _max_slice_nums_arg(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer between 1 and 9") from exc
    if not MINICPMO_MIN_SLICE_NUMS <= parsed <= MINICPMO_MAX_SLICE_NUMS:
        raise argparse.ArgumentTypeError("expected an integer between 1 and 9")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pure-stdlib OpenAI server for b70_engine (native GGUF tokenizer)")
    ap.add_argument("--engine-bin", required=True)
    ap.add_argument("--native-tokenizer-helper", default="", metavar="PATH",
                    help="Opt in to the local arcane_tokenizer CPU helper; falls back to worker tokenizer")
    ap.add_argument("--tokhelper", default="", help="Optional legacy tokhelper path; omit or pass 'native' for built-in GGUF tokenizer")
    ap.add_argument("--on-card", default="")
    ap.add_argument("--model", default="", help="Path to GGUF file (required without --studio-config)")
    ap.add_argument("--studio-config", default="", metavar="PATH",
                    help="Serve every model in this JSON config (IDs, roles, budgets, priority lanes) instead of "
                         "--model; see examples/arcane-studio.example.json")
    ap.add_argument("--ple", default="", help="Optional secondary shard / PLE GGUF path")
    ap.add_argument("--mtp-weights", help="Qwen4 layer 40 drafter override (GGUF, safetensors file, or shard directory; defaults to B70_MTP_WEIGHTS)")
    ap.add_argument("--model-name", default="b70-model")
    ap.add_argument("--qwen35-chat-framing", choices=QWEN35_CHAT_FRAMINGS, type=_qwen35_chat_framing,
                    default=os.environ.get("B70_QWEN35_CHAT_FRAMING", "preserve"),
                    help="Qwen3.5 Python fallback only: preserve whitespace or trim rendered message bodies "
                         "(B70_QWEN35_CHAT_FRAMING, default preserve)")
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--cards", default="", help="Comma-separated card indices for TP or deepseek41 EP (1..8 cards)")
    ap.add_argument("--replicas", type=int, default=1, help="Number of independent data-parallel b70_engine replicas")
    ap.add_argument("--exit-on-replica-exhaustion", action="store_true",
                    default=os.environ.get("B70_SERVER_EXIT_ON_REPLICA_EXHAUSTION") == "1",
                    help="Exit 1 when all workers retire for an external supervisor "
                         "(B70_SERVER_EXIT_ON_REPLICA_EXHAUSTION=1, default off)")
    ap.add_argument("--drain-timeout", type=_drain_seconds, metavar="SECONDS",
                    default=os.environ.get("B70_SERVER_DRAIN_TIMEOUT", _DEFAULT_DRAIN_TIMEOUT),
                    help="Time allowed to drain and reset a failed request, renewed on generation progress "
                         "(B70_SERVER_DRAIN_TIMEOUT, default %(default)s seconds)")
    ap.add_argument("--stall-timeout", type=_drain_seconds, metavar="SECONDS",
                    default=os.environ.get("B70_SERVER_STALL_TIMEOUT", _DEFAULT_STALL_TIMEOUT),
                    help="Single-slot worker timeout per reply or pipe write; decode/write/quit always use this "
                         "(B70_SERVER_STALL_TIMEOUT, default %(default)s seconds)")
    _prefill_stall_env = os.environ.get("B70_PREFILL_STALL_TIMEOUT") or os.environ.get("B70_SERVER_PREFILL_STALL_TIMEOUT")
    ap.add_argument("--prefill-stall-timeout", type=_drain_seconds, metavar="SECONDS",
                    default=_prefill_stall_env if _prefill_stall_env else None,
                    help="Optional separate single-slot prefill (F/KP -> @@FED) stall budget without relaxing "
                         "decode, write or quit stall protection "
                         "(B70_PREFILL_STALL_TIMEOUT, default: inherit --stall-timeout)")
    ap.add_argument(
        "--replica-cards",
        default="",
        help="Semicolon-separated disjoint card groups per replica (e.g. '0;1;2;3;4;5' or '0,1;2,3;4,5')",
    )
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--prefix-cache-dir", help="Enable Dense exact-prefix checkpoints in this directory")
    ap.add_argument("--prefix-cache-max-bytes", type=int, help="Checkpoint directory budget (default 536870912)")
    ap.add_argument("--kv", choices=("f16", "q8", "q8_0", "fp4"), default=None, help="KV cache precision (default: f16 for lossless, q8_0 for balanced/speed; "
                    "f16 by default for deepseek41, which refuses q8_0 and accepts explicit fp4 only in balanced/speed; "
                    "muse-glimmer defaults to f16 and accepts explicit q8_0 for balanced/speed)")
    ap.add_argument("--mode", "--quality", dest="mode", choices=("lossless", "balanced", "speed"), default=None,
                    help="Quality/speed mode: lossless (FP16 KV, bit-exact), balanced (Q8_0 KV, near-lossless), speed (Q8_0 KV + MoE top-k + relaxed spec)")
    ap.add_argument("--speed-topk", type=int, default=None, help="Active MoE experts in speed mode (e.g. 6)")
    ap.add_argument("--speed-delta", type=float, default=None, help="Relaxed speculative logit margin in speed mode (e.g. 0.35)")
    ap.add_argument("--decode-wire", choices=("auto", "f32", "bf16"), default=None,
                    help="TP>1 decode allreduce wire (default auto: f32 in lossless, bf16 in balanced/speed; bf16 is lossy)")
    ap.add_argument("--p2p", choices=("auto", "off"), default=None,
                    help="Direct GPU P2P on TP>1: auto (default, with host fallback) or off (host-staging AllReduce)")
    ap.add_argument("--no-p2p", dest="p2p", action="store_const", const="off",
                    help="Disable direct GPU P2P on TP>1 (alias for --p2p off)")
    ap.add_argument("--embed-host", action=argparse.BooleanOptionalAction, default=None,
                    help="Enable or disable host embeddings (deepseek41 only)")
    ap.add_argument("--moe-host-gb", type=_moe_host_gb, default=None, metavar="auto|GiB",
                    help="Host RAM for expert offload, auto or 0..4096 GiB (deepseek41 only)")
    ap.add_argument("--xeh", type=_xeh_path, default=None, metavar="auto|off|PATH",
                    help="Expert usage profile (deepseek41 only)")
    ap.add_argument("--prefill-borrow", action=argparse.BooleanOptionalAction, default=None,
                    help="Enable or disable borrowing during prefill (deepseek41 only)")
    ap.add_argument("--mtp", type=int, default=-1,
                    help="MTP speculative draft depth 0..7 (-1 = auto); Qwen4 wide MTP uses depths 1..3 with 2..8 slots")
    ap.add_argument("--lookup", "--prompt-lookup", dest="lookup", type=int, default=None,
                    help="Prompt-lookup n-gram draft depth 0..7 verified by the target model (--slots 1; no --mtp, "
                         "--dflash or --draft; DeepSeek-V4.1 takes 1..5 instead of a DSpark --draft). "
                         "Omitted defers to B70_PROMPT_LOOKUP; 0 disables explicitly")
    ap.add_argument("--mtp-adaptive", action="store_true", help="Enable adaptive MTP draft depth (Wave-4A)")
    ap.add_argument("--mtp-tau", type=float, default=None, help="Adaptive MTP per-step confidence threshold tau")
    ap.add_argument("--mtp-tau-cum", type=float, default=None, help="Adaptive MTP cumulative confidence threshold tau_cum")
    ap.add_argument("--slots", type=int, default=1, help="Wide-batch slot count 1..64, 1..128 for DeepSeek-V4.1 (>1 enables continuous wide-batching)")
    ap.add_argument("--max-in-flight", type=_nonnegative_int, default=0, metavar="N",
                    help="Limit running plus queued generation requests across all replicas (default 0: unlimited)")
    ap.add_argument("--dflash", default="", help="Native Qwen4 DFlash-2 drafter directory (qwen4exp; --slots 1..8, no --mtp > 0)")
    ap.add_argument("--dflash-spec", "--spec", dest="dflash_spec", type=int, default=None,
                    help="Maximum drafts per step (1..7 for Qwen4, Inkling-2 or Muse Glimmer DFlash-2 [Muse default 3], "
                    "1..4 for Gemma-4 or Qwen3.5-family MTP, "
                    "1..5 for DeepSeek-V4.1 DSpark; default 5, 1..3 for NemoChonk MTP (default 3))")
    ap.add_argument("--draft", default="", help="Single-slot Inkling-2-Mini or Muse Glimmer DFlash-2 drafter, Gemma-4 assistant, "
                    "compatible Qwen3.5-family dense nextn drafter, DeepSeek-V4.1 DSpark drafter, or NemoChonk MTP GGUF")
    ap.add_argument("--vision", default="", help="Vision projector GGUF (--slots 1, compatible with muse-glimmer "
                    "--draft). Image inputs accept base64, "
                    "public HTTP(S), or files under ARCANE_IMAGE_ROOT (default: working directory).")
    ap.add_argument("--audio", default="", metavar="PATH",
                    help="MiniCPM-o 5.5 native audio encoder GGUF (--slots 1, no drafter).")
    ap.add_argument("--tts", default="", metavar="PATH",
                    help="MiniCPM-o 5.5 native TTS talker GGUF (--slots 1, one card, no drafter).")
    ap.add_argument("--token2wav", default="", metavar="DIR",
                    help="MiniCPM-o 5.5 native token2wav GGUF directory (--slots 1, one card, no drafter).")
    ap.add_argument("--max-slice-nums", type=_max_slice_nums_arg, default=MINICPMO_DEFAULT_MAX_SLICE_NUMS,
                    metavar="1..9",
                    help="Default MiniCPM-o vision max_slice_nums (1..9, default 9 full-detail lossless; "
                         "values < 9 require worker max_slice_nums=1 capability)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--tool-dialect", choices=TOOL_DIALECT_CHOICES, default="auto",
                    help="Function call format (auto reads the model's tokenizer chat template)")
    ap.add_argument("--strict-params", action="store_true",
                    help="Reject non-greedy sampling parameters when the engine lacks sampling support")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--cors-origins", default=os.environ.get("ARCANE_CORS_ORIGINS", "*"),
                    help="Comma-separated browser origins or * (default ARCANE_CORS_ORIGINS or *)")
    ap.add_argument("--allow-private-network", action="store_true",
                    help="Let the exact --cors-origins pages reach this server from a public site "
                         "(Chrome Private Network Access); refused with --cors-origins '*'")
    ap.add_argument("--auth-token-file", default="", metavar="PATH",
                    help="Require the pairing token in this file as Authorization: Bearer or X-Arcane-Pair-Token. "
                         "A missing file is created with mode 0600. ARCANE_STUDIO_TOKEN takes precedence")
    ap.add_argument("--tts-helper", metavar="URL_OR_SPEC",
                    help="Speech synthesis via tts[:model[@device]], http(s)://host[:port][/v1] "
                         "or cmd:program {text} {wav}")
    ap.add_argument("--tts-helper-idle-ttl", type=_audio_idle_ttl, default=0, metavar="SECONDS",
                    help="Load managed TTS on demand and reap after this many idle seconds (0 keeps it loaded)")
    ap.add_argument("--voice-server", default=os.environ.get("ARCANE_VOICE_SERVER") or None, metavar="URL",
                    help="Loopback http://HOST:PORT of a running arcane-voice --serve. Adds the WebSocket endpoints "
                         "/v1/realtime and /v1/audio/transcriptions/stream, and serves /v1/audio/speech, voices and "
                         "transcriptions where no --tts-helper / --audio-helper does. It gets this server's pairing "
                         "token (default ARCANE_VOICE_SERVER, else voice_server in --studio-config)")
    ap.add_argument("--vision-helper", default="", metavar="URL_OR_SPEC",
                    help="Secondary vision model for text-only primaries: an OpenAI-compatible URL "
                         "(http://127.0.0.1:PORT[/v1]) or a managed '<model.gguf>::<mmproj.gguf>' / catalog ID")
    ap.add_argument("--vision-helper-card", type=int, default=None,
                    help="Card for a managed --vision-helper (default: the lowest card no replica uses)")
    ap.add_argument("--vision-helper-mode", choices=VISION_HELPER_MODES, default="auto",
                    help="Helper prompt: auto/ui (OCR + UI elements with [x, y]), ocr, or describe")
    ap.add_argument("--audio-helper", default="", metavar="URL_OR_SPEC",
                    help="Transcriber for input_audio/audio_url parts: an OpenAI-compatible "
                         "/v1/audio/transcriptions URL (whisper-server /inference fallback), a managed "
                         "'asr[:<model>]' XPU/CPU helper (Whisper / Qwen3-ASR; aliases whisper-tiny.en, "
                         "whisper-base.en, whisper-small, qwen3-asr-0.6b; $ARCANE_ASR_PYTHON, "
                         "$ARCANE_AUDIO_HELPER_CARD), a managed 'whisper:[<server-bin>::]<model.bin>', "
                         "or 'cmd:<template with {wav}>'. Prefix the spec with 'live:' for live PCM turns.")
    ap.add_argument("--max-live-audio-sessions", type=_nonnegative_int, default=2, metavar="N",
                    help="Concurrent sessions per live: audio helper (default 2, 0 disables live input)")
    ap.add_argument("--audio-helper-idle-ttl", type=_audio_idle_ttl, metavar="SECONDS",
                    default=os.environ.get("ARCANE_AUDIO_HELPER_IDLE_TTL", "0"),
                    help="Start managed ASR/Whisper on demand and unload after this many idle seconds "
                         "(ARCANE_AUDIO_HELPER_IDLE_TTL, default 0 starts immediately and stays loaded)")
    ap.add_argument("--video-audio", action="store_true",
                    help="Transcribe each video_url soundtrack via --audio-helper and prepend [Video Audio]")
    ap.add_argument("--video-model-dir", default="", metavar="DIR",
                    help="LTX 2.5 safetensors model directory enabling POST /v1/videos/generations "
                         "(503 when unset)")
    ap.add_argument("--video-output-dir", default="", metavar="DIR",
                    help="Sandbox directory for generated video outputs and tokens files "
                         "(default ./video_outputs)")
    ap.add_argument("--video-binary", default="", metavar="PATH",
                    help="Optional path to standalone arcane_ltx25 (default: beside --engine-bin or on PATH)")
    ap.add_argument("--video-minimax-h3-binary", default="", metavar="PATH",
                    help="Optional path to standalone arcane_minimax_h3 (default: beside --video-binary or --engine-bin, or on PATH)")
    ap.add_argument("--video-minimax-h3-model-dir", default="", metavar="DIR",
                    help="Optional MiniMax-H3 model directory override (default: --video-model-dir)")
    ap.add_argument("--video-vae-dir", default="", metavar="DIR",
                    help="Optional MiniMax-H3 official VAE directory passed as --vae-dir (default: colocated with model)")
    ap.add_argument("--video-timeout", type=float, default=3600.0, metavar="SECONDS",
                    help="Timeout in seconds for one arcane_ltx25 subprocess run (default: 3600)")
    return ap


def _ollama_chat_request(body: dict) -> dict:
    options = body.get("options", {})
    if not isinstance(options, dict):
        raise ChatRequestError("options must be an object")
    req = {"stream": _parse_strict_bool(body.get("stream", True), "stream")}
    if "format" in body:
        req["format"] = body["format"]
    if "max_slice_nums" in body:
        req["max_slice_nums"] = body["max_slice_nums"]
    elif "max_slice_nums" in options:
        req["max_slice_nums"] = options["max_slice_nums"]
    # Ollama's boolean thinking switch (#290) maps onto the existing architecture-specific
    # enable_thinking flag. Omitted/null and named levels ("low"/"medium"/"high") keep the
    # model's default path; any other JSON type is a client error, not a silent drop.
    think = body.get("think")
    if isinstance(think, bool):
        req["enable_thinking"] = think
    elif think is not None and not isinstance(think, str):
        raise ChatRequestError("think must be a boolean or a thinking level string")
    for name in ("temperature", "top_p", "top_k", "min_p", "seed", "stop"):
        if name in options:
            req[name] = options[name]
    for name, target in (("repeat_penalty", "repetition_penalty"), ("repeat_last_n", "repetition_last_n"),
                         ("num_predict", "max_tokens")):
        if name in options:
            req[target] = options[name]
    if "max_tokens" in req and (type(req["max_tokens"]) is not int
                                or not -1 <= req["max_tokens"] <= _MAX_GENERATION_TOKENS):
        raise ChatRequestError(f"num_predict must be an integer between -1 and {_MAX_GENERATION_TOKENS}")
    if req.get("seed") == -1:
        req.pop("seed")  # Ollama's random seed convention
    messages = body.get("messages", [])
    if not isinstance(messages, list) or any(not isinstance(msg, dict) for msg in messages):
        raise ChatRequestError("messages must be a list of message objects")
    converted = []
    for msg in messages:
        msg = dict(msg)
        if msg.get("role") == "assistant" and "thinking" in msg:
            msg["reasoning_content"] = msg["thinking"]
        if msg.get("role") == "tool" and "tool_name" in msg:
            msg["name"] = msg["tool_name"]
        if isinstance(msg.get("tool_calls"), list):
            msg["tool_calls"] = [
                {"type": "function", **call} if isinstance(call, dict) else call
                for call in msg["tool_calls"]
            ]
        if msg.get("images"):
            images = msg["images"]
            if not isinstance(images, list) or any(not isinstance(data, str) for data in images):
                raise ChatRequestError("images must be a list of base64 strings")
            parts = []
            for data in images:
                url = data if data.startswith("data:image/") else f"data:{_sniff_image_mime(data)};base64," + data
                parts.append({"type": "image_url", "image_url": {"url": url}})
            text = msg.get("content", "")
            if text:
                parts.append({"type": "text", "text": text})
            msg["content"] = parts
        converted.append(msg)
    req["messages"] = converted
    if body.get("tools") is not None and body["tools"] != []:
        req["tools"] = body["tools"]
        for field in ("tool_choice", "parallel_tool_calls"):
            if field in body:
                req[field] = body[field]
    return req


_IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"P6", "image/x-portable-pixmap"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)


def _sniff_image_mime(data_b64: str) -> str:
    """MIME type from an image's magic bytes (Ollama sends bare base64 without a media type)."""
    try:
        head = base64.b64decode(data_b64[:24], validate=False)
    except ValueError:
        return "image/unknown"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    for magic, mime in _IMAGE_MAGIC:
        if head.startswith(magic):
            return mime
    return "image/unknown"


def _ollama_generate_request(body: dict) -> dict:
    """Map Ollama /api/generate (prompt, images, system) onto the /api/chat request path."""
    if body.get("raw"):
        raise ChatRequestError("raw /api/generate is not supported; omit raw to use the model chat template")
    prompt = body.get("prompt", "")
    system = body.get("system")
    if not isinstance(prompt, str):
        raise ChatRequestError("prompt must be a string")
    if system is not None and not isinstance(system, str):
        raise ChatRequestError("system must be a string")
    user: dict[str, Any] = {"role": "user", "content": prompt}
    if body.get("images") is not None:
        user["images"] = body["images"]
    messages = ([{"role": "system", "content": system}] if system else []) + [user]
    if not prompt and not user.get("images"):
        messages = []  # Same lifecycle probe as /api/chat with no messages.
    chat = {k: v for k, v in body.items() if k in ("options", "stream", "think", "model", "format", "max_slice_nums")}
    return _ollama_chat_request({**chat, "messages": messages})


def _ollama_generate_event(event: dict) -> dict:
    message = event.pop("message", {})
    out = {"model": event.pop("model"), "created_at": event.pop("created_at"),
           "response": message.get("content") or ""}
    if message.get("thinking"):
        out["thinking"] = message["thinking"]
    out.update(event)
    return out


_ANTHROPIC_STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


def _anthropic_text_blocks(value: Any, field: str) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or any(not isinstance(b, dict) or b.get("type") != "text" for b in value):
        raise ChatRequestError(f"{field} must be a string or a list of text blocks")
    return "\n\n".join(str(b.get("text") or "") for b in value)


def _anthropic_image_part(block: dict) -> dict:
    source = block.get("source")
    if not isinstance(source, dict):
        raise ChatRequestError("image blocks need a source object")
    if source.get("type") == "base64":
        media, data = source.get("media_type"), source.get("data")
        if not isinstance(media, str) or not media.startswith("image/") or not isinstance(data, str):
            raise ChatRequestError("base64 image sources need an image/* media_type and data")
        url = f"data:{media};base64,{data}"
    elif source.get("type") == "url" and isinstance(source.get("url"), str) and source["url"]:
        url = source["url"]
    else:
        raise ChatRequestError("image source.type must be base64 or url")
    part: dict[str, Any] = {"type": "image_url", "image_url": {"url": url}}
    if "max_slice_nums" in block:
        part["max_slice_nums"] = block["max_slice_nums"]
    elif "max_slice_nums" in source:
        part["max_slice_nums"] = source["max_slice_nums"]
    return part


def _anthropic_tool_result(block: dict) -> dict:
    content = block.get("content", "")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append({"type": "text", "text": str(item.get("text") or "")})
            elif isinstance(item, dict) and item.get("type") == "image":
                parts.append(_anthropic_image_part(item))
            else:
                raise ChatRequestError("tool_result content must be text or image blocks")
        if all(p["type"] == "text" for p in parts):
            content = "".join(p["text"] for p in parts)
        else:
            content = parts
    elif not isinstance(content, str):
        raise ChatRequestError("tool_result content must be a string or a list of blocks")
    if block.get("is_error"):
        if isinstance(content, str):
            content = "Error: " + content
        else:
            content.insert(0, {"type": "text", "text": "Error: "})
    tool_id = block.get("tool_use_id")
    if not isinstance(tool_id, str) or not tool_id:
        raise ChatRequestError("tool_result blocks need a tool_use_id")
    return {"role": "tool", "tool_call_id": tool_id, "content": content}


def _anthropic_chat_request(body: dict) -> dict:
    """Map an Anthropic Messages API request onto Arcane's chat pipeline."""
    config = body.get("output_config")
    if config is not None:
        if not isinstance(config, dict):
            raise ChatRequestError("output_config must be an object")
        if config.keys() - {"format"}:
            raise ChatRequestError("Only format is supported in output_config")
    max_tokens = body.get("max_tokens")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ChatRequestError("max_tokens must be a positive integer")
    stream = _parse_strict_bool(body.get("stream", False), "stream")
    req: dict[str, Any] = {"max_tokens": max_tokens, "stream": stream}
    if config is not None:
        req["output_config"] = config
    if "max_slice_nums" in body:
        req["max_slice_nums"] = body["max_slice_nums"]
    for name in ("temperature", "top_p", "top_k"):
        if body.get(name) is not None:
            req[name] = body[name]
    stops = body.get("stop_sequences")
    if stops is not None:
        if not isinstance(stops, list) or any(not isinstance(s, str) or not s for s in stops):
            raise ChatRequestError("stop_sequences must be a list of nonempty strings")
        if stops:
            req["stop"] = stops
    thinking = body.get("thinking")
    if thinking is not None:
        kind = thinking.get("type") if isinstance(thinking, dict) else None
        if kind not in ("enabled", "disabled", "adaptive"):
            raise ChatRequestError("thinking.type must be enabled, disabled or adaptive")
        req["enable_thinking"] = kind != "disabled"
    messages: list[dict] = []
    system = body.get("system")
    if system not in (None, "", []):
        messages.append({"role": "system", "content": _anthropic_text_blocks(system, "system")})
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw or any(not isinstance(m, dict) for m in raw):
        raise ChatRequestError("messages must be a nonempty list of message objects")
    for m in raw:
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant"):
            raise ChatRequestError("message role must be user or assistant")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list) or not content or any(not isinstance(b, dict) for b in content):
            raise ChatRequestError("message content must be a string or a nonempty list of content blocks")
        parts: list[dict] = []
        calls: list[dict] = []
        reasoning: list[str] = []
        for block in content:
            kind = block.get("type")
            if kind == "text":
                parts.append({"type": "text", "text": str(block.get("text") or "")})
            elif kind == "image" and role == "user":
                parts.append(_anthropic_image_part(block))
            elif kind == "tool_use" and role == "assistant":
                name, args = block.get("name"), block.get("input", {})
                if not isinstance(name, str) or not isinstance(args, dict):
                    raise ChatRequestError("tool_use blocks need a name and an input object")
                calls.append({"id": str(block.get("id") or "toolu_" + uuid.uuid4().hex), "type": "function",
                              "function": {"name": name, "arguments": _tool_json(args)}})
            elif kind == "tool_result" and role == "user":
                messages.append(_anthropic_tool_result(block))
            elif kind in ("thinking", "redacted_thinking") and role == "assistant":
                if isinstance(block.get("thinking"), str):
                    reasoning.append(block["thinking"])
            else:
                raise ChatRequestError(f"Unsupported {role} content block type {kind!r}")
        if role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": "".join(p["text"] for p in parts)}
            if calls:
                msg["tool_calls"] = calls
            if reasoning:
                msg["reasoning_content"] = "".join(reasoning)
            messages.append(msg)
        elif parts:
            messages.append({"role": "user", "content": parts})
    tools = body.get("tools")
    if tools not in (None, []):
        if not isinstance(tools, list):
            raise ChatRequestError("tools must be a list")
        converted = []
        for tool in tools:
            if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or \
                    tool.get("type") not in (None, "custom"):
                raise ChatRequestError("Only custom client tools (name, description, input_schema) are supported")
            fn = {"name": tool["name"], "parameters": tool.get("input_schema") or {"type": "object", "properties": {}}}
            if tool.get("description"):
                fn["description"] = tool["description"]
            converted.append({"type": "function", "function": fn})
        req["tools"] = converted
    choice = body.get("tool_choice")
    if choice is not None:
        kind = choice.get("type") if isinstance(choice, dict) else None
        if kind == "tool" and isinstance(choice.get("name"), str):
            req["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
        elif kind in ("auto", "any", "none"):
            req["tool_choice"] = {"auto": "auto", "any": "required", "none": "none"}[kind]
        else:
            raise ChatRequestError("tool_choice.type must be auto, any, tool or none")
        if choice.get("disable_parallel_tool_use") is True:
            req["parallel_tool_calls"] = False
    req["messages"] = messages
    return req


def _anthropic_stop(finish_reason: str, stop_sequence: str | None) -> dict:
    reason = "stop_sequence" if stop_sequence is not None else _ANTHROPIC_STOP.get(finish_reason, "end_turn")
    return {"stop_reason": reason, "stop_sequence": stop_sequence}


def _anthropic_message(msg_id: str, model: str, msg: dict, finish_reason: str, usage: dict,
                       stop_sequence: str | None = None) -> dict:
    content: list[dict] = []
    if msg.get("reasoning_content"):
        content.append({"type": "thinking", "thinking": msg["reasoning_content"], "signature": ""})
    if msg.get("content"):
        content.append({"type": "text", "text": msg["content"]})
    for call in msg.get("tool_calls") or []:
        try:
            args = _history_arguments(call["function"])
        except ChatRequestError:
            args = {}
        content.append({"type": "tool_use", "id": call.get("id") or "toolu_" + uuid.uuid4().hex,
                        "name": call["function"]["name"], "input": args})
    return {"id": msg_id, "type": "message", "role": "assistant", "model": model, "content": content,
            **_anthropic_stop(finish_reason, stop_sequence),
            "usage": {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"]}}


class _AnthropicStream:
    """Anthropic Messages SSE events: message_start, content blocks, message_delta, message_stop."""

    def __init__(self, write: Callable[[bytes], Any], msg_id: str, model: str, input_tokens: int) -> None:
        self.write, self.msg_id, self.model, self.input_tokens = write, msg_id, model, input_tokens
        self.block: str | None = None
        self.index = -1

    def event(self, name: str, data: dict) -> None:
        self.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode("utf-8"))

    def start(self) -> None:
        self.event("message_start", {"type": "message_start", "message": {
            "id": self.msg_id, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": self.input_tokens, "output_tokens": 0}}})

    def _open(self, kind: str, block: dict) -> None:
        self.close_block()
        self.index += 1
        self.block = kind
        self.event("content_block_start", {"type": "content_block_start", "index": self.index,
                                           "content_block": block})

    def close_block(self) -> None:
        if self.block is not None:
            self.event("content_block_stop", {"type": "content_block_stop", "index": self.index})
            self.block = None

    def thinking(self, text: str) -> None:
        if text:
            if self.block != "thinking":
                self._open("thinking", {"type": "thinking", "thinking": ""})
            self.event("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                               "delta": {"type": "thinking_delta", "thinking": text}})

    def text(self, text: str) -> None:
        if text:
            if self.block != "text":
                self._open("text", {"type": "text", "text": ""})
            self.event("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                               "delta": {"type": "text_delta", "text": text}})

    def tool_calls(self, calls: list[dict]) -> None:
        for call in calls:
            fn = call.get("function") or {}
            self._open("tool_use", {"type": "tool_use", "id": call.get("id") or "toolu_" + uuid.uuid4().hex,
                                    "name": fn.get("name", ""), "input": {}})
            args = fn.get("arguments", "")
            partial = args if isinstance(args, str) else _tool_json(args)
            if partial:
                self.event("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                                   "delta": {"type": "input_json_delta", "partial_json": partial}})
            self.close_block()

    def finish(self, finish_reason: str, output_tokens: int, warning: str | None = None,
               stop_sequence: str | None = None) -> None:
        self.close_block()
        delta = {"type": "message_delta",
                 "delta": _anthropic_stop(finish_reason, stop_sequence),
                 "usage": {"output_tokens": output_tokens}}
        if warning:
            delta["x_arcane_warning"] = warning
        self.event("message_delta", delta)
        self.event("message_stop", {"type": "message_stop"})


def _responses_content_parts(content: Any, role: str) -> Any:
    """Normalize OpenAI Responses message content (string or typed part list) into chat content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ChatRequestError("Responses message content must be a string or a list of content parts")
    parts: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            raise ChatRequestError("Responses content parts must be objects")
        kind = item.get("type")
        if kind in ("input_text", "output_text", "text"):
            parts.append({"type": "text", "text": str(item.get("text") or "")})
        elif kind == "refusal":
            parts.append({"type": "text", "text": str(item.get("refusal") or "")})
        elif kind == "input_image":
            if role != "user":
                raise ChatRequestError("input_image parts are only supported on user messages")
            raw_url = item.get("image_url")
            url = raw_url.get("url") if isinstance(raw_url, dict) else raw_url
            if not isinstance(url, str) or not url:
                raise ChatRequestError("input_image parts require an image_url string")
            img_part: dict[str, Any] = {"type": "image_url", "image_url": {"url": url}}
            if "max_slice_nums" in item:
                img_part["max_slice_nums"] = item["max_slice_nums"]
            parts.append(img_part)
        elif kind == "image_url" and role == "user":
            parts.append(item)
        else:
            raise ChatRequestError(f"Unsupported Responses content part type {kind!r}")
    if all(p.get("type") == "text" for p in parts):
        return "".join(p["text"] for p in parts)
    return parts


def _responses_tool_output(value: Any) -> Any:
    """Normalize function_call_output.output into chat tool-message content."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = _responses_content_parts(value, "user")
        return parts
    if isinstance(value, (dict, int, float, bool)):
        return json.dumps(value, ensure_ascii=False)
    raise ChatRequestError("function_call_output.output must be a string, list, or JSON value")


def _responses_chat_request(body: dict) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map an OpenAI Responses API request (POST /v1/responses) onto Arcane's chat pipeline."""
    stream = _parse_strict_bool(body.get("stream", False), "stream")
    req: dict[str, Any] = {"stream": stream}
    if "model" in body and body["model"] is not None:
        req["model"] = body["model"]

    max_out = body.get("max_output_tokens")
    if max_out is not None:
        if type(max_out) is not int or not 1 <= max_out <= _MAX_GENERATION_TOKENS:
            raise ChatRequestError(f"max_output_tokens must be an integer between 1 and {_MAX_GENERATION_TOKENS}")
        req["max_tokens"] = max_out

    for name in (
        "temperature", "top_p", "top_k", "seed",
        "presence_penalty", "frequency_penalty",
        "max_slice_nums", "chat_template_kwargs",
        "enable_thinking", "reasoning_effort",
        "parallel_tool_calls", "stop", "stop_token_ids",
        "strict_tool_call_required",
    ):
        if body.get(name) is not None:
            req[name] = body[name]

    reasoning = body.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, dict):
            raise ChatRequestError("reasoning must be an object")
        req["reasoning"] = reasoning

    text_cfg = body.get("text")
    if text_cfg is not None:
        if not isinstance(text_cfg, dict):
            raise ChatRequestError("text must be an object")
        fmt = text_cfg.get("format")
        if fmt is not None:
            if not isinstance(fmt, dict):
                raise ChatRequestError("text.format must be an object")
            ftype = fmt.get("type")
            if ftype == "text":
                pass
            elif ftype == "json_object":
                req["response_format"] = {"type": "json_object"}
            elif ftype == "json_schema":
                if "json_schema" in fmt and isinstance(fmt["json_schema"], dict):
                    req["response_format"] = fmt
                else:
                    schema_obj = {k: v for k, v in fmt.items() if k != "type"}
                    req["response_format"] = {"type": "json_schema", "json_schema": schema_obj}
            else:
                raise ChatRequestError(f"Unsupported text.format.type {ftype!r}")

    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise ChatRequestError("instructions must be a string")

    raw_input = body.get("input")
    if raw_input is None:
        raise ChatRequestError("input is required")

    messages: list[dict[str, Any]] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})

    pending_reasoning: list[str] = []

    def _flush_reasoning(msg: dict[str, Any]) -> None:
        if pending_reasoning:
            existing = str(msg.get("reasoning_content") or "")
            msg["reasoning_content"] = existing + "".join(pending_reasoning)
            pending_reasoning.clear()

    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                raise ChatRequestError("Each item in input must be an object or string")
            kind = item.get("type")
            if kind == "function_call":
                name = item.get("name")
                if not isinstance(name, str) or not name:
                    raise ChatRequestError("function_call items require a nonempty name")
                call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:24]}")
                raw_args = item.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    args_str = _tool_json(raw_args)
                elif isinstance(raw_args, str):
                    args_str = raw_args
                else:
                    raise ChatRequestError("function_call.arguments must be a JSON string or object")
                call_obj = {"id": call_id, "type": "function", "function": {"name": name, "arguments": args_str}}
                if messages and messages[-1].get("role") == "assistant" and "tool_calls" in messages[-1]:
                    messages[-1]["tool_calls"].append(call_obj)
                    _flush_reasoning(messages[-1])
                else:
                    asst: dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": [call_obj]}
                    _flush_reasoning(asst)
                    messages.append(asst)
            elif kind == "function_call_output":
                call_id = item.get("call_id")
                if not isinstance(call_id, str) or not call_id:
                    raise ChatRequestError("function_call_output items require a nonempty call_id")
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _responses_tool_output(item.get("output", "")),
                })
            elif kind == "reasoning":
                summary = item.get("summary")
                if isinstance(summary, list):
                    for part in summary:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            pending_reasoning.append(part["text"])
                elif isinstance(item.get("content"), str):
                    pending_reasoning.append(item["content"])
            elif kind in (None, "message"):
                role = item.get("role")
                if role not in ("system", "developer", "user", "assistant", "tool"):
                    raise ChatRequestError(f"Unsupported Responses message role {role!r}")
                content = _responses_content_parts(item.get("content", ""), role)
                if role == "tool":
                    call_id = item.get("tool_call_id") or item.get("call_id")
                    if not isinstance(call_id, str) or not call_id:
                        raise ChatRequestError("tool messages require a tool_call_id or call_id")
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
                else:
                    msg_obj: dict[str, Any] = {"role": role, "content": content}
                    if role == "assistant":
                        _flush_reasoning(msg_obj)
                    messages.append(msg_obj)
            else:
                raise ChatRequestError(f"Unsupported Responses input item type {kind!r}")
    else:
        raise ChatRequestError("input must be a string or a list of input items")

    if not messages:
        raise ChatRequestError("input must contain at least one message or item")

    raw_tools = body.get("tools")
    normalized_tools_echo: list[dict[str, Any]] = []
    if raw_tools not in (None, []):
        if not isinstance(raw_tools, list):
            raise ChatRequestError("tools must be a list")
        converted: list[dict[str, Any]] = []
        for tool in raw_tools:
            if not isinstance(tool, dict):
                raise ChatRequestError("Each tool must be an object")
            ttype = tool.get("type")
            if ttype != "function":
                raise ChatRequestError(f"Only function tools are supported on /v1/responses (got {ttype!r})")
            if isinstance(tool.get("function"), dict):
                fn_src = tool["function"]
            else:
                fn_src = tool
            name = fn_src.get("name")
            if not isinstance(name, str) or not name:
                raise ChatRequestError("Function tools require a nonempty name")
            params = fn_src.get("parameters")
            if params is None:
                params = {"type": "object", "properties": {}}
            elif not isinstance(params, dict):
                raise ChatRequestError("Function tool parameters must be a JSON schema object")
            fn: dict[str, Any] = {"name": name, "parameters": params}
            if fn_src.get("description") is not None:
                fn["description"] = str(fn_src["description"])
            converted.append({"type": "function", "function": fn})
            echo_tool: dict[str, Any] = {"type": "function", "name": name, "parameters": params}
            if "description" in fn:
                echo_tool["description"] = fn["description"]
            if "strict" in fn_src:
                echo_tool["strict"] = fn_src["strict"]
            normalized_tools_echo.append(echo_tool)
        req["tools"] = converted

    raw_choice = body.get("tool_choice")
    if raw_choice is not None:
        if isinstance(raw_choice, str):
            if raw_choice not in ("auto", "none", "required"):
                raise ChatRequestError("tool_choice must be auto, none, required, or a function selector")
            req["tool_choice"] = raw_choice
        elif isinstance(raw_choice, dict):
            if raw_choice.get("type") == "function":
                if isinstance(raw_choice.get("name"), str) and raw_choice["name"]:
                    req["tool_choice"] = {"type": "function", "function": {"name": raw_choice["name"]}}
                elif isinstance(raw_choice.get("function"), dict) and isinstance(raw_choice["function"].get("name"), str):
                    req["tool_choice"] = raw_choice
                else:
                    raise ChatRequestError("function tool_choice requires a nonempty name")
            else:
                raise ChatRequestError("tool_choice object must have type='function'")
        else:
            raise ChatRequestError("tool_choice must be a string or object")

    req["messages"] = messages
    meta = {
        "instructions": instructions,
        "max_output_tokens": max_out,
        "temperature": body.get("temperature"),
        "top_p": body.get("top_p"),
        "parallel_tool_calls": body.get("parallel_tool_calls", True),
        "previous_response_id": body.get("previous_response_id"),
        "reasoning": reasoning if reasoning is not None else {"effort": None, "summary": None},
        "tools": normalized_tools_echo,
        "tool_choice": raw_choice if raw_choice is not None else "auto",
        "metadata": body.get("metadata") if isinstance(body.get("metadata"), dict) else {},
    }
    return req, meta


def _responses_usage(usage: dict[str, Any], reasoning_tokens: int = 0) -> dict[str, Any]:
    cached = 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        cached = details["cached_tokens"]
    inp = int(usage.get("prompt_tokens") or 0)
    out = int(usage.get("completion_tokens") or 0)
    rtoks = max(0, min(out, int(reasoning_tokens or 0)))
    return {
        "input_tokens": inp,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": out,
        "output_tokens_details": {"reasoning_tokens": rtoks},
        "total_tokens": inp + out,
    }


def _responses_shell(
    resp_id: str,
    created_at: int,
    model: str,
    meta: dict[str, Any],
    *,
    status: str,
    output: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
    incomplete_details: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": meta.get("instructions"),
        "max_output_tokens": meta.get("max_output_tokens"),
        "model": model,
        "output": output,
        "parallel_tool_calls": meta.get("parallel_tool_calls", True),
        "previous_response_id": meta.get("previous_response_id"),
        "reasoning": meta.get("reasoning", {"effort": None, "summary": None}),
        "temperature": meta.get("temperature"),
        "top_p": meta.get("top_p"),
        "tools": meta.get("tools", []),
        "tool_choice": meta.get("tool_choice", "auto"),
        "usage": usage,
        "metadata": meta.get("metadata", {}),
    }


def _responses_message(
    resp_id: str,
    created_at: int,
    model: str,
    msg: dict[str, Any],
    finish_reason: str,
    usage: dict[str, Any],
    meta: dict[str, Any],
    *,
    reasoning_tokens: int = 0,
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    has_reasoning = bool(msg.get("reasoning_content"))
    if has_reasoning:
        output.append({
            "id": f"rs_{uuid.uuid4().hex[:24]}",
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": msg["reasoning_content"]}],
        })
    if msg.get("content"):
        output.append({
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": msg["content"], "annotations": []}],
        })
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        args = fn.get("arguments", "")
        args_str = args if isinstance(args, str) else _tool_json(args)
        output.append({
            "id": f"fc_{uuid.uuid4().hex[:24]}",
            "type": "function_call",
            "status": "completed",
            "call_id": call.get("id") or f"call_{uuid.uuid4().hex[:24]}",
            "name": fn.get("name", ""),
            "arguments": args_str,
        })
    incomplete = {"reason": "max_output_tokens"} if finish_reason == "length" else None
    status = "incomplete" if incomplete is not None else "completed"
    out_toks = int(usage.get("completion_tokens") or 0)
    eff_rtoks = (max(1, min(out_toks, reasoning_tokens)) if (has_reasoning and out_toks > 0) else 0)
    return _responses_shell(
        resp_id, created_at, model, meta,
        status=status, output=output,
        usage=_responses_usage(usage, reasoning_tokens=eff_rtoks),
        incomplete_details=incomplete,
    )


class _ResponsesStream:
    """OpenAI Responses API SSE stream (Codex CLI & OpenAI SDK wire protocol)."""

    def __init__(
        self,
        write: Callable[[bytes], Any],
        resp_id: str,
        created_at: int,
        model: str,
        meta: dict[str, Any],
    ) -> None:
        self.write = write
        self.resp_id = resp_id
        self.created_at = created_at
        self.model = model
        self.meta = meta
        self.seq = 0
        self.output: list[dict[str, Any]] = []
        self._open_kind: str | None = None  # "reasoning" | "message"
        self._open_index = -1
        self._open_id = ""
        self._open_buf: list[str] = []
        self._space = ""  # whitespace written while no message item was open

    def event(self, name: str, data: dict[str, Any]) -> None:
        payload = {"type": name, "sequence_number": self.seq, **data}
        self.seq += 1
        self.write(f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))

    def start(self) -> None:
        shell = _responses_shell(self.resp_id, self.created_at, self.model, self.meta,
                                 status="in_progress", output=[])
        self.event("response.created", {"response": shell})
        self.event("response.in_progress", {"response": shell})

    def _close_open(self) -> None:
        if self._open_kind is None:
            return
        full = "".join(self._open_buf)
        idx = self._open_index
        item_id = self._open_id
        if self._open_kind == "reasoning":
            part = {"type": "summary_text", "text": full}
            self.event("response.reasoning_summary_text.done", {
                "item_id": item_id, "output_index": idx, "summary_index": 0, "text": full,
            })
            self.event("response.reasoning_summary_part.done", {
                "item_id": item_id, "output_index": idx, "summary_index": 0, "part": part,
            })
            done_item = {"id": item_id, "type": "reasoning", "status": "completed", "summary": [part]}
            self.output.append(done_item)
            self.event("response.output_item.done", {"output_index": idx, "item": done_item})
        elif self._open_kind == "message":
            part = {"type": "output_text", "text": full, "annotations": []}
            self.event("response.output_text.done", {
                "item_id": item_id, "output_index": idx, "content_index": 0, "text": full,
            })
            self.event("response.content_part.done", {
                "item_id": item_id, "output_index": idx, "content_index": 0, "part": part,
            })
            done_item = {
                "id": item_id, "type": "message", "status": "completed",
                "role": "assistant", "content": [part],
            }
            self.output.append(done_item)
            self.event("response.output_item.done", {"output_index": idx, "item": done_item})
        self._open_kind = None
        self._open_id = ""
        self._open_buf = []

    def thinking(self, delta: str) -> None:
        if not delta:
            return
        if self._open_kind != "reasoning":
            self._close_open()
            self._open_kind = "reasoning"
            self._open_index = len(self.output)
            self._open_id = f"rs_{uuid.uuid4().hex[:24]}"
            self._open_buf = []
            self.event("response.output_item.added", {
                "output_index": self._open_index,
                "item": {"id": self._open_id, "type": "reasoning", "status": "in_progress", "summary": []},
            })
            self.event("response.reasoning_summary_part.added", {
                "item_id": self._open_id, "output_index": self._open_index, "summary_index": 0,
                "part": {"type": "summary_text", "text": ""},
            })
        self._open_buf.append(delta)
        self.event("response.reasoning_summary_text.delta", {
            "item_id": self._open_id, "output_index": self._open_index, "summary_index": 0, "delta": delta,
        })

    def text(self, delta: str, *, final: bool = False) -> None:
        if not delta:
            return
        if self._open_kind != "message":
            # Whitespace alone opens no message item: around tool calls the non-streaming response has none either.
            self._space += delta
            if self._space.isspace() and not final:
                return
            delta, self._space = self._space, ""
            self._close_open()
            self._open_kind = "message"
            self._open_index = len(self.output)
            self._open_id = f"msg_{uuid.uuid4().hex[:24]}"
            self._open_buf = []
            self.event("response.output_item.added", {
                "output_index": self._open_index,
                "item": {
                    "id": self._open_id, "type": "message", "status": "in_progress",
                    "role": "assistant", "content": [],
                },
            })
            self.event("response.content_part.added", {
                "item_id": self._open_id, "output_index": self._open_index, "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            })
        self._open_buf.append(delta)
        self.event("response.output_text.delta", {
            "item_id": self._open_id, "output_index": self._open_index, "content_index": 0, "delta": delta,
        })

    def tool_calls(self, calls: list[dict[str, Any]]) -> None:
        self._close_open()
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            args = fn.get("arguments", "")
            args_str = args if isinstance(args, str) else _tool_json(args)
            idx = len(self.output)
            item_id = f"fc_{uuid.uuid4().hex[:24]}"
            call_id = call.get("id") or f"call_{uuid.uuid4().hex[:24]}"
            self.event("response.output_item.added", {
                "output_index": idx,
                "item": {
                    "id": item_id, "type": "function_call", "status": "in_progress",
                    "call_id": call_id, "name": name, "arguments": "",
                },
            })
            if args_str:
                self.event("response.function_call_arguments.delta", {
                    "item_id": item_id, "output_index": idx, "delta": args_str,
                })
            self.event("response.function_call_arguments.done", {
                "item_id": item_id, "output_index": idx, "name": name, "arguments": args_str,
            })
            done_item = {
                "id": item_id, "type": "function_call", "status": "completed",
                "call_id": call_id, "name": name, "arguments": args_str,
            }
            self.output.append(done_item)
            self.event("response.output_item.done", {"output_index": idx, "item": done_item})

    def finish(
        self,
        finish_reason: str,
        usage: dict[str, Any],
        warning: str | None = None,
        *,
        reasoning_tokens: int = 0,
    ) -> None:
        space, self._space = self._space, ""
        kinds = {item["type"] for item in self.output}
        if "message" in kinds or "function_call" not in kinds:
            # Whitespace after prose, or the whole answer. Around calls alone the non-streaming response drops it too.
            self.text(space, final=True)
        self._close_open()
        incomplete = {"reason": "max_output_tokens"} if finish_reason == "length" else None
        status = "incomplete" if incomplete is not None else "completed"
        has_reasoning = any(item.get("type") == "reasoning" for item in self.output)
        out_toks = int(usage.get("completion_tokens") or 0)
        eff_rtoks = (max(1, min(out_toks, reasoning_tokens)) if (has_reasoning and out_toks > 0) else 0)
        final_resp = _responses_shell(
            self.resp_id, self.created_at, self.model, self.meta,
            status=status, output=list(self.output),
            usage=_responses_usage(usage, reasoning_tokens=eff_rtoks),
            incomplete_details=incomplete,
        )
        payload: dict[str, Any] = {"response": final_resp}
        if warning:
            payload["x_arcane_warning"] = warning
        self.event("response.incomplete" if incomplete is not None else "response.completed", payload)

    def fail(self, message: str, kind: str = "server_error") -> None:
        err = {"code": kind, "message": message}
        failed_resp = _responses_shell(
            self.resp_id, self.created_at, self.model, self.meta,
            status="failed", output=list(self.output), error=err,
        )
        self.event("response.failed", {"response": failed_resp})


_JSON_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}
_SCHEMA_METADATA = {"title", "description", "$comment", "default", "examples", "$schema", "$id"}


def _validate_json_schema(schema: Any, *, root: bool = True) -> None:
    """Check the native compiler's keyword subset. The worker decides satisfiability."""
    if not root and isinstance(schema, bool):
        return
    if not isinstance(schema, dict) or (root and not schema.keys() - _SCHEMA_METADATA):
        raise ChatRequestError("JSON schema must be a nonempty schema object")
    for key, value in schema.items():
        if key in _SCHEMA_METADATA or key == "const":
            continue
        if key == "type":
            types = value if isinstance(value, list) else [value]
            if (not types or any(not isinstance(t, str) or t not in _JSON_TYPES for t in types)
                    or len(set(types)) != len(types)):
                raise ChatRequestError("Invalid JSON schema type")
        elif key == "properties":
            if not isinstance(value, dict):
                raise ChatRequestError("JSON schema properties must be an object")
            for child in value.values():
                _validate_json_schema(child, root=False)
        elif key == "required":
            if (not isinstance(value, list) or any(not isinstance(k, str) for k in value)
                    or len(set(value)) != len(value)):
                raise ChatRequestError("JSON schema required must be a list of unique strings")
        elif key == "additionalProperties":
            if not isinstance(value, bool):
                raise ChatRequestError("JSON schema additionalProperties must be a boolean")
        elif key == "items":
            _validate_json_schema(value, root=False)
        elif key in ("enum", "anyOf", "oneOf"):
            if not isinstance(value, list) or not value:
                raise ChatRequestError(f"JSON schema {key} must be a nonempty list")
            if key != "enum":
                for child in value:
                    _validate_json_schema(child, root=False)
        else:
            raise ChatRequestError(f"Unsupported JSON schema keyword {key!r}")


def _parse_structured_output(req: dict, ollama: bool, anthropic: bool = False) -> bytes | None:
    """Return a J command prefix. The worker adds the final stop IDs and newline."""
    if ollama:
        fmt = req.get("format")
        if fmt is None or fmt == "":
            return None
        if fmt == "json":
            return b"J json_object"
        if not isinstance(fmt, dict):
            raise ChatRequestError("Ollama format must be 'json' or a JSON schema object")
        schema = fmt
    else:
        field = "output_config.format" if anthropic else "response_format"
        fmt = req.get("output_config", {}).get("format") if anthropic else req.get(field)
        if fmt is None:
            return None
        kind = fmt.get("type") if isinstance(fmt, dict) else None
        if not anthropic and kind == "text":
            return None
        if not anthropic and kind == "json_object":
            return b"J json_object"
        if kind != "json_schema":
            raise ChatRequestError(f"{field} type {kind!r} is not supported for constrained decoding")
        spec = fmt if anthropic else fmt.get("json_schema")
        if not isinstance(spec, dict):
            raise ChatRequestError("response_format.json_schema must be an object")
        if not anthropic and (not isinstance(spec.get("name"), str) or not spec["name"].strip()):
            raise ChatRequestError("response_format.json_schema.name must be a nonempty string")
        if not _parse_strict_bool(spec.get("strict", True), "strict"):
            raise ChatRequestError(f"{field} requires strict JSON schema decoding (strict=false is unsupported)")
        schema = spec.get("schema")
    _validate_json_schema(schema)
    payload = json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return b"J schema_hex " + payload.encode("utf-8").hex().encode("ascii")


def _parse_stops(req: dict) -> tuple[list[str], list[int]]:
    """The validated (stop strings, stop_token_ids) of a request."""
    text_stops = req.get("stop")
    if text_stops is None:
        text_stops = []
    elif isinstance(text_stops, str):
        text_stops = [text_stops]
    if not isinstance(text_stops, list) or any(not isinstance(s, str) or not s for s in text_stops):
        raise ChatRequestError("stop must be a nonempty string or a list of nonempty strings")
    extra_ids = req.get("stop_token_ids", [])
    if not isinstance(extra_ids, list) or any(type(t) is not int or t < 0 for t in extra_ids):
        raise ChatRequestError("stop_token_ids must be a list of nonnegative token IDs")
    return text_stops, extra_ids


def _check_json_thinking(body: dict) -> None:
    """Check the original switches, including named Ollama levels the text adapter ignores."""
    for source in (body, body.get("chat_template_kwargs")):
        if not isinstance(source, dict):
            continue
        for key in ("enable_thinking", "thinking", "think", "reasoning_effort", "reasoning"):
            value = source.get(key)
            switches = (value,)
            if key in ("thinking", "reasoning") and isinstance(value, dict):
                switches = (value.get("type"), value.get("effort"), value.get("enabled"))
            for switch in switches:
                if switch is None or switch == 0:
                    continue
                label = str(switch).strip().lower()
                if label and _QWEN4_EFFORT_ALIASES.get(label) != "off":
                    raise ChatRequestError(f"Explicit thinking ({key}) is incompatible with structured JSON output")
        if source.get("thinking_mode") == "thinking":
            raise ChatRequestError("Explicit thinking (thinking_mode) is incompatible with structured JSON output")


class _GenerationClock:
    """Per-request Ollama receipts (#291). Never divide N outputs by N-1 intervals.

    F chooses the first ID. G includes stdout and possibly a terminal stop step.
    W/WM has no per-request device timer, so its rate is callback wall throughput.
    ARCANE_OLLAMA_TIMING=usage preserves full counts on both paths and omits
    incompatible standard durations. post_first opts into a matched count/time
    pair for stock WebUI. By default retain the existing wide pair and native N.
    """

    def __init__(self, request_start_ns: int) -> None:
        self.request_start = request_start_ns
        self.gen_start: int | None = None
        self.prefill_end: int | None = None
        self.first_token: int | None = None
        self.last_token: int | None = None
        self.timed_tokens = 0
        self.end: int | None = None

    def start(self) -> None:
        self.gen_start = time.perf_counter_ns()
        self.prefill_end = self.first_token = self.last_token = self.end = None
        self.timed_tokens = 0

    def prefill(self) -> None:
        self.prefill_end = time.perf_counter_ns()

    def token(self, counted: bool) -> None:
        now = time.perf_counter_ns()
        if self.first_token is None:
            self.first_token = now
        if counted:
            self.last_token = now
            self.timed_tokens += 1

    def finish(self) -> None:
        self.end = time.perf_counter_ns()

    def fields(self, prompt_tokens: int, eval_count: int, cached_tokens: int | None,
               native_prefill: bool, observer: _PrefillObserver | None = None) -> dict[str, Any]:
        end = self.end if self.end is not None else time.perf_counter_ns()
        out = {"total_duration": max(0, end - self.request_start), "load_duration": 0}
        if self.gen_start is None:
            return out
        boundary = self.prefill_end if native_prefill and self.prefill_end is not None else self.first_token
        if boundary is None or not self.gen_start <= boundary <= end:
            return out
        mode = os.environ.get("ARCANE_OLLAMA_TIMING", "")
        receipt = observer.receipt if observer is not None else None
        detail = {"completion_tokens": eval_count}
        out["x_arcane_timing"] = detail
        prompt_ns = boundary - self.gen_start
        if receipt is not None:
            fed, pending, done = receipt
            words = fed.split()
            if len(words) < 4 or words[:2] != [b"@@FED", str(prompt_tokens).encode()]:
                return out
            prompt_ns = _worker_ns(words[3])
            detail["worker_prefill_wall_ns"] = prompt_ns
        if cached_tokens == 0 and prompt_tokens > 0 and prompt_ns > 0:
            out["prompt_eval_duration"] = prompt_ns
            detail["prompt_tokens_per_second"] = prompt_tokens * 1_000_000_000 / prompt_ns
        if (eval_count <= 1 or self.timed_tokens != eval_count or self.first_token is None
                or self.last_token is None or not boundary <= self.first_token <= self.last_token <= end):
            return out

        if receipt is not None:
            # The first emitted ID must be the prediction already paid for in F.
            # A text stop can leave extra worker IDs in the pipe. Reject that interval.
            if (pending is None or words[2] != str(pending).encode() or len(done) < 3
                    or done[:2] != [b"@@DONE", str(eval_count).encode()]):
                return out
            elapsed = _worker_ns(done[2])
            detail["basis"] = "worker_generation_wall_including_stdout"
        else:
            elapsed = self.last_token - self.first_token
            detail["basis"] = "first_to_last_callback_wall"
        if elapsed <= 0:
            return out
        count = eval_count - 1
        detail.update(post_first_tokens=count, post_first_duration_ns=elapsed,
                      post_first_tokens_per_second=count * 1_000_000_000 / elapsed)
        if mode == "post_first" or (not mode and not native_prefill):
            out.update(eval_count=count, eval_duration=elapsed)
        elif not mode and receipt is None:
            # Compatibility for callback-only adapters that report no pending ID.
            out["eval_duration"] = self.last_token - boundary
        return out


def _ollama_event(model: str, msg: dict, finish: str | None = None, usage: dict | None = None,
                  timings: dict[str, Any] | None = None) -> dict:
    message = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("reasoning_content"):
        message["thinking"] = msg["reasoning_content"]
    calls = msg.get("tool_calls")
    if calls:
        message["tool_calls"] = []
        for i, call in enumerate(calls):
            fn = call["function"]
            entry = {"function": {"name": fn["name"], "arguments": _history_arguments(fn)}}
            # Keep the single-call shape. Open WebUI groups parallel calls by function.index.
            if len(calls) > 1:
                entry["function"]["index"] = call.get("index", i)
                if "id" in call:
                    entry["id"] = call["id"]
            message["tool_calls"].append(entry)
    event = {"model": model, "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
             "message": message, "done": finish is not None}
    if finish is not None:
        event["done_reason"] = finish if finish in ("length", "load", "unload") else "stop"
        event["prompt_eval_count"] = usage["prompt_tokens"]
        event["eval_count"] = usage["completion_tokens"]
        if timings:
            # An explicitly timed post-first interval carries its own matching count.
            event.update(timings)
    return event


_GENERATION_PATHS = frozenset({
    "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages",
    "/api/chat", "/api/generate", "/v1/translate/live",
})


class AdmissionLimiter:
    """One permit per HTTP request, independent of replica selection and transfers."""

    def __init__(self, limit: int) -> None:
        if limit <= 0:
            raise ValueError("Admission limit must be positive")
        self.limit = limit
        self._in_flight = 0
        self._lock = threading.Lock()

    @contextmanager
    def admit(self):
        with self._lock:
            accepted = self._in_flight < self.limit
            if accepted:
                self._in_flight += 1
        try:
            yield accepted
        finally:
            if accepted:
                with self._lock:
                    self._in_flight -= 1

    def health_summary(self) -> dict[str, Any]:
        with self._lock:
            current = self._in_flight
        return {
            "max_in_flight": self.limit,
            "in_flight_admitted": current,
            "admission": {"enabled": True, "max_in_flight": self.limit, "in_flight": current},
        }


class _ReplicaPoolExhausted(Exception):
    """Unwind the standalone serve loop so its registered cleanup can run."""


class _RealtimeSessions:
    """The stop events of the open WebSocket sessions, so that server_close() ends them all at once.

    Also the threads that generate for them. A session stops waiting for its thread after a while, because an engine
    without cancellation can take long to finish. The thread holds the lease, and server_close() waits for it here.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stops: set[Any] = set()
        self._generators: set[threading.Thread] = set()
        self._closed = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._stops)

    @contextmanager
    def register(self, stop: Any):
        with self._lock:
            self._stops.add(stop)
            closed = self._closed
        if closed:
            stop.set()
        try:
            yield stop
        finally:
            with self._lock:
                self._stops.discard(stop)

    def track_generator(self) -> bool:
        """Called by a session's LLM thread before it takes a lease. False: the server is closing, so it must not.

        close() comes before join_generators(), so that one sees every thread that got True here. A thread leaves the
        set when it has ended.
        """
        with self._lock:
            if self._closed:
                return False
            self._generators = {t for t in self._generators if t.is_alive()} | {threading.current_thread()}
            return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            stops = list(self._stops)
        for stop in stops:
            stop.set()

    def join_generators(self) -> None:
        """Wait for the LLM threads of sessions that have ended, and so for their leases.

        Their turns are cancelled, so the worker's own drain and stall limits bound this, as they do for HTTP requests.
        """
        with self._lock:
            generators = list(self._generators)
        for thread in generators:
            thread.join()


class _RealtimeTurn:
    """The engine lease of one voice turn, as realtime_bridge.LeasedLlm sees it."""

    def __init__(self, replica: ReplicaWorker, binding: tuple, *, strict_params: bool = False) -> None:
        self.replica, self.strict_params = replica, strict_params
        (self.pool, _, self.tok, self.model_name, _, self.chat_template, self.framing, _, _) = binding
        self.tokens = 0
        self._resolved_video_pics: tuple[tuple[int, int, int], ...] = ()
        self._video_prompt_splice: tuple[list[int], list[int]] | None = None
        self.last_prompt_video_telemetry: dict[str, Any] | None = None

    def send_cancel(self, timeout: float, tx_id: int) -> bool:
        # Barge-in waits for this call. If X cannot be written at once, the turn's cancel event still gets it sent.
        return self.replica.engine.send_cancel(timeout=min(timeout, 0.05), tx_id=tx_id)

    @staticmethod
    def _extract_committed_video_entries(
        messages: list[dict],
    ) -> tuple[list[dict], list[dict[str, Any]], list[dict[str, Any]]]:
        """Extract session-scoped visual receipt entries and strict worker ownership from committed receipts.

        Strips the synthetic ``[omni_video_context ...]`` text banner when real framed visual token IDs
        are present so the native MiniCPM-o 5.5 prompt carries genuine ``<image>``/``<slice>`` tokens.
        """
        entries: list[dict[str, Any]] = []
        owners: list[dict[str, Any]] = []
        owner_keys: set[tuple[str, int, int]] = set()
        for msg in messages:
            vframes = msg.get("video_frames")
            if not isinstance(vframes, list):
                continue
            for rec in vframes:
                if not isinstance(rec, dict):
                    continue
                meta = rec.get("metadata")
                if not isinstance(meta, dict):
                    continue
                tids = meta.get("wrapped_token_ids")
                if isinstance(tids, list) and tids and all(type(t) is int for t in tids):
                    wid = str(rec.get("worker_id") or meta.get("worker_id") or "")
                    if not wid:
                        raise WorkerUnavailable(
                            "Committed video receipt missing worker_id ownership metadata (#796 fail-closed)"
                        )
                    raw_pid = rec.get("worker_pid", meta.get("worker_pid", 0))
                    raw_gen = rec.get("worker_generation", meta.get("worker_generation", 0))
                    wpid = int(raw_pid) if type(raw_pid) is int else 0
                    wgen = int(raw_gen) if type(raw_gen) is int else 0
                    okey = (wid, wpid, wgen)
                    if okey not in owner_keys:
                        owner_keys.add(okey)
                        owners.append({
                            "worker_id": wid,
                            "worker_pid": wpid,
                            "worker_generation": wgen,
                        })
                    raw_pk = meta.get("picture_key")
                    raw_fid = meta.get("first_id")
                    raw_rows = meta.get("total_rows")
                    raw_are = meta.get("adapter_reset_epoch")
                    entries.append({
                        "session_id": str(rec.get("session_id") or ""),
                        "frame_id": str(rec.get("frame_id") or ""),
                        "adapter_reset_epoch": int(raw_are) if type(raw_are) is int else None,
                        "picture_key": int(raw_pk) if type(raw_pk) is int else None,
                        "first_id": int(raw_fid) if type(raw_fid) is int else None,
                        "total_rows": int(raw_rows) if type(raw_rows) is int else None,
                        "wrapped_token_ids": list(tids),
                    })
        if not entries:
            return messages, [], []
        if len(owners) > 1:
            raise WorkerUnavailable(
                "Committed video receipts span multiple workers; refusing cross-worker picture-ID injection"
            )
        cleaned: list[dict] = []
        for msg in messages:
            if msg.get("role") == "system" and isinstance(msg.get("video_frames"), list):
                raw_content = str(msg.get("content") or "")
                kept_lines = [
                    ln for ln in raw_content.splitlines()
                    if not ln.strip().startswith("[omni_video_context ")
                ]
                trimmed = "\n".join(kept_lines).strip()
                if trimmed:
                    cleaned.append({"role": "system", "content": trimmed})
            else:
                cleaned.append({"role": msg["role"], "content": msg["content"]})
        return cleaned, entries, owners

    @classmethod
    def _extract_committed_video_tokens(
        cls, messages: list[dict]
    ) -> tuple[list[dict], list[int], list[dict[str, Any]]]:
        cleaned, entries, owners = cls._extract_committed_video_entries(messages)
        wrapped_ids: list[int] = []
        for entry in entries:
            wrapped_ids.extend(entry["wrapped_token_ids"])
        return cleaned, wrapped_ids, owners

    @staticmethod
    def _assert_worker_owns_video_receipts(engine: Any, owners: list[dict[str, Any]]) -> None:
        if not owners:
            return
        owner = owners[0]
        if not _worker_matches_identity(engine, owner):
            live = _engine_worker_identity(engine) if engine is not None else {}
            raise WorkerUnavailable(
                f"Video picture-ID worker ownership mismatch: receipts belong to "
                f"{owner['worker_id']!r} (pid={owner['worker_pid']}, gen={owner['worker_generation']}), "
                f"but turn leased {live.get('worker_id')!r} (pid={live.get('worker_pid')}, "
                f"gen={live.get('worker_generation')})"
            )

    def _resolve_committed_video_tokens(
        self,
        eng: Any,
        messages: list[dict],
        *,
        locked: bool = False,
    ) -> tuple[list[dict], list[int], list[dict[str, Any]], list[tuple[int, int, int]]]:
        """Verify worker ownership & host picture-cache residency, re-registering evicted owned frames or failing closed."""
        cleaned, entries, owners = self._extract_committed_video_entries(messages)
        if not entries:
            return cleaned, [], [], []
        self._assert_worker_owns_video_receipts(eng, owners)
        owner = owners[0]
        wrapped_ids: list[int] = []
        resolved_pics: list[tuple[int, int, int]] = []
        for entry in entries:
            pk = entry["picture_key"]
            fid = entry["first_id"]
            rows = entry["total_rows"]
            if pk is None or fid is None or rows is None or rows <= 0:
                raise WorkerUnavailable(
                    "Committed video receipt missing picture cache coordinates (picture_key/first_id/total_rows) "
                    "(#796 fail-closed)"
                )
            if _is_worker_picture_resident(eng, picture_key=pk, first_id=fid, total_rows=rows):
                wrapped_ids.extend(entry["wrapped_token_ids"])
                resolved_pics.append((pk, fid, rows))
                continue
            # Picture rows were LRU-evicted from this worker's host cache: attempt bounded owned-pixel
            # re-registration on THIS pinned worker, or fail closed if unavailable.
            adapter = _get_active_video_adapter(entry["session_id"])
            if adapter is None or adapter.engine is not eng:
                raise WorkerUnavailable(
                    f"Committed video frame {entry['frame_id']!r} (key={pk}, first_id={fid}) was evicted from "
                    "the worker host picture cache and cannot be re-registered (#796 fail-closed)"
                )
            fresh_ids, new_pk, new_fid, new_rows = adapter.ensure_frame_resident(
                frame_id=entry["frame_id"],
                expected_reset_epoch=entry["adapter_reset_epoch"],
                expected_owner=owner,
                locked=locked,
            )
            wrapped_ids.extend(fresh_ids)
            resolved_pics.append((new_pk, new_fid, new_rows))
        # Final simultaneous-residency check (catches multi-frame self-eviction under tiny host cache caps).
        _assert_worker_pictures_resident(eng, resolved_pics)
        return cleaned, wrapped_ids, owners, resolved_pics

    def prompt(self, messages: list[dict]) -> tuple[list[int], list[int], list[str], dict[int, str], Any]:
        """(prompt IDs, stop IDs, stop strings, marker IDs, output splitter) for a voice turn.

        Thinking is off, or at its minimum where the model always thinks: nobody hears it, it only delays the answer.
        """
        eng, tok, framing = self.replica.engine, self.tok, self.framing
        messages, committed_video_ids, video_owners, resolved_pics = self._resolve_committed_video_tokens(eng, messages)
        self._resolved_video_pics = tuple(resolved_pics)
        self._video_prompt_splice = None
        arch, native = eng.arch, getattr(eng, "native_text_chat", "")
        in_think, marker_ids, stop_strs = False, {}, []
        if arch in LFM_NATIVE_ARCHS and not native:
            raise UnsupportedInput(f"{arch} chat requires an Arcane bundle with native chat encoding")
        if native:
            # Preserve pre-FQ voice/realtime default for forced-open LFM2.5 templates until
            # native fast-answer quality is qualified on hardware (#813 comment #2).
            in_think = native == "lfm2" and lfm2_template_opens_think(self.chat_template or "")
            helper = getattr(tok, "cpu_helper", None)
            prompt_ids, stop_ids = eng.encode_native_text_chat(
                messages, in_think, **({"helper": helper} if helper is not None else {}),
                **({"effort": "low"} if native == "muse-glimmer" else {}))
            if committed_video_ids:
                self._video_prompt_splice = ([], list(prompt_ids))
                prompt_ids = [*committed_video_ids, *prompt_ids]
        else:
            if arch == "muse-glimmer":
                segs = _format_muse_segments(messages, effort="low")
                stop_strs = ["<|eot|>", "<|end_of_text|>"]
            else:
                segs, stop_strs, in_think = format_chat_segments(arch, messages, self.model_name,
                                                                 qwen35_chat_framing=framing or "preserve",
                                                                 nemochonk_think_mode="closed")
                # Only hybrid Qwen3 checkpoints declare this switch. Match the actual generation
                # branch, not a model name or a mention of <think> in the history renderer.
                if (arch == "qwen3" and segs[-2:] == [("<|im_start|>", True), ("assistant\n", False)]
                        and _qwen3_hybrid_no_think_template(self.chat_template or "")):
                    # Replay the same empty marker after prior role headers. Otherwise the next
                    # KP misses even the system prefix. Never splice markup into user content.
                    header = [("<|im_start|>", True), ("assistant\n", False)]
                    empty = [("<think>", True), ("\n\n", False), ("</think>", True), ("\n\n", False)]
                    replay = []
                    for i, seg in enumerate(segs):
                        replay.append(seg)
                        if i and segs[i-1:i+1] == header:
                            replay.extend(empty)
                    segs = replay
            if committed_video_ids:
                # Inject framed <image>/<slice> visual token IDs right after the latest user header.
                insert_at = None
                for idx in range(len(segs) - 1):
                    if segs[idx] == ("<|im_start|>", True) and segs[idx + 1] == ("user\n", False):
                        insert_at = idx + 2
                if insert_at is not None:
                    prefix_ids = encode_chat_segments(tok, segs[:insert_at], worker=eng, framing=framing)
                    suffix_ids = encode_chat_segments(tok, segs[insert_at:], worker=eng, framing=framing)
                    self._video_prompt_splice = (list(prefix_ids), list(suffix_ids))
                    prompt_ids = [*prefix_ids, *committed_video_ids, *suffix_ids]
                else:
                    suffix_ids = encode_chat_segments(tok, segs, worker=eng, framing=framing)
                    self._video_prompt_splice = ([], list(suffix_ids))
                    prompt_ids = [*committed_video_ids, *suffix_ids]
                stop_ids = []
            else:
                prompt_ids, stop_ids = encode_chat_segments(tok, segs, worker=eng, framing=framing), []
        if committed_video_ids and len(prompt_ids) > eng.ctx:
            raise ContextLengthExceeded("Realtime prompt with committed video frames exceeds the worker context")
        if eng.eos_id >= 0:
            stop_ids = [*stop_ids, eng.eos_id]
        long_stops = []
        for text in stop_strs:
            ids = encode_chat_segments(tok, [(text, True)], worker=eng, framing=framing)
            if len(ids) == 1:
                stop_ids.append(ids[0])
            elif ids:
                long_stops.append(text)
        splitter: Any = ThinkStreamSplitter(in_think)
        if arch in INKLING2_ARCHS:
            marker_ids, splitter = inkling_marker_ids(tok, worker=eng), InklingStreamSplitter()
        elif arch in ("muse-glimmer", "nemochonk"):
            splitter = MuseStreamSplitter() if arch == "muse-glimmer" else _make_nemochonk_splitter(in_think)
            for marker in ("<|start|>", "<|message|>", "<|eom|>") if arch == "muse-glimmer" else NEMOCHONK_MARKERS:
                ids = encode_chat_segments(tok, [(marker, True)], worker=eng, framing=framing)
                if len(ids) == 1 and not tok.piece_bytes(ids[0]):
                    marker_ids[ids[0]] = marker
        return prompt_ids, list(dict.fromkeys(stop_ids)), long_stops, marker_ids, splitter

    def generate(self, messages: list[dict], *, on_text: Callable[[str], None], on_tx_id: Callable[[int], None],
                 cancel_event: threading.Event, sampling: dict | None, max_tokens: int) -> str:
        """LeasedLlm's generate(): returns the finish reason once the engine is drained.

        sampling=None stays None down to the engine: a single-slot worker then sends no S or R, and KP can keep the
        live rows. It does so only if all of them are a prefix of the new prompt. With Qwen3.5 they never are after an
        answer: the generation prompt ends with an empty <think> block, which the chat format (here as in
        /v1/chat/completions) leaves out of the answers in the history. Each turn then prefills the whole prompt.

        An engine that cannot sample refuses the turn with --strict-params and otherwise stays greedy, as for HTTP.
        """
        _, _, video_owners = self._extract_committed_video_tokens(messages)
        if video_owners:
            owner = video_owners[0]
            if not _worker_matches_identity(self.replica.engine, owner):
                acquire_pinned = getattr(self.pool, "acquire_pinned", None)
                if callable(acquire_pinned):
                    self.replica = acquire_pinned(
                        owner["worker_id"],
                        worker_pid=owner["worker_pid"],
                        worker_generation=owner["worker_generation"],
                        current=self.replica,
                    )
                else:
                    self._assert_worker_owns_video_receipts(self.replica.engine, video_owners)
        prompt_ids, stop_ids, stop_strs, marker_ids, splitter = self.prompt(messages)
        affinity = len(self.pool.replicas) > 1
        if affinity and not video_owners:  # Never migrate a video-pinned turn off its picture-owning replica!
            self.replica = self.pool.acquire(prompt_ids, current=self.replica, framing=self.framing)
        eng, scheduler = self.replica.engine, self.replica.scheduler
        final_prompt_ids = [prompt_ids]
        prepare_video_prompt_locked: Callable[[list[int]], list[int]] | None = None
        if video_owners:
            self._assert_worker_owns_video_receipts(eng, video_owners)
            splice = self._video_prompt_splice

            def prepare_video_prompt_locked(cur_prompt_ids: list[int]) -> list[int]:
                # Runs atomically while eng.lock is ALREADY HELD right before F/KP wire submission,
                # eliminating any TOCTOU window where another thread's I/IS could evict our rows!
                self._assert_worker_owns_video_receipts(eng, video_owners)
                if all(
                    _is_worker_picture_resident(eng, picture_key=pk, first_id=fid, total_rows=rows)
                    for pk, fid, rows in self._resolved_video_pics
                ):
                    final_prompt_ids[0] = cur_prompt_ids
                    return cur_prompt_ids
                _, fresh_video_ids, _, fresh_pics = self._resolve_committed_video_tokens(eng, messages, locked=True)
                if splice is None:
                    raise WorkerUnavailable("Video prompt splice unavailable during locked eviction recovery")
                prefix_ids, suffix_ids = splice
                rebuilt = [*prefix_ids, *fresh_video_ids, *suffix_ids]
                if len(rebuilt) > eng.ctx:
                    raise ContextLengthExceeded("Realtime prompt with committed video frames exceeds the worker context")
                self._resolved_video_pics = tuple(fresh_pics)
                final_prompt_ids[0] = rebuilt
                return rebuilt

        command = None
        if sampling is not None and (getattr(eng, "supports_sampling", False) or (
                scheduler is not None and getattr(eng, "supports_wide_sampling", False))):
            command = _sampling_command(sampling)
            excl_err = _exclusive_f_rejection_reason(eng, scheduler, has_sampling=command is not None)
            if excl_err is not None:
                raise UnsupportedInput(excl_err)
        elif self.strict_params and sampling is not None and (names := _non_greedy_params(sampling)):
            raise UnsupportedInput("This engine build does not support non-greedy sampling (sampling=0): "
                                   + ", ".join(names))
        room = _generation_room(eng, len(prompt_ids), wide=scheduler is not None)
        if room is not None:
            max_tokens = min(max_tokens, room)
        utf8, matcher = Utf8StreamDecoder(), _StopStrings(stop_strs)

        def emit(text: str) -> None:
            visible = splitter.push(text)[1]
            if visible:
                on_text(visible)

        def on_token(tid: int) -> None:
            self.tokens += 1
            if matcher.matched:
                return
            marker = marker_ids.get(tid)
            emit(utf8.push(matcher.push(marker.encode("utf-8") if marker else self.tok.piece_bytes(tid))))
            if matcher.matched:
                cancel_event.set()  # The answer is complete. End the generation, as a client's cancel would.

        gen_kwargs: dict[str, Any] = {
            "cancel_event": cancel_event,
            "sampling": command,
            "on_tx_id": on_tx_id,
        }
        if prepare_video_prompt_locked is not None:
            gen_kwargs["prepare_prompt_locked"] = prepare_video_prompt_locked
            if scheduler is not None:
                gen_kwargs["requires_f"] = True

        try:
            _, reason = self.replica.generate_with_reason(
                prompt_ids, max_tokens, stop_ids, on_token, **gen_kwargs)
        except concurrent.futures.CancelledError:
            if not matcher.matched:
                raise
            reason = "stop"
        finally:
            fed_ids = final_prompt_ids[0]
            active_pics = tuple(self._resolved_video_pics) if video_owners else ()
            active_ranges = tuple((fid, fid + rows) for _, fid, rows in active_pics if rows > 0)
            seen_ranges = tuple(getattr(eng, "_omni_video_seen_ranges", ()) or ())
            reg_first_ids = sorted({
                fid for _, fid, rows in active_pics
                if rows > 0 and any(fid <= tid < fid + rows for tid in fed_ids)
            })
            active_vrows = sum(1 for tid in fed_ids if any(lo <= tid < hi for lo, hi in active_ranges))
            seen_vrows = sum(1 for tid in fed_ids if any(lo <= tid < hi for lo, hi in seen_ranges))
            self.last_prompt_video_telemetry = {
                "prompt_len": len(fed_ids),
                "registered_first_ids": reg_first_ids,
                "expected_first_ids": sorted({fid for _, fid, _ in active_pics}),
                "active_vision_row_count": active_vrows,
                "seen_vision_row_count": seen_vrows,
                "has_any_vision_row_ids": bool(active_vrows > 0 or seen_vrows > 0),
                "video_owners_count": len(video_owners),
            }
        if affinity and command is None:
            self.pool.remember_prompt(self.replica, final_prompt_ids[0], framing=self.framing)
        if not matcher.matched:
            emit(utf8.push(matcher.pending))
        emit(utf8.flush())
        if tail := splitter.flush()[1]:
            on_text(tail)
        return reason


class ThreadingHTTPServer(_ThreadingHTTPServer):
    # ThreadingMixIn tracks non-daemon threads and joins them in server_close.
    daemon_threads = False
    block_on_close = True
    request_queue_size = 256

    def __init__(self, *args, **kwargs):
        self.replica_exhausted: Callable[[], bool] | None = None
        self._clients: set[socket.socket] = set()
        self._clients_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def service_actions(self) -> None:
        super().service_actions()
        if self.replica_exhausted is not None and self.replica_exhausted():
            raise _ReplicaPoolExhausted

    def process_request(self, request, client_address):
        with self._clients_lock:
            self._clients.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        with self._clients_lock:
            self._clients.discard(request)
        super().shutdown_request(request)

    def server_close(self):
        # serve_forever has stopped accepting. Unblock idle/partial reads,
        # leaving the write side available to finish active responses.
        live = getattr(self.RequestHandlerClass, "live_audio", None)
        if live is not None:
            live.close()
        # Before SHUT_RD, so that WebSocket clients get a Close frame (1001) and not a dead connection.
        sessions = getattr(self.RequestHandlerClass, "realtime_sessions", None)
        if sessions is not None:
            sessions.close()
        with self._clients_lock:
            self.closing_clients = True
            for client in self._clients:
                try:
                    client.shutdown(socket.SHUT_RD)
                except OSError:
                    pass
        super().server_close()
        if sessions is not None:  # Every session has ended, but its last generation may still be draining.
            sessions.join_generators()


_VIDEO_GENERATION_LOCK = threading.Lock()
_VIDEO_TERM_GRACE_SECONDS = 10.0
_VIDEO_BODY_MAX_BYTES = 4 * 1024 * 1024
_TRANSLATE_BODY_MAX_BYTES = 4 * 1024 * 1024
_VIDEO_ALLOWED_FIELDS = frozenset({
    "tokens", "tokens_file", "prompt", "model", "width", "height", "frames", "fps", "seed",
    "devices", "cards", "steps", "duet", "out", "output", "output_prefix",
    "no_256grf", "no_audio_overlap", "no_mp4", "vae_bf16",
})


def _video_path_inside(child: Path, root: Path) -> bool:
    try:
        rel = child.relative_to(root)
    except ValueError:
        return False
    return bool(rel.parts)


def _video_no_raw_traversal(raw: str) -> bool:
    return "\x00" not in raw and ".." not in re.split(r"[/\\]", raw)


_VIDEO_MODEL_ALIASES = {
    "ltx-2.5": "ltx-2.5", "ltx2.5": "ltx-2.5", "ltx25-video": "ltx-2.5",
    "minimax-h3": "minimax-h3", "minimax_h3": "minimax-h3", "h3-video": "minimax-h3",
}
_LTX_MAX_RGB_ELEMS = 1 << 29
_LTX_MAX_DEVICE_INDEX = 2147483647
_LTX_MAX_TOKENS_FILE_BYTES = 65536


def _ltx_audio_latents(frames: int, fps: int) -> int:
    # Matches ltx25_types.hpp audio_tokens(): ties-to-even round(frames / fps * 25.0).
    return round(frames / fps * 25.0)


def _parse_ltx_token_ids(tokens: list[int], source: str) -> list[int]:
    if (not tokens or len(tokens) > 1024 or tokens[0] != 2
            or any(type(t) is not int or t < 1 or t >= 262144 for t in tokens)):
        raise ValueError(
            f"{source} must be 1 to 1024 integer token IDs in [1, 262144) starting with Gemma BOS token 2"
        )
    return tokens


def _read_ltx_tokens_file(path: Path) -> list[int]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ValueError(f"tokens_file cannot be opened: {exc.strerror or exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("tokens_file is not a regular file")
        if st.st_size > _LTX_MAX_TOKENS_FILE_BYTES:
            raise ValueError("tokens_file is larger than 64 KiB")
        buf = bytearray()
        while True:
            chunk = os.read(fd, min(8192, _LTX_MAX_TOKENS_FILE_BYTES + 1 - len(buf)))
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > _LTX_MAX_TOKENS_FILE_BYTES:
                raise ValueError("tokens_file is larger than 64 KiB")
    except OSError as exc:
        raise ValueError(f"tokens_file read error: {exc.strerror or exc}") from exc
    finally:
        os.close(fd)
    try:
        text = bytes(buf).decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("tokens_file must be ASCII integers separated by commas") from exc
    values: list[int] = []
    for part in text.strip(" \t\r\n\f\v").split(","):
        item = part.strip(" \t\r\n\f\v")
        if not re.fullmatch(r"-?[0-9]+", item) or len(item) > 12:
            raise ValueError("tokens_file must contain token IDs separated by commas")
        val = int(item)
        if not -2147483648 <= val <= 2147483647:
            raise ValueError("tokens_file integer out of 32-bit signed range")
        values.append(val)
    return _parse_ltx_token_ids(values, "tokens_file")


def _validate_video_request(req: dict[str, Any], model_dir: Path, output_dir: Path,
                            extra_model_dirs: tuple[Path, ...] = ()) -> dict[str, Any]:
    unknown = sorted(set(req) - _VIDEO_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"unknown video request field(s): {', '.join(unknown)}")
    out_params: dict[str, Any] = {"model": "ltx-2.5"}
    if "model" in req and req["model"] is not None:
        if not isinstance(req["model"], str):
            raise ValueError("model must be a string")
        mkey = req["model"].strip().lower()
        if mkey not in _VIDEO_MODEL_ALIASES:
            raise ValueError(f"unsupported video model: {req['model']!r}")
        out_params["model"] = _VIDEO_MODEL_ALIASES[mkey]
    is_h3 = out_params["model"] == "minimax-h3"

    for name, lo, hi in (("width", 64, 4096), ("height", 64, 4096), ("frames", 1, 65536)):
        if name in req and req[name] is not None:
            val = req[name]
            if type(val) is not int or not lo <= val <= hi:
                raise ValueError(f"{name} must be an integer between {lo} and {hi}")
            out_params[name] = val
    if is_h3:
        for dim in ("width", "height"):
            if dim in out_params and out_params[dim] % 32 != 0:
                raise ValueError(f"{dim} must be a multiple of 32 for minimax-h3")
        if "frames" in out_params and not 120 <= out_params["frames"] <= 345:
            raise ValueError("frames must be between 120 and 345 (snaps to <= 360 via 17n+5) for minimax-h3")
    else:
        for dim in ("width", "height"):
            if dim in out_params and out_params[dim] % 64 != 0:
                raise ValueError(f"{dim} must be a multiple of 64 for ltx-2.5")
        if "frames" in out_params and (out_params["frames"] - 1) % 8 != 0:
            raise ValueError("frames must be 8n + 1 for ltx-2.5")
    if "fps" in req and req["fps"] is not None:
        fps = req["fps"]
        if is_h3:
            if type(fps) is not int or fps != 24:
                raise ValueError("minimax-h3 runs at a fixed 24 fps")
        else:
            if type(fps) is not int or not 1 <= fps <= 120:
                raise ValueError("fps must be an integer from 1 to 120 for ltx-2.5")
            out_params["fps"] = fps
    if not is_h3:
        eff_w = out_params.get("width", 256)
        eff_h = out_params.get("height", 256)
        eff_frames = out_params.get("frames", 145)
        eff_fps = out_params.get("fps", 24)
        audio_latents = _ltx_audio_latents(eff_frames, eff_fps)
        if audio_latents < 1 or audio_latents > 8192:
            raise ValueError("derived audio latent count must be in [1, 8192] for the given frames and fps")
        if eff_w * eff_h * eff_frames * 3 > _LTX_MAX_RGB_ELEMS:
            raise ValueError("video is too large: width * height * frames * 3 must be at most 2**29")
    if "seed" in req and req["seed"] is not None:
        seed = req["seed"]
        if type(seed) is not int or not 0 <= seed <= (1 << 63) - 1:
            raise ValueError("seed must be a non-negative integer")
        out_params["seed"] = seed
    if "devices" in req and req["devices"] is not None:
        if is_h3:
            raise ValueError("use cards (PCI BDFs) instead of devices for minimax-h3")
        dev = req["devices"]
        if isinstance(dev, str):
            parts = [p.strip() for p in dev.split(",")]
            if not parts or any(not (p.isascii() and p.isdigit()) or len(p) > 32 for p in parts):
                raise ValueError("devices must be a comma-separated list of ASCII non-negative integers")
            nums = [int(p) for p in parts]
        elif isinstance(dev, list) and all(type(d) is int for d in dev):
            nums = list(dev)
        else:
            raise ValueError("devices must be a comma-separated list of ASCII non-negative integers")
        if (len(nums) not in (4, 6) or len(set(nums)) != len(nums)
                or any(d < 0 or d > _LTX_MAX_DEVICE_INDEX for d in nums)):
            raise ValueError("devices must list 4 or 6 unique card indices in [0, 2147483647] for ltx-2.5")
        out_params["devices"] = ",".join(str(d) for d in nums)
    if "cards" in req and req["cards"] is not None:
        if not is_h3:
            raise ValueError("cards is only supported for minimax-h3")
        raw_cards = req["cards"]
        if isinstance(raw_cards, list) and all(isinstance(c, str) for c in raw_cards):
            cand = ",".join(raw_cards)
        elif isinstance(raw_cards, str):
            cand = raw_cards
        else:
            raise ValueError("cards must be a comma-separated string or list of PCI BDF strings")
        parts = [p.strip() for p in cand.split(",")]
        bdf_re = re.compile(r"^(?:([0-9A-Fa-f]{1,4}):)?([0-9A-Fa-f]{1,2}):([0-9A-Fa-f]{1,2})\.([0-7])$")
        canon: list[str] = []
        seen_bdf: set[str] = set()
        for p in parts:
            m = bdf_re.fullmatch(p)
            if not m:
                raise ValueError("cards must be comma-separated PCI BDF strings such as 0000:03:00.0")
            dom = int(m.group(1), 16) if m.group(1) else 0
            key = f"{dom:04x}:{int(m.group(2), 16):02x}:{int(m.group(3), 16):02x}.{m.group(4)}"
            if key in seen_bdf:
                raise ValueError(f"duplicate PCI BDF in cards: {key}")
            seen_bdf.add(key)
            canon.append(key)
        if not canon or len(canon) > 32:
            raise ValueError("cards must contain 1 to 32 unique PCI BDF strings")
        out_params["cards"] = ",".join(canon)
    for name in ("no_256grf", "no_audio_overlap", "no_mp4", "duet", "vae_bf16"):
        if name in req and req[name] is not None:
            if type(req[name]) is not bool:
                raise ValueError(f"{name} must be a boolean")
            out_params[name] = req[name]
        else:
            out_params[name] = False
    if not is_h3 and out_params["duet"]:
        raise ValueError("duet is only supported for minimax-h3")
    if not is_h3 and out_params["vae_bf16"]:
        raise ValueError("vae_bf16 is only supported for minimax-h3")
    if is_h3 and out_params["no_audio_overlap"]:
        raise ValueError("no_audio_overlap is only supported for ltx-2.5")
    if is_h3 and out_params["duet"] and "cards" in out_params and len(out_params["cards"].split(",")) % 2 != 0:
        raise ValueError("duet requires an even number of cards")
    if "steps" in req and req["steps"] is not None:
        steps = req["steps"]
        if type(steps) is not int or not 1 <= steps <= 200:
            raise ValueError("steps must be an integer in [1, 200]")
        if not is_h3:
            raise ValueError("steps is only supported for minimax-h3")
        out_params["steps"] = steps
    if req.get("prompt") is not None:
        raise ValueError("prompt is not supported by this endpoint; pass pre-tokenized tokens or tokens_file")

    tokens = req.get("tokens")
    tokens_file = req.get("tokens_file")
    if (tokens is None) == (tokens_file is None):
        raise ValueError("provide exactly one of tokens or tokens_file")
    allowed_roots = tuple(dict.fromkeys([output_dir.resolve(), model_dir.resolve(), *[p.resolve() for p in extra_model_dirs]]))
    vocab_limit = 151936 if is_h3 else 262144
    max_tokens = 32768 if is_h3 else 1024
    if tokens is not None:
        if is_h3:
            if (not isinstance(tokens, list) or not tokens or len(tokens) > max_tokens
                    or any(type(t) is not int or not 0 <= t < vocab_limit for t in tokens)):
                raise ValueError(f"tokens must be a non-empty list of at most {max_tokens} token IDs below {vocab_limit}")
        else:
            if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
                raise ValueError("tokens must be a non-empty list of integers")
            _parse_ltx_token_ids(tokens, "tokens")
        out_params["tokens"] = tokens
    else:
        if (not isinstance(tokens_file, str) or not tokens_file.strip()
                or not _video_no_raw_traversal(tokens_file)
                or tokens_file.startswith(("/", "\\")) or "~" in tokens_file
                or re.match(r"^[A-Za-z]:", tokens_file)):
            raise ValueError("tokens_file must be a relative path without traversal or ~ components")
        rel_path = Path(tokens_file)
        candidates = [root / rel_path for root in allowed_roots]
        chosen_rel = next(
            (p for p in candidates
             if not p.is_symlink() and p.is_file()
             and any(_video_path_inside(p.resolve(), r) for r in allowed_roots)),
            None,
        )
        if chosen_rel is None:
            raise ValueError("tokens_file must be an existing non-symlink regular file inside an allowed directory")
        if not is_h3:
            # Write the validated snapshot to a temp file so the child cannot observe a TOCTOU swap.
            out_params["tokens"] = _read_ltx_tokens_file(chosen_rel)
        else:
            out_params["tokens_file"] = str(chosen_rel.resolve())

    out_val = next((req[k] for k in ("out", "output_prefix", "output") if req.get(k) is not None), None)
    if out_val is None:
        prefix = (output_dir / f"{'h3' if is_h3 else 'ltx25'}-{uuid.uuid4().hex[:12]}").resolve()
    else:
        if not isinstance(out_val, str) or not out_val.strip() or not _video_no_raw_traversal(out_val):
            raise ValueError("output path must be non-empty and free of traversal components")
        candidate = Path(out_val).expanduser()
        prefix = candidate.resolve() if candidate.is_absolute() else (output_dir / candidate).resolve()
        if not _video_path_inside(prefix, output_dir.resolve()):
            raise ValueError("output path must be inside --video-output-dir")
    out_params["out"] = str(prefix)
    return out_params


def _video_binary_path(spec: str | None) -> str | None:
    """Resolve the arcane_ltx25 executable, requiring execute permission."""
    name = spec or "arcane_ltx25"
    if os.path.dirname(name) or "\\" in name:
        cand = Path(name).expanduser()
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
        return None
    found = shutil.which(name)
    if found and os.path.isfile(found) and os.access(found, os.X_OK):
        return found
    return None


def _video_minimax_h3_binary_path(spec: str | None, ltx_spec: str | None) -> str | None:
    """Resolve arcane_minimax_h3 (explicit spec, sibling of arcane_ltx25, or PATH), requiring execute permission."""
    if spec:
        return _video_binary_path(spec)
    exe_name = "arcane_minimax_h3.exe" if os.name == "nt" else "arcane_minimax_h3"
    candidates: list[str] = []
    if ltx_spec and (os.path.dirname(ltx_spec) or "\\" in ltx_spec):
        candidates.append(str(Path(ltx_spec).expanduser().resolve().with_name(exe_name)))
    resolved_ltx = _video_binary_path(ltx_spec)
    if resolved_ltx:
        candidates.append(str(Path(resolved_ltx).resolve().with_name(exe_name)))
    for cand in candidates:
        found = _video_binary_path(cand)
        if found:
            return found
    return _video_binary_path("arcane_minimax_h3")


def _video_popen_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def _kill_video_process_group(proc: subprocess.Popen) -> None:
    """SIGTERM the generator group for cooperative cleanup, then SIGKILL only if still alive; always reap."""
    deferred: BaseException | None = None
    try:
        if os.name != "nt":
            with suppress(OSError):
                os.killpg(proc.pid, signal.SIGTERM)
        else:
            with suppress(OSError):
                proc.terminate()
        try:
            proc.wait(timeout=_VIDEO_TERM_GRACE_SECONDS)
            return
        except subprocess.TimeoutExpired:
            pass
    except BaseException as exc:
        deferred = exc
    if os.name != "nt":
        with suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with suppress(OSError):
        proc.kill()
    with suppress(Exception):
        proc.wait()
    if deferred is not None:
        raise deferred


def _prepend_bundled_lib_dir(env: dict[str, str], binary: str) -> bool:
    """Prepend sibling <bin>/../lib to LD_LIBRARY_PATH with highest priority (deduplicated, POSIX only).

    Ensures bundled runtime libraries always take precedence ahead of any pre-existing host entries
    in LD_LIBRARY_PATH while removing duplicate trailing occurrences.
    """
    if os.name == "nt" or not binary:
        return False
    lib_dir = Path(binary).expanduser().resolve().parent.parent / "lib"
    if not lib_dir.is_dir():
        return False
    lib_str = str(lib_dir)
    prev_parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    deduped = [lib_str, *(p for p in prev_parts if p != lib_str)]
    new_val = os.pathsep.join(deduped)
    if env.get("LD_LIBRARY_PATH") == new_val:
        return False
    env["LD_LIBRARY_PATH"] = new_val
    return True


def _video_child_env(binary: str) -> dict[str, str] | None:
    """Prepend bundled ../lib to LD_LIBRARY_PATH for standalone video binaries when present."""
    if os.name == "nt":
        return None
    env = dict(os.environ)
    if not _prepend_bundled_lib_dir(env, binary):
        return None
    return env


def _video_receipt_media_files(receipt: Any, json_file: Path, output_root: Path) -> list[str]:
    """Collect media paths strictly from the current run's receipt output list, never a directory scan."""
    raw_paths: list[str] = []

    def collect(entries: Any) -> None:
        if not isinstance(entries, list):
            return
        for item in entries:
            if isinstance(item, str):
                raw_paths.append(item)
            elif isinstance(item, dict) and isinstance(item.get("path"), str):
                raw_paths.append(item["path"])

    if isinstance(receipt, dict):
        collect(receipt.get("files"))
        jobs = receipt.get("jobs")
        if isinstance(jobs, list):
            for job in jobs:
                if isinstance(job, dict):
                    collect(job.get("files"))

    json_resolved = json_file.resolve()
    found: set[str] = set()
    for raw in raw_paths:
        p = Path(raw)
        with suppress(OSError, ValueError):
            if p.is_symlink() or not p.is_file() or p.suffix.lower() == ".json" or p.name.startswith(".tokens-"):
                continue
            resolved = p.resolve()
            if resolved != json_resolved and _video_path_inside(resolved, output_root):
                found.add(str(resolved))
    return sorted(found)


def _active_qwen35_framing(eng: Any, model_name: str, chat_framing: str) -> str | None:
    if eng.arch in QWEN35_ARCHS and "deepseek" not in model_name.lower() and not getattr(eng, "native_text_chat", ""):
        return _qwen35_chat_framing(chat_framing)
    return None


def _merge_header_names(base: str, extra: str) -> str:
    names = {name.strip().lower(): name.strip() for name in reversed(f"{base}, {extra}".split(",")) if name.strip()}
    return ", ".join(reversed(names.values()))


def make_http_handler(
    pool: ReplicaPool,
    tok: Any,
    tok_mode: str,
    model_name: str,
    card_groups: list[str],
    default_card: int,
    strict_params: bool = False,
    tool_dialect: str | None = "auto",
    chat_template: str = "",
    vision_helper: Any = None,
    audio_helper: Any = None,
    video_audio: bool = False,
    tts_helper: Any = None,
    cors_origins: str | None = None,
    prefix_cache_dir: str | None = None,
    prefix_cache_max_bytes: int | None = None,
    max_in_flight: int = 0,
    max_live_audio_sessions: int = 2,
    qwen35_chat_framing: str = "preserve",
    video_model_dir: str | None = None,
    video_output_dir: str | None = None,
    video_binary: str | None = None,
    video_timeout: float = 3600.0,
    video_minimax_h3_binary: str | None = None,
    video_minimax_h3_model_dir: str | None = None,
    video_vae_dir: str | None = None,
    registry: Any = None,
    cors_config: Any = None,
    allow_private_network: bool = False,
    auth_token: str = "",
    auth_exempt_paths: tuple[str, ...] = ("/health", "/api/version"),
    voice_server: str = "",
    voice_token: str | None = None,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    omni_video_pipeline_factory: Any = None,
) -> type[BaseHTTPRequestHandler]:
    """Serve one model from `pool`, or every model of `registry` (a residency.ModelRegistry).

    voice_server is the loopback URL of an `arcane-voice --serve`. It gets voice_token, by default auth_token.
    """
    ws = bridge = None
    default_max_slice_nums = parse_max_slice_nums(max_slice_nums)
    if voice_server:
        voice_server = _voice_server_url(voice_server)
        ws, bridge = _voice_bridge()
        voice_token = auth_token if voice_token is None else voice_token
        if not (voice_token.isascii() and voice_token.isprintable()):
            # http.client would refuse it later, with an error message that quotes it.
            raise ValueError("the pairing token for the voice server must be printable ASCII")

    def _ensure_voice_bridge() -> tuple[Any, Any] | None:
        nonlocal ws, bridge
        if ws is None or bridge is None:
            _ensure_serve_dir_on_sys_path()
            try:
                ws, bridge = _voice_bridge()
            except ImportError:
                return None
        return ws, bridge
    residency = (_residency() if registry is not None or cors_config is not None or allow_private_network
                 or auth_token else None)
    admission = AdmissionLimiter(max_in_flight) if max_in_flight else None
    eff_video_model_dir = str(Path(video_model_dir).expanduser().resolve()) if video_model_dir else ""
    eff_video_h3_model_dir = str(Path(video_minimax_h3_model_dir).expanduser().resolve()) if video_minimax_h3_model_dir else ""
    eff_video_vae_dir = str(Path(video_vae_dir).expanduser().resolve()) if video_vae_dir else ""
    eff_video_output_dir = Path(video_output_dir).expanduser().resolve() if video_output_dir else (Path.cwd() / "video_outputs").resolve()
    if registry is not None:
        pool = registry
    # A studio may have no model loaded yet. Its requests bind their own model in _post.
    primary_eng = pool.primary.engine if registry is None else SimpleNamespace(arch="")
    active_framing = _active_qwen35_framing(primary_eng, model_name, qwen35_chat_framing)
    primary_video_factory = (
        _resolve_omni_video_pipeline_factory(
            primary_eng,
            video_pipeline_factory=omni_video_pipeline_factory,
            tok=tok,
            framing=active_framing,
        )
        if registry is None and _pool_supports_pinned_video_ownership(pool)
        else None
    )

    def checkpoint_key(session_id: str) -> str:
        # Keep existing filenames for preserve. The opt-in namespace must fit even a 64-byte session ID.
        if not session_id or active_framing != "official_trim":
            return session_id
        return hashlib.blake2b(session_id.encode("ascii"), digest_size=32,
                               person=active_framing.encode("ascii")).hexdigest()

    if isinstance(tts_helper, str):
        tts_helper = TtsHelper.from_spec(tts_helper) if tts_helper else None
    if cors_origins is None:
        cors_origins = os.environ.get("ARCANE_CORS_ORIGINS", "*")
    origins = {origin.strip() for origin in cors_origins.split(",") if origin.strip()}
    if residency is not None:
        if cors_config is None:
            cors_config = residency.CorsConfig(tuple(sorted(origins)), allow_private_network)
        cors_config.validate()
        origins = set(cors_config.origins)
    wildcard = origins == {"*"}

    def ws_origin_allowed(origin: str) -> bool:
        # A page may open a WebSocket without any CORS check, so this is the only one. "*" would let every website
        # use a paired browser's token; private-network access already refuses "*" (CorsConfig.validate).
        return not auth_token if wildcard else origin in origins

    if isinstance(audio_helper, str):
        audio_helper = AudioHelper.from_spec(audio_helper) if audio_helper else None
        if audio_helper is not None and audio_helper.kind in ("asr", "whisper"):
            import atexit
            atexit.register(audio_helper.close)
    live_manager = None
    if (max_live_audio_sessions > 0 and audio_helper
            and getattr(audio_helper, "supports_live_input", False) is True
            and callable(getattr(audio_helper, "transcribe_live", None))):
        live_manager = LiveAudioManager(audio_helper, max_live_audio_sessions)
    active_dialect = (detect_tool_dialect(chat_template, primary_eng.arch)
                      if tool_dialect == "auto" else (tool_dialect or "none"))
    try:
        modified_at = datetime.fromtimestamp(os.path.getmtime(primary_eng.model_path), timezone.utc)
    except (AttributeError, OSError):
        modified_at = datetime.now(timezone.utc)
    tag_details, tag_size, tag_digest = ollama_model_details(getattr(primary_eng, "model_path", ""),
                                                             primary_eng.arch)
    native_ctx_len = _model_native_context_length(getattr(primary_eng, "model_path", ""), primary_eng.arch)
    checkpoint_eot = -1
    if getattr(primary_eng, "supports_json_schema", False) and getattr(primary_eng, "eot_id", -1) < 0:
        checkpoint_eot = _checkpoint_eot_id(getattr(primary_eng, "model_path", ""))
    # What _post needs to know about the model it serves.
    default_binding = (pool, primary_eng, tok, model_name, card_groups, chat_template, active_framing,
                       active_dialect, checkpoint_eot)
    studio_eots: dict[str, int] = {}  # Guarded by registry._lock.

    def studio_binding(entry: Any, replica: Any = None) -> tuple:
        """default_binding for a studio model this request holds a lease on, so it cannot be evicted meanwhile."""
        spec = entry.spec
        with registry._lock:
            entry_pool, entry_tok = entry.pool, entry.tok
            if (entry.state != "ready" or entry_pool is None or entry_pool.all_retired()
                    or (replica is not None and (getattr(replica, "broken", False) or ReplicaPool._retired(replica)))):
                raise residency.ModelUnavailableError(f"model {spec.id!r} stopped; see the server log")
            eng = entry_pool.primary.engine
            template, framing, dialect = entry.chat_template, entry.active_framing, entry.active_dialect
            eot = studio_eots.get(spec.id)
        if eot is None:
            eot = (_checkpoint_eot_id(spec.model_path) if getattr(eng, "supports_json_schema", False)
                   and getattr(eng, "eot_id", -1) < 0 else -1)
            with registry._lock:
                studio_eots[spec.id] = eot
        return (entry_pool, eng, entry_tok, spec.id, [spec.card], template or "", framing or None,
                dialect or "none", eot)

    def studio_tag_details(entry: Any) -> dict[str, Any]:
        """The entry's Ollama details. A model that was never loaded has its checkpoint read once, not per alias."""
        spec = entry.spec
        if not entry.tag_details and spec.model_path:
            details, size, digest = ollama_model_details(spec.model_path, gguf_architecture(spec.model_path))
            with registry._lock:
                if not entry.tag_details:
                    entry.tag_details, entry.tag_size, entry.tag_digest = details, size, digest
        return entry.tag_details

    def studio_failure(exc: Exception) -> tuple[int, str, dict[str, str]] | None:
        """(status, code, headers) for a routing, budget or queue error. _json adds Retry-After to every 503."""
        if registry is None:
            return None
        if isinstance(exc, residency.ModelNotFoundError):
            return 404, "model_not_found", {}
        if isinstance(exc, residency.BudgetExceededError):
            return 503, exc.reason, {"Retry-After": str(exc.retry_after_s)}
        if isinstance(exc, residency.RequestCancelledError):
            return 503, "request_cancelled", {}
        if isinstance(exc, residency.PriorityQueueTimeoutError):
            return 503, "lane_timeout", {}
        if isinstance(exc, residency.ModelUnavailableError):
            return 503, "model_unavailable", {}
        return None

    voice_capabilities = {"realtime": bool(voice_server), "stt_stream_ws": bool(voice_server)}

    # One bounded snapshot per listener. Never retain prompts, exception text,
    # client-supplied request IDs or paths in the public health endpoint.
    errors_lock = threading.Lock()
    errors = {"http_400": 0, "http_500": 0, "http_502_503": 0,
              "context_length_exceeded": 0, "last_error": None}

    def error_counts() -> dict:
        with errors_lock:
            snapshot = errors.copy()
        # On wide replicas the scheduler owns recovery, including exclusive
        # requests. Older single-worker adapters have no scheduler attribute.
        snapshot["worker_resets"] = sum(
            getattr(getattr(r, "scheduler", None) or r.engine, "recovery_resets", 0)
            for r in getattr(pool, "replicas", (pool.primary,))
        )
        return snapshot

    def client_features(health: dict, ready: int) -> dict:
        # Preserve the native @@CAP view. The HTTP layer can add vision via
        # a helper, and only scheduled replicas can actually use wide slots.
        states = health.get("replica_status")
        live = ([r for r, st in zip(pool.replicas, states) if st["ready"]]
                if states is not None else [pool.primary] if ready else [])
        native = getattr(primary_eng, "native_text_chat", "")
        arch = primary_eng.arch
        chat = bool(live) and (arch not in LFM_NATIVE_ARCHS or bool(native))
        if native:
            thinking = native == "muse-glimmer" or native in NATIVE_THINKING_FAMILIES
        else:
            thinking = arch in INKLING2_ARCHS or arch in ("deepseek41", "nemochonk") or (
                arch in ("qwen35", "qwen35moe", "qwen4exp") and "deepseek" not in model_name.lower())
        # Images are either converted to text on the primary's helper path
        # or registered on the destination engine. A mixed pool must be safe
        # whichever live replica the scheduler picks.
        vision = (all(_vision_enabled(r.engine) for r in live) if _vision_enabled(primary_eng)
                  else vision_helper is not None)
        return {
            "max_concurrent_generations": sum(
                r.engine.slots if getattr(r, "scheduler", None) is not None else 1 for r in live),
            "client_capabilities": {
                "chat": chat,
                "text_parts": chat,
                "sampling": chat and all(_worker_can_sample(r.engine, getattr(r, "scheduler", None)) for r in live),
                "thinking_control": chat and thinking,
                "vision": chat and vision,
                "audio_input": chat and bool(audio_helper),
                "json_schema": chat and getattr(primary_eng, "supports_json_schema", False)
                               and all(getattr(r.engine, "supports_json_schema", False)
                                       and not _worker_forbids_exclusive_f(r.engine, getattr(r, "scheduler", None))
                                       for r in live),
                "tts": bool(tts_helper or voice_server),
                "audio_transcriptions": bool(audio_helper or voice_server),
                "audio_live_input": live_manager is not None,
                **voice_capabilities,
            },
        }

    def realtime_entry(requested: str) -> Any:
        """The studio model for a voice session: the requested one, else the fast role, else main, else the default."""
        if requested:
            return registry.resolve(requested)
        for role in ("fast", "main"):
            with suppress(residency.ModelNotFoundError):
                entry = registry.resolve(role)
                if entry.spec.kind == "llm":
                    return entry
        return registry.resolve(None)

    class Handler(BaseHTTPRequestHandler):
        live_audio = live_manager
        realtime_sessions = _RealtimeSessions()
        video_lock = _VIDEO_GENERATION_LOCK
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 60  # Bound stalled socket I/O, independent of generation time.

        def log_message(self, *a):
            pass

        def end_headers(self) -> None:
            request_headers = getattr(self, "headers", {})
            origin = "*" if wildcard else request_headers.get("Origin")
            if not wildcard:
                self.send_header("Vary", "Origin")
            policy: dict[str, str] = {}
            if cors_config is not None:
                policy = cors_config.headers_for(
                    origin, request_headers.get("Access-Control-Request-Private-Network", "").strip().lower() == "true",
                    getattr(self, "command", None) == "OPTIONS")
            if origin in origins:
                req_path = urlsplit(getattr(self, "path", "")).path
                live_route = req_path == _LIVE_PATH or req_path.startswith(_LIVE_PATH + "/")
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"
                                 + (", DELETE" if live_route else ""))
                allowed = "Content-Type, Authorization"
                req_acrh = request_headers.get("Access-Control-Request-Headers", "").lower()
                if (self.command == "POST" or prefix_cache_dir
                        or getattr(self, "path", "").startswith(("/v1/audio/", "/audio/"))
                        or "x-arcane-session" in req_acrh):
                    allowed += ", X-Arcane-Session"
                for hdr_name in ("X-Arcane-Session-Id", "X-Session-Id", "X-OpenAI-Session-Id"):
                    if hdr_name.lower() in req_acrh:
                        allowed = _merge_header_names(allowed, hdr_name)
                if live_route:
                    allowed += ", X-Turn-Id, X-Audio-Language"
                if voice_server and req_path.startswith(("/v1/audio/", "/audio/")):
                    allowed += ", X-Sample-Rate, X-Response-Format, X-Arcane-Request-Id"  # what _voice_proxy forwards
                exposed = ("X-Arcane-Replica, X-Arcane-Session, X-Arcane-Prefix-Restored, "
                           "X-Arcane-Warning, X-Arcane-Lane, X-Arcane-Model, "
                           "X-Arcane-Max-Slice-Nums, X-Arcane-Vision-Rows, X-Arcane-Vision-Cached, "
                           "X-Arcane-Vision-Chunks, X-Arcane-Vision-Encode-Ms, X-Arcane-Vision-Vit-Ms, "
                           "X-Arcane-Audio-Sample-Rate, X-Arcane-Audio-Channels, "
                           "X-Arcane-Audio-Sample-Format, X-Arcane-Audio-Voice, X-Arcane-Audio-Backend, "
                           "X-Arcane-Audio-Duration-Ms, X-Arcane-Audio-Synth-Ms"
                           + (", Retry-After" if admission or live_route
                              or req_path == "/v1/videos/generations" else "")
                           + (", X-Arcane-Admission" if admission else ""))
                if policy:
                    allowed = _merge_header_names(allowed, policy.get("Access-Control-Allow-Headers", ""))
                    exposed = _merge_header_names(exposed, policy.get("Access-Control-Expose-Headers", ""))
                    if "Access-Control-Allow-Private-Network" in policy:
                        self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Access-Control-Allow-Headers", allowed)
                self.send_header("Access-Control-Expose-Headers", exposed)
            super().end_headers()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.end_headers()

        def _json(self, code: int, obj: Any, extra_headers: dict[str, str] | None = None,
                  *, failure: str | None = None) -> None:
            if registry is not None and code == 503:
                extra_headers = {"Retry-After": "2", **(extra_headers or {})}
            if code in (400, 500, 502, 503) and urlsplit(self.path).path != "/health":
                with errors_lock:
                    errors["http_502_503" if code in (502, 503) else f"http_{code}"] += 1
                    if failure == "context_length_exceeded":
                        errors["context_length_exceeded"] += 1
                    errors["last_error"] = f"HTTP {code} {failure or 'request_error'}"
            raw = (json.dumps(obj, separators=(",", ":")) if failure == "server_busy"
                   else json.dumps(obj) + "\n").encode("utf-8")
            self._send_body(code, raw, "application/json", extra_headers)

        def _send_body(self, code: int, raw: bytes, content_type: str,
                       extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            try:
                self.end_headers()
                self.wfile.write(raw)
            except OSError as exc:
                print(f"[universal_server] ERROR client disconnected during response ({type(exc).__name__})",
                      file=sys.stderr, flush=True)
                self.close_connection = True

        def _authorized(self) -> bool:
            """Check the pairing token, if one is configured. Sends the 401 itself."""
            if not auth_token or residency.verify_request(self.path, self.command, self.headers, auth_token,
                                                          auth_exempt_paths):
                return True
            self._json(401, {"error": {"code": "unauthorized", "message": "missing or invalid pairing token"}},
                       {"WWW-Authenticate": "Bearer"})
            return False

        def _studio_get(self, path: str) -> None:
            if path == "/v1/models":
                self._json(200, {"object": "list", "data": registry.models_list()})
                return
            if path == "/api/tags":
                for entry in registry.entries.values():
                    studio_tag_details(entry)
                self._json(200, {"models": registry.tags_list()})
                return
            health = registry.health_summary()
            caps = {**health["capabilities"], **voice_capabilities}
            if vision_helper is not None:
                caps["vision"] = True
            self._json(503 if health["status"] == "error" else 200, {
                **health,
                "capabilities": caps,
                "error_counts": error_counts(),
                "version": ARCANE_API_VERSION,
                "studio": True,
                "vision_helper": vision_helper is not None,
                "audio_helper": bool(audio_helper),
                "audio_live_input": live_manager is not None,
                "tts_helper": bool(tts_helper),
                **(admission.health_summary() if admission else {}),
            })

        def _studio_error(self, exc: Exception, path: str, headers: dict[str, str] | None = None) -> bool:
            """Send a routing, budget or queue error in the client's dialect. False if exc is something else."""
            failure = studio_failure(exc)
            if failure is None:
                return False
            status, code, extra = failure
            kind = "server_error" if status == 503 else "invalid_request_error"
            if path == "/v1/messages":
                kind = "overloaded_error" if status == 503 else "not_found_error"
            self._json(status, self._studio_error_body(path, str(exc), kind, code), {**(headers or {}), **extra},
                       failure=code)
            return True

        def _studio_error_body(self, path: str, message: str, kind: str, code: str) -> dict[str, Any]:
            """An error in the client's dialect: Ollama, Anthropic or OpenAI."""
            if path.startswith("/api/"):
                return {"error": message, "code": code}
            error = {"message": message, "type": kind, "code": code}
            return {"type": "error", "error": error} if path == "/v1/messages" else {"error": error}

        def _studio_route(self, path: str, req: dict, headers: dict[str, str]) -> tuple[Any, str] | None:
            """Pick the requested model without loading it: (entry, lane). None if already answered.

            Fills in the routing headers as soon as they are known, so error responses carry them too.
            """
            try:
                entry = registry.resolve(req.get("model", req.get("name")) if path.startswith("/api/")
                                         else req.get("model"))
                spec = entry.spec
                headers["X-Arcane-Model"] = spec.id
                lane = self.headers.get("X-Arcane-Priority", "").strip().lower() or spec.default_lane
                if lane not in registry.config.lanes.ranks:
                    raise ChatRequestError("X-Arcane-Priority must be one of "
                                           + ", ".join(registry.config.lanes.ranks))
                headers["X-Arcane-Lane"] = lane
                if spec.kind != "llm":
                    self._json(501, self._studio_error_body(
                        path, f"model {spec.id!r} is a {spec.kind} model and cannot generate text",
                        "invalid_request_error", "unsupported_model_kind"), headers)
                    return None
                if path == "/api/show":
                    self._studio_show(entry, headers)
                    return None
                return entry, lane
            except ChatRequestError:
                raise
            except Exception as exc:
                if not self._studio_error(exc, path, headers):
                    # The message can name local paths, so only the log gets it.
                    print(f"[universal_server] ERROR model lookup failed: {type(exc).__name__}: {exc}",
                          file=sys.stderr, flush=True)
                    self._studio_error(residency.ModelUnavailableError("The model is unavailable; see the server log"),
                                       path, headers)
                return None

        def _studio_load(self, spec: Any, stream: bool, load: Callable[[Any], Any]) -> Any:
            """Run load(cancel_event), which may queue and start an engine. Raises only errors _studio_error knows."""
            client = getattr(self, "connection", None)
            # Same rule as during generation: only wide streams treat a half-closed connection as a disconnect.
            half_close = not stream or spec.slots == 1
            cancel = (_QueueCancel(client, getattr(self, "server", None), allow_half_close=half_close)
                      if isinstance(client, socket.socket) else None)
            try:
                return load(cancel)
            except Exception as exc:
                if studio_failure(exc) is not None:
                    raise
                # The engine failed to start. Its message can name local paths, so only the log gets it.
                print(f"[universal_server] ERROR model load failed: {type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)
                raise residency.ModelUnavailableError("The model is unavailable; see the server log") from exc

        def _studio_show(self, entry: Any, headers: dict[str, str]) -> None:
            spec = entry.spec
            with registry._lock:
                eng = entry.pool.primary.engine if entry.state == "ready" and entry.pool is not None else None
            # A loaded engine knows best. For a cold model read the checkpoint: describing it must not load it.
            arch = getattr(eng, "arch", "") or gguf_architecture(spec.model_path)
            template = entry.chat_template or resolve_chat_template(spec.model_path, arch)[0]
            details = studio_tag_details(entry)
            native_ctx = entry.native_ctx_len or _model_native_context_length(spec.model_path, arch)
            dialect = entry.active_dialect or (detect_tool_dialect(template, arch) if tool_dialect == "auto"
                                               else tool_dialect)
            capabilities = ["completion"]
            if dialect not in (None, "none", "off"):
                capabilities.append("tools")
            if (eng is not None and _vision_enabled(eng)) or bool(spec.vision_path) or vision_helper is not None:
                capabilities.append("vision")
            try:
                modified = datetime.fromtimestamp(os.path.getmtime(spec.model_path), timezone.utc)
            except OSError:
                modified = datetime.now(timezone.utc)
            parameters = f"num_ctx {getattr(eng, 'ctx', None) or spec.ctx}"
            self._json(200, {
                "modelfile": f"FROM {spec.id}\nPARAMETER {parameters}", "parameters": parameters,
                "template": template, "details": details,
                "model_info": {"general.architecture": arch,
                               **({f"{arch}.context_length": native_ctx} if native_ctx else {})},
                "modified_at": modified.isoformat().replace("+00:00", "Z"),
                "capabilities": capabilities,
            }, headers)

        def _ws_refused(self, *, allow_without_voice_server: bool = False) -> bool:
            """Check everything that a WebSocket route needs before the 101. Sends the JSON error itself."""
            def refuse(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> bool:
                self._json(status, {"error": {"code": code, "message": message, "type": "invalid_request_error"}},
                           headers)
                return True

            if not voice_server and not allow_without_voice_server:
                return refuse(501, "voice_server_required", "This endpoint requires --voice-server http://HOST:PORT")
            if _ensure_voice_bridge() is None:
                return refuse(501, "voice_server_required",
                              "Realtime WebSocket modules (ws_stdlib/realtime_bridge) are not installed in this bundle")
            try:
                ws.check_upgrade(self.command, self.headers, self.request_version)
            except ws.HandshakeError as exc:
                return refuse(exc.status, "websocket_upgrade_required" if exc.status == 426 else "bad_handshake",
                              str(exc), {"Upgrade": "websocket", "Sec-WebSocket-Version": "13"}
                              if exc.status == 426 else None)
            origin = self.headers.get("Origin")
            if origin is not None and not ws_origin_allowed(origin):
                return refuse(403, "origin_not_allowed", "Origin not allowed; list it in the CORS origins")
            if not auth_token or residency.verify_request(self.path, self.command, self.headers, auth_token,
                                                          auth_exempt_paths):
                return False
            # Browsers cannot set headers on a WebSocket. They offer the token as a subprotocol or in the URL.
            _, offered = ws.negotiate_protocol(", ".join(self.headers.get_all("Sec-WebSocket-Protocol") or ()), ())
            in_url = parse_qs(urlsplit(self.path).query).get("token", [None])[0]
            if any([ws.token_matches(given, auth_token) for given in (offered, in_url)]):
                return False
            return refuse(401, "unauthorized", "missing or invalid pairing token", {"WWW-Authenticate": "Bearer"})

        @contextmanager
        def _realtime_lease(self, entry: Any, cancel_event: threading.Event):
            """One turn's engine lease: LeasedLlm's lease(). Between turns a session holds no slot.

            Taken and released on the session's LLM thread, so it lasts until the generation is over, even if the
            session has given up waiting for that.
            """
            if not self.realtime_sessions.track_generator() or cancel_event.is_set():
                raise concurrent.futures.CancelledError
            with admission.admit() if admission else nullcontext(True) as accepted:
                if not accepted:
                    raise WorkerUnavailable("Generation capacity is full.")
                if registry is None:
                    turn = _RealtimeTurn(pool.acquire(), default_binding, strict_params=strict_params)
                    try:
                        yield turn
                    finally:
                        pool.release(turn.replica, gen_tokens=turn.tokens)
                    return
                lease = self._studio_load(entry.spec, True, lambda _cancel: registry.acquire(
                    entry.spec.id, lane="interactive", cancel_event=cancel_event))
                leased, replica = lease
                turn = None
                try:
                    turn = _RealtimeTurn(replica, studio_binding(leased, replica), strict_params=strict_params)
                    yield turn
                finally:
                    registry.release(leased, turn.replica if turn else replica,
                                     gen_tokens=turn.tokens if turn else 0, handle=lease.handle)

        def _realtime(self) -> None:
            """GET /v1/realtime: a realtime session over this server's models (--voice-server or native omni)."""
            def _has_native_omni_towers(eng: Any) -> bool:
                return bool(
                    eng is not None
                    and getattr(eng, "vision", "")
                    and getattr(eng, "audio", "")
                    and getattr(eng, "tts", "")
                    and getattr(eng, "token2wav", "")
                )

            def _resolve_target_omni(t_pool: Any, t_eng: Any, t_tok: Any, t_framing: str | None) -> tuple[Any, bool, bool]:
                vf = (
                    _resolve_omni_video_pipeline_factory(
                        t_eng,
                        video_pipeline_factory=omni_video_pipeline_factory,
                        tok=t_tok,
                        framing=t_framing,
                    )
                    if t_eng is not None and _pool_supports_pinned_video_ownership(t_pool)
                    else None
                )
                video_ok = supports_omni_video(t_eng, video_pipeline_factory=vf) if t_eng is not None else False
                return vf, video_ok, (_has_native_omni_towers(t_eng) or video_ok)

            if registry is None:
                target_pool = pool
                target_eng = pool.primary.engine
                target_video_factory, omni_video_ok, native_omni_ok = _resolve_target_omni(
                    target_pool, target_eng, tok, active_framing
                )
                if self._ws_refused(allow_without_voice_server=native_omni_ok):
                    return
                entry, model = None, model_name
            else:
                studio_native_omni = False
                if not voice_server:
                    for reg_entry in registry.entries.values():
                        ep = getattr(reg_entry, "pool", None)
                        ee = getattr(getattr(ep, "primary", None), "engine", None)
                        if ee is None:
                            continue
                        ef = _active_qwen35_framing(ee, reg_entry.spec.id, qwen35_chat_framing)
                        if _resolve_target_omni(ep, ee, getattr(reg_entry, "tok", None), ef)[2]:
                            studio_native_omni = True
                            break
                if self._ws_refused(allow_without_voice_server=studio_native_omni):
                    return
                try:
                    entry = realtime_entry(parse_qs(urlsplit(self.path).query).get("model", [""])[0].strip())
                except residency.ModelNotFoundError as exc:
                    self._studio_error(exc, "/v1/realtime")
                    return
                model = entry.spec.id
                if entry.spec.kind != "llm":
                    self._json(501, self._studio_error_body(
                        "/v1/realtime", f"model {model!r} is a {entry.spec.kind} model and cannot generate text",
                        "invalid_request_error", "unsupported_model_kind"))
                    return
                entry_pool = getattr(entry, "pool", None)
                target_pool = entry_pool
                target_eng = getattr(getattr(entry_pool, "primary", None), "engine", None)
                target_tok = getattr(entry, "tok", None)
                target_framing = (
                    _active_qwen35_framing(target_eng, entry.spec.id, qwen35_chat_framing)
                    if target_eng is not None
                    else None
                )
                target_video_factory, omni_video_ok, native_omni_ok = _resolve_target_omni(
                    target_pool, target_eng, target_tok, target_framing
                )
                if not voice_server and not native_omni_ok:
                    self._json(501, {"error": {
                        "code": "voice_server_required",
                        "message": "This endpoint requires --voice-server http://HOST:PORT",
                        "type": "invalid_request_error",
                    }})
                    return
            llm = bridge.LeasedLlm(lambda cancel_event: self._realtime_lease(entry, cancel_event),
                                   _RealtimeTurn.generate)
            self.close_connection = True
            with self.realtime_sessions.register(ws.StopEvent()) as stop:
                bridge.serve_realtime(
                    self, llm=llm, voice_url=voice_server, voice_token=voice_token,
                    allow_origin=ws_origin_allowed, stop_event=stop, model=model,
                    supports_video=omni_video_ok,
                    video_pipeline_factory=target_video_factory if omni_video_ok else None,
                    max_frame_bytes=ws.VIDEO_MAX_FRAME_BYTES if omni_video_ok else ws.MAX_FRAME_BYTES,
                    max_message_bytes=ws.VIDEO_MAX_MESSAGE_BYTES if omni_video_ok else ws.MAX_MESSAGE_BYTES,
                )

        def _transcription_stream(self) -> None:
            """GET /v1/audio/transcriptions/stream: relayed to --voice-server, which never sees the client's token."""
            if self._ws_refused():
                return
            self.close_connection = True
            with self.realtime_sessions.register(ws.StopEvent()) as stop:
                client = ws.ws_upgrade(self, protocols=("realtime",), allow_origin=ws_origin_allowed, stop_event=stop)
                if client is not None:
                    ws.ws_reverse_proxy(
                        client, "ws" + voice_server.removeprefix("http") + "/v1/audio/transcriptions/stream",
                        headers={"Authorization": f"Bearer {voice_token}"} if voice_token else None)

        def _voice_proxy(self, path: str, max_body: int = 0) -> None:
            """Forward one /v1/audio request to --voice-server and relay its answer, chunk by chunk if it is chunked."""
            def fail(status: int, message: str) -> None:
                self._json(status, {"error": {"message": message, "type": "server_error" if status == 502
                                              else "invalid_request_error"}})

            # The voice server refuses repeated headers too. Forwarding one of them would hide that they disagree.
            for name in ("Content-Length", "Transfer-Encoding", "Content-Type", "X-Sample-Rate", "X-Response-Format"):
                if len(self.headers.get_all(name) or ()) > 1:
                    return fail(400, f"Duplicate {name} header")
            url = urlsplit(self.path)
            headers = {name: self.headers[name] for name in ("Content-Type", "X-Sample-Rate", "X-Response-Format",
                                                             "X-Arcane-Request-Id") if name in self.headers}
            if voice_token:
                headers["Authorization"] = f"Bearer {voice_token}"
            body = None
            if self.command == "POST":
                if "Transfer-Encoding" in self.headers:
                    return fail(501, "Transfer-Encoding is not supported on requests; send Content-Length")
                length = (self.headers.get("Content-Length") or "").strip()
                if not length:
                    return fail(411, "Content-Length is required")
                if not (length.isascii() and length.isdigit()):
                    return fail(400, "Content-Length must be a nonnegative integer")
                length = length.lstrip("0") or "0"
                if len(length) > 12 or int(length) > max_body:
                    fail(413, f"Request body exceeds {max_body // 1024} KiB")
                    return self._discard_upload()  # or the client may see a reset instead of the 413
                body = self.rfile.read(int(length))
                if len(body) != int(length):
                    return fail(400, "Truncated request body")
            query = urlencode([(k, v) for k, v in parse_qsl(url.query, keep_blank_values=True) if k != "token"])
            upstream = urlsplit(voice_server)
            conn = http.client.HTTPConnection(upstream.hostname, upstream.port, timeout=300.0)
            # The voice server can work for long before its headers, and between chunks. A client that leaves meanwhile
            # must not keep its synthesis slot, so watch for that from before the request to the end of the answer.
            cancel = _StreamCancel(self.connection, getattr(self, "server", None))
            watcher = None
            started = False
            try:
                conn.connect()
                watcher = threading.Thread(target=cancel.watch_speech, args=(conn.sock,), name="voice-proxy",
                                           daemon=True)
                watcher.start()
                conn.request(self.command, path + ("?" + query if query else ""), body, headers)
                with conn.getresponse() as response:
                    if response.status in (401, 403):  # about our token, not the client's
                        return fail(502, "The voice server refused this server; both need the same pairing token")
                    relayed = {k: v for k, v in response.getheaders()
                               if k.lower().startswith("x-arcane-") or k.lower() == "retry-after"}
                    content_type = response.getheader("Content-Type", "application/octet-stream")
                    if response.chunked:
                        started = True
                        self._relay_chunks(response, cancel, content_type, relayed)
                        return
                    raw = response.read()
                    if cancel.disconnected:
                        self.close_connection = True
                    else:
                        self._send_body(response.status, raw, content_type, relayed)
            except (OSError, http.client.HTTPException, ValueError) as exc:
                if started or cancel.disconnected:
                    self.close_connection = True  # Without the last chunk the client sees that it is incomplete.
                else:
                    fail(502, f"The voice server is unavailable ({type(exc).__name__})")
            finally:
                cancel.set()
                if watcher is not None:
                    watcher.join()
                conn.close()

        def _relay_chunks(self, response: http.client.HTTPResponse, cancel: _StreamCancel, content_type: str,
                          headers: dict[str, str]) -> None:
            chunked = self.request_version not in ("HTTP/0.9", "HTTP/1.0")  # those end with the connection
            self.send_response(response.status)
            for name, value in {"Content-Type": content_type, **({"Transfer-Encoding": "chunked"} if chunked else {}),
                                **headers, "Connection": "close"}.items():
                self.send_header(name, value)
            self.end_headers()
            while chunk := response.read1(16384):
                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n" if chunked else chunk)
            if chunked and not cancel.disconnected:
                self.wfile.write(b"0\r\n\r\n")

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            # These two authenticate WebSocket clients in more ways than _authorized knows.
            if path in ("/v1/realtime", "/realtime"):
                return self._realtime()
            if path in ("/v1/audio/transcriptions/stream", "/audio/transcriptions/stream"):
                return self._transcription_stream()
            if not self._authorized():
                return
            if path in ("/v1/audio/voices", "/audio/voices"):
                if voice_server and not tts_helper:
                    return self._voice_proxy("/v1/audio/voices")
                if not tts_helper:
                    self._json(400, {"error": {"message": _tts_unavailable_hint(primary_eng),
                                               "type": "invalid_request_error",
                                               "code": "unsupported_input"}})
                    return
                try:
                    self._json(200, tts_helper.voices())
                except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
                    self._json(502, {"error": {"message": f"TTS helper unavailable: {exc}", "type": "server_error"}})
                return
            if path == "/api/version":
                self._json(200, {"version": ARCANE_API_VERSION})
                return
            if registry is not None and path in ("/health", "/v1/models", "/api/tags"):
                self._studio_get(path)
                return
            if path == "/api/tags":
                self._json(200, {"models": [{
                    "name": model_name, "model": model_name,
                    "modified_at": modified_at.isoformat().replace("+00:00", "Z"), "size": tag_size,
                    "digest": tag_digest, "details": tag_details,
                }]})
                return
            if path not in ("/health", "/v1/models"):
                self._json(404, {"error": {"message": "Not found"}})
                return
            phealth = pool.health_summary()
            ready = phealth.get("ready_replicas")
            if ready is None:
                # Older single-worker adapters omit pool counts.
                ready = int(ReplicaPool._usable(pool.primary))
            features = client_features(phealth, ready)
            if path == "/health":
                status = "error" if not ready else "ready" if ready == phealth.get("replicas", 1) else "degraded"
                cards_display = ";".join(card_groups) if len(card_groups) > 1 else card_groups[0]
                self._json(200 if ready else 503, {
                    "status": status,
                    "error_counts": error_counts(),
                    "model": model_name,
                    "version": ARCANE_API_VERSION,
                    "arch": primary_eng.arch,
                    "mode": primary_eng.mode,
                    "kv": primary_eng.kv,
                    "requested_kv": getattr(primary_eng, "requested_kv", primary_eng.kv),
                    "kv_layout": _worker_kv_layout(primary_eng),
                    "kv_scale": getattr(primary_eng, "observed_kv_scale", None),
                    "effective_kv": _worker_effective_kv(primary_eng),
                    "max_context": primary_eng.ctx,
                    "prefill_stall_timeout_s": _worker_prefill_stall_timeout_s(primary_eng),
                    "card": default_card,
                    "cards": cards_display,
                    "tp": primary_eng.tp,
                    "p2p": getattr(primary_eng, "p2p", None) or ("auto" if _env_flag_enabled("B70_TP_P2P", True) else "off"),
                    **({"requested_ep_p2p": getattr(primary_eng, "ep_p2p", None)}
                       if primary_eng.arch == "deepseek41" else {}),
                    "mtp": primary_eng.mtp,
                    "mtp_adaptive": primary_eng.mtp_adaptive,
                    "mtp_tau": primary_eng.mtp_tau,
                    "mtp_tau_cum": primary_eng.mtp_tau_cum,
                    "spec": primary_eng.spec_kind,
                    "dflash_spec": primary_eng.dflash_spec,
                    "draft": Path(primary_eng.draft).name if getattr(primary_eng, "draft", "") else None,
                    "vision": Path(primary_eng.vision).name if getattr(primary_eng, "vision", "") else None,
                    **({"native_audio": Path(primary_eng.audio).name} if getattr(primary_eng, "audio", "") else {}),
                    **({"native_tts": Path(primary_eng.tts).name} if getattr(primary_eng, "tts", "") else {}),
                    **({"native_token2wav": Path(primary_eng.token2wav).name} if getattr(primary_eng, "token2wav", "") else {}),
                    **({"native_omni": True}
                       if (getattr(primary_eng, "vision", "") and getattr(primary_eng, "audio", "")
                           and getattr(primary_eng, "tts", "") and getattr(primary_eng, "token2wav", ""))
                       else {}),
                    "vision_framing": (
                        "minicpmo5" if is_minicpmo55_vision_worker(primary_eng)
                        else (getattr(primary_eng, "vision_framing", "") or None)
                    ),
                    "vision_max_slice_nums_default": default_max_slice_nums,
                    "observed_spec_kind": primary_eng.observed_spec_kind,
                    "observed_spec_depth": primary_eng.observed_spec_depth,
                    "slots": primary_eng.slots,
                    "tokenizer": "native-cpu" if tok_mode == "native" and getattr(tok, "on_cpu_helper", False) is True else tok_mode,
                    "tool_dialect": active_dialect,
                    "qwen35_chat_framing": active_framing,
                    "vision_helper": vision_helper is not None,
                    "audio_helper": bool(audio_helper),
                    "audio_transcription": bool(audio_helper),
                    "audio_live_input": live_manager is not None,
                    "features": {"audio_transcription": bool(audio_helper), "audio_live_input": live_manager is not None},
                    **({"audio_live_limits": live_manager.limits} if live_manager else {}),
                    "tts_helper": bool(tts_helper),
                    "tts": tts_helper.metadata() if tts_helper else {"enabled": bool(voice_server)},
                    "prefix_checkpoint": {
                        "enabled": bool(getattr(primary_eng, "supports_prefix_ckpt", False)),
                        "dir_configured": bool(prefix_cache_dir),
                        "max_bytes": prefix_cache_max_bytes if prefix_cache_max_bytes is not None else _PREFIX_CACHE_DEFAULT_BYTES,
                    },
                    "video_audio": bool(video_audio and audio_helper),
                    "native_video": vision_helper is None and _native_video_enabled(primary_eng),
                    "omni_video_streaming": supports_omni_video(
                        primary_eng, video_pipeline_factory=primary_video_factory
                    ),
                    "vision_shm_ring": bool(getattr(primary_eng, "supports_shm_ring", False)),
                    "multimodal_apis": ["openai", "anthropic", "ollama"],
                    **phealth,
                    # The native view of the workers. Without a voice server it stays exactly that.
                    **({"capabilities": {**phealth.get("capabilities", {}), **voice_capabilities}}
                       if voice_server else {}),
                    **(admission.health_summary() if admission else {}),
                    **features,
                })
                return
            caps = features["client_capabilities"]
            inputs = ["text"]
            if caps["vision"]:
                inputs.append("image")
            if caps["audio_input"]:
                inputs.append("audio")
            self._json(200, {
                "object": "list",
                "data": [{
                    "id": model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": f"b70_engine:{primary_eng.arch}",
                    "input_modalities": inputs,
                    "output_modalities": ["text"],
                }],
            })

        def _speech(self, req: dict, raw: bytes) -> None:
            if tts_helper.kind == "cmd":
                self._send_body(200, tts_helper.synthesize(req), "audio/wav", {"X-Arcane-Audio-Backend": "cmd"})
                return
            cancel = _StreamCancel(self.connection) if req.get("stream") is True else None
            with tts_helper.speech(raw, cancel) as response:
                headers = {k: v for k, v in response.getheaders() if k.lower().startswith("x-arcane-audio-")}
                content_type = response.getheader("Content-Type", "application/octet-stream")
                raw_fmt = req.get("response_format")
                fmt = (("pcm" if req.get("stream") is True else "wav") if raw_fmt in (None, "") else
                       (raw_fmt.strip().lower() if isinstance(raw_fmt, str) else ""))
                if response.status != 200 or req.get("stream") is not True or fmt != "pcm":
                    self._send_body(response.status, response.read(), content_type, headers)
                    return

                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Transfer-Encoding", "chunked")
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Connection", "close")
                try:
                    self.end_headers()
                    while chunk := response.read1(16384):
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (OSError, http.client.HTTPException):
                    # Headers are committed. Leave the stream truncated and immediately exit
                    # the upstream context without draining any more synthesized sentences.
                    self.close_connection = True

        def _checkpoint(self, req: dict) -> None:
            action = req.get("action")
            if action not in ("load", "save", "delete", "purge"):
                raise ChatRequestError("Checkpoint action must be load, save, delete or purge")
            if action == "purge" and "id" in req:
                raise ChatRequestError("purge takes no id")
            key = "" if action == "purge" else _session_id(req.get("id"))
            if not prefix_cache_dir or not getattr(primary_eng, "supports_prefix_ckpt", False):
                self._json(501, {"error": {"message": "Prefix checkpoints require a compatible worker "
                                                     "with --prefix-cache-dir"}})
                return
            try:
                with primary_eng.lock:
                    if action == "load":
                        primary_eng._reset_locked()
                    result = primary_eng.pc_command(action, checkpoint_key(key))
                    if key:
                        result["id"] = key
            except WorkerError as exc:
                self._json(503 if isinstance(exc, WorkerUnavailable) else 502,
                           {"error": {"message": str(exc), "type": "server_error"}})
                return
            self._json(200, result)

        def do_POST(self) -> None:
            if not self._authorized():
                self._discard_upload()
                return
            path = urlsplit(self.path).path
            if path == "/v1/videos/generations":
                return self._video_generations()
            if admission is None or path not in _GENERATION_PATHS:
                return self._post(path)

            # _post writes the entire response synchronously, including stream
            # callbacks and the final flush. Cover early validation and cleanup too.
            with admission.admit() as accepted:
                if accepted:
                    return self._post(path)
                message = "Generation capacity is full."
                if path == "/v1/messages":
                    error = {"type": "error", "error": {"type": "overloaded_error", "message": message}}
                elif path.startswith("/api/"):
                    error = {"error": message}
                else:
                    error = {"error": {"code": "server_busy", "message": message}}
                rejected = {"Retry-After": "1" if registry is None else "2", "X-Arcane-Admission": "rejected"}
                if registry is not None:
                    # The body is unread, so the model is unknown. The lane may be in the headers.
                    lane = self.headers.get("X-Arcane-Priority", "").strip().lower()
                    if lane in registry.config.lanes.ranks:
                        rejected["X-Arcane-Lane"] = lane
                self._json(503, error, rejected, failure="server_busy")
                self._discard_upload()

        def _discard_upload(self) -> None:
            # The 503 is already on the wire. Closing with unread data can reset
            # a large POST before a send-then-read client sees that response.
            # Discard in small chunks with a deadline so a stalled sender cannot
            # keep the request thread around for the full socket timeout.
            if not isinstance(getattr(self, "connection", None), socket.socket):
                return
            with suppress(OSError, ValueError):
                raw_length = (self.headers.get("Content-Length") or "0").strip()
                remaining = int(raw_length) if raw_length.isascii() and raw_length.isdigit() and len(raw_length) <= 20 else 0
                deadline = time.monotonic() + 1
                while remaining > 0:
                    timeout = deadline - time.monotonic()
                    if timeout <= 0:
                        break
                    self.connection.settimeout(timeout)
                    chunk = self.rfile.read1(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)

        def do_DELETE(self) -> None:
            if not self._authorized():
                return
            self._live_request(urlsplit(self.path).path, delete=True)

        def _live_request(self, path: str, *, delete: bool = False) -> None:
            unread = True
            client = None
            try:
                if delete:
                    match = re.fullmatch(_LIVE_PATH + r"/([^/]+)", path)
                else:
                    match = re.fullmatch(_LIVE_PATH + r"(?:/([^/]+)/(frames|commit|cancel))?", path)
                if not match:
                    raise _LiveError(404, "Unsupported endpoint")
                if live_manager is None:
                    raise _LiveError(501, "Live input requires --audio-helper live:<spec> and a positive session limit")
                if delete:
                    self._json(200, live_manager.delete(match[1]))
                    return
                sid, action = match.groups()
                lengths = self.headers.get_all("Content-Length", [])
                value = lengths[0].strip() if lengths else "0"
                if ("Transfer-Encoding" in self.headers or len(lengths) > 1
                        or not value.isascii() or not value.isdecimal()):
                    raise _LiveError(400, "Expected a single nonnegative Content-Length")
                binary = self.headers.get_content_type() == "application/octet-stream"
                if binary and action != "frames":
                    raise _LiveError(400, "Raw PCM is only accepted by /frames")
                max_bytes = _LIVE_FRAME_BYTES if binary else 4096
                if not binary and action in ("frames", "commit"):
                    max_bytes += 4 * ((_LIVE_FRAME_BYTES + 2) // 3)
                if len(value) > 12 or int(value) > max_bytes:
                    raise _LiveError(413, "Live audio request too large")
                turn_id = live_manager.turn_id(sid) if sid else None
                length = int(value)
                raw = self.rfile.read(length)
                unread = False
                if len(raw) != length:
                    raise _LiveError(400, "Truncated live audio request")
                options = {} if binary or not raw else json.loads(raw.decode("utf-8"))
                if not isinstance(options, dict):
                    raise _LiveError(400, "Expected a JSON object")
                params = parse_qs(urlsplit(self.path).query, keep_blank_values=True, max_num_fields=16)
                for key, header in (("turn_id", "X-Turn-Id"), ("language", "X-Audio-Language")):
                    values = params.get(key, []) + self.headers.get_all(header, [])
                    if key in options:
                        values.append(options[key])
                    if values:
                        if not isinstance(values[0], str) or any(v != values[0] for v in values):
                            raise _LiveError(400, f"Invalid or conflicting {key}")
                        options[key] = values[0]
                language = options.get("language")
                if language is not None and not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,34}", language):
                    raise _LiveError(400, "Invalid audio language")
                if not sid:
                    result = live_manager.create(options)
                elif action == "cancel":
                    result = live_manager.cancel(sid, options.get("turn_id", turn_id))
                else:
                    frame = raw if binary else base64.b64decode(options.get("audio_b64", ""), validate=True)
                    client = _StreamCancel(self.connection)
                    result = live_manager.decode(sid, options.get("turn_id", turn_id), frame, language,
                                                 action == "commit", client)
                self._json(200, result)
            except _LiveError as exc:
                if client is not None and client.disconnected:
                    self.close_connection = True
                    return
                # A studio's _json adds its own Retry-After.
                self._json(exc.status, exc.body,
                           {"Retry-After": "1"} if exc.status == 503 and registry is None else None)
                if unread:
                    self._discard_upload()
            except (ValueError, TypeError, RecursionError):
                self._json(400, {"error": {"message": "Invalid live audio JSON, query or base64"}})

        def _video_generations(self) -> None:
            if not eff_video_model_dir and not eff_video_h3_model_dir:
                self._json(503, {"error": {"message": "video generation is not configured",
                                           "type": "service_unavailable"}})
                self._discard_upload()
                return
            if not _VIDEO_GENERATION_LOCK.acquire(blocking=False):
                self._json(429, {"error": {"message": "video generation is busy; retry later",
                                           "type": "rate_limit_error"}},
                           {"Retry-After": "1"})
                self._discard_upload()
                return
            tmp_tokens: str | None = None
            try:
                lengths = self.headers.get_all("Content-Length", [])
                length_str = lengths[0].strip() if len(lengths) == 1 else ""
                if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                        or not length_str.isascii() or not length_str.isdigit() or len(length_str) > 20):
                    self._json(400, {"error": {"message": "Expected a single ASCII-decimal Content-Length",
                                               "type": "invalid_request_error"}})
                    return
                length = int(length_str)
                if length <= 0 or length > _VIDEO_BODY_MAX_BYTES:
                    self._json(400, {"error": {"message": "Video request body must be 1 byte to 4 MiB",
                                               "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length)
                if len(raw) != length:
                    self._json(400, {"error": {"message": "Truncated request body", "type": "invalid_request_error"}})
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError, RecursionError):
                    self._json(400, {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}})
                    return
                if not isinstance(req, dict):
                    self._json(400, {"error": {"message": "Request body must be a JSON object",
                                               "type": "invalid_request_error"}})
                    return
                raw_model = req.get("model")
                mkey = raw_model.strip().lower() if isinstance(raw_model, str) else None
                if raw_model is not None and (not isinstance(raw_model, str) or mkey not in _VIDEO_MODEL_ALIASES):
                    self._json(400, {"error": {"message": f"unsupported video model: {raw_model!r}",
                                               "type": "invalid_request_error"}})
                    return
                req_is_h3 = mkey in ("minimax-h3", "minimax_h3", "h3-video")
                chosen_dir_str = eff_video_h3_model_dir if req_is_h3 else eff_video_model_dir
                if not chosen_dir_str:
                    self._json(503, {"error": {"message": "video generation is not configured for the requested model",
                                               "type": "service_unavailable"}})
                    return
                model_dir = Path(chosen_dir_str)
                try:
                    params = _validate_video_request(req, model_dir, eff_video_output_dir)
                except ValueError as exc:
                    self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
                except RecursionError:
                    self._json(400, {"error": {"message": "Request nesting too deep",
                                               "type": "invalid_request_error"}})
                    return

                is_h3 = params["model"] == "minimax-h3"
                bin_label = "arcane_minimax_h3" if is_h3 else "arcane_ltx25"
                binary = (_video_minimax_h3_binary_path(video_minimax_h3_binary, video_binary)
                          if is_h3 else _video_binary_path(video_binary))
                if binary is None:
                    self._json(503, {"error": {"message": f"{bin_label} binary is unavailable or not executable",
                                               "type": "service_unavailable"}})
                    return

                prefix = Path(params["out"])
                eff_video_output_dir.mkdir(parents=True, exist_ok=True)
                prefix.parent.mkdir(parents=True, exist_ok=True)
                if "tokens" in params:
                    fd, tmp_tokens = tempfile.mkstemp(prefix=".tokens-", suffix=".txt", dir=str(prefix.parent))
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(",".join(str(t) for t in params["tokens"]))
                    tokens_arg = tmp_tokens
                else:
                    tokens_arg = params["tokens_file"]

                json_path = str(prefix) + ".json"
                cmd_model_dir = eff_video_h3_model_dir if is_h3 else eff_video_model_dir
                cmd = [
                    binary,
                    "--model-dir", cmd_model_dir,
                    "--tokens-file", tokens_arg,
                    "--out", str(prefix),
                    "--json", json_path,
                ]
                if is_h3:
                    if eff_video_vae_dir:
                        cmd.extend(("--vae-dir", eff_video_vae_dir))
                    for flag in ("cards", "width", "height", "frames", "seed", "steps"):
                        if flag in params:
                            cmd.extend(("--" + flag, str(params[flag])))
                    for flag in ("duet", "vae_bf16", "no_256grf", "no_mp4"):
                        if params.get(flag):
                            cmd.append("--" + flag.replace("_", "-"))
                else:
                    for flag in ("devices", "width", "height", "frames", "fps", "seed"):
                        if flag in params:
                            cmd.extend(("--" + flag, str(params[flag])))
                    for flag in ("no_256grf", "no_audio_overlap", "no_mp4"):
                        if params.get(flag):
                            cmd.append("--" + flag.replace("_", "-"))

                # Redirect to an unnamed temp file: child output can never deadlock a pipe or grow host RAM
                # without bound, and only a bounded tail is read back for JSON receipt discovery.
                stdout_tail = ""
                with tempfile.TemporaryFile() as out_file:
                    try:
                        proc = subprocess.Popen(
                            cmd, shell=False, stdout=out_file, stderr=subprocess.STDOUT,
                            env=_video_child_env(binary), **_video_popen_kwargs(),
                        )
                    except OSError:
                        self._json(503, {"error": {"message": f"{bin_label} failed to start",
                                                   "type": "service_unavailable"}})
                        return
                    try:
                        rc = proc.wait(timeout=video_timeout)
                    except BaseException as exc:
                        _kill_video_process_group(proc)
                        with suppress(Exception):
                            proc.wait()
                        if isinstance(exc, subprocess.TimeoutExpired):
                            self._json(504, {"error": {"message": "video generation timed out",
                                                       "type": "server_error"}})
                            return
                        raise
                    with suppress(OSError, ValueError):
                        out_file.seek(0, os.SEEK_END)
                        out_file.seek(max(0, out_file.tell() - 256 * 1024))
                        stdout_tail = out_file.read().decode("utf-8", errors="replace")

                if rc != 0:
                    # Never echo child stdout/stderr here: it contains model, filesystem and internal paths.
                    self._json(500, {"error": {"message": f"{bin_label} exited with code {rc}",
                                               "type": "server_error"}})
                    return

                receipt: Any = None
                json_file = Path(json_path)
                try:
                    if json_file.is_file() and not json_file.is_symlink() and json_file.stat().st_size <= 64 * 1024 * 1024:
                        receipt = json.loads(json_file.read_text(encoding="utf-8"))
                except (OSError, ValueError, RecursionError):
                    receipt = None
                if receipt is None and stdout_tail:
                    for line in reversed(stdout_tail.splitlines()):
                        line = line.strip()
                        if line.startswith("{"):
                            try:
                                receipt = json.loads(line)
                                break
                            except ValueError:
                                pass

                output_root = eff_video_output_dir.resolve()
                media_files = _video_receipt_media_files(receipt, json_file, output_root)
                self._json(200, {
                    "id": "video-" + uuid.uuid4().hex[:16],
                    "model": params["model"],
                    "output_prefix": str(prefix),
                    "json_receipt": json_path,
                    "media_files": media_files,
                    "receipt": receipt,
                })
            finally:
                if tmp_tokens is not None:
                    with suppress(OSError):
                        os.unlink(tmp_tokens)
                _VIDEO_GENERATION_LOCK.release()

        def _translate_live(self) -> None:
            path = "/v1/translate/live"
            extra_hdrs: dict[str, str] = {}
            lease = None
            replica = None
            entry = None
            total_gen_n = 0
            stream_started = False
            fork_jobs: list[_ForkFanoutJob] = []
            counted_jobs: set[int] = set()
            client = getattr(self, "connection", None)
            # Non-streaming requests tolerate TCP half-close (#609); SSE start_stream() tightens this.
            cancel_ev = (_StreamCancel(client, getattr(self, "server", None), allow_half_close=True)
                         if isinstance(client, socket.socket) else threading.Event())

            def error_body(message: str, kind: str = "invalid_request_error") -> dict:
                return {"error": {"message": message, "type": kind}}

            def client_disconnected() -> bool:
                return bool(getattr(cancel_ev, "disconnected", False))

            def start_stream() -> None:
                nonlocal stream_started
                if stream_started:
                    return
                stream_started = True
                if isinstance(cancel_ev, _StreamCancel):
                    cancel_ev.allow_half_close = False
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                for name, value in extra_hdrs.items():
                    self.send_header(name, value)
                self.send_header("Connection", "close")
                try:
                    self.end_headers()
                except OSError as exc:
                    raise _ClientWriteError() from exc

            class _ClientWriteError(Exception):
                pass

            def write_sse(obj: dict) -> None:
                try:
                    self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                except OSError as exc:
                    raise _ClientWriteError() from exc

            def write_done() -> None:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError as exc:
                    raise _ClientWriteError() from exc

            def wait_fork_job(job: _ForkFanoutJob) -> None:
                nonlocal total_gen_n
                key = id(job)
                if key not in counted_jobs:
                    job.done.wait()
                    total_gen_n += getattr(job, "total_gen", 0)
                    counted_jobs.add(key)

            try:
                lengths = self.headers.get_all("Content-Length", [])
                value = lengths[0].strip(" \t") if len(lengths) == 1 else ""
                if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                        or not value.isascii() or not value.isdigit() or len(value) > 12):
                    raise ChatRequestError("Expected a single nonnegative ASCII Content-Length")
                length = int(value)
                if length > _TRANSLATE_BODY_MAX_BYTES:
                    raise ChatRequestError("Translation request body exceeds 4 MiB")
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ChatRequestError("Truncated request body")
                try:
                    req = json.loads(raw.decode("utf-8") or "{}")
                except (ValueError, UnicodeDecodeError, RecursionError) as exc:
                    raise ChatRequestError("Invalid JSON body") from exc
                if not isinstance(req, dict):
                    raise ChatRequestError("Request must be a JSON object")

                # Strict validation BEFORE registry.acquire / pool.acquire so bad requests never evict models.
                source_text = req.get("source_text")
                if not isinstance(source_text, str) or not source_text:
                    raise ChatRequestError("source_text must be a non-empty string")
                target_langs = req.get("target_langs")
                if (not isinstance(target_langs, list) or not 1 <= len(target_langs) <= 32
                        or any(not isinstance(x, str) or not x for x in target_langs)):
                    raise ChatRequestError("target_langs must be a list of 1..32 non-empty strings")
                if len(set(target_langs)) != len(target_langs):
                    raise ChatRequestError("target_langs must not contain duplicates")
                source_lang = req.get("source_lang")
                if source_lang is not None and not isinstance(source_lang, str):
                    raise ChatRequestError("source_lang must be a string")
                instructions = req.get("instructions")
                if instructions is not None and not isinstance(instructions, str):
                    raise ChatRequestError("instructions must be a string")
                prev_lines = req.get("prev_lines")
                if prev_lines is not None and (not isinstance(prev_lines, list)
                                               or any(not isinstance(x, str) for x in prev_lines)):
                    raise ChatRequestError("prev_lines must be a list of strings")
                max_tokens = req.get("max_tokens", 128)
                if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
                    raise ChatRequestError("max_tokens must be an integer between 1 and 4096")
                if "stream" in req and type(req["stream"]) is not bool:
                    raise ChatRequestError("stream must be a boolean")
                stream = req.get("stream", True)
                model_param = req.get("model")
                if model_param is not None and (not isinstance(model_param, str) or not model_param):
                    raise ChatRequestError("model must be a non-empty string")
                text_stops, extra_ids = _parse_stops(req)
                _sampling_command(req)  # Domain/finite validation even though translate runs greedy.
                non_greedy = _non_greedy_params(req)
                utf8_fields = [source_text, *target_langs, *text_stops]
                utf8_fields.extend(x for x in (source_lang, instructions, model_param) if x is not None)
                if prev_lines:
                    utf8_fields.extend(prev_lines)
                try:
                    for text in utf8_fields:
                        text.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise ChatRequestError("Request text and stop strings must be valid UTF-8 (no lone surrogates)") from exc
                if non_greedy:
                    issue = ("non-greedy sampling parameters ignored (live translate uses greedy wide slots): "
                             + ", ".join(non_greedy))
                    if strict_params:
                        raise UnsupportedInput(issue)
                    extra_hdrs["X-Arcane-Warning"] = issue

                head_parts: list[str] = []
                if instructions:
                    head_parts.append(instructions)
                if prev_lines:
                    head_parts.extend(prev_lines)
                src_label = f"Source ({source_lang}):" if source_lang else "Source:"
                head_parts.append(f'{src_label} "{source_text}"')
                prefix_text = "\n".join(head_parts) + "\n"
                suffix_texts = [f"\nTarget language: {lang}\nTranslation:" for lang in target_langs]

                checkpoint_eot_use = checkpoint_eot
                resolved_model_name = model_name
                tok_use = tok
                if registry is not None:
                    entry = registry.resolve(model_param)
                    extra_hdrs["X-Arcane-Model"] = entry.spec.id
                    extra_hdrs["X-Arcane-Lane"] = "translation"
                    if entry.spec.kind != "llm":
                        self._json(501, self._studio_error_body(
                            path, f"model {entry.spec.id!r} is a {entry.spec.kind} model and cannot generate text",
                            "invalid_request_error", "unsupported_model_kind"), extra_hdrs)
                        return
                    lease = self._studio_load(
                        entry.spec, stream,
                        lambda cancel: registry.acquire(entry.spec.id, lane="translation", cancel_event=cancel))
                    entry, replica = lease
                    binding = studio_binding(entry, replica)
                    tok_use = binding[2]
                    resolved_model_name = binding[3]
                    checkpoint_eot_use = binding[8]
                else:
                    replica = pool.acquire()
                eng = replica.engine
                extra_hdrs["X-Arcane-Replica"] = str(getattr(replica, "index", 0))

                # User text is data, never special-token syntax.
                pieces = [(prefix_text, False)] + [(s, False) for s in suffix_texts]
                encode_many = getattr(tok_use, "encode_many", None)
                rows = None
                if callable(encode_many):
                    try:
                        rows = encode_many(pieces, worker=eng)
                    except TypeError:
                        rows = encode_many(pieces)
                if rows is None:
                    rows = []
                    for text, ps in pieces:
                        enc = tok_use.encode
                        try:
                            rows.append(enc(text, parse_special=ps, worker=eng))
                        except TypeError:
                            try:
                                rows.append(enc(text, parse_special=ps))
                            except TypeError:
                                rows.append(enc(text))
                if len(rows) != len(pieces):
                    raise WorkerError(f"Tokenizer returned {len(rows)} rows for {len(pieces)} segments")
                prefix_ids = list(rows[0])
                suf_ids = [list(r) for r in rows[1:]]
                if not prefix_ids or any(not s for s in suf_ids):
                    raise ChatRequestError("Tokenized translation prefix or suffix is empty")

                stop_ids = list(extra_ids)
                if getattr(eng, "eos_id", -1) >= 0:
                    stop_ids.append(eng.eos_id)
                eot = getattr(eng, "eot_id", -1)
                if eot < 0:
                    eot = checkpoint_eot_use if checkpoint_eot_use is not None else -1
                if eot >= 0:
                    stop_ids.append(eot)
                max_ctx = getattr(eng, "ctx", 0) or 0
                if max_ctx and any(len(prefix_ids) + len(s) >= max_ctx for s in suf_ids):
                    raise ContextLengthExceeded("Translation prompt exceeds this replica's context length")

                scheduler = getattr(replica, "scheduler", None)
                max_slots = (getattr(eng, "max_slots", None)
                             or getattr(scheduler, "max_slots", None)
                             or getattr(eng, "slots", 1) or 1)
                slots = max(1, int(max_slots))
                use_fork = (
                    bool(getattr(eng, "supports_fork_kv", False))
                    and slots >= 2
                    and scheduler is not None
                    and callable(getattr(scheduler, "submit_fork_fanout", None))
                )
                mode = "fork_kv" if use_fork else "fallback"
                usage_prompt = 0
                collected: dict[str, list[str]] = {lang: [] for lang in target_langs}
                finish_reasons: dict[str, str] = {}

                def emit_ev(ev: dict) -> None:
                    lang = ev.get("lang")
                    delta = ev.get("delta") or ""
                    done_flag = bool(ev.get("done"))
                    reason = ev.get("finish_reason")
                    if lang in collected:
                        if delta:
                            collected[lang].append(delta)
                        if done_flag:
                            finish_reasons[lang] = reason or "stop"
                    if stream:
                        start_stream()
                        write_sse({"lang": lang, "delta": delta, "done": done_flag, "finish_reason": reason})

                if use_fork:
                    for start in range(0, len(target_langs), slots):
                        if cancel_ev.is_set():
                            break
                        end = min(len(target_langs), start + slots)
                        job = _ForkFanoutJob(
                            prefix_ids=prefix_ids,
                            suffix_ids=suf_ids[start:end],
                            langs=target_langs[start:end],
                            max_tokens=max_tokens,
                            stop_ids=set(stop_ids),
                            stop_strings=list(text_stops),
                            piece_bytes=tok_use.piece_bytes,
                            cancel_event=cancel_ev,
                            max_ctx=max_ctx,
                            stop_check=(cancel_ev.is_closing if isinstance(cancel_ev, _StreamCancel) else None),
                        )
                        scheduler.submit_fork_fanout(job)
                        fork_jobs.append(job)
                        usage_prompt += len(prefix_ids) + sum(len(s) for s in suf_ids[start:end])
                        completed = False

                        def process_fork_ev(ev: Any) -> bool:
                            if ev is None:
                                return True
                            if ev.get("error") is not None:
                                raise ev["error"]
                            emit_ev(ev)
                            return False

                        try:
                            while True:
                                if isinstance(cancel_ev, _StreamCancel):
                                    cancel_ev.poll_client()
                                if cancel_ev.is_set() or job.cancelled:
                                    break
                                try:
                                    ev = job.out_queue.get(timeout=0.05)
                                except queue.Empty:
                                    if not job.done.is_set():
                                        continue
                                    # job.done is set after the producer's final puts; drain
                                    # anything that raced with our timed-out get.
                                    while True:
                                        try:
                                            ev = job.out_queue.get_nowait()
                                        except queue.Empty:
                                            break
                                        if process_fork_ev(ev):
                                            break
                                    completed = True
                                    break
                                if process_fork_ev(ev):
                                    completed = True
                                    break
                        finally:
                            if not completed:
                                cancel_ev.set()
                            wait_fork_job(job)
                        if job.cancelled:
                            break
                else:
                    for i, lang in enumerate(target_langs):
                        if cancel_ev.is_set():
                            break
                        matcher = _StopStrings(text_stops) if text_stops else None
                        dec = Utf8StreamDecoder()
                        lang_cancel = threading.Event()
                        linked_cancel = _LinkedCancel(lang_cancel, cancel_ev)
                        matched_stop = False
                        consumed = 0
                        prompt_ids = prefix_ids + suf_ids[i]
                        worker_ctx = int(getattr(eng, "ctx", 0) or 0)
                        lang_max_new = max_tokens
                        if worker_ctx > 0:
                            try:
                                room = _generation_room(eng, len(prompt_ids), wide=True)
                            except ContextLengthExceeded:
                                room = 0
                            if room is not None:
                                lang_max_new = min(lang_max_new, room)

                        def on_tok(tid: int) -> None:
                            nonlocal matched_stop, consumed
                            if (matched_stop or (matcher is not None and matcher.matched)
                                    or cancel_ev.is_set()):
                                lang_cancel.set()
                                return
                            if isinstance(cancel_ev, _StreamCancel) and consumed % 16 == 0:
                                cancel_ev.poll_client()
                            if cancel_ev.is_set():
                                lang_cancel.set()
                                return
                            piece = tok_use.piece_bytes(tid)
                            visible = matcher.push(piece) if matcher is not None else piece
                            consumed += 1
                            delta = dec.push(visible)
                            if delta:
                                emit_ev({"lang": lang, "delta": delta,
                                         "done": False, "finish_reason": None})
                            if matcher is not None and matcher.matched:
                                matched_stop = True
                                lang_cancel.set()

                        usage_prompt += len(prompt_ids)
                        reason = "length"
                        try:
                            if lang_max_new > 0:
                                _count, reason = replica.generate_with_reason(
                                    prompt_ids, lang_max_new, stop_ids, on_tok,
                                    cancel_event=linked_cancel,
                                )
                        except concurrent.futures.CancelledError:
                            if not matched_stop:
                                raise
                            reason = "stop"
                        finally:
                            total_gen_n += consumed
                        if cancel_ev.is_set() and not matched_stop:
                            raise concurrent.futures.CancelledError()
                        tail_b = (matcher.pending if (matcher is not None and not matcher.matched) else b"")
                        tail_txt = dec.push(tail_b) + dec.flush()
                        if tail_txt:
                            emit_ev({"lang": lang, "delta": tail_txt, "done": False, "finish_reason": None})
                        if matched_stop or (matcher is not None and matcher.matched):
                            reason = "stop"
                        emit_ev({"lang": lang, "delta": "", "done": True,
                                 "finish_reason": reason if reason in ("stop", "length") else "stop"})

                fanout_cancelled = any(j.cancelled for j in fork_jobs)
                if stream:
                    if cancel_ev.is_set() or fanout_cancelled or client_disconnected():
                        self.close_connection = True
                        return
                    start_stream()
                    write_done()
                else:
                    if cancel_ev.is_set() or fanout_cancelled or client_disconnected():
                        self.close_connection = True
                        return
                    self._json(200, {
                        "model": resolved_model_name,
                        "translations": {
                            lang: {"text": "".join(collected[lang]),
                                   "finish_reason": finish_reasons.get(lang, "stop")}
                            for lang in target_langs
                        },
                        "mode": mode,
                        "usage": {"prompt_tokens": usage_prompt, "completion_tokens": total_gen_n},
                    }, extra_hdrs)
            except concurrent.futures.CancelledError:
                cancel_ev.set()
                self.close_connection = True
            except _ClientWriteError:
                # Write-side failure means the peer is gone; never answer an error with another frame.
                cancel_ev.set()
                self.close_connection = True
            except ChatRequestError as exc:
                body = error_body(str(exc))
                if isinstance(exc, ContextLengthExceeded):
                    body["error"]["code"] = "context_length_exceeded"
                elif isinstance(exc, UnsupportedInput):
                    body["error"]["code"] = "unsupported_input"
                if not stream_started:
                    if not client_disconnected():
                        self._json(400, body, extra_hdrs)
                    else:
                        self.close_connection = True
                    return
                if not client_disconnected():
                    try:
                        write_sse(body)
                        write_done()
                    except _ClientWriteError:
                        pass
                self.close_connection = True
            except Exception as exc:
                if not stream_started and not client_disconnected():
                    if self._studio_error(exc, path, extra_hdrs):
                        return
                status = (503 if isinstance(exc, WorkerUnavailable) else 502) if isinstance(exc, WorkerError) else 500
                body = error_body(str(exc), "server_error")
                if not stream_started:
                    if not client_disconnected():
                        self._json(status, body, extra_hdrs)
                    else:
                        self.close_connection = True
                    return
                if not client_disconnected():
                    try:
                        write_sse(body)
                        write_done()
                    except _ClientWriteError:
                        pass
                self.close_connection = True
            finally:
                cancel_ev.set()
                for pending_job in fork_jobs:
                    wait_fork_job(pending_job)
                if lease is not None and registry is not None:
                    registry.release(entry, replica, gen_tokens=total_gen_n, handle=lease.handle)
                elif replica is not None:
                    pool.release(replica, gen_tokens=total_gen_n)

        def _post(self, path: str) -> None:
            if path == "/v1/translate/live":
                return self._translate_live()
            if path == _LIVE_PATH or path.startswith(_LIVE_PATH + "/"):
                return self._live_request(path)
            clock = _GenerationClock(time.perf_counter_ns())
            (pool, primary_eng, tok, model_name, card_groups, chat_template, active_framing, active_dialect,
             checkpoint_eot) = default_binding
            entry, lane, lease = None, "", None  # Studio only: the routed model, its priority lane and reservation.
            route_hdrs: dict[str, str] = {}
            ollama = path in ("/api/chat", "/api/show", "/api/generate")
            ollama_generate = path == "/api/generate"
            anthropic = path == "/v1/messages"
            responses = path == "/v1/responses"
            transcription = path in ("/v1/audio/transcriptions", "/audio/transcriptions")
            speech = path in ("/v1/audio/speech", "/audio/speech")
            checkpoint = path == "/v1/sessions/checkpoints"
            if not (ollama or anthropic or responses or transcription or speech or checkpoint
                    or path in ("/v1/chat/completions", "/v1/completions")):
                self._json(404, {"error": {"message": "Unsupported endpoint"}})
                return
            if voice_server and speech and not tts_helper:
                return self._voice_proxy("/v1/audio/speech", _TTS_BODY_BYTES)
            if voice_server and transcription and not audio_helper:
                return self._voice_proxy("/v1/audio/transcriptions", _VOICE_TRANSCRIPTION_BODY_BYTES)

            def error_body(message: str, kind: str = "invalid_request_error") -> dict:
                if anthropic:
                    return {"type": "error", "error": {"type": kind, "message": message}}
                return {"error": message if ollama else {"message": message, "type": kind}}

            def ollama_event(*args, **kwargs) -> dict:
                event = _ollama_event(*args, **kwargs)
                return _ollama_generate_event(event) if ollama_generate else event

            def require_json_schema(engine: Any) -> None:
                if not getattr(engine, "supports_json_schema", False):
                    field = ("format" if ollama else "output_config.format" if anthropic
                             else "text.format" if responses else "response_format")
                    raise UnsupportedInput(f"{field} is not supported by this model or engine "
                                           "(JSON constrained decoding requires json_schema=1)")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length < 0:
                    raise ChatRequestError("Content-Length must be nonnegative")
                if speech:
                    if not tts_helper:
                        raise UnsupportedInput(_tts_unavailable_hint(primary_eng))
                    if length > _TTS_BODY_BYTES:
                        self._json(413, error_body("Speech request exceeds 512 KiB"))
                        return
                    raw = self.rfile.read(length)
                    req = json.loads(raw.decode("utf-8"))
                    if not isinstance(req, dict):
                        raise ChatRequestError("Speech request must be a JSON object")
                    try:
                        self._speech(req, raw)
                    except (OSError, RuntimeError, http.client.HTTPException) as exc:
                        self._json(502, error_body(f"TTS helper unavailable: {exc}", "server_error"))
                    return
                if transcription:
                    if length > _TRANSCRIPTION_BODY_BYTES:
                        self._json(413, error_body("Transcription upload exceeds 64 MiB"))
                        return
                    if not audio_helper:
                        raise UnsupportedInput(_audio_transcription_unavailable_hint(primary_eng))
                    data, fmt, response_format = _transcription_upload(
                        self.rfile.read(length), self.headers.get("Content-Type", ""))
                    try:
                        text = audio_helper.transcribe(data, fmt)
                    except (_AudioHelperUpstreamError, OSError, RuntimeError) as exc:
                        self._json(502, error_body(f"Audio helper unavailable: {exc}", "server_error"))
                        return
                    if response_format == "text":
                        self._send_body(200, text.encode("utf-8"), "text/plain; charset=utf-8")
                    elif response_format == "verbose_json":
                        self._json(200, {"text": text, "task": "transcribe"})
                    else:
                        self._json(200, {"text": text})
                    return
                raw = self.rfile.read(length)
                if admission and path in _GENERATION_PATHS and len(raw) != length:
                    # An early EOF can leave a valid JSON prefix, even an empty
                    # prompt. Release admission without launching abandoned work.
                    raise ChatRequestError("Truncated request body")
                req = json.loads(raw.decode("utf-8") or "{}")
                del raw
                if not isinstance(req, dict):
                    raise ChatRequestError("Request must be a JSON object")
                if checkpoint:
                    self._checkpoint(req)
                    return
                if registry is not None:  # Before the session ID, so that its errors carry the routing headers.
                    routed = self._studio_route(path, req, route_hdrs)
                    if routed is None:
                        return
                    entry, lane = routed
                    model_name = entry.spec.id
                session_id = _extract_request_session_id(self.headers, req)
                if registry is None and ollama:
                    requested = req.get("model", req.get("name", model_name))
                    if not isinstance(requested, str) or requested.removesuffix(":latest") != model_name.removesuffix(":latest"):
                        self._json(404, {"error": f"model '{requested}' not found"})
                        return
                    if path == "/api/show":
                        caps = ["completion"]
                        if active_dialect not in ("none", "off"):
                            caps.append("tools")
                        if pool.health_summary()["capabilities"]["vision"] or vision_helper is not None:
                            caps.append("vision")
                        parameters = f"num_ctx {primary_eng.ctx}"
                        model_info: dict[str, Any] = {"general.architecture": primary_eng.arch}
                        if native_ctx_len is not None:
                            model_info[f"{primary_eng.arch}.context_length"] = native_ctx_len
                        self._json(200, {"modelfile": f"FROM {model_name}\nPARAMETER {parameters}",
                                         "parameters": parameters, "template": chat_template,
                                         "details": tag_details,
                                         "model_info": model_info,
                                         "modified_at": modified_at.isoformat().replace("+00:00", "Z"),
                                         "capabilities": caps})
                        return
                body = req
                responses_meta: dict[str, Any] = {}
                if ollama:
                    keep_alive = req.get("keep_alive")
                    req = _ollama_generate_request(req) if ollama_generate else _ollama_chat_request(req)
                elif anthropic:
                    req = _anthropic_chat_request(req)
                elif responses:
                    req, responses_meta = _responses_chat_request(req)
                else:
                    if "n" in req and (type(req["n"]) is not int or req["n"] != 1):
                        raise ChatRequestError("Only n=1 is supported")
                    req["stream"] = _parse_strict_bool(req.get("stream", False), "stream")
                json_cmd = _parse_structured_output(req, ollama, anthropic)
                if json_cmd is not None:
                    if registry is None:
                        require_json_schema(primary_eng)
                    _check_json_thinking(body)
                    if "stop_token_ids" in body:
                        req["stop_token_ids"] = body["stop_token_ids"]
                    elif ollama and "stop_token_ids" in body.get("options", {}):
                        req["stop_token_ids"] = body["options"]["stop_token_ids"]
                limit_field = "max_completion_tokens" if req.get("max_completion_tokens") is not None else "max_tokens"
                # Omitted or null limits mean generate until EOS or context room (#631), not 512.
                max_tokens = _MAX_GENERATION_TOKENS if req.get(limit_field) is None else req[limit_field]
                if not ollama and (type(max_tokens) is not int or not 0 <= max_tokens <= _MAX_GENERATION_TOKENS):
                    raise ChatRequestError(f"{limit_field} must be an integer between 0 and {_MAX_GENERATION_TOKENS}")
                req_max_slice_nums = _request_max_slice_nums(req, default=default_max_slice_nums)
                if registry is not None:
                    # Reject whatever does not depend on the model now. Loading it can evict a healthy one.
                    chat = req.get("messages", []) if path != "/v1/completions" else []
                    if not isinstance(chat, list) or any(not isinstance(m, dict) for m in chat):
                        raise ChatRequestError("messages must be a list of message objects")
                    if path != "/v1/completions":
                        _precheck_tools(req, chat)
                    _parse_stops(req)
                    _sampling_command(req)
            except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                error = error_body(str(exc))
                if isinstance(exc, UnsupportedInput) and not (ollama or anthropic):
                    error["error"]["code"] = "unsupported_input"
                self._json(400, error, route_hdrs)
                return
            stream = req["stream"]
            stream_opts = req.get("stream_options")
            include_usage = isinstance(stream_opts, dict) and bool(stream_opts.get("include_usage", False))
            req_id = self.headers.get("X-Request-Id")
            extra_hdrs = {"X-Request-Id": req_id} if req_id else {}
            extra_hdrs.update(route_hdrs)

            if ollama and not req["messages"]:
                # Arcane's workers live for the server's lifetime. Acknowledge Ollama
                # load/unload probes without acquiring a replica or generating a turn.
                unload = re.fullmatch(r"0+(?:\.0+)?(?:ns|us|µs|ms|s|m|h)?", str(keep_alive).strip())
                if entry is not None and not unload:
                    # Studio residency follows the config: "load" really loads, "unload" is only acknowledged.
                    try:
                        self._studio_load(entry.spec, stream, lambda cancel: registry.ensure_loaded(
                            entry, retry_failed=False, cancel_event=cancel))
                    except Exception as exc:
                        if not self._studio_error(exc, path, extra_hdrs):
                            raise
                        return
                event = ollama_event(model_name, {}, "unload" if unload else "load",
                                     {"prompt_tokens": 0, "completion_tokens": 0})
                if stream:
                    self._send_body(200, (json.dumps(event) + "\n").encode(), "application/x-ndjson", extra_hdrs)
                else:
                    self._json(200, event, extra_hdrs)
                return

            replica = None
            gen_n = 0
            cid = None
            prompt_count = None
            requested_output = None
            phase = "prepare"
            image_request = ExitStack()

            def log_request_failure(exc: Exception) -> str:
                # Do not log prompts, request headers, token IDs, or raw exception text.
                trace_id = cid or f"req-{uuid.uuid4().hex[:12]}"
                api = "ollama" if ollama else "anthropic" if anthropic else "responses" if responses else "openai"
                replica_index = replica.index if replica is not None else None
                elapsed_ms = (time.perf_counter_ns() - clock.request_start) // 1_000_000
                print(f"[universal_server] ERROR request_failure id={trace_id} api={api} stream={int(stream)} "
                      f"phase={phase} replica={replica_index} prompt_tokens={prompt_count} "
                      f"max_tokens={requested_output} ctx={getattr(replica.engine, 'ctx', None) if replica else None} "
                      f"elapsed_ms={elapsed_ms} error={type(exc).__name__}",
                      file=sys.stderr, flush=True)
                return trace_id

            try:
                if entry is not None:
                    phase = "queue"
                    lease = self._studio_load(entry.spec, stream, lambda cancel: registry.acquire(
                        entry.spec.id, lane=lane, cancel_event=cancel))
                    entry, replica = lease
                    phase = "prepare"
                    (pool, primary_eng, tok, model_name, card_groups, chat_template, active_framing, active_dialect,
                     checkpoint_eot) = studio_binding(entry, replica)
                    if json_cmd is not None:
                        require_json_schema(primary_eng)
                is_chat = ollama or anthropic or responses or path == "/v1/chat/completions"
                framing = active_framing if is_chat else None
                images: dict[str, Any] = {}
                image_max_slices: dict[str, int] = {}
                if is_chat:
                    messages = req.get("messages", [])
                    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
                        raise ChatRequestError("messages must be a list of message objects")
                    muse_segments = primary_eng.arch == "muse-glimmer" and _needs_muse_segments(req, messages)
                    # All replicas serve the same model and template. Validate tool
                    # history before counting this request against a replica.
                    tool_prompt = ToolPrompt(active_dialect, chat_template)
                    messages = tool_prompt.prepare(req, messages, arch=primary_eng.arch,
                                                   native=bool(getattr(primary_eng, "native_text_chat", "")))
                    # Audio transcription, image fetch/decode/resize and helper OCR all run here: before any GPU
                    # image lock is held and, except in a studio, before a replica is counted.
                    messages = _transcribe_chat_audio(messages, audio_helper)
                    messages, image_urls = _mark_chat_images(
                        messages, primary_eng, vision_helper,
                        audio_helper=audio_helper, video_audio=video_audio,
                        default_max_slice_nums=req_max_slice_nums,
                    )
                    image_max_slices = {
                        marker: parse_max_slice_nums(getattr(src, "max_slice_nums", None), default=req_max_slice_nums)
                        for marker, src in image_urls.items()
                        if not isinstance(src, _VideoSource)
                    }
                    images = _decode_images(image_urls)
                    if images and not _vision_enabled(primary_eng):
                        messages = vision_helper.splice(messages, image_urls, images)
                        images = {}
                        image_max_slices = {}

                def add_warning(issue: str) -> None:
                    prior = extra_hdrs.get("X-Arcane-Warning")
                    if prior and issue in prior:
                        return
                    extra_hdrs["X-Arcane-Warning"] = f"{prior}; {issue}" if prior else issue

                def validate_sampling(target: ReplicaWorker) -> bytes | None:
                    target_eng = target.engine
                    result: bytes | None = None
                    if (getattr(target_eng, "supports_sampling", False)
                            or getattr(target_eng, "supports_wide_sampling", False)):
                        result = _sampling_command(req)
                        unsupported = [p for p in _non_greedy_params(req)
                                       if p in ("presence_penalty", "frequency_penalty")]
                        if unsupported:
                            issue = "unsupported sampling parameters: " + ", ".join(unsupported)
                            if strict_params:
                                raise UnsupportedInput(issue)
                            add_warning(issue)
                    else:
                        unsupported = _non_greedy_params(req)
                        if unsupported:
                            names = ", ".join(unsupported)
                            if strict_params:
                                raise UnsupportedInput(
                                    f"This engine build does not support non-greedy sampling (sampling=0): {names}"
                                )
                            add_warning(
                                f"non-greedy sampling parameters ignored (engine sampling=0): {names}"
                            )
                    excl_err = _exclusive_f_rejection_reason(
                        target_eng,
                        target.scheduler,
                        has_sampling=result is not None,
                        has_json=json_cmd is not None,
                        has_images=is_chat and bool(images),
                    )
                    if excl_err is not None:
                        raise UnsupportedInput(excl_err)
                    if (result is not None and not getattr(target_eng, "supports_sampling", False)
                            and (json_cmd is not None or bool(images) or target.scheduler is None)):
                        # WS configures wide slots only; exclusive F/G (JSON/grammar, images, single-slot) skips S.
                        if strict_params:
                            raise UnsupportedInput(
                                "This request requires single-sequence F/G decoding, which does not support "
                                "non-greedy sampling on a wide-sampling-only engine (wide_sampling=1, sampling=0)"
                            )
                        add_warning("non-greedy sampling parameters ignored on exclusive F/G path "
                                    "(engine wide_sampling=1, sampling=0)")
                        result = None
                    return result

                affinity_key = (
                    _extract_dp_affinity_key(self.headers, req, is_chat=is_chat, framing=framing)
                    if len(card_groups) > 1
                    else None
                )
                if registry is None:
                    replica = pool.acquire(affinity_key=affinity_key) if affinity_key is not None else pool.acquire()
                eng = replica.engine
                sampling = validate_sampling(replica)
                tool_parser = None
                # Constrained output is literal JSON. Even a complete tool call or
                # reasoning delimiter inside a string is ordinary answer content.
                inkling_chat = is_chat and eng.arch in INKLING2_ARCHS and json_cmd is None
                muse_chat = is_chat and eng.arch == "muse-glimmer" and json_cmd is None
                gemma4_chat = is_chat and (eng.arch == "gemma4" or active_dialect == "gemma4") and json_cmd is None
                nemochonk_chat = is_chat and eng.arch == "nemochonk" and json_cmd is None
                nc_suppress = False
                started_in_think = False
                native_stops: list[int] = []
                native_chat = getattr(eng, "native_text_chat", "")
                # Reject malformed stops before a native tokenizer would have
                # to wait for the shared engine pipe.
                text_stops, extra_ids = _parse_stops(req)
                matcher = _StopStrings(text_stops)
                registered_pics: list[Any] = []
                if is_chat:
                    if tool_prompt.call_tools and json_cmd is None:
                        strict_req_hdr = (self.headers.get("X-Arcane-Strict-Tool-Calls") or "").strip().lower()
                        strict_req = (
                            req.get("strict_tool_call_required") is True
                            or strict_req_hdr in ("1", "true", "yes")
                            or os.environ.get("ARCANE_STRICT_TOOL_CALL_REQUIRED") == "1"
                        )
                        tool_parser = ToolCallParser(active_dialect, chat_template, tool_prompt.call_tools,
                                                     parallel_tool_calls=req.get("parallel_tool_calls") is not False,
                                                     strict_required=strict_req)
                    if muse_segments:
                        native_chat = ""
                    if images:
                        if (any(ms != MINICPMO_DEFAULT_MAX_SLICE_NUMS for ms in image_max_slices.values())
                                and not _worker_supports_max_slice_nums(eng)):
                            raise UnsupportedInput(
                                "Per-request max_slice_nums < 9 requires a worker with max_slice_nums=1 capability "
                                "(never silently drop slices)"
                            )
                        image_request.enter_context(replica.image_lock)
                    if eng.arch in LFM_NATIVE_ARCHS and not native_chat:
                        family = "LFM3" if eng.arch == "lfm3" else "LFM2"
                        raise UnsupportedInput(f"{family} chat requires an Arcane bundle with native {family} chat encoding")
                    if native_chat:
                        opens_think = native_chat == "lfm2" and lfm2_template_opens_think(chat_template or "")
                        if json_cmd is None:
                            started_in_think = _resolve_thinking(native_chat, req, model_name, default=opens_think)
                        cpu_helper = getattr(tok, "cpu_helper", None)
                        chat_options = {"helper": cpu_helper} if cpu_helper is not None else {}
                        if native_chat == "muse-glimmer":
                            chat_options["effort"] = _resolve_reasoning_effort(req, muse=True)
                        prompt_ids, native_stops = eng.encode_native_text_chat(messages, started_in_think, **chat_options)
                        if opens_think and not started_in_think:
                            # LFM2.5 appends <think> even with TC 0. Close it in the prompt whenever
                            # thinking is disabled (reasoning_effort="none", enable_thinking=False,
                            # -chat, or constrained JSON) so the first generated token starts the answer.
                            prompt_ids += encode_chat_segments(tok, [("</think>", True), ("\n", False)], worker=eng)
                        if tool_prompt.markers:
                            prompt_ids = _splice_native_markers(
                                tok, prompt_ids, eng, tool_prompt.markers,
                                lambda marker: encode_chat_segments(tok, [(marker, True)], worker=eng))
                        if images:
                            def _resolve_native_img(pair: tuple[str, Any]) -> list[int]:
                                pic = _register_image_with_slices(
                                    eng, pair[1], image_max_slices.get(pair[0], req_max_slice_nums)
                                )
                                registered_pics.append(pic)
                                return _wrap_vision_ids(tok, eng, pic, framing=framing)

                            prompt_ids = _splice_native_markers(
                                tok, prompt_ids, eng,
                                {marker: (marker, image) for marker, image in images.items()},
                                _resolve_native_img,
                            )
                        stop_strs = []
                    elif eng.arch == "muse-glimmer":
                        segs = _format_muse_segments(
                            messages, tools=tool_prompt.muse_tools,
                            tool_choice=req.get("tool_choice") if active_dialect == "muse_atem" else None,
                            effort=_resolve_reasoning_effort(req, muse=True))
                        stop_strs = ["<|eot|>", "<|end_of_text|>"]
                    elif eng.arch in INKLING2_ARCHS:
                        segs, stop_strs, started_in_think = _format_inkling2_segments(
                            messages, 0.0 if json_cmd is not None else _resolve_inkling_effort(req),
                            tools=tool_prompt.inkling_tools,
                            tool_dialect=active_dialect,
                        )
                    elif eng.arch == "deepseek41":
                        # Constrained output starts the answer at once: the template's chat mode (</think>).
                        thinking, budget, drop = ((False, DEEPSEEK41_EFFORT_MAP["high"], True) if json_cmd is not None
                                                  else _resolve_deepseek41_thinking(req))
                        segs, stop_strs, started_in_think = _format_deepseek41_segments(
                            messages, thinking=thinking, budget=budget, drop_thinking=drop,
                            tools=tool_prompt.dsml_tools, has_tools=bool(req.get("tools")),
                        )
                    elif eng.arch == "qwen4exp":
                        effort = "off" if json_cmd is not None else _resolve_reasoning_effort(req)
                        segs, stop_strs, started_in_think = format_chat_segments(
                            eng.arch, messages, model_name, enable_thinking=(effort != "off"),
                            reasoning_effort=effort, preserve_thinking=_resolve_preserve_thinking(req),
                        )
                    elif eng.arch == "nemochonk":
                        nc_mode, nc_effort, nc_suppress = _resolve_nemochonk_thinking(req, json_cmd)
                        segs, stop_strs, started_in_think = format_chat_segments(
                            eng.arch, messages, model_name, enable_thinking=(nc_mode == "open"),
                            reasoning_effort=nc_effort, mistral_tools=tool_prompt.mistral_tools,
                            nemochonk_think_mode=nc_mode, nemochonk_json_schema=_nemochonk_json_schema(json_cmd),
                        )
                    else:
                        enable_thinking = json_cmd is None and _resolve_thinking(eng.arch, req, model_name)
                        segs, stop_strs, started_in_think = format_chat_segments(
                            eng.arch, messages, model_name, enable_thinking=enable_thinking,
                            qwen35_chat_framing=qwen35_chat_framing,
                        )
                        if (eng.arch == "qwen3"
                                and segs[-2:] == [("<|im_start|>", True), ("assistant\n", False)]
                                and _qwen3_hybrid_no_think_template(chat_template or "")
                                and (json_cmd is not None or not _resolve_thinking("qwen35", req, model_name, default=True))):
                            segs.extend([("<think>", True), ("\n\n", False), ("</think>", True), ("\n\n", False)])
                    if not native_chat:
                        segs = tool_prompt.segments(segs)
                        prompt_ids = (
                            _encode_image_segments(
                                tok, segs, eng, images, framing=framing,
                                max_slice_nums=req_max_slice_nums, image_max_slices=image_max_slices,
                                registered_out=registered_pics,
                            )
                            if images
                            else encode_chat_segments(tok, segs, worker=eng, framing=framing)
                        )
                else:
                    prompt_str = str(req.get("prompt") or "")
                    if isinstance(tok, NativeEngineTokenizer):
                        prompt_ids = tok.encode(prompt_str, parse_special=True, worker=eng)
                    else:
                        prompt_ids = tok.encode(prompt_str, parse_special=True)
                    if eng.arch == "muse-glimmer":
                        prompt_ids.insert(0, 200000)  # The E pipe encodes fragments without BOS.
                        stop_strs = ["<|eot|>", "<|end_of_text|>"]
                    elif eng.arch.startswith("qwen") or (json_cmd is not None and native_chat):
                        stop_strs = ["<|im_end|>", "<|endoftext|>"]
                    elif json_cmd is not None:
                        # Raw completions have no chat prompt to supply end-of-turn IDs.
                        _, stop_strs, _ = format_chat_segments(eng.arch, [], model_name)
                    else:
                        stop_strs = []

                # E/TC may need an idle engine before we know the tokens. Only
                # text can move after encoding. Picture IDs belong to one worker.
                affinity = len(card_groups) > 1 and not images
                if affinity and prompt_ids:
                    if affinity_key is not None:
                        replica = pool.acquire(prompt_ids, current=replica, framing=framing, affinity_key=affinity_key)
                    else:
                        replica = pool.acquire(prompt_ids, current=replica, framing=framing)
                    eng = replica.engine
                    # Prefix affinity can move sampling onto a replica that cannot serve it.
                    sampling = validate_sampling(replica)
                if json_cmd is not None and not getattr(eng, "supports_json_schema", False):
                    raise UnsupportedInput("JSON constrained decoding is not supported by this replica (json_schema=0)")
                extra_hdrs["X-Arcane-Replica"] = str(replica.index)
                vision_meta_obj, vision_hdrs = _build_http_vision_telemetry(registered_pics)
                if vision_hdrs:
                    extra_hdrs.update(vision_hdrs)
                checkpoint_session = (session_id and replica.scheduler is None and eng.slots == 1
                                      and getattr(eng, "supports_prefix_ckpt", False))
                if session_id:
                    extra_hdrs["X-Arcane-Session"] = session_id
                    extra_hdrs["X-Arcane-Prefix-Restored"] = "0"
                    if checkpoint_session and json_cmd is not None:
                        raise ChatRequestError("Prefix checkpoints require unconstrained output")

                # Budget the final, expanded prompt on the actual destination
                # before committing headers for any of the five generation APIs.
                prompt_count = len(prompt_ids)
                requested_output = max_tokens
                room = _generation_room(eng, prompt_count, wide=replica.scheduler is not None)
                if ollama and max_tokens == -1:
                    max_tokens = min(_MAX_GENERATION_TOKENS, max(0, eng.ctx - prompt_count))
                if room is not None:
                    max_tokens = min(max_tokens, room)

                stop_ids = [*extra_ids, *native_stops]
                if eng.eos_id >= 0:
                    stop_ids.append(eng.eos_id)
                if json_cmd is not None:
                    eot_id = getattr(eng, "eot_id", -1)
                    if eot_id < 0:
                        eot_id = checkpoint_eot
                    if eot_id >= 0:
                        stop_ids.append(eot_id)
                    if eng.arch in INKLING2_ARCHS:
                        stop_strs.append("<|endoftext|>")
                    stop_ids = list(dict.fromkeys(stop_ids))
                for ss in stop_strs:
                    if isinstance(tok, NativeEngineTokenizer):
                        enc = tok.encode(ss, parse_special=True, worker=eng, framing=framing)
                    else:
                        enc = tok.encode(ss, parse_special=True)
                    if len(enc) == 1 and enc[0] not in stop_ids:
                        stop_ids.append(enc[0])
                    elif len(enc) > 1:
                        matcher.add_delimiter(ss)

                marker_ids = inkling_marker_ids(tok, worker=eng) if inkling_chat else {}
                muse_atem = muse_chat and tool_parser is not None and active_dialect == "muse_atem"
                if tool_parser is not None or muse_chat or gemma4_chat or nemochonk_chat:
                    # Native vocab exports may leave special-token pieces empty. Muse, Gemma 4 and NemoChonk
                    # still need structural markers when tool_choice disables structured calls.
                    markers = list(tool_markers(active_dialect, chat_template)) if tool_parser else []
                    if muse_chat:
                        markers += ["<|start|>", "<|message|>", "<|eom|>"]
                    if nemochonk_chat:
                        markers += NEMOCHONK_MARKERS
                    if active_dialect == "gemma4" or gemma4_chat:
                        markers += ['<|"|>', "<|tool_call|>", "<|tool_call>", "<tool_call|>",
                                    "<|call>", "<call|>", "<|channel>", "<channel|>"]
                    elif active_dialect == "mistral_deepseek":
                        markers += ["<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>", "<｜tool▁sep｜>", _MISTRAL_ARGS]
                    elif active_dialect == "deepseek_dsml":
                        markers.append(_DSML)  # each DSML tag is "<" / "</", this token, then plain text
                    elif active_dialect == "lfm3":
                        markers += [
                            "<|tool_call_name|>",
                            "<|tool_call_argument|>",
                            "<|tool_call_arguments|>",
                            "<|tool_call_index|>",
                        ]
                    for marker in filter(None, markers):
                        ids = encode_chat_segments(tok, [(marker, True)], worker=eng, framing=framing)
                        if len(ids) == 1 and not tok.piece_bytes(ids[0]):
                            marker_ids[ids[0]] = marker
                cid = (f"msg_{uuid.uuid4().hex[:24]}" if anthropic
                       else f"resp_{uuid.uuid4().hex[:24]}" if responses
                       else f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex[:12]}")
                created = int(time.time())

                cached_tokens: int | None = 0

                def note_prefill(restored: int | None) -> None:
                    nonlocal cached_tokens, phase
                    clock.prefill()
                    phase = "generate-after-prefill-marker"
                    cached_tokens = restored if restored is None or restored <= len(prompt_ids) else None
                    if session_id:
                        extra_hdrs["X-Arcane-Prefix-Restored"] = str(cached_tokens or 0)

                observer = _PrefillObserver(note_prefill)
                client = getattr(self, "connection", None)
                single_slot = replica.scheduler is None and isinstance(eng, EngineWorker)
                native_cancel = single_slot and bool(getattr(eng, "supports_cancel", False))
                check_client = stream if replica.scheduler is not None else single_slot
                cancel_ev = (_StreamCancel(client, getattr(self, "server", None), allow_half_close=single_slot)
                             if check_client and isinstance(client, socket.socket) else threading.Event())

                def token_piece(tid: int) -> bytes:
                    marker = marker_ids.get(tid)
                    return marker.encode("utf-8") if marker is not None else tok.piece_bytes(tid)

                suppress_thinking = nc_suppress if nemochonk_chat else (
                    (muse_chat or inkling_chat or gemma4_chat) and _thinking_explicitly_disabled(req))

                def new_splitter() -> Any:
                    if muse_chat:
                        return MuseStreamSplitter(suppress_thinking=suppress_thinking)
                    if inkling_chat:
                        return InklingStreamSplitter(tool_parser is not None, suppress_thinking=suppress_thinking)
                    if gemma4_chat:
                        return Gemma4StreamSplitter(suppress_thinking=suppress_thinking)
                    if nemochonk_chat:
                        return _make_nemochonk_splitter(started_in_think, suppress_thinking)
                    return ThinkStreamSplitter(started_in_think, strip_leading_close=(is_chat and json_cmd is None))

                reasoning_tokens = _ReasoningTokenCounter(new_splitter()) if responses else None

                def generate(on_token: Callable[[int], None], emit_bytes: Callable[[bytes], None],
                             on_flush: Callable[[], None] | None = None) -> tuple[int, str]:
                    nonlocal phase
                    phase = "generate-before-prefill-marker"
                    # Match decoded pieces so a stop can begin inside one token and end in a later WM reply.
                    consumed = 0

                    def filter_token(tid: int) -> None:
                        nonlocal consumed
                        if matcher.matched:
                            return
                        consumed += 1
                        piece = token_piece(tid)
                        if reasoning_tokens is not None:
                            reasoning_tokens.add(piece)
                        visible = matcher.push(piece)
                        if visible:
                            emit_bytes(visible)
                        if matcher.matched and (replica.scheduler is not None or checkpoint_session or native_cancel):
                            cancel_ev.set()

                    def count_token(tid: int) -> None:
                        reasoning_tokens.add(token_piece(tid))
                        on_token(tid)

                    deliver = filter_token if matcher.stops else on_token if reasoning_tokens is None else count_token

                    def timed_token(tid: int) -> None:
                        # A token counts unless an earlier one already completed a stop string.
                        clock.token(not matcher.matched)
                        deliver(tid)

                    clock.start()
                    try:
                        # Record per-token clock for Ollama and vision requests (truthful arrival->first_token).
                        count, reason = replica.generate_with_reason(
                            prompt_ids, max_tokens, stop_ids, timed_token if (ollama or registered_pics) else deliver,
                            cancel_event=cancel_ev if (replica.scheduler is not None or checkpoint_session
                                                       or native_cancel
                                                       or isinstance(cancel_ev, _StreamCancel)) else None,
                            **({"session_id": checkpoint_key(session_id)} if checkpoint_session else {}),
                            on_flush=on_flush, on_prefill=observer if ollama else note_prefill,
                            sampling=sampling, requires_f=is_chat and bool(images), json_cmd=json_cmd,
                        )
                    except concurrent.futures.CancelledError as exc:
                        clock.finish()
                        if matcher.matched:
                            phase = "respond"
                            return consumed, "stop"
                        raise WorkerUnavailable("Generation cancelled") from exc
                    clock.finish()
                    phase = "respond"
                    if affinity and max_tokens > 0 and sampling is None:
                        pool.remember_prompt(replica, prompt_ids, framing=framing)
                    if matcher.matched:
                        return consumed, "stop"
                    if matcher.pending:
                        emit_bytes(matcher.pending)
                    if room is not None and count >= room:
                        reason = "length"
                    return count, reason

                def ollama_timings(completed: int) -> dict[str, Any]:
                    # Constrained and image requests use F/G even on wide replicas, and so do sampled ones without WS.
                    native_prefill = (replica.scheduler is None or json_cmd is not None or bool(images)
                                      or (sampling is not None
                                          and not getattr(replica.scheduler, "wide_sampling_enabled", False)))
                    return clock.fields(len(prompt_ids), completed, cached_tokens, native_prefill, observer)

                def vision_timings_obj() -> dict[str, Any]:
                    """Return strictly observed worker/clock timings for vision requests (zero guesses)."""
                    if not vision_meta_obj:
                        return {}
                    t_out: dict[str, Any] = {}
                    if vision_meta_obj.get("vision_encode_ms") is not None:
                        t_out["vision_encode_ms"] = vision_meta_obj["vision_encode_ms"]
                    if vision_meta_obj.get("vit_gpu_ms") is not None:
                        t_out["vit_gpu_ms"] = vision_meta_obj["vit_gpu_ms"]
                    if clock.prefill_end is not None and clock.prefill_end > clock.request_start:
                        t_out["arrival_to_fed_ms"] = round((clock.prefill_end - clock.request_start) / 1_000_000.0, 4)
                    if clock.first_token is not None and clock.first_token > clock.request_start:
                        t_out["ttft_ms"] = round((clock.first_token - clock.request_start) / 1_000_000.0, 4)
                    return t_out

                def usage_for(completed: int) -> dict[str, Any]:
                    usage: dict[str, Any] = {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": completed,
                        "total_tokens": len(prompt_ids) + completed,
                    }
                    if cached_tokens is not None:
                        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
                    return usage

                if stream:
                    # Keep the status open until the first flush. J, S, F or G2 can still reject the request.
                    stream_started = False

                    def start_stream() -> None:
                        nonlocal stream_started
                        if stream_started:
                            return
                        stream_started = True
                        self.send_response(200)
                        self.send_header("Content-Type", "application/x-ndjson" if ollama else "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("X-Arcane-Trace-Id", cid)
                        for name, value in extra_hdrs.items():
                            self.send_header(name, value)
                        self.send_header("Connection", "close")
                        self.end_headers()

                    utf8_dec = Utf8StreamDecoder()
                    think_split: Any = new_splitter()
                    frame_buf: list[bytes] = []
                    anth = _AnthropicStream(frame_buf.append, cid, model_name, len(prompt_ids)) if anthropic else None
                    if anth is not None:
                        anth.start()
                    resp_stream = (_ResponsesStream(frame_buf.append, cid, created, model_name, responses_meta)
                                   if responses else None)
                    if resp_stream is not None:
                        resp_stream.start()
                    ollama_calls: list[dict] = []
                    piece_json_tbl = getattr(tok, "piece_json_bytes", None)
                    piece_json_len = len(piece_json_tbl) if piece_json_tbl is not None else 0
                    _enc_str = json.encoder.encode_basestring
                    cid_j = _enc_str(cid)
                    model_j = _enc_str(model_name)
                    if is_chat:
                        sse_pre_c = (
                            f'data: {{"id":{cid_j},"object":"chat.completion.chunk","created":{created},'
                            f'"model":{model_j},"choices":[{{"index":0,"delta":{{"content":'
                        ).encode("utf-8")
                        sse_pre_rc = (
                            f'data: {{"id":{cid_j},"object":"chat.completion.chunk","created":{created},'
                            f'"model":{model_j},"choices":[{{"index":0,"delta":{{"reasoning_content":'
                        ).encode("utf-8")
                        sse_suf = b'},"finish_reason":null}]}\n\n'
                    else:
                        sse_pre_c = (
                            f'data: {{"id":{cid_j},"object":"text_completion","created":{created},'
                            f'"model":{model_j},"choices":[{{"index":0,"text":'
                        ).encode("utf-8")
                        sse_pre_rc = sse_pre_c
                        sse_suf = b',"finish_reason":null}]}\n\n'

                    def _flush_frames() -> None:
                        start_stream()
                        if frame_buf:
                            self.wfile.write(b"".join(frame_buf))
                            self.wfile.flush()
                            frame_buf.clear()

                    def _emit_tool_delta(delta: dict) -> None:
                        if anth is not None:
                            if "tool_calls" in delta:
                                anth.tool_calls(delta["tool_calls"])
                            else:
                                anth.thinking(delta.get("reasoning_content") or "")
                                anth.text(delta.get("content") or "")
                            return
                        if resp_stream is not None:
                            if "tool_calls" in delta:
                                resp_stream.tool_calls(delta["tool_calls"])
                            else:
                                resp_stream.thinking(delta.get("reasoning_content") or "")
                                resp_stream.text(delta.get("content") or "")
                            return
                        if ollama:
                            if "tool_calls" in delta:
                                ollama_calls.extend(delta["tool_calls"])
                            else:
                                frame_buf.append((json.dumps(ollama_event(model_name, delta)) + "\n").encode())
                            return
                        event = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                        frame_buf.append(("data: " + json.dumps(event) + "\n\n").encode())

                    def _emit(rc: str, txt: str) -> None:
                        if tool_parser is not None:
                            if rc:
                                _emit_tool_delta({"reasoning_content": rc})
                            for delta in tool_parser.feed(txt):
                                _emit_tool_delta(delta)
                            return
                        if ollama or anth is not None or resp_stream is not None:
                            if rc or txt:
                                _emit_tool_delta({"reasoning_content": rc, "content": txt})
                            return
                        if rc and txt and is_chat:
                            frame_buf.append(
                                sse_pre_rc
                                + _enc_str(rc).encode("utf-8")
                                + b',"content":'
                                + _enc_str(txt).encode("utf-8")
                                + sse_suf
                            )
                        elif txt:
                            frame_buf.append(sse_pre_c + _enc_str(txt).encode("utf-8") + sse_suf)
                        elif rc:
                            frame_buf.append(sse_pre_rc + _enc_str(rc).encode("utf-8") + sse_suf)

                    def emit_piece(piece: str) -> None:
                        if not piece:
                            return
                        if muse_atem:
                            for delta in think_split.tool_deltas(piece, tool_parser):
                                _emit_tool_delta(delta)
                        else:
                            _emit(*think_split.push(piece))

                    def emit_bytes(raw: bytes) -> None:
                        emit_piece(utf8_dec.push(raw))

                    def on_tok(tid: int) -> None:
                        if marker_ids or tool_parser is not None:
                            mk = marker_ids.get(tid)
                            piece = utf8_dec.flush() + mk if mk is not None else utf8_dec.push(tok.piece_bytes(tid))
                            emit_piece(piece)
                            return
                        if (
                            not ollama
                            and anth is None
                            and resp_stream is None
                            and think_split.can_emit_plain_piece()
                            and utf8_dec.is_clean()
                            and piece_json_tbl is not None
                            and 0 <= tid < piece_json_len
                        ):
                            jb = piece_json_tbl[tid]
                            if jb is not None:
                                frame_buf.append(sse_pre_c + jb + sse_suf)
                                return
                        emit_bytes(tok.piece_bytes(tid))

                    try:
                        gen_n, finish_reason = generate(on_tok, emit_bytes, _flush_frames)
                        emit_piece(utf8_dec.flush())
                        rc, txt = think_split.flush()
                        _emit(rc, txt)
                        stream_warning = None
                        if tool_parser is not None:
                            for delta in tool_parser.finish(finish_reason):
                                _emit_tool_delta(delta)
                            # A length cut stays visible even after an earlier call decoded.
                            if tool_parser.count and finish_reason != "length":
                                finish_reason = "tool_calls"
                            # Headers are already sent: the final event carries the warning instead.
                            stream_warning = tool_parser.warning()
                        _flush_frames()
                        usage_obj = usage_for(gen_n)
                        if anth is not None:
                            anth.write = self.wfile.write
                            anth.finish(finish_reason, gen_n, stream_warning, matcher.stop_sequence)
                            self.wfile.flush()
                            return
                        if resp_stream is not None:
                            resp_stream.write = self.wfile.write
                            resp_stream.finish(finish_reason, usage_obj, stream_warning,
                                               reasoning_tokens=reasoning_tokens.count)
                            self.wfile.flush()
                            return
                        if ollama:
                            event = ollama_event(model_name, {"tool_calls": ollama_calls}, finish_reason, usage_obj,
                                                 ollama_timings(gen_n))
                            if stream_warning:
                                event["x_arcane_warning"] = stream_warning
                            self.wfile.write((json.dumps(event) + "\n").encode())
                            self.wfile.flush()
                            return
                        if is_chat:
                            end_ev: dict[str, Any] = {
                                "id": cid, "object": "chat.completion.chunk", "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            }
                        else:
                            end_ev = {
                                "id": cid, "object": "text_completion", "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                            }
                        if include_usage:
                            end_ev["usage"] = usage_obj
                        if is_chat and vision_meta_obj:
                            end_ev["vision_meta"] = vision_meta_obj
                            vt = vision_timings_obj()
                            if vt:
                                end_ev["timings"] = vt
                        if stream_warning:
                            end_ev["x_arcane_warning"] = stream_warning
                        self.wfile.write(f"data: {json.dumps(end_ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except OSError as exc:
                        if not stream_started:
                            raise
                        log_request_failure(exc)
                        self.close_connection = True
                        cancel_ev.set()
                    except Exception as exc:
                        cancel_ev.set()
                        if isinstance(cancel_ev, _StreamCancel) and cancel_ev.disconnected:
                            self.close_connection = True
                            return
                        invalid = isinstance(exc, ChatRequestError)
                        if not stream_started:
                            raise
                        log_request_failure(exc)
                        error = error_body(str(exc), "invalid_request_error" if invalid else "server_error")
                        try:
                            start_stream()
                            if anth is not None:
                                anth.write = self.wfile.write
                                anth.event("error", error if invalid else error_body(str(exc), "api_error"))
                            elif resp_stream is not None:
                                resp_stream.write = self.wfile.write
                                resp_stream.fail(str(exc), "invalid_request_error" if invalid else "server_error")
                            elif ollama:
                                self.wfile.write((json.dumps({"error": str(exc)}) + "\n").encode())
                            else:
                                self.wfile.write(("data: " + json.dumps(error) + "\n\ndata: [DONE]\n\n").encode())
                            self.wfile.flush()
                        except OSError:
                            pass
                else:
                    out_bytes = bytearray()

                    def collect(tid: int) -> None:
                        out_bytes.extend(token_piece(tid))

                    try:
                        gen_n, finish_reason = generate(collect, out_bytes.extend)
                    except WorkerUnavailable:
                        if isinstance(cancel_ev, _StreamCancel) and cancel_ev.disconnected:
                            self.close_connection = True
                            return
                        raise
                    full_text = out_bytes.decode("utf-8", errors="replace")
                    usage_obj = usage_for(gen_n)
                    if is_chat:
                        msg: dict[str, Any] = {"role": "assistant", "content": full_text}
                        deltas = None
                        if muse_atem:
                            splitter = MuseStreamSplitter(suppress_thinking=suppress_thinking)
                            deltas = splitter.tool_deltas(full_text, tool_parser)
                            r_tail, c_tail = splitter.flush()
                            deltas.extend(tool_parser.feed(c_tail))
                            reasoning = "".join(d.get("reasoning_content", "") for d in deltas) + r_tail
                            if reasoning:
                                msg["reasoning_content"] = reasoning
                        elif inkling_chat or muse_chat or gemma4_chat:
                            if muse_chat:
                                splitter = MuseStreamSplitter(suppress_thinking=suppress_thinking)
                                reasoning, content = splitter.push(full_text)
                                r_tail, c_tail = splitter.flush()
                                reasoning += r_tail
                                content += c_tail
                            elif gemma4_chat:
                                reasoning, content = split_gemma4_output(
                                    full_text, suppress_thinking=suppress_thinking
                                )
                            else:
                                reasoning, content = split_inkling_output(
                                    full_text, tool_parser is not None, suppress_thinking=suppress_thinking
                                )
                            msg["content"] = content
                            if reasoning:
                                msg["reasoning_content"] = reasoning
                        elif nemochonk_chat:
                            # The streaming splitter, so both response modes split identically.
                            splitter = new_splitter()
                            reasoning, content = splitter.push(full_text)
                            r_tail, c_tail = splitter.flush()
                            msg["content"] = content + c_tail
                            if reasoning + r_tail:
                                msg["reasoning_content"] = reasoning + r_tail
                        elif started_in_think:
                            idx = full_text.find("</think>")
                            if idx != -1:
                                msg["reasoning_content"] = full_text[:idx]
                                msg["content"] = full_text[idx + len("</think>"):].lstrip("\n")
                            else:
                                msg["reasoning_content"] = full_text
                                msg["content"] = ""
                        elif json_cmd is None:
                            msg["content"] = _strip_leading_close_think(full_text)
                        if tool_parser is not None:
                            if deltas is None:
                                deltas = tool_parser.feed(msg["content"])
                            deltas.extend(tool_parser.finish(finish_reason))
                            calls = [call if ollama else {k: v for k, v in call.items() if k != "index"}
                                     for delta in deltas for call in delta.get("tool_calls", [])]
                            if calls or muse_atem or inkling_chat:
                                prose = "".join(delta.get("content", "") for delta in deltas)
                                msg["content"] = None if calls and not prose.strip() else prose
                            if calls:
                                msg["tool_calls"] = calls
                                if finish_reason != "length":
                                    finish_reason = "tool_calls"
                            issue = tool_parser.warning()
                            if issue:
                                # Fail visible: the markup stays in content, and the client is told why.
                                warning = extra_hdrs.get("X-Arcane-Warning")
                                extra_hdrs["X-Arcane-Warning"] = f"{warning}; {issue}" if warning else issue
                        if ollama:
                            self._json(200, ollama_event(model_name, msg, finish_reason, usage_obj,
                                                         ollama_timings(gen_n)), extra_hdrs)
                            return
                        if anthropic:
                            self._json(200, _anthropic_message(cid, model_name, msg, finish_reason, usage_obj,
                                                               matcher.stop_sequence),
                                       extra_headers=extra_hdrs)
                            return
                        if responses:
                            self._json(200, _responses_message(cid, created, model_name, msg, finish_reason,
                                                               usage_obj, responses_meta,
                                                               reasoning_tokens=reasoning_tokens.count),
                                       extra_headers=extra_hdrs)
                            return
                        chat_resp: dict[str, Any] = {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "message": msg,
                                "finish_reason": finish_reason,
                            }],
                            "usage": usage_obj,
                        }
                        if vision_meta_obj:
                            chat_resp["vision_meta"] = vision_meta_obj
                            vt = vision_timings_obj()
                            if vt:
                                chat_resp["timings"] = vt
                        self._json(200, chat_resp, extra_headers=extra_hdrs)
                    else:
                        self._json(200, {
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "text": full_text,
                                "finish_reason": finish_reason,
                            }],
                            "usage": usage_obj,
                        }, extra_headers=extra_hdrs)
            except ChatRequestError as exc:
                error = error_body(str(exc))
                if isinstance(exc, UnsupportedInput) and not (ollama or anthropic):
                    error["error"]["code"] = "unsupported_input"
                failure = "invalid_request_error"
                if isinstance(exc, ContextLengthExceeded):
                    failure = "context_length_exceeded"
                    # Ollama expects a string in error. Keep its code alongside.
                    (error if ollama else error["error"])["code"] = failure
                    extra_hdrs["X-Arcane-Trace-Id"] = log_request_failure(exc)
                elif phase.startswith("generate-"):
                    extra_hdrs["X-Arcane-Trace-Id"] = log_request_failure(exc)
                self._json(400, error, extra_headers=extra_hdrs, failure=failure)
            except Exception as exc:
                trace_id = log_request_failure(exc)
                headers = {**extra_hdrs, "X-Arcane-Trace-Id": trace_id}
                if self._studio_error(exc, path, headers):
                    return
                if isinstance(exc, WorkerError):
                    status = 503 if isinstance(exc, WorkerUnavailable) else 502
                    error = error_body(str(exc), "api_error" if anthropic else "server_error")
                else:
                    status = 500
                    error = (error_body(str(exc), "api_error") if anthropic
                             else {"error": str(exc) if ollama else {"message": str(exc)}})
                self._json(status, error, extra_headers=headers, failure=f"{type(exc).__name__} id={trace_id}")
            finally:
                try:
                    image_request.close()
                finally:
                    if lease is not None:
                        registry.release(entry, replica, gen_tokens=gen_n, handle=lease.handle)
                    elif replica is not None:
                        pool.release(replica, gen_tokens=gen_n)

    return Handler


def _register_close(stack: ExitStack, label: str, close: Callable[[], None]) -> None:
    def cleanup(_exc_type, error, _traceback) -> None:
        try:
            close()
        except Exception as exc:
            if error is None:
                raise
            print(f"[universal_server] {label} cleanup failed: {exc}", file=sys.stderr, flush=True)

    stack.push(cleanup)


def _make_tokenizer(args: argparse.Namespace, eng: EngineWorker, model_path: str) -> tuple[Any, str]:
    want_legacy = bool(args.tokhelper and args.tokhelper.lower() != "native" and Path(args.tokhelper).is_file())
    if eng.has_native_tok and (not want_legacy or eng.arch == "qwen4exp" or eng.native_text_chat):
        return NativeEngineTokenizer(eng), "native"
    if want_legacy:
        try:
            return TokHelper(args.tokhelper, model_path), "tokhelper"
        except Exception as exc:
            if not eng.has_native_tok:
                raise
            print(f"[universal_server] tokhelper failed ({exc}); using native b70_engine GGUF tokenizer", file=sys.stderr, flush=True)
    if eng.has_native_tok:
        return NativeEngineTokenizer(eng), "native"
    raise RuntimeError("Neither native b70_engine tokenizer nor --tokhelper is available")


def _attach_cpu_tokenizer(args: argparse.Namespace, tok: Any, model_path: str) -> None:
    if not args.native_tokenizer_helper or not isinstance(tok, NativeEngineTokenizer):
        return
    try:
        tok.cpu_helper = NativeTokenizerSidecar(args.native_tokenizer_helper, model_path, tok.pieces)
        print("[universal_server] native CPU tokenizer helper enabled", file=sys.stderr, flush=True)
    except (OSError, EOFError, ValueError):
        print("[universal_server] native CPU tokenizer unavailable; using worker tokenizer",
              file=sys.stderr, flush=True)


def _load_chat_template(model_path: str, arch: str) -> str:
    chat_template, source = resolve_chat_template(model_path, arch)
    if source.startswith("builtin:"):
        print(f"[universal_server] model ships no chat_template (chat_template.jinja / tokenizer_config.json); "
              f"using built-in {source[8:]} template for arch={arch}", file=sys.stderr, flush=True)
    return chat_template


def _process_vram_mib(pid: int) -> int:
    """VRAM one process holds, from the driver's DRM fdinfo. 0 where the driver does not report it."""
    clients: dict[str, int] = {}
    with suppress(OSError):
        for info in Path(f"/proc/{pid}/fdinfo").iterdir():
            with suppress(OSError, ValueError):
                client, used = "", 0
                for line in info.read_text(encoding="ascii", errors="replace").splitlines():
                    key, _, value = line.partition(":")
                    if key == "drm-client-id":
                        client = value.strip()
                    elif key.startswith("drm-total-vram"):
                        amount, _, unit = value.strip().partition(" ")
                        used += int(amount) * {"KiB": 1024, "MiB": 1024 ** 2}.get(unit.strip(), 1)
                if client:
                    clients[client] = used  # Duplicated fds share one client.
    return sum(clients.values()) // 1024 ** 2


# Settings that describe one model or need one fixed model. A studio config sets them per model or not at all.
_SINGLE_MODEL_FLAGS = (
    "ple", "mtp_weights", "card", "cards", "replicas", "replica_cards", "ctx", "kv", "mode", "speed_topk",
    "speed_delta", "decode_wire", "p2p", "embed_host", "moe_host_gb", "xeh", "prefill_borrow", "mtp", "lookup",
    "mtp_adaptive", "mtp_tau", "mtp_tau_cum", "slots", "dflash", "dflash_spec", "draft", "vision",
    "prefix_cache_dir", "prefix_cache_max_bytes", "vision_helper", "video_model_dir", "video_minimax_h3_model_dir",
)


def _studio_engine_options(spec: Any) -> tuple[str, str, str]:
    """Validate one configured model against its checkpoint: (arch, mode, kv)."""
    if not spec.model_path or not Path(spec.model_path).exists():
        raise ValueError(f"model {spec.id!r}: model_path does not exist: {spec.model_path or '(unset)'}")
    if getattr(spec, "vision_path", "") and not Path(spec.vision_path).is_file():
        raise ValueError(f"model {spec.id!r}: vision_path does not exist: {spec.vision_path}")
    if spec.mode not in ("lossless", "balanced", "speed") or (
        spec.kv is not None and spec.kv not in ("f16", "q8", "q8_0", "fp4")
    ):
        raise ValueError(f"model {spec.id!r}: unsupported mode {spec.mode!r} or kv {spec.kv!r}")
    arch = gguf_architecture(spec.model_path)
    minicpmo55 = is_minicpmo55_model(spec.model_path, getattr(spec, "vision_path", None), getattr(spec, "id", ""))
    try:
        if spec.slots > max_slots_for(arch):
            raise ValueError(f"slots must be 1..{max_slots_for(arch)} (got {spec.slots})")
        mode, kv = resolve_mode_kv(spec.mode, spec.kv, arch, minicpmo55=minicpmo55)
        if arch == "muse-glimmer":
            validate_muse_args([spec.card], spec.slots, "", -1, False, "", None)
        elif arch == "deepseek41":
            validate_deepseek41_args([spec.card], spec.slots, "", -1, None, "", None, xeh=None, prefill_borrow=None)
    except ValueError as exc:
        raise ValueError(f"model {spec.id!r}: {exc}") from exc
    return arch, mode, kv


def _studio_spawn_fn(args: argparse.Namespace, stop: threading.Event) -> Callable[[Any], dict[str, Any]]:
    """spawn_fn for ModelRegistry: one engine with its tokenizer, template and tool dialect."""
    residency = _residency()

    def spawn(spec: Any) -> dict[str, Any]:
        arch, mode, kv = _studio_engine_options(spec)
        print(f"[universal_server] loading {spec.id} on card {spec.card}", file=sys.stderr, flush=True)
        with ExitStack() as cleanup:
            try:
                pool = _spawn_replicas(
                    engine_bin=args.engine_bin, on_card=args.on_card or None, card_groups=[spec.card],
                    gguf=spec.model_path, expected_arch=arch, ctx=spec.ctx, kv=kv, mtp=-1, slots=spec.slots, ple="",
                    mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None, dflash_spec=None, mode=mode,
                    vision=getattr(spec, "vision_path", "") or "",
                    startup_cancel=stop, drain_timeout=args.drain_timeout, stall_timeout=args.stall_timeout,
                    prefill_stall_timeout=getattr(args, "prefill_stall_timeout", None),
                    env_override=spec.env)
            except _StartupCancelled as exc:
                # A request thread, unlike main(), does not handle this BaseException.
                raise WorkerUnavailable("The server is shutting down") from exc
            eng = pool.primary.engine

            def close_pool(_exc_type, error, _traceback) -> None:
                try:
                    pool.close()
                except Exception as exc:
                    print(f"[universal_server] {spec.id} cleanup failed: {exc}", file=sys.stderr, flush=True)
                    # The engine may still be alive. Hand it to the registry, which keeps its memory on the books.
                    raise residency.SpawnCleanupError(
                        f"{error}; cleanup failed: {exc}", pool,
                        max(_process_vram_mib(eng.proc.pid), spec.vram_est_mib)) from error

            cleanup.push(close_pool)
            tok, _ = _make_tokenizer(args, eng, spec.model_path)
            _register_close(cleanup, f"{spec.id} tokenizer", tok.close)
            _attach_cpu_tokenizer(args, tok, spec.model_path)
            template = _load_chat_template(spec.model_path, eng.arch)
            details, size, digest = ollama_model_details(spec.model_path, eng.arch)
            loaded = {
                "pool": pool, "tok": tok, "chat_template": template,
                "active_dialect": (detect_tool_dialect(template, eng.arch) if args.tool_dialect == "auto"
                                   else args.tool_dialect),
                "active_framing": _active_qwen35_framing(eng, spec.id, args.qwen35_chat_framing),
                "tag_details": details, "tag_size": size, "tag_digest": digest,
                "native_ctx_len": _model_native_context_length(spec.model_path, eng.arch),
                # Scratch memory can still grow after loading, so never budget below the configured estimate.
                "measured_vram_mib": max(_process_vram_mib(eng.proc.pid), spec.vram_est_mib),
            }
            cleanup.pop_all()  # The registry owns the engine from here on.
            return loaded
    return spawn


def _windows_mem_available_mib() -> int:
    """Available physical memory for Studio admission, excluding the page file."""
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
                    ("other", ctypes.c_uint64 * 5)]

    status = MemoryStatusEx()
    status.length = ctypes.sizeof(status)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return status.avail_phys // (1024 * 1024)


def _studio_registry_memory_kwargs() -> dict[str, Any]:
    """Memory probe kwargs for a Studio ModelRegistry (host RAM on Windows, xpu-smi VRAM where present)."""
    memory: dict[str, Any] = (
        {"mem_available_mib_fn": _windows_mem_available_mib} if os.name == "nt" else {}
    )
    if os.name != "nt":
        vram_probe = _residency().default_vram_free_mib_fn()
        if vram_probe is not None:
            memory["vram_free_mib_fn"] = vram_probe
    return memory


def _serve_studio(ap: argparse.ArgumentParser, args: argparse.Namespace, studio: Any,
                  access: dict[str, Any]) -> int:
    """main() for --studio-config: a ModelRegistry instead of one ReplicaPool."""
    residency = _residency()
    if args.model:
        print("[universal_server] --studio-config is set; ignoring --model", file=sys.stderr, flush=True)
    clash = [name for name in _SINGLE_MODEL_FLAGS if getattr(args, name) != ap.get_default(name)]
    if clash:
        ap.error("--studio-config cannot be combined with " + ", ".join("--" + c.replace("_", "-") for c in clash))
    if args.video_audio and not args.audio_helper:
        ap.error("--video-audio requires --audio-helper")
    try:
        if args.audio_helper:
            parse_audio_helper_spec(args.audio_helper)
        if args.tts_helper:
            parse_tts_helper_spec(args.tts_helper)
        for spec in studio.models:
            if spec.kind == "llm":
                _studio_engine_options(spec)
            else:
                print(f"[universal_server] {spec.id}: {spec.kind} models are listed but not loaded; "
                      "use --audio-helper / --tts-helper", file=sys.stderr, flush=True)
    except ValueError as exc:
        ap.error(str(exc))

    with suppress(_StartupCancelled), ExitStack() as resources:
        stop = threading.Event()
        srv = None

        def _sig(*_a):
            if stop.is_set():
                return
            stop.set()
            if srv is not None:
                threading.Thread(target=srv.shutdown, daemon=True).start()

        for sig in _SHUTDOWN_SIGNALS:
            try:
                previous = signal.signal(sig, _sig)
            except ValueError as exc:  # An embedded caller outside the main thread.
                print(f"[universal_server] signal handlers unavailable: {exc}", file=sys.stderr, flush=True)
                break
            resources.callback(signal.signal, sig, previous)

        registry = residency.ModelRegistry(studio, _studio_spawn_fn(args, stop),
                                           **_studio_registry_memory_kwargs())
        _register_close(resources, "model registry", registry.close)
        audio_helper = tts_helper = None
        if args.audio_helper:
            audio_helper = AudioHelper.from_spec(args.audio_helper, idle_ttl=args.audio_helper_idle_ttl,
                                                 startup_cancel=stop)
            _register_close(resources, "audio helper", audio_helper.close)
        _check_startup(stop)
        if args.tts_helper:
            tts_helper = TtsHelper.from_spec(args.tts_helper, idle_ttl=args.tts_helper_idle_ttl, startup_cancel=stop)
            _register_close(resources, "TTS helper", tts_helper.close)
        for spec in studio.models:
            _check_startup(stop)
            if spec.pin and spec.kind == "llm":
                try:
                    registry.ensure_loaded(registry.resolve(spec.id))
                except Exception as exc:
                    _check_startup(stop)
                    print(f"[universal_server] error: cannot load pinned model {spec.id}: {exc}",
                          file=sys.stderr, flush=True)
                    return 1
        _check_startup(stop)

        handler_cls = make_http_handler(
            pool=registry, tok=None, tok_mode="native", model_name="", card_groups=[], default_card=0,
            strict_params=args.strict_params, tool_dialect=args.tool_dialect,
            qwen35_chat_framing=args.qwen35_chat_framing, audio_helper=audio_helper, tts_helper=tts_helper,
            max_live_audio_sessions=args.max_live_audio_sessions, video_audio=args.video_audio,
            max_in_flight=args.max_in_flight, registry=registry, max_slice_nums=args.max_slice_nums, **access)
        listener = ThreadingHTTPServer((args.host, args.port), handler_cls)
        if args.exit_on_replica_exhaustion:
            listener.replica_exhausted = lambda: not stop.is_set() and bool(registry.all_retired())
        _register_close(resources, "HTTP listener", listener.server_close)
        # Runs before server_close joins the handlers, which may be waiting for a slot.
        _register_close(resources, "request queue", registry.stop_accepting)
        for label, helper in (("audio commands", audio_helper), ("TTS commands", tts_helper)):
            if helper is not None and helper.kind == "cmd":
                _register_close(resources, label, helper.close)

        if any(spec.idle_ttl_s > 0 and not spec.pin for spec in studio.models):
            reaper_stop = threading.Event()

            def reap() -> None:
                while not reaper_stop.wait(1.0):
                    for model_id in registry.reap_idle():
                        print(f"[universal_server] unloaded idle model {model_id}", file=sys.stderr, flush=True)

            reaper = threading.Thread(target=reap, name="studio-idle-reaper", daemon=True)
            reaper.start()
            resources.callback(reaper.join)
            resources.callback(reaper_stop.set)

        _check_startup(stop)
        names = ", ".join(f"{e.spec.id}={e.state}" for e in registry.entries.values())
        print(f"[universal_server] Ready: studio ({names}) on http://{args.host}:{listener.server_address[1]}",
              file=sys.stderr, flush=True)
        srv = listener
        if not stop.is_set():
            try:
                srv.serve_forever(poll_interval=0.5)
            except _ReplicaPoolExhausted:
                if not stop.is_set():
                    print("[universal_server] ERROR all models failed; exiting for supervisor restart",
                          file=sys.stderr, flush=True)
                    return 1
    return 0


def _access_options(ap: argparse.ArgumentParser, args: argparse.Namespace, studio: Any,
                    given: Callable[[str], bool]) -> dict[str, Any]:
    """CORS, private-network and pairing-token arguments for make_http_handler. Empty when none is in use."""
    env_token = os.environ.get("ARCANE_STUDIO_TOKEN", "").strip()
    if studio is None and not (args.allow_private_network or args.auth_token_file or env_token):
        return {}
    try:
        residency = _residency()
        origins = tuple(o.strip() for o in args.cors_origins.split(",") if o.strip())
        auth = residency.AuthConfig()
        if studio is not None:
            auth = studio.auth
            if not given("--cors-origins"):
                origins = studio.cors.origins
            if not auth.token_file:
                auth.token_file = "~/.config/arcane/studio.token"
        if args.auth_token_file:
            auth.token_file = args.auth_token_file
        cors = residency.CorsConfig(origins, args.allow_private_network
                                    or (studio is not None and studio.cors.allow_private_network))
        cors.validate()
        token = residency.load_or_create_token(auth)
    except ImportError as exc:
        ap.error(f"this bundle has no residency.py, which these options need: {exc}")
    except ValueError as exc:
        ap.error(str(exc) + ("; pass exact origins with --cors-origins" if args.allow_private_network else ""))
    except OSError as exc:
        ap.error(f"cannot use the pairing token file: {exc}")
    if token:
        source = (f"${auth.token_env}" if os.environ.get(auth.token_env, "").strip()
                  else str(Path(auth.token_file).expanduser()))
        print(f"[universal_server] pairing token required (from {source})", file=sys.stderr, flush=True)
    if cors.allow_private_network:
        if args.host in ("", "0.0.0.0", "::"):
            print(f"[universal_server] WARNING: --allow-private-network with --host {args.host or '(all)'} exposes this "
                  "server to the whole network, not just this computer. Use --host 127.0.0.1.",
                  file=sys.stderr, flush=True)
        if not token:
            print("[universal_server] WARNING: --allow-private-network without a pairing token; "
                  "add --auth-token-file PATH", file=sys.stderr, flush=True)
    return {"cors_config": cors, "auth_token": token, "auth_exempt_paths": auth.exempt_paths}


def _voice_options(ap: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, str]:
    """The voice_server argument for make_http_handler. Empty when no voice server is configured."""
    url, source = args.voice_server, "--voice-server"
    if url is None and args.studio_config:
        # load_studio_config has validated the file, but does not know this setting and warns that it ignores it.
        try:
            url = json.loads(Path(args.studio_config).expanduser().read_text(encoding="utf-8")).get("voice_server")
        except (OSError, ValueError) as exc:
            ap.error(f"cannot read the studio config again: {exc}")
        source = "voice_server in the studio config"
    if url is None:
        return {}
    try:
        if not isinstance(url, str):
            raise ValueError("it must be a string")
        if not url:
            return {}
        url = _voice_server_url(url)
        _voice_bridge()
    except ImportError as exc:
        ap.error(f"this bundle lacks a module that {source} needs: {exc}")
    except ValueError as exc:
        ap.error(f"{source}: {exc}")
    print(f"[universal_server] voice server {url} (from {source})", file=sys.stderr, flush=True)
    return {"voice_server": url}


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if not args.model and not args.studio_config:
        ap.error("the following arguments are required: --model")

    def given(flag: str) -> bool:
        return any(a == flag or a.startswith(flag + "=") for a in (sys.argv[1:] if argv is None else argv))

    studio = None
    if args.studio_config:
        try:
            studio = _residency().load_studio_config(args.studio_config)
        except ImportError as exc:
            ap.error(f"this bundle has no residency.py, which --studio-config needs: {exc}")
        except ValueError as exc:
            ap.error(str(exc))
        if not given("--host"):
            args.host = studio.host
        if not given("--port"):
            args.port = studio.port
    access = {**_access_options(ap, args, studio, given), **_voice_options(ap, args)}
    if args.native_tokenizer_helper and args.tokhelper and args.tokhelper.lower() != "native":
        ap.error("--native-tokenizer-helper cannot be combined with a legacy --tokhelper")
    if studio is not None:
        return _serve_studio(ap, args, studio, access)

    if args.mtp < -1 or args.mtp > 7:
        ap.error(f"--mtp must be -1 (auto) or 0..7 (got {args.mtp})")
    # The engine reports its arch only after loading; read the GGUF header so FP16-KV-only models never get Q8_0 KV.
    model_arch = gguf_architecture(args.model)
    max_slots = max_slots_for(model_arch)
    if args.slots < 1 or args.slots > max_slots:
        ap.error(f"--slots must be 1..{max_slots} (got {args.slots})")
    try:
        validate_dflash_args(args.dflash, args.dflash_spec, args.mtp, args.slots, args.mtp_weights)
        validate_inkling_args(args.draft, args.vision, args.dflash, args.dflash_spec, args.mtp, args.slots,
                              spec_max=draft_spec_max(model_arch))
        validate_nemochonk_args(model_arch, args.draft, args.dflash, args.dflash_spec, args.mtp)
        if model_arch:
            validate_draft_arch(args.draft, model_arch)
        if model_arch == "lfm2moe" and args.draft and args.vision:
            raise ValueError("LFM2.5 MoE (lfm2moe) --draft cannot be combined with --vision")
        validate_lookup_args(args.lookup, args.slots, args.dflash, args.draft, args.mtp)
        _validate_prefix_cache(args.prefix_cache_dir, args.prefix_cache_max_bytes)
        if args.tts_helper is not None:
            kind, target = parse_tts_helper_spec(args.tts_helper)
            if kind == "tts" and not Path(target[1]).is_file():
                raise ValueError("--tts-helper tts requires tts_helper_server.py beside universal_server.py")
        card_groups = parse_replica_card_groups(
            card=args.card, cards=args.cards, replicas=args.replicas, replica_cards=args.replica_cards,
        )
        validate_minicpmo_omni_args(
            args.audio, args.tts, args.token2wav,
            arch=model_arch,
            card_groups=card_groups,
            slots=args.slots,
            draft=args.draft,
            dflash=args.dflash,
            dflash_spec=args.dflash_spec,
            mtp=args.mtp,
            lookup=args.lookup,
        )
    except ValueError as exc:
        ap.error(str(exc))
    if args.audio_helper:
        try:
            parse_audio_helper_spec(args.audio_helper)
        except ValueError as exc:
            ap.error(str(exc))
    if args.video_audio and not args.audio_helper:
        ap.error("--video-audio requires --audio-helper")
    if not math.isfinite(args.video_timeout) or args.video_timeout <= 0:
        ap.error("--video-timeout must be a positive finite number of seconds")
    for flag, value in (("--vision-helper", args.vision_helper),):
        scheme = urlsplit(value).scheme if value else ""
        if flag == "--vision-helper" and value and scheme not in ("http", "https") and "::" in value:
            try:
                resolve_helper_spec(value)
            except ValueError as exc:
                ap.error(str(exc))
    if args.vision_helper_card is not None and args.vision_helper_card < 0:
        ap.error("--vision-helper-card must be a nonnegative card index")

    model_is_minicpmo55 = is_minicpmo55_model(args.model, args.vision, args.model_name)
    try:
        eff_mode, eff_kv = resolve_mode_kv(args.mode, args.kv, model_arch, minicpmo55=model_is_minicpmo55)
        if model_arch == "muse-glimmer":
            validate_muse_args(card_groups, args.slots, args.dflash, args.mtp, args.mtp_adaptive,
                               args.draft, args.dflash_spec, mtp_tau=args.mtp_tau, mtp_tau_cum=args.mtp_tau_cum,
                               mtp_weights=args.mtp_weights)
        if model_arch == "deepseek41":
            validate_deepseek41_args(card_groups, args.slots, args.dflash, args.mtp, args.lookup, args.draft,
                                     args.dflash_spec, xeh=args.xeh, prefill_borrow=args.prefill_borrow)
        elif args.embed_host is not None or args.moe_host_gb is not None:
            raise ValueError("--embed-host / --no-embed-host / --moe-host-gb are supported for deepseek41 only")
        elif args.xeh is not None or args.prefill_borrow is not None:
            raise ValueError("--xeh / --prefill-borrow / --no-prefill-borrow are supported for deepseek41 only")
        validate_decode_wire(args.decode_wire, eff_mode)
        validate_p2p_mode(args.p2p)
    except ValueError as exc:
        ap.error(str(exc))
    if model_arch in FP16_KV_ONLY_ARCHS and eff_mode != "lossless" and args.kv is None:
        print(f"[universal_server] {model_arch}: --mode {eff_mode} keeps FP16 KV (no Q8_0 KV for this arch)",
              file=sys.stderr, flush=True)
    elif model_arch == "muse-glimmer" and eff_mode != "lossless" and args.kv is None:
        print(f"[universal_server] {model_arch}: --mode {eff_mode} keeps FP16 KV by default (pass --kv q8_0 to opt in)",
              file=sys.stderr, flush=True)
    elif model_is_minicpmo55 and eff_mode != "lossless" and args.kv is None:
        print(f"[universal_server] minicpmo55: --mode {eff_mode} keeps FP16 KV by default (pass --kv q8_0 to opt in)",
              file=sys.stderr, flush=True)
    if model_arch == "deepseek41" and eff_kv == "fp4":
        print(f"[universal_server] deepseek41: --kv fp4 enables lossy FP4 KV (opt-in, mode={eff_mode}, not lossless)",
              file=sys.stderr, flush=True)

    with suppress(_StartupCancelled), ExitStack() as resources:
        stop = threading.Event()
        srv = None

        def _sig(*_a):
            # Do not raise asynchronously between Popen and cleanup registration.
            if stop.is_set():
                return
            stop.set()
            if srv is not None:
                threading.Thread(target=srv.shutdown, daemon=True).start()

        def install_signals():
            for sig in _SHUTDOWN_SIGNALS:
                previous = signal.signal(sig, _sig)
                resources.callback(signal.signal, sig, previous)

        try:
            install_signals()
        except ValueError as exc:
            # Embedded callers may lack signal support. Retain the mandatory
            # pre-serve registration check even if early registration failed.
            print(f"[universal_server] startup signal handlers unavailable: {exc}", file=sys.stderr, flush=True)
            retry_signals = True
        else:
            retry_signals = False

        pool = _spawn_replicas(
            engine_bin=args.engine_bin,
            on_card=args.on_card or None,
            card_groups=card_groups,
            gguf=args.model,
            expected_arch=model_arch,
            ctx=args.ctx,
            kv=eff_kv,
            mtp=args.mtp,
            slots=args.slots,
            ple=args.ple,
            mtp_weights=args.mtp_weights,
            mtp_adaptive=args.mtp_adaptive,
            mtp_tau=args.mtp_tau,
            mtp_tau_cum=args.mtp_tau_cum,
            dflash=args.dflash,
            dflash_spec=args.dflash_spec,
            mode=eff_mode,
            speed_topk=args.speed_topk,
            speed_delta=args.speed_delta,
            decode_wire=args.decode_wire,
            p2p=args.p2p,
            embed_host=args.embed_host,
            moe_host_gb=args.moe_host_gb,
            xeh=args.xeh,
            prefill_borrow=args.prefill_borrow,
            draft=args.draft,
            vision=args.vision,
            audio=args.audio,
            tts=args.tts,
            token2wav=args.token2wav,
            lookup=args.lookup,
            startup_cancel=stop,
            prefix_cache_dir=args.prefix_cache_dir,
            prefix_cache_max_bytes=args.prefix_cache_max_bytes,
            drain_timeout=args.drain_timeout,
            stall_timeout=args.stall_timeout,
            prefill_stall_timeout=getattr(args, "prefill_stall_timeout", None),
        )
        _register_close(resources, "replica pool", pool.close)
        _check_startup(stop)
        eng = pool.primary.engine
        try:
            validate_draft_arch(args.draft, eng.arch)
        except ValueError as exc:
            print(f"[universal_server] error: {exc}", file=sys.stderr, flush=True)
            return 2
        tok, tok_mode = _make_tokenizer(args, eng, args.model)
        _register_close(resources, "tokenizer", tok.close)
        _check_startup(stop)
        _attach_cpu_tokenizer(args, tok, args.model)
        _check_startup(stop)
        vision_helper = None
        if args.vision_helper:
            if _vision_enabled(eng):
                print("[universal_server] primary worker has vision=1: images use the native encoder; "
                      "--vision-helper not started", file=sys.stderr, flush=True)
            elif urlsplit(args.vision_helper).scheme in ("http", "https"):
                vision_helper = VisionHelper(args.vision_helper, mode=args.vision_helper_mode)
            else:
                helper_card = (args.vision_helper_card if args.vision_helper_card is not None
                               else default_helper_card(card_groups))
                print(f"[universal_server] starting managed vision helper on card {helper_card}",
                      file=sys.stderr, flush=True)
                vision_helper = VisionHelper.managed(
                    args.vision_helper, helper_card, args.vision_helper_mode, engine_bin=args.engine_bin,
                    on_card=args.on_card, tokhelper=args.tokhelper,
                    native_tokenizer_helper=args.native_tokenizer_helper, startup_cancel=stop)
            if vision_helper is not None:
                _register_close(resources, "vision helper", vision_helper.close)
        _check_startup(stop)
        audio_helper = None
        if args.audio_helper:
            audio_helper = AudioHelper.from_spec(args.audio_helper, idle_ttl=args.audio_helper_idle_ttl,
                                                 startup_cancel=stop)
            if audio_helper.kind != "cmd":
                _register_close(resources, "audio helper", audio_helper.close)
        _check_startup(stop)
        tts_helper = None
        if args.tts_helper:
            tts_helper = TtsHelper.from_spec(args.tts_helper, idle_ttl=args.tts_helper_idle_ttl,
                                             startup_cancel=stop)
            if tts_helper.kind != "cmd":
                _register_close(resources, "TTS helper", tts_helper.close)
            _check_startup(stop)
        chat_template = _load_chat_template(args.model, eng.arch)
        sibling_video_bin = Path(args.engine_bin).expanduser().resolve().with_name(
            "arcane_ltx25.exe" if os.name == "nt" else "arcane_ltx25")
        sibling_h3_bin = Path(args.engine_bin).expanduser().resolve().with_name(
            "arcane_minimax_h3.exe" if os.name == "nt" else "arcane_minimax_h3")
        handler_cls = make_http_handler(
            pool=pool,
            tok=tok,
            tok_mode=tok_mode,
            model_name=args.model_name,
            card_groups=card_groups,
            default_card=args.card,
            strict_params=args.strict_params,
            tool_dialect=args.tool_dialect,
            qwen35_chat_framing=args.qwen35_chat_framing,
            chat_template=chat_template,
            vision_helper=vision_helper,
            audio_helper=audio_helper,
            max_live_audio_sessions=args.max_live_audio_sessions,
            video_audio=args.video_audio,
            tts_helper=tts_helper,
            cors_origins=args.cors_origins,
            max_in_flight=args.max_in_flight,
            prefix_cache_dir=args.prefix_cache_dir,
            prefix_cache_max_bytes=args.prefix_cache_max_bytes,
            video_model_dir=args.video_model_dir or None,
            video_output_dir=args.video_output_dir or None,
            video_binary=args.video_binary or (str(sibling_video_bin) if sibling_video_bin.is_file() else None),
            video_timeout=args.video_timeout,
            video_minimax_h3_binary=args.video_minimax_h3_binary or (str(sibling_h3_bin) if (sibling_h3_bin.is_file() and os.access(sibling_h3_bin, os.X_OK)) else None),
            video_minimax_h3_model_dir=args.video_minimax_h3_model_dir or None,
            video_vae_dir=args.video_vae_dir or None,
            max_slice_nums=args.max_slice_nums,
            **access,
        )
        listener = ThreadingHTTPServer((args.host, args.port), handler_cls)
        if args.exit_on_replica_exhaustion:
            listener.replica_exhausted = lambda: not stop.is_set() and pool.all_retired()
        _register_close(resources, "HTTP listener", listener.server_close)
        # A command can hold a handler in communicate() until its timeout.
        # Reap it before server_close joins handlers. Other resources follow.
        if audio_helper is not None and audio_helper.kind == "cmd":
            _register_close(resources, "audio commands", audio_helper.close)
        if tts_helper is not None and tts_helper.kind == "cmd":
            _register_close(resources, "TTS commands", tts_helper.close)
        if retry_signals:
            install_signals()
        _check_startup(stop)
        cb_lbl = "continuous-wide" if any(r.scheduler is not None for r in pool.replicas) else "single-slot"
        mtp_lbl = spec_label(eng.spec_kind, eng.mtp, eng.mtp_adaptive, eng.dflash_spec)
        print(
            f"[universal_server] Ready: {args.model_name} "
            f"({eng.arch}, mode={eng.mode}, kv={eng.kv}, wire={eng.wire}, mtp={mtp_lbl}, slots={eng.slots} [{cb_lbl}], "
            f"replicas={len(pool.replicas)} [{';'.join(card_groups)}], tok={tok_mode}) "
            f"on http://{args.host}:{args.port}",
            file=sys.stderr,
            flush=True,
        )
        srv = listener
        if not stop.is_set():
            try:
                srv.serve_forever(poll_interval=0.5)
            except _ReplicaPoolExhausted:
                if not stop.is_set():
                    print("[universal_server] ERROR all replicas retired; exiting for supervisor restart",
                          file=sys.stderr, flush=True)
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
