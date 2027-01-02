"""b70 CLI entrypoint: doctor, info, list, pull, plan, run, serve, switch, ps, stop, bench."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import __version__
from .catalog import DEEPSEEK41_ARCH, ModelEntry, discover_models, entry_to_dict, qwen4_dflash_key, resolve_model
from .cli import add_deepseek41_args, deepseek41_options
from .config import add_model_dir, config_path, load_config, remove_model_dir, save_config
from .daemon import (
    daemon_api_key, daemon_bind_allowed, daemon_state_path, process_start_ticks, remove_daemon_state, run_daemon,
    windows_stop_path,
)
from .gguf import read_gguf_meta, split_shard_total_bytes
from .tokenizer import GGUFTokenizer
from .downloader import (
    explicit_inkling2_worker,
    find_installed_inkling2_engine,
    find_installed_universal_engine,
    inkling_native_serve_supported,
    install_inkling2_release,
    pull_model,
    require_runtime,
    selected_model_files,
    universal_engine_binary,
)
from .hardware import (
    PATH_SEPARATOR, WINDOWS, check_asr_helper, check_tts_helper, executable, get_b70_home, gpu_filter_warning, process_group_options,
    report_to_dict, run_doctor, sample_gpus_with_telemetry,
)
from .planner import (
    TOOL_DIALECTS,
    VALID_PROFILES,
    VALID_QUALITIES,
    LaunchOptions,
    _is_minicpmo55_entry,
    _minicpmo55_omni_sidecars,
    build_launch_plan,
    deepseek41_flags,
    estimate_model_info,
    is_safetensors_model_dir,
    normalize_dflash_dir,
    normalize_draft,
    normalize_mtp_weights,
    normalize_ple,
    parse_ctx_size,
    pick_free_port,
    start_worker,
    validate_lora_args,
    validate_ple,
    stop_worker,
)


def _cli_cmd_name() -> str:
    """Return the user-facing CLI launcher name (e.g. b70-cli.cmd on Win11 portable ZIP)."""
    return (os.environ.get("B70_CLI_NAME") or "").strip() or "b70"


def _utf8_or_ascii(text: str, fallback: str) -> str:
    """Use ASCII fallback when stdout cannot safely carry non-ASCII text on Windows."""
    enc = getattr(sys.stdout, "encoding", None)
    if not enc:
        return text
    try:
        text.encode(enc)
    except (LookupError, UnicodeEncodeError):
        return fallback
    norm = enc.lower().replace("-", "").replace("_", "")
    if WINDOWS and norm not in ("utf8", "utf16", "utf16le", "utf16be", "utf32"):
        return fallback
    return text


def _fmt_gb(n: int) -> str:
    if not n:
        return "?"
    return f"{n / (1024**3):.1f} GB"


def _parse_cards(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip() != ""]


def _daemon_base_url(host: str, port: int) -> str:
    if host in ("0.0.0.0", ""):
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _daemon_url(port: int | None = None, host: str = "127.0.0.1") -> str:
    if port is not None:
        return _daemon_base_url(host, port)
    sf = daemon_state_path()
    if sf.is_file():
        try:
            st = json.loads(sf.read_text(encoding="utf-8"))
            return _daemon_base_url(st.get("host", "127.0.0.1"), st["port"])
        except Exception:
            pass
    return _daemon_base_url(host, 8001)


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0,
               *, api_key: str | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    key = daemon_api_key(api_key)
    if key:
        req.add_unredirected_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        try:
            detail = json.loads(body).get("error") or body
        except Exception:
            detail = body
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from None


def _add_launch_args(p: argparse.ArgumentParser, default_port: int | None = 8001) -> None:
    p.add_argument(
        "--quality",
        choices=VALID_QUALITIES,
        default="lossless",
        help="Quality/fidelity preset (default: lossless; balanced/speed opt-in).",
    )
    p.add_argument(
        "--strict-quality",
        action="store_true",
        help="Fail instead of falling back to lossless if the engine lacks the requested quality mode.",
    )
    p.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="single",
        help="Workload topology profile (default: single).",
    )
    p.add_argument("--gpus", type=int, default=None,
                   help="Number of B70 GPUs (1, 2, or 4; DeepSeek-V4.1-Flash needs exactly 6, EP=6; default: auto).")
    p.add_argument("--cards", type=str, default=None, help="Explicit comma-separated card indices (e.g. 0,1).")
    p.add_argument("--ctx", type=str, default=None, help="Context window override (e.g. 64k, 515k, 1m, 2m).")
    p.add_argument("--concurrency", type=int, default=32, help="Target concurrency for --profile concurrent.")
    p.add_argument(
        "--ctx-per-session",
        type=str,
        default="8k",
        help="Context per session for --profile concurrent (default: 8k).",
    )
    p.add_argument("--no-drafter", action="store_true", help="Disable speculative drafter / MTP (run plain target).")
    p.add_argument("--mtp", type=int, choices=tuple(range(8)), default=None, help="MTP speculative draft depth 0..7 (native b70_engine, e.g. qwen4exp).")
    p.add_argument(
        "--lookup",
        "--prompt-lookup",
        dest="lookup",
        type=int,
        choices=tuple(range(8)),
        default=None,
        help="Prompt-lookup n-gram draft depth 0..7 on native b70-universal (verified by the target model; one "
        "sequence per replica, no --mtp/--draft). 0 disables; omitted uses the engine default.",
    )
    p.add_argument("--mtp-weights", type=str, default=None, metavar="PATH", help="Override qwen4exp blk.40 MTP weights with a GGUF file, safetensors file, or HF shard directory.")
    p.add_argument("--ple", type=str, default=None, metavar="PATH", help="Standalone Engram / PLE sidecar GGUF (.gguf or .gguf_file) for DeepSeek-V4.1 or Qwen4.")
    p.add_argument(
        "--lora",
        action="append",
        default=[],
        metavar="PATH[:SCALE]",
        help="GGUF LoRA adapter PATH with optional scale (repeatable; stacks in given order, "
             "default scale 1.0). Single-card qwen35/qwen35moe on b70-universal only.",
    )
    p.add_argument(
        "--no-lora",
        action="store_true",
        help="Disable automatic attachment of a model's declared LoRA adapter.",
    )
    p.add_argument("--dflash", metavar="DIR|dblaze|dblaze-v4|radixark",
                   help="Choose a Qwen4 DFlash-2 drafter by name or local directory (1..8 slots).")
    p.add_argument("--dflash-spec", type=int, choices=range(1, 8),
                   help="Maximum drafts per step for an explicit or auto-discovered Qwen4 DFlash-2 drafter.")
    p.add_argument(
        "--draft",
        type=str,
        default=None,
        metavar="PATH",
        help="External drafter GGUF for speculative decoding on native Arcane: Gemma-4 / Qwen3.5-3.8 MTP drafters "
             "(e.g. mtp-gemma-4-26B-A4B-Q4_0.gguf, mtp-Qwen3.8-27B-Q4_0.gguf; --mtp N sets depth 0..4), the "
             "Inkling-2 or Muse Glimmer 1.5 DFlash-2 GGUF, or the DeepSeek-V4.1 DSpark drafter "
             "(--spec sets its depth). Automatic DSpark is off in Lossless mode when DeepSeek 1214 experts "
             "may stream from host memory or disk. "
             "One sequence (--slots 1).",
    )
    p.add_argument(
        "--spec",
        type=int,
        choices=range(0, 16),
        default=None,
        metavar="0..15",
        help="Muse Glimmer DFlash-2 with --draft accepts 1..15 (default 3). "
             "DeepSeek-V4.1 DSpark accepts 1..5 (default 5) or 0 for the plain target without --draft. "
             "LFM2.5 MoE (lfm2moe) with --draft accepts 1..7 (default 7 in b70_engine).",
    )
    p.add_argument("--mtp-adaptive", action="store_true", help="Enable adaptive MTP draft depth (Wave-4A).")
    p.add_argument("--mtp-tau", type=float, default=None, help="Adaptive MTP per-step confidence threshold tau.")
    p.add_argument("--mtp-tau-cum", type=float, default=None, help="Adaptive MTP cumulative confidence threshold tau_cum.")
    p.add_argument(
        "--slots",
        type=int,
        default=None,
        help="Wide-batch slot count (native b70_engine: 1..32 standard, 1..64 for DeepSeek-V4.1 on Wave-32+ "
             "bundles subject to selected engine/server capabilities; >1 enables continuous wide-batching).",
    )
    p.add_argument("--kv", choices=("f16", "q8_0", "fp4"),
                   help="KV precision override. Inkling-2 wide workers default to q8_0 for balanced/speed (use f16 to "
                        "keep 16-bit KV). DeepSeek-V4.1 accepts f16 or fp4 (fp4 is lossy and requires balanced/speed).")
    p.add_argument("--replicas", type=int, default=1, help="Number of independent data-parallel replicas (native b70_engine).")
    p.add_argument(
        "--replica-cards",
        type=str,
        default=None,
        help="Semicolon-separated disjoint card groups per replica (e.g. '0;1;2;3;4;5' or '0,1;2,3;4,5'). "
        "For Muse Glimmer, omit --cards or give the same cards in the same order.",
    )
    p.add_argument(
        "--p2p",
        choices=("auto", "off"),
        default=None,
        help="Direct GPU P2P on TP>1: auto (default, with host fallback) or off (host-staging AllReduce).",
    )
    p.add_argument(
        "--no-p2p",
        dest="p2p",
        action="store_const",
        const="off",
        help="Disable direct GPU P2P on TP>1 (alias for --p2p off).",
    )
    add_deepseek41_args(p)
    vision = p.add_mutually_exclusive_group()
    vision.add_argument("--vision", action="store_true", default="auto",
                        help="Request native vision (default: auto-attach a local mmproj when compatible).")
    vision.add_argument("--no-vision", dest="vision", action="store_false",
                        help="Disable the native vision projector.")
    p.add_argument(
        "--omni",
        action="store_true",
        default=False,
        help="Enable full native omni sidecars for MiniCPM-o 5.5 (vision + audio + TTS + token2wav; requires --slots 1).",
    )
    p.add_argument(
        "--max-slice-nums",
        type=int,
        default=None,
        metavar="1..9",
        help="MiniCPM-o 5.5 vision slice cap (1..9; defaults to 9 full-detail lossless, never silently reduced).",
    )
    p.add_argument(
        "--vision-helper",
        default=None,
        metavar="URL_OR_SPEC",
        help="Optional secondary fast OCR/UI vision model for text-only primaries: OpenAI URL or '<model.gguf>::<mmproj.gguf>' / catalog ID.",
    )
    p.add_argument(
        "--vision-helper-card",
        type=int,
        default=None,
        help="GPU card index for a managed --vision-helper sidecar (default: lowest unused card).",
    )
    p.add_argument(
        "--vision-helper-mode",
        choices=("auto", "ocr", "ui", "describe"),
        default="auto",
        help="Prompt preset for --vision-helper (default: auto).",
    )
    p.add_argument(
        "--audio-helper",
        default=None,
        metavar="URL_OR_SPEC",
        help="Optional transcriber for input_audio/audio_url parts: 'asr[:<model>]' (managed XPU/CPU "
             "Whisper/Qwen3-ASR helper), an OpenAI-compatible /v1/audio/transcriptions URL "
             "(whisper-server /inference fallback), 'whisper:[<server-bin>::]<model.bin>', or 'cmd:<template with {wav}>'.",
    )
    p.add_argument(
        "--video-audio",
        action="store_true",
        help="Transcribe each video_url soundtrack via --audio-helper and prepend it as [Video Audio].",
    )
    p.add_argument("--tts-helper", metavar="SPEC",
                   help="Speech synthesis via tts[:model[@device]], an HTTP(S) URL or cmd: with {text} and {wav}.")
    p.add_argument("--tts-helper-idle-ttl", type=float, metavar="SECONDS",
                   help="Stop the managed speech helper after this many idle seconds (default 0 keeps it running).")
    p.add_argument("--cors-origins", help="Comma-separated browser origins or * (default ARCANE_CORS_ORIGINS or *).")
    p.add_argument("--prefix-cache-dir", help="Store exact session prefixes on disk for compatible single-slot workers.")
    p.add_argument("--prefix-cache-max-bytes", type=int, help="Disk budget for --prefix-cache-dir (default 536870912).")
    p.add_argument("--tool-dialect", choices=TOOL_DIALECTS, default="auto",
                   help="Tool call format for the Arcane worker (default: derive from the model template)")
    p.add_argument("--strict-params", action="store_true", help="Reject unsupported sampling parameters")
    p.add_argument("--ctxkeeper", action="store_true", help="Opt-in: launch ctxkeeper proxy to extend long sessions.")
    p.add_argument("--ctxkeeper-port", type=int, default=None, help="Port for ctxkeeper proxy (default: port+100).")
    p.add_argument("--ctxkeeper-budget", type=int, default=24576, help="Live token budget for ctxkeeper (default: 24576).")
    p.add_argument("--ctxkeeper-recipe", choices=("agent", "qwen"), default="agent", help="ctxkeeper recipe.")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    port_help = (
        "Daemon port override (default: read the running daemon's port, or use 8001 if unknown)."
        if default_port is None else f"Bind port (default: {default_port})."
    )
    p.add_argument("--port", type=int, default=default_port, help=port_help)


def _nonnegative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer (0 disables the limit)")
    return n


def _http_options(args: argparse.Namespace) -> dict[str, Any]:
    """Keep worker options identical for direct, detached and daemon launches."""
    return {name: getattr(args, name) for name in (
        "tts_helper", "tts_helper_idle_ttl", "cors_origins", "prefix_cache_dir", "prefix_cache_max_bytes",
    ) if getattr(args, name, None) is not None}


def _opts_from_args(args: argparse.Namespace, port: int | None = None) -> LaunchOptions:
    # Resolve short names beside the target once it has been located or pulled.
    dflash = getattr(args, "dflash", None)
    return LaunchOptions(
        quality=args.quality,
        strict_quality=args.strict_quality,
        tool_dialect=args.tool_dialect,
        strict_params=args.strict_params,
        profile=args.profile,
        gpus=args.gpus,
        cards=_parse_cards(args.cards),
        ctx=parse_ctx_size(args.ctx),
        concurrency=args.concurrency,
        ctx_per_session=parse_ctx_size(args.ctx_per_session) or 8192,
        host=args.host,
        port=port if port is not None else args.port,
        use_drafter=not args.no_drafter,
        use_vision=args.vision,
        use_omni=bool(getattr(args, "omni", False)),
        max_slice_nums=getattr(args, "max_slice_nums", None),
        ctxkeeper=args.ctxkeeper,
        ctxkeeper_port=args.ctxkeeper_port,
        ctxkeeper_budget=args.ctxkeeper_budget,
        ctxkeeper_recipe=args.ctxkeeper_recipe,
        mtp=getattr(args, "mtp", None),
        mtp_weights=getattr(args, "mtp_weights", None),
        ple=normalize_ple(getattr(args, "ple", None)),
        lora=validate_lora_args(getattr(args, "lora", None)),
        use_lora=not bool(getattr(args, "no_lora", False)),
        draft=normalize_draft(getattr(args, "draft", None)),
        dflash=qwen4_dflash_key(dflash) or normalize_dflash_dir(dflash),
        dflash_spec=getattr(args, "dflash_spec", None),
        spec=getattr(args, "spec", None),
        lookup=getattr(args, "lookup", None),
        mtp_adaptive=bool(getattr(args, "mtp_adaptive", False)),
        mtp_tau=getattr(args, "mtp_tau", None),
        mtp_tau_cum=getattr(args, "mtp_tau_cum", None),
        slots=getattr(args, "slots", None),
        kv=getattr(args, "kv", None),
        replicas=int(getattr(args, "replicas", 1) or 1),
        replica_cards=getattr(args, "replica_cards", None),
        p2p=getattr(args, "p2p", None),
        vision_helper=getattr(args, "vision_helper", None),
        vision_helper_card=getattr(args, "vision_helper_card", None),
        vision_helper_mode=getattr(args, "vision_helper_mode", "auto") or "auto",
        audio_helper=getattr(args, "audio_helper", None),
        video_audio=bool(getattr(args, "video_audio", False)),
        **deepseek41_options(args),
        **_http_options(args),
    )


def _is_local_model_path(query: str) -> bool:
    """A GGUF file or a local safetensors checkpoint directory, as opposed to a catalog ID/alias."""
    p = Path(query).expanduser()
    return p.is_file() or is_safetensors_model_dir(p)


def _model_download_size(entry: ModelEntry, *, include_drafter: bool = True,
                         include_vision: bool = False, include_audio: bool = False,
                         include_tts: bool = False, include_lora: bool = True,
                         ple_override: str | None = None,
                         dflash: str | None = None) -> str:
    # Cold selection only, not remaining bytes: engine archives, cache reuse and staging are separate.
    files = list(selected_model_files(entry, include_drafter=include_drafter,
                                      include_vision=include_vision, include_audio=include_audio,
                                      include_tts=include_tts, include_lora=include_lora,
                                      ple_override=ple_override, dflash=dflash))
    if not files or any(spec.bytes_size <= 0 for spec in files):
        return "unknown size"
    return f"{sum(spec.bytes_size for spec in files) / 1024**3:.1f} GiB"


def _ensure_model_present(model_query: str, yes: bool = False, *, opts: LaunchOptions | None = None):
    ple = opts.ple if opts is not None else None
    entry = resolve_model(model_query, allow_standalone_ple=ple) if ple is not None else resolve_model(model_query)
    if ple is not None:
        ple = validate_ple(entry, ple)
    embedded_mtp = bool(opts is not None and opts.mtp and not opts.draft)
    if entry.engine == "inkling2":
        # Reject an incompatible override before a download prompt or detached daemon spawn.
        explicit_inkling2_worker(entry.architecture)
    if entry.local_path:
        # Surface errors here even for a detached serve, before spawning it.
        if opts is not None and entry.engine == "b70-universal":
            require_runtime(entry, find_installed_universal_engine(), embedded_mtp=embedded_mtp)
        return entry
    dflash = opts.dflash if opts is not None else None
    include_drafter = opts.use_drafter if opts is not None else True
    include_lora = opts.use_lora if opts is not None else True
    include_omni = bool(opts is not None and opts.use_omni)
    include_vision = bool(opts is not None and (opts.use_vision is True or include_omni))
    include_audio = include_omni
    include_tts = include_omni
    if (opts is not None and entry.engine == "b70-universal"
            and (entry.architecture.lower() == "muse-glimmer"
                 or (entry.architecture.lower() == DEEPSEEK41_ARCH and opts.spec == 0))):
        # An implicit download should only fetch the files used by this launch.
        # Muse requires a local --draft path. Explicit pulls can fetch the pinned file.
        include_drafter = False
    if not yes:
        size_str = _model_download_size(
            entry, include_drafter=include_drafter,
            include_vision=include_vision, include_audio=include_audio,
            include_tts=include_tts, include_lora=include_lora,
            ple_override=ple, dflash=dflash,
        ) + " selected model files before cache reuse"
        if not sys.stdin.isatty():
            message = f"Model '{entry.id}' is not installed locally ({size_str}). "
            if embedded_mtp:
                # pull has no flag for the embedded MTP runtime check.
                raise FileNotFoundError(message + "Rerun the original command with --yes to download automatically.")
            cmd_parts = [_cli_cmd_name(), "pull", entry.id]
            if not include_drafter:
                cmd_parts.append("--no-drafter")
            if not include_lora:
                cmd_parts.append("--no-lora")
            if dflash:
                cmd_parts.extend(["--dflash", dflash])
            if include_omni:
                cmd_parts.append("--omni")
            elif include_vision:
                cmd_parts.append("--vision")
            if ple is not None:
                cmd_parts.extend(["--ple", ple])
                command = subprocess.list2cmdline(cmd_parts) if WINDOWS else shlex.join(cmd_parts)
            else:
                command = f"'{shlex.join(cmd_parts)}'"
            raise FileNotFoundError(message + f"Run {command} or pass --yes to download automatically.")
        ans = input(f"Model '{entry.id}' not found locally ({size_str}). Download now? [Y/n] ").strip().lower()
        if ans and ans not in ("y", "yes"):
            raise SystemExit(1)
    if opts is None:
        return pull_model(entry)
    extra = {"ple_override": ple} if ple is not None else {}
    if dflash is not None:
        extra["dflash"] = dflash
    if embedded_mtp:
        extra["embedded_mtp"] = True
    if include_audio:
        extra["include_audio"] = True
    if include_tts:
        extra["include_tts"] = True
    if not include_lora:
        extra["include_lora"] = False
    return pull_model(
        entry,
        include_drafter=include_drafter,
        include_vision=include_vision,
        **extra,
    )


def _stream_chat(base_url: str, model: str, messages: list[dict[str, str]], max_tokens: int = 512,
                 *, reasoning_effort: str | None = None) -> tuple[str, dict[str, Any]]:
    """Stream a chat request and return the visible reply and timing statistics."""
    request = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if reasoning_effort is not None:
        request["reasoning_effort"] = reasoning_effort
    body = json.dumps(request).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    out_toks = 0
    in_think = False
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = ev.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or ""
            piece = delta.get("content") or ""
            if rc:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                out_toks += 1
                if not in_think:
                    in_think = True
                    print("[think] ", end="", flush=True)
                print(rc, end="", flush=True)
            if piece:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if in_think:
                    in_think = False
                    print("\n", end="", flush=True)
                out_toks += 1
                chunks.append(piece)
                print(piece, end="", flush=True)
    t1 = time.perf_counter()
    print("", flush=True)
    ttft_ms = round(((first_tok_t or t1) - t0) * 1000.0, 1)
    gen_s = max(1e-6, t1 - (first_tok_t or t0))
    return "".join(chunks), {
        "chunks": out_toks,
        "ttft_ms": ttft_ms,
        "total_s": round(t1 - t0, 3),
        "decode_chunks_per_s": round(out_toks / gen_s, 2) if out_toks > 1 else 0.0,
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    ink_dir = find_installed_inkling2_engine()
    univ_err: str | None = None
    try:
        univ_dir = find_installed_universal_engine()
    except FileNotFoundError as exc:
        univ_dir = None
        univ_err = str(exc)
    # Some older unified bundles still use server.py. Follow the planner's
    # capability check, including its native-only explicit worker override.
    legacy_inkling = bool(ink_dir and not os.environ.get("B70_UNIVERSAL_ENGINE_BIN")
                          and not inkling_native_serve_supported(ink_dir))
    rep = run_doctor(
        legacy_inkling=legacy_inkling,
        selected_engine_root=univ_dir,
        selected_engine_error=univ_err,
    )
    if getattr(args, "fix", False) and (WINDOWS or legacy_inkling) and not rep.server_python:
        venv_dir = get_b70_home() / "venv"
        print(f"Bootstrapping server Python venv in {venv_dir} (aiohttp, jinja2, pillow)...", file=sys.stderr)
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
        subprocess.run(
            [str(venv_dir / ("Scripts/pip.exe" if WINDOWS else "bin/pip")), "install", "-q", "aiohttp", "jinja2", "pillow"],
            check=True,
        )
        rep = run_doctor(
            legacy_inkling=legacy_inkling,
            selected_engine_root=univ_dir,
            selected_engine_error=univ_err,
        )
    # Only the explicit doctor command needs the optional speech helper probes.
    # Daemon status requests also use run_doctor().
    rep.asr_helper = check_asr_helper(univ_dir or ink_dir)
    rep.tts_helper = check_tts_helper(univ_dir or ink_dir)
    doc_dict = report_to_dict(rep, verbose=bool(getattr(args, "verbose", False)))
    if args.json:
        print(json.dumps(doc_dict, indent=2))
        return 0
    print(f"b70 v{__version__} — System & Hardware Doctor")
    print("=" * 56)
    print(f"OS / Kernel   : {rep.os_name}")
    if not WINDOWS:
        print(f"glibc         : {rep.glibc_version} ({'OK >= 2.39' if rep.glibc_ok else 'WARN < 2.39'})")
    print(f"Host RAM      : {rep.ram_avail_gib:.1f} GiB available / {rep.ram_total_gib:.1f} GiB total")
    hc_env = doc_dict["host_cache_env"]
    print(f"Host Cache    : B70_HOST_CACHE_MB={hc_env['b70_host_cache_mb'] or 'default (1024 MiB)'} | Inkling {hc_env['inkling_effective_knob']}: {hc_env['inkling_effective_summary']}")
    if rep.swap_free_gib is None or rep.swap_total_gib is None:
        print("Host swap     : unknown")
    elif not rep.swap_total_gib:
        print("Host swap     : disabled")
    else:
        print(f"Host swap     : {rep.swap_free_gib:.1f} GiB free / {rep.swap_total_gib:.1f} GiB total")
    print(f"Disk Free     : {rep.disk_free_gib:.1f} GiB in {get_b70_home()}")
    missing = "not found (check oneAPI PATH)" if WINDOWS else "not found (included in the B70 runtime download)"
    if rep.selected_engine_error:
        host_note = f"; host SYCL at {rep.host_sycl_path}" if rep.host_sycl_path else ""
        sycl_line = f"INVALID SELECTION ({rep.selected_engine_error}{host_note})"
    elif rep.selected_bundle_sycl_path:
        sycl_line = f"OK ({rep.selected_bundle_sycl_path}) [selected bundle]"
    elif rep.host_sycl_path:
        if rep.selected_engine_root:
            sycl_line = f"HOST FALLBACK ({rep.host_sycl_path}; selected bundle missing bundled SYCL)"
        else:
            sycl_line = f"OK ({rep.host_sycl_path})"
    elif rep.sycl_ok and rep.sycl_lib_path:
        sycl_line = f"OK ({rep.sycl_lib_path})"
    else:
        sycl_line = missing
    print(f"SYCL Runtime  : {sycl_line}")
    print(f"Level Zero    : {rep.ze_loader or 'loader not found'}")
    print(f"Intel GPU     : {rep.ze_intel_gpu or 'driver library not found'} (NEO package {rep.neo_version or 'unknown'})")
    if ink_dir and univ_dir and ink_dir.resolve() == univ_dir.resolve():
        print(f"B70 Runtime   : OK ({ink_dir.name})")
    else:
        absent = "set B70_ENGINE_DIR to a native bundle" if WINDOWS else "auto-download on demand"
        univ_status = f"OK ({univ_dir.name})" if univ_dir else (f"INVALID ({rep.selected_engine_error})" if rep.selected_engine_error else absent)
        print(f"Engines       : inkling2={'OK (' + ink_dir.name + ')' if ink_dir else absent} | b70-universal={univ_status}")
    if legacy_inkling:
        print(f"Server Python : {rep.server_python or 'missing aiohttp or jinja2 for legacy Inkling'}")
    else:
        print("Server Python : Arcane uses the Python standard library")
    print(f"llama-server  : {rep.llama_server or 'not found (Tier-2 universal fallback optional)'}")
    print(f"ctxkeeper     : {rep.ctxkeeper_path or 'not found (optional)'}")
    print(f"FFmpeg        : {rep.ffmpeg or 'not found'} | ffprobe {rep.ffprobe or 'not found'} (optional)")
    print(f"ASR helper    : {rep.asr_helper['detail']} (optional)")
    print(f"TTS helper    : {rep.tts_helper['detail']} (optional)")
    print(f"Intel GPUs    : {len(rep.gpus)} detected ({rep.b70_count} Arc Pro B70, {len(rep.free_b70_cards)} free)")
    if rep.gpus and not rep.gpus[0].pci_slot.startswith("level_zero:"):
        print("  PCI inventory IDs (not verified runtime ordinals):")
    for g in rep.gpus:
        state = f"BUSY ({g.owner})" if g.busy else "FREE"
        print(f"  [{g.index}] {g.pci_slot}  {g.name}  — {state}")
        aperture = "unknown"
        if g.bar_aperture_bytes:
            aperture = f"{g.bar_aperture_bytes / 1024**3:g} GiB"
            if g.full_bar is not None:
                aperture += " (full VRAM)" if g.full_bar else " (limited)"
        print(f"      PCIe Resizable BAR aperture  {aperture}")
    if rep.warnings:
        print("\nWarnings:")
        for w in rep.warnings:
            print(f"  ! {w}")
    if rep.fixes:
        print("\nSuggested Fixes:")
        for f in rep.fixes:
            print(f"  $ {f}")
    checks_v2 = doc_dict.get("checks_v2") or []
    flagged_v2 = [c for c in checks_v2 if c.get("status") in ("warn", "fail")]
    if flagged_v2:
        print("\nDoctor v2 Checks:")
        for c in flagged_v2:
            print(f"  [{c['status']}] {c['id']}: {c['summary']}")
            if c.get("remediation"):
                print(f"      -> {c['remediation']}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    entries = discover_models()
    if args.json:
        print(json.dumps([entry_to_dict(e) for e in entries], indent=2))
        return 0

    t1 = [e for e in entries if e.tier == 1]
    t2 = [e for e in entries if e.tier != 1]

    print("Tier 1 — B70-Optimized Custom Engines (Featured)")
    print("-" * 78)
    for e in t1:
        status = (f"[installed {_fmt_gb(e.size_bytes)}]" if e.local_path
                  else f"[default model files: {_model_download_size(e)}]")
        extras = []
        if e.drafter_path:
            extras.append("drafter:" + Path(e.drafter_path).name.split("-")[0])
        if e.vision_path:
            extras.append("vision")
        if e.local_path and _is_minicpmo55_entry(e):
            sidecars = _minicpmo55_omni_sidecars(e)
            if e.vision_path and all(sidecars.get(k) is not None for k in ("audio", "tts", "tts_projector", "token2wav")):
                extras.append("omni")
        extra_s = f" ({', '.join(extras)})" if extras else ""
        print(f"  {e.id:<26} {status:<20} engine={e.engine}{extra_s}")
        if e.verified_tps:
            print(f"    verified: {e.verified_tps}")

    print("\nTier 2 — Universal GGUF Models (llama-server fallback)")
    print("-" * 78)
    for e in t2:
        status = f"[installed {_fmt_gb(e.size_bytes)}]" if e.local_path else "[not downloaded]"
        print(f"  {e.id:<26} {status:<20} arch={e.architecture}  engine={e.engine}")
    print(f"\nTip: Run any local GGUF directly with: {_cli_cmd_name()} run /path/to/model.gguf")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    if not args.engine_only:
        if args.tarball is not None:
            raise ValueError("Use --engine-only with --tarball; no files were downloaded.")
        if args.force:
            raise ValueError("Use --engine-only with --force; no files were downloaded.")
    if args.engine_only:
        if getattr(args, "dflash", None) is not None:
            raise ValueError("--dflash requires a Qwen4 model, incompatible with --engine-only")
        path = install_inkling2_release(
            force=args.force,
            local_tarball=Path(args.tarball) if args.tarball else None,
        )
        print(f"Installed engine plugin to {path}")
        if args.tarball:
            print("To serve Inkling with this local build:")
            if WINDOWS:
                escaped = str(path.resolve()).replace("'", "''")
                print(f"  $env:B70_ENGINE_DIR = '{escaped}'")
                print(f"  {_cli_cmd_name()} serve inkling-2-mini")
            else:
                print(f"  B70_ENGINE_DIR={shlex.quote(str(path.resolve()))} {_cli_cmd_name()} serve inkling-2-mini")
        return 0
    if not args.model:
        raise SystemExit(f"Specify a model id (e.g. '{_cli_cmd_name()} pull inkling-2-mini') or pass --engine-only")
    entry = resolve_model(args.model)
    ple = validate_ple(entry, getattr(args, "ple", None)) if getattr(args, "ple", None) is not None else None
    extra = {"ple_override": ple} if ple is not None else {}
    if getattr(args, "dflash", None) is not None:
        extra["dflash"] = args.dflash
    omni = getattr(args, "omni", False)
    if getattr(args, "audio", False) or omni:
        extra["include_audio"] = True
    if getattr(args, "tts", False) or omni:
        extra["include_tts"] = True
    if getattr(args, "no_lora", False):
        extra["include_lora"] = False
    pull_model(
        entry,
        models_dir=Path(args.models_dir) if args.models_dir else None,
        include_drafter=not args.no_drafter,
        include_vision=args.vision or omni,
        include_engine=not args.no_engine,
        **extra,
    )
    print(f"Ready: {entry.id} -> {entry.local_path}")
    print(f"Try: {_cli_cmd_name()} run {entry.id}")
    if entry.architecture == "muse-glimmer" and not args.no_drafter and entry.drafter_path:
        flag = ["--draft", str(entry.drafter_path)]
        print("To enable DFlash-2, add " + (subprocess.list2cmdline(flag) if WINDOWS else shlex.join(flag)))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Preview the worker command without starting a model or exposing its environment."""
    opts = _opts_from_args(args)
    entry = resolve_model(args.model, allow_standalone_ple=opts.ple) if opts.ple is not None else resolve_model(args.model)
    plan = build_launch_plan(entry, opts)
    try:
        if plan.quality_warning:
            print(f"WARNING: {plan.quality_warning}", file=sys.stderr)
        print(plan.topology_label)
        print(plan.fidelity_badge)
        hcb = getattr(plan, "host_cache_budget", None)
        if isinstance(hcb, dict) and isinstance(hcb.get("model_snapshot_budget"), dict):
            msb = hcb["model_snapshot_budget"]
            est_mib = msb.get("estimated_candidate_mib")
            skip_r = msb.get("cap_skip_reason")
            est_bit = f" | est_candidate={est_mib} MiB" if est_mib is not None else ""
            skip_bit = f" | skip_reason={skip_r}" if skip_r else ""
            print(
                f"Inkling Snap  : {msb.get('effective_env_var')}={msb.get('effective_cap_mib')} MiB/replica "
                f"(source={msb.get('source')}, agg={msb.get('aggregate_planned_commitment_mib')} MiB{est_bit}{skip_bit})",
            )
        print(subprocess.list2cmdline(plan.command) if WINDOWS else shlex.join(plan.command))
        return 0
    finally:
        plan.cleanup_temp_files()


def cmd_run(args: argparse.Namespace) -> int:
    opts = _opts_from_args(args)
    entry = _ensure_model_present(args.model, yes=args.yes, opts=opts)
    if opts.port == 8001:
        opts.port = pick_free_port("127.0.0.1")
    plan = handle = None
    try:
        plan = build_launch_plan(entry, opts)

        if plan.quality_warning:
            print(f"WARNING: {plan.quality_warning}", file=sys.stderr)
        hcb = getattr(plan, "host_cache_budget", None)
        if isinstance(hcb, dict) and isinstance(hcb.get("model_snapshot_budget"), dict):
            msb = hcb["model_snapshot_budget"]
            est_mib = msb.get("estimated_candidate_mib")
            skip_r = msb.get("cap_skip_reason")
            est_bit = f" | est_candidate={est_mib} MiB" if est_mib is not None else ""
            skip_bit = f" | skip_reason={skip_r}" if skip_r else ""
            print(
                f"Inkling Snap  : {msb.get('effective_env_var')}={msb.get('effective_cap_mib')} MiB/replica "
                f"(source={msb.get('source')}, agg={msb.get('aggregate_planned_commitment_mib')} MiB{est_bit}{skip_bit})",
                file=sys.stderr,
            )
        print(
            f"Starting {plan.model_id} [{plan.backend}, Tier {plan.tier}] | {plan.topology_label} | ctx={plan.ctx}",
            file=sys.stderr,
        )
        print(f"  Fidelity : [{plan.fidelity_badge}]", file=sys.stderr)

        handle = start_worker(plan)
        confirmed_badge = getattr(handle, "confirmed_fidelity_badge", None)
        if isinstance(confirmed_badge, str) and confirmed_badge != plan.fidelity_badge:
            print(f"  Confirmed: [{confirmed_badge}]", file=sys.stderr)
        target_url = handle.ctxkeeper_url() or handle.base_url()
        chat_model = f"{plan.model_id}-chat" if (plan.backend == "inkling2" and args.no_thinking) else plan.model_id
        if args.prompt:
            _, stats = _stream_chat(
                target_url,
                chat_model,
                [{"role": "user", "content": args.prompt}],
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
            )
            print(
                f"\n[stats: ttft={stats['ttft_ms']} ms | total={stats['total_s']} s | chunks={stats['chunks']}]",
                file=sys.stderr,
            )
            return 0

        print(f"Ready at {target_url}/v1 (type '/exit' or Ctrl-D to quit)\n", file=sys.stderr)
        history: list[dict[str, str]] = []
        while True:
            try:
                user_in = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("", file=sys.stderr)
                break
            if not user_in:
                continue
            if user_in in ("/exit", "/quit", "exit", "quit"):
                break
            if user_in == "/clear":
                history.clear()
                print("(conversation cleared)", file=sys.stderr)
                continue
            history.append({"role": "user", "content": user_in})
            print("ai> ", end="", flush=True)
            reply, stats = _stream_chat(target_url, chat_model, history, max_tokens=args.max_tokens,
                                        reasoning_effort=args.reasoning_effort)
            history.append({"role": "assistant", "content": reply})
            print(f"  [ttft {stats['ttft_ms']} ms | {stats['total_s']} s]", file=sys.stderr)
        return 0
    finally:
        if handle is not None:
            stop_worker(handle)
        elif plan is not None:
            plan.cleanup_temp_files()


def cmd_serve(args: argparse.Namespace) -> int:
    key = daemon_api_key(args.api_key)
    if not daemon_bind_allowed(args.host, key, args.allow_unauthenticated):
        return 2
    if args.port is None:
        port = load_config()["default_port"]
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(
                f"default_port must be an integer from 1 to 65535; fix it with {_cli_cmd_name()} config set default_port <port>."
            )
        args.port = port

    if getattr(args, "spec", None) is not None and not args.model:
        raise ValueError("--spec requires an initial model for serve")
    mtp_weights = normalize_mtp_weights(getattr(args, "mtp_weights", None))
    if mtp_weights is not None and not args.model:
        raise ValueError("--mtp-weights requires an initial model for serve")
    ple = normalize_ple(getattr(args, "ple", None))
    if ple is not None and not args.model:
        raise ValueError("--ple requires an initial model for serve")
    lora_specs = validate_lora_args(getattr(args, "lora", None))
    use_lora = not bool(getattr(args, "no_lora", False))
    if not use_lora and lora_specs:
        raise ValueError("--lora cannot be combined with --no-lora; pass only one")
    if lora_specs and not args.model:
        raise ValueError("--lora requires an initial model for serve")
    if not use_lora and not args.model:
        raise ValueError("--no-lora requires an initial model for serve")
    draft = normalize_draft(getattr(args, "draft", None))
    if draft is not None and not args.model:
        raise ValueError("--draft requires an initial model for serve")
    if getattr(args, "dflash", None) is not None and not args.model:
        raise ValueError("--dflash requires an initial model for serve")
    if getattr(args, "dflash_spec", None) is not None and not args.model:
        raise ValueError("--dflash-spec requires an initial model for serve")
    if getattr(args, "lookup", None) is not None and not args.model:
        raise ValueError("--lookup requires an initial model for serve")
    dsv41_opts = deepseek41_options(args)
    if dsv41_opts and not args.model:
        flag = next(iter(dsv41_opts)).replace("_", "-")
        raise ValueError(f"--{flag} requires an initial model for serve")
    http_options = _http_options(args)
    if http_options and not args.model:
        flag = next(iter(http_options)).replace("_", "-")
        raise ValueError(f"--{flag} requires an initial model for serve")
    if args.max_in_flight:
        http_options["max_in_flight"] = args.max_in_flight
    if not args.model and (
        args.tool_dialect != "auto"
        or args.strict_params
        or bool(getattr(args, "omni", False))
        or getattr(args, "max_slice_nums", None) is not None
        or getattr(args, "vision_helper", None) is not None
        or getattr(args, "vision_helper_card", None) is not None
        or getattr(args, "vision_helper_mode", "auto") != "auto"
        or getattr(args, "audio_helper", None) is not None
        or bool(getattr(args, "video_audio", False))
    ):
        raise ValueError("--tool-dialect, --strict-params, and multimodal helper flags apply to a model load; supply a model for serve")
    initial_load = None
    if args.model:
        opts = _opts_from_args(args)
        entry = _ensure_model_present(args.model, yes=args.yes, opts=opts)
        initial_load = {
            "model": entry.local_path if _is_local_model_path(args.model) else entry.id,
            "quality": args.quality,
            "strict_quality": args.strict_quality,
            "tool_dialect": args.tool_dialect,
            "strict_params": args.strict_params,
            "profile": args.profile,
            "gpus": args.gpus,
            "cards": opts.cards,
            "ctx": args.ctx,
            "concurrency": args.concurrency,
            "ctx_per_session": args.ctx_per_session,
            "use_drafter": opts.use_drafter,
            "use_vision": opts.use_vision,
            "use_omni": opts.use_omni,
            "max_slice_nums": opts.max_slice_nums,
            "ctxkeeper": args.ctxkeeper,
            "ctxkeeper_port": args.ctxkeeper_port,
            "ctxkeeper_budget": args.ctxkeeper_budget,
            "ctxkeeper_recipe": args.ctxkeeper_recipe,
            "mtp": args.mtp,
            "mtp_weights": mtp_weights,
            "ple": ple,
            "draft": draft,
            "dflash": (
                normalize_dflash_dir(opts.dflash, model_path=entry.local_path, architecture=entry.architecture)
                if opts.dflash is not None else None
            ),
            "dflash_spec": opts.dflash_spec,
            "spec": opts.spec,
            "lookup": getattr(args, "lookup", None),
            "mtp_adaptive": args.mtp_adaptive,
            "mtp_tau": args.mtp_tau,
            "mtp_tau_cum": args.mtp_tau_cum,
            "slots": args.slots,
            "kv": opts.kv,
            "replicas": args.replicas,
            "replica_cards": args.replica_cards,
            "p2p": getattr(args, "p2p", None),
            "vision_helper": getattr(args, "vision_helper", None),
            "vision_helper_card": getattr(args, "vision_helper_card", None),
            "vision_helper_mode": getattr(args, "vision_helper_mode", "auto"),
            "audio_helper": getattr(args, "audio_helper", None),
            "video_audio": bool(getattr(args, "video_audio", False)),
            "use_lora": opts.use_lora,
            **({"lora": lora_specs} if lora_specs else {}),
            **dsv41_opts,
            **http_options,
        }

    if args.daemon:
        # Spawn detached background daemon and wait until /admin/status responds
        log_dir = get_b70_home() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        dlog = log_dir / "b70d.log"
        cmd = [sys.executable, "-m", "b70_cli.main", "serve", "--host", args.host, "--port", str(args.port)]
        if args.allow_unauthenticated:
            cmd.append("--allow-unauthenticated")
        if args.model:
            cmd.append(args.model)
        cmd.extend(["--quality", args.quality, "--profile", args.profile])
        if args.strict_quality:
            cmd.append("--strict-quality")
        if args.tool_dialect != "auto":
            cmd.extend(["--tool-dialect", args.tool_dialect])
        if args.strict_params:
            cmd.append("--strict-params")
        if args.gpus is not None:
            cmd.extend(["--gpus", str(args.gpus)])
        if args.cards:
            cmd.extend(["--cards", args.cards])
        if args.ctx:
            cmd.extend(["--ctx", args.ctx])
        cmd.extend(["--concurrency", str(args.concurrency), "--ctx-per-session", args.ctx_per_session])
        if args.no_drafter:
            cmd.append("--no-drafter")
        if args.mtp is not None:
            cmd.extend(["--mtp", str(args.mtp)])
        if mtp_weights is not None:
            cmd.extend(["--mtp-weights", mtp_weights])
        if ple is not None:
            cmd.extend(["--ple", ple])
        if not use_lora:
            cmd.append("--no-lora")
        for lora_spec in lora_specs:
            cmd.extend(["--lora", lora_spec])
        if draft is not None:
            cmd.extend(["--draft", draft])
        if initial_load and initial_load["dflash"] is not None:
            cmd.extend(["--dflash", initial_load["dflash"]])
        if initial_load and initial_load["dflash_spec"] is not None:
            cmd.extend(["--dflash-spec", str(initial_load["dflash_spec"])])
        if initial_load and initial_load["spec"] is not None:
            cmd.extend(["--spec", str(initial_load["spec"])])
        if getattr(args, "lookup", None) is not None:
            cmd.extend(["--lookup", str(args.lookup)])
        if args.mtp_adaptive:
            cmd.append("--mtp-adaptive")
        if args.mtp_tau is not None:
            cmd.extend(["--mtp-tau", str(args.mtp_tau)])
        if args.mtp_tau_cum is not None:
            cmd.extend(["--mtp-tau-cum", str(args.mtp_tau_cum)])
        if args.slots is not None:
            cmd.extend(["--slots", str(args.slots)])
        if getattr(args, "kv", None) is not None:
            cmd.extend(["--kv", args.kv])
        if args.replicas and args.replicas > 1:
            cmd.extend(["--replicas", str(args.replicas)])
        if args.replica_cards:
            cmd.extend(["--replica-cards", args.replica_cards])
        if getattr(args, "p2p", None) is not None:
            cmd.extend(["--p2p", args.p2p])
        if args.model:
            cmd.extend(deepseek41_flags(opts))
        if args.vision != "auto":
            cmd.append("--vision" if args.vision else "--no-vision")
        if getattr(args, "omni", False):
            cmd.append("--omni")
        if getattr(args, "max_slice_nums", None) is not None:
            cmd.extend(["--max-slice-nums", str(args.max_slice_nums)])
        if getattr(args, "vision_helper", None) is not None:
            cmd.extend(["--vision-helper", args.vision_helper])
        if getattr(args, "vision_helper_card", None) is not None:
            cmd.extend(["--vision-helper-card", str(args.vision_helper_card)])
        if getattr(args, "vision_helper_mode", "auto") != "auto":
            cmd.extend(["--vision-helper-mode", args.vision_helper_mode])
        if getattr(args, "audio_helper", None) is not None:
            cmd.extend(["--audio-helper", args.audio_helper])
        if getattr(args, "video_audio", False):
            cmd.append("--video-audio")
        for name, value in http_options.items():
            cmd.extend(["--" + name.replace("_", "-"), str(value)])
        if args.ctxkeeper:
            cmd.append("--ctxkeeper")
            if args.ctxkeeper_port is not None:
                cmd.extend(["--ctxkeeper-port", str(args.ctxkeeper_port)])
            cmd.extend(["--ctxkeeper-budget", str(args.ctxkeeper_budget)])
            cmd.extend(["--ctxkeeper-recipe", args.ctxkeeper_recipe])
        if args.auto_switch:
            cmd.append("--auto-switch")
        if args.yes:
            cmd.append("--yes")

        env = dict(os.environ)
        if key:
            env["B70_API_KEY"] = key
        cli_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = cli_root + (PATH_SEPARATOR + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = None
        try:
            with dlog.open("ab") as fh:
                proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, **process_group_options())
            url = f"{_daemon_base_url(args.host, args.port)}/admin/status"
            deadline = time.monotonic() + 300.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Daemon exited early (rc={proc.returncode}). See {dlog}")
                try:
                    st = _http_json(url, timeout=2.0, api_key=key)
                except (OSError, RuntimeError, ValueError):
                    time.sleep(0.5)
                    continue
                if st.get("daemon", {}).get("pid", proc.pid) != proc.pid:
                    raise RuntimeError(f"A different daemon is listening at {url}")
                if not args.model or st.get("active"):
                    print(f"b70d running (pid={proc.pid}) at http://{args.host}:{args.port} (log: {dlog})")
                    if st.get("active"):
                        a = st["active"]
                        print(f"  Active   : {a['model']} ({a['backend']}, {a['topology']})")
                        print(f"  Fidelity : [{a['fidelity_badge']}]")
                    return 0
                time.sleep(0.5)
            raise TimeoutError(f"Timed out waiting for b70d at {url}. See {dlog}")
        except BaseException:
            if proc is not None and proc.poll() is None:
                # Let the daemon unwind its workers before returning.
                if WINDOWS:
                    try:
                        windows_stop_path(proc.pid, process_start_ticks(proc.pid)).touch()
                    except ProcessLookupError:
                        pass
                else:
                    proc.terminate()
                proc.wait(timeout=30)
            raise

    return run_daemon(
        host=args.host,
        port=args.port,
        initial_load=initial_load,
        auto_switch=args.auto_switch,
        max_in_flight=args.max_in_flight,
        api_key=key,
        allow_unauthenticated=args.allow_unauthenticated,
    )


def cmd_switch(args: argparse.Namespace) -> int:
    url = _daemon_url(args.port)
    dflash = getattr(args, "dflash", None)
    dflash_key = qwen4_dflash_key(dflash)
    lora_specs = validate_lora_args(getattr(args, "lora", None))
    model_arg = args.model
    # Named drafters and their targets belong to the daemon's model search roots.
    model_path = Path(model_arg).expanduser()
    if model_path.exists() and (not dflash_key or not model_path.is_absolute()):
        model_arg = str(model_path.resolve())
    use_lora = not bool(getattr(args, "no_lora", False))
    if not use_lora and lora_specs:
        raise ValueError("--lora cannot be combined with --no-lora; pass only one")
    payload = {
        "model": model_arg,
        "slot": getattr(args, "alias", None),
        "keep_existing": bool(getattr(args, "keep_existing", False)),
        "quality": args.quality,
        "strict_quality": args.strict_quality,
        "tool_dialect": args.tool_dialect,
        "strict_params": args.strict_params,
        "profile": args.profile,
        "gpus": args.gpus,
        "cards": _parse_cards(args.cards),
        "ctx": args.ctx,
        "concurrency": args.concurrency,
        "ctx_per_session": args.ctx_per_session,
        "use_drafter": not args.no_drafter,
        "use_vision": args.vision,
        "use_omni": bool(getattr(args, "omni", False)),
        "max_slice_nums": getattr(args, "max_slice_nums", None),
        "ctxkeeper": args.ctxkeeper,
        "ctxkeeper_port": args.ctxkeeper_port,
        "ctxkeeper_budget": args.ctxkeeper_budget,
        "ctxkeeper_recipe": args.ctxkeeper_recipe,
        "mtp": args.mtp,
        "mtp_weights": normalize_mtp_weights(getattr(args, "mtp_weights", None)),
        "ple": normalize_ple(getattr(args, "ple", None)),
        "draft": normalize_draft(getattr(args, "draft", None)),
        "dflash": dflash_key or normalize_dflash_dir(dflash),
        "dflash_spec": getattr(args, "dflash_spec", None),
        "spec": getattr(args, "spec", None),
        "lookup": getattr(args, "lookup", None),
        "mtp_adaptive": args.mtp_adaptive,
        "mtp_tau": args.mtp_tau,
        "mtp_tau_cum": args.mtp_tau_cum,
        "slots": args.slots,
        "kv": getattr(args, "kv", None),
        "replicas": args.replicas,
        "replica_cards": args.replica_cards,
        "p2p": getattr(args, "p2p", None),
        "vision_helper": getattr(args, "vision_helper", None),
        "vision_helper_card": getattr(args, "vision_helper_card", None),
        "vision_helper_mode": getattr(args, "vision_helper_mode", "auto"),
        "audio_helper": getattr(args, "audio_helper", None),
        "video_audio": bool(getattr(args, "video_audio", False)),
        "use_lora": use_lora,
        **({"lora": lora_specs} if lora_specs else {}),
        **deepseek41_options(args),
        **_http_options(args),
    }
    if args.max_in_flight is not None:
        payload["max_in_flight"] = args.max_in_flight
    res = _http_json(f"{url}/admin/models/load", payload=payload, timeout=320.0)
    slots = res.get("slots") or ([res["active"]] if res.get("active") else [])
    target_slot = payload.get("slot")
    chosen = next((s for s in slots if s.get("slot") == target_slot), slots[-1] if slots else {})
    verb = "Loaded slot" if payload["keep_existing"] else "Switched"
    print(f"{verb} {url} -> {chosen.get('slot', chosen.get('model'))} ({chosen.get('backend')}, {chosen.get('topology')}) [{len(slots)} slot(s) active]")
    print(f"  Fidelity : [{chosen.get('fidelity_badge')}]")
    if chosen.get("quality_warning"):
        print(f"  Warning  : {chosen['quality_warning']}")
    if chosen.get("ctxkeeper_url"):
        print(f"  ctxkeeper: {chosen['ctxkeeper_url']}/v1  (inline: {chosen.get('slot', chosen.get('model'))}+ctx)")
    return 0


def cmd_unload(args: argparse.Namespace) -> int:
    url = _daemon_url(args.port)
    payload: dict[str, Any] = {"all": True} if (not args.slot or args.slot == "all") else {"slot": args.slot}
    res = _http_json(f"{url}/admin/models/unload", payload=payload, timeout=30.0)
    rem = res.get("slots") or []
    print(f"Unloaded {args.slot or 'all'}. Remaining active slots: {[s.get('slot') for s in rem]}")
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    url = _daemon_url(args.port)
    if args.action == "list":
        res = _http_json(f"{url}/admin/library", timeout=10.0)
        print(json.dumps(res, indent=2))
        return 0
    if args.action == "save":
        if not args.name:
            raise SystemExit("Usage: b70 cache save <name>")
        res = _http_json(f"{url}/admin/save", payload={"name": args.name}, timeout=30.0)
        print(json.dumps(res, indent=2))
        return 0
    raise SystemExit(f"Unknown cache action: {args.action}")


def cmd_ui(args: argparse.Namespace) -> int:
    url = f"{_daemon_url(args.port)}/ui"
    print(f"b70d Live Dashboard: {url}")
    return 0


def cmd_ps(args: argparse.Namespace) -> int:
    url = _daemon_url(args.port)
    try:
        st = _http_json(f"{url}/admin/status", timeout=3.0)
    except Exception:
        print("No b70 daemon running.")
        return 0
    if args.json:
        print(json.dumps(st, indent=2))
        return 0
    d = st["daemon"]
    print(f"b70d pid={d['pid']}  http://{d['host']}:{d['port']}  dashboard=/ui  uptime={d['uptime_s']}s  auto_switch={d['auto_switch']}")
    slots = st.get("slots") or ([st["active"]] if st.get("active") else [])
    if slots:
        for a in slots:
            slot_lbl = a.get("slot") or a["model"]
            print(f"  Slot [{slot_lbl}] -> {a['model']}  (backend={a['backend']}, tier={a['tier']}, pid={a['pid']}, in_flight={a.get('in_flight', 0)})")
            print(f"    Topology : {a['topology']}  ctx={a['ctx']}  concurrency={a['concurrency']}")
            print(f"    Fidelity : [{a['fidelity_badge']}]")
            omni_parts = [
                f"{lbl}={a[k]}"
                for k, lbl in (("vision", "vision"), ("native_audio", "audio"), ("native_tts", "tts"), ("native_token2wav", "token2wav"))
                if a.get(k)
            ]
            if omni_parts:
                ms = a.get("vision_max_slice_nums_default")
                if type(ms) is int:
                    omni_parts.append(f"max_slice_nums={ms}")
                if a.get("omni_video_streaming"):
                    omni_parts.append("realtime_video=on")
                label = "Omni    " if (a.get("native_omni") or (a.get("native_audio") and a.get("native_tts") and a.get("native_token2wav"))) else "Vision  "
                print(f"    {label} : {', '.join(omni_parts)}")
            if a.get("ctxkeeper_url"):
                print(f"    ctxkeeper: {a['ctxkeeper_url']}/v1  (inline: {slot_lbl}+ctx)")
    else:
        print("  Slots    : (idle — none loaded)")
    return 0


def _render_top_frame(stats: dict[str, Any] | None, gpus: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    now_s = time.strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"b70 top v{__version__}  —  {now_s}  (Ctrl-C to quit)")
    lines.append("=" * 88)
    if stats and stats.get("daemon"):
        d = stats["daemon"]
        slots = stats.get("slots") or ([stats["active"]] if stats.get("active") else [])
        m = stats.get("metrics") or {}
        lines.append(
            f"Daemon   : http://{d['host']}:{d['port']}  (ui=/ui, pid={d['pid']}, uptime={d['uptime_s']}s, slots={len(slots)})"
        )
        if slots:
            for a in slots:
                sl = a.get("slot") or a["model"]
                lines.append(
                    f"Slot [{sl}] : {a['model']}  [{a['backend']} T{a['tier']}]  {a['topology']}  ctx={a['ctx']}  c={a['concurrency']}  in_flight={a.get('in_flight', 0)}"
                )
                lines.append(f"  Fidelity: [{a['fidelity_badge']}]")
                if a.get("ctxkeeper_url"):
                    lines.append(f"  ctxkeep : {a['ctxkeeper_url']}/v1  (inline: {sl}+ctx)")
        else:
            lines.append("Slots    : (idle — run 'b70 switch <model>' or open /ui)")
        last_tps = f"{m['last_decode_tps']:.2f} tok/s" if m.get("last_decode_tps") is not None else "—"
        last_ttft = f"{m['last_ttft_ms']:.1f} ms" if m.get("last_ttft_ms") is not None else "—"
        lines.append(
            f"Traffic  : active={m.get('requests_active', 0)}  total={m.get('requests_total', 0)}  "
            f"out_toks={m.get('tokens_completion_total', 0)}  last={last_tps}  ttft={last_ttft}"
        )
        recent = m.get("recent") or []
        if recent:
            lines.append("Recent   :")
            for r in recent[:4]:
                tps_s = f"{r['tok_s']:.1f} tok/s" if r.get("tok_s") is not None else "—"
                ttft_s = f"{r['ttft_ms']:.0f}ms" if r.get("ttft_ms") is not None else "—"
                ck = " [+ctx]" if r.get("ctxkeeper") else ""
                lines.append(
                    f"  {r['ts']}  {r['model']}{ck:<7}  {r['completion_tokens']:>4}t  {tps_s:<12}  ttft={ttft_s:<8}  ({r['status']})"
                )
    else:
        lines.append("Daemon   : not running (showing live Intel Arc Pro B70 hardware telemetry)")

    lines.append("")
    lines.append(f"{'Card':<6} {'PCI Slot':<14} {'State':<7} {'Pkg °C':>7} {'VRAM °C':>8} {'Power':>8} {'Clock':>9}  Owner")
    lines.append("-" * 88)
    for g in gpus:
        st = "BUSY" if g.get("busy") else "FREE"
        pkg = f"{g['pkg_temp_c']:.1f}" if g.get("pkg_temp_c") is not None else "—"
        vram = f"{g['vram_temp_c']:.1f}" if g.get("vram_temp_c") is not None else "—"
        pwr = f"{g['power_w']:.1f}W" if g.get("power_w") is not None else "—"
        clk = f"{g['act_freq_mhz']}MHz" if g.get("act_freq_mhz") is not None else "—"
        owner = (g.get("owner") or "")[:30]
        lines.append(f"[{g['index']:<2}]   {g['pci_slot']:<14} {st:<7} {pkg:>7} {vram:>8} {pwr:>8} {clk:>9}  {owner}")
    return "\n".join(lines)


def cmd_top(args: argparse.Namespace) -> int:
    url = _daemon_url(args.port)
    prev_energy: dict[str, tuple[float, int]] = {}
    is_tty = sys.stdout.isatty() and not args.once and not args.json
    try:
        while True:
            stats = None
            try:
                stats = _http_json(f"{url}/admin/stats", timeout=2.0)
                gpus = (stats.get("hardware") or {}).get("gpus") or []
            except Exception:
                gpus, prev_energy = sample_gpus_with_telemetry(prev_energy)
                if args.once and all(g.get("power_w") is None for g in gpus):
                    # Wait 1.0s (matches B70 hwmon energy cadence) so --once shows accurate live Watts
                    time.sleep(1.0)
                    gpus, prev_energy = sample_gpus_with_telemetry(prev_energy)
            if args.json:
                print(json.dumps(stats or {"daemon": None, "hardware": {"gpus": gpus}}, indent=2))
                return 0
            frame = _render_top_frame(stats, gpus)
            if is_tty:
                sys.stdout.write("\x1b[2J\x1b[H" + frame + "\n")
                sys.stdout.flush()
            else:
                print(frame, flush=True)
            if args.once:
                return 0
            time.sleep(max(0.25, args.interval))
    except KeyboardInterrupt:
        return 0


def cmd_config(args: argparse.Namespace) -> int:
    action = args.action or "show"
    if action == "show":
        cfg = load_config()
        print(f"Config file: {config_path()}")
        print(json.dumps(cfg, indent=2))
        return 0
    if action == "add-dir":
        target = args.key or args.value
        if not target:
            raise SystemExit("Usage: b70 config add-dir <path>")
        cfg = add_model_dir(target)
        print(f"Added model directory. Configured dirs: {cfg['model_dirs']}")
        return 0
    if action == "rm-dir":
        target = args.key or args.value
        if not target:
            raise SystemExit("Usage: b70 config rm-dir <path>")
        cfg = remove_model_dir(target)
        print(f"Removed model directory. Configured dirs: {cfg['model_dirs']}")
        return 0
    if action == "set":
        if not args.key or args.value is None:
            raise SystemExit("Usage: b70 config set <key> <value>")
        cfg = load_config()
        val: Any = args.value
        if val.isdigit():
            val = int(val)
        cfg[args.key] = val
        save_config(cfg)
        print(f"Updated {args.key} = {val!r} in {config_path()}")
        return 0
    raise SystemExit(f"Unknown config action: {action}")


def cmd_stop(args: argparse.Namespace) -> int:
    port = args.port
    sf = daemon_state_path(port)
    if port is not None and not sf.is_file():
        sf = daemon_state_path()  # Older b70d wrote only daemon.json.
    if not sf.is_file():
        print("No running b70d state file found.")
        return 0

    state = json.loads(sf.read_text(encoding="utf-8"))
    pid, recorded_port = state["pid"], state["port"]
    if type(recorded_port) is not int or not 1 <= recorded_port <= 65535:
        raise ValueError(f"Invalid daemon port in {sf}")
    if port is not None and recorded_port != port:
        raise RuntimeError(f"No matching daemon state for port {port} ({sf} is for port {recorded_port})")
    if type(pid) is not int or pid <= 1 or pid == os.getpid():
        raise ValueError(f"Invalid daemon PID in {sf}")

    try:
        ticks = process_start_ticks(pid)
        if "start_ticks" in state:
            if state["start_ticks"] != ticks:
                raise RuntimeError(f"Stale daemon state for port {recorded_port}, PID {pid} was reused")
        else:
            # A legacy PID alone cannot establish that the process still owns this port.
            url = _daemon_base_url(state.get("host", "127.0.0.1"), recorded_port)
            live = _http_json(f"{url}/admin/status", timeout=5.0).get("daemon", {})
            if live.get("pid") != pid or live.get("port") != recorded_port or process_start_ticks(pid) != ticks:
                raise RuntimeError(f"Cannot verify daemon PID {pid} on port {recorded_port}")
        # Ask the daemon to close admission and unload every slot.
        if WINDOWS:
            windows_stop_path(pid, ticks).touch()
        else:
            os.kill(pid, signal.SIGTERM)
        for _ in range(150):
            time.sleep(0.2)
            if process_start_ticks(pid) != ticks:
                break
        else:
            raise TimeoutError(f"b70d (pid={pid}) on port {recorded_port} is still running after 30 seconds")
    except ProcessLookupError:
        pass
    remove_daemon_state(state)
    print(f"Stopped b70d (pid={pid}) on port {recorded_port}.")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    if args.quality != "lossless" and not args.allow_lossy_bench:
        raise SystemExit(
            "Benchmarks default strictly to --quality lossless so lossy runs are never mislabeled. "
            "Pass --allow-lossy-bench to explicitly benchmark balanced/speed."
        )
    opts = _opts_from_args(args)
    progress = sys.stderr if args.json else sys.stdout
    # The interactive download prompt also writes to stdout by default.
    with contextlib.redirect_stdout(progress):
        entry = _ensure_model_present(args.model, yes=args.yes, opts=opts)
    opts.port = pick_free_port("127.0.0.1")
    plan = handle = None
    try:
        plan = build_launch_plan(entry, opts)
        print(f"Benchmarking {plan.model_id} ({plan.backend}, {plan.topology_label}) [{plan.fidelity_badge}]...",
              file=progress)
        handle = start_worker(plan)
        confirmed_badge = getattr(handle, "confirmed_fidelity_badge", None)
        if isinstance(confirmed_badge, str) and confirmed_badge != plan.fidelity_badge:
            print(f"  Confirmed: [{confirmed_badge}]", file=sys.stderr)
        if args.lmx:
            cmd = [
                "lmx", "speed-test", "run", "custom",
                "--base-url", handle.base_url(),
                "--model", f"{plan.model_id}-chat" if plan.backend == "inkling2" else plan.model_id,
            ]
            if args.submit:
                cmd.append("--submit")
            if args.json:
                # lmx owns its progress output and does not produce the built-in benchmark's metrics.
                code = subprocess.run(cmd, stdout=sys.stderr).returncode
                print(json.dumps({"model": plan.model_id, "lmx_returncode": code}, indent=2))
                return code
            return subprocess.run(cmd).returncode

        prompts = [
            "Write a clean, self-contained Python implementation of merge sort with type annotations and a short explanation.",
            "Explain how paged attention and KV cache quantization reduce memory bandwidth during LLM autoregressive decoding.",
            "Write a concise C++17 ring buffer class with push, pop, and size methods.",
        ][: max(1, args.prompts)]
        chat_model = f"{plan.model_id}-chat" if plan.backend == "inkling2" else plan.model_id
        results = []
        for idx, prompt in enumerate(prompts, 1):
            t0 = time.perf_counter()
            body = json.dumps({
                "model": chat_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.tokens,
                "temperature": 0.0,
                "stream": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{handle.base_url()}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            usage = data.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            prompt_toks = int(usage.get("prompt_tokens") or 0)
            tps = round(comp_toks / max(dt, 1e-6), 2)
            results.append({"prompt": idx, "prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "wall_s": round(dt, 3), "tok_s": tps})
            print(f"  Prompt {idx}: {comp_toks} tok in {dt:.2f}s -> {tps:.2f} tok/s (prompt={prompt_toks}t)",
                  file=progress)

        avg_tps = round(sum(r["tok_s"] for r in results) / len(results), 2)
        summary = {
            "model": plan.model_id,
            "backend": plan.backend,
            "topology": plan.topology_label,
            "fidelity": plan.fidelity_badge,
            "quality": plan.effective_quality,
            "avg_tok_s": avg_tps,
            "runs": results,
        }
        print(f"\nAverage: {avg_tps:.2f} tok/s  [{plan.fidelity_badge}]", file=progress)
        if args.json:
            print(json.dumps(summary, indent=2))
        return 0
    finally:
        if handle is not None:
            stop_worker(handle)
        elif plan is not None:
            plan.cleanup_temp_files()


def cmd_info(args: argparse.Namespace) -> int:
    if args.cards is not None and not all(s.strip().isdecimal() for s in args.cards.split(",")):
        raise ValueError("--cards expects comma-separated non-negative indices, e.g. 0,1")
    try:
        ctx = parse_ctx_size(args.ctx)
        if args.ctx is not None and ctx is None:
            raise ValueError
    except (ValueError, OverflowError):
        raise ValueError("--ctx expects a positive token count, e.g. 8192 or 64k") from None
    ple = normalize_ple(getattr(args, "ple", None))
    opts = LaunchOptions(cards=_parse_cards(args.cards), ctx=ctx, quality=args.mode, use_vision="auto", ple=ple,
                         draft=normalize_draft(getattr(args, "draft", None)))
    entry = resolve_model(args.model, allow_standalone_ple=ple) if ple is not None else resolve_model(args.model)
    if opts.draft and entry.architecture.lower() != "muse-glimmer":
        raise ValueError("An explicit --draft estimate in 'b70 info' currently requires a Muse Glimmer target.")
    if ple is not None:
        validate_ple(entry, ple)
    info = estimate_model_info(entry, opts)
    info["model"] = entry_to_dict(entry)
    cards = ",".join(map(str, info["cards"]))
    target = str(Path(args.model).expanduser().absolute()) if _is_local_model_path(args.model) else args.model
    cmd = [_cli_cmd_name(), "run", target, "--quality", args.mode, "--ctx", str(info["ctx"])]
    cmd.extend(["--cards", cards] if cards else ["--gpus", str(info["rank_count"])])
    if ple is not None or entry.ple_path:
        cmd.extend(["--ple", ple or entry.ple_path])
    draft = info["drafter"]
    if draft["path"]:
        cmd.extend(["--dflash" if entry.architecture.lower() == "qwen4exp" else "--draft", draft["path"]])
    elif draft["kind"] == "DSpark" and draft.get("disabled_reason"):
        cmd.extend(["--spec", "0"])
    elif draft["kind"] == "PromptLookup":
        cmd.extend(["--lookup", "2" if entry.architecture.lower() == "muse-glimmer" else "4"])
    info["launch_command"] = subprocess.list2cmdline(cmd) if WINDOWS else shlex.join(cmd)
    if warning := gpu_filter_warning():
        info["warnings"].append(
            f"{warning} The suggested command has not been checked under these filters."
        )
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    def gib(value: float | None) -> str:
        return f"{value:.2f} GiB" if value is not None else "unknown"

    print(f"{entry.name} ({entry.id})")
    print(f"  {entry.architecture} | {info['backend']} | {entry.local_path or 'catalog only'}")
    print(f"  Context       {info['ctx']:,} tokens | requested mode {args.mode}")
    print(f"  Recommended   {info['recommended_cards'] or 'no supported'} {info['gpu_profile'].upper()} card(s)")
    mul = _utf8_or_ascii("×", "x")
    print(f"  VRAM estimate per rank ({info['rank_count']} {mul} {gib(info['capacity_per_rank_gib'])}"
          + (f", cards {cards}" if cards else "") + ")")
    print(f"    Budget      {gib(info['safe_budget_per_rank_gib'])} after reserve")
    print(f"    Weights     {gib(info['weights_per_rank_gib'])}")
    print(f"    KV cache    {gib(info['kv_per_rank_gib'])} ({info['kv_dtype']})")
    if info["companions_gib"]:
        print(f"    Companions  {gib(info['companions_gib'])}")
    if info.get("busiest_rank") is not None:
        card = f" (card {info['busiest_card']})" if info.get("busiest_card") is not None else ""
        print(f"    Busiest r{info['busiest_rank']}{card}  {gib(info['busiest_rank_used_gib'])} "
              f"(weights {gib(info['busiest_rank_weights_gib'])}, companions {gib(info['busiest_rank_companions_gib'])})")
        print(f"    Weight room {gib(info['busiest_rank_weight_headroom_gib'])} before target KV/runtime")
    remaining = info["headroom_per_rank_gib"]
    reserve_note = " before workspace reserve" if remaining is not None else ""
    print(f"    Headroom    {gib(remaining)}{reserve_note}")
    print(f"  {info['assumptions']}")
    detail = draft.get("disabled_reason") or draft["path"] or (
        "needs a matching GGUF" if draft["source"] == "external" else draft["source"])
    print(f"  Drafter       {draft['kind'] or 'none'}" + (f" ({detail})" if detail else ""))
    print(f"  Vision mmproj {info['vision_path'] or 'none detected'}")
    for note in info["warnings"]:
        print(f"  ! {note}")
    print(f"\n{info['launch_command']}")
    return 0


def _inspect_muse_tokens(path: str, tok: GGUFTokenizer, text: str, *, chat: bool, think: bool) -> tuple[list[int], list[int]]:
    """Use the same ATEM template and GPT-4o pre-tokenizer as the native worker."""
    root = find_installed_universal_engine() or Path(__file__).resolve().parents[2] / "arcane"
    helper = executable(universal_engine_binary(root).parent / "arcane_tokenizer")
    if not helper.is_file():
        raise RuntimeError("Muse inspection requires arcane_tokenizer from a Muse-capable Arcane build.")
    command = f"TC {int(think)} user:" if chat else "E "
    result = subprocess.run([str(helper), path], input=command + text.encode().hex() + "\nQ\n",
                            capture_output=True, text=True, timeout=60, check=True)
    lines = result.stdout.splitlines()
    if len(lines) != 3 or lines[0] != "@@READY tokenizer" or lines[2] != "@@BYE":
        raise RuntimeError("Unexpected Arcane tokenizer reply.")
    fields = lines[1].split()
    if chat and len(fields) >= 2 and fields[0] == "@@CHAT":
        return list(map(int, fields[2:])), list(map(int, fields[1].split(",")))
    if not chat and fields and fields[0] == "@@IDS":
        return [tok.bos_id, *map(int, fields[1:])], []
    raise RuntimeError(f"Muse requires a matching arcane_tokenizer helper ({lines[1][:120]}).")


_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024


def _read_safetensors_header(shard_path: Path) -> tuple[int, dict[str, int], dict[str, Any]]:
    """Read only the bounded JSON header of a single .safetensors shard (no tensor data loaded)."""
    file_size = shard_path.stat().st_size
    if file_size < 10:
        raise ValueError(f"Malformed safetensors shard {shard_path.name}: file too small ({file_size} bytes).")
    with shard_path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Malformed safetensors shard {shard_path.name}: truncated header length.")
        header_len = int.from_bytes(raw_len, "little")
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(
                f"Malformed safetensors shard {shard_path.name}: invalid header length {header_len} "
                f"(file size {file_size})."
            )
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"Malformed safetensors shard {shard_path.name}: truncated JSON header.")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Malformed safetensors shard {shard_path.name}: invalid JSON header ({exc}).") from None
    if not isinstance(header, dict):
        raise ValueError(f"Malformed safetensors shard {shard_path.name}: JSON header must be an object.")

    data_len = file_size - 8 - header_len
    tensor_count = 0
    dtypes: dict[str, int] = {}
    metadata: dict[str, Any] = {}
    for key, val in header.items():
        if key == "__metadata__":
            if isinstance(val, dict):
                metadata = dict(val)
            continue
        if not isinstance(val, dict):
            raise ValueError(f"Malformed safetensors shard {shard_path.name}: tensor entry {key!r} is not an object.")
        dtype = val.get("dtype")
        offsets = val.get("data_offsets")
        if (not isinstance(dtype, str) or not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)):
            raise ValueError(f"Malformed safetensors shard {shard_path.name}: invalid entry for tensor {key!r}.")
        start, end = offsets
        if start < 0 or end < start or end > data_len:
            raise ValueError(
                f"Malformed safetensors shard {shard_path.name}: tensor {key!r} offsets [{start}, {end}] "
                f"out of bounds for payload size {data_len}."
            )
        tensor_count += 1
        dtypes[dtype] = dtypes.get(dtype, 0) + 1
    return tensor_count, dtypes, metadata


def _read_safetensors_dir_meta(model_dir: Path) -> dict[str, Any]:
    """Read-only metadata inspection of a local safetensors/XeBit4 directory (never invokes GGUF parser)."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Safetensors directory does not exist: {model_dir}")
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise ValueError(f"Missing config.json in safetensors directory: {model_dir}")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Cannot parse {cfg_path}: {exc}") from None
    if not isinstance(cfg, dict):
        raise ValueError(f"Malformed {cfg_path}: expected a JSON object.")

    shards = sorted(f for f in model_dir.iterdir() if f.is_file() and f.suffix.lower() == ".safetensors")
    if not shards:
        raise ValueError(f"No .safetensors shard files found in {model_dir}")

    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"Cannot parse {idx_path}: {exc}") from None
        if not isinstance(idx_data, dict):
            raise ValueError(f"Malformed {idx_path}: expected a JSON object.")
        weight_map = idx_data.get("weight_map")
        if isinstance(weight_map, dict):
            missing = sorted({str(v) for v in weight_map.values() if isinstance(v, str) and not (model_dir / v).is_file()})
            if missing:
                raise ValueError(
                    f"Incomplete safetensors checkpoint {model_dir}: missing {len(missing)} shard(s) from "
                    f"model.safetensors.index.json (e.g. {missing[0]})."
                )

    total_bytes = 0
    total_tensors = 0
    dtypes: dict[str, int] = {}
    merged_metadata: dict[str, Any] = {}
    shard_summaries: list[dict[str, Any]] = []
    for shard in shards:
        sz = shard.stat().st_size
        t_cnt, s_dtypes, s_meta = _read_safetensors_header(shard)
        total_bytes += sz
        total_tensors += t_cnt
        for dt, cnt in s_dtypes.items():
            dtypes[dt] = dtypes.get(dt, 0) + cnt
        for mk, mv in s_meta.items():
            merged_metadata.setdefault(mk, mv)
        shard_summaries.append({"filename": shard.name, "bytes": sz, "tensor_count": t_cnt})

    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    qcfg = cfg.get("quantization_config") or (
        text_cfg.get("quantization_config") if isinstance(text_cfg, dict) else None
    )
    quant_label: str | None = None
    if isinstance(qcfg, dict):
        qmethod = qcfg.get("quant_method") or qcfg.get("format")
        qbits = qcfg.get("bits")
        if qmethod and qbits:
            quant_label = f"{qmethod} ({qbits}-bit)"
        elif qmethod:
            quant_label = str(qmethod)
    if not quant_label and dtypes:
        quant_label = "/".join(sorted(dtypes.keys()))

    tok_files = [
        name for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
        if (model_dir / name).is_file()
    ]
    return {
        "model_type": cfg.get("model_type") or text_cfg.get("model_type"),
        "architectures": cfg.get("architectures") if isinstance(cfg.get("architectures"), list) else [],
        "quantization": quant_label,
        "context_length": text_cfg.get("max_position_embeddings") or cfg.get("max_position_embeddings"),
        "block_count": text_cfg.get("num_hidden_layers") or cfg.get("num_hidden_layers"),
        "embedding_length": text_cfg.get("hidden_size") or cfg.get("hidden_size"),
        "expert_count": text_cfg.get("num_experts") or cfg.get("num_experts"),
        "expert_used_count": text_cfg.get("num_experts_per_tok") or cfg.get("num_experts_per_tok"),
        "vocab_size": text_cfg.get("vocab_size") or cfg.get("vocab_size"),
        "bos_token_id": text_cfg.get("bos_token_id") if text_cfg.get("bos_token_id") is not None else cfg.get("bos_token_id"),
        "eos_token_id": text_cfg.get("eos_token_id") if text_cfg.get("eos_token_id") is not None else cfg.get("eos_token_id"),
        "shard_count": len(shards),
        "tensor_count": total_tensors,
        "dtypes": dtypes,
        "shards": shard_summaries,
        "metadata": merged_metadata,
        "tokenizer_files": tok_files,
        "total_bytes": total_bytes,
    }


def cmd_inspect(args: argparse.Namespace) -> int:
    """CPU-only GGUF or safetensors directory metadata, engine routing, and native tokenizer inspector."""
    raw_query = Path(args.model).expanduser()
    if raw_query.is_dir():
        has_cfg = (raw_query / "config.json").is_file()
        has_shards = any(f.is_file() and f.suffix.lower() == ".safetensors" for f in raw_query.iterdir())
        if not has_cfg or not has_shards:
            missing = []
            if not has_cfg:
                missing.append("config.json")
            if not has_shards:
                missing.append("*.safetensors shard file(s)")
            raise ValueError(
                f"Directory '{raw_query}' is not a valid safetensors model folder (missing {', '.join(missing)})."
            )

    entry = resolve_model(args.model)
    local = Path(entry.local_path) if entry.local_path else None
    if not local or (not local.is_file() and not local.is_dir()):
        raise FileNotFoundError(f"Model '{entry.id}' is not installed locally.")

    if local.is_dir():
        if args.tokenize is not None or args.chat is not None:
            raise ValueError(
                "Offline --tokenize/--chat inspection requires a GGUF file with an embedded tokenizer; "
                "safetensors directories support metadata inspection only."
            )
        st_meta = _read_safetensors_dir_meta(local)
        info: dict[str, Any] = {
            "model": entry_to_dict(entry),
            "format": "safetensors",
            "safetensors": st_meta,
            "total_shard_bytes": st_meta["total_bytes"],
        }
        if args.json:
            print(json.dumps(info, indent=2))
            return 0
        print(f"Model        : {entry.id} ({entry.name})")
        print(f"Path         : {entry.local_path}")
        print(f"Format       : safetensors ({st_meta['shard_count']} shard(s), {st_meta['tensor_count']} tensor(s))")
        print(f"Size (total) : {_fmt_gb(st_meta['total_bytes'])}")
        print(f"Engine       : {entry.engine} (Tier {entry.tier})")
        print(f"Architecture : {entry.architecture}  quant={st_meta.get('quantization') or 'unknown'}")
        if st_meta.get("context_length"):
            print(f"Context Max  : {st_meta['context_length']}")
        if st_meta.get("block_count"):
            print(f"Layers / Dim : L={st_meta['block_count']}  E={st_meta.get('embedding_length') or '?'}")
        if st_meta.get("expert_count"):
            print(f"MoE Experts  : {st_meta['expert_count']}x{st_meta.get('expert_used_count') or '?'}")
        tok_list = ", ".join(st_meta["tokenizer_files"]) if st_meta["tokenizer_files"] else "none detected"
        print(
            f"Tokenizer    : files={tok_list}  vocab={st_meta.get('vocab_size') or '?'}  "
            f"bos={st_meta.get('bos_token_id')}  eos={st_meta.get('eos_token_id')}"
        )
        return 0

    meta = read_gguf_meta(entry.local_path, include_chat_template=False)
    total_bytes = split_shard_total_bytes(entry.local_path)

    info = {
        "model": entry_to_dict(entry),
        "gguf": meta,
        "total_shard_bytes": total_bytes,
    }

    if args.tokenize is not None or args.chat is not None:
        tok = GGUFTokenizer.from_gguf(entry.local_path)
        chat = args.chat is not None
        if tok.arch == "muse-glimmer":
            ids, stops = _inspect_muse_tokens(entry.local_path, tok, args.chat if chat else args.tokenize,
                                              chat=chat, think=bool(args.think))
        elif chat:
            msgs = [{"role": "user", "content": args.chat}]
            ids, stops = tok.encode_chat(msgs, enable_thinking=bool(args.think))
        else:
            ids = tok.encode(args.tokenize, add_special=False, parse_special=True)
        info["tokenization"] = {
            "mode": "chat" if chat else "raw",
            "token_count": len(ids),
            "token_ids": ids,
            "roundtrip": tok.decode(ids, skip_special=False),
        }
        if chat:
            info["tokenization"].update(enable_thinking=bool(args.think), stop_ids=stops)

    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    print(f"Model        : {entry.id} ({meta.get('name') or entry.name})")
    print(f"Path         : {entry.local_path}")
    print(f"Size (total) : {_fmt_gb(total_bytes)}")
    print(f"Engine       : {entry.engine} (Tier {entry.tier})")
    print(f"Architecture : {meta.get('architecture')}  quant={meta.get('file_type_name') or 'unknown'}")
    print(f"Context Max  : {meta.get('context_length')}")
    if meta.get("block_count"):
        print(f"Layers / Dim : L={meta['block_count']}  E={meta.get('embedding_length') or '?'}  HC={meta.get('hyper_connection_count') or 0}")
    if meta.get("expert_count"):
        print(f"MoE Experts  : {meta['expert_count']}x{meta.get('expert_used_count') or '?'}  MTP={meta.get('nextn_predict_layers') or 0}")
    print(
        f"Tokenizer    : model={meta.get('tokenizer_model') or '?'}  pre={meta.get('tokenizer_pre') or '-'}  "
        f"vocab={meta.get('vocab_size') or '?'}  bos={meta.get('bos_token_id')}  eos={meta.get('eos_token_id')}"
    )
    if "tokenization" in info:
        tinfo = info["tokenization"]
        print(f"Tokens ({tinfo['token_count']}): {','.join(str(x) for x in tinfo['token_ids'])}")
    return 0


def _find_arcane_ltx25(binary_arg: str | None, *, dry_run: bool = False) -> Path:
    """Locate arcane_ltx25 next to b70_engine (or via --binary)."""
    exe_name = "arcane_ltx25.exe" if WINDOWS else "arcane_ltx25"
    if binary_arg:
        found = shutil.which(binary_arg) or binary_arg
        path = Path(found).expanduser()
        if not dry_run and (not path.is_file() or (not WINDOWS and not os.access(path, os.X_OK))):
            raise ValueError(f"--binary requires an executable arcane_ltx25 binary: {path}")
        return path

    candidates: list[Path] = []
    if env_bin := os.environ.get("B70_UNIVERSAL_ENGINE_BIN"):
        env_path = Path(env_bin).expanduser()
        candidates.extend((env_path.resolve().parent / exe_name, env_path.absolute().parent / exe_name))
    for env_dir in ("B70_UNIVERSAL_ENGINE_DIR", "B70_ENGINE_DIR"):
        if val := os.environ.get(env_dir):
            root = Path(val).expanduser()
            candidates.extend((root / "bin" / exe_name, root / exe_name))
    try:
        if univ_root := find_installed_universal_engine():
            candidates.append(univ_root / "bin" / exe_name)
            candidates.append(universal_engine_binary(univ_root).parent / exe_name)
    except Exception:
        pass
    if b70_bin := shutil.which("b70_engine"):
        b70_path = Path(b70_bin).expanduser()
        candidates.extend((b70_path.resolve().parent / exe_name, b70_path.absolute().parent / exe_name))
    if path_bin := shutil.which("arcane_ltx25"):
        candidates.append(Path(path_bin))

    for cand in candidates:
        if cand.is_file() and (WINDOWS or os.access(cand, os.X_OK)):
            return cand.resolve()
    if dry_run:
        return Path(exe_name)
    raise ValueError("arcane_ltx25 was not found next to b70_engine; pass --binary PATH")


def _find_arcane_minimax_h3(binary_arg: str | None, *, dry_run: bool = False) -> Path:
    """Locate arcane_minimax_h3 next to b70_engine (or via --binary)."""
    exe_name = "arcane_minimax_h3.exe" if WINDOWS else "arcane_minimax_h3"
    if binary_arg:
        found = shutil.which(binary_arg) or binary_arg
        path = Path(found).expanduser()
        if not dry_run and (not path.is_file() or (not WINDOWS and not os.access(path, os.X_OK))):
            raise ValueError(f"--binary requires an executable arcane_minimax_h3 binary: {path}")
        return path

    candidates: list[Path] = []
    if env_bin := os.environ.get("B70_UNIVERSAL_ENGINE_BIN"):
        env_path = Path(env_bin).expanduser()
        candidates.extend((env_path.resolve().parent / exe_name, env_path.absolute().parent / exe_name))
    for env_dir in ("B70_UNIVERSAL_ENGINE_DIR", "B70_ENGINE_DIR"):
        if val := os.environ.get(env_dir):
            root = Path(val).expanduser()
            candidates.extend((root / "bin" / exe_name, root / exe_name))
    try:
        if univ_root := find_installed_universal_engine():
            candidates.append(univ_root / "bin" / exe_name)
            candidates.append(universal_engine_binary(univ_root).parent / exe_name)
    except Exception:
        pass
    if b70_bin := shutil.which("b70_engine"):
        b70_path = Path(b70_bin).expanduser()
        candidates.extend((b70_path.resolve().parent / exe_name, b70_path.absolute().parent / exe_name))
    if path_bin := shutil.which("arcane_minimax_h3"):
        candidates.append(Path(path_bin))

    for cand in candidates:
        if cand.is_file() and (WINDOWS or os.access(cand, os.X_OK)):
            return cand.resolve()
    if dry_run:
        return Path(exe_name)
    raise ValueError("arcane_minimax_h3 was not found next to b70_engine; pass --binary PATH")


def _cmd_video_minimax_h3(args: argparse.Namespace) -> int:
    for label, value in (("--model-dir", args.model_dir), ("--out", args.out)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty path")
    if not args.tokens_file and not args.jobs_file:
        raise ValueError("give exactly one of --tokens-file or --jobs-file")
    if args.vae_dir is not None and not args.vae_dir.strip():
        raise ValueError("--vae-dir must be a non-empty path")
    for label, value in (("--width", args.width), ("--height", args.height), ("--frames", args.frames)):
        if value is not None and value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    for label, value in (("--width", args.width), ("--height", args.height)):
        if value is not None and value % 32 != 0:
            raise ValueError(f"{label} for minimax-h3 must be a multiple of 32")
    if args.frames is not None and not (120 <= args.frames <= 345):
        raise ValueError("--frames for minimax-h3 must be in [120, 345] (snaps to <= 360 via 17n+5)")
    if args.steps is not None and not (1 <= args.steps <= 200):
        raise ValueError("--steps for minimax-h3 must be in [1, 200]")
    if args.seed is not None and args.seed < 0:
        raise ValueError("--seed must be a non-negative integer")
    if args.devices is not None:
        raise ValueError("minimax-h3 selects cards with --cards BDF,... instead of --devices")
    if args.fps is not None:
        raise ValueError("minimax-h3 runs at a fixed 24 fps; omit --fps")
    if args.no_audio_overlap:
        raise ValueError("--no-audio-overlap is only supported for --model ltx-2.5")

    cards_arg = None
    if args.cards is not None:
        import re
        bdf_re = re.compile(r"^(?:([0-9A-Fa-f]{1,4}):)?([0-9A-Fa-f]{1,2}):([0-9A-Fa-f]{1,2})\.([0-7])$")
        parts = [p.strip() for p in args.cards.split(",")]
        canon: list[str] = []
        seen: set[str] = set()
        for p in parts:
            m = bdf_re.fullmatch(p)
            if not m:
                raise ValueError(f"--cards contains invalid PCI BDF: {p!r}")
            dom = int(m.group(1), 16) if m.group(1) else 0
            key = f"{dom:04x}:{int(m.group(2), 16):02x}:{int(m.group(3), 16):02x}.{m.group(4)}"
            if key in seen:
                raise ValueError(f"--cards contains duplicate PCI BDF: {key}")
            seen.add(key)
            canon.append(key)
        if not canon:
            raise ValueError("--cards must be a non-empty comma-separated list of PCI BDFs")
        if args.duet and len(canon) % 2 != 0:
            raise ValueError("--duet requires an even number of cards")
        cards_arg = ",".join(canon)

    bin_path = _find_arcane_minimax_h3(args.binary, dry_run=args.dry_run)
    cmd = [
        str(bin_path),
        "--model-dir", args.model_dir,
        "--out", args.out,
        "--json", args.json or (args.out + ".json"),
    ]
    if args.tokens_file:
        cmd.extend(("--tokens-file", args.tokens_file))
    if args.jobs_file:
        cmd.extend(("--jobs-file", args.jobs_file))
    for flag, value in (("--vae-dir", args.vae_dir), ("--cards", cards_arg), ("--steps", args.steps),
                        ("--width", args.width), ("--height", args.height), ("--frames", args.frames),
                        ("--seed", args.seed)):
        if value is not None:
            cmd.extend((flag, str(value)))
    for flag, enabled in (("--duet", args.duet), ("--vae-bf16", args.vae_bf16), ("--no-256grf", args.no_256grf),
                          ("--no-mp4", args.no_mp4)):
        if enabled:
            cmd.append(flag)

    if args.dry_run:
        print(subprocess.list2cmdline(cmd) if WINDOWS else shlex.join(cmd))
        return 0
    return subprocess.run(cmd, shell=False, env=_video_child_env(bin_path)).returncode


def _video_child_env(bin_path: Path) -> dict[str, str] | None:
    if WINDOWS:
        return None
    lib_dir = Path(bin_path).resolve().parent.parent / "lib"
    if not lib_dir.is_dir():
        return None
    env = dict(os.environ)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = str(lib_dir) + (os.pathsep + prev if prev else "")
    return env


def cmd_video(args: argparse.Namespace) -> int:
    model = getattr(args, "model", "ltx-2.5")
    if model == "minimax-h3":
        return _cmd_video_minimax_h3(args)
    if model != "ltx-2.5":
        raise ValueError(f"unsupported video model: {model}")
    if args.jobs_file is not None or args.vae_dir is not None or args.cards is not None:
        raise ValueError("--jobs-file, --vae-dir and --cards require --model minimax-h3")
    if args.duet or args.steps is not None:
        raise ValueError("--duet and --steps require --model minimax-h3")
    if args.vae_bf16:
        raise ValueError("--vae-bf16 requires --model minimax-h3")
    for label, value in (("--model-dir", args.model_dir), ("--tokens-file", args.tokens_file), ("--out", args.out)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty path")
    eff_w = args.width if args.width is not None else 256
    eff_h = args.height if args.height is not None else 256
    eff_frames = args.frames if args.frames is not None else 145
    eff_fps = args.fps if args.fps is not None else 24
    for label, value in (("--width", eff_w), ("--height", eff_h)):
        if value <= 0 or value > 16384 or value % 64 != 0:
            raise ValueError(f"{label} must be a positive multiple of 64 (<= 16384)")
    if eff_frames < 1 or eff_frames > 65536 or (eff_frames - 1) % 8 != 0:
        raise ValueError("--frames must be 8n + 1 in [1, 65536]")
    if not 1 <= eff_fps <= 120:
        raise ValueError("--fps must be an integer from 1 to 120")
    audio_latents = round(eff_frames / eff_fps * 25.0)
    if audio_latents < 1 or audio_latents > 8192:
        raise ValueError("derived audio latent count must be in [1, 8192] for the given --frames and --fps")
    if eff_w * eff_h * eff_frames * 3 > (1 << 29):
        raise ValueError("video is too large: width * height * frames * 3 exceeds 2**29")
    if args.seed is not None and (args.seed < 0 or args.seed > (1 << 64) - 1):
        raise ValueError("--seed must be a non-negative 64-bit integer")
    devices_arg = None
    if args.devices is not None:
        parts = [p.strip() for p in args.devices.split(",")]
        if not parts or any(not (p.isascii() and p.isdigit()) or len(p) > 10 for p in parts):
            raise ValueError("--devices must be a comma-separated list of ASCII non-negative integers (e.g. 0,1,2,3)")
        nums = [int(p) for p in parts]
        if len(nums) not in (4, 6) or len(set(nums)) != len(nums) or any(n > 2147483647 for n in nums):
            raise ValueError("--devices must list exactly 4 or 6 unique GPU indices in [0, 2147483647]")
        devices_arg = ",".join(str(n) for n in nums)

    bin_path = _find_arcane_ltx25(args.binary, dry_run=args.dry_run)
    cmd = [
        str(bin_path),
        "--model-dir", args.model_dir,
        "--tokens-file", args.tokens_file,
        "--out", args.out,
        "--json", args.json or (args.out + ".json"),
    ]
    for flag, value in (("--devices", devices_arg), ("--width", args.width), ("--height", args.height),
                        ("--frames", args.frames), ("--fps", args.fps), ("--seed", args.seed)):
        if value is not None:
            cmd.extend((flag, str(value)))
    for flag, enabled in (("--no-256grf", args.no_256grf), ("--no-audio-overlap", args.no_audio_overlap),
                          ("--no-mp4", args.no_mp4)):
        if enabled:
            cmd.append(flag)

    if args.dry_run:
        print(subprocess.list2cmdline(cmd) if WINDOWS else shlex.join(cmd))
        return 0
    return subprocess.run(cmd, shell=False, env=_video_child_env(bin_path)).returncode


def _load_connect_exporters() -> Any:
    """Load arcane/serve/connect_exporters.py from portable ZIP, engine bundle, or repo checkout."""
    import importlib.util

    here = Path(__file__).resolve()
    candidates: list[Path] = [
        here.parents[1] / "serve",
        here.parents[2] / "serve",
        here.parents[2] / "arcane" / "serve",
    ]
    try:
        eng_dir = find_installed_universal_engine()
        if eng_dir is not None:
            candidates.append(Path(eng_dir) / "serve")
    except Exception:
        pass
    checked: list[str] = []
    for cand in candidates:
        mod_path = cand / "connect_exporters.py"
        checked.append(str(mod_path))
        if mod_path.is_file():
            mod_name = "b70_connect_exporters"
            spec = importlib.util.spec_from_file_location(mod_name, mod_path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(mod_name, None)
                raise
            return module
    raise FileNotFoundError(
        "connect_exporters.py was not found. "
        "Run from a repository checkout (arcane/serve/connect_exporters.py), "
        "a portable ZIP with ../serve/connect_exporters.py, or set B70_ENGINE_DIR "
        "to an Arcane engine bundle. Checked: " + ", ".join(checked)
    )


def _format_connect_text(
    target: Any,
    bundle: dict[str, Any],
    selected_apps: list[str],
    written_paths: list[str] | None,
) -> str:
    cli_name = _cli_cmd_name()
    sep = _utf8_or_ascii("—", "-")
    lines = [
        f"{cli_name} connect {sep} Arcane Client Configuration ({', '.join(selected_apps)})",
        "=" * 64,
        f"OpenAI /v1 base URL       : {target.base_v1}  (use /v1 for Codex, OpenCode, Cline, Odysseus, SSN)",
        f"Anthropic root (NO /v1)   : {target.base_root}  (Claude Code appends /v1/messages; do NOT add /v1)",
        f"Ollama root (NO /v1)      : {target.base_root}  (Ollama clients append /api/*; do NOT add /v1)",
        f"Model / Context           : {target.model_id}  ctx={target.context_length}  max_output={target.max_output_tokens}",
        (
            f"Auth mode                 : env var (${target.api_key_env})"
            if target.auth_required
            else f"Auth mode                 : local placeholder ('arcane-local' / unauthenticated; --auth-required to use ${target.api_key_env})"
        ),
    ]
    if written_paths is not None:
        lines.append(f"Wrote connect bundle ({len(written_paths)} file(s)):")
        for p in written_paths:
            lines.append(f"  - {p}")
    for app in selected_apps:
        entry = bundle[app]
        lines.append("")
        lines.append(f"[{app}]  target: {entry.get('target_path', '(see snippet)')}")
        lines.append("-" * 64)
        if app == "codex":
            lines.append(entry["toml"].rstrip())
        elif app == "claude_code":
            lines.append("# ANTHROPIC_BASE_URL must NOT end in /v1.")
            lines.append(json.dumps(entry["settings"], indent=2))
        elif app == "opencode":
            lines.append(entry["jsonc"].rstrip())
        elif app == "cline":
            lines.append(json.dumps(entry["settings"], indent=2))
        elif app == "odysseus":
            lines.append(entry["docker_compose_override_yaml"].rstrip())
            lines.append("# Endpoints:")
            lines.append(json.dumps(entry["endpoints"], indent=2))
        elif app == "ssn":
            lines.append(f"LLM chat endpoint : {entry['llm_chat_endpoint']}")
            lines.append(f"TTS endpoint      : {entry['tts_endpoint']}")
            lines.append(f"OBS dock URL      : {entry['obs_dock_url']}")
            lines.append(f"Note              : {entry['localhost_trap_warning']}")
            lines.append(json.dumps(entry["mcp_preset"], indent=2))
    lines.append("")
    lines.append(
        f"Tip: run '{cli_name} connect <app> --json' for JSON output or '--write-dir <dir>' to write bundle files."
    )
    return "\n".join(lines)


def cmd_connect(args: argparse.Namespace) -> int:
    """Print or write verified client configs powered by arcane/serve/connect_exporters.py."""
    ce = _load_connect_exporters()
    ctx_len = parse_ctx_size(args.ctx)
    if ctx_len is None or ctx_len <= 0:
        raise ValueError("--ctx must be a positive integer or size string (e.g. 8192, 8k, 64k).")
    if args.max_output_tokens is not None and args.max_output_tokens <= 0:
        raise ValueError("--max-output-tokens must be a positive integer.")
    if args.write_dir is not None and (not args.write_dir.strip() or "\x00" in args.write_dir):
        raise ValueError("--write-dir must be a non-empty directory path.")

    target_kwargs: dict[str, Any] = {
        "host": args.host,
        "port": args.port,
        "scheme": args.scheme,
        "model_id": args.model,
        "context_length": ctx_len,
        "api_key_env": args.api_key_env,
        "docker_host_alias": args.docker_host_alias,
        "obs_lan_host": args.obs_lan_host,
        "include_vdoninja_mcp": bool(args.include_vdoninja_mcp),
        "auth_required": bool(args.auth_required),
        "honor_think_false": bool(args.honor_think_false),
    }
    if args.max_output_tokens is not None:
        target_kwargs["max_output_tokens"] = args.max_output_tokens

    target = ce.ArcaneTarget(**target_kwargs)
    bundle = ce.export_all(
        target,
        include_vdoninja_mcp=bool(args.include_vdoninja_mcp),
        honor_think_false=bool(args.honor_think_false),
    )

    written_paths: list[str] | None = None
    if args.write_dir is not None:
        out_dir = Path(args.write_dir).expanduser()
        written_paths = [str(p) for p in ce.write_exported_bundle(bundle, out_dir)]

    app = args.app
    if app is not None and app not in ce.SUPPORTED_APPS:
        raise ValueError(f"Unsupported app {app!r}; expected one of: {', '.join(ce.SUPPORTED_APPS)}")

    if args.json:
        if app is not None:
            payload = dict(bundle[app])
        else:
            payload = {"object": "connect_exporters_bundle", **bundle}
        if written_paths is not None:
            payload["written"] = written_paths
        print(json.dumps(payload, indent=2))
        return 0

    selected_apps = [app] if app is not None else list(ce.SUPPORTED_APPS)
    print(_format_connect_text(target, bundle, selected_apps, written_paths))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="b70",
        description="CLI-first model runner, binary release manager & multi-engine router for Intel Arc Pro B70.",
    )
    parser.add_argument("--version", action="version", version=f"b70 {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect host memory, B70 GPUs, PCIe BARs, runtime libraries and tools.")
    p_doc.add_argument("--fix", action="store_true", help="Create a Python environment for legacy Inkling if needed.")
    p_doc.add_argument("--json", action="store_true", help="Output JSON.")
    p_doc.add_argument("--verbose", action="store_true", help="Include full DLL export symbol lists in doctor --json.")
    p_doc.set_defaults(func=cmd_doctor)

    p_list = sub.add_parser("list", help="List B70-optimized Tier-1 models and discovered local GGUF models.")
    p_list.add_argument("--json", action="store_true", help="Output JSON.")
    p_list.set_defaults(func=cmd_list)

    p_info = sub.add_parser("info", help="Estimate VRAM, card count and launch options without loading a model.")
    p_info.add_argument("model", help="Catalog ID, alias, GGUF path or local safetensors directory.")
    p_info.add_argument("--cards", help="Comma-separated card indices (e.g. 0,1). Defaults to the recommended count.")
    p_info.add_argument("--ctx", help="Context tokens (e.g. 8192, 64k, 1m). Defaults to the single-sequence preset.")
    p_info.add_argument("--mode", choices=VALID_QUALITIES, default="lossless", help="Requested quality (default lossless).")
    p_info.add_argument("--ple", type=str, default=None, metavar="PATH", help="Standalone Engram / PLE sidecar GGUF.")
    p_info.add_argument("--draft", metavar="PATH", help="Include a local Muse Glimmer DFlash-2 GGUF in the estimate.")
    p_info.add_argument("--json", action="store_true", help="Output JSON.")
    p_info.set_defaults(func=cmd_info)

    p_insp = sub.add_parser("inspect", help="Inspect GGUF metadata, routing, and native tokenizer (CPU-only).")
    p_insp.add_argument("model", help="Model ID, alias, or path to any .gguf file.")
    p_insp.add_argument("--tokenize", default=None, help="Tokenize raw text with native GGUF tokenizer.")
    p_insp.add_argument("--chat", default=None, help="Format & tokenize a user chat message.")
    p_insp.add_argument("--think", action="store_true", help="Enable thinking mode with --chat.")
    p_insp.add_argument("--json", action="store_true", help="Output JSON.")
    p_insp.set_defaults(func=cmd_inspect)

    p_pull = sub.add_parser("pull", help="Download a GGUF or safetensors checkpoint and its matching engine binary release.")
    p_pull.add_argument("model", nargs="?", help="Model ID (e.g. inkling-2-mini) or hf:org/repo:file.gguf.")
    p_pull.add_argument("--models-dir", default=None, help="Destination directory for models.")
    p_pull.add_argument("--no-drafter", action="store_true", help="Skip speculative drafter download.")
    p_pull.add_argument("--no-lora", action="store_true", help="Skip downloading the model's declared LoRA adapter.")
    p_pull.add_argument("--dflash", metavar="DIR|dblaze|dblaze-v4|radixark",
                        help="Use a local Qwen4 drafter or download one by name (XeBit4 defaults to dblaze, GGUF to radixark).")
    p_pull.add_argument("--vision", action="store_true", help="Also download vision projector (mmproj).")
    p_pull.add_argument("--audio", action="store_true", help="Also download audio encoder sidecars.")
    p_pull.add_argument("--tts", action="store_true", help="Also download TTS and token2wav vocoder sidecars.")
    p_pull.add_argument("--omni", action="store_true", help="Download vision, audio, and TTS sidecars (--vision --audio --tts).")
    p_pull.add_argument("--ple", type=str, default=None, metavar="PATH", help="Standalone Engram / PLE sidecar GGUF (skips downloading default Engram shard).")
    p_pull.add_argument("--no-engine", action="store_true", help="Skip engine plugin release download.")
    p_pull.add_argument("--engine-only", action="store_true", help="Install/update the Arcane engine bundle without downloading models.")
    p_pull.add_argument("--tarball", default=None, help="Stage a local release separately (requires --engine-only; select with B70_ENGINE_DIR).")
    p_pull.add_argument("--force", action="store_true", help="Re-unpack an installed engine bundle (requires --engine-only).")
    p_pull.set_defaults(func=cmd_pull)

    p_update = sub.add_parser("update", help="Install this CLI's pinned Arcane engine (same as pull --engine-only).")
    p_update.set_defaults(func=cmd_pull, engine_only=True, force=False, tarball=None)

    p_plan = sub.add_parser("plan", help="Preview the worker command for a locally installed model.")
    p_plan.add_argument("model", help="Catalog ID, alias, GGUF path or local safetensors directory.")
    _add_launch_args(p_plan)
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", help="Start a model and chat interactively (or run a one-shot --prompt).")
    p_run.add_argument("model", help="Model ID, alias, or path to any .gguf file.")
    _add_launch_args(p_run)
    p_run.add_argument("--prompt", default=None, help="Run a single non-interactive prompt and exit.")
    p_run.add_argument("--max-tokens", type=int, default=512, help="Max output tokens per turn.")
    effort = p_run.add_mutually_exclusive_group()
    effort.add_argument("--no-thinking", action="store_true", help="Use the Inkling-2 -chat model alias.")
    effort.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
                        help="Request a reasoning level for every turn. Defaults and levels depend on the model. "
                             "Glimmer's lowest level is low. DeepSeek 1214 supports none for chat without thinking.")
    p_run.add_argument("-y", "--yes", action="store_true", help="Auto-confirm missing model download.")
    p_run.set_defaults(func=cmd_run)

    p_srv = sub.add_parser(
        "serve",
        aliases=["daemon"],
        help="Start the local OpenAI + /admin control daemon.",
        epilog="Without --port, use the saved default_port (8001 if not configured).",
    )
    p_srv.add_argument("model", nargs="?", default=None, help="Optional initial model to load at startup.")
    _add_launch_args(p_srv)
    p_srv.add_argument("--max-in-flight", type=_nonnegative_int, default=0, metavar="N",
                       help="Limit running plus queued generations per Arcane model server across all its replicas "
                            "(default 0: unlimited). Applies to later model loads too.")
    p_srv.add_argument("--auto-switch", action="store_true", help="Auto-swap models on OpenAI /v1/* requests.")
    p_srv.add_argument("--api-key", help="Require this bearer token on API and control routes (or set B70_API_KEY).")
    p_srv.add_argument("--allow-unauthenticated", action="store_true",
                       help="Allow a non-loopback bind without a bearer token.")
    p_srv.add_argument("-d", "--daemon", action="store_true", help="Run detached in the background.")
    p_srv.add_argument("-y", "--yes", action="store_true", help="Auto-confirm missing model download.")
    p_srv.set_defaults(func=cmd_serve, port=None)

    for command in (p_pull, p_plan, p_run, p_srv):
        command.add_argument("--engine", metavar="PATH", help="Select a local Arcane universal worker "
                             "(e.g. arcane/build/b70_engine) instead of the managed bundle. "
                             "Inkling requires a matching native serve/universal_server.py.")

    p_sw = sub.add_parser("switch", help="Live-switch the running b70 daemon to another model or preset.")
    p_sw.add_argument("model", help="Model ID, alias, or path to any .gguf file.")
    p_sw.add_argument("--alias", default=None, help="Optional slot/alias name.")
    _add_launch_args(p_sw, default_port=None)
    p_sw.set_defaults(func=cmd_switch, keep_existing=False)

    p_load = sub.add_parser("load", help="Load an additional model slot onto free B70 card(s) alongside running models.")
    p_load.add_argument("model", help="Model ID, alias, or path to any .gguf file.")
    p_load.add_argument("--alias", default=None, help="Slot/router alias name (e.g. 'fast', 'code').")
    _add_launch_args(p_load, default_port=None)
    p_load.set_defaults(func=cmd_switch, keep_existing=True)
    for subparser in (p_sw, p_load):
        subparser.add_argument("--max-in-flight", type=_nonnegative_int, metavar="N",
                               help="Override the daemon's generation limit for this model (0: unlimited).")

    p_un = sub.add_parser("unload", help="Unload one model slot (or 'all') without stopping b70d.")
    p_un.add_argument("slot", nargs="?", default="all", help="Slot name or 'all' (default: all).")
    p_un.add_argument("--port", type=int, default=None, help="Daemon port override.")
    p_un.set_defaults(func=cmd_unload)

    p_cache = sub.add_parser("cache", help="Inspect or save prompt prefix caches on the active inkling2 server.")
    p_cache.add_argument("action", choices=("list", "save"), default="list", nargs="?")
    p_cache.add_argument("name", nargs="?", default=None, help="Cache name for 'save'.")
    p_cache.add_argument("--port", type=int, default=None, help="Daemon port override.")
    p_cache.set_defaults(func=cmd_cache)

    p_ui = sub.add_parser("ui", help="Print the live web dashboard URL (/ui) for the running b70 daemon.")
    p_ui.add_argument("--port", type=int, default=None, help="Daemon port override.")
    p_ui.set_defaults(func=cmd_ui)

    p_ps = sub.add_parser("ps", help="Show running b70 daemon and active model status.")
    p_ps.add_argument("--port", type=int, default=None, help="Daemon port override.")
    p_ps.add_argument("--json", action="store_true", help="Output JSON.")
    p_ps.set_defaults(func=cmd_ps)

    p_stop = sub.add_parser("stop", help="Unload active model and stop the running b70 daemon.")
    p_stop.add_argument("--port", type=int, default=None, help="Daemon port override.")
    p_stop.set_defaults(func=cmd_stop)

    p_top = sub.add_parser("top", help="Live dashboard of active model tok/s, TTFT, and per-card B70 temps/watts/clocks.")
    p_top.add_argument("--port", type=int, default=None, help="Daemon port override.")
    p_top.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1.0).")
    p_top.add_argument("--once", action="store_true", help="Print one snapshot and exit.")
    p_top.add_argument("--json", action="store_true", help="Output one JSON snapshot and exit.")
    p_top.set_defaults(func=cmd_top)

    p_cfg = sub.add_parser("config", help="Manage persistent b70 settings and extra model directories.")
    p_cfg.add_argument("action", nargs="?", choices=("show", "add-dir", "rm-dir", "set"), default="show")
    p_cfg.add_argument("key", nargs="?", default=None, help="Directory path (add-dir/rm-dir) or config key (set).")
    p_cfg.add_argument("value", nargs="?", default=None, help="Value (for 'set').")
    p_cfg.set_defaults(func=cmd_config)

    p_bench = sub.add_parser("bench", help="Run a lossless throughput sanity benchmark (or LocalMaxxing custom run).")
    p_bench.add_argument("model", help="Model ID, alias, or path to any .gguf file.")
    _add_launch_args(p_bench)
    p_bench.add_argument("--tokens", type=int, default=128, help="Max output tokens per prompt (default: 128).")
    p_bench.add_argument("--prompts", type=int, default=3, help="Number of prompts (1-3, default: 3).")
    p_bench.add_argument("--allow-lossy-bench", action="store_true", help="Allow benchmarking balanced/speed presets.")
    p_bench.add_argument("--lmx", action="store_true", help="Run 'lmx speed-test run custom' against the started server.")
    p_bench.add_argument("--submit", action="store_true", help="Pass --submit to lmx (requires --lmx).")
    p_bench.add_argument("--json", action="store_true", help="Print JSON summary.")
    p_bench.add_argument("-y", "--yes", action="store_true", help="Auto-confirm missing model download.")
    p_bench.set_defaults(func=cmd_bench)

    p_video = sub.add_parser("video", help="Generate a video clip with standalone arcane_ltx25 or arcane_minimax_h3.")
    p_video.add_argument("--model", choices=("ltx-2.5", "minimax-h3"), default="ltx-2.5",
                         help="Video model to run (default: ltx-2.5).")
    p_video.add_argument("--model-dir", required=True, help="Directory with the model's safetensors components.")
    video_input = p_video.add_mutually_exclusive_group(required=True)
    video_input.add_argument("--tokens-file", default=None, help="Path to the comma-separated prompt token IDs file.")
    video_input.add_argument("--jobs-file", default=None, help="MiniMax-H3 JSONL or TSV batch jobs file (requires --model minimax-h3).")
    p_video.add_argument("--out", required=True, help="Output prefix for the generated media files.")
    p_video.add_argument("--vae-dir", default=None, help="MiniMax-H3 official VAE directory (defaults to --model-dir).")
    p_video.add_argument("--duet", action="store_true", help="MiniMax-H3 2-card pair ping-pong micro-batching.")
    p_video.add_argument("--vae-bf16", action="store_true",
                         help="MiniMax-H3 opt-in fast BF16 Video VAE (lossy; the default decoder is strict FP32).")
    p_video.add_argument("--steps", type=int, default=None, help="MiniMax-H3 Euler NFE steps in 1..200 (default 50).")
    p_video.add_argument("--cards", default=None, help="MiniMax-H3 comma-separated PCI BDFs (strict 0xE2xx cards).")
    p_video.add_argument("--devices", default=None, help="Optional comma-separated GPU indices (e.g. 0,1,2,3,4,5).")
    p_video.add_argument("--width", type=int, default=None, help="Output width in pixels (positive multiple of 64).")
    p_video.add_argument("--height", type=int, default=None, help="Output height in pixels (positive multiple of 64).")
    p_video.add_argument("--frames", type=int, default=None, help="Number of output frames (8n+1).")
    p_video.add_argument("--fps", type=int, default=None, help="Frames per second (positive integer).")
    p_video.add_argument("--seed", type=int, default=None, help="Non-negative random seed.")
    p_video.add_argument("--no-256grf", action="store_true", help="Disable 256 GRF kernels in arcane_ltx25.")
    p_video.add_argument("--no-audio-overlap", action="store_true", help="Disable audio overlap in arcane_ltx25.")
    p_video.add_argument("--no-mp4", action="store_true", help="Do not write MP4 output.")
    p_video.add_argument("--json", default=None, metavar="PATH", help="Write JSON receipt to PATH (default <out>.json).")
    p_video.add_argument("--dry-run", action="store_true", help="Print the video generator command without running it.")
    p_video.add_argument("--binary", default=None, help="Explicit path to arcane_ltx25 or arcane_minimax_h3 binary.")
    p_video.set_defaults(func=cmd_video)

    p_connect = sub.add_parser(
        "connect",
        help="Emit verified client configs (Codex, Claude Code, OpenCode, Cline, Odysseus, SSN).",
    )
    p_connect.add_argument(
        "app",
        nargs="?",
        choices=("codex", "claude_code", "opencode", "cline", "odysseus", "ssn"),
        default=None,
        help="Single client app to export (omit to export all 6).",
    )
    p_connect.add_argument("--host", default="127.0.0.1", help="Arcane server host (default: 127.0.0.1; wildcard binds rejected).")
    p_connect.add_argument("--port", type=int, default=8001, help="Arcane server port (default: 8001).")
    p_connect.add_argument("--scheme", choices=("http", "https"), default="http", help="URL scheme (default: http).")
    p_connect.add_argument("--model", default="ajax-9b", help="Model ID for exported client configs (default: ajax-9b).")
    p_connect.add_argument("--ctx", default="8192", help="Context window (e.g. 8192, 8k, 64k; default: 8192).")
    p_connect.add_argument("--max-output-tokens", type=int, default=None, help="Max output tokens override (default: exporter default 16384).")
    p_connect.add_argument("--api-key-env", default="ARCANE_API_KEY", help="Env var name for auth mode (default: ARCANE_API_KEY).")
    p_connect.add_argument("--auth-required", action="store_true", help="Emit env-var references for servers using --auth-token-file.")
    p_connect.add_argument("--include-vdoninja-mcp", action="store_true", help="Include @vdoninja/mcp entries in Codex and OpenCode configs.")
    p_connect.add_argument("--honor-think-false", action="store_true", help="Set Odysseus honor_think_false_and_reasoning_effort_none=true.")
    p_connect.add_argument("--docker-host-alias", default="host.docker.internal", help="Docker host alias for Odysseus (default: host.docker.internal).")
    p_connect.add_argument("--obs-lan-host", default=None, help="LAN host for 2-PC OBS/SSN Browser Source TTS reachability.")
    p_connect.add_argument("--json", action="store_true", help="Output JSON.")
    p_connect.add_argument("--write-dir", default=None, metavar="DIR", help="Write the full audited connect bundle files under DIR.")
    p_connect.set_defaults(func=cmd_connect)

    return parser


def main(argv: list[str] | None = None) -> int:
    if WINDOWS:
        for stream in (sys.stdout, sys.stderr):
            reconf = getattr(stream, "reconfigure", None)
            if callable(reconf) and getattr(stream, "isatty", lambda: False)():
                try:
                    reconf(encoding="utf-8", errors="replace")
                except (OSError, ValueError, AttributeError):
                    pass
    parser = build_parser()
    args = parser.parse_args(argv)
    engine = getattr(args, "engine", None)
    previous = os.environ.get("B70_UNIVERSAL_ENGINE_BIN")
    try:
        if engine is not None:
            if getattr(args, "engine_only", False) or getattr(args, "no_engine", False):
                raise ValueError("--engine cannot be combined with --engine-only or --no-engine")
            path = Path(shutil.which(engine) or engine).expanduser().absolute()
            if not path.is_file() or not os.access(path, os.X_OK):
                raise ValueError(f"--engine requires an executable Arcane binary: {path}")
            # Scope the selection to this command and any detached daemon it starts.
            os.environ["B70_UNIVERSAL_ENGINE_BIN"] = str(path)
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"b70 error: {exc}", file=sys.stderr)
        return 1
    finally:
        if engine is not None:
            if previous is None:
                os.environ.pop("B70_UNIVERSAL_ENGINE_BIN", None)
            else:
                os.environ["B70_UNIVERSAL_ENGINE_BIN"] = previous


if __name__ == "__main__":
    raise SystemExit(main())
