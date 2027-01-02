#!/usr/bin/env python3
"""Pure-stdlib Python 3.12 Connect-Apps config exporter and protocol verifier for Arcane.

Grounded in research/coding_agents_and_mcp_ecosystem_2027.md (Jan 2027 snapshot):
  - Tier-1 active apps: Codex CLI (v0.118+), Claude Code, OpenCode, Cline,
    Odysseus (v1.0.9 / Ajax-9B + Ajax-Router), Social Stream Ninja (SSApp 0.4.40+ / @vdoninja/mcp).
  - Explicitly drops dead/archived tools: Roo Code (archived May 2026) and Continue (wound down June 2026).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import ipaddress
import json
from pathlib import Path
import re
try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]
from typing import Any, Mapping
import urllib.error
import urllib.parse
import urllib.request


SUPPORTED_APPS: tuple[str, ...] = (
    "codex",
    "claude_code",
    "opencode",
    "cline",
    "odysseus",
    "ssn",
)

# Dead/archived tools intentionally excluded from exporters as of Jan 2027.
DROPPED_DEAD_APPS: frozenset[str] = frozenset({"roo_code", "continue"})

# Verified real flags for arcane/serve/universal_server.py (never --mmproj or --api-key).
UNIVERSAL_SERVER_CLI_FLAGS: dict[str, Any] = {
    "vision": "--vision",
    "lora": "--lora",
    "auth_token_file": "--auth-token-file",
    "model_name": "--model-name",
    "unsupported_aliases": ["--mmproj", "--api-key"],
}

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{12,}\b")),
    ("github_pat_classic", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("github_pat_fine", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\b")),
)

_UNSAFE_BIND_RE = re.compile(r"(?:^|[^0-9.])0\.0\.0\.0(?:$|[^0-9.])")

# Claude Code Gateway Hint Header routing rules (`CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`).
CLAUDE_REQUEST_CLASS_ROUTING: dict[str, dict[str, Any]] = {
    "main": {
        "tier": "primary_local",
        "prefer_peer": False,
        "priority": "high",
        "preserve_thinking": True,
        "slot": "primary",
    },
    "subagent": {
        "tier": "idle_p2p_peer_or_secondary",
        "prefer_peer": True,
        "priority": "normal",
        "preserve_thinking": True,
        "slot": "peer_or_secondary",
    },
    "workflow": {
        "tier": "idle_p2p_peer_or_secondary",
        "prefer_peer": True,
        "priority": "normal",
        "preserve_thinking": True,
        "slot": "peer_or_secondary",
    },
    "compaction": {
        "tier": "fast_local_or_idle_peer",
        "prefer_peer": True,
        "priority": "low",
        "preserve_thinking": False,
        "slot": "fast_aux",
    },
    "auxiliary": {
        "tier": "fast_draft_or_idle_peer",
        "prefer_peer": True,
        "priority": "low",
        "preserve_thinking": False,
        "slot": "fast_aux",
    },
}


class SecurityAuditError(ValueError):
    """Raised when generated configs contain real secrets or unsafe network binds."""


def _validate_host(host: str, *, allow_lan: bool = True) -> str:
    cleaned = host.strip()
    if not cleaned:
        raise ValueError("Host must not be empty.")
    if cleaned in {"0.0.0.0", "::", "[::]", "*"} or _UNSAFE_BIND_RE.search(cleaned):
        raise SecurityAuditError(f"Unsafe wildcard bind host rejected: {cleaned!r}")
    if not allow_lan:
        try:
            ip = ipaddress.ip_address(cleaned)
            if not ip.is_loopback:
                raise SecurityAuditError(f"Non-loopback host rejected: {cleaned!r}")
        except ValueError:
            if cleaned not in {"localhost", "host.docker.internal"}:
                raise SecurityAuditError(f"Unexpected non-loopback hostname: {cleaned!r}")
    return cleaned


@dataclass(frozen=True)
class ArcaneTarget:
    """Connection parameters for a local Arcane server instance."""

    host: str = "127.0.0.1"
    port: int = 8001
    scheme: str = "http"
    model_id: str = "qwen3-coder-30b-a3b"
    context_length: int = 65536
    max_output_tokens: int = 16384
    api_key_env: str = "ARCANE_API_KEY"
    docker_host_alias: str = "host.docker.internal"
    obs_lan_host: str | None = None
    include_vdoninja_mcp: bool = False
    auth_required: bool = False
    honor_think_false: bool = False

    def __post_init__(self) -> None:
        _validate_host(self.host)
        _validate_host(self.docker_host_alias)
        if self.obs_lan_host is not None:
            _validate_host(self.obs_lan_host)
        if not (1 <= self.port <= 65535):
            raise ValueError(f"Invalid port: {self.port}")
        if self.scheme not in {"http", "https"}:
            raise ValueError(f"Unsupported scheme: {self.scheme!r}")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", self.api_key_env):
            raise ValueError(f"api_key_env must be an uppercase env var name, got {self.api_key_env!r}")

    @property
    def base_root(self) -> str:
        """Root URL WITHOUT /v1 (required by Claude Code ANTHROPIC_BASE_URL)."""
        return f"{self.scheme}://{self.host}:{self.port}"

    @property
    def base_v1(self) -> str:
        """OpenAI-compatible base URL WITH /v1 (Codex, OpenCode, Cline, SSN)."""
        return f"{self.base_root}/v1"

    @property
    def odysseus_docker_v1(self) -> str:
        """Docker container -> host URL for Dockerized Odysseus."""
        return f"{self.scheme}://{self.docker_host_alias}:{self.port}/v1"

    @property
    def ssn_tts_endpoint(self) -> str:
        """OBS/SSN TTS endpoint (uses obs_lan_host for 2-PC OBS setups when specified)."""
        tts_host = self.obs_lan_host if self.obs_lan_host else self.host
        return f"{self.scheme}://{tts_host}:{self.port}/v1/audio/speech"


def _toml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def strip_jsonc_comments(raw: str) -> str:
    """Strip // line and /* block */ comments from JSONC without touching string literals."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_string = False
    escape = False
    while i < n:
        ch = raw[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] not in "\r\n":
                i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def export_codex_config(
    target: ArcaneTarget,
    *,
    include_vdoninja_mcp: bool | None = None,
) -> dict[str, Any]:
    """Emit user-level ~/.codex/config.toml for Codex CLI v0.118+ (/v1/responses)."""
    use_vdoninja_mcp = (
        target.include_vdoninja_mcp
        if include_vdoninja_mcp is None
        else bool(include_vdoninja_mcp)
    )
    env_key_line = (
        f"env_key = {_toml_quote(target.api_key_env)}"
        if target.auth_required
        else (
            f"# env_key = {_toml_quote(target.api_key_env)}  "
            "# Uncomment when universal_server.py uses --auth-token-file."
        )
    )
    lines = [
        "# Target: user-level ~/.codex/config.toml (Windows: %USERPROFILE%\\.codex\\config.toml)",
        "# Project-local .codex/config.toml ignores [model_providers.*] by design.",
        "# Codex CLI v0.118+ removed wire_api = \"chat\" and requires POST /v1/responses,",
        "# custom freeform apply_patch tool support, reasoning passback, and JSON SSE events.",
        f"model = {_toml_quote(target.model_id)}",
        'model_provider = "arcane"',
        "",
        "[model_providers.arcane]",
        'name = "Arcane Local"',
        f"base_url = {_toml_quote(target.base_v1)}",
        'wire_api = "responses"',
        env_key_line,
        "stream_idle_timeout_ms = 600000",
        "requires_openai_auth = false",
        "",
        "[features]",
        "# Keep apply_patch enabled; Arcane must preserve type = \"custom\" tools on /v1/responses.",
        "apply_patch_freeform = true",
        "",
    ]
    if use_vdoninja_mcp:
        lines.extend(
            [
                "[mcp_servers.vdoninja_core]",
                'command = "npx"',
                'args = ["-y", "@vdoninja/mcp", "--tool-profile", "core"]',
                'env = { VDON_MCP_TOOL_PROFILE = "core" }',
                "",
            ]
        )
    toml_text = "\n".join(lines)
    parsed = tomllib.loads(toml_text) if tomllib is not None else None
    return {
        "app": "codex",
        "target_path": "~/.codex/config.toml",
        "windows_path": "%USERPROFILE%\\.codex\\config.toml",
        "auth_mode": "env_key" if target.auth_required else "none",
        "api_key_env": target.api_key_env,
        "toml": toml_text,
        "parsed": parsed,
    }


def verify_codex_sse_keepalives(raw_sse: str) -> dict[str, Any]:
    """Verify an SSE stream emits real JSON response.* events instead of only : ping comments.

    Codex CLI's stream_idle_timeout_ms (default 300,000 ms) is NOT reset by SSE comment lines
    (': ping'); only JSON data events keep the stream alive during slow local prefills.
    """
    comment_pings = 0
    json_events: list[dict[str, Any]] = []
    event_types: list[str] = []
    custom_tools_seen: list[str] = []
    done_seen = False

    for raw_line in raw_sse.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(":"):
            comment_pings += 1
            continue
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                done_seen = True
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError as exc:
                return {
                    "ok": False,
                    "reason": f"Invalid JSON SSE event: {exc}",
                    "comment_pings": comment_pings,
                    "json_event_count": len(json_events),
                }
            if isinstance(obj, dict):
                json_events.append(obj)
                ev_type = str(obj.get("type", ""))
                if ev_type:
                    event_types.append(ev_type)
                item = obj.get("item")
                if isinstance(item, dict) and item.get("type") in {"custom_tool_call", "function_call"}:
                    name = item.get("name")
                    if isinstance(name, str):
                        custom_tools_seen.append(name)

    has_created = "response.created" in event_types
    has_completed = "response.completed" in event_types
    has_delta_or_heartbeat = any(
        t in event_types
        for t in (
            "response.output_text.delta",
            "response.function_call_arguments.delta",
            "response.custom_tool_call_input.delta",
            "response.in_progress",
        )
    )
    only_comment_pings = comment_pings > 0 and len(json_events) == 0
    ok = (not only_comment_pings) and has_created and has_completed and has_delta_or_heartbeat
    reason = "ok"
    if only_comment_pings:
        reason = "SSE stream sent only ': ping' comments, which do NOT reset Codex stream_idle_timeout_ms."
    elif not ok:
        reason = (
            "Incomplete /v1/responses SSE lifecycle: expected response.created, "
            "at least one JSON delta/in_progress heartbeat, and response.completed."
        )
    return {
        "ok": ok,
        "reason": reason,
        "comment_pings": comment_pings,
        "json_event_count": len(json_events),
        "event_types": event_types,
        "custom_tools_seen": custom_tools_seen,
        "done_seen": done_seen,
    }


def probe_codex_responses_endpoint(base_v1: str, model: str, timeout_s: float = 10.0) -> dict[str, Any]:
    """Send a minimal streaming POST /v1/responses probe with custom apply_patch tool."""
    url = base_v1.rstrip("/") + "/responses"
    body = {
        "model": model,
        "input": [{"role": "user", "content": "Reply with OK"}],
        "tools": [
            {"type": "custom", "name": "apply_patch", "description": "Apply a file patch"}
        ],
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        result = verify_codex_sse_keepalives(raw)
        result["status"] = resp.status
        return result


def export_claude_code_settings(target: ArcaneTarget) -> dict[str, Any]:
    """Emit ~/.claude/settings.json env config + x-claude-code-request-class peer routing rules."""
    ctx_len = int(target.context_length)
    compact_window = min(100000, max(2048, int(ctx_len * 0.75)))
    if compact_window >= ctx_len and ctx_len > 1:
        compact_window = max(1, int(ctx_len * 0.75))
    auth_token = f"${{{target.api_key_env}}}" if target.auth_required else "arcane-local"
    settings = {
        "env": {
            # CRITICAL: Claude Code appends /v1/messages?beta=true; base URL must NOT end in /v1.
            "ANTHROPIC_BASE_URL": target.base_root,
            "ANTHROPIC_AUTH_TOKEN": auth_token,
            "ANTHROPIC_MODEL": target.model_id,
            "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(compact_window),
            "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
        }
    }
    return {
        "app": "claude_code",
        "target_path": "~/.claude/settings.json",
        "windows_path": "%USERPROFILE%\\.claude\\settings.json",
        "auth_mode": "env_var" if target.auth_required else "local_placeholder",
        "api_key_env": target.api_key_env,
        "settings": settings,
        "peer_routing_header": "x-claude-code-request-class",
        "peer_routing_rules": CLAUDE_REQUEST_CLASS_ROUTING,
    }


def route_claude_request_class(
    headers: Mapping[str, str],
    peers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Select local slot or idle trusted P2P peer using x-claude-code-request-class."""
    req_class = "main"
    for k, v in headers.items():
        if k.lower() == "x-claude-code-request-class":
            candidate = v.strip().lower()
            if candidate in CLAUDE_REQUEST_CLASS_ROUTING:
                req_class = candidate
            break

    rule = CLAUDE_REQUEST_CLASS_ROUTING[req_class]
    chosen_peer: dict[str, Any] | None = None
    if rule["prefer_peer"] and peers:
        idle_trusted = [
            p for p in peers
            if p.get("status") == "idle" and p.get("trusted", False) and not _UNSAFE_BIND_RE.search(str(p.get("url", "")))
        ]
        if idle_trusted:
            idle_trusted.sort(key=lambda p: (int(p.get("queue_depth", 0)), float(p.get("rtt_ms", 9999.0))))
            chosen_peer = idle_trusted[0]

    return {
        "request_class": req_class,
        "target": "p2p_peer" if chosen_peer else "local",
        "peer_id": chosen_peer.get("peer_id") if chosen_peer else "local-primary",
        "priority": rule["priority"],
        "preserve_thinking": rule["preserve_thinking"],
        "tier": rule["tier"],
    }


def export_opencode_jsonc(
    target: ArcaneTarget,
    *,
    include_vdoninja_mcp: bool | None = None,
) -> dict[str, Any]:
    """Emit opencode.jsonc tuned for Arcane's configured port, tools=true, and explicit limits."""
    use_vdoninja_mcp = (
        target.include_vdoninja_mcp
        if include_vdoninja_mcp is None
        else bool(include_vdoninja_mcp)
    )
    ctx_len = int(target.context_length)
    output_limit = min(int(target.max_output_tokens), max(512, ctx_len // 2))
    if output_limit >= ctx_len and ctx_len > 1:
        output_limit = max(1, ctx_len // 2)
    api_key = f"{{env:{target.api_key_env}}}" if target.auth_required else "arcane-local"
    payload: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "update": "disable",
        "provider": {
            "arcane": {
                "npm": "@opencode/ai/providers/openai-compatible",
                "name": "Arcane Local",
                "options": {
                    "baseURL": target.base_v1,
                    "apiKey": api_key,
                    "headerTimeout": 300000,
                    "chunkTimeout": 900000,
                    "encoding": "none",
                },
                "compatibility": {
                    "reasoningField": "reasoning_content",
                    "requireReasoning": True,
                    "requireSignature": False,
                    "maxTokensField": "max_completion_tokens",
                    "requireFinishReason": True,
                    "streamUsage": True,
                },
                "models": {
                    target.model_id: {
                        "name": target.model_id,
                        "tools": True,
                        "reasoning": True,
                        "limit": {
                            "context": ctx_len,
                            "output": output_limit,
                        },
                    }
                },
            }
        },
        "model": f"arcane/{target.model_id}",
    }
    if use_vdoninja_mcp:
        payload["mcp"] = {
            "vdoninja_core": {
                "type": "local",
                "command": ["npx", "-y", "@vdoninja/mcp", "--tool-profile", "core"],
                "enabled": True,
                "codemode": True,
            }
        }
    json_body = json.dumps(payload, indent=2)
    header_lines = [
        "// Target: ./opencode.jsonc or ~/.config/opencode/opencode.jsonc",
        f"// Arcane runs on port {target.port} (not auto-probed 11434/1234/8000) and requires explicit",
        "// tools: true + explicit context/output limits to prevent 200K fallback OOMs.",
    ]
    if use_vdoninja_mcp:
        header_lines.append(
            "// OpenCode v2 probes MCP 2026-07-28 (server/discover) and wraps tools via codemode."
        )
    header_lines.extend([json_body, ""])
    jsonc_text = "\n".join(header_lines)
    parsed = json.loads(strip_jsonc_comments(jsonc_text))
    return {
        "app": "opencode",
        "target_path": "opencode.jsonc",
        "auth_mode": "env_var" if target.auth_required else "local_placeholder",
        "api_key_env": target.api_key_env,
        "jsonc": jsonc_text,
        "parsed": parsed,
    }


def export_cline_settings(target: ArcaneTarget) -> dict[str, Any]:
    """Emit Cline BYOK compact-prompt settings JSON + isolated MCP settings path."""
    api_key = f"${{{target.api_key_env}}}" if target.auth_required else "arcane-local"
    ctx_len = int(target.context_length)
    max_tokens = min(int(target.max_output_tokens), ctx_len)
    settings = {
        "cline.apiProvider": "openai",
        "cline.openAiBaseUrl": target.base_v1,
        "cline.openAiApiKey": api_key,
        "cline.openAiModelId": target.model_id,
        "cline.useCompactPrompt": True,
        "cline.enableNativeToolCalling": True,
        "cline.reasoningEffort": "medium",
        "cline.openAiModelInfo": {
            "maxTokens": max_tokens,
            "contextWindow": ctx_len,
            "supportsImages": False,
            "supportsPromptCache": True,
            "supportsReasoningEffort": True,
        },
    }
    return {
        "app": "cline",
        "target_path": "~/.cline/data/settings/cline_settings.json",
        "cline_mcp_settings_path": "~/.cline/data/settings/cline_mcp_settings.json",
        "auth_mode": "env_var" if target.auth_required else "local_placeholder",
        "api_key_env": target.api_key_env,
        "notes": [
            "ClinePass/Cline credits retire Jan 15, 2027 (Replit transition); local BYOK remains supported.",
            "Keep cline.useCompactPrompt=true so local <=64K context windows do not choke on full prompt.",
            "Cline isolates MCP servers in cline_mcp_settings.json rather than VS Code settings.json.",
            (
                f"Export {target.api_key_env} or substitute your token when universal_server.py uses --auth-token-file."
                if target.auth_required
                else f"Uses unauthenticated local placeholder 'arcane-local'; enable auth_required and set {target.api_key_env} if server uses --auth-token-file."
            ),
        ],
        "settings": settings,
    }


def export_odysseus_docker_override(
    target: ArcaneTarget,
    *,
    honor_think_false: bool | None = None,
) -> dict[str, Any]:
    """Emit Odysseus v1.0.9 Docker override + Ajax-9B / Ajax-Router endpoint contract."""
    use_honor_think_false = (
        target.honor_think_false
        if honor_think_false is None
        else bool(honor_think_false)
    )
    compose_lines = [
        "# Target: docker-compose.arcane.yml (used alongside Odysseus docker-compose.yml)",
        "# Example: COMPOSE_FILE=docker-compose.yml:docker-compose.arcane.yml docker compose up -d",
        "services:",
        "  odysseus:",
        "    environment:",
        '      APP_BIND: "127.0.0.1"',
        '      ARCANE_ENDPOINT_URL: "' + target.odysseus_docker_v1 + '"',
    ]
    if target.auth_required:
        compose_lines.append(f'      {target.api_key_env}: "${{{target.api_key_env}}}"')
    compose_lines.extend(
        [
            "    extra_hosts:",
            '      - "host.docker.internal:host-gateway"',
            "",
        ]
    )
    compose_override_yaml = "\n".join(compose_lines)
    endpoints = {
        "primary_agent": {
            "name": "Arcane Ajax-9B",
            "base_url": target.odysseus_docker_v1,
            "model": "ajax-9b",
            "adapter": "ajax-adapter",
            "mmproj": "ajax-9b-mmproj",
            "chat_template_parser": "qwen3_coder",
            "kv_cache_dtype": "fp8",
            "context_length": max(target.context_length, 65536),
            "preserve_thinking": True,
            "reasoning_field": "reasoning_content",
            "honor_think_false_and_reasoning_effort_none": use_honor_think_false,
            "thinking_behavior_note": (
                "Arcane defaults to preserve_thinking=True; explicit think=false / "
                "reasoning_effort='none' suppression is opt-in and template/architecture-dependent "
                "(suppressed on nemochonk/muse/inkling/gemma4, and pre-closed "
                "<think>\\n\\n</think>\\n\\n on qwen35 only when supported by the chat template)."
            ),
            "accept_empty_optional_tool_args": True,
            "preserve_kv_prefix_after_tools": True,
        },
        "tool_router": {
            "name": "Arcane Ajax-Router",
            "base_url": target.odysseus_docker_v1,
            "model": "ajax-router-0.8b",
            "adapter": "ajax-router",
            "top_k_tools": 8,
            "total_tools_budget": 91,
        },
    }
    return {
        "app": "odysseus",
        "version_target": "1.0.9",
        "target_path": "docker-compose.arcane.yml",
        "auth_mode": "env_var" if target.auth_required else "none",
        "api_key_env": target.api_key_env,
        "docker_compose_override_yaml": compose_override_yaml,
        "endpoints": endpoints,
    }


def verify_preserve_thinking(
    base_v1: str,
    model: str = "ajax-9b",
    *,
    api_key: str | None = None,
    min_delta: int = 40,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Probe whether an OpenAI-compatible server preserves prior reasoning across turns/tool loops.

    Executes the two-scenario prompt_tokens delta test (cross-turn and in-loop) across both
    `reasoning_content` and `reasoning` fields, preventing the -16.7 pt / 3.6x DeepSWE degradation.
    """
    canary = "PROBE-CANARY-7F3A"
    reasoning_block = (
        f"{canary} Plan: inspect target file first, verify existing invariant on line 12, "
        "apply minimal deterministic patch, and avoid modifying unrelated exports because "
        f"downstream contract checks depend on original formatting. {canary}"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]

    def _assistant(content: str, field: str | None, tool_call: tuple[str, str] | None = None) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if field:
            msg[field] = reasoning_block
        if tool_call:
            tc_id, cmd = tool_call
            msg["tool_calls"] = [
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                }
            ]
        return msg

    def _build_cross_turn(field: str | None) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Why does test_io fail? Do not edit yet."},
            _assistant("File opened in text mode instead of binary mode.", field),
            {"role": "user", "content": "Good. Now fix it."},
        ]

    def _build_in_loop(field: str | None) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix failing test in tests/test_io.py."},
            _assistant("", field, ("call_1", "cat tests/test_io.py")),
            {"role": "tool", "tool_call_id": "call_1", "content": "assert read('a') == b'x'"},
        ]

    def _prompt_tokens(messages: list[dict[str, Any]]) -> int:
        payload = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "max_tokens": 1,
            "temperature": 0,
            "chat_template_kwargs": {"preserve_thinking": True},
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            base_v1.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        prompt_tokens = data.get("usage", {}).get("prompt_tokens")
        if not isinstance(prompt_tokens, int):
            raise ValueError("Server response missing integer usage.prompt_tokens")
        return prompt_tokens

    scenarios_report: list[dict[str, Any]] = []
    dropped_scenarios: list[str] = []
    for name, builder in (("cross_turn", _build_cross_turn), ("in_loop", _build_in_loop)):
        base = _prompt_tokens(builder(None))
        kept_any = False
        field_results: dict[str, dict[str, Any]] = {}
        for field in ("reasoning_content", "reasoning"):
            with_r = _prompt_tokens(builder(field))
            delta = with_r - base
            kept = delta >= min_delta
            if kept:
                kept_any = True
            field_results[field] = {
                "base_prompt_tokens": base,
                "with_reasoning_prompt_tokens": with_r,
                "delta": delta,
                "kept": kept,
            }
        if not kept_any:
            dropped_scenarios.append(name)
        scenarios_report.append({"scenario": name, "kept_by_any_field": kept_any, "fields": field_results})

    return {
        "passed": len(dropped_scenarios) == 0,
        "dropped_scenarios": dropped_scenarios,
        "scenarios": scenarios_report,
    }


def export_ssn_and_mcp_preset(target: ArcaneTarget) -> dict[str, Any]:
    """Emit SSApp 0.4.40+ / OBS TTS+LLM setup + @vdoninja/mcp core (9-tool) guarded preset."""
    tts_url = target.ssn_tts_endpoint
    qs = urllib.parse.urlencode(
        {
            "session": "YOUR_SESSION",
            "speech": "en-US",
            "ttsprovider": "customtts",
            "openaiendpoint": tts_url,
            "openaimodel": "tts-1",
            "voiceopenai": "af_bella",
            "openaiformat": "wav",
            "openaispeed": "1.0",
        }
    )
    dock_url = f"dock.html?{qs}"

    mcp_preset = {
        "mcpServers": {
            "vdoninja_core": {
                "command": "npx",
                "args": ["-y", "@vdoninja/mcp", "--tool-profile", "core", "--read-only"],
                "env": {
                    "VDON_MCP_TOOL_PROFILE": "core",
                    "VDON_MCP_TOOL_COUNT": "9",
                    "SSN_READ_ONLY": "true",
                },
            }
        },
        "untrusted_chat_guard": {
            "profile": "core",
            "expected_tool_count": 9,
            "observer_role_only": True,
            "allow_controller_lease": False,
            "disable_coding_tools_on_chat_turn": True,
            "enable_censor_bot_prefilter": True,
            "max_input_chars": 1000,
        },
    }

    return {
        "app": "ssn",
        "ssapp_min_version": "0.4.40",
        "ssapp_local_control_url": "http://127.0.0.1:17777",
        "ssapp_ws_relay_url": "ws://127.0.0.1:3003",
        "auth_mode": "env_var" if target.auth_required else "none",
        "api_key_env": target.api_key_env,
        "llm_chat_endpoint": f"{target.base_v1}/chat/completions",
        "tts_endpoint": tts_url,
        "obs_dock_url": dock_url,
        "localhost_trap_warning": (
            "OBS on a second streaming PC cannot reach 127.0.0.1; pass --obs-lan-host <LAN_IP>."
            if target.obs_lan_host is None and target.host in {"127.0.0.1", "localhost"}
            else "Using explicit OBS LAN host for multi-PC OBS Browser Source reachability."
        ),
        "required_extension_toggles": [
            "Enable remote API control of extension",
            "Send chat messages to API server",
            "Enable a consuming feature (Primary chat bot / Co-host / Translation)",
        ],
        "mcp_preset": mcp_preset,
    }


def verify_ssn_cors_pna_headers(headers: Mapping[str, str]) -> dict[str, Any]:
    """Verify exact CORS + Private Network Access (PNA) headers required by OBS / Chrome."""
    norm = {k.lower(): v.strip() for k, v in headers.items()}
    errors: list[str] = []

    acao = norm.get("access-control-allow-origin", "")
    if not acao:
        errors.append("Missing Access-Control-Allow-Origin")

    methods_raw = norm.get("access-control-allow-methods", "")
    methods = {m.strip().upper() for m in methods_raw.split(",") if m.strip()}
    for req_method in ("POST", "OPTIONS"):
        if req_method not in methods:
            errors.append(f"Access-Control-Allow-Methods missing {req_method}")

    allow_headers_raw = norm.get("access-control-allow-headers", "")
    allow_headers = {h.strip().lower() for h in allow_headers_raw.split(",") if h.strip()}
    if "content-type" not in allow_headers and "*" not in allow_headers:
        errors.append("Access-Control-Allow-Headers must allow Content-Type (or *)")

    pna = norm.get("access-control-allow-private-network", "").lower()
    if pna != "true":
        errors.append(f"Access-Control-Allow-Private-Network must be 'true', got {pna!r}")

    return {"ok": len(errors) == 0, "errors": errors, "normalized_headers": norm}


def probe_ssn_cors_pna(
    url: str,
    origin: str = "https://socialstream.ninja",
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Send a browser-equivalent PNA preflight OPTIONS request and validate headers."""
    req = urllib.request.Request(
        url,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
            "Access-Control-Request-Private-Network": "true",
        },
        method="OPTIONS",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        result = verify_ssn_cors_pna_headers(dict(resp.headers.items()))
        result["status"] = resp.status
        return result


def audit_security(payload: Any, label: str = "bundle") -> dict[str, Any]:
    """Scan any exported structure recursively for leaked real secrets or 0.0.0.0 binds."""
    findings: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, str):
            for secret_name, pat in _SECRET_PATTERNS:
                if pat.search(node):
                    findings.append(f"{path}: matched secret pattern {secret_name}")
            if _UNSAFE_BIND_RE.search(node):
                findings.append(f"{path}: unsafe 0.0.0.0 wildcard bind/URL detected")
        elif isinstance(node, Mapping):
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, label)
    if findings:
        raise SecurityAuditError("; ".join(findings))
    return {"ok": True, "label": label, "findings": []}


def export_all(
    target: ArcaneTarget,
    *,
    include_vdoninja_mcp: bool | None = None,
    honor_think_false: bool | None = None,
) -> dict[str, Any]:
    """Generate and security-audit all Tier-1 Connect-Apps presets (excludes dead Roo/Continue)."""
    bundle = {
        "supported_apps": list(SUPPORTED_APPS),
        "dropped_dead_apps": sorted(DROPPED_DEAD_APPS),
        "codex": export_codex_config(target, include_vdoninja_mcp=include_vdoninja_mcp),
        "claude_code": export_claude_code_settings(target),
        "opencode": export_opencode_jsonc(target, include_vdoninja_mcp=include_vdoninja_mcp),
        "cline": export_cline_settings(target),
        "odysseus": export_odysseus_docker_override(target, honor_think_false=honor_think_false),
        "ssn": export_ssn_and_mcp_preset(target),
    }
    audit_security(bundle, label="export_all")
    return bundle


def write_exported_bundle(bundle: Mapping[str, Any], out_dir: Path) -> list[Path]:
    """Write ready-to-use client files under out_dir and return written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    files: dict[str, str] = {
        "codex.config.toml": bundle["codex"]["toml"],
        "claude_code.settings.json": json.dumps(bundle["claude_code"]["settings"], indent=2) + "\n",
        "claude_code.peer_routing.json": json.dumps(bundle["claude_code"]["peer_routing_rules"], indent=2) + "\n",
        "opencode.jsonc": bundle["opencode"]["jsonc"],
        "cline.settings.json": json.dumps(bundle["cline"]["settings"], indent=2) + "\n",
        "odysseus.docker-compose.override.yml": bundle["odysseus"]["docker_compose_override_yaml"],
        "odysseus.endpoints.json": json.dumps(bundle["odysseus"]["endpoints"], indent=2) + "\n",
        "ssn.preset.json": json.dumps(bundle["ssn"], indent=2) + "\n",
        "vdoninja_mcp.core_guarded.json": json.dumps(bundle["ssn"]["mcp_preset"], indent=2) + "\n",
    }
    for filename, content in files.items():
        path = out_dir / filename
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit verified Arcane Connect-Apps configurations.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", default="qwen3-coder-30b-a3b")
    parser.add_argument("--context-length", type=int, default=65536)
    parser.add_argument("--obs-lan-host", default=None)
    parser.add_argument(
        "--include-vdoninja-mcp",
        action="store_true",
        help="Opt in to emitting @vdoninja/mcp npx server entries in Codex and OpenCode configs.",
    )
    parser.add_argument(
        "--auth-required",
        action="store_true",
        help="Emit env-var references (instead of local unauthenticated placeholders) for servers using --auth-token-file.",
    )
    parser.add_argument(
        "--honor-think-false",
        action="store_true",
        help="Set Odysseus honor_think_false_and_reasoning_effort_none=true when targeting compatible templates/models.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional directory to write generated files.")
    args = parser.parse_args(argv)

    target = ArcaneTarget(
        host=args.host,
        port=args.port,
        model_id=args.model,
        context_length=args.context_length,
        obs_lan_host=args.obs_lan_host,
        include_vdoninja_mcp=args.include_vdoninja_mcp,
        auth_required=args.auth_required,
        honor_think_false=args.honor_think_false,
    )
    bundle = export_all(target)
    if args.out is not None:
        paths = write_exported_bundle(bundle, args.out)
        print(json.dumps({"security_audit": "passed", "written": [str(p) for p in paths]}, indent=2))
    else:
        print(json.dumps({"security_audit": "passed", "apps": bundle["supported_apps"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
