<#
.SYNOPSIS
  Turnkey Windows 11 Arc Pro B70 first-silicon qualification harness for portable Arcane release ZIPs.
.DESCRIPTION
  Extracts a portable Windows release ZIP (e.g. arcane-v2.11-universal-bmg_g31-win64-x86_64.zip) to a
  temporary directory, verifies SHA256SUMS.txt + manifest.json + zero-oneAPI bare PATH, launches
  `python -I -B serve\universal_server.py` driving `bin\arcane.exe` (or a mock worker under
  -MockEngineDryRun for headless CI), exercises /health, /v1/models, /v1/messages (Claude Code),
  /v1/responses (Codex CLI non-stream + SSE stream), and /v1/chat/completions, verifies zero orphan
  processes, emits a structured JSON receipt, and prunes the temporary extraction directory on exit.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ReleaseZip,

    [string]$ModelPath = '',

    [int]$Port = 0,

    [int]$Ctx = 8192,

    [ValidateSet('f16', 'q8', 'q8_0', 'fp4')]
    [string]$Kv = 'q8_0',

    [string]$Cards = '0',

    [int]$StartupTimeoutSec = 180,

    [string]$OutJson = '',

    [switch]$MockEngineDryRun,

    [switch]$KeepExtracted
)

$ErrorActionPreference = 'Stop'

function Get-FreeLoopbackPort {
    $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $p = ([System.Net.IPEndPoint]$listener.LocalEndpoint).Port
    $listener.Stop()
    return $p
}

function Expand-ZipSafely {
    param([string]$ZipFile, [string]$DestDir)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $destFull = [System.IO.Path]::GetFullPath($DestDir).TrimEnd('\', '/') + '\'
    $archive = [System.IO.Compression.ZipFile]::OpenRead($ZipFile)
    try {
        foreach ($entry in $archive.Entries) {
            $raw = $entry.FullName
            if ([string]::IsNullOrWhiteSpace($raw)) { throw "Empty entry in ZIP archive." }
            if ($raw.StartsWith('/') -or $raw.StartsWith('\') -or ($raw.Length -ge 2 -and $raw[1] -eq ':') -or $raw.Contains('..')) {
                throw "Unsafe ZIP entry path blocked (zip-slip): $raw"
            }
            $rel = $raw -replace '/', '\'
            $target = [System.IO.Path]::GetFullPath((Join-Path $DestDir $rel))
            if (-not $target.StartsWith($destFull, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "ZIP entry escapes extraction root: $raw"
            }
            if ($raw.EndsWith('/') -or $raw.EndsWith('\')) {
                New-Item -ItemType Directory -Path $target -Force | Out-Null
            } else {
                $parent = Split-Path -Parent $target
                if ($parent) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
            }
        }
    } finally {
        $archive.Dispose()
    }
}

function Get-PythonExecutable {
    $cmd = Get-Command python -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notlike '*\WindowsApps\*' } |
        Select-Object -First 1
    if (-not $cmd) {
        $cmd = Get-Command python3 -CommandType Application -ErrorAction SilentlyContinue |
            Where-Object { $_.Source -notlike '*\WindowsApps\*' } |
            Select-Object -First 1
    }
    if (-not $cmd) { throw 'Python 3 executable not found on PATH.' }
    return $cmd.Source
}

function Stop-ProcessTree {
    param([int]$RootPid)
    if ($RootPid -le 0) { return }
    try {
        $proc = Get-Process -Id $RootPid -ErrorAction SilentlyContinue
        if ($proc -and -not $proc.HasExited) {
            & taskkill.exe /PID $RootPid /T /F 2>$null | Out-Null
        }
    } catch { }
}

function Count-OrphanProcesses {
    param([string]$ExtractDir, [int]$ServerPid)
    $count = 0
    try {
        $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
        foreach ($p in $procs) {
            if ($p.ProcessId -eq $ServerPid -or $p.ParentProcessId -eq $ServerPid) {
                $count++
                continue
            }
            $cl = [string]$p.CommandLine
            if ($ExtractDir -and $cl -and ($cl.IndexOf($ExtractDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0)) {
                $count++
            }
        }
    } catch { }
    return $count
}

if (-not (Test-Path -LiteralPath $ReleaseZip)) {
    throw "Release ZIP not found: $ReleaseZip"
}
$zipFull = (Resolve-Path -LiteralPath $ReleaseZip).Path
if (-not $MockEngineDryRun) {
    if ([string]::IsNullOrWhiteSpace($ModelPath) -or -not (Test-Path -LiteralPath $ModelPath)) {
        throw "Provide a valid -ModelPath GGUF file (or pass -MockEngineDryRun for headless CI)."
    }
    $ModelPath = (Resolve-Path -LiteralPath $ModelPath).Path
} elseif (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
    if (-not (Test-Path -LiteralPath $ModelPath)) {
        throw "ModelPath not found: $ModelPath"
    }
    $ModelPath = (Resolve-Path -LiteralPath $ModelPath).Path
}

if ($Port -le 0) { $Port = Get-FreeLoopbackPort }
$pyExe = Get-PythonExecutable
$tmpRoot = Join-Path $env:TEMP ("arcane_win11_smoke_" + [Guid]::NewGuid().ToString('N').Substring(0, 10))
$extractDir = Join-Path $tmpRoot 'extracted'
$serverProc = $null
$serverPid = 0
$receipt = [ordered]@{
    schema              = 'arcane.win11.smoke.v1'
    ok                  = $false
    mode                = $(if ($MockEngineDryRun) { 'mock_engine_dry_run' } else { 'live_silicon' })
    release_zip         = (Split-Path -Leaf $zipFull)
    release_zip_sha256  = (Get-FileHash -LiteralPath $zipFull -Algorithm SHA256).Hash.ToLowerInvariant()
    release_tag         = ''
    gpu_target          = ''
    oneapi_runtime_mode = ''
    sha256sums_verified = 0
    manifest_verified   = $false
    bare_path_engine_rc = -1
    port                = $Port
    ctx                 = $Ctx
    kv                  = $Kv
    load_s              = $null
    ttft_ms             = $null
    tok_per_s           = $null
    checks              = [ordered]@{}
    orphans             = -1
    temp_pruned         = $false
    error               = $null
}

try {
    New-Item -ItemType Directory -Path $extractDir -Force | Out-Null
    Expand-ZipSafely -ZipFile $zipFull -DestDir $extractDir

    # 1. Locate package root with manifest.json
    $manifests = @(Get-ChildItem -LiteralPath $extractDir -Filter 'manifest.json' -Recurse -File)
    if ($manifests.Count -ne 1) {
        throw "Expected exactly 1 manifest.json in release ZIP, found $($manifests.Count)."
    }
    $pkgDir = $manifests[0].DirectoryName
    $manifestPath = $manifests[0].FullName
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $receipt.release_tag = [string]$manifest.release
    $receipt.gpu_target = [string]$manifest.gpu_target
    $receipt.oneapi_runtime_mode = [string]$manifest.oneapi_runtime_mode

    # 2. Verify manifest binaries SHA-256
    if (-not $manifest.binaries) { throw 'manifest.json missing binaries section.' }
    foreach ($prop in $manifest.binaries.PSObject.Properties) {
        $entry = $prop.Value
        $rel = ([string]$entry.path) -replace '/', '\'
        $fp = Join-Path $pkgDir $rel
        if (-not (Test-Path -LiteralPath $fp)) { throw "Manifest binary missing: $($entry.path)" }
        $actual = (Get-FileHash -LiteralPath $fp -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne ([string]$entry.sha256).ToLowerInvariant()) {
            throw "Manifest binary SHA-256 mismatch for $($entry.path)"
        }
    }
    $receipt.manifest_verified = $true

    # 3. Verify EVERY line in SHA256SUMS.txt
    $sumsPath = Join-Path $pkgDir 'SHA256SUMS.txt'
    if (-not (Test-Path -LiteralPath $sumsPath)) { throw 'Missing SHA256SUMS.txt in release ZIP.' }
    $sumLines = @(Get-Content -LiteralPath $sumsPath -Encoding UTF8 | Where-Object { $_.Trim() -ne '' })
    if ($sumLines.Count -eq 0) { throw 'SHA256SUMS.txt is empty.' }
    $verifiedFiles = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($line in $sumLines) {
        if ($line -notmatch '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            throw "Malformed SHA256SUMS.txt line: $line"
        }
        $want = $matches[1].ToLowerInvariant()
        $rel = $matches[2].Trim()
        if ($rel.StartsWith('/') -or $rel.StartsWith('\') -or $rel.Contains('..')) {
            throw "Unsafe path in SHA256SUMS.txt: $rel"
        }
        $fp = [System.IO.Path]::GetFullPath((Join-Path $pkgDir ($rel -replace '/', '\')))
        if (-not (Test-Path -LiteralPath $fp)) { throw "File listed in SHA256SUMS.txt is missing: $rel" }
        $got = (Get-FileHash -LiteralPath $fp -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($got -ne $want) { throw "SHA256SUMS.txt mismatch for $rel (expected $want, got $got)" }
        [void]$verifiedFiles.Add($fp)
    }
    $receipt.sha256sums_verified = $verifiedFiles.Count

    # 4. Bare-PATH zero-oneAPI engine smoke check (bin\arcane.exe --help)
    $binDir = Join-Path $pkgDir 'bin'
    $arcaneExe = Join-Path $binDir 'arcane.exe'
    $servePy = Join-Path $pkgDir 'serve\universal_server.py'
    if (-not (Test-Path -LiteralPath $arcaneExe)) { throw "Missing bin\arcane.exe" }
    if (-not (Test-Path -LiteralPath $servePy)) { throw "Missing serve\universal_server.py" }

    $engPsi = New-Object System.Diagnostics.ProcessStartInfo
    $engPsi.FileName = $arcaneExe
    $engPsi.Arguments = '--help'
    $engPsi.WorkingDirectory = $binDir
    $engPsi.UseShellExecute = $false
    $engPsi.CreateNoWindow = $true
    $engPsi.RedirectStandardOutput = $true
    $engPsi.RedirectStandardError = $true
    $engPsi.EnvironmentVariables['PATH'] = 'C:\Windows\System32;C:\Windows'
    $engProc = [System.Diagnostics.Process]::Start($engPsi)
    $engOut = $engProc.StandardOutput.ReadToEnd()
    $engErr = $engProc.StandardError.ReadToEnd()
    if (-not $engProc.WaitForExit(15000)) {
        try { $engProc.Kill() } catch { }
        throw 'Bare-PATH arcane.exe --help timed out.'
    }
    $receipt.bare_path_engine_rc = $engProc.ExitCode
    if ($engProc.ExitCode -ne 0) {
        throw "Bare-PATH arcane.exe --help failed (rc=$($engProc.ExitCode)): $engErr"
    }

    # 5. Prepare engine binary & model (live silicon or mock dry-run)
    $engineBinToRun = $arcaneExe
    $modelToRun = $ModelPath
    if ($MockEngineDryRun) {
        $mockDir = Join-Path $tmpRoot 'mock'
        New-Item -ItemType Directory -Path $mockDir -Force | Out-Null
        $mockWorkerPy = Join-Path $mockDir 'mock_engine_worker.py'
        $mockWorkerCmd = Join-Path $mockDir 'mock_arcane_engine.cmd'
        $mockWorkerCode = @'
import sys

def emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

def main() -> int:
    ctx = 8192
    kv = "q8_0"
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--ctx" and i + 1 < len(argv):
            ctx = int(argv[i + 1])
        elif a == "--kv" and i + 1 < len(argv):
            kv = argv[i + 1]
    emit("@@CAP g2=1 sampling=1 cancel=1")
    emit(f"@@READY arch=qwen3 ctx={ctx} kv={kv} mode=balanced eos=0 eot=0 tok=1 slots=1")
    pending = 1
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "Q":
            emit("@@BYE")
            return 0
        if cmd == "V":
            vocab = (b"<|endoftext|>", b"OK", b".", b" ")
            emit(f"@@VOCAB {len(vocab)}")
            for piece in vocab:
                emit(piece.hex())
        elif cmd in ("R", "S", "J", "X"):
            if cmd != "X":
                emit("@@OK")
        elif cmd in ("E", "E0"):
            emit("@@IDS 1 2 3")
        elif cmd in ("F", "KP"):
            n = max(1, len(parts) - 1)
            pending = 1
            emit(f"@@FED {n} {pending} 1.25 restored=0 eval={n} restore_ms=0.00")
        elif cmd in ("G", "G2"):
            max_toks = int(parts[1]) if len(parts) > 1 else 4
            seq = [1, 2, 0][:max(1, min(max_toks, 3))]
            for tok in seq:
                emit(f"@@TOK {tok}")
            emit(f"@@DONE {len(seq)} 4.00")
        elif cmd == "PC":
            verb = parts[1] if len(parts) > 1 else "save"
            sid = parts[2] if len(parts) > 2 else "s0"
            if verb == "load":
                emit("@@PCMISS not_found 0.05")
            else:
                emit(f"@@PCOK {verb} {sid} positions=1 bytes=8 ms=0.05 evicted=0")
        else:
            emit("@@ERR unknown_cmd")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'@
        Set-Content -LiteralPath $mockWorkerPy -Value $mockWorkerCode -Encoding ASCII
        Set-Content -LiteralPath $mockWorkerCmd -Value "@echo off`r`n`"$pyExe`" -I -B `"$mockWorkerPy`" %*`r`n" -Encoding ASCII
        $engineBinToRun = $mockWorkerCmd

        if ([string]::IsNullOrWhiteSpace($modelToRun)) {
            $mockGguf = Join-Path $mockDir 'mock-qwen3-smoke.gguf'
            $genGgufPy = @'
import struct, sys
from pathlib import Path

def w_str(buf, s):
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)

buf = bytearray()
buf.extend(b"GGUF")
buf.extend(struct.pack("<IQQ", 3, 1, 5))  # v3, 1 tensor, 5 metadata KVs
# 1. general.architecture
w_str(buf, "general.architecture"); buf.extend(struct.pack("<I", 8)); w_str(buf, "qwen3")
# 2. tokenizer.ggml.model
w_str(buf, "tokenizer.ggml.model"); buf.extend(struct.pack("<I", 8)); w_str(buf, "gpt2")
# 3. tokenizer.ggml.tokens (array of 4 strings)
w_str(buf, "tokenizer.ggml.tokens"); buf.extend(struct.pack("<IIQ", 9, 8, 4))
for tok in ("<|endoftext|>", "OK", "!", " "):
    w_str(buf, tok)
# 4. tokenizer.ggml.eos_token_id
w_str(buf, "tokenizer.ggml.eos_token_id"); buf.extend(struct.pack("<II", 4, 0))
# 5. tokenizer.ggml.bos_token_id
w_str(buf, "tokenizer.ggml.bos_token_id"); buf.extend(struct.pack("<II", 4, 0))
# Tensor entry
w_str(buf, "token_embd.weight")
buf.extend(struct.pack("<IQIQ", 1, 4, 0, 0))
while len(buf) % 32 != 0:
    buf.append(0)
buf.extend(b"\x00" * 64)
Path(sys.argv[1]).write_bytes(buf)
'@
            $genGgufScript = Join-Path $mockDir 'make_gguf.py'
            Set-Content -LiteralPath $genGgufScript -Value $genGgufPy -Encoding ASCII
            & $pyExe -I -B $genGgufScript $mockGguf
            if ($LASTEXITCODE -ne 0) { throw "Failed to generate mock GGUF (rc=$LASTEXITCODE)" }
            $modelToRun = $mockGguf
        }
    }

    # 6. Launch extracted python -I -B serve\universal_server.py
    $srvStdout = Join-Path $tmpRoot 'server.stdout.log'
    $srvStderr = Join-Path $tmpRoot 'server.stderr.log'
    $cardFlag = if ($Cards -match ',') { "--cards $Cards" } else { "--card $Cards" }
    $srvArgs = "-I -B `"$servePy`" --engine-bin `"$engineBinToRun`" --model `"$modelToRun`" --host 127.0.0.1 --port $Port --ctx $Ctx --kv $Kv $cardFlag"

    $srvPsi = New-Object System.Diagnostics.ProcessStartInfo
    $srvPsi.FileName = $pyExe
    $srvPsi.Arguments = $srvArgs
    $srvPsi.WorkingDirectory = $binDir
    $srvPsi.UseShellExecute = $false
    $srvPsi.CreateNoWindow = $true
    $srvPsi.RedirectStandardOutput = $true
    $srvPsi.RedirectStandardError = $true
    $pyDir = Split-Path -Parent $pyExe
    $srvPsi.EnvironmentVariables['PATH'] = "$pyDir;C:\Windows\System32;C:\Windows"
    $srvPsi.EnvironmentVariables['PYTHONUNBUFFERED'] = '1'
    $srvPsi.EnvironmentVariables['B70_HOST_CACHE_MB'] = '1024'

    $tStart = [System.Diagnostics.Stopwatch]::StartNew()
    $serverProc = [System.Diagnostics.Process]::Start($srvPsi)
    $serverPid = $serverProc.Id
    $stdoutTask = $serverProc.StandardOutput.ReadToEndAsync()
    $stderrTask = $serverProc.StandardError.ReadToEndAsync()

    # 7. Run HTTP endpoint qualification (/health, /v1/models, /v1/messages, /v1/responses non-stream + SSE, /v1/chat/completions)
    $probePy = Join-Path $tmpRoot 'http_qualify.py'
    $probeCode = @'
import ctypes
import json
import os
import sys
import time
import urllib.error
import urllib.request

base = f"http://127.0.0.1:{int(sys.argv[1])}"
timeout_s = float(sys.argv[2])
server_pid = int(sys.argv[3]) if len(sys.argv) > 3 else 0

def pid_alive(pid):
    if pid <= 0 or os.name != "nt":
        return True
    SYNCHRONIZE = 0x00100000
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    try:
        code = ctypes.c_ulong(0)
        if ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
            return code.value == 259  # STILL_ACTIVE
        return False
    finally:
        ctypes.windll.kernel32.CloseHandle(h)

def req_json(method, path, payload=None, headers=None):
    hdrs = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode("utf-8", "replace")
        return resp.status, json.loads(body)

# Wait for /health ready (fail fast if server exits early!)
t0 = time.perf_counter()
deadline = t0 + timeout_s
health = None
last_err = None
while time.perf_counter() < deadline:
    try:
        st, doc = req_json("GET", "/health")
        if st == 200 and doc.get("status") in ("ok", "ready"):
            health = doc
            break
    except Exception as ex:
        last_err = str(ex)
    if not pid_alive(server_pid):
        raise RuntimeError(f"Server process {server_pid} exited before /health became ready")
    time.sleep(0.25)

if health is None:
    raise RuntimeError(f"Server did not become healthy within {timeout_s}s: {last_err}")

load_s = round(time.perf_counter() - t0, 3)
checks = {}
checks["health"] = {"ok": True, "status": health.get("status"), "arch": health.get("arch")}

# /v1/models
st_m, models = req_json("GET", "/v1/models")
model_list = models.get("data") or []
if st_m != 200 or not model_list:
    raise RuntimeError(f"/v1/models failed: {st_m} {models}")
model_id = model_list[0].get("id") or "local"
checks["models"] = {"ok": True, "count": len(model_list), "model_id": model_id}

# /v1/messages (Claude Code Anthropic Messages)
st_msg, msg_doc = req_json(
    "POST",
    "/v1/messages",
    {
        "model": model_id,
        "max_tokens": 16,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Reply with OK."}],
    },
    headers={"anthropic-version": "2023-06-01"},
)
msg_blocks = msg_doc.get("content") or []
msg_text = "".join(b.get("text", "") for b in msg_blocks if isinstance(b, dict) and b.get("type") == "text")
if st_msg != 200 or not msg_text.strip():
    raise RuntimeError(f"/v1/messages failed: {st_msg} {msg_doc}")
checks["messages"] = {"ok": True, "chars": len(msg_text)}

# /v1/responses (Codex CLI non-streaming)
st_r, resp_doc = req_json(
    "POST",
    "/v1/responses",
    {
        "model": model_id,
        "max_output_tokens": 16,
        "reasoning": {"effort": "none"},
        "input": "Reply with OK.",
    },
)
if st_r != 200 or resp_doc.get("status") != "completed":
    raise RuntimeError(f"/v1/responses non-stream failed: {st_r} {resp_doc}")
checks["responses_non_stream"] = {"ok": True, "id": resp_doc.get("id"), "status": resp_doc.get("status")}

# /v1/responses (Codex CLI streaming SSE)
sse_payload = json.dumps({
    "model": model_id,
    "max_output_tokens": 16,
    "reasoning": {"effort": "none"},
    "stream": True,
    "input": "Reply with OK.",
}).encode("utf-8")
sse_req = urllib.request.Request(
    base + "/v1/responses",
    data=sse_payload,
    headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    method="POST",
)
t_req = time.perf_counter()
ttft_ms = None
delta_count = 0
completed_seen = False
with urllib.request.urlopen(sse_req, timeout=60) as resp:
    if resp.status != 200:
        raise RuntimeError(f"/v1/responses SSE status {resp.status}")
    for raw_line in resp:
        line = raw_line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            continue
        ev = json.loads(payload_str)
        etype = ev.get("type", "")
        if etype == "response.output_text.delta":
            if ttft_ms is None:
                ttft_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            delta_count += 1
        elif etype == "response.completed":
            completed_seen = True
if not completed_seen or delta_count == 0:
    raise RuntimeError(f"/v1/responses SSE missing delta/completed (deltas={delta_count}, completed={completed_seen})")
checks["responses_sse"] = {"ok": True, "deltas": delta_count, "ttft_ms": ttft_ms}

# /v1/chat/completions (OpenAI Chat Completions)
t_c = time.perf_counter()
st_c, chat_doc = req_json(
    "POST",
    "/v1/chat/completions",
    {
        "model": model_id,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply with OK."}],
    },
)
elapsed_c = max(time.perf_counter() - t_c, 1e-4)
choices = chat_doc.get("choices") or []
content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
usage = chat_doc.get("usage") or {}
comp_toks = int(usage.get("completion_tokens") or 0)
if st_c != 200 or not content.strip():
    raise RuntimeError(f"/v1/chat/completions failed: {st_c} {chat_doc}")
tok_per_s = round(comp_toks / elapsed_c, 2) if comp_toks > 0 else None
checks["chat_completions"] = {"ok": True, "completion_tokens": comp_toks, "chars": len(content)}

print(json.dumps({
    "load_s": load_s,
    "ttft_ms": ttft_ms,
    "tok_per_s": tok_per_s,
    "checks": checks,
}))
'@
    Set-Content -LiteralPath $probePy -Value $probeCode -Encoding ASCII
    $probeJson = & $pyExe -I -B $probePy $Port $StartupTimeoutSec $serverPid
    if ($LASTEXITCODE -ne 0) {
        $srvErrText = ''
        if ($serverProc.HasExited) {
            try { $srvErrText = $stderrTask.GetAwaiter().GetResult() } catch { }
        }
        throw "HTTP qualification failed (rc=$LASTEXITCODE). Server stderr: $srvErrText"
    }

    $probeData = $probeJson | ConvertFrom-Json
    $receipt.load_s = $probeData.load_s
    $receipt.ttft_ms = $probeData.ttft_ms
    $receipt.tok_per_s = $probeData.tok_per_s
    $receipt.checks = $probeData.checks
    $receipt.ok = $true
} catch {
    $receipt.ok = $false
    $receipt.error = $_.Exception.Message
} finally {
    if ($serverProc -ne $null) {
        Stop-ProcessTree -RootPid $serverPid
        try { [void]$serverProc.WaitForExit(5000) } catch { }
        try { $serverProc.Dispose() } catch { }
    }
    Start-Sleep -Milliseconds 250
    $receipt.orphans = Count-OrphanProcesses -ExtractDir $tmpRoot -ServerPid $serverPid
    if ($receipt.orphans -gt 0) {
        $receipt.ok = $false
        if (-not $receipt.error) { $receipt.error = "Detected $($receipt.orphans) orphan process(es) after shutdown." }
    }
    if (-not $KeepExtracted -and (Test-Path -LiteralPath $tmpRoot)) {
        Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
        $receipt.temp_pruned = -not (Test-Path -LiteralPath $tmpRoot)
    }
    $jsonOut = $receipt | ConvertTo-Json -Depth 8
    if (-not [string]::IsNullOrWhiteSpace($OutJson)) {
        $outDir = Split-Path -Parent $OutJson
        if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
            New-Item -ItemType Directory -Path $outDir -Force | Out-Null
        }
        [System.IO.File]::WriteAllText($OutJson, ($jsonOut + "`n"), (New-Object System.Text.UTF8Encoding($false)))
    }
    Write-Output $jsonOut
}

if (-not $receipt.ok) { exit 1 }
exit 0
