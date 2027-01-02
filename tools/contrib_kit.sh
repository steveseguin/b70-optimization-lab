#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# Zero-PII Contributor Diagnostic Kit for Linux / WSL
# Usage:
#   tools/contrib_kit.sh [--out <dir>] [--dry-run] [--self-test]
# Exit codes:
#   0  Clean redacted diagnostic bundle generated (or self-test passed)
#   2  Zero-PII self-audit FAILED (fail closed; no unredacted bundle written)
set -euo pipefail

OUT_DIR=""
DRY_RUN="0"
SELF_TEST="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      echo "Usage: tools/contrib_kit.sh [--out <dir>] [--dry-run] [--self-test]"
      exit 0
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    --self-test)
      SELF_TEST="1"
      shift
      ;;
    --out|-o)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: Missing directory argument for $1" >&2
        exit 2
      fi
      OUT_DIR="$2"
      shift 2
      ;;
    --out=*)
      OUT_DIR="${1#--out=}"
      shift
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 is required for contrib_kit.sh" >&2
  exit 2
fi

exec python3 -B - "${REPO_ROOT}" "${OUT_DIR}" "${DRY_RUN}" "${SELF_TEST}" <<'PY'
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
out_dir = sys.argv[2]
dry_run = sys.argv[3] == "1"
self_test = sys.argv[4] == "1"

SAFE_IDENTITY_SKIP = {"localhost", "user", "root", "system", "none", "unknown"}
SENSITIVE_KEYS = {
    "owner", "username", "user", "hostname", "computername", "host",
    "email", "mac", "serial", "serial_number", "uuid", "machine_id",
}
IPV4_RE = re.compile(
    r"(?<![.\d])(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?![.\d])"
)
IPV6_RE = re.compile(
    r"(?<![0-9A-Fa-f:])(?:"
    r"(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|"
    r"(?:[0-9A-Fa-f]{1,4}:){1,7}:|"
    r"(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}|"
    r"(?:[0-9A-Fa-f]{1,4}:){1,5}(?::[0-9A-Fa-f]{1,4}){1,2}|"
    r"(?:[0-9A-Fa-f]{1,4}:){1,4}(?::[0-9A-Fa-f]{1,4}){1,3}|"
    r"(?:[0-9A-Fa-f]{1,4}:){1,3}(?::[0-9A-Fa-f]{1,4}){1,4}|"
    r"(?:[0-9A-Fa-f]{1,4}:){1,2}(?::[0-9A-Fa-f]{1,4}){1,5}|"
    r"[0-9A-Fa-f]{1,4}:(?::[0-9A-Fa-f]{1,4}){1,6}|"
    r":(?:(?::[0-9A-Fa-f]{1,4}){1,7}|:)"
    r")(?![0-9A-Fa-f:])"
)
WIN_HOME_RE = re.compile(r"(?i)[A-Z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+(?!<REDACTED_HOME>)[^\\/\"'\s<>|:,;)\]}]+")
POSIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/(?!<REDACTED_HOME>)[^/\"'\s<>|:,;)\]}]+")
UNC_RE = re.compile(r"(?:\\\\\\\\|\\\\)[A-Za-z0-9._-]{2,}(?:\\\\|\\)[A-Za-z0-9._$-]+")
BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)(?!<REDACTED_TOKEN>)[A-Za-z0-9._~+/=-]{6,}")
HF_RE = re.compile(r"\bhf_[A-Za-z0-9]{8,}\b")
SK_RE = re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b")
GH_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{12,}\b")
AWS_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
CRED_KV_RE = re.compile(
    r"(?i)\b(NINJA_PASSWORD|PASSWORD|PASSWD|API_KEY|APIKEY|SECRET|ACCESS_TOKEN|AUTH_TOKEN|HF_TOKEN|OPENAI_API_KEY|ANTHROPIC_API_KEY|TOKEN)\b"
    r"(\s*[:=]\s*[\"']?)(?!<REDACTED_SECRET>)([^\s\"',;}\]]+)"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
UUID_RE = re.compile(r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b")
SERIAL_KV_RE = re.compile(
    r"(?i)\b(serial(?:[_\s-]*number)?|service[_\s-]*tag|asset[_\s-]*tag|bios[_\s-]*serial|uuid|guid|machine[_\s-]*id)\b"
    r"(\s*[:=]\s*[\"']?)(?!<REDACTED_(?:SERIAL|UUID)>)([^\s\"',;}\]]+)"
)
MAC_RE = re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")


def get_pii_literals(extra=()):
    lits = []
    for k in ("USER", "LOGNAME", "USERNAME", "USERDOMAIN", "COMPUTERNAME", "HOSTNAME"):
        v = (os.environ.get(k) or "").strip()
        if len(v) >= 3 and v.lower() not in SAFE_IDENTITY_SKIP and v not in lits:
            lits.append(v)
    try:
        hn = platform.node().strip()
        if len(hn) >= 3 and hn.lower() not in SAFE_IDENTITY_SKIP and hn not in lits:
            lits.append(hn)
    except Exception:
        pass
    for k in ("HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA"):
        v = (os.environ.get(k) or "").strip().rstrip("/\\")
        if len(v) >= 4 and v not in lits:
            lits.append(v)
            fwd = v.replace("\\", "/")
            if fwd != v and fwd not in lits:
                lits.append(fwd)
    for item in extra:
        v = (item or "").strip()
        if len(v) >= 3 and v not in lits:
            lits.append(v)
    return sorted(lits, key=len, reverse=True)


def safe_version(ver):
    if not ver:
        return None
    v = str(ver).strip()
    m = re.match(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![.\d])(.*)$", v)
    if m and all(int(x) <= 255 for x in m.groups()[:4]):
        return f"{m.group(1)}.{m.group(2)}.{m.group(3)}-{m.group(4)}{m.group(5)}"
    return v


def scrub_str(text, extra=()):
    if not text:
        return text
    s = text
    s = WIN_HOME_RE.sub("<REDACTED_HOME>", s)
    s = POSIX_HOME_RE.sub("<REDACTED_HOME>", s)
    s = UNC_RE.sub("<REDACTED_UNC>", s)
    s = BEARER_RE.sub(r"\1<REDACTED_TOKEN>", s)
    s = HF_RE.sub("<REDACTED_TOKEN>", s)
    s = SK_RE.sub("<REDACTED_TOKEN>", s)
    s = GH_RE.sub("<REDACTED_TOKEN>", s)
    s = AWS_RE.sub("<REDACTED_TOKEN>", s)
    s = CRED_KV_RE.sub(r"\1\2<REDACTED_SECRET>", s)
    s = EMAIL_RE.sub("<REDACTED_EMAIL>", s)
    s = UUID_RE.sub("<REDACTED_UUID>", s)
    s = SERIAL_KV_RE.sub(r"\1\2<REDACTED_SERIAL>", s)
    s = MAC_RE.sub("<REDACTED_MAC>", s)
    s = IPV4_RE.sub(lambda m: m.group(0) if m.group(0) == "127.0.0.1" else "<REDACTED_IP>", s)
    s = IPV6_RE.sub(lambda m: m.group(0) if m.group(0) in ("::1", "::") else "<REDACTED_IP>", s)
    for lit in get_pii_literals(extra):
        esc = re.escape(lit)
        if "/" in lit or "\\" in lit:
            s = re.sub(esc, "<REDACTED_HOME>", s, flags=re.IGNORECASE)
            esc_dbl = re.escape(lit.replace("\\", "\\\\"))
            s = re.sub(esc_dbl, "<REDACTED_HOME>", s, flags=re.IGNORECASE)
        else:
            s = re.sub(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])", "<REDACTED_ID>", s, flags=re.IGNORECASE)
    return s


def scrub_obj(obj, extra=()):
    if isinstance(obj, str):
        return scrub_str(obj, extra)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            ks = str(k)
            if ks.lower() in SENSITIVE_KEYS and v not in (None, ""):
                out[ks] = "<REDACTED_ID>"
            else:
                out[ks] = scrub_obj(v, extra)
        return out
    if isinstance(obj, list):
        return [scrub_obj(x, extra) for x in obj]
    return obj


def audit_zero_pii(text, extra=()):
    hits = []
    if WIN_HOME_RE.search(text):
        hits.append("WINDOWS_HOME_PATH")
    if POSIX_HOME_RE.search(text):
        hits.append("POSIX_HOME_PATH")
    if BEARER_RE.search(text):
        hits.append("BEARER_TOKEN")
    if HF_RE.search(text):
        hits.append("HF_TOKEN")
    if SK_RE.search(text):
        hits.append("API_KEY_SK")
    if GH_RE.search(text):
        hits.append("GITHUB_TOKEN")
    if AWS_RE.search(text):
        hits.append("AWS_KEY")
    if CRED_KV_RE.search(text):
        hits.append("CREDENTIAL_KV")
    if EMAIL_RE.search(text):
        hits.append("EMAIL")
    if UUID_RE.search(text):
        hits.append("UUID")
    if MAC_RE.search(text):
        hits.append("MAC_ADDRESS")
    for m in IPV4_RE.finditer(text):
        if m.group(0) != "127.0.0.1":
            hits.append("IPV4_ADDRESS")
            break
    for m in IPV6_RE.finditer(text):
        if m.group(0) not in ("::1", "::"):
            hits.append("IPV6_ADDRESS")
            break
    for lit in get_pii_literals(extra):
        esc = re.escape(lit)
        if "/" in lit or "\\" in lit:
            esc_dbl = re.escape(lit.replace("\\", "\\\\"))
            if re.search(esc, text, re.IGNORECASE) or re.search(esc_dbl, text, re.IGNORECASE):
                hits.append("ENV_HOME_PATH")
                break
        elif re.search(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])", text, re.IGNORECASE):
            hits.append("ENV_IDENTITY_LITERAL")
            break
    return sorted(set(hits))


if self_test:
    fake_user = "ZzFakeContributor99"
    fake_host = "FAKE-LINUX-NODE7"
    planted = "\n".join([
        f"user={fake_user}",
        f"host={fake_host}",
        f"win=C:\\Users\\{fake_user}\\models\\test.gguf",
        f"posix=/home/{fake_user}/work/repo",
        "ipv4=192.168.42.17",
        "ipv4_pub=203.0.113.55",
        "loopback=127.0.0.1",
        "ipv6=fe80::1ff:fe23:4567:890a",
        "ipv6_loop=::1",
        "mac=AA:BB:CC:DD:EE:FF",
        "uuid=12345678-1234-5678-9abc-def012345678",
        "serial_number=SN99887766",
        "email=fake.person@example.invalid",
        "auth=Bearer abcdef1234567890",
        "hf=hf_FakeTokenValue123456",
        "openai=sk-FakeOpenAIKey1234567890",
        "gh=ghp_FakeGitHubToken123456",
        "pw=NINJA_PASSWORD=SuperSecretPass123!",
    ])
    scrubbed = scrub_str(planted, (fake_user, fake_host))
    scrub_hits = audit_zero_pii(scrubbed, (fake_user, fake_host))
    if scrub_hits:
        sys.stderr.write(f"SELF_TEST_FAIL: scrubber leaked categories: {', '.join(scrub_hits)}\n")
        sys.exit(2)
    if "127.0.0.1" not in scrubbed or "::1" not in scrubbed:
        sys.stderr.write("SELF_TEST_FAIL: loopback addresses were not preserved\n")
        sys.exit(2)
    leak_hits = audit_zero_pii(planted, (fake_user, fake_host))
    if len(leak_hits) < 6:
        sys.stderr.write(f"SELF_TEST_FAIL: audit failed to detect planted leaks (count={len(leak_hits)})\n")
        sys.exit(2)
    print(f"SELF_TEST_PASS: scrubber redacted all planted PII and audit caught {len(leak_hits)} categories (loopback preserved)")
    sys.exit(0)


def read_os_info():
    caption = None
    version = None
    try:
        kv = {}
        for line in Path("/etc/os-release").read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                kv[k.strip()] = v.strip().strip('"')
        caption = kv.get("PRETTY_NAME") or kv.get("NAME")
        version = safe_version(kv.get("VERSION_ID"))
    except OSError:
        pass
    return {
        "platform": "linux",
        "caption": caption or platform.system(),
        "version": version,
        "build": safe_version(platform.release()),
        "architecture": platform.machine(),
    }


def read_cpu_info():
    model = None
    cores = None
    logical = os.cpu_count()
    try:
        phys_ids = set()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if model is None and line.startswith("model name"):
                model = line.partition(":")[2].strip()
            if line.startswith("cpu cores"):
                val = line.partition(":")[2].strip()
                if val.isdigit():
                    cores = int(val)
            if line.startswith("physical id"):
                phys_ids.add(line.partition(":")[2].strip())
        if cores is not None and phys_ids:
            cores = cores * len(phys_ids)
    except OSError:
        pass
    return {"model": model, "physical_cores": cores, "logical_processors": logical}


def read_memory_info():
    reserve_gib = 2.0
    vals = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            k, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                vals[k.strip()] = int(parts[0]) / (1024.0 * 1024.0)
    except OSError:
        pass
    ram_total = round(vals["MemTotal"], 2) if "MemTotal" in vals else None
    ram_avail = round(vals["MemAvailable"], 2) if "MemAvailable" in vals else None
    pf_alloc = round(vals["SwapTotal"], 2) if "SwapTotal" in vals else None
    pf_used = round(max(0.0, vals["SwapTotal"] - vals["SwapFree"]), 2) if "SwapTotal" in vals and "SwapFree" in vals else None
    if "CommitLimit" in vals:
        commit_limit = round(vals["CommitLimit"], 2)
    elif ram_total is not None and pf_alloc is not None:
        commit_limit = round(ram_total + pf_alloc, 2)
    else:
        commit_limit = None
    commit_used = round(vals["Committed_AS"], 2) if "Committed_AS" in vals else None
    commit_avail = round(max(0.0, commit_limit - commit_used), 2) if commit_limit is not None and commit_used is not None else None
    headroom = round(commit_avail - reserve_gib, 2) if commit_avail is not None else None
    return {
        "ram_total_gib": ram_total,
        "ram_avail_gib": ram_avail,
        "commit_limit_gib": commit_limit,
        "commit_avail_gib": commit_avail,
        "commit_used_gib": commit_used,
        "pagefile_allocated_gib": pf_alloc,
        "pagefile_used_gib": pf_used,
        "wddm_commit_reserve_gib": reserve_gib,
        "wddm_commit_headroom_gib": headroom,
        "wddm_commit_formula": "commit_limit_gib = ram_total_gib + pagefile_allocated_gib; commit_used_gib = commit_limit_gib - commit_avail_gib; wddm_commit_headroom_gib = commit_avail_gib - wddm_commit_reserve_gib",
    }


def read_gpus():
    # Sysfs IDs only; never touch MMIO or fdinfo (drm/xe #9462).
    gpus = []
    pci_root = Path("/sys/bus/pci/devices")
    if not pci_root.is_dir():
        return gpus
    for dev in sorted(pci_root.iterdir()):
        try:
            cls = (dev / "class").read_text(encoding="utf-8").strip()
            if not cls.startswith("0x03"):
                continue
            vendor = (dev / "vendor").read_text(encoding="utf-8").strip().lower()
            device = (dev / "device").read_text(encoding="utf-8").strip().lower()
            drv_name = None
            drv_ver = None
            drv_link = dev / "driver"
            if drv_link.exists():
                drv_name = drv_link.resolve().name
                ver_file = drv_link / "module" / "version"
                if ver_file.is_file():
                    drv_ver = safe_version(ver_file.read_text(encoding="utf-8", errors="replace").strip())
            gpus.append({
                "name": drv_name or "pci_display_device",
                "vendor_id": vendor,
                "device_id": device,
                "driver_version": drv_ver,
                "adapter_ram_gib": None,
            })
        except OSError:
            continue
    return gpus


def read_ldconfig():
    libs = {}
    try:
        out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.DEVNULL, timeout=3)
        for line in out.splitlines():
            name, _, path = line.partition("=>")
            if name.strip() and path.strip():
                libs.setdefault(name.split()[0], path.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return libs


def lib_info(libs, prefixes):
    for name in libs:
        for pfx in prefixes:
            if name == pfx or name.startswith(pfx + "."):
                m = re.search(r"\.so\.([0-9]+(?:\.[0-9]+)*)$", name)
                return {"present": True, "library": name, "version": safe_version(m.group(1)) if m else None}
    return {"present": False, "library": None, "version": None}


def run_cmd_first_line(cmd):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


libs = read_ldconfig()
oneapi_root = os.environ.get("ONEAPI_ROOT", "")
oneapi_ver = None
if oneapi_root:
    m = re.search(r"(\d{4}\.\d+(?:\.\d+)?)", oneapi_root)
    if m:
        oneapi_ver = m.group(1)
sycl_info = lib_info(libs, ("libsycl.so",))

git_sha = run_cmd_first_line(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"]) if shutil.which("git") else None
arcane_bin = shutil.which("arcane")
arcane_version = run_cmd_first_line([arcane_bin, "--version"]) if arcane_bin else None

b70_doctor = None
b70_bin = shutil.which("b70")
if b70_bin:
    try:
        res = subprocess.run([b70_bin, "doctor", "--json"], capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            b70_doctor = json.loads(res.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        pass

raw_report = {
    "schema": "b70.contrib_kit.v1",
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "os": read_os_info(),
    "cpu": read_cpu_info(),
    "memory": read_memory_info(),
    "gpus": read_gpus(),
    "runtimes": {
        "level_zero": lib_info(libs, ("libze_loader.so",)),
        "opencl": lib_info(libs, ("libOpenCL.so",)),
        "vulkan": lib_info(libs, ("libvulkan.so",)),
        "oneapi": {
            "present": bool(oneapi_root or sycl_info["present"]),
            "version": oneapi_ver or sycl_info["version"],
            "sycl_lib": sycl_info["library"],
            "sycl_version": sycl_info["version"],
        },
    },
    "arcane": {
        "present": bool(arcane_bin),
        "version": arcane_version,
        "git_short_sha": git_sha,
    },
    "b70_doctor": b70_doctor,
}

clean_report = scrub_obj(raw_report)
json_text = json.dumps(clean_report, indent=2) + "\n"

mem = clean_report["memory"]
md_lines = [
    "# B70 Contributor Diagnostic Report (Zero-PII)",
    "",
    f"- **Generated (UTC):** {clean_report['generated_utc']}",
    f"- **OS:** {clean_report['os']['caption']} (version {clean_report['os']['version']}, build {clean_report['os']['build']}, arch {clean_report['os']['architecture']})",
    f"- **CPU:** {clean_report['cpu']['model']} ({clean_report['cpu']['physical_cores']} cores / {clean_report['cpu']['logical_processors']} logical)",
    f"- **RAM:** {mem['ram_avail_gib']} GiB avail / {mem['ram_total_gib']} GiB total",
    f"- **Commit / Swap:** {mem['commit_used_gib']} / {mem['commit_limit_gib']} GiB (swap {mem['pagefile_allocated_gib']} GiB, headroom {mem['wddm_commit_headroom_gib']} GiB)",
    f"- **Formula:** `{mem['wddm_commit_formula']}`",
    f"- **Arcane / Git:** present={clean_report['arcane']['present']}, version={clean_report['arcane']['version']}, git={clean_report['arcane']['git_short_sha']}",
    "",
    "## GPUs",
    "| Name | Vendor | Device | Driver |",
    "|---|---|---|---|",
]
for g in clean_report["gpus"]:
    md_lines.append(f"| {g['name']} | {g['vendor_id']} | {g['device_id']} | {g['driver_version']} |")
md_lines.extend([
    "",
    "## Runtimes",
    f"- **Level Zero:** present={clean_report['runtimes']['level_zero']['present']} version={clean_report['runtimes']['level_zero']['version']}",
    f"- **OpenCL:** present={clean_report['runtimes']['opencl']['present']} version={clean_report['runtimes']['opencl']['version']}",
    f"- **Vulkan:** present={clean_report['runtimes']['vulkan']['present']} version={clean_report['runtimes']['vulkan']['version']}",
    f"- **oneAPI:** present={clean_report['runtimes']['oneapi']['present']} version={clean_report['runtimes']['oneapi']['version']}",
])
md_text = "\n".join(md_lines) + "\n"

# Fail-closed post-generation PII self-audit BEFORE writing anything to disk
hits = sorted(set(audit_zero_pii(json_text) + audit_zero_pii(md_text)))
if hits:
    sys.stderr.write(f"PII_SELF_AUDIT_FAILED: detected unredacted categories: {', '.join(hits)}\n")
    sys.exit(2)

if dry_run or not out_dir:
    sys.stdout.write(json_text)
    sys.exit(0)

out_path = Path(out_dir)
out_path.mkdir(parents=True, exist_ok=True)
(out_path / "contrib_report.json").write_text(json_text, encoding="utf-8")
(out_path / "contrib_report.md").write_text(md_text, encoding="utf-8")
print("Wrote zero-PII diagnostic bundle: contrib_report.json, contrib_report.md")
PY
