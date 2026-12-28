"""Derive the dated Glimmer/DeepSeek table from its native worker measurements.

The release sweep and its versioning are independent. These are closed runs
with different prompts, draft depths and chat templates. Keep the raw receipts
as the source of the table. A missing ID, stop or short response cannot qualify
for a first-100-token result.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import html
import json
import math
from pathlib import Path
import re
from statistics import mean, median

FOLDER = Path("data/2026-12-19-arcane-lossless")
GLIMMER = Path("data/2026-12-20-glimmer-lossless")
NOTE = "results/2026-12-19-glimmer-deepseek.md"
SUITE = "repro/gemma4-26b-a4b-q8-b70/realistic-suite-v1.json"
ARMS = ["serial1", "assisted1", "assisted2", "serial2"]
MODELS = {
    "muse": ("Muse Glimmer 1.5 30B", "INT4 Q4_K", "muse-glimmer", 3, "low", 12288),
    "iq2": ("DeepSeek V4.1 Flash 1214", "UD-IQ2_XXS", "deepseek41", 5, "none", 8192),
    "q3": ("DeepSeek V4.1 Flash 1214", "UD-Q3_K_XL", "deepseek41", 5, "none", 8192),
}
# DeepSeek layouts that stream experts are held: assisted runs changed one token on six-card Q3 and two-card IQ2
# (notes/2026-12-19-dsv41-offload-stage-visibility.md).
LAYOUTS = ("muse_1", "muse_2", "muse_4", "iq2_6")
HTTP = ("muse_4", "iq2_6")
# Each dated folder pins one engine, its weights and its reports. Glimmer was
# measured again on a later engine; DeepSeek keeps the December 19 build.
SOURCES = {"muse_1": GLIMMER, "muse_2": GLIMMER, "muse_4": GLIMMER, "iq2_6": FOLDER}
ANSWERS = {"arithmetic": "391", "copy": "Violet-C7-051", "json": {"city": "Oslo", "days": 7}, "needle": "Cedar-7159"}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def ids_digest(ids):
    return digest(",".join(map(str, ids)).encode("ascii"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def observed(row, stops, limit):
    ids = row["output_ids"]
    stop = row["stop_id"]
    n = row["completion_tokens"]
    require(row["cached_tokens"] == 0 and row["match"] is True and type(n) is int and n >= 0
            and len(ids) == n + int(stop is not None) <= limit and ids_digest(ids) == row["output_sha256"]
            and all(type(t) is int and t >= 0 and t not in stops for t in ids[:n])
            and ((stop is None and row["finish_reason"] == "length" and n == limit) or
                 (stop in stops and row["finish_reason"] == "stop" and ids[-1] == stop)),
            "Cached or unverified response")
    return row["input_sha256"], row["output_sha256"], stop, n


def verified_answer(row):
    """Recheck a claimed success using the saved, visible answer only."""
    if row["passed"] is False:
        return False
    key, text = row["test"], row["answer"]
    require(row["passed"] is True and digest(text.encode()) == row["answer_sha256"],
            "Wrong answer digest")
    if key == "json":
        pairs = json.loads(text, object_pairs_hook=list)
        require(isinstance(pairs, list) and len(pairs) == 2 and all(type(p) is tuple for p in pairs)
                and dict(pairs) == ANSWERS[key] and type(dict(pairs)["days"]) is int,
                "Incorrect JSON response")
    else:
        require(text == ANSWERS[key], f"Incorrect response to {key}")
    return True


def full_reply_rate(run):
    dt = sum((r["last_token_ns"] - r["token_arrival_ns"][0]) / 1e9 for r in run["rows"] if r["completion_tokens"] > 1)
    nt = sum(r["completion_tokens"] - 1 for r in run["rows"] if r["completion_tokens"] > 1)
    return nt / dt if dt > 0 and nt > 0 else None


def score(run, prompts, inputs, stops, baseline):
    rows = run["rows"]
    require([r["prompt_id"] for r in rows] == list(prompts), "Incomplete or reordered prompt set")
    classes = defaultdict(list)
    for row in rows:
        key, n = row["prompt_id"], row["completion_tokens"]
        signature = observed(row, stops, 512)
        require(row["json_complete"] is False and signature == baseline.setdefault(key, signature)
                and signature[0] == ids_digest(inputs[key])
                and row["prompt_tokens"] == len(inputs[key]) and prompts[key] == row["prompt_class"],
                "Inconsistent prompts, caps or generated IDs")
        times = row["token_arrival_ns"]
        if n == 0:
            require(times == [] and row["ttft_ms"] is None and row["last_token_ns"] is None
                    and row["decode_tok_s"] is None and row["done_ns"] > 0, "Timing on an immediate stop")
            continue
        require(len(times) == min(100, n) and times[0] > 0 and times == sorted(times)
                and times[-1] <= row["last_token_ns"] <= row["done_ns"], "Invalid token arrivals")
        if n >= 100:
            require(times[99] > times[0], "Zero-length decode window")
            classes[prompts[key]].append(99e9 / (times[99] - times[0]))
    summary = run["summary"]
    if any(r["completion_tokens"] < 100 for r in rows):
        require(summary["decode"] is None and summary["workload_failures"], "Short answer was scored")
        return None
    require(len(classes) == 6 and sum(map(len, classes.values())) == 12, "Incomplete task classes")
    value = median(median(v) for v in classes.values())
    require(not summary["workload_failures"] and summary["decode"]
            and math.isclose(value, summary["decode"]["median"], rel_tol=1e-12), "Incorrect decode median")
    return value


def layout(root, key, identity, tasks, baseline, checks, folder=None):
    kind, cards = key.split("_")
    name, quant, arch, depth, effort, ctx = MODELS[kind]
    n = int(cards)
    offload = kind != "muse" and key != "iq2_6"
    folder = SOURCES[key] if folder is None else folder
    paths = [folder / f"{key}_{label}.json" for label in ("suite", "quality")]
    raw = [(root / path).read_bytes() for path in paths]
    suite, quality = map(json.loads, raw)
    shared = ("model", "draft", "ple", "engine_sha256", "weights", "source_head", "stops", "script_sha256")
    files = identity["models"][kind]["files"]
    weights = {f: {k: identity["weights"][f][k] for k in ("bytes", "sha256")} for f in files}
    roles = {identity["weights"][f]["role"]: f for f in files}
    require(all(suite[k] == quality[k] for k in shared)
            and all(suite[k] == identity[k] for k in ("source_head", "engine_sha256", "script_sha256",
                                                      "suite_sha256", "harness_sha256"))
            and quality["quality_sha256"] == identity["quality_sha256"] and suite["weights"] == weights
            and suite["model"] == roles["main"] and suite["draft"] == roles["drafter"]
            and suite["ple"] == roles.get("engram"), "Mismatched build, weights or workload")
    frames = [[t["id"], t["prompt"], suite["input_ids"][t["id"]]] for t in tasks]
    serialized = json.dumps([frames, suite["stops"]], ensure_ascii=False, separators=(",", ":"))
    require(suite["stops"] and digest(serialized.encode()) == suite["framing_sha256"],
            "Unverified input framing or stop tokens")
    for report in (suite, quality):
        require(report["arch"] == arch and quant.replace(" ", "-") in report["model"]
                and report["depth"] == depth and report["cards"] == list(range(n))
                and report["offload"] is offload and report["effort"] == effort and report["ctx"] == ctx
                and report["new_gpu_faults"] == 0 and report["environment"]["B70_HOST_CACHE"] == "0"
                and [r["arm"] for r in report["runs"]] == ARMS, "Wrong layout, health or worker order")
        for run in report["runs"]:
            required = {"kv=f16", "mode=lossless", "slots=1", f"tp={n}", f"ctx={ctx}"}
            if run["arm"].startswith("assisted"):
                required.update({f"mtp={depth}", "spec=dflash2" if kind == "muse" else "spec=dspark"})
            else:
                required.update({"mtp=0", "spec=none"})
            require(required <= set(run["ready"].split()), "Unexpected worker settings")
            if offload:
                require(len(run["placement"]) == len(run["reads"]) == n
                        and any(p["streamed"] and r["staged_experts"] and r["direct_bytes"]
                                for p, r in zip(run["placement"], run["reads"]))
                        and not any(r["fallbacks"] or r["buffered"] for r in run["reads"]),
                        "Unverified NVMe path")
    speeds = [score(run, identity["classes"], suite["input_ids"], suite["stops"], baseline)
              for run in suite["runs"]]
    full_speeds = [full_reply_rate(run) for run in suite["runs"]]
    comparisons = sum(len(r["output_ids"]) for run in suite["runs"][1:] for r in run["rows"])
    prefill, latency, answers = [], [], []
    require(quality["expected"] == ANSWERS, "Wrong answer key")
    for run in quality["runs"]:
        expected = ["p512"]
        if run["arm"].endswith("1"):
            expected += ["determinism"] * 8 + ["arithmetic", "copy", "json", "needle"]
        require([r["test"] for r in run["rows"]] == expected, "Missing quality test")
        for row in run["rows"]:
            test = row["test"]
            limit = {"p512": 32, "determinism": 64}.get(test, 512)
            constrained = test == "json" and kind != "muse"
            stops = quality["schema_stops"] if constrained else quality["stops"]
            signature = observed(row, stops, limit)
            if test in ("p512", "determinism"):
                require(row["completion_tokens"] > 0, "Empty response in a quality control")
            require(row["limit"] == limit and row["constrained"] is constrained
                    and row["json_complete"] is constrained and signature == checks.setdefault(test, signature),
                    "Quality output changed")
            if test in ANSWERS:
                answers.append(verified_answer(row))
            if test == "needle":
                require(row["prompt_tokens"] == ctx - 512, "Incorrect retrieval length")
        first = run["rows"][0]
        require(first["prompt_tokens"] == 512 and math.isfinite(first["prefill_ms"])
                and 0 < first["prefill_ms"] <= first["ttft_ms"] + 0.01
                and 0 < first["ttft_ms"] == first["token_arrival_ns"][0] / 1e6
                and first["prefill_tok_s"] == 512000 / first["prefill_ms"]
                and first["token_arrival_ns"][0] <= first["last_token_ns"] <= first["done_ns"],
                "Wrong P512 or first-token time")
        if run["arm"].startswith("assisted"):
            prefill.append(512000 / first["prefill_ms"])
            latency.append(first["ttft_ms"])
    passed = all(answers)
    require(passed is quality["passed"], "Inconsistent answer checks")
    serial = draft = full_draft = gain = None
    if passed and None not in speeds:
        serial, draft = mean((speeds[0], speeds[3])), mean(speeds[1:3])
        if None not in full_speeds:
            full_draft = mean(full_speeds[1:3])
        gain = 100 * (draft / serial - 1)
    return dict(id=key, model=name, quant=quant, cards=n, offload=offload, depth=depth,
                date_utc=suite["started_utc"][:10], source_head=suite["source_head"], engine_sha256=suite["engine_sha256"],
                suite=paths[0].as_posix(), suite_sha256=digest(raw[0]),
                quality=paths[1].as_posix(), quality_sha256=digest(raw[1]),
                ids_compared=comparisons, answers_pass=passed, full_window=None not in speeds,
                prefill_tok_s=mean(prefill), ttft_ms=mean(latency), serial_tok_s=serial, assisted_tok_s=draft,
                full_reply_tok_s=full_draft, gain_pct=gain)


def build(root):
    content = (root / SUITE).read_bytes()
    tasks = json.loads(content)["prompts"]
    identities = {}
    for folder in dict.fromkeys(SOURCES[key] for key in LAYOUTS):
        path = folder / "identity.json"
        raw = (root / path).read_bytes()
        identity = json.loads(raw)
        # The dated index pins every worker report after offline verification.
        # Keep the index separate from the derived, regenerable site manifest.
        mine = [key for key in LAYOUTS if SOURCES[key] == folder]
        names = {f"{layout}_{kind}.json" for layout in mine for kind in ("quality", "suite")}
        names.update(f"{key}_http.json" for key in HTTP if key in mine)
        hashes = identity.get("reports_sha256", {})
        require(names <= set(hashes), "Missing native worker reports")
        for name in sorted(hashes):
            require(digest((root / folder / name).read_bytes()) == hashes[name], f"Changed native report {name}")
        # The harness assigns classes by task ID. Classes have one to three tasks.
        require(len(tasks) == 12 and [p["id"] for p in tasks] == list(identity["classes"])
                and len(set(identity["classes"].values())) == 6 and digest(content) == identity["suite_sha256"]
                and re.fullmatch(r"[a-f0-9]{40}", identity["source_head"])
                and re.fullmatch(r"[a-f0-9]{64}", identity["engine_sha256"]), "Incorrect build or prompt list")
        identities[folder] = (path.as_posix(), digest(raw), identity)
    # Also compare the same quantization on different card counts.
    outputs, checks = defaultdict(dict), defaultdict(dict)
    rows = []
    for key in LAYOUTS:
        kind = key.split("_")[0]
        path, sha, identity = identities[SOURCES[key]]
        row = layout(root, key, identity, tasks, outputs[kind], checks[kind])
        rows.append(dict(row, identity=path, identity_sha256=sha))
    return dict(rows=rows, note=NOTE, benchmark=SUITE, benchmark_sha256=digest(content),
                identities=list(dict.fromkeys(r["identity"] for r in rows)),
                ids_compared=sum(r["ids_compared"] for r in rows), date_utc=max(r["date_utc"] for r in rows))


def table(data, is_html):
    columns = ["Model and weights", "B70s", "Read 512", "First token", "Target only", "1st 100", "Full reply", "Gain"]
    rows = data["rows"]
    if is_html:
        headers = "".join(f'<th scope="col">{c}</th>' for c in columns)
        result = ['<table class="source-table">',
                  '  <caption class="visually-hidden">Native Lossless results. Reading and generation in tokens per second. '
                  'First token in milliseconds. 1st 100 uses the first 99 intervals; Full reply pools every generated token. '
                  'Each model links to the 12 prompt results.</caption>',
                  f'  <thead><tr>{headers}</tr></thead>', '  <tbody>']
    else:
        result = ["| " + " | ".join(columns) + " |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        label = f'{r["model"]} · {r["quant"]}'
        count = str(r["cards"])
        if r["offload"]:
            count += " + NVMe"
        metrics = [count, f'{r["prefill_tok_s"]:,.1f}', f'{r["ttft_ms"]:,.0f} ms']
        if not r["answers_pass"]:
            metrics[1:] = ["Held", "—"]
        if r["gain_pct"] is None:
            metrics += ["—", "—", "—", "—"]
        else:
            full_s = f'{r["full_reply_tok_s"]:.2f}' if r.get("full_reply_tok_s") is not None else "—"
            metrics += [f'{r["serial_tok_s"]:.2f}', f'{r["assisted_tok_s"]:.2f}', full_s, f'{r["gain_pct"]:+.1f}%']
        if is_html:
            name = html.escape(r["model"])
            quant = html.escape(r["quant"])
            layout = f'{name} {quant}, {r["cards"]} B70' + ('s' if r["cards"] != 1 else '')
            result.extend(['    <tr>',
                           f'      <th scope="row"><a href="{r["suite"]}" aria-label="{layout}, 12 tasks">'
                           f'{name}</a> <small>{quant}</small></th>'])
            for col, value in zip(columns[1:], metrics, strict=True):
                if col == "Read 512":
                    value = f'<a href="{r["quality"]}" aria-label="{value}, {layout}, prompt and answer checks">{value}</a>'
                if col in ("1st 100", "Full reply"):
                    value = f'<strong>{value}</strong>'
                result.append(f'      <td data-label="{col}">{value}</td>')
            result.append('    </tr>')
        else:
            metrics[1] = f'[{metrics[1]}]({r["quality"]})'
            result.append(f'| [{label}]({r["suite"]}) | ' + " | ".join(metrics) + " |")
    if is_html:
        result += ["  </tbody>", "</table>"]
    if any(r["gain_pct"] is None for r in rows):
        reason = []
        if any(not r["full_window"] for r in rows):
            reason.append("A dash replaces reply speeds if any task ended before 100 tokens.")
        if any(not r["answers_pass"] for r in rows):
            reason.append("Held rows failed at least one separate answer check. Open the prompt result for details.")
        text = " ".join(reason)
        result.append(f'<p class="source-method">{text}</p>' if is_html else "\n" + text)
    return "\n".join(result)
