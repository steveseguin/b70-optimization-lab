#!/usr/bin/env python3
"""Objective lane-efficiency metrics from git history and committed campaign files.

Read-only. Works from any clone; needs no bench-results mount. Produces JSON
plus a markdown summary that the scheduled efficiency auditor (and humans)
reason from, so every audit measures the same things.

Metrics per window (default: last 7 days):
- commits by Git author name and per day, with separate co-author counts
- campaigns: prereg-to-result latency, outcome class from the result's
  ``status``/``decision`` text, arms per lane per day
- published Inkling measurement rows by UTC date (not campaigns or attempts)
- Arcane source activity after the last published Inkling row (coverage only)
- infrastructure events mentioned in results/notes (fault, reset, lockup,
  freeze, coredump, reboot)
- process-rule signals: speed verdicts from a single server, oracle-gated
  kernel changes, layer-local bisection runs (heuristic keyword scans)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import re
import subprocess
import sys
from pathlib import Path

OUTCOME_RULES = [
    ("accepted", r"promot|accept|qualified|passes|pass-|passed"),
    ("aborted-infra", r"abort|lockup|freeze|device lost|fault|reset|coredump"),
    ("rejected", r"reject|negative|closed|fail|miss|invalid"),
]
INFRA_RE = re.compile(r"fault response|CAT error|engine reset|soft lockup|host froze|coredump|reboot", re.I)
SINGLE_SERVER_SPEED_RE = re.compile(r"(one|single)[- ]server.*(tok/s|throughput|floor)|throughput floor failed", re.I)
FROZEN_ORACLE_RE = re.compile(r"frozen (natural |explicit deterministic )?(mtp0 )?oracle", re.I)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def author_class(name: str, email: str) -> str:
    s = f"{name} {email}".lower()
    if "claude" in s:
        return "claude"
    if "codex" in s or "openai" in s:
        return "codex"
    return "other"


_ADDED: dict[str, dt.datetime] = {}


def index_added_files(repo: Path, since: dt.datetime) -> None:
    """One history pass: path -> commit time at which it was first added in the window."""
    _ADDED.clear()
    out = git(repo, "log", f"--since={since.isoformat()}", "--diff-filter=A", "--name-only", "--format=%x00%cI")
    current = None
    for line in out.splitlines():
        if line.startswith("\x00"):
            current = dt.datetime.fromisoformat(line[1:])
        elif line.strip() and current is not None:
            _ADDED[line.strip()] = min(_ADDED.get(line.strip(), current), current)


def first_commit_time(repo: Path, path: str) -> dt.datetime | None:
    return _ADDED.get(path)


def outcome(text: str) -> str:
    t = text.lower()
    for label, pat in OUTCOME_RULES:
        if re.search(pat, t):
            return label
    return "unclassified"


def result_outcome(data: dict) -> tuple[str, str]:
    """Use campaign-level decisions, never successful subtests inside a failure."""
    faults = data.get("total_new_gpu_faults")
    if isinstance(faults, int) and not isinstance(faults, bool) and faults > 0:
        return "aborted-infra", f"total_new_gpu_faults={faults}"
    closure = data.get("closure")
    fields = [str(d.get(k, "")).strip() for d in
              ([closure, data] if isinstance(closure, dict) else [data])
              for k in ("status", "decision", "classification", "outcome")]
    status = " ".join(fields)
    if re.search(OUTCOME_RULES[1][1], status, re.I):
        return "aborted-infra", status
    if re.search(r"not (?:ok|passed|promoted|qualified)|not-ok|do not promote|unqualified|reject|negative|closed|fail|miss|invalid", status, re.I):
        return "rejected", status
    if data.get("passed") is False:
        return "rejected", status
    if data.get("passed") is True or data.get("promoted") is True:
        return "accepted", status
    nonempty = [f.lower() for f in fields if f]
    if nonempty and all(f == "ok" for f in nonempty):
        return "accepted", status
    return outcome(status), status


def campaign_slug(path: Path) -> str:
    stem = re.sub(r"(?:[-_](?:prereg(?:istration)?|results?|summary))(?:[-_].*)?$", "", path.stem)
    return path.parent.name if stem in ("prereg", "preregistration", "result", "results", "summary") else stem


def discover_campaigns(repo: Path, since: dt.datetime, tracked: list[str]) -> list[dict]:
    """Join recursive, tracked records by lane + explicit ID or directory/slug.

    An exact slug also joins notes to data directories. Arbitrary prose is not
    interpreted as a result unless it has that identity; ambiguous notes stay
    unclassified. Only newly committed campaigns belong to the window.
    """
    records = []
    for rel in tracked:
        p = Path(rel)
        if len(p.parts) >= 4 and p.parts[0] == "experiments" and p.parts[2] in ("data", "notes"):
            lane, area = p.parts[1], p.parts[2]
        elif len(p.parts) >= 3 and p.parts[0] == "arcane" and p.parts[1] in ("data", "notes"):
            lane, area = "arcane", p.parts[1]
        elif len(p.parts) == 3 and p.parts[:2] == ("docs", "release-notes") and re.match(r"^arcane-v.+-receipts\.json$", p.name):
            lane, area = "arcane", "release-notes"
        else:
            continue
        prereg = area != "release-notes" and bool(re.search(r"(?:^|[-_])prereg(?:istration)?(?:[-_.]|$)", p.name))
        result = (
            area == "release-notes"
            or (p.suffix == ".json" and (p.name == "summary.json" or bool(re.search(r"(?:^|[-_])results?(?:[-_.]|$)", p.name))))
        )
        if p.suffix not in (".json", ".md") or not (prereg or result or area == "notes"):
            continue
        records.append({"path": rel, "lane": lane, "slug": campaign_slug(p),
                        "prereg": prereg, "result": result, "wave_receipt": area == "release-notes"})

    # Read only lanes active in this window, avoiding unrelated historical data.
    active_lanes = {r["lane"] for r in records if r["path"] in _ADDED}
    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    aliases: dict[tuple[str, str], str] = {}
    for r in records:
        if r["lane"] not in active_lanes:
            continue
        p = repo / r["path"]
        r["data"] = {}
        r["text"] = ""
        try:
            if p.suffix == ".json":
                data = json.loads(p.read_text())
                r["data"] = data if isinstance(data, dict) else {}
            else:
                r["text"] = p.read_text(errors="replace")
        except (OSError, ValueError):
            r["text"] = "unreadable"
        if r["wave_receipt"] and not (isinstance(r["data"].get("wave"), str) and r["data"]["wave"]):
            r["skip"] = True
            continue
        keys = ("campaign_id", "campaign", "wave") if r["wave_receipt"] else ("campaign_id", "campaign")
        identity = next((r["data"][k] for k in keys
                         if isinstance(r["data"].get(k), str) and r["data"][k]), None)
        if identity:
            aliases[(r["lane"], r["slug"])] = identity
        r["identity"] = identity
    for r in records:
        if r["lane"] in active_lanes and not r.get("skip"):
            identity = r["identity"] or aliases.get((r["lane"], r["slug"]), r["slug"])
            # Some cross-day result notes name their preregistration explicitly
            # but use an entirely different title. Join only an unambiguous link.
            if not r["prereg"] and r["text"]:
                refs = re.findall(r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?Preregistration(?:\*\*)?:\s*(.+)$", r["text"])
                matches = [p for p in records if p["lane"] == r["lane"] and p["prereg"]
                           and any(Path(p["path"]).name in ref for ref in refs)]
                if len(matches) == 1:
                    p = matches[0]
                    identity = p["identity"] or aliases.get((p["lane"], p["slug"]), p["slug"])
            groups[(r["lane"], identity)].append(r)

    campaigns = []
    for (lane, identity), rows in sorted(groups.items()):
        preregs = [r for r in rows if r["prereg"]]
        results = [r for r in rows if not r["prereg"] and (r["result"] or preregs)]
        if not preregs and not any(Path(r["path"]).name == "summary.json" or r.get("wave_receipt") for r in results):
            continue
        starts = [_ADDED[r["path"]] for r in preregs if r["path"] in _ADDED]
        ends = [_ADDED[r["path"]] for r in results if r["path"] in _ADDED]
        # An older prereg must not become a newly started campaign on result day.
        if preregs and (not starts or any(r["path"] not in _ADDED for r in preregs)):
            continue
        t0 = min(starts) if starts else None
        t1 = min(ends) if ends else None
        if not (t0 or t1) or (t0 or t1) < since:
            continue
        # Prefer an aggregate JSON over a same-identity narrative note.
        results.sort(key=lambda r: (Path(r["path"]).suffix != ".json", r["path"]))
        oc, status = "no-result-yet", ""
        if results:
            r = results[0]
            oc, status = result_outcome(r["data"]) if r["data"] else (outcome(r["text"]), r["text"])
        campaigns.append({
            "lane": lane, "campaign": identity,
            "prereg_committed": t0.isoformat() if t0 else None,
            "result_committed": t1.isoformat() if t1 else None,
            "latency_hours": round((t1 - t0).total_seconds() / 3600, 2) if t0 and t1 and t1 >= t0 else None,
            "outcome": oc,
            "single_server_speed_verdict": bool(SINGLE_SERVER_SPEED_RE.search(status)),
            "frozen_oracle_gate": bool(FROZEN_ORACLE_RE.search(status)),
            "prereg_files": sorted(r["path"] for r in preregs),
            "result_files": sorted(r["path"] for r in results),
        })
    return campaigns



# Wave-16A moved the Inkling-2 lane under archive/ (the old path is now a symlink); the pre-move path stays a
# fallback so a checkout from before the move still reads its ledger.
INKLING_SCOREBOARD = "archive/own-xpu-runtime-legacy/inkling2/data/scoreboard.csv"
LEGACY_INKLING_SCOREBOARD = "experiments/own-xpu-runtime/inkling2/data/scoreboard.csv"
INKLING_SCOREBOARD_PATHS = (INKLING_SCOREBOARD, LEGACY_INKLING_SCOREBOARD)
# Arcane source, before (experiments/own-xpu-runtime/...) and after (arcane/...) the Wave-16A move, so history checks
# cover both sides of the rename.
ARCANE_SOURCE_PATHS = (
    "arcane/src",
    "arcane/tools",
    "arcane/include",
    "experiments/own-xpu-runtime/b70-engine/src",
    "experiments/own-xpu-runtime/b70-engine/tools",
    "experiments/own-xpu-runtime/shared",
)
SCOREBOARD_COLUMNS = (
    "date", "commit", "baseline_ver", "cards", "prompt_3k_tps", "prompt_31k_tps",
    "prompt_100k_tps", "prompt_200k_tps", "decode_short_plain_tps",
    "decode_short_dspark_tps", "decode_100k_dspark_tps", "decode_200k_dspark_tps",
    "decode_1m_dspark_tps", "notes",
)


def summarize_inkling_scoreboard(source: str, today: dt.date, days: int,
                                 path: str = INKLING_SCOREBOARD) -> dict:
    """Count committed measurements, not campaign starts, retries or outcomes."""
    lines = source.splitlines()
    if not lines or tuple(lines[0].split(",")) != SCOREBOARD_COLUMNS:
        raise ValueError("unrecognized Inkling scoreboard header")
    first_day = today - dt.timedelta(days=days - 1)
    by_day: collections.Counter[str] = collections.Counter()
    malformed = 0
    latest_day = None
    for line in lines[1:]:
        if not line.strip():
            continue
        # The fixed columns never contain commas. Legacy notes can be unquoted.
        fields = line.split(",", len(SCOREBOARD_COLUMNS) - 1)
        if len(fields) != len(SCOREBOARD_COLUMNS):
            malformed += 1
            continue
        date, commit, baseline, cards, *values, _notes = fields
        try:
            day = dt.date.fromisoformat(date)
            speeds = [float(value) for value in values if value.strip()]
            valid = (day.isoformat() == date and bool(commit.strip()) and bool(baseline.strip())
                     and int(cards) > 0 and bool(speeds)
                     and all(math.isfinite(speed) and speed >= 0 for speed in speeds))
        except ValueError:
            valid = False
        if not valid:
            malformed += 1
            continue
        if day <= today and (latest_day is None or day > latest_day):
            latest_day = day
        if first_day <= day <= today:
            by_day[date] += 1
    return {
        "source": path,
        "start_utc_date": first_day.isoformat(), "end_utc_date": today.isoformat(),
        "total": sum(by_day.values()), "by_utc_date": dict(sorted(by_day.items())),
        "malformed_rows_in_source": malformed,
        "latest_valid_utc_date": latest_day.isoformat() if latest_day is not None else None,
    }


def measurement_coverage(repo: Path, scoreboard: dict | None, shallow: bool) -> dict:
    """Detect later source work without classifying commits as measurements."""
    latest = scoreboard["latest_valid_utc_date"] if scoreboard is not None else None
    later = None
    if scoreboard is None:
        status = "ledger_unavailable"
    elif latest is None:
        status = "ledger_has_no_valid_rows"
    elif shallow:
        status = "history_incomplete"
    else:
        day = dt.date.fromisoformat(latest)
        first = max(day + dt.timedelta(days=1), dt.date.fromisoformat(scoreboard["start_utc_date"]))
        last = dt.date.fromisoformat(scoreboard["end_utc_date"])
        later = 0
        if first <= last:
            since = dt.datetime.combine(first, dt.time.min, tzinfo=dt.timezone.utc)
            stamps = git(repo, "log", "--format=%cI", "--no-merges", f"--since={since.isoformat()}",
                         "--", *ARCANE_SOURCE_PATHS)
            for stamp in stamps.splitlines():
                date = dt.datetime.fromisoformat(stamp).astimezone(dt.timezone.utc).date()
                later += first <= date <= last
        status = "arcane_source_changes_after_latest_row" if later else "no_later_arcane_source_changes"
    return {
        "status": status,
        "latest_inkling_row_utc_date": latest,
        "later_arcane_source_commits": later,
        "arcane_source_paths": list(ARCANE_SOURCE_PATHS),
    }


def commit_age(repo: Path, now: dt.datetime, path: str | None = None) -> float | None:
    timestamp = git(repo, "log", "-1", "--format=%cI", *(["--", path] if path else [])).strip()
    return round((now - dt.datetime.fromisoformat(timestamp)).total_seconds() / 86400, 3) if timestamp else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--out", type=Path, help="also write the JSON report to this file")
    ap.add_argument("--markdown", type=Path)
    ap.add_argument("--unshallow", action="store_true", help="allow git fetch --unshallow when history is shallow")
    ap.add_argument("--allow-shallow", action="store_true", help="allow incomplete history, with a JSON warning")
    a = ap.parse_args()
    if a.days < 1:
        ap.error("--days must be positive")
    repo = a.repo
    shallow = git(repo, "rev-parse", "--is-shallow-repository").strip() == "true"
    if shallow and a.unshallow:
        try:
            git(repo, "fetch", "--unshallow")
        except subprocess.CalledProcessError:
            ap.error("git fetch --unshallow failed; cannot trust incomplete history")
        shallow = git(repo, "rev-parse", "--is-shallow-repository").strip() == "true"
    warnings = []
    if shallow:
        if not a.allow_shallow:
            ap.error("shallow repository: use --unshallow to fetch history, or --allow-shallow for incomplete metrics")
        warnings.append("Shallow history: commit counts, campaign dates, and commit ages may be incomplete or misleading.")
        print(f"warning: {warnings[0]}", file=sys.stderr)
    now = dt.datetime.now(dt.timezone.utc)
    since = now - dt.timedelta(days=a.days)
    index_added_files(repo, since)

    # commits
    log = git(repo, "log", f"--since={since.isoformat()}", "--format=%H%x1f%cI%x1f%an%x1f%ae%x1f%s%x1f%b%x1e")
    commits = []
    for rec in log.split("\x1e"):
        if not rec.strip():
            continue
        h, ci, an, ae, subj, body = (rec.strip("\n").split("\x1f") + [""] * 6)[:6]
        co_authors = set(re.findall(r"^Co-Authored-By:\s*(.*?)\s*<[^>]+>\s*$", body, re.I | re.M))
        commits.append({"hash": h[:9], "time": ci, "author": an, "subject": subj,
                        "author_class": author_class(an, ae), "co_authors": co_authors})
    commits.sort(key=lambda c: c["time"])
    by_author = collections.Counter(c["author"] for c in commits)
    co_authors = collections.Counter(name for c in commits for name in c["co_authors"])
    per_day = collections.Counter(c["time"][:10] for c in commits)
    gaps = []
    for x, y in zip(commits, commits[1:]):
        gaps.append((dt.datetime.fromisoformat(y["time"]) - dt.datetime.fromisoformat(x["time"])).total_seconds() / 3600)
    long_gaps = sorted(gaps, reverse=True)[:5]

    # campaigns
    tracked = [p for p in git(repo, "ls-files", "-z", "--", "experiments", "arcane", "docs/release-notes").strip("\0").split("\0") if p]
    campaigns = discover_campaigns(repo, since, tracked)
    lanes = collections.defaultdict(lambda: collections.Counter())
    for campaign in campaigns:
        lanes[campaign["lane"]][campaign["outcome"]] += 1
    lat = [c["latency_hours"] for c in campaigns if c["latency_hours"] is not None]

    # Use the committed snapshot, not local edits. This day-level count cannot
    # fill campaign latency or distinguish attempts from repeated measurements.
    scoreboard = None
    for ledger in INKLING_SCOREBOARD_PATHS:
        try:
            source = git(repo, "show", f"HEAD:{ledger}")
        except subprocess.CalledProcessError:
            continue
        try:
            scoreboard = summarize_inkling_scoreboard(source, now.date(), a.days, ledger)
        except ValueError as error:
            message = f"Inkling scoreboard unavailable: {error}"
            warnings.append(message)
            print(f"warning: {message}", file=sys.stderr)
        break

    coverage = measurement_coverage(repo, scoreboard, shallow)

    # infra events in notes/results within window
    infra = []
    infra_paths = (
        list(repo.glob("experiments/*/notes/*.md"))
        + list(repo.glob("experiments/*/data/*result*.json"))
        + list(repo.glob("arcane/notes/*.md"))
        + list(repo.glob("arcane/data/*result*.json"))
        + list(repo.glob("docs/release-notes/arcane-v*-receipts.json"))
    )
    for p in infra_paths:
        t = first_commit_time(repo, str(p.relative_to(repo)))
        if not t or t < since:
            continue
        try:
            txt = p.read_text(errors="replace")
        except Exception:
            continue
        n = len(INFRA_RE.findall(txt))
        if n:
            infra.append({"file": str(p.relative_to(repo)), "mentions": n, "committed": t.isoformat()})

    lane_paths = {Path(p).parts[1]: f"experiments/{Path(p).parts[1]}"
                  for p in tracked if len(Path(p).parts) >= 3 and Path(p).parts[0] == "experiments"}
    if any(Path(p).parts[0] == "arcane" for p in tracked):
        lane_paths["arcane"] = "arcane"

    summary = {
        "window_days": a.days, "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "commits_total": len(commits), "commits_by_author": dict(by_author), "commits_per_day": dict(sorted(per_day.items())),
        "co_authors": dict(co_authors),
        "commits_by_author_class": dict(collections.Counter(c["author_class"] for c in commits)),
        "shallow": shallow, "warnings": warnings,
        "days_since_last_commit": commit_age(repo, now),
        "days_since_last_commit_by_lane": {lane: commit_age(repo, now, rel_path)
                                           for lane, rel_path in sorted(lane_paths.items())},
        "longest_commit_gaps_hours": [round(g, 1) for g in long_gaps],
        "inkling_published_measurement_rows": scoreboard,
        "inkling_measurement_coverage": coverage,
        "campaigns_total": len(campaigns), "campaigns_by_lane_outcome": {k: dict(v) for k, v in lanes.items()},
        "prereg_to_result_latency_hours": {"median": round(sorted(lat)[len(lat) // 2], 2) if lat else None,
                                           "max": round(max(lat), 2) if lat else None, "n": len(lat)},
        "campaigns_without_result": [c["campaign"] for c in campaigns if c["outcome"] == "no-result-yet"],
        "rule_signals": {"single_server_speed_verdicts": [c["campaign"] for c in campaigns if c["single_server_speed_verdict"]],
                         "frozen_oracle_gates": [c["campaign"] for c in campaigns if c["frozen_oracle_gate"]]},
        "infra_event_files": sorted(infra, key=lambda x: -x["mentions"])[:10],
        "campaigns": campaigns,
    }
    if a.out:
        a.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if a.markdown:
        lines = [f"# Efficiency metrics, last {a.days} days", "",
                 f"- commits: {len(commits)} ({dict(by_author)})",
                 f"- campaigns: {len(campaigns)}; prereg-to-result median {summary['prereg_to_result_latency_hours']['median']} h, max {summary['prereg_to_result_latency_hours']['max']} h",
                 f"- outcomes by lane: {summary['campaigns_by_lane_outcome']}",
                 f"- infra-event files: {len(infra)}",
                 f"- single-server speed verdicts: {summary['rule_signals']['single_server_speed_verdicts']}",
                 f"- frozen-oracle gates on changed kernels: {summary['rule_signals']['frozen_oracle_gates']}", ""]
        if scoreboard is not None:
            lines.insert(3, f"- Inkling published measurement rows: {scoreboard['total']} "
                         f"({scoreboard['start_utc_date']} through {scoreboard['end_utc_date']} UTC dates; "
                         "not campaigns or total attempts)")
        if coverage["status"] == "arcane_source_changes_after_latest_row":
            lines.insert(4, f"- Inkling ledger may not cover current Arcane work: "
                         f"{coverage['later_arcane_source_commits']} source commits in the window after "
                         f"its last valid row ({coverage['latest_inkling_row_utc_date']} UTC). "
                         "Source activity is not a measurement count.")
        elif coverage["status"] in {"ledger_unavailable", "ledger_has_no_valid_rows", "history_incomplete"}:
            lines.insert(3, f"- Inkling measurement coverage unknown: {coverage['status']}.")
        a.markdown.write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
