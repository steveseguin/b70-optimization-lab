"""Dated source builds, independent of release receipts and the 12-task suite."""
import hashlib
import json
import math
from statistics import median

MUSE = "results/muse-glimmer-1x-3quant-scorecard.json"
QUANTS = {"UD-Q4_K_XL": "Q4", "UD-Q5_K_XL": "Q5", "GSQ-RCO-IQ3_XXS": "IQ3"}
CONTEXTS = (8192, 32768, 131072, 262144)
# Fix the comparison to two measured runs, even as replay forecasts are revised.
EP6 = (
    "fab5cb6fddce29e1ba3a65e43aa47a57a415f156fd1b0f9d7ee0139fce91a5c0",
    "c660787d9475eeade0a3132d88aa0f49131f22ac85b714ef3ec6fe6e9600a90c",
)


def require(ok, source):
    if not ok:
        raise ValueError(f"Invalid source benchmark or changed test conditions in {source}")


def muse_results(doc):
    require(doc["all_pass"] is True and doc["total_new_gpu_faults"] == 0
            and doc["device"].startswith("1x Intel Arc Pro B70 ")
            and doc["date_utc"] == "2026-12-27" and doc["default_kv"] == "f16", MUSE)
    series = {}
    for quant in QUANTS:
        run = doc["quants"][quant]
        rows = run["longctx_f16"]
        tested = CONTEXTS[:-1] if QUANTS[quant] == "IQ3" else CONTEXTS
        require(run["pass"] is True and run["model"].endswith(quant + ".gguf")
                and tuple(row["ctx"] for row in rows) == tested, MUSE)
        for row in rows:
            require(row["kv"] == "f16" and row["mode"] == "lossless"
                    and row["status"] == "OK" and row["niah_hit"] is True
                    and all(type(v) in (float, int) and math.isfinite(v) and v > 0
                            for v in (row["prefill_tok_s"], row["decode_tok_s"])), MUSE)
        series[quant] = [{k: r[k] for k in ("ctx", "prefill_tok_s", "decode_tok_s")} for r in rows]
    return dict(source=MUSE, date_utc=doc["date_utc"], binary_sha256=doc["binary"]["sha256"],
                cards=1, mode="lossless", kv="f16", series=series)


def deepseek_results(root):
    pair = []
    for digest in EP6:
        source = f"data/inference-results/{digest}.json"
        doc = json.loads((root / source).read_bytes())
        canonical = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(canonical).hexdigest() == digest, source)
        work, runs = doc["workload"], doc["runs"]
        require(doc["status"] == "measured" and doc["profiled"] is False and doc["faults"] == 0
                and doc["warmups"] == 1 and len(runs) == 3 and len(doc["system"]["devices"]) == 6
                and work["cache"] == "fresh" and work["mode"] == "lossless" and work["kv"] == "f16"
                and all(r["tokens"] == 32 and r["outputSha256"] == work["expectedSha256"] for r in runs),
                source)
        pair.append(dict(source=source, build=work["build"], runs=len(runs),
                         first_ms=median(r["firstMs"] for r in runs),
                         decode_ms=median(r["decodeMs"] for r in runs)))
    return dict(cards=6, mode="lossless", kv="f16", input_tokens=work["inputTokens"],
                output_tokens=work["outputTokens"], draft=work["draft"], builds=pair)


def build(root):
    return {"muse": muse_results(json.loads((root / MUSE).read_bytes())),
            "deepseek": deepseek_results(root)}


def muse_table(data):
    # All weight formats share the same scale for each metric.
    series = data["series"]
    metrics = ("prefill_tok_s", "decode_tok_s")
    peaks = {m: max(row[m] for rows in series.values() for row in rows) for m in metrics}
    out = []
    for quant, key in QUANTS.items():
        checked = " checked" if key == "Q4" else ""
        out += [f'<input type="radio" name="weights" id="weights-{key}"{checked}>'
                f'<label for="weights-{key}">{key}</label>']
    for quant, key in QUANTS.items():
        out += [f'<table class="rates rates-{key}">',
                f'  <caption>{quant} · tokens per second</caption>',
                '  <thead><tr><th scope="col">Context</th><th scope="col">Read</th>'
                '<th scope="col">Write</th></tr></thead>', '  <tbody>']
        for r in series[quant]:
            cells = "".join(f'<td style="--fraction:{r[m]/peaks[m]:.4f}">{r[m]:,.1f}</td>'
                            for m in metrics)
            out.append(f'    <tr><th scope="row">{r["ctx"]:,}</th>{cells}</tr>')
        if len(series[quant]) < len(CONTEXTS):
            out.append('    <tr><th scope="row">262,144</th><td colspan="2">Not measured</td></tr>')
        out.extend(['  </tbody>', '</table>'])
    return "\n".join(out)


def deepseek_table(data):
    before, after = data["builds"]
    rows = [
        f'<p class="arrival">{before["first_ms"]/1000:.2f} s <span aria-hidden="true">→</span>'
        f' <strong>{after["first_ms"]/1000:.2f} s</strong></p>',
        '<p class="arrival-label">The first token arrived sooner. Writing speed barely changed.</p>',
        '<table aria-label="DeepSeek response time and generation rate">',
        '  <thead><tr><th scope="col">Build</th><th scope="col">First token</th>'
        '<th scope="col">Write</th></tr></thead>',
        '  <tbody>',
    ]
    for name, r in zip(("Reference", "Dec 28"), (before, after)):
        rate = (data["output_tokens"] - 1) * 1000 / r["decode_ms"]
        rows += [f'    <tr><th scope="row"><a href="{r["source"]}">{name}</a></th>'
                 f'<td>{r["first_ms"]/1000:.2f} s</td><td>{rate:.1f} tok/s</td></tr>']
    rows.extend(['  </tbody>', '</table>'])
    return "\n".join(rows)


def summary(data):
    m = data["muse"]
    rates = m["series"]["UD-Q4_K_XL"][1]
    before, after = data["deepseek"]["builds"]
    site = "https://neural.download/"
    return (
        f'- [Muse Glimmer 1.5 30B]({site}{MUSE}) on one B70, UD-Q4_K_XL, no draft. At 32,768 tokens '
        f'the retrieval test read {rates["prefill_tok_s"]:.1f} and wrote {rates["decode_tok_s"]:.1f} tokens/s. '
        'All 11 measured context and weight combinations retrieved the code. IQ3 at 262,144 was unmeasured.\n'
        f'- DeepSeek V4.1 Flash 1214 on six B70s, UD-IQ2_XXS with MXFP8 and DSpark Q8_0 at depth 5. '
        f'Median time to first token went from [{before["first_ms"]/1000:.2f} s]({site}{before["source"]}) '
        f'to [{after["first_ms"]/1000:.2f} s]({site}{after["source"]}) across two builds with different settings. '
        'Each had three fresh 2,048-token prompts after warmup and the same 32-token output.'
    )
