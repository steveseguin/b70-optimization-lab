# SPDX-License-Identifier: Apache-2.0
"""Paired independent-block inference and calibration."""
import math
import random
import statistics

from .common import gate, number, read_json

# --- Pure-stdlib exact Student-t quantile (via regularized incomplete beta) ---
def _betacf(a: float, b: float, x: float) -> float:
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int) -> float:
    if df <= 0:
        raise ValueError("df must be positive")
    x = df / (df + t * t)
    ib = _betainc(0.5 * df, 0.5, x)
    return 1.0 - 0.5 * ib if t >= 0.0 else 0.5 * ib


def student_t_quantile(p: float, df: int) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0, 1)")
    if p < 0.5:
        return -student_t_quantile(1.0 - p, df)
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    lo, hi = 0.0, 1.0
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11 * (1.0 + abs(mid)):
            break
    return 0.5 * (lo + hi)


def _norm_quantile(p: float) -> float:
    # Acklam-free bisection using math.erf (exact to ~1e-12).
    if p < 0.5:
        return -_norm_quantile(1.0 - p)
    lo, hi = 0.0, 1.0
    while 0.5 * (1.0 + math.erf(hi / math.sqrt(2.0))) < p:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _values(spec):
    if isinstance(spec, str):
        return spec.split(",") if "," in spec else read_json(spec)
    return spec


def _names(spec, label):
    items = spec.split(",") if isinstance(spec, str) else spec
    if not isinstance(items, list) or not items or any(not isinstance(s, str) or not s.strip() for s in items):
        raise ValueError(f"missing or invalid {label}")
    return items


def _time(x):
    if isinstance(x, str):
        x = float(x)
    return number(x, "timing", positive=True)


def _times(data):
    values = _values(data)
    if not isinstance(values, list):
        raise ValueError("expected paired timing lists")
    return [_time(x) for x in values]


def _log_ratio(base, candidate):
    return math.log(_time(_time(base) / _time(candidate)))


def _calibration(data, threshold):
    if not isinstance(data, list) or len(data) < 3:
        raise ValueError("need at least three independent A/A block ratios")
    logs = []
    for x in data:
        if isinstance(x, list):
            if len(x) != 2:
                raise ValueError("invalid A/A pair")
            logs.append(_log_ratio(*x))
        else:
            logs.append(math.log(_time(x)))
    sigma = statistics.stdev(logs)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("degenerate A/A calibration")
    z = _norm_quantile(.95) + _norm_quantile(.80)
    required = max(3, math.ceil((z * sigma / math.log(threshold)) ** 2))
    return dict(n_aa=len(logs), sigma_aa_log=sigma, n_required_for_threshold_80pct_power=required)


def _bucket(logs, aa, threshold, seed, iters):
    n = len(logs)
    if n < 3:
        raise ValueError("need at least three independent blocks per bucket")
    calibration = _calibration(aa, threshold)
    t = student_t_quantile(.95, n - 1)
    calibration["mdd_one_sided_rel"] = math.expm1(t * calibration["sigma_aa_log"] / math.sqrt(n))
    mu, sd = statistics.mean(logs), statistics.stdev(logs)
    lower = mu - t * sd / math.sqrt(n)
    rng = random.Random(seed)
    # Resample paired block means intact. Both pairs share the same time window.
    draws = sorted(math.fsum(rng.choices(logs, k=n)) / n for _ in range(iters))
    boot = math.exp(draws[int(.05 * iters)])
    student = math.exp(lower)
    if n < calibration["n_required_for_threshold_80pct_power"]:
        code, verdict = 4, "INCONCLUSIVE_UNDERPOWERED"
    elif (student >= threshold) != (boot >= threshold):
        code, verdict = 4, "INCONCLUSIVE_DISAGREEMENT"
    elif student >= threshold:
        code, verdict = 0, "PASS"
    elif math.exp(mu) >= threshold:
        code, verdict = 4, "INCONCLUSIVE_NOISE"
    else:
        code, verdict = 1, "FAIL_BELOW_THRESHOLD"
    return code, dict(ok=code == 0, status={0: "pass", 1: "fail", 4: "inconclusive"}[code],
                      verdict=verdict, n=n, n_pairs=2*n, alpha=.05, threshold=threshold,
                      geom_mean_ratio=math.exp(mu), log_std=sd, t_critical=t,
                      log_lcb95=lower, student_t_lcb=student, bootstrap_lcb=boot,
                      bootstrap_seed=seed, bootstrap_iters=iters, aa_calibration=calibration)


@gate
def cmd_abba_ci(args):
    if args.alpha != .05 or not .99 <= args.threshold < 1:
        raise ValueError("require one-sided 95% confidence and 0.99 <= threshold < 1")
    if type(args.bootstrap_iters) is not int or args.bootstrap_iters < 20:
        raise ValueError("need at least 20 draws for a 5th percentile")
    if type(args.order_seed) is not int or type(args.bootstrap_seed) is not int:
        raise ValueError("need integer randomization and bootstrap seeds")
    native, cand = _times(args.native), _times(args.candidate)
    order = _names(args.block_order, "block order")
    labels = _names(args.buckets, "block buckets")
    expected = _names(args.expected_buckets, "preregistered buckets")
    if len(set(expected)) != len(expected) or set(labels) != set(expected):
        raise ValueError("duplicate, missing or unexpected bucket")
    if len(native) != len(cand) or len(native) != 2*len(order) or len(labels) != len(order):
        raise ValueError("need two pairs and one bucket label per block")
    rng = random.Random(args.order_seed)
    if order != [rng.choice(("ABBA", "BAAB")) for _ in labels] or len(set(order)) < 2:
        raise ValueError("expected randomized ABBA/BAAB order matching the seed")
    aa = _values(args.aa_samples)
    if not isinstance(aa, dict) and len(expected) == 1:
        aa = {expected[0]: aa}
    if not isinstance(aa, dict) or set(aa) != set(expected):
        raise ValueError("require calibration for every bucket")
    blocks = {k: [] for k in expected}
    for i, label in enumerate(labels):
        pairs = (2*i, 2*i+1)
        blocks[label].append(statistics.mean(_log_ratio(native[j], cand[j]) for j in pairs))
    results, codes = {}, []
    for label in expected:
        code, results[label] = _bucket(blocks[label], aa[label], args.threshold,
                                        args.bootstrap_seed, args.bootstrap_iters)
        codes.append(code)
    code = 1 if 1 in codes else max(codes)
    summary = dict(ok=code == 0, status={0: "pass", 1: "fail", 4: "inconclusive"}[code], buckets=results)
    if len(expected) == 1:
        summary.update(results[expected[0]])
    return code, summary


def register(sub):
    p = sub.add_parser("abba-ci", help="Paired one-sided interval with independent block bootstrap")
    p.add_argument("--native", required=True, help="CSV or JSON times in observation order, two per block")
    p.add_argument("--candidate", required=True, help="CSV or JSON times, two per block")
    p.add_argument("--aa-samples", help="A/A block ratios or JSON pairs, keyed by bucket if multiple")
    p.add_argument("--order-seed", type=int, help="Random(seed).choice(('ABBA','BAAB')) per block")
    p.add_argument("--block-order", help="Recorded comma-separated block orientations")
    p.add_argument("--buckets", help="Comma-separated bucket name per block")
    p.add_argument("--expected-buckets", help="Preregistered comma-separated unique bucket names")
    p.add_argument("--threshold", type=float, default=.99)
    p.add_argument("--alpha", type=float, default=.05)
    p.add_argument("--bootstrap-seed", type=int, default=20261227)
    p.add_argument("--bootstrap-iters", type=int, default=2000)
    p.set_defaults(func=cmd_abba_ci)
