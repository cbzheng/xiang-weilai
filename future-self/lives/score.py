"""Scoring, exactly as PROTOCOL.md says: mean squared error, pooled as the average log ratio, families resampled."""
from __future__ import annotations
import numpy as np
import pandas as pd


def by_family(fam, *err):
    """Sum of errors and counts per family, so that bootstrap draws are cheap."""
    f, i = np.unique(fam, return_inverse=True)
    return [np.bincount(i, e, len(f)) for e in err], np.bincount(i, minlength=len(f)).astype(float), f


def compare(rows: list[dict], draws: int = 2000, seed: int = 1) -> dict:
    """rows: one dict per outcome with fam, model, base (squared errors, same people). Returns each ratio and the pooled one."""
    fams = np.unique(np.concatenate([r["fam"] for r in rows]))
    M, B = np.zeros((len(rows), len(fams))), np.zeros((len(rows), len(fams)))
    for k, r in enumerate(rows):
        i = np.searchsorted(fams, r["fam"])
        M[k], B[k] = np.bincount(i, r["model"], len(fams)), np.bincount(i, r["base"], len(fams))
    rng = np.random.default_rng(seed)
    logs = np.log(M.sum(1) / B.sum(1))
    L = np.empty((draws, len(rows)))
    for d in range(draws):
        w = np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams))
        L[d] = np.log((M @ w) / (B @ w))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    pct = lambda v: round(100 * (1 - float(np.exp(v))), 2)
    out = {"pooled": {"less_error_pct": pct(logs.mean()), "from": pct(q(L.mean(1))[1]), "to": pct(q(L.mean(1))[0]),
                      "passes": bool(np.percentile(L.mean(1), 97.5) < 0), "clearly_worse": bool(np.percentile(L.mean(1), 2.5) > 0)}, "outcomes": {}}
    for k, r in enumerate(rows):
        out["outcomes"][r["name"]] = {"less_error_pct": pct(logs[k]), "from": pct(q(L[:, k])[1]), "to": pct(q(L[:, k])[0]), "n": int(len(r["fam"]))}
    return out


AGES = [(0, 25, "15-24"), (25, 35, "25-34"), (35, 45, "35-44"), (45, 55, "45-54"), (55, 200, "55+")]


def held(y, lo, hi):
    """Was it inside the range, ends included? Outcomes are stored with about seven digits, so an end that is met exactly
    (nothing earned, say) can differ in the eighth: that is no miss."""
    slack = 1e-6 * np.maximum(1., np.abs(y))
    return (y >= lo - slack) & (y <= hi + slack)


def coverage(y, lo, hi, age, pid=None) -> dict:
    inside = held(y, lo, hi)
    out = {"all": {"inside_pct": round(100 * inside.mean(), 1), "n": int(len(y))}}
    for a, b, name in AGES:
        m = (age >= a) & (age < b)
        if m.sum():
            out[name] = {"inside_pct": round(100 * inside[m].mean(), 1), "n": int(m.sum()),
                         **({"people": int(len(np.unique(pid[m])))} if pid is not None else {})}
    return out


def reliability(y, p, bins: int = 10) -> dict:
    """When it says 70 in 100, does it happen 70 times in 100?"""
    q = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])
    b = np.searchsorted(q, p)
    t = pd.DataFrame({"b": b, "y": y, "p": p}).groupby("b").agg(said=("p", "mean"), happened=("y", "mean"), n=("y", "size"))
    return {"average_gap": round(float((t.n * (t.said - t.happened).abs()).sum() / t.n.sum()), 4),
            "bins": [[round(r.said, 3), round(r.happened, 3), int(r.n)] for r in t.itertuples()]}
