"""The exam. Run once on the sealed people by the keeper, on a frozen commit; rehearsed as often as needed on open people.

    python -m lives.exam fit <T> [T ...]      fit every member and XGBoost as of T on open people, forecast the exam people
    python -m lives.exam report               score everything the protocol asks for and print it

EXAM_DIR holds the rows (made by the keeper with bench.build plus sealed_people.npy); weights and ranges come from the
practice bench, using only earlier forecasts whose outcomes were known by T.
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np
from . import bench, blend, run_icl, run_seq, run_trees, run_xgb
from .score import AGES, compare, coverage, reliability

DIR = os.environ.get("EXAM_DIR", "/home/user/lifework/exam")
TESTS = {"B": [2012, 2013, 2014, 2015, 2016, 2017], "A": [2000, 2001], "C": [1984, 1989, 1994, 1998, 2004, 2008]}
MEMBERS = ["trees", "icl", "seq"]


def members(E, T, tr, te, threads=1):
    return {"trees": run_trees.run(E, T, tr, te, threads=threads),
            "icl": run_icl.everything(E, T, tr, te, threads=threads),
            "seq": run_seq.run(E, T, tr, te, threads=threads, say=lambda *a: None)}


def fit(T):
    t0 = time.time()
    E, P = bench.load(DIR), bench.load()
    tr, te = E.rows(T)
    assert not np.isin(E.fam[tr], E.fam[te]).any(), "an exam family is in the fit"
    assert (E.yb[tr] <= T).all(), "the fit has seen a later year"
    now = members(E, T, tr, te)
    x = run_xgb.as_of(E, T, tr, te, keep=False)
    m, q, used = blend.blend(P, T, MEMBERS, now, bench.YEARS)
    os.makedirs(f"{DIR}/out", exist_ok=True)
    np.savez_compressed(f"{DIR}/out/{T}.npz", te=te, **{f"ours|{k}": v for k, v in m.items()}, **{f"range|{k}": v for k, v in q.items()},
                        **{f"xgb|{k}": v for k, v in x.items()}, **{f"{n}|{k}": v for n in MEMBERS for k, v in now[n][0].items()})
    json.dump(used, open(f"{DIR}/out/{T}.json", "w"), default=float)
    print("exam fit", T, "rows", len(tr), "people", len(te), f"{time.time() - t0:.0f}s", flush=True)


def group_average(E, T, te, k, age=2.5):
    """Average outcome of open people of the same sex and about the same age, five-year pairs known by T."""
    tr = np.where(~E.panel & E.five & (E.yb <= T) & ~np.isnan(E.Y[k]))[0]
    out, w = np.full(len(te), np.nan), E.o.woman.to_numpy()[E.a]
    for s in (0., 1.):
        a, y = E.age[tr][w[tr] == s], E.Y[k][tr][w[tr] == s]
        o = np.argsort(a)
        a, c = a[o], np.r_[0, np.cumsum(y[o])]
        t = w[te] == s
        lo, hi = np.searchsorted(a, E.age[te][t] - age), np.searchsorted(a, E.age[te][t] + age)
        far = hi - lo < 50                                   # older than anyone seen by T: the nearest ages seen
        lo, hi = np.where(far, np.maximum(0, len(a) - 400), lo), np.where(far, len(a), hi)
        out[t] = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return out


def rows_of(E, years, pick="ours", base="xgb", only=None):
    got = {}
    for T in years:
        f = f"{DIR}/out/{T}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f)
        te = z["te"]
        for k in E.kinds:
            if f"{pick}|{k}" not in z.files or (only and k not in only):
                continue
            y, m = E.Y[k][te], z[f"{pick}|{k}"]
            b = E.today[k][te] if base == "today" else group_average(E, T, te, k) if base == "group" else z[f"{base}|{k}"] if f"{base}|{k}" in z.files else None
            if b is None:
                continue
            q = ~np.isnan(y) & ~np.isnan(m) & ~np.isnan(b)
            got.setdefault(k, []).append((E.fam[te][q], (m[q] - y[q]) ** 2, (b[q] - y[q]) ** 2, E.late[te][q]))
    return {k: [np.concatenate([g[i] for g in v]) for i in range(4)] for k, v in got.items()}


def table(E, years, base, least=300, survey=None):
    r = rows_of(E, years, base=base)
    out = []
    for k, (f, m, b, late) in r.items():
        g = np.ones(len(f), bool) if survey is None else late == survey
        if len(np.unique(f[g])) >= least / 2 and g.sum() >= least:
            out.append(dict(name=k, fam=f[g], model=m[g], base=b[g]))
    return compare(out) if out else None


def ranges(E, years):
    c, by = [], {}
    for T in years:
        f = f"{DIR}/out/{T}.npz"
        if os.path.exists(f):
            z = np.load(f)
            te = z["te"]
            for k in E.kinds:
                if f"range|{k}" in z.files:
                    y, q = E.Y[k][te], z[f"range|{k}"]
                    ok = ~np.isnan(y) & ~np.isnan(q[:, 1])
                    c.append((y[ok], q[ok, 1], q[ok, 9], E.age[te][ok], E.pid[te][ok]))
                    by.setdefault(k, []).append((y[ok] >= q[ok, 1] - 1e-9) & (y[ok] <= q[ok, 9] + 1e-9))
    return dict(by_age=coverage(*[np.concatenate([x[i] for x in c]) for i in range(5)]),
                by_outcome={k: round(100 * float(np.concatenate(v).mean()), 1) for k, v in by.items()}) if c else None


def chances(E, years):
    y, p = [], []
    for T in years:
        f = f"{DIR}/out/{T}.npz"
        if os.path.exists(f):
            z = np.load(f)
            for k, kind in E.kinds.items():
                if kind == "chance" and f"ours|{k}" in z.files:
                    t, v = E.Y[k][z["te"]], z[f"ours|{k}"]
                    ok = ~np.isnan(t) & ~np.isnan(v)
                    y.append(t[ok]); p.append(v[ok])
    return reliability(np.concatenate(y), np.concatenate(p)) if y else None


def lost(E, years):
    """How many people with an origin had no outcome interview five years later."""
    o = E.o
    out = {}
    for T in years:
        for s in (0., 1.):
            r = [y for y in np.unique(o.year[o.late == s]) if T - 1 <= y <= T]
            if r:
                here = o[(o.late == s) & (o.year == r[-1]) & np.isin(o.pid, np.unique(E.pid[E.panel]))]
                met = np.isin(here.index.to_numpy(), E.a[E.five])
                out[f"{'nlsy97' if s else 'nlsy79'} {r[-1]}"] = dict(people=int(len(here)), no_outcome_pct=round(100 * float(1 - met.mean()), 1)) if len(here) else None
    return out


def report():
    E = bench.load(DIR)
    out = {"exam_people": int(len(np.unique(E.pid[E.panel])))}
    for t, years in TESTS.items():
        out[t] = {"years": [T for T in years if os.path.exists(f"{DIR}/out/{T}.npz")]}
        for b in ("xgb", "today", "group"):
            out[t][f"against_{b}"] = table(E, years, b)
            if t == "B":
                for s, n in ((0., "nlsy79"), (1., "nlsy97")):
                    out[t][f"against_{b}_{n}"] = table(E, years, b, survey=s)
        out[t]["ranges"], out[t]["chances"], out[t]["lost"] = ranges(E, years), chances(E, years), lost(E, years)
    every = [T for v in TESTS.values() for T in v]
    out["all_years"] = {"ranges": ranges(E, every), "chances": chances(E, every), "against_xgb": table(E, every, "xgb"), "against_today": table(E, every, "today")}
    json.dump(out, open(f"{DIR}/report.json", "w"), indent=1, default=float)
    show(out)
    return out


def show(out):
    line = lambda c: "not enough people" if c is None else f"{c['pooled']['less_error_pct']:+.2f}% less error ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f}) {'PASS' if c['pooled']['passes'] else 'not passed'}"
    for t in ("A", "B", "C", "all_years"):
        v = out[t]
        print(f"\n== {t} {v.get('years', '')}")
        for k, c in v.items():
            if k.startswith("against"):
                print(f"  {k:26s}", line(c))
        c = v.get("against_xgb")
        if c:
            print("    by outcome:", ", ".join(f"{k} {x['less_error_pct']:+.1f} (n {x['n']})" for k, x in c["outcomes"].items()))
        if v.get("ranges"):
            print("  80% ranges hold", {a: x["inside_pct"] for a, x in v["ranges"]["by_age"].items()}, v["ranges"]["by_outcome"])
        if v.get("chances"):
            print("  stated chances are off by", v["chances"]["average_gap"])
        if v.get("lost"):
            print("  lost", v["lost"])


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        for T in map(int, sys.argv[2:]):
            fit(T)
    else:
        report()
