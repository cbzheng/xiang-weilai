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
from . import bench, blend, own, run_icl, run_seq, run_small, run_trees, run_xgb
from .score import AGES, compare, coverage, reliability

DIR = os.environ.get("EXAM_DIR", "/home/user/lifework/exam")
TESTS = {"B": [2012, 2013, 2014, 2015, 2016, 2017], "C": [1984, 1989, 1994, 1998, 2004, 2008]}
ASKED = own.YEARS
MEMBERS = ["trees", "icl", "seq"]


def members(E, T, tr, te, threads=1, only=None):
    out = {"trees": run_trees.run(E, T, tr, te, threads=threads, only=only),
           "icl": run_icl.everything(E, T, tr, te, threads=threads, only=only),
           "seq": run_seq.run(E, T, tr, te, threads=threads, say=lambda *a: None)}
    return out


def fit(T):
    """Rows of `te`: first the five-year pairs of round T, then (from `n5` on) the interviews with an own forecast."""
    t0 = time.time()
    E, P = bench.load(DIR), bench.load()
    tr, five = E.rows(T)
    asked = E.asked(T)
    te = np.r_[five, asked]
    assert not np.isin(E.fam[tr], E.fam[te]).any(), "an exam family is in the fit"
    assert (E.yb[tr] <= T).all(), "the fit has seen a later year"
    now = members(E, T, tr, te)
    x = run_xgb.as_of(E, T, tr, te, keep=False)
    m, q, used = blend.blend(P, T, MEMBERS, now, bench.YEARS)
    save = {f"ours|{k}": v for k, v in m.items()} | {f"range|{k}": v for k, v in q.items()} | {f"xgb|{k}": v for k, v in x.items()}
    save |= {f"{n}|{k}": v for n in MEMBERS for k, v in now[n][0].items()}
    # the model people talk to, from the short form only
    sm, _, _, _, form, out = run_small.fit(E, tr, T, threads=1)
    ms, qs, _ = run_small.forecast(E, sm, form, out, te)
    save |= {f"small|{k}": v for k, v in ms.items()} | {f"smallrange|{k}": v for k, v in qs.items()}
    if len(asked):                                              # how much is the model's own doing
        N = E.without("own_")
        only = [v[0] for v in own.EVENTS.values()]
        bare = members(N, T, tr, asked, only=only)
        mb, _, _ = blend.blend(P, T, MEMBERS, {n: ({k: v for k, v in r[0].items() if k in only}, {}) for n, r in bare.items()}, bench.YEARS)
        save |= {f"bare|{k}": v for k, v in mb.items()}
    os.makedirs(f"{DIR}/out", exist_ok=True)
    np.savez_compressed(f"{DIR}/out/{T}.npz", te=te, n5=len(five), **save)
    json.dump(used, open(f"{DIR}/out/{T}.json", "w"), default=float)
    print("exam fit", T, "rows", len(tr), "people", len(five), "asked", len(asked), f"{time.time() - t0:.0f}s", flush=True)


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
        n5 = int(z["n5"])
        te = z["te"][:n5]
        for k in E.kinds:
            if f"{pick}|{k}" not in z.files or (only and k not in only) or (only is None and k in bench.ALSO):
                continue
            y, m = E.Y[k][te], z[f"{pick}|{k}"][:n5]
            b = E.today[k][te] if base == "today" else group_average(E, T, te, k) if base == "group" else z[f"{base}|{k}"][:n5] if f"{base}|{k}" in z.files else None
            if b is None:
                continue
            q = ~np.isnan(y) & ~np.isnan(m) & ~np.isnan(b)
            got.setdefault(k, []).append((E.fam[te][q], (m[q] - y[q]) ** 2, (b[q] - y[q]) ** 2, E.late[te][q]))
    return {k: [np.concatenate([g[i] for g in v]) for i in range(4)] for k, v in got.items()}


def table(E, years, base, least=300, survey=None, pick="ours"):
    r = rows_of(E, years, pick=pick, base=base)
    out = []
    for k, (f, m, b, late) in r.items():
        g = np.ones(len(f), bool) if survey is None else late == survey
        if len(np.unique(f[g])) >= least / 2 and g.sum() >= least:
            out.append(dict(name=k, fam=f[g], model=m[g], base=b[g]))
    return compare(out) if out else None


def ranges(E, years, pick="range"):
    c, by = [], {}
    for T in years:
        f = f"{DIR}/out/{T}.npz"
        if os.path.exists(f):
            z = np.load(f)
            n5 = int(z["n5"])
            te = z["te"][:n5]
            for k in E.kinds:
                if f"{pick}|{k}" in z.files and (pick != "range" or k not in bench.ALSO):
                    y, q = E.Y[k][te], z[f"{pick}|{k}"][:n5]
                    ok = ~np.isnan(y) & ~np.isnan(q[:, 1])
                    c.append((y[ok], q[ok, 1], q[ok, 9], E.age[te][ok], E.pid[te][ok]))
                    by.setdefault(k, []).append((y[ok] >= q[ok, 1] - 1e-9) & (y[ok] <= q[ok, 9] + 1e-9))
    return dict(by_age=coverage(*[np.concatenate([x[i] for x in c]) for i in range(5)]),
                by_outcome={k: round(100 * float(np.concatenate(v).mean()), 1) for k, v in by.items()}) if c else None


def chances(E, years, pick="ours"):
    y, p = [], []
    for T in years:
        f = f"{DIR}/out/{T}.npz"
        if os.path.exists(f):
            z = np.load(f)
            for k, kind in E.kinds.items():
                if kind == "chance" and f"{pick}|{k}" in z.files and k not in bench.ALSO:
                    t, v = E.Y[k][z["te"][:int(z["n5"])]], z[f"{pick}|{k}"][:int(z["n5"])]
                    ok = ~np.isnan(t) & ~np.isnan(v)
                    y.append(t[ok]); p.append(v[ok])
    return reliability(np.concatenate(y), np.concatenate(p)) if y else None


def lost(E, years):
    """How many exam people with an origin had no outcome interview about five years later."""
    pid, year, late = (E.o[c].to_numpy() for c in ("pid", "year", "late"))
    mine, met, out = np.isin(pid, np.unique(E.pid[E.panel])), np.zeros(len(pid), bool), {}
    met[E.a[E.five]] = True
    for T in years:
        for s in (0., 1.):
            r = [y for y in np.unique(year[late == s]) if T - 1 <= y <= T]
            if r:
                q = mine & (late == s) & (year == r[-1])
                if q.any():
                    out[f"{'nlsy97' if s else 'nlsy79'} {int(r[-1])}"] = dict(people=int(q.sum()), no_outcome_pct=round(100 * float(1 - met[q].mean()), 1))
    return out


def self_forecasts(E):
    import pandas as pd
    truth, F = pd.read_parquet(f"{DIR}/truth.parquet"), {}
    for T in ASKED:
        f = f"{DIR}/out/{T}.npz"
        if os.path.exists(f):
            z = np.load(f)
            n5, te = int(z["n5"]), z["te"]
            if len(te) == n5:
                continue
            get = lambda p: {k.split("|")[1]: z[k][n5:] for k in z.files if k.startswith(p + "|") and len(z[k]) == len(te)}
            F[T] = {"ours": get("ours"), "xgb": get("xgb"), "ours_without_own": {k.split("|")[1]: z[k] for k in z.files if k.startswith("bare|")}, "small": get("small"),
                    "group": {v[0]: group_average(E, T, te[n5:], v[0]) for v in own.EVENTS.values() if v[0] in E.kinds}}
    if not F:
        return None
    d = own.table(E, truth, F)
    d.drop(columns=["pid", "fam"]).to_parquet(f"{DIR}/own_scored.parquet")
    return dict(all=own.results(d), without_50=own.results(d, drop50=True, draws=1000), by_year={int(y): own.results(g, draws=300) for y, g in d.groupby("year")},
                chances={"ours": reliability(d.real.to_numpy(), d.ours.to_numpy()), "said": reliability(d.real.to_numpy(), d.said.to_numpy())})


def report():
    E = bench.load(DIR)
    out = {"exam_people": int(len(np.unique(E.pid[E.panel])))}
    if os.path.exists(f"{DIR}/truth.parquet"):
        out["A"] = self_forecasts(E)
    for t, years in TESTS.items():
        out[t] = {"years": [T for T in years if os.path.exists(f"{DIR}/out/{T}.npz")]}
        for b in ("xgb", "today", "group"):
            out[t][f"against_{b}"] = table(E, years, b)
            if t == "B":
                for s, n in ((0., "nlsy79"), (1., "nlsy97")):
                    out[t][f"against_{b}_{n}"] = table(E, years, b, survey=s)
        out[t]["ranges"], out[t]["chances"], out[t]["lost"] = ranges(E, years), chances(E, years), lost(E, years)
    every = [T for v in TESTS.values() for T in v]
    every = sorted(set(every))
    out["small"] = {"against_today": table(E, every, "today", pick="small"), "against_xgb": table(E, every, "xgb", pick="small"), "latest_against_today": table(E, TESTS["B"], "today", pick="small"),
                    "ranges": ranges(E, every, "smallrange"), "latest_ranges": ranges(E, TESTS["B"], "smallrange"), "chances": chances(E, every, "small")}
    out["all_years"] = {"ranges": ranges(E, every), "chances": chances(E, every), "against_xgb": table(E, every, "xgb"), "against_today": table(E, every, "today")}
    json.dump(out, open(f"{DIR}/report.json", "w"), indent=1, default=float)
    show(out)
    return out


def show(out):
    line = lambda c: "not enough people" if c is None else f"{c['pooled']['less_error_pct']:+.2f}% less error ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f}) {'PASS' if c['pooled']['passes'] else 'not passed'}"
    if out.get("A"):
        a = out["A"]["all"]
        print("\n== A: against people's own five-year forecasts", a["people"])
        for k in ("said", "leanless", "today", "group", "xgb", "ours_without_own"):
            if k in a:
                print(f"  against {k:18s}", line(a[k]), {e: round(x["less_error_pct"], 1) for e, x in a[k]["outcomes"].items()})
        print("  error", a["error"])
        print("  said %, happened %, ours %:", a["said_against_happened"])
        print("  without answers of exactly 50, against said:", line(out["A"]["without_50"]["said"]))
    for t in ("B", "C", "all_years", "small"):
        v = out[t]
        print(f"\n== {t} {v.get('years', '')}")
        for k, c in v.items():
            if "against" in k:
                print(f"  {k:26s}", line(c))
        c = v.get("against_xgb")
        if c:
            print("    by outcome:", ", ".join(f"{k} {x['less_error_pct']:+.1f} (n {x['n']})" for k, x in c["outcomes"].items()))
        if v.get("ranges"):
            print("  80% ranges hold", {a: x["inside_pct"] for a, x in v["ranges"]["by_age"].items()}, v["ranges"]["by_outcome"])
        if v.get("latest_ranges"):
            print("  latest years: 80% ranges hold", {a: x["inside_pct"] for a, x in v["latest_ranges"]["by_age"].items()})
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
