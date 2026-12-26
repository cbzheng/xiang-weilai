"""The exam. Run once on the sealed people by the keeper, on a frozen commit; rehearsed as often as needed on open people.

    python -m lives.exam all [jobs]            everything below, several parts side by side; finished parts are not redone
    python -m lives.exam part <T> <member>     fit one member (trees, seq, xgb, small, xgbform) as of T on open people, forecast the exam people
    python -m lives.exam join <T> [T ...]      blend the members of T
    python -m lives.exam report                score everything the protocol asks for and print it

EXAM_DIR holds the rows (made by open_exam.py); weights and ranges come from the practice bench, using only earlier
forecasts whose outcomes were known by T. Every part is saved on its own, so a crash costs one part and not the exam.
"""
from __future__ import annotations
import copy
import json
import os
import subprocess
import sys
import time
import numpy as np
from . import bench, blend, own
from .score import AGES, compare, coverage, held, reliability
from .where import HOME

DIR = os.environ.get("EXAM_DIR", f"{HOME}/exam")
# A fit of year T forecasts from each survey's last interview in T-1 or T, so three fits cover the six latest rounds once each.
TESTS = {"B": [2013, 2015, 2017], "C": [1984, 1989, 1994, 1998, 2004, 2008]}
SCORED = sorted({T for v in TESTS.values() for T in v})
FITS = sorted(set(SCORED) | {own.FIT.get(a, a) for a in own.YEARS + own.SECOND["newchild"][2]})
MEMBERS = ["trees", "seq"]
PARTS = ["trees", "seq", "xgb", "small", "xgbform"]


def rows(E, T):
    """Fit rows; exam rows: first the five-year pairs of round T (none if T only serves the own-forecast test), then the
    interviews with an own forecast, one block per survey and year asked."""
    tr, five = E.rows(T)
    five = five if T in SCORED else five[:0]
    blocks = own.asked(E, T)
    te = np.concatenate([five, *blocks.values()]).astype(int)
    assert len(te), f"nobody to forecast in {T}"
    assert not np.isin(E.fam[tr], E.fam[te]).any(), "an exam family is in the fit"
    assert (E.yb[tr] <= T).all(), "the fit has seen a later year"
    return tr, te, len(five), blocks


def wanted(T, blocks):
    """Outcomes needed for the own-forecast rows of this fit."""
    main = {v[0] for v in own.EVENTS.values() for a in v[2] if own.FIT.get(a, a) == T}
    return sorted(main | ({"newchild"} if any(s == 0. for s, _ in blocks) else set()))


def only_these(E, ks):
    B = copy.copy(E)
    B.kinds = {k: v for k, v in E.kinds.items() if k in ks}
    return B


def member(name, E, T, tr, te, only=None):
    """(mean, quantiles) of one member for these rows."""
    if name == "trees":
        from . import run_trees
        return run_trees.run(E, T, tr, te, threads=1, only=only)
    if name == "seq":
        from . import run_seq
        return run_seq.run(E, T, tr, te, threads=1, say=lambda *a: None)
    if name in ("xgb", "xgbform"):                               # with the full history, and with the page's short form alone
        from . import run_xgb
        F = only_these(E, only) if only else E
        return run_xgb.as_of(F if name == "xgb" else run_xgb.short_form(F), T, tr, te, keep=False, folder=name), {}
    from . import run_small                                     # the model people talk to: the short form only, on its own thinner rows
    tr, _ = E.rows(T, extra=120000)
    m, _, _, _, form, out = run_small.fit(E, tr, T, threads=1)
    return run_small.forecast(E, m, form, out, te)[:2]


def part(T, name):
    f = f"{DIR}/out/{T}_{name}.npz"
    if os.path.exists(f):
        return print("already there", T, name, flush=True)
    t0, E = time.time(), bench.load(DIR)
    tr, te, n5, blocks = rows(E, T)
    ask = wanted(T, blocks)
    m, q = member(name, E, T, tr, te, only=None if n5 else ask)
    save = {f"m|{k}": v for k, v in m.items()} | {f"q|{k}": v for k, v in q.items()}
    if name in MEMBERS and len(te) > n5:                         # the same without what people said about their own future
        b, _ = member(name, E.without("own_"), T, tr, te[n5:], only=ask)
        save |= {f"bare|{k}": v for k, v in b.items() if k in ask}
    os.makedirs(f"{DIR}/out", exist_ok=True)
    np.savez_compressed(f + ".tmp.npz", te=te, n5=n5, **save)
    os.replace(f + ".tmp.npz", f)
    print("done", T, name, "fit rows", len(tr), "five-year rows", n5, "own-forecast rows", len(te) - n5, f"{time.time() - t0:.0f}s", flush=True)


def join(T):
    E, P = bench.load(DIR), bench.load()
    _, te, n5, blocks = rows(E, T)
    z = {n: np.load(f"{DIR}/out/{T}_{n}.npz") for n in PARTS}
    assert all((v["te"] == te).all() for v in z.values()), "the parts are about different rows"
    get = lambda n, kind: {k.split("|")[1]: z[n][k].astype(float) for k in z[n].files if k.startswith(kind + "|")}
    now = {n: (get(n, "m"), get(n, "q")) for n in MEMBERS}
    m, q, used = blend.blend(P, T, MEMBERS, now, bench.YEARS, late=E.survey[te], age=E.age[te])
    save = {f"ours|{k}": v for k, v in m.items()} | {f"range|{k}": v for k, v in q.items()}
    save |= {f"{x}|{k}": v for x in ("xgb", "xgbform") for k, v in get(x, "m").items()} | {f"small|{k}": v for k, v in get("small", "m").items()} | {f"smallrange|{k}": v for k, v in get("small", "q").items()}
    save |= {f"{n}|{k}": v for n in MEMBERS for k, v in now[n][0].items()}
    if len(te) > n5:
        save |= {f"bare|{k}": v for k, v in blend.blend(P, T, MEMBERS, {n: (get(n, "bare"), {}) for n in MEMBERS}, bench.YEARS)[0].items()}
    names = list(blocks)
    np.savez_compressed(f"{DIR}/out/{T}.npz", te=te, n5=n5, survey=[s for s, _ in names], asked=[a for _, a in names], size=[len(blocks[b]) for b in names], **save)
    json.dump(used, open(f"{DIR}/out/{T}.json", "w"), default=float)
    print("joined", T, flush=True)


def everything(jobs=4):
    """All parts, the longest first, a few side by side. A part that fails is reported and can be started again on its own."""
    os.makedirs(f"{DIR}/out", exist_ok=True)
    todo = [(T, n) for n in ("xgb", "seq", "trees", "small", "xgbform") for T in sorted(FITS, reverse=True) if not os.path.exists(f"{DIR}/out/{T}_{n}.npz")]
    run, bad = {}, []
    while todo or run:
        while todo and len(run) < jobs:
            T, n = todo.pop(0)
            run[subprocess.Popen([sys.executable, "-W", "ignore", "-m", "lives.exam", "part", str(T), n], env={**os.environ, "OMP_NUM_THREADS": "1"})] = (T, n)
        for p in [p for p in run if p.poll() is not None]:
            what = run.pop(p)
            if p.returncode:
                bad.append(what)
                print("FAILED", *what, "code", p.returncode, flush=True)
        time.sleep(1)
    if bad:
        raise SystemExit(f"not finished, start again: {bad}")
    for T in FITS:
        join(T)
    report()


def group_average(E, T, te, k, age=2.5):
    """Average outcome of open people of the same sex and about the same age, five-year pairs known by T."""
    tr = np.where(~E.panel & np.isin(E.survey, E.fit_on) & E.five & (E.yb <= T) & ~np.isnan(E.Y[k]))[0]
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


def flagged():
    """Outcomes that the opening marked as possibly misread: (outcome, survey, year of the interview forecast from)."""
    f = f"{DIR}/flagged.json"
    return {tuple(v) for v in json.load(open(f))} if os.path.exists(f) else set()


def rows_of(E, years, pick="ours", base="xgb", only=None, without=()):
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
            b = base(T, te, k) if callable(base) else E.today[k][te] if base == "today" else group_average(E, T, te, k) if base == "group" else z[f"{base}|{k}"][:n5] if f"{base}|{k}" in z.files else None
            if b is None:
                continue
            q = ~np.isnan(y) & ~np.isnan(m) & ~np.isnan(b)
            for o, s, a in without:
                if o == k:
                    q &= ~((E.late[te] == s) & (E.ya[te] == a))
            got.setdefault(k, []).append((E.fam[te][q], (m[q] - y[q]) ** 2, (b[q] - y[q]) ** 2, E.survey[te][q]))
    return {k: [np.concatenate([g[i] for g in v]) for i in range(4)] for k, v in got.items()}


def table(E, years, base, least=300, survey=None, pick="ours", without=()):
    r = rows_of(E, years, pick=pick, base=base, without=without)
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
                    by.setdefault(k, []).append(held(y[ok], q[ok, 1], q[ok, 9]))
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
    """Exam people with an interview to forecast from but no outcome interview about five years later: by round, age and sex."""
    pid, year, late, age, woman = (E.o[c].to_numpy() for c in ("pid", "year", "late", "age", "woman"))
    mine, met, out, all_ = np.isin(pid, np.unique(E.pid[E.panel])), np.zeros(len(pid), bool), {}, []
    met[E.a[E.five]] = True
    share = lambda q: dict(people=int(q.sum()), no_outcome_pct=round(100 * float(1 - met[q].mean()), 1))
    for T in years:
        for s in (0., 1.):
            r = [y for y in np.unique(year[late == s]) if T - 1 <= y <= T]
            if r:
                q = mine & (late == s) & (year == r[-1])
                if q.any():
                    out[f"{'nlsy97' if s else 'nlsy79'} {int(r[-1])}"] = share(q)
                    all_.append(q)
    if all_:
        q = np.any(all_, 0)
        out["women"], out["men"] = share(q & (woman == 1)), share(q & (woman == 0))
        for lo, hi, name in AGES:
            if (q & (age >= lo) & (age < hi)).any():
                out[f"age {name}"] = share(q & (age >= lo) & (age < hi))
    return out


def absolute(E, years):
    """Mean absolute error beside the squared one, per outcome: the large model, XGBoost and same as today, on the same people."""
    got = {}
    for T in years:
        f = f"{DIR}/out/{T}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f)
        n5 = int(z["n5"])
        te = z["te"][:n5]
        for k in bench.OUTCOMES:
            if f"ours|{k}" in z.files and f"xgb|{k}" in z.files:
                y, m, x, t = E.Y[k][te], z[f"ours|{k}"][:n5], z[f"xgb|{k}"][:n5], E.today[k][te]
                q = ~np.isnan(y + m + x + t)
                got.setdefault(k, []).append(np.stack([np.abs(m[q] - y[q]), np.abs(x[q] - y[q]), np.abs(t[q] - y[q])], 1))
    return {k: dict(zip(("ours", "xgb", "today"), np.concatenate(v).mean(0).round(4).tolist())) for k, v in got.items() if sum(map(len, v))}


def own_table(E, truth, survey=1., more=None):
    """One row per person, event and round of test A with every saved forecast. more(T, rows): further ones, {name: {outcome: chances}}."""
    F = {}
    for T in FITS:
        f = f"{DIR}/out/{T}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f)
        at, te = int(z["n5"]), z["te"]
        for s, a, n in zip(z["survey"], z["asked"], z["size"]):
            q = slice(at, at + int(n))
            at += int(n)
            if s != survey:
                continue
            get = lambda p, shift=0: {k.split("|")[1]: z[k][q.start - shift:q.stop - shift] for k in z.files if k.startswith(p + "|")}
            F[int(a)] = {"ours": get("ours"), "xgb": get("xgb"), "ours_without_own": get("bare", int(z["n5"])), "small": get("small"),
                         "group": {v[0]: group_average(E, T, te[q], v[0]) for v in own.EVENTS.values() if v[0] in E.kinds}, **(more(T, q) if more else {})}
    return own.table(E, truth, F, survey, None if survey else own.SECOND) if F else None


def self_forecasts(E, survey=1.):
    """Test A. Main set: NLSY97, percent chances. Second set (survey 0): NLSY79, a child within five years, yes or no."""
    import pandas as pd
    truth = pd.read_parquet(f"{DIR}/truth.parquet")
    d = own_table(E, truth, survey)
    if d is None:
        return None
    if not survey:
        d["fair"] = own.fair(E, truth, d)
        return dict(all=own.results(d, others=("said", "fair", "leanless", "today", "group", "xgb", "ours_without_own", "small")), chances={"ours": reliability(d.real.to_numpy(), d.ours.to_numpy())})
    d.drop(columns=["pid", "fam"]).to_parquet(f"{DIR}/own_scored.parquet")
    return dict(all=own.results(d), without_50=own.results(d, drop50=True, draws=1000), by_year={int(y): own.results(g, draws=300) for y, g in d.groupby("year")},
                small=own.results(d, ours="small", others=("said", "leanless", "today", "group", "xgb"), draws=1000), xgb=own.results(d, ours="xgb", others=("said",), draws=1000),
                chances={"ours": reliability(d.real.to_numpy(), d.ours.to_numpy()), "said": reliability(d.real.to_numpy(), d.said.to_numpy())})


def report():
    E = bench.load(DIR)
    out = {"exam_people": int(len(np.unique(E.pid[E.panel])))}
    if os.path.exists(f"{DIR}/truth.parquet"):
        out["A"], out["A2"] = self_forecasts(E), self_forecasts(E, 0.)
    for t, years in TESTS.items():
        out[t] = {"years": [T for T in years if os.path.exists(f"{DIR}/out/{T}.npz")]}
        for b in ("xgb", "xgbform", "today", "group"):
            out[t][f"against_{b}"] = table(E, years, b)
            if t == "B" and flagged():
                out[t][f"against_{b}_without_flagged"] = table(E, years, b, without=flagged())
            if t == "B":
                for s, n in ((0., "nlsy79"), (1., "nlsy97")):
                    out[t][f"against_{b}_{n}"] = table(E, years, b, survey=s)
        out[t]["ranges"], out[t]["chances"], out[t]["lost"] = ranges(E, years), chances(E, years), lost(E, years)
        out[t]["absolute_error"] = absolute(E, years)
        out[t]["too_few_people"] = [k for k in bench.OUTCOMES if k not in (out[t]["against_xgb"] or {"outcomes": {}})["outcomes"]]
    every = SCORED
    out["small"] = {"against_today": table(E, every, "today", pick="small"), "against_xgb": table(E, every, "xgb", pick="small"), "against_xgb_with_the_same_form": table(E, every, "xgbform", pick="small"),
                    "latest_against_xgb": table(E, TESTS["B"], "xgb", pick="small"), "latest_against_xgb_with_the_same_form": table(E, TESTS["B"], "xgbform", pick="small"), "latest_against_today": table(E, TESTS["B"], "today", pick="small"),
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
        print("  the page's model against said:", line(out["A"]["small"].get("said")), "| XGBoost against said:", line(out["A"]["xgb"].get("said")))
    if out.get("A2"):
        a = out["A2"]["all"]
        print("\n== A, second set: NLSY79, a child within five years, yes or no", a["people"])
        for k in ("said", "fair", "leanless", "today", "group", "xgb", "ours_without_own"):
            if k in a:
                print(f"  against {k:18s}", line(a[k]))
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
            print("  no outcome five years on, %:", {k: x["no_outcome_pct"] for k, x in v["lost"].items()})
        if v.get("too_few_people"):
            print("  left out, fewer than 300 people:", ", ".join(v["too_few_people"]))
        if v.get("absolute_error"):
            print("  mean absolute error, ours / XGBoost / same as today:", ", ".join(f"{k} {x['ours']:.3g}/{x['xgb']:.3g}/{x['today']:.3g}" for k, x in v["absolute_error"].items()))


if __name__ == "__main__":
    step, *more = sys.argv[1:]
    if step == "all":
        everything(int(more[0]) if more else 4)
    elif step == "part":
        part(int(more[0]), more[1])
    elif step == "join":
        for T in map(int, more):
            join(T)
    else:
        report()
