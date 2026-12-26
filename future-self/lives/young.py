"""The second exam: young adults of a later generation, the children of the NLSY79 women at 16 to 35 (PROTOCOL.md, items 54 to 57).

    python -m lives.young part <T> <version> <member> [fold]    fit one member as of T, forecast the children interviewed in round T
    python -m lives.young all <version,...> <member,...> [jobs]  many parts, several side by side; finished ones are not redone
    python -m lives.young report <file> [version ...]            blend, score, print, and write the group figures to a file
    python -m lives.young further <file>                         after the exam: the page's models against every XGBoost there is on these rows

version   stands   fitted on the first two surveys alone, as for the first exam: this generation is new to it
          learns   fitted on all three surveys; every child is forecast by a fit that left its whole family out, mother included
member    trees, seq (together the large model), small (the page's model), wide and form (XGBoost with what the large and the page's model
          get, on the same rows); third (added after the exam: XGBoost on the rows of the version that learns, without the year of birth)

YOUNG_DIR is the folder with the children in it. With open people alone it is practice: rounds whose outcomes were known by 2014.
With the sealed people in it, it is the exam: outcomes of 2016, 2018 and 2020, which nobody has seen.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time
import numpy as np
from . import after, bench, blend, exam, own, run_small, run_xgb
from .model import folds
from .score import compare, coverage, held, reliability

PRACTICE = os.environ.get("LIFE_BENCH3", f"{bench.HOME}/bench3")       # open people of all three surveys, with earlier forecasts for weights and ranges
DIR = os.environ.get("YOUNG_DIR", PRACTICE)
OLD = f"{bench.HOME}/bench"                                             # the same for the first two surveys alone
AGES, K = (16, 36), 5
LARGE, MEMBERS = ("trees", "seq"), ("trees", "seq", "small", "wide", "form", "third")
GROUPS = ((16, 25, "16-24"), (25, 36, "25-35"))
NEW = 1985                                                              # born from then on: younger than anyone in the first two surveys
SEEN = 2014                                                             # what practice has seen of open children, up to this round, does not count in the exam


def rounds(E):
    return [2010, 2012, 2014] if E.exam else [2000, 2004, 2008]


def ready(version, fold=0):
    """The bench with the right people kept out of the fit, and a mark on the children to be forecast."""
    E = bench.load(DIR)
    E.sealed = E.panel if E.exam else np.zeros(len(E.a), bool)
    kid = (E.survey == 2) & (E.age >= AGES[0]) & (E.age < AGES[1])
    E.fold = folds(E.o["fam"].to_numpy(), K, seed=77)[E.a] if version == "learns" else np.zeros(len(E.a), int)
    E.fit_on = (0., 1.) if version == "stands" else (0., 1., 2.)
    E.panel = kept_out(E, fold)                                           # in practice fold 0 is the panel of every other practice run
    E.test = kid & (E.fold == fold)
    return E


def kept_out(E, fold):
    return E.sealed | ((E.fold == fold) & (2. in E.fit_on))


def rows(E, T):
    """Fit rows; then the children of round T: their five-year pairs, then those who said how many children they expect and when."""
    tr, _ = E.rows(T)
    now = E.test & (E.ya == T)
    five, asked = np.where(now & E.five)[0], np.where(now & E.ask)[0]
    if E.exam:
        five, asked = five[E.sealed[five] | (E.yb[five] > SEEN)], asked[E.sealed[asked] | ~seen(E, asked)]
    te = np.concatenate([five, asked])
    assert len(five) and not np.isin(E.pid[tr], E.pid[te]).any() and (E.yb[tr] <= T).all(), "someone to be forecast, or a later year, is in the fit"
    return tr, te, len(five)


def seen(E, at):
    """Forecasts of a child within five years whose outcome was already on record in practice."""
    import pandas as pd
    t = pd.read_parquet(f"{PRACTICE}/truth.parquet").set_index(["pid", "year"]).newchild
    return t.reindex(pd.MultiIndex.from_arrays([E.pid[at], E.ya[at]])).notna().to_numpy()


def fit(E, T, member):
    tr, te, n5 = rows(E, T)
    if member == "small":                                                 # the version that learns is fitted as run_small.FOR_YOUNG says
        new = run_small.FOR_YOUNG if 2. in E.fit_on else {}
        m, _, _, _, form, out = run_small.fit(E, E.rows(T, extra=after.PAGE_ROWS)[0], T, **new)
        return te, n5, *run_small.forecast(E, m, form, out, te)[:2]
    if member == "wide":
        F = exam.only_these(E, bench.OUTCOMES)
        return te, n5, run_xgb.as_of(run_xgb.wide(F), T, tr, te, keep=False, folder="xgbwide"), {}
    if member == "third":
        return te, n5, run_xgb.as_of(run_xgb.short_form(E), T, E.rows(T, extra=after.PAGE_ROWS)[0], te, keep=False, folder="xgbform", home=OLD), {}
    if member == "form" and 2. in E.fit_on:                               # the same answers as the page's model, the year of birth included
        return te, n5, run_xgb.as_of(run_xgb.young_form(E), T, E.rows(T, extra=after.PAGE_ROWS)[0], te, keep=False, folder="xgbyoung", home=PRACTICE), {}
    if member == "form":
        return te, n5, run_xgb.as_of(run_xgb.short_form(E), T, E.rows(T, extra=after.PAGE_ROWS)[0], te, keep=False, folder="xgbform"), {}
    return te, n5, *exam.member(member, E, T, tr, te)


def name_of(T, version, member, fold):
    return f"{DIR}/young/{T}_{version}_{member}_{fold}.npz"


def part(T, version, member, fold=0):
    f = name_of(T, version, member, fold)
    if os.path.exists(f):
        return print("already there", T, version, member, fold, flush=True)
    t0, E = time.time(), ready(version, fold)
    te, n5, m, q = fit(E, T, member)
    os.makedirs(f"{DIR}/young", exist_ok=True)
    np.savez_compressed(f + ".tmp.npz", te=te, n5=n5, **{f"m|{k}": v for k, v in m.items()}, **{f"q|{k}": v for k, v in q.items()})
    os.replace(f + ".tmp.npz", f)
    print("done", T, version, member, fold, "five-year rows", n5, "own forecasts", len(te) - n5, f"{time.time() - t0:.0f}s", flush=True)


def everything(versions, members, jobs=2):
    E = bench.load(DIR)
    todo = [(T, v, m, f) for m in members for v in versions for f in (range(K) if v == "learns" else [0]) for T in rounds(E)[::-1]]
    del E
    todo, now, bad = [p for p in todo if not os.path.exists(name_of(*p))], {}, []
    while todo or now:
        while todo and len(now) < jobs:
            p = todo.pop(0)
            now[subprocess.Popen([sys.executable, "-W", "ignore", "-m", "lives.young", "part", *map(str, p)], env={**os.environ, "OMP_NUM_THREADS": "1"})] = p
        for p in [p for p in now if p.poll() is not None]:
            what = now.pop(p)
            if p.returncode:
                bad.append(what)
                print("FAILED", *what, "code", p.returncode, flush=True)
        time.sleep(1)
    if bad:
        raise SystemExit(f"not finished, start again: {bad}")


# ---- scoring
def gathered(version):
    """{T: (rows, number of five-year rows, {forecaster: {outcome: values}}, {forecaster: {amount: quantiles}})} over all folds."""
    E, out = ready(version), {}
    P = bench.load(OLD if version == "stands" else PRACTICE)
    for T in rounds(E):
        some = []
        for f in range(K) if version == "learns" else [0]:
            have = {m: np.load(name_of(T, version, m, f)) for m in MEMBERS if os.path.exists(name_of(T, version, m, f))}
            if not have:
                continue
            te = next(iter(have.values()))["te"]
            assert all((z["te"] == te).all() for z in have.values()), "the parts are about different rows"
            get = lambda z, s: {k[2:]: z[k].astype(float) for k in z.files if k.startswith(s)}
            M, Q = {m: get(z, "m|") for m, z in have.items()}, {m: get(z, "q|") for m, z in have.items()}
            if all(m in have for m in LARGE):
                M["large"], Q["large"], _ = blend.blend(P, T, list(LARGE), {m: (M[m], Q[m]) for m in LARGE}, bench.YEARS, late=E.survey[te], age=E.age[te])
            some.append((te, int(next(iter(have.values()))["n5"]), M, Q))
        if some:
            out[T] = some
    return E, out


def each(got, who, k, asked=False, quant=False):
    """Rows and one forecaster's values for one outcome, all rounds and folds together."""
    at, val = [], []
    for T, some in got.items():
        for te, n5, M, Q in some:
            v = (Q if quant else M).get(who, {}).get(k)
            if v is not None:
                s = slice(n5, None) if asked else slice(0, n5)
                at.append(te[s]); val.append(v[s])
    return (np.concatenate(at), np.concatenate(val)) if at else (np.zeros(0, int), np.zeros(0))


def flagged():
    """Outcomes that the opening marked as possibly misread: {(outcome, round of the answer)}."""
    f = f"{DIR}/flagged.json"
    return {(k, int(y)) for k, s, y in json.load(open(f)) if s == 2} if os.path.exists(f) else set()


def table(E, got, who, base, only=None, least=300, without=()):
    """base: a forecaster, or a function (T, rows, outcome) -> values. without: outcomes and rounds left out."""
    out = []
    for k in bench.OUTCOMES:
        at, m = each(got, who, k)
        if not len(at):
            continue
        if callable(base):
            b, was = np.full(len(at), np.nan), E.panel
            for T, f in {(int(T), int(f)) for T, f in zip(E.ya[at], E.fold[at])}:                      # nobody's own family teaches it either
                r, E.panel = (E.ya[at] == T) & (E.fold[at] == f), kept_out(E, f)
                v = base(T, at[r], k)
                b[r] = np.nan if v is None else v
            E.panel = was
        else:
            at2, b = each(got, base, k)
            if not len(at2):
                continue
            assert (at2 == at).all()
        y = E.Y[k][at]
        ok = ~np.isnan(y + m + b) & (True if only is None else only[at]) & ~np.isin(E.yb[at], [r for o, r in without if o == k])
        if ok.sum() >= least:
            out.append(dict(name=k, fam=E.fam[at][ok], model=(m[ok] - y[ok]) ** 2, base=(b[ok] - y[ok]) ** 2))
    return compare(out) if out else None


def ranges(E, got, who, only=None):
    c, by = [], {}
    for k in bench.OUTCOMES + (["hours"] if who == "small" else []):
        at, q = each(got, who, k, quant=True)
        if len(at):
            y = E.Y[k][at].astype(float)
            ok = ~np.isnan(y) & ~np.isnan(q[:, 1]) & (True if only is None else only[at])
            if ok.sum() >= 300:
                c.append((y[ok], q[ok, 1], q[ok, 9], E.age[at][ok], E.pid[at][ok]))
                by[k] = round(100 * float(held(y[ok], q[ok, 1], q[ok, 9]).mean()), 1)
    if not c:
        return None
    y, lo, hi, age, pid = (np.concatenate([x[i] for x in c]) for i in range(5))
    inside = held(y, lo, hi)
    group = {n: dict(inside_pct=round(100 * float(inside[(age >= a) & (age < b)].mean()), 1), n=int(((age >= a) & (age < b)).sum())) for a, b, n in GROUPS if ((age >= a) & (age < b)).sum() >= 300}
    return dict(all=coverage(y, lo, hi, age, pid)["all"], by_age=group, by_outcome=by)


def chances(E, got, who, only=None):
    y, p, by = [], [], {}
    for k in bench.OUTCOMES:
        if E.kinds.get(k) == "chance":
            at, m = each(got, who, k)
            if len(at):
                t = E.Y[k][at]
                ok = ~np.isnan(t) & ~np.isnan(m) & (True if only is None else only[at])
                if ok.sum() >= 300:
                    y.append(t[ok]); p.append(m[ok])
                    by[k] = [round(100 * float(m[ok].mean()), 1), round(100 * float(t[ok].mean()), 1)]
    return dict(**reliability(np.concatenate(y), np.concatenate(p)), said_against_happened=by) if y else None


def lost(E):
    """Of these young adults' interviews in the rounds forecast from, the share with no later interview four to six years on."""
    pid, year, age, woman = (E.o[c].to_numpy() for c in ("pid", "year", "age", "woman"))
    here, met = (own.survey_of(pid) == 2) & np.isin(year, rounds(E)) & (age >= AGES[0]) & (age < AGES[1]), np.zeros(len(pid), bool)
    met[E.a[E.five]] = True
    share = lambda q: dict(interviews=int(q.sum()), no_outcome_pct=round(100 * float(1 - met[q].mean()), 1))
    return {"all": share(here), **{str(T): share(here & (year == T)) for T in rounds(E)}, "women": share(here & (woman == 1)), "men": share(here & (woman == 0)),
            **{f"age {n}": share(here & (age >= a) & (age < b)) for a, b, n in GROUPS}}


def absolute(E, got, who, foe):
    """Mean absolute error beside the squared one: ours, XGBoost's and that of "same as today", on the same people."""
    out = {}
    for k in bench.OUTCOMES:
        (at, m), (at2, x) = each(got, who, k), each(got, foe, k)
        if len(at) and len(at2):
            y, t = E.Y[k][at], E.today[k][at]
            ok = ~np.isnan(y + m + x + t)
            if ok.sum() >= 300:
                out[k] = dict(zip(("ours", "xgb", "today"), (round(float(np.abs(v[ok] - y[ok]).mean()), 4) for v in (m, x, t))))
    return out


def their_own(E, got, who):
    """Against what they said themselves: a child within five years, yes or no, and the fair reading of that answer (own.fair)."""
    import pandas as pd
    at, m = each(got, who, "newchild", asked=True)
    if not len(at):
        return None
    truth = pd.read_parquet(f"{DIR}/truth.parquet")
    real = truth.set_index(["pid", "year"]).newchild.reindex(pd.MultiIndex.from_arrays([E.pid[at], E.ya[at]])).to_numpy(float)
    said = E.o["own_newchild_now"].to_numpy(float)[E.a[at]]
    d = pd.DataFrame(dict(event="newchild", year=E.ya[at], fam=E.fam[at], said=said, real=real, ours=m, row=at))
    d = d[d.said.notna() & d.real.notna() & d.ours.notna()].reset_index(drop=True)
    # the fair reading learns from the other families: in turn each fifth is read by the rest
    d["fair"], part_ = np.nan, folds(d.fam.to_numpy(), 5, seed=3)
    for (T, v), g in d.groupby(["year", "said"]):
        for f in range(5):
            r = d.real[(d.year == T) & (d.said == v) & (part_ != f)]
            d.loc[g.index[part_[g.index] == f], "fair"] = r.mean() if len(r) >= 10 else np.nan
    d["leanless"] = np.clip(d.said - (d.said - d.real).groupby(d.year).transform("mean"), 0, 1)
    out = own.results(d, others=("said", "leanless", "fair"))
    out["forecasts"], out["people"] = int(len(d)), int(len(np.unique(E.pid[d.row])))
    return out


def verdict(r):
    """The four parts of PROTOCOL.md, item 61, for one model: less error than (a) people themselves, (b) "same as today", (c) XGBoost, each
    clear of zero; (d) 80% ranges that hold 78 to 82% overall and 76 to 84% in both age groups."""
    clear = lambda c: bool(c and c["pooled"]["passes"])
    own_, g = r["against_themselves"], r["ranges"]
    held_ = bool(g) and 78 <= g["all"]["inside_pct"] <= 82 and len(g["by_age"]) == len(GROUPS) and all(76 <= x["inside_pct"] <= 84 for x in g["by_age"].values())
    out = {"a": clear(own_ and own_["said"]), "b": clear(r["against_today"]), "c": clear(r["against_xgboost"]), "d": held_}
    return {**out, "all": all(out.values())}


def report(file, versions=("stands", "learns")):
    out = {"about": "Children of the NLSY79 women aged 16 to 35 when the forecast is made. Written by lives/young.py. Group figures only."}
    for v in versions:
        E, got = gathered(v)
        if not got:
            continue
        out["rounds"], out["exam"], out["flagged"], out["lost"] = rounds(E), bool(E.exam), sorted(flagged()), lost(E)
        every = np.unique(np.concatenate([each(got, who, "work")[0] for who in ("large", "small")]))
        out[v] = {"people": int(len(np.unique(E.pid[every]))), "forecast_rows": int(len(every))}
        for who, foe in (("large", "wide"), ("small", "form")):
            if not len(each(got, who, "work")[0]):
                continue
            today = lambda T, te, k: E.today[k][te]
            out[v][who] = dict(against_today=table(E, got, who, today), against_today_with_odds=table(E, got, who, after.with_odds(E)), against_group=table(E, got, who, lambda T, te, k: exam.group_average(E, T, te, k)),
                               against_xgboost=table(E, got, who, foe), against_themselves=their_own(E, got, who), absolute_error=absolute(E, got, who, foe), ranges=ranges(E, got, who), chances=chances(E, got, who),
                               against_today_by_age={n: table(E, got, who, today, only=(E.age >= a) & (E.age < b)) for a, b, n in GROUPS})
            new = E.o["born"].to_numpy(float)[E.a] >= NEW
            out[v][who]["born_1985_or_later"] = dict(against_today=table(E, got, who, today, only=new), against_xgboost=table(E, got, who, foe, only=new),
                                                     ranges=ranges(E, got, who, only=new), chances=chances(E, got, who, only=new))
            out[v][who]["verdict"] = verdict(out[v][who])
            if flagged():
                out[v][who]["without_flagged"] = {n: table(E, got, who, b, without=flagged()) for n, b in (("today", today), ("xgboost", foe))}
            if E.exam:
                out[v][who]["against_today_sealed"], out[v][who]["against_today_open"] = table(E, got, who, today, only=E.sealed), table(E, got, who, today, only=~E.sealed)
                out[v][who]["against_xgboost_sealed"], out[v][who]["against_xgboost_open"] = table(E, got, who, foe, only=E.sealed), table(E, got, who, foe, only=~E.sealed)
    if file:
        json.dump(out, open(file, "w"), indent=1, default=float)
    show(out)
    return out


def further(file):
    """After the exam (PROTOCOL.md, item 69), deciding nothing: the page's models against the rule's XGBoost, the first exam's kind (which learned from the
    first two surveys alone), a third one that learned from the same interviews as the new version but is not told the year of birth, and the average of all
    three."""
    E, learns = gathered("learns")
    _, stands = gathered("stands")
    F = {}
    for name, got, who in (("new", learns, "small"), ("old", stands, "small"), ("rule", learns, "form"), ("first", stands, "form"), ("third", learns, "third")):
        for k in bench.OUTCOMES:
            at, v = each(got, who, k)
            if len(at):
                F.setdefault(k, {})[name] = (np.sort(at), v[np.argsort(at)])
    F = {k: d for k, d in F.items() if len(d) == 5}
    for d in F.values():
        assert all((d[n][0] == d["new"][0]).all() for n in d)
        d["average of the three"] = (d["new"][0], np.mean([d[n][1] for n in ("rule", "first", "third")], 0))

    def against(a, b, only=None, skip=()):
        out = []
        for k, d in F.items():
            at, y = d["new"][0], E.Y[k][d["new"][0]]
            ok = ~np.isnan(y + d[a][1] + d[b][1]) & (True if only is None else only[at])
            if ok.sum() >= 300 and k not in skip:
                out.append(dict(name=k, fam=E.fam[at][ok], model=(d[a][1][ok] - y[ok]) ** 2, base=(d[b][1][ok] - y[ok]) ** 2))
        return compare(out) if out else None

    out = {"about": "After the second exam, deciding nothing (PROTOCOL.md, item 69). new: the version for young adults; old: the page's model of the first exam; rule: the XGBoost of part (c); first: the first "
                    "exam's kind, from the first two surveys alone; third: from the same interviews as the new version, without the year of birth. Written by lives/young.py further. Group figures only."}
    for a, b in [(a, b) for a in ("new", "old") for b in ("rule", "first", "third", "average of the three")] + [("third", "rule"), ("third", "first"), ("new", "old")]:
        out[f"{a} against {b}"] = r = dict(all=against(a, b), without_income=against(a, b, skip=("income",)), sealed=against(a, b, only=E.sealed) if E.exam else None)
        print(f"{a:5s} against {b:20s}", after.line(r["all"]), "| without income", after.line(r["without_income"]), "| sealed alone", after.line(r["sealed"]), "|", after.each(r["all"]))
    json.dump(out, open(file, "w"), indent=1, default=float)
    return out


def show(out):
    print("exam" if out.get("exam") else "practice, open people only", "| rounds", out.get("rounds"), "| no outcome later, %:", {k: v["no_outcome_pct"] for k, v in out.get("lost", {}).items()})
    for v in ("stands", "learns"):
        for who in ("large", "small"):
            r = out.get(v, {}).get(who)
            if not r:
                continue
            print(f"\n== {v}, {'the large model' if who == 'large' else 'the page model'}: {out[v]['people']} people, {out[v]['forecast_rows']} interviews")
            print("  the four parts:", ", ".join(f"({k}) {'MET' if x else 'NOT MET'}" for k, x in r["verdict"].items() if k != "all"), "->", "PASSES" if r["verdict"]["all"] else "DOES NOT PASS")
            for n, c in r.items():
                if n.startswith("against") and c and "pooled" in c:
                    print(f"  {n:26s}", after.line(c), "|", after.each(c))
            if r["absolute_error"]:
                print("  mean absolute error, ours / XGBoost / same as today:", ", ".join(f"{k} {x['ours']:.3g}/{x['xgb']:.3g}/{x['today']:.3g}" for k, x in r["absolute_error"].items()))
            for a, c in r["against_today_by_age"].items():
                print(f"  against_today, {a}:", after.line(c))
            s = r["against_themselves"]
            if s:
                print("  a child within five years,", s["forecasts"], "forecasts by", s["people"], "people:", {n: after.line(s[n]) for n in ("said", "leanless", "fair") if n in s}, s["said_against_happened"])
            if r["ranges"]:
                print("  80% ranges hold", r["ranges"]["all"]["inside_pct"], {a: x["inside_pct"] for a, x in r["ranges"]["by_age"].items()}, r["ranges"]["by_outcome"])
            if r["chances"]:
                print("  chances off by", r["chances"]["average_gap"], "| said, happened:", r["chances"]["said_against_happened"])
            for n, c in r.get("without_flagged", {}).items():
                print(f"  against {n}, without {out['flagged']}:", after.line(c))
            n = r["born_1985_or_later"]
            print("  born 1985 or later: against today", after.line(n["against_today"]), "| against XGBoost", after.line(n["against_xgboost"]),
                  "| ranges hold", n["ranges"] and n["ranges"]["all"]["inside_pct"], "| chances off by", n["chances"] and n["chances"]["average_gap"], n["chances"] and n["chances"]["said_against_happened"])


if __name__ == "__main__":
    step, *more = sys.argv[1:]
    if step == "part":
        part(int(more[0]), more[1], more[2], int(more[3]) if len(more) > 3 else 0)
    elif step == "further":
        further(more[0])
    elif step == "all":
        everything(more[0].split(","), more[1].split(","), int(more[2]) if len(more) > 2 else 2)
    else:
        report(more[0], more[1:] or ("stands", "learns"))
