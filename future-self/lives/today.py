"""The third round: young adults of today, from the Census Bureau's SIPP (PROTOCOL.md, items 80 and after).

    python -m lives.today build                          the rows of the open people of SIPP, in a bench of their own
    python -m lives.today tune <outcome> ...             40 settings of XGBoost for each outcome, on the rows of the way `learns` as of 2021
    python -m lives.today practice <T> <way> [part]      fit as of year T without a third of the open sample units, forecast those people's fourth interview
    python -m lives.today board <file> [way ...]         every way tried in practice, side by side

way   stands   the recipe of the model on the page, fitted on the older surveys alone, as of T
      learns   the same recipe, fitted on the older surveys and on SIPP together
      alone    the same on SIPP alone, to see what the older surveys add
      xgb      XGBoost with the same answers on the rows of `learns`; xgbold on the rows of `stands`; xgbalone on those of `alone`

SIPP interviews people four times, a year apart, so what is judged is the fourth interview as seen from the first: three years. The older surveys teach
what happens in four to six years. Each survey keeps its own yearly levels (SIPP's years are counted as year + 100), so that a question that is asked
differently, or a sample that is drawn differently, is not taken for how life goes. The forecasts then take the average of SIPP's last ten years as normal.
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np
from . import bench, run_small as R, small as S
from .model import folds
from .score import compare, held
from .where import DATA, OPEN

OLD = os.environ.get("LIFE_OLD", f"{DATA}/bench3o")                      # open people of the three older surveys, the children's interviews up to 2020 included
NOW = os.environ.get("LIFE_NOW", f"{DATA}/bench4")                       # open people of SIPP
RUNS = f"{NOW}/runs"
AGES, GROUPS = (16, 36), ((16, 25, "16-24"), (25, 36, "25-35"))
TEN = ["work", "moreschool", "student", "married", "partner", "newchild", "owner", "poorhealth", "pay", "income"]        # what counts, as in item 61
ALSO = ["athome", "hours"]                                               # on the page as well; reported beside them
AWAY, K = 100, 3                                                         # SIPP's years stand apart; open units are split in three for practice
WAYS = {"stands": (1, 0), "learns": (1, 1), "alone": (0, 1), "xgbold": (1, 0), "xgb": (1, 1), "xgbalone": (0, 1)}            # which surveys teach: older, SIPP


def build(folder=OPEN, keep=NOW):
    from . import sipp
    people, waves = sipp.load(folder)
    bench.build(people, waves, [c for c in waves if c.startswith(("x_", "own_"))], keep=keep)


def now(keep=NOW):
    """SIPP's bench. judged: the first interview with the fourth. part: a third of the sample units each, for practice."""
    C = bench.load(keep)
    C.rounds = C.yb - C.ya
    C.judged = (C.o["seen"].to_numpy()[C.a] == 0) & (C.rounds == 3)
    C.part = folds(C.o["fam"].to_numpy(), K, seed=80)[C.a]
    # Where the level at the later interview leaves the years open, but an interview in between had already shown one more: that year is certain.
    y, known = C.Y["moreschool"], C.o["school_last"].to_numpy(float)
    C.Y["moreschool"] = np.where(np.isnan(y) & (known[C.b] - known[C.a] >= 1), 1, y).astype(y.dtype)
    return C


def tables(B, rows, form, out):
    """As run_small.tables, blank where a survey never asked."""
    a, X, Y = B.a[rows], np.full((len(rows), len(form)), np.nan), np.full((len(rows), len(out)), np.nan)
    for j, f in enumerate(form):
        if f["col"] is None or f["col"] in B.o:
            v = B.gap[rows] if f["col"] is None else B.o[f["col"]].to_numpy(float)[a]
            X[:, j] = np.exp(v) if f.get("f") == "log" else np.exp(v) - 2000 if f.get("f") == "shift" else v
    for j, y in enumerate(out):
        if y["y"] in B.Y:
            v = B.Y[y["y"]][rows].astype(float)
            if y.get("flip"):
                v = 1 - v
            if y.get("given"):
                v = np.where(B.Y[next(q["y"] for q in out if q["id"] == y["given"])][rows] == 1, v, np.nan)
            Y[:, j] = v
    return X, Y


class Rows:
    """Everything a fit needs as of year T: rows of the older surveys and of SIPP under one another. shut: SIPP rows whose people may not teach."""
    def __init__(self, T, older, sipp, shut=None, form=None, out=None, count=1.):
        self.T, self.form, self.out = T, form or R.FORM, out or R.OUT
        got = []
        if older:
            N = bench.load(OLD)
            N.sure_of_school()
            r = N.rows(T, extra=120000, panel=False)[0]
            got.append((*tables(N, r, self.form, self.out), N.fam[r], N.yb[r], N.yb[r], N.five[r], R.weigh(N, r, T), np.zeros(len(r), bool), N.age[r]))
        if sipp:
            C = now()
            r = np.where((C.yb <= T) & ~C.ask & (C.age >= 15.5) & (C.age < 56) & (True if shut is None else ~shut(C)))[0]
            w = count * np.where(C.rounds[r] == 3, 1., .5) * .5 ** ((T - C.yb[r]) / 12.)
            got.append((*tables(C, r, self.form, self.out), C.fam[r], C.yb[r] + AWAY, C.yb[r], C.judged[r], w, np.ones(len(r), bool), C.age[r]))
        X, Y, self.fam, self.code, self.year, self.main, w, self.sipp, self.age = zip(*got)
        self.X, self.Y, self.w = np.concatenate(X), np.concatenate(Y), np.concatenate(w).astype(np.float32)
        for k in ("fam", "code", "year", "main", "sipp", "age"):
            setattr(self, k, np.concatenate(getattr(self, k)))


def fit(D, k=5, epochs=9, threads=1, width=(128, 96), level=None):
    """The recipe of the model on the page. With SIPP in it, chances and ranges are lined up with SIPP's own answers of the last ten years, on families left
    out of the fit, for every outcome that SIPP asks."""
    ys = [{q: v for q, v in y.items() if q in ("id", "kind", "f")} for y in D.out]
    level = {q: v for q, v in (R.FOR_PAGE["level"] if level is None else level).items() if q != "happy" or not D.sipp.any()}
    m, oof = S.fit(D.X, D.Y, [{q: v for q, v in f.items() if q != "col"} for f in D.form], ys, folds(D.fam, k, 5), k=k, width=width, epochs=epochs, weight=D.w, threads=threads, year=D.code,
                   cycle=10, trees=True, level=level)
    for y in m["ys"]:
        if y["id"] in level:
            c = slice(y["at"], y["at"] + (1 if y["kind"] == "odds" else 11))
            oof[:, c] += m["moved"][:, c]
    late = D.main & (D.year > D.T - 10)
    for rows in (late & ~D.sipp, late & D.sipp):                          # SIPP last, so that its word stands where it has one
        use = [j for j in range(len(ys)) if (~np.isnan(D.Y[rows, j])).sum() >= 1000]
        if use:
            S.calibrate(dict(ys=[m["ys"][j] for j in use]), oof[rows], D.Y[rows][:, use])
    return m


def said(m, X, out):
    """Expected values and ranges in the bench's outcomes and scales, as run_small.forecast."""
    outs = S.raw(m, X)
    got, M, Q = {y["id"]: S.read(m, outs, y) for y in m["ys"]}, {}, {}
    for y in out:
        v = got[y["id"]]
        if y["kind"] == "odds":
            M[y["y"]] = (1 - v if y.get("flip") else v) * (got["partner"] if y.get("given") == "partner" else 1)
        else:
            M[y["y"]], Q[y["y"]] = R.mean_of(v), v
    return M, Q


# ---- XGBoost with the same answers
KIND = {"pay": "amount", "income": "amount", "hours": "amount"}


def answers(D, X=None):
    """The answers as typed, amounts in logs, and which survey they come from."""
    X, late = (D.X, D.sipp) if X is None else (X, np.ones(len(X), bool))
    Z = [S.scaled(X[:, j], f) for j, f in enumerate(D.form)]
    return np.stack([*Z, late.astype(float)], 1).astype(np.float32)


def target(D, k, Y=None):
    j = next(j for j, y in enumerate(D.out) if y["y"] == k)
    v = (D.Y if Y is None else Y)[:, j]
    return 1 - v if D.out[j].get("flip") else v


def boosted(D, new, ks=TEN, folder="xgbtoday", seeds=1):
    """One tuned fit for each outcome. The number of trees is chosen on a quarter of the families, judged where the forecasts will be judged:
    SIPP's first and fourth interviews if SIPP teaches, otherwise five-year pairs of recent years."""
    import xgboost as xgb
    from .xgb import _booster
    out, Z, N = {}, answers(D), answers(D, new)
    hold = folds(D.fam, 4, 3) == 0
    for k in ks:
        y = target(D, k) if k != "married" else None
        if k == "married":                                                # the page forecasts it among those with a partner; XGBoost forecasts it for everyone
            p, w = target(D, "partner"), target(D, "married")
            y = np.where(p == 0, 0., w)
        s = json.load(open(f"{NOW}/{folder}/{k}.json"))["best"]
        ok = ~np.isnan(y)
        v = ok & hold & D.main & (D.sipp if D.sipp.any() else D.year > D.T - 4)
        p, best = {**_booster(s, KIND.get(k, "chance")), "nthread": 1}, None
        for rows in ("main", "all"):
            q = ok & ~hold & (D.main | (rows == "all"))
            d = xgb.QuantileDMatrix(Z[q], y[q], weight=D.w[q], max_bin=p["max_bin"], nthread=1)
            e = xgb.QuantileDMatrix(Z[v], y[v], max_bin=p["max_bin"], nthread=1, ref=d)
            b = xgb.train(p, d, 1200, evals=[(e, "v")], early_stopping_rounds=30, verbose_eval=False)
            if best is None or b.best_score < best[0]:
                best = (b.best_score, rows, max(20, b.best_iteration + 1))
        q = ok & (D.main | (best[1] == "all"))
        d = xgb.QuantileDMatrix(Z[q], y[q], weight=D.w[q], max_bin=p["max_bin"], nthread=1)
        out[k] = np.mean([xgb.train({**p, "seed": p["seed"] + i}, d, best[2]).inplace_predict(N) for i in range(seeds)], 0)
    return out


def tune(ks, T=2021, n=40, most=70000, folder="xgbtoday"):
    """As run_xgb.tune: a random search, judged on SIPP's fourth interviews of a quarter of the families, which do not teach."""
    import xgboost as xgb
    from .xgb import settings, _booster
    D = Rows(T, 1, 1)
    Z, hold = answers(D), folds(D.fam, 4, 3) == 0
    os.makedirs(f"{NOW}/{folder}", exist_ok=True)
    for k in ks:
        t0, y = time.time(), target(D, k)
        if k == "married":
            y = np.where(target(D, "partner") == 0, 0., y)
        ok = ~np.isnan(y)
        a, v = np.where(ok & ~hold)[0], ok & hold & D.main & D.sipp
        if len(a) > most:
            g = np.random.default_rng(0)
            a = np.sort(a[np.argpartition(g.exponential(size=len(a)) / D.w[a], most)[:most]])
        d = {"main": xgb.DMatrix(Z[a[D.main[a]]], y[a[D.main[a]]], nthread=1), "all": xgb.DMatrix(Z[a], y[a], nthread=1)}
        e, log = xgb.DMatrix(Z[v], y[v], nthread=1), []
        for s in settings(n, seed=len(k)):
            s["eta"] = max(s["eta"], .04)
            b = xgb.train({**_booster(s, KIND.get(k, "chance")), "nthread": 1}, d["main" if s["rows"] == "five" else "all"], 700, evals=[(e, "v")], early_stopping_rounds=20, verbose_eval=False)
            log.append((float(((b.predict(e, iteration_range=(0, b.best_iteration + 1)) - y[v]) ** 2).mean()), {**s, "rounds": b.best_iteration + 1}))
        log.sort(key=lambda t: t[0])
        json.dump(dict(best=log[0][1], error=log[0][0], tried=len(log)), open(f"{NOW}/{folder}/{k}.json", "w"))
        print(k, "rows", len(a), "judged on", int(v.sum()), "best", round(log[0][0], 5), "median", round(log[len(log) // 2][0], 5), f"{time.time() - t0:.0f}s", flush=True)


# ---- practice: open people only
def without_sipp(T, **how):
    """The recipe on the older surveys alone, as of T. Kept, because nothing about SIPP can change it."""
    import pickle
    f = f"{OLD}/fits/{T}_{'_'.join(f'{k}{v}' for k, v in sorted(how.items())) or 'as_is'}.pkl"
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        m = fit(Rows(T, 1, 0), **how)
        pickle.dump({k: m[k] for k in ("spec", "ys", "nets", "inputs", "trees")}, open(f, "wb"))
    return pickle.load(open(f, "rb"))


def practice(T, way, part=0, tag="", **how):
    """People of a third of the units, forecast from their first interview by a fit as of T that has none of their unit in it. Judged: fourth interviews
    after T. A way that learns nothing from SIPP needs one fit for all three thirds."""
    t0, C = time.time(), now()
    todo = [part] if WAYS[way][1] else list(range(K))
    rest = {q: how.pop(q) for q in ("count", "form") if q in how}
    D = Rows(T, *WAYS[way], shut=lambda B: np.isin(B.part, todo), **rest)
    te = np.where(C.judged & np.isin(C.part, todo) & (C.yb > T) & (C.ya <= T) & (C.age >= 16) & (C.age < 56))[0]
    X = tables(C, te, D.form, D.out)[0]
    M, Q = (boosted(D, X, **how), {}) if way.startswith("xgb") else said(fit(D, **how) if D.sipp.any() else without_sipp(T, **how), X, D.out)
    os.makedirs(RUNS, exist_ok=True)
    for p in todo:
        w = C.part[te] == p
        np.savez_compressed(f"{RUNS}/{T}_{way}{tag}_{p}.npz", te=te[w], **{f"m|{k}": v[w] for k, v in M.items()}, **{f"q|{k}": v[w] for k, v in Q.items()})
    print("done", T, way + tag, *todo, "taught by", len(D.X), "rows,", int(D.sipp.sum()), "of SIPP; forecast", len(te), f"{time.time() - t0:.0f}s", flush=True)


def gather(way, Ts, parts=range(K)):
    got = {}
    for T in Ts:
        for p in parts:
            f = f"{RUNS}/{T}_{way}_{p}.npz"
            if os.path.exists(f):
                z = np.load(f)
                for q in z.files:
                    got.setdefault(q, []).append(z[q])
    if not got:
        return None
    got = {q: np.concatenate(v) for q, v in got.items()}
    s = np.argsort(got["te"])
    return {q: v[s] for q, v in got.items()}


def board(file, ways, Ts=(2018, 2021), ages=AGES):
    """Every way against "same as today" and against the first one named; odds and ranges beside it."""
    C, first, out = now(), None, {}
    for way in ways:
        G = gather(way, Ts)
        if G is None:
            continue
        at = G["te"]
        young = (C.age[at] >= ages[0]) & (C.age[at] < ages[1])
        y = {k: C.Y[k][at].astype(float) for k in TEN + ALSO if k in C.Y}
        E = {k: (G[f"m|{k}"] - y[k]) ** 2 for k in y if f"m|{k}" in G}
        row = dict(people=int(len(np.unique(C.pid[at[young]]))))
        both = lambda base, other=None: compare([dict(name=k, fam=C.fam[at][ok], model=E[k][ok], base=base[k][ok]) for k in TEN if k in E and k in base for ok in [young & ~np.isnan(E[k] + base[k])] if ok.sum() >= 300], draws=500)
        row["against_today"] = both({k: (C.today[k][at] - y[k]) ** 2 for k in y})
        if first is None:
            first = (way, at, E)
        else:
            i = np.minimum(np.searchsorted(first[1], at), len(first[1]) - 1)
            assert (first[1][i] == at).all(), "the ways forecast different rows"
            row[f"against_{first[0]}"] = both({k: v[i] for k, v in first[2].items()})
        row["chances"] = {k: [round(100 * float(G[f"m|{k}"][ok].mean()), 1), round(100 * float(y[k][ok].mean()), 1)] for k in y if f"m|{k}" in G and f"q|{k}" not in G and k not in KIND for ok in [young & ~np.isnan(y[k])] if ok.sum() >= 300}
        gaps = [abs(a - b) for k, (a, b) in row["chances"].items() if k in TEN]
        row["average_gap"] = round(float(np.mean(gaps)), 2) if gaps else None
        q = {k: held(y[k][ok], G[f"q|{k}"][ok, 1], G[f"q|{k}"][ok, 9]) for k in ("pay", "hours", "income") if f"q|{k}" in G for ok in [young & ~np.isnan(y[k])]}
        if q:
            row["ranges"] = {**{k: round(100 * float(v.mean()), 1) for k, v in q.items()}, "all": round(100 * float(np.concatenate(list(q.values())).mean()), 1)}
        row["amounts_off_pct"] = {k: round(100 * float(np.expm1(np.mean(G[f"m|{k}"][ok] - y[k][ok]))), 1) for k in ("pay", "income") if f"m|{k}" in G for ok in [young & ~np.isnan(y[k])]}
        out[way] = row
        line = lambda c: f"{c['pooled']['less_error_pct']:+.2f}% ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f})"
        print(f"{way:22s} people {row['people']} | against today {line(row['against_today'])}", "".join(f"| {k.replace('_', ' ')} {line(v)}" for k, v in row.items() if k.startswith("against_") and k != "against_today"),
              "| odds off", row["average_gap"], "| ranges", row.get("ranges"), "| amounts off", row["amounts_off_pct"])
        print(" " * 23 + " ".join(f"{k} {a:.0f}/{b:.0f}" for k, (a, b) in row["chances"].items()))
    json.dump(dict(about="PRACTICE on open people of SIPP: the fourth interview forecast from the first, as of the years " + ", ".join(map(str, Ts)) + ". Written by lives/today.py. Group figures only.", ways=out), open(file, "w"), indent=1)


# ---- the exam: the sealed people of SIPP, for the keeper
class Locked:
    """The locked file, column by column, in the way sipp.File reads the open one (both have the same columns). Nothing readable is written but the rows
    of the exam."""
    def __init__(self, path, key, like=f"{OPEN}/sipp_open.parquet"):
        import types
        import pyarrow.parquet as pq
        from .official_sipp import unlock
        self.read = lambda columns, use_threads=False: unlock(path, key, columns, table=True)
        self.schema_arrow = types.SimpleNamespace(names=pq.read_schema(like).names)


def by_page(model, B, te, gap=None):
    """What the page's own code says about these rows, from a finished model file, in the bench's outcomes and scales. gap: the years ahead of each row."""
    from .look import page
    ids = {x["id"] for x in json.load(open(model))["x"]}
    form, out = [f for f in R.YOUNG if f["id"] in ids], R.OUT
    X = tables(B, te, form, out)[0]
    if gap is not None:
        X[:, [f["id"] for f in form].index("gap")] = gap
    told, M, Q = page(model, form, X, B.keep), {}, {}
    for y in out:
        if y["kind"] == "odds":
            p = np.array([r["odds"][y["id"]] for r in told])
            M[y["y"]] = (1 - p if y.get("flip") else p) * (np.array([r["odds"]["partner"] for r in told]) if y.get("given") == "partner" else 1)
        else:
            q = np.array([r["spans"][y["id"]] for r in told], float)
            Q[y["y"]] = np.log(np.maximum(q, 1e-9)) if y.get("f") == "log" else np.log(np.maximum(q, 0) + 2000) if y.get("f") == "shift" else q
            M[y["y"]] = R.mean_of(Q[y["y"]])
    return M, Q


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    if what == "build":
        build()
    elif what == "tune":
        tune(more)
    elif what == "practice":
        practice(int(more[0]), more[1], *(int(p) for p in more[2:3]))
    elif what == "board":
        board(more[0], more[1:] or list(WAYS))
