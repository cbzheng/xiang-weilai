"""The third round: young adults of today, from the Census Bureau's SIPP (PROTOCOL.md, items 80 and after).

    python -m lives.today build                          the rows of the open people of SIPP, in a bench of their own
    python -m lives.today tune <outcome> ...             40 settings of XGBoost for each outcome, on the rows of the way `learns` as of 2021
    python -m lives.today practice <T> <way> [part]      fit as of year T without a third of the open sample units, forecast those people's fourth interview
    python -m lives.today board <file> [way ...]         every way tried in practice, side by side
    python -m lives.today rivals                         the XGBoosts of the exam, on every open row
    python -m lives.today new <file.json>                the version that also learned from SIPP, as the page's file; the exam is in open_today.py
    python -m lives.today who                            how many people of SIPP it learned from

way   stands   the recipe of the model on the page, fitted on the older surveys alone, as of T
      learns   the same recipe, fitted on the older surveys and on SIPP together
      alone    the same on SIPP alone, to see what the older surveys add
      xgb      XGBoost with the same answers on the rows of `learns`; xgbold on the rows of `stands`; xgbalone on those of `alone`

SIPP interviews people four times, a year apart, so what is judged is the fourth interview as seen from the first: three years. The older surveys teach
what happens in four to six years. Each survey keeps its own yearly levels (SIPP's years are counted as year + 100), so that a question that is asked
differently, or a sample that is drawn differently, is not taken for how life goes. The forecasts then take the average of SIPP's last ten years as normal.
"""
from __future__ import annotations
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.optimize import least_squares
from . import bench, run_small as R, small as S
from .model import folds
from .score import compare, held
from .where import DATA, HOME, OPEN

OLD = os.environ.get("LIFE_OLD", f"{DATA}/bench3o")                      # open people of the three older surveys, the children's interviews up to 2020 included
NOW = os.environ.get("LIFE_NOW", f"{DATA}/bench4")                       # open people of SIPP
RUNS = f"{NOW}/runs"
AGES, GROUPS = (16, 36), ((16, 25, "16-24"), (25, 36, "25-35"))
TEN = ["work", "moreschool", "student", "married", "partner", "newchild", "owner", "poorhealth", "pay", "income"]        # what counts, as in item 61
ALSO = ["athome", "hours"]                                               # on the page as well; reported beside them
AWAY, K = 100, 3                                                         # SIPP's years stand apart; open units are split in three for practice
WAYS = {"stands": (1, 0), "learns": (1, 1), "alone": (0, 1), "xgbold": (1, 0), "xgb": (1, 1), "xgbalone": (0, 1)}            # which surveys teach: older, SIPP


def build(folder=OPEN, keep=NOW, opening=False):
    from . import cps, movers as M, sipp
    people, waves = sipp.load(folder)
    bench.build(people, waves, [c for c in waves if c.startswith(("x_", "own_"))], keep=keep)
    people[["pid", "weight4", "abroad"]].to_parquet(f"{keep}/people.parquet", index=False)          # for reports, never an input
    field = sipp.fieldwork(folder)
    first = field[field.wave == 1].set_index("pid").year
    w = M.weights(people, waves, field, {int(y) + 3: cps.march(int(y) + 3, opening=opening) for y in np.unique(first)})
    (w / w.groupby(first.reindex(w.index).to_numpy()).transform("mean")).rename("weight").reset_index().to_parquet(f"{keep}/pair_weight.parquet", index=False)


def now(keep=NOW):
    """SIPP's bench. judged: the first interview with the fourth. part: a third of the sample units each, for practice."""
    C = bench.load(keep)
    C.is_sipp, C.rounds, C.pair_weight = True, C.yb - C.ya, None
    if os.path.exists(f"{keep}/pair_weight.parquet"):
        import pandas as pd
        C.pair_weight = pd.read_parquet(f"{keep}/pair_weight.parquet").set_index("pid").weight
    C.judged = (C.o["seen"].to_numpy()[C.a] == 0) & (C.rounds == 3)
    C.part = folds(C.o["fam"].to_numpy(), K, seed=80)[C.a]
    # Where the level at the later interview leaves the years open, but an interview in between had already shown one more: that year is certain.
    y, known = C.Y["moreschool"], C.o["school_last"].to_numpy(float)
    C.Y["moreschool"] = np.where(np.isnan(y) & (known[C.b] - known[C.a] >= 1), 1, y).astype(y.dtype)
    return C


# The form with one more line that nobody fills in: whether an answer was given to SIPP. Tried as an input and not taken up (PROTOCOL.md, item 86): SIPP teaches
# only one to three years ahead, and the page speaks of five. XGBoost is still told. The columns of the exam's answers are these.
TOLD = [*R.FORM[:-1], dict(id="sipp", col="sipp", flag=False), R.FORM[-1]]
MOVED = (2., 1.4, 2.)      # left home, lost the partner, found one: what such people count in pairs that movers.py gives no weight of their own


def movers(C, at):
    """What a pair of SIPP interviews counts, to make up for people who moved and were lost: the first with the fourth interview of people of 16 to 35 by
    movers.weights(), so that together they stand for the country; the others by three factors. On average 1 in each panel."""
    then, later = (lambda k: C.o[k + "_last"].to_numpy(float)[C.a[at]]), (lambda k: C.o[k].to_numpy(float)[C.b[at]])
    w = np.select([(then("athome") == 1) & (later("athome") == 0), (then("partner") == 1) & (later("partner") == 0), (then("partner") == 0) & (later("partner") == 1)], MOVED, 1.)
    if C.pair_weight is not None:
        own = np.where(C.judged[at], C.pair_weight.reindex(C.pid[at]).to_numpy(float), np.nan)
        w = np.where(np.isnan(own), w, own)
    return w


def tables(B, rows, form, out):
    """As run_small.tables, blank where a survey never asked."""
    a, X, Y = B.a[rows], np.full((len(rows), len(form)), np.nan), np.full((len(rows), len(out)), np.nan)
    for j, f in enumerate(form):
        if f["id"] == "sipp":
            X[:, j] = float(getattr(B, "is_sipp", False))
        elif f["col"] is None or f["col"] in B.o:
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
    """Everything a fit needs as of year T: rows of the older surveys and of SIPP under one another. shut: SIPP rows whose people may not teach. count: what a
    row of SIPP counts beside one of the older surveys; moved: whether people the survey tends to lose count more."""
    def __init__(self, T, older, sipp, shut=None, form=None, out=None, count=1., moved=True):
        self.T, self.form, self.out = T, form or R.FORM, out or R.OUT
        got = []
        if older:
            N = bench.load(OLD)
            N.sure_of_school()
            r = N.rows(T, extra=120000, panel=False)[0]
            got.append((*tables(N, r, self.form, self.out), N.fam[r], N.yb[r], N.yb[r], N.five[r], R.weigh(N, r, T), np.zeros(len(r), bool), N.age[r], np.ones(len(r))))
        if sipp:
            C = now()
            r = np.where((C.yb <= T) & ~C.ask & (C.age >= 15.5) & (C.age < 56) & (True if shut is None else ~shut(C)))[0]
            w = count * np.where(C.rounds[r] == 3, 1., .5) * .5 ** ((T - C.yb[r]) / 12.) * (movers(C, r) if moved else 1.)
            got.append((*tables(C, r, self.form, self.out), C.fam[r], C.yb[r] + AWAY, C.yb[r], C.judged[r], w, np.ones(len(r), bool), C.age[r], movers(C, r) if moved else np.ones(len(r))))
        X, Y, self.fam, self.code, self.year, self.main, w, self.sipp, self.age, self.moved = zip(*got)
        self.X, self.Y, self.w = np.concatenate(X), np.concatenate(Y), np.concatenate(w).astype(np.float32)
        for k in ("fam", "code", "year", "main", "sipp", "age", "moved"):
            setattr(self, k, np.concatenate(getattr(self, k)))


def fit(D, k=5, epochs=9, threads=1, width=(128, 96), level=None, share=0., seeds=2, drop=.08):
    """The recipe of the model on the page. With SIPP in it, chances and ranges are lined up with SIPP's own answers of the last ten years, on families left
    out of the fit, for every outcome that SIPP asks. share: how much the larger trees count, if they are to be a third member."""
    ys = [{q: v for q, v in y.items() if q in ("id", "kind", "f")} for y in D.out]
    level = {q: v for q, v in (R.FOR_PAGE["level"] if level is None else level).items() if q != "happy" or not D.sipp.any()}
    m, oof = S.fit(D.X, D.Y, [{q: v for q, v in f.items() if q != "col"} for f in D.form], ys, folds(D.fam, k, 5), k=k, width=width, epochs=epochs, weight=D.w, threads=threads, year=D.code,
                   cycle=10, trees=True, level=level)
    for y in m["ys"]:
        if y["id"] in level:
            c = slice(y["at"], y["at"] + (1 if y["kind"] == "odds" else 11))
            oof[:, c] += m["moved"][:, c]
    late = D.main & (D.year > D.T - 10)
    if share:
        m["larger"], left = larger(D, m["ys"], seeds, drop=drop)
        m["share"] = share
        late &= ~np.isnan(left).any(1)                                    # lined up on the families that taught neither
        oof[late] = S.join([oof[late]], m["ys"], left[late], share)[0]
    for rows in (late & ~D.sipp, late & D.sipp):                          # SIPP last, so that its word stands where it has one
        use = [j for j in range(len(ys)) if (~np.isnan(D.Y[rows, j])).sum() >= 1000]
        if use:
            S.calibrate(dict(ys=[m["ys"][j] for j in use]), oof[rows], D.Y[rows][:, use], D.moved[rows] if D.sipp[rows].all() else None)
    return m


def said(m, X, out, outs=None):
    """Expected values and ranges in the bench's outcomes and scales, as run_small.forecast. outs: what S.raw(m, X) gave before."""
    outs = S.raw(m, X) if outs is None else outs
    got, M, Q = {y["id"]: S.read(m, outs, y, X[:, 0], gap=X[:, [s["id"] for s in m["spec"]].index("gap")]) for y in m["ys"]}, {}, {}
    for y in out:
        v = got[y["id"]]
        if y["kind"] == "odds":
            M[y["y"]] = (1 - v if y.get("flip") else v) * (got["partner"] if y.get("given") == "partner" else 1)
        else:
            M[y["y"]], Q[y["y"]] = R.mean_of(v), v
    return M, Q


# ---- XGBoost with the same answers
KIND = {"pay": "amount", "income": "amount", "hours": "amount"}
ENOUGH = 300                                                             # the number of trees is chosen on this many pairs of interviews or more


def answers(D, X=None):
    """The answers as typed, amounts in logs, and which survey they come from."""
    X, late = (D.X, D.sipp) if X is None else (X, np.ones(len(X), bool))
    Z = [S.scaled(X[:, j], f) for j, f in enumerate(D.form) if f["id"] != "sipp"]
    return np.stack([*Z, late.astype(float)], 1).astype(np.float32)


def target(D, k, Y=None):
    j = next(j for j, y in enumerate(D.out) if y["y"] == k)
    v = (D.Y if Y is None else Y)[:, j]
    return 1 - v if D.out[j].get("flip") else v


def boosted(D, new=None, ks=TEN, folder="xgbtoday", seeds=1, keep=None):
    """One tuned fit for each outcome. The number of trees is chosen on a quarter of the families, judged where the forecasts will be judged:
    SIPP's first and fourth interviews if SIPP teaches, otherwise five-year pairs of recent years. keep: a folder for the fits."""
    import xgboost as xgb
    from .xgb import _booster
    out, Z, N = {}, answers(D), None if new is None else answers(D, new)
    hold = folds(D.fam, 4, 3) == 0
    for k in ks:
        y = target(D, k) if k != "married" else None
        if k == "married":                                                # the page forecasts it among those with a partner; XGBoost forecasts it for everyone
            p, w = target(D, "partner"), target(D, "married")
            y = np.where(p == 0, 0., w)
        s = json.load(open(f"{NOW}/{folder}/{k}.json"))["best"]
        ok = ~np.isnan(y)
        v = ok & hold & D.main & (D.sipp if D.sipp.any() else D.year > D.year[ok].max() - 4)
        assert v.sum() >= ENOUGH, f"only {v.sum()} people to choose the number of trees for {k}"
        p, best = {**_booster(s, KIND.get(k, "chance")), "nthread": 1}, None
        for rows in ("main", "all"):
            q = ok & ~hold & (D.main | (rows == "all"))
            d = xgb.QuantileDMatrix(Z[q], y[q], weight=D.w[q], max_bin=p["max_bin"], nthread=1)
            e = xgb.QuantileDMatrix(Z[v], y[v], weight=D.moved[v], max_bin=p["max_bin"], nthread=1, ref=d)      # people SIPP tends to lose count more here too
            b = xgb.train(p, d, 1200, evals=[(e, "v")], early_stopping_rounds=30, verbose_eval=False)
            if best is None or b.best_score < best[0]:
                best = (b.best_score, rows, max(20, b.best_iteration + 1))
        q = ok & (D.main | (best[1] == "all"))
        d = xgb.QuantileDMatrix(Z[q], y[q], weight=D.w[q], max_bin=p["max_bin"], nthread=1)
        made = [xgb.train({**p, "seed": p["seed"] + i}, d, best[2]) for i in range(seeds)]
        if keep:
            os.makedirs(keep, exist_ok=True)
            for i, b in enumerate(made):
                b.save_model(f"{keep}/{k}_{i}.json")
        if new is not None:
            out[k] = np.mean([b.inplace_predict(N) for b in made], 0)
    return out


def as_it_comes(D, keep):
    """XGBoost with none of its settings touched, 100 trees, every row counting the same: what somebody gets who does not tune. Shown, decides nothing."""
    import xgboost as xgb
    Z = answers(D)
    os.makedirs(keep, exist_ok=True)
    for k in TEN:
        y = target(D, k) if k != "married" else np.where(target(D, "partner") == 0, 0., target(D, "married"))
        ok = ~np.isnan(y)
        xgb.train(dict(objective="reg:squarederror" if k in KIND else "binary:logistic", nthread=1), xgb.DMatrix(Z[ok], y[ok], nthread=1), 100).save_model(f"{keep}/{k}_0.json")


def rivals(T=2024, seeds=6, ways=("xgbold", "xgb", "xgbplain")):
    """XGBoost on every open row, for the exam: fitted and kept before anything is opened. Fit 0 is the opponent, the average of all six is shown beside it."""
    for way in ways:
        t0, D = time.time(), Rows(T, *WAYS.get(way, (1, 1)))
        if way == "xgbplain":
            as_it_comes(D, f"{NOW}/rivals/{way}")
        else:
            boosted(D, seeds=seeds, keep=f"{NOW}/rivals/{way}")
        print("kept", way, "taught by", len(D.X), "rows,", int(D.sipp.sum()), "of SIPP", f"{time.time() - t0:.0f}s", flush=True)


def rival(way, X, seeds=1, form=TOLD):
    """What the kept fits say. X: answers in the columns of `form`."""
    import xgboost as xgb
    assert X.shape[1] == len(form), "these answers belong to another form"
    N, out = answers(type("F", (), dict(form=form)), X), {}
    for k in TEN:
        out[k] = np.mean([xgb.Booster(model_file=f"{NOW}/rivals/{way}/{k}_{i}.json").inplace_predict(N) for i in range(seeds)], 0)
    return out


# ---- a third member for the page: larger trees, taught by all surveys together
LARGE = dict(learning_rate=.05, min_data_in_leaf=120, feature_fraction=.6, bagging_fraction=.75, bagging_freq=1, lambda_l2=10., max_bin=127, verbosity=-1, num_threads=1, force_col_wise=True)
LEAVES = (31, 15, 63, 31)                                                 # one kind after another: trees that differ add more to each other


def larger(D, ys, seeds=2, most=900, drop=.08, **more):
    """For each outcome of the page boosted trees in the page's own shape, several times as large as the small ones (small.grow) and like them taught with answers
    hidden at random, or a question that somebody leaves out would send them anywhere. Their number is chosen on a quarter of the families, on SIPP's first and
    fourth interviews. On the scale of the networks: logits, and amounts as standardised in `ys`. Returns the trees, and for that quarter what trees say that were
    not taught by it (else NaN)."""
    import lightgbm as lgb
    out, hold, how, left = [], folds(D.fam, 4, 3) == 0, dict(LARGE, **more), np.full((len(D.X), len(ys)), np.nan)
    form = dict(max_bin=how["max_bin"], verbosity=-1)
    for j, y in enumerate(ys):
        odds = y["kind"] == "odds"
        t = D.Y[:, j] if odds else (D.Y[:, j] - y["m"]) / y["s"]
        ok = ~np.isnan(t)
        judged, a = ok & hold & D.main & (D.sipp if (ok & D.sipp & D.main).sum() > 3000 else D.year > D.year[ok].max() - 6), ok & ~hold
        assert judged.sum() >= ENOUGH, f"only {judged.sum()} people to choose the number of trees for {y['id']}"
        made = []
        for i in range(seeds):
            obj = dict(how, num_leaves=LEAVES[i % len(LEAVES)], objective="binary" if odds else "regression", metric="binary_logloss" if odds else "l2", seed=i, bagging_seed=i, feature_fraction_seed=i)
            Z = S.hidden(D.X, D.form, np.random.default_rng(1000 * j + i), drop) if drop else D.X
            d = lgb.Dataset(Z[a], t[a], weight=D.w[a], params=form)
            b = lgb.train(obj, d, most, valid_sets=[lgb.Dataset(D.X[judged], t[judged], weight=D.moved[judged], reference=d)], callbacks=[lgb.early_stopping(40, verbose=False)])
            left[hold, j] = np.nan_to_num(left[hold, j]) + b.predict(D.X[hold], raw_score=True) / seeds
            b = lgb.train(obj, lgb.Dataset(Z[ok], t[ok], weight=D.w[ok], params=form), max(30, int(b.best_iteration * 1.1)))
            made.append(dict(base=0., trees=S.flat(b)))                   # lightgbm puts the starting value into the first tree
        out.append(made)
    return out, left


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


# ---- fresh samples: people a panel met for the first time, among whom nobody can have dropped out (PROTOCOL.md, item 83)
SEVEN = ["work", "student", "partner", "married", "newchild", "owner", "athome"]                    # what the CPS can judge
STATES = ["work", "student", "partner", "married", "newchild", "owner", "athome", "poorhealth"]      # what a first interview tells; more schooling it does not
FRESH = f"{DATA}/open/sipp_fresh_open.parquet"


def first_met(*sources):
    """First interviews: what was said then, the weight in the country, birth year. sources: folders or files as sipp.load() takes them."""
    import pandas as pd
    from . import sipp
    out = []
    for s in sources:
        people, waves = sipp.load(s)
        f = sipp.fieldwork(s)
        f = f[(f.wave == 1) & f.how.isin([1, 2])][["pid", "year", "weight", "arrived"]]
        out.append(waves.merge(f, on=["pid", "year"]).merge(people[["pid", "fam", "woman", "born", "abroad"]], on="pid"))
    w = pd.concat(out, ignore_index=True)
    w["poorhealth"] = np.where(w.health.isna(), np.nan, w.health <= 2)
    return w[w.weight > 0].reset_index(drop=True)


def form_of(w, form, gap):
    """The answers of first interviews as the form takes them. Two years before nothing is known, and nobody was asked for a forecast."""
    X = np.full((len(w), len(form)), np.nan)
    for j, f in enumerate(form):
        c = None if f["col"] is None else f["col"].removesuffix("_last")
        c = "pay_form" if c == "pay" and "pay_form" in w else c
        X[:, j] = gap if c is None else 1. if c == "sipp" else w[c].to_numpy(float) if c in w else np.nan
    return X


def form_in(m):
    """The form a model was fitted with."""
    ids = [s["id"] for s in m["spec"]]
    return [next(f for f in TOLD if f["id"] == i) for i in ids]


FOUND = .91              # of the women who had a child within four to six years, the CPS finds it with this share (against SIPP's birth years; standard error .013)


def marches(*years, opening=False):
    """People of 15 to 45 in the March CPS of these years (cps.py). Hourly pay is asked of a sixth of them; for the others last year's wages by the hour stand in
    as an input (`pay_form`), never as an outcome."""
    import pandas as pd
    from . import cps
    w = pd.concat([cps.march(y, opening=opening) for y in years], ignore_index=True)
    w["poorhealth"] = np.where(w.health.isna(), np.nan, w.health <= 2)
    w["pay_form"] = np.where(w.work == 1, w.pay.fillna(w.pay_year), np.nan)
    return w


class Pair:
    """People of 16 to 35 whom a survey met in year `a`, and people of the same birth years whom it met in year `b`; those who came to the country in between are
    left out. judge: "cps" or "sipp". The CPS can say how many women had a child (it misses a few of them, FOUND), and who lives with a parent only from 22 on,
    because it counts students in dormitories at home. It cannot say how people rate their own health: its answers are better than SIPP's whoever gives them.
    There SIPP is the judge, with those who answered for themselves."""
    def __init__(self, w, a, b, judge="sipp", most=None):
        """most: so many of the earlier people, drawn at random, are enough for an average."""
        self.a, self.b, self.gap, self.judge = a, b, b - a, judge
        young = lambda q: (q >= AGES[0]) & (q < AGES[1])
        self.base = w[(w.year == a) & young(w.age)]
        if most and len(self.base) > most:
            self.base = self.base.sample(most, random_state=a)
        self.base = self.base.reset_index(drop=True)
        late = w[(w.year == b) & young(w.age - self.gap)]
        self.late = late[~((late.abroad == 1) & (late.arrived > a))].reset_index(drop=True)

    def happened(self, k):
        w = self.late
        if k == "newchild":                                               # the youngest was born within these years
            return np.where(w.kids.isna(), np.nan, (w.kids > 0) & (w.youngest < self.gap)).astype(float)
        return w[k].to_numpy(float)

    def counts(self, w, k, late):
        """Whom an outcome can be judged on."""
        if self.judge == "cps" and k == "newchild":
            return w.woman.to_numpy() == 1
        if self.judge == "cps" and k == "athome":
            return w.age.to_numpy() + (0 if late else self.gap) >= 22
        if k == "poorhealth":
            return np.zeros(len(w), bool) if self.judge == "cps" else (w.event_proxy.to_numpy() == 0) if late else np.ones(len(w), bool)
        return np.ones(len(w), bool)

    def bands(self, w, late, cut=(16, 21, 26, 31, 36)):
        return np.digitize(w.age - (self.gap if late else 0), cut[1:-1])

    def share(self, k, band=None):
        """What happened, on average for the country, and how sure that is (standard error over households)."""
        y, w = self.happened(k), self.late.weight.to_numpy(float)
        ok = ~np.isnan(y) & self.counts(self.late, k, True) & (True if band is None else self.bands(self.late, True) == band)
        if ok.sum() < 60:
            return np.nan, np.nan
        m = np.average(y[ok], weights=w[ok])
        r = np.bincount(np.unique(self.late.fam[ok], return_inverse=True)[1], w[ok] * (y[ok] - m))
        found = FOUND if self.judge == "cps" and k == "newchild" else 1.
        return float(m) / found, float(np.sqrt((r ** 2).sum()) / w[ok].sum()) / found


def line_up(m, out, pairs, ks=STATES, hold=.35, outs=None):
    """Moves the chances of a fitted model so that on average they fit the fresh samples: for each outcome one shift on the logit scale, one more for each ten
    years of age, and one for each year that the forecast looks further ahead than five, all held back by `hold`. Whether someone is married is moved among
    those with a partner. Writes `b`, `by_age` and `by_gap` into m["ys"]. outs: what S.raw() says about each pair's earlier people, if it is known already."""
    of = {y["y"]: next(q for q in m["ys"] if q["id"] == y["id"]) for y in out}
    flip = {y["y"]: y.get("flip", False) for y in out}
    outs = outs or [S.raw(m, form_of(p.base, form_in(m), float(p.gap))) for p in pairs]
    for k in [q for q in ("partner", "work", "student", "newchild", "owner", "athome", "poorhealth", "married") if q in ks]:
        y, seen, want = of[k], [], []
        for p, o in zip(pairs, outs):
            age = p.base.age.to_numpy(float)
            z = np.log((c := np.clip(S.read(m, o, y, age, gap=p.gap), 1e-6, 1 - 1e-6)) / (1 - c))
            with_ = S.read(m, o, of["partner"], age, gap=p.gap) if k == "married" else 1.
            for b in range(4):
                r = (p.bands(p.base, False) == b) & p.counts(p.base, k, False)
                m_, se = p.share(k, b)
                if np.isnan(m_) or not r.any():
                    continue
                seen.append((z[r], (with_[r] if k == "married" else np.ones(r.sum())), p.base.weight.to_numpy(float)[r], (p.base.age.to_numpy()[r] - 26) / 10, p.gap - 5))
                want.append((1 - m_ if flip[k] else m_, np.hypot(se, .01)))
        miss = lambda d: np.array([(np.average(f / (1 + np.exp(-(z + d[0] + d[1] * a + d[2] * more))), weights=w) - v) / se for (z, f, w, a, more), (v, se) in zip(seen, want)]
                                  + [d[0] / hold, d[1] / hold, d[2] / (hold / 3)])
        d = least_squares(miss, [0., 0., 0.], bounds=(-5, 5)).x
        y["b"], y["by_age"], y["by_gap"] = y.get("b", 0.) + d[0], y.get("by_age", 0.) + d[1], y.get("by_gap", 0.) + d[2]
    return m


AMOUNTS = {"pay": lambda v: np.log(np.maximum(v, 1.)), "income": lambda v: np.log(np.maximum(v, 0.) + 2000), "hours": lambda v: v}


def middles(p, k, q, chance, us=(.1, .5, .9)):
    """Low, middle and high amount of the people of a pair by band of age: as forecast for all of them together, and as it was. q: quantiles by person;
    chance: of being in work, for pay and hours."""
    grid, out = np.linspace(.005, .995, 100), []
    v = np.stack([np.interp(grid, S.LEVELS, r, left=np.nan, right=np.nan) for r in q]) if len(q) else np.zeros((0, 100))
    lo, hi = grid < S.LEVELS[0], grid > S.LEVELS[-1]                      # beyond the outer quantiles: straight on
    v[:, lo] = q[:, :1] - (q[:, 1:2] - q[:, :1]) * (S.LEVELS[0] - grid[lo]) / .05
    v[:, hi] = q[:, -1:] + (q[:, -1:] - q[:, -2:-1]) * (grid[hi] - S.LEVELS[-1]) / .05
    of_pay = "weight_pay" if k == "pay" and "weight_pay" in p.late else "weight"
    w0, y = p.base.weight.to_numpy(float) * chance, AMOUNTS[k](p.late[k].to_numpy(float))
    ok = ~np.isnan(y) & ((p.late.work.to_numpy(float) == 1) if k != "income" else True)
    for b in range(4):
        r, s = p.bands(p.base, False) == b, ok & (p.bands(p.late, True) == b)
        out.append([[S.share(v[r].ravel(), u, np.repeat(w0[r], 100)) for u in us], [S.share(y[s], u, p.late[of_pay].to_numpy(float)[s]) for u in us], int(s.sum())])
    return out


def line_up_amounts(m, out, pairs, ks=("pay", "income", "hours"), hold=.2, outs=None):
    """Moves pay, hours and income so that the middle of all forecasts is the middle of the fresh sample, with one more shift by age. The width stays."""
    of = {y["y"]: next(q for q in m["ys"] if q["id"] == y["id"]) for y in out}
    outs = outs or [S.raw(m, form_of(p.base, form_in(m), float(p.gap))) for p in pairs]
    for k, unit in ((k, 40. if k == "hours" else 1.) for k in ks):          # shifts in logs; hours in shares of a full week
        A, b = [[1 / hold, 0.], [0., 1 / hold]], [0., 0.]
        for p, o in zip(pairs, outs):
            age = p.base.age.to_numpy(float)
            q, c = S.read(m, o, of[k], age, gap=p.gap), S.read(m, o, of["work"], age, gap=p.gap) if k != "income" else 1.
            for tens, (f, y, n) in zip((-.75, -.25, .25, .75), middles(p, k, q, c, (.5,))):      # the middles of the bands of age, as small.tens()
                se = np.hypot(1.25 / np.sqrt(max(n, 1)), .02)             # roughly
                A.append([1 / se, tens / se])
                b.append((y[0] - f[0]) / unit / se)
        d = unit * np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
        of[k]["move"], of[k]["by_age"] = of[k].get("move", 0.) + d[0], of[k].get("by_age", 0.) + d[1]
    return m


WIDER = {"income": 1.1}      # as fitted, 80% ranges of family income held 77% of the time in years after the fit: these years moved more than people differ


def settle(m, T, table, years=3, hold=.35, most=12000, first=2014, wider=WIDER):
    """Makes a fitted model ready for the years to come. The levels of the chances the CPS can judge, and of hourly pay, are set by its Marches of the last
    `years` years known by T: the chances from three to six years before, so that they are right on average at each distance, pay from four to six. Income stays
    as SIPP and the older surveys tell it, because the CPS adds up many questions and comes out higher than what people say when they are asked for one sum;
    health too, see Pair. Ranges of WIDER are widened. Everything else stays as fitted. Once for each fit."""
    P = [Pair(table, b - g, b, "cps", most) for b in range(T - years + 1, T + 1) for g in (3, 4, 5, 6) if b - g >= first]
    outs = [S.raw(m, form_of(p.base, form_in(m), float(p.gap))) for p in P]
    line_up(m, R.OUT, P, SEVEN, hold, outs)
    far = [k for k, p in enumerate(P) if p.gap >= 4]
    line_up_amounts(m, R.OUT, [P[k] for k in far], ("pay",), outs=[outs[k] for k in far])
    for y in m["ys"]:
        if y["id"] in wider:
            y["stretch"] = [v * wider[y["id"]] for v in y["stretch"]]
    return m


def overall(m, table, years, form, least=300):
    """What the model says of everybody of an age: its averages over the people the CPS met in these years, five years ahead. For "people that age overall"."""
    w, out = table[table.year.isin(years)], {y["id"]: {} for y in R.OUT}
    X = form_of(w, form, 5.)
    outs, age, kg = S.raw(m, X), w.age.to_numpy(float), w.weight.to_numpy(float)
    says = {y["id"]: S.read(m, outs, y, age) for y in m["ys"]}
    for y in m["ys"]:
        for a in range(*AGES):
            r = np.abs(age - a - .5) <= 1.5
            if r.sum() < least:
                continue
            u = kg[r] * (says[next(o for o in R.OUT if o["id"] == y["id"])["given"]][r] if "given" in next(o for o in R.OUT if o["id"] == y["id"]) else 1.)
            v = says[y["id"]][r]
            if y["kind"] == "odds":
                out[y["id"]][str(a)] = round(float(np.average(v, weights=u)), 3)
            else:                                                        # all their ranges together
                at = [S.share(v.ravel(), q, (u[:, None] * np.array([.075, .075, .1, .1, .1, .1, .1, .1, .1, .075, .075])).ravel()) for q in (.1, .5, .9)]
                out[y["id"]][str(a)] = R.shown(y, R.back(y, np.array(at)))
    return out


def release(m, file, table, years, page=None):
    """Writes a fitted and settled model as the page's file. Wording from page/words.json; how outcomes move together, how people who gave a guess fared, and the
    averages from 36 on stay those of the file now on the page, which come from the older surveys."""
    page = page or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "page")
    old, words = json.load(open(f"{page}/model.json")), json.load(open(f"{page}/words.json"))
    assert old["link"]["order"] == [y["id"] for y in m["ys"]], "other outcomes than those of the page"
    mine = overall(m, table, years, form_in(m))
    for y in mine:
        mine[y] = {**mine[y], **{a: v for a, v in old["overall"][y].items() if int(a) >= AGES[1]}}
    m = dict(m, ys=[{**y, **{k: o[k] for k in ("given", "lo", "hi") if k in o}, **words["outcomes"][y["id"]]} for y, o in zip(m["ys"], R.OUT)])
    fixed = {"gap": 5, "sipp": 1} if any(s["id"] == "sipp" for s in m["spec"]) else {"gap": 5}
    S.export(m, file, {**words["meta"], "guesses": old["guesses"], "guess_until": old["guess_until"], "link": old["link"], "overall": mine, "derived": words["derived"], "fixed": fixed}, digits=3)


def new_model(file, T=2024, **how):
    """The version that also learned from SIPP, from every open row to the page's file. how: for a quick try."""
    t0, table = time.time(), marches(*range(2014, T + 1))
    D = Rows(T, 1, 1)
    print("taught by", len(D.X), "rows,", int(D.sipp.sum()), "of SIPP", f"{time.time() - t0:.0f}s", flush=True)
    m = fit(D, **dict(dict(k=10, share=.5, seeds=3), **how))
    keep(m, f"{NOW}/final/as_fitted.pkl")
    print("fitted", f"{time.time() - t0:.0f}s", flush=True)
    release(settle(m, T, table), file, table, range(T - 2, T + 1))
    keep(m, f"{NOW}/final/settled.pkl")
    print("written", file, f"{time.time() - t0:.0f}s", flush=True)


def who(T=2024):
    """Whom of SIPP the new version learned from, as run_small.py counts it for the older surveys."""
    C = now()
    r, pid = np.where((C.yb <= T) & ~C.ask & (C.age >= 15.5) & (C.age < 56))[0], C.o["pid"].to_numpy()
    first = dict(zip(pid[::-1], C.o["born"].to_numpy()[::-1]))
    y, c = np.unique(np.floor([first[p] for p in np.unique(C.pid[r])]), return_counts=True)
    age, start = C.o["age"].to_numpy(float), (C.o["seen"].to_numpy() == 0) & np.isin(pid, C.pid[r])
    return {"people": len(np.unique(C.pid[r])), "interviews": int(np.isin(pid, C.pid[r]).sum()), "last": int(C.yb[r].max()), "born": [int(y[c >= 10].min()), int(y[c >= 10].max())],
            "first met at 16 to 35": len(np.unique(pid[start & (age >= AGES[0]) & (age < AGES[1])]))}


BANDS = ("16-20", "21-25", "26-30", "31-35")


def averages(say, pairs, ks=STATES):
    """Average forecast against what happened to people of the same birth years, in percent. say(people, years ahead) -> {outcome: chances}."""
    out = {}
    for p in pairs:
        M, w, rows = say(p.base, p.gap), p.base.weight.to_numpy(float), {}
        for k in ks:
            c, (h, se) = p.counts(p.base, k, False), p.share(k)
            if np.isnan(h) or not c.any():
                continue
            row = dict(given=round(100 * float(np.average(M[k][c], weights=w[c])), 1), happened=round(100 * h, 1), se=round(100 * se, 1))
            if k != "newchild":
                v = p.base[k].to_numpy(float)
                row["before"] = round(100 * float(np.average(v[ok], weights=w[ok])), 1) if (ok := c & ~np.isnan(v)).any() else None
            for b, n in enumerate(BANDS):
                r, (h, _) = c & (p.bands(p.base, False) == b), p.share(k, b)
                if r.any() and not np.isnan(h):
                    row[n] = [round(100 * float(np.average(M[k][r], weights=w[r])), 1), round(100 * h, 1)]
            rows[k] = row
        off = lambda n: round(float(np.mean([abs(v[n][0] - v[n][1]) for v in rows.values() if n in v])), 2)
        out[f"{p.a} to {p.b}"] = dict(years=p.gap, people=[len(p.base), len(p.late)], outcomes=rows, average_gap=round(float(np.mean([abs(v["given"] - v["happened"]) for v in rows.values()])), 2),
                                      average_gap_by_age={n: off(n) for n in BANDS})
    return out


# ---- practice: open people only
def keep(m, file):
    """A fitted model without what only the fit needed."""
    import pickle
    os.makedirs(os.path.dirname(file), exist_ok=True)
    pickle.dump({k: m[k] for k in ("spec", "ys", "nets", "inputs", "trees", "larger", "share") if k in m}, open(file, "wb"))


def without_sipp(T, **how):
    """The recipe on the older surveys alone, as of T. Kept, because nothing about SIPP can change it."""
    import pickle
    f = f"{OLD}/fits/{T}_{'_'.join(f'{k}{v}' for k, v in sorted(how.items())) or 'as_is'}.pkl"
    if not os.path.exists(f):
        keep(fit(Rows(T, 1, 0), **how), f)
    return pickle.load(open(f, "rb"))


def practice(T, way, part=0, tag="", **how):
    """People of a third of the units, forecast from their first interview by a fit as of T that has none of their unit in it. Judged: fourth interviews
    after T. A way that learns nothing from SIPP needs one fit for all three thirds."""
    t0, C = time.time(), now()
    todo = [part] if WAYS[way][1] else list(range(K))
    rest = {q: how.pop(q) for q in ("count", "form", "moved") if q in how}
    D = Rows(T, *WAYS[way], shut=lambda B: np.isin(B.part, todo), **rest)
    te = np.where(C.judged & np.isin(C.part, todo) & (C.yb > T) & (C.ya <= T) & (C.age >= 16) & (C.age < 56))[0]
    X = tables(C, te, D.form, D.out)[0]
    os.makedirs(RUNS, exist_ok=True)
    if way.startswith("xgb"):
        M, Q = boosted(D, X, **how), {}
    else:
        m = fit(D, **how) if D.sipp.any() else without_sipp(T, **how)
        keep(m, f"{RUNS}/{T}_{way}{tag}_{todo[0]}.pkl")
        M, Q = said(m, X, D.out)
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


def board(file, ways, Ts=(2018, 2021), ages=AGES, moved=True):
    """Every way against "same as today" and against the first one named; odds and ranges beside it. moved: people SIPP tends to lose count more."""
    C, first, out = now(), None, {}
    for way in ways:
        G = gather(way, Ts)
        if G is None:
            continue
        at = G["te"]
        young = (C.age[at] >= ages[0]) & (C.age[at] < ages[1])
        y, w = {k: C.Y[k][at].astype(float) for k in TEN + ALSO if k in C.Y}, movers(C, at) if moved else np.ones(len(at))
        mean = lambda v, ok: float(np.average(v[ok], weights=w[ok]))
        E = {k: w * (G[f"m|{k}"] - y[k]) ** 2 for k in y if f"m|{k}" in G}
        row = dict(people=int(len(np.unique(C.pid[at[young]]))))
        both = lambda base, other=None: compare([dict(name=k, fam=C.fam[at][ok], model=E[k][ok], base=base[k][ok]) for k in TEN if k in E and k in base for ok in [young & ~np.isnan(E[k] + base[k])] if ok.sum() >= 300], draws=500)
        row["against_today"] = both({k: w * (C.today[k][at] - y[k]) ** 2 for k in y})
        if first is None:
            first = (way, at, E)
        else:
            i = np.minimum(np.searchsorted(first[1], at), len(first[1]) - 1)
            assert (first[1][i] == at).all(), "the ways forecast different rows"
            row[f"against_{first[0]}"] = both({k: v[i] for k, v in first[2].items()})
        row["chances"] = {k: [round(100 * mean(G[f"m|{k}"], ok), 1), round(100 * mean(y[k], ok), 1)] for k in y if f"m|{k}" in G and f"q|{k}" not in G and k not in KIND for ok in [young & ~np.isnan(y[k])] if ok.sum() >= 300}
        gaps = [abs(a - b) for k, (a, b) in row["chances"].items() if k in TEN]
        row["average_gap"] = round(float(np.mean(gaps)), 2) if gaps else None
        q = {k: (held(y[k][ok], G[f"q|{k}"][ok, 1], G[f"q|{k}"][ok, 9]), w[ok]) for k in ("pay", "hours", "income") if f"q|{k}" in G for ok in [young & ~np.isnan(y[k])]}
        if q:
            row["ranges"] = {**{k: round(100 * float(np.average(v, weights=u)), 1) for k, (v, u) in q.items()}, "all": round(100 * float(np.average(np.concatenate([v for v, _ in q.values()]), weights=np.concatenate([u for _, u in q.values()]))), 1)}
        row["amounts_off_pct"] = {k: round(100 * float(np.expm1(mean(G[f"m|{k}"] - y[k], ok))), 1) for k in ("pay", "income") if f"m|{k}" in G for ok in [young & ~np.isnan(y[k])]}
        out[way] = row
        line = lambda c: f"{c['pooled']['less_error_pct']:+.2f}% ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f})"
        print(f"{way:22s} people {row['people']} | against today {line(row['against_today'])}", "".join(f"| {k.replace('_', ' ')} {line(v)}" for k, v in row.items() if k.startswith("against_") and k != "against_today"),
              "| odds off", row["average_gap"], "| ranges", row.get("ranges"), "| amounts off", row["amounts_off_pct"])
        print(" " * 23 + " ".join(f"{k} {a:.0f}/{b:.0f}" for k, (a, b) in row["chances"].items()))
    json.dump(dict(about="PRACTICE on open people of SIPP: the fourth interview forecast from the first, as of the years " + ", ".join(map(str, Ts)) + ". Written by lives/today.py. Group figures only.", ways=out), open(file, "w"), indent=1)


# ---- the exam, for the keeper (PROTOCOL.md, item 86)
EXAM = os.environ.get("TODAY_DIR", f"{HOME}/exam3")
AHEAD = ((2019, 2025), (2020, 2025), (2021, 2026), (2022, 2026))


class Locked:
    """The locked file, column by column, in the way sipp.File reads the open one (both have the same columns). Nothing readable is written but the rows
    of the exam."""
    def __init__(self, path, key, like=f"{OPEN}/sipp_open.parquet"):
        import types
        import pyarrow.parquet as pq
        from .official_sipp import unlock
        self.read = lambda columns, use_threads=False: unlock(path, key, columns, table=True)
        self.schema_arrow = types.SimpleNamespace(names=pq.read_schema(like).names)


def by_page(model, X, form, out, where):
    """What the page's own code says about these answers, from a finished model file, in the bench's outcomes and scales."""
    from .look import page
    ids = {x["id"] for x in json.load(open(model))["x"]}
    use = [j for j, f in enumerate(form) if f["id"] in ids]
    parts = np.array_split(X[:, use], max(1, min(4, len(X) // 1000)))      # side by side: one forecast takes up to 20 milliseconds
    with ThreadPoolExecutor(4) as pool:
        told, M, Q = [r for some in pool.map(lambda q: page(model, [form[j] for j in use], q, where), parts) for r in some], {}, {}
    for y in out:
        if y["kind"] == "odds":
            p = np.array([r["odds"][y["id"]] for r in told])
            M[y["y"]] = (1 - p if y.get("flip") else p) * (np.array([r["odds"]["partner"] for r in told]) if y.get("given") == "partner" else 1)
        else:
            q = np.array([r["spans"][y["id"]] for r in told], float)
            Q[y["y"]] = np.log(np.maximum(q, 1e-9)) if y.get("f") == "log" else np.log(np.maximum(q, 0) + 2000) if y.get("f") == "shift" else q
            M[y["y"]] = R.mean_of(Q[y["y"]])
    return M, Q


def average(C, k, E, te, age=2.5):
    """What became of open people of the same sex and about the same age, three years on."""
    s, w = np.where(C.judged & ~np.isnan(C.Y[k]))[0], C.o["woman"].to_numpy()[C.a]
    v = movers(C, s)
    out, mine = np.full(len(te), np.nan), E.o["woman"].to_numpy()[E.a][te]
    for sex in (0., 1.):
        q, r = w[s] == sex, mine == sex
        a, y, c = C.age[s][q], C.Y[k][s][q].astype(float), v[q]
        o = np.argsort(a)
        a, top, low = a[o], np.r_[0, np.cumsum((y * c)[o])], np.r_[0, np.cumsum(c[o])]
        lo, hi = np.searchsorted(a, E.age[te][r] - age), np.searchsorted(a, E.age[te][r] + age)
        out[r] = (top[hi] - top[lo]) / np.maximum(low[hi] - low[lo], 1e-9)
    return out


def with_odds(C, k, E, te, width=3.):
    """"Same as today" with odds: how often open people of about that age with that answer still gave it three years on; for amounts a straight line."""
    s = np.where(C.judged & ~np.isnan(C.Y[k]) & ~np.isnan(C.today[k]))[0]
    age, now_, y, v = C.age[s], C.today[k][s].astype(float), C.Y[k][s].astype(float), movers(C, s)
    mine, t, out = np.round(E.age[te]), E.today[k][te].astype(float), np.full(len(te), np.nan)
    for a in np.unique(mine):
        w, r = v * np.exp(-.5 * ((age - a) / width) ** 2) + 1e-12, mine == a
        if C.kinds[k] == "chance":
            for q in (0., 1.):
                if (now_ == q).any():
                    out[r & (t == q)] = np.average(y[now_ == q], weights=w[now_ == q])
        else:
            mx, my = np.average(now_, weights=w), np.average(y, weights=w)
            out[r] = my + (w * (now_ - mx) * (y - my)).sum() / (w * (now_ - mx) ** 2).sum() * (t[r] - mx)
    return out


def judge(E, te, M, Q, bases, weight, groups):
    """How well single people are forecast. bases: {name: {outcome: values}}. weight: what each pair counts, so that together they stand for the country."""
    y = {k: E.Y[k][te].astype(float) for k in TEN + ALSO if k in E.Y}

    def against(b, who=True, w=weight, ks=TEN):
        rows = [dict(name=k, fam=E.fam[te][ok], model=w[ok] * (M[k][ok] - y[k][ok]) ** 2, base=w[ok] * (b[k][ok] - y[k][ok]) ** 2)
                for k in ks if k in M and k in b for ok in [~np.isnan(y[k] + M[k] + b[k]) & who] if ok.sum() >= 300]
        return compare(rows) if rows else None

    def told(who=True, w=weight):
        out = {k: dict(given=round(100 * float(np.average(M[k][ok], weights=w[ok])), 1), happened=round(100 * float(np.average(y[k][ok], weights=w[ok])), 1), n=int(ok.sum()))
               for k in TEN + ALSO if E.kinds.get(k) == "chance" for ok in [~np.isnan(y[k]) & who] if ok.sum() >= 200}
        gaps = [abs(v["given"] - v["happened"]) for k, v in out.items() if k in TEN]
        return dict(outcomes=out, average_gap=round(float(np.mean(gaps)), 2) if gaps else None)

    def level_by_level(who=True, w=weight):
        """When it says 70 in 100, does it happen 70 times? All chances of the page that can be checked, together."""
        g, h, v = (np.concatenate(x) for x in zip(*[(M[k][ok], y[k][ok], w[ok]) for k in TEN + ALSO if E.kinds.get(k) == "chance" and k in M for ok in [~np.isnan(y[k]) & who]]))
        b = np.minimum((g * 10).astype(int), 9)
        return [dict(said=round(100 * float(np.average(g[r], weights=v[r])), 1), happened=round(100 * float(np.average(h[r], weights=v[r])), 1), n=int(r.sum())) for i in range(10) for r in [b == i] if r.sum() >= 300]

    def earning_more(w=weight):
        """More an hour than today, among those paid at both interviews: a count the page draws from its range for pay."""
        now_ = E.today["pay"][te].astype(float)
        ok = ~np.isnan(now_ + y["pay"]) & (E.today["work"][te] == 1)
        if "pay" not in Q or ok.sum() < 300:
            return None
        said = np.array([1 - np.interp(v, q, S.LEVELS, left=.01, right=.99) for v, q in zip(now_[ok], Q["pay"][ok])])
        return dict(given=round(100 * float(np.average(said, weights=w[ok])), 1), happened=round(100 * float(np.average(y["pay"][ok] > now_[ok], weights=w[ok])), 1), n=int(ok.sum()))

    def ranges(who=True, w=weight):
        got = {k: (held(y[k][ok], Q[k][ok, 1], Q[k][ok, 9]), w[ok]) for k in ("pay", "hours", "income") if k in Q for ok in [~np.isnan(y[k]) & who] if ok.sum() >= 100}
        if not got:
            return None
        v, u = (np.concatenate([x[i] for x in got.values()]) for i in (0, 1))
        return dict(all=round(100 * float(np.average(v, weights=u)), 1), n=len(v), **{k: round(100 * float(np.average(a, weights=b)), 1) for k, (a, b) in got.items()})

    even, latest = np.ones(len(te)), max((n for n in groups if n.startswith("first interview in ")), default=None)
    out = {f"against_{n}": against(b) for n, b in bases.items()}
    out["as_sampled"] = {n: against(b, w=even) for n, b in bases.items()} | dict(ranges=ranges(w=even), chances=told(w=even))
    out["absolute_error"] = {k: dict(ours=round(float(np.average(np.abs(M[k][ok] - y[k][ok]), weights=weight[ok])), 4), today=round(float(np.average(np.abs(E.today[k][te][ok] - y[k][ok]), weights=weight[ok])), 4))
                             for k in TEN for ok in [~np.isnan(y[k] + M[k] + E.today[k][te])]}
    out["odds_level_by_level"], out["earning_more"] = level_by_level(), earning_more()
    out["ranges"] = dict(everyone=ranges(), **{n: ranges(g) for n, g in groups.items()})
    out["chances"] = dict(everyone=told(), **{n: told(g) for n, g in groups.items()})
    out["amounts_off_pct"] = {k: round(100 * float(np.expm1(np.average(M[k][ok] - y[k][ok], weights=weight[ok]))), 1) for k in ("pay", "income") for ok in [~np.isnan(y[k])]}
    out["against_today_by_group"] = {n: against(bases["today"], g) for n, g in groups.items()}
    out["latest_panel"] = {"who": latest, **{f"against_{n}": against(b, groups[latest]) for n, b in bases.items()}}
    return out


def verdict(single, crowd, foe):
    """The four parts of the rule for one model: single people forecast with less error than (a) "same as today", also in the latest panel alone, whose fourth
    interviews are of a year that no model has met, and (b) XGBoost taught by the same rows, each interval clear of zero; (c) 80% ranges that hold 78 to 82% of
    the time, and 76 to 84% in both age groups and in the latest panel; (d) odds that are off by 3 points or less on average, over seven outcomes and four
    pairs of Marches, four to six years ahead."""
    clear = lambda c: bool(c and c["pooled"]["passes"])
    g = [single["ranges"].get(n) for n in (*(n for _, _, n in GROUPS), single["latest_panel"]["who"])]
    out = {"a": clear(single["against_today"]) and clear(single["latest_panel"]["against_today"]), "b": clear(single[f"against_{foe}"]),
           "c": bool(single["ranges"]["everyone"]) and 78 <= single["ranges"]["everyone"]["all"] <= 82 and all(v is not None and 76 <= v["all"] <= 84 for v in g),
           "d": bool(crowd) and float(np.mean([v["average_gap"] for v in crowd.values()])) <= 3}
    return {**out, "all": all(out.values())}


def singles(folder, models):
    """First and fourth interviews of people nobody has learned from. models: {name: (model file, its XGBoost)}."""
    import pandas as pd
    E, C = now(folder), now()
    te = np.where(E.judged & (E.age >= AGES[0]) & (E.age < AGES[1]))[0]
    assert not np.isin(E.pid[te], C.pid).any() and not np.isin(E.fam[te], C.fam).any(), "someone to be judged is among the open people"
    who = pd.read_parquet(f"{folder}/people.parquet").set_index("pid").reindex(E.pid[te])
    X, proxy, weight, at = tables(E, te, TOLD, R.OUT)[0], E.o["event_proxy"].to_numpy(), movers(E, te), lambda i: [f["id"] for f in TOLD].index(i)
    groups = {**{n: (E.age[te] >= a) & (E.age[te] < b) for a, b, n in GROUPS}, **{f"first interview in {y}": E.ya[te] == y for y in np.unique(E.ya[te])},
              "answered for themselves both times": (proxy[E.a[te]] == 0) & (proxy[E.b[te]] == 0), "women": E.o["woman"].to_numpy()[E.a[te]] == 1, "men": E.o["woman"].to_numpy()[E.a[te]] == 0,
              "born outside the US": who.abroad.to_numpy() == 1, "in school": X[:, at("student")] == 1, "with a bachelor's degree or more": X[:, at("school")] >= 16}
    bases = dict(today={k: E.today[k][te].astype(float) for k in TEN}, today_with_odds={k: with_odds(C, k, E, te) for k in TEN}, average_for_age_and_sex={k: average(C, k, E, te) for k in TEN})
    for way in ("xgbold", "xgb"):
        bases[way], bases[f"{way}_six"] = rival(way, X), rival(way, X, 6)
    bases["xgbplain"] = rival("xgbplain", X)
    out = dict(people=int(len(np.unique(E.pid[te]))), units=int(len(np.unique(E.fam[te]))), worth_of_the_pairs_pct=round(100 * float(weight.sum() ** 2 / (weight ** 2).sum() / len(te))), groups={n: int(g.sum()) for n, g in groups.items()})
    g, Z = np.random.default_rng(20), X.copy()                            # people on the page may leave questions out; those in a survey hardly do
    for j, f in enumerate(TOLD):
        if f["flag"]:
            Z[g.random(len(Z)) < .2, j] = np.nan
    says, less = ({n: by_page(m, q, TOLD, R.OUT, folder) for n, (m, _) in models.items()} for q in (X, Z))
    # Whoever was met a second time, forecast one year ahead: are those who left the survey later any harder to forecast than those who stayed?
    t1 = np.where((E.o["seen"].to_numpy()[E.a] == 0) & (E.rounds == 1) & (E.age >= AGES[0]) & (E.age < AGES[1]))[0]
    soon, w1, stayed = {n: by_page(m, tables(E, t1, TOLD, R.OUT)[0], TOLD, R.OUT, folder)[0] for n, (m, _) in models.items()}, movers(E, t1), np.isin(E.pid[t1], E.pid[te])

    def one_year(M, who):
        rows = [dict(name=k, fam=E.fam[t1][ok], model=w1[ok] * (M[k][ok] - E.Y[k][t1][ok]) ** 2, base=w1[ok] * (E.today[k][t1][ok] - E.Y[k][t1][ok]) ** 2)
                for k in TEN for ok in [~np.isnan(E.Y[k][t1].astype(float) + E.today[k][t1]) & who] if ok.sum() >= 300]
        return dict(people=int(len(np.unique(E.pid[t1][who]))), against_today=compare(rows) if rows else None)
    others = lambda s, n: {f"the {o} model": s[o][0] for o in models if o != n}
    for n in models:
        out[n] = judge(E, te, *says[n], {**bases, **others(says, n)}, weight, groups)
        b = judge(E, te, *less[n], {"today": bases["today"], **others(less, n)}, weight, groups)
        out[n]["one_year_ahead"] = {"met a fourth time": one_year(soon[n], stayed), "not met a fourth time": one_year(soon[n], ~stayed)}
        out[n]["one_answer_in_five_left_out"] = {**{k: v for k, v in b.items() if k.startswith("against_") and k != "against_today_by_group"}, "ranges": b["ranges"]["everyone"], "chances": b["chances"]["everyone"]}
    return out


def read_by_age(table, last, p, ks):
    """What anybody can look up: the share at the age people will have then, in the last March that is open, and nothing else. As chances for p.base."""
    q = copy.copy(p)
    w = table[table.year == last]
    assert len(w), f"the March of {last} is not in the table"
    q.late = w[(w.age - p.gap >= AGES[0] - 1) & (w.age - p.gap < AGES[1] + 1) & ~((w.abroad == 1) & (w.arrived > last - p.gap))].reset_index(drop=True)
    x, a, kg, out = p.base.age.to_numpy(float) + p.gap, q.late.age.to_numpy(float), q.late.weight.to_numpy(float), {}
    for k in ks:
        y = q.happened(k)
        ok = ~np.isnan(y) & q.counts(q.late, k, True)
        at = np.unique(np.floor(x))
        share = [np.average(y[r], weights=kg[r]) if (r := ok & (np.abs(a - v - .5) <= 1)).sum() >= 60 else np.nan for v in at]
        out[k] = np.array(share)[np.searchsorted(at, np.floor(x))] / (FOUND if p.judge == "cps" and k == "newchild" else 1.)
    return out


def crowds(table, models, ahead=AHEAD, judge="cps", ks=SEVEN, most=None, where=None, last=None):
    """Average odds for everybody of 16 to 35 in one March, beside people of the same birth years four to six Marches later. The same of both XGBoosts, for
    the outcomes they forecast; of `last`, the last March open to all, read by age; and of both models for those born in the US alone."""
    names = (*models, "xgbold", "xgb", *([f"March {last} read by age"] if last else []))
    out = {n: {} for n in (*names, *(f"{n}, born in the US" for n in models))}
    for a, b in ahead:
        p = Pair(table, a, b, judge, most)
        X, here = form_of(p.base, TOLD, float(p.gap)), copy.copy(p)
        mine = p.base.abroad.to_numpy() != 1
        here.base, here.late = p.base[mine].reset_index(drop=True), p.late[p.late.abroad != 1].reset_index(drop=True)
        for n in names:
            M = by_page(models[n][0], X, TOLD, R.OUT, where)[0] if n in models else rival(n, X) if n.startswith("xgb") else read_by_age(table, last, p, ks)
            out[n].update(averages(lambda q, g: M, [p], [k for k in ks if k in M]))
            if n in models:
                out[f"{n}, born in the US"].update(averages(lambda q, g: {k: v[mine] for k, v in M.items()}, [here], ks))
    return out


def exam(folder, models, table, file, ahead=AHEAD, fresh=None, beside=((2018, 2023), (2020, 2025)), last=2024):
    """Everything at once. table: the March CPS of all years needed, `last` the last one that was open to all; fresh: first interviews of SIPP, for health and
    to show them beside the CPS."""
    single, crowd = singles(folder, models), crowds(table, models, ahead, where=folder, last=last)
    gap = lambda n, by=None: round(float(np.mean([v["average_gap_by_age"][by] if by else v["average_gap"] for v in crowd[n].values()])), 2)
    out = dict(about="Young adults of 16 to 35. single: the fourth interview of sealed SIPP people forecast from the first, three years ahead, weighted to stand for the country. crowd: average odds for everybody "
                     "in one March of the CPS beside people of the same birth years four to six Marches later. Group figures only. Written by lives/today.py (PROTOCOL.md, item 86).",
               single={k: v for k, v in single.items() if k not in models}, models={})
    for n, (_, foe) in models.items():
        out["models"][n] = dict(single=single[n], crowd=crowd[n], crowd_off=round(float(np.mean([v["average_gap"] for v in crowd[n].values()])), 2),
                                crowd_off_by_age={a: gap(n, a) for a in BANDS}, crowd_off_born_in_the_US=gap(f"{n}, born in the US"), verdict=verdict(single[n], crowd[n], foe))
    table_ = f"March {last} read by age"
    out["yardstick_for_the_country"] = dict(what=table_, crowd=crowd[table_], crowd_off=gap(table_), crowd_off_by_age={a: gap(table_, a) for a in BANDS})
    six = [k for k in SEVEN if k in TEN]                                   # what XGBoost forecasts too
    out["average_odds_of_all_on_the_same_six"] = {n: round(float(np.mean([abs(v["outcomes"][k]["given"] - v["outcomes"][k]["happened"]) for v in c.values() for k in six if k in v["outcomes"]])), 2) for n, c in crowd.items() if "born in" not in n}
    if fresh is not None:
        also = crowds(fresh, models, beside, "sipp", STATES, where=folder)
        for n in models:
            out["models"][n]["fresh_sipp_samples"] = also[n]
    if {"now", "new"} <= set(models):                                     # which of the two the page gets
        v, off = out["models"]["new"]["verdict"], {n: float(np.mean([q["average_gap"] for q in crowd[n].values()])) for n in models}
        out["the_new_model_takes_the_page"] = bool(v["a"] and v["c"] and v["d"] and single["new"]["against_the now model"]["pooled"]["passes"]
                                                   and single["new"]["latest_panel"]["against_the now model"]["pooled"]["less_error_pct"] >= 0
                                                   and not single["new"]["against_xgb"]["pooled"]["clearly_worse"] and off["new"] <= off["now"])
    json.dump(out, open(file, "w"), indent=1, default=float)
    show(out)
    return out


def show(out):
    line = lambda c: "nothing to compare" if not c else f"{c['pooled']['less_error_pct']:+.2f}% less error ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f})"
    each = lambda c: ", ".join(f"{k} {v['less_error_pct']:+.1f}" for k, v in c["outcomes"].items()) if c else ""
    s = out["single"]
    print(s["people"], "people in", s["units"], "sample units, worth", s["worth_of_the_pairs_pct"], "% of their number |", s["groups"])
    for n, m in out["models"].items():
        r = m["single"]
        print(f"\n== {n}\n  the parts:", ", ".join(f"({k}) {'MET' if v else 'NOT MET'}" for k, v in m["verdict"].items() if k != "all"), "->", "PASSES" if m["verdict"]["all"] else "DOES NOT PASS")
        for k, c in r.items():
            if k.startswith("against_") and k != "against_today_by_group":
                print(f"  {k:36s}", line(c), "|", each(c), "| as sampled", line(r["as_sampled"].get(k[8:])))
        print("  the latest panel alone,", r["latest_panel"]["who"], {k[8:]: line(c) for k, c in r["latest_panel"].items() if k.startswith("against_")})
        b = r["one_answer_in_five_left_out"]
        print("  one answer in five left out:", {k[8:]: line(c) for k, c in b.items() if k.startswith("against_")}, "| ranges hold", b["ranges"] and b["ranges"]["all"], "| odds off by", b["chances"]["average_gap"])
        print("  80% ranges hold", {k: v and v["all"] for k, v in r["ranges"].items()}, "| by amount", {k: v for k, v in (r["ranges"]["everyone"] or {}).items() if k in ("pay", "hours", "income")}, "| as sampled", r["as_sampled"]["ranges"])
        for k, c in r["chances"].items():
            print(f"  given/happened, {k}: off by {c['average_gap']} |", " ".join(f"{o} {v['given']:.0f}/{v['happened']:.0f}" for o, v in c["outcomes"].items()))
        print("  said/happened, level by level:", " ".join(f"{v['said']:.0f}/{v['happened']:.0f}" for v in r["odds_level_by_level"]), "| earning more than today", r["earning_more"])
        print("  one year ahead:", {k: (v["people"], line(v["against_today"])) for k, v in r["one_year_ahead"].items()})
        print("  amounts off, %:", r["amounts_off_pct"], "| against today by group:", {k: c and c["pooled"]["less_error_pct"] for k, c in r["against_today_by_group"].items()})
        for name in ("crowd", "fresh_sipp_samples"):
            for y, v in m.get(name, {}).items():
                print(f"  {'the country' if name == 'crowd' else 'fresh SIPP samples'}, {y}, {v['years']} years: off by {v['average_gap']}, by age {v['average_gap_by_age']} |", " ".join(f"{k} {x['given']:.0f}/{x['happened']:.0f}" for k, x in v["outcomes"].items()))
        print("  the country, all pairs: off by", m["crowd_off"], "| by age", m["crowd_off_by_age"], "| born in the US", m["crowd_off_born_in_the_US"])
    y = out["yardstick_for_the_country"]
    print(f"\n{y['what']}, nothing else known: off by", y["crowd_off"], "| by age", y["crowd_off_by_age"], "|", {k: v["average_gap"] for k, v in y["crowd"].items()})
    print("\naverage odds of everybody on the six outcomes that XGBoost forecasts too, off by", out["average_odds_of_all_on_the_same_six"])
    if "the_new_model_takes_the_page" in out:
        print("\nthe new model takes the page:", out["the_new_model_takes_the_page"])


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    if what == "build":
        build()
    elif what == "tune":
        tune(more)
    elif what == "rivals":
        rivals(ways=more or ("xgbold", "xgb", "xgbplain"))
    elif what == "new":
        new_model(more[0])
    elif what == "who":
        print(json.dumps(who()))
    elif what == "practice":
        practice(int(more[0]), more[1], *(int(p) for p in more[2:3]))      # variations: call practice() with count, form (TOLD) or moved
    elif what == "board":
        board(more[0], more[1:] or list(WAYS))
