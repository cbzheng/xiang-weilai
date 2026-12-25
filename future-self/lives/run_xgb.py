"""The baseline on the bench: XGBoost, tuned.

    python -m lives.run_xgb tune <outcome>     random search over 40 settings, scored on later years of families it did not see
    python -m lives.run_xgb patch <outcome> <T> ...   redo one outcome in saved years
    python -m lives.run_xgb fit <T>            fit as of T with those settings, rounds chosen again for T, forecast the panel

With "form" in front (form tune <outcome>, form fit <T>) it is the same with nothing but the answers of the page's short form:
the fair opponent for the model people talk to. With "wide" in front it sees every input the large model's trees see, those made
from a person's history (pick.py) included: the opponent PROTOCOL.md promised, which the exam itself did not have (item 49).
"""
from __future__ import annotations
import contextlib
import fcntl
import json
import os
import sys
import tempfile
import time
import numpy as np
import xgboost as xgb
from . import bench
from .model import folds
from .xgb import settings, _booster, fit, predict

TUNE_T, MOST = 2006, 70000


def held(B, rows, T, seed=3, years="earlier"):
    """Inside the fit rows a quarter of families, their last years, are held out for choosing. The other families teach: with their
    earlier years only ("earlier", a harder test of what carries over) or with all their years ("same", the usual early stopping)."""
    inner = folds(B.fam[rows], 4, seed) == 0
    late = B.yb[rows] > T - 4
    return ~inner & (~late | (years == "same")), inner & late & B.five[rows]


def short_form(B, form=None):
    from .run_small import FORM
    return B.only([f["col"] for f in form or FORM if f["col"] and f["col"] in B.o])


def young_form(B):
    """What the page's model for young adults gets."""
    from .run_small import YOUNG
    return short_form(B, YOUNG)


def wide(B):
    from .pick import Wide
    return Wide(B)


SEES = {"xgb": lambda B: B, "xgbform": short_form, "xgbwide": wide, "xgbyoung": young_form}


def tune(k, n=40, folder="xgb"):
    # one outcome at a time, so several can run side by side
    B = bench.load()
    tr, _ = B.rows(TUNE_T, extra=60000)
    B = SEES[folder](B)
    tr = tr[~np.isnan(B.Y[k][tr])]
    if len(tr) > MOST:
        tr = np.sort(np.random.default_rng(0).choice(tr, MOST, replace=False))
    X, y, five, kind = B.X(tr), B.Y[k][tr], B.five[tr], B.kinds[k]
    a, v = held(B, tr, TUNE_T)
    D = {"five": xgb.DMatrix(X[a & five], y[a & five], nthread=1), "all": xgb.DMatrix(X[a], y[a], nthread=1)}
    V = xgb.DMatrix(X[v], y[v], nthread=1)
    log, t0 = [], time.time()
    for i, s in enumerate(settings(n, seed=len(k))):
        s["eta"] = max(s["eta"], .04)
        b = xgb.train({**_booster(s, kind), "nthread": 1}, D[s["rows"]], 700, evals=[(V, "v")], early_stopping_rounds=20, verbose_eval=False)
        e = float(((b.predict(V, iteration_range=(0, b.best_iteration + 1)) - y[v]) ** 2).mean())
        log.append((e, {**s, "rounds": b.best_iteration + 1}))
    log.sort(key=lambda t: t[0])
    os.makedirs(f"{bench.KEEP}/{folder}", exist_ok=True)
    json.dump(dict(best=log[0][1], error=log[0][0], tried=len(log), spread=[round(e, 5) for e, _ in log]), open(f"{bench.KEEP}/{folder}/{k}.json", "w"))
    print(k, "rows", len(tr), "check", int(v.sum()), "best", round(log[0][0], 5), "median", round(log[len(log) // 2][0], 5), log[0][1]["rows"], log[0][1]["max_depth"], f"{time.time() - t0:.0f}s", flush=True)


@contextlib.contextmanager
def alone(cells=1e9):
    """Building the table for a fit takes more than twice the memory of the fit itself, so only one process at a time does it.
    Small tables, under 0.2 GB, need not wait."""
    if cells < 5e7:
        yield
        return
    with open(f"{tempfile.gettempdir()}/run_xgb.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def as_of(B, T, tr, te, name="xgb", keep=True, folder="xgb", years="same", seeds=1, recent=False, home=None):
    """One outcome at a time, only the rows it needs, stored in bins: a run stays near 1.5 GB. seeds: the average of so many fits.
    recent: rows count as they do for the large model's trees, half as much for every ten years back and 0.4 for other gaps.
    home: the bench whose tuned settings are used, if not this one."""
    home = home or bench.KEEP
    out, w = {}, (np.where(B.five[tr], 1., .4) * .5 ** ((T - B.yb[tr]) / 10)).astype(np.float32) if recent else None
    part = lambda q: None if w is None else w[q]
    for k, kind in B.kinds.items():
        if not os.path.exists(f"{home}/{folder}/{k}.json"):       # not tuned: an outcome the short form is not asked about
            continue
        y = B.Y[k][tr]
        ok = ~np.isnan(y)
        if ok.sum() < 1000:
            continue
        s = json.load(open(f"{home}/{folder}/{k}.json"))["best"]
        five = B.five[tr]
        a, v = held(B, tr, T, years=years)
        a, v = a & ok, v & ok
        if v.sum() < 300:                                       # too early for finished five-year pairs in later years: judge on any gap of three years or more
            v = (folds(B.fam[tr], 4, 3) == 0) & (B.yb[tr] > T - 4) & ok & (B.gap[tr] >= 3)
        p = {**_booster(s, kind), "nthread": 1}
        best = None
        for rows in ("five", "all"):                            # which rows help is decided again for each year
            q = a & five if rows == "five" else a
            if q.sum() < 1000 or v.sum() < 100:
                continue
            with alone(q.sum() * len(B.names)):
                d = xgb.QuantileDMatrix(B.X(tr[q]), y[q], weight=part(q), max_bin=p["max_bin"], nthread=1)
                e = xgb.QuantileDMatrix(B.X(tr[v]), y[v], weight=part(v), max_bin=p["max_bin"], nthread=1, ref=d)
            m = xgb.train(p, d, 1200, evals=[(e, "v")], early_stopping_rounds=30, verbose_eval=False)
            if best is None or m.best_score < best[0]:
                best = (m.best_score, rows, max(20, m.best_iteration + 1))
            del d, e, m
        _, rows, rounds = best or (0, s["rows"], s["rounds"])
        r = ok & five if rows == "five" else ok
        with alone(r.sum() * len(B.names)):
            d, new = xgb.QuantileDMatrix(B.X(tr[r]), y[r], weight=part(r), max_bin=p["max_bin"], nthread=1), B.X(te)
        out[k] = np.mean([xgb.train({**p, "seed": p["seed"] + i}, d, rounds).inplace_predict(new) for i in range(seeds)], 0)
        del d
    if keep:
        bench.save(name, T, B, te, out)
    return out


if __name__ == "__main__":
    if sys.argv[1] in ("form", "wide", "young"):
        name = "xgb" + sys.argv[1]
        if sys.argv[2] == "tune":
            for k in sys.argv[3:]:
                tune(k, folder=name)
        else:
            B = bench.load()
            F = SEES[name](B)
            for T in map(int, sys.argv[3:]):
                t0 = time.time()
                tr, te = B.rows(T)
                as_of(F, T, tr, te, name=os.environ.get("RUN", name), folder=name)
                print(name, T, f"{time.time() - t0:.0f}s", flush=True)
    elif sys.argv[1] == "tune":
        for k in sys.argv[2:]:
            tune(k)
    elif sys.argv[1] == "patch":                                # redo one outcome in saved years: patch <outcome> <T> ...
        B, k = bench.load(), sys.argv[2]
        kinds, B.kinds = B.kinds, {sys.argv[2]: B.kinds[sys.argv[2]]}
        for T in map(int, sys.argv[3:]):
            te, m, _ = bench.read("xgb", T)
            m.update(as_of(B, T, B.rows(T)[0], te, keep=False))
            bench.save("xgb", T, B, te, m)
            print("patched", k, T, flush=True)
    else:
        B = bench.load()
        for T in map(int, sys.argv[2:]):
            t0 = time.time()
            tr, te = B.rows(T)
            as_of(B, T, tr, te, name=os.environ.get("RUN", "xgb"))
            print("xgb", T, "fit rows", len(tr), "panel rows", len(te), f"{time.time() - t0:.0f}s", flush=True)
