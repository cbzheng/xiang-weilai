"""The baseline to beat: XGBoost with the same people, interviews and input columns, tuned by random search."""
from __future__ import annotations
import numpy as np
import xgboost as xgb

THREADS = 2


def settings(n: int, seed: int = 0) -> list[dict]:
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(dict(max_depth=int(r.integers(2, 9)), eta=float(np.exp(r.uniform(np.log(.02), np.log(.15)))),
                        min_child_weight=float(np.exp(r.uniform(np.log(2), np.log(400)))), subsample=float(r.uniform(.5, 1)),
                        colsample_bytree=float(r.uniform(.25, 1)), reg_lambda=float(np.exp(r.uniform(np.log(.5), np.log(100)))),
                        gamma=float(r.choice([0, 0, .5, 2])), rows=str(r.choice(["five", "all"]))))
    return out


def _booster(s, kind):
    return {**{k: v for k, v in s.items() if k not in ("rows", "rounds")}, "tree_method": "hist", "max_bin": 128, "nthread": THREADS, "seed": 1,
            "objective": "binary:logistic" if kind == "chance" else "reg:squarederror",
            "eval_metric": "logloss" if kind == "chance" else "rmse"}


def tune(X, y, five, kind, train, valid, n=40, seed=0, most=2000):
    """train, valid: row masks. valid rows are later years of families that are not in train. Returns the best setting with its rounds."""
    five = five.astype(bool)
    D = {"five": xgb.DMatrix(X[train & five], y[train & five], nthread=THREADS), "all": xgb.DMatrix(X[train], y[train], nthread=THREADS)}
    V = xgb.DMatrix(X[valid & five], y[valid & five], nthread=THREADS)
    yv, best, log = y[valid & five], None, []
    for s in settings(n, seed):
        b = xgb.train(_booster(s, kind), D[s["rows"]], most, evals=[(V, "v")], early_stopping_rounds=30, verbose_eval=False)
        e = float(((b.predict(V, iteration_range=(0, b.best_iteration + 1)) - yv) ** 2).mean())
        log.append((e, {**s, "rounds": b.best_iteration + 1}))
        if best is None or e < best[0]:
            best = log[-1]
    return best[1], sorted(log, key=lambda t: t[0])


def fit(X, y, five, kind, s):
    keep = five.astype(bool) if s["rows"] == "five" else np.ones(len(y), bool)
    return xgb.train(_booster(s, kind), xgb.DMatrix(X[keep], y[keep], nthread=THREADS), s["rounds"])


def predict(b, X):
    return b.predict(xgb.DMatrix(X, nthread=THREADS))
