"""Boosted trees on the bench (LightGBM), as one member of the large model.

    python -m lives.run_trees <T> [name]

Fitted on every gap up to seven years with recent years counting more; amounts are learned as a change from a steady
starting point. Five fits, each leaving out a fifth of the families. The left-out misses also give each person's range:
a second small model learns how large the miss tends to be for people like them.
"""
from __future__ import annotations
import sys
import time
import numpy as np
from . import bench, model as M
from .pick import inputs
from .stack import anchor

P = dict(learning_rate=.06, num_leaves=31, min_data_in_leaf=60, max_bin=95, feature_fraction=.4, bagging_fraction=.7, bagging_freq=1, lambda_l2=10., path_smooth=5.)


def run(B, T, tr, te, k=4, half=10., threads=1, params=None, only=None, seed=5, most=80):
    M.THREADS = threads
    X0, Xt0 = B.X(tr), B.X(te)
    fold = M.folds(B.fam[tr], k, seed)
    w = np.where(B.five[tr], 1., .5) * .5 ** ((T - B.yb[tr]) / half)
    pr = {**P, "num_threads": threads, **(params or {})}
    mean, quant = {}, {}
    for name, kind in B.kinds.items():
        if only and name not in only:
            continue
        y = B.Y[name][tr]
        base = anchor(B.o, B.a[tr], name) if kind == "amount" else None
        ok = ~np.isnan(y)
        if ok.sum() < 1000:
            continue
        c = inputs(B, T, tr, name, most, threads=threads)
        X, Xt = X0[:, c], Xt0[:, c]
        if base is not None:
            bt = anchor(B.o, B.a[te], name)
            fill = np.nanmedian(y)
            base, bt = np.where(np.isnan(base), fill, base), np.where(np.isnan(bt), fill, bt)
            v, ms = M.trees(X[ok], (y - base)[ok], fold[ok], kind, k, weight=w[ok], params=pr)
            miss = (y - base)[ok] - v
            mean[name] = np.mean([m.predict(Xt, num_threads=threads) for m in ms], 0) + bt
            f = B.five[tr][ok]
            _, ss = M.trees(X[ok], np.abs(miss), fold[ok], "amount", k, weight=w[ok], params={**pr, "num_leaves": 12, "min_data_in_leaf": 300})
            s0 = np.maximum(np.mean([m.predict(X[ok][f], num_threads=threads) for m in ss], 0), 1e-3)
            s1 = np.maximum(np.mean([m.predict(Xt, num_threads=threads) for m in ss], 0), 1e-3)
            z = np.quantile(miss[f] / s0, bench.LEVELS)
            quant[name] = mean[name][:, None] + s1[:, None] * z
        else:
            v, ms = M.trees(X[ok], y[ok], fold[ok], kind, k, weight=w[ok], params=pr)
            mean[name] = np.mean([m.predict(Xt, num_threads=threads) for m in ms], 0)
    return mean, quant


if __name__ == "__main__":
    B, T = bench.load(), int(sys.argv[1])
    t0 = time.time()
    tr, te = B.rows(T)
    m, q = run(B, T, tr, te)
    bench.save(sys.argv[2] if len(sys.argv) > 2 else "trees", T, B, te, m, q)
    print("trees", T, len(tr), f"{time.time() - t0:.0f}s", flush=True)
