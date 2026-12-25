"""Which inputs matter for an outcome: a quick boosted-tree pass over the fit rows, so the main learners can use fewer.

Uses only the rows it is given (known by year T, exam or panel families left out)."""
from __future__ import annotations
import numpy as np
import lightgbm as lgb


def inputs(B, T, tr, k, n=80, most=40000, seed=0, threads=1):
    """Column numbers of the n most useful inputs for outcome k, best first. Age, sex and the gap are always kept."""
    y = B.Y[k]
    r = tr[~np.isnan(y[tr])]
    w = np.where(B.five[r], 1., .4) * .5 ** ((T - B.yb[r]) / 10)
    g = np.random.default_rng(seed)
    if len(r) > most:
        r = np.sort(g.choice(r, most, replace=False, p=w / w.sum()))
    X = B.X(r)
    got = np.zeros(X.shape[1])
    for s in range(2):                                          # two passes with different column samples
        p = dict(objective="binary" if B.kinds[k] == "chance" else "regression", learning_rate=.12, num_leaves=24, min_data_in_leaf=60, feature_fraction=.3,
                 bagging_fraction=.6, bagging_freq=1, max_bin=63, verbosity=-1, num_threads=threads, seed=seed + s)
        m = lgb.train(p, lgb.Dataset(X, y[r], params={"max_bin": 63, "verbosity": -1}), 90)
        got += m.feature_importance("gain") / max(m.feature_importance("gain").sum(), 1e-9)
    must = [B.names.index(c) for c in ("age", "woman", "gap", "late") if c in B.names]
    best = [i for i in np.argsort(-got) if got[i] > 0 and i not in must]
    return np.array(must + best[: max(0, n - len(must))])
