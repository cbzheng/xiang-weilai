"""The large model as of a year T: fit the learners on what was known by T, weight them by how they forecast later years.

Weights found on the same years a learner was fitted on favour learners that bend to those years. So the learners are first
fitted as of an earlier year S, asked about the years between S and T for families they had not met, and weighted by that.
Then they are fitted again on everything up to T with those weights.
"""
from __future__ import annotations
import numpy as np
from . import model as M


def anchor(o, a, k):
    """For amounts: a steady starting point, halfway between the last answer and the person's average so far."""
    if k + "_last" not in o:
        return None
    l, m = o[k + "_last"].to_numpy(float)[a], o[k + "_mean"].to_numpy(float)[a]
    return np.where(np.isnan(l), np.nan, .5 * l + .5 * np.where(np.isnan(m), l, m))


def fit(X, Y, kinds, five, fam, names, anchors, k=4, seed=5, recent=None, epochs=6, use=("trees5", "treesall", "step", "line", "net")):
    """Returns (predict, oof). predict(X, anchors) -> {outcome: rows x learners}; oof the same for rows left out by family."""
    fold = M.folds(fam, k, seed)
    five = five.astype(bool)
    w = np.where(five, 1., .5) * (1. if recent is None else recent)
    kd = [kinds[q] for q in Y]
    Ys = np.stack(list(Y.values()), 1)
    models, oof = {}, {q: {} for q in Y}
    if "net" in use:
        O, N = M.net(X, Ys, kd, fold, k, epochs=epochs, weight=w)
        models["net"] = N
        for j, q in enumerate(Y):
            oof[q]["net"] = O[:, j]
    lo, hi = np.nanpercentile(X, .5, axis=0), np.nanpercentile(X, 99.5, axis=0)
    for q, y in Y.items():
        ok, kind = ~np.isnan(y), kinds[q]
        o5 = ok & five
        full = lambda v, m: np.where(m, 0., np.nan) if v is None else _put(v, m)
        if "trees5" in use and o5.sum() > 400:
            v, models[q, "trees5"] = M.trees(X[o5], y[o5], fold[o5], kind, k)
            oof[q]["trees5"] = full(v, o5)
        if "treesall" in use:
            v, models[q, "treesall"] = M.trees(X[ok], y[ok], fold[ok], kind, k, weight=w[ok])
            oof[q]["treesall"] = full(v, ok)
        if "step" in use and kind == "amount" and anchors.get(q) is not None:
            z = ok & ~np.isnan(anchors[q])
            v, models[q, "step"] = M.trees(X[z], y[z] - anchors[q][z], fold[z], kind, k, weight=w[z], params=dict(num_leaves=15, min_data_in_leaf=150))
            s = full(v, z) + anchors[q]
            oof[q]["step"] = np.where(np.isnan(s), oof[q].get("treesall", s), s)
        if "line" in use and o5.sum() > 400:
            v, models[q, "line"] = M.line(np.clip(X[o5], lo, hi), y[o5], fold[o5], kind, k, names)
            oof[q]["line"] = full(v, o5)

    def predict(Xt, anc):
        out = {}
        nets = M.net_predict(models["net"]["models"], Xt, kd, models["net"]["mu"], models["net"]["sd"]) if "net" in models else None
        for j, q in enumerate(Y):
            r = {}
            if nets is not None:
                r["net"] = nets[:, j]
            for n in ("trees5", "treesall"):
                if (q, n) in models:
                    r[n] = np.mean([m.predict(Xt, num_threads=M.THREADS) for m in models[q, n]], 0)
            if (q, "step") in models:
                s = np.mean([m.predict(Xt, num_threads=M.THREADS) for m in models[q, "step"]], 0) + anc[q]
                r["step"] = np.where(np.isnan(s), r["treesall"], s)
            if (q, "line") in models:
                r["line"] = M.line_predict(models[q, "line"], np.clip(Xt, lo, hi), kinds[q])
            out[q] = r
        return out
    return predict, oof


def _put(v, m):
    out = np.full(len(m), np.nan)
    out[m] = v
    return out


def weights(P: dict, y, prior=None, pull=.05):
    """Non-negative weights that sum to one. With little evidence they stay near `prior` (equal shares unless given)."""
    from scipy.optimize import nnls
    n = list(P)
    A = np.stack([P[k] for k in n], 1)
    ok = ~np.isnan(y) & ~np.isnan(A).any(1)
    if ok.sum() < 200:
        return {k: 1 / len(n) for k in n}
    A, y = A[ok], y[ok]
    p = np.array([1 / len(n)] * len(n)) if prior is None else np.array([prior.get(k, 0) for k in n])
    s = np.sqrt(pull * len(y) * y.var())
    big = 1e3 * np.sqrt(len(y))
    w, _ = nnls(np.vstack([A, big * np.ones(len(n)), s * np.eye(len(n))]), np.r_[y, big, s * p])
    return dict(zip(n, w / w.sum()))


def mix(P: dict, w: dict):
    return sum(w[k] * P[k] for k in w)
