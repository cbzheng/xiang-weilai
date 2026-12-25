"""Average the members with weights learned from earlier forecasts, and set the ranges so that 80% means 80%.

For a forecast as of T only forecasts made earlier, whose outcomes were already known by T, may be used. That is what the
sealed exam does too, so practice and exam are the same procedure.
"""
from __future__ import annotations
import os
import numpy as np
from . import bench
from .stack import weights

PRIOR = {"trees": .3, "icl": .3, "seq": .2, "xgb": .2}
CUTS = [25, 35, 45, 55]


def known(B, name, T, years):
    """Earlier forecasts of `name` with outcomes known by T: rows, means, quantiles."""
    out = []
    for S in years:
        if S < T and os.path.exists(f"{bench.KEEP}/runs/{name}/{S}.npz"):
            te, m, q = bench.read(name, S)
            ok = B.yb[te] <= T
            if ok.any():
                out.append((S, te, ok, m, q))
    return out


def blend(B, T, members, now, years, pull=.15, half=8.):
    """now: {member: (mean, quant)} as of T. Returns blended mean and quantiles, and the weights used."""
    past = {n: {S: (te, ok, m, q) for S, te, ok, m, q in known(B, n, T, years)} for n in members}
    mean, quant, used = {}, {}, {}
    for k, kind in B.kinds.items():
        have = [n for n in members if k in now[n][0] and np.isfinite(now[n][0][k]).any()]
        if not have:
            continue
        pri = np.array([PRIOR.get(n, .2) for n in have])
        w = dict(zip(have, pri / pri.sum()))
        S_ok = [S for S in years if S < T and all(S in past[n] and k in past[n][S][2] for n in have)]
        if S_ok:
            y = np.concatenate([B.Y[k][past[have[0]][S][0]][past[have[0]][S][1]] for S in S_ok])
            P = {n: np.concatenate([past[n][S][2][k][past[n][S][1]] for S in S_ok]) for n in have}
            w = weights(P, y, prior=w, pull=pull)
        used[k] = {n: round(v, 2) for n, v in w.items()}
        mean[k] = sum(w[n] * now[n][0][k] for n in have)
        if kind == "amount":
            hq = [n for n in have if k in now[n][1]]
            if hq:
                t = sum(w[n] for n in hq) or 1
                wq = {n: (w[n] / t if t > 1e-6 else 1 / len(hq)) for n in hq}
                q = sum(wq[n] * now[n][1][k] for n in hq)
                q = q + (mean[k] - np.nanmean(q, 1))[:, None] * .5
                S_q = [S for S in S_ok if all(k in past[n][S][3] for n in hq)]
                if S_q:
                    q = stretch(B, k, q, wq, w, past, S_q, have, hq, T)
                quant[k] = np.sort(q, 1)
    return mean, quant, used


def stretch(B, k, q, wq, w, past, years, have, hq, T, half=8.):
    """How much wider or narrower earlier ranges should have been, one figure per earlier year and side, averaged on the log
    scale with recent years counting more. One year's evidence is not trusted fully: the average leans towards no change."""
    up, dn, ws = [], [], []
    for S in years:
        te, ok, _, _ = past[have[0]][S]
        m = sum(w[n] * past[n][S][2][k] for n in have)
        p = sum(wq[n] * past[n][S][3][k] for n in hq)
        p = p + (m - np.nanmean(p, 1))[:, None] * .5
        y = B.Y[k][te]
        g = ok & ~np.isnan(y) & np.isfinite(p[:, 5])
        if g.sum() < 100:
            continue
        c = p[g, 5]
        dn.append(np.log(np.clip(np.quantile((c - y[g]) / np.maximum(c - p[g, 1], 1e-3), .9), .5, 2.)))
        up.append(np.log(np.clip(np.quantile((y[g] - c) / np.maximum(p[g, 9] - c, 1e-3), .9), .5, 2.)))
        ws.append(.5 ** ((T - S) / half))
    if not ws:
        return q
    ws = np.array(ws)
    a, b = (np.exp((ws * np.array(v)).sum() / (ws.sum() + .5)) for v in (dn, up))
    return q[:, 5:6] + (q - q[:, 5:6]) * np.where(np.arange(11) < 5, a, b)
