"""Average the members with weights learned from earlier forecasts, and set the ranges so that 80% means 80%.

For a forecast as of T only forecasts made earlier, whose outcomes were already known by T, may be used. That is what the
sealed exam does too, so practice and exam are the same procedure.
"""
from __future__ import annotations
import os
import numpy as np
from . import bench
from .stack import weights

LEVELS = bench.LEVELS

PRIOR = {"trees": .6, "seq": .4}
# Yearly amounts that are often nothing at all: where the scale starts, and how close to it a lower end counts as nothing
# ($1,000 a year, or 100 hours). Averaging two members otherwise lifts the end just off zero, and everyone with nothing is missed.
FLOOR = {"earnings": (np.log(2000.), np.log(3000.)), "income": (np.log(2000.), np.log(3000.)), "hoursyear": (0., 100.)}
FRESH = 1.15            # how much wider ranges are for a survey none of whose people has been followed for five years yet
UNCHECKED = 1.08        # and in the first year of all, when there is no earlier forecast to check ranges against
CUTS = [25, 35, 45, 55]


def known(B, name, T, years):
    """Earlier forecasts of `name` with outcomes known by T: rows, means, quantiles."""
    out = []
    for S in years:
        if S < T and os.path.exists(f"{B.keep}/runs/{name}/{S}.npz"):
            te, m, q = bench.read(name, S, B.keep)
            ok = B.yb[te] <= T
            if ok.any():
                out.append((S, te, ok, m, q))
    return out


def blend(B, T, members, now, years, pull=.15, half=8., late=None, age=None):
    """now: {member: (mean, quant)} as of T; late, age: survey (Bench.survey) and age of each row. Returns blended mean and quantiles, and the weights used."""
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
        mean[k] = mixed({n: now[n][0][k] for n in have}, w, kind)
        if kind == "amount":
            hq = [n for n in have if k in now[n][1]]
            if hq:
                t = sum(w[n] for n in hq) or 1
                wq = {n: (w[n] / t if t > 1e-6 else 1 / len(hq)) for n in hq}
                q = sum(wq[n] * now[n][1][k] for n in hq)
                q = q + (mean[k] - np.nanmean(q, 1))[:, None] * .5
                S_q = [S for S in S_ok if all(k in past[n][S][3] for n in hq)]
                grid = steps(B, k, T)
                if grid:
                    q = np.sort(q, 1)
                    lo, hi = whole(q, grid, late, .8 + missed(B, k, grid, wq, w, past, S_q, have, hq, T))
                    q[:, 1], q[:, 9] = lo, hi                  # the two that make the 80% range
                    q[:, 0], q[:, 10] = np.minimum(q[:, 0], lo), np.maximum(q[:, 10], hi)
                    quant[k] = q
                    continue
                if S_q:
                    q = stretch(B, k, q, wq, w, past, S_q, have, hq, T, age)
                else:
                    q = q[:, 5:6] + (q - q[:, 5:6]) * UNCHECKED
                for s in np.unique(late) if late is not None else ():
                    if (B.five & ~B.panel & (B.survey == s) & (B.yb <= T)).sum() < 500:
                        r = late == s
                        q[r] = q[r, 5:6] + (q[r] - q[r, 5:6]) * FRESH
                quant[k] = grounded(k, np.sort(q, 1), last=True)
    return mean, quant, used


def mixed(parts, w, kind):
    """Weighted average of the members; chances are averaged as log odds, which keeps a sure member sure."""
    if kind != "chance":
        return sum(w[n] * v for n, v in parts.items())
    z = sum(w[n] * np.log(np.clip(v, .001, .999) / (1 - np.clip(v, .001, .999))) for n, v in parts.items())
    return 1 / (1 + np.exp(-z))


# ---- outcomes in whole steps, such as health from 1 to 5: the shortest run of steps that holds 80% on average

def steps(B, k, T, most=30):
    """The values an outcome can take in each survey, from interviews up to T; None for outcomes that are not in steps."""
    out = {}
    for s in (0., 1., 2.):
        y = B.Y[k][(B.survey == s) & (B.yb <= T) & ~B.panel & ~np.isnan(B.Y[k])]
        if len(y) >= 200:
            v = np.unique(np.round(y, 3))
            if len(v) > most:
                return None
            out[s] = v
    return out or None


def whole(q, grid, late, target):
    """For each row the shortest run of steps whose chance reaches a level; the level is set so that the average chance is `target`."""
    n, lo, hi = len(q), np.empty(len(q)), np.empty(len(q))
    late = np.zeros(n) if late is None else late
    made = []
    for s in np.unique(late):
        rows = np.where(late == s)[0]
        v = grid.get(s, next(iter(grid.values())))
        edge = np.r_[v[0] - 1, (v[1:] + v[:-1]) / 2, v[-1] + 1]
        F = np.stack([np.interp(edge, np.r_[r[0] - (r[1] - r[0]) - 1e-6, r + np.arange(11) * 1e-9, r[10] + (r[10] - r[9]) + 1e-6], np.r_[0., LEVELS, 1.]) for r in q[rows]])
        F[:, 0], F[:, -1] = 0, 1
        a, b = np.triu_indices(len(v))
        p = F[:, b + 1] - F[:, a]
        order = np.lexsort((-p, np.broadcast_to(np.round(v[b] - v[a], 6), p.shape)), axis=1)         # shortest first, then the likeliest
        made.append((rows, v, a, b, p, order))
    def at(c):
        got = np.empty(n)
        for rows, v, a, b, p, order in made:
            srt = np.take_along_axis(p, order, 1)
            i = np.take_along_axis(order, (srt >= c).argmax(1)[:, None], 1)[:, 0]
            lo[rows], hi[rows], got[rows] = v[a[i]], v[b[i]], p[np.arange(len(rows)), i]
        return got.mean()
    low, high = .2, .999
    for _ in range(18):
        c = (low + high) / 2
        low, high = (c, high) if at(c) < target else (low, c)
    at(high)
    return lo - 1e-3, hi + 1e-3


def missed(B, k, grid, wq, w, past, years, have, hq, T, half=8.):
    """How far earlier ranges of this kind fell short of the 80% they were set to; recent years count more, and it leans towards zero."""
    gap, ws = [], []
    for S in years:
        te, ok, _, _ = past[have[0]][S]
        m = sum(w[n] * past[n][S][2][k] for n in have)
        p = sum(wq[n] * past[n][S][3][k] for n in hq)
        p = np.sort(p + (m - np.nanmean(p, 1))[:, None] * .5, 1)
        y = B.Y[k][te]
        g = ok & ~np.isnan(y) & np.isfinite(p[:, 5])
        if g.sum() < 100:
            continue
        lo, hi = whole(p[g], grid, B.survey[te][g], .8)
        gap.append(.8 - np.mean((y[g] >= lo) & (y[g] <= hi)))
        ws.append(.5 ** ((T - S) / half))
    return float(np.clip((np.array(ws) * np.array(gap)).sum() / (np.sum(ws) + .5), -.12, .12)) if ws else 0.


def grounded(k, q, last=False):
    """Ends of a range that are nearly nothing become nothing. Nobody can fall below such a range, so in the end its upper end
    comes down from the ninetieth to the eightieth of a hundred: it still holds eighty."""
    if k not in FLOOR:
        return q
    zero, near = FLOOR[k]
    q = np.where(q < near, zero, q)
    if last:
        r = q[:, 1] <= zero
        q[r, 9] = q[r, 8]
    return q


def stretch(B, k, q, wq, w, past, years, have, hq, T, age=None, half=8., trust=400.):
    """How much wider or narrower earlier ranges should have been, one figure per earlier year and side, averaged on the log
    scale with recent years counting more. One year's evidence is not trusted fully: the average leans towards no change.
    Each age group may differ from that, as far as its number of people allows."""
    logs, ws, own = [], [], {}
    for S in years:
        te, ok, _, _ = past[have[0]][S]
        m = sum(w[n] * past[n][S][2][k] for n in have)
        p = sum(wq[n] * past[n][S][3][k] for n in hq)
        p = p + (m - np.nanmean(p, 1))[:, None] * .5
        p = grounded(k, p)
        y = B.Y[k][te]
        g = ok & ~np.isnan(y) & np.isfinite(p[:, 5])
        if g.sum() < 100:
            continue
        c = p[g, 5]
        far = np.stack([(c - y[g]) / np.maximum(c - p[g, 1], 1e-3), (y[g] - c) / np.maximum(p[g, 9] - c, 1e-3)])
        need = lambda f: np.log(np.clip(np.quantile(f, .9, axis=1), .5, 2.))
        weight, group, whole_year = .5 ** ((T - S) / half), np.digitize(B.age[te][g], CUTS), need(far)
        logs.append(whole_year); ws.append(weight)
        for a in np.unique(group):
            n = (group == a).sum()
            if n >= 60:
                own.setdefault(a, []).append((weight * n / (n + trust), need(far[:, group == a]) - whole_year))
    if not ws:
        return q
    ws = np.array(ws)
    base = (ws[:, None] * np.array(logs)).sum(0) / (ws.sum() + .5)
    out = np.empty_like(q)
    group = np.zeros(len(q), int) if age is None else np.digitize(age, CUTS)
    for a in np.unique(group):
        near = min(own, key=lambda b: (abs(b - a), -b)) if own and age is not None else None         # nobody that old yet: the nearest age group
        more = sum(v * d for v, d in own[near]) / (sum(v for v, _ in own[near]) + .5) if near is not None else 0
        dn, up = np.exp(base + more)
        r = group == a
        out[r] = q[r, 5:6] + (q[r] - q[r, 5:6]) * np.where(np.arange(11) < 5, dn, up)
    return out


