"""The small model behind the conversation: a few answers in, a chance or a range for each outcome out.

It is fitted on the same people as the large model but only on what a person can type into a short form, with answers left
out at random, so a blank is allowed. It is exported as plain numbers that the page runs by itself (talk/futures.js).
"""
from __future__ import annotations
import json
import numpy as np
import torch
import torch.nn.functional as fn

LEVELS = [.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95]
MID = 5


def scaled(v, s):
    """log: hourly money; shift: yearly money, which can be zero."""
    if s.get("f") == "log":
        return np.log(np.maximum(v, s.get("floor", 1)))
    return np.log(np.maximum(v, 0) + 2000) if s.get("f") == "shift" else v


class Inputs:
    """spec: [{id, f: raw|log, floor?, flag: bool}]. Missing answers become 0 with their flag set."""
    def __init__(self, spec, X):
        self.spec = []
        for j, s in enumerate(spec):
            v = X[:, j]
            v = scaled(v, s)
            if np.isnan(v).all():                               # never asked before this year
                self.spec.append({**s, "m": 0., "s": 1., "lo": 0., "hi": 1.})
                continue
            lo, hi = np.nanpercentile(v, [.2, 99.8])
            v = np.clip(v, lo, hi)
            self.spec.append({**s, "m": float(np.nanmean(v)), "s": float(np.nanstd(v) + 1e-6), "lo": float(lo), "hi": float(hi)})

    def __call__(self, X, drop=0., rng=None):
        """drop: how often answers are hidden while fitting. Most rows lose none, some a few, a few nearly all,
        because that is how people fill in forms."""
        n, hide = len(X), {}
        if drop:
            rate = rng.choice([0, .2, .6, 1.], n, p=[1 - 4 * drop, 2 * drop, drop, drop])
            hide = {s["id"]: rng.random(n) < rate for s in self.spec if s["flag"]}
        at = {s["id"]: j for j, s in enumerate(self.spec)}
        out = []
        for j, s in enumerate(self.spec):
            v = scaled(X[:, j].astype(float), s)
            v = np.clip(v, s["lo"], s["hi"])
            gone = np.isnan(v)
            if s["id"] in hide:
                gone = gone | hide[s["id"]]
            if "needs" in s:      # pay does not apply to someone known not to have worked: that is an answer, not a blank
                other = X[:, at[s["needs"]]]
                never = (other == 0) & ~hide.get(s["needs"], np.zeros(n, bool))
                out.append(np.where(gone | never, 0, (v - s["m"]) / s["s"]))
                out.append((gone & ~never).astype(float))
                continue
            out.append(np.where(gone, 0, (v - s["m"]) / s["s"]))
            if s["flag"]:
                out.append(gone.astype(float))
        return np.stack(out, 1).astype(np.float32)


def quantiles(raw):
    """raw: rows x 11 -> increasing quantiles."""
    up, down = fn.softplus(raw[:, MID + 1:]).cumsum(1), fn.softplus(raw[:, :MID]).flip(1).cumsum(1).flip(1)
    m = raw[:, MID:MID + 1]
    return torch.cat([m - down, m, m + up], 1)


def loss_of(out, ys, T, M, W=None):
    tau = torch.tensor(LEVELS)
    total = 0.
    for k, y in enumerate(ys):
        m = M[:, k]
        if not m.any():
            continue
        t = T[m, k]
        if y["kind"] == "odds":
            l = fn.binary_cross_entropy_with_logits(out[m, y["at"]], t, reduction="none")
        else:
            d = t[:, None] - quantiles(out[m, y["at"]:y["at"] + 11])
            l = 2 * torch.maximum(tau * d, (tau - 1) * d).mean(1)
        total = total + (l.mean() if W is None else (l * W[m]).sum() / W[m].sum())
    return total


def ahead(shift, rule):
    """The level the coming years are taken to have, from the shift of each year so far (last year last).
    rule: a number n, the average of the last n years; or ("trend", h), a straight line through the last ten, read h years on."""
    if isinstance(rule, (int, float)):
        return float(shift[-int(rule):].mean())
    v = shift[-10:]
    slope, now = np.polyfit(np.arange(len(v)) - len(v) + 1., v, 1)
    return float(now + slope * rule[1])


def fit(X, Y, spec, ys, fold, k=5, width=(96, 64), epochs=14, batch=2048, lr=3e-3, drop=.08, weight=None, threads=2, year=None, cycle=10, loose=.25, trees=False, level=None):
    """Y: rows x outcomes on the scale of the outcome (logs taken for f == 'log'), NaN where unknown.
    year: the year each outcome was reported. Good and bad years then get their own shift for each outcome (its size is held back by
    `loose`), so that a recession is not taken for how life goes; forecasts use the average shift of the last `cycle` years.
    Years in which nobody was interviewed do not count.
    level: {outcome: rule} for outcomes whose coming years should be taken to have another level than that average, see ahead(). Then
    model["moved"] holds the shift of each row's own year, which calibrate() needs beside the out-of-fold outputs.
    Returns the exportable model and out-of-fold raw outputs per row (standardised scale)."""
    torch.set_num_threads(threads)
    ys = [dict(y) for y in ys]
    at = 0
    for j, y in enumerate(ys):
        y["at"] = at
        at += 1 if y["kind"] == "odds" else 11
        if y["kind"] == "span":
            y["m"], y["s"] = float(np.nanmean(Y[:, j])), float(np.nanstd(Y[:, j]))
    S = np.stack([Y[:, j] if y["kind"] == "odds" else (Y[:, j] - y["m"]) / y["s"] for j, y in enumerate(ys)], 1)
    ins = Inputs(spec, X)
    oof, nets, shifts, moved = np.full((len(X), at), np.nan), [], [], np.zeros((len(X), at), np.float32)
    moves = torch.zeros(at)                                     # what a year may shift: a chance, or the middle of a range
    for y in ys:
        moves[y["at"] + (0 if y["kind"] == "odds" else MID)] = 1.
    if year is not None:
        first, last = int(year.min()), int(year.max())
        when = torch.from_numpy((year - first).astype(np.int64))
        have = np.bincount(when.numpy(), minlength=last - first + 1) > 0
    for f in range(k):
        torch.manual_seed(f)
        g = np.random.default_rng(f)
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        sizes = [ins(X[:2]).shape[1], *width, at]
        W = [torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])]
        run = lambda x: _forward(W, x)
        par = [p for l in W for p in l.parameters()]
        groups = [dict(params=par, weight_decay=.01)]
        if year is not None:
            E = torch.zeros(last - first + 1, at, requires_grad=True)
            groups.append(dict(params=[E], weight_decay=0.))
            hold = 1 / (2 * loose ** 2 * (len(tr) if weight is None else float(weight[tr].sum())))
        opt = torch.optim.AdamW(groups, lr=lr)
        steps = epochs * (len(tr) // batch + 1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.2)
        T, M = torch.from_numpy(np.nan_to_num(S[tr]).astype(np.float32)), torch.from_numpy(~np.isnan(S[tr]))
        WT = None if weight is None else torch.from_numpy(weight[tr].astype(np.float32))
        for e in range(epochs):
            A = torch.from_numpy(ins(X[tr], drop, g))
            for i in np.array_split(g.permutation(len(tr)), len(tr) // batch + 1):
                i = torch.from_numpy(i)
                o = run(A[i]) if year is None else run(A[i]) + E[when[tr][i]] * moves
                l = loss_of(o, ys, T[i], M[i], None if WT is None else WT[i])
                if year is not None:
                    l = l + hold * (E ** 2).sum()
                opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if year is not None:                                    # the usual year goes into the last layer, so the exported model stays as it is
            with torch.no_grad():
                usual = E[-cycle:][torch.from_numpy(have[-cycle:])].mean(0)
                for y in ys:
                    if level and y["id"] in level:
                        c = y["at"] + (0 if y["kind"] == "odds" else MID)
                        usual[c] = ahead(E[have, c].numpy(), level[y["id"]])
                W[-1].bias += usual * moves
                shifts.append(((E - usual) * moves).numpy())
                moved[va] = shifts[-1][when[va].numpy()]
        with torch.no_grad():
            if len(va):
                oof[va] = run(torch.from_numpy(ins(X[va]))).numpy()
        nets.append([(l.weight.detach().numpy().copy(), l.bias.detach().numpy().copy()) for l in W])
    model = dict(spec=ins.spec, ys=ys, nets=nets, inputs=ins, moved=moved, shifts=shifts, first=int(year.min()) if year is not None else None)
    if trees:
        model["trees"], extra = grow(X, S, ys, spec, fold, k, weight, None if year is None else (year - first).astype(int), shifts)
        for f in range(k):
            va = np.where(fold == f)[0]
            if len(va):
                oof[va] = join([oof[va]], ys, extra[va])[0]
    return model, oof


# ---- the other half: small boosted trees on the same answers, averaged with the networks

GROW = dict(learning_rate=.08, num_leaves=14, min_data_in_leaf=150, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, lambda_l2=20., max_bin=63, verbosity=-1, num_threads=1, force_col_wise=True)


def hidden(X, spec, g, drop=.08):
    """The answers with some hidden at random, because people leave out questions: most rows lose none, some a few, a few nearly all."""
    Z, rate = X.copy(), g.choice([0, .2, .6, 1.], len(X), p=[1 - 4 * drop, 2 * drop, drop, drop])
    for c, s in enumerate(spec):
        if s["flag"]:
            Z[g.random(len(X)) < rate, c] = np.nan
    return Z


def grow(X, S, ys, spec, fold, k, weight, year, shifts, rounds=110, most=140000, drop=.08):
    """Per outcome k small boosted-tree fits, each without a fold. They take the answers as typed; hidden and missing ones are blank.
    What the networks found about good and bad years is taken out first. Returns the trees and what left-out rows get from them."""
    import lightgbm as lgb
    out, extra = [], np.full((len(X), len(ys)), np.nan)
    for j, y in enumerate(ys):
        made = []
        for f in range(k):
            if (~np.isnan(S[:, j])).sum() < 2000:                # hardly asked by then: the networks alone
                break
            g = np.random.default_rng(100 * j + f)
            r = np.where((fold != f) & ~np.isnan(S[:, j]))[0]
            if len(r) > most:
                w = weight[r] if weight is not None else np.ones(len(r))
                r = np.sort(r[np.argpartition(g.exponential(size=len(r)) / w, most)[:most]])      # drawn in proportion to their weight
                w = None
            else:
                w = None if weight is None else weight[r]
            Z = hidden(X[r], spec, g, drop)
            c = y["at"] + (0 if y["kind"] == "odds" else MID)
            off = np.zeros(len(r)) if year is None else shifts[f][year[r], c].astype(float)
            t = S[r, j]
            if y["kind"] == "odds":
                base = float(np.log((t.mean() + .01) / (1.01 - t.mean())))
                d = lgb.Dataset(Z, t, weight=w, init_score=base + off, params=dict(max_bin=63, verbosity=-1))
                b = lgb.train(dict(GROW, objective="binary", seed=f), d, rounds)
            else:
                base = float(t.mean())
                b = lgb.train(dict(GROW, objective="regression", seed=f), lgb.Dataset(Z, t - off - base, weight=w, params=dict(max_bin=63, verbosity=-1)), rounds)
            made.append(dict(base=base, trees=flat(b)))
            va = np.where(fold == f)[0]
            if len(va):
                extra[va, j] = base + b.predict(X[va], raw_score=True)
            del b
        out.append(made)
    return out, extra


def flat(b):
    """A booster as plain lists: for each tree [feature, threshold, blank goes left, right child] per split in reading order, leaves as [value]."""
    out = []
    for t in b.dump_model()["tree_info"]:
        nodes = []

        def walk(n):
            if "leaf_value" in n:
                nodes.append([float(f"{n['leaf_value']:.4g}")])
                return
            at = len(nodes)
            nodes.append(None)
            walk(n["left_child"])
            right = len(nodes)
            walk(n["right_child"])
            nodes[at] = [n["split_feature"], float(f"{n['threshold']:.6g}"), int(n["default_left"] and n["missing_type"] != "None" or n["missing_type"] == "None"), right]
        walk(t["tree_structure"])
        out.append(nodes)
    return out


def climb(made, X):
    """What the trees of one outcome say, averaged over the fits; from the plain lists, as the page does it."""
    if not made:
        return np.full(len(X), np.nan)
    tot = np.zeros(len(X))
    for m in made:
        v = np.full(len(X), m["base"])
        for nodes in m["trees"]:
            at, todo = np.zeros(len(X), int), np.arange(len(X))
            while len(todo):
                here = at[todo]
                leaf = np.array([len(nodes[i]) == 1 for i in range(len(nodes))])[here]
                v[todo[leaf]] += np.array([n[0] if len(n) == 1 else 0. for n in nodes])[here[leaf]]
                todo, here = todo[~leaf], here[~leaf]
                if not len(todo):
                    break
                F, T, L, R = (np.array([n[q] if len(n) > 1 else 0 for n in nodes]) for q in range(4))
                x = X[todo, F[here].astype(int)]
                left = np.where(np.isnan(x), L[here] == 1, x <= T[here])
                at[todo] = np.where(left, here + 1, R[here])
        tot += v / len(made)
    return tot


def join(outs, ys, extra, share=.5):
    """Networks and trees averaged: chances on the logit scale; a range moves by the difference of the two middles."""
    outs = [o.copy() for o in outs]
    for j, y in enumerate(ys):
        if np.isnan(extra[:, j]).all():
            continue
        if y["kind"] == "odds":
            for o in outs:
                o[:, y["at"]] = (1 - share) * o[:, y["at"]] + share * extra[:, j]
        else:
            q = np.mean([quantiles(torch.from_numpy(np.asarray(o[:, y["at"]:y["at"] + 11], np.float32))).numpy() for o in outs], 0)
            for o in outs:
                o[:, y["at"] + MID] += share * (extra[:, j] - q @ MEAN)
    return outs


MEAN = np.array([.075, .075, .1, .1, .1, .1, .1, .1, .1, .075, .075])   # the mean from the eleven quantiles


def _forward(W, x):
    for i, l in enumerate(W):
        x = l(x)
        if i < len(W) - 1:
            x = fn.silu(x)
    return x


def raw(model, X):
    """Mean raw output of the five networks (chances: mean logit; ranges: mean of the quantiles)."""
    x = torch.from_numpy(model["inputs"](X))
    outs = []
    with torch.no_grad():
        for n in model["nets"]:
            h = x
            for i, (w, b) in enumerate(n):
                h = h @ torch.from_numpy(w).T + torch.from_numpy(b)
                if i < len(n) - 1:
                    h = fn.silu(h)
            outs.append(h)
    outs = [o.numpy() for o in outs]
    if model.get("trees"):
        outs = join(outs, model["ys"], np.stack([climb(m, X) for m in model["trees"]], 1))
    if model.get("larger"):                                               # a third member, see today.larger()
        outs = join(outs, model["ys"], np.stack([climb(m, X) for m in model["larger"]], 1), model["share"])
    return outs


def read(model, outs, y, age=None, calibrated=True, gap=5.):
    """Chance per row, or quantiles per row on the outcome's own (log) scale. age and gap, the years ahead: needed where the chances were lined up by them
    (today.line_up)."""
    if y["kind"] == "odds":
        z = np.mean([o[:, y["at"]] for o in outs], 0)
        a, b = (y.get("a", 1), y.get("b", 0)) if calibrated else (1, 0)
        if calibrated and y.get("by_age"):
            b = b + y["by_age"] * tens(age)
        if calibrated and y.get("by_gap"):
            b = b + y["by_gap"] * (np.asarray(gap, float) - 5)
        return 1 / (1 + np.exp(-(a * z + b)))
    q = np.mean([quantiles(torch.from_numpy(np.asarray(o[:, y["at"]:y["at"] + 11], np.float32))).numpy() for o in outs], 0)
    if calibrated and "stretch" in y:
        m = q[:, MID:MID + 1]
        q = np.where(np.arange(11) < MID, m + (q - m) * y["stretch"][0], m + (q - m) * y["stretch"][1])
    q = q * y["s"] + y["m"]
    if calibrated and (y.get("move") or y.get("by_age")):                 # the level, lined up like the chances
        q = q + y.get("move", 0.) + (y["by_age"] * tens(age)[:, None] if y.get("by_age") else 0.)
    return q


def tens(age):
    """Ages in tens of years from 26 on; the shift by age stops at 16 and 36, the ages it was found for."""
    return (np.clip(np.asarray(age, float), 16, 36) - 26) / 10


def line_up(z, t, sweeps=25, weight=None):
    """Slope and shift that make the chances 1 / (1 + exp(-(a z + b))) agree with what happened (Newton steps)."""
    a, b, c = 1., 0., 1. if weight is None else weight
    for _ in range(sweeps):
        p = 1 / (1 + np.exp(-np.clip(a * z + b, -30, 30)))
        w = c * np.maximum(p * (1 - p), 1e-6)
        g = np.array([(c * (p - t) * z).sum(), (c * (p - t)).sum()])
        H = np.array([[(w * z * z).sum(), (w * z).sum()], [(w * z).sum(), w.sum()]]) + 1e-6 * np.eye(2)
        d = np.linalg.solve(H, g)
        a, b = a - d[0], b - d[1]
        if np.abs(d).max() < 1e-8:
            break
    return float(a), float(b)


def share(v, q, weight=None):
    """The value below which a share q of the (weighted) rows lies."""
    if weight is None:
        return float(np.quantile(v, q))
    s = np.argsort(v)
    w = weight[s]
    return float(np.interp(q, (np.cumsum(w) - w / 2) / w.sum(), v[s]))


def calibrate(model, oof, Y, weight=None):
    """On left-out families: line up chances with what happened, and stretch each side of the range to hold 10% beyond it. weight: how much each row counts."""
    for j, y in enumerate(model["ys"]):
        ok = ~np.isnan(Y[:, j]) & ~np.isnan(oof[:, y["at"]])
        if y["kind"] == "odds":
            y["a"], y["b"] = line_up(oof[ok, y["at"]], Y[ok, j], weight=None if weight is None else weight[ok])
        else:
            q = quantiles(torch.from_numpy(oof[ok, y["at"]:y["at"] + 11].astype(np.float32))).numpy()
            t = (Y[ok, j] - y["m"]) / y["s"]
            lo, hi = (q[:, MID] - t) / (q[:, MID] - q[:, 1]), (t - q[:, MID]) / (q[:, 9] - q[:, MID])
            y["stretch"] = [share(lo, .9, None if weight is None else weight[ok]), share(hi, .9, None if weight is None else weight[ok])]


def export(model, path, meta, digits=4):
    r = lambda a: [round(float(v), digits) for v in np.asarray(a).ravel()]
    keep = lambda y: {k: v for k, v in y.items() if k not in ("inputs",)}
    d = {**meta, "levels": LEVELS, "x": model["spec"], "y": [keep(y) for y in model["ys"]],
         "nets": [{"layers": [{"w": r(w.T), "b": r(b)} for w, b in n]} for n in model["nets"]]}
    if model.get("trees"):                                      # one row of numbers per tree: splits are 4 long, leaves 1 (see talk/futures.js)
        plain = lambda all_: [[{"base": round(m["base"], 4), "t": [[v for n in t for v in (n if len(n) == 4 else [-1, n[0]])] for t in m["trees"]]} for m in made] for made in all_]
        d["trees"] = plain(model["trees"])
        if model.get("larger"):
            d["larger"], d["share"] = plain(model["larger"]), model["share"]
    json.dump(d, open(path, "w"), separators=(",", ":"))
    return d
