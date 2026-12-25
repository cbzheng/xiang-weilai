"""Boosted trees on the bench (LightGBM), as one member of the large model.

    python -m lives.run_trees <T> [name]

1. Smooth forecasts. One ridge regression with shared terms forecasts every outcome at once. It follows a trend in age in a
   straight line past the ages seen, which trees cannot. Every fit row is forecast by a fit without its family.
2. Trees, six fits per outcome, each leaving out a sixth of the families, drawing its own rows (recent years more often) and
   grown in its own way (STYLES). Most also see the smooth forecasts of all outcomes, some start from this outcome's own.
3. A second small regression turns the smooth forecasts of all outcomes, age, gap and sex into a forecast of this one
   (logistic for chances). It is averaged with the trees, by as much as it helped for left-out families, held back by a third.
4. Ranges for amounts: what happened to left-out people with a similar forecast and a similar expected miss. Yearly amounts of
   zero are spread over a small interval first. For answers in whole steps (health, job satisfaction, mood) a range is the
   shortest run of steps with at least a certain chance, and that chance is set so that 80% ranges hold 80% on average.
"""
from __future__ import annotations
import sys
import time
import numpy as np
import lightgbm as lgb
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from . import bench, model as M
from .pick import Wide, quick
from .stack import anchor

P = dict(learning_rate=.08, num_leaves=31, min_data_in_leaf=60, feature_fraction=.4, bagging_fraction=.7, bagging_freq=1, lambda_l2=10., path_smooth=5., verbosity=-1)
STATE = ("work_last", "partner_last", "married_last", "kids_last", "student_last", "owner_last", "earnings_last", "income_last", "school_last", "health_last", "mood_last", "jobsat_last", "pay_last", "hoursyear_last")
STEPS, FLOOR = ("health", "jobsat", "mood"), ("earnings", "income", "hoursyear")
FIRST = ("age", "gap", "woman")
BINS = dict(max_bin=95, verbosity=-1, force_col_wise=True)
# sees: with the smooth forecasts as inputs; starts: from this outcome's smooth forecast; random: split points drawn at random;
# two: the chance of any, then how much; robust: far misses count less; plain: without the smooth forecasts.
STYLES = dict(chance=("sees", "starts", "random", "sees", "starts", "plain"), amount=("robust", "starts", "random", "sees", "starts", "plain"),
              floor=("two", "starts", "random", "sees", "starts", "plain"))
ROUNDS = dict(sees=60, starts=40, random=110, two=100, robust=100, plain=80)


def drawn(w, n, g):
    """n rows without replacement, in proportion to weight; all rows with weight if there are fewer."""
    if n >= (w > 0).sum():
        return np.where(w > 0)[0]
    return np.sort(np.argpartition(g.exponential(size=len(w)) / np.maximum(w, 1e-12), n)[:n])


def bends(v, step, lo, hi):
    k = np.arange(14., 66., step)
    return k[(k > np.percentile(v, lo)) & (k < np.percentile(v, hi))]


class Smooth:
    """Ridge regressions for all outcomes on shared terms, k fits each leaving out one part of the families."""
    def __init__(self, W, cols, rows, Y, fold, k, lams=(1000., 3000., 10000.)):
        self.W, self.cols, self.k, self.names = W, np.asarray(cols), k, list(Y)
        A = self._terms(W.X(rows, cols))
        f, five, p = fold[rows], W.five[rows], A.shape[1]
        L = np.stack([Y[n][rows] for n in self.names], 1)
        ok = ~np.isnan(L)
        self.mu = np.array([L[ok[:, j], j].mean() for j in range(L.shape[1])], np.float32)
        self.sd = np.array([L[ok[:, j], j].std() + 1e-6 for j in range(L.shape[1])], np.float32)
        Z = np.where(ok, (L - self.mu) / self.sd, 0).astype(np.float32)
        self.B, self.lam, todo = np.zeros((k, p, len(self.names)), np.float32), {}, list(range(len(self.names)))
        while todo:                                              # outcomes known for nearly the same rows share the heavy step
            a = max(todo, key=lambda j: ok[:, j].sum())
            g = [j for j in todo if (ok[:, j] & ok[:, a]).sum() > .96 * (ok[:, j] | ok[:, a]).sum()]
            todo = [j for j in todo if j not in g]
            use, G, c = ok[:, g].any(1), np.zeros((k, p, p)), np.zeros((k, p, len(g)))
            for h in range(k):
                i = np.where(use & (f == h))[0]
                for s in range(0, len(i), 20000):
                    q = A[i[s:s + 20000]]
                    G[h] += q.T @ q
                    c[h] += q.T @ Z[np.ix_(i[s:s + 20000], g)]
            err, fits = np.zeros((len(lams), len(g))), []
            for n, l in enumerate(lams):
                R = np.diag(np.r_[np.full(p - 1, l), 1e-6])
                fits.append(np.stack([np.linalg.solve(G.sum(0) - G[h] + R, c.sum(0) - c[h]) for h in range(k)]).astype(np.float32))
                for h in range(k):
                    i = np.where(use & (f == h) & five)[0]
                    err[n] += ((A[i] @ fits[n][h] - Z[np.ix_(i, g)]) ** 2 * ok[np.ix_(i, g)]).sum(0)
            for m, j in enumerate(g):                            # the strength that forecasts left-out families best
                b = int(err[:, m].argmin())
                self.B[:, :, j], self.lam[self.names[j]] = fits[b][:, :, m], lams[b]

    def _terms(self, X):
        ix = {self.W.names[c]: i for i, c in enumerate(self.cols)}
        self.ia, self.ig, self.iw = (ix[c] for c in FIRST)
        self.m, self.s, miss = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6, np.isnan(X).mean(0)
        self.num = np.array([j for j in range(X.shape[1]) if j not in (self.ia, self.ig) and self.s[j] > 1e-5 and miss[j] < .999])
        flags = {np.isnan(X[:20000, j]).tobytes(): j for j in np.where((miss > .01) & (miss < .99))[0][::-1]}
        self.gone = np.array(sorted(flags.values()), int)        # one flag for answers that are always missing together
        a, t = X[:, self.ia], X[:, self.ia] + X[:, self.ig]
        self.ka, self.kt, self.am, self.tm = bends(a, 4., 4, 94), bends(t, 4., 4, 94), float(a.mean()), float(t.mean())
        self.state, self.ps = [ix[c] for c in STATE if c in ix], None
        A = self._design(X)
        self.ps = A[:: max(1, len(X) // 30000)].std(0) + 1e-3
        self.ps[-1] = 1.
        return np.divide(A, self.ps, out=A)

    def _design(self, X):
        """Inputs standardised, a flag per missing answer, age now and age then with bends; these also by sex and by today's main states."""
        Z = np.clip((X - self.m) / self.s, -4, 4).astype(np.float32)
        g = np.isnan(Z)
        Z = np.nan_to_num(Z, copy=False)
        a, gap = X[:, self.ia], X[:, self.ig]
        t = a + gap
        A = np.stack([(a - self.am) / 10, (t - self.tm) / 10, np.log(np.maximum(gap, .25)), gap / 5] + [np.maximum(a - k, 0) / 10 for k in self.ka]
                     + [np.maximum(t - k, 0) / 10 for k in self.kt], 1).astype(np.float32)
        sex = Z[:, [self.iw]]
        out = [Z[:, self.num], g[:, self.gone].astype(np.float32), A, A * sex]
        for j in self.state:
            out += [Z[:, [j]] * A[:, :4], Z[:, [j]] * sex]
        out = np.hstack(out + [np.ones((len(X), 1), np.float32)])
        return out if self.ps is None else np.divide(out, self.ps, out=out)

    def __call__(self, rows, fold=None):
        """Forecasts (rows x outcomes): by the fit that left the row's family out if folds are given, else by the average fit."""
        out = np.empty((len(rows), len(self.names)), np.float32)
        for s in range(0, len(rows), 25000):
            A, e = self._design(self.W.X(rows[s:s + 25000], self.cols)), slice(s, s + 25000)
            if fold is None:
                out[e] = A @ self.B.mean(0)
            else:
                for h in range(self.k):
                    i = np.where(fold[e] == h)[0]
                    out[s + i] = A[i] @ self.B[h]
        return out * self.sd + self.mu


def solve(A, y, lam, chance, sweeps=12):
    """Ridge or logistic regression; the last column is the constant."""
    p = A.shape[1]
    R = np.r_[np.full(p - 1, lam), 1e-6]
    if not chance:
        return np.linalg.solve((A.T @ A).astype(float) + np.diag(R), (A.T @ y).astype(float))
    b = np.r_[np.zeros(p - 1), logit(np.clip(y.mean(), 1e-4, 1 - 1e-4))]
    loss = lambda e, v: float((np.logaddexp(0, e) - y * e).sum(dtype=float) + .5 * (R * v * v).sum())
    e = A @ b.astype(np.float32)
    now = loss(e, b)
    for _ in range(sweeps):
        q = expit(e)
        d = np.linalg.solve(((A * np.maximum(q * (1 - q), 1e-3)[:, None]).T @ A).astype(float) + np.diag(R), (A.T @ (y - q)).astype(float) - R * b)
        for s in (1., .5, .25, .12, .06):                        # shorter steps until the fit improves
            e1 = A @ (b + s * d).astype(np.float32)
            new = loss(e1, b + s * d)
            if new < now:
                break
        else:
            break
        done = now - new < 1e-5 * abs(now)
        b, e, now = b + s * d, e1, new
        if done:
            break
    return b


class Second:
    """One outcome from the smooth forecasts of all, age, gap and sex. Past the ages seen a trend goes on at half speed."""
    def __init__(self, F, y, chance, lam=100., damp=.5):
        self.chance, self.damp = chance, damp
        own, S, age, gap, woman, late = F
        t = age + gap
        self.kt, self.am, self.top = bends(t, 5., 5, 92), t.mean(), np.percentile(t, 99.5)
        self.m, self.s, self.om, self.os, self.ps = S.mean(0), S.std(0) + 1e-6, own.mean(), own.std() + 1e-6, 1.
        A = self._design(*F)
        self.ps = np.r_[A[:, :-1].std(0) + 1e-3, 1.]
        self.mu, self.sd = (0., 1.) if chance else (float(y.mean()), float(y.std()))
        self.b = solve(A / self.ps.astype(np.float32), ((y - self.mu) / self.sd).astype(np.float32), lam, chance)

    def _design(self, own, S, age, gap, woman, late):
        t = age + gap
        t = np.where(t > self.top, self.top + self.damp * (t - self.top), t)
        z = np.clip((own - self.om) / self.os, -4, 4)[:, None]
        A = np.stack([(t - self.am) / 10, np.log(np.maximum(gap, .25)), gap / 5] + [np.maximum(t - k, 0) / 10 for k in self.kt], 1)
        s, l = (woman - .5)[:, None], (late - .5)[:, None]
        return np.hstack([logit(np.clip(own, .004, .996))[:, None] if self.chance else z, z, z ** 2 / 3, np.maximum(z - 1, 0), np.maximum(-1 - z, 0),
                          np.clip((S - self.m) / self.s, -4, 4), A, A * s, z * A, s, l, z * s, z * l, np.ones((len(own), 1))]).astype(np.float32)

    def __call__(self, F):
        q = (self._design(*F) / self.ps) @ self.b
        return expit(q) if self.chance else q * self.sd + self.mu


def grow(style, X, y, start, chance, threads, seed):
    """One fit in one style. Returns forecast(X, start)."""
    p = {**P, **BINS, "objective": "binary" if chance else "regression", "num_threads": threads, "seed": seed, "extra_trees": style == "random"}
    fit = lambda A, z, e=None, **k: lgb.train({**p, **k}, lgb.Dataset(A, z, init_score=e, params=BINS), ROUNDS[style])
    if style == "two":
        lo = y.min()
        some = y > lo + 1e-6
        a, b = fit(X, some.astype(float), objective="binary"), fit(X[some], (y - start)[some])
        return lambda Z, s: lo + a.predict(Z, num_threads=threads) * (b.predict(Z, num_threads=threads) + s - lo)
    if chance and style == "starts":
        e = lambda s: logit(np.clip(s, .004, .996))
        m = fit(X, y, e(start))
        return lambda Z, s: expit(m.predict(Z, raw_score=True, num_threads=threads) + e(s))
    z = y if chance else y - start
    if style == "robust":
        m = fit(X, z, objective="huber", alpha=float(max(3 * np.median(np.abs(z - np.median(z))), .3 * z.std())))
        lean = float((z - m.predict(X, num_threads=threads)).mean())
        return lambda Z, s: m.predict(Z, num_threads=threads) + s + lean
    m = fit(X, z)
    return lambda Z, s: m.predict(Z, num_threads=threads) + (0. if chance else s)


# ---- ranges
def smear(y, late, k, g):
    """Answers in whole steps spread evenly over their step, amounts of zero over a small interval."""
    y = y.astype(float).copy()
    if k in STEPS:
        for s in np.unique(late):
            i = late == s
            h = np.median(np.diff(np.unique(y[i]))) / 2 if len(np.unique(y[i])) > 1 else 0
            y[i] += g.uniform(-h, h, i.sum())
    elif k in FLOOR:
        z = y <= y.min() + 1e-6
        y[z] += g.uniform(-1, 1, z.sum()) * .05 * y.std()
    return y


def spread(F, miss, w, fold, threads, k=3, seed=0):
    """How large the miss tends to be: a small tree model, each row by a fit without its family. Returns it for the rows and for new ones."""
    p = dict(objective="regression", learning_rate=.1, num_leaves=12, min_data_in_leaf=min(200, len(miss) // 40), feature_fraction=.6, bagging_fraction=.7, bagging_freq=1,
             lambda_l2=10., max_bin=63, verbosity=-1, num_threads=threads, seed=seed)
    out, ms, least = np.zeros(len(miss)), [], .15 * np.average(np.abs(miss), weights=w)
    for h in range(k):
        i = fold % k != h
        ms.append(lgb.train(p, lgb.Dataset(F[i], np.abs(miss[i]), weight=w[i], params=dict(max_bin=63, verbosity=-1)), 60))
        out[~i] = ms[-1].predict(F[~i], num_threads=threads)
    return np.maximum(out, least), lambda G: np.maximum(np.mean([m.predict(G, num_threads=threads) for m in ms], 0), least)


def alike(m, s, mt, st, w, n=600):
    """For each new row the n left-out rows whose forecast m and expected miss s rank closest to its own, and what each counts."""
    a, b, n = np.sort(m), np.sort(s), max(100, min(n, len(m) // 8))
    at = lambda u, v: np.stack([np.searchsorted(a, u), np.searchsorted(b, v)], 1) / len(m)
    d, i = cKDTree(at(m, s)).query(at(mt, st), k=n)
    return i, w[i] * np.maximum(1 - (d / (d[:, -1:] + 1e-9)) ** 2, .02)


def quantiles(v, w, levels):
    """Weighted quantiles of each row of v."""
    o = np.argsort(v, 1)
    v, w = np.take_along_axis(v, o, 1), np.take_along_axis(w, o, 1)
    c = (np.cumsum(w, 1) - .5 * w) / w.sum(1, keepdims=True)
    return np.array([np.interp(levels, a, b) for a, b in zip(c, v)])


def shortest(v, w, levels):
    """For each row of v and each level the shortest interval holding at least that share of the weight: rows x levels x 2."""
    o, out = np.argsort(v, 1), np.empty((len(v), len(levels), 2))
    for r in range(len(v)):
        x, c = v[r, o[r]], np.cumsum(w[r, o[r]])
        c = np.r_[0, c / c[-1]]
        for j, q in enumerate(levels):
            e = np.searchsorted(c, c[:-1] + q - 1e-9)            # first place where the weight from each start reaches the level
            ok = e <= len(x)
            i = np.where(ok)[0]
            h = i[np.argmin(x[e[i] - 1] - x[i])]
            out[r, j] = x[h], x[e[h] - 1]
    return out


def ranges(k, m, y, F, w, fold, late, mt, Ft, threads, g):
    """Eleven quantiles for the new rows from left-out rows: forecasts m, outcomes y, inputs F."""
    lo, hi, ys = y.min(), y.max(), smear(y, late, k, g)
    s, size = spread(F, y - m, w, fold, threads)
    st, z = size(Ft), (ys - m) / s
    i, c = alike(m, s, mt, st, w)
    move = lambda i, m, s: m[:, None] + s[:, None] * z[i]
    q, e = np.sort(quantiles(move(i, mt, st), c, bench.LEVELS), 1), 1e-3 * (hi - lo)
    if k in STEPS:
        t = drawn(w, 3000, g)                                    # left-out people on whom the chance a range must hold is set
        rest = np.setdiff1d(np.arange(len(m)), t)
        j, d = alike(m[rest], s[rest], m[t], s[t], w[rest])
        tries = np.arange(.05, 1., .05)
        R = shortest(move(rest[j], m[t], s[t]), d, tries)
        held = ((y[t][:, None] >= R[:, :, 0] - e) & (y[t][:, None] <= R[:, :, 1] + e)).mean(0)
        want = 1 - 2 * bench.LEVELS[:5]
        level = np.clip(np.interp(want, np.maximum.accumulate(held), tries), .02, .98)
        R = shortest(move(i, mt, st), c, level)
        for a in range(4, -1, -1):                               # from the inside out, each range holding the one before
            q[:, a], q[:, 10 - a] = np.minimum(R[:, a, 0], q[:, a + 1]), np.maximum(R[:, a, 1], q[:, 9 - a])
        q = np.clip(q, lo, hi)
        q[:, :5] -= e
        q[:, 6:] += e
    return np.maximum(np.where(q <= lo + e, lo - e, q), lo - e)


def run(B, T, tr, te, bags=6, half=10., other=.4, threads=1, only=None, seed=5, most=100000, each=60000, n=60, say=None, keep=None):
    g, W = np.random.default_rng(seed), Wide(B)
    five, w0 = B.five[tr], np.where(B.five[tr], 1., other) * .5 ** ((T - B.yb[tr]) / half)
    fold, woman = M.folds(B.fam[tr], bags, seed), B.o["woman"].to_numpy(float)
    names = [k for k in B.kinds if (~np.isnan(B.Y[k][tr])).sum() >= 1000]
    steady = np.array([c not in ("seen", "since") and not c.endswith(("_old", "_n")) for c in W.names])      # not what only moves on with the calendar
    picks = {k: v[steady[v]][:n] for k, v in quick(W, T, tr, names, n + 20, threads=threads).items()}
    cols = sorted(({int(i) for v in picks.values() for i in v[:30]} | {W.names.index(c) for c in STATE + FIRST if c in W.names}) - {W.names.index("late"), W.names.index("age_then")})
    where = np.full(len(B.a), -1)
    where[tr] = fold
    smooth = Smooth(W, cols, tr[drawn(w0, most, g)], {k: B.Y[k] for k in names}, where, bags)
    S, St = smooth(tr, fold), smooth(te)
    mean, quant = {}, {}
    for j, k in enumerate(names):
        if only and k not in only:
            continue
        chance, y = B.kinds[k] == "chance", B.Y[k][tr].astype(float)
        ok = ~np.isnan(y)
        r, y, w, f, s = tr[ok], y[ok], w0[ok], fold[ok], S[ok]
        facts = lambda rows, v: (v[:, j], v, B.age[rows], B.gap[rows], woman[B.a[rows]], B.late[rows])
        judged = five[ok] if five[ok].sum() > 500 else np.ones(len(r), bool)
        i = drawn(w, each, g)
        second = Second(facts(r[i], s[i]), y[i], chance)
        c, new, left, seen = picks[k], [], [], []
        Xt = np.c_[W.X(te, c), St]
        if not chance:
            mid = np.nanmedian(y)
            a0, a0t = (np.where(np.isnan(v), mid, v) for v in (anchor(B.o, B.a[r], k), anchor(B.o, B.a[te], k)))
        for b, style in enumerate(STYLES["chance" if chance else "floor" if k in FLOOR else "amount"]):
            own = chance or style == "starts"
            start, bt, use = s[:, j] if own else a0, St[:, j] if own else a0t, len(c) if style == "plain" else Xt.shape[1]
            see = lambda i: np.c_[W.X(r[i], c), s[i]][:, :use]
            i = np.where(f != b)[0]
            i = i[drawn(w[i], each, g)]
            m = grow(style, see(i), y[i], start[i], chance, threads, seed * 100 + b)
            new.append(m(Xt[:, :use], bt))
            i = np.where((f == b) & judged)[0]
            i = i[drawn(w[i], 10000, g)]
            seen.append(i)
            left.append(m(see(i), start[i]))
        i, l, l2, n2 = np.concatenate(seen), np.concatenate(left), second(facts(r, s)), second(facts(te, St))
        share = .67 * float(np.clip(((y[i] - l) * (l2[i] - l)).mean() / ((l2[i] - l) ** 2).mean(), 0, 1))
        mean[k] = (1 - share) * np.mean(new, 0) + share * n2
        if keep is not None:
            keep[k] = dict(trees=np.array(new), second=n2, smooth=St[:, j], share=share, oof=l, oof2=l2[i], rows=r[i], y=y[i], fold=f[i])
        if not chance:
            m = (1 - share) * l + share * l2[i]
            quant[k] = ranges(k, m, y[i], np.c_[W.X(r[i], c[:20]), s[i], m].astype(np.float32), .5 ** ((T - B.yb[r[i]]) / 8), f[i], B.late[r[i]],
                              mean[k], np.c_[Xt[:, :20], St, mean[k]].astype(np.float32), threads, g)
        if say:
            say(k, len(r), smooth.lam[k], round(share, 2))
    return mean, quant


if __name__ == "__main__":
    B, T = bench.load(), int(sys.argv[1])
    t0 = time.time()
    tr, te = B.rows(T)
    m, q = run(B, T, tr, te)
    bench.save(sys.argv[2] if len(sys.argv) > 2 else "trees", T, B, te, m, q)
    print("trees", T, len(tr), f"{time.time() - t0:.0f}s", flush=True)
