"""Boosted trees on the bench (LightGBM), as one member of the large model.

    python -m lives.run_trees <T> [name]

1. Smooth forecasts. One ridge regression with shared terms forecasts every outcome at once. It follows a trend in age past the
   ages seen, which trees cannot (SPEED says how fast). For work and money it sets good and bad years apart, so that a recession
   among the last years known does not count as the way things are. Every fit row is forecast by a fit without its family.
2. Trees, six fits per outcome, each leaving out a sixth of the families, drawing its own rows (recent years more often) and
   grown in its own way (STYLES). Most also see the smooth forecasts of all outcomes, some start from this outcome's own.
3. A second small regression turns the smooth forecasts of all outcomes, age, gap and sex into a forecast of this one
   (logistic for chances). It is averaged with the trees, by as much as it helped for left-out families, held back by a third.
4. Quantiles for amounts: what happened to left-out people with a similar forecast and a similar expected miss. Answers in whole
   steps (health, job satisfaction, mood) are spread evenly over their step first, and yearly amounts of zero over a small
   interval; blend.py turns the quantiles of the former into the shortest run of steps that holds 80% on average.
"""
from __future__ import annotations
import sys
import time
import warnings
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
# How fast a trend in age goes on past the ages seen, 1 = as before. Births fade ever faster; work and pay are taken to go on;
# elsewhere trends proved to level off.
SPEED = dict(newchild=2., work=1., work20=1., hours=1., hoursyear=1., pay=1., earnings=1., income=1.)
# Work, hours, pay and income go down in a recession and come back; what else changes from year to year mostly stays.
CYCLE = ("work", "work20", "hours", "hoursyear", "pay", "earnings", "income")
ROUNDS = dict(sees=60, starts=40, random=110, two=100, robust=100, plain=80)


def drawn(w, n, g):
    """n rows without replacement, in proportion to weight; all rows with weight if there are fewer."""
    if n >= (w > 0).sum():
        return np.where(w > 0)[0]
    return np.sort(np.argpartition(g.exponential(size=len(w)) / np.maximum(w, 1e-12), n)[:n])


def far(age, ages, late):
    """Years between an age and the nearest age group to be forecast (the middle 90% of each survey's people)."""
    ends = [np.percentile(ages[late == s], [5, 95]) for s in np.unique(late) if (late == s).sum() >= 50]
    return np.min([np.maximum(np.maximum(lo - age, age - hi), 0) for lo, hi in ends or [(-np.inf, np.inf)]], 0)


def past(v, top, speed):
    return np.where(v > top, top + speed * (v - top), v)


def bends(v, step, lo, hi):
    k = np.arange(14., 66., step)
    return k[(k > np.percentile(v, lo)) & (k < np.percentile(v, hi))]


def wiggles(year, late):
    """Columns for good and bad years: one per survey and outcome year, with each survey's level and straight line over time taken out."""
    code = year * 10 + late.astype(int)
    u, n = np.unique(code, return_counts=True)
    Q = np.zeros((len(u), len(u)), np.float32)
    for s in np.unique(u % 10):
        i = np.where(u % 10 == s)[0]
        L = np.stack([np.ones(len(i)), u[i] // 10 - (u[i] // 10).mean()], 1)
        Q[np.ix_(i, i)] = np.eye(len(i)) - L @ np.linalg.pinv((L * n[i, None]).T @ L) @ (L * n[i, None]).T
    return u, Q, code


class Smooth:
    """Ridge regressions for all outcomes on shared terms, k fits each leaving out one part of the families. For work and money good and
    bad years are fitted beside the rest and left out of forecasts: nobody knows which kind the later year will be."""
    def __init__(self, W, cols, rows, Y, fold, k, lams=(1000., 3000., 10000.), hold=100.):
        self.W, self.cols, self.k, self.names = W, np.asarray(cols), k, list(Y)
        self.years, Q, code = wiggles(W.yb[rows], W.survey[rows])
        e = len(Q)
        A = np.hstack([Q[np.searchsorted(self.years, code)], self._terms(W.X(rows, cols))])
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
                fits.append(np.zeros((k, p, len(g)), np.float32))
                for own, m in ((hold, [m for m, j in enumerate(g) if self.names[j] in CYCLE]), (1e12, [m for m, j in enumerate(g) if self.names[j] not in CYCLE])):
                    R = np.diag(np.r_[np.full(e, own), np.full(p - e - 1, l), 1e-6])
                    if m:
                        fits[n][:, :, m] = np.stack([np.linalg.solve(G.sum(0) - G[h] + R, (c.sum(0) - c[h])[:, m]) for h in range(k)])
                for h in range(k):
                    i = np.where(use & (f == h) & five)[0]
                    err[n] += ((A[i] @ fits[n][h] - Z[np.ix_(i, g)]) ** 2 * ok[np.ix_(i, g)]).sum(0)
            for m, j in enumerate(g):                            # the strength that forecasts left-out families best
                b = int(err[:, m].argmin())
                self.B[:, :, j], self.lam[self.names[j]] = fits[b][:, :, m], lams[b]
        self.E, self.B = Q @ self.B[:, :e].mean(0) * self.sd, self.B[:, e:]

    def years_part(self, year, late):
        """What good and bad outcome years added to each outcome of these rows (rows x outcomes)."""
        code = year * 10 + late.astype(int)
        i = np.minimum(np.searchsorted(self.years, code), len(self.years) - 1)
        return np.where((self.years[i] == code)[:, None], self.E[i], 0).astype(np.float32)

    def _terms(self, X):
        ix = {self.W.names[c]: i for i, c in enumerate(self.cols)}
        self.ia, self.ig, self.iw = (ix[c] for c in FIRST)
        with warnings.catch_warnings():                          # inputs nobody has yet
            warnings.simplefilter("ignore", RuntimeWarning)
            self.m, self.s, miss = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6, np.isnan(X).mean(0)
        self.num = np.array([j for j in range(X.shape[1]) if j not in (self.ia, self.ig) and self.s[j] > 1e-5 and miss[j] < .999])
        flags = {np.isnan(X[:20000, j]).tobytes(): j for j in np.where((miss > .01) & (miss < .99))[0][::-1]}
        self.gone = np.array(sorted(flags.values()), int)        # one flag for answers that are always missing together
        a, t = X[:, self.ia], X[:, self.ia] + X[:, self.ig]
        self.ka, self.kt, self.am, self.tm = bends(a, 4., 4, 94), bends(t, 4., 4, 94), float(a.mean()), float(t.mean())
        self.tops = np.percentile(a, 99.5), np.percentile(t, 99.5)
        self.state, self.ps = [ix[c] for c in STATE if c in ix], None
        A = self._design(X)
        self.ps = A[:: max(1, len(X) // 30000)].std(0) + 1e-3
        self.ps[-1] = 1.
        return np.divide(A, self.ps, out=A)

    def _design(self, X, speed=1.):
        """Inputs standardised, a flag per missing answer, age now and age then with bends; these also by sex and by today's main states."""
        Z = np.clip((X - self.m) / self.s, -4, 4).astype(np.float32)
        g = np.isnan(Z)
        Z = np.nan_to_num(Z, copy=False)
        gap = X[:, self.ig]
        a, t = past(X[:, self.ia], self.tops[0], speed), past(X[:, self.ia] + gap, self.tops[1], speed)
        A = np.stack([(a - self.am) / 10, (t - self.tm) / 10, np.log(np.maximum(gap, .25)), gap / 5] + [np.maximum(a - k, 0) / 10 for k in self.ka]
                     + [np.maximum(t - k, 0) / 10 for k in self.kt], 1).astype(np.float32)
        sex = Z[:, [self.iw]]
        out = [Z[:, self.num], g[:, self.gone].astype(np.float32), A, A * sex]
        for j in self.state:
            out += [Z[:, [j]] * A[:, :4], Z[:, [j]] * sex]
        out = np.hstack(out + [np.ones((len(X), 1), np.float32)])
        return out if self.ps is None else np.divide(out, self.ps, out=out)

    def __call__(self, rows, fold=None):
        """Forecasts (rows x outcomes): for fit rows (folds given) by the fit that left the family out, for new rows by the average fit."""
        out = np.empty((len(rows), len(self.names)), np.float32)
        speed = np.array([SPEED.get(n, .25) for n in self.names])
        for s in range(0, len(rows), 25000):
            X, e = self.W.X(rows[s:s + 25000], self.cols), slice(s, s + 25000)
            if fold is None:
                for v in np.unique(speed):
                    j = np.where(speed == v)[0]
                    out[s:s + len(X), j] = self._design(X, v) @ self.B.mean(0)[:, j]
            else:
                A = self._design(X)
                for h in range(self.k):
                    i = np.where(fold[e] == h)[0]
                    out[s + i] = A[i] @ self.B[h]
        return out * self.sd + self.mu


def solve(A, y, lam, chance, sweeps=12, given=0.):
    """Ridge or logistic regression; the last column is the constant. given: a known part of the log odds."""
    p = A.shape[1]
    R = np.r_[np.full(p - 1, lam), 1e-6]
    if not chance:
        return np.linalg.solve((A.T @ A).astype(float) + np.diag(R), (A.T @ y).astype(float))
    b = np.r_[np.zeros(p - 1), logit(np.clip(y.mean(), 1e-4, 1 - 1e-4))]
    loss = lambda e, v: float((np.logaddexp(0, e) - y * e).sum(dtype=float) + .5 * (R * v * v).sum())
    e = A @ b.astype(np.float32) + given
    now = loss(e, b)
    for _ in range(sweeps):
        q = expit(e)
        d = np.linalg.solve(((A * np.maximum(q * (1 - q), 1e-3)[:, None]).T @ A).astype(float) + np.diag(R), (A.T @ (y - q)).astype(float) - R * b)
        for s in (1., .5, .25, .12, .06):                        # shorter steps until the fit improves
            e1 = A @ (b + s * d).astype(np.float32) + given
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
    """One outcome from the smooth forecasts of all, age, gap and sex."""
    def __init__(self, F, y, chance, lam=100., speed=1., given=0.):
        self.chance, self.speed = chance, speed
        own, S, age, gap, woman, late = F
        self.three = (late == 2).any()                            # the children of the NLSY79 women are among the rows
        t = age + gap
        self.kt, self.am, self.top = bends(t, 5., 5, 92), t.mean(), np.percentile(t, 99.5)
        self.m, self.s, self.om, self.os, self.ps = S.mean(0), S.std(0) + 1e-6, own.mean(), own.std() + 1e-6, 1.
        A = self._design(*F)
        self.ps = np.r_[A[:, :-1].std(0) + 1e-3, 1.]
        self.mu, self.sd = (0., 1.) if chance else (float(y.mean()), float(y.std()))
        self.b = solve(A / self.ps.astype(np.float32), ((y - self.mu) / self.sd).astype(np.float32), lam, chance, given=given)

    def _design(self, own, S, age, gap, woman, late):
        t = past(age + gap, self.top, self.speed)
        z = np.clip((own - self.om) / self.os, -4, 4)[:, None]
        A = np.stack([(t - self.am) / 10, np.log(np.maximum(gap, .25)), gap / 5] + [np.maximum(t - k, 0) / 10 for k in self.kt], 1)
        s, l = (woman - .5)[:, None], (np.minimum(late, 1) - .5)[:, None]
        if self.three:
            c = (late == 2).astype(float)[:, None]
            A = np.hstack([A, c, z * c])
        return np.hstack([logit(np.clip(own, .004, .996))[:, None] if self.chance else z, z, z ** 2 / 3, np.maximum(z - 1, 0), np.maximum(-1 - z, 0),
                          np.clip((S - self.m) / self.s, -4, 4), A, A * s, z * A, s, l, z * s, z * l, np.ones((len(own), 1))]).astype(np.float32)

    def __call__(self, F):
        q = (self._design(*F) / self.ps) @ self.b
        return expit(q) if self.chance else q * self.sd + self.mu


def grow(style, X, y, start, chance, threads, seed, given=None):
    """One fit in one style. given: the part of the log odds (chances) or of the amount that came with a good or bad year. Returns forecast(X, start)."""
    p = {**P, **BINS, "objective": "binary" if chance else "regression", "num_threads": threads, "seed": seed, "extra_trees": style == "random"}
    fit = lambda A, z, e=None, **k: lgb.train({**p, **k}, lgb.Dataset(A, z, init_score=e, params=BINS), ROUNDS[style])
    if chance:
        e = (lambda s: logit(np.clip(s, .004, .996))) if style == "starts" else lambda s, m=logit(np.clip(y.mean(), 1e-3, 1 - 1e-3)): np.full(len(s), m)
        m = fit(X, y, e(start) + given)
        return lambda Z, s: expit(m.predict(Z, raw_score=True, num_threads=threads) + e(s))
    if style == "two":
        lo = y.min()
        some = y > lo + 1e-6
        a, b = fit(X, some.astype(float), objective="binary"), fit(X[some], (y - given - start)[some])
        return lambda Z, s: lo + a.predict(Z, num_threads=threads) * (b.predict(Z, num_threads=threads) + s - lo)
    z = y - given - start
    if style == "robust":
        m = fit(X, z, objective="huber", alpha=float(max(3 * np.median(np.abs(z - np.median(z))), .3 * z.std())))
        lean = float((z - m.predict(X, num_threads=threads)).mean())
        return lambda Z, s: m.predict(Z, num_threads=threads) + s + lean
    m = fit(X, z)
    return lambda Z, s: m.predict(Z, num_threads=threads) + s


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


def ranges(k, m, y, F, w, fold, late, mt, Ft, threads, g):
    """Eleven quantiles for the new rows from left-out rows: forecasts m, outcomes y, inputs F."""
    ys = smear(y, late, k, g)
    s, size = spread(F, y - m, w, fold, threads)
    st = size(Ft)
    i, c = alike(m, s, mt, st, w)
    q = np.sort(mt[:, None] + st[:, None] * quantiles(((ys - m) / s)[i], c, bench.LEVELS), 1)
    return np.clip(q, ys.min(), ys.max()) if k in STEPS else np.maximum(q, y.min())


def run(B, T, tr, te, threads=1, only=None, seed=5, half=10., other=.4, n=60, most=150000, each=100000, tau=5., hold=100.):
    """Forecasts for the rows te from the rows tr, as of year T: {outcome: expected value or chance}, {amount: rows x 11 quantiles}."""
    W, five, bags = Wide(B), B.five[tr], len(STYLES["chance"])
    w0 = np.where(five, 1., other) * .5 ** ((T - B.yb[tr]) / half)
    w0 = w0 * .5 ** (far(B.age[tr], B.age[te], B.survey[te]) / tau)                # rows at ages far from those to be forecast count less
    fold, woman = M.folds(B.fam[tr], bags, seed), B.o["woman"].to_numpy(float)
    names = [k for k in B.kinds if (~np.isnan(B.Y[k][tr])).sum() >= 1000]
    steady = np.array([c not in ("seen", "since") and not c.endswith(("_old", "_n")) for c in W.names])      # not what only moves on with the calendar
    picks = {k: v[steady[v]][:n] for k, v in quick(W, T, tr, names, n + 20, threads=threads).items()}
    at = W.names.index
    cols = {int(i) for v in picks.values() for i in v[:30]} | {at(c) for c in STATE + FIRST if c in W.names}
    where = np.full(len(B.a), -1)
    where[tr] = fold
    smooth = Smooth(W, sorted(cols - {at("late"), at("age_then")}), tr[drawn(w0, most, np.random.default_rng(seed))], {k: B.Y[k] for k in names}, where, bags, hold=hold)
    S, St, E = smooth(tr, fold), smooth(te), smooth.years_part(B.yb[tr], B.survey[tr])
    mean, quant = {}, {}
    for j, k in enumerate(names):
        if only and k not in only:
            continue
        g, chance = np.random.default_rng([seed, j]), B.kinds[k] == "chance"
        ok = ~np.isnan(B.Y[k][tr])
        r, y, w, f, s, c = tr[ok], B.Y[k][tr][ok].astype(float), w0[ok], fold[ok], S[ok], picks[k]
        judged = five[ok] if five[ok].sum() > 500 else np.ones(len(r), bool)
        facts = lambda rows, v: (v[:, j], v, B.age[rows], B.gap[rows], woman[B.a[rows]], B.survey[rows])
        d = E[ok, j]                                             # what a good or bad year did: as log odds for chances, as it is for amounts
        if chance:
            odds = lambda v: logit(np.clip(v, .02, .98))
            d = odds(s[:, j] + d) - odds(s[:, j])
        i = drawn(w, each, g)
        second = Second(facts(r[i], s[i]), y[i] - (0. if chance else d[i]), chance, speed=SPEED.get(k, .25), given=d[i] if chance else 0.)
        see = lambda i: np.c_[W.X(r[i], c), s[i]]
        # People whose survey has not told this outcome yet: nothing of theirs may be drawn out in a straight line.
        blank, Sk = np.isin(B.survey[te], [v for v in (0., 1., 2.) if (B.survey[r] == v).sum() < 200]), St
        if blank.any():
            Sk = np.where(blank[:, None], np.clip(St, *np.percentile(s, [1, 99], axis=0)), St).astype(np.float32)
        Xt, new, seen, left = np.c_[W.X(te, c), Sk], [], [], []
        if not chance:
            mid = np.nanmedian(y)
            a0, a0t = (np.where(np.isnan(v), mid, v) for v in (anchor(B.o, B.a[r], k), anchor(B.o, B.a[te], k)))
        for b, style in enumerate(STYLES["chance" if chance else "floor" if k in FLOOR else "amount"]):
            start, bt = (s[:, j], Sk[:, j]) if chance or style == "starts" else (a0, a0t)
            use = slice(None, len(c) if style == "plain" else None)
            i = np.where(f != b)[0]
            i = i[drawn(w[i], each, g)]
            m = grow(style, see(i)[:, use], y[i], start[i], chance, threads, seed * 100 + b, d[i])
            new.append(m(Xt[:, use], bt))
            i = np.where((f == b) & judged)[0]
            i = i[drawn(w[i], 10000, g)]
            seen.append(i)
            left.append(m(see(i)[:, use], start[i]))
        i, l, n2 = np.concatenate(seen), np.concatenate(left), second(facts(te, Sk))
        l2, lo, hi, y = second(facts(r[i], s[i])), y.min(), y.max(), y[i]
        share = .67 * float(np.clip(((y - E[ok, j][i] - l) * (l2 - l)).mean() / ((l2 - l) ** 2).mean(), 0, 1))
        mean[k] = np.mean(new, 0) + np.where(blank, 0, share) * (n2 - np.mean(new, 0))
        if not chance:
            m = (1 - share) * l + share * l2
            F, Ft = np.c_[W.X(r[i], c[:20]), s[i], m].astype(np.float32), np.c_[Xt[:, :20], Sk, mean[k]].astype(np.float32)
            quant[k] = ranges(k, m, y, F, .5 ** ((T - B.yb[r[i]]) / 8), f[i], B.survey[r[i]], mean[k], Ft, threads, g)
            mean[k] = np.clip(mean[k], lo, hi)
    return mean, quant


if __name__ == "__main__":
    B, T = bench.load(), int(sys.argv[1])
    t0 = time.time()
    tr, te = B.rows(T)
    m, q = run(B, T, tr, te)
    bench.save(sys.argv[2] if len(sys.argv) > 2 else "trees", T, B, te, m, q)
    print("trees", T, len(tr), f"{time.time() - t0:.0f}s", flush=True)
