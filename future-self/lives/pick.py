"""Which inputs matter for an outcome, and further inputs made from the ones the bench holds.

inputs()   a quick boosted-tree pass for one outcome
quick()    the same for many outcomes on one sample of rows, sorted into bins only once
Wide       the bench with more inputs: faded averages, trends, years in a state, standing among peers of the same round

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
    must = [B.names.index(c) for c in ("age", "woman", "gap", "late", "child") if c in B.names]
    best = [i for i in np.argsort(-got) if got[i] > 0 and i not in must]
    return np.array(must + best[: max(0, n - len(must))])


def quick(B, T, tr, ks, n=80, most=50000, own=20000, seed=0, threads=1, rounds=60):
    """{outcome: column numbers, best first}. One sample of rows serves every outcome; an outcome few of them know gets its own."""
    g, bins = np.random.default_rng(seed), dict(max_bin=31, verbosity=-1, feature_pre_filter=False, force_col_wise=True)

    def draw(r, m):
        w = np.where(B.five[r], 1., .4) * .5 ** ((T - B.yb[r]) / 10)
        return r if len(r) <= m else np.sort(g.choice(r, m, replace=False, p=w / w.sum()))
    r = draw(tr, most)
    D = lgb.Dataset(B.X(r), np.zeros(len(r)), params=bins).construct()
    must, out = [B.names.index(c) for c in ("age", "woman", "gap", "late", "child") if c in B.names], {}
    for k in ks:
        y = B.Y[k][r]
        ok = np.where(~np.isnan(y))[0]
        if len(ok) >= min(own, (~np.isnan(B.Y[k][tr])).sum()):
            d, y = (D if len(ok) == len(r) else D.subset(ok).construct()), y[ok]
        else:
            q = draw(tr[~np.isnan(B.Y[k][tr])], own)
            d, y = lgb.Dataset(B.X(q), params=bins).construct(), B.Y[k][q]
        d.set_label(y)
        p = dict(objective="binary" if B.kinds[k] == "chance" else "regression", learning_rate=.15, num_leaves=20, min_data_in_leaf=60, feature_fraction=.3,
                 bagging_fraction=.6, bagging_freq=1, num_threads=threads, seed=seed, **bins)
        got = lgb.train(p, d, rounds).feature_importance("gain")
        out[k] = np.array(must + [i for i in np.argsort(-got) if got[i] > 0 and i not in must][: n - len(must)])
    return out


# ---- further inputs. Everything uses only a person's interviews up to the one at hand, and for the standing the same round's answers.
FADE = {"work": (2, 6), "hoursyear": (2, 6), "weeks": (3,), "pay": (2, 6), "earnings": (2, 6), "income": (2, 6), "wealth": (4,), "jobsat": (4,), "hours": (3,),
        "student": (2,), "married": (4,), "partner": (3,), "owner": (3,), "athome": (3,), "health": (3, 8), "mood": (3, 8), "limits": (4,), "looking": (4,), "jobs": (4,), "happy": (4,)}
TREND = {"pay": 5, "earnings": 5, "income": 5, "wealth": 6, "hoursyear": 5, "health": 6, "mood": 6, "weeks": 5}
SPELL = ("work", "married", "partner", "owner", "student", "athome", "limits")
RANK = ("pay", "earnings", "income", "wealth", "hoursyear")


class Lives:
    """Interviews laid out as people x position, so that a running figure for everyone is one pass over positions."""
    def __init__(self, o):
        pid = o["pid"].to_numpy()
        first = np.r_[True, pid[1:] != pid[:-1]]
        self.n, self.row = len(pid), np.cumsum(first) - 1
        self.pos = np.arange(self.n) - np.where(first)[0][self.row]
        self.shape = (self.row[-1] + 1, self.pos.max() + 1)
        self.when = self.lay(o["when"].to_numpy(float))
        self.dt = np.nan_to_num(np.diff(self.when, axis=1, prepend=np.nan))

    def lay(self, v):
        M = np.full(self.shape, np.nan)
        M[self.row, self.pos] = v
        return M

    def flat(self, M):
        return M[self.row, self.pos]

    def fade(self, V, h):
        """Average so far with weights halving every h years, and how much evidence it rests on."""
        S, N, A, I = np.zeros(self.shape[0]), np.zeros(self.shape[0]), np.full(self.shape, np.nan), np.full(self.shape, np.nan)
        for j in range(self.shape[1]):
            d, v = .5 ** (self.dt[:, j] / h), V[:, j]
            g = ~np.isnan(v)
            S, N = S * d + np.where(g, v, 0), N * d + g
            A[:, j], I[:, j] = np.where(N > 1e-9, S / np.maximum(N, 1e-9), np.nan), N
        return A, I

    def trend(self, V, h):
        """Slope per year of a straight line through the answers so far, weights halving every h years; short histories lean to none."""
        w, t, tt, v1, tv = (np.zeros(self.shape[0]) for _ in range(5))
        out = np.full(self.shape, np.nan)
        for j in range(self.shape[1]):
            D, v = self.dt[:, j], V[:, j]
            d, g = .5 ** (D / h), ~np.isnan(v)
            tt, t, tv = tt - 2 * D * t + D * D * w, t - D * w, tv - D * v1        # time is counted from the interview at hand
            w, t, tt, v1, tv = w * d + g, t * d, tt * d, v1 * d + np.where(g, v, 0), tv * d
            det = w * tt - t * t
            out[:, j] = np.where(det > .05, (w * tv - t * v1) / (det + 1), np.nan)
        return out

    def spell(self, V):
        """Years in the present state as far as seen, and how many changes were seen."""
        last, since, ch = np.full(self.shape[0], np.nan), np.full(self.shape[0], np.nan), np.zeros(self.shape[0])
        A, C = np.full(self.shape, np.nan), np.full(self.shape, np.nan)
        for j in range(self.shape[1]):
            v, g = V[:, j], ~np.isnan(V[:, j])
            moved = g & ~np.isnan(last) & (v != last)
            ch, since = ch + moved, np.where(moved | (g & np.isnan(last)), self.when[:, j], since)
            last = np.where(g, v, last)
            A[:, j], C[:, j] = self.when[:, j] - since, np.where(np.isnan(last), np.nan, ch)
        return A, C


def standing(v, group, ok):
    """Share (0-1) of people with a lower answer in the same survey round; only people marked ok are compared with."""
    out, order = np.full(len(v), np.nan), np.argsort(group, kind="stable")
    cut = np.r_[0, np.where(np.diff(group[order]))[0] + 1, len(v)]
    for a, b in zip(cut[:-1], cut[1:]):
        i = order[a:b]
        s, i = np.sort(v[i][ok[i] & ~np.isnan(v[i])]), i[~np.isnan(v[i])]
        if len(s) >= 30:
            out[i] = (np.searchsorted(s, v[i], "left") + np.searchsorted(s, v[i], "right")) / 2 / len(s)
    return out


def derive(o, ok):
    """Names and a matrix (inputs x interviews)."""
    L, out, laid = Lives(o), {}, {}
    get = lambda c: o[c].to_numpy(float) if c in o else np.full(L.n, np.nan)
    lay = lambda c: laid.setdefault(c, L.lay(get(c)))
    for c, hs in FADE.items():
        if c in o:
            for h in hs:
                a, i = L.fade(lay(c), h)
                out[f"{c}_f{h}"] = L.flat(a)
            out[f"{c}_n"] = L.flat(i)
    for c, h in TREND.items():
        if c in o:
            out[f"{c}_trend"] = L.flat(L.trend(lay(c), h))
    for c in SPELL:
        if c in o:
            a, i = L.spell(lay(c))
            out[f"{c}_spell"], out[f"{c}_changes"] = L.flat(a), L.flat(i)
    for c in RANK:
        if c in o:
            out[f"{c}_rank"] = standing(get(c), get("year") + 10000 * (get("late") + (get("child") if "child" in o else 0)), ok)
            out[f"{c}_rank_f4"] = L.flat(L.fade(L.lay(out[f"{c}_rank"]), 4)[0])
    e, i = (np.maximum(np.exp(get(c)) - 2000, 0) for c in ("earnings_last", "income_last"))
    h = get("hoursyear_last")
    with np.errstate(invalid="ignore", divide="ignore"):
        wage = np.where((h >= 200) & (e > 0), np.log(np.clip(e / h, 1, 1000)), np.nan)
        out["wage_year"] = wage                                                     # last year's pay from work per hour worked
        out["wage_year_f4"] = L.flat(L.fade(L.lay(np.where(np.isnan(get("earnings")), np.nan, wage)), 4)[0])
        out["pay_vs_wage"] = get("pay_last") - wage
        out["pay_share"] = np.where(i > 0, np.clip(e / i, 0, 1.5), np.nan)          # own pay as a share of household income
        out["others_income"] = np.log(np.maximum(i - e, 0) + 2000)
        out["income_head"] = np.log(i / np.sqrt(np.fmax(get("household_last"), 1)) + 2000)
    out["school_left"], out["kids_left"] = get("x_wants_school") - get("school_last"), get("x_wants_kids") - get("kids_last")
    out["after_school"] = get("age") - get("school_last") - 6                       # years since leaving school, roughly
    names = [n for n, v in out.items() if np.isfinite(v).any()]
    return names, np.stack([out[n] for n in names]).astype(np.float32)


class Wide:
    """The bench with these inputs after its own; `age_then` is the age at the later interview. Nobody of the panel is anyone's peer."""
    def __init__(self, B):
        self.__dict__.update(B.__dict__)
        own, self._D = derive(B.o, ~np.isin(B.o["pid"].to_numpy(), np.unique(B.pid[B.panel])))
        self._first, self.names = len(B.names) - 1, B.names[:-1] + own + ["gap", "age_then"]

    def X(self, rows, cols=None):
        cols, last = np.arange(len(self.names)) if cols is None else np.asarray(cols), len(self.names)
        a, out = self.a[rows], np.empty((len(rows), len(cols)), np.float32)
        for j, c in enumerate(cols):
            out[:, j] = (self.gap[rows] if c == last - 2 else self.age[rows] + self.gap[rows] if c == last - 1 else
                         self._D[c - self._first][a] if c >= self._first else np.asarray(self.o._m[self._pick[c]])[a])
        return out
