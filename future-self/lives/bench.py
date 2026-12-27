"""The practice bench. Open people only. One fifth of open families ("the panel") is kept for scoring and never fitted on.

    python -m lives.bench build                 make the rows from the loaded surveys (run once after the loaders)
    LIFE_BENCH=... python -m lives.bench build children      the same with the children of the NLSY79 women, in a folder of its own
    python -m lives.bench open <exam> <folder>  the rows of an exam's folder without the sealed people, as a bench of their own
    B = bench.load()
    tr, te = B.rows(T)                          rows to fit on as of year T, and panel rows to forecast (origins of round T)
    X = B.X(rows); B.names                      inputs
    B.Y[outcome][rows]                          what happened (logs for money); NaN where unknown
    bench.save("mine", T, B, te, {outcome: mean}, {outcome: rows x 11 quantiles})
    python -m lives.bench board [names...]      every saved entry against XGBoost and same-as-today

Rules: fit on tr only. Choose settings with families and years inside tr (hold out late years), not by looking at te scores.
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
import pandas as pd
from .pairs import origins, pairs, columns, outcomes
from .model import folds
from .score import compare, coverage, held
from .where import DATA

HOME = DATA
KEEP = os.environ.get("LIFE_BENCH", f"{HOME}/bench")
OUTCOMES = ["work", "moreschool", "student", "married", "partner", "newchild", "owner", "poorhealth",
            "pay", "earnings", "income", "hoursyear", "health", "mood", "jobsat"]
ALSO = ["firstwed", "work20", "hours", "athome", "happy"]                              # for the own-forecast test and the page; not in the pooled score
YEARS = [1984, 1989, 1994, 1998, 2001, 2006, 2010]
QUICK = [1994, 2001, 2010]
LEVELS = np.array([.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95])


def without_sealed(exam, folder):
    """The rows of an exam's folder but for its sealed people, as a bench of their own: with the second exam's these are the open people of the three older
    surveys, the children's interviews up to 2020 included, whom the third round learns from. Interviews and pairs keep their order, so rows() draws the same
    ones here (with panel=False) as there. Nothing about the sealed is written, nor anybody's dated records (truth.parquet)."""
    import shutil
    assert not os.path.exists(f"{folder}/m.npy"), f"{folder} has rows already"
    z, p, y, m = np.load(f"{exam}/id.npz"), pd.read_parquet(f"{exam}/p.parquet"), np.load(f"{exam}/y.npz"), np.load(f"{exam}/m.npy", mmap_mode="r")
    stay = ~np.isin(z["pid"], np.load(f"{exam}/sealed_people.npy"))
    a, b, at = p.a.to_numpy(), p.b.to_numpy(), np.cumsum(stay) - 1
    assert not np.isin(z["fam"][stay], z["fam"][~stay]).any() and (z["pid"][a] == z["pid"][b]).all(), "a family is on both sides, or a pair is of two people"
    keep = stay[a]
    os.makedirs(folder, exist_ok=True)
    np.savez(f"{folder}/id.npz", **{k: z[k][stay] for k in z.files})
    np.savez(f"{folder}/y.npz", **{k: y[k][keep] for k in y.files})
    out = np.lib.format.open_memmap(f"{folder}/m.npy", mode="w+", dtype=m.dtype, shape=(len(m), int(stay.sum())))
    for i in range(len(m)):
        out[i] = m[i][stay]
    out.flush()
    p[keep].assign(a=at[a[keep]], b=at[b[keep]]).reset_index(drop=True).astype(p.dtypes.to_dict()).to_parquet(f"{folder}/p.parquet", index=False)
    shutil.copy(f"{exam}/meta.json", f"{folder}/meta.json")
    print(len(np.unique(z["pid"][stay])), "people", int(stay.sum()), "interviews", int(keep.sum()), "pairs; left out", len(np.unique(z["pid"][~stay])), "sealed people")


def build(people, waves, extra=(), keep=None):
    keep = keep or KEEP
    os.makedirs(keep, exist_ok=True)
    o = origins(people, waves, extra=list(extra))
    p = pairs(o)
    # Interviews at which someone forecast their own life also get a row that asks about exactly five years later,
    # with no answer in it: the truth comes from dated records (own.py), so a missed interview does not matter.
    now = [c for c in o if c.startswith("own_") and c.endswith("_now")]
    p["ask"] = False
    if now:
        i = np.where(o[now].notna().any(axis=1))[0]
        p = pd.concat([p, pd.DataFrame(dict(a=i, b=i, gap=5.0, rounds=5, five=False, ask=True))], ignore_index=True)
    sv = people.set_index("pid").survey
    s = o.pid.map(sv)
    o["late"] = (s != "nlsy79").astype(float)                     # which survey: the older generation or a younger one
    if (s == "nlsya").any():
        o["child"] = (s == "nlsya").astype(float)                 # and of the younger ones, the children of the NLSY79 women
    needs = {"moreschool": "school", "newchild": "kids", "poorhealth": "health", "firstwed": "event_everwed", "work20": "hours"}
    y = outcomes(o, p, [k for k in OUTCOMES + ALSO if needs.get(k, k) in o])
    for v in y.values():
        v["y"] = np.where(p["ask"].to_numpy(), np.nan, v["y"])
    # NLSY97 mood questions were typed until 2015 and read out by phone from 2017; the NLSY79 changed its answers to choose from in
    # 2018. So later answers are not the same measure (PROTOCOL.md, items 23 and 36).
    ends, last = o.year.to_numpy()[p.b.to_numpy()], s.to_numpy()[p.b.to_numpy()]
    changed = ((last == "nlsy97") & (ends >= 2017)) | ((last == "nlsy79") & (ends >= 2018))
    for k in ("mood", "happy"):
        if k in y:
            y[k]["y"] = np.where(changed, np.nan, y[k]["y"])
    if "event_income_way" in o and "income" in y:                 # the children's household income is known in several ways: it counts only
        way = [o[c].to_numpy()[p[i].to_numpy()] for c, i in (("event_income_way_known", "a"), ("event_income_way", "b"))]        # where it is the same one twice
        y["income"]["y"] = np.where((last == "nlsya") & (way[0] != way[1]), np.nan, y["income"]["y"])
    names = [c for c in columns(o) if c not in ("born",)]
    # One matrix on disk that every process maps, so side-by-side runs share a single copy in memory.
    cols = [c for c in o if c not in ("pid", "fam", "year")]
    m = np.lib.format.open_memmap(f"{keep}/m.npy", mode="w+", dtype=np.float32, shape=(len(cols), len(o)))
    for i, c in enumerate(cols):
        m[i] = o[c].to_numpy(np.float32)
    m.flush()
    del m
    np.savez(f"{keep}/id.npz", pid=o.pid.to_numpy(), fam=o.fam.to_numpy(), year=o.year.to_numpy(), when=o["when"].to_numpy(float), age=o.age.to_numpy(float))
    p.to_parquet(f"{keep}/p.parquet")
    np.savez_compressed(f"{keep}/y.npz", **{f"{k}|y": v["y"].astype(np.float32) for k, v in y.items()},
                        **{f"{k}|t": v["today"].astype(np.float32) for k, v in y.items()})
    json.dump(dict(cols=cols, names=names, kinds={k: v["kind"] for k, v in y.items()}), open(f"{keep}/meta.json", "w"))
    return o, p, y


class Origins:
    """The origin table, read column by column from the shared matrix. Works like a table for o[name], o.name and `name in o`."""
    def __init__(self, keep, cols):
        self._m, self._i = np.load(f"{keep}/m.npy", mmap_mode="r"), {c: i for i, c in enumerate(cols)}
        z = np.load(f"{keep}/id.npz")
        self._id = {k: z[k] for k in z.files}

    def __contains__(self, c):
        return c in self._id or c in self._i

    def __getitem__(self, c):
        return pd.Series(self._id[c] if c in self._id else np.asarray(self._m[self._i[c]]), copy=False)

    def __getattr__(self, c):
        if c.startswith("_"):
            raise AttributeError(c)
        return self[c]

    def __len__(self):
        return len(self._id["pid"])


class Bench:
    def __init__(self, keep=KEEP):
        self.keep, self.fit_on = keep, (0., 1., 2.)               # the folder it came from; the surveys whose people may be fitted on
        self.p = pd.read_parquet(f"{keep}/p.parquet", columns=["a", "b", "gap", "five", "ask"])
        m, z = json.load(open(f"{keep}/meta.json")), np.load(f"{keep}/y.npz")
        self.o = Origins(keep, m["cols"])
        self.names, self.kinds = m["names"] + ["gap"], m["kinds"]
        self.Y, self.today = {k: z[f"{k}|y"] for k in self.kinds}, {k: z[f"{k}|t"] for k in self.kinds}
        self.a, self.b = self.p.a.to_numpy(), self.p.b.to_numpy()
        self.gap, self.five, self.ask = self.p.gap.to_numpy(), self.p.five.to_numpy(bool), self.p["ask"].to_numpy(bool)
        c = lambda n: self.o[n].to_numpy()
        self.fam, self.pid, self.age = c("fam")[self.a], c("pid")[self.a], c("age")[self.a]
        self.ya, self.yb, self.late = c("year")[self.a], c("year")[self.b], c("late")[self.a]
        self.survey = self.late + (c("child")[self.a] if "child" in self.o else 0.)            # 0 NLSY79, 1 NLSY97, 2 the children
        # In practice a fifth of open families is kept for scoring. In the exam the sealed people take that place.
        shut = f"{keep}/sealed_people.npy"
        self.exam = os.path.exists(shut)
        self.panel = np.isin(self.pid, np.load(shut)) if self.exam else folds(c("fam"), 5, seed=77)[self.a] == 0
        self._pick = np.array([self.o._i[n] for n in m["names"]])
        self.p = None

    def sure_of_school(self):
        """Since 2014 the children of the NLSY79 women name a step of schooling, not a year, and whoever may or may not have gained a year since the round
        before counts as unknown (nlsya.schooling). Where the years known by then had already grown since the forecast, one more year is certain all the
        same. For building only: the second exam was scored without this, which makes 'one more year of school' look rarer than it was."""
        y, known = self.Y["moreschool"], self.o["school_last"].to_numpy(float)
        sure = np.isnan(y) & (self.survey == 2) & (self.yb >= 2014) & (known[self.b] - known[self.a] >= 1)
        self.Y["moreschool"] = np.where(sure, 1, y).astype(y.dtype)
        return int(sure.sum())

    def X(self, rows, cols=None):
        """Inputs for these rows; cols picks some of B.names by number."""
        a, cols = self.a[rows], np.arange(len(self.names)) if cols is None else np.asarray(cols)
        out = np.empty((len(rows), len(cols)), np.float32)
        for j, c in enumerate(cols):
            out[:, j] = self.gap[rows] if c == len(self.names) - 1 else np.asarray(self.o._m[self._pick[c]])[a]
        return out

    def without(self, prefix):
        """The same bench with the inputs that start with `prefix` taken away."""
        import copy
        B = copy.copy(self)
        keep = [i for i, n in enumerate(self.names[:-1]) if not n.startswith(prefix)]
        B.names, B._pick = [self.names[i] for i in keep] + ["gap"], self._pick[keep]
        return B

    def only(self, cols):
        """The same bench with these inputs alone (and the gap). Any column of the origins will do, also one that is no input otherwise."""
        import copy
        B = copy.copy(self)
        B.names, B._pick = [*cols, "gap"], np.array([self.o._i[c] for c in cols])
        return B

    def rows(self, T, extra=80000, extra97=110000, seed=0, panel=True, half=10.):
        """Fit rows: everything whose later interview is dated T or before. Pairs with other gaps are thinned, recent years first,
        separately for the two surveys: in its first years the NLSY97 has no finished five-year pair, so its short gaps are all
        there is to learn from, and thinning both surveys together would nearly drop it."""
        ok = (~self.panel if panel else np.ones(len(self.a), bool)) & (self.yb <= T) & ~self.ask
        r = np.random.default_rng(seed)
        ok &= np.isin(self.survey, self.fit_on)
        take = [np.where(ok & self.five)[0]]
        for s, most in ((0., extra), (1., extra97), (2., extra97)):
            o = np.where(ok & ~self.five & (self.survey == s))[0]
            if len(o) > most:
                w = .5 ** ((T - self.yb[o]) / half)
                o = r.choice(o, most, replace=False, p=w / w.sum())
            take.append(o)
        last = {s: max((y for y in np.unique(self.ya[self.survey == s]) if T - 1 <= y <= T), default=None) for s in np.unique(self.survey)}
        te = self.panel & self.five & np.any([(self.survey == s) & (self.ya == y) for s, y in last.items()], 0)
        return np.sort(np.concatenate(take)), np.where(te)[0]

    def asked(self, T, survey=1.):
        """Panel rows for test A: interviews of round T at which the person forecast their own next five years."""
        return np.where(self.panel & self.ask & (self.ya == T) & (self.survey == survey))[0]


def load(keep=None):
    return Bench(keep or KEEP)


def save(name, T, B, te, mean, q=None):
    os.makedirs(f"{KEEP}/runs/{name}", exist_ok=True)
    np.savez_compressed(f"{KEEP}/runs/{name}/{T}.npz", te=te, **{f"{k}|m": np.asarray(v, np.float32) for k, v in mean.items()},
                        **{f"{k}|q": np.asarray(v, np.float32) for k, v in (q or {}).items()})


def read(name, T, keep=None):
    z = np.load(f"{keep or KEEP}/runs/{name}/{T}.npz")
    return z["te"], {k[:-2]: z[k].astype(float) for k in z.files if k.endswith("|m")}, {k[:-2]: z[k].astype(float) for k in z.files if k.endswith("|q")}


def versus(B, name, base, years, least=150):
    """Rows for score.compare: every outcome pooled over the given years. base: a saved entry, or 'today'."""
    got = {}
    for T in years:
        te, m, _ = read(name, T)
        bm = None if base == "today" else read(base, T)
        if bm is not None:
            assert (bm[0] == te).all(), "different rows"
        for k in m:
            y, t = B.Y[k][te], B.today[k][te]
            v = t if bm is None else bm[1].get(k)
            if v is None:
                continue
            q = ~np.isnan(y) & ~np.isnan(m[k]) & ~np.isnan(v)
            if q.sum() >= least and k not in ALSO:
                got.setdefault(k, []).append((B.fam[te][q], (m[k][q] - y[q]) ** 2, (v[q] - y[q]) ** 2))
    return [dict(name=k, fam=np.concatenate([g[0] for g in v]), model=np.concatenate([g[1] for g in v]), base=np.concatenate([g[2] for g in v])) for k, v in got.items()]


def board(names, years=None, base="xgb", draws=400):
    B = load()
    out = {}
    for n in names:
        have = [T for T in (years or YEARS) if os.path.exists(f"{KEEP}/runs/{n}/{T}.npz") and (base == "today" or os.path.exists(f"{KEEP}/runs/{base}/{T}.npz"))]
        if not have:
            continue
        r = compare(versus(B, n, base, have), draws=draws)
        out[n] = r
        p = r["pooled"]
        print(f"{n:22s} {len(have)} years, against {base}: {p['less_error_pct']:+.2f}% less error ({p['from']:+.2f} to {p['to']:+.2f})  " +
              " ".join(f"{k} {v['less_error_pct']:+.1f}" for k, v in r["outcomes"].items()))
        cov = []
        for T in have:
            te, _, q = read(n, T)
            for k, v in q.items():
                y = B.Y[k][te]
                ok = ~np.isnan(y) & ~np.isnan(v[:, 1])
                cov.append((y[ok], v[ok, 1], v[ok, 9], B.age[te][ok], np.full(ok.sum(), k)))
        if cov:
            c = [np.concatenate([x[i] for x in cov]) for i in range(5)]
            by = {k: round(100 * float(held(*c[:3])[c[4] == k].mean()), 1) for k in np.unique(c[4])}
            print(" " * 23 + "80% ranges hold: " + ", ".join(f"{a} {v['inside_pct']}" for a, v in coverage(*c[:4]).items()) + "  by outcome " + str(by))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "build":                                   # built beside the old one, then swapped, so running jobs are not disturbed
        from .load import both
        from . import own
        third = "children" in sys.argv[2:]
        assert not third or KEEP != f"{HOME}/bench", "the first two surveys keep their bench: name another folder in LIFE_BENCH"
        people, waves, extra = both(children=third)
        new = KEEP + "_new"
        from .run_xgb import alone
        with alone():                                             # it needs several GB for a minute: not while a fit builds its table
            o, p, y = build(people, waves, extra, keep=new)
        own.truth(children=third).to_parquet(f"{new}/truth.parquet")
        if os.path.isdir(KEEP):
            import shutil
            if os.path.isdir(f"{KEEP}/xgb"):
                shutil.copytree(f"{KEEP}/xgb", f"{new}/xgb", dirs_exist_ok=True)
            shutil.rmtree(KEEP + "_old", ignore_errors=True)
            os.rename(KEEP, KEEP + "_old")
        os.rename(new, KEEP)
        print(len(people), "people", len(o), "interviews", len(p), "pairs", {k: int((~np.isnan(v["y"]) & p.five.to_numpy()).sum()) for k, v in y.items()})
    elif sys.argv[1] == "open":
        without_sealed(*sys.argv[2:4])
    else:
        board(sys.argv[2:] or sorted(os.listdir(f"{KEEP}/runs")))
