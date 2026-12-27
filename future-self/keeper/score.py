"""The scoring rules of PROTOCOL.md, written afresh. Families are drawn by handing every family a random number of appearances."""
import numpy as np
from data import *
DRAWS = 2000


def pooled(parts, seed=20261225):
    """parts: {outcome: (family, squared error of the forecaster, squared error of the baseline)}. Less error in %, with 95% intervals."""
    names = list(parts); every = {f: i for i, f in enumerate(sorted(set().union(*[set(v[0].tolist()) for v in parts.values()])))}
    F = len(every); m, g = np.zeros((F, len(names))), np.zeros((F, len(names)))
    for k, n in enumerate(names):
        at = np.array([every[f] for f in parts[n][0].tolist()]); np.add.at(m[:, k], at, parts[n][1]); np.add.at(g[:, k], at, parts[n][2])
    point = np.log(m.sum(0)) - np.log(g.sum(0)); r = np.random.Generator(np.random.PCG64(seed)); boot = np.empty((DRAWS, len(names)))
    for d in range(0, DRAWS, 100):
        w = r.multinomial(F, np.full(F, 1 / F), size=100).astype(float); boot[d:d + 100] = np.log(w @ m) - np.log(w @ g)
    less = lambda v: 100 * (1 - np.exp(v)); rng = lambda v: (less(np.quantile(v, .975)), less(np.quantile(v, .025)))
    return {"pooled": (less(point.mean()), *rng(boot.mean(1))), "each": {n: (less(point[k]), *rng(boot[:, k]), len(parts[n][0])) for k, n in enumerate(names)}, "families": F}


def five_year(years, who, base, outcomes=POOLED, only=None):
    """Squared errors on the five-year rows of these fits; base = 'today' or the name of another saved forecaster."""
    out = {}
    for k in outcomes:
        f, x, y = [], [], []
        for T in years:
            z = saved(T); n = int(z["n5"]); te = z["te"][:n]
            if f"{who}|{k}" not in z or (base != "today" and f"{base}|{k}" not in z): continue
            t = Y[f"{k}|y"][te].astype(float); u = z[f"{who}|{k}"][:n].astype(float); v = (Y[f"{k}|t"][te] if base == "today" else z[f"{base}|{k}"][:n]).astype(float)
            q = np.isfinite(t) & np.isfinite(u) & np.isfinite(v)
            if only is not None: q &= survey[a[te]] == only
            f.append(fam[a[te]][q]); x.append((u[q] - t[q]) ** 2); y.append((v[q] - t[q]) ** 2)
        if f and sum(map(len, f)) >= 300: out[k] = tuple(map(np.concatenate, (f, x, y)))
    return out


MAIN = {"newchild": ("own_newchild", [2001, 2009, 2010, 2011, 2015]), "married": ("own_married", [2001, 2009, 2010, 2011]), "firstwed": ("own_firstwed", [2000]),
        "student": ("own_student", [2000, 2001]), "work20": ("own_work", [2000])}
SECOND = {"newchild": ("own_newchild", [1983, 1984, 1985, 1986, 1988, 1990, 1992, 1994])}


def own_rows(events, sv):
    """One line per event, person and round asked: what the person said, what was on record 60 months later, and every saved forecast."""
    tr = pd.read_parquet(D + "truth.parquet").set_index(["pid", "year"]); out = []
    for ev, (c, ys) in events.items():
        said = col(c + "_now")
        for T in sorted({int(f[:-4]) for f in __import__("os").listdir(D + "out") if f[:-4].isdigit()}):
            z = saved(T); at = int(z["n5"])
            for s, asked, size in zip(z["survey"], z["asked"], z["size"]):
                rows = np.arange(at, at + int(size)); at += int(size)
                if int(s) != sv or int(asked) not in ys: continue
                i = a[z["te"][rows]]; assert (year[i] == int(asked)).all() and (survey[i] == sv).all() and all(x in sealed for x in pid[i].tolist())
                d = pd.DataFrame({"event": ev, "pid": pid[i], "fam": fam[i], "asked": int(asked), "fit": T, "age": age[i], "said": said[i], "real": tr[ev].reindex(pd.MultiIndex.from_arrays([pid[i], year[i]])).to_numpy(float)})
                for who in ("ours", "xgb", "small", "xgbform"):
                    if f"{who}|{ev}" in z: d[who] = z[f"{who}|{ev}"][rows].astype(float)
                out.append(d)
    d = pd.concat(out, ignore_index=True); d = d[d.said.notna()].sort_values(["event", "pid", "asked"])
    late = d.asked.between(2009, 2011); first = ~late | ~d[late].duplicated(["event", "pid"]).reindex(d.index, fill_value=False)      # a person's first answer of 2009-2011 counts
    return d[first & d.real.notna()].reset_index(drop=True), d
