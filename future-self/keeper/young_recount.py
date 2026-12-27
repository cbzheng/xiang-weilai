"""The second exam again, with code of my own: item 61 of PROTOCOL.md, from the saved forecasts and the answers. Nothing is imported from the project.
    young_recount.py <folder> <report.json or -> <rounds>"""
import sys, json, numpy as np, pandas as pd; from paths import DATA
D, REP, T3 = sys.argv[1].rstrip("/") + "/", sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
TEN = ["work", "moreschool", "student", "married", "partner", "newchild", "owner", "poorhealth", "pay", "income"]; RANGES = ["pay", "hours", "income"]; YESNO = TEN[:8]
z = np.load(D + "id.npz"); pid, fam, year, age = (z[c] for c in ("pid", "fam", "year", "age")); cols = {c: i for i, c in enumerate(json.load(open(D + "meta.json"))["cols"])}; M = np.load(D + "m.npy", mmap_mode="r"); col = lambda c: np.asarray(M[cols[c]], float)
p = pd.read_parquet(D + "p.parquet"); a, b, five, ask = p.a.to_numpy(), p.b.to_numpy(), p.five.to_numpy(bool), p["ask"].to_numpy(bool); Y = np.load(D + "y.npz")
try: sealed = np.load(D + "sealed_people.npy")
except FileNotFoundError: sealed = np.array([], int)
exam = len(sealed) > 0; hid = np.isin(pid, sealed)[a]; born = col("born")[a]; old = age[a]; TRUTH = pd.read_parquet(D + "truth.parquet").set_index(["pid", "year"]).newchild
def forecasts(version, who):
    """{outcome: (rows, value)} for the five-year pairs, {..} for their own forecasts, {amount: (rows, low, high)}; every round and every part of the families."""
    pairs, said, rng = {}, {}, {}
    for T in T3:
        for f in range(5 if version == "learns" else 1):
            v = np.load(f"{D}young/{T}_{version}_{who}_{f}.npz"); te, n = v["te"], int(v["n5"]); assert (year[a[te]] == T).all() and five[te[:n]].all() and ask[te[n:]].all()
            for k in v.files:
                if k.startswith("m|"): pairs.setdefault(k[2:], []).append((te[:n], v[k][:n].astype(float))); said.setdefault(k[2:], []).append((te[n:], v[k][n:].astype(float)))
                if k.startswith("q|"): rng.setdefault(k[2:], []).append((te[:n], v[k][:n, 1].astype(float), v[k][:n, 9].astype(float)))
    j = lambda d: {k: tuple(np.concatenate([x[i] for x in v]) for i in range(len(v[0]))) for k, v in d.items()}; return j(pairs), j(said), j(rng)
def pooled(parts, seed=20261226, draws=2000):
    """{outcome: (family, our squared error, theirs)} -> less error in %, whole families drawn again: each gets a random number of appearances."""
    names = list(parts); every = {f: i for i, f in enumerate(sorted(set().union(*[set(v[0].tolist()) for v in parts.values()])))}; F = len(every); m, g = np.zeros((F, len(names))), np.zeros((F, len(names)))
    for k, n in enumerate(names): at = np.array([every[f] for f in parts[n][0].tolist()]); np.add.at(m[:, k], at, parts[n][1]); np.add.at(g[:, k], at, parts[n][2])
    point = np.log(m.sum(0)) - np.log(g.sum(0)); r = np.random.Generator(np.random.PCG64(seed)); boot = np.concatenate([np.log(w @ m) - np.log(w @ g) for _ in range(draws // 100) for w in [r.multinomial(F, np.full(F, 1 / F), size=100).astype(float)]]); less = lambda v: 100 * (1 - np.exp(v))
    return less(point.mean()), less(np.quantile(boot.mean(1), .975)), less(np.quantile(boot.mean(1), .025)), {n: less(point[k]) for k, n in enumerate(names)}
def against(P, base, only=None):
    out = {}
    for k in TEN:
        if k not in P or (isinstance(base, dict) and k not in base): continue
        te, m = P[k]; y, t = Y[f"{k}|y"][te].astype(float), Y[f"{k}|t"][te].astype(float) if base == "today" else base[k][1]; assert base == "today" or np.array_equal(base[k][0], te)
        q = np.isfinite(y) & np.isfinite(m) & np.isfinite(t) & (True if only is None else only[te])
        if q.sum() >= 300: out[k] = (fam[a[te]][q], (m[q] - y[q]) ** 2, (t[q] - y[q]) ** 2)
    return pooled(out)
s = lambda r: f"{r[0]:+.2f}% ({r[1]:+.2f} to {r[2]:+.2f})"; R = json.load(open(REP)) if REP != "-" else None
def printed(*path):
    x = R
    for k in path: x = x.get(k) if x else None
    return "" if x is None else f"   printed {x['less_error_pct']:+.2f} ({x['from']:+.2f} to {x['to']:+.2f})" if isinstance(x, dict) and "less_error_pct" in x else f"   printed {x}"
def their_own(said):
    te, m = said["newchild"]; i = a[te]; d = pd.DataFrame(dict(f=fam[i], T=year[i], m=m, said=col("own_newchild_now")[i], real=TRUTH.reindex(pd.MultiIndex.from_arrays([pid[i], year[i]])).to_numpy(float), pid=pid[i])).dropna(); return pooled({"newchild": (d.f.to_numpy(), ((d.m - d.real) ** 2).to_numpy(), ((d.said - d.real) ** 2).to_numpy())}), d
def one(version, who="small", foe="form"):
    P, S, Q = forecasts(version, who); X, _, _ = forecasts(version, foe); te = P["work"][0]; print(f"\n== {version}: {len(np.unique(pid[a[te]]))} people, {len(np.unique(te))} interviews (each once: {len(te) == len(np.unique(te))})", printed(version, "people"), printed(version, "forecast_rows")); n = version, who
    A, d = their_own(S); print("(a) against their own forecast of a child:", s(A), f"| {len(d)} forecasts by {d.pid.nunique()} people", printed(*n, "against_themselves", "said", "pooled"), printed(*n, "against_themselves", "forecasts"))
    B = against(P, "today"); print("(b) against same as today:              ", s(B), printed(*n, "against_today", "pooled"), "|", ", ".join(f"{k} {v:+.1f}" for k, v in B[3].items()))
    C = against(P, X); print("(c) against XGBoost:                    ", s(C), printed(*n, "against_xgboost", "pooled"), "|", ", ".join(f"{k} {v:+.1f}" for k, v in C[3].items()))
    inside, ages, by = [], [], {}
    for k in RANGES:
        t, lo, hi = Q[k]; y = Y[f"{k}|y"][t].astype(float); q = np.isfinite(y) & np.isfinite(lo); tol = 1e-6 * np.maximum(1, np.abs(y)); g = ((y >= lo - tol) & (y <= hi + tol))[q]; inside.append(g); ages.append(old[t][q]); by[k] = 100 * g.mean()
    g, w = np.concatenate(inside), np.concatenate(ages); share = {"all": 100 * g.mean(), "16-24": 100 * g[(w >= 16) & (w < 25)].mean(), "25-35": 100 * g[(w >= 25) & (w < 36)].mean()}; print("(d) 80% ranges hold", {k: round(v, 1) for k, v in share.items()}, {k: round(v, 1) for k, v in by.items()}, printed(*n, "ranges", "all", "inside_pct"), {k: v["inside_pct"] for k, v in R[version][who]["ranges"]["by_age"].items()} if R and R.get(version) else "")
    met = {"a": A[1] > 0, "b": B[1] > 0, "c": C[1] > 0, "d": 78 <= share["all"] <= 82 and 76 <= share["16-24"] <= 84 and 76 <= share["25-35"] <= 84}; print("    met:", {k: bool(v) for k, v in met.items()}, "-> passes" if all(met.values()) else "-> does not pass", printed(*n, "verdict"))
    t, m = P["married"]; y = Y["married|y"][t].astype(float); q = np.isfinite(y) & np.isfinite(m); new = q & (born[t] >= 1985); print(f"married: given {100*m[q].mean():.1f}, happened {100*y[q].mean():.1f}; born 1985 or later: given {100*m[new].mean():.1f}, happened {100*y[new].mean():.1f} ({new.sum()} interviews)", printed(*n, "chances", "said_against_happened", "married"), printed(*n, "born_1985_or_later", "chances", "said_against_happened", "married"))
    gap = lambda sel: np.mean([abs(100 * np.nanmean(P[k][1][o]) - 100 * np.nanmean(Y[f"{k}|y"][P[k][0]][o])) for k in YESNO for o in [np.isfinite(Y[f"{k}|y"][P[k][0]]) & np.isfinite(P[k][1]) & sel[P[k][0]]]]); print(f"given against happened, average of the eight yes/no outcomes: all {gap(np.ones(len(a), bool)):.1f} points, born 1985 or later {gap(born >= 1985):.1f}")
    if exam:
        for name, sel in (("sealed", hid), ("open", ~hid)): print(f"  {name}: against same as today {s(against(P, 'today', sel))}, against XGBoost {s(against(P, X, sel))}")
        for name, sel in (("16-24", (old >= 16) & (old < 25)), ("25-35", (old >= 25) & (old < 36)), ("born 1985 or later", born >= 1985)): print(f"  {name}: against same as today {s(against(P, 'today', sel))}, against XGBoost {s(against(P, X, sel))}")
    return P, S, C
if __name__ == "__main__":
    for version in ("learns", "stands"):
        try: P, S, C = one(version)
        except FileNotFoundError as e: print("no parts for", version, str(e)[-40:]); continue
        # everybody who should be forecast is, once, and nobody else
        kid, now = pid[a] >= 2_000_000, np.isin(year[a], T3) & (old >= 16) & (old < 36); should = kid & now & five & (hid | (year[b] > 2014) if exam else True); te = P["work"][0]; print("rows forecast are exactly the children of 16 to 35 with a judged later interview" + (" that counts" if exam else "") + ":", set(te.tolist()) == set(np.flatnonzero(should).tolist()))
        if exam: t = S["newchild"][0]; prac = pd.read_parquet(DATA + "/bench3/truth.parquet").set_index(["pid", "year"]).newchild; known = lambda i: prac.reindex(pd.MultiIndex.from_arrays([pid[a[i]], year[a[i]]])).notna().to_numpy(); print("their own forecasts: every one of a sealed child, and of an open one those not on record in practice:", set(t.tolist()) == set(i for i in np.flatnonzero(kid & now & ask) if hid[i]) | set(np.flatnonzero(kid & now & ask & ~hid)[~known(np.flatnonzero(kid & now & ask & ~hid))].tolist()))
