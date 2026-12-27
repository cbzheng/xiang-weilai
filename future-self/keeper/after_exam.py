"""Writes exam_log/after_exam.json: group figures worked out after the exam. Nothing in it is typed by hand and no cell has fewer than 10 people."""
import sys, json
from paths import OUT as FOLDER
from earnings import *                                       # my own reading and scoring (data.py, score.py, earnings.py)
from lives import bench, exam                                # only for the corrected ranges(), as asked
OUT, MOOD_LEFT_OUT = FOLDER + "/after_exam.json", {"B": ["mood"]}      # mood in test B: fewer than 10 people
r2 = lambda x, n=2: round(float(x), n)

# 1. ranges, by the project's corrected code
E = bench.load(exam.DIR); ranges = {"all_years": exam.ranges(E, exam.SCORED), "B": exam.ranges(E, exam.TESTS["B"]), "C": exam.ranges(E, exam.TESTS["C"]),
                                    "small": exam.ranges(E, exam.SCORED, "smallrange"), "small_latest": exam.ranges(E, exam.TESTS["B"], "smallrange")}
for t, ks in MOOD_LEFT_OUT.items(): [ranges[t]["by_outcome"].pop(k) for k in ks]
ranges = json.loads(json.dumps(ranges, default=float))

# 2. how many
main, _ = own_rows(MAIN, 1); second, _ = own_rows(SECOND, 0); counts, anyone = {}, set()
for t, d in (("A", main), ("A2", second)):
    counts[t] = {"people": d.pid.nunique(), "families": d.fam.nunique(), "interviews": len(d[["pid", "asked"]].drop_duplicates()), "forecasts": len(d)}; anyone |= set(d.pid)
for t, ys in (("B", B), ("C", C)):
    P, F, I, n = set(), set(), set(), 0
    for T in ys:
        z = saved(T); m = int(z["n5"]); te = z["te"][:m]
        for k in POOLED:
            if f"ours|{k}" not in z or k in MOOD_LEFT_OUT.get(t, []): continue
            g = a[te][np.isfinite(Y[f"{k}|y"][te]) & np.isfinite(z[f"ours|{k}"][:m])]; n += len(g); I |= set(g.tolist())
    i = np.array(sorted(I)); counts[t] = {"people": len(set(pid[i].tolist())), "families": len(set(fam[i].tolist())), "interviews": len(i), "forecasts": n}; anyone |= set(pid[i].tolist())
counts["any"] = {"people": len(anyone)}

# 3. called wrong when each forecaster is rounded to its more likely answer
def called(years):
    out, rows = {}, {}
    for k in YESNO:
        r = []
        for T in years:
            z = saved(T)
            if f"ours|{k}" not in z or f"xgb|{k}" not in z: continue
            m = int(z["n5"]); te = z["te"][:m]; y, o, x, t = (np.asarray(v, float) for v in (Y[f"{k}|y"][te], z[f"ours|{k}"][:m], z[f"xgb|{k}"][:m], Y[f"{k}|t"][te])); g = np.isfinite(y + o + x + t)
            r.append(np.stack([(o[g] >= .5) != (y[g] == 1), (x[g] >= .5) != (y[g] == 1), (t[g] == 1) != (y[g] == 1), fam[a[te]][g]], 1).astype(float))
        r = np.concatenate(r)
        if len(r) >= 300: rows[k] = r; out[k] = dict(zip(("ours", "xgb", "today"), (r2(100 * v, 3) for v in r[:, :3].mean(0))))
    avg = np.mean([r[:, :3].mean(0) for r in rows.values()], 0); out["average"] = dict(zip(("ours", "xgb", "today"), (r2(100 * v, 3) for v in avg)))
    every = {f: i for i, f in enumerate(sorted(set().union(*[set(r[:, 3].tolist()) for r in rows.values()])))}; F = len(every); S, N = np.zeros((F, len(rows), 3)), np.zeros((F, len(rows)))
    for i, r in enumerate(rows.values()): at = np.array([every[f] for f in r[:, 3].tolist()]); np.add.at(S[:, i], at, r[:, :3]); np.add.at(N[:, i], at, 1.)
    rg, d = np.random.default_rng(7), []
    for _ in range(20): w = rg.multinomial(F, np.full(F, 1 / F), size=100).astype(float); v = (np.einsum("df,fkj->dkj", w, S) / (w @ N)[:, :, None]).mean(1); d.append(np.stack([v[:, 2] - v[:, 0], v[:, 1] - v[:, 0]], 1))
    d = 100 * np.concatenate(d)
    out["ours_fewer_wrong_points"] = {n: {"points": r2(100 * (avg[i] - avg[0])), "from": r2(np.quantile(d[:, j], .025)), "to": r2(np.quantile(d[:, j], .975))} for n, i, j in (("than_today", 2, 0), ("than_xgb", 1, 1))}
    return out
wrong = {"B": called(B), "C": called(C)}

# 4. test A without the event that is put together from three stated chances
d = main[main.event != "work20"]; p4 = pooled({e: (g.fam.to_numpy(), ((g.ours - g.real) ** 2).to_numpy(), ((g.said - g.real) ** 2).to_numpy()) for e, g in d.groupby("event")})["pooled"]
own4 = dict(zip(("less_error_pct", "from", "to"), map(r2, p4)))

# 5. earnings in test B, an end that is met exactly counts as inside
e = table(B); e["below"], e["above"] = e.y < e.lo - 1e-5, e.y > e.hi + 1e-5; e5 = {"NLSY79": {}, "NLSY97": {}}
for (sv, y0), g in e.groupby(["sv", "end"]):
    if g.pid.nunique() >= 100: e5[sv][str(int(y0))] = {"inside": r2(100 * (1 - g.below.mean() - g.above.mean()), 1), "below": r2(100 * g.below.mean(), 1), "above": r2(100 * g.above.mean(), 1), "under_1000_forecast": r2(100 * g.p0.mean(), 1), "under_1000_happened": r2(100 * (g.y < NEAR).mean(), 1), "forecasts": len(g)}
h = e[(e.sv == "NLSY97") & ~e.start0 & (e.y > NEAR)]
e5["NLSY97_earners_median_above_middle_of_forecast_pct"] = {str(int(y0)): r2(100 * (np.exp((g.y - g.mid).median()) - 1), 1) for y0, g in h.groupby("end") if g.pid.nunique() >= 100}

out = {"ranges_counted_right": ranges, "counts": counts, "called_wrong_pct": wrong, "own_without_work20": own4, "earnings_B": e5}
def small(x, path=""):
    if isinstance(x, dict):
        for k in ("n", "people", "families", "forecasts", "interviews"):
            assert not (isinstance(x.get(k), (int, float)) and x[k] < 10), path
        for k, v in x.items(): small(v, path + "/" + k)
    else: assert isinstance(x, (int, float)) and np.isfinite(x), path
small(out); text = json.dumps(out, indent=1, default=int); json.loads(text); open(OUT, "w").write(text + "\n"); print(text)
