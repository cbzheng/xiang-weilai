"""Why the 80% ranges for yearly earnings hold too few people in test B. Group figures; nothing under 10 people."""
from score import *
ZERO, NEAR = np.log(2000.), np.log(3000.); LV = np.array([.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95])
def table(years, k="earnings"):
    r = []
    for T in years:
        z = saved(T); n = int(z["n5"]); te = z["te"][:n]; y, q, m = Y[f"{k}|y"][te].astype(float), z[f"range|{k}"][:n].astype(float), z[f"ours|{k}"][:n].astype(float); g = np.isfinite(y) & np.isfinite(q[:, 1]); i, j = a[te][g], b[te][g]; q = q[g]
        d = pd.DataFrame({"T": T, "pid": pid[i], "sv": np.where(survey[i] == 0, "NLSY79", "NLSY97"), "head": year[i], "end": year[j], "age": age[i], "y": y[g], "lo": q[:, 1], "hi": q[:, 9], "mid": q[:, 5], "ours": m[g], "now": Y[f"{k}|t"][te][g], "hours": col("hoursyear")[j], "work": col("work")[j], "worknow": col("work_last")[i]})
        d["below"], d["above"] = d.y < d.lo - 1e-9, d.y > d.hi + 1e-9; d["zero"] = d.y < ZERO + 1e-6; d["start0"] = d.lo <= ZERO + 1e-6
        # chance the forecast gives to earning less than $1,000: read off the eleven saved levels (the two moved ends left out)
        keep = [0, 2, 3, 4, 5, 6, 7, 8, 10]; Q, L = q[:, keep], LV[keep]; d["p0"] = [np.interp(NEAR, np.r_[v[0] - 1e-6, np.maximum.accumulate(v) + np.arange(len(v)) * 1e-9], np.r_[0, L]) if v[0] < NEAR else 0. for v in Q]; d["p0"] = np.where(Q[:, -1] <= NEAR, .975, d.p0)
        r.append(d)
    return pd.concat(r, ignore_index=True)
def show(g, by, title):
    t = g.groupby(by).agg(forecasts=("y", "size"), people=("pid", "nunique"), inside=("below", lambda s: 0), below=("below", "mean"), above=("above", "mean"), starts_at_nothing=("start0", "mean"), really_nothing=("zero", "mean"), forecast_under_1000=("p0", "mean"), really_under_1000=("y", lambda s: (s < NEAR).mean()))
    t["inside"] = 1 - t.below - t.above; t = t[t.people >= 10]; x = [c for c in t if c not in ("forecasts", "people")]; t[x] = (100 * t[x]).round(1); print("\n" + title); print(t.to_string())
if __name__ == "__main__":
    e, c = table(B), table(C); print("earnings, test B: inside %.1f%%  below %.1f%%  above %.1f%%  | test C: inside %.1f%%  below %.1f%%  above %.1f%%" % tuple(100 * x for x in (1 - e.below.mean() - e.above.mean(), e.below.mean(), e.above.mean(), 1 - c.below.mean() - c.above.mean(), c.below.mean(), c.above.mean())))
    show(e, ["sv", "end"], "TEST B by survey and outcome year"); show(e, ["sv", "head"], "TEST B by survey and year forecast from"); show(e, ["sv", "start0"], "TEST B by whether the range starts at nothing"); show(e, ["sv", "end", "start0"], "TEST B, both")
    show(c, ["T", "sv"], "TEST C for comparison"); show(c, ["start0"], "TEST C by whether the range starts at nothing")
    print("\nwho misses, test B (percent of each kind of miss):")
    for sv, g in e.groupby("sv"):
        lo, hi = g[g.below], g[g.above]; print(f"  {sv}: below the range {len(lo)}: exactly nothing {100*lo.zero.mean():.0f}%, of those with nothing: not working at that interview {100*(lo[lo.zero].work == 0).mean():.0f}%, over 500 hours of work recorded for the year {100*(lo[lo.zero].hours > 500).mean():.0f}%")
        print(f"          above the range {len(hi)}: range started at nothing {100*hi.start0.mean():.0f}%; had nothing when forecast {100*(hi.now < NEAR).mean():.0f}%; real earnings against the middle of the forecast, median x{np.exp((hi.y - hi.mid).median()):.2f}")
