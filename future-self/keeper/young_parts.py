"""The second exam by part of the sample: children whose mother belongs to the nationally representative part of the NLSY79, and the over-sampled part (Black, Hispanic and poorer
families were counted more often there). From the saved forecasts; group figures only."""
import sys, json, os, numpy as np; import paths; sys.argv = ["x", paths.EXAM2, "-", "2010,2012,2014"]
from young_recount import *
OUT = paths.OUT + "/young_parts.json"; g = np.load(D + "representative.npz"); rep = np.isin(pid[a], g["pid"][g["rep"]]); PART = {"representative": rep, "over-sampled": ~rep}; LEAST = 300
def split(P, Q, sel):
    """P: {outcome: (rows, expected value)}, Q: {amount: (rows, low, high)}"""
    te = P["work"][0]; te = te[sel[te]]; d = dict(people=int(len(np.unique(pid[a[te]]))), interviews=int(len(te)), chances={}, amounts={}); gaps = []
    for k in YESNO:
        t, m = P[k]; y = Y[f"{k}|y"][t].astype(float) if k not in TRUTH_FOR else TRUTH_FOR[k][t]; q = np.isfinite(y) & np.isfinite(m) & sel[t]
        if q.sum() >= LEAST: d["chances"][k] = dict(given=round(100 * m[q].mean(), 1), happened=round(100 * y[q].mean(), 1), n=int(q.sum())); gaps.append(abs(100 * m[q].mean() - 100 * y[q].mean()))
    d["average_gap"] = round(float(np.mean(gaps)), 1); inside = []
    for k in RANGES:
        if k not in P or k not in Q: continue
        t, m = P[k]; t2, lo, hi = Q[k]; assert np.array_equal(t, t2); y = Y[f"{k}|y"][t].astype(float); q = np.isfinite(y) & np.isfinite(m) & sel[t]; tol = 1e-6 * np.maximum(1, np.abs(y)); h = ((y >= lo - tol) & (y <= hi + tol))[q]; off = (m[q] - y[q]).mean()
        if q.sum() >= LEAST: inside.append(h); d["amounts"][k] = dict(off=round(float(off if k == "hours" else 100 * np.expm1(off)), 1), in_range_pct=round(100 * h.mean(), 1), n=int(q.sum()))
    d["ranges_hold_pct"] = round(100 * float(np.concatenate(inside).mean()), 1); return d
TRUTH_FOR = {}; out = {"about": "Second exam by part of the sample, by the keeper, from the saved forecasts; decides nothing. representative: the child's mother belongs to the part of the NLSY79 that stood for the whole country; over-sampled: Black, Hispanic and poorer "
                       "families that were counted more often. Chances in %; off: how far the forecast was from what came, hours a week for hours, percent for pay and household income, minus: too low. Outcomes with at least 300 interviews. Group figures only."}
if __name__ == "__main__":
    if os.path.exists(OUT): out = {**json.load(open(OUT)), "about": out["about"]}
    for name, v in (("new", "learns"), ("old", "stands")): P, _, Q = forecasts(v, "small"); out[name] = {part: split(P, Q, sel) for part, sel in PART.items()}
    json.dump(out, open(OUT, "w"), indent=1)
    for name in ("new", "old"):
        for part, d in out[name].items(): print(f"{name} | {part}: {d['people']} people, {d['interviews']} interviews | average gap {d['average_gap']} | " + ", ".join(f"{k} {x['given']}/{x['happened']}" for k, x in d["chances"].items()) + " | off: " + ", ".join(f"{k} {x['off']:+.1f}" for k, x in d["amounts"].items()) + f" | ranges hold {d['ranges_hold_pct']} (" + ", ".join(f"{k} {x['in_range_pct']}" for k, x in d["amounts"].items()) + ")")
