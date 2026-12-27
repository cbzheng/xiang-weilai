"""Writes exam_log/young_large_extra.json: extra readings of the large model in the second exam. They decide nothing. Saved forecasts only, nothing is fitted; group figures only."""
import sys, os, json, re, numpy as np; import paths; sys.argv = ["x", paths.EXAM2, "-", "2010,2012,2014"]
from young_recount import *; os.environ["YOUNG_DIR"] = D[:-1]; from lives import young, blend; from lives.score import compare, held          # the intervals of lives/young.py: 2,000 draws of whole families
OUT = paths.OUT + "/young_large_extra.json"; PRINT = json.load(open(paths.RESULTS + "/young_large.json"))["stands"]["large"]; g = np.load(D + "representative.npz"); rep = np.isin(pid[a], g["pid"][g["rep"]]); who_ = pid[a]; small = []
def people(rows): n = int(len(np.unique(who_[rows]))); small.append(n); return n
def order(P): return {k: (te[o], m[o]) for k, (te, m) in P.items() for o in [np.argsort(te)]}
def large():
    E, got = young.gathered("stands"); P, Q = {}, {}
    for T, some in got.items():
        for te, n, M_, Q_ in some:
            for k, v in M_["large"].items(): P.setdefault(k, []).append((te[:n], v[:n]))
            for k, v in Q_["large"].items(): Q.setdefault(k, []).append((te[:n], v[:n, 1], v[:n, 9]))
    j = lambda d: {k: tuple(np.concatenate([x[i] for x in v]) for i in range(len(v[0]))) for k, v in d.items()}; return order(j(P)), j(Q)
L, QL = large(); hand = blend.FRESH; blend.FRESH = 1.; L1, QL1 = large(); blend.FRESH = hand; assert all(np.array_equal(L[k][1], L1[k][1], equal_nan=True) for k in L), "the widening moved an expected value"
F = {"large": L, "trees alone": order(forecasts("stands", "trees")[0]), "network alone": order(forecasts("stands", "seq")[0]), "xgboost": order(forecasts("stands", "wide")[0]), "page": order(forecasts("stands", "small")[0]), "young": order(forecasts("learns", "small")[0])}
ALL = list(PRINT["against_xgboost"]["outcomes"]); SEVEN, THREE = list(PRINT["ranges"]["by_outcome"]), ["pay", "hours", "income"]; assert len(ALL) == 15 and len(SEVEN) == 7 and set(TEN) <= set(ALL)
def vs(x, y, ks):
    rows, at = [], []
    for k in ks:
        (te, m), (t2, w) = F[x][k], F[y][k]; assert np.array_equal(te, t2); r = Y[f"{k}|y"][te]; q = ~np.isnan(r + m + w)
        if q.sum() >= 300: rows.append(dict(name=k, fam=fam[a[te]][q], model=(m[q] - r[q]) ** 2, base=(w[q] - r[q]) ** 2)); at.append(te[q])
    c = compare(rows); every = np.unique(np.concatenate(at)); [c["outcomes"][r["name"]].update(people=people(t)) for r, t in zip(rows, at)]; return dict(rests_on=dict(people=people(every), interviews=int(len(every)), outcomes=len(rows)), **c)
def ranges(Q, ks):
    I, G, W, by = [], [], [], {}
    for k in ks:
        te, lo, hi = Q[k]; y = Y[f"{k}|y"][te].astype(float); q = ~np.isnan(y) & ~np.isnan(lo); h = held(y[q], lo[q], hi[q]); I.append(h); G.append(old[te][q]); W.append(te[q]); by[k] = dict(inside_pct=round(100 * float(h.mean()), 1), n=int(q.sum()), people=people(te[q]))
    h, w, t = map(np.concatenate, (I, G, W)); cell = lambda s: dict(inside_pct=round(100 * float(h[s].mean()), 1), n=int(s.sum()), people=people(t[s])); return dict(all=cell(np.ones(len(h), bool)), by_age={"16-24": cell((w >= 16) & (w < 25)), "25-35": cell((w >= 25) & (w < 36))}, by_amount=by)
def chances(sel):
    out, gaps, at = {}, [], []
    for k in YESNO:
        te, m = L[k]; r = Y[f"{k}|y"][te]; q = ~np.isnan(r + m) & sel[te]; assert q.sum() >= 300; at.append(te[q]); out[k] = dict(given=round(100 * float(m[q].mean()), 1), happened=round(100 * float(r[q].mean()), 1), n=int(q.sum()), people=people(te[q])); gaps.append(abs(100 * float(m[q].mean()) - 100 * float(r[q].mean())))
    every = np.unique(np.concatenate(at)); return dict(rests_on=dict(people=people(every), interviews=int(len(every))), outcomes=out, average_gap=round(float(np.mean(gaps)), 1))
both = lambda Q: {"the three amounts of item 61 (d)": ranges(Q, THREE), "the seven amounts of the print": ranges(Q, SEVEN)}; te = L["work"][0]
out = dict(about="Second exam, the large model as it stands: extra readings by the keeper from the saved forecasts. They decide nothing. Nothing was fitted for them. less_error_pct: how much less squared error the first makes than the second (minus: more), pooled over the outcomes, with the "
                 "95% interval of lives/young.py (2,000 draws of whole families). n: interviews with an answer. Group figures only, no cell under 60 people.", people=people(te), interviews=int(len(te)),
           rounds="interviews of 2010, 2012 and 2014, answers four or six years later; children of the NLSY79 women aged 16 to 35: the sealed ones, and the open ones on interviews after 2014",
           ranges={"about": f"How often the 80% ranges held. The print counts seven amounts; item 61 (d) names three. without_widening: the same without the factor of {hand} set by hand in lives/blend.py (FRESH) for a survey nobody has been followed in yet. That is hindsight and changes no verdict.", **both(QL), "without_widening": both(QL1)},
           members_against_xgboost={"about": "The two halves of the large model, each alone, and the blend, against the same XGBoost (all 465 columns, one fit for each outcome and round).", **{f"on the {n}": {m: vs(m, "xgboost", ks) for m in ("trees alone", "network alone", "large")} for n, ks in (("15 outcomes of the print", ALL), ("10 outcomes of the page's model", TEN))}},
           large_against_page={"about": "On the ten outcomes both forecast, the same interviews for both. as it stood: the page's model of the first exam (small in stands); version for young adults: small in learns. model_v7.json is not among them.", "against the page model as it stood": vs("large", "page", TEN), "against the version for young adults": vs("large", "young", TEN)},
           average_gap={"about": "Chances given and what happened, in percent; average_gap: the average distance over the eight yes/no outcomes, in points. representative: the child's mother belongs to the part of the NLSY79 that stood for the whole country; over-sampled: the rest, mostly Black, Hispanic and poorer families.",
                        "everyone": chances(np.ones(len(a), bool)), "born 1985 or later": chances(born >= 1985), "representative": chances(rep), "over-sampled": chances(~rep)})
assert min(small) >= 60; json.dump(out, open(OUT, "w"), indent=1)
m15 = out["members_against_xgboost"]["on the 15 outcomes of the print"]["large"]; strip = lambda c: {k: {x: v[x] for x in ("less_error_pct", "from", "to", "n")} for k, v in c["outcomes"].items()}
print("blend against XGBoost equals the print, digit for digit:", m15["pooled"] == PRINT["against_xgboost"]["pooled"], strip(m15) == strip(PRINT["against_xgboost"])); s7 = out["ranges"]["the seven amounts of the print"]; print("ranges of the seven equal the print:", s7["all"]["inside_pct"] == PRINT["ranges"]["all"]["inside_pct"], {k: v["inside_pct"] for k, v in s7["by_age"].items()} == {k: v["inside_pct"] for k, v in PRINT["ranges"]["by_age"].items()}, {k: v["inside_pct"] for k, v in s7["by_amount"].items()} == PRINT["ranges"]["by_outcome"])
line = lambda c: f"{c['pooled']['less_error_pct']:+.2f}% ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f}), {c['rests_on']['people']} people, {c['rests_on']['interviews']} interviews"
for w in ("the three amounts of item 61 (d)", "the seven amounts of the print"): [print(f"ranges, {w}{t}:", x["all"], {k: v["inside_pct"] for k, v in x["by_age"].items()}, {k: v["inside_pct"] for k, v in x["by_amount"].items()}) for t, x in (("", out["ranges"][w]), (", without the widening", out["ranges"]["without_widening"][w]))]
for n, c in out["members_against_xgboost"].items(): [print(n, "|", m, line(v)) for m, v in c.items()] if n != "about" else None
for n, c in out["large_against_page"].items(): print("large", n, line(c), "|", ", ".join(f"{k} {v['less_error_pct']:+.1f}" for k, v in c["outcomes"].items())) if n != "about" else None
for n, c in out["average_gap"].items(): print(f"{n}: average gap {c['average_gap']}, {c['rests_on']['people']} people | " + ", ".join(f"{k} {v['given']}/{v['happened']}" for k, v in c["outcomes"].items())) if n != "about" else None
print("fewest people behind any figure:", min(small), "| fewest interviews:", min(int(x) for x in re.findall(r'"n": (\d+)', open(OUT).read())))
