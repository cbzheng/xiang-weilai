"""Writes exam_log/young_extra.json: readings of the second exam that decide nothing (PROTOCOL.md, items 66 and 67). Saved forecasts only, group figures only."""
import sys, json, numpy as np; from paths import *; sys.argv = ["x", EXAM2, "-", "2010,2012,2014"]
from young_recount import *; from lives.score import compare                  # the intervals of lives/young.py: 2,000 draws of whole families, the same draws
F = {(v, w): forecasts(v, w)[0] for v in ("learns", "stands") for w in ("small", "form")}; F = {n: {k: (te[o], m[o]) for k, (te, m) in P.items() if k in TEN for o in [np.argsort(te)]} for n, P in F.items()}
for k in TEN: assert all(np.array_equal(F["learns", "small"][k][0], F[n][k][0]) for n in list(F))
mean = lambda x, y: {k: (F[x][k][0], (F[x][k][1] + F[y][k][1]) / 2) for k in TEN}
NEW, OLD, X, X1 = ("learns", "small"), ("stands", "small"), ("learns", "form"), ("stands", "form"); F["both XGBoosts"], F["both versions"] = mean(X, X1), mean(NEW, OLD); BY = np.array([1985.])
def vs(x, y):
    rows = []
    for k in TEN:
        (te, m), (_, w) = F[x][k], F[y][k]; r = Y[f"{k}|y"][te]; q = ~np.isnan(r + m + w)
        if q.sum() >= 300: rows.append(dict(name=k, fam=fam[a[te]][q], model=(m[q] - r[q]) ** 2, base=(w[q] - r[q]) ** 2))
    return compare(rows)
def chances(x, sel):
    out = {}
    for k in YESNO:
        te, m = F[x][k]; r = Y[f"{k}|y"][te]; q = ~np.isnan(r + m) & sel[te]; out[k] = dict(given=round(100 * float(m[q].mean()), 1), happened=round(100 * float(r[q].mean()), 1), n=int(q.sum())); assert q.sum() >= 300
    return dict(outcomes=out, average_gap=round(float(np.mean([abs(100 * m[q].mean() - 100 * r[q].mean()) for k in YESNO for te, m in [F[x][k]] for r in [Y[f"{k}|y"][te]] for q in [~np.isnan(r + m) & sel[te]]])), 1))
def pay_off(x, by):
    te, m = F[x]["pay"]; r = Y["pay|y"][te]; ok = ~np.isnan(r + m); out = {}
    for y in sorted(set(by[te].tolist())) + ["all"]:
        q = ok & (True if y == "all" else by[te] == y)
        if q.sum() >= 100: out[str(y)] = dict(off_pct=round(100 * float(np.exp((m[q] - r[q]).mean()) - 1), 1), n=int(q.sum()))
    return out
everyone, late = np.ones(len(a), bool), born >= 1985; te = F[NEW]["work"][0]; versions = {"new": NEW, "old": OLD}
out = dict(about="Second exam: readings that decide nothing, by the keeper, from the saved forecasts. new: the version for young adults; old: the page's model of the first exam. less_error_pct: how much less squared error the first "
                 "makes than the second, pooled over the ten outcomes, with the 95% interval of lives/young.py. Group figures only.", people=int(len(np.unique(pid[a[te]]))), interviews=int(len(te)),
           against_xgboost={n: {"of part (c)": vs(v, X), "first exam's kind": vs(v, X1), "average of the two": vs(v, "both XGBoosts")} for n, v in versions.items()}, xgboost_of_part_c_against_first_kind=vs(X, X1),
           versions={"new against old": vs(NEW, OLD), "average of both against new": vs("both versions", NEW), "average of both against old": vs("both versions", OLD), "average of both against first exam's kind of XGBoost": vs("both versions", X1)},
           chances={n: {"everyone": chances(v, everyone), "born 1985 or later": chances(v, late)} for n, v in {**versions, "average of both": "both versions"}.items()},
           hourly_pay={"about": "How far the forecast was from what was earned, on average on the log scale, in percent; minus: too low.", **{n: {"by round of the forecast": pay_off(v, year[a]), "by round of the answer": pay_off(v, year[b])} for n, v in versions.items()}})
json.dump(out, open(OUT + "/young_extra.json", "w"), indent=1)
R = json.load(open(RESULTS + "/young_exam.json")); same = lambda x, y: x["pooled"] == y["pooled"] and x["outcomes"] == y["outcomes"]; print("first lines equal what the exam printed, digit for digit:", same(out["against_xgboost"]["new"]["of part (c)"], R["learns"]["small"]["against_xgboost"]), same(out["against_xgboost"]["old"]["first exam's kind"], R["stands"]["small"]["against_xgboost"]))
line = lambda c: f"{c['pooled']['less_error_pct']:+.2f}% ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f}) | " + ", ".join(f"{k} {v['less_error_pct']:+.1f}" for k, v in c["outcomes"].items())
for n in versions: [print(f"{n} against XGBoost, {t}: {line(c)}") for t, c in out["against_xgboost"][n].items()]
for t, c in out["versions"].items(): print(f"{t}: {line(c)}")
for n, c in out["chances"].items(): [print(f"{n}, {w}: average gap {v['average_gap']} | " + ", ".join(f"{k} {x['given']}/{x['happened']}" for k, x in v["outcomes"].items())) for w, v in c.items()]
print("hourly pay off, %:", {n: {w: {y: x["off_pct"] for y, x in v.items()} for w, v in out["hourly_pay"][n].items()} for n in versions}); print("smallest group in the file:", min(int(m) for m in __import__("re").findall(r'"n": (\d+)', open(OUT + "/young_extra.json").read())))
