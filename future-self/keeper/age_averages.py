"""How many people stand behind each average by age that the page shows as "people that age overall" (release() in lives/run_small.py), and from which survey. On the refit's own rows. Writes exam_log/age_averages.json: group counts only."""
import sys, os, json, subprocess, numpy as np, pandas as pd; from paths import *; X = EXAM2; os.environ.update(LIFE_BENCH=X)
from lives import bench, run_small, small; from lives.load import both
d = json.loads(subprocess.run(["git", "-C", REPO, "show", "5cc62e8:future-self/page/model.json"], check=True, capture_output=True, text=True).stdout)      # the page as it was when these counts were made: they led to the rule in release()
B = bench.load(); B.sure_of_school(); T = int(B.yb.max()); rows = B.rows(T, extra=120000, panel=B.exam)[0]; everybody = both(children=True)[0]; sample = everybody.pid[everybody["sample"] == 1].to_numpy()
_, Y, _, out = run_small.tables(B, rows, None); five = np.where(B.five[rows])[0]; r = rows[five]; Y = Y[five]; age, rep, late, pid, sv = B.age[r], np.isin(B.pid[r], sample), B.late[r] == 1, B.pid[r], B.survey[r].astype(int); yb = B.yb[r]; NAMES = {0: "NLSY79", 1: "NLSY97", 2: "children of the NLSY79 women"}
print("rows", len(rows), "five-year rows", len(five), "as of", T); mb = B.o["born"].to_numpy(float)[B.a[r]]; by, few, one, jump, worst = {}, [], {}, {}, 0
def group(q, late_rule=True): return rep & (np.abs(age - q - .5) <= 1.5) & ((late) if q <= 30 else True) & (yb > T - 12)
for j, y in enumerate(out):
    have = d["overall"][y["id"]]; by[y["id"]] = {}
    for q in range(16, 56):
        g = group(q); v = Y[g, j]; ok = ~np.isnan(v); who, s = pid[g][ok], sv[g][ok]; v = v[ok]; n = int(len(np.unique(who))); per = {NAMES[k]: int(len(np.unique(who[s == k]))) for k in (0, 1, 2)}; assert (str(q) in have) == (len(v) >= 100), (y["id"], q, len(v))
        if str(q) not in have: by[y["id"]][str(q)] = dict(shown=False, people=n if n >= 60 else "fewer than 60"); continue
        if y["kind"] == "odds": worst = max(worst, abs(have[str(q)] - v.mean()))
        else:
            f = {"log": np.exp, "shift": lambda u: np.exp(u) - 2000}.get(y.get("f"), lambda u: u); z = np.clip(f(np.quantile(v, [.1, .5, .9])), y.get("lo", -np.inf), y.get("hi", np.inf)); worst = max(worst, *(abs(z[i] - have[str(q)][k]) / max(1, abs(z[i])) for i, k in enumerate(("lo", "mid", "hi"))))
        main = max(per, key=per.get); alone = sum(c > 0 for c in per.values()) == 1; by[y["id"]][str(q)] = dict(shown=True, people=n, interviews=int(len(v)), by_survey={k: (c if c >= 60 or c == 0 else "fewer than 60") for k, c in per.items()}, only=main if alone else None)
        if n < 60: few.append((y["id"], q))
        if alone: one.setdefault(y["id"], {}).setdefault(main, []).append(q)

def counts(per):
    """A small survey's number is not given, and then the large one's is not either, or the difference would tell."""
    small_ = [k for k, c in per.items() if 0 < c < 60]; return {k: ("none" if c == 0 else "fewer than 60" if c < 60 else "all the others" if small_ else c) for k, c in per.items()}
RAW = {}
for j, y in enumerate(out):
    for q in range(16, 56):
        c = by[y["id"]][str(q)]
        if not c["shown"]: continue
        g = group(q); ok = ~np.isnan(Y[g, j]); who, s_ = pid[g][ok], sv[g][ok]; per = {NAMES[k]: int(len(np.unique(who[s_ == k]))) for k in (0, 1, 2)}; RAW[y["id"], q] = per; c["by_survey"] = counts(per); big = max(per, key=per.get); c["mostly"] = big if per[big] >= .9 * sum(per.values()) else None
born_of = dict(zip(B.o["pid"].to_numpy().tolist(), B.o["born"].to_numpy(float).tolist())); kid = sv == 2; mum = np.array([born_of.get((p_ - 2_000_000) // 100, np.nan) if k else np.nan for p_, k in zip(pid.tolist(), kid)]); gap = mb - mum; young_mothers = {}
for q in (20, 25, 30, 33, 34, 35, 36, 37, 38, 39):
    g = rep & (np.abs(age - q - .5) <= 1.5) & (yb > T - 12) & kid & np.isfinite(gap); u = pd.Series(gap[g], pid[g]).groupby(level=0).first(); n = len(u); assert n >= 60; young_mothers[str(q)] = dict(children=int(n), mothers_age_at_birth_middle=round(float(u.median()), 1), mother_19_or_younger_pct=round(100 * float((u < 20).mean())))
runs = lambda v: ", ".join(f"{a}" if a == b_ else f"{a}-{b_}" for a, b_ in (lambda x: [(g_[0], g_[-1]) for g_ in np.split(np.array(x), np.where(np.diff(x) != 1)[0] + 1)])(sorted(v))) if v else ""
alone = {k: {n: runs(v) for n, v in o.items()} for k, o in one.items()}; mostly = {}
for (k, q), per in RAW.items():
    m = by[k][str(q)]["mostly"]
    if m and not by[k][str(q)]["only"]: mostly.setdefault(k, {}).setdefault(m, []).append(q)
mostly = {k: {n: runs(v) for n, v in o.items()} for k, o in mostly.items()}; show = lambda k, q: (lambda v: v if not isinstance(v, dict) else v["mid"])(d["overall"][k].get(str(q))); steps = {k: {str(q): show(k, q) for q in range(32, 43)} for k in ("partner", "married", "owner", "work", "newchild", "athome", "goodhealth", "pay", "income")}
low = min((sum(per.values()), k, q) for (k, q), per in RAW.items()); res = dict(about="How many people, not interviews, stand behind each average that page/model.json has under overall and the page shows as 'people that age overall'. Counted on the refit's own rows, as release() in lives/run_small.py picks them: the nationally representative part, answers of 2009 to 2020, one and a half years either side, up to 30 "
  "the two younger surveys only. An average is shown from 100 interviews on. Where a survey has fewer than 60 people, no number is given for it nor for the others. By the keeper; counts only.", fewest_people_behind_any_figure=dict(people=low[0], outcome=low[1], age=low[2]), shown_with_fewer_than_60_people=few, not_shown={k: runs([int(q) for q, c in v.items() if not c["shown"]]) for k, v in by.items() if any(not c["shown"] for c in v.values())},
  one_survey_alone=alone, nine_in_ten_or_more_from_one_survey=mostly, figures_on_the_page_from_32_to_42=steps, mothers_of_the_children_by_age={"about": "The children of the NLSY79 women behind these averages: how old the mother was when they were born.", **young_mothers}, by_outcome_and_age=by)
json.dump(res, open(OUT + "/age_averages.json", "w"), indent=1); print("largest difference between the page's averages and mine from these rows:", round(float(worst), 4)); print("fewest people behind a figure:", low, "| under 60:", few); print("alone:", alone); print("nine in ten or more:", mostly); print("not shown:", res["not_shown"]); print("mothers:", young_mothers); print("people behind a figure, average over outcomes but happy:", {q: int(np.median([sum(RAW[k, q].values()) for k in by if (k, q) in RAW and k != "happy"])) for q in range(30, 46)}); print({k: list(v.values()) for k, v in steps.items()})
