"""The three choices of PROTOCOL.md, items 71, 74 and 75, once more without the sealed people on whom the refit was looked at. From the kept fits, with the project's own functions; nothing is fitted.
Writes exam_log/choices_open.json: group figures only."""
import sys, os, json, glob, numpy as np; from paths import *; X = EXAM2; os.environ.update(YOUNG_DIR=X)
from lives import bench, levels, nation, run_small, young; from lives.score import compare
E = bench.load(X); hidden = np.isin(E.pid, np.load(X + "/sealed_people.npy")); rep = nation.weights(E)[1]; RES = RESULTS + "/"; LOG = OUT + "/"; WAYS = levels.WAYS; SHORT = ("last5", "last3", "last2"); YES = [y["y"] for y in levels.IDS.values()]; AMT = {y["y"]: i for i, y in levels.AMOUNTS.items()}
cells = []; who = lambda at: dict(people=int(len(np.unique(E.pid[at]))), interviews=int(len(at)))
def exact(rows, draws=500, seed=1):
    """lives.score.compare without the rounding, the same draws."""
    fams = np.unique(np.concatenate([r["fam"] for r in rows])); M, B = np.zeros((len(rows), len(fams))), np.zeros((len(rows), len(fams)))
    for k, r in enumerate(rows): i = np.searchsorted(fams, r["fam"]); M[k], B[k] = np.bincount(i, r["model"], len(fams)), np.bincount(i, r["base"], len(fams))
    g = np.random.default_rng(seed); L = np.empty((draws, len(rows)))
    for d in range(draws): w = np.bincount(g.integers(0, len(fams), len(fams)), minlength=len(fams)); L[d] = np.log((M @ w) / (B @ w))
    f = lambda v: 100 * (1 - np.exp(v)); return {r["name"]: (f(np.log(M[k].sum() / B[k].sum())), f(np.percentile(L[:, k], 97.5)), f(np.percentile(L[:, k], 2.5))) for k, r in enumerate(rows)}
# ---- levels
at, C, Q, T_ = [], {w: {} for w in WAYS}, {w: {} for w in WAYS}, []
for f in sorted(glob.glob(X + "/levels/*.npz")):
    z = np.load(f); at.append(z["at"]); T_.append(np.full(len(z["at"]), int(os.path.basename(f)[:4])))
    for w in WAYS:
        for k, v in levels.chances(z, w).items(): C[w].setdefault(k, []).append(v)
        for i, v in levels.amounts(z, w).items(): Q[w].setdefault(levels.AMOUNTS[i]["y"], []).append(v)
at, T_ = np.concatenate(at), np.concatenate(T_); C = {w: {k: np.concatenate(v) for k, v in d.items()} for w, d in C.items()}; Q = {w: {k: run_small.mean_of(np.concatenate(v)) for k, v in d.items()} for w, d in Q.items()}; y = lambda k: E.Y[k][at].astype(float); assert ((E.survey[at] == 2) & (E.age[at] >= 16) & (E.age[at] < 36)).all()
def rows_of(ks, src, way, sel):
    out = []
    for k in ks:
        ok = ~np.isnan(y(k)) & sel; use = np.zeros(len(at), bool)
        for T in np.unique(T_): use |= (T_ == T) & (((T_ == T) & ok).sum() >= 300)              # as in levels.score: a round counts for an outcome from 300 interviews on
        ok &= use
        if ok.any(): out.append(dict(name=k, fam=E.fam[at][ok], model=(src[way][k][ok] - y(k)[ok]) ** 2, base=(src["last10"][k][ok] - y(k)[ok]) ** 2)); cells.append(len(np.unique(E.pid[at][ok])))
    return out
def level_table(sel):
    t = {}
    for w in WAYS[1:]:
        r = rows_of(YES, C, w, sel); c, e, m = compare(r, draws=500), exact(r), exact(r, draws=10000, seed=2); t[w] = dict(pooled=c["pooled"], outcomes={k: dict(**c["outcomes"][k], people=int(len(np.unique(E.pid[at][~np.isnan(y(k)) & sel]))), from_unrounded=round(e[k][1], 4), from_with_10000_draws=round(m[k][1], 4)) for k in c["outcomes"]})
        for k in AMT:
            r = rows_of([k], Q, w, sel); c, e, m = compare(r, draws=500), exact(r), exact(r, draws=10000, seed=2); t[w]["outcomes"][k] = dict(**c["outcomes"][k], people=int(len(np.unique(E.pid[at][~np.isnan(y(k)) & sel]))), from_unrounded=round(e[k][1], 4), from_with_10000_draws=round(m[k][1], 4))
    return t
PR = json.load(open(RES + "levels_practice.json"))["all"]; OLD = json.load(open(RES + "levels_exam.json"))["all"]; was = lambda R, w, k: R["amounts"][k]["against_last10"][w]["outcomes"][k] if k in AMT else R["against_last10"][w]["outcomes"][k]
def pick(t, k, key="from_unrounded"):
    good = {w: t[w]["outcomes"][k]["less_error_pct"] for w in SHORT if was(PR, w, k)["less_error_pct"] > 0 and t[w]["outcomes"][k][key] > 0}; return max(good, key=good.get) if good else "last10"
everyone, open_ = np.ones(len(at), bool), ~hidden[at]; A, O = level_table(everyone), level_table(open_)
same = all({x: A[w]["outcomes"][k][x] for x in ("less_error_pct", "from", "to", "n")} == {x: was(OLD, w, k)[x] for x in ("less_error_pct", "from", "to", "n")} for w in WAYS[1:] for k in [*YES, *AMT]) and all(A[w]["pooled"] == OLD["against_last10"][w]["pooled"] for w in WAYS[1:]); print("levels on everyone equal results/levels_exam.json, digit for digit:", same); assert same
PAGE = {"newchild": "last2", "poorhealth": "last2"}; choice = {}
for k in [*YES, *AMT]:
    choice[k] = dict(on_the_page=PAGE.get(k, "last10"), rule_on_everyone=pick(A, k), rule_on_open_people=pick(O, k), rule_on_open_people_10000_draws=pick(O, k, "from_with_10000_draws"), practice={w: was(PR, w, k)["less_error_pct"] for w in SHORT}, open_people={w: {x: O[w]["outcomes"][k][x] for x in ("less_error_pct", "from", "to", "from_unrounded", "from_with_10000_draws", "n", "people")} for w in SHORT}, everyone={w: {x: A[w]["outcomes"][k][x] for x in ("less_error_pct", "from", "to", "from_unrounded", "from_with_10000_draws", "n", "people")} for w in SHORT})
# ---- weights and year of birth
def ways(new, base):
    at2, F = [], {new: ([], []), base: ([], [])}
    for f in sorted(glob.glob(f"{X}/{new}/*.npz")):
        a_, b_ = np.load(f), np.load(f"{X}/{base}/{os.path.basename(f)}"); assert (a_["at"] == b_["at"]).all(); at2.append(a_["at"])
        for n, z in ((new, a_), (base, b_)): F[n][0].append(levels.chances(z, "page")); F[n][1].append(levels.amounts(z, "page"))
    at2 = np.concatenate(at2); S = {n: {**{k: np.concatenate([d[k] for d in c]) for k in c[0]}, **{levels.AMOUNTS[i]["y"]: run_small.mean_of(np.concatenate([d[i] for d in q])) for i in q[0]}} for n, (c, q) in F.items()}; names = [*F[new][0][0], "pay", "income"]
    def table(sel):
        out = {}
        for part, w_ in (("representative", rep[at2] == 1), ("over-sampled", rep[at2] == 0), ("all", np.ones(len(at2), bool))):
            w_ = w_ & sel; r = []
            for k in names:
                t = E.Y[k][at2].astype(float); ok = ~np.isnan(t) & w_
                if ok.sum() >= 300: r.append(dict(name=k, fam=E.fam[at2][ok], model=(S[new][k][ok] - t[ok]) ** 2, base=(S[base][k][ok] - t[ok]) ** 2)); cells.append(len(np.unique(E.pid[at2][ok])))
            gaps = {n: round(float(np.mean([abs(100 * S[n][k][ok].mean() - 100 * t[ok].mean()) for k in names[:-2] for t in [E.Y[k][at2].astype(float)] for ok in [~np.isnan(t) & w_]])), 2) for n in S}; out[part] = dict(**who(at2[w_]), **compare(r, draws=500), average_gap=gaps)
        return out
    return at2, table
def question(new, base, exam_file, practice_file):
    at2, table = ways(new, base); a_, o_ = table(np.ones(len(at2), bool)), table(~hidden[at2]); old, pr = json.load(open(RES + exam_file)), json.load(open(RES + practice_file)); assert old["new"] == new and old["base"] == base; eq = all({x: a_[p][x] for x in ("pooled", "outcomes")} == {x: old[q]["new_against_base"][x] for x in ("pooled", "outcomes")} for p, q in (("representative", "representative"), ("over-sampled", "over-sampled"), ("all", "everyone"))); print(f"{new} against {base} on everyone equals results/{exam_file}, digit for digit:", eq); assert eq
    prac = pr["representative"]["new_against_base"]["pooled"]; takes = lambda t: bool(prac["less_error_pct"] > 0 and t["representative"]["pooled"]["from"] > 0); return dict(compared=f"{new} against {base}", practice_representative=prac, on_everyone=a_, on_open_people=o_, rule_on_everyone=takes(a_), rule_on_open_people=takes(o_))
W, Y_ = question("levels_nation", "levels", "nation_exam.json", "nation_practice.json"), question("levels", "levels_ageonly", "born_exam.json", "born_practice.json")
out = dict(about="The choices of PROTOCOL.md, items 71, 74 and 75, made once more without the 1,491 sealed young adults on whom the refit was looked at (item 76). From the kept fits, scored with lives/levels.py's own functions, nothing fitted. less_error_pct: how much less squared error than the way it is compared with, with the 95% interval "
                 "(500 draws of whole families, as before; from_with_10000_draws: the lower end once more with 10,000 other draws). Group figures only, by the keeper.", everyone=who(at), open_people=who(at[open_]), sealed_people_left_out=who(at[~open_]),
           levels=dict(rule="Item 67: the last ten years, unless a shorter window (5, 3 or 2 years) made less error both in practice and in the opened rounds, clearly so in the latter (interval clear of zero); of several, the one with the largest gain in the opened rounds. The straight line does not count (item 71).", by_outcome=choice, pooled_on_open_people={w: O[w]["pooled"] for w in WAYS[1:]}, pooled_on_everyone={w: A[w]["pooled"] for w in WAYS[1:]}),
           weights=dict(rule="Item 72: taken if in the representative part they make less error in practice and clearly less in the opened rounds.", **W), year_of_birth=dict(rule="Item 73: stays only if with it the error in the representative part is lower in practice and clearly lower in the opened rounds.", **Y_))
assert min(cells) >= 60; json.dump(out, open(LOG + "choices_open.json", "w"), indent=1)
print("everyone", out["everyone"], "| open people", out["open_people"], "| left out", out["sealed_people_left_out"], "| fewest people behind a figure", min(cells)); f = lambda x: f"{x['less_error_pct']:+.2f} ({x['from']:+.2f} to {x['to']:+.2f}) [{x['from_unrounded']:+.4f}; {x['from_with_10000_draws']:+.4f}]"
for k, c in choice.items(): print(f"{k:10s} page {c['on_the_page']}, rule on everyone {c['rule_on_everyone']}, on open people {c['rule_on_open_people']} (10,000 draws: {c['rule_on_open_people_10000_draws']}) | practice", c["practice"], "| open people", {w: f(v) for w, v in c["open_people"].items()})
print("more schooling, everyone:", {w: f(v) for w, v in choice["moreschool"]["everyone"].items()}); print("pooled, open people:", {w: (v["less_error_pct"], v["from"], v["to"]) for w, v in out["levels"]["pooled_on_open_people"].items()})
for n, q in (("weights", W), ("year of birth", Y_)): print(n, "| practice", q["practice_representative"], "| open people", {p: (v["people"], v["interviews"], v["pooled"]["less_error_pct"], v["pooled"]["from"], v["pooled"]["to"], v["average_gap"]) for p, v in q["on_open_people"].items()}, "| rule says take it: everyone", q["rule_on_everyone"], "open people", q["rule_on_open_people"])
