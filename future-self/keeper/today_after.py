"""After the third exam: how close its close calls were, for whom the new file is better or worse than the present one, and where the odd places come from.
Worked out when the results were known. Nothing here decides anything.

    python keeper/today_after.py <folder of the exam> <results/today_recount.json> <report.json>

Reads the forecasts that today_recount.py left in the folder of the exam. Group figures only, none about fewer than 60 people, errors from 300 people on."""
import json, sys, zipfile
import numpy as np, pandas as pd
from paths import REPO
from lives import cps

F, RECOUNT, REPORT = sys.argv[1].rstrip("/"), json.load(open(sys.argv[2]))["models"], sys.argv[3]
TEN, RANGES = ["work", "moreschool", "student", "married", "partner", "newchild", "owner", "poorhealth", "pay", "income"], ("pay", "hours", "income")
SEVEN, PAIRS = ["work", "student", "partner", "married", "newchild", "owner", "athome"], [(2019, 2025), (2020, 2025), (2021, 2026), (2022, 2026)]
z = np.load(f"{F}/recount_single.npz")
of = lambda n: {c.split("|")[1]: z[c] for c in z.files if c.startswith(n + "|") and "|q|" not in c}
fact, value, wide = of("fact"), {n: of(n) for n in ("now", "new", "xgbold", "xgb", "xgbplain")}, {n: {k: z[f"{n}|q|{k}"] for k in RANGES} for n in ("now", "new")}
weight, panel, age, even = z["weight"], z["panel"], z["age"], np.ones(len(z["age"]))
units, unit = np.unique(z["unit"], return_inverse=True)
pct, short = lambda v: 100 * (1 - np.exp(v)), lambda v, n=2: round(float(v), n)
ends = lambda v, n=2: [short(np.quantile(v, q), n) for q in (.025, .975)]


def again(who, draws, seed):
    """How often each sample unit is drawn, a thousand draws at a time."""
    there, r = np.unique(unit[who]), np.random.default_rng(seed)
    for _ in range(max(1, draws // 1000)):
        yield there, r.multinomial(len(there), np.full(len(there), 1 / len(there)), 1000).astype(float)


def less_error(a, b, who, w=weight, ks=TEN, draws=4000, seed=5):
    A, B = [], []
    for k in ks:
        ok = np.isfinite(fact[k]) & np.isfinite(value[a][k]) & np.isfinite(value[b][k]) & who
        if ok.sum() >= 300:
            for L, n in ((A, a), (B, b)):
                L.append(np.bincount(unit[ok], (w * (value[n][k] - fact[k]) ** 2)[ok], len(units)))
    if not A:
        return None
    A, B = np.column_stack(A), np.column_stack(B)
    d = np.concatenate([(np.log(m @ A[t]) - np.log(m @ B[t])).mean(1) for t, m in again(who, draws, seed)])
    lo, hi = ends(pct(d), 3)
    out = {"less_error_pct": short(pct((np.log(A.sum(0)) - np.log(B.sum(0))).mean()), 3), "from": lo, "to": hi, "outcomes": A.shape[1], "worse_in_pct_of_draws": short(100 * (d > 0).mean(), 1)}
    return out | ({"upper_end_with_2000_draws_ten_times_over": [short(pct(np.quantile(d[i:i + 2000], .025)), 3) for i in range(0, 20000, 2000)]} if draws >= 20000 else {})


def ranges(n, who, tighter=1.):
    """How many amounts fell inside, exactly; tighter: had the range of income been narrower by so much."""
    hit, all_ = np.zeros(len(units)), np.zeros(len(units))
    for k in RANGES:
        ok = np.isfinite(fact[k]) & who
        q, y, near = wide[n][k][ok], fact[k][ok], 1e-6 * np.maximum(1, np.abs(fact[k][ok]))
        lo, hi = (q[:, 5] + (q[:, j] - q[:, 5]) / (tighter if k == "income" else 1) for j in (1, 9))
        hit += np.bincount(unit[ok], ((y >= lo - near) & (y <= hi + near)) * weight[ok], len(units))
        all_ += np.bincount(unit[ok], weight[ok], len(units))
    d = np.concatenate([100 * (m @ hit[t]) / (m @ all_[t]) for t, m in again(who, 10000, 7)])
    return short(100 * hit.sum() / all_.sum(), 3), ends(d, 1)


# ---- groups
ident, names, p = np.load(f"{F}/id.npz"), {c: i for i, c in enumerate(json.load(open(f"{F}/meta.json"))["cols"])}, pd.read_parquet(f"{F}/p.parquet")
matrix, first = np.load(f"{F}/m.npy", mmap_mode="r"), p.a.to_numpy()[z["rows"]]
was = lambda c: np.asarray(matrix[names[c]], float)[first]
abroad, income, school = pd.read_parquet(f"{F}/people.parquet").set_index("pid").abroad.reindex(z["person"]).to_numpy(), was("income_last"), was("school_last")
third = np.full(len(age), np.nan)
for lo, hi in ((16, 20), (20, 25), (25, 30), (30, 36)):                   # thirds of family income among people of about the same age
    g = np.isfinite(income) & (age >= lo) & (age < hi)
    third[g] = np.digitize(income[g], np.quantile(income[g], (1 / 3, 2 / 3)))
all_ = np.ones(len(age), bool)
main = {"everyone": all_, "16-24": age < 25, "25-35": age >= 25, "first interview in 2022": panel == 2022}
groups = main | {"first interview in 2018": panel == 2018, "women": was("woman") == 1, "men": was("woman") == 0, "born outside the US": abroad == 1, "born in the US": abroad == 0,
                 "family income in the lowest third of their age": third == 0, "in the middle third": third == 1, "in the highest third": third == 2, "living with a parent": was("athome_last") == 1,
                 "not living with a parent": was("athome_last") == 0, "25 or older without a bachelor's degree": (age >= 25) & (school < 16), "25 or older with one": (age >= 25) & (school >= 16)}


def average(v, who, w=weight):
    ok = np.isfinite(v) & who
    return short(100 * np.average(v[ok], weights=w[ok]), 1) if ok.sum() >= 60 else None


def odds(who):
    return {k: dict(happened=average(fact[k], who), **{n: average(np.where(np.isfinite(fact[k]), value[n][k], np.nan), who) for n in ("new", "now")}) for k in (*SEVEN, "poorhealth")}


out = dict(about="After the third exam, with its results known: how close the close calls were, for whom the new file is better or worse, and where the odd places come from. Decides nothing. Group figures only. Written by keeper/today_after.py.",
           close_calls=dict(new_against_its_XGBoost=less_error("new", "xgb", all_, draws=100_000), the_same_in_the_panel_of_2022=less_error("new", "xgb", panel == 2022, draws=100_000),
                            now_against_its_XGBoost=less_error("now", "xgbold", all_, draws=100_000), the_same_without_weights=less_error("now", "xgbold", all_, even, draws=100_000),
                            new_against_now_without_more_schooling=less_error("new", "now", all_, ks=[k for k in TEN if k != "moreschool"]),
                            ranges_exactly={n: {g: dict(zip(("pct", "from_to"), ranges(n, who))) for g, who in main.items()} for n in wide},
                            ranges_of_the_new_file_had_income_not_been_made_a_tenth_wider={g: ranges("new", who, 1.1)[0] for g, who in main.items()}),
           by_group={g: dict(people=int(who.sum()), new_against_now=less_error("new", "now", who), new_against_its_XGBoost=less_error("new", "xgb", who), odds=odds(who)) for g, who in groups.items()})
on = lambda k, w: {n: average(np.where(np.isfinite(fact[k]), v[k], np.nan), all_, w) for n, v in {"happened": fact, **value}.items()}
out["levels"] = {k: dict(weighted=on(k, weight), as_sampled=on(k, even)) for k in ("poorhealth", "partner", "married", "owner", "newchild")}      # XGBoost as it comes was taught without weights, and is right for people as sampled


# ---- the country: households of the Marches of 2025 and 2026 drawn again; what the files gave is taken as it is
code = open(f"{REPO}/keeper/today_recount.py").read()                     # the same reading of the raw files, with the household kept
space = dict(np=np, pd=pd, zipfile=zipfile, F=F)
exec(code[code.index("READ = ["):code.index("def average(v, w)")].replace("dict(age=p.A_AGE,", "dict(house=p.PH_SEQ, age=p.A_AGE,"), space)
r, real = np.random.default_rng(3), {}
for y in (2025, 2026):
    t = space["happened"](y)
    house, at = np.unique(t.house, return_inverse=True)
    drawn = r.multinomial(len(house), np.full(len(house), 1 / len(house)), 2001).astype(np.float32)
    drawn[0] = 1                                                          # the first line is the sample itself
    for a, b in (q for q in PAIRS if q[1] == y):
        gap = b - a
        same = t.age.between(16 + gap, 35 + gap) & ~(t.came > a)
        for k in SEVEN:
            who = same & t.woman if k == "newchild" else same & (t.age >= 22) if k == "athome" else same
            v = ((t.youngest + .5 < gap).astype(float) / .91 if k == "newchild" else t[k]).to_numpy(float)
            ok, w = who.to_numpy() & np.isfinite(v), t.weight.to_numpy(float)
            real[a, b, k] = 100 * (drawn @ np.bincount(at[ok], (w * v)[ok], len(house))) / (drawn @ np.bincount(at[ok], w[ok], len(house)))
off = {n: np.array([np.mean([np.abs(RECOUNT[n]["the country"][f"{a} to {b}"]["outcomes"][k]["given"] - real[a, b, k]) for k in SEVEN], 0) for a, b in PAIRS]) for n in ("now", "new")}
gap_ = lambda d: dict(points=short(d[0]), from_to=ends(d[1:]), new_further_off_in_pct_of_draws=short(100 * (d[1:] > 0).mean(), 1))
out["the_country"] = dict(off_by={n: dict(points=short(v.mean(0)[0]), from_to=ends(v.mean(0)[1:])) for n, v in off.items()}, new_minus_now=dict(all=gap_((off["new"] - off["now"]).mean(0)), **{f"{a} to {b}": gap_((off["new"] - off["now"])[j]) for j, (a, b) in enumerate(PAIRS)}))

march = pd.concat([cps.march(y, f"{F}/cps", opening=y >= cps.SEALED) for y in range(2018, 2027)], ignore_index=True)
march = march[(march.age >= 20) & (march.age < 41)]
march["child_under_5"] = np.where(march.woman == 1, (march.kids > 0) & (march.youngest < 5), np.nan)
size = march.groupby(["year", "age"]).weight.transform("sum")
march["even"] = march.weight / size * march.age.map(march[march.year == 2024].groupby("age").weight.sum())      # every year with the ages of 2024
share = lambda w, k: short(100 * np.average(w[k][w[k].notna()], weights=w.even[w[k].notna()]), 1)
out["the_country_from_year_to_year"] = dict(who="people of 20 to 40, ages as in 2024; child_under_5: women", **{k: {int(y): share(w, k) for y, w in march.groupby("year")} for k in ("work", "student", "partner", "married", "child_under_5", "owner", "athome")})
json.dump(out, open(REPORT, "w"), indent=1)
show = lambda d, path="": [show(v, f"{path}/{k}") if isinstance(v, dict) and any(isinstance(x, dict) for x in v.values()) else print(f"{path}/{k}:", v) for k, v in d.items() if k != "about"]
show(out)
