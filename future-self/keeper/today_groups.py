"""Whom do the odds fit, by race and ethnicity? (PROTOCOL.md, item 91, written before anyone had looked.) A check only: race and ethnicity are no input of any
model here. The two files of the third exam, on its own people and pairs of Marches, by the groups the surveys use: Hispanic (of any race), and Black, White,
Asian and all others, none of these four Hispanic. A group is shown from 300 people on, an outcome from 60. Group figures only.

    python keeper/today_groups.py <folder of the exam> <new model.json> <results/today.json> <report.json>

After today_recount.py, from which it takes the forecasts of single people, the reading of the raw March files and the way answers are handed to the page. For
everybody it has to give the exam's own figures; it stops if it does not."""
import json, os, subprocess, sys, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pyarrow as pa
from paths import REPO, page_at
from lives import cps

F, NEW, EXAM, REPORT = sys.argv[1].rstrip("/"), sys.argv[2], json.load(open(sys.argv[3])), sys.argv[4]
os.umask(0o077)                                                            # what has one row per person stays in the folder of the exam, for its owner alone
MODELS = {"now": page_at("f56f945", f"{F}/page_model_before.json"), "new": NEW}
ALL, NAMES = "everybody", ("Hispanic", "Black", "White", "Asian", "all others")
SEVEN, PAIRS = ["work", "student", "partner", "married", "newchild", "owner", "athome"], [(2019, 2025), (2020, 2025), (2021, 2026), (2022, 2026)]
YESNO, AMOUNTS = ["work", "moreschool", "student", "married", "partner", "newchild", "owner", "poorhealth"], ["pay", "income"]
GROUP, OUTCOME, DRAWS = 300, 60, 2000
short, ends = lambda v, n=1: round(float(v), n), lambda v, n=1: [round(float(np.quantile(v, q)), n) for q in (.025, .975)]


def of_group(race, hispanic, asian):
    """The surveys' codes: 1 White, 2 Black, both without another race. Asian has another number in each."""
    return np.select([hispanic == 1, race == 2, race == 1, race == asian], NAMES[:4], NAMES[4])


# ---- the country
code = open(f"{REPO}/keeper/today_recount.py").read()
own = dict(json=json, os=os, subprocess=subprocess, tempfile=tempfile, zipfile=zipfile, ThreadPoolExecutor=ThreadPoolExecutor, np=np, pd=pd, F=F, REPO=REPO, of_group=of_group)
part = lambda a, b: code[code.index(a):code.index(b)]
exec(part("ASKED = [", "# ---- the rows: whoever was met") + part("JS = ", "def middle(q)") + part("def told(get, gap)", "money = {"), own)
exec(part("READ = [", "def average(v, w)").replace('READ = [', 'READ = ["PRDTRACE", "PEHSPNON", ').replace("dict(age=p.A_AGE,", "dict(house=p.PH_SEQ, group=of_group(p.PRDTRACE, p.PEHSPNON, 4), age=p.A_AGE,"), own)


def base(a, b):
    """Everybody of 16 to 35 in March a, with their group and what both files say about March b."""
    t = cps.march(a, f"{F}/cps")
    t = t[(t.age >= 16) & (t.age < 36)].reset_index(drop=True)
    with zipfile.ZipFile(f"{F}/cps/{a}/asecpub{a % 100:02d}csv.zip") as z:
        p = pd.read_csv(z.open(next(n for n in z.namelist() if n.lower().split("/")[-1].startswith("pppub"))), usecols=["PH_SEQ", "A_LINENO", "PRDTRACE", "PEHSPNON"])
    seat = pd.Series(np.arange(len(p)), p.PH_SEQ * 100 + p.A_LINENO).reindex(t.pid % 10 ** 10)
    assert seat.notna().all() and p.PRDTRACE.between(1, 26).all() and p.PEHSPNON.isin([1, 2]).all(), f"race or origin of someone in the March of {a} is not known"
    t["group"] = of_group(p.PRDTRACE, p.PEHSPNON, 4)[seat.astype(int)]
    kept = f"{F}/land_{a}_{b}.npz"
    if not os.path.exists(kept):
        hourly = t.pay.fillna(t.pay_year).where(t.work == 1)               # what somebody would type: the wage now, or that of last year
        answers = own["told"](lambda k: hourly if k == "pay" else t[k] if k in t else pd.Series(np.nan, t.index), float(b - a))
        np.savez(kept, pid=t.pid.to_numpy(), **{f"{n}|{k}": v for n, m in MODELS.items() for k, v in own["page"](m, answers)[0].items()})
    says = np.load(kept)
    assert (says["pid"] == t.pid).all()
    return t, {n: {k: says[f"{n}|{k}"] for k in SEVEN} for n in MODELS}


class Drawn:
    """Households drawn again, a line for each draw; the first line is the sample itself."""
    def __init__(self, house, weight, seed):
        self.weight, (names, self.at) = weight, np.unique(house, return_inverse=True)
        self.times = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS + 1).astype(np.float32)
        self.times[0] = 1

    def average(self, v, who):
        """Percent, for every draw."""
        ok = who & np.isfinite(v)
        add = lambda x: self.times @ np.bincount(self.at[ok], x[ok], self.times.shape[1]).astype(np.float32)
        return 100 * add(self.weight * np.nan_to_num(v)) / add(self.weight)


def real(t, k, gap):
    return (t.youngest + .5 < gap).to_numpy(float) / .91 if k == "newchild" else t[k].to_numpy(float)


def table(t, k, gap, group, x, w):
    """March 2024 read by age within the group: the share at the age that people will have then. Ages one year to each side, more if they are fewer than 60."""
    t = t[t.age.between(15 + gap, 36 + gap) & ~(t.came > 2024 - gap) & (True if group == ALL else t.group == group)]
    t = t[t.woman] if k == "newchild" else t[t.age >= 22] if k == "athome" else t
    v, kg, ages, old = real(t, k, gap), t.weight.to_numpy(), t.age.to_numpy(), np.floor(x + gap)
    ok, share = np.isfinite(v), {}
    for y in np.unique(old):
        near = next((q for m in (1, 2, 3, 4) if (q := ok & (abs(ages - y) <= m)).sum() >= 60), None)
        share[y] = np.nan if near is None else np.average(v[near], weights=kg[near])
    return 100 * float(np.average([share[y] for y in old], weights=w))


march = {y: t[t.age.between(15, 45)] for y in (2024, 2025, 2026) for t in [own["happened"](y)]}
late = {y: Drawn(march[y].house.to_numpy(), march[y].weight.to_numpy(), y) for y in (2025, 2026)}
off, given, happened, looked_up, size = {}, {}, {}, {}, {}                  # by (file, group, outcome, pair); size: people of the group in both Marches
for a, b in PAIRS:
    gap, (t, says), l = b - a, base(a, b), march[b]
    early, same = Drawn(t.fam.to_numpy(), t.weight.to_numpy(float), a), (l.age.between(16 + gap, 35 + gap) & ~(l.came > a)).to_numpy()
    for g in (ALL, *NAMES):
        mine, theirs = (np.ones(len(t), bool), same) if g == ALL else ((t.group == g).to_numpy(), same & (l.group == g).to_numpy())
        size[g, a, b] = [int(mine.sum()), int(theirs.sum())]
        for k in SEVEN:
            who = mine & ((t.woman == 1).to_numpy() if k == "newchild" else (t.age + gap >= 22).to_numpy() if k == "athome" else True)
            then = theirs & (l.woman.to_numpy() if k == "newchild" else (l.age >= 22).to_numpy() if k == "athome" else True)
            y = real(l, k, gap)
            if min(size[g, a, b]) < GROUP or min(who.sum(), (then & np.isfinite(y)).sum()) < OUTCOME:
                continue
            h = happened[g, k, a, b] = late[b].average(y, then)
            looked_up[g, k, a, b] = table(march[2024], k, gap, g, t.age.to_numpy()[who], t.weight.to_numpy(float)[who])
            for n in MODELS:
                m = given[n, g, k, a, b] = early.average(says[n][k], who)
                off[n, g, k, a, b] = m - h
    del early
    print(a, b, {g: size[g, a, b] for g in (ALL, *NAMES)}, flush=True)

unlike = {}                                                               # everybody, beside what the exam printed
for a, b in PAIRS:
    for n in MODELS:
        for k, v in EXAM["models"][n]["crowd"][f"{a} to {b}"]["outcomes"].items():
            unlike[f"{n}, {a} to {b}, {k}, given"], unlike[f"{n}, {a} to {b}, {k}, happened"] = given[n, ALL, k, a, b][0] - v["given"], happened[ALL, k, a, b][0] - v["happened"]
    for k, v in EXAM["yardstick_for_the_country"]["crowd"][f"{a} to {b}"]["outcomes"].items():
        unlike[f"March 2024, {a} to {b}, {k}"] = looked_up[ALL, k, a, b] - v["given"]
worst = max(unlike, key=lambda k: abs(unlike[k]))
assert abs(unlike[worst]) <= .051, f"not the exam's figures: {worst} {unlike[worst]}"
print("everybody as in the exam:", len(unlike), "figures, largest difference", round(unlike[worst], 3), worst, flush=True)


def the_country(g):
    ks = [k for k in SEVEN if all((g, k, a, b) in happened for a, b in PAIRS)]
    out = dict(people={f"{a} to {b}": size[g, a, b] for a, b in PAIRS}, outcomes={})
    for k in ks:
        mean = {n: np.mean([off[n, g, k, a, b] for a, b in PAIRS], 0) for n in MODELS}
        out["outcomes"][k] = dict(happened=short(np.mean([happened[g, k, a, b][0] for a, b in PAIRS])), **{n: dict(off=short(v[0]), from_to=ends(v[1:])) for n, v in mean.items()},
                                  march_2024_by_age=dict(off=short(np.mean([looked_up[g, k, a, b] - happened[g, k, a, b][0] for a, b in PAIRS]))),
                                  by_pair={f"{a} to {b}": dict(happened=short(happened[g, k, a, b][0]), **{n: short(given[n, g, k, a, b][0]) for n in MODELS}, march_2024_by_age=short(looked_up[g, k, a, b])) for a, b in PAIRS})
    wide = {n: np.mean([np.abs(off[n, g, k, a, b]) for k in ks for a, b in PAIRS], 0) for n in MODELS}
    d = wide["new"] - wide["now"]
    out["average_gap"] = {**{n: short(v[0], 2) for n, v in wide.items()}, "march_2024_by_age": short(np.mean([abs(looked_up[g, k, a, b] - happened[g, k, a, b][0]) for k in ks for a, b in PAIRS]), 2),
                          "new_minus_now": dict(points=short(d[0], 2), from_to=ends(d[1:], 2))}
    return out


# ---- single people
def race_of_the_exam():
    """Race and origin at the first and the fourth interview, from the Bureau's files, for the people of the exam alone. Whose number is whose follows from the
    order of panel, sample unit and person number (lives/official_sipp.py)."""
    kept = f"{F}/race.parquet"
    if not os.path.exists(kept):
        from lives import official_sipp as O
        k, out = ["SPANEL", "SSUID", "PNUM"], []
        who = pd.concat([pa.Table.from_batches([O.only(b, f)]).to_pandas().drop_duplicates() for f in O.FILES for b in O.batches(f, k)]).drop_duplicates().sort_values(k, ignore_index=True)
        who["pid"] = O.FIRST + np.arange(len(who))
        who = who[who.pid.isin(z["person"])]
        for p in sorted(who.SPANEL.unique()):
            for s in (1, 4):
                for b in O.batches(O.WAVES[p][s - 1], [*k, "SWAVE", "ERACE", "EORIGIN"]):
                    t = pa.Table.from_batches([b]).to_pandas()
                    out.append(t[(t.SPANEL == p) & (t.SWAVE == s)].merge(who, on=k)[["pid", "SWAVE", "ERACE", "EORIGIN"]].drop_duplicates())
        pd.concat(out).drop_duplicates().to_parquet(kept, index=False)
    t = pd.read_parquet(kept)
    assert not t.duplicated(["pid", "SWAVE"]).any() and t.ERACE.isin([1, 2, 3, 4]).all() and t.EORIGIN.isin([1, 2]).all()
    return t.set_index(["SWAVE", "pid"])


z = np.load(f"{F}/recount_single.npz")
of = lambda n: {c.split("|")[1]: z[c] for c in z.files if c.startswith(n + "|") and "|q|" not in c}
fact, value, wide = of("fact"), {n: of(n) for n in ("now", "new", "xgb")}, {n: {k: z[f"{n}|q|{k}"] for k in ("pay", "hours", "income")} for n in MODELS}
race = race_of_the_exam()
first, last = (race.loc[s].reindex(z["person"]) for s in (1, 4))
assert first.ERACE.notna().all() and last.ERACE.notna().all(), "somebody's race is not known"
single, again = (of_group(t.ERACE.to_numpy(), t.EORIGIN.to_numpy(), 3) for t in (first, last))
people = Drawn(z["unit"], z["weight"], 1)


def less_error(b, who):
    """The new file against another: each outcome as a ratio of weighted squares, their geometric mean. Intervals from drawing sample units again."""
    logs, out, few = [], {}, {}
    for k in YESNO + AMOUNTS:
        ok = np.isfinite(fact[k]) & np.isfinite(value["new"][k]) & np.isfinite(value[b][k]) & who
        if ok.sum() >= OUTCOME:
            A, B = (people.times @ np.bincount(people.at[ok], (people.weight * (value[n][k] - fact[k]) ** 2)[ok], people.times.shape[1]) for n in ("new", b))
            logs.append(np.log(A) - np.log(B))
            out[k], few[k] = 100 * (1 - np.exp(logs[-1])), int(ok.sum())
    all_ = 100 * (1 - np.exp(np.mean(logs, 0)))
    show = lambda v: dict(less_error_pct=short(v[0], 2), from_to=ends(v[1:], 2))
    return dict(**show(all_), outcomes={k: dict(**show(v), people=few[k]) for k, v in out.items()})


def ranges(n, who):
    hit, all_ = np.zeros(people.times.shape[1]), np.zeros(people.times.shape[1])
    for k, q in wide[n].items():
        ok = np.isfinite(fact[k]) & who
        near = 1e-6 * np.maximum(1, np.abs(fact[k][ok]))
        hit += np.bincount(people.at[ok], ((fact[k][ok] >= q[ok, 1] - near) & (fact[k][ok] <= q[ok, 9] + near)) * people.weight[ok], len(hit))
        all_ += np.bincount(people.at[ok], people.weight[ok], len(hit))
    v = 100 * (people.times @ hit) / (people.times @ all_)
    return dict(pct=short(v[0]), from_to=ends(v[1:]))


def singles(who):
    out = dict(people=int(who.sum()), chances={}, amounts={})
    for k in (*YESNO, "athome"):
        ok = who & np.isfinite(fact[k])
        if ok.sum() >= OUTCOME:
            h, m = people.average(fact[k], ok), {n: people.average(value[n][k], ok) for n in MODELS}
            out["chances"][k] = dict(people=int(ok.sum()), happened=short(h[0]), **{n: dict(said=short(v[0]), off=short(v[0] - h[0]), from_to=ends(v[1:] - h[1:])) for n, v in m.items()})
    for k in AMOUNTS:                                                     # how much too high the expected amount is, in percent
        ok = who & np.isfinite(fact[k])
        if ok.sum() >= OUTCOME:
            pct = lambda n: 100 * np.expm1((people.average(value[n][k], ok) - people.average(fact[k], ok)) / 100)
            out["amounts"][k] = dict(people=int(ok.sum()), **{n: dict(too_high_pct=short(v[0]), from_to=ends(v[1:])) for n in MODELS for v in [pct(n)]})
    out["new_against_now"], out["new_against_its_XGBoost"], out["80% ranges hold"] = less_error("now", who), less_error("xgb", who), {n: ranges(n, who) for n in MODELS}
    return out


groups = {g: np.ones(len(single), bool) if g == ALL else single == g for g in (ALL, *NAMES)}
report = dict(about="Whom the odds of the third exam fit, by race and ethnicity (PROTOCOL.md, item 91): both files of the exam on its own people and pairs of Marches. Hispanic: of any race; the other four are not Hispanic. off: what was said minus what "
                    "happened, in points; for the country averaged over four pairs of Marches. march_2024_by_age: what anybody could look up, the share at that age in the group in March 2024. from_to: 95% intervals from drawing households or sample "
                    "units again. A group from 300 people on, an outcome from 60. Race and ethnicity are no input of any model here. Group figures only. Written by keeper/today_groups.py.",
              everybody_as_in_the_exam=dict(figures=len(unlike), largest_difference=short(abs(unlike[worst]), 3)),
              people_in_single={g: int(q.sum()) for g, q in groups.items()}, same_group_at_the_fourth_interview_pct=short(100 * (single == again).mean()),
              country={g: the_country(g) for g in (ALL, *NAMES) if min(min(size[g, a, b]) for a, b in PAIRS) >= GROUP}, single={g: singles(q) for g, q in groups.items() if q.sum() >= GROUP})
mine = report["single"][ALL]["new_against_now"]["less_error_pct"], EXAM["models"]["new"]["single"]["against_the now model"]["pooled"]["less_error_pct"]
assert abs(mine[0] - mine[1]) <= .011, f"single people are not the exam's: {mine}"
report["more_than_3_points_off_for_the_country"] = [dict(group=g, file=n, outcome=k, **v[n]) for g, c in report["country"].items() for k, v in c["outcomes"].items() for n in MODELS if abs(v[n]["off"]) > 3]
report["more_than_5_points_off_for_single_people"] = [dict(group=g, file=n, outcome=k, people=v["people"], happened=v["happened"], **v[n]) for g, c in report["single"].items() for k, v in c["chances"].items() for n in MODELS if abs(v[n]["off"]) > 5]
json.dump(report, open(REPORT, "w"), indent=1)
os.chmod(REPORT, 0o644)
print("people of the exam", report["people_in_single"], "| the same group three years later", report["same_group_at_the_fourth_interview_pct"], "%")
for g, c in report["country"].items():
    print(f"\n== the country, {g}: average gap", c["average_gap"])
    for k, v in c["outcomes"].items():
        print(f"   {k:9s} happened {v['happened']:5.1f} |", " | ".join(f"{n} {v[n]['off']:+.1f} ({v[n]['from_to'][0]:+.1f} to {v[n]['from_to'][1]:+.1f})" for n in MODELS), f"| March 2024 by age {v['march_2024_by_age']['off']:+.1f}")
for g, c in report["single"].items():
    print(f"\n== single people, {g}: {c['people']}")
    print("   new against now", {k: v for k, v in c["new_against_now"].items() if k != "outcomes"}, "| against its XGBoost", {k: v for k, v in c["new_against_its_XGBoost"].items() if k != "outcomes"}, "| 80% ranges hold", c["80% ranges hold"], "|", c["amounts"])
    for k, v in c["chances"].items():
        e = c["new_against_now"]["outcomes"].get(k)
        print(f"   {k:10s} {v['people']:5d} people, happened {v['happened']:5.1f} |", " | ".join(f"{n} {v[n]['said']:5.1f}, off {v[n]['off']:+.1f} ({v[n]['from_to'][0]:+.1f} to {v[n]['from_to'][1]:+.1f})" for n in MODELS), f"| error of new against now {e['less_error_pct']:+.1f}% ({e['from_to'][0]:+.1f} to {e['from_to'][1]:+.1f})" if e else "")
