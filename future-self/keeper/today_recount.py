"""The third exam again, with code of my own (PROTOCOL.md, item 87). Nothing comes from lives/today.py. Shared are the rows of the exam (id, m, p, y and the
weights), the open Marches as lives/cps.py reads them, the page's own forecast() in talk/futures.js, and the kept fits of XGBoost. My own are: who is judged,
what the answers are, how they are handed to the page and to XGBoost, errors, intervals, ranges, and the reading of the raw files of the Marches judged.
today_after.py goes on from here.

    python keeper/today_recount.py <folder of the exam> <new model.json> <results/today.json> <report.json>

Written before the results of the exam were known, and tried on the rehearsal with open people. Group figures only, none about fewer than 60 people."""
import json, os, subprocess, sys, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from paths import DATA, HOME, REPO, page_at
from lives import cps

F, NEW, REPORT, MINE = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4]
MODELS, RIVALS = {"now": page_at("f56f945", f"{F}/page_model_before.json"), "new": NEW}, os.environ.get("LIFE_NOW", f"{DATA}/bench4") + "/rivals"
YESNO, AMOUNTS = ["work", "moreschool", "student", "married", "partner", "newchild", "owner", "poorhealth"], ["pay", "income"]
SEVEN, PAIRS = ["work", "student", "partner", "married", "newchild", "owner", "athome"], [(2019, 2025), (2020, 2025), (2021, 2026), (2022, 2026)]
ASKED = ["age", "woman", "school", "student", "work", "hours", "pay", "partner", "married", "kids", "youngest", "owner", "athome", "health", "work2", "pay2", "partner2", "income", "expecting",
         "own_married", "own_newchild", "own_student"]                    # the page's form, in the order in which XGBoost learned it


# ---- the rows: whoever was met at the first and the fourth interview, 16 to 35 at the first
ident, names = np.load(f"{F}/id.npz"), {c: i for i, c in enumerate(json.load(open(f"{F}/meta.json"))["cols"])}
matrix, pair, kept = np.load(f"{F}/m.npy", mmap_mode="r"), pd.read_parquet(f"{F}/p.parquet"), np.load(f"{F}/y.npz")
column = lambda c: np.asarray(matrix[names[c]], float) if c in names else np.full(matrix.shape[1], np.nan)
one, two = pair.a.to_numpy(), pair.b.to_numpy()
pick = np.flatnonzero((column("seen")[one] == 0) & (ident["year"][two] - ident["year"][one] == 3) & (ident["age"][one] >= 16) & (ident["age"][one] < 36) & ~pair["ask"].to_numpy(bool))
i, j = one[pick], two[pick]
person, unit, panel, age, years = ident["pid"][i], ident["fam"][i], ident["year"][i], ident["age"][i], ident["when"][j] - ident["when"][i]
assert (ident["pid"][j] == person).all() and len(np.unique(person)) == len(person), "someone counts twice"

then, after = (lambda c: column(c + "_last")[i]), (lambda c: column(c)[j])
low = lambda v: np.where(np.isnan(v), np.nan, v <= 2)
fact = {k: after(k) for k in ("work", "student", "married", "partner", "owner", "athome", "pay", "income", "hours")} | {"poorhealth": low(after("health"))}
fact["hours"] = np.where(fact["work"] == 1, fact["hours"], np.nan)         # the rows say 0 for those without work; the page's range is for those who have some
before = {k: then(k) for k in ("work", "student", "married", "partner", "owner", "pay", "income")} | {"poorhealth": low(then("health")), "moreschool": np.zeros(len(i)), "newchild": np.zeros(len(i))}
unlike = {k: int((~((v == w) | (np.isnan(v) & np.isnan(w)))).sum()) for k, v in fact.items() for w in [kept[f"{k}|y"][pick].astype(float)]}      # the answers themselves against what the exam took for them
grown = column("school_last")[j] - column("school_last")[i]
fact["moreschool"] = np.where(np.isnan(kept["moreschool|y"][pick]) & (grown >= 1), 1., kept["moreschool|y"][pick].astype(float))
fact["newchild"] = kept["newchild|y"][pick].astype(float)
for k in ("moreschool", "newchild"):                                       # nothing to be compared with, where the same as today is not known either
    before[k] = np.where(np.isnan(kept[f"{k}|t"][pick]), np.nan, before[k])

own = pd.read_parquet(f"{F}/pair_weight.parquet").set_index("pid").weight.reindex(person).to_numpy(float)
left, parted, found = (then("athome") == 1) & (after("athome") == 0), (then("partner") == 1) & (after("partner") == 0), (then("partner") == 0) & (after("partner") == 1)
weight = np.where(np.isnan(own), np.where(left, 2., np.where(parted, 1.4, np.where(found, 2., 1.))), own)


# ---- the forecasts: the page's own function, and the kept fits
JS = "import {readFileSync, writeFileSync} from 'node:fs'; import {forecast} from '" + REPO + "/talk/futures.js'; const [m, d] = [2, 3].map(k => JSON.parse(readFileSync(process.argv[k]))); " \
     "writeFileSync(process.argv[4], JSON.stringify(d.map(r => { const f = forecast(m, r); return [f.odds, f.spans]; })));"


def page(model, rows):
    """rows: one dict of answers per person, only what was answered. Returns chances and quantiles by the page's names."""
    def part(some):
        with tempfile.TemporaryDirectory(dir=F) as d:
            open(f"{d}/go.mjs", "w").write(JS), json.dump(some, open(f"{d}/in.json", "w"))
            subprocess.run(["node", f"{d}/go.mjs", model, f"{d}/in.json", f"{d}/out.json"], check=True)
            return json.load(open(f"{d}/out.json"))
    with ThreadPoolExecutor(4) as pool:
        got = [r for q in pool.map(part, [rows[k::4] for k in range(4)]) for r in q]
    order = np.argsort(np.concatenate([np.arange(len(rows))[k::4] for k in range(4)]))
    odds, spans = ({n: np.array([r[s][n] for r in got], float)[order] for n in got[0][s]} for s in (0, 1))
    chance = {k: odds[k] for k in ("work", "student", "partner", "newchild", "owner", "athome")} | {"moreschool": odds["school"], "married": odds["partner"] * odds["married"], "poorhealth": 1 - odds["goodhealth"]}
    return chance, {"pay": np.log(spans["pay"]), "income": np.log(spans["income"] + 2000), "hours": spans["hours"]}


def middle(q):
    """The mean of a forecast given by its quantiles at 5, 10, 20 ... 90, 95%: the area under them, flat beyond the ends."""
    at = np.r_[.05, np.arange(1, 10) / 10, .95]
    return ((q[:, 1:] + q[:, :-1]) / 2 * np.diff(at)).sum(1) + .05 * (q[:, 0] + q[:, -1])


def told(get, gap):
    """Answers as the page's form has them, amounts in dollars, what is not known left out."""
    t = pd.DataFrame({k: get(k) for k in ASKED} | {"gap": gap})
    return [{k: v for k, v in r.items() if v == v} for r in t.to_dict("records")]


money = {"pay": lambda v: np.exp(v), "pay2": lambda v: np.exp(v), "income": lambda v: np.exp(v) - 2000}
place = {"age": "age", "woman": "woman", "work2": "work_ago2", "pay2": "pay_ago2", "partner2": "partner_ago2", "expecting": "x_expecting", **{f"own_{k}": f"own_{k}_now" for k in ("married", "newchild", "student")}}
said = lambda k: money.get(k, lambda v: v)(column(place.get(k, k + "_last"))[i])
forms = told(said, years)
says = {n: page(m, forms) for n, m in MODELS.items()}
value = {n: c | {k: middle(q[k]) for k in AMOUNTS} for n, (c, q) in says.items()}

import xgboost as xgb                                                      # noqa: E402
grid = np.column_stack([np.log(np.maximum(said(k), 2)) if k in ("pay", "pay2") else np.log(np.maximum(said(k), 0) + 2000) if k == "income" else said(k) for k in ASKED] + [years, np.ones(len(i))]).astype(np.float32)
for way in ("xgbold", "xgb", "xgbplain"):
    value[way] = {k: xgb.Booster(model_file=f"{RIVALS}/{way}/{k}_0.json").predict(xgb.DMatrix(grid)).astype(float) for k in YESNO + AMOUNTS}
os.umask(0o077)                                                            # for today_after.py; one row per person, so it stays in the folder of the exam
np.savez(f"{F}/recount_single.npz", rows=pick, person=person, unit=unit, panel=panel, age=age, weight=weight, **{f"fact|{k}": v for k, v in fact.items()}, **{f"{n}|{k}": v for n in value for k, v in value[n].items()},
         **{f"{n}|q|{k}": q for n in says for k, q in says[n][1].items()})


# ---- errors: weighted squares, each outcome as a ratio, their geometric mean; intervals from drawing sample units again
def less_error(a, b, who, w, draws=4000, seed=20261227):
    group, every = np.unique(unit, return_inverse=True)
    parts = {}
    for k in YESNO + AMOUNTS:
        ok = np.isfinite(fact[k]) & np.isfinite(a[k]) & np.isfinite(b[k]) & who
        if ok.sum() >= 300:
            parts[k] = [np.bincount(every[ok], (w * (v[k] - fact[k]) ** 2)[ok], len(group)) for v in (a, b)] + [int(ok.sum())]
    A, B = (np.column_stack([v[s] for v in parts.values()]) for s in (0, 1))
    there, r = np.unique(every[who]), np.random.default_rng(seed)
    many = r.multinomial(len(there), np.full(len(there), 1 / len(there)), draws).astype(float)
    drawn, pct = (np.log(many @ A[there]) - np.log(many @ B[there])).mean(1), lambda v: 100 * (1 - np.exp(v))
    whole = np.log(A.sum(0)) - np.log(B.sum(0))
    return dict(less_error_pct=pct(whole.mean()), **{"from": pct(np.quantile(drawn, .975)), "to": pct(np.quantile(drawn, .025))}, clear=bool(np.quantile(drawn, .975) < 0), clearly_worse=bool(np.quantile(drawn, .025) > 0),
                outcomes={k: pct(v) for k, v in zip(parts, whole)}, people={k: v[2] for k, v in parts.items()})


def inside(q, who, w):
    hit, count = [], []
    for k in ("pay", "hours", "income"):
        ok = np.isfinite(fact[k]) & who
        near = 1e-6 * np.maximum(1, np.abs(fact[k][ok]))
        hit.append((fact[k][ok] >= q[k][ok, 1] - near) & (fact[k][ok] <= q[k][ok, 9] + near)), count.append(w[ok])
    hit, count = np.concatenate(hit), np.concatenate(count)
    return 100 * float(np.average(hit, weights=count)), int(len(hit))


# ---- the country: what happened, read from the raw files by the codebooks of 2025 and 2026
READ = ["PH_SEQ", "A_LINENO", "A_AGE", "A_SEX", "A_MARITL", "A_SPOUSE", "PECOHAB", "A_EXPRRP", "P_STAT", "A_ENRLW", "PEMLR", "PENATVTY", "PEINUSYR", "MARSUPWT", "PEPAR1", "PEPAR2", "PEPAR1TYP", "PEPAR2TYP",
        "AXAGE", "AXENRLW", "AXLFSR", "PXMARITL"]


def happened(y):
    """One row per person of that March: what counts, by my own reading. An answer the Bureau filled in is none."""
    with zipfile.ZipFile(f"{F}/cps/{y}/asecpub{y % 100:02d}csv.zip") as z:
        file = lambda s: z.open(next(n for n in z.namelist() if n.lower().split("/")[-1].startswith(s)))
        p, h = pd.read_csv(file("pppub"), usecols=READ), pd.read_csv(file("hhpub"), usecols=["H_SEQ", "H_TENURE"])
    seat = lambda line: p.PH_SEQ * 100 + line
    me, home = seat(p.A_LINENO), p.PH_SEQ.map(h.set_index("H_SEQ").H_TENURE)
    children = pd.concat([pd.DataFrame(dict(of=seat(p[c]), age=p.A_AGE))[(p[c] > 0) & (p[c + "TYP"] == 1)] for c in ("PEPAR1", "PEPAR2")])
    youngest = me.map(children.groupby("of").age.min())
    mate = seat(p.PECOHAB.where(p.PECOHAB > 0, p.A_SPOUSE)).where((p.PECOHAB > 0) | (p.A_SPOUSE > 0))
    first = pd.Series(p.A_EXPRRP.isin([1, 2]).to_numpy(), me)              # the one in whose name the home is
    known, wed = p.PXMARITL < 40, p.A_MARITL.isin([1, 2, 3])
    t = pd.DataFrame(dict(age=p.A_AGE, woman=p.A_SEX == 2, weight=p.MARSUPWT.astype(float), youngest=youngest,
                          came=np.where((p.PENATVTY != 57) & (p.PEINUSYR >= 7), 1981 + 2 * (p.PEINUSYR - 7), 0),
                          work=(p.PEMLR.isin([1, 2]) | (p.P_STAT == 2)).astype(float).where(p.AXLFSR <= 0), student=(p.A_ENRLW == 1).astype(float).where(p.A_ENRLW.isin([1, 2]) & (p.AXENRLW <= 0)),
                          partner=(wed | (p.PECOHAB > 0)).astype(float).where(known), married=wed.astype(float).where(known),
                          owner=((home == 1) & (p.A_EXPRRP.isin([1, 2]) | mate.map(first).eq(True))).astype(float), athome=((p.PEPAR1 > 0) | (p.PEPAR2 > 0)).astype(float)))
    return t[(p.AXAGE <= 0) & (t.weight > 0)]


def average(v, w):
    ok = np.isfinite(v)
    return 100 * float(np.average(v[ok], weights=w[ok]))


def country(a, b, late, base, given):
    """Share by share: what was given for everybody of 16 to 35 in March a, and what was so in March b for the same birth years."""
    gap, out = b - a, {}
    late = late[late.age.between(16 + gap, 35 + gap) & ~(late.came > a)]
    for k in SEVEN:
        mine, theirs = base.weight.to_numpy(float), late
        who = base.woman.to_numpy() == 1 if k == "newchild" else base.age.to_numpy() + gap >= 22 if k == "athome" else np.ones(len(base), bool)
        theirs = late[late.woman] if k == "newchild" else late[late.age >= 22] if k == "athome" else late
        real = (theirs.youngest + .5 < gap).to_numpy(float) / .91 if k == "newchild" else theirs[k].to_numpy(float)
        out[k] = dict(given=average(given[k][who], mine[who]), happened=average(real, theirs.weight.to_numpy()))
    return dict(people=[len(base), len(late)], outcomes=out, off=float(np.mean([abs(v["given"] - v["happened"]) for v in out.values()])))


march = {y: happened(y) for y in sorted({b for _, b in PAIRS})}
land = {n: {} for n in MODELS}
for a, b in PAIRS:
    t = cps.march(a, f"{HOME}/cps" if not os.path.exists(f"{F}/cps/{a}") else f"{F}/cps")
    t = t[(t.age >= 16) & (t.age < 36)].reset_index(drop=True)
    hourly = t.pay.fillna(t.pay_year).where(t.work == 1)                   # what somebody would type: the wage now, or that of last year
    answers = told(lambda k: hourly if k == "pay" else t[k] if k in t else pd.Series(np.nan, t.index), float(b - a))
    for n, m in MODELS.items():
        land[n][f"{a} to {b}"] = country(a, b, march[b], t, page(m, answers)[0])
        print(n, a, b, "done", flush=True)


# ---- side by side with the exam
exam, all_, last = json.load(open(REPORT)), np.ones(len(i), bool), panel == panel.max()
rows, tidy = [], lambda v: {k: tidy(x) for k, x in v.items()} if isinstance(v, dict) else round(v, 3) if isinstance(v, float) else v


def beside(what, mine, theirs):
    rows.append(dict(what=what, mine=round(mine, 3), exam=theirs, difference=round(mine - theirs, 3)))


out = dict(about="The third exam worked out a second time with code that shares nothing with lives/today.py but the rows, the open Marches, the page's forecast() and the kept fits of XGBoost. Group figures only. Written by keeper/today_recount.py.",
           people=len(person), panel_of_the_last={"first interview": int(panel.max()), "people": int(last.sum())}, answers_unlike_those_the_exam_took=unlike, models={})
even = np.ones(len(i))
for n in MODELS:
    r, single = {}, exam["models"][n]["single"]
    other = next(o for o in MODELS if o != n)
    foes = {"today": before, "xgbold": value["xgbold"], "xgb": value["xgb"], f"the {other} model": value[other]}
    for f, v in foes.items():
        r[f"against {f}"] = {"everyone": less_error(value[n], v, all_, weight), "last panel": less_error(value[n], v, last, weight), "everyone, without weights": less_error(value[n], v, all_, even)}
        for s, theirs in (("everyone", single[f"against_{f}"]), ("last panel", single["latest_panel"][f"against_{f}"]), ("everyone, without weights", single["as_sampled"][f])):
            mine = r[f"against {f}"][s]
            for c in ("less_error_pct", "from", "to"):
                beside(f"{n} against {f}, {s}, {c}", mine[c], theirs["pooled"][c])
            for k in mine["outcomes"]:
                beside(f"{n} against {f}, {s}, {k}", mine["outcomes"][k], theirs["outcomes"][k]["less_error_pct"])
    groups = {"everyone": all_, "16-24": age < 25, "25-35": age >= 25, f"first interview in {panel.max()}": last}
    r["80% ranges hold"] = {}
    for g, who in groups.items():
        share, count = inside(says[n][1], who, weight)
        r["80% ranges hold"][g] = dict(pct=share, answers=count)
        beside(f"{n}, ranges, {g}", share, single["ranges"][g]["all"])
    r["the country"] = land[n]
    for p, v in land[n].items():
        theirs = exam["models"][n]["crowd"][p]
        beside(f"{n}, the country, {p}, off by", v["off"], theirs["average_gap"])
        for k, x in v["outcomes"].items():
            for c in ("given", "happened"):
                beside(f"{n}, the country, {p}, {k} {c}", x[c], theirs["outcomes"][k][c])
    r["the country, off by"] = float(np.mean([v["off"] for v in land[n].values()]))
    beside(f"{n}, the country, all four pairs, off by", r["the country, off by"], exam["models"][n]["crowd_off"])
    hold = {g: round(v["pct"], 1) for g, v in r["80% ranges hold"].items()}
    first, *rest = hold.values()
    r["parts"] = dict(a=r["against today"]["everyone"]["clear"] and r["against today"]["last panel"]["clear"], b=r["against xgbold" if n == "now" else "against xgb"]["everyone"]["clear"],
                      c=bool(78 <= first <= 82 and all(76 <= v <= 84 for v in rest)), d=bool(r["the country, off by"] <= 3))
    r["the exam's parts"] = {k: exam["models"][n]["verdict"][k] for k in "abcd"}
    out["models"][n] = r
new, now = out["models"]["new"], out["models"]["now"]
out["the new file takes the page, but for the look five years ahead"] = bool(new["parts"]["a"] and new["parts"]["c"] and new["parts"]["d"] and new["against the now model"]["everyone"]["clear"] and new["against the now model"]["last panel"]["less_error_pct"] >= 0
                                                                         and not new["against xgb"]["everyone"]["clearly_worse"] and new["the country, off by"] <= now["the country, off by"])
out["the exam says it takes the page"] = exam["the_new_model_takes_the_page"]
kind = lambda w: "ends of intervals" if w.endswith((", from", ", to")) else "less error" if " against " in w else "ranges" if ", ranges," in w else "the country"
table = pd.DataFrame(rows)
table["kind"], table["size"] = table.what.map(kind), table.difference.abs()
out["differences"] = {k: dict(figures=len(g), largest=round(float(g["size"].max()), 3), typical=round(float(g["size"].median()), 3), where=g.loc[g["size"].idxmax(), "what"]) for k, g in table.groupby("kind")}
out["side_by_side"] = rows
json.dump(tidy(out), open(MINE, "w"), indent=1)
print("answers unlike those the exam took:", unlike), print(json.dumps(out["differences"], indent=1)), print({n: out["models"][n]["parts"] for n in MODELS}, {n: out["models"][n]["the exam's parts"] for n in MODELS})
