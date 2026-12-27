"""What the look left out (PROTOCOL.md, item 76): "earn more per hour than you do today", worked out by the page's own code out of its hundred futures, on the sealed young adults with pay at both interviews;
and living with a parent and being happy for the groups look.json lacks. No fit, the same rows as the look. Writes exam_log/look_more.json: group figures only."""
import sys, os, json, subprocess, tempfile, numpy as np; from paths import *; PAGE, X = REPO, EXAM2; os.environ.update(YOUNG_DIR=X)
from lives import nation, run_small, young; from lives.score import compare
EARLIER = OUT + "/earlier_page_model.json"; open(EARLIER, "w").write(subprocess.run(["git", "-C", REPO, "show", "1ca9955:future-self/page/model.json"], check=True, capture_output=True, text=True).stdout)       # the page's model before model_v7
MODELS = {"model_v7": PAGE + "/page/model.json", "earlier version": EARLIER}
RUN = """import {readFileSync, writeFileSync} from 'node:fs'; import {forecast, hundred, facts} from '%s/talk/futures.js';
const m = JSON.parse(readFileSync(process.argv[2])), d = JSON.parse(readFileSync(process.argv[3]));
writeFileSync(process.argv[4], JSON.stringify(d.rows.map(r => { const raw = Object.fromEntries(d.ids.map((id, j) => [id, r[j]]).filter(([, v]) => v != null)), fc = forecast(m, raw);
  const people = hundred(m, fc, Math.round(raw.age * 1000 + (raw.hours ?? 0) * 7 + (raw.pay ?? 0))), F = facts(m, people, {age: raw.age, year: 2024, you: {}, raw});
  return {raise: F.odds.raise ? [F.odds.raise.n, F.odds.raise.of] : null, athome: fc.odds.athome, happy: fc.odds.happy}; })));""" % PAGE
E = young.ready("learns", 0); E.sure_of_school(); te = np.where((E.survey == 2) & (E.age >= young.AGES[0]) & (E.age < young.AGES[1]) & E.sealed & E.five & np.isin(E.ya, young.rounds(E)))[0]; a, b = E.a[te], E.b[te]; pay = E.o["pay"].to_numpy(float); last = E.o["pay_last"].to_numpy(float); work = E.o["work"].to_numpy(float)
truth = E.Y["pay"][te].astype(float); both = np.isfinite(pay[a]) & np.isfinite(truth); assert np.array_equal(pay[a][both], last[a][both]) and np.allclose(pay[b][both], truth[both]) and (work[a][both] == 1).all() and (work[b][both] == 1).all()
up = (truth > pay[a]).astype(float); rep = nation.weights(E)[1][te]; born = E.o["born"].to_numpy()[a]; assert not np.isnan(rep).any(); print("rows of the look:", len(te), "| pay at both interviews:", int(both.sum()), "| exactly the same pay in 2024 dollars:", int((np.abs(truth - pay[a])[both] < 1e-6).sum()))
def page(model, rows):
    ids = {x["id"] for x in json.load(open(model))["x"]}; V, _, form, _ = run_small.tables(E, te[rows], [f for f in run_small.YOUNG if f["id"] in ids]); names = [f["id"] for f in form]; V[:, names.index("gap")] = 5.; assert np.allclose(np.log(V[:, names.index("pay")]), pay[a[rows]], atol=1e-5) if both[rows].all() else True
    with tempfile.TemporaryDirectory(dir=X) as d: json.dump(dict(ids=names, rows=[[None if np.isnan(v) else float(v) for v in r] for r in V]), open(d + "/in.json", "w")); open(d + "/run.mjs", "w").write(RUN); subprocess.run(["node", d + "/run.mjs", model, d + "/in.json", d + "/out.json"], check=True); return json.load(open(d + "/out.json"))
B = np.flatnonzero(both); given = {}
for n, m in MODELS.items(): got = page(m, B); assert all(g["raise"] for g in got); given[n] = np.array([g["raise"][0] / g["raise"][1] for g in got])
y, share = up[B], float(up[B].mean()); who = lambda s: dict(people=int(len(np.unique(E.pid[te][s]))), interviews=int(len(s))); fam = E.fam[te]; GROUPS = {"representative": rep == 1, "over-sampled": rep == 0, "everyone": np.ones(len(te), bool), "born 1985 or later": born >= young.NEW, "born 1985 or later, representative": (rep == 1) & (born >= young.NEW)}; cells = []
def less(p, q, s): c = compare([dict(name="raise", fam=fam[B][s], model=(p[s] - y[s]) ** 2, base=(q[s] - y[s]) ** 2)], draws=1000)["pooled"]; return {k: c[k] for k in ("less_error_pct", "from", "to")}
raise_ = {}
for g, sel in GROUPS.items():
    s = np.flatnonzero(sel[B]); r = dict(**who(B[s]), happened=round(100 * float(y[s].mean()), 1)); cells.append(r["people"])
    for n, p in given.items():
        bins = {}
        for lo, hi in ((0, .5), (.5, .7), (.7, .85), (.85, 1.01)):
            t = s[(p[s] >= lo) & (p[s] < hi)]; k = len(np.unique(E.pid[te][B[t]]))
            if k >= 60: bins[f"{100 * lo:.0f} to {min(100, 100 * hi):.0f}"] = dict(given=round(100 * float(p[t].mean()), 1), happened=round(100 * float(y[t].mean()), 1), people=k, interviews=len(t)); cells.append(k)
        r[n] = dict(given=round(100 * float(p[s].mean()), 1), against_overall_share=less(p, np.full(len(y), share), s), against_the_groups_own_share=less(p, np.full(len(y), float(y[s].mean())), s), by_chance_given=bins)
    r["model_v7_against_earlier_version"] = less(given["model_v7"], given["earlier version"], s); raise_[g] = r
look = json.load(open(RESULTS + "/look.json")); lack = [g for g in GROUPS if g not in look]; got = page(MODELS["model_v7"], np.arange(len(te))); more = {}
for g in GROUPS:
    for k in ("athome", "happy"):
        t = E.Y[k][te].astype(float); s = np.flatnonzero(GROUPS[g] & np.isfinite(t)); p = np.array([v[k] for v in got]); d = dict(**who(s), given=round(100 * float(p[s].mean()), 1), happened=round(100 * float(t[s].mean()), 1)); cells.append(d["people"])
        if g in look: q = look[g]["new"]["chances"][k]; assert (d["given"], d["happened"], d["interviews"]) == (q["given"], q["happened"], q["n"]), (g, k)
        else: more.setdefault(g, {})[k] = d
out = dict(about="Beside the look of item 76: sealed young adults, interviews of 2010 to 2014, answers four or six years on, through the page's own code (talk/futures.js), five years ahead. raise: 'earn more per hour than you do today, after inflation', as facts() counts it out of the hundred futures, among those with paid work; people with hourly pay at "
                 "both interviews, 2024 dollars. less_error_pct: less squared error than always giving one share (minus: more), 95% interval from 1,000 draws of whole families. overall share: the share of everyone here for whom it happened, known only afterwards. earlier version: the model on the page until model_v7. Written by the keeper; group figures only, no cell under 60 people.",
           overall_share=round(100 * share, 1), **{"raise": raise_}, given_and_happened_that_look_json_lacks=more)
assert min(cells) >= 60; json.dump(out, open(OUT + "/look_more.json", "w"), indent=1); f = lambda c: f"{c['less_error_pct']:+.2f}% ({c['from']:+.2f} to {c['to']:+.2f})"
print("overall share", out["overall_share"], "| look.json lacks:", lack, "| living with a parent and happy equal look.json where it has them: True | fewest people", min(cells))
for g, r in raise_.items(): print(f"{g}: {r['people']} people, {r['interviews']} interviews, happened {r['happened']} | " + " | ".join(f"{n}: given {r[n]['given']}, against the overall share {f(r[n]['against_overall_share'])}, against the group's own {f(r[n]['against_the_groups_own_share'])}, " + ", ".join(f"[{k}] {v['given']:.0f}/{v['happened']:.0f}" for k, v in r[n]["by_chance_given"].items()) for n in MODELS) + f" | v7 against earlier {f(r['model_v7_against_earlier_version'])}")
print(more)
