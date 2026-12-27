"""The page's finished model beside the one it is to replace, on young adults that neither has learned from (PROTOCOL.md, items 67, 70 and 72).

    YOUNG_DIR=<exam folder> python -m lives.look <model.json> <report.json> <the model now on the page>

Both files are run through the page's own arithmetic. Not a test of the future: the new model has learned from other people in the same years. It is a look
for mistakes, and it decides whether the new model takes the page. The sealed young adults are split into the nationally representative part of the survey
and the over-sampled rest. For the keeper; the forecasts stay in the exam's folder. Group figures only.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile
import numpy as np
from . import after, bench, nation, run_small, young
from .score import compare, held

LEAST = 300                                                             # an outcome counts from this many people on
RUN = """import {readFileSync, writeFileSync} from 'node:fs'; import {forecast} from '%s/talk/futures.js';
const [m, d] = [process.argv[2], process.argv[3]].map(f => JSON.parse(readFileSync(f)));
writeFileSync(process.argv[4], JSON.stringify(d.rows.map(r => { const f = forecast(m, {...m.fixed, ...Object.fromEntries(d.ids.map((id, j) => [id, r[j]]).filter(([, v]) => v != null))}); return {odds: f.odds, spans: f.spans}; })));"""


def page(model, form, X, where):
    """What the page's own code says for these rows of answers. What a model takes as fixed on the page is fixed here too, unless `form` has it."""
    with tempfile.TemporaryDirectory(dir=where) as d:
        rows = [[None if np.isnan(v) else float(v) for v in r] for r in X]
        json.dump(dict(ids=[f["id"] for f in form], rows=rows), open(f"{d}/in.json", "w"))
        open(f"{d}/run.mjs", "w").write(RUN % os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
        subprocess.run(["node", f"{d}/run.mjs", os.path.abspath(model), f"{d}/in.json", f"{d}/out.json"], check=True)
        return json.load(open(f"{d}/out.json"))


def forecasts(E, te, model):
    """Expected values and ranges on the bench's scales, worked out by the page's code from a model file."""
    ids = {x["id"] for x in json.load(open(model))["x"]}
    X, _, form, out = run_small.tables(E, te, [f for f in run_small.YOUNG if f["id"] in ids])
    X[:, [f["id"] for f in form].index("gap")] = 5.                                            # as on the page
    said = page(model, form, X, E.keep)
    M, Q = {}, {}
    for y in out:
        if y["kind"] == "odds":
            p = np.array([r["odds"][y["id"]] for r in said])
            M[y["y"]] = (1 - p if y.get("flip") else p) * (np.array([r["odds"]["partner"] for r in said]) if y.get("given") == "partner" else 1)
        else:
            q = np.array([r["spans"][y["id"]] for r in said], float)
            Q[y["y"]] = np.log(np.maximum(q, 1e-9)) if y.get("f") == "log" else np.log(np.maximum(q, 0) + 2000) if y.get("f") == "shift" else q
            M[y["y"]] = run_small.mean_of(Q[y["y"]])
    return M, Q


def look(model, file, now):
    E = young.ready("learns", 0)
    assert E.exam, "the exam's folder is needed"
    E.sure_of_school()                                                      # the same truth for both models
    kid = (E.survey == 2) & (E.age >= young.AGES[0]) & (E.age < young.AGES[1]) & E.sealed & E.five & np.isin(E.ya, young.rounds(E))
    te = np.where(kid)[0]
    F, rep, born = {"new": forecasts(E, te, model), "now": forecasts(E, te, now)}, nation.weights(E)[1][te], E.o["born"].to_numpy()[E.a[te]]
    assert not np.isnan(rep).any(), "for someone it is not known to which part they belong"
    y = lambda k: E.Y[k][te].astype(float)

    def against(a, b, who):
        rows = [dict(name=k, fam=E.fam[te][ok], model=(a[k][ok] - y(k)[ok]) ** 2, base=(b[k][ok] - y(k)[ok]) ** 2)
                for k in a if k in bench.OUTCOMES for ok in [~np.isnan(y(k)) & ~np.isnan(b[k]) & who] if ok.sum() >= LEAST]
        return compare(rows, draws=1000) if rows else None

    def told(M, Q, who):
        t = {k: dict(given=round(100 * float(M[k][ok].mean()), 1), happened=round(100 * float(y(k)[ok].mean()), 1), n=int(ok.sum()))
             for k in M if k not in Q for ok in [~np.isnan(y(k)) & who] if ok.sum() >= LEAST}
        inside, off = {}, {}
        for k, q in Q.items():
            ok = ~np.isnan(y(k)) & who
            if ok.sum() >= LEAST:
                inside[k], d = held(y(k)[ok], q[ok, 1], q[ok, 9]), float(np.mean(M[k][ok] - y(k)[ok]))
                off[k] = round(d if k == "hours" else 100 * float(np.expm1(d)), 1)
        gaps = [abs(v["given"] - v["happened"]) for k, v in t.items() if k in bench.OUTCOMES]
        return dict(chances=t, average_gap=round(float(np.mean(gaps)), 1) if gaps else None, off=off, ranges_hold=round(100 * float(np.concatenate(list(inside.values())).mean()), 1) if inside else None,
                    ranges_by_outcome={k: round(100 * float(v.mean()), 1) for k, v in inside.items()})

    out = dict(about="Not a test of the future. Sealed young adults, interviews of 2010 to 2014, answers four or six years on, forecast by the page's own code from two model files: new, and the one now on the page. Neither "
                     "learned from these people or their families. representative: the part of the survey that mirrors the country; over-sampled: the rest, mostly Black, Hispanic and poor families. Written by lives/look.py. Group figures only.")
    today = {k: E.today[k][te] for k in F["new"][0]}
    for name, who in (("representative", rep == 1), ("over-sampled", rep == 0), ("everyone", np.ones(len(te), bool)), ("born 1985 or later, representative", (rep == 1) & (born >= young.NEW))):
        out[name] = r = dict(people=int(len(np.unique(E.pid[te][who]))), interviews=int(who.sum()), new_against_now=against(F["new"][0], F["now"][0], who), new_against_today=against(F["new"][0], today, who),
                             now_against_today=against(F["now"][0], today, who), **{n: told(*F[n], who) for n in F})
        print(f"== {name}: {r['people']} people, {r['interviews']} interviews")
        print("  new against the one now on the page:", after.line(r["new_against_now"]), "|", after.each(r["new_against_now"]) if r["new_against_now"] else "")
        print("  against same as today: new", after.line(r["new_against_today"]), "| now", after.line(r["now_against_today"]))
        for n in F:
            print(f"  {n}: average gap {r[n]['average_gap']} | given/happened", " ".join(f"{k} {v['given']:.0f}/{v['happened']:.0f}" for k, v in r[n]["chances"].items()), "| off", r[n]["off"], "| ranges hold", r[n]["ranges_hold"])
    c, h = out["representative"]["new_against_now"], out["representative"]["new"]["ranges_hold"]
    out["takes_the_page"] = bool(c and c["pooled"]["from"] > 0 and h is not None and 76 <= h <= 84)
    print("takes the page (items 70 and 72):", out["takes_the_page"])
    json.dump(out, open(file, "w"), indent=1)
    return out


if __name__ == "__main__":
    look(*sys.argv[1:4])
