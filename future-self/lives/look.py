"""A look for mistakes in a finished page model: its file and the page's own arithmetic, on young adults it never learned from.

    YOUNG_DIR=<exam folder> python -m lives.look <model.json> <report.json> [the model now on the page]

Not a test: the model has learned from other people in the same years. It should do at least as well here as the tested version did, its ranges should
hold about 80 in 100, and its chances should be close. For the keeper; the forecasts stay in the exam's folder. Group figures only.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile
import numpy as np
from . import after, bench, run_small, young
from .score import compare, held

LEAST = 300                                                             # an outcome counts from this many people on
RUN = """import {readFileSync, writeFileSync} from 'node:fs'; import {forecast} from '%s/talk/futures.js';
const [m, d] = [process.argv[2], process.argv[3]].map(f => JSON.parse(readFileSync(f)));
writeFileSync(process.argv[4], JSON.stringify(d.rows.map(r => { const f = forecast(m, Object.fromEntries(d.ids.map((id, j) => [id, r[j]]).filter(([, v]) => v != null))); return {odds: f.odds, spans: f.spans}; })));"""


def page(model, form, X, where):
    """What the page's own code says for these rows of answers."""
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


def look(model, file, now=None):
    E = young.ready("learns", 0)
    assert E.exam, "the exam's folder is needed"
    E.sure_of_school()                                                      # the same truth for every model compared here
    kid = (E.survey == 2) & (E.age >= young.AGES[0]) & (E.age < young.AGES[1]) & E.sealed & E.five & np.isin(E.ya, young.rounds(E))
    te = np.where(kid)[0]
    M, Q = forecasts(E, te, model)
    before = forecasts(E, te, now) if now else None
    tested = {k: np.full(len(te), np.nan) for k in M}                                           # the tested version, on the same rows
    at = {r: i for i, r in enumerate(te)}
    for T in young.rounds(E):
        for f in range(young.K):
            z = np.load(young.name_of(T, "learns", "small", f))
            for k in tested:
                for r, v in zip(z["te"][:int(z["n5"])], z[f"m|{k}"][:int(z["n5"])]):
                    if r in at:
                        tested[k][at[r]] = v
    pooled = [k for k in M if k in bench.OUTCOMES]
    against = lambda base: compare([dict(name=k, fam=E.fam[te][ok], model=(M[k][ok] - E.Y[k][te][ok]) ** 2, base=(base[k][ok] - E.Y[k][te][ok]) ** 2)
                                    for k in pooled for ok in [~np.isnan(E.Y[k][te]) & ~np.isnan(base[k])] if ok.sum() >= LEAST], draws=500)
    born = E.o["born"].to_numpy()[E.a[te]]

    def amounts(M, Q):
        inside, by = [], {}
        for k, q in Q.items():
            t = E.Y[k][te].astype(float)
            ok = ~np.isnan(t)
            inside.append(held(t[ok], q[ok, 1], q[ok, 9]))
            by[k] = dict(inside_pct=round(100 * float(inside[-1].mean()), 1), off=round(float(np.mean(M[k][ok] - t[ok])) if k == "hours" else 100 * float(np.expm1(np.mean(M[k][ok] - t[ok]))), 1), n=int(ok.sum()))
        return dict(inside_pct=round(100 * float(np.concatenate(inside).mean()), 1), by_outcome=by)

    odds = lambda who, M=M: {k: dict(given=round(100 * float(M[k][ok].mean()), 1), happened=round(100 * float(E.Y[k][te][ok].mean()), 1), n=int(ok.sum()))
                             for k in M if k not in Q for ok in [~np.isnan(E.Y[k][te]) & who] if ok.sum() >= LEAST}
    gap = lambda d: round(float(np.mean([abs(v["given"] - v["happened"]) for k, v in d.items() if k in bench.OUTCOMES])), 1)
    everyone, later = odds(np.ones(len(te), bool)), odds(born >= young.NEW)
    r = dict(about="A look for mistakes, not a test. Sealed young adults, interviews of 2010 to 2014, answers four or six years on; forecast by the page's own code from its model file, five years ahead. Written by lives/look.py. Group figures only.",
             people=int(len(np.unique(E.pid[te]))), interviews=int(len(te)), against_tested_version=against(tested), against_today={**against({k: E.today[k][te] for k in M})},
             ranges=amounts(M, Q), chances=dict(everyone=everyone, average_gap=gap(everyone)), born_1985_or_later=dict(chances=later, average_gap=gap(later)))
    if before:
        was = odds(np.ones(len(te), bool), before[0])
        r["model_now_on_the_page"] = dict(refit_against_it=against(before[0]), ranges=amounts(*before), chances=dict(everyone=was, average_gap=gap(was)))
    json.dump(r, open(file, "w"), indent=1)
    print("sealed young adults:", r["people"], "people,", r["interviews"], "interviews")
    print("  against the tested version:", after.line(r["against_tested_version"]), after.each(r["against_tested_version"]))
    print("  against same as today:", after.line(r["against_today"]))
    if before:
        b = r["model_now_on_the_page"]
        print("  against the model now on the page:", after.line(b["refit_against_it"]), after.each(b["refit_against_it"]))
        print("    that one: ranges hold", b["ranges"], "| given, happened:", {k: (v["given"], v["happened"]) for k, v in b["chances"]["everyone"].items()}, "average gap", b["chances"]["average_gap"])
    print("  80% ranges hold", r["ranges"])
    print("  given, happened:", {k: (v["given"], v["happened"]) for k, v in everyone.items()}, "average gap", r["chances"]["average_gap"])
    print("  born 1985 or later:", {k: (v["given"], v["happened"]) for k, v in later.items()}, "average gap", r["born_1985_or_later"]["average_gap"])
    return r


if __name__ == "__main__":
    look(*sys.argv[1:4])
