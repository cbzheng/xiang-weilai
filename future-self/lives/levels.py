"""After the second exam: which level should the coming years be taken to have? (PROTOCOL.md, item 67)

A fit gives every past year its own shift for each outcome, so that a slump is not taken for how life goes. A forecast has to assume a shift for the
years ahead: the average of the last ten, five, three or two years, or where a straight line through the last ten now stands. This tries them all on
one fit, so that nothing but the assumption differs.

    python -m lives.levels keep <T> <fold>     one fit as of T without that fifth of the families; keeps its forecasts before a level is chosen
    python -m lives.levels score <file>        chances given, what happened and errors, by round and outcome; group figures only

YOUNG_DIR is the folder, as in lives/young.py. In the exam's folder this is the keeper's work, once the exam is over.
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
import numpy as np
import torch
from . import after, bench, run_small, small, young
from .score import compare, held

WAYS = ("last10", "last5", "last3", "last2", "trend0")
IDS = {y["id"]: y for y in run_small.OUT if y["kind"] == "odds" and y["y"] in ("work", "moreschool", "student", "partner", "married", "newchild", "owner", "poorhealth")}
AMOUNTS = {y["id"]: y for y in run_small.OUT if y["kind"] == "span"}


def folder():
    return f"{young.DIR}/levels"


def rule(way):
    return ("trend", float(way[5:])) if way.startswith("trend") else int(way[4:])


def keep(T, fold, k=5):
    t0, E = time.time(), young.ready("learns", fold)
    _, te, n5 = young.rows(E, T)
    tr, te = E.rows(T, extra=after.PAGE_ROWS)[0], te[:n5]
    m, oof, _, Y, form, out = run_small.fit(E, tr, T, form=run_small.YOUNG, k=k)
    outs, late = small.raw(m, run_small.tables(E, te, form, out)[0]), E.five[tr] & (E.yb[tr] > T - 10)
    have = np.bincount((E.yb[tr] - m["first"]).astype(int)) > 0
    save = dict(at=te, first=m["first"], yb=E.yb[tr][late], have=have)
    for j, y in enumerate(m["ys"]):
        if y["id"] in IDS:
            c = y["at"]
            save |= {f"z|{y['id']}": np.mean([o[:, c] for o in outs], 0), f"oof|{y['id']}": oof[late, c], f"y|{y['id']}": Y[late, j], f"shift|{y['id']}": np.stack([s[:, c] for s in m["shifts"]])}
        if y["id"] in AMOUNTS:                                               # ranges: the spread around the middle, on the scale of the fit
            c, q = slice(y["at"], y["at"] + 11), lambda o: small.quantiles(torch.from_numpy(np.asarray(o, np.float32))).numpy()
            save |= {f"z|{y['id']}": np.mean([q(o[:, c]) for o in outs], 0), f"oof|{y['id']}": q(oof[late, c]), f"y|{y['id']}": (Y[late, j] - y["m"]) / y["s"],
                     f"shift|{y['id']}": np.stack([s[:, y["at"] + small.MID] for s in m["shifts"]]), f"scale|{y['id']}": np.array([y["m"], y["s"]])}
    os.makedirs(folder(), exist_ok=True)
    np.savez_compressed(f"{folder()}/{T}_{fold}.npz", **save)
    print("kept", T, fold, len(te), f"{time.time() - t0:.0f}s", flush=True)


def chances(z, way):
    """The chances one kept fit gives if the coming years are taken to have the level that `way` says."""
    p, when = {}, (z["yb"] - int(z["first"])).astype(int)
    for i in IDS:
        s = z[f"shift|{i}"].mean(0)                                          # against the average of the last ten years
        have = z["have"] if "have" in z.files else np.ones(len(s), bool)
        o, y = z[f"oof|{i}"], z[f"y|{i}"]
        ok = ~np.isnan(o) & ~np.isnan(y)
        a, b = small.line_up(o[ok] + s[when[ok]], y[ok])
        p[i] = 1 / (1 + np.exp(-(a * (z[f"z|{i}"] + small.ahead(s[have], rule(way))) + b)))
    p["married"] = p["married"] * p["partner"]
    return {y["y"]: 1 - p[i] if y.get("flip") else p[i] for i, y in IDS.items()}


def amounts(z, way):
    """The same for pay, hours and income: {name: quantiles}, the ends moved so that a tenth of left-out families lies beyond each."""
    out, when, M = {}, (z["yb"] - int(z["first"])).astype(int), small.MID
    for i in AMOUNTS:
        if f"z|{i}" in z.files:
            s = z[f"shift|{i}"].mean(0)
            q, t = z[f"oof|{i}"] + s[when][:, None], z[f"y|{i}"]
            ok = ~np.isnan(q[:, M]) & ~np.isnan(t)
            q, t = q[ok], t[ok]
            lo, hi = np.quantile((q[:, M] - t) / (q[:, M] - q[:, 1]), .9), np.quantile((t - q[:, M]) / (q[:, 9] - q[:, M]), .9)
            v, mid = z[f"z|{i}"], z[f"z|{i}"][:, M:M + 1]
            m, sd = z[f"scale|{i}"]
            out[i] = (mid + (v - mid) * np.where(np.arange(11) < M, lo, hi) + small.ahead(s[z["have"]], rule(way))) * sd + m
    return out


def score(file, files=None):
    E = bench.load(young.DIR)
    born = E.o["born"].to_numpy()[E.a]
    some = {}
    for f in sorted(files or glob.glob(f"{folder()}/*.npz")):
        z, T = np.load(f), int(os.path.basename(f).split("_")[0])
        kid = (E.survey[z["at"]] == 2) & (E.age[z["at"]] >= young.AGES[0]) & (E.age[z["at"]] < young.AGES[1])
        if kid.any():
            some.setdefault(T, []).append((z["at"][kid], {w: {k: v[kid] for k, v in chances(z, w).items()} for w in WAYS}, {w: {k: v[kid] for k, v in amounts(z, w).items()} for w in WAYS}))
    out = {}
    for name, who in (("all", lambda at: np.ones(len(at), bool)), ("born 1985 or later", lambda at: born[at] >= young.NEW)):
        got = {T: {k: [np.concatenate([np.stack([at, E.Y[k][at], *(p[w][k] for w in WAYS)], 1)[who(at) & ~np.isnan(E.Y[k][at])] for at, p, _ in parts])] for k in (y["y"] for y in IDS.values())}
               for T, parts in some.items()}
        got = {T: {k: v[0] for k, v in d.items() if len(v[0]) >= 300} for T, d in got.items()}
        rounds = {T: {k: dict(n=len(v), happened=round(100 * v[:, 1].mean(), 1), **{w: dict(said=round(100 * v[:, 2 + j].mean(), 1), error=round(float(((v[:, 2 + j] - v[:, 1]) ** 2).mean()), 5))
                                                                                       for j, w in enumerate(WAYS)}) for k, v in d.items()} for T, d in got.items()}
        together = {k: np.concatenate([d[k] for d in got.values() if k in d]) for k in {k for d in got.values() for k in d}}
        against = {}
        for j, w in list(enumerate(WAYS))[1:]:
            c = compare([dict(name=k, fam=E.fam[v[:, 0].astype(int)], model=(v[:, 2 + j] - v[:, 1]) ** 2, base=(v[:, 2] - v[:, 1]) ** 2) for k, v in together.items()], draws=500)
            against[w] = dict(pooled=c["pooled"], outcomes=c["outcomes"])
        gap = {w: round(float(np.mean([abs(v[:, 2 + j].mean() - v[:, 1].mean()) for v in together.values()])) * 100, 2) for j, w in enumerate(WAYS)}
        out[name] = dict(rounds=rounds, against_last10=against, average_gap_by_outcome=gap, amounts=spans(E, some, who))
    json.dump(dict(about="Children of the NLSY79 women at 16 to 35. Written by lives/levels.py. Group figures only.", ways=WAYS, **out), open(file, "w"), indent=1)
    for name, r in out.items():
        print(f"== {name}: average gap by outcome", r["average_gap_by_outcome"])
        for w, c in r["against_last10"].items():
            print(f"  {w:7s} against last10 {c['pooled']['less_error_pct']:+.2f} ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f})", " ".join(f"{k} {v['less_error_pct']:+.1f}" for k, v in sorted(c["outcomes"].items())))
        for k, a in r["amounts"].items():
            print(f"  {k} (off by {'hours' if k == 'hours' else '%'}, in range):", " | ".join(f"{T} " + "/".join(f"{v[w]['off']:+.1f}" for w in WAYS) + " " + "/".join(f"{v[w]['inside_pct']:.0f}" for w in WAYS) for T, v in a["rounds"].items()),
                  "|| against last10", {w: after.line(v) for w, v in a["against_last10"].items()})
        for T, d in r["rounds"].items():
            print(" ", T, " | ".join(f"{k} {v['happened']:.0f}: " + "/".join(f"{v[w]['said']:.0f}" for w in WAYS) for k, v in sorted(d.items())))
    return out


def spans(E, some, who):
    """Pay, hours and income: how far off the forecasts were on average (hours a week; percent for money), how often the 80% range held, and the error
    against `last10`."""
    out = {}
    for i, y in AMOUNTS.items():
        k, rounds, rows = y["y"], {}, []
        for T, parts in some.items():
            have = [(at, a) for at, _, a in parts if i in a[WAYS[0]]]
            if not have:
                continue
            at = np.concatenate([h[0] for h in have])
            q = {w: np.concatenate([h[1][w][i] for h in have]) for w in WAYS}
            t = E.Y[k][at].astype(float)
            ok = who(at) & ~np.isnan(t)
            if ok.sum() < 300:
                continue
            rounds[T] = dict(n=int(ok.sum()), **{w: dict(off=round(float(np.mean(run_small.mean_of(q[w][ok]) - t[ok])) if k == "hours" else 100 * float(np.expm1(np.mean(run_small.mean_of(q[w][ok]) - t[ok]))), 1),
                                                         inside_pct=round(100 * float(held(t[ok], q[w][ok, 1], q[w][ok, 9]).mean()), 1)) for w in WAYS})
            rows.append((E.fam[at][ok], {w: (run_small.mean_of(q[w][ok]) - t[ok]) ** 2 for w in WAYS}))
        if rows:
            fam = np.concatenate([r[0] for r in rows])
            err = {w: np.concatenate([r[1][w] for r in rows]) for w in WAYS}
            out[k] = dict(rounds=rounds, against_last10={w: compare([dict(name=k, fam=fam, model=err[w], base=err[WAYS[0]])], draws=500) for w in WAYS[1:]})
    return out


if __name__ == "__main__":
    keep(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "keep" else score(sys.argv[2], sys.argv[3:] or None)
