"""After the exam: the opponents and readings of PROTOCOL.md items 50 and 51, on the same rows the exam used.

    python -m lives.after all [jobs]            everything below, several parts side by side; finished parts are not redone
    python -m lives.after part <T> <name>       fit one opponent as of T on open people, forecast the exam people
    python -m lives.after report [file]         score them, print it, write the group figures to a file

wide      XGBoost with every input the large model's trees see, tuned with them: what the rules promised. Decides part (c).
rows      XGBoost with the short form, on the rows the page's model was fitted on. Decides part (c) for the page's model.
plain6    six fits like the exam's XGBoost, from different seeds, averaged
recent6   six fits with the inputs of `wide` and recent years counting more, averaged; with plain6 the stronger XGBoost

Our own forecasts are read from EXAM_DIR/out as the exam left them. Nothing of ours is fitted, chosen or changed.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time
import numpy as np
from . import bench, blend, exam, own, run_xgb
from .score import coverage

POOLED = [k for k in bench.OUTCOMES if k != "mood"]                # mood has too few people in the latest years
PAGE_ROWS = 120000                                                # the pairs with other gaps that run_small.py takes, against 80,000


def parts():
    """What decides comes first."""
    B, rest = exam.TESTS["B"][::-1], [T for T in exam.FITS[::-1] if T not in exam.TESTS["B"]]
    return ([(T, "wide") for T in B] + [(T, "rows") for T in B] + [(T, n) for n in ("recent6", "plain6") for T in B]
            + [(T, "wide") for T in rest] + [(T, "rows") for T in rest if T in exam.SCORED])


def fit(E, T, name):
    """The rows of the exam and one opponent's forecasts for them."""
    tr, te, n5, blocks = exam.rows(E, T)
    asked = exam.wanted(T, blocks)
    if name == "wide":
        F = run_xgb.wide(exam.only_these(E, sorted(set(asked) | set(bench.OUTCOMES if n5 else ()))))
        return te, n5, run_xgb.as_of(F, T, tr, te, keep=False, folder="xgbwide")
    if name == "rows":
        return te, n5, run_xgb.as_of(run_xgb.short_form(E), T, E.rows(T, extra=PAGE_ROWS)[0], te, keep=False, folder="xgbform")
    F = exam.only_these(E, POOLED)
    return te, n5, run_xgb.as_of(run_xgb.wide(F) if name == "recent6" else F, T, tr, te, keep=False, folder="xgb", seeds=6, recent=name == "recent6")


def part(T, name):
    f = f"{exam.DIR}/after/{T}_{name}.npz"
    if os.path.exists(f):
        return print("already there", T, name, flush=True)
    t0, E = time.time(), bench.load(exam.DIR)
    te, n5, m = fit(E, T, name)
    os.makedirs(f"{exam.DIR}/after", exist_ok=True)
    np.savez_compressed(f + ".tmp.npz", te=te, n5=n5, **{f"m|{k}": v for k, v in m.items()})
    os.replace(f + ".tmp.npz", f)
    print("done", T, name, len(m), "outcomes", f"{time.time() - t0:.0f}s", flush=True)


def everything(jobs=4, file=None):
    todo, run, bad = [p for p in parts() if not os.path.exists(f"{exam.DIR}/after/{p[0]}_{p[1]}.npz")], {}, []
    while todo or run:
        while todo and len(run) < jobs:
            T, n = todo.pop(0)
            run[subprocess.Popen([sys.executable, "-W", "ignore", "-m", "lives.after", "part", str(T), n], env={**os.environ, "OMP_NUM_THREADS": "1"})] = (T, n)
        for p in [p for p in run if p.poll() is not None]:
            what = run.pop(p)
            if p.returncode:
                bad.append(what)
                print("FAILED", *what, "code", p.returncode, flush=True)
        time.sleep(1)
    if bad:
        raise SystemExit(f"not finished, start again: {bad}")
    report(file)


def saved(*names):
    """The average of some opponents' forecasts, as a baseline for exam.table."""
    def look(T, te, k):
        got = []
        for n in names:
            z = np.load(f"{exam.DIR}/after/{T}_{n}.npz")
            if f"m|{k}" not in z.files:
                return None
            assert (z["te"][:len(te)] == te).all(), "the forecasts are about different rows"
            got.append(z[f"m|{k}"][:len(te)].astype(float))
        return np.mean(got, 0)
    return look


def with_odds(E, width=3., half=10.):
    """"Same as today" with odds, as known by T from open people: for yes/no, how often people of about that age with that answer had it
    about five years later; for amounts, a straight line in today's answer. Recent years count more."""
    def look(T, te, k):
        tr = np.where(~E.panel & E.five & (E.yb <= T) & ~np.isnan(E.Y[k]) & ~np.isnan(E.today[k]))[0]
        w0, age, now, y = .5 ** ((T - E.yb[tr]) / half), E.age[tr], E.today[k][tr].astype(float), E.Y[k][tr].astype(float)
        mine, t, out = np.round(E.age[te]), E.today[k][te].astype(float), np.full(len(te), np.nan)
        for a in np.unique(mine):
            w, r = w0 * np.exp(-.5 * ((age - a) / width) ** 2), mine == a
            if E.kinds[k] == "chance":
                for v in (0., 1.):
                    if (now == v).any():
                        out[r & (t == v)] = np.average(y[now == v], weights=w[now == v] + 1e-12)
            else:
                mx, my = np.average(now, weights=w), np.average(y, weights=w)
                out[r] = my + (w * (now - mx) * (y - my)).sum() / (w * (now - mx) ** 2).sum() * (t[r] - mx)
        return out
    return look


def unwidened(E, P):
    """The 80% ranges of tests B and C with the two widenings set by hand (blend.FRESH, blend.UNCHECKED) taken out where they were used."""
    c, hand, moved = [], (blend.FRESH, blend.UNCHECKED), []
    for T in exam.SCORED:
        z = np.load(f"{exam.DIR}/out/{T}.npz")
        n5, te = int(z["n5"]), z["te"]
        now = {}
        for n in exam.MEMBERS:
            v = np.load(f"{exam.DIR}/out/{T}_{n}.npz")
            now[n] = tuple({k.split("|")[1]: v[k].astype(float) for k in v.files if k.startswith(s)} for s in ("m|", "q|"))
        again = lambda: blend.blend(P, T, exam.MEMBERS, now, bench.YEARS, late=E.late[te], age=E.age[te])[1]
        q = again()
        assert all(np.allclose(q[k], z[f"range|{k}"], equal_nan=True) for k in q), "these are not the exam's ranges"
        blend.FRESH = blend.UNCHECKED = 1.
        try:
            bare = again()
        finally:
            blend.FRESH, blend.UNCHECKED = hand
        if any(not np.allclose(q[k], bare[k], equal_nan=True) for k in q):
            moved.append(T)
        for k, v in bare.items():
            if k not in bench.ALSO:
                y = E.Y[k][te[:n5]]
                ok = ~np.isnan(y) & ~np.isnan(v[:n5, 1])
                c.append((y[ok], v[:n5][ok, 1], v[:n5][ok, 9], E.age[te[:n5]][ok], E.pid[te[:n5]][ok]))
    return dict(years_changed=moved, by_age=coverage(*[np.concatenate([x[i] for x in c]) for i in range(5)]))


def readings(E):
    """Test A with people's percentages read for what such answers turned out to mean, and against the promised XGBoost."""
    import pandas as pd
    truth = pd.read_parquet(f"{exam.DIR}/truth.parquet")

    def more(T, q):
        z = np.load(f"{exam.DIR}/after/{T}_wide.npz")
        return {"wide": {k[2:]: z[k][q] for k in z.files if k.startswith("m|")}}
    d = exam.own_table(E, truth, more=more)
    d["meant"], d["known"] = own.meant(E, truth, d), own.meant(E, truth, d, earlier=2001)
    late, against = d[d.known.notna()], ("said", "leanless", "meant", "group", "wide")
    closer = lambda a, b: round(100 * float(((d[a] - d.real).abs() < (d[b] - d.real).abs() - 1e-9).mean()), 1)
    return dict(large=own.results(d, others=against), page=own.results(d, ours="small", others=against),
                large_known_in_time=own.results(late, others=("said", "known")), page_known_in_time=own.results(late, ours="small", others=("said", "known")),
                closer_pct={"large": closer("ours", "said"), "person against large": closer("said", "ours"), "page": closer("small", "said"), "person against page": closer("said", "small")},
                absolute_error={c: {e: round(float((g[c] - g.real).abs().mean()), 4) for e, g in d.groupby("event")} for c in ("said", "meant", "ours", "small")})


def report(file=None):
    E, P, B, C = bench.load(exam.DIR), bench.load(), exam.TESTS["B"], exam.TESTS["C"]
    large = {"exam": exam.table(E, B, "xgb"), "promised": exam.table(E, B, saved("wide")), "stronger": exam.table(E, B, saved("plain6", "recent6"))}
    page = {"exam": exam.table(E, B, "xgbform", pick="small"), "promised": exam.table(E, B, saved("rows"), pick="small")}
    met = {n: all(v[x]["pooled"]["passes"] for x in ("exam", "promised")) for n, v in (("large", large), ("page", page))}
    odds = with_odds(E)
    out = dict(about="Written by lives/after.py after the sealed exam (PROTOCOL.md, items 50 and 51). Group figures only. less_error_pct: how much less error our "
                     "saved forecasts make than the opponent named. part_c_met is what items 40 and 50 decide; everything else is shown beside it.",
               part_c_met=met, large_latest=large, page_latest=page,
               large_earlier={"promised": exam.table(E, C, saved("wide"))}, large_all_years={"promised": exam.table(E, exam.SCORED, saved("wide"))},
               page_all_years={"promised": exam.table(E, exam.SCORED, saved("rows"), pick="small"), "promised_with_full_history": exam.table(E, exam.SCORED, saved("wide"), pick="small")},
               page_latest_full_history=exam.table(E, B, saved("wide"), pick="small"),
               today_with_odds={"large_latest": exam.table(E, B, odds), "large_all_years": exam.table(E, exam.SCORED, odds), "page_latest": exam.table(E, B, odds, pick="small")},
               own_forecasts=readings(E), ranges_without_hand_widening=unwidened(E, P))
    if file:
        json.dump(out, open(file, "w"), indent=1, default=float)
    show(out)
    return out


def show(out):
    line = lambda c: "not enough people" if c is None else f"{c['pooled']['less_error_pct']:+.2f}% less error ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f})"
    each = lambda c: ", ".join(f"{k} {x['less_error_pct']:+.1f}" for k, x in c["outcomes"].items())
    print("\n== Part (c), the latest years. MET" if out["part_c_met"]["large"] else "\n== Part (c), the latest years. NOT MET", "for the large model,", "MET" if out["part_c_met"]["page"] else "NOT MET", "for the page's model")
    for who in ("large", "page"):
        for n, c in out[f"{who}_latest"].items():
            print(f"  {who} against XGBoost ({n}):", line(c), "|", each(c))
    for n in ("large_earlier", "large_all_years", "page_all_years"):
        for x, c in out[n].items():
            print(f"  {n} against XGBoost ({x}):", line(c))
    print("  page_latest against the promised XGBoost with the full history:", line(out["page_latest_full_history"]))
    print("\n== Beside part (b): against \"same as today\" with odds")
    for n, c in out["today_with_odds"].items():
        print(f"  {n}:", line(c), "|", each(c))
    print("\n== Beside part (a): people's own forecasts")
    a = out["own_forecasts"]
    for n in ("large", "page", "large_known_in_time", "page_known_in_time"):
        for x, c in a[n].items():
            if isinstance(c, dict) and "pooled" in c:
                print(f"  {n} against {x}:", line(c), "|", each(c))
    print("  forecasts:", a["large"]["people"], "| of 2009 to 2011, read by the 2001 record:", a["large_known_in_time"]["people"])
    print("  closer in % of forecasts:", a["closer_pct"], "| mean absolute error:", a["absolute_error"])
    r = out["ranges_without_hand_widening"]
    print("\n== Beside part (d): ranges without the two widenings, changed in", r["years_changed"], {k: v["inside_pct"] for k, v in r["by_age"].items()})


if __name__ == "__main__":
    step, *more = sys.argv[1:]
    if step == "all":
        everything(int(more[0]) if more else 4, more[1] if len(more) > 1 else None)
    elif step == "part":
        part(int(more[0]), more[1])
    else:
        report(more[0] if more else None)
