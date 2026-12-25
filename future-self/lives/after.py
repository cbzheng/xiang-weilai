"""After the exam: the opponents and readings of PROTOCOL.md items 50 and 51, on the same rows the exam used.

    python -m lives.after first <file> [jobs]   the six parts that settle part (c), several side by side, and the verdict
    python -m lives.after all <file> [jobs]     every part, then the full report; finished parts are not redone
    python -m lives.after part <T> <name>       fit one opponent as of T on open people, forecast the exam people
    python -m lives.after decide <file>         the verdict alone, from finished parts
    python -m lives.after report <file>         the full report alone; the file gets group figures only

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


def whole(T, name, m, asked):
    """An outcome without settings is left out without a word. Here it stops the run: whatever the exam's XGBoost forecast must be there."""
    z = np.load(f"{exam.DIR}/out/{T}_{'xgbform' if name == 'rows' else 'xgb'}.npz")
    had = {k[2:] for k in z.files if k.startswith("m|")} & set([*bench.OUTCOMES, *asked] if name == "wide" else POOLED)
    assert had <= set(m), f"no forecasts for {sorted(had - set(m))}"
    return m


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
    whole(T, name, m, exam.wanted(T, exam.rows(E, T)[3]))
    os.makedirs(f"{exam.DIR}/after", exist_ok=True)
    np.savez_compressed(f + ".tmp.npz", te=te, n5=n5, **{f"m|{k}": v for k, v in m.items()})
    os.replace(f + ".tmp.npz", f)
    print("done", T, name, len(m), "outcomes", f"{time.time() - t0:.0f}s", flush=True)


def run(ps, jobs=4):
    """These parts, a few side by side; finished ones are not redone. A part that fails is reported and can be started again on its own."""
    todo, now, bad = [p for p in ps if not os.path.exists(f"{exam.DIR}/after/{p[0]}_{p[1]}.npz")], {}, []
    while todo or now:
        while todo and len(now) < jobs:
            T, n = todo.pop(0)
            now[subprocess.Popen([sys.executable, "-W", "ignore", "-m", "lives.after", "part", str(T), n], env={**os.environ, "OMP_NUM_THREADS": "1"})] = (T, n)
        for p in [p for p in now if p.poll() is not None]:
            what = now.pop(p)
            if p.returncode:
                bad.append(what)
                print("FAILED", *what, "code", p.returncode, flush=True)
        time.sleep(1)
    if bad:
        raise SystemExit(f"not finished, start again: {bad}")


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
        tr = np.where(~E.panel & np.isin(E.survey, E.fit_on) & E.five & (E.yb <= T) & ~np.isnan(E.Y[k]) & ~np.isnan(E.today[k]))[0]
        if len(tr) < 1000:                                         # nothing known yet about how such answers last
            return None
        w0, age, now, y = .5 ** ((T - E.yb[tr]) / half), E.age[tr], E.today[k][tr].astype(float), E.Y[k][tr].astype(float)
        mine, t, out = np.round(E.age[te]), E.today[k][te].astype(float), np.full(len(te), np.nan)
        for a in np.unique(mine):
            w, r = w0 * np.exp(-.5 * ((age - a) / width) ** 2) + 1e-12, mine == a
            if E.kinds[k] == "chance":
                for v in (0., 1.):
                    if (now == v).any():
                        out[r & (t == v)] = np.average(y[now == v], weights=w[now == v])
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
        again = lambda: blend.blend(P, T, exam.MEMBERS, now, bench.YEARS, late=E.survey[te], age=E.age[te])[1]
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


def absolute(E, years):
    """Mean absolute error of the page's model beside the squared one, with its promised XGBoost and "same as today", on the same people."""
    got, xgb = {}, saved("rows")
    for T in years:
        z = np.load(f"{exam.DIR}/out/{T}.npz")
        te = z["te"][:int(z["n5"])]
        for k in bench.OUTCOMES:
            x = xgb(T, te, k) if f"small|{k}" in z.files else None
            if x is not None:
                y, m, t = E.Y[k][te], z[f"small|{k}"][:len(te)], E.today[k][te]
                q = ~np.isnan(y + m + x + t)
                got.setdefault(k, []).append(np.abs(np.stack([m[q], x[q], t[q]], 1) - y[q][:, None]))
    return {k: dict(zip(("page", "xgb", "today"), np.concatenate(v).mean(0).round(4).tolist())) for k, v in got.items() if sum(map(len, v)) >= 300}


def lost(E, truth):
    """Of the forecasts people made of their own lives, the share whose outcome 60 months later is not on record: by event, sex and age.
    As in the test, the answers of 2009 to 2011 count as one."""
    import pandas as pd
    t, woman, out = truth.set_index(["pid", "year"]), E.o["woman"].to_numpy(), []
    for ev, (_, col, years) in own.EVENTS.items():
        said = E.o[col + "_now"].to_numpy(float)
        for T in years:
            te = E.asked(T, 1.)
            te = te[~np.isnan(said[E.a[te]])]
            real = t[ev].reindex(pd.MultiIndex.from_arrays([E.pid[te], np.full(len(te), T)])).to_numpy(float)
            out.append(pd.DataFrame(dict(event=ev, round=2009 if T in (2010, 2011) else T, pid=E.pid[te], age=E.age[te], woman=woman[E.a[te]], lost=np.isnan(real))))
    d = pd.concat(out).groupby(["event", "round", "pid"]).agg(lost=("lost", "all"), age=("age", "min"), woman=("woman", "first")).reset_index()
    share = lambda g: dict(forecasts=int(len(g)), people=int(g.pid.nunique()), no_outcome_pct=round(100 * float(g.lost.mean()), 1))
    return {"all": share(d), **{e: share(g) for e, g in d.groupby("event")}, "women": share(d[d.woman == 1]), "men": share(d[d.woman == 0]),
            **{f"age {n}": share(d[(d.age >= a) & (d.age < b)]) for a, b, n in ((0, 20, "15-19"), (20, 25, "20-24"), (25, 30, "25-29"), (30, 99, "30-36"))}}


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
    closer = lambda a, b: round(100 * float(((d[a] - d.real).abs() < (d[b] - d.real).abs() - 1e-9)[d[a].notna() & d[b].notna()].mean()), 1)
    return dict(no_outcome=lost(E, truth), large=own.results(d, others=against), page=own.results(d, ours="small", others=against),
                large_known_in_time=own.results(late, others=("said", "known")), page_known_in_time=own.results(late, ours="small", others=("said", "known")),
                closer_pct={"large": closer("ours", "said"), "person against large": closer("said", "ours"), "page": closer("small", "said"), "person against page": closer("said", "small")},
                absolute_error={c: {e: round(float((g[c] - g.real).abs().mean()), 4) for e, g in d.groupby("event") if g[c].notna().any()} for c in ("said", "meant", "ours", "small")})


def part_c(E):
    """Met if a model makes less error in the latest years than the exam's XGBoost and than the promised one, each clear of zero."""
    B = exam.TESTS["B"]
    large = {"exam": exam.table(E, B, "xgb"), "promised": exam.table(E, B, saved("wide"))}
    page = {"exam": exam.table(E, B, "xgbform", pick="small"), "promised": exam.table(E, B, saved("rows"), pick="small")}
    for v in (large, page):
        assert set(v["promised"]["outcomes"]) == set(v["exam"]["outcomes"]), "the opponents were not asked about the same outcomes"
    return {n: all(c["pooled"]["passes"] for c in v.values()) for n, v in (("large", large), ("page", page))}, large, page


def decide(file=None):
    met, large, page = part_c(bench.load(exam.DIR))
    out = dict(part_c_met=met, large_latest=large, page_latest=page)
    if file:
        json.dump(out, open(file, "w"), indent=1, default=float)
    show_c(out)


def report(file=None):
    E, P, B, C = bench.load(exam.DIR), bench.load(), exam.TESTS["B"], exam.TESTS["C"]
    met, large, page = part_c(E)
    large["stronger"], odds = exam.table(E, B, saved("plain6", "recent6")), with_odds(E)
    out = dict(about="Written by lives/after.py after the sealed exam (PROTOCOL.md, items 50 and 51). Group figures only. less_error_pct: how much less error our "
                     "saved forecasts make than the opponent named. part_c_met is what items 40 and 50 decide; everything else is shown beside it.",
               part_c_met=met, large_latest=large, page_latest=page,
               large_earlier={"promised": exam.table(E, C, saved("wide"))}, large_all_years={"promised": exam.table(E, exam.SCORED, saved("wide"))},
               page_all_years={"promised": exam.table(E, exam.SCORED, saved("rows"), pick="small"), "promised_with_full_history": exam.table(E, exam.SCORED, saved("wide"), pick="small")},
               page_latest_full_history=exam.table(E, B, saved("wide"), pick="small"),
               earlier_by_survey={f"{who} against {b}, {n}": exam.table(E, C, base, survey=s, pick=pick) for who, pick, promised in (("large", "ours", "wide"), ("page", "small", "rows"))
                                  for b, base in (("today", "today"), ("promised", saved(promised))) for s, n in ((0., "nlsy79"), (1., "nlsy97"))},
               page_absolute_error={"B": absolute(E, B), "C": absolute(E, C)},
               today_with_odds={"large_latest": exam.table(E, B, odds), "large_all_years": exam.table(E, exam.SCORED, odds), "page_latest": exam.table(E, B, odds, pick="small")},
               own_forecasts=readings(E), ranges_without_hand_widening=unwidened(E, P))
    if file:
        json.dump(out, open(file, "w"), indent=1, default=float)
    show(out)
    return out


def line(c):
    return "not enough people" if c is None else f"{c['pooled']['less_error_pct']:+.2f}% less error ({c['pooled']['from']:+.2f} to {c['pooled']['to']:+.2f})"


def each(c):
    return ", ".join(f"{k} {x['less_error_pct']:+.1f}" for k, x in c["outcomes"].items())


def show_c(out):
    said = {n: "MET" if v else "NOT MET" for n, v in out["part_c_met"].items()}
    print(f"\n== Part (c), the latest years. Large model: {said['large']}. Page's model: {said['page']}.")
    for who in ("large", "page"):
        for n, c in out[f"{who}_latest"].items():
            print(f"  {who} against XGBoost ({n}):", line(c), "|", each(c), flush=True)


def show(out):
    show_c(out)
    for n in ("large_earlier", "large_all_years", "page_all_years"):
        for x, c in out[n].items():
            print(f"  {n} against XGBoost ({x}):", line(c))
    print("  page_latest against the promised XGBoost with the full history:", line(out["page_latest_full_history"]))
    for n, c in out["earlier_by_survey"].items():
        print(f"  earlier years, {n}:", line(c))
    for t, v in out["page_absolute_error"].items():
        print(f"  {t}: mean absolute error, page's model / its XGBoost / same as today:", ", ".join(f"{k} {x['page']:.3g}/{x['xgb']:.3g}/{x['today']:.3g}" for k, x in v.items()))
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
    print("  no outcome on record, %:", {k: v["no_outcome_pct"] for k, v in a["no_outcome"].items()})
    print("  closer in % of forecasts:", a["closer_pct"], "| mean absolute error:", a["absolute_error"])
    r = out["ranges_without_hand_widening"]
    print("\n== Beside part (d): ranges without the two widenings, changed in", r["years_changed"], {k: float(v["inside_pct"]) for k, v in r["by_age"].items()})


if __name__ == "__main__":
    step, *more = sys.argv[1:]
    if step == "part":
        part(int(more[0]), more[1])
    else:
        if step in ("first", "all"):
            run(parts()[:6] if step == "first" else parts(), int(more[1]) if len(more) > 1 else 4)
        (decide if step in ("first", "decide") else report)(more[0])
