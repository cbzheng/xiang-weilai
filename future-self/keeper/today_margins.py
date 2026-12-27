"""Why lives/open_today.py stops when a share moved by more than 5 points between two Marches, or a panel stands more than 15 from the others (read_rightly):
how much the shares the third exam needs moved in the open years, 2014 to 2024, among people of 16 to 40, and how far the open panels of SIPP are apart.

    python keeper/today_margins.py            needs the open Marches and data/bench4 (docs/run-again.md, step 6). Prints group figures, writes nothing"""
import numpy as np, pandas as pd
import paths                                                               # noqa: F401  (where the project's code lies)
from lives import today

rows = {}
for y in range(2014, 2025):
    w = today.marches(y)
    w = w[(w.age >= 16) & (w.age < 41)]
    known, v = w.kids.notna(), w.weight.to_numpy(float)
    ask = dict(work=w.work, student=w.student, partner=w.partner, married=w.married, owner=w.owner, athome=w.athome, children=(w.kids > 0).where(known), small_children=((w.kids > 0) & (w.youngest < 5)).where(known),
               abroad=w.abroad, women=w.woman, under_26=w.age < 26)
    rows[y] = {"people they stand for": v.sum()}
    for k, x in ask.items():
        x = x.astype(float).to_numpy()
        ok = np.isfinite(x)
        rows[y][k], rows[y][f"{k}, blank"] = 100 * np.average(x[ok], weights=v[ok]), 100 * v[~ok].sum() / v.sum()
t = pd.DataFrame(rows).T
size, blank = t.pop("people they stand for"), [c for c in t if c.endswith("blank")]
for years in (1, 2):
    move = t.diff(years).abs().max()
    print(f"largest move in {years} year(s), points: shares {move.drop(blank).max():.1f} ({move.drop(blank).idxmax()}), the others up to {move.drop(blank).drop('work').max():.1f}; blanks {move[blank].max():.1f}; "
          f"people they stand for {100 * (size / size.shift(years) - 1).abs().max():.1f}%")
C = today.now()
q = C.judged & (C.age >= today.AGES[0]) & (C.age < today.AGES[1])
apart = {}
for k in today.TEN + today.ALSO:
    for n, v in (("first", C.today[k]), ("fourth", C.Y[k])):
        x = [float(np.nanmean(v[q & (C.ya == p)])) for p in np.unique(C.ya[q])]
        apart[f"{k}, {n} interview"] = (max(x) - min(x)) * (100 if C.kinds[k] == "chance" else 1)
yesno = {k: v for k, v in apart.items() if C.kinds[k.split(",")[0]] == "chance"}
print("open panels of SIPP apart by up to", round(max(yesno.values()), 1), "points", max(yesno, key=yesno.get), "| pay and income in logs", {k: round(v, 2) for k, v in apart.items() if k.startswith(("pay", "income"))}, "| hours", {k: round(v, 1) for k, v in apart.items() if k.startswith("hours")})
