"""NLSY79 pay, work and schooling, from the extract published with the R package `yowie` (1979-2018).

Reads only the open part written by the keeper (people not sealed, interviews up to the cut year).
What this source can and cannot say:
  weeks   weeks worked since the last interview / weeks between the interviews
  work    1 when weeks is at least a half. The extract does not hold employment status on the interview day.
  pay     hourly pay in the main job (job 1, else the next one reported), in 2024 dollars; $2 to $500, else missing
          Weekly hours are left out: in 1983-1993 they are missing for nearly everyone's main job.
  school  highest grade completed
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .panel import to_2024, check


def load(folder: str, names: str = "/home/user/lifework/yowie_vars.csv"):
    raw = pd.read_parquet(f"{folder}/yowie_open.parquet")
    who = pd.read_parquet(f"{folder}/yowie_people.parquet")
    met = pd.read_parquet(f"{folder}/yowie_interviews.parquet")
    q = pd.read_csv(names).set_index("qname").rnum
    raw = raw.set_index("R0000100")
    val = lambda n: raw[q[n]].astype(float).where(lambda v: v >= 0) if n in q and q[n] in raw else pd.Series(np.nan, raw.index)

    by, bm = val("Q1-3_A~Y_1979"), val("Q1-3_A~M_1979")
    people = pd.DataFrame({"pid": raw.index, "survey": "nlsy79", "woman": (raw[q["SAMPLE_SEX_1979"]] == 2).astype(float).to_numpy(),
                           "born": (1900 + by + (bm.fillna(6.5) - .5) / 12).to_numpy()})
    people = people.merge(who, on="pid", validate="1:1")

    # The interview-date file stops in 2010. The 2012 round ran from September 2012 to September 2013.
    met["when"] = met.when.fillna(met.year.map({2012: 2013.0}).fillna(met.year + .5))
    met = met.sort_values(["pid", "year"])
    rows = []
    for y in sorted(met.year.unique()):
        m = met[met.year == y].set_index("pid")
        ids = m.index.intersection(raw.index)
        d = pd.DataFrame({"pid": ids, "year": y, "when": m.loc[ids, "when"].to_numpy()}, index=ids)
        P = []
        for j in range(1, 6):
            p = pd.Series(to_2024(val(f"HRP{j}_{y}")[ids] / 100, np.full(len(ids), y)), ids)
            P.append(p.where((p >= 2) & (p <= 500)))
        d["pay"] = pd.concat(P, axis=1).bfill(axis=1).iloc[:, 0]
        d["wk"] = val(f"WKSWK-SLI_{y}")[ids] if f"WKSWK-SLI_{y}" in q else np.nan
        g = val(f"HGC_{y}")[ids].fillna(val(f"Q3-4_{y}")[ids])      # HGCREV was corrected with hindsight in 1993-94
        d["school"] = g.where(g <= 20)
        rows.append(d)
    w = pd.concat(rows, ignore_index=True).sort_values(["pid", "year"]).reset_index(drop=True)
    w = w.merge(people[["pid", "born"]], on="pid")
    w["age"] = w.when - w.born
    gap = w.groupby("pid").when.diff().fillna(w.when - 1978.0).clip(.4, 40)      # the 1979 round counts from 1 January 1978
    w["weeks"] = (w.wk / (gap * 52.18)).clip(0, 1)
    w["work"] = (w.weeks >= .5).astype(float).where(w.weeks.notna())
    w["pay"] = w.pay.where(w.wk != 0)
    w["school"] = w.groupby("pid").school.transform(lambda s: s.cummax())
    w = w.drop(columns=["wk", "born"])
    w = w[(w.age > 13) & (w.age < 70)]
    check(people, w)
    return people, w
