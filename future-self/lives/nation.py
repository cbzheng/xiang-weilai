"""For whom the odds should be right on average: the country's mix, not the survey's (PROTOCOL.md, item 72).

The three surveys took in more Black, Hispanic and poor families than the country has, on purpose. A model fitted on everyone alike gives odds that are
right for that mix. Each survey says how many people in the country a participant stands for. Here that number is taken from the first round (for the
children from their mother's), so nothing has to be known about anyone's race.

    python -m lives.nation                     writes nation.parquet beside the open files: person, weight, whether in the representative part

weights(B) gives both for every pair of interviews of a bench. Sealed people have no weight here; whether they belong to the representative part comes
from nation_sealed.parquet in the exam's folder, which the keeper writes, and is used for scoring alone.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from . import own

OPEN = f"{os.environ.get('LIFE_DATA', '/home/user/lifework/data')}/open"


def table(folder=OPEN) -> pd.DataFrame:
    read = lambda f, c: pd.read_parquet(f"{folder}/{f}_open.parquet", columns=c)
    old, young, kids = read("nlsy79", ["R0000100", "R0216100", "R0216101"]), read("nlsy97", ["R0000100", "R1236101", "R1235800"]), read("nlsya", ["C0000100", "C0000200"])
    old = pd.DataFrame(dict(pid=old.R0000100, weight=old.R0216100.clip(lower=0).astype(float), rep=old.R0216101 > 0))
    m = old.set_index("pid")
    kids = pd.DataFrame(dict(pid=kids.C0000100 + 2_000_000, weight=kids.C0000200.map(m.weight), rep=kids.C0000200.map(m.rep)))
    young = pd.DataFrame(dict(pid=young.R0000100 + 1_000_000, weight=young.R1236101.clip(lower=0).astype(float), rep=young.R1235800 == 1))
    out = pd.concat([old, young, kids], ignore_index=True).dropna()
    out["weight"] /= out.groupby(own.survey_of(out.pid.to_numpy())).weight.transform("mean")              # on average 1 in each survey
    return out.astype({"pid": int, "weight": float, "rep": bool})


def weights(B):
    """Per pair of interviews: the weight (NaN for the sealed) and whether the person is in the representative part (NaN if not known)."""
    t = pd.read_parquet(f"{OPEN}/nation.parquet").set_index("pid")
    rep = t.rep.astype(float)
    if os.path.exists(f"{B.keep}/nation_sealed.parquet"):
        s = pd.read_parquet(f"{B.keep}/nation_sealed.parquet").set_index("pid").rep.astype(float)
        rep = pd.concat([rep, s[~s.index.isin(rep.index)]])
    who, back = np.unique(B.pid, return_inverse=True)
    return t.weight.reindex(who).to_numpy()[back], rep.reindex(who).to_numpy()[back]


if __name__ == "__main__":
    t = table()
    t.to_parquet(f"{OPEN}/nation.parquet", index=False)
    s = own.survey_of(t.pid.to_numpy())
    print("people", len(t), {int(k): dict(people=int((s == k).sum()), representative=round(float(t.rep[s == k].mean()), 2), weight_of_the_rest=round(float(t.weight[(s == k) & ~t.rep].mean()), 2),
                                          no_weight=int((t.weight[s == k] <= 0).sum()), worth_pct=round(100 * float(t.weight[s == k].sum() ** 2 / (t.weight[s == k] ** 2).sum() / (s == k).sum()))) for k in (0, 1, 2)})
