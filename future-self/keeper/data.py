"""Reads the exam folder. Written from the file layout and PROTOCOL.md; imports nothing from the project."""
import json
from paths import EXAM
import numpy as np
import pandas as pd

D = EXAM + "/"
POOLED = ["work", "moreschool", "student", "married", "partner", "newchild", "owner", "poorhealth", "pay", "earnings", "income", "hoursyear", "health", "mood", "jobsat"]
YESNO = POOLED[:8]
B, C = [2013, 2015, 2017], [1984, 1989, 1994, 1998, 2004, 2008]
AGES = [("15-24", 0, 25), ("25-34", 25, 35), ("35-44", 35, 45), ("45-54", 45, 55), ("55+", 55, 200)]

ident = {k: v for k, v in np.load(D + "id.npz").items()}
pid, fam, year, age = (ident[k] for k in ("pid", "fam", "year", "age"))
cols = {c: i for i, c in enumerate(json.load(open(D + "meta.json"))["cols"])}
M = np.load(D + "m.npy", mmap_mode="r")
col = lambda c: np.asarray(M[cols[c]], float)
p = pd.read_parquet(D + "p.parquet")
a, b = p.a.to_numpy(), p.b.to_numpy()
Y = np.load(D + "y.npz")
sealed = set(np.load(D + "sealed_people.npy").tolist())
survey = (pid >= 1_000_000).astype(int)          # 0 = NLSY79, 1 = NLSY97
report = json.load(open(D + "report.json"))
_z = {}


def saved(T):
    if T not in _z:
        z = np.load(D + f"out/{T}.npz")
        _z[T] = {k: z[k] for k in z.files}
    return _z[T]
