"""Which children have a mother in the nationally representative part of the NLSY79, sealed ones included. Reads two columns of the raw file; the list stays in the exam folder."""
from paths import *; import sys, os, zipfile, numpy as np, pandas as pd
from lives import nlsy79
O, X = OPEN + "/", EXAM2 + "/"; t = nlsy79.table(pd.read_csv(O + "want79.csv", dtype=str)); r = t.rnum[(t.role == "cross") & (t.year == 1979)].iloc[0]; w = {}
with zipfile.ZipFile(RAW + "/nlsy79_all_1979-2022.zip") as z, z.open("nlsy79_all_1979-2022.csv") as h:
    names = h.readline().decode().replace('"', "").strip().split(","); i, j = names.index("R0000100"), names.index(r); last = max(i, j) + 1; rest = b""
    for block in iter(lambda: h.read(1 << 23), b""):
        *whole, rest = (rest + block).split(b"\n")
        for l in whole: c = l.split(b",", last); w[int(c[i])] = float(c[j])
    if rest.strip(): c = rest.split(b",", last); w[int(c[i])] = float(c[j])
open_ = pd.read_parquet(O + "nlsy79_open.parquet", columns=["R0000100", r]).set_index("R0000100")[r]; assert len(w) == 12686 and all(w[p] == v for p, v in open_.items()), "not the column of the open file"
pid = np.unique(np.load(X + "id.npz")["pid"]); pid = pid[pid >= 2_000_000]; rep = np.array([w[(p - 2_000_000) // 100] > 0 for p in pid.tolist()]); os.umask(0o077); np.savez(X + "representative.npz", pid=pid, rep=rep); s = np.isin(pid, np.load(X + "sealed_people.npy")); print("children", len(pid), "| representative part:", int((rep & s).sum()), "sealed,", int((rep & ~s).sum()), "open | over-sampled part:", int((~rep & s).sum()), "sealed,", int((~rep & ~s).sum()), "open")
