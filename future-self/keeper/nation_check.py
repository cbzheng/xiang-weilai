"""Writes exam2/nation_sealed.parquet (keeper) and checks data/open/nation.parquet against the raw file, person by person. Counts only."""
from paths import *; import os, zipfile, numpy as np, pandas as pd
O, X = OPEN + "/", EXAM2 + "/"; n = pd.read_parquet(O + "nation.parquet"); print("nation.parquet:", list(n.columns), {c: str(t) for c, t in n.dtypes.items()}, len(n), "people, each once:", n.pid.is_unique)
def two(zipname, want):
    out = {}
    with zipfile.ZipFile(RAW + "/" + zipname) as z, z.open(next(f for f in z.namelist() if f.endswith(".csv"))) as h:
        names = h.readline().decode().replace('"', "").strip().split(","); at = [names.index(c) for c in want]; last = max(at) + 1; rest = b""
        for block in iter(lambda: h.read(1 << 23), b""):
            *whole, rest = (rest + block).split(b"\n")
            for l in whole: c = l.split(b",", last); out[int(c[at[0]])] = [float(c[i]) for i in at[1:]]
        if rest.strip(): c = rest.split(b",", last); out[int(c[at[0]])] = [float(c[i]) for i in at[1:]]
    return out
for no, r in (("79", ["R0216100", "R0216101"]), ("97", ["R1236101", "R1235800"])): b = pd.read_parquet(O + f"cdb{no}.parquet", columns=["rnum", "qname", "year", "title"]).set_index("rnum"); [print("  ", c, b.qname[c], b.year[c], b.title[c][:80]) for c in r]
w79, w97 = two("nlsy79_all_1979-2022.zip", ["R0000100", "R0216100", "R0216101"]), two("nlsy97_all_1997-2023.zip", ["R0000100", "R1236101", "R1235800"])
kid = lambda p: (p - 2_000_000) // 100; s = np.minimum(n.pid // 1_000_000, 2).to_numpy(); own_w = np.array([max(w79[p][0], 0) if k == 0 else max(w97[p - 1_000_000][0], 0) if k == 1 else max(w79[kid(p)][0], 0) for p, k in zip(n.pid, s)]); own_r = np.array([w79[p][1] > 0 if k == 0 else w97[p - 1_000_000][1] == 1 if k == 1 else w79[kid(p)][1] > 0 for p, k in zip(n.pid, s)])
for k in (0, 1, 2): own_w[s == k] /= own_w[s == k].mean()
print("weights equal my own reading of the raw file for everyone:", bool(np.allclose(own_w, n.weight)), "| part equal:", bool((own_r == n.rep).all()))
sealed = np.load(X + "sealed_people.npy"); print("sealed people in it:", int(n.pid.isin(sealed).sum())); lists = {0: set(pd.read_parquet(O + "nlsy79_people.parquet").pid), 1: set(pd.read_parquet(O + "nlsy97_people.parquet").pid + 1_000_000), 2: set(pd.read_parquet(O + "nlsya_people.parquet").pid + 2_000_000)}; print("exactly the open people of the three surveys:", all(set(n.pid[s == k]) == lists[k] for k in lists), {k: len(v) for k, v in lists.items()})
kids = np.sort(sealed[sealed >= 2_000_000]); os.umask(0o077); t = pd.DataFrame(dict(pid=kids, rep=[w79[kid(p)][1] > 0 for p in kids.tolist()])); t.to_parquet(X + "nation_sealed.parquet", index=False); g = np.load(X + "representative.npz"); both = pd.Series(g["rep"], g["pid"]); q = t.pid.isin(both.index)
print("nation_sealed.parquet:", len(t), "sealed children,", int(t.rep.sum()), "representative | same as in representative.npz (young_sample.py):", bool((both[t.pid[q]].to_numpy() == t.rep[q].to_numpy()).all()), "| none of them in the open list:", not t.pid.isin(n.pid).any()); print("open children, part as in representative.npz:", bool((n.set_index("pid").rep.reindex([p for p in g["pid"] if p not in set(kids)]).to_numpy() == g["rep"][~np.isin(g["pid"], kids)]).all()))
