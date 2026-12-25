"""Opens the sealed files, once, on the day of the exam. Run by the keeper on a frozen commit; rehearsed with a throwaway key.

    SEAL_KEY=... python -m lives.open_exam [--open DIR] [--locked DIR] [--exam DIR] [--manifest FILE] [--practice DIR]

1. With the files still locked, runs the loaders on the open files alone and stops unless that gives the practice bench exactly.
   Pay ranks of occupations are worked out here, from open people.
2. Unlocks. Puts the sealed people (all their rounds) beside the open people (rounds up to the cut and nothing later) and runs
   the same loaders on that.
3. Fills the exam folder (EXAM_DIR), which exam.py reads:
     id.npz m.npy p.parquet y.npz meta.json    the rows, made by bench.build
     sealed_people.npy                         who is examined, numbered as in load.both()
     truth.parquet                             what was so 60 months after each interview, made by own.truth()
4. Checks the result.

What a round after the cut says about an open person is dropped unread. Readable sealed data exists in the exam folder and
nowhere else; the joined files in it are deleted at the end. Only numbers of people are printed. An error is written to the exam
folder, because its text could hold someone's answer.
"""
from __future__ import annotations
import argparse
import contextlib
import ctypes
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from . import bench, nlsy79, nlsy97, own, pairs, seal as S
from .load import both

SURVEYS = ("nlsy79", "nlsy97")              # in the order of load.both(): the second one's person numbers start at a million
MILLION = 1_000_000
PID = "R0000100"
NOT_MET = -5                                # the survey's own code for a round in which someone was not interviewed
FEW = 300                                   # PROTOCOL.md, item 10
say = lambda *a: print(*a, flush=True)


# ---- before anything is opened ----

def options(argv=None):
    p = argparse.ArgumentParser(prog="python -m lives.open_exam")
    p.add_argument("--open", default=f"{bench.HOME}/open", help="the open files")
    p.add_argument("--locked", default=str(S.WORK / "sealed"), help="the locked files")
    p.add_argument("--exam", default=os.environ.get("EXAM_DIR", "/home/user/lifework/exam"), help="the exam folder; must be empty")
    p.add_argument("--manifest", default=str(S.MANIFEST), help="what was sealed; any other file than the published one makes this a rehearsal")
    p.add_argument("--practice", default=bench.KEEP, help="the practice bench that open people's rows must equal; '' for none")
    a = p.parse_args(argv)
    a.open, a.locked, a.exam = (os.path.abspath(f) for f in (a.open, a.locked, a.exam))
    return a


def ready(a) -> tuple[bytes, dict]:
    """The key and the manifest, once the key, the code, the folders and the files are found in order."""
    key = S.read_key()
    os.environ.pop("SEAL_KEY")                                       # nothing started from here needs it
    book, real = json.loads(Path(a.manifest).read_text()), Path(a.manifest).resolve() == S.MANIFEST.resolve()
    S.must(S.sha256(key) == book["key_sha256"], "this is not the key of the manifest")
    here, exam = Path(__file__).resolve().parent, Path(a.exam).resolve()
    git = lambda *c: subprocess.run(["git", "-C", str(here), *c], capture_output=True, text=True).stdout.strip()
    changed = git("status", "--porcelain", "--", ".")
    say("code", git("rev-parse", "HEAD")[:12] or "unknown", "with changes" if changed else "as committed", "" if real else "(rehearsal)")
    S.must(not (real and changed), "the code is not frozen: lives/ has changes that are not committed")
    S.must(Path(git("rev-parse", "--show-toplevel") or here.parent) not in (exam, *exam.parents), "the exam folder is inside the repository")
    S.must(not exam.exists() or not any(exam.iterdir()), f"{exam} is not empty: the sealed files are opened once")
    S.must(not a.practice or Path(f"{a.practice}/meta.json").exists(), f"no practice bench in {a.practice}")
    for n in SURVEYS:
        for f in (Path(a.open) / f"{n}_open.parquet", Path(a.locked) / f"{n}_sealed.enc"):
            S.must(S.sha256(f.read_bytes()) == book["datasets"][n]["sha256"][f.name], f"{f.name} is not the file in the manifest")
    return key, book


def give_back() -> None:
    """Hand memory that is no longer used back to the machine at once: other jobs may be running."""
    pa.default_memory_pool().release_unused()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


# ---- the sealed people beside the open ones ----

def small(v: np.ndarray) -> np.ndarray:
    """Whole numbers in four bytes, anything else as it is."""
    if not len(v) or (v.dtype.kind == "f" and not np.isfinite(v).all()) or np.abs(v).max() >= 2 ** 31:
        return v
    i = v.astype(np.int32)
    return i if (i == v).all() else v


def joined(n: str, a, key: bytes, entry: dict, folder: str) -> np.ndarray:
    """Write one table for everybody, in the shape of the open one. Returns the sealed people."""
    path = f"{a.open}/{n}_open.parquet"
    kept = S.unlock(Path(a.locked) / f"{n}_sealed.enc", key)
    del kept["late"]                                                 # later rounds of open people: dropped before anyone looks
    sealed, who, year = kept["sealed_people"], kept["people"].set_index("pid").fam, kept["columns"].set_index("rnum").year
    names, free = pq.read_schema(path).names, pq.read_table(path, columns=[PID, "fam"]).to_pandas()
    S.must(set(sealed[PID]) == set(who.index), "the list of sealed people and their answers differ")
    S.must(not set(free.fam) & set(who) and not set(free[PID]) & set(who.index), "a family or person is on both sides")
    S.must(all(S.family_is_sealed(n, f, key) for f in who.unique()) and not any(S.family_is_sealed(n, f, key) for f in free.fam.unique()), "the draw gives other families")
    for side, fam in (("sealed", who), ("open", free.fam)):
        S.must((fam.nunique(), len(fam)) == (entry["families"][side], entry["people"][side]), f"other numbers of {side} people than in the manifest")
    S.must(not (year.reindex(names) > entry["cut_year"]).any(), "the open file holds a column from after the cut")
    S.must(set(names) - {"fam"} <= set(sealed), "the locked file lacks columns of the open one")

    every, order = names + [c for c in sealed if c not in names], np.argsort(np.r_[free[PID], sealed[PID]], kind="stable")
    sealed, cols = sealed.assign(fam=sealed[PID].map(who)), []
    for i in range(0, len(every), 400):                              # in blocks, to spare memory
        block = every[i:i + 400]
        part = pq.read_table(path, columns=[c for c in block if c in names])
        for c in block:                                              # a round or record that is not open reads as: this person was not met
            v = part[c].to_numpy() if c in names else np.full(len(free), NOT_MET)
            cols.append(pa.array(small(np.concatenate([v, sealed[c].to_numpy()])[order])))
    pq.write_table(pa.table(cols, names=every), f"{folder}/{n}_open.parquet")
    say(f"{n}: {len(free)} open people in {free.fam.nunique()} families, rounds up to {entry['cut_year']}; {len(who)} sealed in {who.nunique()}, all rounds; {len(every)} columns")
    return who.index.to_numpy()


# ---- the rows ----

def lean(people: pd.DataFrame, waves: pd.DataFrame, extra=(), blocks: int = 8) -> pd.DataFrame:
    """pairs.origins, worked out for an eighth of the people at a time and kept in the four bytes that bench.build writes anyway.
    Nothing in it looks from one person to another, so the rows are the same; it takes a third of the memory."""
    at, names, exact = np.sort(waves.pid.to_numpy()), None, {}
    for b in range(blocks):
        o = pairs.origins(people[people.pid % blocks == b], waves[waves.pid % blocks == b], extra)
        if names is None:
            names, wide = list(o), np.empty((o.shape[1], len(at)), np.float32)
            exact = {c: np.empty(len(at), o[c].dtype) for c in ("pid", "fam", "year", "when", "age", "born")}
        if list(o) != names:                                         # so few people that a question went unanswered in a block
            return pairs.origins(people, waves, extra)
        i = np.flatnonzero(at % blocks == b)
        for j, c in enumerate(names):
            wide[j, i] = o[c].to_numpy(np.float32)
        for c, v in exact.items():
            v[i] = o[c].to_numpy()
    o = pd.DataFrame(wide.T, columns=names, copy=False)
    for c, v in exact.items():
        o[c] = v
    return o


def build(folder: str, keep: str, sealed: np.ndarray, practice: str) -> None:
    """From the survey files in `folder`: the rows by bench.build, the list of sealed people and the dated truth, in `keep`."""
    people, waves, extra = both(folder)
    give_back()
    o = lean(people, waves, extra)
    del waves
    give_back()
    usual, bench.origins = bench.origins, lambda *_, **__: o         # bench.build needs the interviews for nothing else
    bench.build(people, None, extra, keep=keep)
    bench.origins = usual
    del o
    give_back()
    np.save(f"{keep}/sealed_people.npy", np.sort(sealed))
    # An input that is the same for all open people, or that none of them has, can teach a model nothing: some questions were first
    # asked after the cut. The practice bench does not list those, so neither does the exam, and the order is that of practice.
    meta, mine = json.load(open(f"{keep}/meta.json")), ~np.isin(np.load(f"{keep}/id.npz")["pid"], sealed)
    m, at = np.load(f"{keep}/m.npy", mmap_mode="r"), {c: i for i, c in enumerate(meta["cols"])}
    varies = lambda v: len(v := v[~np.isnan(v)]) > 0 and v.min() < v.max()
    place = {c: i for i, c in enumerate(json.load(open(f"{practice}/meta.json"))["names"])} if practice else {}
    meta["names"] = sorted((c for c in meta["names"] if varies(np.asarray(m[at[c]])[mine])), key=lambda c: place.get(c, len(place)))
    json.dump(meta, open(f"{keep}/meta.json", "w"))
    own.truth(folder).to_parquet(f"{keep}/truth.parquet")


def same_as_practice(keep: str, practice: str) -> None:
    """Stop unless open people's rows, inputs, outcomes and truth are those of the practice bench, on which every setting was chosen."""
    E, P = bench.Bench(keep), bench.Bench(practice)
    pid = E.o["pid"].to_numpy()
    mine = ~np.isin(pid, np.load(f"{keep}/sealed_people.npy"))
    alike = lambda x, y: np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
    S.must(mine.sum() == len(P.o) and all(alike(E.o[c].to_numpy()[mine], P.o[c].to_numpy()) for c in ("pid", "fam", "year", "when", "age")), "open people have other interviews than in the practice bench")
    bad = [c for c in P.o._i if c not in E.o._i or not alike(np.asarray(E.o._m[E.o._i[c]])[mine], np.asarray(P.o._m[P.o._i[c]]))]
    bad += ["the list of inputs"] if E.names != P.names else []
    # bench.build lists all pairs and then the interviews with an own forecast, each in the order of the interviews
    row, q = np.cumsum(mine) - 1, mine[E.a]
    if q.sum() == len(P.a) and all(alike(x, y) for x, y in ((row[E.a[q]], P.a), (row[E.b[q]], P.b), (E.gap[q], P.gap), (E.five[q], P.five), (E.ask[q], P.ask))):
        bad += [f"outcome {k}" for k in P.kinds if k not in E.kinds or not alike(E.Y[k][q], P.Y[k]) or not alike(E.today[k][q], P.today[k])]
    else:
        bad += ["pairs"]
    t, u = (pd.read_parquet(f"{d}/truth.parquet").sort_values(["pid", "year"], ignore_index=True) for d in (keep, practice))
    bad += [] if t[t.pid.isin(set(pid[mine]))].reset_index(drop=True)[list(u)].equals(u) else ["truth.parquet"]
    S.must(not bad, f"open people's rows differ from the practice bench: {bad[:12]}")
    say("open people: every row, input, outcome and dated truth is the same as in the practice bench")


# ---- is it right? ----

def check(a, book: dict, sealed: np.ndarray) -> None:
    """Stop unless the exam folder holds what it should. Prints numbers of people."""
    E = bench.Bench(a.exam)
    pid, year, fam, late = (E.o[c].to_numpy() for c in ("pid", "year", "fam", "late"))
    shut, cut = np.isin(pid, sealed), {s: book["datasets"][n]["cut_year"] for s, n in enumerate(SURVEYS)}
    S.must(not set(fam[shut]) & set(fam[~shut]), "a sealed family is among the open ones")
    S.must(E.exam and (np.isin(E.pid, sealed) == E.panel).all(), "bench.Bench does not take the sealed people as the exam people")
    for s, n in enumerate(SURVEYS):
        S.must(not (year[(late == s) & ~shut] > cut[s]).any(), f"{n}: an open person's interview from after the cut")
        met = {int(y): r["of which sealed families"] for y, r in book["datasets"][n]["interviews"].items()}
        got = {y: int(((late == s) & shut & (year == y)).sum()) for y in met}
        S.must(max(met) > cut[s] and all(.99 * met[y] - 2 <= got[y] <= met[y] for y in met), f"{n}: sealed people lack interviews that the manifest counts")
        say(f"{n}: interviews of sealed people after the cut", {y: v for y, v in got.items() if y > cut[s]})
    known_outcomes(E, cut, a.exam)
    known_forecasts(E, a.exam)


def known_outcomes(E, cut: dict, folder: str) -> None:
    """How many sealed people have each outcome from after the cut, by the interview it is forecast from."""
    limit = np.where(E.late == 1, cut[1], cut[0])
    q = np.flatnonzero(E.panel & E.five & (E.ya <= limit) & (E.yb > limit))
    heads = [(s, y) for s in (0, 1) for y in np.unique(E.ya[q][E.late[q] == s])]
    say("\nsealed people whose outcome after the cut is known, by survey and interview forecast from\n" + " " * 12 + "".join(f"{SURVEYS[s][4:]}:{y}".rjust(9) for s, y in heads) + "      all")
    few, odd = [], []
    for k, kind in E.kinds.items():
        n = []
        for s, y in heads:
            i, before = q[(E.late[q] == s) & (E.ya[q] == y)], E.five & ~E.panel & (E.late == s) & (E.yb <= cut[s]) & (E.ya > y - 7)
            n.append(int((~np.isnan(E.Y[k][i])).sum()))
            now, then = ((E.Y[k] - E.today[k])[j] for j in (i, before))      # a question that is read wrongly makes everybody seem to change at once
            now, then = now[~np.isnan(now)], then[~np.isnan(then)]
            if min(len(now), len(then)) >= 50 and abs(now.mean() - then.mean()) > (.25 if kind == "chance" else .75 * np.nanstd(E.today[k][before])):
                odd.append((k, int(s), int(y)))
        say(f"{k:12s}" + "".join(f"{v:9d}" for v in n) + f"{sum(n):9d}" + ("   (not in the pooled score)" if k in bench.ALSO else ""))
        few += [k] if sum(n) < FEW and k not in bench.ALSO else []
    say(f"fewer than {FEW} people:", ", ".join(few) or "none")
    say("changed so much more than among open people before that the question may be read wrongly:", ", ".join(f"{k} {SURVEYS[s][4:]}:{y}" for k, s, y in odd) or "none")
    json.dump(odd, open(f"{folder}/flagged.json", "w"))              # exam.py shows its result with and without these
    S.must(len(few) < len(bench.OUTCOMES), "no outcome after the cut is known")


def known_forecasts(E, folder: str) -> None:
    """How many sealed people's own forecasts (test A, both sets) can be compared with what is on record."""
    truth = pd.read_parquet(f"{folder}/truth.parquet").set_index(["pid", "year"])
    say("\nsealed people's own five-year forecasts with a dated truth, by round")
    for s, events in ((1, own.EVENTS), (0, own.SECOND)):
        for event, (_, col, years) in events.items():
            n = {}
            for y in years:
                te = E.asked(y, float(s))
                if len(te) and event in truth and col + "_now" in E.o:
                    real = truth[event].reindex(pd.MultiIndex.from_arrays([E.pid[te], E.ya[te]])).to_numpy(float)
                    n[y] = int((~np.isnan(real) & ~np.isnan(E.o[col + "_now"].to_numpy(float)[E.a[te]])).sum())
            say(f"{SURVEYS[s]} {event:9s}", n)
    say()


def main(argv=None) -> None:
    a, t0, usual = options(argv), time.time(), (nlsy79.OPEN, nlsy97.OPEN)
    key, book = ready(a)
    os.umask(0o077)
    folder = f"{a.exam}/joined"
    alone = f"{folder}/open"                                         # the open files alone; the loaders leave their pay ranks here
    os.makedirs(alone, exist_ok=True)
    clock = lambda what: say(f"{what} after {time.time() - t0:.0f} seconds")
    try:
        for f in [f"{n}_open.parquet" for n in SURVEYS] + ["want79.csv", "want97.csv"]:
            os.symlink(f"{a.open}/{f}", f"{alone}/{f}")
        nlsy79.OPEN = nlsy97.OPEN = alone
        if a.practice:
            build(alone, f"{alone}/bench", np.array([], int), a.practice)
            same_as_practice(f"{alone}/bench", a.practice)
            shutil.rmtree(f"{alone}/bench")
        else:
            both(alone)
        give_back()
        clock("checked with the files still locked")
        sealed = np.concatenate([joined(n, a, key, book["datasets"][n], folder) + i * MILLION for i, n in enumerate(SURVEYS)])
        give_back()
        clock("unlocked and joined")
        build(folder, a.exam, sealed, a.practice)
        clock("rows and truth made")
        check(a, book, sealed)
        if a.practice:
            same_as_practice(a.exam, a.practice)
    except Exception:
        Path(f"{a.exam}/error.txt").write_text(traceback.format_exc())
        raise SystemExit(f"stopped by an error, described in {a.exam}/error.txt") from None
    finally:
        shutil.rmtree(folder)
        nlsy79.OPEN, nlsy97.OPEN = usual
    clock(f"{a.exam} is ready for exam.py")


if __name__ == "__main__":
    main()
