"""Opens the sealed files, once, on the day of the exam. Run by the keeper on a frozen commit; rehearsed with a throwaway key.

    SEAL_KEY=... python -m lives.open_exam [--open DIR] [--locked DIR] [--exam DIR] [--manifest FILE] [--practice DIR]
    SEAL_KEY=... python -m lives.open_exam --children [...]          the second exam, see below

1. With the files still locked, runs the loaders on the open files alone and stops unless that gives the practice bench exactly.
   Pay ranks of occupations are worked out here, from open people.
2. Unlocks. Puts the sealed people (all their rounds) beside the open people (rounds up to the cut and nothing later) and runs
   the same loaders on that.
3. Fills the exam folder (EXAM_DIR), which exam.py reads:
     id.npz m.npy p.parquet y.npz meta.json    the rows, made by bench.build
     sealed_people.npy                         who is examined, numbered as in load.both()
     truth.parquet                             what was so 60 months after each interview, made by own.truth()
4. Checks the result.

What a round after the cut says about an open person is not read. Readable sealed data exists in the exam folder and
nowhere else; the joined files in it are deleted at the end. Only numbers of people are printed. An error is written to the exam
folder, because its text could hold someone's answer.

The second exam is about the children of the NLSY79 women (PROTOCOL.md, items 54 to 56), and everyone in it is examined: the sealed
children, and the open ones on their rounds after the cut. So these are the differences:
  - every round of every child is opened;
  - the two older surveys come from the open files as they are: no sealed person, and no round after the cut;
  - of the mothers only what nlsya.mothers reads is put beside their children: dates of interviews, household income, part of the sample.
    What an open mother said after her own cut stays locked. nlsya.load would then fall back on her last open answer, which is up to three
    years old and has been seen, so the household income of a child who lives with her counts as not known in those rounds;
  - sealed_people.npy lists the sealed people of all three surveys, also those who have no row here;
  - the rounds after the cut were read from the codebook alone, so every outcome in them is held against earlier rounds (later_rounds).
    flagged.json then lists [outcome, 2, round of the answer], later_rounds.json the group figures.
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
from . import bench, nlsy79, nlsy97, nlsya, own, pairs, seal as S
from .load import both

SURVEYS = ("nlsy79", "nlsy97")              # in the order of load.both(): the second one's person numbers start at a million
CHILDREN = "nlsya"                          # and the third one's at two million
MILLION = 1_000_000
PID = {"nlsy79": "R0000100", "nlsy97": "R0000100", CHILDREN: nlsya.PID}
NOT_MET = {"nlsy79": -5, "nlsy97": -5, CHILDREN: -7}      # the survey's own code for a round in which someone was not interviewed
FEW = 300                                   # PROTOCOL.md, item 10
say = lambda *a: print(*a, flush=True)


# ---- before anything is opened ----

def options(argv=None):
    p = argparse.ArgumentParser(prog="python -m lives.open_exam")
    p.add_argument("--children", action="store_true", help="the second exam: the children of the NLSY79 women")
    p.add_argument("--open", default=f"{bench.HOME}/open", help="the open files")
    p.add_argument("--locked", default=str(S.WORK / "sealed"), help="the locked files")
    p.add_argument("--exam", help="the exam folder; must be empty")
    p.add_argument("--manifest", default=str(S.MANIFEST), help="what was sealed; any other file than the published one makes this a rehearsal")
    p.add_argument("--practice", help="the practice bench that open people's rows must equal; '' for none")
    a = p.parse_args(argv)
    variable, folder, practice = ("YOUNG_DIR", "exam2", os.environ.get("LIFE_BENCH3", f"{bench.HOME}/bench3")) if a.children else ("EXAM_DIR", "exam", bench.KEEP)
    a.exam = a.exam or os.environ.get(variable, str(S.WORK / folder))
    a.practice = practice if a.practice is None else a.practice
    a.surveys = SURVEYS + (CHILDREN,) * a.children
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
    for n in a.surveys:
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
    """Write one table for everybody, in the shape of the open one. Returns the sealed people. What an older survey holds about open
    people after the cut stays in the locked file; of the children every round is opened."""
    path, pid, draw = f"{a.open}/{n}_open.parquet", PID[n], entry["survey"]
    kept = S.unlock(Path(a.locked) / f"{n}_sealed.enc", key, only=["sealed_people", "people", "columns"] + ["late", "interviews"] * (n == CHILDREN))
    sealed, who, year = kept["sealed_people"], kept["people"].set_index("pid").fam, kept["columns"].set_index("rnum").year
    names, free = pq.read_schema(path).names, pq.read_table(path, columns=[pid, "fam"]).to_pandas()
    S.must(set(sealed[pid]) == set(who.index), "the list of sealed people and their answers differ")
    S.must(not set(free.fam) & set(who) and not set(free[pid]) & set(who.index), "a family or person is on both sides")
    S.must(all(S.family_is_sealed(draw, f, key) for f in who.unique()) and not any(S.family_is_sealed(draw, f, key) for f in free.fam.unique()), "the draw gives other families")
    for side, fam in (("sealed", who), ("open", free.fam)):
        S.must((fam.nunique(), len(fam)) == (entry["families"][side], entry["people"][side]), f"other numbers of {side} people than in the manifest")
    S.must(not (year.reindex(names) > entry["cut_year"]).any(), "the open file holds a column from after the cut")
    S.must(set(names) - {"fam"} <= set(sealed), "the locked file lacks columns of the open one")
    late = kept["late"].set_index(pid).loc[free[pid]] if "late" in kept else None      # in the order of the open people
    S.must(late is None or set(late) == set(sealed) - set(names), "the later rounds of open people have other columns")

    every, order = names + [c for c in sealed if c not in names], np.argsort(np.r_[free[pid], sealed[pid]], kind="stable")
    sealed, cols = sealed.assign(fam=sealed[pid].map(who)), []
    for i in range(0, len(every), 400):                              # in blocks, to spare memory
        block = every[i:i + 400]
        part = pq.read_table(path, columns=[c for c in block if c in names])
        for c in block:                                              # a round or record that is not open reads as: this person was not met
            v = part[c].to_numpy() if c in names else np.full(len(free), NOT_MET[n]) if late is None else late[c].to_numpy()
            v = np.concatenate([v, sealed[c].to_numpy()])[order]
            cols.append(pa.array(v if c in (pid, nlsya.MOTHER, "fam") else small(v)))      # numbers of people keep their type: tables are matched by them
    pq.write_table(pa.table(cols, names=every), f"{folder}/{n}_open.parquet")
    if n == CHILDREN:                                                # who was met when, by the keeper's own count
        pd.concat([pd.read_parquet(f"{a.open}/{n}_interviews.parquet"), kept["interviews"]]).to_parquet(f"{folder}/met.parquet", index=False)
    say(f"{n}: {len(free)} open people in {free.fam.nunique()} families, {'all rounds' if n == CHILDREN else 'rounds up to ' + str(entry['cut_year'])}; {len(who)} sealed in {who.nunique()}, all rounds; {len(every)} columns")
    return who.index.to_numpy()


def mothers(a, key: bytes, cut: int, folder: str) -> np.ndarray:
    """Write what nlsya.mothers reads, for the mothers of these children and nobody else. Returns the sealed people of the NLSY79."""
    pid, path = PID["nlsy79"], f"{a.open}/nlsy79_open.parquet"
    t = nlsy79.table(pd.read_csv(f"{a.open}/want79.csv", dtype=str))
    t = t[t.role.isin(["month", "year", "money_year", "income", "cross"]) & (t.year <= max(nlsya.ROUNDS))].drop_duplicates("rnum")
    is_open = t.rnum.isin(pq.read_schema(path).names)
    S.must((t.year[~is_open] > cut).all(), "the mothers' open file lacks a round that is open")
    kept = S.unlock(Path(a.locked) / "nlsy79_sealed.enc", key, only=["sealed_people", "people"])
    free = pq.read_table(path, columns=[pid, *t.rnum[is_open]]).to_pandas()
    free = free.assign(**{c: NOT_MET["nlsy79"] for c in t.rnum[~is_open]})      # an open mother after her own cut: locked, so it reads as not met
    whose = pd.read_parquet(f"{folder}/{CHILDREN}_open.parquet", columns=[nlsya.MOTHER])[nlsya.MOTHER].unique()
    theirs = pd.concat([d.loc[d[pid].isin(whose), [pid, *t.rnum]] for d in (free, kept["sealed_people"])])
    S.must(set(theirs[pid]) == set(whose) and theirs[pid].is_unique, "a mother is missing from the file of the mothers")
    theirs.to_parquet(f"{folder}/nlsy79_open.parquet", index=False)
    say(f"mothers: {int(theirs[pid].isin(free[pid]).sum())} open, their answers up to {cut}; {int(theirs[pid].isin(kept['people'].pid).sum())} sealed; {theirs.shape[1]} columns")
    return kept["people"].pid.to_numpy()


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


@contextlib.contextmanager
def children_from(folder):
    """While this lasts, the children and what their mothers said are read from this folder, the two older surveys from their own."""
    usual = nlsya.load, nlsya.truth
    nlsya.load, nlsya.truth = (lambda *_, do=do: do(folder) for do in usual)
    try:
        yield
    finally:
        nlsya.load, nlsya.truth = usual


def seen_before(pid: np.ndarray, year: np.ndarray, sealed: np.ndarray, cut: list) -> np.ndarray:
    """The interviews that the practice bench knew: those of open people up to the cut of their survey."""
    return ~np.isin(pid, sealed) & (year <= np.array(cut)[own.survey_of(pid)])


def forget_old_answers(waves: pd.DataFrame, sealed: np.ndarray, cut: list) -> None:
    """The household income of a child who lives with an open mother, in rounds after her own cut: her answers of then are locked, and
    the last open one is no news. So it is not known."""
    old = (own.survey_of(waves.pid) == 2) & ~waves.pid.isin(sealed) & (waves.year > cut[0]) & (waves.event_income_way == nlsya.WAYS["mother"])
    waves.loc[old, ["income", "event_income_way", "x_poor"]] = np.nan
    say(f"household income taken as not known in {int(old.sum())} later interviews of open children: it would have been an old answer of their mothers")


def build(folder: str, keep: str, sealed: np.ndarray, practice: str, cut: list, children: str | None = None) -> None:
    """From the survey files in `folder`: the rows by bench.build, the list of sealed people and the dated truth, in `keep`.
    children: the folder with theirs; none in the first exam."""
    third = children is not None
    with children_from(children):
        people, waves, extra = both(folder, children=third)
    if third and len(sealed):
        forget_old_answers(waves, sealed, cut)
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
    meta, who = json.load(open(f"{keep}/meta.json")), np.load(f"{keep}/id.npz")
    mine = seen_before(who["pid"], who["year"], sealed, cut)
    m, at = np.load(f"{keep}/m.npy", mmap_mode="r"), {c: i for i, c in enumerate(meta["cols"])}
    varies = lambda v: len(v := v[~np.isnan(v)]) > 0 and v.min() < v.max()
    place = {c: i for i, c in enumerate(json.load(open(f"{practice}/meta.json"))["names"])} if practice else {}
    meta["names"] = sorted((c for c in meta["names"] if varies(np.asarray(m[at[c]])[mine])), key=lambda c: place.get(c, len(place)))
    json.dump(meta, open(f"{keep}/meta.json", "w"))
    with children_from(children):
        own.truth(folder, children=third).to_parquet(f"{keep}/truth.parquet")


def same_as_practice(keep: str, practice: str, cut: list) -> None:
    """Stop unless open people's rows, inputs, outcomes and truth, up to the cuts, are those of the practice bench, on which every setting
    was chosen."""
    E, P = bench.Bench(keep), bench.Bench(practice)
    pid, sealed = E.o["pid"].to_numpy(), np.load(f"{keep}/sealed_people.npy")
    mine = seen_before(pid, E.o["year"].to_numpy(), sealed, cut)
    alike = lambda x, y: np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
    S.must(mine.sum() == len(P.o) and all(alike(E.o[c].to_numpy()[mine], P.o[c].to_numpy()) for c in ("pid", "fam", "year", "when", "age")), "open people have other interviews than in the practice bench")
    bad = [c for c in P.o._i if c not in E.o._i or not alike(np.asarray(E.o._m[E.o._i[c]])[mine], np.asarray(P.o._m[P.o._i[c]]))]
    bad += ["the list of inputs"] if E.names != P.names else []
    # bench.build lists all pairs and then the interviews with an own forecast, each in the order of the interviews. The judged pair of an
    # interview can be another one where later rounds were opened, so it is worked out again from the rounds up to the cut
    row, q, later = np.cumsum(mine) - 1, mine[E.a] & mine[E.b], np.unique(pid[~mine & ~np.isin(pid, sealed)])
    if q.sum() == len(P.a) and all(alike(x, y) for x, y in ((row[E.a[q]], P.a), (row[E.b[q]], P.b), (E.gap[q], P.gap), (E.ask[q], P.ask))):
        judged = pairs.pairs(pd.DataFrame({c: E.o[c].to_numpy()[mine] for c in ("pid", "when", "year")})).five.to_numpy()
        same = alike(np.r_[judged, np.zeros(P.ask.sum(), bool)], P.five) and not (E.five[q] & ~P.five).any()
        bad += [] if same and (E.five[q] == P.five)[~np.isin(E.pid[q], later)].all() else ["the judged pairs"]
        bad += [f"outcome {k}" for k in P.kinds if k not in E.kinds or not alike(E.Y[k][q], P.Y[k]) or not alike(E.today[k][q], P.today[k])]
    else:
        bad += ["pairs"]
    bad += [] if same_truth(E, mine, keep, practice) else ["truth.parquet"]
    S.must(not bad, f"open people's rows differ from the practice bench: {bad[:12]}")
    say("open people: every row, input, outcome and dated truth" + (" up to the cut" if len(later) else "") + " is the same as in the practice bench")


RETOLD = ("married", "partner", "firstwed", "wed2")


def same_truth(E, mine: np.ndarray, keep: str, practice: str) -> bool:
    """The dated truth of the interviews that practice knew. What was not known then may be known now, but only if the month it is about was
    first reached by an interview after the cut. nlsya.truth also uses dates of weddings and partings that a child told in a later round
    than that, so opening later rounds can change a few of those: they are counted, and more than one in fifty is too many."""
    month = lambda v: np.floor(12 * v + 1e-6)
    d = pd.DataFrame({c: E.o[c].to_numpy()[mine] for c in ("pid", "year", "when")})
    at, last = month(d["when"]), month(d.groupby("pid")["when"].transform("max"))
    u = pd.read_parquet(f"{practice}/truth.parquet")
    t = d[["pid", "year"]].merge(pd.read_parquet(f"{keep}/truth.parquet"), "left", ["pid", "year"], validate="1:1")
    u = d[["pid", "year"]].merge(u, "outer", ["pid", "year"], validate="1:1", indicator=True)
    if len(u) != len(d) or not (u._merge == "both").all():
        return False
    u, good, retold = d[["pid", "year"]].merge(u, "left", ["pid", "year"]), True, {}
    more = np.isin(d.pid, np.unique(E.o["pid"].to_numpy()[~mine]))   # people with rounds after the cut
    for c in u.columns.drop(["pid", "year", "_merge"]):
        x, y, reached = t[c].to_numpy(float), u[c].to_numpy(float), (at + (24 if c == "wed2" else 60) <= last).to_numpy()
        off = ~((x == y) | (np.isnan(x) & np.isnan(y))) & ~(np.isnan(y) & ~reached & more)
        if c in RETOLD and off.any():
            retold[c], off = int((off & more).sum()), off & ~more
            good &= retold[c] <= max(3, (more & ~np.isnan(y)).sum() / 50)
        good &= not off.any()
    if retold:
        say("dated truths of open children that a later round tells differently:", retold)
    return good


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


# ---- the second exam: is it right, and are the rounds that nobody had seen read rightly? ----

def check_children(a, book: dict, sealed: np.ndarray, cut: list) -> None:
    """Stop unless the folder of the second exam holds what it should. Prints numbers of people."""
    E = bench.Bench(a.exam)
    pid, year, fam = (E.o[c].to_numpy() for c in ("pid", "year", "fam"))
    survey, shut = own.survey_of(pid), np.isin(pid, sealed)
    S.must(not set(fam[shut]) & set(fam[~shut]), "a sealed family is among the open ones")
    S.must(E.exam and (np.isin(E.pid, sealed) == E.panel).all(), "bench.Bench does not take the sealed people as the exam people")
    S.must(not shut[survey < 2].any() and not (year > np.array(cut)[survey])[survey < 2].any(), "an older survey has a sealed person or a round after its cut")
    # Every interview is a row, but for the children of 12 and 13 who answered from 2016 on. Without a date it may be one, in the middle of its year
    raw = nlsya.Answers(f"{a.exam}/joined")
    met = pd.read_parquet(f"{a.exam}/joined/met.parquet")
    old = met["when"] - met.pid.map(nlsy79.date(raw.birth("born_y"), raw.birth("born_m"))) >= 14
    met["pid"] += 2 * MILLION
    rows = pd.MultiIndex.from_arrays([pid[survey == 2], year[survey == 2]])
    is_row, hid = pd.MultiIndex.from_frame(met[["pid", "year"]]).isin(rows), met.pid.isin(sealed)
    S.must(is_row.sum() == len(rows) and not (old & ~is_row).any(), "an interview of a child is missing without a reason, or a row has no interview")
    say("\nchildren interviewed, by round: sealed, open (left out: under 14)")
    for y, r in ((int(y), r) for y, r in book["datasets"][CHILDREN]["interviews"].items()):
        q, there = met.year == y, (r["of which sealed families"], r["open"] + r["sealed"] - r["of which sealed families"])
        S.must((int((q & hid).sum()), int((q & ~hid).sum())) == there, f"{y}: other numbers of interviews than in the manifest")
        say(f"  {y}", int((q & hid & is_row).sum()), int((q & ~hid & is_row).sum()), f"({'<10' if 0 < (q & ~is_row).sum() < 10 else int((q & ~is_row).sum())})")
    who_is_examined(E, a.exam, a.practice, cut[2])
    later_rounds(E, shut, cut[2], a.exam, mothers_cut=cut[0])


def who_is_examined(E, folder: str, practice: str, cut: int) -> None:
    """How many children are forecast, by round and age, and how many have each outcome, by the round of the answer."""
    from .young import AGES, GROUPS, NEW, rounds
    T, few = [cut - 4, cut - 2, cut], lambda v: "<10" if 0 < v < 10 else str(int(v))
    S.must(cut != 2014 or T == rounds(E), "young.py forecasts from other rounds")
    now = (E.survey == 2) & (E.age >= AGES[0]) & (E.age < AGES[1]) & np.isin(E.ya, T)
    sides = ((E.panel, "sealed"), (~E.panel, "open"))
    say(f"\nchildren aged {AGES[0]} to {AGES[1] - 1} when interviewed, and how many of them have a later interview four to six years on, in a round nobody had seen")
    say(" " * 18 + "".join(f"{y} {n}".rjust(14) for y in T for _, n in sides))
    who = pd.DataFrame({c: E.o[c].to_numpy() for c in ("pid", "year", "age", "born")})      # one row per interview, also of those never met again
    who["sealed"], who["later"] = np.isin(who.pid, np.load(f"{folder}/sealed_people.npy")), np.isin(np.arange(len(who)), E.a[now & E.five & (E.yb > cut)])
    who = who[(own.survey_of(who.pid) == 2) & (who.age >= AGES[0]) & (who.age < AGES[1])]
    for n, g in [(n, who[(who.age >= a) & (who.age < b)]) for a, b, n in GROUPS] + [(f"born from {NEW}", who[who.born >= NEW])]:
        cell = [g[(g.year == y) & (g.sealed == (name == "sealed"))] for y in T for _, name in sides]
        say(f"{n:18s}" + "".join(f"{few(len(c))} / {few(c.later.sum())}".rjust(14) for c in cell))
    ends = [cut, cut + 2, cut + 4, cut + 6]
    say(f"\nof these, how many have each outcome, by the round of the answer. The answers of {cut} of open children were seen in practice")
    say(" " * 12 + "".join(f"{y} {n}".rjust(12) for y in ends for _, n in sides) + "  new, all")
    short = []
    for k in E.kinds:
        ok = now & E.five & ~np.isnan(E.Y[k])
        n = [int((ok & side & (E.yb == y)).sum()) for y in ends for side, _ in sides]
        say(f"{k:12s}" + "".join(few(v).rjust(12) for v in n) + few(sum(n[2:])).rjust(10) + ("   (not in the pooled score)" if k in bench.ALSO else ""))
        short += [k] if sum(n[2:]) < FEW and k not in bench.ALSO else []
    say(f"fewer than {FEW}:", ", ".join(short) or "none")
    S.must(len(short) < len(bench.OUTCOMES), "no outcome after the cut is known")

    key, truth = (lambda d: d.set_index(["pid", "year"]).newchild), pd.read_parquet(f"{folder}/truth.parquet")
    said = E.o["own_newchild_now"].to_numpy(float)[E.a] if "own_newchild_now" in E.o else np.full(len(E.a), np.nan)
    asked = now & E.ask & ~np.isnan(said)
    known = lambda t: ~np.isnan(key(t).reindex(pd.MultiIndex.from_arrays([E.pid[asked], E.ya[asked]])).to_numpy(float))
    real, old = known(truth), known(pd.read_parquet(f"{practice}/truth.parquet")) if practice else np.zeros(asked.sum(), bool)
    say("\ntheir own forecasts, a child within five years, with a dated truth (in brackets: known in practice already)")
    for y in T:
        r = E.ya[asked] == y
        say(f"  {y}", *(f"{n} {few((real & r & side[asked]).sum())} ({few((old & r & side[asked]).sum())})" for side, n in sides))


BANDS = (18, 20, 22, 24, 26, 28, 31, 34, 37, 41)                     # ages: within a band, people of different rounds are compared
# How far a round may lie outside of the four before it: for yes or no, and for amounts in standard deviations. The first is where it is
# worth a look. The second is further than the recession of 2009 or the new questions of 2012 moved anything among open people; for the level
# of a rare yes or no, half of what is usual is enough
UNUSUAL = {"known": (.05, .05), "level": (.04, .10), "change": (.04, .10), "same": (.05, .05)}
WRONG = {"known": (.15, .15), "level": (.12, .30), "change": (.10, .25), "same": (.15, .15)}
LEAST = 40


def later_rounds(E, shut: np.ndarray, cut: int, folder: str, mothers_cut: int = 9999) -> tuple[list, list]:
    """A question that is read wrongly shows in one of four ways: in how many have an answer (known), how high it is (level), how far it moved
    since the interview before (change), and how well it agrees with that one (same, a correlation). For every outcome each round after the cut is held
    against the four rounds before it, at the same ages. The limits grow with what the outcome did among open people from 2004 to 2014, and
    leave room for chance. Returns what is probably read wrongly, which is also written to flagged.json, and what is worth a look: a real
    change, such as the work lost in 2020, can be that. Household income is looked at among sealed children alone in the rounds in which open
    mothers' answers stay locked."""
    i = np.flatnonzero(own.survey_of(E.o["pid"].to_numpy()) == 2)
    pid, year, when, age, hid = (v[i] for v in (E.o["pid"].to_numpy(), E.o["year"].to_numpy(), E.o["when"].to_numpy(), E.o["age"].to_numpy(), shut))
    order = np.lexsort((when, pid))
    i, pid, year, when, age, hid = (v[order] for v in (i, pid, year, when, age, hid))
    before = np.r_[False, (pid[1:] == pid[:-1]) & (np.diff(when) < 3)]
    last = lambda v: np.where(before, np.r_[np.nan, v[:-1]], np.nan)
    v = lambda c: E.o[c].to_numpy()[i].astype(float) if c in E.o else np.full(len(i), np.nan)
    yes = lambda x, *needs: np.where(np.isfinite(sum(needs)), x.astype(float), np.nan)
    band = np.digitize(age, BANDS) - 1
    ordinary = [y for y in range(2004, cut + 1, 2)]
    usable = (band >= 0) & (band < len(BANDS) - 1) & ~(hid & (year <= cut))      # up to the cut open people only
    mothers_known = hid | (year <= mothers_cut)

    def figures(x, y, moves, who=True):
        """Of one round, by age band: the four figures. moves: births and gains, only from people with an interview shortly before."""
        out = {}
        for b in range(len(BANDS) - 1):
            r = np.flatnonzero(usable & who & (year == y) & (band == b) & (before if moves else True))
            if len(r) >= LEAST:
                now, then = x[r], np.full(len(r), np.nan) if moves else last(x)[r]
                both = np.isfinite(now) & np.isfinite(then)
                out[b] = dict(n=len(r), known=np.isfinite(now).mean())
                out[b] |= dict(level=np.nanmean(now)) if np.isfinite(now).sum() >= LEAST else {}
                out[b] |= dict(change=(now - then)[both].mean()) if both.sum() >= LEAST else {}
                out[b] |= dict(same=np.corrcoef(now[both], then[both])[0, 1]) if both.sum() >= LEAST and now[both].std() > 0 and then[both].std() > 0 else {}
        return out

    def outside(new, old, scale):
        """How far a round lies outside of the others, at its own mix of ages."""
        out = {}
        for what in UNUSUAL:
            there = [o for o in old if any(what in f for f in o.values())]
            bands = [b for b in new if what in new[b] and all(what in o.get(b, {}) for o in there)]
            if len(there) >= 2 and bands:
                w, s = np.array([new[b]["n"] for b in bands], float), scale if what in ("level", "change") else 1.
                x, *others = (float((w * [f[b][what] for b in bands]).sum() / w.sum() / s) for f in (new, *there))
                out[what] = x - max(others) if x > max(others) else x - min(others) if x < min(others) else 0.
                noise[what] = 3 * (1. if what == "same" or (what != "known" and scale != 1.) else .5) / w.sum() ** .5
                half[what] = min(np.mean(others), 1 - np.mean(others)) / 2 if what == "level" and scale == 1. else np.inf
        return out

    amounts = {k for k, kind in E.kinds.items() if kind == "amount"}
    of = {"poorhealth": lambda: yes(v("health") <= 2, v("health")), "work20": lambda: yes(v("hours") > 20, v("hours")), "firstwed": lambda: v("event_everwed"),
          "newchild": lambda: yes(v("kids") > last(v("kids")), v("kids"), last(v("kids"))), "moreschool": lambda: yes(v("school") - last(v("school")) >= 1, v("school"), last(v("school")))}
    wrong, look, details, noise, half = [], [], {}, {}, {}
    for k in E.kinds:
        x, moves = of[k]() if k in of else v(k), k in ("newchild", "moreschool")
        rounds = [y for y in sorted(set(year.tolist())) if y > 1994]
        F = {y: figures(x, y, moves, mothers_known if k == "income" else True) for y in rounds}
        scale = np.nanstd(x[usable & np.isin(year, ordinary)]) if k in amounts else 1.
        usual = [outside(F[y], [F[z] for z in rounds if y - 8 <= z < y], scale) for y in ordinary if y in F]
        most, odd = {w: max((abs(u[w]) for u in usual if w in u), default=0.) for w in UNUSUAL}, []
        for y in [y for y in rounds if y > cut]:
            off = outside(F[y], [F[z] for z in rounds if y - 8 <= z < y and z not in odd], scale)      # not against a round that is wrong itself
            limit = {w: (max(UNUSUAL[w][k in amounts], 1.5 * most[w], noise[w]), max(min(WRONG[w][k in amounts], half[w]), 2 * most[w], noise[w])) for w in off}
            limit = {w: (low, max(low, high)) for w, (low, high) in limit.items()}
            details[f"{k} {y}"] = dict(outside={w: round(d, 3) for w, d in off.items()}, limits={w: [round(float(d), 3) for d in v_] for w, v_ in limit.items()},
                                       by_age={f"{BANDS[b]}-{BANDS[b + 1] - 1}": {w: round(float(d), 3) for w, d in f.items()} for b, f in F[y].items()})
            says = lambda c: ", ".join(f"{w} {d:+.2f} (limit {limit[w][c]:.2f})" for w, d in off.items() if abs(d) > limit[w][c])
            if says(1):
                odd.append(y)
            if says(0):
                (wrong if says(1) else look).append((k, 2, y, says(1) or says(0)))
    say("\nrounds after the cut held against the four before, at the same ages")
    for title, some in (("probably read wrongly, further off than anything among open people:", wrong), ("worth a look:", look)):
        say(title, "" if some else "none")
        for k, _, y, why in some:
            say(f"  {k} {y}: {why}")
    say()
    json.dump([m[:3] for m in wrong], open(f"{folder}/flagged.json", "w"))
    json.dump(details, open(f"{folder}/later_rounds.json", "w"), indent=1)
    return wrong, look


def main(argv=None) -> None:
    from .run_xgb import alone as one_at_a_time                      # the lock that fits take while they build their tables
    a, t0, loaders = options(argv), time.time(), {"nlsy79": nlsy79, "nlsy97": nlsy97, CHILDREN: nlsya}
    usual = {n: m.OPEN for n, m in loaders.items()}
    key, book = ready(a)
    cut = [book["datasets"][n]["cut_year"] for n in a.surveys]
    os.umask(0o077)
    folder = f"{a.exam}/joined"
    alone = f"{folder}/open"                                         # the open files alone; the loaders leave their pay ranks here
    os.makedirs(alone, exist_ok=True)
    clock = lambda what: say(f"{what} after {time.time() - t0:.0f} seconds")
    try:
        for f in [f"{n}_open.parquet" for n in a.surveys] + ["want79.csv", "want97.csv"] + ["wantya.csv", "cdbya.parquet"] * a.children:
            os.symlink(f"{a.open}/{f}", f"{alone}/{f}")
        for n in a.surveys:
            loaders[n].OPEN = alone
        if a.practice:
            with one_at_a_time():
                build(alone, f"{alone}/bench", np.array([], int), a.practice, cut, alone if a.children else None)
            same_as_practice(f"{alone}/bench", a.practice, cut)
            shutil.rmtree(f"{alone}/bench")
        else:
            both(alone, children=a.children)
        give_back()
        clock("checked with the files still locked")
        if a.children:
            children = joined(CHILDREN, a, key, book["datasets"][CHILDREN], folder)
            hidden = [mothers(a, key, cut[0], folder), S.unlock(Path(a.locked) / "nlsy97_sealed.enc", key, only=["people"])["people"].pid.to_numpy(), children]
        else:
            hidden = [joined(n, a, key, book["datasets"][n], folder) for n in SURVEYS]
        sealed = np.concatenate([p + i * MILLION for i, p in enumerate(hidden)])
        give_back()
        clock("unlocked and joined")
        with one_at_a_time():
            if a.children:                                           # the two older surveys once more from their open files
                build(alone, a.exam, sealed, a.practice, cut, folder)
            else:
                build(folder, a.exam, sealed, a.practice, cut)
        clock("rows and truth made")
        check_children(a, book, sealed, cut) if a.children else check(a, book, sealed)
        if a.practice:
            same_as_practice(a.exam, a.practice, cut)
    except Exception:
        Path(f"{a.exam}/error.txt").write_text(traceback.format_exc())
        raise SystemExit(f"stopped by an error, described in {a.exam}/error.txt") from None
    finally:
        shutil.rmtree(folder)
        for n, m in loaders.items():
            m.OPEN = usual[n]
    clock(f"{a.exam} is ready for {'young.py' if a.children else 'exam.py'}")


if __name__ == "__main__":
    main()
