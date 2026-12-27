"""The third exam, for the keeper: the locked people of SIPP and the Marches of 2025 and 2026 are opened here, once (PROTOCOL.md, items 80 to 87).

    python -m lives.open_today try <new model.json>       the whole way on open people of one panel, locked with a made-up key: does it run?
    python -m lives.open_today freeze <new model.json>    fingerprints of everything that decides the outcome, into results/today_frozen.json
    python -m lives.open_today look <new model.json>      single people five years ahead, which SIPP cannot show, into results/today_look.json
    SEAL_KEY=... python -m lives.open_today open <new model.json>
    SEAL_KEY=... python -m lives.open_today repeat        the exam of 27 December 2026 once more, for anybody, now that the key is published

In this order. `freeze` wants the code committed and gone through `try` as it is; `look` wants the two model files as frozen, and is taken once; `open` wants
all of it committed and pushed. It stops before anything is downloaded or unlocked if the key, a locked file, the code, the rule, a model or a rival is not
what was frozen, or if there is a result already. Rows of the exam stay in the folder TODAY_DIR, which only its owner can read; only group figures leave it,
in results/today.json. When it was opened, and the fingerprints of what was downloaded then, stand in results/today_opened.json.

If something stops the run after the opening, nobody has seen a figure: they are all worked out before the first one is written. Then repair what stopped it,
log it in PROTOCOL.md as an item of its own, `try`, commit, `freeze`, commit, push, and `open <new model.json> again`. Nothing but code may have changed.
"""
from __future__ import annotations
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from .where import DATA, HOME, OPEN

EXAM = Path(os.environ.get("TODAY_DIR", f"{HOME}/exam3"))
OPEN_CPS = os.environ.get("LIFE_CPS", f"{HOME}/cps")
os.environ["LIFE_CPS"] = str(EXAM / "cps")                                # what is downloaded today stays in the exam's folder; the open years are linked there
from . import cps, today                                                  # noqa: E402  (they read the folder's name when they are imported)
from .seal import MANIFEST, must, read_key                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FROZEN, RESULT, SEALED = ROOT / "results" / "today_frozen.json", ROOT / "results" / "today.json", Path(HOME) / "sealed"
YEARS, BESIDE = (2019, 2020, 2021, 2022, 2024, 2025, 2026), ((2018, 2023), (2020, 2025))      # 2024: the last March open to all, the yardstick
NOW_ON_PAGE, TESTED = ROOT / "page" / "model.json", "f56f945"             # the commit from which the exam was held, with the file then on the page
OPENED, LOOKED, TRIED, ROOM = ROOT / "results" / "today_opened.json", ROOT / "results" / "today_look.json", EXAM / "tried.json", 5e9


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
    return h.hexdigest()


def clock() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def git(*what) -> str:
    return subprocess.run(["git", *what], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def committed(*paths):
    left = git("status", "--porcelain", "--", *paths)
    must(not left, f"not committed: {left.splitlines()[:5]}")


def rule() -> str:
    """Items 86 and 87 of PROTOCOL.md, word for word. What is logged after them does not change them."""
    return re.search(r"(?ms)^86\. .*?(?=^88\. |\Z)", (ROOT / "PROTOCOL.md").read_text())[0].strip()


def versions() -> dict:
    """What the code runs on: another version could give other figures."""
    from importlib.metadata import version
    node = subprocess.run(["node", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    return {"version/python": sys.version.split()[0], "version/node": node} | {f"version/{n}": version(n) for n in ("numpy", "pandas", "pyarrow", "scipy", "xgboost", "cryptography")}


def differ(a: dict, b: dict) -> list:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def own(folder: Path):
    """What is written from here on is for its owner alone."""
    os.umask(0o077)
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)


def what_decides(new) -> dict:
    """The rule, the code, both models, the rivals, the locked files, and the open rows that baselines and weights are made from."""
    files = {f"code/{p.relative_to(ROOT)}": p for d, kind in (("lives", "*.py"), ("talk", "*.js"), ("lives/columns", "*.csv")) for p in sorted((ROOT / d).glob(kind))}
    files |= {"model/now": NOW_ON_PAGE, "model/new": Path(new)}
    files |= {f"rivals/{p.parent.name}/{p.name}": p for p in sorted(Path(today.NOW, "rivals").glob("*/*.json"))}
    files |= {f"open rows/{p.name}": p for p in sorted(Path(today.NOW).glob("*")) if p.is_file()}
    files |= {f"open files/{n}": Path(OPEN, n) for n in ("sipp_open.parquet", "sipp_fresh_open.parquet")}
    files |= {f"cps/{p.parent.name}/{p.name}": p for y in (2019, 2020, 2021, 2022, 2023, 2024) for p in sorted(Path(OPEN_CPS, str(y)).glob("*"))}
    files |= {f"locked/{n}": SEALED / n for n in ("sipp_sealed.enc", "sipp_fresh_sealed.enc")}
    return {n: sha(p) for n, p in files.items()} | {"rule/items 86 and 87": hashlib.sha256(rule().encode()).hexdigest()} | versions()


def tried(decides: dict) -> dict:
    """What has to have gone through `try` as it is."""
    return {k: v for k, v in decides.items() if k.split("/")[0] in ("code", "model", "rivals", "version")}


def freeze(new):
    must(not RESULT.exists(), "the exam has been held already")
    must("PRACTICE" not in rule(), "item 86 still lacks the practice figures")
    rivals = list(Path(today.NOW, "rivals").glob("*/*.json"))
    must(len(rivals) == 13 * len(today.TEN), f"{len(rivals)} fits of XGBoost instead of {13 * len(today.TEN)}: run python -m lives.today rivals")
    committed("lives", "talk", "page", "PROTOCOL.md")
    is_, went = what_decides(new), json.load(open(TRIED))["sha256"] if TRIED.exists() else {}
    must(went == tried(is_), f"this has not gone through `try`: {differ(went, tried(is_))[:9]}")
    book = dict(about="Fingerprints of everything that decides the third exam (PROTOCOL.md, item 87), taken before the opening. Written by lives/open_today.py.",
                when=clock(), commit=git("rev-parse", "HEAD"), sha256=is_)
    if (EXAM / "opened").exists():                                         # something stopped the run: its cause may be repaired, nothing else
        was = json.load(open(FROZEN))
        repaired = differ(is_, was["sha256"])
        must(all(k.startswith(("code/", "version/")) for k in repaired), f"after the opening only code may change, not {[k for k in repaired if not k.startswith(('code/', 'version/'))][:5]}")
        book["after_a_stop"] = was.get("after_a_stop", []) + [dict(frozen_before=was["when"], commit=was["commit"], repaired=repaired)]
    json.dump(book, open(FROZEN, "w"), indent=1)
    print("frozen", len(is_), "files at", book["commit"])


def models(sha256: dict) -> dict:
    return {k: sha256[k] for k in ("model/now", "model/new")}


def look_ahead(new):
    """The new file beside the one on the page, on the sealed young adults of the older surveys who mirror the country: neither has learned from them, and
    their answers were opened for the second exam. It comes after the freeze, so that nothing can follow from it but which of the two the page gets."""
    is_ = {"model/now": sha(NOW_ON_PAGE), "model/new": sha(new)}
    must(FROZEN.exists() and models(json.load(open(FROZEN))["sha256"]) == is_, "freeze these two files first")
    looks = json.load(open(LOOKED)) if LOOKED.exists() else []
    must(all(q["sha256"] != is_ for q in looks), "these two files have been looked at already")
    own(EXAM)
    os.environ.setdefault("YOUNG_DIR", f"{HOME}/exam2")                    # before lives.young is imported
    from . import look
    said = look.look(str(new), str(EXAM / "look.json"), str(NOW_ON_PAGE))
    del said["takes_the_page"]                                             # that was the rule of items 70 and 72
    looks.append(dict(when=clock(), sha256=is_, not_worse=not said["representative"]["new_against_now"]["pooled"]["clearly_worse"], **said))
    json.dump(looks, open(LOOKED, "w"), indent=1)
    print("five years ahead the new file is", "not clearly worse" if looks[-1]["not_worse"] else "CLEARLY WORSE", "than the one on the page (item 87)")


def link_open_years(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for y in range(2014, cps.SEALED):
        if Path(OPEN_CPS, str(y)).exists() and not (folder / str(y)).exists():
            (folder / str(y)).symlink_to(Path(OPEN_CPS, str(y)))


def in_short(values: dict, weight) -> dict:
    """{question: (average, percent blank)}."""
    import numpy as np
    out = {}
    for k, v in values.items():
        v = np.asarray(v, float)
        ok = ~np.isnan(v)
        out[k] = (float(np.average(v[ok], weights=weight[ok])) if ok.any() else np.nan, 100 * float(weight[~ok].sum() / weight.sum()))
    return out


def stand_out(new: dict, known: dict, by, blank) -> list:
    """Questions whose average is further than by(question) from the known one, or whose blanks are."""
    return [k for k in known if not abs(new[k][0] - known[k][0]) <= by(k) or not abs(new[k][1] - known[k][1]) <= blank]


def read_rightly(table, years, folder):
    """Nobody has read the Marches of 2025 and 2026 before, nor SIPP's edition of 2025. A question read wrongly would look like a change in the country and be
    found, if at all, in the figures, when it is too late. So people of 16 to 40 in a March are set beside the last March that was open to all: from 2014 to
    2024 no share of theirs moved by more than 2.8 points in a year or 4 in two, blanks by .4, and the number of people they stand for by 2.6%. And each panel
    beside all open people: the open panels are up to 10 points apart. It says which question stands out, and no figure."""
    import numpy as np
    odd = []
    def march(w):
        w = w[(w.age >= 16) & (w.age < 41)]
        known = w.kids.notna()
        ask = dict(work=w.work, student=w.student, partner=w.partner, married=w.married, owner=w.owner, athome=w.athome, children=(w.kids > 0).where(known), small_children=((w.kids > 0) & (w.youngest < 5)).where(known),
                   abroad=w.abroad, women=w.woman, under_26=w.age < 26)
        v = w.weight.to_numpy(float)
        return in_short({k: 100 * x.astype(float) for k, x in ask.items()}, v), v.sum()
    for y in years:
        (new, many), (known, before) = march(table[table.year == y]), march(today.marches(min(y, cps.SEALED) - 1))
        odd += [f"{k} in the March of {y}" for k in stand_out(new, known, lambda k: 5, 2) + ["number of people"] * (not abs(many / before - 1) <= .08)]
    E, C = today.now(str(folder)), today.now()
    who = lambda B: B.judged & (B.age >= today.AGES[0]) & (B.age < today.AGES[1])
    ask = lambda B, q: {f"{k}, {n} interview": np.where(B.kinds[k] == "chance", 100, 1) * v[k][q].astype(float) for k in today.TEN + today.ALSO for n, v in (("first", B.today), ("fourth", B.Y))}
    known = in_short(ask(C, who(C)), np.ones(int(who(C).sum())))
    for y in np.unique(E.ya[who(E)]):
        q = who(E) & (E.ya == y)
        if q.sum() >= 300:
            odd += [f"{k}, of the panel of {y}" for k in stand_out(in_short(ask(E, q), np.ones(int(q.sum()))), known, lambda k: 6 if k.startswith("hours") else .4 if k.startswith(("pay", "income")) else 15, 20)]
    must(not odd, f"read wrongly? Look into the codebooks: {odd}")
    print("nothing stands out in the Marches and panels that nobody has read before", flush=True)


def held(sipp, fresh, models, folder, years, ahead, beside, file):
    """The exam from the locked files on. sipp, fresh: readers of the locked files."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    today.build(sipp, str(folder), opening=True)
    print("rows of the exam written", flush=True)
    table = today.marches(*years, opening=True)
    read_rightly(table, sorted({b for _, b in ahead}), folder)
    for a, b in ahead:                                                     # a silent gap would leave an average over fewer outcomes
        p = today.Pair(table, a, b, "cps")
        lost = [k for k in today.SEVEN if np.isnan(p.share(k)[0])]
        must(not lost, f"the Marches of {a} and {b} cannot judge {lost}")
    met = pd.concat([today.first_met(OPEN, pq.ParquetFile(today.FRESH)), *([today.first_met(fresh)] if fresh is not None else [])], ignore_index=True)
    return today.exam(str(folder), models, table, str(file), ahead, met, beside)


def of_march(y: int, folder: Path):
    """The files say themselves of which month they are."""
    with gzip.open(folder / str(y) / f"mar{y % 100:02d}pub.dat.gz") as f:
        r = f.readline()
    with zipfile.ZipFile(folder / str(y) / f"asecpub{y % 100:02d}csv.zip") as z, z.open(next(n for n in z.namelist() if os.path.basename(n).lower().startswith("hhpub"))) as h:
        names, first = (next(rows) for rows in [(line.strip().split(",") for line in io.TextIOWrapper(h))] for _ in range(2))
    must((int(r[15:17]), int(r[17:21]), int(first[names.index("H_YEAR")])) == (3, y, y), f"the files of {y} are of another month")


def opening(new, again=""):
    mark, folder = EXAM / "opened", EXAM / "cps"
    must(not RESULT.exists(), "the exam has been held already")
    must(bool(again) == mark.exists(), "it has been opened before: what to do after a stop is said at the top of this file" if mark.exists() else "nothing has been opened that could be opened again")
    key, m, frozen = read_key(), json.load(open(MANIFEST)), json.load(open(FROZEN))
    del os.environ["SEAL_KEY"]                                             # nothing that is started from here needs it
    must(hashlib.sha256(key).hexdigest() == m["key_sha256"], "this is not the key")
    must(not again or frozen["when"] > mark.read_text().split("\n")[-2], "freeze again first")
    looks = json.load(open(LOOKED)) if LOOKED.exists() else []
    must(looks and looks[-1]["sha256"] == models(frozen["sha256"]), "look at the two files five years ahead first")
    committed("lives", "talk", "page", "PROTOCOL.md", str(FROZEN), str(LOOKED))
    must(git("branch", "-r", "--contains", "HEAD"), "the rule and its fingerprints are not pushed")
    other = differ(what_decides(new), frozen["sha256"])
    must(not other, f"not as frozen: {other[:9]}")
    s = m["datasets"]["sipp"]
    for name, print_ in (("sipp_sealed.enc", s["sha256"]), ("sipp_fresh_sealed.enc", s["fresh"]["sha256"])):
        must(frozen["sha256"][f"locked/{name}"] == print_[name], f"{name} is not the file that was locked")
    own(EXAM)
    must(shutil.which("node") and shutil.disk_usage(EXAM).free > ROOM, "node or room on the disk is missing")
    link_open_years(folder)
    for y in (2025, 2026):
        cps.fetch(y, str(folder), opening=True)
    print("everything is as frozen on", frozen["when"], "at", frozen["commit"], flush=True)

    when = clock()
    with open(mark, "a") as f:
        f.write(when + "\n")
    book = json.load(open(OPENED)) if OPENED.exists() else dict(about="When the third exam was opened, and the fingerprints of the CPS files downloaded for it. Written by lives/open_today.py.", openings=[])
    book["openings"].append(dict(when=when, frozen_at=frozen["commit"], sha256={f"cps/{y}/{p.name}": sha(p) for y in (2025, 2026) for p in sorted((folder / str(y)).glob("*"))}))
    json.dump(book, open(OPENED, "w"), indent=1)
    for y in (2025, 2026):
        of_march(y, folder)
    held(today.Locked(SEALED / "sipp_sealed.enc", key), today.Locked(SEALED / "sipp_fresh_sealed.enc", key, today.FRESH), {"now": (str(NOW_ON_PAGE), "xgbold"), "new": (str(new), "xgb")},
         EXAM, YEARS, today.AHEAD, BESIDE, RESULT)
    out, look = json.load(open(RESULT)), looks[-1]
    out["five_years_ahead"] = dict(when=look["when"], people=look["representative"]["people"], new_against_now=look["representative"]["new_against_now"], not_worse=look["not_worse"])
    out["the_new_model_takes_the_page"] = bool(out["the_new_model_takes_the_page"] and look["not_worse"])
    json.dump(out, open(RESULT, "w"), indent=1)
    print("with the look at five years ahead, the new model takes the page:", out["the_new_model_takes_the_page"], "| the figures are in", RESULT)


def far(was, is_, path="") -> dict:
    """{where: (was, is)} for every number that is not the same."""
    if isinstance(was, dict):
        return {k2: v for k in was for k2, v in far(was[k], is_.get(k) if isinstance(is_, dict) else None, f"{path}/{k}").items()}
    if isinstance(was, list):
        return {k2: v for i, w in enumerate(was) for k2, v in far(w, is_[i] if isinstance(is_, list) and i < len(is_) else None, f"{path}[{i}]").items()}
    return {} if was == is_ or not isinstance(was, (int, float)) else {path: (was, is_)}


def repeat(new=NOW_ON_PAGE):
    """The same people, Marches and models, with the rows and XGBoosts that stand on this machine (docs/run-again.md, step 6). Nothing is frozen, and nothing
    is decided: it says where the figures differ from results/today.json. The file on the page has the numbers of the one that was tested; `now` comes from
    the history of the repository. What has one row per person stays in the folder TODAY_DIR."""
    key = read_key()
    del os.environ["SEAL_KEY"]
    must(hashlib.sha256(key).hexdigest() == json.load(open(MANIFEST))["key_sha256"], "this is not the key")
    own(EXAM)
    link_open_years(EXAM / "cps")
    for y in (2025, 2026):
        if Path(OPEN_CPS, str(y)).exists() and not (EXAM / "cps" / str(y)).exists():
            (EXAM / "cps" / str(y)).symlink_to(Path(OPEN_CPS, str(y)))
        cps.fetch(y, str(EXAM / "cps"), opening=True)
    (EXAM / "now.json").write_text(subprocess.run(["git", "show", f"{TESTED}:./page/model.json"], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    held(today.Locked(SEALED / "sipp_sealed.enc", key), today.Locked(SEALED / "sipp_fresh_sealed.enc", key, today.FRESH), {"now": (str(EXAM / "now.json"), "xgbold"), "new": (str(new), "xgb")},
         EXAM, YEARS, today.AHEAD, BESIDE, EXAM / "today.json")
    was = {k: v for k, v in json.load(open(RESULT)).items() if k != "five_years_ahead"}      # that part is lives/look.py's
    other = far(was, json.load(open(EXAM / "today.json")))
    print("numbers that are not those of results/today.json:", len(other), *([] if not other else ["the first ones:", dict(list(other.items())[:9])]))


def the_same_rows(whole, part) -> int:
    """The way through the lock changes nothing, and the open rows are those that this very code makes. whole, part: benches as they were written (bench.load;
    today.now() adds to them); every pair of `part` is in `whole`."""
    import numpy as np
    import pandas as pd
    at = lambda B: pd.MultiIndex.from_arrays([B.pid, B.ya, B.yb])
    i = at(whole).get_indexer(at(part))
    must(len(part.pid) and (i >= 0).all(), "pairs went missing on the way through the lock")
    other = [k for k in part.Y if not np.array_equal(whole.Y[k][i], part.Y[k], equal_nan=True)]
    other += [c for c in part.names[:-1] if not np.array_equal(whole.o[c].to_numpy()[whole.a[i]], part.o[c].to_numpy()[part.a], equal_nan=True)]
    must(not other, f"the open rows are not those this code makes, they differ in {other}: build them again (python -m lives.today build)")
    return len(i)


def attempt(new, folder, panel=2021):
    """The same way on the open people of one panel, whose rows are locked with a made-up key first. The bench of open people is built again without them."""
    import secrets
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from . import bench, movers, sipp
    from .official_sipp import Locker
    folder, key, decides = Path(folder), secrets.token_bytes(32), tried(what_decides(new))
    own(EXAM)
    folder.mkdir(parents=True, exist_ok=True)
    link_open_years(EXAM / "cps")
    for like, one, name in ((f"{OPEN}/sipp_open.parquet", panel, "tried.enc"), (today.FRESH, 2024, "tried_fresh.enc")):
        source, lock = pq.ParquetFile(like), None
        for k in range(source.num_row_groups):
            t = source.read_row_group(k)
            t = t.filter(pc.equal(t["SPANEL"], pa.scalar(one, t["SPANEL"].type)))
            if len(t):
                lock = lock or Locker(folder / name, t.schema, key)
                lock.add(t)
        lock.close()
    people, waves = sipp.load(OPEN)
    field = sipp.fieldwork(OPEN)
    theirs = set(field.pid[field.year - field.wave + 1 == panel])
    rest, open_ = ~people.pid.isin(theirs), str(folder / "open")
    bench.build(people[rest].reset_index(drop=True), waves[waves.pid.isin(people.pid[rest])].reset_index(drop=True), [c for c in waves if c.startswith(("x_", "own_"))], keep=open_)
    first = field[(field.wave == 1) & ~field.pid.isin(theirs)].set_index("pid").year
    w = movers.weights(people[rest], waves[waves.pid.isin(people.pid[rest])], field[~field.pid.isin(theirs)], {int(y) + 3: cps.march(int(y) + 3) for y in np.unique(first)})
    (w / w.groupby(first.reindex(w.index).to_numpy()).transform("mean")).rename("weight").reset_index().to_parquet(f"{open_}/pair_weight.parquet", index=False)
    if not Path(open_, "rivals").exists():
        Path(open_, "rivals").symlink_to(Path(today.NOW, "rivals"))
    today.NOW, today.now.__defaults__ = open_, (open_,)
    out = held(today.Locked(folder / "tried.enc", key), today.Locked(folder / "tried_fresh.enc", key, today.FRESH), {"now": (str(NOW_ON_PAGE), "xgbold"), "new": (str(new), "xgb")}, folder / "rows", (2018, 2019, 2023, 2024), ((2018, 2023), (2019, 2024)),
               ((2018, 2024), (2019, 2024)), folder / "tried.json")
    print("the rows that went through the lock are those the fits learned from:", the_same_rows(bench.load(f"{DATA}/bench4"), bench.load(str(folder / "rows"))))
    json.dump(dict(when=clock(), sha256=decides), open(TRIED, "w"), indent=1)      # `freeze` asks for it
    return out


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    dict(freeze=freeze, look=look_ahead, open=opening, repeat=repeat, **{"try": lambda new=NOW_ON_PAGE, folder=EXAM / "try": attempt(new, folder)})[what](*more)
