"""The third exam, for the keeper: the locked people of SIPP and the Marches of 2025 and 2026 are opened here, once (PROTOCOL.md, items 80 to 87).

    python -m lives.open_today freeze <new model.json>    fingerprints of everything that decides the outcome, into results/today_frozen.json; no key needed
    python -m lives.open_today try                        the whole way on open people of one panel, locked with a made-up key: does it run?
    SEAL_KEY=... python -m lives.open_today open <new model.json>

`open` stops before anything is unlocked if the key, a locked file, the code, a model or a rival is not what was frozen, or if there is a result already.
Rows of the exam stay in the folder TODAY_DIR; only group figures leave it, in results/today.json.
"""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from .where import DATA, HOME, OPEN

EXAM = Path(os.environ.get("TODAY_DIR", f"{HOME}/exam3"))
OPEN_CPS = os.environ.get("LIFE_CPS", f"{HOME}/cps")
os.environ["LIFE_CPS"] = str(EXAM / "cps")                                # what is downloaded today stays in the exam's folder; the open years are linked there
from . import cps, today                                                  # noqa: E402  (they read the folder's name when they are imported)
from .seal import MANIFEST, must, read_key                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FROZEN, RESULT, SEALED = ROOT / "results" / "today_frozen.json", ROOT / "results" / "today.json", Path(HOME) / "sealed"
YEARS, BESIDE = (2019, 2020, 2021, 2022, 2025, 2026), ((2018, 2023), (2020, 2025))
NOW_ON_PAGE = ROOT / "page" / "model.json"


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
    return h.hexdigest()


def what_decides(new) -> dict:
    """The code, both models, the rivals, and the open rows that baselines and weights are made from."""
    files = {f"code/{p.relative_to(ROOT)}": p for d, kind in (("lives", "*.py"), ("talk", "*.js"), ("lives/columns", "*.csv")) for p in sorted((ROOT / d).glob(kind))}
    files |= {"model/now": NOW_ON_PAGE, "model/new": Path(new)}
    files |= {f"rivals/{p.parent.name}/{p.name}": p for p in sorted(Path(today.NOW, "rivals").glob("*/*.json"))}
    files |= {f"open rows/{p.name}": p for p in sorted(Path(today.NOW).glob("*")) if p.is_file()}
    files |= {f"open files/{n}": Path(OPEN, n) for n in ("sipp_open.parquet", "sipp_fresh_open.parquet")}
    files |= {f"cps/{p.parent.name}/{p.name}": p for y in (2019, 2020, 2021, 2022, 2023, 2024) for p in sorted(Path(OPEN_CPS, str(y)).glob("*"))}
    return {n: sha(p) for n, p in files.items()}


def freeze(new):
    must(not RESULT.exists(), "the exam has been held already")
    rivals = list(Path(today.NOW, "rivals").glob("*/*.json"))
    must(len(rivals) == 2 * 6 * len(today.TEN), f"{len(rivals)} fits of XGBoost instead of {12 * len(today.TEN)}: run python -m lives.today rivals")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    must(not subprocess.run(["git", "status", "--porcelain", "--", "lives", "talk", "page"], cwd=ROOT, capture_output=True, text=True).stdout, "there are changes that are not committed")
    json.dump(dict(about="Fingerprints of everything that decides the third exam (PROTOCOL.md, item 87), taken before the opening. Written by lives/open_today.py.",
                   when=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), commit=commit, sha256=what_decides(new)), open(FROZEN, "w"), indent=1)
    print("frozen", len(json.load(open(FROZEN))["sha256"]), "files at", commit)


def link_open_years(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for y in range(2014, cps.SEALED):
        if Path(OPEN_CPS, str(y)).exists() and not (folder / str(y)).exists():
            (folder / str(y)).symlink_to(Path(OPEN_CPS, str(y)))


def held(sipp, fresh, models, folder, years, ahead, beside, file):
    """The exam from the locked files on. sipp, fresh: readers of the locked files."""
    import pandas as pd
    import pyarrow.parquet as pq
    today.build(sipp, str(folder), opening=True)
    print("rows of the exam written", flush=True)
    table = today.marches(*years, opening=True)
    met = pd.concat([today.first_met(OPEN, pq.ParquetFile(today.FRESH)), *([today.first_met(fresh)] if fresh is not None else [])], ignore_index=True)
    return today.exam(str(folder), models, table, str(file), ahead, met, beside)


def opening(new):
    must(not RESULT.exists() and not (EXAM / "opened").exists(), "the exam has been held already")
    key, m, frozen = read_key(), json.load(open(MANIFEST)), json.load(open(FROZEN))
    must(hashlib.sha256(key).hexdigest() == m["key_sha256"], "this is not the key")
    is_, was = what_decides(new), frozen["sha256"]
    must(is_ == was, f"not as frozen: {sorted(k for k in set(is_) | set(was) if is_.get(k) != was.get(k))[:9]}")
    s = m["datasets"]["sipp"]
    for name, print_ in (("sipp_sealed.enc", s["sha256"]), ("sipp_fresh_sealed.enc", s["fresh"]["sha256"])):
        must(sha(SEALED / name) == print_[name], f"{name} is not the file that was locked")
    link_open_years(EXAM / "cps")
    for y in (2025, 2026):
        cps.fetch(y, str(EXAM / "cps"), opening=True)
    print("everything is as frozen on", frozen["when"], "at", frozen["commit"], flush=True)
    (EXAM / "opened").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    held(today.Locked(SEALED / "sipp_sealed.enc", key), today.Locked(SEALED / "sipp_fresh_sealed.enc", key, today.FRESH), {"now": (str(NOW_ON_PAGE), "xgbold"), "new": (str(new), "xgb")},
         EXAM, YEARS, today.AHEAD, BESIDE, RESULT)
    print("the figures are in", RESULT)


def attempt(new, folder, panel=2021):
    """The same way on the open people of one panel, whose rows are locked with a made-up key first. The bench of open people is built again without them."""
    import secrets
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from . import bench, movers, sipp
    from .official_sipp import Locker
    folder, key = Path(folder), secrets.token_bytes(32)
    folder.mkdir(parents=True, exist_ok=True)
    source, lock = pq.ParquetFile(f"{OPEN}/sipp_open.parquet"), None
    for k in range(source.num_row_groups):
        t = source.read_row_group(k)
        t = t.filter(pc.equal(t["SPANEL"], pa.scalar(panel, t["SPANEL"].type)))
        if len(t):
            lock = lock or Locker(folder / "tried.enc", t.schema, key)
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
    out = held(today.Locked(folder / "tried.enc", key), None, {"now": (str(NOW_ON_PAGE), "xgbold"), "new": (str(new), "xgb")}, folder / "rows", (2018, 2019, 2023, 2024), ((2018, 2023), (2019, 2024)),
               ((2018, 2024), (2019, 2024)), folder / "tried.json")
    was, C = today.bench.load(f"{DATA}/bench4"), today.now(str(folder / "rows"))      # the way through the lock changes nothing
    a, b = (pd.Series(np.nan_to_num(B.Y["income"], nan=-1.), index=pd.MultiIndex.from_arrays([B.pid, B.ya, B.yb])) for B in (was, C))
    assert len(b) and (a.reindex(b.index) == b).all(), "the locked rows came out different"
    print("the rows that went through the lock are those of the open bench:", len(b))
    return out


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    link_open_years(EXAM / "cps") if what == "try" else None
    dict(freeze=freeze, open=opening, **{"try": lambda new=NOW_ON_PAGE, folder=EXAM / "try": attempt(new, folder)})[what](*more)
