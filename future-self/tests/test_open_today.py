"""The opening step of the third exam (lives/open_today.py) in a made-up repository: what it checks, in which order, and how it goes on after a stop. The exam
itself is replaced by a stand-in; it is tried in test_today.py. No survey file, no real key."""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
was = os.environ.get("LIFE_CPS")
from lives import open_today, today                                        # noqa: E402
os.environ.pop("LIFE_CPS", None) if was is None else os.environ.update(LIFE_CPS=was)      # open_today moves the CPS folder for its own run only

KEY, RULE = "7c" * 32, "86. **The second contestant.** So many weights.\n    PRACTICE\n87. **What decides.** Less error.\n"


def git(where, *what):
    subprocess.run(["git", "-c", "commit.gpgsign=false", *what], cwd=where, check=True, capture_output=True)


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A repository with a remote, the open files, two locked ones, and stand-ins for the download and for the exam."""
    r, home, mask = tmp_path / "repo", tmp_path / "home", os.umask(0o022)
    for d in ("repo/lives/columns", "repo/talk", "repo/page", "repo/results", "home/open", "home/bench/rivals/xgb", "home/sealed", "home/cps/2024"):
        (tmp_path / d).mkdir(parents=True)
    for n, text in {"lives/one.py": "a = 1", "lives/columns/c.csv": "x", "talk/futures.js": "1", "page/model.json": "{}", "PROTOCOL.md": "85. Before.\n" + RULE}.items():
        (r / n).write_text(text)
    for n in ("open/sipp_open.parquet", "open/sipp_fresh_open.parquet", "bench/m.npy", "sealed/sipp_sealed.enc", "sealed/sipp_fresh_sealed.enc", "cps/2024/mar24pub.dat.gz", "new.json"):
        (home / n).write_text(n)
    for i in range(13 * len(today.TEN)):
        (home / "bench" / "rivals" / "xgb" / f"{i}.json").write_text(str(i))
    print_ = lambda n: {n: hashlib.sha256((home / "sealed" / n).read_bytes()).hexdigest()}
    (r / "results" / "seal_manifest.json").write_text(json.dumps(dict(key_sha256=hashlib.sha256(bytes.fromhex(KEY)).hexdigest(), datasets=dict(
        sipp=dict(sha256=print_("sipp_sealed.enc"), fresh=dict(sha256=print_("sipp_fresh_sealed.enc")))))))
    git(tmp_path, "init", "-q", "--bare", "far.git")
    git(tmp_path, "init", "-q", "-b", "main", "repo")
    git(r, "config", "user.email", "nobody@example.com"), git(r, "config", "user.name", "Nobody"), git(r, "remote", "add", "origin", str(tmp_path / "far.git"))

    def fetch(y, folder, opening=False):                                   # the first lines of the files as the Bureau writes them
        assert opening
        (Path(folder) / str(y)).mkdir(parents=True, exist_ok=True)
        with gzip.open(f"{folder}/{y}/mar{y % 100}pub.dat.gz", "wb") as f:
            f.write(f"{'1' * 15} 3{y - seen['off']}".encode())
        with zipfile.ZipFile(f"{folder}/{y}/asecpub{y % 100}csv.zip", "w") as z:
            z.writestr(f"hhpub{y % 100}.csv", f"H_SEQ,H_YEAR\n1,{y}\n")
        seen["fetched"].append(y)

    def exam(sipp, fresh, models, folder, years, ahead, beside, file):
        seen["held"].append(dict(key="SEAL_KEY" in os.environ, mark=(folder / "opened").exists(), book=open_today.OPENED.exists(), models=models, mode=folder.stat().st_mode & 0o777))
        if seen["stop"]:
            raise RuntimeError("something stopped the run")
        Path(file).write_text("{}")

    seen, exam3 = dict(fetched=[], held=[], stop=False, off=0), home / "exam3"
    for n, v in dict(ROOT=r, FROZEN=r / "results/today_frozen.json", RESULT=r / "results/today.json", OPENED=r / "results/today_opened.json", MANIFEST=r / "results/seal_manifest.json",
                     NOW_ON_PAGE=r / "page/model.json", SEALED=home / "sealed", OPEN=str(home / "open"), OPEN_CPS=str(home / "cps"), EXAM=exam3, TRIED=exam3 / "tried.json", held=exam, ROOM=1).items():
        monkeypatch.setattr(open_today, n, v)
    monkeypatch.setattr(today, "NOW", str(home / "bench"))
    monkeypatch.setattr(open_today.cps, "fetch", fetch)
    monkeypatch.setattr(today, "Locked", lambda path, key, like=None: (Path(path).name, key.hex()))
    ticks = iter(range(10 ** 6))
    monkeypatch.setattr(open_today, "clock", lambda: f"2026-12-27 {(t := next(ticks)) // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d} UTC")
    p = type("Place", (), dict(r=r, home=home, new=str(home / "new.json"), seen=seen, key=lambda self, k=KEY: monkeypatch.setenv("SEAL_KEY", k)))()
    p.key()
    yield p
    os.umask(mask)


def commit(p, push=True):
    git(p.r, "add", "-A"), git(p.r, "commit", "-qm", "x", "--allow-empty")
    if push:
        git(p.r, "push", "-q", "origin", "main")


def go_through_try(p):
    """What a finished `try` leaves behind."""
    open_today.own(open_today.EXAM)
    open_today.TRIED.write_text(json.dumps(dict(sha256=open_today.tried(open_today.what_decides(p.new)))))


def ready(p):
    (p.r / "PROTOCOL.md").write_text("85. Before.\n" + RULE.replace("    PRACTICE\n", ""))
    go_through_try(p)
    commit(p)
    open_today.freeze(p.new)
    commit(p)


def stops(words, do, *more):
    with pytest.raises(SystemExit, match=words):
        do(*more)


def test_freeze_wants_a_finished_rule_committed_code_and_a_trial_of_this_very_code(place):
    commit(place)
    stops("practice figures", open_today.freeze, place.new)
    (place.r / "PROTOCOL.md").write_text("85. Before.\n" + RULE.replace("    PRACTICE\n", ""))
    stops("not committed", open_today.freeze, place.new)
    commit(place)
    stops("not gone through `try`", open_today.freeze, place.new)
    go_through_try(place)
    (place.r / "lives" / "one.py").write_text("a = 2")
    commit(place)
    stops("not gone through `try`.*code/lives/one.py", open_today.freeze, place.new)
    go_through_try(place)
    open_today.freeze(place.new)
    book = json.loads(open_today.FROZEN.read_text())
    assert {"rule/items 86 and 87", "model/now", "model/new", "locked/sipp_sealed.enc", "locked/sipp_fresh_sealed.enc", "open rows/m.npy", "version/xgboost", "cps/2024/mar24pub.dat.gz"} <= set(book["sha256"])
    (place.home / "bench" / "rivals" / "xgb" / "0.json").unlink()
    stops("fits of XGBoost instead of", open_today.freeze, place.new)


def test_nothing_is_fetched_or_opened_unless_all_is_as_frozen(place):
    def unlike(file, words):
        text = Path(file).read_text()
        Path(file).write_text(text + "9")
        commit(place)
        place.key()
        stops(words, open_today.opening, place.new)
        Path(file).write_text(text)
        commit(place)

    ready(place)
    place.key("00" * 32)
    stops("not the key", open_today.opening, place.new)
    unlike(place.r / "lives" / "one.py", "code/lives/one.py")
    unlike(place.r / "PROTOCOL.md", "rule/items 86 and 87")
    unlike(place.home / "new.json", "model/new")
    unlike(place.home / "bench" / "rivals" / "xgb" / "3.json", "rivals/xgb/3.json")
    unlike(place.home / "bench" / "m.npy", "open rows/m.npy")
    unlike(place.home / "sealed" / "sipp_sealed.enc", "locked/sipp_sealed.enc")
    place.key()
    (place.r / "talk" / "futures.js").write_text("2")
    stops("not committed", open_today.opening, place.new)
    (place.r / "talk" / "futures.js").write_text("1")
    commit(place, push=False)
    place.key()
    stops("not pushed", open_today.opening, place.new)
    git(place.r, "push", "-q", "origin", "main")
    place.key()
    stops("nothing has been opened that could be opened again", open_today.opening, place.new, "again")
    assert not place.seen["fetched"] and not place.seen["held"] and not (open_today.EXAM / "opened").exists() and not open_today.OPENED.exists()


def test_an_item_after_the_rule_does_not_change_it(place):
    ready(place)
    with open(place.r / "PROTOCOL.md", "a") as f:
        f.write("88. Something logged later.\n")
    commit(place)
    open_today.opening(place.new)
    assert len(place.seen["held"]) == 1


def test_opened_once_and_the_key_goes_no_further(place, capsys):
    ready(place)
    open_today.opening(place.new)
    (held,), book = place.seen["held"], json.loads(open_today.OPENED.read_text())
    assert held == dict(key=False, mark=True, book=True, mode=0o700, models=dict(now=(str(open_today.NOW_ON_PAGE), "xgbold"), new=(place.new, "xgb")))
    assert place.seen["fetched"] == [2025, 2026] and list(book["openings"][0]["sha256"]) == ["cps/2025/asecpub25csv.zip", "cps/2025/mar25pub.dat.gz", "cps/2026/asecpub26csv.zip", "cps/2026/mar26pub.dat.gz"]
    assert not any(KEY.encode() in f.read_bytes() for top in (place.r, place.home) for f in top.rglob("*") if f.is_file()) and KEY not in capsys.readouterr().out
    place.key()
    stops("held already", open_today.opening, place.new)
    stops("held already", open_today.freeze, place.new)


def test_after_a_stop_only_code_may_change(place):
    ready(place)
    place.seen["stop"] = True
    with pytest.raises(RuntimeError):
        open_today.opening(place.new)
    place.key()
    stops("opened before", open_today.opening, place.new)
    stops("freeze again first", open_today.opening, place.new, "again")
    (place.r / "lives" / "one.py").write_text("a = 3")
    text = (place.home / "new.json").read_text()
    (place.home / "new.json").write_text("another model")
    go_through_try(place)
    commit(place)
    stops("only code may change, not .*model/new", open_today.freeze, place.new)
    (place.home / "new.json").write_text(text)
    stops("not gone through `try`", open_today.freeze, place.new)
    go_through_try(place)
    open_today.freeze(place.new)
    commit(place)
    place.seen["stop"] = False
    place.key()
    open_today.opening(place.new, "again")
    frozen, book = (json.loads(f.read_text()) for f in (open_today.FROZEN, open_today.OPENED))
    assert [s["repaired"] for s in frozen["after_a_stop"]] == [["code/lives/one.py"]] and len(book["openings"]) == 2 and len(place.seen["held"]) == 2
    place.key()
    stops("held already", open_today.opening, place.new, "again")


def test_files_of_another_month_stop_the_run(place):
    ready(place)
    place.seen["off"] = 1
    stops("another month", open_today.opening, place.new)
    assert not place.seen["held"]


def test_what_is_downloaded_is_what_is_read(tmp_path):
    say = "from lives import open_today as o, cps; print(cps.FOLDER == str(o.EXAM / 'cps'), cps.march.__defaults__[0] == cps.FOLDER, o.EXAM.exists())"
    out = subprocess.run([sys.executable, "-B", "-c", say], cwd=Path(__file__).resolve().parents[1], env=os.environ | dict(TODAY_DIR=str(tmp_path / "exam3")), capture_output=True, text=True, check=True).stdout
    assert out.split() == ["True", "True", "False"]
