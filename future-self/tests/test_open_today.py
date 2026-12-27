"""The opening step of the third exam (lives/open_today.py) in a made-up repository: what it checks, in which order, and how it goes on after a stop. The exam
itself is replaced by a stand-in; it is tried in test_today.py. No survey file, no real key."""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import types
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
was = os.environ.get("LIFE_CPS")
from lives import bench, open_today, today                                 # noqa: E402
import fake_lives                                                         # noqa: E402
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
        Path(file).write_text(json.dumps(dict(the_new_model_takes_the_page=seen["takes"])))

    def look(new, file, now):
        seen["looked"].append((new, now))
        return dict(about="x", takes_the_page=False, representative=dict(people=886, new_against_now=dict(pooled={"from": -1., "to": seen["to"], "clearly_worse": seen["worse"]})))

    seen, exam3 = dict(fetched=[], held=[], looked=[], stop=False, off=0, to=.4, worse=False, takes=True), home / "exam3"
    for n, v in dict(ROOT=r, FROZEN=r / "results/today_frozen.json", RESULT=r / "results/today.json", OPENED=r / "results/today_opened.json", LOOKED=r / "results/today_look.json", MANIFEST=r / "results/seal_manifest.json",
                     NOW_ON_PAGE=r / "page/model.json", SEALED=home / "sealed", OPEN=str(home / "open"), OPEN_CPS=str(home / "cps"), EXAM=exam3, TRIED=exam3 / "tried.json", held=exam, ROOM=1).items():
        monkeypatch.setattr(open_today, n, v)
    monkeypatch.setattr("lives.look.look", look)
    monkeypatch.setenv("YOUNG_DIR", str(home / "exam2"))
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


def ready(p, look=True):
    (p.r / "PROTOCOL.md").write_text("85. Before.\n" + RULE.replace("    PRACTICE\n", ""))
    go_through_try(p)
    commit(p)
    open_today.freeze(p.new)
    if look:
        open_today.look_ahead(p.new)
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


def test_the_look_at_five_years_ahead_comes_after_the_freeze_and_once(place):
    commit(place)
    stops("freeze these two files first", open_today.look_ahead, place.new)
    ready(place, look=False)
    stops("look at the two files five years ahead first", open_today.opening, place.new)
    open_today.look_ahead(place.new)
    (look,) = json.loads(open_today.LOOKED.read_text())
    assert look["not_worse"] and "takes_the_page" not in look and look["sha256"] == open_today.models(json.loads(open_today.FROZEN.read_text())["sha256"])
    stops("looked at already", open_today.look_ahead, place.new)
    place.key()
    stops("not committed", open_today.opening, place.new)
    commit(place)
    place.key()
    open_today.opening(place.new)
    assert place.seen["looked"] == [(place.new, str(open_today.NOW_ON_PAGE))] and len(place.seen["held"]) == 1


@pytest.mark.parametrize("takes, to, worse, page", [(True, .4, False, True), (True, 0., False, True), (True, -0., True, False), (False, .4, False, False)])
def test_the_page_changes_only_if_the_look_allows_it_too(place, takes, to, worse, page):
    place.seen.update(takes=takes, to=to, worse=worse)
    ready(place)
    open_today.opening(place.new)
    out = json.loads(open_today.RESULT.read_text())
    assert out["the_new_model_takes_the_page"] is page and out["five_years_ahead"]["not_worse"] is (not worse) and out["five_years_ahead"]["people"] == 886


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


def test_anybody_with_the_key_can_repeat_the_exam(place, monkeypatch, capsys):
    ready(place)
    monkeypatch.setattr(open_today, "TESTED", open_today.git("rev-parse", "HEAD"))
    open_today.opening(place.new)
    (place.r / "page" / "model.json").write_text('{"another": 1}')       # the page has moved on since; nothing is committed or frozen for this
    place.key("00" * 32)
    stops("not the key", open_today.repeat)
    place.key()
    before = open_today.RESULT.read_text()
    open_today.repeat(open_today.NOW_ON_PAGE)
    models = place.seen["held"][1]["models"]
    assert Path(models["now"][0]).read_text() == "{}" and models["new"] == (str(open_today.NOW_ON_PAGE), "xgb")
    assert "numbers that are not those of results/today.json: 0" in capsys.readouterr().out and open_today.RESULT.read_text() == before and "SEAL_KEY" not in os.environ


def test_what_differs_is_named():
    was = dict(a=1., b=dict(c=[2, 3.5], d="text"), e=None)
    assert open_today.far(was, was) == {} and open_today.far(was, dict(a=1., b=dict(c=[2, 3.6], d="other"))) == {"/b/c[1]": (3.5, 3.6)} and open_today.far(was, dict(b=dict(c=[2]))) == {"/a": (1., None), "/b/c[1]": (3.5, None)}


def test_files_of_another_month_stop_the_run(place):
    ready(place)
    place.seen["off"] = 1
    stops("another month", open_today.opening, place.new)
    assert not place.seen["held"]


def test_rows_that_another_version_made_are_named(tmp_path):
    people, waves = fake_lives.sipp(600, 7, 3_000_001)
    some = people.pid.isin(people.pid[::3])
    made = lambda name, w, who: bench.build(people[who].reset_index(drop=True), w[w.pid.isin(people.pid[who])].reset_index(drop=True), [], keep=str(tmp_path / name)) and bench.load(str(tmp_path / name))
    whole, part = made("whole", waves, some | True), made("part", waves, some)
    assert open_today.the_same_rows(whole, part) == len(part.pid) > 100
    stops("differ in .*'poorhealth'.*'health", open_today.the_same_rows, whole, made("other", waves.assign(health=waves.health.where(waves.year % 2 == 0)), some))
    stops("pairs went missing", open_today.the_same_rows, part, whole)


def made_up_march(seed, n=6000):
    r = np.random.default_rng(seed)
    yes = lambda p: (r.random(n) < p).astype(float)
    return pd.DataFrame(dict(year=2024, age=r.uniform(15, 45, n), work=np.where(r.random(n) < .01, np.nan, yes(.7)), student=yes(.24), partner=yes(.45), married=yes(.33), owner=yes(.29), athome=yes(.36), kids=yes(.3),
                             youngest=r.uniform(0, 15, n), abroad=yes(.17), woman=yes(.5), weight=np.full(n, 1800.)))


def made_up_panel(seed, year, n=600):
    r = np.random.default_rng(seed)
    v = {k: np.where(r.random(n) < .05, np.nan, r.normal(3, .3, n) if k in ("pay", "income") else r.normal(38, 5, n) if k == "hours" else r.random(n) < .4) for k in today.TEN + today.ALSO}
    return types.SimpleNamespace(judged=np.ones(n, bool), age=r.uniform(16, 36, n), ya=np.full(n, year), kinds={k: "amount" if k in ("pay", "income", "hours") else "chance" for k in v}, today=v, Y=dict(v))


def test_a_question_read_wrongly_stops_the_run_before_any_figure(monkeypatch, capsys):
    known, bench_ = {2024: made_up_march(1), 2022: made_up_march(5)}, made_up_panel(2, 2021)
    monkeypatch.setattr(today, "marches", lambda *y, opening=False: pd.concat([known[k] for k in y]))
    exam = dict(rows=made_up_panel(3, 2022))
    monkeypatch.setattr(today, "now", lambda folder=None: exam["rows"] if folder else bench_)
    new = pd.concat([made_up_march(4).assign(year=2025), made_up_march(6).assign(year=2026)])
    check = lambda table: open_today.read_rightly(table, (2025, 2026), Path("exam"))
    check(new)
    late = new.year == 2026
    for wrong, says in ((new.assign(owner=np.where(late, 1 - new.owner, new.owner)), r"\['owner in the March of 2026'\]"), (new.assign(student=np.nan), "student in the March of 2025', 'student in the March of 2026"),
                        (new.assign(work=np.where(new.age < 18, np.nan, new.work)), "work in the March of 2025"), (new.assign(weight=new.weight / 100), "number of people in the March of 2025")):
        stops(says, check, wrong)
    exam["rows"].Y["pay"] = np.full(600, np.nan)
    stops(r"\['pay, fourth interview, of the panel of 2022'\]", check, new)
    exam["rows"] = made_up_panel(3, 2022)
    exam["rows"].today["poorhealth"] = np.ones(600)
    stops("poorhealth, first interview, of the panel of 2022", check, new)
    assert not any(c.isdigit() for c in capsys.readouterr().out)          # no figure is printed


def test_what_is_downloaded_is_what_is_read(tmp_path):
    say = "from lives import open_today as o, cps; print(cps.FOLDER == str(o.EXAM / 'cps'), cps.march.__defaults__[0] == cps.FOLDER, o.EXAM.exists())"
    out = subprocess.run([sys.executable, "-B", "-c", say], cwd=Path(__file__).resolve().parents[1], env=os.environ | dict(TODAY_DIR=str(tmp_path / "exam3")), capture_output=True, text=True, check=True).stdout
    assert out.split() == ["True", "True", "False"]
