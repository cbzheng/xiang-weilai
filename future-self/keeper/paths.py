"""The keeper's scripts: group figures worked out after the exams, by the agent who alone could read the sealed people. Run from the folder future-self,
as python keeper/<name>.py, with LIFE_HOME set as in docs/run-again.md. They read the exam folders and write into KEEPER_OUT ($LIFE_HOME/exam_log unless set).

    python -m lives.nation, then young_sample.py, then nation_check.py     who belongs to the nationally representative part, the sealed people included:
                                 exam2/representative.npz and exam2/nation_sealed.parquet. lives.look and lives.levels parts need the second one
    age_averages.py              results/age_averages.json: needs only the rows of step 4
    young_country.py             results/young_country.json: the same
    look_more.py                 results/look_more.json: the same, and Node
    choices_open.py              results/choices_open.json: needs the kept fits of lives/levels.py (exam2/levels*)
    young_extra_file.py, young_parts.py, young_large_extra_file.py         results/young_extra.json, young_parts.json, young_large_extra.json: need the
                                 forecasts of the second exam (exam2/young, from lives/young.py)
    after_exam.py                results/after_exam.json: needs the first exam's folder with its forecasts (exam/out)

    today_recount.py, then today_after.py and today_groups.py              results/today_recount.json, today_after.json and today_groups.json: need the
                                 third exam's folder (exam3), and Node; the last one the raw files of SIPP too

young_recount.py, data.py, score.py and earnings.py are imported by the others: the keeper's own reading and scoring, written without the project's code.
Four scripts take an earlier page/model.json from the history of this repository (commits 1ca9955 and 5cc62e8, and f56f945 for the third exam)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, HERE]
sys.dont_write_bytecode = True
from lives.where import DATA, HOME

EXAM, EXAM2, RAW, OPEN = f"{HOME}/exam", f"{HOME}/exam2", f"{HOME}/sealed/raw", f"{DATA}/open"
RESULTS = f"{REPO}/results"                                  # what the tests printed; read, never written
OUT = os.environ.get("KEEPER_OUT", f"{HOME}/exam_log")       # what these scripts write
os.makedirs(OUT, exist_ok=True)


def page_at(commit, file):
    """page/model.json as it was at an earlier commit, written to `file`. Returns the file's name."""
    old = subprocess.run(["git", "-C", REPO, "show", f"{commit}:future-self/page/model.json"], check=True, capture_output=True, text=True).stdout
    with open(file, "w") as f:
        f.write(old)
    return file
