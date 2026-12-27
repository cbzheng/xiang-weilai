# Fitting it again

No person's record is kept with this project. The survey files are free, and these steps lead from them to `page/model.json`. They are written for the shell, from the folder `future-self`. They need Python 3.13, Node 22 for the page's own checks, 9 GB of disk (6 of them for the Python packages) and 8 GB of memory, and take about half an hour without the downloads. No graphics card is needed. They were tried out from the raw files on 26 December 2026: the open files and the rows came out the same, byte for byte.

**1. Set up.** `LIFE_HOME` is any folder outside the repository. The three lists say which of the surveys' questions are used.

```bash
pip install -r requirements.txt
export LIFE_HOME=~/lifework
mkdir -p $LIFE_HOME/sealed/raw $LIFE_HOME/data/open
cp lives/columns/*.csv $LIFE_HOME/data/open/
```

**2. Download the three surveys** from the National Longitudinal Surveys, each with everything in it. Their fingerprints are in `results/seal_manifest.json`.

```bash
cd $LIFE_HOME/sealed/raw
curl -O https://nlsinfo.org/cohort-data/nlsy79_all_1979-2022.zip
curl -O https://nlsinfo.org/cohort-data/nlsy97_all_1997-2023.zip
curl -O https://nlsinfo.org/cohort-data/nlscya_all_1979-2020.zip
cd -
```

**3. Make the same split.** The key stands in `results/seal_manifest.json` once every test is over. With it the same fifth of families is kept out as on 25 December 2026, and the open files come out the same. The rest is written to a locked file. This also writes new entries into `results/seal_manifest.json`; leave them there until step 4 is done, then take the old file back with git.

```bash
export SEAL_KEY=$(python -c "import json; print(json.load(open('results/seal_manifest.json'))['key'])")
for s in 79 97 ya; do python -m lives.official codebook $s && python -m lives.official seal $s --checked --again; done
```

**4. Make the rows.** The second line adds the interviews of the children's group up to 2020, which were opened for the second test, and marks who is kept out.

```bash
LIFE_BENCH=$LIFE_HOME/data/bench3 python -m lives.bench build children
python -m lives.open_exam --children
```

**5. Fit the page's model and write the page's figures.**

```bash
LIFE_BENCH=$LIFE_HOME/exam2 python -m lives.run_small export page/model.json page/words.json young ageonly
python page/make_status.py
python -m pytest tests && node --test tests/talk.test.mjs
```

**6. The third round: young adults of today** (`PROTOCOL.md`, items 80 to 87). SIPP is the Census Bureau's survey, the CPS its monthly survey of 60,000 households; both are free. The files are 1.6 and 1.5 GB, what is read from them needs 4 GB more, and the steps take about two hours.

```bash
python -m lives.official_sipp fetch
python -m lives.official_sipp seal --again && python -m lives.official_sipp fresh --again
python -m lives.cps 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024
python -m lives.bench open $LIFE_HOME/exam2 $LIFE_HOME/data/bench3o
python -m lives.today build
python -m lives.today tune work moreschool student married partner newchild owner poorhealth pay income
python -m lives.today rivals
python -m lives.today new $LIFE_HOME/new/model.json
```

The last line writes the version that also learned from SIPP, as a file for the page. `python -m lives.open_today try` goes through the exam with open people whose rows are locked with a made-up key; `open` is the exam itself and needs the real one.

The same rows now always give the same file. The fit on the page was made with two threads, before this was known to matter, so a new one differs from it a little: on 300 made-up people a chance by 0.4 points at most, hourly pay by 1% and household income by 1.5%.

## Before you change the model

- The kept-out fifth of all three groups has been used for testing. A changed model needs people or years it has not met. What nobody has looked at: the interviews after 2016 of the open people in the NLSY79 and after 2017 in the NLSY97 (step 3 puts them in the locked files), and any round that comes out later.
- Write down what counts as passing first, in `PROTOCOL.md`, and commit it before anything is opened. Items 57, 59 and 61 show how.
- When the children's survey is held again, score the model on the page on the new round before fitting on it. It would be the first look at how the odds hold for this generation after 2020.
- The settings of every XGBoost it was compared with are in `results/xgboost_settings.json`. The scripts behind the figures that were worked out after the exams are in `keeper/`; `keeper/paths.py` says which need what.
