# Fitting it again

No person's record is kept with this project. The survey files are free, and these steps lead from them to `page/model.json`. They are written for the shell, from the folder `future-self`. They need Python 3.13, Node 22 for the page's own checks, 18 GB of disk (6 of them for the Python packages) and 16 GB of memory, and take about four hours without the downloads. No graphics card is needed. Steps 1 to 5 were tried out from the raw files on 26 December 2026: the open files and the rows came out the same, byte for byte.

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

**3. Make the same split.** The key stands under `key` in `results/seal_manifest.json`, now that every test is over. With it the same fifth of families is kept out as on 25 December 2026, and the open files come out the same. The rest is written to a locked file. This also writes new entries into `results/seal_manifest.json`; leave them there until step 4 is done, then take the old file back with git.

```bash
export SEAL_KEY=$(python -c "import json; print(json.load(open('results/seal_manifest.json'))['key'])")
for s in 79 97 ya; do python -m lives.official codebook $s && python -m lives.official seal $s --checked --again; done
```

**4. Make the rows.** The second line adds the interviews of the children's group up to 2020, which were opened for the second test, and marks who is kept out.

```bash
LIFE_BENCH=$LIFE_HOME/data/bench3 python -m lives.bench build children
python -m lives.open_exam --children
```

**5. The model that stood on the page until 27 December 2026**, if you want it. It is `now` in the third exam and learned from the three older surveys alone.

```bash
LIFE_BENCH=$LIFE_HOME/exam2 python -m lives.run_small export $LIFE_HOME/before.json page/words.json young ageonly
```

**6. The model on the page**, which also learned from young adults of today (`PROTOCOL.md`, items 80 to 90). SIPP is the Census Bureau's survey, the CPS its monthly survey of 60,000 households; both are free. The files are 1.6 and 1.2 GB, what is read from them needs 4 GB more. The XGBoosts are needed for the exam only; `tune` takes the longest.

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

The last line writes the file. It takes from the present `page/model.json` how outcomes move together, how people who gave a guess fared, and the averages from 36 on. Then put it on the page, write the page's figures and run the checks:

```bash
cp $LIFE_HOME/new/model.json page/model.json
python page/make_status.py
python -m pytest tests && node --test tests/talk.test.mjs
```

`python -m lives.open_today try $LIFE_HOME/new/model.json` goes through the third exam with open people whose rows are locked with a made-up key. `open` was the exam itself and runs only once. With the key in `SEAL_KEY`, as in step 3, the next line works the exam out again and says which numbers differ from `results/today.json`. It downloads the Marches of 2025 and 2026 too and takes about half an hour.

```bash
python -m lives.open_today repeat
```

The same rows give the same file. The model on the page was fitted a second time from them on 27 December 2026 and came out the same, byte for byte, and `repeat` gave every number of the third exam again. (The model of step 5 was fitted with two threads, before this was known to matter, so a new fit differs from it a little.)

## Before you change the model

- The kept-out people of all four surveys and the Marches up to 2026 have been used for testing. A changed model needs people or years it has not met. What nobody has looked at: the interviews after 2016 of the open people in the NLSY79 and after 2017 in the NLSY97 (step 3 puts them in the locked files), and whatever comes out later. SIPP adds a year of interviews each year: people first met in 2023 are asked a fourth time in 2026.
- Write down what counts as passing first, in `PROTOCOL.md`, and commit it before anything is opened. Items 57, 59, 61 and 87 show how.
- When SIPP's interviews of 2026 or a new round of the children's survey come out, score the model on the page on them before fitting on them.
- XGBoost with the same rows did as well as the model on the page in the third exam. A new model should be set against it from the start, taught by the same rows with the same weights.
- The settings of every XGBoost it was compared with are in `results/xgboost_settings.json`. The scripts behind the figures that were worked out after the exams are in `keeper/`; `keeper/paths.py` says which need what.
