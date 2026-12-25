# A hundred of you, five years on

A future self people can talk to, backed by a model fitted to people who were followed for decades. It speaks as a hundred likely futures with odds, never as one prophecy. Part of the Future U project. It stands alone: nothing in the rest of this repository uses it, and it changes nothing there.

## How it works

1. **The life model** (`lives/`) learns from long-running surveys how people's lives moved over about five years, and gives a chance for each yes/no outcome and a range for each amount.
2. **A small version** of it is exported as plain numbers and runs in the browser from a short form. Nothing typed there leaves the page for this step.
3. **A hundred futures** are drawn from it (`talk/futures.js`). Their counts equal the model's chances, so every statement can be counted.
4. **The voice** (`talk/voice.js`) is written by a language model that never writes a figure: it writes codes such as `[[work]]`, and the page prints "88 of us". Each draft is read by `talk/check.js` before anyone sees it. A draft with a hand-written figure, an invented event, a name nobody gave, or a promise is sent back; after two failures a short fixed answer is used. When a child is on the way, no odds are given on it and nobody raises a loss.
5. **Distress and death** are handled by fixed text in `talk/care.js`, before the language model is asked. It never gives a date or age of death.

## Where it stands

25 December 2026: the code is frozen and the sealed exam is about to be run, once. Practice results and the rules for passing are in `PROTOCOL.md`, log items 40 and 41. The exam's outcome will be written here, whatever it is.

## What is where

| Path | What |
|---|---|
| `PROTOCOL.md` | How it is judged, written before any modelling |
| `lives/panel.py` | The one shape every survey is turned into |
| `lives/soep.py`, `lives/yowie.py` | Loaders: German SOEP (tried on made-up data only, for a person to run by hand once DIW allows it); the retired first extract |
| `lives/pairs.py`, `lives/score.py` | Forecasting rows and scoring |
| `lives/bench.py` | The practice bench: open people only, a fifth of families kept for scoring, forecasts as of past years |
| `lives/run_trees.py`, `run_seq.py`, `blend.py` | The two members of the large model and how they are weighted |
| `lives/run_icl.py` | A third member that was tried and left out, because it added nothing |
| `lives/run_xgb.py` | The tuned XGBoost it has to beat |
| `lives/run_small.py` | The model behind the page |
| `lives/own.py`, `lives/exam.py` | The test against people's own forecasts; the sealed exam |
| `lives/nlsy79.py`, `lives/nlsy97.py`, `lives/official.py`, `lives/open_exam.py` | Loaders for the official files; the keeper's extraction and opening |
| `lives/model.py`, `lives/xgb.py`, `lives/small.py`, `lives/link.py` | The large model, the XGBoost it has to beat, the small in-page model, and how outcomes move together |
| `lives/seal.py`, `results/seal_manifest.json` | The sealed fifth of families and the latest years |
| `talk/` | The conversation, usable with any language model: `speak({facts, history, message, ask})` |
| `page/` | The page |
| `tests/` | `node --test tests/talk.test.mjs`, `pytest tests` |
| `docs/` | Published markers, the questions in which people forecast their own lives, how to get SOEP |

## Connecting it to the study platform later

`talk/` has no dependencies and does not know about the page. Give `speak()` a function that takes a list of `{role, content}` turns and returns text, and it returns the checked reply. `futures.js` needs only `page/model.json`.

## Data

No person's record is in this repository or in the page. Source: Bureau of Labor Statistics, U.S. Department of Labor, National Longitudinal Survey of Youth 1979 cohort, 1979-2022, and 1997 cohort, 1997-2023, produced and distributed by the Center for Human Resource Research (CHRR), The Ohio State University. The files come from the survey's own site. A first draft used the NLSY79 extract in the R package `yowie` (D. Amaliah, D. Cook, E. Tanaka, K. Hyde and N. Tierney); nothing on the page rests on it now.
