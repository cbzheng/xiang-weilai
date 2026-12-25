# Published markers, checked

Checked 25 December 2026. A dagger (†) marks a figure read only in an extract from a search tool, because this machine could not open the page. Check those against the paper before citing them in print.

## What this means for us

1. **Beating people's own forecasts is a low bar.** In 12 of 14 comparisons I could score from published tables, one flat answer for everyone came closer than people's own forecasts (table in section 7).
2. **The hard opponents are a well-tuned XGBoost, the group average, and people's own forecasts once their usual lean is corrected.** Across 484 outcomes, the best of thousands of models beat a model using one past fact by a median of 0.01 in R².
3. **Our test would go further than these studies.** None of the four prediction studies below held back later years as well as people, and I saw no check of a range for each person in any of them. I also found no published check of the NLSY97 five-year chances we plan to use.
4. **People's plans still carry information.** In a Dutch study of births, two questions about plans did as well as or better than 62% of the 69 models entered.
5. **I found no future-self study or product that states odds or was checked against real lives.** Later MIT work found that a single future self pulls people toward the option it shows, which supports always showing a range.

**Words used.** *NLSY79, NLSY97*: US studies that have followed the same people since 1979 and 1997. *SOEP*: the German one, since 1984. *Squared error*: the gap between forecast and outcome, squared, then averaged; lower is better. *R²*: 1 is a perfect forecast, 0 is no better than giving everyone the average, below 0 is worse. *XGBoost*: a standard method that combines many small decision trees. *F1*: a score from 0 to 1 for picking out the people an event happens to.

## 1. Schwandt on life satisfaction: holds, but the percentages are averages

**Confirmed**
- 132,609 five-year forecasts matched to outcomes, from 23,161 people aged 17 to 85† in SOEP. “These errors are large, ranging from 9.8% at age 21 to -4.5% at age 68” (abstract).
- Forecast minus outcome, in points on the 0-10 scale: +0.685 at 21, -0.046 at 55 (-0.7%), -0.308 at 68† (age table, November 2013 draft).
- Each forecast is compared with the same person's answer five years later†. Dropouts are left out: errors are “only computed for those who survive the following five years”†. The paper discusses deaths; I found no other correction.

**Corrections**
- The percentages are the average lean at each age, not how wrong one person is. Single errors average +0.31 with a standard deviation of 2.02†. A typical miss is then 2.04 points, against 1.79 for giving everyone the average (my arithmetic).
- The question was asked yearly from 1991 to 2004, and the draft used the forecasts from 1991 to 2002†. A later paper uses 1991 to 2013 and says only 2005-2007 and 2010 lack the question†, so more recent forecasts may exist.

**Not found.** A correlation or R² for individuals. The printed averages and spreads imply a correlation of about 0.39 (my arithmetic). The paper's R² of 97% describes average errors by age†.

Links: [published paper](https://doi.org/10.1016/j.jebo.2015.11.011), [2013 draft](https://www.aeaweb.org/conference/2014/retrieve.php?pdfid=1106), [LSE version](https://eprints.lse.ac.uk/51571), [later paper on question years](https://docs.iza.org/dp13510.pdf)

## 2. LifeSentence: the figures hold, the contest was narrower than it sounds

**Confirmed**
- Next event right: 61.6% against 58.2% for XGBoost. Event and age: 35.3% against 15.0% (Table 1, p. 4).
- Unseen people, yes: 52,485 to learn from and 13,121 to test (p. 12). Unseen years, no: people were split at random and no years were held back. The number of test questions is not given.
- No ranges or calibration: “LifeSentence does not provide calibrated uncertainty estimates” (p. 11).
- No comparison with people's own forecasts or with "same as today".
- The paper names its code (p. 20): <https://github.com/samuelliu2019/life-sentence> (I did not open it, and a search did not turn it up).

**Cautions**
- A life is cut at a random point, and the model names the next event and the age. There is always a next event, so it never has to say "nothing will happen". Some events are made by rule: people without an early retirement record were given one at 67 (p. 12).
- XGBoost ran on fixed settings (100 trees, depth 6 for the event, 5 for the age), with no tuning mentioned (p. 18). Its inputs were counts and timing of past events, the last two events, and latest income and satisfaction (p. 17).
- The abstract's “threefold improvement” is 2.4 times when measured against XGBoost.
- In a Dutch challenge scored by outside organisers, a fine-tuned language model did not beat tree models such as XGBoost (F1 0.57 against 0.59).

Links: [LifeSentence](https://arxiv.org/abs/2606.11220), [the Dutch challenge](https://arxiv.org/abs/2609.01194), [its language-model entry](https://arxiv.org/abs/2612.14122)

## 3. 484 life outcomes: holds

- **Confirmed.** 484 outcomes. “The median R²CV across outcomes was 0.03” (p. 8), and 31% were at or below 0. Each family was scored by models that had not seen it (p. 7).
- **Data and ages.** US children born 1998-2000. Answers from birth to age 9 were used to predict age 15, for up to 2,121 families.
- **Most predictable** (Table 2, p. 9): caregiver married to the child's other parent 0.63, height 0.62, body mass index 0.59, household income 0.53.
- **Complex against simple.** The best of up to 15,160 models per outcome, XGBoost included, beat a one-fact model by a median of 0.01. The one-fact model did better for 31% of outcomes (p. 10). Both scored 0.53 on household income (p. 31).
- **Caution.** A preprint on half the data. The authors say testing within one group of children was “more favorable to prediction” than real use on later years (p. 18).

Link: [paper](https://arxiv.org/abs/2610.17115)

## 4. Fragile Families Challenge: partly confirmed

| Outcome | Best R² | Where I read it |
|---|---|---|
| Material hardship | 0.23 | Freiesleben and Zezulka, p. 14 |
| School grades | 0.19 | Lundberg and others 2024, section 2 |
| Caregiver laid off | 0.03 | Freiesleben and Zezulka, p. 14 |
| Grit, eviction, job training | “about 0.05” | main paper, Results |

- **Against the four-fact model.** It was “only slightly worse than the most accurate submission, and it actually outperformed many of the submissions” (Discussion). For layoff, the best entry had three times its R²†.
- **Not found.** Exact values for grit, eviction and job training, and all six scores of the four-fact model. They should be in Fig. 3 and the appendix, which I could not open.
- **Use the corrected Fig. 3.** The authors replaced it in 2021 because the four-fact model had been coded wrongly for yes/no outcomes†. They say the conclusions stand.
- **Not a test on unseen years.** Entrants were given age-15 outcomes for half the families.

Links: [main paper](https://doi.org/10.1073/pnas.1915006117), [correction](https://doi.org/10.1073/pnas.2118703118), [Lundberg and others](https://doi.org/10.1073/pnas.2322973121), [Freiesleben and Zezulka](https://arxiv.org/abs/2510.23191)

## 5. MIT Future You: confirmed, and it makes no forecast

- **Backstory.** GPT-3.5 turns the user's own hopes, low points and proud moments into “a backstory of the user's personal history from the perspective of their 60-year-old self” (p. 4). In the paper's example, a hope to teach biology has come true.
- **Sample.** 344 people aged 18-30, of 400 recruited: 73 met their future self, 76 only filled in the questionnaire, 103 used an ordinary chatbot, 92 did neither (pp. 5-6).
- **Main effect**, right after one session, on 7-point scales (pp. 6-7). Feeling connected to one's future self rose 0.42, against 0.00 with no activity, 0.06 with the chatbot and 0.22 with the questionnaire. Anxiety fell 0.68, against a rise of 0.21 with no activity. The anxiety gap to the chatbot was not significant (p = 0.059).
- **Odds and checking.** It states no odds and was not checked against real outcomes. Its one hedge is an opening line that “the future might be different than you expect” (p. 5).
- **Later MIT study, 192 people.** “[S]ingle-sided avatars significantly increased shifts toward the presented option” (p. 1). The authors call future selves “hypothetical simulations, not predictions” (p. 11).

Links: [Future You](https://arxiv.org/abs/2405.12514), [later study](https://arxiv.org/abs/2512.05397)

## 6. evolve.day: a personal growth app, no published test found

- I could not open the site. This rests on search extracts of its own pages†.
- It advertises an AI "Future Self" trained on your vision, commitments, patterns and own words, at £24 a month after a 21-day trial.
- It does not claim to forecast: “Prospection is a simulator, not a prophet.” Its terms call the conversations “reflections to think with”.
- I found no test of the product, by the company or anyone else. It cites other people's research.

Links: [product page](https://www.evolve.day/pathways/solo), [how it works](https://www.evolve.day/blog/how-evolve-ai-works), [terms](https://www.evolve.day/terms)

## 7. People's own forecasts against outcomes: published, and not very accurate

| What people forecast | Own forecast | Same answer for everyone |
|---|---|---|
| Life satisfaction in 5 years, SOEP† (squared error) | 4.18 | **3.20** |
| Eight events, NLSY97 teens (squared error) | better on 1 of 8 | **better on 7 of 8, 23% smaller overall** |
| Married in 5 years, asked in 1979, NLSY79† (share right) | 65% | **69%** |
| A parent in 5 years, same people† | 64% | **66%** |
| Working in 5 years, same people† | 67% | **69%** |
| Number of children, asked at about 24, NLSY79 women (squared error) | **1.58** | 1.62 |
| The same, men | 2.20 | **1.78** |

Bold marks the better score. The last column and all the squared errors are my arithmetic, from figures printed in the papers. The flat answer is worked out from the same people, which helps it a little.

- **NLSY97 teens**, asked about the next year or by age 20. Stated chances and outcomes correlated between 0.12 and 0.36 (Shandra 2011, Table 2; one value is printed with a minus sign, apparently a misprint). They gave themselves a 94.0% chance of a diploma by 20, and 82.2% got one.
- **A simple model has already beaten NLSY97 teens**, one year ahead, on pregnancy, arrest and school: “traditional risk factor information tended to out-predict self assessments of risk” (Persoskie 2013, abstract).
- **"50" often means "I don't know".** On dying within a year, 20.1% said exactly 50, where about 3.9% would be expected (Fischhoff and others 2010).
- **Children.** “[O]nly 43 percent of women had realized their intended parity at age 24” (parity: number of children). For men it was 34% (Morgan and Rackin 2010, Table 2, 7,367 people).
- **Marriage age.** “Only 39% of women and 34% of men met their desires”, in broad age bands (Arocho and Kamp Dush 2020, 9,039 people).
- **Plans can be strong.** For births within three years in the Netherlands, two questions on plans reached R² 0.38 (p. 36). Without them the best model's F1 fell from 0.76 to 0.65 (p. 37).
- **Not found.** The figures inside Bruine de Bruin and others 2007 (abstract only: “significant correlations with actual experiences”; a correction followed in 2008). Hayford 2009 describes how expected family size changes with age; its abstract gives no accuracy figure.

Links: [Shandra](https://doi.org/10.2753/IJS0020-7659410104), [Persoskie](https://doi.org/10.1017/s1930297500004435), [Fischhoff](https://doi.org/10.1016/j.jadohealth.2009.06.026), [Mossakowski, the 1979 questions](https://doi.org/10.1016/j.socscimed.2011.06.021), [Morgan and Rackin](https://doi.org/10.1111/j.1728-4457.2010.00319.x), [Arocho and Kamp Dush](https://doi.org/10.1080/01494929.2020.1737620), [Bruine de Bruin](https://doi.org/10.1016/j.jadohealth.2007.03.014), [Hayford](https://doi.org/10.1353/dem.0.0073), [Dutch births](https://arxiv.org/abs/2609.01194). Papers with a journal link were read through PubMed or OpenAlex, except where marked †.

## Changes this suggests for the test plan

1. **Add the group average as a fourth baseline**: people of the same age and sex, from earlier years only. On our own measure, a flat average would already "beat" people's own forecasts by about 23%, both for SOEP satisfaction and for the eight NLSY97 events. Have a second person code it: the known error in section 4 was in a simple baseline.
2. **Score people's own forecasts twice**: as stated, and after their usual lean is corrected using people outside the sealed set. For Dutch births the corrected version scored R² 0.38, against 0.26 taken literally (p. 36). Give the forecasts to XGBoost and to our model too.
3. **Report the NLSY97 chances with and without answers of exactly 50.**
4. **Report how many people were lost over the five years, and who they were.**
5. **Before fixing the sealed SOEP years, ask which years carry the five-year question.**
6. **Work out beforehand the smallest gain over XGBoost the sealed set can detect.** Published gains are small.
