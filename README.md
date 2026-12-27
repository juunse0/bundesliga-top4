# Can we spot the Bundesliga top four after 11 games?

**15 of 20 places predicted, one more than keeping the table unchanged.** Across five held-out seasons, logistic regression improved on the early standings twice, tied twice and fell behind once.

![Correct top-four picks by season, from 2021–22 to 2025–26](comparison.svg)

## The decision

Pick exactly four clubs from the 18 in each season. A club counts as a hit if it finishes anywhere in the top four. A model that always predicts “outside the top four” would classify 14 of 18 teams correctly but would never name a single qualifier. Counting successful picks directly measures the decision.

## How the test works

The dataset contains 180 club-season observations from 2016–17 through 2025–26. The first fit uses five seasons to predict 2021–22. Each later fit adds the preceding season, so the last fit uses nine seasons. The scaler learns its parameters within each training window.

- **Standings rule** selects the four clubs already leading after 11 games.
- **Logistic regression** ranks clubs by estimated probability using points, goal difference and goals scored. Early position breaks ties. Final position supplies the label only.
- **Probability check** compares the forecasts with a uniform probability of 4/18 for each club. Lower Brier scores indicate smaller squared probability errors.

| Test season | Standings hits | Model hits | Brier | ROC AUC |
|---|---:|---:|---:|---:|
| 2021–22 | 2 | 3 | 0.053 | 0.982 |
| 2022–23 | 2 | 3 | 0.109 | 0.946 |
| 2023–24 | 4 | 4 | 0.020 | 1.000 |
| 2024–25 | 3 | 3 | 0.052 | 0.982 |
| 2025–26 | 3 | 2 | 0.112 | 0.893 |
| **Mean** | **2.8** | **3.0** | **0.069** | **0.961** |

The uniform forecast scored 0.173 on Brier. The model ranked clubs well overall, yet in 2025–26 its AUC of 0.893 still translated to just two correct picks. A few errors around fourth place can change the shortlist considerably. With only five test seasons, one extra hit offers limited evidence of an advantage. A useful next test would account for opponents faced in the opening fixtures.

## Run locally

Tested on Python 3.14. The demo generates fictional clubs and runs three tests covering incomplete tables, input order and future results.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_forecast.py
~~~

## Reproduce the comparison

This reimplementation extends a university group exercise with an expanding-window evaluation. The historical figures come from a processed coursework dataset. They have not been independently verified against official league records. The repository includes [aggregate output](scores.csv). Original coursework and team-level data stay private.

Supply your own CSV with these case-sensitive columns, one row per club per season. Use sortable season labels such as 2016-17. Both rank columns must cover 1 through 18 exactly once per season. Provide at least six complete seasons.

~~~csv
Season,Team,Played,Position,Points,Goals_For,Goals_Against,Final_Position
2016-17,Example FC,11,3,22,20,12,5
~~~

~~~bash
python forecast.py data/history.csv --out my_scores.csv
~~~

All fields except Final_Position describe the table after eleven games. The example row illustrates the schema. The synthetic demo will produce different scores from the historical run.
