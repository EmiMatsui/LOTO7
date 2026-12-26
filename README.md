# LOTO7 prediction experiment

Tests whether statistical and machine learning models can predict LOTO7 draws
better than chance, using every draw from <http://sougaku.com/loto7/data/list1/>.
The conclusion is in [results/research_report.md](results/research_report.md).

## Setup

Needs Python 3.9 or later. No GPU and no paid services.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

XGBoost and LightGBM use the OpenMP library that ships with PyTorch, so nothing
has to be installed through Homebrew.

## Run

    python -m src.data.scrape         # update the dataset
    python -m src.pipeline.run_all    # run every stage below in order
    streamlit run app/main.py         # open the dashboard
    pytest                            # run the tests

| Stage | What it does |
|---|---|
| `python -m src.pipeline.validate` | Data quality report and randomness tests |
| `python -m src.pipeline.train` | Tuning, feature ablation, validation, ensembles; then freezes the method |
| `python -m src.pipeline.backtest` | Final walk-forward test and significance tests |
| `python -m src.pipeline.simulate` | Repeats model selection on simulated fair lotteries |
| `python -m src.pipeline.predict` | Refits on all draws, predicts the next draw, explains the picks |
| `python -m src.pipeline.report` | Research report and charts |

Settings are in [configs/default.yaml](configs/default.yaml). Every stage accepts
`--config`, `--data` (CSV or Excel) and `--out` (a folder for a separate run).

**After new draws are added, run everything again from `train`.** The later stages
stop if the dataset has changed since the method was frozen. Don't adjust settings
in response to test results: that would make the test period meaningless.

## Method in brief

- The oldest 70% of draws are for training and tuning, the next 15% for validation,
  and the newest 15% for one final test.
- Each draw is predicted from earlier draws only. Tests confirm that changing later
  draws never changes an earlier prediction, for every model.
- Calibration, ensemble weights and stacking use validation predictions only.
- p-values are corrected for the number of models compared.

## Layout

    app/                  Streamlit dashboard
    configs/              settings
    data/                 dataset and downloaded pages
    models/               fitted models for the next draw
    results/              tables, report, and charts in figures/
    src/data/             scraping, loading, splitting
    src/features/         features
    src/models/           15 models with one interface
    src/ensembles/        5 ensembles
    src/evaluation/       walk-forward, probabilities, metrics
    src/statistics/       randomness and significance tests
    src/explainability/   SHAP, coefficients, permutation importance
    src/visualization/    charts
    src/pipeline/         the stages above
    tests/

Files in `models/` are Python pickles. Only load ones you created.

## Dataset

The scraper needs no extra packages.

    python3 -m src.data.scrape              # update the dataset
    python3 -m src.data.scrape --refresh    # download every page again

The first run takes about five minutes because requests are deliberately
spaced out. Later runs only download new draws.

### Files

- `data/loto7_draws.csv`: one row per draw, oldest first
- `data/data_quality_report.json`: results of the checks
- `data/raw/`: the downloaded detail pages, compressed (not in the repository; the scraper recreates it)

| Column | Meaning |
|---|---|
| `draw_no`, `draw_date` | Draw number and date (YYYY-MM-DD) |
| `n1`–`n7` | Main numbers in ascending order, not the order drawn |
| `b1`, `b2` | Bonus numbers |
| `ball_set` | Ball set used (セット球) |
| `sales_yen` | Ticket sales |
| `tier1_winners` … `tier6_winners` | Winning tickets per prize tier |
| `tier1_prize_yen` … `tier6_prize_yen` | Prize per winning ticket; empty if nobody won |
| `carryover_yen` | Amount carried to the next draw |

The site has a few typos in its sales and prize figures. They are kept as
published and listed under `suspicious_source_values` in the quality report.
Drop or correct those draws before using the money columns.

Sales, winners, prizes, carryover and ball set belong to the draw in that row.
When predicting a draw, only use these values from earlier draws.
