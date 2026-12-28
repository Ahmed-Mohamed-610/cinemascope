# CinemaScope — Hybrid Movie Recommendation System

[![Automated verification](https://github.com/Ahmed-Mohamed-610/cinemascope/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ahmed-Mohamed-610/cinemascope/actions/workflows/ci.yml)

**Ahmed Khater · tested portfolio revision of the original [Hybrid Movie Recommendation System](https://github.com/hamedxx420-rgb/Movie-s-) (commit `1734a4d`).**

CinemaScope combines film-content similarity and collaborative rating estimates with configurable weights, genre filters, unseen-movie exclusion, cold-viewer fallback, explanatory ranking signals, export, and a reproducible validation tab. This revision retains the original hybrid concept while replacing its dense all-pairs matrix and Surprise dependency with sparse per-seed TF–IDF cosine similarity and regularized biases plus sparse SVD (scikit-learn).

## Interface preview

![Actual CinemaScope browser interface](docs/actual-interface.jpg)

*Historical capture using locally supplied MovieLens data; the public demo starts with fictional movies and ratings.*

[Explore the full portfolio](https://ahmed-mohamed-610.github.io/portfolio/#projects).

## Quick-start demo

Python 3.12 tested. From the repository folder:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use `START_HERE.bat` on Windows. The bundled `demo_data/` CSVs are **synthetic**: 48 fictional films, 288 made-up ratings and 12 fictional viewers. They need no network data download and are not used for the historical real-data evidence below. The app clearly labels synthetic mode; regenerate the fixture with `python generate_demo.py`.

## Run with real MovieLens data

Download **MovieLens Latest Small** from the official [GroupLens MovieLens datasets page](https://grouplens.org/datasets/movielens/latest/), review and follow its included license/README, then extract `movies.csv`, `ratings.csv` and `tags.csv` into a local `data/` directory (or set `CINEMASCOPE_DATA_DIR` to your extracted folder). Raw MovieLens data is intentionally **not redistributed** here. GroupLens maintains the external dataset and its terms apply; no permission to use that data commercially or redistribute it is granted by this repository. No external movie API is used.

```sh
python -m streamlit run app.py
python evaluate.py
```

Visitors can immediately run the app in synthetic mode; on authorized local data the same engine uses that catalog. No public service deployment or live user history is implied.

## Tests and evaluation

```sh
python -m unittest discover -s tests -v
python evaluate.py
python export_evidence.py
```

Checks cover all modes, seed and seen-item exclusion, genres, cold start, invalid inputs, temporal holdout isolation, metric validity, and real Streamlit AppTest interactions. The evaluation reserves each viewer's latest ~20% of ratings, fits only training ratings, and compares rating RMSE/MAE for a global mean, regularized user/movie biases, and a bias + sparse SVD estimator. Lower is better; rating error is not top-N recommendation accuracy, ranking precision, satisfaction, or a global future-time simulation. No holdout retuning.

`validation.json` records an aggregate historical run on the original locally supplied movie dataset: 9,742 films, 100,836 ratings, 610 viewers, 20,417 held-out ratings; revised-model RMSE 0.9013 and MAE 0.6971 versus global mean 1.0684 / 0.8367. It is not proof of superiority to original Surprise SVD (not reproduced as a baseline). Synthetic demo results differ and are labeled accordingly. The app and its evaluation diagram use computed results, not mock screenshots.

## Acknowledgments

Original source: [hamedxx420-rgb/Movie-s-](https://github.com/hamedxx420-rgb/Movie-s-). This is a revised edition of the original project; no claim of independent authorship or deployed production use. Data: GroupLens/MovieLens, only acquired separately under its own terms. Dependencies: Streamlit, NumPy, pandas, SciPy, scikit-learn, Matplotlib under their respective licenses. Source and synthetic fixture only.

### Input robustness
The CSV loader rejects malformed/non-integral identifiers and nonfinite ratings/timestamps before building the model. Empty content metadata yields zero content similarity, while collaborative ranking remains available. Tests cover both cases.

### Current demo captures
Actual local Chromium renderings, 2026-12-28, using only fictional/synthetic data. All non-loopback requests were blocked during testing.

![Desktop demonstration](docs/current-demo-desktop.jpg)

[Mobile demonstration](docs/current-demo-mobile.jpg)

### Offline retrieval evaluation (second pass)

The validation tab and CLI now report fixed collaborative top-10 retrieval for the two rating estimators. Training-seen films are excluded, a warm-catalog held-out rating of at least 4/5 counts as an observed like, and cold positives plus viewers without eligible positives are counted explicitly. Recall@10, NDCG@10 and hit rate@10 are macro-averaged across eligible viewers. Unrated titles are unjudged, not verified negatives; these metrics are not recommendation-precision or viewer-satisfaction claims. No results are used to tune models or to judge the seeded hybrid mode. The historical real-data rating-error snapshot remains unchanged; the [synthetic reference report](docs/synthetic-evaluation.json) is computed on the separate fictional fixture.

Spreadsheet exports now neutralize formula-like text from locally supplied metadata, and recommendation requests validate integer limits and finite weights.
