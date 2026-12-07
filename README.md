# CineMatch

A hybrid movie and TV-series recommender built on **PostgreSQL**, **Python (scikit-learn)** and
**Streamlit**. Term project for CMP307 Database Management Systems, *Database and Machine
Learning Integration*, recommendation-system scenario.

The point of the project is a **two-way data flow between the database and the model**: the
models read their training data from PostgreSQL with SQL, and write their output (neighbours,
recommendations, metrics) back into PostgreSQL, where the app reads it. CSV/TSV files are read
only once, by the ETL.

![Architecture](docs/architecture.png)

## Features

| | |
|---|---|
| **Data** | MovieLens *ml-latest-small* (610 users, 100,836 ratings, 9,742 titles) + IMDb (title type, genres, IMDb rating, 2,832 extra series with season and episode counts), loaded with `COPY` |
| **Schema** | `titles` supertype with a `series_details` subtype enforced by a composite foreign key, 3NF genre tables, indexes chosen for the queries the app runs |
| **Movies** | Item-based kNN (adjusted cosine, k = 50) on mean-centred ratings, with a "because you liked" reason |
| **Series** | Content-based model: IDF-weighted genre taste profile blended with the IMDb weighted rating |
| **Baseline** | Popularity (most-rated unseen movies) |
| **Evaluation** | Per-user temporal 80/20 split; RMSE, MAE, accuracy, precision, recall, F1, precision/recall/F1/hit rate/NDCG@10 |
| **Write-back** | `model_runs`, `title_similarities`, `recommendations` written in one transaction |
| **Live updates** | Rating a title re-scores that user's two lists in tens of milliseconds |
| **Cold start** | New users pick favourite genres and get popular movies in those genres |
| **Data-structure experiment** | The same ratings stored relationally and as JSONB documents, timed on four tasks |
| **App** | Streamlit: For you · Rate · Profile · Similar · Model & metrics |

## Results (held-out 20 %, latest ratings of each user, movies only)

| Metric | Item kNN | Popularity | Content (α = 0.3) |
|---|---|---|---|
| RMSE | **0.9383** | 0.9651 | – |
| MAE | **0.7223** | 0.7486 | – |
| Accuracy (like = rating ≥ 4) | **0.6215** | 0.6153 | – |
| Precision / Recall / F1 | **0.7890 / 0.2472 / 0.3765** | 0.7654 / 0.2420 / 0.3678 | – |
| Precision@10 | **0.0734** | 0.0563 | 0.0499 |
| Hit rate@10 | **0.3942** | 0.3113 | 0.3113 |
| NDCG@10 | **0.0927** | 0.0743 | 0.0610 |
| Distinct movies recommended | **1,243** | 98 | 256 |

Relational vs JSONB (median of 13 timed runs, client side):

| Task | Relational | JSONB | |
|---|---|---|---|
| Whole training matrix | 49.5 ms | 106.3 ms | JSONB 2.1× slower |
| One user's profile | 16.0 ms | 8.0 ms | JSONB 2.0× faster |
| All ratings of one title | 0.66 ms | 33.8 ms | JSONB 51× slower |
| Insert one rating | 0.45 ms | 11.8 ms | JSONB 26× slower |
| Storage | 13.4 MB | 6.7 MB | JSONB 2.0× smaller |

## Versions

| Component | Version |
|---|---|
| PostgreSQL | 16 (Docker image `postgres:16`) |
| Python | 3.12 |
| pandas · numpy · scipy | 3.1.1 · 2.5.5 · 1.18.1 |
| scikit-learn | 1.9.1 |
| psycopg[binary] · SQLAlchemy | 3.3.9 · 2.1.9 |
| streamlit · python-dotenv | 1.67.0 · 1.2.4 |

## Setup

**1. PostgreSQL 16** (Docker, any OS):
```bash
docker run -d --name cinematch-db -e POSTGRES_USER=cinematch -e POSTGRES_PASSWORD=cinematch \
  -e POSTGRES_DB=cinematch -p 5432:5432 postgres:16
```
After a reboot: start Docker Desktop, then `docker start cinematch-db`.

**2. Python environment**
```bash
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip install -r requirements.txt
cp .env.example .env                # Windows: copy .env.example .env
```

**3. Data, database, models, benchmark** (about one minute; also resets the database):
```bash
bash scripts/run_pipeline.sh        # Windows: run it from Git Bash
```
If `files.grouplens.org` is unreachable, download *ml-latest-small* from another mirror and
extract it to `data/raw/ml-latest-small/`; the script skips files that already exist.

**4. App**
```bash
.venv/bin/streamlit run app/streamlit_app.py    # Windows: .venv\Scripts\streamlit run app/streamlit_app.py
```
Open http://localhost:8501.

Single steps: `python -m src.load_data`, `python -m src.train`, `python -m src.benchmark`.

## Project structure

```
cinematch/
├── db/schema.sql            tables, constraints, indexes, title_overview view
├── scripts/
│   ├── download_data.sh     MovieLens + IMDb downloads (skips existing files)
│   └── run_pipeline.sh      download → ETL → train → benchmark
├── src/
│   ├── db.py                connection helpers
│   ├── load_data.py         ETL (the only place CSV/TSV is read)
│   ├── recommender.py       temporal split, ItemKNN, Popularity, metrics
│   ├── content.py           content-based model
│   ├── train.py             batch training and write-back
│   ├── online.py            live re-scoring of one user
│   └── benchmark.py         relational vs JSONB
├── app/streamlit_app.py     the app
├── docs/
│   ├── architecture.svg/.png
│   └── REPORT_DRAFT.md
└── data/raw/                downloaded data (not in git)
```

## Data licences

- MovieLens data: © GroupLens Research, University of Minnesota. See the dataset's README for the
  terms of use.
- IMDb data: from the [IMDb Non-Commercial Datasets](https://developer.imdb.com/non-commercial-datasets/),
  for personal and non-commercial use only. The data is downloaded by the script and is not
  redistributed in this repository.
