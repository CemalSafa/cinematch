"""Batch training pipeline: SQL -> evaluate -> refit on all data -> write back to SQL.

Run:  python -m src.train
"""
import time
from datetime import datetime, timezone

import pandas as pd
from psycopg.types.json import Jsonb

from src.content import ContentModel, ContentRecommender
from src.db import connect, engine
from src.load_data import copy_df
from src.recommender import ItemKNN, Popularity, evaluate, temporal_split

MODEL_NAME = "hybrid: item_knn (movies) + content_genre (series)"
ALPHA_GRID = [0, 0.3, 0.5, 0.7, 1]

# These four queries are the model's only data source (CSV files are read by the ETL only).
SQL_RATINGS = "SELECT user_id, title_id, rating::float AS rating, rated_at FROM ratings;"
SQL_TITLES = ("SELECT title_id, title_type, imdb_rating::float AS imdb_rating, imdb_votes "
              "FROM titles ORDER BY title_id;")
SQL_GENRES = "SELECT tg.title_id, g.name AS genre FROM title_genres tg JOIN genres g USING (genre_id);"
SQL_USERS = "SELECT user_id, favourite_genres FROM users;"

REPORT_ROWS = ["rmse", "mae", "accuracy", "precision", "recall", "f1",
               "precision@10", "recall@10", "f1@10", "hit_rate@10", "ndcg@10",
               "distinct_titles_recommended"]


def _py(obj):
    """Make nested metrics/params JSON-safe (numpy scalars -> Python, keys -> str)."""
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def load_from_db(timings):
    data = {}
    for key, sql in [("ratings", SQL_RATINGS), ("titles", SQL_TITLES),
                     ("title_genres", SQL_GENRES), ("users", SQL_USERS)]:
        t = time.perf_counter()
        data[key] = pd.read_sql(sql, engine())
        timings[f"fetch_{key}_s"] = round(time.perf_counter() - t, 3)
    return data


def metrics_table(metrics):
    cols = {"item_knn": "item_knn", "popularity": "popularity_baseline", "content": "content_genre"}
    table = pd.DataFrame({c: {r: metrics[m].get(r) for r in REPORT_ROWS} for c, m in cols.items()})
    fmt = lambda v: "–" if pd.isna(v) else (f"{v:.0f}" if v >= 10 else f"{v:.4f}")
    return table.astype(float).map(fmt)


def run(k=50, shrink=5.0, alpha=0.3, m_votes=100_000, top_n=10, verbose=True):
    log = print if verbose else (lambda *a, **kw: None)
    t_total = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    timings = {}

    # 1. data retrieval (SQL)
    d = load_from_db(timings)
    ratings, titles, title_genres, users = d["ratings"], d["titles"], d["title_genres"], d["users"]
    movies = set(titles.loc[titles["title_type"] == "movie", "title_id"])
    series = set(titles.loc[titles["title_type"] == "series", "title_id"])
    log(f"Loaded {len(ratings):,} ratings, {len(titles):,} titles, {len(users):,} users from PostgreSQL")

    # 2. temporal split; test on movies only (series have no ratings to test against)
    train, test = temporal_split(ratings)
    test = test[test["title_id"].isin(movies)]
    log(f"Temporal split: train {len(train):,} / test {len(test):,} (movies)")

    # 3. evaluation
    t = time.perf_counter()
    metrics = {
        "item_knn": evaluate(ItemKNN(k=k, shrink=shrink, candidate_ids=movies), train, test, top_n),
        "popularity_baseline": evaluate(Popularity(movies), train, test, top_n),
        "content_genre": evaluate(ContentRecommender(titles, title_genres, movies,
                                                     alpha=alpha, m_votes=m_votes),
                                  train, test, top_n),
        "content_alpha_grid": {
            a: evaluate(ContentRecommender(titles, title_genres, movies, alpha=a, m_votes=m_votes),
                        train, test, top_n)
            for a in ALPHA_GRID},
    }
    timings["evaluate_s"] = round(time.perf_counter() - t, 3)

    # 4. refit on all data and produce recommendations
    t = time.perf_counter()
    knn = ItemKNN(k=k, shrink=shrink, candidate_ids=movies).fit(ratings)
    movie_recs = knn.recommend_all(top_n).assign(kind="movie", source="batch")
    neighbours = knn.neighbours_frame()

    content = ContentModel(alpha=alpha, m_votes=m_votes).fit(titles, title_genres, ratings)
    favourites = {u: list(f) for u, f in zip(users["user_id"], users["favourite_genres"]) if len(f)}
    series_recs = content.recommend(ratings, users["user_id"].sort_values().to_numpy(), series,
                                    top_n, favourites).assign(kind="series", source="content")
    timings["fit_full_s"] = round(time.perf_counter() - t, 3)

    params = {"knn": knn.params, "content": content.params}
    rescored = movie_recs["user_id"].unique().tolist()

    # 5. write back in one transaction
    t = time.perf_counter()
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO model_runs (model_name, params, n_users, n_titles, n_ratings, started_at) "
            "VALUES (%s, %s, %s, %s, %s, %s) RETURNING run_id",
            (MODEL_NAME, Jsonb(_py(params)), int(ratings["user_id"].nunique()),
             len(titles), len(ratings), started_at))
        run_id = cur.fetchone()[0]

        n_sim = copy_df(cur, "title_similarities", neighbours.assign(run_id=run_id)[
            ["run_id", "title_id", "similar_title_id", "similarity", "rank"]])

        cur.execute("DELETE FROM recommendations WHERE kind = 'movie' "
                    "AND (source = 'batch' OR user_id = ANY(%s))", (rescored,))
        cur.execute("DELETE FROM recommendations WHERE kind = 'series'")
        recs = pd.concat([movie_recs, series_recs], ignore_index=True).assign(run_id=run_id)
        recs["reason_title_id"] = recs["reason_title_id"].astype("Int64")   # NaN would make it float
        n_rec = copy_df(cur, "recommendations", recs[
            ["user_id", "kind", "rank", "title_id", "score", "reason_title_id", "source", "run_id"]])

        cur.execute("DELETE FROM title_similarities WHERE run_id <> %s", (run_id,))
        cur.execute("UPDATE model_runs SET is_active = FALSE WHERE is_active")
        timings["write_s"] = round(time.perf_counter() - t, 3)
        timings["total_s"] = round(time.perf_counter() - t_total, 3)
        cur.execute(
            # clock_timestamp(), not now(): now() is frozen at the start of the transaction
            "UPDATE model_runs SET metrics = %s, timings = %s, finished_at = clock_timestamp(), "
            "is_active = TRUE WHERE run_id = %s",
            (Jsonb(_py(metrics)), Jsonb(timings), run_id))

    log(f"\nRun {run_id}: wrote {n_sim:,} title_similarities and {n_rec:,} recommendations")
    log("\n" + metrics_table(metrics).to_string())
    grid = metrics["content_alpha_grid"]
    log("\nContent alpha sensitivity (hit_rate@10): "
        + " · ".join(f"{a} -> {grid[a]['hit_rate@10']:.3f}" for a in ALPHA_GRID))
    log(f"\nTimings: {timings}")
    return {"run_id": run_id, "metrics": metrics, "timings": timings}


if __name__ == "__main__":
    run()
