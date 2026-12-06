"""Online scoring: re-score one user's two recommendation lists right after they rate.

It reuses what the batch run stored in the database (title_similarities and the
unrounded parameters in model_runs.params), so for a user whose ratings did not
change it reproduces the batch lists exactly.
"""
import numpy as np
import pandas as pd

from src.content import ContentModel
from src.db import connect, engine
from src.recommender import shrunk_mean

COLD_START_MIN_RATINGS = 50

SQL_NEIGHBOURS = """
SELECT s.title_id AS candidate, s.similar_title_id AS rated_title, s.similarity
FROM title_similarities s
JOIN titles t ON t.title_id = s.title_id AND t.title_type = 'movie'
WHERE s.run_id = %s AND s.similar_title_id = ANY(%s);
"""

SQL_COLD_START = """
SELECT t.title_id, AVG(r.rating)::float AS avg_rating
FROM titles t
JOIN ratings r USING (title_id)
WHERE t.title_type = 'movie'
  AND (cardinality(%(favs)s::text[]) = 0 OR EXISTS (
        SELECT 1 FROM title_genres tg JOIN genres g USING (genre_id)
        WHERE tg.title_id = t.title_id AND g.name = ANY(%(favs)s::text[])))
GROUP BY t.title_id
HAVING COUNT(*) >= %(min_n)s
ORDER BY COUNT(*) * AVG(r.rating) DESC, t.title_id
LIMIT %(n)s;
"""

_content_cache = {}   # run_id -> (ContentModel, series ids)


def _content_model(run_id, params):
    """Rebuild the content model from catalogue tables + stored params (cached per run)."""
    if run_id not in _content_cache:
        e = engine()
        titles = pd.read_sql("SELECT title_id, title_type, imdb_rating::float AS imdb_rating, "
                             "imdb_votes FROM titles ORDER BY title_id", e)
        tg = pd.read_sql("SELECT tg.title_id, g.name AS genre FROM title_genres tg "
                         "JOIN genres g USING (genre_id)", e)
        p = params["content"]
        model = ContentModel(alpha=p["alpha"], m_votes=p["m_votes"], mean_prior=p["mean_prior"])
        model.fit(titles, tg, ratings=None, idf=p["genre_idf"], imdb_mean=p["imdb_mean"],
                  global_mean=p["global_mean"])
        series = titles.loc[titles["title_type"] == "series", "title_id"].to_numpy()
        _content_cache.clear()
        _content_cache[run_id] = (model, series)
    return _content_cache[run_id]


def _movie_recs(cur, run_id, knn, ratings, n):
    """Same formula as ItemKNN.predict_matrix, restricted to one user."""
    rated = dict(zip(ratings["title_id"].tolist(), ratings["rating"].tolist()))
    mean = shrunk_mean(sum(rated.values()), len(rated), knn["global_mean"], knn["mean_prior"])
    cur.execute(SQL_NEIGHBOURS, (run_id, list(rated)))
    nb = pd.DataFrame(cur.fetchall(), columns=["candidate", "rated_title", "similarity"])
    nb = nb[~nb["candidate"].isin(rated.keys())]
    if nb.empty:
        return []
    nb["contrib"] = (nb["rated_title"].map(rated) - mean) * nb["similarity"]
    nb["abs_sim"] = nb["similarity"].abs()
    agg = nb.groupby("candidate").agg(num=("contrib", "sum"), den=("abs_sim", "sum"))
    agg = agg[agg["den"] > 0]
    agg["score"] = np.clip(mean + agg["num"] / (agg["den"] + knn["shrink"]), 0.5, 5.0)
    top = agg.reset_index().sort_values(["score", "candidate"], ascending=[False, True]).head(n)
    # reason = the rated title with the largest contribution (first title_id on ties, like argmax)
    best = (nb[nb["candidate"].isin(top["candidate"])]
            .sort_values(["candidate", "contrib", "rated_title"], ascending=[True, False, True])
            .drop_duplicates("candidate").set_index("candidate")["rated_title"])
    return [(int(c), float(s), int(best[c])) for c, s in zip(top["candidate"], top["score"])]


def _cold_start(cur, favourites, n):
    cur.execute(SQL_COLD_START, {"favs": list(favourites), "min_n": COLD_START_MIN_RATINGS, "n": n})
    return [(int(t), float(s), None) for t, s in cur.fetchall()]


def refresh_user(user_id, n=10):
    """Re-score both lists for one user and write them to `recommendations`.
    Returns the source used for each list, e.g. {"movie": "online", "series": "content"}."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT run_id, params FROM model_runs WHERE is_active")
        run_id, params = cur.fetchone()
        cur.execute("SELECT favourite_genres FROM users WHERE user_id = %s", (user_id,))
        favourites = cur.fetchone()[0] or []
        cur.execute("SELECT title_id, rating::float FROM ratings WHERE user_id = %s", (user_id,))
        ratings = pd.DataFrame(cur.fetchall(), columns=["title_id", "rating"])

        movie_rows = _movie_recs(cur, run_id, params["knn"], ratings, n) if len(ratings) else []
        movie_source = "online"
        if not movie_rows:
            movie_rows, movie_source = _cold_start(cur, favourites, n), "cold_start"

        model, series = _content_model(run_id, params)
        recs = model.recommend(ratings.assign(user_id=user_id), [user_id], series, n,
                               {user_id: favourites})
        series_rows = [(int(t), float(s), None if pd.isna(r) else int(r))
                       for t, s, r in zip(recs["title_id"], recs["score"], recs["reason_title_id"])]

        cur.execute("DELETE FROM recommendations WHERE user_id = %s", (user_id,))
        rows = ([(user_id, "movie", k, t, s, r, movie_source, run_id)
                 for k, (t, s, r) in enumerate(movie_rows, start=1)]
                + [(user_id, "series", k, t, s, r, "content", run_id)
                   for k, (t, s, r) in enumerate(series_rows, start=1)])
        # one COPY instead of 20 INSERTs: each INSERT is a separate round trip to the server
        with cur.copy("COPY recommendations (user_id, kind, rank, title_id, score, "
                      "reason_title_id, source, run_id) FROM STDIN") as cp:
            for row in rows:
                cp.write_row(row)
    return {"movie": movie_source, "series": "content"}
