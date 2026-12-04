"""ETL: MovieLens CSV + IMDb TSV -> PostgreSQL.

This is the only place where CSV/TSV files are read. Everything downstream
(training, online scoring, the app) reads from the database with SQL.

Run:  python -m src.load_data
"""
import re
import time

import numpy as np
import pandas as pd

from src.db import ROOT, connect

RAW = ROOT / "data" / "raw"
ML_DIR = RAW / "ml-latest-small"
IMDB_DIR = RAW / "imdb"
SCHEMA = ROOT / "db" / "schema.sql"

MIN_SERIES_VOTES = 10_000      # catalogue: series with at least this many IMDb votes
SERIES_ID_OFFSET = 1_000_000   # IMDb-only series get ids 1_000_001, 1_000_002, ...
SERIES_TYPES = {"tvSeries": "series", "tvMiniSeries": "mini_series"}
ML_TO_IMDB_GENRE = {"Children": "Family"}       # fallback for titles without an IMDb match
ML_DROP_GENRES = {"IMAX", "(no genres listed)"}

YEAR_RE = re.compile(r"\s*\((\d{4})\)\s*$")
CHUNK = 1_000_000
IMDB_READ = dict(sep="\t", na_values="\\N", quoting=3, dtype=str, chunksize=CHUNK)
SMALLINT_MAX = 32_767


# --------------------------------------------------------------------------- helpers
def _clean(v):
    """Make one cell safe for COPY: NaN/NA -> None, numpy/pandas scalars -> Python."""
    if isinstance(v, (list, tuple, dict)):
        return v
    if isinstance(v, np.ndarray):
        return v.tolist()
    if pd.isna(v):
        return None
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if isinstance(v, np.generic):
        return v.item()
    return v


def copy_df(cur, table, df):
    """Bulk-load a DataFrame with COPY ... FROM STDIN (no INSERTs). Returns row count."""
    cols = ", ".join(df.columns)
    with cur.copy(f"COPY {table} ({cols}) FROM STDIN") as cp:
        for row in df.itertuples(index=False, name=None):
            cp.write_row([_clean(v) for v in row])
    return len(df)


def _to_int(s):
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def _smallint(s):
    s = _to_int(s)
    return s.where(s <= SMALLINT_MAX)


# --------------------------------------------------------------------------- extract
def read_movielens():
    movies = pd.read_csv(ML_DIR / "movies.csv")
    links = pd.read_csv(ML_DIR / "links.csv", dtype={"imdbId": str})  # keep leading zeros
    ratings = pd.read_csv(ML_DIR / "ratings.csv")
    movies = movies.merge(links, on="movieId", how="left")
    movies["imdb_id"] = "tt" + movies["imdbId"]
    movies["tmdb_id"] = _to_int(movies["tmdbId"])
    return movies, ratings


def read_imdb(ml_imdb_ids):
    t0 = time.perf_counter()
    imdb_ratings = pd.read_csv(IMDB_DIR / "title.ratings.tsv.gz", sep="\t",
                               na_values="\\N", quoting=3,
                               dtype={"tconst": str, "averageRating": float, "numVotes": float})
    votes = imdb_ratings.set_index("tconst")["numVotes"]

    keep = []
    cols = ["tconst", "titleType", "primaryTitle", "isAdult", "startYear",
            "endYear", "runtimeMinutes", "genres"]
    for chunk in pd.read_csv(IMDB_DIR / "title.basics.tsv.gz", usecols=cols, **IMDB_READ):
        in_ml = chunk["tconst"].isin(ml_imdb_ids)
        is_series = (chunk["titleType"].isin(SERIES_TYPES.keys())
                     & (chunk["isAdult"] == "0")
                     & (chunk["tconst"].map(votes).fillna(0) >= MIN_SERIES_VOTES))
        keep.append(chunk[in_ml | is_series])
    basics = pd.concat(keep, ignore_index=True)
    basics = basics.merge(imdb_ratings, on="tconst", how="left")
    print(f"  title.basics: kept {len(basics):,} rows  ({time.perf_counter() - t0:.1f}s)")

    series_ids = set(basics.loc[basics["titleType"].isin(SERIES_TYPES.keys()), "tconst"])
    parts = []
    for chunk in pd.read_csv(IMDB_DIR / "title.episode.tsv.gz",
                             usecols=["parentTconst", "seasonNumber"], **IMDB_READ):
        parts.append(chunk[chunk["parentTconst"].isin(series_ids)])
    episodes = pd.concat(parts, ignore_index=True)
    episodes["seasonNumber"] = pd.to_numeric(episodes["seasonNumber"], errors="coerce")
    ep_stats = (episodes.groupby("parentTconst")
                .agg(n_seasons=("seasonNumber", "max"), n_episodes=("seasonNumber", "size"))
                .rename_axis("tconst").reset_index())
    print(f"  title.episode: {len(episodes):,} episodes of {len(ep_stats):,} series  "
          f"({time.perf_counter() - t0:.1f}s)")
    return basics, ep_stats


# --------------------------------------------------------------------------- transform
def build_titles(movies, basics):
    imdb = basics.set_index("tconst")

    ml = movies.copy()
    year = ml["title"].str.extract(YEAR_RE, expand=False)
    ml["title_clean"] = ml["title"].str.replace(YEAR_RE, "", regex=True).str.strip()
    ml["release_year"] = _to_int(year)
    ml["imdb_type"] = ml["imdb_id"].map(imdb["titleType"])
    ml_titles = pd.DataFrame({
        "title_id": ml["movieId"],
        "title_type": np.where(ml["imdb_type"].isin(SERIES_TYPES.keys()), "series", "movie"),
        "title": ml["title_clean"],
        "release_year": ml["release_year"].fillna(_to_int(ml["imdb_id"].map(imdb["startYear"]))),
        "runtime_minutes": _smallint(ml["imdb_id"].map(imdb["runtimeMinutes"])),
        "imdb_id": ml["imdb_id"],
        "tmdb_id": ml["tmdb_id"],
        "imdb_rating": ml["imdb_id"].map(imdb["averageRating"]),
        "imdb_votes": _to_int(ml["imdb_id"].map(imdb["numVotes"])),
        "data_source": "movielens",
    })

    only = basics[basics["titleType"].isin(SERIES_TYPES.keys())
                  & ~basics["tconst"].isin(set(movies["imdb_id"]))
                  & (basics["isAdult"] == "0")
                  & (basics["numVotes"].fillna(0) >= MIN_SERIES_VOTES)]
    only = only.sort_values(["numVotes", "tconst"], ascending=[False, True]).reset_index(drop=True)
    imdb_titles = pd.DataFrame({
        "title_id": SERIES_ID_OFFSET + np.arange(1, len(only) + 1),
        "title_type": "series",
        "title": only["primaryTitle"],
        "release_year": _to_int(only["startYear"]),
        "runtime_minutes": _smallint(only["runtimeMinutes"]),
        "imdb_id": only["tconst"],
        "tmdb_id": pd.array([pd.NA] * len(only), dtype="Int64"),
        "imdb_rating": only["averageRating"],
        "imdb_votes": _to_int(only["numVotes"]),
        "data_source": "imdb",
    })
    return pd.concat([ml_titles, imdb_titles], ignore_index=True)


def build_series_details(titles, basics, ep_stats):
    s = titles.loc[titles["title_type"] == "series", ["title_id", "imdb_id"]]
    s = s.merge(basics[["tconst", "titleType", "endYear"]], left_on="imdb_id",
                right_on="tconst", how="left")
    s = s.merge(ep_stats, on="tconst", how="left")
    return pd.DataFrame({
        "title_id": s["title_id"],
        "series_kind": s["titleType"].map(SERIES_TYPES),
        "end_year": _to_int(s["endYear"]),
        "n_seasons": _smallint(s["n_seasons"]),
        "n_episodes": _to_int(s["n_episodes"]),
    })


def build_genres(titles, movies, basics):
    """IMDb genres for every title; MovieLens genres only as a fallback."""
    imdb_genres = titles["imdb_id"].map(basics.set_index("tconst")["genres"])
    pairs = []
    ml_genres = movies.set_index("movieId")["genres"]
    for tid, ig in zip(titles["title_id"], imdb_genres):
        if isinstance(ig, str) and ig:
            names = ig.split(",")
        else:
            raw = ml_genres.get(tid, "")
            names = [ML_TO_IMDB_GENRE.get(g, g) for g in str(raw).split("|")
                     if g and g not in ML_DROP_GENRES]
        pairs.extend((tid, g) for g in dict.fromkeys(names))
    tg = pd.DataFrame(pairs, columns=["title_id", "name"])
    genres = pd.DataFrame({"name": sorted(tg["name"].unique())})
    genres["genre_id"] = np.arange(1, len(genres) + 1)   # matches IDENTITY order on a fresh schema
    tg = tg.merge(genres, on="name")[["title_id", "genre_id"]]
    return genres[["name"]], tg, genres


# --------------------------------------------------------------------------- load
USER_DOCS_SQL = """
INSERT INTO user_documents (user_id, doc)
SELECT r.user_id,
       jsonb_build_object(
         'user_id', r.user_id,
         'ratings', jsonb_agg(jsonb_build_object(
             'title_id', r.title_id,
             'title',    t.title,
             'type',     t.title_type,
             'genres',   COALESCE(g.genres, '[]'::jsonb),
             'rating',   r.rating,
             'rated_at', r.rated_at) ORDER BY r.rated_at, r.title_id))
FROM ratings r
JOIN titles t USING (title_id)
LEFT JOIN (SELECT tg.title_id, jsonb_agg(gn.name ORDER BY gn.name) AS genres
           FROM title_genres tg JOIN genres gn USING (genre_id)
           GROUP BY tg.title_id) g USING (title_id)
GROUP BY r.user_id;
"""

COUNT_SQL = """
SELECT 'users', COUNT(*) FROM users UNION ALL
SELECT 'ratings', COUNT(*) FROM ratings UNION ALL
SELECT 'titles', COUNT(*) FROM titles UNION ALL
SELECT 'series_details', COUNT(*) FROM series_details UNION ALL
SELECT 'genres', COUNT(*) FROM genres UNION ALL
SELECT 'title_genres', COUNT(*) FROM title_genres UNION ALL
SELECT 'user_documents', COUNT(*) FROM user_documents;
"""


def main():
    t_start = time.perf_counter()
    print("Reading MovieLens ...")
    movies, ratings = read_movielens()
    print("Reading IMDb (chunked) ...")
    basics, ep_stats = read_imdb(set(movies["imdb_id"].dropna()))

    titles = build_titles(movies, basics)
    series = build_series_details(titles, basics, ep_stats)
    genres, title_genres, _ = build_genres(titles, movies, basics)

    user_ids = np.sort(ratings["userId"].unique())
    users = pd.DataFrame({"user_id": user_ids,
                          "display_name": [f"User {u}" for u in user_ids],
                          "is_imported": True})
    ratings_df = pd.DataFrame({
        "user_id": ratings["userId"],
        "title_id": ratings["movieId"],
        "rating": ratings["rating"],
        "rated_at": pd.to_datetime(ratings["timestamp"], unit="s", utc=True),
    })

    print("Loading into PostgreSQL (COPY) ...")
    with connect() as conn, conn.cursor() as cur:
        cur.execute(SCHEMA.read_text(encoding="utf-8"))
        copy_df(cur, "users", users)
        cur.execute("SELECT setval(pg_get_serial_sequence('users', 'user_id'), "
                    "(SELECT MAX(user_id) FROM users))")
        copy_df(cur, "titles", titles)
        copy_df(cur, "series_details", series)
        copy_df(cur, "genres", genres)
        copy_df(cur, "title_genres", title_genres)
        copy_df(cur, "ratings", ratings_df)
        cur.execute(USER_DOCS_SQL)
        cur.execute("ANALYZE")
        cur.execute(COUNT_SQL)
        counts = cur.fetchall()
        cur.execute("SELECT title_type, data_source, COUNT(*) FROM titles "
                    "GROUP BY 1, 2 ORDER BY 1, 2")
        breakdown = cur.fetchall()

    print("\nTable counts:")
    for name, n in counts:
        print(f"  {name:<16}{n:>9,}")
    for ttype, src, n in breakdown:
        print(f"    {ttype}/{src:<11}{n:>9,}")
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
