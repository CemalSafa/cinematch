"""CineMatch: Streamlit front end. Every screen reads from PostgreSQL.

Run:  streamlit run app/streamlit_app.py   ->  http://localhost:8501
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
import streamlit as st                 # noqa: E402

from src import train                  # noqa: E402
from src.db import connect, engine     # noqa: E402
from src.online import _content_model, refresh_user   # noqa: E402

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")
APP_TZ = os.getenv("APP_TZ", "Europe/Istanbul")


# --------------------------------------------------------------------------- helpers
def q(sql, params=None):
    """Run a query through pandas. TIMESTAMPTZ columns come back in UTC, so convert them
    to local time (guide §13: otherwise times show 3 hours behind)."""
    df = pd.read_sql(sql, engine(), params=params)
    for col in df.columns:
        if isinstance(df[col].dtype, pd.DatetimeTZDtype):
            df[col] = df[col].dt.tz_convert(APP_TZ).dt.tz_localize(None)
    return df


def execute(sql, params=None, fetch=False):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone() if fetch else None


def active_run():
    with connect() as conn:
        row = conn.execute("SELECT run_id, finished_at, params, metrics FROM model_runs "
                           "WHERE is_active").fetchone()
    return dict(zip(["run_id", "finished_at", "params", "metrics"], row)) if row else None


def snapshot_recs(user_id):
    """Remember the current lists so new entries can be marked 🆕 after a refresh."""
    cur = q("SELECT kind, title_id FROM recommendations WHERE user_id = %(u)s", {"u": user_id})
    st.session_state["before"] = {
        (user_id, k): set(g["title_id"]) for k, g in cur.groupby("kind")}
    for kind in ("movie", "series"):
        st.session_state["before"].setdefault((user_id, kind), set())


def years(row):
    start, end = row["release_year"], row["end_year"]
    if pd.isna(start):
        return ""
    return f"{int(start)}–{'' if pd.isna(end) else int(end)}"


def plural(n, word):
    n = int(n)
    return f"{n} {word}" + ("" if n == 1 else "s")


def fmt_metric(v):
    if pd.isna(v):
        return "–"
    return f"{v:.0f}" if abs(v) >= 10 else f"{v:.4f}"


@st.cache_data(show_spinner=False)
def catalogue():
    """All titles for the search boxes, most-voted first (static after the ETL)."""
    df = q("""SELECT title_id, title, title_type, release_year
              FROM titles ORDER BY imdb_votes DESC NULLS LAST, title_id""")
    df["label"] = [f"{t} ({int(y)})" if pd.notna(y) else t
                   for t, y in zip(df["title"], df["release_year"])]
    df.loc[df["title_type"] == "series", "label"] += " · 📺 series"
    return df


@st.cache_data(show_spinner=False)
def genre_names():
    return q("SELECT name FROM genres ORDER BY name")["name"].tolist()


# --------------------------------------------------------------------------- sidebar
run = active_run()
if run is None:
    st.error("No active model in the database. Run `scripts/run_pipeline.sh` first.")
    st.stop()

users = q("""SELECT u.user_id, u.display_name, COUNT(r.title_id) AS n
             FROM users u LEFT JOIN ratings r USING (user_id)
             GROUP BY u.user_id ORDER BY u.user_id""")
labels = {u: f"{name} · {n} ratings" for u, name, n in
          zip(users["user_id"], users["display_name"], users["n"])}

with st.sidebar:
    st.title("🎬 CineMatch")
    # No widget key on purpose: the labels include rating counts, and without a key Streamlit
    # rebuilds the widget when they change, so "· 232 ratings" updates after a new rating.
    options = list(labels)
    current = st.session_state.get("current_user", options[0])
    user_id = st.selectbox("Who is watching?", options, format_func=labels.get,
                           index=options.index(current) if current in options else 0)
    st.session_state["current_user"] = user_id

    with st.expander("➕ New user"):
        with st.form("new_user", clear_on_submit=True):
            name = st.text_input("Name")
            favs = st.multiselect("Favourite genres", genre_names())
            if st.form_submit_button("Create"):
                if not name.strip():
                    st.warning("Please enter a name.")
                else:
                    new_id = execute("INSERT INTO users (display_name, favourite_genres) "
                                     "VALUES (%s, %s) RETURNING user_id",
                                     (name.strip(), favs), fetch=True)[0]
                    refresh_user(new_id)
                    st.session_state["current_user"] = new_id
                    st.session_state["flash"] = f"Welcome, {name.strip()}! Your first picks are ready."
                    st.rerun()

    st.divider()
    p = run["params"]
    st.caption("Active model")
    st.markdown(f"**Run #{run['run_id']}** · {pd.Timestamp(run['finished_at']).tz_convert(APP_TZ):%d %b %Y %H:%M}  \n"
                f"item kNN k = {p['knn']['k']} · content α = {p['content']['alpha']}")

# Always create this container, even when empty: if the message element came and went,
# the tabs below would shift position and Streamlit would reset them to the first tab.
flash_box = st.container()
if "flash" in st.session_state:
    flash_box.success(st.session_state.pop("flash"))

tab_for_you, tab_rate, tab_profile, tab_similar, tab_model = st.tabs(
    ["⭐ For you", "✍️ Rate", "👤 Profile", "🔗 Similar", "📊 Model & metrics"])


# --------------------------------------------------------------------------- 1. For you
RECS_SQL = """
SELECT r.rank, r.title_id, o.title, o.release_year, o.end_year, o.n_seasons, o.genres,
       o.imdb_rating, r.score, w.title AS because_you_liked, r.source, r.generated_at
FROM recommendations r
JOIN title_overview o ON o.title_id = r.title_id
LEFT JOIN titles w ON w.title_id = r.reason_title_id
WHERE r.user_id = %(u)s AND r.kind = %(kind)s
ORDER BY r.rank;"""

SOURCE_TEXT = {
    "batch": "batch model · item kNN on rating patterns",
    "online": "live update · item kNN re-scored after your latest rating",
    "cold_start": "cold start · most popular movies in your favourite genres",
}

with tab_for_you:
    choice = st.segmented_control("Show", ["🎬 Movies", "📺 Series"], default="🎬 Movies",
                                  label_visibility="collapsed") or "🎬 Movies"
    kind = "movie" if choice == "🎬 Movies" else "series"
    recs = q(RECS_SQL, {"u": user_id, "kind": kind})

    if recs.empty:
        st.info("No recommendations yet. Rate a few titles in the ✍️ Rate tab.")
    else:
        before = st.session_state.get("before", {}).get((user_id, kind))
        new_mark = ["🆕 " if before is not None and t not in before else ""
                    for t in recs["title_id"]]
        recs["Title"] = [m + t for m, t in zip(new_mark, recs["title"])]

        src = recs["source"].iloc[0]
        if kind == "series":
            live = recs["generated_at"].max() > pd.Timestamp(run["finished_at"]).tz_convert(APP_TZ).tz_localize(None)
            label = ("live update / content" if live else "batch / content") + \
                    " · genre taste profile blended with IMDb quality"
        else:
            label = SOURCE_TEXT.get(src, src)
        c1, c2 = st.columns([5, 1])
        c1.caption(f"Source: **{label}** · generated {recs['generated_at'].max():%d %b %Y %H:%M}")
        if c2.button("🔄 Refresh", use_container_width=True):
            snapshot_recs(user_id)
            refresh_user(user_id)
            st.rerun()

        if kind == "movie":
            table = pd.DataFrame({
                "#": recs["rank"], "Title": recs["Title"], "Year": recs["release_year"],
                "Genres": recs["genres"], "Predicted rating": recs["score"],
                "Because you liked": recs["because_you_liked"].fillna("–")})
            config = {"Predicted rating": st.column_config.ProgressColumn(
                          min_value=0.5, max_value=5.0, format="%.2f ★"),
                      "Year": st.column_config.NumberColumn(format="%d")}
        else:
            table = pd.DataFrame({
                "#": recs["rank"], "Title": recs["Title"],
                "Years": recs.apply(years, axis=1), "Seasons": recs["n_seasons"],
                "Genres": recs["genres"], "IMDb": recs["imdb_rating"],
                "Match score": recs["score"],
                "Because you liked": recs["because_you_liked"].fillna("–")})
            config = {"Match score": st.column_config.ProgressColumn(
                          min_value=0.5, max_value=1.0, format="%.3f"),
                      "IMDb": st.column_config.NumberColumn(format="%.1f")}
        st.dataframe(table, hide_index=True, use_container_width=True, column_config=config)

    with st.expander("SQL behind this table"):
        st.code(RECS_SQL.replace("%(u)s", str(user_id)).replace("%(kind)s", f"'{kind}'"),
                language="sql")


# --------------------------------------------------------------------------- 2. Rate
with tab_rate:
    cat = catalogue()
    title_id = st.selectbox("Find a movie or series", cat["title_id"].tolist(),
                            format_func=dict(zip(cat["title_id"], cat["label"])).get,
                            index=None, placeholder="Start typing a title…")
    if title_id is not None:
        info = q("SELECT * FROM title_overview WHERE title_id = %(t)s", {"t": title_id}).iloc[0]
        mine = q("SELECT rating::float AS rating FROM ratings WHERE user_id = %(u)s AND title_id = %(t)s",
                 {"u": user_id, "t": title_id})
        c1, c2, c3 = st.columns(3)
        c1.metric("IMDb", "–" if pd.isna(info["imdb_rating"]) else f"{info['imdb_rating']:.1f}")
        c2.metric("CineMatch users", "–" if pd.isna(info["avg_rating"]) else f"{info['avg_rating']:.2f} ★",
                  help=f"{int(info['n_ratings'])} ratings")
        c3.metric("Your rating", "–" if mine.empty else f"{mine['rating'].iloc[0]:.1f} ★")
        detail = info["genres"] or "no genres"
        if info["title_type"] == "series":
            seasons = "" if pd.isna(info["n_seasons"]) else f" · {plural(info['n_seasons'], 'season')}"
            eps = "" if pd.isna(info["n_episodes"]) else f" · {plural(info['n_episodes'], 'episode')}"
            detail = f"📺 series ({years(info)}){seasons}{eps} · {detail}"
        st.caption(detail)

        value = st.slider("Your rating", 0.5, 5.0, 4.0 if mine.empty else float(mine["rating"].iloc[0]),
                          step=0.5, format="%.1f ★")
        if st.button("💾 Save rating", type="primary"):
            snapshot_recs(user_id)
            execute("""INSERT INTO ratings (user_id, title_id, rating) VALUES (%s, %s, %s)
                       ON CONFLICT (user_id, title_id)
                       DO UPDATE SET rating = EXCLUDED.rating, rated_at = now()""",
                    (user_id, title_id, value))
            src = refresh_user(user_id)
            # write the message to the session and rerun, so every tab redraws with
            # the new data (guide §13: tabs are all drawn in the same run)
            st.session_state["flash"] = (f"Saved {value:.1f} ★ for {info['title']}. "
                                         f"Your lists were updated ({src['movie']} / {src['series']}).")
            st.rerun()

    st.subheader("Your last 10 ratings")
    last = q("""SELECT t.title, t.title_type AS type, r.rating::float AS rating, r.rated_at
                FROM ratings r JOIN titles t USING (title_id)
                WHERE r.user_id = %(u)s ORDER BY r.rated_at DESC, t.title LIMIT 10""", {"u": user_id})
    if last.empty:
        st.caption("No ratings yet.")
    else:
        st.dataframe(last, hide_index=True, use_container_width=True,
                     column_config={"rating": st.column_config.NumberColumn(format="%.1f ★"),
                                    "rated_at": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm")})


# --------------------------------------------------------------------------- 3. Profile
with tab_profile:
    stats = q("""SELECT COUNT(*) FILTER (WHERE t.title_type = 'movie')  AS movies,
                        COUNT(*) FILTER (WHERE t.title_type = 'series') AS series,
                        AVG(r.rating)::float AS avg, MIN(r.rated_at) AS first, MAX(r.rated_at) AS last
                 FROM ratings r JOIN titles t USING (title_id) WHERE r.user_id = %(u)s""",
              {"u": user_id}).iloc[0]
    if stats["movies"] + stats["series"] == 0:
        favs = q("SELECT favourite_genres FROM users WHERE user_id = %(u)s", {"u": user_id}).iloc[0, 0]
        st.info("No ratings yet." + (f" Favourite genres: {', '.join(favs)}." if len(favs) else ""))
    else:
        c = st.columns(5)
        c[0].metric("Movies rated", int(stats["movies"]))
        c[1].metric("Series rated", int(stats["series"]))
        c[2].metric("Average rating", f"{stats['avg']:.2f} ★")
        c[3].metric("First rating", f"{stats['first']:%d %b %Y}")
        c[4].metric("Latest rating", f"{stats['last']:%d %b %Y}")

        left, right = st.columns(2)
        with left:
            st.subheader("Genres you watch")
            g = q("""SELECT g.name AS genre, COUNT(*) AS ratings
                     FROM ratings r JOIN title_genres tg USING (title_id) JOIN genres g USING (genre_id)
                     WHERE r.user_id = %(u)s GROUP BY g.name ORDER BY ratings DESC""", {"u": user_id})
            st.bar_chart(g, x="genre", y="ratings", horizontal=True, sort="-ratings")
        with right:
            st.subheader("Your favourites")
            fav = q("""SELECT t.title, t.title_type AS type, r.rating::float AS rating
                       FROM ratings r JOIN titles t USING (title_id)
                       WHERE r.user_id = %(u)s ORDER BY r.rating DESC, r.rated_at DESC LIMIT 15""",
                    {"u": user_id})
            st.dataframe(fav, hide_index=True, use_container_width=True,
                         column_config={"rating": st.column_config.NumberColumn(format="%.1f ★")})


# --------------------------------------------------------------------------- 4. Similar
with tab_similar:
    cat = catalogue()
    ids = cat["title_id"].tolist()
    pick = st.selectbox("Pick a title", ids, index=ids.index(2571),
                        format_func=dict(zip(cat["title_id"], cat["label"])).get, key="similar_pick")
    left, right = st.columns(2)
    with left:
        st.subheader("Movies people rate alike")
        nb = q("""SELECT s.rank AS "#", t.title AS "Title", t.release_year AS "Year",
                         s.similarity AS "Similarity"
                  FROM title_similarities s JOIN titles t ON t.title_id = s.similar_title_id
                  WHERE s.run_id = %(r)s AND s.title_id = %(t)s AND t.title_type = 'movie'
                  ORDER BY s.rank LIMIT 10""", {"r": run["run_id"], "t": pick})
        if nb.empty:
            st.info("No kNN neighbours: the model only covers movies with at least 5 ratings.")
        else:
            st.dataframe(nb, hide_index=True, use_container_width=True, column_config={
                "Year": st.column_config.NumberColumn(format="%d"),
                "Similarity": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})
            st.caption("Item kNN: adjusted cosine similarity of mean-centred ratings (title_similarities).")
    with right:
        st.subheader("Series with a similar feel")
        model, series = _content_model(run["run_id"], run["params"])
        cand = series[series != pick]
        ci = model.t_index[cand].to_numpy()
        cos = (model.X[ci] @ model.X[model.t_index[pick]].T).toarray().ravel()
        score = 0.7 * cos + 0.3 * model.quality[ci]
        top = np.argsort(-score, kind="stable")[:10]
        sim = q("SELECT title_id, title, release_year, end_year, imdb_rating, genres "
                "FROM title_overview WHERE title_id = ANY(%(ids)s)",
                {"ids": [int(x) for x in cand[top]]}).set_index("title_id").loc[cand[top]]
        st.dataframe(pd.DataFrame({
            "Title": sim["title"].to_numpy(), "Years": sim.apply(years, axis=1).to_numpy(),
            "Genres": sim["genres"].to_numpy(), "IMDb": sim["imdb_rating"].to_numpy(),
            "Score": score[top]}), hide_index=True, use_container_width=True, column_config={
            "IMDb": st.column_config.NumberColumn(format="%.1f"),
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})
        st.caption("0.7 × genre cosine (IDF-weighted) + 0.3 × IMDb weighted-rating quality.")


# --------------------------------------------------------------------------- 5. Model & metrics
with tab_model:
    m = run["metrics"]
    knn, pop, con = m["item_knn"], m["popularity_baseline"], m["content_genre"]
    c = st.columns(4)
    c[0].metric("kNN RMSE", f"{knn['rmse']:.4f}", f"{knn['rmse'] - pop['rmse']:+.4f} vs popularity",
                delta_color="inverse")
    c[1].metric("kNN hit rate@10", f"{knn['hit_rate@10']:.3f}",
                f"{knn['hit_rate@10'] - pop['hit_rate@10']:+.3f} vs popularity")
    c[2].metric("kNN NDCG@10", f"{knn['ndcg@10']:.4f}", f"{knn['ndcg@10'] - pop['ndcg@10']:+.4f} vs popularity")
    c[3].metric("Distinct movies recommended", knn["distinct_titles_recommended"],
                f"{knn['distinct_titles_recommended'] - pop['distinct_titles_recommended']:+d} vs popularity")

    st.subheader("Evaluation on the held-out 20% (latest ratings of each user, movies only)")
    table = pd.DataFrame({"item kNN": knn, "popularity": pop, "content": con}).reindex(train.REPORT_ROWS)
    # convert to text ourselves: Streamlit ignores na_rep and would print "None" (guide §13)
    st.dataframe(table.astype(float).map(fmt_metric), use_container_width=True)
    st.caption("Content model has no rating prediction, so RMSE/MAE and the like/dislike metrics do not apply. "
               "It is evaluated on movies and applied to series, which have no user ratings.")

    left, right = st.columns(2)
    with left:
        st.subheader("Content model: α sensitivity")
        grid = m["content_alpha_grid"]
        st.dataframe(pd.DataFrame([{"α": float(a), "precision@10": v["precision@10"],
                                    "hit_rate@10": v["hit_rate@10"], "ndcg@10": v["ndcg@10"],
                                    "distinct titles": v["distinct_titles_recommended"]}
                                   # JSONB stores object keys sorted by length, so re-sort by α
                                   for a, v in sorted(grid.items(), key=lambda kv: float(kv[0]))]),
                     hide_index=True, use_container_width=True,
                     column_config={k: st.column_config.NumberColumn(format="%.3f")
                                    for k in ["α", "precision@10", "hit_rate@10", "ndcg@10"]})
        st.caption("score = α · genre match + (1 − α) · IMDb quality")
    with right:
        st.subheader("Relational vs JSONB")
        b = q("SELECT task, structure, median_ms FROM benchmarks")
        if b.empty:
            st.info("No benchmark yet. Run `python -m src.benchmark`.")
        else:
            pv = b.pivot(index="task", columns="structure", values="median_ms")
            pv = pv.reindex(["training_matrix", "user_profile", "ratings_of_one_title",
                             "insert_rating", "storage_size"])
            ratio = pv["jsonb"] / pv["relational"]
            pv["JSONB vs relational"] = [f"{r:.1f}× slower" if r >= 1 else f"{1 / r:.1f}× faster"
                                         for r in ratio]
            pv.loc["storage_size", "JSONB vs relational"] = f"{1 / ratio['storage_size']:.1f}× smaller"
            pv["unit"] = ["ms"] * 4 + ["MB"]
            st.dataframe(pv[["relational", "jsonb", "unit", "JSONB vs relational"]],
                         use_container_width=True,
                         column_config={c: st.column_config.NumberColumn(format="%.2f")
                                        for c in ["relational", "jsonb"]})

    st.subheader("Model runs")
    runs = q("""SELECT run_id, model_name, started_at, finished_at,
                       EXTRACT(EPOCH FROM finished_at - started_at)::float AS seconds,
                       (metrics->'item_knn'->>'rmse')::float AS knn_rmse,
                       (metrics->'item_knn'->>'hit_rate@10')::float AS "knn_hit@10", is_active
                FROM model_runs ORDER BY run_id DESC""")
    st.dataframe(runs, hide_index=True, use_container_width=True, column_config={
        "seconds": st.column_config.NumberColumn(format="%.1f"),
        "knn_rmse": st.column_config.NumberColumn(format="%.4f"),
        "knn_hit@10": st.column_config.NumberColumn(format="%.4f")})

    if st.button("🧠 Retrain models now"):
        with st.spinner("Training on everything in the database…"):
            result = train.run(verbose=False)
        st.session_state["flash"] = (f"Run #{result['run_id']} is now active "
                                     f"({result['timings']['total_s']:.1f} s).")
        st.rerun()
