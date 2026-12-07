"""Effect of data structure: the same ratings stored relationally vs as one JSONB document per user.

Four tasks are run against both structures. Each is timed REPEATS times inside a
transaction that is always rolled back (so the write test changes nothing); the
first WARMUP runs are discarded and the median is reported.

Run:  python -m src.benchmark
"""
import statistics
import time

from src.db import connect

REPEATS = 15
WARMUP = 2
USER = 414      # most active user (2,698 ratings)
TITLE = 356     # Forrest Gump, the most rated title

TASKS = {
    "training_matrix": {
        "relational": ("SELECT user_id, title_id, rating FROM ratings", {}),
        "jsonb": ("""
            SELECT d.user_id, (e->>'title_id')::int AS title_id, (e->>'rating')::numeric AS rating
            FROM user_documents d, jsonb_array_elements(d.doc->'ratings') e""", {}),
    },
    "user_profile": {
        "relational": ("""
            SELECT r.title_id, t.title, t.title_type, r.rating, r.rated_at,
                   array_agg(g.name ORDER BY g.name) AS genres
            FROM ratings r
            JOIN titles t USING (title_id)
            LEFT JOIN title_genres tg USING (title_id)
            LEFT JOIN genres g USING (genre_id)
            WHERE r.user_id = %(u)s
            GROUP BY r.title_id, t.title, t.title_type, r.rating, r.rated_at
            ORDER BY r.rated_at""", {"u": USER}),
        "jsonb": ("SELECT doc FROM user_documents WHERE user_id = %(u)s", {"u": USER}),
    },
    "ratings_of_one_title": {
        "relational": ("SELECT user_id, rating FROM ratings WHERE title_id = %(m)s", {"m": TITLE}),
        "jsonb": ("""
            SELECT d.user_id, (e->>'rating')::numeric AS rating
            FROM user_documents d, jsonb_array_elements(d.doc->'ratings') e
            WHERE (e->>'title_id')::int = %(m)s""", {"m": TITLE}),
    },
    "insert_rating": {
        "relational": ("""
            INSERT INTO ratings (user_id, title_id, rating) VALUES (%(u)s, %(new)s, 4.0)
            ON CONFLICT (user_id, title_id) DO UPDATE
            SET rating = EXCLUDED.rating, rated_at = now()""", {"u": USER}),
        "jsonb": ("""
            UPDATE user_documents
            SET doc = jsonb_set(doc, '{ratings}', (doc->'ratings') || jsonb_build_array(
                      jsonb_build_object('title_id', %(new)s::int, 'rating', 4.0,
                                         'rated_at', now())))
            WHERE user_id = %(u)s""", {"u": USER}),
    },
}

DESCRIPTIONS = {
    "training_matrix": "all (user, title, rating) rows - what the model trains on",
    "user_profile": f"everything about user {USER} incl. titles and genres",
    "ratings_of_one_title": f"all ratings of title {TITLE} (Forrest Gump)",
    "insert_rating": f"add one rating for user {USER} (rolled back)",
}

SIZE_SQL = """
SELECT pg_total_relation_size('ratings') + pg_total_relation_size('titles')
     + pg_total_relation_size('title_genres') + pg_total_relation_size('genres'),
       pg_total_relation_size('user_documents')
"""


def time_query(conn, sql, params):
    times = []
    for _ in range(REPEATS):
        with conn.transaction(force_rollback=True), conn.cursor() as cur:
            t = time.perf_counter()
            cur.execute(sql, params)
            if cur.description is not None:
                cur.fetchall()                   # include transferring the result to the client
            times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times[WARMUP:])


def run(verbose=True):
    log = print if verbose else (lambda *a, **kw: None)
    rows = []
    with connect() as conn:
        conn.autocommit = True                   # each measurement manages its own transaction
        new_title = conn.execute(
            "SELECT MIN(title_id) FROM titles WHERE title_type = 'movie' AND title_id NOT IN "
            "(SELECT title_id FROM ratings WHERE user_id = %s)", (USER,)).fetchone()[0]

        log(f"{'task':<22}{'relational':>12}{'jsonb':>12}   jsonb vs relational")
        for task, variants in TASKS.items():
            res = {}
            for structure, (sql, params) in variants.items():
                res[structure] = time_query(conn, sql, {**params, "new": new_title})
                rows.append((task, structure, res[structure], REPEATS, DESCRIPTIONS[task]))
            ratio = res["jsonb"] / res["relational"]
            verdict = f"{ratio:.1f}x slower" if ratio >= 1 else f"{1 / ratio:.1f}x faster"
            log(f"{task:<22}{res['relational']:>10.2f}ms{res['jsonb']:>10.2f}ms   {verdict}")

        rel_bytes, doc_bytes = conn.execute(SIZE_SQL).fetchone()
        rel_mb, doc_mb = rel_bytes / 2**20, doc_bytes / 2**20
        log(f"{'storage size':<22}{rel_mb:>10.1f}MB{doc_mb:>10.1f}MB")
        size_note = "value is megabytes (pg_total_relation_size), not milliseconds"
        rows += [("storage_size", "relational", rel_mb, 1,
                  size_note + "; ratings + titles + title_genres + genres"),
                 ("storage_size", "jsonb", doc_mb, 1, size_note + "; user_documents (TOAST-compressed)")]

        with conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM benchmarks")
            cur.executemany("INSERT INTO benchmarks (task, structure, median_ms, repeats, note) "
                            "VALUES (%s, %s, %s, %s, %s)", rows)
    log(f"\n{len(rows)} rows written to benchmarks "
        f"(median of {REPEATS - WARMUP} runs after {WARMUP} warm-up runs)")
    return rows


if __name__ == "__main__":
    run()
