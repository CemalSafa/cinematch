# CineMatch: A Hybrid Movie and Series Recommender with a Two-Way PostgreSQL–Machine Learning Data Flow

**Course:** CMP307 Database Management Systems, 2026–2027 Fall
**Project:** Database and Machine Learning Integration: recommendation system scenario
**Student:** Cemal Safa Çelik · 240408026
**Institution:** Biruni University, Faculty of Engineering and Natural Sciences
**Repository:** https://github.com/CemalSafa/cinematch

---

## Abstract

CineMatch is a recommender for movies and TV series built to show how a relational database
takes part in a machine-learning system beyond storing data. Two public datasets, MovieLens
*ml-latest-small* (610 users, 100,836 ratings) and the IMDb non-commercial datasets, are cleaned,
normalised to third normal form and bulk-loaded into PostgreSQL 16. All models read their
training data from the database with SQL, and all model output (item neighbours,
recommendations, evaluation metrics and parameters) is written back to the database in a single
transaction, from which a Streamlit application reads every screen. Movies are recommended with
item-based k-nearest-neighbour collaborative filtering on mean-centred ratings; series, which
have no user ratings, are recommended with a content-based model that turns a user's movie
ratings into an IDF-weighted genre profile and blends it with the IMDb weighted rating. On a
per-user temporal 80/20 split, item kNN reaches an RMSE of 0.9383 and a hit rate@10 of 0.394,
beating a popularity baseline (0.9651 and 0.311) on every metric while recommending 1,243
distinct movies instead of 98. When a user rates a title in the app, the rating is stored and
that user's two lists are re-scored from the stored model in about 30 ms, reproducing the
batch results exactly for unchanged users. A controlled experiment stores the same ratings
relationally and as one JSONB document per user: JSONB is twice as fast for fetching one user's
history and half the size, but 2× slower for the full training matrix, about 50× slower for
"who rated this title" and about 26× slower for writes. For a system that writes ratings
continuously and queries them by title, the relational design is the right choice.

---

## 1 Introduction

### 1.1 Problem

Streaming catalogues contain thousands of titles, and users find only a small part of them on
their own. A recommender ranks unseen titles by how likely a user is to enjoy them. The project
brief asks for more than a trained model: the data must live in a database, the model must
query it, and the model's output must flow back into the database and be shown by the
system. CineMatch therefore treats the database as the hub of the whole pipeline, not as a
file the model happens to read.

A second, practical problem is that the two kinds of item behave differently. MovieLens holds
user ratings for movies, so collaborative filtering works there. TV series have almost no
ratings in MovieLens, so collaborative filtering cannot recommend them. CineMatch handles this
with a hybrid design: a collaborative model for movies and a content model for series that
reuses what the user's movie ratings say about their taste.

### 1.2 Why PostgreSQL

- **Relational integrity.** Ratings, titles and genres are naturally relational; foreign keys,
  `CHECK` constraints and composite keys let the database itself reject invalid data (for
  example, series details attached to a movie).
- **Bulk loading.** `COPY ... FROM STDIN` loads 100,836 ratings and 182,500 neighbour rows in
  seconds, far faster than row-by-row `INSERT`.
- **Transactions.** The model write-back (a new run, its neighbours, 12,200 recommendations,
  switching the active run) happens atomically, so the app never sees a half-written model.
- **JSONB in the same engine.** PostgreSQL stores documents as well as tables, so the effect of
  the data structure can be measured on identical data in one system.
- **Open source and widely used,** with a mature Python driver (psycopg 3).

### 1.3 Real-world use

Item-to-item collaborative filtering is the approach Amazon described for product
recommendations [4], and neighbourhood and latent-factor models were central to the Netflix
Prize [3]. Combining collaborative and content-based signals (a hybrid recommender [10]) is the
standard answer to the cold-start problem for new items and new users.

### 1.4 Technical questions

1. Can a model be trained, evaluated and served entirely from data retrieved with SQL, with its
   results written back to the same database?
2. How does item kNN compare with a popularity baseline on rating prediction and top-10 ranking?
3. Can items without any ratings (series) be recommended from a user's movie ratings?
4. Can a single user's recommendations be refreshed immediately after a new rating, without
   retraining, and still match the batch model exactly?
5. How does storing ratings relationally versus as JSONB documents affect speed and size?

### 1.5 Theory

**Mean-centring with shrinkage.** Users rate on different scales, so each rating is expressed
relative to the user's mean. A user with very few ratings has an unreliable mean (with a single
rating the centred value is always 0), so the mean is shrunk towards the global mean μ with a
prior of β = 5 pseudo-ratings:

$$\bar r_u = \frac{\sum_{j \in I_u} r_{uj} + \beta\,\mu}{|I_u| + \beta}, \qquad \tilde r_{uj} = r_{uj} - \bar r_u$$

**Adjusted cosine similarity** between items *i* and *j* is the cosine of their mean-centred
rating vectors over users [2]:

$$s_{ij} = \frac{\sum_u \tilde r_{ui}\,\tilde r_{uj}}{\sqrt{\sum_u \tilde r_{ui}^2}\,\sqrt{\sum_u \tilde r_{uj}^2}}$$

Only the k = 50 most similar items with s > 0 are kept for each item (the neighbourhood N(i)).

**Item kNN prediction** with a shrinkage term λ = 5 in the denominator, which pulls predictions
based on little similarity mass towards the user's mean:

$$\hat r_{ui} = \operatorname{clip}_{[0.5,\,5]}\!\left(\bar r_u + \frac{\sum_{j \in N(i) \cap I_u} s_{ij}\,\tilde r_{uj}}{\sum_{j \in N(i) \cap I_u} |s_{ij}| + \lambda}\right)$$

The explanation shown to the user ("because you liked") is the rated item *j* with the largest
contribution $s_{ij}\,\tilde r_{uj}$.

**IDF-weighted genre vectors.** Each title *i* is a genre vector $x_i$ with weight
$\text{idf}(g) = \log(N / n_g)$ for each of its genres, where N is the number of titles and
$n_g$ the number of titles with genre g; the vector is L2-normalised. Rare genres (Film-Noir)
therefore say more about a title than common ones (Drama).

**Content profile.** A user's taste is the sum of the genre vectors of the titles they rated,
weighted by the centred rating, so liked genres pull the profile towards them and disliked
genres push it away [11]:

$$p_u = \sum_{j \in I_u} \tilde r_{uj}\, x_j \qquad\text{(no ratings: } p_u = \text{idf of the user's favourite genres)}$$

**IMDb weighted rating** (a Bayesian average) protects against titles with few votes:

$$WR_i = \frac{v_i}{v_i + m} R_i + \frac{m}{v_i + m} C$$

with $R_i$ the IMDb rating, $v_i$ the vote count, m = 100,000 and C the catalogue mean (6.85).

**Content score** blends taste match and quality with α = 0.3:

$$\text{score}_{ui} = \alpha\,\frac{\cos(p_u, x_i) + 1}{2} + (1 - \alpha)\,\frac{WR_i - 1}{9}$$

---

## 2 System Architecture

![CineMatch architecture](architecture.png)

*Figure 1. Components, protocols and data flow. The source is `docs/architecture.svg`.*

| Component | File | Role |
|---|---|---|
| PostgreSQL 16 | `db/schema.sql` | Single source of truth: catalogue, ratings, model output, experiment tables |
| ETL | `src/load_data.py` | Reads MovieLens CSV and IMDb TSV once, cleans and normalises, loads with `COPY` |
| Batch ML pipeline | `src/train.py`, `recommender.py`, `content.py` | Reads with SQL, evaluates, refits, writes back in one transaction |
| Online scorer | `src/online.py` | Re-scores one user from stored neighbours and parameters after a rating |
| Benchmark | `src/benchmark.py` | Times relational vs JSONB on four tasks |
| App | `app/streamlit_app.py` | Five tabs; every table and chart is a SQL query |

**Protocols.** The browser talks to the Streamlit server over HTTP and a WebSocket (port 8501).
All Python components talk to PostgreSQL over its wire protocol on TCP port 5432, through
psycopg 3 (SQLAlchemy is used only so that `pandas.read_sql` can run queries). Bulk transfers use
the `COPY FROM STDIN` sub-protocol.

**Data flow.**
1. *Load:* raw files → ETL → `users`, `titles`, `series_details`, `genres`, `title_genres`,
   `ratings`, and a JSONB copy in `user_documents`.
2. *Train:* four `SELECT` queries → temporal split → evaluation of three models → refit on all
   data → `model_runs`, `title_similarities`, `recommendations` (one transaction).
3. *Serve:* the app reads recommendations, neighbours and metrics with SQL.
4. *Feedback:* a new rating is written with `INSERT ... ON CONFLICT DO UPDATE`; the online scorer
   reads the user's ratings and the stored neighbours and replaces that user's 20
   recommendation rows. The next batch run trains on the new ratings too.

**Deployment.** Everything runs on a single machine (localhost); PostgreSQL runs in a Docker
container. There is no cache layer between the app and the database: the app always shows what
is in the database. The only in-process cache is the content model inside the online scorer,
keyed by the active run id.

---

## 3 Database Design

### 3.1 ER diagram

```mermaid
erDiagram
    USERS ||--o{ RATINGS : gives
    TITLES ||--o{ RATINGS : receives
    TITLES ||--o| SERIES_DETAILS : "is a (series only)"
    TITLES ||--o{ TITLE_GENRES : has
    GENRES ||--o{ TITLE_GENRES : classifies
    MODEL_RUNS ||--o{ TITLE_SIMILARITIES : produces
    TITLES ||--o{ TITLE_SIMILARITIES : "item / neighbour"
    USERS ||--o{ RECOMMENDATIONS : receives
    TITLES ||--o{ RECOMMENDATIONS : "recommended / reason"
    MODEL_RUNS |o--o{ RECOMMENDATIONS : generated_by

    USERS {
        int user_id PK
        text display_name
        timestamptz created_at
        bool is_imported
        text_array favourite_genres
    }
    TITLES {
        int title_id PK
        text title_type "movie | series"
        text title
        smallint release_year
        smallint runtime_minutes
        text imdb_id
        int tmdb_id
        numeric imdb_rating
        int imdb_votes
        text data_source "movielens | imdb"
    }
    SERIES_DETAILS {
        int title_id PK, FK
        text title_type FK "always series"
        text series_kind
        smallint end_year
        smallint n_seasons
        int n_episodes
    }
    GENRES {
        smallint genre_id PK
        text name UK
    }
    TITLE_GENRES {
        int title_id PK, FK
        smallint genre_id PK, FK
    }
    RATINGS {
        int user_id PK, FK
        int title_id PK, FK
        numeric rating "0.5 to 5.0"
        timestamptz rated_at
    }
    MODEL_RUNS {
        int run_id PK
        text model_name
        jsonb params
        jsonb metrics
        jsonb timings
        bool is_active "at most one TRUE"
    }
    TITLE_SIMILARITIES {
        int run_id PK, FK
        int title_id PK, FK
        int similar_title_id PK, FK
        real similarity
        smallint rank
    }
    RECOMMENDATIONS {
        int user_id PK, FK
        text kind PK "movie | series"
        smallint rank PK
        int title_id FK
        real score
        int reason_title_id FK
        text source
        int run_id FK
    }
```

Two further tables support the experiment: `user_documents(user_id PK, doc JSONB)` and
`benchmarks(bench_id PK, task, structure, median_ms, repeats, note)`. The view `title_overview`
joins a title with its series details, its genres (`string_agg`) and its rating count and
average.

### 3.2 Tables and types

| Table | Rows | Key design points |
|---|---|---|
| `users` | 610 | `GENERATED BY DEFAULT AS IDENTITY`; imported ids are kept, and the sequence is moved past them so app users start at 611; `favourite_genres TEXT[]` for cold start |
| `titles` | 12,574 | 9,655 MovieLens movies, 87 MovieLens series, 2,832 IMDb-only series (ids from 1,000,001); `CHECK (title_type IN ('movie','series'))` |
| `series_details` | 2,919 | 1:1 subtype of `titles` for series only |
| `genres` / `title_genres` | 27 / 31,925 | genre dictionary and many-to-many link |
| `ratings` | 100,836 | `NUMERIC(2,1)` with `CHECK (rating BETWEEN 0.5 AND 5.0)`; `TIMESTAMPTZ rated_at` |
| `model_runs` | 1 per run | parameters, metrics and timings as `JSONB` |
| `title_similarities` | 182,500 | 3,650 movies × 50 neighbours, per run |
| `recommendations` | 12,200 | 610 users × (10 movies + 10 series); `source` ∈ batch, online, cold_start, content |

### 3.3 Supertype/subtype with a composite foreign key

Movies and series share most attributes, and ratings, genres and recommendations must refer to
either, so both live in one supertype table `titles` with a discriminator `title_type`.
Attributes that only make sense for series (end year, seasons, episodes) live in the subtype
table `series_details`, so movies do not carry empty columns.

The subtype rule "only a series can have series details" is enforced by the database rather
than by application code:

```sql
CREATE TABLE titles (..., UNIQUE (title_id, title_type));
CREATE TABLE series_details (
    title_id   INTEGER PRIMARY KEY,
    title_type TEXT NOT NULL DEFAULT 'series' CHECK (title_type = 'series'),
    ...,
    FOREIGN KEY (title_id, title_type) REFERENCES titles (title_id, title_type) ON DELETE CASCADE);
```

Attaching series details to *The Matrix* (a movie) fails with
`violates foreign key constraint "series_details_title_id_title_type_fkey"`, because the pair
(2571, 'series') does not exist in `titles`.

### 3.4 Normalisation

- **1NF:** MovieLens stores genres as one string (`Action|Sci-Fi|Thriller`), a repeating group.
  They are split into `genres` and `title_genres`. The year embedded in titles such as
  "Matrix, The (1999)" is moved into `release_year`.
- **2NF:** in the composite-key tables (`ratings`, `title_genres`, `title_similarities`,
  `recommendations`) every non-key attribute depends on the whole key.
- **3NF:** title attributes (name, year, IMDb rating) are stored once in `titles`, not repeated
  in `ratings` or `recommendations`; genre names are stored once in `genres`.
- **Deliberate denormalisation:** `user_documents` duplicates the ratings in document form. It is
  not used by the application; it exists only for the data-structure experiment.

### 3.5 Indexes

| Index | Serves |
|---|---|
| `ratings` PK `(user_id, title_id)` | one rating per user and title; "all ratings of user *u*" (profile, online scoring) |
| `idx_ratings_title (title_id)` | "all ratings of title *m*" (title averages, the benchmark); the PK cannot help because it starts with `user_id` |
| `idx_title_sim_similar (run_id, similar_title_id)` | online scoring: "candidates whose neighbourhood contains a title the user rated" |
| `title_similarities` PK `(run_id, title_id, similar_title_id)` | "neighbours of title *i*" (Similar tab) |
| `uq_model_runs_active` partial unique index on `(is_active) WHERE is_active` | at most one active model at a time |
| `idx_titles_type`, `idx_titles_imdb`, `idx_title_genres_genre` | filtering by type, matching IMDb ids, titles of a genre |

`EXPLAIN ANALYZE` confirms that the online neighbour query uses `idx_title_sim_similar`
(Index Scan, 104,357 rows for the most active user).

### 3.6 Where the data is stored

The data exists in two places, with different roles:

| Location | Contents | Role |
|---|---|---|
| `data/raw/` on the host (286 MB) | MovieLens CSV files and IMDb TSV files, as downloaded | Read **once** by the ETL; never read again |
| PostgreSQL 16 database `cinematch` (46 MB) | 11 tables and one view: the cleaned data, the model output and the experiment data | The single source of truth for the models and the app |

PostgreSQL runs in the Docker container `cinematch-db` (image `postgres:16`) and listens on TCP
port 5432, which is published to the host. Its data directory, `/var/lib/postgresql/data`, is a
Docker volume, so the data survives stopping, restarting and rebooting the container.

```psql
$ docker ps --filter name=cinematch-db
NAMES          IMAGE         STATUS          PORTS
cinematch-db   postgres:16   Up 36 minutes   0.0.0.0:5432->5432/tcp

$ docker inspect cinematch-db --format '{{range .Mounts}}{{.Type}} -> {{.Destination}}{{end}}'
volume -> /var/lib/postgresql/data
```

```psql
cinematch=# SELECT current_database() AS database, current_user AS owner,
                   pg_size_pretty(pg_database_size(current_database())) AS size,
                   split_part(version(), ' ', 2) AS postgres_version;
 database  |   owner   | size  | postgres_version
-----------+-----------+-------+------------------
 cinematch | cinematch | 46 MB | 16.16
```

The raw files on the host:

```psql
data/raw/imdb/title.basics.tsv.gz            220.8 MB
data/raw/imdb/title.episode.tsv.gz            53.2 MB
data/raw/imdb/title.ratings.tsv.gz             8.4 MB
data/raw/ml-latest-small/links.csv             0.2 MB
data/raw/ml-latest-small/movies.csv            0.5 MB
data/raw/ml-latest-small/ratings.csv           2.4 MB
```

The raw files are not in the Git repository (`data/raw/` is in `.gitignore`), because the IMDb
licence does not allow redistribution; `scripts/download_data.sh` fetches them (Section 4.1).

### 3.7 Inspecting the database and its tables

The database can be opened from any terminal with the `psql` client inside the container:

```bash
docker exec -it cinematch-db psql -U cinematch -d cinematch
```

`\dt` lists the eleven tables and `\dv` the view:

```psql
cinematch=# \dt
                List of relations
 Schema |        Name        | Type  |   Owner
--------+--------------------+-------+-----------
 public | benchmarks         | table | cinematch
 public | genres             | table | cinematch
 public | model_runs         | table | cinematch
 public | ratings            | table | cinematch
 public | recommendations    | table | cinematch
 public | series_details     | table | cinematch
 public | title_genres       | table | cinematch
 public | title_similarities | table | cinematch
 public | titles             | table | cinematch
 public | user_documents     | table | cinematch
 public | users              | table | cinematch
(11 rows)

cinematch=# \dv
 Schema |      Name      | Type |   Owner
--------+----------------+------+-----------
 public | title_overview | view | cinematch
```

The tables fall into three groups: the data (`users`, `titles`, `series_details`, `genres`,
`title_genres`, `ratings`), the model output written back by the pipeline (`model_runs`,
`title_similarities`, `recommendations`) and the data-structure experiment (`user_documents`,
`benchmarks`). Row counts in the running system:

```psql
cinematch=# SELECT 'ratings' AS table_name, COUNT(*) AS rows FROM ratings UNION ALL ...;
     table_name     |  rows
--------------------+--------
 users              |    610
 titles             |  12574
 series_details     |   2919
 genres             |     27
 title_genres       |  31925
 ratings            | 100838
 user_documents     |    610
 model_runs         |      1
 title_similarities | 182500
 recommendations    |  12200
 benchmarks         |     10
```

`ratings` holds the 100,836 MovieLens ratings plus two ratings entered through the app during
testing, which shows that ratings given in the app are stored in the same table.

`\d` shows the structure of a table: column types, keys, constraints and indexes. The central
`ratings` table:

```psql
cinematch=# \d ratings
                        Table "public.ratings"
  Column  |           Type           | Collation | Nullable | Default
----------+--------------------------+-----------+----------+---------
 user_id  | integer                  |           | not null |
 title_id | integer                  |           | not null |
 rating   | numeric(2,1)             |           | not null |
 rated_at | timestamp with time zone |           | not null | now()
Indexes:
    "ratings_pkey" PRIMARY KEY, btree (user_id, title_id)
    "idx_ratings_title" btree (title_id)
Check constraints:
    "ratings_rating_check" CHECK (rating >= 0.5 AND rating <= 5.0)
Foreign-key constraints:
    "ratings_title_id_fkey" FOREIGN KEY (title_id) REFERENCES titles(title_id) ON DELETE CASCADE
    "ratings_user_id_fkey" FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
```

Sample rows from the data tables:

```psql
cinematch=# SELECT user_id, display_name, is_imported FROM users ORDER BY user_id LIMIT 3;
 user_id | display_name | is_imported
---------+--------------+-------------
       1 | User 1       | t
       2 | User 2       | t
       3 | User 3       | t

cinematch=# SELECT title_id, title_type, title, release_year, imdb_id, imdb_rating, data_source
            FROM titles WHERE title_id IN (1, 2, 356, 1000001) ORDER BY title_id;
 title_id | title_type |    title     | release_year |  imdb_id  | imdb_rating | data_source
----------+------------+--------------+--------------+-----------+-------------+-------------
        1 | movie      | Toy Story    |         1995 | tt0114709 |         8.3 | movielens
        2 | movie      | Jumanji      |         1995 | tt0113497 |         7.1 | movielens
      356 | movie      | Forrest Gump |         1994 | tt0109830 |         8.8 | movielens
  1000001 | series     | Breaking Bad |         2008 | tt0903747 |         9.5 | imdb

cinematch=# SELECT user_id, title_id, rating, rated_at FROM ratings ORDER BY user_id, title_id LIMIT 3;
 user_id | title_id | rating |        rated_at
---------+----------+--------+------------------------
       1 |        1 |    4.0 | 2000-07-30 18:45:03+00
       1 |        3 |    4.0 | 2000-07-30 18:20:47+00
       1 |        6 |    4.0 | 2000-07-30 18:37:04+00
```

Because the tables are normalised, readable answers come from joins. User 1's highest ratings with
titles, and the movie recommendations the model wrote back for the same user:

```psql
cinematch=# SELECT t.title, r.rating, r.rated_at::date FROM ratings r JOIN titles t USING (title_id)
            WHERE r.user_id = 1 ORDER BY r.rating DESC, t.title LIMIT 5;
             title              | rating |  rated_at
--------------------------------+--------+------------
 Adventures of Robin Hood, The  |    5.0 | 2000-07-30
 Alice in Wonderland            |    5.0 | 2000-07-30
 All Quiet on the Western Front |    5.0 | 2000-07-30
 American Beauty                |    5.0 | 2000-07-30
 American History X             |    5.0 | 2000-07-30

cinematch=# SELECT r.rank, t.title, round(r.score::numeric, 2) AS score, r.source
            FROM recommendations r JOIN titles t USING (title_id)
            WHERE r.user_id = 1 AND r.kind = 'movie' ORDER BY r.rank LIMIT 5;
 rank |                     title                      | score | source
------+------------------------------------------------+-------+--------
    1 | Lord of the Rings: The Return of the King, The |  4.61 | online
    2 | Unforgiven                                     |  4.58 | online
    3 | Lord of the Rings: The Two Towers, The         |  4.57 | online
    4 | Snatch                                         |  4.57 | online
    5 | Snow White and the Seven Dwarfs                |  4.55 | online
```

The `source` value `online` shows that this user's list was last rewritten by the online scorer
after a rating in the app (Section 4.6). The same tables can be browsed with any PostgreSQL
client (pgAdmin, DBeaver) at `localhost:5432` with the credentials from `.env`.

---

## 4 Implementation and Setup

### 4.1 Obtaining and loading the data (ETL)

The data reaches the database in two steps, and both are scripted.

**Step 1: download.** `scripts/download_data.sh` fetches the public datasets with `curl` and
skips files that already exist:

| Dataset | Source | Files used |
|---|---|---|
| MovieLens *ml-latest-small* [1] | `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip` | `movies.csv`, `links.csv`, `ratings.csv` |
| IMDb non-commercial datasets [9] | `https://datasets.imdbws.com/` | `title.basics.tsv.gz`, `title.ratings.tsv.gz`, `title.episode.tsv.gz` |

MovieLens supplies the users and their ratings; IMDb supplies title types, genres, runtimes,
IMDb ratings and vote counts, and the TV series with their seasons and episodes. The two are
joined on the IMDb id, which MovieLens lists for every movie in `links.csv`.

**Step 2: load.** `src/load_data.py` is the only code that reads files. It reads them with
pandas, cleans and joins them, and writes them into PostgreSQL:

- `links.csv` is read with `imdbId` as a string so that leading zeros survive (`0114709`);
  otherwise no IMDb id matches.
- `title.basics.tsv.gz` (~231 MB, ~12 million rows) is read in chunks of one million rows with
  `quoting=3` and `na_values="\\N"`, keeping only MovieLens titles and series with at least
  10,000 votes (12,551 rows remain). `title.episode` is read the same way to compute seasons and
  episodes per series.
- MovieLens titles whose IMDb type is `tvSeries` or `tvMiniSeries` become series (87 titles).
- Genres come from IMDb for every matched title, with MovieLens genres as a fallback.
- Everything is loaded with `COPY ... FROM STDIN` in one transaction, then the JSONB documents
  are built in SQL with `jsonb_agg(jsonb_build_object(...))` and `ANALYZE` runs. The whole ETL
  takes 22–37 s, most of it reading the IMDb file.

### 4.2 Retrieving the data with SQL

The training pipeline reads nothing but these four queries:

```sql
SELECT user_id, title_id, rating::float AS rating, rated_at FROM ratings;
SELECT title_id, title_type, imdb_rating::float AS imdb_rating, imdb_votes FROM titles ORDER BY title_id;
SELECT tg.title_id, g.name AS genre FROM title_genres tg JOIN genres g USING (genre_id);
SELECT user_id, favourite_genres FROM users;
```

Fetching all four takes about 0.45 s. No CSV file is involved after the ETL: the queries run
through psycopg 3 against the database, and their results go straight into pandas DataFrames
(`pandas.read_sql`). The output travels the opposite way: the pipeline writes it into
`model_runs`, `title_similarities` and `recommendations` (Section 4.5), and the app and the online
scorer read and write the same tables (Sections 4.6 and 4.7).

### 4.3 Pre-processing

- Rows with missing values or ratings outside 0.5–5 are dropped.
- **Temporal split:** each user's ratings are sorted by `rated_at`; positions ≥ ⌈0.8·n⌉ form the
  test set. The model is thus tested on predicting each user's *future* from their past, as in
  real use. The test set is restricted to movies (19,862 ratings; 80,896 training ratings).
- User means are shrunk with β = 5 (Section 1.5); ratings are mean-centred.
- Only titles with at least 5 ratings enter the kNN model (3,650 titles on all data).
- User × title rating matrices are stored as SciPy CSR sparse matrices: the full matrix is
  1.7 % filled, the kNN matrix (610 × 3,650, 90,274 ratings) 4.1 %.
- Genre vectors are IDF-weighted and L2-normalised.

### 4.4 Algorithms

- **Item kNN** (`ItemKNN`): scikit-learn `NearestNeighbors(metric="cosine", algorithm="brute")`
  on the title × user matrix of centred ratings finds 51 neighbours per title (itself
  included); the title itself and non-positive similarities are dropped. Predictions for all
  users are two sparse matrix products: `num = centered @ S.T`, `den = rated @ |S|.T`.
- **Popularity baseline:** recommends the most-rated unseen movies and predicts each user's
  mean rating.
- **Content model** (`ContentModel`): user profiles are `centered @ X`, scores follow Section
  1.5. Because series have no ratings, the model is *evaluated on movies* and *applied to
  series*.

### 4.5 Training, evaluation and write-back

`src/train.py` evaluates the three models on the temporal split (plus a sensitivity grid
α ∈ {0, 0.3, 0.5, 0.7, 1}), refits on all ratings and writes back in **one transaction**:

1. `INSERT INTO model_runs ... RETURNING run_id` with all parameters as JSONB.
2. `COPY title_similarities` (182,500 rows).
3. Delete old batch movie recommendations and all series recommendations, then
   `COPY recommendations` (12,200 rows).
4. Delete the previous run's neighbours, deactivate it, store metrics and timings, and mark the
   new run active.

The full run takes 7–10 s (evaluation 3.6 s, refit 0.7 s, write-back 2.7 s).

Two details matter for correctness:
- **Parameters are stored unrounded** (e.g. global mean 3.501556983616962). Rounding them made
  the online scorer's rankings drift slightly from the batch rankings.
- **`clock_timestamp()` instead of `now()`** for `finished_at`: `now()` returns the start time of
  the transaction, so the first version recorded a duration of zero.

### 4.6 Online update

When a user saves a rating, the app runs
`INSERT ... ON CONFLICT (user_id, title_id) DO UPDATE` and calls `refresh_user(user_id)`:

```sql
SELECT s.title_id AS candidate, s.similar_title_id AS rated_title, s.similarity
FROM title_similarities s
JOIN titles t ON t.title_id = s.title_id AND t.title_type = 'movie'
WHERE s.run_id = %s AND s.similar_title_id = ANY(%s);   -- the user's rated titles
```

The same kNN formula is applied to these rows with the stored parameters; the content model is
rebuilt once from the stored IDF values and cached per run. Users with no ratings get a cold
start list: movies with at least 50 ratings ordered by `COUNT(*) * AVG(rating)`, restricted to
their favourite genres. The 20 new rows replace the old ones with one `COPY` (20 separate
`INSERT`s took 43 ms on their own).

For five test users (ids 1, 42, 300, 414, 610) the online lists are **identical** to the batch
lists: same titles, ranks, reasons and scores to four decimals. A refresh takes 26–41 ms for
typical users and 127 ms for the most active user (2,698 ratings, 104,113 neighbour rows),
including about 15 ms to open a connection to PostgreSQL in Docker.

### 4.7 Showing the results

The Streamlit app has five tabs, each built from SQL queries:

- **For you:** the user's ten movies (predicted rating, reason) and ten series (years, seasons,
  IMDb, match score, reason); new entries after a rating are marked 🆕 and the source switches to
  *live update*. The SQL behind the table is shown on the page.
- **Rate:** search over all 12,574 titles, IMDb rating and CineMatch average, a 0.5–5 slider;
  saving re-scores both lists.
- **Profile:** counts, average, first and latest rating, genre chart, favourites.
- **Similar:** kNN neighbours of a movie and "series with a similar feel"
  (0.7 × genre cosine + 0.3 × quality).
- **Model & metrics:** metric cards and tables, α grid, benchmark, run history and a retrain
  button.

![CineMatch app, For you tab](app_for_you.png)

*Figure 2. The For you tab for User 1: ten movie recommendations with predicted rating and
reason, read from the `recommendations` table.*

Example: after User 1 rates *Breaking Bad* 5 ★, it leaves the series list and *Chernobyl* enters
it marked 🆕, and the rows in `recommendations` change accordingly (shown in the demo video with
`SELECT * FROM recommendations WHERE user_id = 1`).

### 4.8 Setup and reproduction

The system runs on a single machine. It was built and tested on Windows 11 with Docker Desktop;
the same commands work on Linux and macOS.

| Component | Version |
|---|---|
| PostgreSQL | 16 (Docker image `postgres:16`) |
| Python | 3.12 |
| pandas · numpy · scipy | 3.1.1 · 2.5.5 · 1.18.1 |
| scikit-learn | 1.9.1 |
| psycopg[binary] · SQLAlchemy | 3.3.9 · 2.1.9 |
| streamlit · python-dotenv | 1.67.0 · 1.2.4 |

**Step 1: database.** Start PostgreSQL 16 in a container. User, password and database name are
all `cinematch`; port 5432 is published to the host.

```bash
docker run -d --name cinematch-db -e POSTGRES_USER=cinematch -e POSTGRES_PASSWORD=cinematch \
  -e POSTGRES_DB=cinematch -p 5432:5432 postgres:16
```

After a reboot, start Docker Desktop and run `docker start cinematch-db`.

**Step 2: Python environment and configuration.**

```bash
git clone https://github.com/CemalSafa/cinematch.git && cd cinematch
python3.12 -m venv .venv                      # Windows: py -3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip install -r requirements.txt
cp .env.example .env                          # Windows: copy .env.example .env
```

`.env` holds the only configuration:

```text
DATABASE_URL=postgresql://cinematch:cinematch@localhost:5432/cinematch
APP_TZ=Europe/Istanbul
```

**Step 3: data, schema, models and benchmark.** One script downloads MovieLens and the IMDb
files, runs the ETL (which also creates the schema), trains the models with write-back and runs
the benchmark. It rebuilds the database from scratch.

```bash
bash scripts/run_pipeline.sh                  # Windows: run from Git Bash
```

The steps can also be run one by one: `python -m src.load_data`, `python -m src.train`,
`python -m src.benchmark`. The IMDb files are not part of the repository, because their licence
does not allow redistribution; the script downloads them.

**Step 4: application.**

```bash
.venv/bin/streamlit run app/streamlit_app.py  # Windows: .venv\Scripts\streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501. `localhost` is the machine the app runs on, so this
address works only there; for other viewers, the demo video shows the running app.

### 4.9 Starting Docker and checking the data flow from the terminal

Everything in this section is done from a PowerShell terminal in the project folder; no
graphical tool is needed. The figures are captured from a real session on the test machine, and
the same session is provided as an animation in `docs/cinematch_docker_dataflow.gif`.

**Starting Docker and the database.** `docker desktop start` starts the Docker engine (after a
reboot it takes about half a minute; when it is already running, as in Figure 3, it says so), and
`docker desktop status` confirms it. `docker start cinematch-db` starts the database container.
Three checks then show that the database is ready: `docker ps` lists the container as *Up* and
shows port 5432 published to the host, and `pg_isready` reports that PostgreSQL inside the
container accepts connections.

![Starting Docker and the database container from the terminal](fig_docker_terminal.png)

*Figure 3. Starting Docker and the `cinematch-db` container from PowerShell and checking that
PostgreSQL is ready. The container is stopped first so that the start can be seen.*

| Command | What it does | Expected result |
|---|---|---|
| `docker desktop start` | starts the Docker engine | `Docker Desktop is already running` or a start-up message |
| `docker desktop status` | shows the engine state | `Status running` |
| `docker start cinematch-db` | starts the database container | prints the container name |
| `docker ps --filter name=cinematch-db` | lists the running container | status `Up …`, port `5432->5432/tcp` |
| `docker exec cinematch-db pg_isready -U cinematch -d cinematch` | asks PostgreSQL whether it accepts connections | `accepting connections` |
| `docker stop cinematch-db` | stops the container; the data stays on its volume | prints the container name |

**Following the data through the database.** Each step of the data flow in Section 2 leaves rows
in a table, so the whole flow can be followed with `docker exec … psql` queries. Figure 4 shows
the input side: the raw files on disk, the tables the ETL filled, and the query the training
pipeline uses to read its data. Figure 5 shows the output side: the model run with its metrics,
the item neighbours and the recommendations that the model wrote back, and the feedback loop.

![Data flow, input side](fig_flow_input.png)

*Figure 4. Input side of the data flow: raw files (read once), the loaded tables, and the
training query, which reads ratings from PostgreSQL instead of a CSV file.*

![Data flow, output side](fig_flow_output.png)

*Figure 5. Output side of the data flow: the active model run with its RMSE and hit rate@10, the
neighbours of Toy Story in `title_similarities`, User 1's recommendations, and the feedback loop:
a rating User 1 gave in the app was saved in `ratings` at 12:11:23.072, and the online scorer
rewrote that user's `recommendations` rows (`source = online`) at 12:11:23.082, 10 ms later.*

---

## 5 Results

### 5.1 Model comparison

Evaluated on the held-out 20 % (19,862 movie ratings; ranking metrics over the 591 users with
at least one relevant test title, relevant = rating ≥ 4).

| Metric | Item kNN | Popularity | Content (α = 0.3) |
|---|---|---|---|
| RMSE | **0.9383** | 0.9651 | – |
| MAE | **0.7223** | 0.7486 | – |
| Accuracy | **0.6215** | 0.6153 | – |
| Precision | **0.7890** | 0.7654 | – |
| Recall | **0.2472** | 0.2420 | – |
| F1 | **0.3765** | 0.3678 | – |
| Precision@10 | **0.0734** | 0.0563 | 0.0499 |
| Recall@10 | **0.0628** | 0.0509 | 0.0444 |
| F1@10 | **0.0677** | 0.0535 | 0.0470 |
| Hit rate@10 | **0.3942** | 0.3113 | 0.3113 |
| NDCG@10 | **0.0927** | 0.0743 | 0.0610 |
| Distinct movies recommended | **1,243** | 98 | 256 |

The classification metrics treat "rating ≥ 4" as *like*. kNN confusion matrix: TP 2,270, FP 607,
FN 6,911, TN 10,074. Precision is high but recall is low because predictions are pulled towards
user means and rarely cross 4.

Item kNN wins every metric. The largest difference is diversity: the popularity baseline shows
everyone the same 98 movies, kNN uses 1,243. For 39 % of the evaluated users, at least one of
the ten recommended movies is one they actually rated 4 or higher later.

### 5.2 Content model: α sensitivity

| α | Precision@10 | Hit rate@10 | NDCG@10 | Distinct titles |
|---|---|---|---|---|
| 0 (quality only) | 0.0474 | 0.2944 | 0.0623 | 62 |
| **0.3** | **0.0499** | **0.3113** | 0.0610 | 256 |
| 0.5 | 0.0389 | 0.2538 | 0.0476 | 560 |
| 0.7 | 0.0298 | 0.2047 | 0.0364 | 1,086 |
| 1 (genre match only) | 0.0096 | 0.0812 | 0.0123 | 1,733 |

Genre match alone is weak (hit rate 0.081): genres are too coarse to separate good films from
bad ones in the same genre. Quality alone is a strong but impersonal baseline. The blend at
α = 0.3 is the best on hit rate and precision, and it personalises: it uses four times as many
distinct titles as quality alone. The content model matches the popularity baseline's hit rate
without using any rating counts, which supports applying it to series.

### 5.3 Effect of the data structure: relational vs JSONB

The same ratings were stored relationally (`ratings` joined with `titles` and genres) and as one
JSONB document per user (`user_documents`). Each task ran 15 times inside a rolled-back
transaction; the first two runs were discarded and the median of the rest is reported. Parameters:
user 414 (most active, 2,698 ratings) and title 356 (*Forrest Gump*, most rated).

| Task | Relational | JSONB | JSONB vs relational |
|---|---|---|---|
| Whole training matrix | 49.5 ms | 106.3 ms | 2.1× slower |
| One user's full profile (with titles and genres) | 16.0 ms | 8.0 ms | 2.0× faster |
| All ratings of one title | 0.66 ms | 33.8 ms | 51× slower |
| Insert one rating | 0.45 ms | 11.8 ms | 26× slower |
| Storage (`pg_total_relation_size`) | 13.4 MB | 6.7 MB | 2.0× smaller |

**Discussion.**
- **One user's profile** is the access pattern documents are built for: one row, no joins. The
  relational version joins four tables and aggregates genres.
- **The training matrix** needs every rating; JSONB must unnest 610 arrays with
  `jsonb_array_elements` and cast fields from text.
- **"Who rated this title?"** is answered relationally by `idx_ratings_title`. JSONB has no
  such access path and must unnest every document.
- **Writes** are the worst case for JSONB: adding one rating rewrites the whole document
  (2,698 entries for user 414) and its TOAST data.
- **Size:** JSONB is smaller because large documents are TOAST-compressed and the documents need
  no secondary indexes, while the relational side stores a primary key and a title index.

These times are measured from the client, which adds a fixed round-trip cost to PostgreSQL in
Docker (about 0.3–0.5 ms). That cost dominates the sub-millisecond relational queries and shrinks
the ratios. Measured inside the server with `EXPLAIN ANALYZE`, the gaps are larger: 0.32 ms vs
29.6 ms (93×) for one title's ratings and 0.31 ms vs 11.6 ms (38×) for the insert.

A recommender writes ratings continuously and needs both "ratings of a user" and "ratings of
a title". The relational structure supports both with indexes, so it is the right primary
store. JSONB would suit a read-mostly per-user cache, at the cost of keeping two copies
consistent.

---

## 6 Conclusion

CineMatch shows a complete two-way flow between PostgreSQL and machine-learning models: data is
normalised and constrained in the database, retrieved with SQL, turned into models, written back
in a transaction together with its parameters and metrics, served by an app that reads only the
database, and updated online as users rate titles.

**Strengths**
- The database enforces data rules itself (composite FK, `CHECK`s, single active model).
- Batch and online results agree exactly because parameters are stored unrounded.
- Explanations ("because you liked") for every recommendation.
- Series without any ratings are recommended from movie tastes, and new users get cold-start
  lists.
- One command rebuilds everything from raw data in under a minute.

**Weaknesses and threats to validity**
- Hyperparameters (k, λ, α) were chosen on the same test set that is reported, so the reported
  numbers are slightly optimistic; a separate validation split would be more rigorous.
- The IMDb rating used in the content model's quality term is computed from votes collected up
  to today, which includes information from after the test period (mild leakage).
- Series recommendations cannot be evaluated directly, because series have no ratings in the
  data; their quality is inferred from the same model's results on movies.
- The dataset is small (610 users) and genre labels are coarse.

**Possible improvements**
- Matrix factorisation (e.g. implicit ALS) or a learned blend of kNN and content scores.
- Richer content features: plot keywords, cast and directors, embeddings of descriptions.
- A proper validation split and time-aware cross-validation.
- Incremental updates of `title_similarities` instead of full retraining.

**Scalability**
- `brute`-force kNN is O(n²) in the number of titles; at larger scale, approximate nearest
  neighbours (or the `pgvector` extension inside PostgreSQL) would replace it.
- Ratings could be partitioned by user and read replicas could serve the app.
- A connection pool would remove the ~15 ms connection cost from every online update.
- Batch training could run on a schedule while online scoring keeps lists fresh in between.

---

## 7 References

[1] F. M. Harper and J. A. Konstan, "The MovieLens datasets: History and context," *ACM Trans. Interactive Intelligent Systems*, vol. 5, no. 4, pp. 19:1–19:19, 2015.

[2] B. Sarwar, G. Karypis, J. Konstan, and J. Riedl, "Item-based collaborative filtering recommendation algorithms," in *Proc. 10th Int. Conf. World Wide Web (WWW)*, 2001, pp. 285–295.

[3] Y. Koren, R. Bell, and C. Volinsky, "Matrix factorization techniques for recommender systems," *Computer*, vol. 42, no. 8, pp. 30–37, 2009.

[4] G. Linden, B. Smith, and J. York, "Amazon.com recommendations: Item-to-item collaborative filtering," *IEEE Internet Computing*, vol. 7, no. 1, pp. 76–80, 2003.

[5] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[6] The PostgreSQL Global Development Group, "PostgreSQL 16 documentation: JSON types (§8.14) and COPY," 2023. [Online]. Available: https://www.postgresql.org/docs/16/

[7] E. F. Codd, "A relational model of data for large shared data banks," *Commun. ACM*, vol. 13, no. 6, pp. 377–387, 1970.

[8] J. L. Herlocker, J. A. Konstan, L. G. Terveen, and J. T. Riedl, "Evaluating collaborative filtering recommender systems," *ACM Trans. Information Systems*, vol. 22, no. 1, pp. 5–53, 2004.

[9] IMDb, "IMDb non-commercial datasets." [Online]. Available: https://developer.imdb.com/non-commercial-datasets/

[10] R. Burke, "Hybrid recommender systems: Survey and experiments," *User Modeling and User-Adapted Interaction*, vol. 12, no. 4, pp. 331–370, 2002.

[11] M. J. Pazzani and D. Billsus, "Content-based recommendation systems," in *The Adaptive Web*, LNCS vol. 4321, Springer, 2007, pp. 325–341.

[12] Streamlit Inc., "Streamlit documentation." [Online]. Available: https://docs.streamlit.io/
