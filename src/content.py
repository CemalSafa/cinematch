"""Content-based model: genre taste profile blended with IMDb quality.

    x_i     = IDF-weighted genre vector of title i, L2-normalised   (idf(g) = log(N / n_g))
    p_u     = sum_j (r_uj - mean_u) * x_j        (liked genres pull, disliked genres push)
              no ratings -> favourite_genres weighted by idf
    match   = (cos(p_u, x_i) + 1) / 2
    quality = (WR_i - 1) / 9,  WR = v/(v+m) * R + m/(v+m) * C   (IMDb weighted rating)
    score   = alpha * match + (1 - alpha) * quality

Series have no user ratings, so the model is *evaluated* on movies and *applied* to
series. The same parameters (idf, imdb_mean, global_mean) are stored unrounded in
model_runs.params so that online scoring rebuilds exactly the same model.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.recommender import shrunk_mean, _top_n


class ContentModel:
    name = "content_genre"

    def __init__(self, alpha=0.3, m_votes=100_000, mean_prior=5.0):
        self.alpha = alpha
        self.m_votes = m_votes
        self.mean_prior = mean_prior

    # ------------------------------------------------------------------ fit
    def fit(self, titles, title_genres, ratings, idf=None, imdb_mean=None, global_mean=None):
        """titles: title_id, imdb_rating, imdb_votes | title_genres: title_id, genre
        ratings: user_id, title_id, rating. Passed-in idf/imdb_mean/global_mean are reused."""
        t = titles.sort_values("title_id").reset_index(drop=True)
        self.title_ids = t["title_id"].to_numpy()
        self.t_index = pd.Series(np.arange(len(t)), index=self.title_ids)

        tg = title_genres[title_genres["title_id"].isin(self.t_index.index)]
        if idf is None:
            n_g = tg.groupby("genre")["title_id"].nunique()
            idf = {g: float(np.log(len(t) / n)) for g, n in n_g.sort_index().items()}
        self.idf = dict(idf)
        self.genres = sorted(self.idf)
        self.g_index = {g: k for k, g in enumerate(self.genres)}
        idf_vec = np.array([self.idf[g] for g in self.genres])

        tg = tg[tg["genre"].isin(self.g_index)]
        rows = self.t_index[tg["title_id"]].to_numpy()
        cols = tg["genre"].map(self.g_index).to_numpy()
        X = sp.csr_matrix((idf_vec[cols], (rows, cols)), shape=(len(t), len(self.genres)))
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        self.X = sp.diags(1.0 / norms) @ X                     # L2-normalised rows
        self.idf_vec = idf_vec

        R = t["imdb_rating"].to_numpy(float)
        v = t["imdb_votes"].fillna(0).to_numpy(float)
        self.imdb_mean = float(np.nanmean(R)) if imdb_mean is None else float(imdb_mean)
        C, m = self.imdb_mean, self.m_votes
        wr = np.where(np.isnan(R), C, v / (v + m) * np.nan_to_num(R) + m / (v + m) * C)
        self.quality = (wr - 1.0) / 9.0

        self.global_mean = (float(ratings["rating"].mean())
                            if global_mean is None else float(global_mean))
        return self

    @property
    def params(self):
        return {"alpha": self.alpha, "m_votes": self.m_votes, "mean_prior": self.mean_prior,
                "imdb_mean": self.imdb_mean, "global_mean": self.global_mean,
                "genre_idf": self.idf}                        # unrounded on purpose

    # ------------------------------------------------------------------ profiles
    def profiles(self, ratings, user_ids, favourites=None):
        """Returns (P, centered): P is users x genres, centered is users x titles (sparse)."""
        user_ids = np.asarray(user_ids)
        u_index = pd.Series(np.arange(len(user_ids)), index=user_ids)
        r = ratings[ratings["user_id"].isin(u_index.index)
                    & ratings["title_id"].isin(self.t_index.index)]
        g = r.groupby("user_id")["rating"].agg(["sum", "count"]).reindex(user_ids)
        means = shrunk_mean(g["sum"].fillna(0).to_numpy(float),
                            g["count"].fillna(0).to_numpy(float),
                            self.global_mean, self.mean_prior)
        rows = u_index[r["user_id"]].to_numpy(int)
        cols = self.t_index[r["title_id"]].to_numpy(int)
        vals = r["rating"].to_numpy(float) - means[rows]
        centered = sp.csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(self.title_ids)),
                                 dtype=float)
        P = np.asarray((centered @ self.X).todense(), dtype=float)

        if favourites:
            has_ratings = np.asarray(g["count"].fillna(0) > 0)
            for k, uid in enumerate(user_ids):
                favs = favourites.get(uid) or []
                if not has_ratings[k] and favs:
                    for gname in favs:
                        if gname in self.g_index:
                            P[k, self.g_index[gname]] = self.idf[gname]
        return P, centered

    # ------------------------------------------------------------------ recommend
    def score(self, P, candidate_ids):
        cand = self.t_index.reindex(np.sort(np.asarray(list(candidate_ids)))).dropna()
        ci = cand.to_numpy(int)
        pn = np.linalg.norm(P, axis=1, keepdims=True)
        pn[pn == 0] = 1.0
        cos = (P / pn) @ self.X[ci].T.toarray()
        match = (cos + 1.0) / 2.0
        return self.alpha * match + (1 - self.alpha) * self.quality[ci][None, :], ci

    def recommend(self, ratings, users, candidate_ids, n=10, favourites=None):
        """Top-n candidates per user (unseen only), with the liked title that explains each."""
        users = np.asarray(users)
        P, centered = self.profiles(ratings, users, favourites)
        S, ci = self.score(P, candidate_ids)
        seen = centered.copy()
        seen.data = np.ones_like(seen.data)
        S[seen[:, ci].toarray() > 0] = -np.inf

        out = []
        for k, uid in enumerate(users):
            top = _top_n(S[k], n)
            row = centered.getrow(k)
            liked = row.indices[row.data > 0]
            if len(liked):
                sims = (self.X[ci[top]] @ self.X[liked].T).toarray()
                reasons = self.title_ids[liked[sims.argmax(axis=1)]]
            else:
                reasons = [None] * len(top)
            for rank, (j, rj) in enumerate(zip(top, reasons), start=1):
                out.append((uid, rank, int(self.title_ids[ci[j]]), float(S[k, j]),
                            None if rj is None else int(rj)))
        return pd.DataFrame(out, columns=["user_id", "rank", "title_id", "score", "reason_title_id"])


class ContentRecommender:
    """Adapter so recommender.evaluate() can score the content model on movies."""
    name = "content_genre"

    def __init__(self, titles, title_genres, candidate_ids, **kw):
        self.titles, self.title_genres = titles, title_genres
        self.candidate_ids = candidate_ids
        self.model = ContentModel(**kw)

    def fit(self, df):
        self.train = df
        self.model.fit(self.titles, self.title_genres, df)
        return self

    @property
    def params(self):
        return self.model.params

    def recommend_all(self, n=10):
        users = np.sort(self.train["user_id"].unique())
        return self.model.recommend(self.train, users, self.candidate_ids, n)
