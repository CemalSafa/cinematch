"""Collaborative filtering: preprocessing, item-based kNN, popularity baseline, metrics.

All functions take a ratings DataFrame with columns
    user_id, title_id, rating, rated_at
as returned by the SQL query in src/train.py.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

LIKE_THRESHOLD = 4.0   # "relevant" / "liked" = rating >= 4


# --------------------------------------------------------------------------- preprocessing
def temporal_split(df, test_frac=0.2):
    """Per user, the latest `test_frac` of ratings (by rated_at) go to the test set."""
    d = df.sort_values(["user_id", "rated_at", "title_id"], kind="stable")
    pos = d.groupby("user_id").cumcount()
    n = d.groupby("user_id")["title_id"].transform("size")
    cut = np.ceil(n * (1 - test_frac))
    is_test = pos >= cut
    return d[~is_test].reset_index(drop=True), d[is_test].reset_index(drop=True)


def shrunk_mean(total, count, global_mean, prior):
    """Bayesian-shrunk mean: pulls users with few ratings towards the global mean."""
    return (total + prior * global_mean) / (count + prior)


class Prepared:
    """Cleaned ratings plus the sparse matrices the models work on."""

    def __init__(self, df, min_title_ratings=5, mean_prior=5.0):
        d = df[["user_id", "title_id", "rating"]].dropna()
        d = d[(d["rating"] >= 0.5) & (d["rating"] <= 5.0)]
        self.global_mean = float(d["rating"].mean())

        g = d.groupby("user_id")["rating"].agg(["sum", "count"])
        self.user_mean = shrunk_mean(g["sum"], g["count"], self.global_mean, mean_prior)

        counts = d["title_id"].value_counts()
        keep = np.sort(counts.index[counts >= min_title_ratings].to_numpy())
        d = d[d["title_id"].isin(keep)]

        self.user_ids = np.sort(d["user_id"].unique())
        self.title_ids = keep
        self.u_index = pd.Series(np.arange(len(self.user_ids)), index=self.user_ids)
        self.t_index = pd.Series(np.arange(len(self.title_ids)), index=self.title_ids)

        rows = self.u_index[d["user_id"]].to_numpy()
        cols = self.t_index[d["title_id"]].to_numpy()
        means = self.user_mean[d["user_id"]].to_numpy()
        centered = d["rating"].to_numpy(float) - means
        shape = (len(self.user_ids), len(self.title_ids))
        self.centered = sp.csr_matrix((centered, (rows, cols)), shape=shape)
        self.rated = sp.csr_matrix((np.ones(len(d)), (rows, cols)), shape=shape)
        self.mean_vec = self.user_mean[self.user_ids].to_numpy(float)


def prepare(df, min_title_ratings=5, mean_prior=5.0):
    return Prepared(df, min_title_ratings, mean_prior)


def _top_n(scores, n):
    """Indices of the n best finite scores, best first (stable for ties)."""
    order = np.argsort(-scores, kind="stable")[:n]
    return order[np.isfinite(scores[order])]


# --------------------------------------------------------------------------- item kNN
class ItemKNN:
    name = "item_knn"

    def __init__(self, k=50, shrink=5.0, min_title_ratings=5, mean_prior=5.0, candidate_ids=None):
        self.k = k
        self.shrink = shrink
        self.min_title_ratings = min_title_ratings
        self.mean_prior = mean_prior
        self.candidate_ids = None if candidate_ids is None else set(candidate_ids)

    def fit(self, df):
        p = self.prep = prepare(df, self.min_title_ratings, self.mean_prior)
        X = p.centered.T.tocsr()                       # titles x users
        nn = NearestNeighbors(n_neighbors=self.k + 1, metric="cosine", algorithm="brute")
        nn.fit(X)
        dist, idx = nn.kneighbors(X)
        sim = 1.0 - dist

        rows, cols, vals, ranks = [], [], [], []
        for i in range(X.shape[0]):
            keep = (idx[i] != i) & (sim[i] > 0)
            js, ss = idx[i][keep][: self.k], sim[i][keep][: self.k]
            rows.extend([i] * len(js))
            cols.extend(js)
            vals.extend(ss)
            ranks.extend(range(1, len(js) + 1))
        n = X.shape[0]
        self.S = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        self._nb = (np.array(rows), np.array(cols), np.array(vals, dtype=float), np.array(ranks))
        self._pred = None
        return self

    @property
    def params(self):
        return {"k": self.k, "shrink": self.shrink, "min_title_ratings": self.min_title_ratings,
                "mean_prior": self.mean_prior, "metric": "cosine",
                "global_mean": self.prep.global_mean}        # not rounded (see guide §13)

    def predict_matrix(self):
        """Predicted ratings (users x titles) and the similarity mass behind each one."""
        if self._pred is None:
            p = self.prep
            num = (p.centered @ self.S.T).toarray()
            den = (p.rated @ abs(self.S).T).toarray()
            pred = np.clip(p.mean_vec[:, None] + num / (den + self.shrink), 0.5, 5.0)
            self._pred = (pred, den)
        return self._pred

    def predict(self, user_ids, title_ids):
        """Rating predictions for (user, title) pairs; falls back to the user's mean."""
        p = self.prep
        pred, _ = self.predict_matrix()
        u = p.u_index.reindex(user_ids).to_numpy()
        t = p.t_index.reindex(title_ids).to_numpy()
        fallback = p.user_mean.reindex(user_ids).fillna(p.global_mean).to_numpy(float)
        out = fallback.copy()
        ok = ~np.isnan(u) & ~np.isnan(t)
        out[ok] = pred[u[ok].astype(int), t[ok].astype(int)]
        return out

    def recommend_all(self, n=10):
        """Top-n unseen titles per user, with the rated title that contributed most."""
        p = self.prep
        pred, den = self.predict_matrix()
        scores = np.where(den > 0, pred, -np.inf)
        scores[p.rated.toarray() > 0] = -np.inf
        if self.candidate_ids is not None:
            not_cand = ~np.isin(p.title_ids, list(self.candidate_ids))
            scores[:, not_cand] = -np.inf

        out = []
        for ui, uid in enumerate(p.user_ids):
            top = _top_n(scores[ui], n)
            if len(top) == 0:
                continue
            row = p.centered.getrow(ui)
            js, cu = row.indices, row.data
            contrib = self.S[top][:, js].toarray() * cu
            reasons = p.title_ids[js[contrib.argmax(axis=1)]]
            for rank, (ti, rj) in enumerate(zip(top, reasons), start=1):
                out.append((uid, rank, p.title_ids[ti], float(scores[ui, ti]), int(rj)))
        return pd.DataFrame(out, columns=["user_id", "rank", "title_id", "score", "reason_title_id"])

    def neighbours_frame(self):
        rows, cols, vals, ranks = self._nb
        ids = self.prep.title_ids
        return pd.DataFrame({"title_id": ids[rows], "similar_title_id": ids[cols],
                             "similarity": vals, "rank": ranks})


# --------------------------------------------------------------------------- baseline
class Popularity:
    """Most-rated unseen titles; predicted rating = the user's plain mean rating.

    This is the classic, non-personalised baseline, so it deliberately uses the
    plain mean (no shrinkage) and ranks titles with pandas' value_counts order.
    """
    name = "popularity_baseline"

    def __init__(self, candidate_ids=None):
        self.candidate_ids = None if candidate_ids is None else set(candidate_ids)

    def fit(self, df):
        d = df[["user_id", "title_id", "rating"]].dropna()
        self.global_mean = float(d["rating"].mean())
        self.user_mean = d.groupby("user_id")["rating"].mean()
        pool = d if self.candidate_ids is None else d[d["title_id"].isin(self.candidate_ids)]
        self.ranking = pool["title_id"].value_counts().index.to_numpy()
        self.seen = d.groupby("user_id")["title_id"].agg(set)
        return self

    @property
    def params(self):
        return {"global_mean": self.global_mean}

    def predict(self, user_ids, title_ids):
        return self.user_mean.reindex(user_ids).fillna(self.global_mean).to_numpy(float)

    def recommend_all(self, n=10):
        out = []
        for uid, seen in self.seen.items():
            picks = [t for t in self.ranking[: n + len(seen)] if t not in seen][:n]
            mu = float(self.user_mean[uid])
            out.extend((uid, r, t, mu, None) for r, t in enumerate(picks, start=1))
        return pd.DataFrame(out, columns=["user_id", "rank", "title_id", "score", "reason_title_id"])


# --------------------------------------------------------------------------- metrics
def rating_metrics(y_true, y_pred):
    err = y_pred - y_true
    like_t, like_p = y_true >= LIKE_THRESHOLD, y_pred >= LIKE_THRESHOLD
    tp = int(np.sum(like_t & like_p)); fp = int(np.sum(~like_t & like_p))
    fn = int(np.sum(like_t & ~like_p)); tn = int(np.sum(~like_t & ~like_p))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def ranking_metrics(recs, test, n=10):
    """Top-n metrics over users with at least one relevant (rating >= 4) test title."""
    relevant = test[test["rating"] >= LIKE_THRESHOLD].groupby("user_id")["title_id"].agg(set)
    rec_lists = recs.sort_values(["user_id", "rank"]).groupby("user_id")["title_id"].agg(list)
    discounts = 1.0 / np.log2(np.arange(2, n + 2))
    P, R, H, N = [], [], [], []
    for uid, rel in relevant.items():
        lst = rec_lists.get(uid, [])[:n]
        hits = np.array([t in rel for t in lst], dtype=float)
        h = hits.sum()
        P.append(h / n)
        R.append(h / len(rel))
        H.append(float(h > 0))
        dcg = float((hits * discounts[: len(hits)]).sum())
        idcg = float(discounts[: min(len(rel), n)].sum())
        N.append(dcg / idcg)
    p, r = float(np.mean(P)), float(np.mean(R))
    return {
        f"precision@{n}": p,
        f"recall@{n}": r,
        f"f1@{n}": 2 * p * r / (p + r) if p + r else 0.0,
        f"hit_rate@{n}": float(np.mean(H)),
        f"ndcg@{n}": float(np.mean(N)),
        "distinct_titles_recommended": int(recs.loc[recs["user_id"].isin(relevant.index),
                                                    "title_id"].nunique()),
        "users_evaluated": len(relevant),
    }


def evaluate(model, train, test, n=10):
    """Fit on train, score on test. Rating metrics only for models that predict ratings."""
    model.fit(train)
    out = {}
    if hasattr(model, "predict"):
        y_pred = model.predict(test["user_id"].to_numpy(), test["title_id"].to_numpy())
        out.update(rating_metrics(test["rating"].to_numpy(float), y_pred))
    out.update(ranking_metrics(model.recommend_all(n), test, n))
    out["n_test"] = len(test)
    return out
