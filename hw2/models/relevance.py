import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Признаки без полнотекстовых таргетов оракула (e5_cos, content_tfidf), чтобы не было утечки.
REL_FEATURES = [
    "ease_score",
    "lgcn_cos",
    "cooc_cos",
    "cooc_pos",
    "title_tfidf",
    "cand_pop",
    "anchor_pop",
    "cand_title_len",
]


def make_relevance_labels(pairs, e5_emb, content_tfidf, seed=137):
    rng = np.random.default_rng(seed)
    n = len(e5_emb)
    a = rng.integers(0, n, size=50_000)
    b = rng.integers(0, n, size=50_000)
    mask = a != b
    a, b = a[mask], b[mask]
    rand_e5 = np.einsum("ij,ij->i", e5_emb[a], e5_emb[b])
    rand_lex = np.asarray(content_tfidf[a].multiply(content_tfidf[b]).sum(1)).ravel()

    e5_high = round(float(np.percentile(rand_e5, 99)), 3)
    e5_mid = round(float(np.percentile(rand_e5, 95)), 3)
    lex_mid = round(float(np.percentile(rand_lex, 95)), 3)

    y = ((pairs["e5_cos"] >= e5_high) | ((pairs["e5_cos"] >= e5_mid) & (pairs["content_tfidf"] >= lex_mid))).astype(np.int8)
    thresholds = {"e5_high": e5_high, "e5_mid": e5_mid, "lex_mid": lex_mid}
    return y.to_numpy(), thresholds


class RelevanceModel:
    def __init__(self, seed=137):
        self.pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ])

    def fit_predict(self, pairs, y, train_anchors, eval_anchors):
        anchors = pairs["anchor"].to_numpy()
        tr_mask = np.isin(anchors, list(train_anchors))
        ev_mask = np.isin(anchors, list(eval_anchors))
        X = pairs[REL_FEATURES].to_numpy(dtype=np.float32)

        self.pipe.fit(X[tr_mask], y[tr_mask])
        probs = self.pipe.predict_proba(X)[:, 1].astype(np.float32)
        metrics = {
            "roc_auc": float(roc_auc_score(y[ev_mask], probs[ev_mask])),
            "pr_auc": float(average_precision_score(y[ev_mask], probs[ev_mask])),
            "pos_rate_eval": float(y[ev_mask].mean()),
        }
        return probs, metrics
