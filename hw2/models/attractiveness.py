import numpy as np
from catboost import CatBoostClassifier, Pool

ATTR_FEATURES = [
    "ease_score",
    "lgcn_cos",
    "cooc_cos",
    "cooc_pos",
    "title_tfidf",
    "content_tfidf",
    "e5_cos",
    "p_rel",
    "anchor_pop",
    "cand_pop",
    "cand_total",
    "cand_ctr",
    "cand_title_len",
    "cand_content_len",
]


def _anchor_index(pairs, n_items):
    idx_map = [{} for _ in range(n_items)]
    a = pairs["anchor"].to_numpy()
    c = pairs["cand"].to_numpy()
    for row_id in range(len(a)):
        idx_map[int(a[row_id])][int(c[row_id])] = row_id
    return idx_map


def collect_pair_counts(pairs, anchor_hist, targets, n_items):
    pos = np.zeros(len(pairs), dtype=np.int32)
    neg = np.zeros(len(pairs), dtype=np.int32)
    idx_map = _anchor_index(pairs, n_items)

    for u in range(len(anchor_hist)):
        t = targets[u]
        if not t:
            continue
        for a, r in anchor_hist[u].items():
            if r != 1:
                continue
            cand_rows = idx_map[a]
            if not cand_rows:
                continue
            if len(t) <= len(cand_rows):
                for c, lbl in t.items():
                    rid = cand_rows.get(c)
                    if rid is not None:
                        if lbl == 1:
                            pos[rid] += 1
                        else:
                            neg[rid] += 1
            else:
                for c, rid in cand_rows.items():
                    lbl = t.get(c)
                    if lbl is not None:
                        if lbl == 1:
                            pos[rid] += 1
                        else:
                            neg[rid] += 1
    return pos, neg


def _weighted_pool(X, pos, neg):
    p_idx = np.flatnonzero(pos > 0)
    n_idx = np.flatnonzero(neg > 0)
    Xw = np.vstack([X[p_idx], X[n_idx]])
    yw = np.concatenate([np.ones(len(p_idx), dtype=np.int8), np.zeros(len(n_idx), dtype=np.int8)])
    w = np.concatenate([pos[p_idx].astype(np.float32), neg[n_idx].astype(np.float32)])
    return Pool(Xw, label=yw, weight=w)


class AttractivenessModel:
    def __init__(self, iterations=350, depth=5, lr=0.05, seed=137):
        self.model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=lr,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=seed,
            early_stopping_rounds=40,
            verbose=100,
        )

    def fit_predict(self, pairs, tr_pos, tr_neg, va_pos, va_neg):
        X = pairs[ATTR_FEATURES].to_numpy(dtype=np.float32)
        tr_pool = _weighted_pool(X, tr_pos, tr_neg)
        va_pool = _weighted_pool(X, va_pos, va_neg)
        self.model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        return self.model.predict_proba(X)[:, 1].astype(np.float32)


def _ndcg_scores(labels, scores, k=10):
    n_pos = int((labels > 0).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")[:k]
    rel = (labels[order] > 0).astype(np.float64)
    dcg = float((rel / np.log2(np.arange(2, len(rel) + 2))).sum())
    idcg = float((1.0 / np.log2(np.arange(2, min(n_pos, k) + 2))).sum())
    return dcg / idcg


def evaluate_group_ndcg(pairs, anchor_hist, targets, eval_users, n_items, k=10):
    idx_map = _anchor_index(pairs, n_items)
    p_rel = pairs["p_rel"].to_numpy(dtype=np.float32)
    s_attr = pairs["score_attr"].to_numpy(dtype=np.float32)

    rel_vals, attr_vals, sizes = [], [], []
    for u in eval_users:
        t = targets[u]
        if not t:
            continue
        for a, r in anchor_hist[u].items():
            if r != 1:
                continue
            cand_rows = idx_map[a]
            if not cand_rows:
                continue
            rids, lbls = [], []
            for c, rid in cand_rows.items():
                lbl = t.get(c)
                if lbl is not None:
                    rids.append(rid)
                    lbls.append(lbl)
            if len(lbls) < 2:
                continue
            lbl_arr = np.array(lbls, dtype=np.int8)
            n_pos = int(lbl_arr.sum())
            if n_pos == 0 or n_pos == len(lbl_arr):
                continue
            rids_arr = np.array(rids, dtype=np.int32)
            rel_vals.append(_ndcg_scores(lbl_arr, p_rel[rids_arr], k))
            attr_vals.append(_ndcg_scores(lbl_arr, s_attr[rids_arr], k))
            sizes.append(len(lbl_arr))

    return {
        "n_groups": len(sizes),
        "mean_group_size": float(np.mean(sizes)),
        "ndcg10_rel": float(np.mean(rel_vals)),
        "ndcg10_attr": float(np.mean(attr_vals)),
    }
