import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.linalg import cho_factor, cho_solve


def normalize_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-8)).astype(np.float32)


class EASE:
    def __init__(self, reg=500.0):
        self.reg = reg

    def fit(self, positive):
        gram = (positive.T @ positive).toarray().astype(np.float32)
        gram.flat[::len(gram) + 1] += self.reg
        precision = cho_solve(cho_factor(gram, lower=True), np.eye(len(gram), dtype=np.float32))
        self.weights = -precision / np.diag(precision)[None, :]
        np.fill_diagonal(self.weights, 0.0)
        return self


class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, dim=64, layers=2, lr=5e-3, reg=1e-4,
                 epochs=20, batch_size=8192, seed=137):
        super().__init__()
        torch.manual_seed(seed)
        self.layers, self.lr, self.reg = layers, lr, reg
        self.epochs, self.batch_size, self.seed = epochs, batch_size, seed
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)

    def propagate(self, edge_u, edge_i, edge_w):
        u_e, i_e = self.user_emb.weight, self.item_emb.weight
        u_out, i_out = [u_e], [i_e]
        for _ in range(self.layers):
            nu = torch.zeros_like(u_e)
            nu.index_add_(0, edge_u, i_e[edge_i] * edge_w[:, None])
            ni = torch.zeros_like(i_e)
            ni.index_add_(0, edge_i, u_e[edge_u] * edge_w[:, None])
            u_e, i_e = nu, ni
            u_out.append(u_e)
            i_out.append(i_e)
        return torch.stack(u_out).mean(0), torch.stack(i_out).mean(0)

    def fit(self, positive, cache_path=None):
        if cache_path is not None and cache_path.exists():
            cached = np.load(cache_path)
            self.user_vectors = cached["user_emb"]
            self.item_vectors = cached["item_emb"]
            self.losses = cached["losses"].tolist()
            return self

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.to(device)
        coo = positive.tocoo()
        u_np, i_np = coo.row.astype(np.int64), coo.col.astype(np.int64)
        u_deg = np.asarray(positive.sum(1)).ravel().astype(np.float32)
        i_deg = np.asarray(positive.sum(0)).ravel().astype(np.float32)
        w_np = 1.0 / np.sqrt(np.maximum(u_deg[u_np], 1.0) * np.maximum(i_deg[i_np], 1.0))

        edge_u = torch.tensor(u_np, device=device)
        edge_i = torch.tensor(i_np, device=device)
        edge_w = torch.tensor(w_np, device=device)

        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        rng = np.random.default_rng(self.seed)
        n_items = positive.shape[1]
        self.losses = []

        for _ in range(self.epochs):
            self.train()
            order = rng.permutation(len(u_np))
            negs = rng.integers(0, n_items, size=len(u_np))
            total, steps = 0.0, 0
            for start in range(0, len(u_np), self.batch_size):
                idx = order[start:start + self.batch_size]
                bu = torch.tensor(u_np[idx], device=device)
                bp = torch.tensor(i_np[idx], device=device)
                bn = torch.tensor(negs[start:start + len(idx)], device=device)
                u_all, i_all = self.propagate(edge_u, edge_i, edge_w)
                pos_s = (u_all[bu] * i_all[bp]).sum(1)
                neg_s = (u_all[bu] * i_all[bn]).sum(1)
                bpr = -nn.functional.logsigmoid(pos_s - neg_s).mean()
                reg = self.reg * (
                    self.user_emb(bu).pow(2).sum(1).mean()
                    + self.item_emb(bp).pow(2).sum(1).mean()
                    + self.item_emb(bn).pow(2).sum(1).mean()
                )
                opt.zero_grad(set_to_none=True)
                (bpr + reg).backward()
                opt.step()
                total += float(bpr.item())
                steps += 1
            self.losses.append(total / max(steps, 1))

        self.eval()
        with torch.no_grad():
            u_all, i_all = self.propagate(edge_u, edge_i, edge_w)
            self.user_vectors = u_all.cpu().numpy().astype(np.float32)
            self.item_vectors = i_all.cpu().numpy().astype(np.float32)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, user_emb=self.user_vectors,
                                item_emb=self.item_vectors, losses=np.array(self.losses))
        return self


def _topk_rows(mat, k, is_emb=False, block=512):
    n = mat.shape[0]
    out = np.empty((n, k), dtype=np.int32)
    for s in range(0, n, block):
        e = min(s + block, n)
        scores = (mat[s:e] @ mat.T) if is_emb else mat[s:e].copy()
        for r in range(e - s):
            scores[r, s + r] = -1e9
        idx = np.argpartition(-scores, k, axis=1)[:, :k]
        ar = np.arange(e - s)[:, None]
        order = np.argsort(-scores[ar, idx], axis=1)
        out[s:e] = idx[ar, order]
    return out


def build_i2i_pairs(positive, ease_w, lgcn_emb, e5_emb, title_tfidf, content_tfidf,
                    item_stats, meta, per_source=40, max_per_item=80):
    n_items = positive.shape[1]
    lgcn_norm = normalize_rows(lgcn_emb)

    top_ease = _topk_rows(ease_w, per_source, is_emb=False)
    top_lgcn = _topk_rows(lgcn_norm, per_source, is_emb=True)
    top_e5 = _topk_rows(e5_emb, per_source, is_emb=True)

    anchors, cands = [], []
    for i in range(n_items):
        rrf = {}
        for arr in (top_ease[i], top_lgcn[i], top_e5[i]):
            for r, j in enumerate(arr):
                j = int(j)
                if j != i:
                    rrf[j] = rrf.get(j, 0.0) + 1.0 / (20.0 + r + 1.0)
        chosen = [j for j, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:max_per_item]]
        anchors.append(np.full(len(chosen), i, dtype=np.int32))
        cands.append(np.array(chosen, dtype=np.int32))

    a = np.concatenate(anchors)
    c = np.concatenate(cands)
    n = len(a)

    cooc = (positive.T @ positive).tocsr()
    cooc_pos = np.asarray(cooc[a, c]).ravel().astype(np.float32)
    pos_cnt = item_stats["pos_cnt"]
    cooc_cos = cooc_pos / np.sqrt(np.maximum(pos_cnt[a], 1.0) * np.maximum(pos_cnt[c], 1.0))

    lgcn_cos = np.empty(n, dtype=np.float32)
    e5_cos = np.empty(n, dtype=np.float32)
    t_cos = np.empty(n, dtype=np.float32)
    c_cos = np.empty(n, dtype=np.float32)
    for s in range(0, n, 100_000):
        e = min(s + 100_000, n)
        lgcn_cos[s:e] = np.einsum("ij,ij->i", lgcn_norm[a[s:e]], lgcn_norm[c[s:e]])
        e5_cos[s:e] = np.einsum("ij,ij->i", e5_emb[a[s:e]], e5_emb[c[s:e]])
        t_cos[s:e] = np.asarray(title_tfidf[a[s:e]].multiply(title_tfidf[c[s:e]]).sum(1)).ravel()
        c_cos[s:e] = np.asarray(content_tfidf[a[s:e]].multiply(content_tfidf[c[s:e]]).sum(1)).ravel()

    title_len = meta["title"].str.len().to_numpy(dtype=np.float32)
    content_len = meta["content"].str.len().to_numpy(dtype=np.float32)

    return pd.DataFrame({
        "anchor": a,
        "cand": c,
        "ease_score": ease_w[a, c].astype(np.float32),
        "lgcn_cos": lgcn_cos,
        "cooc_pos": cooc_pos,
        "cooc_cos": cooc_cos.astype(np.float32),
        "title_tfidf": t_cos,
        "content_tfidf": c_cos,
        "e5_cos": e5_cos,
        "anchor_pop": np.log1p(pos_cnt[a]).astype(np.float32),
        "cand_pop": np.log1p(pos_cnt[c]).astype(np.float32),
        "cand_total": np.log1p(item_stats["total_cnt"][c]).astype(np.float32),
        "cand_ctr": item_stats["ctr_bayes"][c].astype(np.float32),
        "cand_title_len": np.log1p(title_len[c]).astype(np.float32),
        "cand_content_len": np.log1p(content_len[c]).astype(np.float32),
    })
