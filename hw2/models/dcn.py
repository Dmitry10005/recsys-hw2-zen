import numpy as np
import torch
from torch import nn

from .i2i import normalize_rows

DCN_FEATURES = [
    "sum_attr",
    "max_attr",
    "sum_rel",
    "max_rel",
    "n_anchors",
    "sum_ease",
    "max_lgcn",
    "max_e5",
    "user_lgcn_dot",
    "cand_pop",
    "cand_ctr",
    "user_pos_log",
]


def build_anchor_lists(pairs, n_items, sort_col="score_attr"):
    df = pairs.sort_values(["anchor", sort_col], ascending=[True, False], kind="mergesort")
    anchors = df["anchor"].to_numpy(dtype=np.int32)
    cols = {
        k: df[v].to_numpy(dtype=np.int32 if k == "cand" else np.float32)
        for k, v in [
            ("cand", "cand"),
            ("attr", "score_attr"),
            ("rel", "p_rel"),
            ("ease", "ease_score"),
            ("lgcn", "lgcn_cos"),
            ("e5", "e5_cos"),
        ]
    }
    empty = {k: np.empty(0, dtype=v.dtype) for k, v in cols.items()}
    lists = [empty for _ in range(n_items)]
    if len(anchors) == 0:
        return lists
    splits = np.flatnonzero(np.diff(anchors)) + 1
    for s, e in zip(np.concatenate(([0], splits)), np.concatenate((splits, [len(anchors)]))):
        lists[int(anchors[s])] = {k: v[s:e] for k, v in cols.items()}
    return lists


def collect_user_candidates(anchor_lists, anchor_hist, seen_hist, users, item_stats, lgcn_emb, M=150):
    lgcn_norm = normalize_rows(lgcn_emb)
    cand_pop = np.log1p(item_stats["pos_cnt"]).astype(np.float32)
    cand_ctr = item_stats["ctr_bayes"].astype(np.float32)

    all_cands, all_feats, slices = [], [], {}
    offset = 0

    for u in users:
        seen = seen_hist[u]
        pos_anchors = [a for a, r in anchor_hist[u].items() if r == 1]
        if not pos_anchors:
            slices[u] = slice(offset, offset)
            continue

        # [sum_attr, max_attr, sum_rel, max_rel, cnt, sum_ease, max_lgcn, max_e5]
        agg = {}
        for a in pos_anchors:
            row = anchor_lists[a]
            c_arr = row["cand"]
            for i in range(len(c_arr)):
                c = int(c_arr[i])
                if c in seen:
                    continue
                va, vr = float(row["attr"][i]), float(row["rel"][i])
                ve, vl, v5 = float(row["ease"][i]), float(row["lgcn"][i]), float(row["e5"][i])
                rec = agg.get(c)
                if rec is None:
                    agg[c] = [va, va, vr, vr, 1.0, ve, vl, v5]
                else:
                    rec[0] += va
                    if va > rec[1]:
                        rec[1] = va
                    rec[2] += vr
                    if vr > rec[3]:
                        rec[3] = vr
                    rec[4] += 1.0
                    rec[5] += ve
                    if vl > rec[6]:
                        rec[6] = vl
                    if v5 > rec[7]:
                        rec[7] = v5

        if not agg:
            slices[u] = slice(offset, offset)
            continue

        chosen = sorted(agg.items(), key=lambda kv: (-kv[1][0], kv[0]))[:M]
        c_u = np.array([k for k, _ in chosen], dtype=np.int32)
        u_vec = lgcn_norm[pos_anchors].mean(0)
        u_vec /= max(float(np.linalg.norm(u_vec)), 1e-8)
        dots = lgcn_norm[c_u] @ u_vec
        u_log = float(np.log1p(len(pos_anchors)))

        feats = np.empty((len(c_u), len(DCN_FEATURES)), dtype=np.float32)
        for i, (c, rec) in enumerate(chosen):
            feats[i, :8] = rec
            feats[i, 8] = dots[i]
            feats[i, 9] = cand_pop[c]
            feats[i, 10] = cand_ctr[c]
            feats[i, 11] = u_log

        all_cands.append(c_u)
        all_feats.append(feats)
        slices[u] = slice(offset, offset + len(c_u))
        offset += len(c_u)

    return np.concatenate(all_cands), np.vstack(all_feats), slices


class DCN(nn.Module):
    def __init__(self, in_dim, cross_layers=2, hidden=64, lr=2e-3, epochs=12, batch_size=4096, seed=137):
        super().__init__()
        torch.manual_seed(seed)
        self.lr, self.epochs, self.batch_size, self.seed = lr, epochs, batch_size, seed
        self.cross = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(cross_layers)])
        for layer in self.cross:
            nn.init.xavier_uniform_(layer.weight, gain=0.2)
            nn.init.zeros_(layer.bias)
        self.deep = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(in_dim + hidden, 1)

    def forward(self, x):
        xc = x
        for layer in self.cross:
            xc = x * layer(xc) + xc
        xd = self.deep(x)
        return self.head(torch.cat([xc, xd], dim=1)).squeeze(-1)

    def fit_model(self, X, y, w):
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.to(device)
        self.mean_ = X.mean(0, dtype=np.float64).astype(np.float32)
        self.std_ = np.maximum(X.std(0, dtype=np.float64).astype(np.float32), 1e-6)
        Xn = (X - self.mean_) / self.std_

        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        rng = np.random.default_rng(self.seed)
        self.losses = []

        for _ in range(self.epochs):
            self.train()
            order = rng.permutation(len(Xn))
            total, steps = 0.0, 0
            for s in range(0, len(Xn), self.batch_size):
                idx = order[s:s + self.batch_size]
                bx = torch.tensor(Xn[idx], device=device)
                by = torch.tensor(y[idx], device=device)
                bw = torch.tensor(w[idx], device=device)
                loss = (nn.functional.binary_cross_entropy_with_logits(self(bx), by, reduction="none") * bw).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += float(loss.item())
                steps += 1
            self.losses.append(total / max(steps, 1))
        self.eval()
        return self

    def predict(self, X, batch_size=16384):
        device = next(self.parameters()).device
        Xn = (X - self.mean_) / self.std_
        out = np.empty(len(Xn), dtype=np.float32)
        self.eval()
        with torch.no_grad():
            for s in range(0, len(Xn), batch_size):
                e = min(s + batch_size, len(Xn))
                out[s:e] = torch.sigmoid(self(torch.tensor(Xn[s:e], device=device))).cpu().numpy()
        return out
