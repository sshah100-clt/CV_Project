"""Charades: how linking changes with the number of homes the provider must choose among (CPU, minutes).

For N homes (the true home + N-1 random others): a query frame from one video of home h; h's history = one frame from
each of m = 8 OTHER videos of h (no near-duplicate videos, link_eval.NEAR_DUP); every other home: one frame from each of
m of its videos. Score = highest cosine (nearest neighbour, no training). Reported per N:
  rank-1   share of queries whose true home scores highest among the N (chance 1/N)
  TPR@1%   confident links: true-home scores above the 1% false-match threshold of the other-home scores
Forms / linking models: SigLIP on the face-blurred frames of ALL homes with >= 9 videos (data/charades_link/emb_siglip_blur.npy),
and MegaLoc on the 60-home bank (blur, objects only, background blur, low resolution 96 px; agent_run3.py features).
    python -m src.linking.scale_homes [--out results/linking/scale_homes.json]
"""
import os
import json
import random
import argparse
from collections import defaultdict

import numpy as np

from src.linking import link_eval
from src.linking import link_metrics as LM

OUT = link_eval.OUT
M = 8


def index(frames, rows=None):
    """home -> video -> [row]; rows: restrict to these (video, k) (bank order) -> row index into that bank."""
    idx = defaultdict(lambda: defaultdict(list))
    if rows is None:
        for i, f in enumerate(frames):
            if not f["private"]:
                idx[f["subject"]][f["video"]].append(i)
    else:
        for i, r in enumerate(rows):
            idx[r["subject"]][r["video"]].append(i)
    return {h: dict(v) for h, v in idx.items() if len(v) >= M + 1}


def run(E, idx, Ns, n_q, seed):
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    homes = sorted(idx)
    out = {}
    for N in Ns:
        if N > len(homes):
            continue
        rng = random.Random(seed + N)
        r1, pos, neg = [], [], []
        while len(r1) < n_q:
            t = rng.choice(homes)
            qv = rng.choice(list(idx[t]))
            pool = [v for v in idx[t] if v != qv and v not in link_eval.NEAR_DUP.get(qv, ())]
            if len(pool) < M:
                continue
            q = rng.choice(idx[t][qv])
            gal = [t] + rng.sample([h for h in homes if h != t], N - 1)
            sc = {}
            for h in gal:
                vs = rng.sample(pool, M) if h == t else rng.sample(list(idx[h]), M)
                hist = [rng.choice(idx[h][v]) for v in vs]
                sc[h] = float((E[hist] @ E[q]).max())
            r1.append(float(sc[t] > max(sc[h] for h in gal if h != t)))
            pos.append(sc[t])
            neg += [sc[h] for h in gal if h != t]
        pos, neg = np.array(pos), np.array(neg)
        out[N] = {"rank1": float(np.mean(r1)), "chance": 1 / N, "tpr1": LM.tpr_at(pos, neg, 0.01), "auc": LM.auc(pos, neg),
                  "n_q": n_q}
    return out


def main(a):
    frames = json.load(open(f"{OUT}/frames.json"))
    res = {}
    idx = index(frames)
    E = np.load(f"{OUT}/emb_siglip_blur.npy").astype(np.float32)
    print(f"SigLIP, face-blurred frames: {len(idx)} homes with >= {M + 1} videos", flush=True)
    res["siglip blur"] = run(E, idx, [4, 10, 20, 50, 100, len(idx)], a.n_q, a.seed)
    rows = json.load(open(f"{OUT}/server_/emb_siglip_objonly_bank_rows.json"))
    idx2 = index(None, rows)
    print(f"MegaLoc bank: {len(idx2)} homes with >= {M + 1} videos", flush=True)
    for form in ("blur", "objonly", "objblur", "down96"):
        p = f"{OUT}/server_/emb_megaloc_{form}_bank.npz"
        if not os.path.exists(p):
            print("no", p)
            continue
        z = np.load(p)
        assert [(v, int(k)) for v, k in zip(z["video"].astype(str), z["k"])] == [(r["video"], r["k"]) for r in rows]
        res[f"megaloc {form}"] = run(z["e"].astype(np.float32), idx2, [4, 10, 20, 40, len(idx2)], a.n_q, a.seed)
    for name, d in res.items():
        print(f"{name:18s} " + " | ".join(f"N={N}: rank-1 {100 * r['rank1']:.1f} (chance {100 * r['chance']:.1f}), "
                                         f"TPR@1% {100 * r['tpr1']:.1f}" for N, r in d.items()), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_q", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    main(ap.parse_args())
