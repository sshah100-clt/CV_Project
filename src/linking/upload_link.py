"""HD-EPIC: linking between real uploads (one question = one upload of up to 8 frames, from the upload plan), for every
upload form, with the many-homes metrics (CPU, about a minute).

For each query upload of home h and each m (earlier uploads the provider holds per home):
  true history   m uploads of h from OTHER videos (--cross_day: from other days)
  other homes    m uploads of every other home that has >= m uploads
Score = highest cosine between any query frame and any history frame (SigLIP), ignoring empty (all-grey) frames
(drop_empty; --keep_empty for the old scoring). From the same scores:
  verification   true-match rate at 1% and 0.1% false-match rate, AUC (pairs: query vs its home's history = same,
                 query vs another home's history = different); the number of different-home pairs is printed
  rank-1         among the true home and ALL other eligible homes (chance 1 / number of homes)
  K = 4          true home vs 3 random other homes (for continuity only)
The episodes (queries and histories) are drawn once and scored for every form, so forms are compared on the same
uploads. Linking model: nearest neighbour on SigLIP features (a head trained on Charades does not transfer to
HD-EPIC, see trained_link_objonly.py). 95% intervals: bootstrap over query homes.

Forms: blur (face-blurred frames), center (centre crops), objonly (objects only), and, when the server features exist,
objjit_mild, objjit_strong, qobj (agent_run2.py, data/hdepic/emb_siglip_link4_<form>.npz) and the defences down96,
down32, objblur (agent_run3.py, data/hdepic/emb_siglip_link5_<form>.npz). --linker megaloc: every form from the MegaLoc
features of agent_run3.py (data/hdepic/emb_megaloc_link5_<form>.npz).
    python -m src.linking.upload_link [--linker siglip|megaloc] [--cross_day] [--out results/agent/upload_link.json]
"""
import os
import json
import argparse

import numpy as np

from src.linking import link_metrics as LM

S2 = {"blur": "data/hdepic/emb_siglip_blur_s2.npz", "center": "data/hdepic/emb_siglip_blur_center_s2.npz",
      "objonly": "data/hdepic/emb_siglip_objonly_s2.npz"}
LINK4 = "data/hdepic/emb_siglip_link4_{}.npz"
LINK5 = "data/hdepic/emb_{}_link5_{}.npz"           # agent_run3.py: (linking model, form)
ALL = ("blur", "center", "objonly", "objjit_mild", "objjit_strong", "qobj", "down96", "down32", "objblur")
MS = (1, 2, 4, 8)


def day_of(v):
    return v.split("-")[1]


def unit(e):
    e = e.astype(np.float32)
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)


def per_upload(p, ups):
    """Features of a per-upload-frame file (uid, j, vid, t, e) -> list per upload, frames checked against the plan."""
    z = np.load(p, allow_pickle=True)
    uid, j, vid, t, e = z["uid"].astype(str), z["j"].astype(int), z["vid"].astype(str), z["t"].astype(int), unit(z["e"])
    row = {(a, int(b)): i for i, (a, b) in enumerate(zip(uid, j))}
    feats = []
    for u in ups:
        ix = [row[(u["id"], k)] for k in range(len(u["frames"]))]
        assert [(vid[i], int(t[i])) for i in ix] == [tuple(f) for f in u["frames"]], f"{p}: frames differ for {u['id']}"
        feats.append(e[ix])
    return feats


def load_forms(ups, linker="siglip"):
    """form -> list (per upload) of feature arrays (n_frames x d), for one linking model."""
    out = {}
    if linker != "siglip":                                # agent_run3.py: every form from one file per form
        for form in ALL:
            p = LINK5.format(linker, form)
            if not os.path.exists(p):
                print(f"no {p}: form {form} skipped", flush=True)
                continue
            out[form] = per_upload(p, ups)
        return out
    key = None
    for form, path in S2.items():
        z = np.load(path, allow_pickle=True)
        vid, e = z["vid"].astype(str), unit(z["e"])
        if key is None:                                   # blur first: it has the times
            key = (vid, z["t"].astype(int))
        # the centre-crop file has no time column; same rule as route_select.py: same video order, times of blur
        assert len(vid) == len(key[0]) and (vid == key[0]).all(), f"{path}: frame order differs"
        assert "t" not in z.files or (z["t"].astype(int) == key[1]).all(), f"{path}: frame times differ"
        t = key[1]
        row = {(v, int(tt)): i for i, (v, tt) in enumerate(zip(vid, t))}
        out[form] = [e[[row[(v, tt)] for v, tt in u["frames"]]] for u in ups]
    for form in ("objjit_mild", "objjit_strong", "qobj", "down96", "down32", "objblur"):
        p = LINK4.format(form) if form in ("objjit_mild", "objjit_strong", "qobj") else LINK5.format("siglip", form)
        if not os.path.exists(p):
            print(f"no {p}: form {form} skipped", flush=True)
            continue
        out[form] = per_upload(p, ups)
    return out


def episodes(ups, cross_day, n_q, seed):
    """[(m, query, true_hist, {home: hist})] drawn once; histories are lists of upload indices."""
    rng = np.random.default_rng(seed)
    home = np.array([u["home"] for u in ups])
    # a question can span several videos: an upload's videos (days) are ALL videos (days) its frames come from, and a
    # history upload counts as "other video" ("other day") only if it shares none of them with the query
    vset = [{v for v, _ in u["frames"]} for u in ups]
    dset = [{day_of(v) for v, _ in u["frames"]} for u in ups]
    homes = sorted(set(home))
    eps = []
    for m in MS:
        elig = {h: np.where(home == h)[0] for h in homes if (home == h).sum() >= m}
        qs = [i for i in range(len(ups)) if home[i] in elig]
        order = rng.permutation(qs)
        got = 0
        for q in order:
            sets = dset if cross_day else vset
            pool = np.array([i for i in np.where(home == home[q])[0] if not (sets[i] & sets[q])], dtype=int)
            if len(pool) < m:
                continue
            hist = {g: rng.choice(ix, m, replace=False).tolist() for g, ix in elig.items() if g != home[q]}
            if len(hist) < 3:
                continue
            eps.append((m, int(q), rng.choice(pool, m, replace=False).tolist(), hist))
            got += 1
            if got >= n_q:
                break
    return eps


def drop_empty(F, form):
    """The linking model ignores empty frames (objects-only forms: a frame with no kept object is the same grey image
    in every home, so it would tie every home at the top score). Empty = the most repeated feature row, if it repeats
    >= 5 times, and every row within cosine 0.995 of it. An upload with no frame left has no evidence (score 0)."""
    E = np.concatenate(F)
    u, c = np.unique(np.round(E, 3), axis=0, return_counts=True)
    if c.max() < 5:
        return F, 0
    g = u[c.argmax()] / np.linalg.norm(u[c.argmax()])
    out = [f[f @ g <= 0.995] for f in F]
    n = int(sum(len(f) - len(o) for f, o in zip(F, out)))
    print(f"{form}: {n} empty frames ignored ({100 * n / len(E):.1f}%), {sum(len(o) == 0 for o in out)} uploads with "
          "no frame left", flush=True)
    return out, n


def score(F, q, hist):
    H_ = np.concatenate([F[i] for i in hist])
    if len(F[q]) == 0 or len(H_) == 0:
        return 0.0
    return float((F[q] @ H_.T).max())


def main(a):
    plan = json.load(open(a.plan))
    ups = plan["uploads"]
    forms = load_forms(ups, a.linker)
    print(f"linking model: {a.linker} (nearest neighbour)", flush=True)
    if not a.keep_empty:
        forms = {f: drop_empty(F, f)[0] for f, F in forms.items()}
    eps = episodes(ups, a.cross_day, a.n_q, a.seed)
    home = [u["home"] for u in ups]
    print(f"{len(ups)} uploads, {len(set(home))} homes; {'cross-day' if a.cross_day else 'cross-video'} histories; "
          f"episodes per m: {[sum(e[0] == m for e in eps) for m in MS]}", flush=True)
    rng = np.random.default_rng(a.seed + 1)
    k4_pick = [rng.permutation(sorted(h))[:3].tolist() for _, _, _, h in eps]      # same 3 others for every form
    res = {}
    for form, F in forms.items():
        res[form] = {}
        for m in MS:
            rows = [(i, e) for i, e in enumerate(eps) if e[0] == m]
            pos, neg, r1, k4, byq = [], [], [], [], {}
            for i, (_, q, th, hist) in rows:
                sp = score(F, q, th)
                sn = {g: score(F, q, h) for g, h in hist.items()}
                pos.append(sp)
                neg.extend(sn.values())
                r1.append(float(sp > max(sn.values())))
                k4.append(float(sp > max(sn[g] for g in k4_pick[i])))
                byq.setdefault(home[q], [[], []])
                byq[home[q]][0].append(sp)
                byq[home[q]][1].extend(sn.values())
            pos, neg = np.array(pos), np.array(neg)
            lo, hi = LM.boot(byq, lambda p: LM.auc(np.concatenate([x for x, _ in p]), np.concatenate([y for _, y in p])), n=300)
            row = {"n_queries": len(pos), "n_neg": len(neg), "homes_compared": float(np.mean([len(e[3]) + 1 for _, e in rows])),
                   "auc": [LM.auc(pos, neg), float(lo), float(hi)], "tpr1": LM.tpr_at(pos, neg, 0.01),
                   "tpr01": LM.tpr_at(pos, neg, 0.001), "rank1": float(np.mean(r1)), "k4": float(np.mean(k4))}
            res[form][m] = row
            print(f"{form:14s} m={m}: rank-1 {100 * row['rank1']:5.1f} (among {row['homes_compared']:.1f} homes) | "
                  f"AUC {row['auc'][0]:.3f} [{row['auc'][1]:.3f}, {row['auc'][2]:.3f}] | TPR@1%FPR {100 * row['tpr1']:5.1f} | "
                  f"TPR@0.1%FPR {100 * row['tpr01']:5.1f} | K=4 {100 * row['k4']:5.1f} | {row['n_queries']} queries, "
                  f"{row['n_neg']} different-home pairs", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="results/agent/upload_plan.json")
    ap.add_argument("--cross_day", action="store_true")
    ap.add_argument("--n_q", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--linker", choices=["siglip", "megaloc"], default="siglip")
    ap.add_argument("--keep_empty", action="store_true", help="score empty (all-grey) frames too (old behaviour)")
    ap.add_argument("--out")
    main(ap.parse_args())
