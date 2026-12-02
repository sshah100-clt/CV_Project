"""The privacy-aware device agent of agent_v3.py on a second dataset with many more homes: STAR questions on Charades
(140 homes with questions, every room of the home). CPU, saved answers only (no model is run here).

What is the same as agent_v3.py (HD-EPIC, 9 homes)
  * device = Qwen2.5-VL-3B on the raw frames; cloud = Qwen2.5-VL-7B on the face-blurred frames (the upload);
  * threshold rule fixed in advance on the HD-EPIC pilot: send if the device's confidence < 0.6;
  * guard: an upload is blocked if its similarity (guard's linking model) to the home's earlier uploads is above the
    1%-false-match threshold estimated on REFERENCE homes (99th percentile, m = min(history, 8) uploads); link budget B:
    flagged uploads may still go while they are <= B x uploads so far;
  * provider's linking: every sent upload against the home's earlier sent uploads (m = min(history, 8)) vs m uploads of
    each comparison home; scores pooled over homes -> TPR@1%FPR, TPR@0.1%FPR, AUC, rank-1 (among all comparison homes);
  * accuracy: change vs device, 95% bootstrap CI over homes, exact McNemar test; random questions with the same count.
What is different (STAR)
  * one upload = one Charades video: its 3 face-blurred frames (data/charades_link/blur, frames.json); the questions of
    that video are answered by the 7B if it is sent, else by the 3B. The device's confidence of a video = mean over its
    questions of the top letter probability (as linking_engine_star.py).
  * only one upload form (blurred frames); the 7B was not run on crops or objects on STAR, so forms are not compared.
  * homes: test homes = the 140 Charades subjects with STAR questions; their videos arrive in a random order (Charades
    has no recording times). Reference homes for the guard = the Charades subjects WITHOUT STAR questions (disjoint by
    construction, so the device never sees the provider's comparison homes). Comparison homes for the provider = the
    other 139 test homes (all their Charades videos).
  * other sessions: a video's near-duplicate videos (same subject, near-identical frame; near_duplicates.json, as
    link_eval.py) never count as history, for the provider or the guard.
  * --prior P: the provider already holds P earlier uploads of each home (its Charades videos without STAR questions),
    as linking_engine_star.py; 0 = the provider only sees what this agent sends (as agent_v3.py).
  * the learned send rule of agent_v3.py is not repeated: it lost to the threshold rule on HD-EPIC (and added nothing
    on STAR in router_star.py).

    python -m src.agent.agent_star [--linker megaloc] [--device_linker megaloc] [--prior 0] [--out ...]
Features: data/charades_link/emb_{siglip,megaloc}_blur.npy (rows = frames.json). MegaLoc on all 29,541 frames was
computed on the Mac CPU with server/src/embed_megaloc_charades.py (same loader as the server, linkers.py).
"""
import os
import json
import glob
import argparse

import numpy as np

from src.linking import link_metrics as LM
from src.routing import route_select as RS

T_CONF = 0.6                       # fixed on the HD-EPIC pilot, before any STAR result
BUDGETS = [0.05, 0.10, 0.20, 0.40]
M_HIST = 8                         # as agent_v2.M_HIST


def read_star(pattern):
    rows = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                rows[r["question_id"]] = r
    return rows


def unit(E):
    E = E.astype(np.float32)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)


class Star:
    def __init__(self, a):
        d = os.path.join(a.data, "charades_link")
        meta = json.load(open(os.path.join(d, "frames.json")))
        self.Fp = unit(np.load(os.path.join(d, f"emb_{a.linker}_blur.npy")))          # provider's linking model
        self.Fd = self.Fp if a.device_linker == a.linker else unit(np.load(os.path.join(d, f"emb_{a.device_linker}_blur.npy")))
        assert len(self.Fp) == len(self.Fd) == len(meta), "features do not match frames.json"
        nd = json.load(open(os.path.join(d, "near_duplicates.json")))
        self.dup = {k: set(v) for k, v in nd.items()}
        rows, subj = {}, {}
        for i, m in enumerate(meta):
            rows.setdefault(m["video"], []).append(i)
            subj[m["video"]] = m["subject"]
        self.rows = {v: np.array(r) for v, r in rows.items()}
        self.subj = subj
        loc = read_star(os.path.join(a.star, "star_Qwen2.5-VL-3B-Instruct_raw_[0-9].jsonl"))
        cld = read_star(os.path.join(a.star, "star_Qwen2.5-VL-7B-Instruct_blur_[0-9].jsonl"))
        if getattr(a, "cloud", None):     # another cloud model on the same blurred frames: only its answers change
            c2 = read_star(os.path.join(a.star, f"star_{a.cloud.replace('/', '_')}_blur_[0-9].jsonl"))
            miss = [k for k in cld if k not in c2]
            assert not miss, f"cloud {a.cloud}: {len(miss)} STAR answers missing, e.g. {miss[:3]}"
            cld = {k: c2[k] for k in cld}
            print(f"cloud model {a.cloud} on the same {len(cld)} STAR questions", flush=True)
        by_video = {}
        for q in sorted(loc):
            if q in cld and loc[q]["video_id"] in self.rows:
                by_video.setdefault(loc[q]["video_id"], []).append(q)
        self.test = sorted({subj[v] for v in by_video})
        rng = np.random.default_rng(a.seed)
        self.ev, self.prior = [], {}               # events: one per (home, video), homes grouped, random order inside
        for h in self.test:
            vids = sorted(v for v in by_video if subj[v] == h)
            rng.shuffle(vids)
            other = sorted(v for v, s in subj.items() if s == h and v not in by_video)
            rng.shuffle(other)
            self.prior[h] = other[:a.prior]
            for v in vids:
                q = by_video[v]
                self.ev.append({"home": h, "video": v, "q": q,
                                "conf": float(np.mean([max(loc[x]["probs"]) for x in q])),
                                "ok0": np.array([loc[x]["pred"] == loc[x]["gold"] for x in q]),
                                "ok1": np.array([cld[x]["pred"] == cld[x]["gold"] for x in q])})
        self.homes = np.array([e["home"] for e in self.ev])
        self.nq = np.array([len(e["q"]) for e in self.ev])
        # provider's comparison uploads: all videos of the other test homes; guard's reference: non-test subjects
        self.cmp = {h: sorted(v for v, s in subj.items() if s == h) for h in self.test}
        pub = {}
        for v, s in subj.items():
            if s not in set(self.test):
                pub.setdefault(s, []).append(v)
        self.ref = {s: sorted(vs) for s, vs in pub.items()}
        print(f"STAR: {len(self.test)} test homes, {len(self.ev)} videos, {int(self.nq.sum())} questions; reference "
              f"homes {len(self.ref)}; prior uploads per home: median {int(np.median([len(p) for p in self.prior.values()]))} "
              f"(asked {a.prior}); provider links with {a.linker}, guard with {a.device_linker}", flush=True)

    def s(self, F, v, hist):
        """max cosine of video v's frames against the frames of the videos in hist (near-duplicates of v removed)."""
        hist = [u for u in hist if u not in self.dup.get(v, ()) and u != v]
        if not hist:
            return None
        H = F[np.concatenate([self.rows[u] for u in hist])]
        return float((F[self.rows[v]] @ H.T).max())

    def clean(self, v, hist):
        return [u for u in hist if u not in self.dup.get(v, ()) and u != v]

    def tau(self, v, m, rng, R=60):
        """guard's estimate of the provider's 1%-false-match threshold for v: 99th percentile of v's score against m
        videos of a random reference home (homes with >= m videos)."""
        m = min(m, M_HIST)
        hs = sorted(h for h, vs in self.ref.items() if len(vs) >= m)
        sc = [self.s(self.Fd, v, list(rng.choice(self.ref[hs[rng.integers(len(hs))]], m, replace=False)))
              for _ in range(R)]
        return float(np.quantile(sc, 0.99))

    def link(self, sent_by_home, rng):
        """provider's linking of each home's sent stream (prior uploads first) -> pooled metrics."""
        pos, neg, r1, nh = [], [], [], []
        for h, sent in sent_by_home.items():
            stream = list(self.prior[h])
            for v in sent:
                hist = self.clean(v, stream)
                stream.append(v)
                if not hist:
                    continue
                m = min(len(hist), M_HIST)
                sp = self.s(self.Fp, v, list(rng.choice(hist, m, replace=False)))
                sn = []
                for g, vs in self.cmp.items():
                    if g == h or len(vs) < m:
                        continue
                    sn.append(self.s(self.Fp, v, list(rng.choice(vs, m, replace=False))))
                if len(sn) < 3:
                    continue
                pos.append(sp)
                neg += sn
                r1.append(float(sp > max(sn)))
                nh.append(len(sn) + 1)
        if len(pos) < 2:
            return {"n": len(pos)}
        pos, neg = np.array(pos), np.array(neg)
        return {"n": int(len(pos)), "n_neg": int(len(neg)), "tpr1": LM.tpr_at(pos, neg, 0.01),
                "tpr01": LM.tpr_at(pos, neg, 0.001), "auc": LM.auc(pos, neg), "rank1": float(np.mean(r1)),
                "homes": float(np.mean(nh))}


def main(a):
    S = Star(a)
    ev, homes, nq = S.ev, S.homes, S.nq
    qhome = np.repeat(homes, nq)                                    # per question
    ok0 = np.concatenate([e["ok0"] for e in ev])
    ok1 = np.concatenate([e["ok1"] for e in ev])
    start = np.concatenate([[0], np.cumsum(nq)[:-1]])
    hs = np.array(S.test)
    print(f"device {100 * ok0.mean():.1f}, 7B on blurred frames {100 * ok1.mean():.1f}", flush=True)
    rows_of_home = {h: np.where(qhome == h)[0] for h in hs}

    def acc_stats(ok):
        d = ok.astype(float) - ok0
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            ix = np.concatenate([rows_of_home[h] for h in rng.choice(hs, len(hs))])
            bs.append(100 * d[ix].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return float(100 * ok.mean()), float(lo), float(hi), RS.mcnemar(ok, ok0)

    def okq(sent_idx):
        ok = ok0.copy()
        for i in sent_idx:
            ok[start[i]:start[i] + nq[i]] = ok1[start[i]:start[i] + nq[i]]
        return ok

    res = []

    def report(name, sent_idx, extra=None):
        ok = okq(sent_idx)
        a_, lo, hi, p = acc_stats(ok)
        by = {h: [] for h in hs}
        for i in sent_idx:
            by[homes[i]].append(ev[i]["video"])
        lk = S.link(by, np.random.default_rng(1)) if sent_idx else {"n": 0}
        racc = []
        for r in range(200):
            pick = np.random.default_rng(1000 + r).permutation(len(ev))[:len(sent_idx)]
            racc.append(100 * okq(pick).mean())
        row = {"policy": name, "acc": a_, "delta_ci": [lo, hi], "mcnemar_p": p, "sent_videos": len(sent_idx),
               "sent_questions": int(nq[list(sent_idx)].sum()) if sent_idx else 0, "link": lk,
               "random_same_count_acc": float(np.mean(racc)), **(extra or {})}
        res.append(row)
        fm = lambda k: f"{100 * lk[k]:5.1f}" if k in lk else "  -  "
        print(f"  {name:30s} acc {a_:5.1f} ({a_ - 100 * ok0.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}] p={p:.3f})  sent "
              f"{len(sent_idx):4d}/{len(ev)} videos | TPR@1% {fm('tpr1')} TPR@0.1% {fm('tpr01')} "
              f"AUC {lk.get('auc', float('nan')):.3f} rank-1 {fm('rank1')} (n {lk.get('n', 0)}) | random same count "
              f"{np.mean(racc):.1f}", flush=True)

    report("device only", [])
    report("always", list(range(len(ev))))
    low = [i for i, e in enumerate(ev) if e["conf"] < T_CONF]
    print(f"  threshold rule: device confidence < {T_CONF} for {len(low)} of {len(ev)} videos", flush=True)
    report(f"threshold {T_CONF:.2f}", low)
    rng = np.random.default_rng(2)
    for budget in [None] + BUDGETS:
        sent, seen, nfl, blocked = [], {}, {}, 0
        for i, e in enumerate(ev):
            h = e["home"]
            seen[h] = seen.get(h, 0) + 1
            if e["conf"] >= T_CONF:
                continue
            hist = S.clean(e["video"], list(S.prior[h]) + [ev[j]["video"] for j in sent if homes[j] == h])
            fl = False
            if hist:
                # as agent_v3.py: score against the whole history, threshold for m = min(history, 8) uploads
                if S.s(S.Fd, e["video"], hist) >= S.tau(e["video"], len(hist), rng):
                    if budget is None or nfl.get(h, 0) + 1 > budget * seen[h]:
                        blocked += 1
                        continue
                    fl = True
            sent.append(i)
            nfl[h] = nfl.get(h, 0) + fl
        report(f"threshold {T_CONF:.2f} + guard" + (f" budget {budget:.2f}" if budget is not None else ""), sent,
               {"budget": budget, "blocked": blocked, "flagged_sent": int(sum(nfl.values()))})
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({"args": vars(a), "rows": res}, open(a.out, "w"), indent=1, default=float)
        print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--star", default="data/star/results")
    ap.add_argument("--linker", choices=["siglip", "megaloc"], default="megaloc", help="provider's linking model")
    ap.add_argument("--device_linker", choices=["siglip", "megaloc"], default="megaloc", help="guard's linking model")
    ap.add_argument("--prior", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cloud", default=None, help="cloud model answer files to use instead of the 7B's (same frames)")
    ap.add_argument("--out")
    main(ap.parse_args())
