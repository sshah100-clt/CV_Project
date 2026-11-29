"""Privacy-aware device agent on the HD-EPIC P01 pilot (277 questions, time order), replayed from saved answers (CPU).

Separate models, one job each:
  answerer   the 3B on the device answers every question (saved answers)
  send rule  two calibrated logistic models, trained on OTHER videos only (5 folds by video, 10 repeats): P(device
             correct | x) and, per upload form f, P(cloud correct with f | x). Expected accuracy gain of sending f =
             P(cloud f correct) - P(device correct) (exact by linearity of expectation). x = features the device has:
             3B confidence, margin, entropy, letter mass, question family, and object counts from the detector
             (results/qmeta, agent_run2.py prep).
  guard      keeps the home's log of what it sent. A candidate upload is blocked if it would be CONFIDENTLY linked:
             its highest similarity to the home's earlier uploads is above the 1%-false-match threshold, which the
             device estimates from reference kitchens (99th percentile of the same score against reference homes'
             uploads, same number of uploads, same form).
  cloud      the 7B; every call is one upload of form f.
Policy "agent": among the forms the guard allows, send the one with the largest predicted gain if that gain > lambda;
otherwise answer on the device. lambda is NOT tuned: results are reported for a fixed grid (a trade-off curve).

Homes: the device's reference uploads and the provider's comparison uploads come from the other 8 homes, split by
video into two disjoint halves (hash of the video name), so the device never sees the provider's comparison uploads.
Linking of what is sent (provider side): every sent upload against all earlier sent uploads of the home (and against
those that share no video), vs histories of the same size and form from each of the 8 other homes (provider half).
Metrics: true-match rate at 1% false matches (TPR@1%), AUC, rank-1 among 9 homes. Accuracy: change vs device with a
95% bootstrap CI over videos and the exact McNemar test.

Forms: qobj, objjit_strong, objjit_mild, objfull (objects only), the standard defences objblur, down32, down96
(agent_run3.py), center. A form is used only if its 7B answers and its linking features exist.
Linking models: --linker is the provider's, --device_linker the guard's (default both SigLIP; e.g. --linker megaloc
tests a guard on the device's SigLIP against a provider with a stronger place recognition model).
    python -m src.agent.agent_v2 [--out results/agent/agent_v2.json]
"""
import os
import re
import json
import zlib
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.linking import link_metrics as LM
from src.linking import upload_link as UL
from src.routing import route_select as RS
from src.linking import linking_engine as LE

FORMS = {   # form: (7B answers, linking features in upload_link)
    "qobj": ("Qwen2.5-VL-7B-Instruct_cropqobj", "qobj"),
    "objjit_strong": ("Qwen2.5-VL-7B-Instruct_cropobjjit_strong", "objjit_strong"),
    "objjit_mild": ("Qwen2.5-VL-7B-Instruct_cropobjjit_mild", "objjit_mild"),
    "objfull": ("Qwen2.5-VL-7B-Instruct_cropobjfull", "objonly"),
    "objblur": ("Qwen2.5-VL-7B-Instruct_cropobjblur", "objblur"),      # standard defences (agent_run3.py)
    "down32": ("Qwen2.5-VL-7B-Instruct_cropdown32", "down32"),
    "down96": ("Qwen2.5-VL-7B-Instruct_cropdown96", "down96"),
    "center": ("Qwen2.5-VL-7B-Instruct_cropcenter", "center"),
}
QMETA = "data/hdepic/results/qmeta_f32_pt30_dense_dev.jsonl"
LAMBDAS = [0.0, 0.05, 0.10, 0.20]
M_HIST = 8          # history size per home for linking (equal for every home, as upload_link / link_eval)
FAMILIES = ["3d_perception", "fine_grained", "gaze", "ingredient", "object_motion", "recipe"]


def half(video):
    return zlib.crc32(video.encode()) % 2            # 0: device reference, 1: provider comparison


def entropy(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1)
    return float(-(p * np.log(p)).sum())


class Linker:
    """Upload features per form and the two disjoint sets of other-home uploads."""

    def __init__(self, ups, feats, dev_feats=None):
        self.ups, self.F = ups, feats                     # provider's linking model
        self.D = dev_feats if dev_feats is not None else feats   # device's linking model (guard)
        self.home = np.array([u["home"] for u in ups])
        self.vset = [{v for v, _ in u["frames"]} for u in ups]
        other = [i for i, u in enumerate(ups) if u["home"] != "P01"]
        self.ref = [i for i in other if half(ups[i]["video"]) == 0]
        self.prov = {}
        for i in other:
            if half(ups[i]["video"]) == 1:
                self.prov.setdefault(ups[i]["home"], []).append(i)

    def s(self, form, q, hist, dev=False):
        """hist: [(upload, form)] -> max cosine of q (in form) against the hist frames (each in its own form);
        dev=True: with the device's linking model (guard), else the provider's."""
        F = self.D if dev else self.F
        H_ = np.concatenate([F[f][i] for i, f in hist])
        if len(F[form][q]) == 0 or len(H_) == 0:            # no frame with an object: no evidence
            return 0.0
        return float((F[form][q] @ H_.T).max())

    def tau(self, form, q, m, rng, R=60):
        """Device's estimate of the provider's 1%-false-match threshold: 99th percentile of q's score against m
        uploads (form f) of a reference home, m = min(history, M_HIST), homes with >= m reference uploads only."""
        m = min(m, M_HIST)
        by = {}
        for i in self.ref:
            by.setdefault(self.home[i], []).append(i)
        hs = sorted(h for h, ix in by.items() if len(ix) >= m)
        sc = []
        for _ in range(R):
            g = by[hs[rng.integers(len(hs))]]
            pick = rng.choice(g, m, replace=False)
            sc.append(self.s(form, q, [(int(i), form) for i in pick], dev=True))
        return float(np.quantile(sc, 0.99))

    def provider(self, sent, rng, other_video_only=False, R=3):
        """Linking of a sent stream [(upload, form)] in time order -> metrics dict."""
        pos, neg, r1, nh = [], [], [], []
        for k in range(1, len(sent)):
            q, f = sent[k]
            hist = [(i, g) for i, g in sent[:k] if not (other_video_only and self.vset[i] & self.vset[q])]
            if not hist:
                continue
            m = min(len(hist), M_HIST)                  # equal history size for every home (no size bias)
            hp = [hist[j] for j in rng.choice(len(hist), m, replace=False)]
            sp = self.s(f, q, hp)
            sn = []
            for h, ix in self.prov.items():
                if len(ix) < m:
                    continue
                for _ in range(R):
                    pick = rng.choice(ix, m, replace=False)
                    sn.append((h, self.s(f, q, [(int(i), f) for i in pick])))
            if len({h for h, _ in sn}) < 3:
                continue
            pos.append(sp)
            neg += [x for _, x in sn]
            first = {}
            for h, x in sn:
                first.setdefault(h, x)                  # one draw per home for rank-1
            r1.append(float(sp > max(first.values())))
            nh.append(len(first) + 1)
        if len(pos) < 2:
            return {"n": len(pos)}
        pos, neg = np.array(pos), np.array(neg)
        return {"n": len(pos), "n_neg": len(neg), "tpr1": LM.tpr_at(pos, neg, 0.01), "tpr01": LM.tpr_at(pos, neg, 0.001),
                "auc": LM.auc(pos, neg), "rank1": float(np.mean(r1)), "homes": float(np.mean(nh))}


def features(qids, raw, meta, Q):
    X = []
    for k in qids:
        p = np.array(raw[k]["probs"], float)
        s = np.sort(p)[::-1]
        fam = [float(Q[k]["prototype"].startswith(f)) for f in FAMILIES] if "prototype" in Q[k] else \
              [float(raw[k]["prototype"].startswith(f)) for f in FAMILIES]
        m = meta.get(k, {})
        X.append([s[0], s[0] - s[1], entropy(p), raw[k].get("letter_mass", 1.0)] + fam +
                 [m.get("kept_per_frame", 0.0), m.get("kept_question_classes_per_frame", 0.0),
                  m.get("frames_with_question_class", 0.0), m.get("n_classes", 0), float(m.get("fallback_all", True)),
                  m.get("n_frames", 0)])
    return np.array(X, float)


def oof(X, y, groups, seed, k=5):
    """Out-of-fold probabilities (folds by video)."""
    vids = np.unique(groups)
    order = np.random.default_rng(seed).permutation(vids)
    fold = {v: i % k for i, v in enumerate(order)}
    f = np.array([fold[g] for g in groups])
    out = np.zeros(len(y))
    for j in range(k):
        te, tr = f == j, f != j
        if len(set(y[tr])) < 2:
            out[te] = y[tr].mean()
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out


def main(a):
    plan = json.load(open(a.plan))
    ups = plan["uploads"]
    pos_of = {u["id"]: i for i, u in enumerate(ups)}
    Q = {}
    for f in os.listdir(a.vqa):
        if f.endswith(".json"):
            for k, v in json.load(open(os.path.join(a.vqa, f))).items():
                Q[k] = dict(v, prototype=f[:-5])
    pilot = [u["id"] for u in ups if u["pilot"]]

    def start(k):
        inp = next(iter(Q[k]["inputs"].values()))
        return (inp["id"], LE.secs(inp["start_time"]) if "start_time" in inp else 0.0)
    qids = sorted(pilot, key=start)                    # time order (as the linking engine)
    groups = np.array([start(k)[0] for k in qids])
    raw = RS.read(RS.R_.format("Qwen2.5-VL-3B-Instruct_raw"))
    ok0 = np.array([raw[k]["pred"] == raw[k]["gold"] for k in qids])
    feats = UL.load_forms(ups, a.linker)
    dfeats = feats if a.device_linker == a.linker else UL.load_forms(ups, a.device_linker)
    forms, okc = [], {}
    for f, (ans, key) in FORMS.items():
        if a.forms and f not in a.forms:
            continue
        p = RS.R_.format(ans)
        if not os.path.exists(p) or key not in feats or key not in dfeats:
            print(f"form {f}: {'no 7B answers' if not os.path.exists(p) else 'no linking features'}; skipped", flush=True)
            continue
        r = RS.read(p)
        miss = [k for k in qids if k not in r]
        assert not miss, f"{p}: {len(miss)} questions missing"
        okc[f] = np.array([r[k]["pred"] == r[k]["gold"] for k in qids])
        forms.append(f)
    F = {f: UL.drop_empty(feats[FORMS[f][1]], f)[0] for f in forms}     # the linking model ignores empty frames
    Fd = F if dfeats is feats else {f: UL.drop_empty(dfeats[FORMS[f][1]], f)[0] for f in forms}
    meta = {}
    if os.path.exists(QMETA):
        meta = {json.loads(l)["id"]: json.loads(l) for l in open(QMETA) if l.strip()}
    else:
        print(f"no {QMETA}: object-count features are 0 (send rule uses the 3B's scores and the question family only)")
    X = features(qids, raw, meta, Q)
    L_ = Linker(ups, F, Fd)
    print(f"provider linking model: {a.linker}; device guard linking model: {a.device_linker}", flush=True)
    print(f"{len(qids)} questions, {len(set(groups))} videos; forms: {forms}; device accuracy {100 * ok0.mean():.1f}; "
          + ", ".join(f"7B {f} {100 * okc[f].mean():.1f}" for f in forms), flush=True)
    print(f"linking: device reference {len(L_.ref)} uploads of other homes; provider comparison "
          f"{sum(len(v) for v in L_.prov.values())} uploads of {len(L_.prov)} homes (disjoint videos)", flush=True)

    vids = np.unique(groups)

    def acc_stats(ok):
        d = ok.astype(float) - ok0
        rng = np.random.default_rng(0)
        bs = [100 * d[np.concatenate([np.where(groups == v)[0] for v in rng.choice(vids, len(vids))])].mean()
              for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return float(100 * ok.mean()), float(lo), float(hi), RS.mcnemar(ok, ok0)

    res = []

    def report(name, ok, sent, extra=None):
        a_, lo, hi, p = acc_stats(ok)
        rng = np.random.default_rng(1)
        lk = L_.provider([(pos_of[qids[i]], f) for i, f in sent], rng)
        lx = L_.provider([(pos_of[qids[i]], f) for i, f in sent], rng, other_video_only=True)
        per = {f: sum(g == f for _, g in sent) for f in forms}
        row = {"policy": name, "acc": a_, "delta_ci": [lo, hi], "mcnemar_p": p, "sent": len(sent), "per_form": per,
               "link": lk, "link_other_video": lx, **(extra or {})}
        res.append(row)
        fm = lambda d, k: f"{100 * d[k]:5.1f}" if k in d else "  -  "
        print(f"  {name:34s} acc {a_:5.1f} ({a_ - 100 * ok0.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}] p={p:.3f})  sent {len(sent):3d} "
              f"{per}  | linked TPR@1% {fm(lk, 'tpr1')} rank-1/{lk.get('homes', 0):.1f} {fm(lk, 'rank1')} AUC "
              f"{lk.get('auc', float('nan')):.3f} | other videos TPR@1% {fm(lx, 'tpr1')}", flush=True)

    report("device only", ok0, [])
    for f in forms:
        report(f"always {f}", okc[f], [(i, f) for i in range(len(qids))])
    # send rule: out-of-fold predicted gains, averaged over repeats
    p0 = np.mean([oof(X, ok0.astype(int), groups, s) for s in range(a.repeats)], 0)
    gain = {f: np.mean([oof(X, okc[f].astype(int), groups, s) for s in range(a.repeats)], 0) - p0 for f in forms}
    for f in forms:
        real = okc[f].astype(float) - ok0
        print(f"  send rule check, {f}: corr(predicted gain, real gain) {np.corrcoef(gain[f], real)[0, 1]:+.3f}; "
              f"real gain where predicted > 0: {real[gain[f] > 0].mean() if (gain[f] > 0).any() else float('nan'):+.3f} "
              f"(n {int((gain[f] > 0).sum())})", flush=True)
    rng = np.random.default_rng(2)
    configs = [(g, lam, None) for g in (False, True) for lam in LAMBDAS] + [(True, 0.0, b) for b in a.budgets]
    for guard, lam, budget in configs:
            ok, sent = ok0.copy(), []
            blocked = flagged = 0
            for i in range(len(qids)):
                best, bg, fl = None, lam, False
                for f in forms:
                    if gain[f][i] <= bg:
                        continue
                    q_ = pos_of[qids[i]]
                    hist = [(pos_of[qids[j]], g) for j, g in sent]
                    if a.guard_scope == "other_video":          # the harm is linking ACROSS sessions
                        hist = [(j, g) for j, g in hist if not (L_.vset[j] & L_.vset[q_])]
                    if guard and hist:
                        if L_.s(f, q_, hist, dev=True) >= L_.tau(f, q_, len(hist), rng):
                            # link budget: a flagged upload may go only while flagged uploads stay <= budget x questions
                            if budget is None or flagged + 1 > budget * (i + 1):
                                blocked += 1
                                continue
                            best, bg, fl = f, gain[f][i], True
                            continue
                    best, bg, fl = f, gain[f][i], False
                if best:
                    sent.append((i, best))
                    ok[i] = okc[best][i]
                    flagged += fl
            name = f"agent lambda {lam:.2f}" + (" + guard" if guard else "") + (f" budget {budget:.2f}" if budget is not None else "")
            # random choice of the same number of uploads per form (accuracy only; 200 draws)
            racc = []
            for r in range(200):
                o = ok0.copy()
                perm = np.random.default_rng(1000 + r).permutation(len(qids))
                k0 = 0
                for f in forms:
                    n = sum(g == f for _, g in sent)
                    o[perm[k0:k0 + n]] = okc[f][perm[k0:k0 + n]]
                    k0 += n
                racc.append(100 * o.mean())
            report(name, ok, sent, {"lambda": lam, "guard": guard, "budget": budget, "flagged_sent": flagged, "blocked": blocked,
                                    "random_same_counts_acc": float(np.mean(racc))})
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)
        print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="results/agent/upload_plan.json")
    ap.add_argument("--vqa", default="data/hdepic/vqa")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--linker", choices=["siglip", "megaloc"], default="siglip", help="provider's linking model")
    ap.add_argument("--device_linker", choices=["siglip", "megaloc"], default="siglip", help="guard's linking model")
    ap.add_argument("--forms", nargs="+", choices=list(FORMS), help="only these upload forms (default: all available)")
    ap.add_argument("--guard_scope", choices=["all", "other_video"], default="all",
                    help="history the guard checks: all earlier uploads, or only those from other videos (sessions)")
    ap.add_argument("--budgets", nargs="*", type=float, default=[0.05, 0.10, 0.20, 0.40],
                    help="link budgets (share of questions whose upload the guard flags but still sends), lambda 0")
    ap.add_argument("--out")
    main(ap.parse_args())
