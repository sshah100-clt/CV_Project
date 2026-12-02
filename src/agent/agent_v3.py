"""Privacy-aware device agent across homes (CPU): the P01 pilot (277 questions) + the 817 plan questions of all 9
HD-EPIC homes (run_plan.sh) = 1,094 questions. Same parts as agent_v2.py, one job each; what changes is the data:

  send rule  P(device correct | x) and P(cloud form f correct | x), logistic, trained LEAVE ONE HOME OUT (the rule for
             home h never saw h). x = what the device has: 3B confidence, margin, entropy, letter mass, question family.
             (Object counts are left out, fixed before seeing these results: on the 277-question pilot they made the
             rule fragile, 47.3 -> 43.7.) Gain of f = P(cloud f correct) - P(device correct).
  guard      per home, in time order: a candidate upload is blocked if its similarity (device's linking model) to the
             home's earlier uploads from OTHER sessions (videos) is above the 1%-false-match threshold estimated on
             reference homes (99th percentile); with a link budget B, flagged uploads may still go while they are
             <= B x questions so far.
  forms      center (centre crop), objfull (objects only, 756 px), qobj (question-guided objects: the classes the
             question names + hands; run_qobj817.sh), each with 7B answers for all questions.
  threshold  comparison rule, fixed in advance from the pilot: send if the 3B's confidence (top letter probability)
             < 0.6; without the guard it sends the centre crop (the pilot's rule); with the guard it sends the first
             form the guard allows in the order center, objfull, qobj (pilot 7B accuracy order), same budgets.
Homes: for home h, the device's reference uploads and the provider's comparison uploads are the other 8 homes' plan
uploads, split by video into two disjoint halves (agent_v2.half), so the device never sees the provider's set.
Provider linking: every sent upload against the home's earlier sent uploads (all / other videos only), vs histories
of the same size and form of the comparison homes; scores pooled over homes -> TPR@1%FPR, AUC, rank-1.
Accuracy: change vs device, 95% bootstrap CI over HOMES, exact McNemar test; also per home.
Everything (features, grids, guard scope) is fixed in advance; nothing is tuned on these results.

    python -m src.agent.agent_v3 [--linker siglip|megaloc] [--out results/agent/agent_v3.json]
"""
import os
import json
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.agent import agent_v2 as V2
from src.linking import link_metrics as LM
from src.linking import upload_link as UL
from src.routing import route_select as RS
from src.linking import linking_engine as LE

PILOT = "data/hdepic/results/qa_{}_f32_pt30_dense_dev.jsonl"
PLAN = "data/hdepic/results/qa_{}_f32_dense_plan817.jsonl"
DEVICE = "Qwen2.5-VL-3B-Instruct_raw"
FORMS = {"objfull": ("Qwen2.5-VL-7B-Instruct_cropobjfull", "objonly"),
         "center": ("Qwen2.5-VL-7B-Instruct_cropcenter", "center"),
         "qobj": ("Qwen2.5-VL-7B-Instruct_cropqobj", "qobj")}
T_CONF = 0.6                                  # threshold rule, chosen on the pilot (47.3%, before these data)
T_ORDER = ("center", "objfull", "qobj")       # pilot 7B accuracy: 46.6, 36.8, 35.4
LAMBDAS = [0.0, 0.05, 0.10, 0.20]
BUDGETS = [0.05, 0.10, 0.20, 0.40]
TRAIL = {"name": None, "rows": []}   # set "name" to a policy name to record its per-question decisions (agent_demo.py)


class HomeLinker(V2.Linker):
    """agent_v2.Linker with reference / comparison homes = all homes except `home`."""

    def __init__(self, ups, F, D, home):
        super().__init__(ups, F, D)
        other = [i for i, u in enumerate(ups) if u["home"] != home]
        self.ref = [i for i in other if V2.half(ups[i]["video"]) == 0]
        self.prov = {}
        for i in other:
            if V2.half(ups[i]["video"]) == 1:
                self.prov.setdefault(ups[i]["home"], []).append(i)

    def scores(self, sent, rng, other_video_only=False, R=3):
        """agent_v2.Linker.provider, but returns the raw scores (pooled over homes by the caller)."""
        pos, neg, r1 = [], [], []
        for k in range(1, len(sent)):
            q, f = sent[k]
            hist = [(i, g) for i, g in sent[:k] if not (other_video_only and self.vset[i] & self.vset[q])]
            if not hist:
                continue
            m = min(len(hist), V2.M_HIST)
            hp = [hist[j] for j in rng.choice(len(hist), m, replace=False)]
            sp = self.s(f, q, hp)
            sn = []
            for h, ix in self.prov.items():
                if len(ix) < m:
                    continue
                for _ in range(R):
                    sn.append((h, self.s(f, q, [(int(i), f) for i in rng.choice(ix, m, replace=False)])))
            if len({h for h, _ in sn}) < 3:
                continue
            pos.append(sp)
            neg += [x for _, x in sn]
            first = {}
            for h, x in sn:
                first.setdefault(h, x)
            r1.append(float(sp > max(first.values())))
        return pos, neg, r1


def pooled(parts):
    pos = np.array([x for p in parts for x in p[0]])
    neg = np.array([x for p in parts for x in p[1]])
    r1 = [x for p in parts for x in p[2]]
    if len(pos) < 2:
        return {"n": int(len(pos))}
    return {"n": int(len(pos)), "n_neg": int(len(neg)), "tpr1": LM.tpr_at(pos, neg, 0.01),
            "tpr01": LM.tpr_at(pos, neg, 0.001), "auc": LM.auc(pos, neg), "rank1": float(np.mean(r1))}


def feats(qids, raw, Q):
    X = []
    for k in qids:
        p = np.array(raw[k]["probs"], float)
        s = np.sort(p)[::-1]
        X.append([s[0], s[0] - s[1], V2.entropy(p), raw[k].get("letter_mass", 1.0)] +
                 [float(Q[k]["prototype"].startswith(f)) for f in V2.FAMILIES])
    return np.array(X, float)


def loho(X, y, homes):
    """Leave-one-home-out probabilities."""
    out = np.zeros(len(y))
    for h in np.unique(homes):
        te, tr = homes == h, homes != h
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

    def load(name):
        d = RS.read(PILOT.format(name))
        p = PLAN.format(a.plan_model.get(name, name) if a.mock_plan else name)
        d2 = RS.read(p)
        pil = {u["id"] for u in ups if u["pilot"]}
        assert set(d) >= pil, f"{name}: pilot answers missing"
        d = {k: v for k, v in d.items() if k in pil}
        assert not (set(d) & set(d2)), f"{name}: pilot and plan answers overlap"
        d.update(d2)
        return d
    raw = load(DEVICE)
    ans = {f: load(n) for f, (n, _) in FORMS.items()}
    qids = [k for k in raw if all(k in ans[f] for f in FORMS) and k in pos_of]
    cloud = getattr(a, "cloud", None)
    ans_eval = ans
    if cloud:   # another cloud model on exactly the same uploads (e.g. a GPT model): only its answers change. Every
        # decision (sends, guard, random draws) stays exactly as in the 7B run; the cloud's answers only score accuracy.
        ans_eval = {f: load(n.replace("Qwen2.5-VL-7B-Instruct", cloud.replace("/", "_"))) for f, (n, _) in FORMS.items()}
        miss = {f: sum(k not in ans_eval[f] for k in qids) for f in FORMS}
        assert not any(miss.values()), f"cloud {cloud}: answers missing for questions the 7B answered {miss}"
        print(f"cloud model {cloud} on the same {len(qids)} questions and uploads", flush=True)
    miss = len(raw) - len(qids)
    homes = np.array([ups[pos_of[k]]["home"] for k in qids])

    def start(k):
        inp = next(iter(Q[k]["inputs"].values()))
        return (inp["id"], LE.secs(inp["start_time"]) if "start_time" in inp else 0.0)
    order = sorted(range(len(qids)), key=lambda i: (homes[i], start(qids[i])))    # per home, in time order
    qids, homes = [qids[i] for i in order], homes[order]
    ok0 = np.array([raw[k]["pred"] == raw[k]["gold"] for k in qids])
    okc = {f: np.array([ans[f][k]["pred"] == ans[f][k]["gold"] for k in qids]) for f in FORMS}           # decisions
    okc_eval = {f: np.array([ans_eval[f][k]["pred"] == ans_eval[f][k]["gold"] for k in qids]) for f in FORMS}  # accuracy
    feats_p = UL.load_forms(ups, a.linker)
    feats_d = feats_p if a.device_linker == a.linker else UL.load_forms(ups, a.device_linker)
    F = {f: UL.drop_empty(feats_p[key], f)[0] for f, (_, key) in FORMS.items()}
    Fd = F if feats_d is feats_p else {f: UL.drop_empty(feats_d[key], f)[0] for f, (_, key) in FORMS.items()}
    HL = {h: HomeLinker(ups, F, Fd, h) for h in np.unique(homes)}
    print(f"{len(qids)} questions ({miss} without all answers left out), homes "
          + ", ".join(f"{h} {int((homes == h).sum())}" for h in np.unique(homes))
          + f"; device {100 * ok0.mean():.1f}, " + ", ".join(f"cloud {f} {100 * okc_eval[f].mean():.1f}" for f in FORMS)
          + f"; provider linking model {a.linker}, guard's {a.device_linker}", flush=True)

    hs = np.unique(homes)

    def acc_stats(ok):
        d = ok.astype(float) - ok0
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            pick = rng.choice(hs, len(hs))
            ix = np.concatenate([np.where(homes == h)[0] for h in pick])
            bs.append(100 * d[ix].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return float(100 * ok.mean()), float(lo), float(hi), RS.mcnemar(ok, ok0)

    res = []

    def report(name, ok, sent, extra=None):
        a_, lo, hi, p = acc_stats(ok)
        rng = np.random.default_rng(1)
        by_home = {}
        for i, f in sent:
            by_home.setdefault(homes[i], []).append((pos_of[qids[i]], f))
        lk = pooled([HL[h].scores(s, rng) for h, s in by_home.items()])
        lx = pooled([HL[h].scores(s, rng, other_video_only=True) for h, s in by_home.items()])
        per = {f: sum(g == f for _, g in sent) for f in FORMS}
        ph = {h: round(float(100 * (ok[homes == h].mean() - ok0[homes == h].mean())), 1) for h in hs}
        row = {"policy": name, "acc": a_, "delta_ci": [lo, hi], "mcnemar_p": p, "sent": len(sent), "per_form": per,
               "link": lk, "link_other_video": lx, "delta_per_home": ph, **(extra or {})}
        res.append(row)
        fm = lambda d, k: f"{100 * d[k]:5.1f}" if k in d else "  -  "
        print(f"  {name:34s} acc {a_:5.1f} ({a_ - 100 * ok0.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}] p={p:.3f})  sent {len(sent):4d} "
              f"{per} | linked TPR@1% {fm(lk, 'tpr1')} AUC {lk.get('auc', float('nan')):.3f} | other sessions "
              f"TPR@1% {fm(lx, 'tpr1')} rank-1 {fm(lx, 'rank1')}", flush=True)

    report("device only", ok0, [])
    for f in FORMS:
        report(f"always {f}", okc_eval[f], [(i, f) for i in range(len(qids))])
    X = feats(qids, raw, Q)
    p0 = loho(X, ok0.astype(int), homes)
    gain = {f: loho(X, okc[f].astype(int), homes) - p0 for f in FORMS}
    for f in FORMS:
        real = okc[f].astype(float) - ok0
        print(f"  send rule check, {f}: corr(predicted gain, real gain) {np.corrcoef(gain[f], real)[0, 1]:+.3f}; real gain "
              f"where predicted > 0: {real[gain[f] > 0].mean() if (gain[f] > 0).any() else float('nan'):+.3f} "
              f"(n {int((gain[f] > 0).sum())})", flush=True)
    rng = np.random.default_rng(2)

    def policy(gain, guard, lam, budget, name, extra=None):
        """Per home in time order: among the forms the guard allows, send the one with the largest gain if > lam."""
        ok, sent, blocked = ok0.copy(), [], 0
        seen, nfl = {}, {}                          # per home: questions so far, flagged uploads sent (budget)
        for i in range(len(qids)):
            h = homes[i]
            seen[h] = seen.get(h, 0) + 1
            best, bg, fl = None, lam, False
            steps = []
            q_ = pos_of[qids[i]]
            hist = [(pos_of[qids[j]], g) for j, g in sent if homes[j] == h]
            hist = [(j, g) for j, g in hist if not (HL[h].vset[j] & HL[h].vset[q_])]      # other sessions only
            for f in gain:
                if gain[f][i] <= bg:
                    continue
                if guard and hist:
                    sc = HL[h].s(f, q_, hist, dev=True)          # same calls in the same order as before
                    th = HL[h].tau(f, q_, len(hist), rng)
                    steps.append({"form": f, "score": sc, "tau": th, "n_hist": len(hist)})
                    if sc >= th:
                        if budget is None or nfl.get(h, 0) + 1 > budget * seen[h]:
                            blocked += 1
                            steps[-1]["outcome"] = "blocked"
                            continue
                        best, bg, fl = f, gain[f][i], True
                        steps[-1]["outcome"] = "flagged, sent within budget"
                        continue
                    steps[-1]["outcome"] = "passed"
                else:
                    steps.append({"form": f, "n_hist": len(hist) if guard else None, "outcome": "no check" if guard else "no guard"})
                best, bg, fl = f, gain[f][i], False
            if best:
                sent.append((i, best))
                ok[i] = okc_eval[best][i]
                nfl[h] = nfl.get(h, 0) + fl
            if name == TRAIL["name"]:
                TRAIL["rows"].append({"qid": qids[i], "home": str(h), "steps": steps, "sent": best})
        flagged = sum(nfl.values())
        racc = []
        for r in range(200):
            o = ok0.copy()
            perm = np.random.default_rng(1000 + r).permutation(len(qids))
            k0 = 0
            for f in FORMS:
                n = sum(g == f for _, g in sent)
                o[perm[k0:k0 + n]] = okc_eval[f][perm[k0:k0 + n]]
                k0 += n
            racc.append(100 * o.mean())
        report(name, ok, sent, {"lambda": lam, "guard": guard, "budget": budget, "blocked": blocked,
                                "flagged_sent": flagged, "random_same_counts_acc": float(np.mean(racc)), **(extra or {})})
        print(f"    random questions, same counts: acc {np.mean(racc):.1f}", flush=True)

    configs = [(g, lam, None) for g in (False, True) for lam in LAMBDAS] + [(True, 0.0, b) for b in BUDGETS]
    for guard, lam, budget in configs:
        name = f"agent lambda {lam:.2f}" + (" + guard" if guard else "") + (f" budget {budget:.2f}" if budget is not None else "")
        policy(gain, guard, lam, budget, name, {"rule": "learned"})
    # comparison: fixed confidence threshold (no learning); pseudo-gains encode the fixed form order
    conf = np.array([max(raw[k]["probs"]) for k in qids])
    low = conf < T_CONF
    print(f"  threshold rule: 3B confidence < {T_CONF} for {int(low.sum())} of {len(qids)} questions", flush=True)
    tg = {f: np.where(low, float(len(T_ORDER) - n), -1.0) for n, f in enumerate(T_ORDER)}
    policy({"center": tg["center"]}, False, 0.0, None, f"threshold {T_CONF:.2f} -> center", {"rule": "threshold"})
    for budget in [None] + BUDGETS:
        policy(tg, True, 0.0, budget, f"threshold {T_CONF:.2f} + guard" + (f" budget {budget:.2f}" if budget is not None else ""),
               {"rule": "threshold"})
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)
        print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="results/agent/upload_plan.json")
    ap.add_argument("--vqa", default="data/hdepic/vqa")
    ap.add_argument("--linker", choices=["siglip", "megaloc"], default="siglip", help="provider's linking model")
    ap.add_argument("--device_linker", choices=["siglip", "megaloc"], default="siglip", help="guard's linking model")
    ap.add_argument("--mock_plan", action="store_true", help="plumbing test: read the plan817 answers of the mock run")
    ap.add_argument("--cloud", default=None, help="cloud model answer files to use instead of the 7B's (same uploads)")
    ap.add_argument("--out")
    a = ap.parse_args()
    a.plan_model = {DEVICE: "mock_raw", FORMS["objfull"][0]: "mock_cropobjfull", FORMS["center"][0]: "mock_cropcenter",
                    FORMS["qobj"][0]: "mock_cropqobj"}
    main(a)
