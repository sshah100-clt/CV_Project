"""Device agent on the HD-EPIC P01 pilot, replayed from saved answers and saved agent decisions (CPU, minutes).

    python -m src.agent.agent_replay [--zoom cropcenter] [--cloud cropobjfull] [--out results/agent/agent_replay.json]

Roles (each a separate model; all answers and decisions are saved real outputs):
    looker  the 3B looks again at a zoomed input on the device (--zoom: cropguided = box chosen by the 3B,
            cropcenter, or cropfull = whole frames at 756 px); nothing leaves the home
    cloud   the 7B; every call is one upload. --cloud cropobjfull: objects only at 756 px, room greyed (what the agent
            is told it sends); cropcenter: centre crops (the most accurate cloud form in the pilot, not privacy-aware)
    budget  a cap on the number of uploads from the home (linking grows with every upload a home sends)
Policies:
    device        3B on raw frames answers everything
    zoom          3B on the zoomed input answers everything
    cascade       fixed rule: 3B raw; if confidence < t1, look again (zoom); if the final confidence < t2, send
                  (at most `cap` of the questions). t1, t2 tuned on training videos, scored on held-out videos
                  (5 folds by video, 10 repeats). cap 0% = the device-only cascade.
    3B agent      the 3B chooses each step itself (agent_run.py decide): answer / look again / send, told how many
                  uploads the home has left (many: more than half of the cap left; few; none: send not offered).
                  The decisions are replayed in time order under the cap. Nothing is tuned: every question is a test question.
    random agent  the same numbers of zoomed answers and uploads as the 3B agent, on randomly chosen questions
                  (200 draws): shows whether the 3B's choices are better than chance
    cloud-conf    reference: 3B raw; if its confidence < c, the cloud answers (route_select.py `conf`)
Accuracy change vs device: 95% bootstrap CI over videos and exact McNemar test (repeat 0 / the agent run).
Linking of the uploads: K = 4 (chance 25), SigLIP features of what is sent, against all earlier uploads and against
earlier uploads from other videos only; random sending of the same number for reference. For cropobjfull the features
are those of the 448-px objects-only frames (same masks; SigLIP resizes every image to 224 px anyway).
"""
import os
import json
import glob
import types
import argparse

import numpy as np

from src.linking import linking_engine as P
from src.routing import route_select as RS

GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]   # confidence thresholds (send / zoom when conf < t)
CAPS = [0.10, 0.25, 0.50, 1.00]
CLOUD = {"cropobjfull": ("Qwen2.5-VL-7B-Instruct_cropobjfull", RS.EMB["objonly"]),
         "cropcenter": ("Qwen2.5-VL-7B-Instruct_cropcenter", RS.EMB["crop"])}
DECIDE = "data/hdepic/results/decide_{}_f32_pt30_dense_dev*.jsonl"


def folds(groups, seed, k=5):
    vids = np.unique(groups)
    order = np.random.default_rng(seed).permutation(vids)
    fold_of = {v: i % k for i, v in enumerate(order)}
    return np.array([fold_of[g] for g in groups])


def agent_answers(t1, c0, ok0, cz, okz):
    """Local agent with zoom threshold t1: (correct, final confidence, zoomed)."""
    zoom = c0 < t1
    return np.where(zoom, okz, ok0), np.where(zoom, cz, c0), zoom


def fit(policy, tr, d, cap=1.0):
    """Tune thresholds on training questions tr (max training accuracy; ties -> fewer zooms, then fewer uploads)."""
    best = None
    for t1 in (GRID if policy == "cascade" else [0.0]):
        ok, cf, zm = agent_answers(t1, d["c0"][tr], d["ok0"][tr], d["cz"][tr], d["okz"][tr])
        for t2 in ([0.0] + GRID if policy in ("cascade", "cloud-conf") else [0.0]):   # 0.0 = send nothing
            if policy == "cloud-conf":
                ok, cf, zm = d["ok0"][tr], d["c0"][tr], np.zeros(len(tr), bool)
            send = cf < t2
            if send.mean() > cap + 1e-9:
                continue
            acc = np.where(send, d["okc"][tr], ok).mean()
            key = (round(float(acc), 9), -int(zm.sum()), -int(send.sum()))
            if best is None or key > best[0]:
                best = (key, t1, t2)
    return best[1], best[2]


def apply(policy, ix, d, t1, t2):
    """(correct, sent, zoomed) for questions ix."""
    n = len(ix)
    if policy == "device":
        return d["ok0"][ix], np.zeros(n, bool), np.zeros(n, bool)
    if policy == "zoom":
        return d["okz"][ix], np.zeros(n, bool), np.ones(n, bool)
    if policy == "cloud-conf":
        send = d["c0"][ix] < t2
        return np.where(send, d["okc"][ix], d["ok0"][ix]), send, np.zeros(n, bool)
    ok, cf, zm = agent_answers(t1, d["c0"][ix], d["ok0"][ix], d["cz"][ix], d["okz"][ix])
    send = cf < t2
    return np.where(send, d["okc"][ix], ok), send, zm


def heldout(policy, d, groups, seed, cap=1.0):
    f = folds(groups, seed)
    ok, send, zoom = (np.zeros(len(groups), bool) for _ in range(3))
    for j in range(5):
        te, tr = np.where(f == j)[0], np.where(f != j)[0]
        t1, t2 = fit(policy, tr, d, cap) if policy not in ("device", "zoom") else (0.0, 0.0)
        ok[te], send[te], zoom[te] = apply(policy, te, d, t1, t2)
    return ok, send, zoom


def read_decisions(name, qids):
    rows = {}
    for p in sorted(glob.glob(DECIDE.format(name))):
        for k, r in RS.read(p).items():
            assert k not in rows, f"{k} in two decide files"
            rows[k] = r
    if not rows:
        return None
    missing = [q for q in qids if q not in rows]
    assert not missing, f"decide_{name}: {len(missing)} questions missing"
    return rows


def led(dec, qids, zform, d, cap):
    """The 3B's own choices in time order under an upload cap: (correct, sent, zoomed)."""
    n = len(qids)
    limit = n if cap >= 1.0 else int(round(cap * n))
    left = limit
    ok, sent, zoomed = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)

    def state():
        if cap >= 1.0:
            return "many"
        return "none" if left <= 0 else ("many" if left > limit / 2 else "few")
    for i, q in enumerate(qids):
        s = state()
        a1 = int(np.argmax(dec[q]["step1"][s]))           # 0 answer, 1 look again, 2 send
        if a1 == 2:
            sent[i], ok[i], left = True, d["okc"][i], left - 1
        elif a1 == 1:
            zoomed[i] = True
            if s == "none" or int(np.argmax(dec[q]["step2"][zform][s])) == 0:
                ok[i] = d["okz"][i]
            else:
                sent[i], ok[i], left = True, d["okc"][i], left - 1
        else:
            ok[i] = d["ok0"][i]
    assert sent.sum() <= limit
    return ok, sent, zoomed


def main(a):
    cloud_name, cloud_emb = CLOUD[a.cloud]
    base = types.SimpleNamespace(emb=RS.EMB["frames"], vqa=a.vqa, results="data/hdepic/results", bank=a.bank,
                                 send_emb=None, home="P01", cloud="7b", K=4, R=a.R, cmp_n=400, crowd_min=90,
                                 bank_meta="data/charades_link/frames.json", bank_homes=200, bank_min=20)
    eng = P.Engine(base)
    z = np.load(cloud_emb, allow_pickle=True)                          # what the cloud receives
    assert (z["vid"].astype(str) == eng.vid).all(), "upload features: frame order differs"   # as route_select.py
    assert "t" not in z.files or (z["t"].astype(int) == eng.t).all(), "upload features: frame times differ"
    e = z["e"].astype(np.float32)
    eng.E = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
    qids = [x[2] for x in eng.ev]                                      # time order
    groups = np.array([x[0] for x in eng.ev])
    frames = [P.spread(x[3], eng.n_frames[x[2]]) for x in eng.ev]

    def load(name):
        r = RS.read(RS.R_.format(name))
        missing = [q for q in qids if q not in r]
        assert not missing, f"{name}: {len(missing)} questions missing"
        return (np.array([max(r[q]["probs"]) for q in qids]), np.array([r[q]["pred"] == r[q]["gold"] for q in qids]))
    c0, ok0 = load("Qwen2.5-VL-3B-Instruct_raw")
    cz, okz = load(f"{a.zoom_model}_{a.zoom}")
    _, okc = load(cloud_name)
    d = dict(c0=c0, ok0=ok0, cz=cz, okz=okz, okc=okc)
    print(f"P01: {len(qids)} questions, {len(set(groups))} videos. Accuracy: 3B raw {100 * ok0.mean():.1f}, "
          f"{a.zoom_model} {a.zoom} {100 * okz.mean():.1f}, cloud {cloud_name} {100 * okc.mean():.1f}", flush=True)
    if a.zoom_model != "Qwen2.5-VL-3B-Instruct" or a.cloud_model_note:
        print(f"NOTE: stand-in inputs ({a.zoom_model} as looker{', ' + a.cloud_model_note if a.cloud_model_note else ''}): "
              "a pipeline test, not a result", flush=True)
    dec = read_decisions(a.decide_name, qids)
    if dec is None:
        print(f"no decide_{a.decide_name} files: the 3B agent rows are skipped", flush=True)

    vids = np.unique(groups)

    def ci(ok_r):
        diff = ok_r.astype(float) - ok0
        rng = np.random.default_rng(0)
        bs = [100 * diff[np.concatenate([np.where(groups == v)[0] for v in rng.choice(vids, len(vids))])].mean()
              for _ in range(2000)]
        return np.percentile(bs, [2.5, 97.5])

    def linking(send):
        if send.sum() < 2:
            return float("nan"), 0, float("nan"), 0, float("nan")
        (lk, nl), (lx, nx) = RS.link_of(eng, send, frames, groups, a.R, a.seeds)
        rx = []
        for r in range(a.rand):
            rs = np.zeros(len(qids), bool)
            rs[np.random.default_rng(100 + r).choice(len(qids), int(send.sum()), replace=False)] = True
            rx.append(RS.link_of(eng, rs, frames, groups, a.R, 1)[1][0])
        return lk, nl, lx, nx, float(np.nanmean(rx))

    res = []

    def report(name, policy, cap, accs, ok_r, send_r, zoom_r, sent_mean, zoomed_mean, extra=None):
        lo, hi = ci(ok_r)
        p = RS.mcnemar(ok_r, ok0)
        lk, nl, lx, nx, rand_x = linking(send_r)
        row = {"policy": policy, "cap": cap, "zoom_form": f"{a.zoom_model}_{a.zoom}", "cloud": cloud_name,
               "acc": float(np.mean(accs)), "acc_sd": float(np.std(accs)), "delta": float(np.mean(accs) - 100 * ok0.mean()),
               "delta_ci": [float(lo), float(hi)], "mcnemar_p": p, "sent_mean": float(sent_mean),
               "zoomed_mean": float(zoomed_mean), "link": lk, "n_link": nl, "link_xv": lx, "n_link_xv": nx,
               "rand_link_xv": rand_x, **(extra or {})}
        res.append(row)
        print(f"  {name:26s} acc {row['acc']:5.1f} (sd {row['acc_sd']:.1f})  change {row['delta']:+5.1f} "
              f"[{lo:+.1f}, {hi:+.1f}] p={p:.3f}  zoomed {zoomed_mean:5.1f}  uploads {sent_mean:5.1f}  "
              f"linked {lk:5.1f}  other videos {lx:5.1f} (random {rand_x:5.1f})"
              + (f"  random agent acc {extra['random_agent_acc']:.1f}" if extra and "random_agent_acc" in extra else ""),
              flush=True)

    runs = [("device", 1.0), ("zoom", 1.0), ("cascade", 0.0)] + [("cascade", c) for c in CAPS] + \
           [("cloud-conf", c) for c in CAPS]
    for policy, cap in runs:
        reps = [heldout(policy, d, groups, s, cap) for s in range(a.repeats)]
        name = policy + (f" (cap {int(100 * cap)}%)" if policy in ("cascade", "cloud-conf") else "")
        report(name, policy, cap, [100 * r[0].mean() for r in reps], *reps[0],
               np.mean([r[1].sum() for r in reps]), np.mean([r[2].sum() for r in reps]))
    if dec is not None:
        for cap in [0.0] + CAPS:
            ok_r, send_r, zoom_r = led(dec, qids, a.zoom.replace("crop", ""), d, cap)
            # random agent: the same numbers of uploads and of zoomed answers, on random questions
            n_send, n_zans = int(send_r.sum()), int((zoom_r & ~send_r).sum())
            racc = []
            for r in range(200):
                perm = np.random.default_rng(1000 + r).permutation(len(qids))
                s_ix, z_ix = perm[:n_send], perm[n_send:n_send + n_zans]
                o = ok0.copy()
                o[z_ix], o[s_ix] = okz[z_ix], okc[s_ix]
                racc.append(100 * o.mean())
            report(f"3B agent (cap {int(100 * cap)}%)", "3B agent", cap, [100 * ok_r.mean()], ok_r, send_r, zoom_r,
                   send_r.sum(), zoom_r.sum(),
                   {"random_agent_acc": float(np.mean(racc)), "random_agent_acc_p95": float(np.percentile(racc, 95)),
                    "random_agent_p": float(np.mean(np.array(racc) >= 100 * ok_r.mean()))})
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zoom", default="cropcenter", choices=["cropguided", "cropcenter", "cropfull"])
    ap.add_argument("--zoom_model", default="Qwen2.5-VL-3B-Instruct")   # another model only to test the pipeline
    ap.add_argument("--cloud", default="cropobjfull", choices=sorted(CLOUD))
    ap.add_argument("--decide_name", default="Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--cloud_model_note", default="")                   # test runs: say which inputs are stand-ins
    ap.add_argument("--vqa", default="data/hdepic/vqa")
    ap.add_argument("--bank", default="data/charades_link/emb_siglip_blur.npy")
    ap.add_argument("--R", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rand", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--out")
    main(ap.parse_args())
