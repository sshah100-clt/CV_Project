"""Does a TRAINED linking model link objects-only uploads (room greyed) better than nearest neighbour?

A provider that wants to link uploads can learn what makes homes differ from public labelled homes. We train the
projection head of train_linker.py (supervised contrastive loss on household labels, frozen SigLIP features) on the
public Charades homes that have objects-only images (60 homes, made on the server with labels.py: OWLv2, the same keep
rule as the HD-EPIC uploads), on TRAIN homes only, and test on held-out homes. The same is done for the face-blurred
full frames of exactly the same frames, so the two forms are compared on identical frames, homes and episodes.
  1. Charades, held-out homes: cross-video K-way episodes of link_eval.py (K = 4, m = 1, 2, 4, 8 earlier uploads),
     untrained nearest neighbour vs trained head; 3 random splits of the homes (60% train, 40% test).
  2. HD-EPIC (transfer): the head trained on all 60 Charades homes is applied to HD-EPIC features; cross-day K-way
     linking over the 9 HD-EPIC homes (hdepic.link_eval), nearest neighbour vs trained head.

    python -m src.linking.trained_link_objonly [--selftest]
Inputs: data/charades_link/{frames.json, emb_siglip_blur.npy, server_/emb_siglip_objonly_bank.npz,
        server_/emb_siglip_objonly_bank_rows.json (src/charades_bank_rows.py on the server)},
        data/hdepic/emb_siglip_{blur,objonly}_s2.npz.
"""
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from src.linking import link_eval
from src.linking import train_linker as T
from src.data import hdepic as H

C = "data/charades_link"
MS = link_eval.MS


def charades_inputs(selftest):
    frames = json.load(open(f"{C}/frames.json"))
    blur = np.load(f"{C}/emb_siglip_blur.npy").astype(np.float32)
    if selftest:   # plumbing only: 60 homes, the blurred features stand in for objects-only
        subs = sorted({f["subject"] for f in frames})[:60]
        idx = [i for i, f in enumerate(frames) if f["subject"] in set(subs)]
        print("SELFTEST: objects-only features replaced by the blurred ones; numbers are not results", flush=True)
        return [frames[i] for i in idx], blur[idx], blur[idx].copy()
    z = np.load(f"{C}/server_/emb_siglip_objonly_bank.npz")
    rows = json.load(open(f"{C}/server_/emb_siglip_objonly_bank_rows.json"))
    where = {(f["video"], f["k"]): i for i, f in enumerate(frames)}
    assert len(rows) == len(z["subject"]), "rows and bank differ in length"
    idx = [where[(r["video"], r["k"])] for r in rows]
    assert all(frames[i]["subject"] == s for i, s in zip(idx, z["subject"].astype(str))), "subject order differs"
    assert len(set(idx)) == len(idx), "a frame appears twice"
    obj = z["e"].astype(np.float32)
    return [frames[i] for i in idx], blur[idx], obj / np.linalg.norm(obj, axis=1, keepdims=True)


def head_of(E, fr, subjects, seed):
    sid = {s: i for i, s in enumerate(sorted(subjects))}
    tr = [i for i, f in enumerate(fr) if f["subject"] in subjects and not f["private"]]
    h = T.train_head(E[tr], np.array([sid[fr[i]["subject"]] for i in tr]), seed=seed)
    return lambda X: F.normalize(h(torch.tensor(X)), dim=-1).detach().numpy()


def main(a):
    fr, Eb, Eo = charades_inputs(a.selftest)
    subs = sorted({f["subject"] for f in fr})
    print(f"Charades homes with objects-only frames: {len(subs)}, frames {len(fr)} "
          f"(private excluded in episodes: {sum(f['private'] for f in fr)})", flush=True)
    out = {"charades": [], "hdepic": {}}
    for seed in range(a.splits):
        train_s, test_s = T.split_subjects(fr, seed=seed)
        test_fr = [dict(f, private=f["private"] or f["subject"] not in test_s) for f in fr]
        for name, E in (("blurred frames", Eb), ("objects only", Eo)):
            print(f"== split {seed}, {name}: {len(train_s)} train homes, {len(test_s)} test homes", flush=True)
            print("   nearest neighbour:", flush=True)
            nn_ = link_eval.run(E, test_fr, seed=seed)
            print("   trained head:", flush=True)
            tr_ = link_eval.run(head_of(E, fr, train_s, seed)(E), test_fr, seed=seed)
            out["charades"].append({"split": seed, "form": name, "nn": nn_, "trained": tr_})
    print("\nCharades, held-out homes, cross-video (K = 4, chance 0.25), mean over splits:")
    for name in ("blurred frames", "objects only"):
        for kind in ("nn", "trained"):
            r = [x[kind] for x in out["charades"] if x["form"] == name]
            print(f"  {name:15s} {kind:8s} " + "  ".join(f"m={m}: {np.mean([x[m][0] for x in r]):.3f}" for m in MS))

    # HD-EPIC transfer: head trained on all Charades homes, applied to the HD-EPIC uploads
    for name, E, key in (("blurred frames", Eb, "blur"), ("objects only", Eo, "objonly")):
        z = np.load(f"data/hdepic/emb_siglip_{key}_s2.npz")
        X = z["e"].astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        vid = z["vid"].astype(str)
        homes, days = np.array([H.home_of(v) for v in vid]), np.array([H.day_of(v) for v in vid])
        f = head_of(E, fr, set(subs), 0)
        out["hdepic"][name] = {
            "nn": H.link_eval(X, homes, days, 4, a.episodes, (1, 2, 4, 8), f"HD-EPIC {name}, nearest neighbour"),
            "trained": H.link_eval(f(X), homes, days, 4, a.episodes, (1, 2, 4, 8), f"HD-EPIC {name}, Charades-trained head")}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=float)
        print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--out")
    main(ap.parse_args())
