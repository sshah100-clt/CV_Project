"""link_metrics.py (CV over households, here 3 folds of 20 test homes, gallery rank-1 over all test households,
K = 4 / 16, pairwise AUC and TPR at 1% / 0.1% FPR) on the 60 public Charades homes that have objects-only images. Same
frames, same folds and same query draws for every upload form, so forms are compared on identical episodes.

Forms: blur60 (face-blurred frames), objonly60 (objects only), objjit_{mild,strong}60 (objects only + colour change,
agent_run2.py), and the standard defences of agent_run3.py: down96_60 / down32_60 (low resolution), objblur60
(background blurred, objects sharp). A form is used when its features exist (data/charades_link/server_/).
Linking models (--linker):
  siglip   trained head on SigLIP features (the head is trained on the SAME form in the training homes, so the
           provider knows the defence)
  megaloc  MegaLoc place recognition features (agent_run3.py), nearest neighbour (as the model is meant to be used)
           AND with a trained head on top
    python -m src.linking.link_metrics_objonly [--linker siglip|megaloc]
        -> results/linking/link_metrics_objonly60_<linker>.json
"""
import os
import json
import random
import argparse

import numpy as np

from src.linking import link_metrics as LM
from src.linking import trained_link_objonly as TO

OUT = LM.OUT
SRV = f"{OUT}/server_"
NEW = ("objjit_mild", "objjit_strong", "down96", "down32", "objblur")


def bank(p, fr):
    """Unit-length features of a bank file, checked against the bank row order."""
    z = np.load(p)
    assert [(v, int(k)) for v, k in zip(z["video"].astype(str), z["k"])] == [(f["video"], f["k"]) for f in fr], \
        f"{p}: rows differ from the objects-only bank rows"
    e = z["e"].astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main(a):
    frames = json.load(open(f"{OUT}/frames.json"))
    fr, Eb, Eo = TO.charades_inputs(False)                       # checked row list (count, subjects, features)
    where = {(f["video"], f["k"]): i for i, f in enumerate(frames)}
    idx = np.array([where[(f["video"], f["k"])] for f in fr])
    keep = np.zeros(len(frames), bool)
    keep[idx] = True
    full = [dict(f, private=f["private"] or not keep[i]) for i, f in enumerate(frames)]   # other frames never used
    subs = sorted({f["subject"] for f in fr})
    random.Random(0).shuffle(subs)
    print(f"{len(subs)} homes, {int(keep.sum())} frames ({sum(not f['private'] for f in full)} non-private); "
          f"linking model {a.linker}", flush=True)
    variants = []
    if a.linker == "siglip":
        variants += [("blur60", Eb), ("objonly60", Eo)]
        names = NEW
    else:
        names = ("blur", "objonly") + NEW
    for st in names:
        p = f"{SRV}/emb_{a.linker}_{st}_bank.npz"
        if not os.path.exists(p):
            print(f"no {p}: {st} skipped", flush=True)
            continue
        variants.append((f"{st}60", bank(p, fr)))
    modes = [True] if a.linker == "siglip" else [False, True]       # head_: trained head / nearest neighbour
    res = {}
    for name, E in variants:
        A = np.zeros((len(frames), E.shape[1]), np.float32)
        A[idx] = E                                                # rows of the other homes stay zero and private
        for head_ in modes:
            key = name + ("" if head_ else " NN")
            print(f"== {a.linker} {key}", flush=True)
            res[key] = LM.run_variant(name, full, subs, folds=3, bb=a.linker, A=A, head_=head_)   # 3 folds: 20 test homes
    os.makedirs("results/linking", exist_ok=True)
    out = f"results/linking/link_metrics_objonly60_{a.linker}.json"
    json.dump({v: {str(m): r for m, r in d.items()} for v, d in res.items()}, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--linker", choices=["siglip", "megaloc"], default="siglip")
    main(ap.parse_args())
