"""Finder: where in a long video should the device look? SigLIP question-to-frame search, compared with the 3B
planner on the same questions (CPU, minutes).

    python -m src.agent.finder [--plan data/hdepic/results/plan_Qwen2.5-VL-3B-Instruct_pt300_dev.jsonl]

Questions: the planner's questions (P01 dev, answer is a time, one video). For each, the text query is the action
named in the question ("When did the action <hit spatula> happen ...?" -> "a photo of hit spatula"; otherwise the
question without time tags). It is compared with the SigLIP features of the video's frames (every 2nd second,
face-blurred, already computed) inside the question's time span. The query wording is fixed in advance and is not
tuned on these questions.

Windows are placed greedily: a window is centred on the most similar frame not yet covered, then the next.
    same budget   the same number and lengths of windows as the 3B chose for that question
    fixed budget  1 window of 30 s, and 3 windows of 30 s, for every question
Scored as in the planner test: does a window contain the correct time? Random windows of the same lengths give
chance. 95% CI by bootstrap over videos.
"""
import re
import json
import argparse

import numpy as np

from src.data import hdepic as H
from src.qa.hdepic_pilot import hits

MODEL = "google/siglip-base-patch16-224"  # the model behind emb_siglip_*.npz


def query_text(q):
    m = re.search(r"<([^<>]+)>", re.sub(H.TIME, "", q["question"]))
    return f"a photo of {m.group(1).strip()}" if m else re.sub(H.TIME, "", q["question"]).strip()


def text_features(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    with torch.no_grad():
        x = tok(texts, padding="max_length", truncation=True, return_tensors="pt")  # SigLIP was trained with max_length padding
        e = model.get_text_features(**x)
    return torch.nn.functional.normalize(e.float(), dim=-1).numpy()


def place(times, sims, lengths, a, b):
    """Greedy windows: centre each on the most similar frame not inside an earlier window."""
    out, free = [], np.ones(len(times), bool)
    for L in lengths:
        if not free.any():
            break
        i = int(np.argmax(np.where(free, sims, -np.inf)))
        c = times[i]
        t0, t1 = max(a, c - L / 2), min(b, c + L / 2)
        out.append((t0, t1))
        free &= ~((times >= t0) & (times <= t1))
    return out


def p_random(lengths, a, b, gold, rng, n=2000):
    if not lengths:
        return 0.0
    return float(np.mean([hits([(t0, t0 + L) for L in lengths for t0 in [rng.uniform(a, max(a, b - L))]], gold)
                          for _ in range(n)]))


def main(a):
    rows = [json.loads(l) for l in open(a.plan) if l.strip()]
    qs = {q["id"]: q for q in H.questions(f"{a.data}/hdepic")}
    z = np.load(a.emb)
    vid, t, E = z["vid"], z["t"].astype(float), z["e"]
    texts = [query_text(qs[r["id"]]) for r in rows]
    T = text_features(texts)
    rng = np.random.default_rng(0)
    out, skipped = [], 0
    for r, txt, tq in zip(rows, texts, T):
        (s0, s1), gold = r["span"], [tuple(g) for g in r["gold"]]
        sel = (vid == r["video"]) & (t >= s0) & (t <= s1)
        if sel.sum() == 0:
            skipped += 1
            continue
        times, sims = t[sel], E[sel] @ tq
        same = [w1 - w0 for w0, w1 in r["windows"]]
        res = {"id": r["id"], "video": r["video"], "query": txt, "planner_hit": bool(r["hit"]),
               "planner_random": r["p_random"], "frames": int(sel.sum())}
        for name, lengths in (("same", same), ("1x30", [30.0]), ("3x30", [30.0] * 3)):
            w = place(times, sims, lengths, s0, s1)
            res[name] = {"hit": bool(w) and hits(w, gold),
                         "random": r["p_random"] if name == "same" else p_random(lengths, s0, s1, gold, rng)}
        out.append(res)
    v = [x["video"] for x in out]
    print(f"{len(out)} questions from {len(set(v))} videos ({skipped} skipped: no frame features in the span)")
    print(f"example queries: {texts[:3]}")

    def line(label, h, rnd):
        m, lo, hi = H.cluster_ci(np.array(h, float) - np.array(rnd), v)
        print(f"  {label:34s} hit {100 * np.mean(h):5.1f}  random {100 * np.mean(rnd):5.1f}  "
              f"difference {100 * m:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    print("windows contain the correct time (95% CI over videos):")
    line("3B planner (16 overview frames)", [x["planner_hit"] for x in out], [x["planner_random"] for x in out])
    line("SigLIP finder, same budget as 3B", [x["same"]["hit"] for x in out], [x["same"]["random"] for x in out])
    line("SigLIP finder, 1 window of 30 s", [x["1x30"]["hit"] for x in out], [x["1x30"]["random"] for x in out])
    line("SigLIP finder, 3 windows of 30 s", [x["3x30"]["hit"] for x in out], [x["3x30"]["random"] for x in out])
    m, lo, hi = H.cluster_ci(np.array([x["same"]["hit"] for x in out], float) - np.array([x["planner_hit"] for x in out], float), v)
    print(f"  finder - 3B planner, same budget: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--plan", default="data/hdepic/results/plan_Qwen2.5-VL-3B-Instruct_pt300_dev.jsonl")
    ap.add_argument("--emb", default="data/hdepic/emb_siglip_blur_s2.npz")
    ap.add_argument("--out")
    main(ap.parse_args())
