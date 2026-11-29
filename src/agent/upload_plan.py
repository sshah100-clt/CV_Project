"""Upload plan for the privacy-aware agent (Mac, CPU, seconds). The single source of truth for WHICH frames make up
each upload and WHICH objects a question needs; the server script (gpu_package/src/agent_run2.py) only renders pixels.

Uploads (for linking): every question becomes one upload of 8 frames spread over its window on the 2-second frame grid
(linking_engine.windows / spread, as all earlier linking runs). Included: the 277 P01 pilot questions, plus up to 300
other questions per HD-EPIC home (seed 0), so that linking can be measured between real uploads of all 9 homes.
Objects a question needs (question-guided upload): the question text (time and box tags removed) and its options are
matched to the detector's object classes (EPIC-KITCHENS-100 nouns) that the objects-only mask can keep (not room parts
or fixed appliances). Match terms: the class name, its plural, and its one-word synonyms from the EPIC list, minus a
stoplist of verbs, generic words and wrong synonyms (checked by hand on the 320 most frequent matches over all 26,550
HD-EPIC questions, 2026-11-29). Hands are always kept. A question with no match keeps all objects (flag fallback_all).

    python -m src.agent.upload_plan [--out results/agent/upload_plan.json] [--audit 30]
"""
import os
import re
import csv
import json
import random
import hashlib
import argparse
from collections import defaultdict

import numpy as np

from src.linking import linking_engine as P
from src.qa import object_labels as OL

S2 = "data/hdepic/emb_siglip_blur_s2.npz"
PILOT = "data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_cropcenter_f32_pt30_dense_dev.jsonl"
NOUNS = "data/hdepic/labels/epic100_nouns.csv"
N_FRAMES = 8
PER_HOME = 300
BACKGROUND_CATS, FIXED = OL.BACKGROUND_CATS, OL.FIXED   # the objects-only mask's own lists
STOP = {
    # verbs or verb-like
    "can", "mix", "peel", "press", "shake", "scoop", "measure", "roll", "wrap", "cover", "seal", "watch", "spill",
    "rest", "form", "line", "power", "steam", "film", "stick", "pack", "block", "ground", "balance",
    # generic words that name no particular object
    "food", "ingredient", "content", "recipe", "dish", "liquid", "residue", "waste", "dirt", "dust", "crumb", "remains",
    "leftover", "topping", "product", "case", "card", "tube", "bar", "cube", "fat", "ball", "air", "holder", "filter",
    "sheet", "clip", "plastic", "washing", "t", "soil",
    # colour words and wrong synonyms
    "orange", "green", "flower", "pane", "app", "camera",
    # body / face: never kept on purpose (hands are added separately)
    "face", "head",
    # names of room fixtures in HD-EPIC questions ("at the boiler" = the wall boiler)
    "boiler", "control", "lever", "rim", "nozzle", "scrap",
}
PLURAL = {"knife": "knives", "leaf": "leaves", "loaf": "loaves", "shelf": "shelves", "half": "halves"}


def vword(key):
    p = key.strip().split(":")
    return " ".join(p[1:] + p[:1]) if len(p) > 1 else key.strip()      # as labels.vocab


def match_terms(nouns_csv):
    """class -> set of match phrases: the class name, its one-word synonyms, and its two-part synonyms written as
    phrases ('towel:tea' -> 'tea towel', as the class names), minus the stoplist."""
    rows = list(csv.DictReader(open(nouns_csv)))
    terms = defaultdict(set)
    for r in rows:
        c = vword(r["key"])
        if r["category"] in BACKGROUND_CATS or c in FIXED:
            continue
        for w in [c] + [vword(x).replace("-", " ") for x in eval(r["instances"])]:   # list literal in the CSV
            w = re.sub(r"\s+", " ", w.strip().lower())
            if w and w not in STOP:
                terms[c].add(w)
    return terms


def question_text(q):
    t = re.sub(r"<[^>]+>", " ", q["question"]) + " " + " ".join(map(str, q["choices"]))
    t = re.sub(r"\bbounding box(es)?\b", " ", t.lower())        # "the item indicated by bounding box": not an object
    return re.sub(r"\s+", " ", t)


def match_spans(q, terms):
    """Longest phrase first, no overlaps ('tea towel' is a towel, not tea and a towel). -> [(term, class)]"""
    t = question_text(q)
    cand = []
    for c, ws in terms.items():
        for w in ws:
            forms = [re.escape(w)] + ([re.escape(PLURAL[w])] if w in PLURAL else [])
            for m in re.finditer(r"\b(?:" + "|".join(forms) + r")(?:s|es)?\b", t):
                cand.append((m.end() - m.start(), m.start(), m.end(), w, c))
    taken, out = np.zeros(len(t) + 1, bool), []
    for n, a, b, w, c in sorted(cand, key=lambda x: (-x[0], x[1], x[4])):
        if not taken[a:b].any():
            taken[a:b] = True
            out.append((w, c))
    return out


def match(q, terms):
    return sorted({c for _, c in match_spans(q, terms)} - {"hand"})


def main(a):
    z = np.load(S2, allow_pickle=True)
    vid, t = z["vid"].astype(str), z["t"].astype(int)
    vid_frames = {}
    for v in np.unique(vid):
        rows = np.where(vid == v)[0]
        vid_frames[v] = (t[rows], rows)
    Q = P.load_questions(a.vqa)
    pilot = [json.loads(l)["id"] for l in open(PILOT) if l.strip()]
    assert len(pilot) == 277 and len(set(pilot)) == 277
    terms = match_terms(NOUNS)

    def upload(qid):
        w = P.windows(Q[qid], vid_frames)
        if len(w) == 0:
            return None
        rows = P.spread(w, N_FRAMES)
        return [[str(vid[i]), int(t[i])] for i in rows]

    by_home = defaultdict(list)
    for k, q in Q.items():
        homes = {P.home_of(i["id"]) for i in q["inputs"].values()}
        if len(homes) == 1 and k not in set(pilot):
            by_home[homes.pop()].append(k)
    rng = random.Random(0)
    chosen = [(k, True) for k in pilot]
    for h in sorted(by_home):
        ks = sorted(by_home[h])
        rng.shuffle(ks)
        n = 0
        for k in ks:
            if n >= PER_HOME:
                break
            if upload(k) is not None:
                chosen.append((k, False))
                n += 1
    ups = []
    for k, is_pilot in chosen:
        fr = upload(k)
        assert fr is not None, f"pilot question {k} has no frames on the 2-second grid"
        cl = match(Q[k], terms)
        ups.append({"id": k, "home": P.home_of(fr[0][0]), "video": fr[0][0], "pilot": is_pilot, "frames": fr,
                    "classes": cl, "fallback_all": not cl})
    count = defaultdict(int)
    for u in ups:
        count[u["home"]] += 1
    print("uploads per home:", dict(sorted(count.items())), "| total", len(ups))
    pl = [u for u in ups if u["pilot"]]
    print(f"pilot: {len(pl)} questions; no matched object (keeps all objects): {sum(u['fallback_all'] for u in pl)}; "
          f"matched classes per question: median {np.median([len(u['classes']) for u in pl]):.0f}, "
          f"max {max(len(u['classes']) for u in pl)}")
    rnd = random.Random(1)
    for u in rnd.sample(pl, a.audit):
        print(f"  AUDIT {u['id']}: {question_text(Q[u['id']])[:400]!r}\n        -> {match_spans(Q[u['id']], terms)}")
    out = {"frames_per_upload": N_FRAMES, "per_home": PER_HOME, "stop": sorted(STOP),
           "nouns_md5": hashlib.md5(open(NOUNS, "rb").read()).hexdigest(), "uploads": ups}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vqa", default="data/hdepic/vqa")
    ap.add_argument("--audit", type=int, default=30)
    ap.add_argument("--out", default="results/agent/upload_plan.json")
    main(ap.parse_args())
