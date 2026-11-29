import json, re, sys, glob, os
import numpy as np

R = sys.argv[1]
ANN = sys.argv[2]
def rd(p):
    out = {}
    for l in open(p):
        x = json.loads(l); out[x["id"]] = x
    return out
f = lambda n: os.path.join(R, n)
T = "f32_pt30_dense_dev"
NAMES = {("Qwen2.5-VL-3B-Instruct", "raw"): "3B raw (local)", ("Qwen2.5-VL-7B-Instruct", "blur"): "7B frames",
         ("Qwen2.5-VL-7B-Instruct", "text"): "7B text", ("Qwen2.5-VL-7B-Instruct", "cropguided"): "7B guided crop",
         ("Qwen2.5-VL-7B-Instruct", "cropcenter"): "7B centre crop", ("Qwen2.5-VL-32B-Instruct", "blur"): "32B frames",
         ("Qwen2.5-VL-7B-Instruct", "text2"): "7B text v2", ("Qwen2.5-VL-7B-Instruct", "cropfull"): "7B full frames 756px", ("Qwen2.5-VL-7B-Instruct", "gated"): "7B gated frames",
         ("Qwen2.5-VL-3B-Instruct", "blind"): "3B blind", ("Qwen2.5-VL-7B-Instruct", "blind"): "7B blind",
         ("Qwen2.5-VL-32B-Instruct", "blind"): "32B blind",
         ("gpt-4o-2024-11-20", "blur"): "GPT-4o frames", ("gpt-4o-2024-11-20", "blind"): "GPT-4o blind",
         ("gpt-4o-2024-11-20", "cropcenter"): "GPT-4o centre crop", ("gpt-4o-2024-11-20", "cropguided"): "GPT-4o guided crop",
         ("gpt-4o-2024-11-20", "text2"): "GPT-4o text v2", ("Qwen2.5-VL-7B-Instruct", "text3"): "7B text v3",
         ("gpt-4o-2024-11-20", "text3"): "GPT-4o text v3",
         ("Qwen2.5-VL-3B-Instruct", "labels"): "3B labels", ("Qwen2.5-VL-7B-Instruct", "labels"): "7B labels",
         ("gpt-4o-2024-11-20", "labels"): "GPT-4o labels",
         ("Qwen2.5-VL-7B-Instruct", "objonly"): "7B objects only", ("gpt-4o-2024-11-20", "objonly"): "GPT-4o objects only", ("gpt-4o-2024-11-20", "boxsize"): "GPT-4o box+size",
         ("gpt-4o-2024-11-20", "boxdraw"): "GPT-4o box drawn"}
C = {}
for path in sorted(glob.glob(os.path.join(R, f"qa_*_{T}.jsonl"))):
    stem = os.path.basename(path)[3:-len(f"_{T}.jsonl")]
    model, form = stem.rsplit("_", 1)
    C[NAMES.get((model, form), f"{model} {form}")] = os.path.basename(path)
order = list(NAMES.values())
C = dict(sorted(C.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order)))
D = {k: rd(f(v)) for k, v in C.items()}
ids = sorted(D["3B raw (local)"])
qa = {}
for fn in glob.glob(os.path.join(ANN, "*.json")):
    for qid, q in json.load(open(fn)).items():
        qa[qid] = q
vid = {i: D["3B raw (local)"][i]["video"] for i in ids}
cat = {i: D["3B raw (local)"][i]["prototype"].split("_")[0] for i in ids}
hasbox = {i: "<BBOX" in qa[i]["question"] for i in ids}
rng = np.random.default_rng(0)
def boot(vals, keys, n=4000):
    vals = np.asarray(vals, float); keys = np.asarray(keys)
    u = sorted(set(keys)); S = np.array([vals[keys == k].sum() for k in u]); N = np.array([(keys == k).sum() for k in u])
    b = []
    for _ in range(n):
        j = rng.integers(0, len(u), len(u)); b.append(S[j].sum() / N[j].sum())
    return 100 * vals.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
corr = lambda k, I: [float(D[k][i]["pred"] == D[k][i]["gold"]) for i in I]

print(f"questions {len(ids)}, videos {len(set(vid.values()))}, chance ~20% (5 options)\n")
print("== accuracy (95% CI, bootstrap over videos)")
for k in C:
    I = [i for i in ids if i in D[k]]
    if not I: continue
    m, lo, hi = boot(corr(k, I), [vid[i] for i in I])
    lm = [D[k][i]["letter_mass"] for i in I if D[k][i].get("letter_mass") is not None]
    unp = sum(D[k][i]["pred"] < 0 for i in I)
    print(f"  {k:30s} n={len(I):3d}  {m:5.1f} [{lo:5.1f},{hi:5.1f}]  letter-mass {np.mean(lm) if lm else float('nan'):.3f}"
          f"  unparsed {unp}  frames/q {np.mean([D[k][i]['n_frames'] for i in I]):.1f}")
print("\n== paired differences vs 3B local (same questions)")
for k in C:
    if k.startswith("3B"): continue
    I = [i for i in ids if i in D[k]]
    if not I: continue
    d = np.array(corr(k, I)) - np.array(corr("3B raw (local)", I))
    m, lo, hi = boot(d, [vid[i] for i in I])
    print(f"  {k:30s} n={len(I):3d}  {m:+5.1f} [{lo:+5.1f},{hi:+5.1f}]")
I = ids
for a, b in [("7B guided crop", "7B centre crop"), ("7B guided crop", "7B frames"), ("7B text", "7B frames"),
             ("7B centre crop", "7B full frames 756px"), ("7B full frames 756px", "7B frames"), ("7B text v2", "7B frames"),
             ("GPT-4o frames", "7B frames"), ("GPT-4o frames", "32B frames"), ("GPT-4o text v2", "GPT-4o frames"),
             ("GPT-4o centre crop", "GPT-4o frames"), ("GPT-4o box+size", "GPT-4o frames"), ("GPT-4o box drawn", "GPT-4o frames"),
             ("GPT-4o box drawn", "7B frames"), ("GPT-4o box drawn", "3B raw (local)")]:
    if a not in D or b not in D: continue
    J = [i for i in I if i in D[a] and i in D[b]]
    d = np.array(corr(a, J)) - np.array(corr(b, J)); m, lo, hi = boot(d, [vid[i] for i in J])
    print(f"  {a} - {b}: {m:+5.1f} [{lo:+5.1f},{hi:+5.1f}]")

print("\n== by category (n; " + " / ".join(C) + ")")
for c in sorted(set(cat.values())):
    J = [i for i in ids if cat[i] == c]
    print(f"  {c:12s} n={len(J):3d}  " + "  ".join(f"{100*np.mean([D[k][i]['pred'] == D[k][i]['gold'] for i in J if i in D[k]]):5.1f}" for k in C))
for lab, J in [("box questions", [i for i in ids if hasbox[i]]), ("no box", [i for i in ids if not hasbox[i]])]:
    print(f"  {lab:12s} n={len(J):3d}  " + "  ".join(f"{100*np.mean([D[k][i]['pred'] == D[k][i]['gold'] for i in J if i in D[k]]):5.1f}" for k in C))

print("\n== evidence text (3B) — does it just restate an option?")
E = rd(f(f"evidence_Qwen2.5-VL-3B-Instruct_{T}.jsonl"))
L = "ABCDE"
starts = {i: re.match(r"\s*\(?([A-E])[.):]", E[i]["evidence"]) for i in ids}
n_letter = sum(bool(s) for s in starts.values())
same_as_3b = sum(bool(starts[i]) and L.index(starts[i].group(1)) == D["3B raw (local)"][i]["pred"] for i in ids)
txt_eq_letter = sum(bool(starts[i]) and L.index(starts[i].group(1)) == D["7B text"][i]["pred"] for i in ids)
contains_opt = sum(any(str(c).strip().lower()[:40] in E[i]["evidence"].lower() for c in qa[i]["choices"] if len(str(c)) > 3) for i in ids)
words = [len(E[i]["evidence"].split()) for i in ids]
print(f"  starts with an option letter: {n_letter}/{len(ids)}; that letter = 3B's answer: {same_as_3b}; = 7B-text answer: {txt_eq_letter}")
print(f"  contains an option's text verbatim: {contains_opt}/{len(ids)}; words median {int(np.median(words))}")
agree = np.mean([D["7B text"][i]["pred"] == D["3B raw (local)"][i]["pred"] for i in ids])
agreeF = np.mean([D["7B frames"][i]["pred"] == D["3B raw (local)"][i]["pred"] for i in ids])
print(f"  7B-text answer = 3B answer: {100*agree:.1f}%   (7B-frames = 3B: {100*agreeF:.1f}%)")
r3 = [i for i in ids if D["3B raw (local)"][i]["pred"] == D["3B raw (local)"][i]["gold"]]
w3 = [i for i in ids if i not in r3]
print(f"  7B-text accuracy when 3B right: {100*np.mean(corr('7B text', r3)):.1f} (n={len(r3)}), when 3B wrong: {100*np.mean(corr('7B text', w3)):.1f} (n={len(w3)})")
print(f"  7B-frames accuracy when 3B right: {100*np.mean(corr('7B frames', r3)):.1f}, when 3B wrong: {100*np.mean(corr('7B frames', w3)):.1f}")

for _v in ("2", "3"):
  E2p = f(f"evidence{_v}_Qwen2.5-VL-3B-Instruct_{T}.jsonl")
  if os.path.exists(E2p):
    print(f"\n== evidence v{_v} (3B, options hidden) — leakage checks")
    E2 = rd(E2p); J = [i for i in ids if i in E2]
    lead = sum(bool(re.match(r"\s*\(?[A-E][.):]", E2[i]["evidence"])) for i in J)
    flag = sum(E2[i]["mentions_answer_or_letter"] for i in J)
    copy = sum(any(len(str(c)) > 15 and str(c).strip().lower()[:40] in E2[i]["evidence"].lower() for c in qa[i]["choices"]) for i in J)
    timed = sum(bool(re.search(r"\d{2}:\d{2}:\d{2}", E2[i]["evidence"])) for i in J)
    example = sum(bool(re.search(r"(takes|puts) a (mug|cup) (out of|in) the dishwasher", E2[i]["evidence"].lower())) for i in J)
    print(f"  n={len(J)}; starts with a letter {lead}; mentions answer/option/letter {flag}; contains an option's text "
          f"(>15 chars) {copy}; has a time stamp {timed}; words median {int(np.median([E2[i]['words'] for i in J]))}; "
          f"contains the v2 prompt's example action {example}")
    for k in (f"7B text v{_v}", f"GPT-4o text v{_v}"):
        if k in D:
            K = [i for i in J if i in D[k]]
            agree = np.mean([D[k][i]["pred"] == D["3B raw (local)"][i]["pred"] for i in K])
            print(f"  {k}: answer = 3B answer {100*agree:.1f}%; accuracy when 3B right {100*np.mean(corr(k, [i for i in K if i in r3])):.1f}, "
                  f"when 3B wrong {100*np.mean(corr(k, [i for i in K if i not in r3])):.1f}")

print("\n== grounding boxes (3B)")
G = rd(f(f"ground_Qwen2.5-VL-3B-Instruct_{T}.jsonl"))
parsed = sum(G[i]["parsed"] for i in ids)
out = 0
for i in ids:
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", G[i]["reply"])[:4]]
    out += any(v > 448 for v in nums)
boxes = [tuple(G[i]["box"]) for i in ids]
from collections import Counter
area = [(b[2]-b[0])*(b[3]-b[1])/448**2 for b in boxes]
print(f"  parsed {parsed}/{len(ids)}; reply has a coordinate > 448: {out}/{len(ids)}; area median {np.median(area):.2f}, >=0.9 of frame: {sum(a>=0.9 for a in area)}")
print("  most common boxes:", Counter(boxes).most_common(4))

print("\n== planner (3B, whole-video questions)")
P = [json.loads(l) for l in open(f(f"plan_Qwen2.5-VL-3B-Instruct_{T}.jsonl"))]
cov = [p["covers_correct_time"] for p in P if p["covers_correct_time"] is not None]
shape = Counter()
for p in P:
    try:
        w = json.loads(p["reply"]).get("where")
        shape["[[s,e]] list" if isinstance(w, list) and w and isinstance(w[0], list) else ("4 numbers (box?)" if isinstance(w, list) and len(w) == 4 else ("[0,0]" if w in ([0, 0], [0.0, 0.0]) else str(type(w).__name__)+str(len(w) if isinstance(w,list) else ""))) ] += 1
    except Exception:
        shape["unparsable"] += 1
cn = Counter()
for p in P:
    try: cn[json.loads(p["reply"]).get("can_answer_now")] += 1
    except Exception: pass
print(f"  plans {len(P)}; valid JSON {sum(p['valid_json'] for p in P)}; time-answer questions with coverage {sum(cov)}/{len(cov)}")
print("  'where' shape:", dict(shape), " can_answer_now:", dict(cn))

print("\n== confidence router: 3B raw, escalate lowest-confidence fraction to 7B frames")
conf = np.array([max(D["3B raw (local)"][i]["probs"]) for i in ids])
c3 = np.array(corr("3B raw (local)", ids)); c7 = np.array(corr("7B frames", ids))
order = np.argsort(conf)
for frac in (0, .25, .5, .75, 1):
    k = int(round(frac * len(ids))); esc = np.zeros(len(ids), bool); esc[order[:k]] = True
    print(f"  escalate {int(frac*100):3d}%: {100*np.mean(np.where(esc, c7, c3)):.1f}")
from itertools import product
def auc(s, y):
    s, y = np.asarray(s), np.asarray(y); p, n = s[y == 1], s[y == 0]
    return np.mean([(a > b) + 0.5 * (a == b) for a, b in product(p, n)]) if len(p) and len(n) else float('nan')
gain = (c7 > c3).astype(int)
print(f"  AUC of low 3B confidence for 'cloud fixes it': {auc(-conf, gain):.2f};  3B conf AUC for 3B correct: {auc(conf, c3):.2f}")
print(f"  oracle best-of(3B, 7B frames): {100*np.mean(np.maximum(c3, c7)):.1f}")

for P2p in sorted(glob.glob(f("plan[23]_Qwen2.5-VL-3B-Instruct_pt*_dev.jsonl"))):
    print(f"\n== planner {os.path.basename(P2p)[:5]} (3B, questions whose answer is a time; options hidden)")
    P2 = [json.loads(l) for l in open(P2p)]
    d = [float(x["hit"]) - x["p_random"] for x in P2]
    m, lo, hi = boot(d, [x["video"] for x in P2])
    print(f"  n={len(P2)}; valid {sum(x['valid'] for x in P2)}; hit {100*np.mean([x['hit'] for x in P2]):.1f} vs random "
          f"{100*np.mean([x['p_random'] for x in P2]):.1f}; difference {m:+.1f} [{lo:+.1f},{hi:+.1f}] (95% CI over videos)")
    for p in sorted({x["prototype"] for x in P2}):
        R_ = [x for x in P2 if x["prototype"] == p]
        print(f"  {p:48s} n={len(R_):3d}  hit {100*np.mean([x['hit'] for x in R_]):5.1f}  random {100*np.mean([x['p_random'] for x in R_]):5.1f}")
