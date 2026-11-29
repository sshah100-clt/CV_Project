"""Visual check of the HD-EPIC <BBOX a b c d> axis order (CPU, seconds).
For a few box questions, draw the box both ways on the frame at the question's time:
  GREEN = read as (x1, y1, x2, y2)      (what our prompts said)
  RED   = read as (y1, x1, y2, x2)      (what the official HD-EPIC eval prompt says)
The right reading outlines the object or fixture named in the question.
    python src/bbox_check.py --data data          -> data/hdepic/bbox_check/*.jpg + questions.txt
"""
import os
import re
import sys
import argparse
import cv2

sys.path.insert(0, os.path.dirname(__file__))
import hdepic as H

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--n", type=int, default=4)  # examples per question type
a = ap.parse_args()
r = os.path.join(a.data, "hdepic")
out = os.path.join(r, "bbox_check")
os.makedirs(out, exist_ok=True)
log = open(os.path.join(out, "questions.txt"), "w")
count = {}
for q in H.questions(r):
    m = re.search(r"<BBOX ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)>", q["question"])
    t = re.search(H.TIME, q["question"][m.end():] if m else "")
    if not m or not t or count.get(q["prototype"], 0) >= a.n:
        continue
    inp = q["inputs"].get(t.group(2))
    if not inp or not H.have(r, inp["id"]):
        continue
    sec = min(int(H.secs(t.group(1))), H.have(r, inp["id"]) - 1)
    img = cv2.imread(os.path.join(r, "frames", "blur", inp["id"], f"{sec:06d}.jpg"))
    if img is None:
        continue
    s = min(img.shape[:2]) / 1408  # boxes are in native 1408 x 1408 Aria pixels
    v = [float(x) * s for x in m.groups()]
    cv2.rectangle(img, (int(v[0]), int(v[1])), (int(v[2]), int(v[3])), (0, 255, 0), 2)  # x1 y1 x2 y2
    cv2.rectangle(img, (int(v[1]), int(v[0])), (int(v[3]), int(v[2])), (0, 0, 255), 2)  # y1 x1 y2 x2
    count[q["prototype"]] = count.get(q["prototype"], 0) + 1
    name = f"{q['prototype']}_{count[q['prototype']]}.jpg"
    cv2.imwrite(os.path.join(out, name), img)
    log.write(f"{name}\n  {q['question']}\n  choices: {q['choices']}\n  answer: {q['choices'][q['correct_idx']]}\n\n")
print(f"{sum(count.values())} images in {out}:", count)
