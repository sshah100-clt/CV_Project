"""Upload variants: cleaning operators applied on top of face blurring.

All variants start from the face-blurred frame, so every upload is already
face-redacted; they differ in which linking cues remain:

  blur        faces blurred only (per-frame baseline)
  gray        + colour removed (clothing / decor colour)
  down        + downscaled to 96 px height
  bgblur      + background heavily blurred, person kept   (removes home cues)
  silhouette  + person replaced by a flat silhouette       (removes person cues)
  linkbreak   + background blurred and person in grayscale
  personly    ablation: person kept, home replaced by flat gray

    python -m src.data.upload_variants masks          # person masks with YOLO11n-seg, and person_present.json
    python -m src.data.upload_variants make bgblur    # writes data/charades_link/bgblur/*.jpg
"""
import os
import sys
import json

import cv2
import numpy as np

OUT = "data/charades_link"
YOLO_SEG = "data/models/yolo11n-seg.pt"


def masks():
    from ultralytics import YOLO
    model = YOLO(YOLO_SEG)
    frames = json.load(open(OUT + "/frames.json"))
    os.makedirs(OUT + "/mask", exist_ok=True)
    for i, f in enumerate(frames):
        name = f"{f['video']}_{f['k']}"
        p = f"{OUT}/mask/{name}.png"
        if os.path.exists(p):
            continue
        img = cv2.imread(f"{OUT}/raw/{name}.jpg")
        r = model(img, classes=[0], conf=0.25, verbose=False, retina_masks=True)[0]
        m = np.zeros(img.shape[:2], np.uint8)
        if r.masks is not None:
            m = (r.masks.data.cpu().numpy().max(0) > 0.5).astype(np.uint8) * 255
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(p, cv2.dilate(m, np.ones((9, 9), np.uint8)))
        if i % 2000 == 0:
            print(i, "/", len(frames), flush=True)
    # frames where a person covers > 1% of the image (link_metrics --person)
    has = {}
    for f in frames:
        name = f"{f['video']}_{f['k']}"
        has[name] = bool((cv2.imread(f"{OUT}/mask/{name}.png", cv2.IMREAD_GRAYSCALE) > 0).mean() > 0.01)
    json.dump(has, open(OUT + "/person_present.json", "w"))
    print(sum(has.values()), "of", len(has), "frames show a person", flush=True)


def apply(op, img, mask):
    m = (mask > 0)[..., None]
    if op == "gray":
        return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if op == "down":
        h, w = img.shape[:2]
        s = cv2.resize(img, (int(w * 96 / h), 96), interpolation=cv2.INTER_AREA)
        return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = cv2.GaussianBlur(cv2.resize(img, (img.shape[1] // 8, img.shape[0] // 8)), (0, 0), 3)
    bg = cv2.resize(bg, (img.shape[1], img.shape[0]))
    if op == "bgblur":
        return np.where(m, img, bg)
    if op == "silhouette":
        return np.where(m, np.full_like(img, 128), img)
    if op == "linkbreak":
        g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return np.where(m, g, bg)
    if op == "personly":  # ablation: person kept, the whole home replaced by flat gray
        return np.where(m, img, np.full_like(img, 128))
    raise ValueError(op)


def make(op):
    frames = json.load(open(OUT + "/frames.json"))
    os.makedirs(f"{OUT}/{op}", exist_ok=True)
    for f in frames:
        name = f"{f['video']}_{f['k']}"
        img = cv2.imread(f"{OUT}/blur/{name}.jpg")
        mask = cv2.imread(f"{OUT}/mask/{name}.png", cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(f"{OUT}/{op}/{name}.jpg", apply(op, img, mask), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(op, "done", flush=True)


if __name__ == "__main__":
    masks() if sys.argv[1] == "masks" else make(sys.argv[2])
