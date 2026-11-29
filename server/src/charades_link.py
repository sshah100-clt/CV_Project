"""Charades-Link: cross-upload linkage benchmark built from Charades subject IDs.

In Charades each video is recorded by one subject in their own home, so the
'subject' field gives exact ground truth for "same person / same home" across
videos. Uploads are frames with faces blurred (the privacy-A redaction), and an
attacker is asked to link a new upload to one of several upload histories.

    python charades_link.py extract   # sample frames, blur faces, write index
"""
import os
import sys
import csv
import json
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

PROJ = "/Volumes/Extreme/CV_Project"
CH = PROJ + "/data/charades"
VIDEOS = CH + "/videos_480/Charades_v1_480"
OUT = PROJ + "/data/charades_link"
YUNET = PROJ + "/models/face_detection_yunet_2023mar.onnx"
POSITIONS = (0.25, 0.5, 0.75)  # where in each video to sample a frame
# Scenes whose frames the privacy-A gate would mostly block; they are never used as uploads.
PRIVATE_SCENES = {"Bathroom", "Bedroom", "Closet / Walk-in closet / Spear closet"}


def load_meta():
    rows = []
    for split in ("train", "test"):
        for r in csv.DictReader(open(f"{CH}/Charades/Charades_v1_{split}.csv")):
            r["split"] = split
            rows.append(r)
    return rows


_det = None


def blur_faces(img):
    """Blur every face YuNet finds (box enlarged 1.5x, heavy pixelation). Returns (img, n_faces)."""
    global _det
    h, w = img.shape[:2]
    if _det is None:
        _det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), score_threshold=0.5)
    _det.setInputSize((w, h))
    _, faces = _det.detect(img)
    out = img.copy()
    n = 0 if faces is None else len(faces)
    for f in faces if faces is not None else []:
        x, y, bw, bh = f[:4]
        cx, cy, s = x + bw / 2, y + bh / 2, 1.5 * max(bw, bh)
        x1, y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        x2, y2 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        small = cv2.resize(roi, (4, 4), interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST), (0, 0), 3)
    return out, n


def _extract_one(vid):
    path = f"{VIDEOS}/{vid}.mp4"
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    res = []
    for k, p in enumerate(POSITIONS):
        raw_p, blur_p = f"{OUT}/raw/{vid}_{k}.jpg", f"{OUT}/blur/{vid}_{k}.jpg"
        if os.path.exists(blur_p) and os.path.exists(raw_p):
            res.append({"video": vid, "k": k, "faces": -1})
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(n * p)))
        ok, img = cap.read()
        if not ok:
            continue
        blurred, nf = blur_faces(img)
        cv2.imwrite(raw_p, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(blur_p, blurred, [cv2.IMWRITE_JPEG_QUALITY, 92])
        res.append({"video": vid, "k": k, "faces": nf})
    return res


def extract():
    os.makedirs(OUT + "/raw", exist_ok=True)
    os.makedirs(OUT + "/blur", exist_ok=True)
    meta = load_meta()
    vids = [r["id"] for r in meta if os.path.exists(f"{VIDEOS}/{r['id']}.mp4")]
    print(len(vids), "videos", flush=True)
    frames = []
    with Pool(6) as pool:
        for i, res in enumerate(pool.imap_unordered(_extract_one, vids, chunksize=8), 1):
            frames += res
            if i % 1000 == 0:
                print(i, "done", flush=True)
    m = {r["id"]: r for r in meta}
    for f in frames:
        r = m[f["video"]]
        f.update(subject=r["subject"], scene=r["scene"], split=r["split"],
                 private=r["scene"] in PRIVATE_SCENES)
    json.dump(frames, open(OUT + "/frames.json", "w"))
    print(len(frames), "frames;", sum(f["faces"] > 0 for f in frames), "with a detected face", flush=True)


if __name__ == "__main__":
    {"extract": extract}[sys.argv[1]]()
