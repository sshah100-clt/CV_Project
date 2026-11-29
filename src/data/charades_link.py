"""Charades-Link: cross-upload linkage benchmark built from Charades subject IDs.

In Charades each video is recorded by one subject in their own home, so the
'subject' field gives exact ground truth for "same person / same home" across
videos. Uploads are frames with faces blurred, and a linking model is asked to link a new upload to one of
several upload histories.

    python -m src.data.charades_link extract     # sample frames, blur faces, write frames.json
    python -m src.data.charades_link near_dups   # videos of one subject sharing a near-identical frame (needs
                                                 # emb_dinov2_raw.npy from src.data.embed)
"""
import os
import sys
import csv
import json
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

CH = "data/charades"                  # Charades_v1_{train,test}.csv and videos/<id>.mp4 (480p)
VIDEOS = CH + "/videos"
OUT = "data/charades_link"
YUNET = "data/models/face_detection_yunet_2023mar.onnx"
POSITIONS = (0.25, 0.5, 0.75)  # where in each video to sample a frame
# Private rooms: an on-device gate would block these frames, so they are never used as uploads.
PRIVATE_SCENES = {"Bathroom", "Bedroom", "Closet / Walk-in closet / Spear closet"}


def load_meta():
    rows = []
    for split in ("train", "test"):
        for r in csv.DictReader(open(f"{CH}/Charades_v1_{split}.csv")):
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


def near_dups(threshold=0.90):
    """Pairs of videos of the same subject with a near-identical frame (DINOv2 cosine > threshold). link_eval never
    puts such a pair in the query and the history of one episode."""
    frames = json.load(open(OUT + "/frames.json"))
    E = np.load(OUT + "/emb_dinov2_raw.npy").astype(np.float32)
    by = defaultdict(list)
    for i, f in enumerate(frames):
        by[f["subject"]].append(i)
    dup = defaultdict(set)
    for ix in by.values():
        ix = np.array(ix)
        a, b = np.where(np.triu(E[ix] @ E[ix].T > threshold, 1))
        for x, y in zip(a, b):
            va, vb = frames[ix[x]]["video"], frames[ix[y]]["video"]
            if va != vb:
                dup[va].add(vb)
                dup[vb].add(va)
    json.dump({k: sorted(v) for k, v in dup.items()}, open(OUT + "/near_duplicates.json", "w"))
    print(len(dup), f"videos with a near-duplicate (cos > {threshold}, private rooms included)")


if __name__ == "__main__":
    {"extract": extract, "near_dups": near_dups}[sys.argv[1]]()
