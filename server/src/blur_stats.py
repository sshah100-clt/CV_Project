"""How often face blurring changes a frame (a face was found), per home; and example frames where it did.

    HD-EPIC (server, gpu_package folder):  python src/blur_stats.py hdepic --data data
    Charades (this Mac):                   python3 -I src/blur_stats.py charades --data data

Raw and blurred copies are written from the same array with the same JPEG settings, so identical bytes = no face
blurred. For changed frames the changed share of the image is measured (pixels differing by more than 20 levels).
Output: <root>/blur_stats.csv (frame, home, changed %), a per-home table, and, with --examples N, a tar with the N
frames with the largest blurred area (raw, blur and, if present, objonly copies) for viewing.
"""
import os
import sys
import json
import glob
import tarfile
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def changed(pair):
    a, b = pair
    try:
        if open(a, "rb").read() == open(b, "rb").read():
            return 0.0
        from PIL import Image
        x = np.asarray(Image.open(a).convert("RGB"), np.int16)
        y = np.asarray(Image.open(b).convert("RGB"), np.int16)
        if x.shape != y.shape:
            return -1.0
        return float((np.abs(x - y).max(2) > 20).mean() * 100)
    except OSError:
        return -1.0


def main(a):
    if a.dataset == "hdepic":
        r = os.path.join(a.data, "hdepic")
        raw = sorted(f for f in glob.glob(os.path.join(r, "frames", "raw", "*", "*.jpg")) if not os.path.basename(f).startswith("._"))
        blur = [f.replace(os.sep + "raw" + os.sep, os.sep + "blur" + os.sep, 1) for f in raw]
        home = [os.path.basename(os.path.dirname(f)).split("-")[0] for f in raw]
    else:
        r = os.path.join(a.data, "charades_link")
        meta = json.load(open(os.path.join(r, "frames.json")))
        raw = [os.path.join(r, "raw", f"{m['video']}_{m['k']}.jpg") for m in meta]
        blur = [os.path.join(r, "blur", f"{m['video']}_{m['k']}.jpg") for m in meta]
        home = [m["subject"] for m in meta]
    keep = [i for i in range(len(raw)) if os.path.exists(blur[i])]
    print(f"{len(raw)} raw frames, {len(keep)} with a blurred copy", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        ch = list(ex.map(changed, [(raw[i], blur[i]) for i in keep], chunksize=256))
    rows = [(raw[i], home[i], c) for i, c in zip(keep, ch)]
    out = os.path.join(r, "blur_stats.csv")
    with open(out, "w") as f:
        f.write("frame,home,changed_pct\n")
        for p, h, c in rows:
            f.write(f"{os.path.relpath(p, r)},{h},{c:.3f}\n")
    by = {}
    for _, h, c in rows:
        by.setdefault(h, []).append(c)
    allc = np.array([c for _, _, c in rows])
    print(f"\n{'home':10s} {'frames':>7s} {'face blurred':>13s} {'%':>6s} {'median area % (changed)':>24s}")
    show = sorted(by) if a.dataset == "hdepic" else []
    for h in show:
        c = np.array(by[h])
        k = c > 0
        print(f"{h:10s} {len(c):7d} {k.sum():13d} {100 * k.mean():6.2f} {np.median(c[k]) if k.any() else 0:24.2f}")
    k = allc > 0
    print(f"{'all':10s} {len(allc):7d} {k.sum():13d} {100 * k.mean():6.2f} {np.median(allc[k]) if k.any() else 0:24.2f}")
    if a.dataset == "charades":
        hs = np.array([np.mean(np.array(v) > 0) * 100 for v in by.values()])
        print(f"homes: {len(by)}; share of a home's frames with a face blurred: median {np.median(hs):.1f}%, "
              f"homes with none {int((hs == 0).sum())}")
    print(f"unreadable: {int((allc < 0).sum())}; wrote {out}", flush=True)
    if a.examples:
        top = sorted([x for x in rows if x[2] > 0], key=lambda x: -x[2])
        pick, seen = [], {}
        for p, h, c in top:                      # spread over homes: at most 3 per home
            if seen.get(h, 0) < 3:
                pick.append(p); seen[h] = seen.get(h, 0) + 1
            if len(pick) >= a.examples:
                break
        tp = os.path.join(r, "blur_examples.tar")
        with tarfile.open(tp, "w") as t:
            for p in pick:
                rel = os.path.relpath(p, r)
                for v in ("raw", "blur", "objonly"):
                    q = os.path.join(r, rel.replace("raw" + os.sep, v + os.sep, 1))
                    if os.path.exists(q):
                        t.add(q, arcname=os.path.relpath(q, r))
        print(f"examples: {len(pick)} frames -> {tp}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["hdepic", "charades"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--examples", type=int, default=12)
    main(ap.parse_args())
