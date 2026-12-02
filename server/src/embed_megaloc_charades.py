"""MegaLoc features of all 29,541 face-blurred Charades frames (data/charades_link/blur, order of frames.json), on the
Mac CPU, for the 140-home STAR agent test. Same loader as the server (linkers.py). Resumes: chunks of 512 frames.
    python3 embed_megaloc_charades.py  ->  data/charades_link/emb_megaloc_blur.npy  (29541 x 8448, float16)"""
import json, os, sys, time
import numpy as np
from PIL import Image
import linkers
D = "/Volumes/Extreme/CV_Project/data/charades_link"
meta = json.load(open(f"{D}/frames.json"))
paths = [f"{D}/blur/{m['video']}_{m['k']}.jpg" for m in meta]
miss = [p for p in paths if not os.path.exists(p)]
if miss:
    sys.exit(f"STOP: {len(miss)} frames missing, e.g. {miss[0]}")
P, C = f"{D}/megaloc_parts", 512
f = linkers.load("megaloc", "cpu")
t = time.time()
for i in range(0, len(paths), C):
    out = f"{P}/{i:06d}.npy"
    if os.path.exists(out):
        continue
    E = np.concatenate([f([Image.open(p) for p in paths[j:j + 32]]) for j in range(i, min(i + C, len(paths)), 32)])
    np.save(out + ".tmp.npy", E); os.replace(out + ".tmp.npy", out)
    print(f"{i + len(E)}/{len(paths)} {time.time() - t:.0f}s", flush=True)
E = np.concatenate([np.load(f"{P}/{i:06d}.npy") for i in range(0, len(paths), C)])
assert E.shape == (len(paths), linkers.DIMS["megaloc"]) and np.isfinite(E.astype(np.float32)).all()
np.save(f"{D}/emb_megaloc_blur.npy", E)
print("done", E.shape)
