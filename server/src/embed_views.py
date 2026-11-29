"""SigLIP features of narrower views of the same frames, for the privacy-B engine (privb_engine.py --send_emb).

Views (fractions of the frame width / height; the pilot's centre crop is c60):
    c40, c25, c15   centre square crops covering 40 / 25 / 15 % of the width
    low40           40 % wide box below the centre (x 30-70 %, y 45-85 %), where hands and objects usually are in
                    head-mounted kitchen video

HD-EPIC (server, from the gpu_package folder; frame order = the existing frame-feature file):
    python src/embed_views.py hdepic --data data
    -> data/hdepic/emb_siglip_blur_<view>_s2.npz        (vid, t, e)
Charades public homes (this Mac):
    python src/embed_views.py charades --data data
    -> data/charades_link/emb_siglip_blur_<view>.npy    (same row order as frames.json)
"""
import os
import sys
import json
import argparse
import numpy as np

VIEWS = {"c40": (0.30, 0.30, 0.70, 0.70), "c25": (0.375, 0.375, 0.625, 0.625),
         "c15": (0.425, 0.425, 0.575, 0.575), "low40": (0.30, 0.45, 0.70, 0.85)}


def main(a):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    if a.dataset == "hdepic":
        r = os.path.join(a.data, "hdepic")
        z = np.load(os.path.join(r, "emb_siglip_blur_s2.npz"))
        vid, t = z["vid"].astype(str), z["t"].astype(int)
        paths = [os.path.join(r, "frames", "blur", v, f"{x:06d}.jpg") for v, x in zip(vid, t)]
        outs = {k: os.path.join(r, f"emb_siglip_blur_{k}_s2.npz") for k in VIEWS}
    else:
        r = os.path.join(a.data, "charades_link")
        meta = json.load(open(os.path.join(r, "frames.json")))
        paths = [os.path.join(r, "blur", f"{m['video']}_{m['k']}.jpg") for m in meta]
        outs = {k: os.path.join(r, f"emb_siglip_blur_{k}.npy") for k in VIEWS}
    todo = [k for k in a.views if not os.path.exists(outs[k])]
    if not todo:
        print("all views exist"); return
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} frames missing, e.g. {missing[0]}")
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained("google/siglip-base-patch16-224")
    model = AutoModel.from_pretrained("google/siglip-base-patch16-224").to(dev).eval()
    E = {k: [] for k in todo}
    for i in range(0, len(paths), a.batch):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + a.batch]]
        for k in todo:
            x1, y1, x2, y2 = VIEWS[k]
            crops = [im.crop((round(x1 * im.width), round(y1 * im.height), round(x2 * im.width), round(y2 * im.height)))
                     for im in ims]
            with torch.no_grad():
                e = model.get_image_features(pixel_values=proc(images=crops, return_tensors="pt")["pixel_values"].to(dev))
            E[k].append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
        if (i // a.batch) % 20 == 0:
            print(f"{i + len(ims)}/{len(paths)}", flush=True)
    for k in todo:
        e = np.concatenate(E[k])
        if a.dataset == "hdepic":
            np.savez(outs[k], vid=vid, t=t, e=e)
        else:
            np.save(outs[k], e)
        print("wrote", outs[k], e.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["hdepic", "charades"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--views", nargs="+", default=list(VIEWS))
    ap.add_argument("--batch", type=int, default=64)
    main(ap.parse_args())
