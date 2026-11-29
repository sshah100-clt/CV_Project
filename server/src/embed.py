"""Image embeddings for Charades-Link frames (used by the embedding attacker).

    python embed.py dinov2 blur      # -> data/charades_link/emb_dinov2_blur.npy
    python embed.py siglip raw
"""
import sys
import json

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

OUT = "/Volumes/Extreme/CV_Project/data/charades_link"
MODELS = {"dinov2": "facebook/dinov2-base", "siglip": "google/siglip-base-patch16-224",
          "clip": "openai/clip-vit-base-patch16"}


def main(name, variant, bs=32):
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(MODELS[name])
    model = AutoModel.from_pretrained(MODELS[name]).to(dev).eval()
    frames = json.load(open(OUT + "/frames.json"))
    embs = []
    for i in range(0, len(frames), bs):
        ims = [Image.open(f"{OUT}/{variant}/{f['video']}_{f['k']}.jpg").convert("RGB") for f in frames[i:i + bs]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
        with torch.no_grad():
            if name in ("siglip", "clip"):
                e = model.get_image_features(pixel_values=x)
            else:
                h = model(pixel_values=x).last_hidden_state
                e = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)  # CLS + mean patch token
        embs.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        if (i // bs) % 100 == 0:
            print(i, "/", len(frames), flush=True)
    np.save(f"{OUT}/emb_{name}_{variant}.npy", np.concatenate(embs).astype(np.float16))
    print("saved", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
