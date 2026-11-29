"""Which Charades frame each row of data/charades_link/emb_siglip_objonly_bank.npz is (CPU, about a minute).
labels.py objemb wrote the rows in frames.json order, keeping frames whose objects-only image exists, but stored only
the subject. This rebuilds the list the same way and checks it: same count, same subject in every row, and the SigLIP
features of 20 rows recomputed on the CPU match the stored ones.
    python src/charades_bank_rows.py      ->  data/charades_link/emb_siglip_objonly_bank_rows.json
"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hdepic as H  # noqa: E402

C = "data/charades_link"
z = np.load(os.path.join(C, "emb_siglip_objonly_bank.npz"))
meta = json.load(open(os.path.join(C, "frames.json")))
rows = [{"video": m["video"], "k": m["k"], "subject": m["subject"]} for m in meta
        if os.path.exists(os.path.join(C, "objonly", f"{m['video']}_{m['k']}.jpg"))]
print(f"rows rebuilt {len(rows)}, rows in the bank {len(z['subject'])}")
assert len(rows) == len(z["subject"]), "STOP: row count differs"
assert all(r["subject"] == s for r, s in zip(rows, z["subject"].astype(str))), "STOP: subject order differs"

import torch                                              # noqa: E402
from PIL import Image                                     # noqa: E402
from transformers import AutoImageProcessor, AutoModel   # noqa: E402
proc = AutoImageProcessor.from_pretrained(H.BACKBONES["siglip"])
model = AutoModel.from_pretrained(H.BACKBONES["siglip"]).eval()
ix = list(range(10)) + list(range(len(rows) - 10, len(rows)))
ims = [Image.open(os.path.join(C, "objonly", f"{rows[i]['video']}_{rows[i]['k']}.jpg")).convert("RGB") for i in ix]
with torch.no_grad():
    e = model.get_image_features(pixel_values=proc(images=ims, return_tensors="pt")["pixel_values"])
e = torch.nn.functional.normalize(e.float(), dim=-1).numpy()
b = z["e"][ix].astype(np.float32)
b /= np.linalg.norm(b, axis=1, keepdims=True)
cos = (e * b).sum(1)
print(f"recomputed vs stored features, 20 rows: min cosine {cos.min():.4f} (expect > 0.99)")
assert cos.min() > 0.99, "STOP: features do not match the rows"
json.dump(rows, open(os.path.join(C, "emb_siglip_objonly_bank_rows.json"), "w"))
print("wrote", os.path.join(C, "emb_siglip_objonly_bank_rows.json"))
