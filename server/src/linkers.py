"""Image features for the linking models (one place, so the server run and any Mac check compute them the same way).

  siglip   google/siglip-base-patch16-224, image features, L2-normalised (exactly as agent_run2.embed / hdepic.embed)
  megaloc  MegaLoc (Berton & Masone, arXiv 2502.17237), a visual place recognition model: DINOv2-B backbone + optimal
           transport aggregation, 8448-d, L2-normalised. Preprocessing as the authors' evaluation (README): ImageNet
           normalisation, resize to 322 x 322 (bilinear, antialias). Code: megaloc_model.py (pinned copy); weights from
           Hugging Face at a pinned revision.

    f = load("megaloc", "cuda");  E = f(list_of_PIL_images)   # (n, d) float16, rows of unit length
"""
import numpy as np

SIGLIP = "google/siglip-base-patch16-224"
MEGALOC_REPO, MEGALOC_REV = "gberton/MegaLoc", "a0f34722c4297ff787e022433799250180860af7"
DIMS = {"siglip": 768, "megaloc": 8448}
NAMES = tuple(DIMS)


def load(name, dev, mock=False):
    if mock:
        def f(ims):
            rng = np.random.default_rng(len(ims))
            e = rng.normal(size=(len(ims), DIMS[name]))
            return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float16)
        return f
    import torch
    if name == "siglip":
        from transformers import AutoImageProcessor, AutoModel
        proc = AutoImageProcessor.from_pretrained(SIGLIP)
        model = AutoModel.from_pretrained(SIGLIP).to(dev).eval()

        def f(ims):
            with torch.no_grad():
                e = model.get_image_features(pixel_values=proc(images=ims, return_tensors="pt")["pixel_values"].to(dev))
            return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16)
        return f
    if name == "megaloc":
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from megaloc_model import MegaLoc
        model = MegaLoc()
        model.load_state_dict(load_file(hf_hub_download(MEGALOC_REPO, "model.safetensors", revision=MEGALOC_REV)))
        model = model.to(dev).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

        def f(ims):
            out = []
            for im in ims:                       # images may differ in size: resize one by one, then batch
                x = torch.from_numpy(np.asarray(im.convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None].to(dev)
                x = (x - mean) / std
                out.append(torch.nn.functional.interpolate(x, size=(322, 322), mode="bilinear", align_corners=False,
                                                           antialias=True))
            with torch.inference_mode():
                e = model(torch.cat(out))
            return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16)
        return f
    raise ValueError(name)
