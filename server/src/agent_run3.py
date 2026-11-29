"""Baselines for the privacy-aware agent (server): standard upload defences and a stronger linking model.
Reads the same upload plan as agent_run2.py (data/hdepic/upload_plan.json). Nothing earlier is recomputed or overwritten.

Defences (applied to the face-blurred frames; the operators are those of operators.py, the Charades linking pilot):
  down96   whole frame downscaled to 96 px height and back (operators.py `down`: INTER_AREA down, INTER_LINEAR up)
  down32   the same at 32 px height (extreme low resolution)
  objblur  background blur, objects sharp: the kept boxes of the objects-only rule (labels.keep_boxes, as
           agent_run2.render) stay; the rest is the operators.py background (1/8 size, Gaussian sigma 3, back up)
Linking models:
  siglip   as before (new forms only; the old forms are re-checked on a sample against the existing features)
  megaloc  visual place recognition model (linkers.py), on every form

Commands
  check  CPU, any time (also while agent_run2 is running): imports, MegaLoc weights (downloads once), inputs, and the
         self-checks: agent_run2's renderer still rebuilds existing objects-only images exactly, and the objblur mask
         is exactly the objects-only mask. STOP on any failure.
  prep   CPU, parallel: QA inputs (277 pilot questions, 756 px, from crops/full): crops/{down96,down32,objblur}/<q>/<j>.jpg;
         linking inputs (all plan uploads, 448 px, from the 2-second blurred frames): frames/link5/<form>/<upload>/<j>.jpg;
         Charades (the 60-home bank rows): charades_link/<form>/<video>_<k>.jpg
  qa     the 7B answers from crops/<form> (agent_run2.qa: same prompt, largest question first)
  embed  features of every linking form for each linking model:
           data/hdepic/emb_<model>_link5_<form>.npz            (uid, j, vid, t, e)
           data/charades_link/emb_<model>_<form>_bank.npz      (e, subject, video, k; bank row order)
         First a sample of the SigLIP features is recomputed and compared with the existing files (STOP if a cosine
         is below 0.99): that proves every form's images and crops are the ones the earlier results used.

    S="--data $D --homes P01 --split dev --per_type 30 --dense"
    python src/agent_run3.py check $S ; python src/agent_run3.py prep $S --workers 16
    python src/agent_run3.py qa $S --form down96 ; python src/agent_run3.py embed $S
"""
import os
import sys
import json
import shutil
import hashlib
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hdepic as H          # noqa: E402
import pilot as P           # noqa: E402
import labels as L          # noqa: E402
import agent_run as A       # noqa: E402
import agent_run2 as R2     # noqa: E402
import linkers as LK        # noqa: E402

NEW = ("down96", "down32", "objblur")
HD_FORMS = ("blur", "center", "objonly", "objjit_mild", "objjit_strong", "qobj") + NEW
CH_FORMS = ("blur", "objonly", "objjit_mild", "objjit_strong") + NEW


# ---------------------------------------------------------------- operators

def down(img, h):
    """operators.py `down` with height h (RGB or BGR alike: resizing treats channels independently)."""
    import cv2
    H0, W0 = img.shape[:2]
    s = cv2.resize(img, (int(W0 * h / H0), h), interpolation=cv2.INTER_AREA)
    return cv2.resize(s, (W0, H0), interpolation=cv2.INTER_LINEAR)


def keep_mask(Hh, W, boxes):
    m = np.zeros((Hh, W), bool)
    for x1, y1, x2, y2 in boxes:
        m[y1:y2, x1:x2] = True
    return m


def objblur(img, boxes):
    """operators.py background (bgblur), with the objects-only boxes kept instead of the person."""
    import cv2
    Hh, W = img.shape[:2]
    bg = cv2.GaussianBlur(cv2.resize(img, (W // 8, Hh // 8)), (0, 0), 3)
    bg = cv2.resize(bg, (W, Hh))
    return np.where(keep_mask(Hh, W, boxes)[..., None], img, bg)


def make(form, img, boxes):
    if form == "down96":
        return down(img, 96)
    if form == "down32":
        return down(img, 32)
    if form == "objblur":
        return objblur(img, boxes)
    raise ValueError(form)


# ---------------------------------------------------------------- jobs

_CTX = {}


def _init(ctx):
    _CTX.update(ctx)


def _job(job):
    """job = (dst, src, detection key or None, (w0, h0) of the detection frame, form) -> kept share (objblur) or 1"""
    dst, src, dkey, wh0, form = job
    img = R2.load(src)
    Hh, W = img.shape[:2]
    bx = []
    if form == "objblur":
        w0, h0 = wh0
        bx = [b for b in (R2.scaled(x, W / w0, Hh / h0, W, Hh)
                          for x in R2.boxes_for(_CTX["det"][dkey], _CTX["cat"], w0, h0, _CTX["thr"], None)) if b]
    out = make(form, img, bx)
    if not os.path.exists(dst):
        R2.save(out, dst)
    return float(keep_mask(Hh, W, bx).mean()) if form == "objblur" else 1.0


# ---------------------------------------------------------------- shared setup

def nouns_ok(r, plan):
    """Same rule as agent_run2.prep: the plan's noun list, or a file with the identical class -> category mapping."""
    import csv
    mine = os.path.join(r, "labels", "epic100_nouns.csv")
    if hashlib.md5(open(mine, "rb").read()).hexdigest() == plan["nouns_md5"]:
        return
    theirs = os.path.join(r, "upload_plan_nouns.csv")
    if not os.path.exists(theirs) or hashlib.md5(open(theirs, "rb").read()).hexdigest() != plan["nouns_md5"]:
        sys.exit("STOP: the noun list differs from the plan's and data/hdepic/upload_plan_nouns.csv is missing or wrong")
    cat_of = lambda f: {x["key"].strip(): x["category"] for x in csv.DictReader(open(f))}
    if cat_of(mine) != cat_of(theirs):
        sys.exit("STOP: the server's noun list maps classes to categories differently from the plan's")


def setup(a):
    r, c = H.root(a), os.path.join(a.data, "charades_link")
    plan = json.load(open(os.path.join(r, "upload_plan.json")))
    nouns_ok(r, plan)
    ups = plan["uploads"]
    hd, ch = R2.det_index(r, c)
    cat = L.categories(r)
    qs = A.selected(a, r)
    pilot = {u["id"] for u in ups if u["pilot"]}
    if pilot != {q["id"] for q in qs}:
        sys.exit(f"STOP: plan pilot questions ({len(pilot)}) differ from the selected questions ({len(qs)})")
    crows = json.load(open(os.path.join(c, "emb_siglip_objonly_bank_rows.json")))
    return r, c, ups, hd, ch, cat, qs, crows


def jobs_of(a, r, c, ups, hd, ch, qs, crows):
    from PIL import Image
    jobs, miss = [], []
    for q in qs:                                              # QA inputs, 756 px, from crops/full
        _, files = H.build(q, r, "blur", a.nframes, dense=a.dense)
        for j, f in enumerate(files):
            key = (os.path.basename(os.path.dirname(f)), os.path.basename(f))
            src = os.path.join(r, "crops", "full", q["id"], f"{j:03d}.jpg")
            if key not in hd or not os.path.exists(src) or not os.path.exists(f):
                miss.append(src)
                continue
            wh0 = Image.open(f).size                          # detections are on the 448-px frame
            for form in NEW:
                jobs.append((os.path.join(r, "crops", form, q["id"], f"{j:03d}.jpg"), src, key, wh0, form))
    for u in ups:                                             # linking inputs, 448 px
        for j, (v, t) in enumerate(u["frames"]):
            key = (v, f"{t:06d}.jpg")
            src = os.path.join(r, "frames", "blur", v, key[1])
            if key not in hd or not os.path.exists(src):
                miss.append(src)
                continue
            for form in NEW:
                jobs.append((os.path.join(r, "frames", "link5", form, u["id"], f"{j}.jpg"), src, key, None, form))
    for row in crows:                                         # Charades bank rows
        name = f"{row['video']}_{row['k']}.jpg"
        src = os.path.join(c, "blur", name)
        if name not in ch or not os.path.exists(src):
            miss.append(src)
            continue
        for form in NEW:
            jobs.append((os.path.join(c, form, name), src, ("ch", name), None, form))
    return jobs, miss


def mask_check(r, hd, cat, thr, ups):
    """objblur keeps exactly the pixels that objects-only keeps (agent_run2.render on a black image: kept = black)."""
    n = bad = 0
    for u in ups[:: max(1, len(ups) // 40)][:40]:
        v, t = u["frames"][0]
        key = (v, f"{t:06d}.jpg")
        img = R2.load(os.path.join(r, "frames", "blur", v, key[1]))
        Hh, W = img.shape[:2]
        bx = [b for b in (R2.scaled(x, 1, 1, W, Hh) for x in R2.boxes_for(hd[key], cat, W, Hh, thr, None)) if b]
        ref = (R2.render(np.zeros_like(img), bx) == 0).all(2)
        out = objblur(img, bx)
        n += 1
        bad += not ((ref == keep_mask(Hh, W, bx)).all() and (out[ref] == img[ref]).all())
    print(f"mask check: objblur keeps exactly the objects-only pixels in {n - bad}/{n} frames", flush=True)
    if bad:
        sys.exit("STOP: the objblur mask differs from the objects-only mask")


# ---------------------------------------------------------------- check

def check(a):
    import importlib
    for m in ("cv2", "PIL", "torch", "transformers", "huggingface_hub", "safetensors"):
        try:
            importlib.import_module(m)
        except Exception as e:
            sys.exit(f"STOP: python module {m} cannot be imported ({e})")
    r, c, ups, hd, ch, cat, qs, crows = setup(a)
    R2.self_check(r, a, hd, ch, cat, qs, ups, crows)
    mask_check(r, hd, cat, a.thr, ups)
    jobs, miss = jobs_of(a, r, c, ups, hd, ch, qs, crows)
    if miss:
        sys.exit(f"STOP: {len(miss)} source images or detections missing, e.g. {miss[:3]}")
    print(f"inputs: all sources present for {len(jobs)} images", flush=True)
    # every image the embed step reads that comes from earlier runs (agent_run2 forms only once that run has made them)
    old = {"blur": 0, "objonly": 0}
    for u in ups:
        for v, t in u["frames"]:
            old["blur"] += not os.path.exists(os.path.join(r, "frames", "blur", v, f"{t:06d}.jpg"))
            old["objonly"] += not os.path.exists(os.path.join(r, "frames", "objonly", v, f"{t:06d}.jpg"))
    for row in crows:
        name = f"{row['video']}_{row['k']}.jpg"
        old["blur"] += not os.path.exists(os.path.join(c, "blur", name))
        old["objonly"] += not os.path.exists(os.path.join(c, "objonly", name))
    if any(old.values()):
        sys.exit(f"STOP: existing linking images missing: {old}")
    print("inputs: all existing blur / objects-only linking images present", flush=True)
    if not a.mock:
        f = LK.load("megaloc", "cpu")                        # downloads the weights once (about 1.7 GB in HF_HOME)
        from PIL import Image
        u = ups[0]
        e = f([Image.open(os.path.join(r, "frames", "blur", v, f"{t:06d}.jpg")) for v, t in u["frames"][:2]])
        assert e.shape == (len(u["frames"][:2]), LK.DIMS["megaloc"]) and np.isfinite(e.astype(np.float32)).all()
        print(f"MegaLoc loads and runs (feature size {e.shape[1]})", flush=True)
    print("check passed", flush=True)


# ---------------------------------------------------------------- prep

def prep(a):
    r, c, ups, hd, ch, cat, qs, crows = setup(a)
    mask_check(r, hd, cat, a.thr, ups)
    jobs, miss = jobs_of(a, r, c, ups, hd, ch, qs, crows)
    if miss:
        sys.exit(f"STOP: {len(miss)} source images or detections missing, e.g. {miss[:3]}")
    from PIL import Image
    fixed = [(d, s, k, wh0 if wh0 is not None else Image.open(s).size, f) for d, s, k, wh0, f in jobs]
    det = dict(hd)
    det.update({("ch", k): v for k, v in ch.items()})
    todo = [j for j in fixed if not os.path.exists(j[0])]
    print(f"prep: {len(fixed)} images planned, {len(todo)} to write, {a.workers} workers", flush=True)
    kept = {}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=({"det": det, "cat": cat, "thr": a.thr},)) as ex:
        for i, (j, k) in enumerate(zip(todo, ex.map(_job, todo, chunksize=64))):
            sp = j[0].split(os.sep)
            part = "QA 756px" if "crops" in sp else "linking 448px" if "link5" in sp else "Charades"
            kept.setdefault(f"{part} {j[4]}", []).append(k)
            if (i + 1) % 10000 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    for form, k in sorted(kept.items()):
        print(f"  {form}: {len(k)} written, kept share median {100 * np.median(k):.1f}%")
    still = [j[0] for j in fixed if not os.path.exists(j[0])]
    if still:
        sys.exit(f"STOP: {len(still)} images not written, e.g. {still[:3]}")
    print(f"prep done: all {len(fixed)} images present", flush=True)


# ---------------------------------------------------------------- embed

def hd_rows(ups):
    return [(u["id"], j, v, t) for u in ups for j, (v, t) in enumerate(u["frames"])]


def hd_image(r, form, row):
    """(path, crop box or None) of the linking image of one upload frame for one form."""
    uid, j, v, t = row
    if form in ("blur", "center"):
        return os.path.join(r, "frames", "blur", v, f"{t:06d}.jpg"), (P.CENTER if form == "center" else None)
    if form == "objonly":
        return os.path.join(r, "frames", "objonly", v, f"{t:06d}.jpg"), None
    sub = "link5" if form in NEW else "link4"
    return os.path.join(r, "frames", sub, form, uid, f"{j}.jpg"), None


def ch_image(c, form, row):
    return os.path.join(c, form, f"{row['video']}_{row['k']}.jpg"), None


class Feats:
    """Decodes images in threads and runs one linking model in batches."""

    def __init__(self, name, dev, mock):
        self.f, self.name = LK.load(name, dev, mock), name
        self.pool = ThreadPoolExecutor(8)

    def __call__(self, items, bs=64):
        from PIL import Image

        def open_(it):
            im = Image.open(it[0]).convert("RGB")
            return im.crop(tuple(it[1])) if it[1] is not None else im
        E = []
        for i in range(0, len(items), bs):
            E.append(self.f(list(self.pool.map(open_, items[i:i + bs]))))
            if (i // bs) % 100 == 0:
                print(f"    {self.name}: {i + len(items[i:i + bs])}/{len(items)}", flush=True)
        return np.concatenate(E)


def consistency(a, r, c, ups, crows, sig):
    """SigLIP on a sample of each existing form, against the features the earlier results used."""
    rows = hd_rows(ups)
    pick = rows[:: max(1, len(rows) // 200)][:200]
    worst = {}
    s2 = {"blur": "emb_siglip_blur_s2.npz", "center": "emb_siglip_blur_center_s2.npz", "objonly": "emb_siglip_objonly_s2.npz"}
    blur_t = None
    for form in ("blur", "center", "objonly"):
        p = os.path.join(r, s2[form])
        if not os.path.exists(p):
            print(f"  consistency {form}: {p} not here, skipped", flush=True)
            continue
        z = np.load(p, allow_pickle=True)
        vid = z["vid"].astype(str)
        if "t" in z.files:
            t = z["t"].astype(int)
            blur_t = t if form == "blur" else blur_t
        elif blur_t is not None and len(blur_t) == len(vid):
            t = blur_t                                     # centre file: same order as the blur file (upload_link.py)
        else:
            print(f"  consistency {form}: no frame times, skipped", flush=True)
            continue
        ix = {(v, int(x)): i for i, (v, x) in enumerate(zip(vid, t))}
        ref = z["e"][[ix[(row[2], row[3])] for row in pick]].astype(np.float32)
        worst[form] = cosmin(sig([hd_image(r, form, row) for row in pick]), ref)
    for form in ("objjit_mild", "objjit_strong", "qobj"):
        p = os.path.join(r, f"emb_siglip_link4_{form}.npz")
        z = np.load(p, allow_pickle=True)
        ix = {(u, int(j)): i for i, (u, j) in enumerate(zip(z["uid"].astype(str), z["j"]))}
        ref = z["e"][[ix[(row[0], row[1])] for row in pick]].astype(np.float32)
        worst[form] = cosmin(sig([hd_image(r, form, row) for row in pick]), ref)
    cp = crows[:: max(1, len(crows) // 200)][:200]
    pos = {(x["video"], x["k"]): i for i, x in enumerate(crows)}
    for form, p in (("objonly", "emb_siglip_objonly_bank.npz"), ("objjit_mild", "emb_siglip_objjit_mild_bank.npz"),
                    ("objjit_strong", "emb_siglip_objjit_strong_bank.npz")):
        p = os.path.join(c, p)
        if not os.path.exists(p):
            print(f"  consistency Charades {form}: {p} not here, skipped", flush=True)
            continue
        z = np.load(p, allow_pickle=True)
        if "video" in z.files:
            assert [(v, int(k)) for v, k in zip(z["video"].astype(str), z["k"])] == [(x["video"], x["k"]) for x in crows]
        ref = z["e"][[pos[(x["video"], x["k"])] for x in cp]].astype(np.float32)
        worst["Charades " + form] = cosmin(sig([ch_image(c, form, x) for x in cp]), ref)
    print("  consistency (lowest cosine, new vs existing SigLIP features): "
          + ", ".join(f"{k} {v:.4f}" for k, v in worst.items()), flush=True)
    if not a.mock and any(v < 0.99 for v in worst.values()):
        sys.exit("STOP: recomputed SigLIP features differ from the existing ones (wrong images or crops)")


def cosmin(a_, b_):
    a_ = a_.astype(np.float32)
    a_ /= np.linalg.norm(a_, axis=1, keepdims=True)
    b_ = b_ / np.linalg.norm(b_, axis=1, keepdims=True)
    return float((a_ * b_).sum(1).min())


def embed(a):
    r, c, ups, hd, ch, cat, qs, crows = setup(a)
    dev = "cpu" if a.mock else "cuda"
    rows = hd_rows(ups)
    for name in LK.NAMES:
        fe = Feats(name, dev, a.mock)
        if name == "siglip":
            consistency(a, r, c, ups, crows, fe)
        hd_forms = NEW if name == "siglip" else HD_FORMS            # SigLIP of the old forms exists already
        ch_forms = NEW if name == "siglip" else CH_FORMS
        for form in hd_forms:
            out = os.path.join(r, f"emb_{name}_link5_{form}.npz")
            if os.path.exists(out):
                print("exists:", out, flush=True)
                continue
            items = [hd_image(r, form, row) for row in rows]
            miss = [p for p, _ in items if not os.path.exists(p)]
            if miss:
                sys.exit(f"STOP: {len(miss)} linking images missing for {form}, e.g. {miss[:2]}")
            e = fe(items)
            np.savez(out + ".tmp.npz", uid=np.array([x[0] for x in rows]), j=np.array([x[1] for x in rows]),
                     vid=np.array([x[2] for x in rows]), t=np.array([x[3] for x in rows]), e=e)
            os.replace(out + ".tmp.npz", out)
            print(f"wrote {out}: {len(rows)} frames x {e.shape[1]}", flush=True)
        for form in ch_forms:
            out = os.path.join(c, f"emb_{name}_{form}_bank.npz")
            if os.path.exists(out):
                print("exists:", out, flush=True)
                continue
            items = [ch_image(c, form, x) for x in crows]
            miss = [p for p, _ in items if not os.path.exists(p)]
            if miss:
                sys.exit(f"STOP: {len(miss)} Charades images missing for {form}, e.g. {miss[:2]}")
            e = fe(items)
            np.savez(out + ".tmp.npz", e=e, subject=np.array([x["subject"] for x in crows]),
                     video=np.array([x["video"] for x in crows]), k=np.array([x["k"] for x in crows]))
            os.replace(out + ".tmp.npz", out)
            print(f"wrote {out}: {len(crows)} frames x {e.shape[1]}", flush=True)
        del fe
    print("embed done", flush=True)


# ---------------------------------------------------------------- qa

def qa(a):
    R2.qa(a)          # crops/<a.form>, prompt of crop_mode full, letters_last, largest question first, resumable


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "prep", "qa", "embed"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--homes", nargs="+", default=["P01"])
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--per_type", type=int, default=30)
    ap.add_argument("--nframes", type=int, default=32)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variant", default="blur")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--max_pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--form", choices=NEW, default="down96")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"check": check, "prep": prep, "qa": qa, "embed": embed}[a.cmd](a)
