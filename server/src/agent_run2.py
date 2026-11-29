"""New upload forms for the privacy-aware agent, HD-EPIC P01 pilot + linking sets (server). Reads the upload plan made
on the Mac (github_repo/src/agent/upload_plan.py -> data/hdepic/upload_plan.json): which frames make up each upload
and which object classes each question needs. Nothing earlier is recomputed or overwritten.

Forms (all start from the objects-only rule of labels.py: kept boxes = OWLv2 score >= 0.2, not a room part or fixed
appliance, at most 25% of the frame; everything else grey 128):
  objjit_mild / objjit_strong  objects-only, then a random colour change of each kept object: hue shift, saturation,
          brightness and contrast (no geometric change: questions give pixel boxes and left / right). Half of each
          change is shared by the whole upload, half is drawn per object. Seeds come from the question id (QA) or the
          frame name (Charades), so every image can be rebuilt exactly.
              mild:   hue +-10 deg, saturation / brightness / contrast factors exp(+-0.22 / +-0.15 / +-0.15)
              strong: hue +-30 deg, saturation / brightness / contrast factors exp(+-0.47 / +-0.30 / +-0.30)
  qobj    question-guided objects: only kept boxes of the classes the question names (plan) plus hands; a question
          that names none keeps all objects (plan flag fallback_all).

Commands
  prep   CPU, parallel. (1) QA inputs for the 277 pilot questions at 756 px, rendered from crops/full (as
         agent_run.py objfull): crops/{objjit_mild,objjit_strong,qobj}/<question>/<j>.jpg. (2) Linking inputs, 448 px,
         from the 2-second blurred frames of every plan upload: frames/link4/<form>/<upload>/<j>.jpg. (3) Charades
         objects-only frames of the 60 public homes with colour changes: charades_link/objjit_<s>/<video>_<k>.jpg.
         (4) Per-question object counts for the send rule: results/qmeta_<tag>.jsonl.
         Self-checks first (STOP on failure): the renderer rebuilds 40 existing objects-only images of each kind
         (crops/objfull, frames/objonly, charades_link/objonly) pixel for pixel; the noun list matches the plan.
  qa     a model answers the pilot questions from crops/<form> (prompt of crop_mode full; last-position scores only,
         agent_run.letters_last). Largest question first, so a memory problem shows in the first minute.
  embed  SigLIP features of the linking inputs (per upload frame) and of the Charades colour-changed frames.

    S="--data $D --homes P01 --split dev --per_type 30 --dense"
    python src/agent_run2.py prep $S [--workers 16]
    python src/agent_run2.py qa $S --form objjit_mild --model Qwen/Qwen2.5-VL-7B-Instruct
    python src/agent_run2.py embed $S
--ids FILE (the 817 plan questions, run_qobj817.sh): prep writes ONLY the question-guided QA images
crops/qobj/<question>/<j>.jpg (and qmeta_<tag>.jsonl) for the listed questions, which must be non-pilot plan
questions; the linking images and features of every plan upload (all 9 homes) already exist from the pilot run.
qa then answers the listed questions (output qa_<model>_cropqobj_f32_dense_<ids file name>.jsonl).
    python src/agent_run2.py prep --data $D --ids data/hdepic/plan817.txt --dense --nframes 32
    python src/agent_run2.py qa   --data $D --ids data/hdepic/plan817.txt --dense --nframes 32 --form qobj
Every model step accepts --mock (random outputs) for plumbing tests.
"""
import os
import sys
import json
import hashlib
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hdepic as H        # noqa: E402
import pilot as P         # noqa: E402
import labels as L        # noqa: E402
import agent_run as A     # noqa: E402

JIT = {"mild": (10.0, 0.22, 0.15, 0.15), "strong": (30.0, 0.47, 0.30, 0.30)}   # hue deg, log-sat, log-val, log-con
QA_FORMS = ("objjit_mild", "objjit_strong", "qobj")
GREY = 128


# ---------------------------------------------------------------- rendering (one function for every form)

def seed_of(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def scaled(box, sx, sy, W, Hh):
    """A box from the 448-px detection frame in the target image's pixels (exactly as agent_run.objfull)."""
    x1, y1, x2, y2 = box
    x1, y1 = int(max(0, np.floor(x1 * sx))), int(max(0, np.floor(y1 * sy)))
    x2, y2 = int(min(W, np.ceil(x2 * sx))), int(min(Hh, np.ceil(y2 * sy)))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def boxes_for(d, cat, w0, h0, thr, classes):
    """Kept boxes (labels.keep_boxes) on the detection frame; classes=None: all objects, else these classes + hands."""
    if classes is not None:
        want = set(classes) | {"hand"}
        d = [x for x in d if x[0] in want]
    return L.keep_boxes(d, cat, w0, h0, thr)


def rgb2hsv(x):
    """x: (n, 3) floats in [0, 1] -> h in [0, 1), s, v in [0, 1] (the colorsys formulas, vectorised)."""
    mx, mn = x.max(1), x.min(1)
    d = mx - mn
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1), 0)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    dd = np.where(d > 0, d, 1)
    h = np.where(mx == r, (g - b) / dd, np.where(mx == g, 2 + (b - r) / dd, 4 + (r - g) / dd))
    h = np.where(d > 0, (h / 6) % 1.0, 0)
    return h, s, mx


def hsv2rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], 1)


def render(src, boxes, jit=None, seed=0):
    """src: HxWx3 uint8 source image; boxes: in src pixels. Pixels outside every box -> grey. jit: None or a strength
    name: each box's pixels get a colour change (overlaps: the smallest box decides, as painted largest first)."""
    Hh, W = src.shape[:2]
    out = np.full_like(src, GREY)
    lab = np.full((Hh, W), -1, np.int32)
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
    for i in order:
        x1, y1, x2, y2 = boxes[i]
        lab[y1:y2, x1:x2] = i
    keep = lab >= 0
    out[keep] = src[keep]
    if jit is None:
        return out
    hue, ls, lv, lc = JIT[jit]
    rng = np.random.default_rng(seed)
    g = rng.uniform(-0.5, 0.5, 4)                       # shared by the upload
    for i in range(len(boxes)):                         # one draw per box, in box order (deterministic)
        o = rng.uniform(-0.5, 0.5, 4)
        m = lab == i
        if not m.any():
            continue
        u = g + o                                       # each in [-1, 1]
        h, s, v = rgb2hsv(src[m].astype(np.float64) / 255)
        h = (h + u[0] * hue / 360) % 1.0
        s = np.clip(s * np.exp(u[1] * ls), 0, 1)
        v = np.clip(v * np.exp(u[2] * lv), 0, 1)
        rgb = hsv2rgb(h, s, v)
        mu = rgb.mean(0, keepdims=True)
        rgb = np.clip((rgb - mu) * np.exp(u[3] * lc) + mu, 0, 1)
        out[m] = np.round(rgb * 255).astype(np.uint8)
    return out


def save(arr, dst):
    from PIL import Image
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(arr).save(dst + ".tmp.jpg", quality=90)
    os.replace(dst + ".tmp.jpg", dst)


def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


# ---------------------------------------------------------------- jobs (one image each; run in parallel)

_CTX = {}


def _init(ctx):
    _CTX.update(ctx)


def _job(job):
    """job = (dst, src, det_frame or None, (w0, h0) of the detection frame, classes or None, jit, seed). -> kept share"""
    dst, src, dkey, wh0, classes, jit, seed = job
    img = load(src)
    Hh, W = img.shape[:2]
    w0, h0 = wh0
    bx = [b for b in (scaled(x, W / w0, Hh / h0, W, Hh)
                      for x in boxes_for(_CTX["det"][dkey], _CTX["cat"], w0, h0, _CTX["thr"], classes)) if b]
    out = render(img, bx, jit, seed)
    if not os.path.exists(dst):
        save(out, dst)
    return float((out != GREY).any(2).mean())


# ---------------------------------------------------------------- prep

def det_index(r, c):
    """(video, file) -> detections for HD-EPIC blurred frames; file -> detections for Charades blurred frames."""
    hd, ch = {}, {}
    for f, d in L.read_dets(r).items():
        p = os.path.normpath(f).split(os.sep)
        if len(p) >= 4 and p[-4] == "frames" and p[-3] == "blur":
            hd[(p[-2], p[-1])] = d
        elif len(p) >= 3 and p[-3] == "charades_link" and p[-2] == "blur":
            ch[p[-1]] = d
    return hd, ch


def self_check(r, a, hd, ch, cat, qs, plan, crows):
    """The renderer must rebuild existing objects-only images pixel for pixel (decoded JPEGs compared after encoding
    the rebuilt image the same way)."""
    from PIL import Image
    import io

    def same(arr, path):
        b = io.BytesIO()
        Image.fromarray(arr).save(b, "JPEG", quality=90)
        x = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB")).astype(int)
        y = np.asarray(Image.open(path).convert("RGB")).astype(int)
        return x.shape == y.shape and np.abs(x - y).max() <= 1

    bad, n = [], 0
    for q in qs[:20]:                                         # crops/objfull (agent_run.py objfull, 756 px)
        _, files = H.build(q, r, "blur", a.nframes, dense=a.dense)
        for j in (0, len(files) - 1):
            f = files[j]
            src = load(os.path.join(r, "crops", "full", q["id"], f"{j:03d}.jpg"))
            w0, h0 = Image.open(f).size
            Hh, W = src.shape[:2]
            key = (os.path.basename(os.path.dirname(f)), os.path.basename(f))
            n += 1
            if key not in hd:
                bad.append(f"no detections: {f}")
                continue
            bx = [b for b in (scaled(x, W / w0, Hh / h0, W, Hh) for x in boxes_for(hd[key], cat, w0, h0, a.thr, None)) if b]
            if not same(render(src, bx), A.obj_path(r, q["id"], j)):
                bad.append(A.obj_path(r, q["id"], j))
    for u in plan[:: max(1, len(plan) // 20)][:20]:          # frames/objonly (labels.py objonly, 448 px)
        v, t = u["frames"][0]
        f = os.path.join(r, "frames", "blur", v, f"{t:06d}.jpg")
        src = load(f)
        Hh, W = src.shape[:2]
        n += 1
        if (v, f"{t:06d}.jpg") not in hd:
            bad.append(f"no detections: {f}")
            continue
        bx = [b for b in (scaled(x, 1, 1, W, Hh) for x in boxes_for(hd[(v, f"{t:06d}.jpg")], cat, W, Hh, a.thr, None)) if b]
        if not same(render(src, bx), os.path.join(r, "frames", "objonly", v, f"{t:06d}.jpg")):
            bad.append(f)
    c = os.path.join(a.data, "charades_link")
    for row in crows[:: max(1, len(crows) // 20)][:20]:      # charades_link/objonly (labels.py objonly)
        name = f"{row['video']}_{row['k']}.jpg"
        src = load(os.path.join(c, "blur", name))
        Hh, W = src.shape[:2]
        n += 1
        if name not in ch:
            bad.append(f"no detections: {name}")
            continue
        bx = [b for b in (scaled(x, 1, 1, W, Hh) for x in boxes_for(ch[name], cat, W, Hh, a.thr, None)) if b]
        if not same(render(src, bx), os.path.join(c, "objonly", name)):
            bad.append(name)
    print(f"self-check: {n - len(bad)}/{n} existing objects-only images rebuilt exactly", flush=True)
    if bad:
        sys.exit(f"STOP: the renderer differs from the existing objects-only images, e.g. {bad[:3]}")


def prep(a):
    from PIL import Image
    r, c = H.root(a), os.path.join(a.data, "charades_link")
    plan = json.load(open(os.path.join(r, "upload_plan.json")))
    mine = os.path.join(r, "labels", "epic100_nouns.csv")
    if hashlib.md5(open(mine, "rb").read()).hexdigest() != plan["nouns_md5"]:
        # the mask depends only on each class's category: accept a different file if that mapping is identical
        theirs = os.path.join(r, "upload_plan_nouns.csv")
        if not os.path.exists(theirs) or hashlib.md5(open(theirs, "rb").read()).hexdigest() != plan["nouns_md5"]:
            sys.exit("STOP: the noun list differs from the plan's and data/hdepic/upload_plan_nouns.csv (the plan's copy) "
                     "is missing or not the plan's file")
        import csv
        cat_of = lambda f: {x["key"].strip(): x["category"] for x in csv.DictReader(open(f))}
        if cat_of(mine) != cat_of(theirs):
            sys.exit("STOP: the server's noun list maps classes to categories differently from the plan's")
        print("note: noun list files differ, but every class has the same category; continuing", flush=True)
    ups = plan["uploads"]
    hd, ch = det_index(r, c)
    cat = L.categories(r)
    qs = A.selected(a, r)
    ids = bool(getattr(a, "ids", None))
    if ids:                                                   # listed questions: non-pilot plan questions only
        pilot = {u["id"]: u for u in ups if not u["pilot"]}
        bad = [q["id"] for q in qs if q["id"] not in pilot]
        if bad:
            sys.exit(f"STOP: {len(bad)} listed questions are not non-pilot plan questions, e.g. {bad[:3]}")
        if a.form != "qobj":
            sys.exit("STOP: with --ids, prep makes only the qobj images (--form qobj)")
    else:
        pilot = {u["id"]: u for u in ups if u["pilot"]}
        if set(pilot) != {q["id"] for q in qs}:
            sys.exit(f"STOP: plan pilot questions ({len(pilot)}) differ from the selected questions ({len(qs)})")
    crows = json.load(open(os.path.join(c, "emb_siglip_objonly_bank_rows.json")))
    self_check(r, a, hd, ch, cat, qs, ups, crows)

    jobs, miss, meta = [], [], []
    for q in qs:                                              # (1) QA inputs, 756 px, from crops/full
        _, files = H.build(q, r, "blur", a.nframes, dense=a.dense)
        u = pilot[q["id"]]
        cls = None if u["fallback_all"] else u["classes"]
        n_all, n_cls, any_cls = [], [], 0
        for j, f in enumerate(files):
            key = (os.path.basename(os.path.dirname(f)), os.path.basename(f))
            src = os.path.join(r, "crops", "full", q["id"], f"{j:03d}.jpg")
            if key not in hd or not os.path.exists(src):
                miss.append(src)
                continue
            w0, h0 = Image.open(f).size
            n_all.append(len(boxes_for(hd[key], cat, w0, h0, a.thr, None)))
            kq = L.keep_boxes([x for x in hd[key] if x[0] in set(u["classes"])], cat, w0, h0, a.thr)   # no hands
            n_cls.append(len(kq))
            any_cls += bool(kq)
            for s in ([] if ids else JIT):
                jobs.append((os.path.join(r, "crops", f"objjit_{s}", q["id"], f"{j:03d}.jpg"), src, key, (w0, h0), None, s,
                             seed_of(q["id"], s)))
            jobs.append((os.path.join(r, "crops", "qobj", q["id"], f"{j:03d}.jpg"), src, key, (w0, h0), cls, None, 0))
        meta.append({"id": q["id"], "n_frames": len(files), "kept_per_frame": float(np.mean(n_all or [0])),
                     "kept_question_classes_per_frame": float(np.mean(n_cls or [0])),
                     "frames_with_question_class": any_cls / max(1, len(files)), "n_classes": len(u["classes"]),
                     "fallback_all": u["fallback_all"]})
    for u in ([] if ids else ups):                            # (2) linking inputs, 448 px, 2-second frames
        cls = None if u["fallback_all"] else u["classes"]
        for j, (v, t) in enumerate(u["frames"]):
            key = (v, f"{t:06d}.jpg")
            src = os.path.join(r, "frames", "blur", v, key[1])
            if key not in hd or not os.path.exists(src):
                miss.append(src)
                continue
            for s in JIT:
                jobs.append((os.path.join(r, "frames", "link4", f"objjit_{s}", u["id"], f"{j}.jpg"), src, key, None, None,
                             s, seed_of(u["id"], s)))
            jobs.append((os.path.join(r, "frames", "link4", "qobj", u["id"], f"{j}.jpg"), src, key, None, cls, None, 0))
    for row in ([] if ids else crows):                        # (3) Charades, per frame
        name = f"{row['video']}_{row['k']}.jpg"
        src = os.path.join(c, "blur", name)
        if name not in ch or not os.path.exists(src):
            miss.append(src)
            continue
        for s in JIT:
            jobs.append((os.path.join(c, f"objjit_{s}", name), src, ("ch", name), None, None, s, seed_of(name, s)))
    if miss:
        sys.exit(f"STOP: {len(miss)} source images or detections missing, e.g. {miss[:3]}")
    # detection-frame size: 448-px frames for HD-EPIC 2-s and Charades jobs = the source image itself
    det = dict(hd)
    det.update({("ch", k): v for k, v in ch.items()})
    fixed = []
    for dst, src, key, wh0, cls, jit, seed in jobs:
        if wh0 is None:
            wh0 = Image.open(src).size
        fixed.append((dst, src, key, wh0, cls, jit, seed))
    todo = [j for j in fixed if not os.path.exists(j[0])]
    print(f"prep: {len(fixed)} images planned, {len(todo)} to write, {a.workers} workers", flush=True)
    kept = {}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=({"det": det, "cat": cat, "thr": a.thr},)) as ex:
        for i, (j, k) in enumerate(zip(todo, ex.map(_job, todo, chunksize=64))):
            sp = j[0].split(os.sep)
            form = ("QA 756px " + sp[-3]) if "crops" in sp else ("linking 448px " + sp[-3]) if "link4" in sp else ("Charades " + sp[-2])
            kept.setdefault(form, []).append(k)
            if (i + 1) % 5000 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    for form, k in sorted(kept.items()):
        print(f"  {form}: {len(k)} written, kept area median {100 * np.median(k):.1f}%, all grey {100 * np.mean(np.array(k) == 0):.1f}%")
    still = [j[0] for j in fixed if not os.path.exists(j[0])]
    if still:
        sys.exit(f"STOP: {len(still)} images not written, e.g. {still[:3]}")
    with open(P.res_path(a, f"qmeta_{P.tag(a)}.jsonl"), "w") as fo:
        for m in meta:
            fo.write(json.dumps(m) + "\n")
    print(f"prep done: all {len(fixed)} images present; question meta for {len(meta)} questions", flush=True)


# ---------------------------------------------------------------- qa

def qa(a):
    if a.max_pixels < P.FULL_SIDE ** 2:
        a.max_pixels = P.FULL_SIDE ** 2
    r, vlm = H.root(a), P.VLM(a)
    fo, done, _l = P.open_out(P.res_path(a, f"qa_{P.mname(a)}_crop{a.form}_{P.tag(a)}.jsonl"))
    qs = A.selected(a, r)
    ref = P.res_path(a, f"qa_Qwen2.5-VL-7B-Instruct_cropfull_{P.tag(a)}.jsonl")
    if not os.path.exists(ref):                               # --ids run: no full-frame answers; objects-only has n_tokens
        ref = P.res_path(a, f"qa_Qwen2.5-VL-7B-Instruct_cropobjfull_{P.tag(a)}.jsonl")
    ref = P.read_jsonl(ref) if os.path.exists(ref) else {}
    qs = sorted(qs, key=lambda q: -ref.get(q["id"], {}).get("n_tokens", 0))     # largest input first
    skipped = 0
    for q in qs:
        if q["id"] in done:
            continue
        got = P.crop_inputs(a, r, q, {}, "full")
        if got is None:
            skipped += 1
            continue
        content, cfiles, _ = got
        files = [os.path.join(r, "crops", a.form, q["id"], f"{j:03d}.jpg") for j in range(len(cfiles))]
        if not all(os.path.exists(f) for f in files):
            skipped += 1
            continue
        p, mass, ntok = A.letters_last(vlm, content, files)
        fo.write(json.dumps({"id": q["id"], "prototype": q["prototype"], "video": H.first_video(q), "form": f"crop{a.form}",
                             "pred": int(p.argmax()), "gold": q["correct_idx"], "probs": p.round(4).tolist(),
                             "letter_mass": round(mass, 4), "n_frames": len(files), "n_tokens": ntok,
                             "max_pixels": a.max_pixels}) + "\n")
        fo.flush()
    if skipped:
        sys.exit(f"STOP: {skipped} questions skipped: crops/{a.form} images missing (run prep first)")


# ---------------------------------------------------------------- embed

def embed(a):
    from PIL import Image
    r, c = H.root(a), os.path.join(a.data, "charades_link")
    plan = json.load(open(os.path.join(r, "upload_plan.json")))["uploads"]
    if a.mock:
        model = proc = None
        dev = "cpu"
    else:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        proc = AutoImageProcessor.from_pretrained(H.BACKBONES["siglip"])
        model = AutoModel.from_pretrained(H.BACKBONES["siglip"]).to(dev).eval()

    def feats(paths):
        if model is None:
            e = np.random.default_rng(len(paths)).normal(size=(len(paths), 768))
            return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float16)
        import torch
        E = []
        for i in range(0, len(paths), 64):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + 64]]
            with torch.no_grad():
                e = model.get_image_features(pixel_values=proc(images=ims, return_tensors="pt")["pixel_values"].to(dev))
            E.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
        return np.concatenate(E)

    for form in ("objjit_mild", "objjit_strong", "qobj"):
        out = os.path.join(r, f"emb_siglip_link4_{form}.npz")
        if os.path.exists(out):
            print("exists:", out, flush=True)
            continue
        rows = [(u["id"], j, v, t) for u in plan for j, (v, t) in enumerate(u["frames"])]
        paths = [os.path.join(r, "frames", "link4", form, uid, f"{j}.jpg") for uid, j, _, _ in rows]
        miss = [p for p in paths if not os.path.exists(p)]
        if miss:
            sys.exit(f"STOP: {len(miss)} linking images missing, e.g. {miss[:2]}")
        np.savez(out, uid=np.array([x[0] for x in rows]), j=np.array([x[1] for x in rows]),
                 vid=np.array([x[2] for x in rows]), t=np.array([x[3] for x in rows]), e=feats(paths))
        print(f"wrote {out}: {len(rows)} frames", flush=True)
    crows = json.load(open(os.path.join(c, "emb_siglip_objonly_bank_rows.json")))
    for s in JIT:
        out = os.path.join(c, f"emb_siglip_objjit_{s}_bank.npz")
        if os.path.exists(out):
            print("exists:", out, flush=True)
            continue
        paths = [os.path.join(c, f"objjit_{s}", f"{x['video']}_{x['k']}.jpg") for x in crows]
        miss = [p for p in paths if not os.path.exists(p)]
        if miss:
            sys.exit(f"STOP: {len(miss)} Charades images missing, e.g. {miss[:2]}")
        np.savez(out, e=feats(paths), subject=np.array([x["subject"] for x in crows]),
                 video=np.array([x["video"] for x in crows]), k=np.array([x["k"] for x in crows]))
        print(f"wrote {out}: {len(paths)} frames", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "qa", "embed"])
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
    ap.add_argument("--form", choices=QA_FORMS, default="objjit_mild")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ids", default=None, help="explicit question list (hdepic.select --ids)")
    names = ap._actions[1].choices
    argv = sys.argv[1:]
    argv = [x for x in argv if x in names][:1] + [x for i, x in enumerate(argv) if not (x in names and i == next(j for j, y in enumerate(argv) if y in names))]
    a = ap.parse_args(argv)
    {"prep": prep, "qa": qa, "embed": embed}[a.cmd](a)
