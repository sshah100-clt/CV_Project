"""HD-EPIC long-video pilot: one home at a time, frames kept small, raw videos deleted.

HD-EPIC (Perrett et al., CVPR 2025): 9 participants (P01-P09), each filming their own kitchen on
>= 3 days. Videos on data.bris (CC BY-NC 4.0 per readme.txt), questions on GitHub (5 choices).

    python hdepic.py listing  --data DIR --homes P01                 # sizes only, nothing downloaded
    python hdepic.py download --data DIR --homes P01                 # all P01 videos + all questions
    python hdepic.py download --data DIR --homes P02 P03 --per_home 2   # 2 smallest videos (different days)
    python hdepic.py frames   --data DIR --homes P01                 # 1 frame/s, 448 px, raw + face blur (keep videos)
    python hdepic.py dense    --data DIR --homes P01                 # exact-time frames for windows < budget
    CUDA_VISIBLE_DEVICES=0 python hdepic.py qa --data DIR --model Qwen/Qwen2.5-VL-7B-Instruct --homes P01 --dense
    python hdepic.py link     --data DIR --backbone siglip           # cross-day linkage, K = 4 homes
    python hdepic.py report   --data DIR

Check 1 (qa): does a larger model answer long-video questions better than the 3B edge model?
Check 2 (link): does a frame from one day link to the same kitchen's frames from OTHER days?
"""
import os
import re
import sys
import json
import glob
import fcntl
import random
import argparse
import subprocess
import urllib.request

import numpy as np

BRIS = "https://data.bris.ac.uk/datasets/3cqb5b81wk2dc2379fx1mrxh47/Videos"
GH_API = "https://api.github.com/repos/hd-epic/hd-epic-annotations/contents/vqa-benchmark"
GH_RAW = "https://raw.githubusercontent.com/hd-epic/hd-epic-annotations/main/vqa-benchmark"
LETTERS = ["A", "B", "C", "D", "E"]
HERE = os.path.dirname(os.path.abspath(__file__))


def root(args):
    return os.path.join(args.data, "hdepic")


def home_of(vid):
    return vid.split("-")[0]


def day_of(vid):
    return vid.split("-")[1]


def secs(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def hms(t):
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


# ---------------------------------------------------------------- download

def listing(args, quiet=False):
    """Video names and byte sizes per home, parsed from the data.bris directory page."""
    out = {}
    for h in args.homes:
        html = urllib.request.urlopen(f"{BRIS}/{h}/", timeout=60).read().decode()
        rows = re.findall(r'<a href="(P\d\d-\d+-\d+\.mp4)">[^<]*</a></td>\s*<td>[^<]*</td>\s*<td>(\d+)</td>', html)
        out[h] = {name[:-4]: int(size) for name, size in rows}
        if not out[h]:
            sys.exit(f"{h}: no videos found in {BRIS}/{h}/ (page format changed?)")
        if not quiet:
            days = sorted({day_of(v) for v in out[h]})
            print(f"{h}: {len(out[h])} videos, {sum(out[h].values()) / 1e9:.1f} GB, {len(days)} days")
    return out


def pick(videos, per_home):
    """per_home smallest videos, each from a different day when possible (needed for cross-day linkage)."""
    if not per_home:
        return sorted(videos)
    by_day = {}
    for v, s in sorted(videos.items(), key=lambda x: x[1]):
        by_day.setdefault(day_of(v), v)
    first = sorted(by_day.values(), key=videos.get)[:per_home]
    rest = [v for v in sorted(videos, key=videos.get) if v not in first]
    return sorted(first + rest[: per_home - len(first)])


def download(args):
    r = root(args)
    os.makedirs(os.path.join(r, "vqa"), exist_ok=True)
    for f in json.load(urllib.request.urlopen(GH_API, timeout=60)):  # questions: ~30 small json files
        dst = os.path.join(r, "vqa", f["name"])
        if f["name"].endswith(".json") and not (os.path.exists(dst) and os.path.getsize(dst) == f["size"]):
            urllib.request.urlretrieve(f"{GH_RAW}/{f['name']}", dst)
    print("questions:", len(glob.glob(os.path.join(r, "vqa", "*.json"))), "files", flush=True)
    for h, videos in listing(args).items():
        os.makedirs(os.path.join(r, "videos", h), exist_ok=True)
        json.dump(videos, open(os.path.join(r, "videos", h, "sizes.json"), "w"))  # frames() only reads complete files
        todo = pick(videos, args.per_home)
        print(f"{h}: downloading {len(todo)} videos, {sum(videos[v] for v in todo) / 1e9:.1f} GB", flush=True)
        for v in todo:
            dst = os.path.join(r, "videos", h, v + ".mp4")
            if os.path.exists(os.path.join(r, "frames", "raw", v, "done.json")):
                continue  # already extracted (video may have been deleted)
            if os.path.exists(dst) and os.path.getsize(dst) == videos[v]:
                continue
            if os.path.exists(dst) and os.path.getsize(dst) > videos[v]:
                os.remove(dst)  # corrupt partial file; resume impossible
            subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-", "-o", dst, f"{BRIS}/{h}/{v}.mp4"], check=True)
            if os.path.getsize(dst) != videos[v]:
                sys.exit(f"{v}: size {os.path.getsize(dst)} != listed {videos[v]}")
            print("  ok", v, flush=True)


# ---------------------------------------------------------------- frames

def blur_boxes(img, boxes, max_side):
    """Pixelate face boxes (enlarged 1.5x, as in charades_link.blur_faces). Boxes wider than max_side x the
    short image side are skipped: in egocentric video the wearer's own face is never visible, and such large
    'faces' were detector false positives (e.g. fridge magnets) that wiped out a third of the frame."""
    import cv2
    h, w = img.shape[:2]
    out, n = img.copy(), 0
    for x, y, bw, bh in boxes:
        if max(bw, bh) > max_side * min(h, w):
            continue
        cx, cy, sd = x + bw / 2, y + bh / 2, 1.5 * max(bw, bh)
        x1, y1, x2, y2 = int(max(0, cx - sd / 2)), int(max(0, cy - sd / 2)), int(min(w, cx + sd / 2)), int(min(h, cy + sd / 2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        small = cv2.resize(out[y1:y2, x1:x2], (4, 4), interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST), (0, 0), 3)
        n += 1
    return out, n


def save_frame(img, det, args, r, v, name):
    """Resize to --size short side, write raw and face-blurred copies. Returns (original short side, faces found)."""
    import cv2
    orig = min(img.shape[:2])
    s = args.size / orig
    det.setInputSize((img.shape[1], img.shape[0]))  # detect at full resolution
    boxes = det.detect(img)[1]
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    blurred, nf = blur_boxes(img, [] if boxes is None else boxes[:, :4] * s, args.face_max)
    cv2.imwrite(os.path.join(r, "frames", "raw", v, name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(r, "frames", "blur", v, name), blurred, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return orig, nf


def face_detector(args):
    import cv2
    return cv2.FaceDetectorYN.create(os.path.join(args.data, "models/face_detection_yunet_2023mar.onnx"), "", (320, 320),
                                     score_threshold=args.face_score)


def frames(args):
    """One frame per second (the frame nearest t + 0.5 s), short side --size px; raw and face-blurred copies."""
    import cv2
    det = face_detector(args)
    r = root(args)
    for h in args.homes:
        sizes_f = os.path.join(r, "videos", h, "sizes.json")
        sizes = json.load(open(sizes_f)) if os.path.exists(sizes_f) else {}
        for path in sorted(glob.glob(os.path.join(r, "videos", h, "*.mp4"))):
            v = os.path.basename(path)[:-4]
            done = os.path.join(r, "frames", "raw", v, "done.json")
            if os.path.getsize(path) != sizes.get(v):
                print(f"  {v}: incomplete or unknown download, skipped (rerun download)", flush=True)
                continue
            if not os.path.exists(done):
                for var in ("raw", "blur"):
                    os.makedirs(os.path.join(r, "frames", var, v), exist_ok=True)
                cap = cv2.VideoCapture(path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                targets = {int(round((t + 0.5) * fps)): t for t in range(int(n / fps))}
                saved, faces, i, orig = 0, 0, 0, None
                while i <= max(targets, default=-1):
                    if not cap.grab():
                        break
                    if i in targets:
                        ok, img = cap.retrieve()
                        if ok:
                            orig, nf = save_frame(img, det, args, r, v, f"{targets[i]:06d}.jpg")
                            faces += nf > 0
                            saved += 1
                    i += 1
                if not targets or saved < 0.98 * len(targets):
                    print(f"  {v}: only {saved}/{len(targets)} frames decoded; video kept, check it", flush=True)
                    continue
                json.dump({"seconds": saved, "fps": fps, "frames_with_face": faces, "orig_short_side": orig}, open(done, "w"))
                print(f"  {v}: {saved} s, {faces} frames with a detected face", flush=True)
            if args.delete:
                os.remove(path)


def have(r, v):
    """Seconds of extracted frames for video v (0 if not extracted)."""
    p = os.path.join(r, "frames", "raw", v, "done.json")
    return json.load(open(p))["seconds"] if os.path.exists(p) else 0


# ---------------------------------------------------------------- QA

def questions(r):
    qs = []
    for f in sorted(glob.glob(os.path.join(r, "vqa", "*.json"))):
        proto = os.path.basename(f)[:-5]
        for qid, q in json.load(open(f)).items():
            q["id"], q["prototype"] = qid, proto
            qs.append(q)
    return qs


_SIZE = {}


def size_of(path):
    """Short side of a saved frame (all frames of a run share it)."""
    d = os.path.dirname(path)
    if d not in _SIZE:
        import cv2
        _SIZE[d] = min(cv2.imread(path).shape[:2])
    return _SIZE[d]


TIME = r"<TIME (\d+:\d+:[\d.]+) ((?:video|image) \d+)>"


# Axis order of <BBOX a b c d> in the HD-EPIC annotations. The official eval prompt (hd-epic/hd-epic-vqa-eval)
# says "(ymin, xmin, ymax, xmax)"; confirm with src/bbox_check.py. build() rewrites boxes to x1 y1 x2 y2.
BBOX_ORDER = "yxyx"

DENSE_FPS = 4  # frame rate inside evidence windows shorter than the per-video frame budget (in seconds)


def dense_name(t):
    return f"d{int(round(t * 1000)):09d}.jpg"  # exact time in ms; 1-per-second frames are NNNNNN.jpg


def hmsf(t):
    d = int(round(t * 10))  # tenths of a second, rounded once (13.96 -> 00:00:14.0)
    return f"{hms(d // 10)}.{d % 10}"


ASK = "Answer with one letter: A, B, C, D or E."


def build(q, r, variant, nframes, per_choice=4, dense=False, collect=False, ask=ASK):
    """Frames and interleaved text for one question, or None if a needed video is not extracted.
    Video inputs share nframes (uniform over [start, end] or the whole video); image inputs get 1 frame.
    Each frame is labelled with its input name and time, so <TIME ...> tags in the question can be used.
    dense: a window shorter than its frame budget (e.g. a 0.8 s action) is sampled at DENSE_FPS from exact times
    (frames made by the `dense` command); without them it falls back to the 1-per-second frames.
    collect: return the list of (video, time) dense frames this question needs instead of a prompt."""
    vids = [k for k in q["inputs"] if k.startswith("video")]
    per = max(1, nframes // max(1, len(vids)))
    tagged = {}  # moments the question points to, e.g. <TIME 00:01:45.333 video 1>: always shown
    for t, k in re.findall(TIME, q["question"]):
        tagged.setdefault(k, set()).add(secs(t))
    # Localization questions give each CHOICE as times ("<TIME a> to <TIME b>"); show the middle of every
    # range (or the single time) of every choice, at most per_choice per choice, so all choices are treated alike.
    for c in q["choices"]:
        pts = [((secs(a) + secs(b)) / 2, ka) for a, ka, b, kb in re.findall(TIME + r" to " + TIME, str(c)) if ka == kb]
        if not pts:
            pts = [(secs(a), k) for a, k in re.findall(TIME, str(c))]
        for t, k in [pts[int(i)] for i in np.linspace(0, len(pts) - 1, min(per_choice, len(pts)))] if pts else []:
            tagged.setdefault(k, set()).add(t)
    content, ims, need = [], [], []
    for k, inp in q["inputs"].items():
        n = have(r, inp["id"])
        if not n:
            return None
        if dense and k.startswith("video") and "start_time" in inp:
            a, b = secs(inp["start_time"]), secs(inp["end_time"])
            if b - a < per:  # short window: exact times at DENSE_FPS, at least 2 frames
                k_n = min(per, max(2, int(np.ceil((b - a) * DENSE_FPS))))
                tf = [min(t, n - 0.01) for t in np.linspace(a, b, k_n + 2)[1:-1]]
                need += [(inp["id"], t) for t in tf]
                files = [os.path.join(r, "frames", variant, inp["id"], dense_name(t)) for t in tf]
                if collect or all(os.path.exists(f) for f in files):
                    extra = sorted({min(int(t), n - 1) for t in tagged.get(k, [])})
                    content.append({"type": "text", "text": f"{k}:"})
                    for t, f in sorted([(t, f) for t, f in zip(tf, files)] +
                                       [(t, os.path.join(r, "frames", variant, inp["id"], f"{t:06d}.jpg")) for t in extra]):
                        content += [{"type": "text", "text": f"[{k}, {hmsf(t)}]"}, {"type": "image"}]
                        ims.append(f)
                    continue
        if k.startswith("image"):
            ts = [secs(inp["time"])]
        else:
            a = secs(inp["start_time"]) if "start_time" in inp else 0.0
            b = secs(inp["end_time"]) if "end_time" in inp else float(n)
            ts = sorted({min(int(t), n - 1) for t in np.linspace(a, b, per + 2)[1:-1]}) if b - a > 1 else [min(int(a), n - 1)]
            ts = sorted(set(ts) | {min(int(t), n - 1) for t in tagged.get(k, [])})
        content.append({"type": "text", "text": f"{k}:"})
        for t in ts:
            t = min(int(t), n - 1)
            content += [{"type": "text", "text": f"[{k}, {hms(t)}]"}, {"type": "image"}]
            ims.append(os.path.join(r, "frames", variant, inp["id"], f"{t:06d}.jpg"))
    if collect:
        return need
    first = json.load(open(os.path.join(r, "frames", "raw", next(iter(q["inputs"].values()))["id"], "done.json")))
    scale = size_of(ims[0]) / (first.get("orig_short_side") or 1408)  # HD-EPIC boxes are in original pixels
    def box(m):  # HD-EPIC stores (ymin, xmin, ymax, xmax); the prompt (and Qwen) use x1 y1 x2 y2
        v = [float(x) * scale for x in m.group(1).split()]
        if BBOX_ORDER == "yxyx":
            v = [v[1], v[0], v[3], v[2]]
        return "<BBOX " + " ".join(f"{x:.0f}" for x in v) + ">"
    question = re.sub(r"<BBOX ([\d. ]+)>", box, q["question"])
    opts = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, q["choices"]))
    content.append({"type": "text", "text": "These are frames from egocentric kitchen videos, labelled with their time. "
                                            "<BBOX x1 y1 x2 y2> gives pixel coordinates in the frame at that time.\n"
                                            f"Question: {question}\n{opts}\n{ask}"})
    return content, ims


def split_of(vid):
    """Fixed split by VIDEO (same footage never in both): ~30% dev (pilot, tuning), ~70% test (final)."""
    import hashlib
    return "dev" if int(hashlib.md5(vid.encode()).hexdigest(), 16) % 10 < 3 else "test"


def first_video(q):
    return next(iter(q["inputs"].values()))["id"]


def select(args, r):
    """Questions whose videos are all extracted and all in --split, at most --per_type per question type
    (seeded), shuffled. --ids FILE: exactly the questions listed (one id per line, file order; homes, split and
    per_type are ignored); STOP if any of them cannot be built."""
    if getattr(args, "ids", None):
        want = [x.strip() for x in open(args.ids) if x.strip()]
        byid = {q["id"]: q for q in questions(r)}
        miss = [k for k in want if k not in byid]
        bad = [k for k in want if k in byid and build(byid[k], r, args.variant, args.nframes) is None]
        if miss or bad:
            sys.exit(f"STOP: --ids {args.ids}: {len(miss)} ids unknown, {len(bad)} without extracted frames, "
                     f"e.g. {(miss + bad)[:3]}")
        print(len(want), f"questions selected from {args.ids}", flush=True)
        return [byid[k] for k in want][: args.limit]
    qs = [q for q in questions(r) if {home_of(i["id"]) for i in q["inputs"].values()} <= set(args.homes)]
    if args.split != "all":
        qs = [q for q in qs if {split_of(i["id"]) for i in q["inputs"].values()} == {args.split}]
    qs = [q for q in qs if build(q, r, args.variant, args.nframes) is not None]
    by = {}
    for q in qs:
        by.setdefault(q["prototype"], []).append(q)
    out = []
    for p in sorted(by):
        random.Random(p).shuffle(by[p])
        out += by[p][: args.per_type]
    random.Random(0).shuffle(out)
    print(len(out), f"questions selected ({args.split} split) from", len(qs), "available:",
          ", ".join(f"{p} {min(len(v), args.per_type)}/{len(v)}" for p, v in sorted(by.items())), flush=True)
    return out[: args.limit]


def dense(args):
    """Exact-time frames for the short evidence windows of the selected questions (needs the kept .mp4 files)."""
    import cv2
    det, r = face_detector(args), root(args)
    want = {}
    for q in select(args, r):
        for v, t in build(q, r, args.variant, args.nframes, dense=True, collect=True):
            want.setdefault(v, set()).add(t)
    made = missing = 0
    for v, ts in sorted(want.items()):
        path = os.path.join(r, "videos", home_of(v), v + ".mp4")
        todo = [t for t in sorted(ts) if not os.path.exists(os.path.join(r, "frames", "blur", v, dense_name(t)))]
        if not todo:
            continue
        if not os.path.exists(path):
            missing += len(todo)
            continue
        cap = cv2.VideoCapture(path)  # one sequential pass (seeking per frame is slow on long H.264 videos)
        fps = cap.get(cv2.CAP_PROP_FPS)
        idx = {}
        for t in todo:
            idx.setdefault(int(round(t * fps)), []).append(t)
        i, last = 0, max(idx)
        while i <= last and cap.grab():
            if i in idx:
                ok, img = cap.retrieve()
                for t in idx.pop(i):
                    if ok:
                        save_frame(img, det, args, r, v, dense_name(t))
                        made += 1
            i += 1
        missing += sum(len(x) for x in idx.values())
    print(f"dense frames: {made} written, {missing} could not be made (video missing or unreadable; those "
          f"questions fall back to 1-per-second frames)", flush=True)


def qa(args):
    import torch
    from PIL import Image
    r = root(args)
    qs = select(args, r)
    if args.dry:
        for q in qs[:3]:
            c, ims = build(q, r, args.variant, args.nframes, dense=args.dense)
            print(q["prototype"], len(ims), "frames\n", " ".join(x.get("text", "<img>") for x in c)[:800], "\n")
        return
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa").eval()
    proc = AutoProcessor.from_pretrained(args.model, min_pixels=64 * 28 * 28, max_pixels=args.max_pixels)
    ids = [proc.tokenizer.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    if getattr(args, "ids", None):       # explicit question list: same name rule as pilot.tag (never the pilot file)
        tg = f"f{args.nframes}{'_dense' if args.dense else ''}_{os.path.splitext(os.path.basename(args.ids))[0]}"
    else:
        tg = f"f{args.nframes}_pt{args.per_type}{'_dense' if args.dense else ''}_{args.split}"
    path = os.path.join(r, "results", f"qa_{os.path.basename(args.model)}_{args.variant}_{tg}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock = open(path + ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"{path} is already being written by another process")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            try:
                done.add(json.loads(l)["id"])
            except (ValueError, KeyError):
                pass
    import time
    t0, n_new, todo = time.time(), 0, sum(q["id"] not in done for q in qs)
    with open(path, "a") as fo:
        for q in qs:
            if q["id"] in done:
                continue
            if n_new and n_new % 50 == 0:
                rate = (time.time() - t0) / n_new
                print(f"{n_new}/{todo} done, {rate:.2f} s/question, about {rate * (todo - n_new) / 60:.0f} min left", flush=True)
            n_new += 1
            content, files = build(q, r, args.variant, args.nframes, dense=args.dense)
            ims = [Image.open(f).convert("RGB") for f in files]
            text = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
            x = proc(text=[text], images=ims, return_tensors="pt").to(model.device)
            with torch.no_grad():
                full = torch.softmax(model(**x).logits[0, -1].float(), 0)
            p = (full[ids] / full[ids].sum()).cpu().numpy()
            fo.write(json.dumps({"id": q["id"], "prototype": q["prototype"], "video": first_video(q),
                                 "home": sorted({home_of(i["id"]) for i in q["inputs"].values()}),
                                 "pred": int(p.argmax()), "gold": q["correct_idx"], "probs": p.round(4).tolist(),
                                 "letter_mass": round(float(full[ids].sum()), 4), "n_frames": len(ims),
                                 "n_tokens": int(x["input_ids"].shape[1]),
                                 "dense_frames": sum(os.path.basename(f).startswith("d") for f in files)}) + "\n")
            fo.flush()


def cluster_ci(values, clusters, n=2000, seed=0):
    """Mean and 95% interval, resampling CLUSTERS (videos or homes) with replacement, not single items:
    items of one cluster are correlated, so an item-level bootstrap gives intervals that are too narrow."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    keys = sorted(set(clusters.tolist()))
    sums = np.array([values[clusters == k].sum() for k in keys])
    cnts = np.array([(clusters == k).sum() for k in keys])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(keys), len(keys))
        bs.append(sums[i].sum() / cnts[i].sum())
    return values.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---------------------------------------------------------------- linkage

BACKBONES = {"siglip": "google/siglip-base-patch16-224", "clip": "openai/clip-vit-base-patch16",
             "dinov2": "facebook/dinov2-base"}


def embed(args):
    """Embeddings of every --step-th second of every extracted video (cached per backbone, variant, step)."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    r = root(args)
    out = os.path.join(r, f"emb_{args.backbone}_{args.variant}_s{args.step}.npz")
    vids = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(r, "frames", "raw", "*", "done.json")))
    if os.path.exists(out):
        z = np.load(out)
        if sorted(set(z["vid"])) == vids:
            return z["vid"], z["t"], z["e"]
    keys = [(v, t) for v in vids for t in range(0, have(r, v), args.step)]
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(BACKBONES[args.backbone])
    model = AutoModel.from_pretrained(BACKBONES[args.backbone]).to(dev).eval()
    E = []
    for i in range(0, len(keys), 64):
        ims = [Image.open(os.path.join(r, "frames", args.variant, v, f"{t:06d}.jpg")).convert("RGB") for v, t in keys[i:i + 64]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
        with torch.no_grad():
            if args.backbone == "dinov2":
                hdn = model(pixel_values=x).last_hidden_state
                e = torch.cat([hdn[:, 0], hdn[:, 1:].mean(1)], 1)
            else:
                e = model.get_image_features(pixel_values=x)
        E.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    vid, t, e = np.array([k[0] for k in keys]), np.array([k[1] for k in keys]), np.concatenate(E)
    np.savez(out, vid=vid, t=t, e=e)
    return vid, t, e


def link(args):
    vid, _, E = embed(args)
    res = link_eval(E, np.array([home_of(v) for v in vid]), np.array([day_of(v) for v in vid]), args.K,
                    args.episodes, (1, 2, 4, 8, 16), f"{args.backbone}/{args.variant}")
    os.makedirs(os.path.join(root(args), "results"), exist_ok=True)
    json.dump(res, open(os.path.join(root(args), "results", f"link_{args.backbone}_{args.variant}_K{args.K}.json"), "w"), indent=1)


def link_eval(E, home, day, K, episodes, ms, label, seed=0):
    """K-way cross-day linkage on L2-normalised rows of E (images or texts). Query: one item from day d of
    home h. Candidates: h's history = m items from h's OTHER days, plus K-1 other homes with m items each
    (exactly m for every candidate). Score = max cosine. Chance = 1/K. 95% interval: bootstrap over the
    QUERY HOME (episodes of one home are not independent)."""
    homes = sorted(set(home))
    days = {h: sorted(set(day[home == h])) for h in homes}
    ok = [h for h in homes if len(days[h]) >= 2]
    if len(homes) < K or not ok:
        sys.exit(f"need >= {K} homes and one with >= 2 days; have {len(homes)} homes, days: "
                 + ", ".join(f"{h}:{len(days[h])}" for h in homes))
    rng = np.random.default_rng(seed)
    res = {"homes": {h: len(days[h]) for h in homes}, "K": K, "episodes": episodes, "rank1": {}}
    for m in ms:
        hits, qh, skipped = [], [], 0
        while len(hits) < episodes:
            h = rng.choice(ok)
            d = rng.choice(days[h])
            q = rng.choice(np.where((home == h) & (day == d))[0])
            others = rng.choice([g for g in homes if g != h], K - 1, replace=False)
            pools = [np.where((home == h) & (day != d))[0]] + [np.where(home == g)[0] for g in others]
            if min(len(p) for p in pools) < m:  # every candidate gets exactly m frames (max over more frames is easier)
                skipped += 1
                if skipped > 50 * episodes:
                    print(f"{label} m={m}: too few items per home, stopped", flush=True)
                    break
                continue
            s = np.array([float((E[rng.choice(p, m, replace=False)] @ E[q]).max()) for p in pools])
            top = np.flatnonzero(s >= s.max() - 1e-9)  # ties (e.g. identical or empty texts) must not favour
            hits.append(float(0 in top) / len(top))    # the true home, which is candidate 0: count 1/#tied
            qh.append(h)
        if not hits:
            continue
        mean, lo, hi = cluster_ci(hits, qh)
        res["rank1"][m] = [round(100 * mean, 1), round(100 * lo, 1), round(100 * hi, 1)]
        print(f"{label} K={K} m={m:2d}: rank-1 {100 * mean:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (chance {100 / K:.0f}; "
              f"95% CI over {len(set(qh))} query homes; {skipped} draws skipped for too few items)", flush=True)
    return res


# ---------------------------------------------------------------- report

def report(args):
    """Accuracy with 95% intervals from a bootstrap over VIDEOS (questions about one video are correlated)."""
    rng = np.random.default_rng(0)
    vid_of = {q["id"]: first_video(q) for q in questions(root(args))}
    runs = {}
    for f in sorted(glob.glob(os.path.join(root(args), "results", "qa_*.jsonl"))):
        rows = {}
        for l in open(f):
            x = json.loads(l)
            rows[x["id"]] = x
        runs[os.path.basename(f)[3:-6]] = rows
    cats = lambda p: re.sub(r"_[a-z_]+$", "", p.replace("3d_perception", "3d").replace("fine_grained", "finegrained").replace("object_motion", "objectmotion"))
    for name, rows in runs.items():
        c = np.array([x["pred"] == x["gold"] for x in rows.values()], float)
        mean, lo, hi = cluster_ci(c, [vid_of[k] for k in rows])
        print(f"{name:50s} n={len(c):5d} acc {100 * mean:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (chance 20; "
              f"CI over {len(set(vid_of[k] for k in rows))} videos)")
        per = {}
        for x in rows.values():
            per.setdefault(cats(x["prototype"]), []).append(x["pred"] == x["gold"])
        print("    " + "  ".join(f"{k} {100 * np.mean(v):.0f} (n={len(v)})" for k, v in sorted(per.items())))
        print(f"    mean over categories {100 * np.mean([np.mean(v) for v in per.values()]):.1f} "
              "(HD-EPIC reports per-category accuracy; localization alone is 38% of all questions)")
    names = sorted(runs)
    for i, a in enumerate(names):  # paired differences on shared questions
        for b in names[i + 1:]:
            ids = sorted(set(runs[a]) & set(runs[b]))
            if len(ids) < 20:
                continue
            d = np.array([(runs[a][k]["pred"] == runs[a][k]["gold"]) - (runs[b][k]["pred"] == runs[b][k]["gold"]) for k in ids], float)
            mean, lo, hi = cluster_ci(d, [vid_of[k] for k in ids])
            print(f"{a} - {b}: {100 * mean:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] (n={len(ids)}, CI over videos)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["listing", "download", "frames", "dense", "qa", "link", "report"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--homes", nargs="+", default=["P01"])
    ap.add_argument("--per_home", type=int, default=0)       # download only the N smallest videos (different days)
    ap.add_argument("--size", type=int, default=448)         # frame short side in pixels
    ap.add_argument("--face_score", type=float, default=0.8)  # YuNet threshold (Charades used 0.5)
    ap.add_argument("--face_max", type=float, default=0.25)   # skip 'faces' larger than this x short side
    ap.add_argument("--delete", action="store_true")         # delete each mp4 once its frames are extracted
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--variant", default="blur", choices=["raw", "blur", "gated", "objonly"])  # gated: privacy-A gate (privacy3.py); objonly: labels.py objonly
    ap.add_argument("--nframes", type=int, default=32)       # frame budget per question (shared by its videos)
    ap.add_argument("--max_pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])  # fixed split by video
    ap.add_argument("--per_type", type=int, default=200)     # at most this many questions per question type (30 types)
    ap.add_argument("--dense", action="store_true")          # use exact-time frames in short windows (run `dense` first)
    ap.add_argument("--ids", default=None)                   # file of question ids: exactly these questions (select)
    ap.add_argument("--dry", action="store_true")            # print the first prompts, no model
    ap.add_argument("--backbone", default="siglip", choices=BACKBONES)
    ap.add_argument("--step", type=int, default=2)           # embed every 2nd second
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=2000)
    names = ap._actions[1].choices  # the command may appear anywhere, even after --homes P01 P02 ...:
    argv = sys.argv[1:]             # move it to the front so --homes cannot swallow it
    argv = [x for x in argv if x in names][:1] + [x for i, x in enumerate(argv) if not (x in names and i == next(j for j, y in enumerate(argv) if y in names))]
    a = ap.parse_args(argv)
    {"listing": listing, "download": download, "frames": frames, "dense": dense, "qa": qa, "link": link,
     "report": report}[a.cmd](a)
