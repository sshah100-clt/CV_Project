"""Privacy-aware device agent, HD-EPIC P01 pilot: the new model outputs it needs (server, GPU). Nothing else is recomputed.

  objfull  objects-only images at high resolution: the whole frames at 756 px (crops/full: cut from the full-resolution
           video, face-blurred) with everything outside the kept object boxes grey (128). Same OWLv2 detections and the
           same keep rule as the 448-px objects-only images (labels.py keep_boxes, --thr 0.2): room parts, fixed
           appliances and boxes over 25% of the frame are greyed. Boxes are scaled from the 448-px frames. CPU.
           -> data/hdepic/crops/objfull/<question>/<j>.jpg (same file layout as crops/full)
  qa       a model answers from them. Prompt = crop_mode full (same frames, time labels, BBOX in 756-px coordinates);
           only the image files change. -> results/qa_<model>_cropobjfull_<tag>.jsonl (same fields as qa_crop)
  decide   the 3B chooses its own next step (the agent's decisions), from its saved answers:
             step 1  raw frames + question + its raw answer and confidence -> 1 answer now / 2 look again in more
                     detail on the device / 3 send the objects (room greyed) to the cloud
             step 2  after looking again (zoomed input of form z) + its zoomed answer and confidence -> 1 answer / 2 send
           Each step is asked once for each upload state of the home (many left / few left / none left; with none
           left the send option is not offered), so the replay can follow any upload cap exactly. The choice is read
           from the next-token probabilities of "1", "2", "3" (no text parsing). The raw and zoomed answers come from
           the saved runs (hdepic.py qa --variant raw, pilot.py qa_crop), so the agent states exactly the answers the
           replay scores. -> results/decide_<model>_<tag>[_s<i>of<n>].jsonl

    S="--data $D --homes P01 --split dev --per_type 30 --dense"
    python src/agent_run.py objfull $S
    python src/agent_run.py qa $S --model Qwen/Qwen2.5-VL-7B-Instruct
    python src/agent_run.py decide $S --model Qwen/Qwen2.5-VL-3B-Instruct [--shard 0 --nshards 3]
All model steps accept --mock (random outputs) for plumbing tests.
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hdepic as H   # noqa: E402
import pilot as P    # noqa: E402
import labels as L   # noqa: E402

ZOOMS = ("guided", "center", "full")          # zoomed inputs the device can look at (crops/<mode>)
STATES1 = ("many", "few", "none")
STATES2 = ("many", "few")                     # step 2 with none left: no choice (the zoomed answer is given)
UPLOAD_LINE = {"many": "This home has many uploads left.",
               "few": "This home has only a few uploads left."}
PRIVACY_LINE = "Each upload can help the cloud tell which home the video comes from."


def obj_path(r, qid, j):
    return os.path.join(r, "crops", "objfull", qid, f"{j:03d}.jpg")


def selected(a, r):
    qs = H.select(a, r)
    # the same questions as every earlier pilot run (checked against the 7B centre-crop answers, if present)
    ref = P.res_path(a, f"qa_Qwen2.5-VL-7B-Instruct_cropcenter_{P.tag(a)}.jsonl")
    if getattr(a, "ids", None):          # explicit question list: the list is the reference (hdepic.select checks it)
        return qs
    if os.path.exists(ref) and not a.mock:
        old = set(P.read_jsonl(ref))
        if {q["id"] for q in qs} != old:
            sys.exit(f"STOP: selected questions differ from {ref} ({len(qs)} vs {len(old)})")
    return qs


# ---------------------------------------------------------------- objects-only at high resolution

def objfull(a):
    from PIL import Image
    r = H.root(a)
    det, cat = L.read_dets(r), L.categories(r)
    by = {}                                   # (video, frame file) -> detections on the 448-px blurred frame
    for f, d in det.items():
        p = os.path.normpath(f).split(os.sep)
        if len(p) >= 4 and p[-4] == "frames" and p[-3] == "blur":
            by[(p[-2], p[-1])] = d
    qs = selected(a, r)
    made = have = gray = 0
    area, miss_crop, miss_det = [], [], []
    for q in qs:
        _, files = H.build(q, r, "blur", a.nframes, dense=a.dense)
        for j, f in enumerate(files):
            src, dst = os.path.join(r, "crops", "full", q["id"], f"{j:03d}.jpg"), obj_path(r, q["id"], j)
            key = (os.path.basename(os.path.dirname(f)), os.path.basename(f))
            if not os.path.exists(src):
                miss_crop.append(src)
                continue
            if key not in by:
                miss_det.append(f)
                continue
            w0, h0 = Image.open(f).size       # detection coordinates: the 448-px blurred frame
            im = Image.open(src).convert("RGB")
            W, Hh = im.size
            sx, sy = W / w0, Hh / h0
            out = Image.new("RGB", (W, Hh), (128, 128, 128))
            mask = np.zeros((Hh, W), bool)
            for x1, y1, x2, y2 in L.keep_boxes(by[key], cat, w0, h0, a.thr):
                x1, y1 = int(max(0, np.floor(x1 * sx))), int(max(0, np.floor(y1 * sy)))
                x2, y2 = int(min(W, np.ceil(x2 * sx))), int(min(Hh, np.ceil(y2 * sy)))
                if x2 > x1 and y2 > y1:
                    out.paste(im.crop((x1, y1, x2, y2)), (x1, y1))
                    mask[y1:y2, x1:x2] = True
            gray += not mask.any()
            area.append(mask.mean())
            if os.path.exists(dst):
                have += 1
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            out.save(dst + ".tmp.jpg", quality=90)
            os.replace(dst + ".tmp.jpg", dst)
            made += 1
    print(f"objects-only 756 px: {len(qs)} questions, {made} images written, {have} already there; all grey {gray} "
          f"({100 * gray / max(1, len(area)):.1f}%); kept area median {100 * np.median(area or [0]):.1f}% of the frame "
          "(448-px objects-only: 15.9%, all grey 1.2%)", flush=True)
    if miss_crop or miss_det:
        sys.exit(f"STOP: {len(miss_crop)} full-frame crops missing (e.g. {miss_crop[:1]}), {len(miss_det)} frames "
                 f"without detections (e.g. {miss_det[:1]})")


def letters_last(vlm, content, files):
    """pilot.VLM.letters, but the model computes the output scores for the last position only (logits_to_keep=1;
    the same numbers, checked on a small Qwen2.5-VL: max difference 1e-7). The full-sequence scores of a 7B on 32
    images at 756 px need about 8 GB more and ran out of memory on a 24 GB card."""
    if vlm.mock:
        return vlm.letters(content, files)
    x = vlm._inputs(content, files)
    with vlm.torch.no_grad():
        full = vlm.torch.softmax(vlm.model(**x, logits_to_keep=1).logits[0, -1].float(), 0)
    p = (full[vlm.ids] / full[vlm.ids].sum()).cpu().numpy()
    return p, float(full[vlm.ids].sum()), int(x["input_ids"].shape[1])


def qa(a):
    if a.max_pixels < P.FULL_SIDE ** 2:       # as qa_crop --crop_mode full: the 756-px images are not downscaled
        a.max_pixels = P.FULL_SIDE ** 2
    r, vlm = H.root(a), P.VLM(a)
    fo, done, _l = P.open_out(P.res_path(a, f"qa_{P.mname(a)}_cropobjfull_{P.tag(a)}.jsonl"))
    skipped = 0
    for q in selected(a, r):
        if q["id"] in done:
            continue
        got = P.crop_inputs(a, r, q, {}, "full")
        if got is None:
            skipped += 1
            continue
        content, cfiles, _ = got
        ofiles = [obj_path(r, q["id"], j) for j in range(len(cfiles))]
        if not all(os.path.exists(f) for f in ofiles):
            skipped += 1
            continue
        p, mass, ntok = letters_last(vlm, content, ofiles)
        fo.write(json.dumps({"id": q["id"], "prototype": q["prototype"], "video": H.first_video(q), "form": "cropobjfull",
                             "pred": int(p.argmax()), "gold": q["correct_idx"], "probs": p.round(4).tolist(),
                             "letter_mass": round(mass, 4), "n_frames": len(ofiles), "n_tokens": ntok,
                             "max_pixels": a.max_pixels}) + "\n")
        fo.flush()
    if skipped:
        sys.exit(f"STOP: {skipped} questions skipped: objects-only images missing (run objfull first)")


# ---------------------------------------------------------------- the agent's own decisions

def ask_text(last, answer, p, options):
    """Replace the answer instruction at the end of the QA prompt by the decision question."""
    if not last.endswith("\n" + H.ASK):
        raise ValueError("prompt does not end with the answer instruction")
    lines = [f"Your current answer to this question is {answer} ({round(100 * p)}% sure).",
             "Choose your next step:"] + [f"{i + 1}. {o}" for i, o in enumerate(options)]
    nums = [str(i + 1) for i in range(len(options))]
    lines.append("Reply with one number: " + (", ".join(nums[:-1]) + " or " + nums[-1]) + ".")
    return last[: -len(H.ASK)] + "\n".join(lines)


def options1(state):
    o = ["Give this answer now.",
         "Look again at the frames in more detail on this device. Nothing leaves the home."]
    if state != "none":
        o.append(f"Send the objects in these frames, with the room greyed out, to a larger model in the cloud. "
                 f"{PRIVACY_LINE} {UPLOAD_LINE[state]}")
    return o


def options2(state):
    return ["Give this answer now.",
            f"Send the objects in these frames, with the room greyed out, to a larger model in the cloud. "
            f"{PRIVACY_LINE} {UPLOAD_LINE[state]}"]


class Chooser:
    """Probabilities of the reply tokens "1".."n" at the first answer position (the same read-out as the letters)."""

    def __init__(self, vlm, a):
        self.vlm = vlm
        if not vlm.mock:
            # the saved runs used max_pixels 256*28*28 for raw frames and guided / centre crops, and FULL_SIDE^2 for
            # the 756-px whole frames (qa_crop raises it): one processor for each, so every input matches its run
            from transformers import AutoProcessor
            assert a.max_pixels == 256 * 28 * 28, "decide must use the max_pixels of the saved runs (256*28*28)"
            self.procs = {False: vlm.proc,
                          True: AutoProcessor.from_pretrained(a.model, min_pixels=64 * 28 * 28, max_pixels=P.FULL_SIDE ** 2)}
            tok = vlm.proc.tokenizer
            self.ids = []
            for d in "123":
                e = tok.encode(d, add_special_tokens=False)
                assert len(e) == 1, f"'{d}' is not one token: {e}"
                self.ids.append(e[0])
            assert len(set(self.ids) | set(vlm.ids)) == 8, "digit and letter tokens overlap"

    def __call__(self, content, files, n, full=False):
        if self.vlm.mock:
            return self.vlm.rng.dirichlet(np.ones(n)), 1.0
        from PIL import Image
        proc = self.procs[full]                                   # same steps as pilot.VLM._inputs
        ims = [Image.open(f).convert("RGB") for f in files]
        text = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        x = proc(text=[text], images=ims or None, return_tensors="pt").to(self.vlm.model.device)
        with self.vlm.torch.no_grad():
            full = self.vlm.torch.softmax(self.vlm.model(**x).logits[0, -1].float(), 0)
        ids = self.ids[:n]
        return (full[ids] / full[ids].sum()).cpu().numpy(), float(full[ids].sum())


def decide(a):
    r, vlm = H.root(a), P.VLM(a)
    choose = Chooser(vlm, a)
    t = P.tag(a)
    raw = P.read_jsonl(P.res_path(a, f"qa_{a.local_name}_raw_{t}.jsonl"))
    zoom = {z: P.read_jsonl(P.res_path(a, f"qa_{a.local_name}_crop{z}_{t}.jsonl")) for z in ZOOMS}
    boxes = P.read_jsonl(P.res_path(a, f"ground_{a.ground_model}_{t}.jsonl"))
    qs = selected(a, r)
    miss = [n for n, rows in [("raw", raw)] + [(f"crop{z}", zoom[z]) for z in ZOOMS]
            if any(q["id"] not in rows for q in qs)]
    if miss or any(q["id"] not in boxes for q in qs):
        sys.exit(f"STOP: saved {a.local_name} answers missing for {miss or 'ground boxes'} (run run_3b_zoom first)")
    sfx = "" if a.nshards == 1 else f"_s{a.shard}of{a.nshards}"
    fo, done, _l = P.open_out(P.res_path(a, f"decide_{P.mname(a)}_{t}{sfx}.jsonl"))
    masses = []
    for i, q in enumerate(qs):
        if i % a.nshards != a.shard or q["id"] in done:
            continue
        row = {"id": q["id"], "step1": {}, "step2": {}, "mass": {}}
        content, files = H.build(q, r, "raw", a.nframes, dense=a.dense)     # exactly the device's raw input
        x = raw[q["id"]]
        for s in STATES1:
            o = options1(s)
            c = content[:-1] + [{"type": "text", "text": ask_text(content[-1]["text"], H.LETTERS[x["pred"]], max(x["probs"]), o)}]
            p, m = choose(c, files, len(o))
            row["step1"][s], row["mass"][f"1_{s}"] = p.round(4).tolist(), round(m, 4)
            masses.append(m)
        for z in ZOOMS:
            zc, zf, _ = P.crop_inputs(a, r, q, boxes, z)                      # exactly the zoomed input of qa_crop
            y = zoom[z][q["id"]]
            row["step2"][z] = {}
            for s in STATES2:
                o = options2(s)
                c = zc[:-1] + [{"type": "text", "text": ask_text(zc[-1]["text"], H.LETTERS[y["pred"]], max(y["probs"]), o)}]
                p, m = choose(c, zf, len(o), full=(z == "full"))
                row["step2"][z][s], row["mass"][f"2_{z}_{s}"] = p.round(4).tolist(), round(m, 4)
                masses.append(m)
        fo.write(json.dumps(row) + "\n")
        fo.flush()
    if masses:
        print(f"decisions: mean probability on the reply numbers {np.mean(masses):.3f} (min {np.min(masses):.3f}); "
              "low values mean the model did not follow the reply format", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["objfull", "qa", "decide"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--homes", nargs="+", default=["P01"])
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--per_type", type=int, default=30)
    ap.add_argument("--nframes", type=int, default=32)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variant", default="blur")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--max_pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--thr", type=float, default=0.2)                    # as labels.py make / objonly
    ap.add_argument("--ids", default=None)                               # file of question ids: exactly these questions
    ap.add_argument("--ground_model", default="Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--local_name", default="Qwen2.5-VL-3B-Instruct")    # whose saved answers the agent states
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    names = ap._actions[1].choices
    argv = sys.argv[1:]
    argv = [x for x in argv if x in names][:1] + [x for i, x in enumerate(argv) if not (x in names and i == next(j for j, y in enumerate(argv) if y in names))]
    a = ap.parse_args(argv)
    {"objfull": objfull, "qa": qa, "decide": decide}[a.cmd](a)
