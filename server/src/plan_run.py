"""Helpers for the 817-question run (run_plan.sh): the 817 HD-EPIC questions of the upload plan that are not in the
P01 pilot and whose videos are all extracted (P01 300, P02-P09 517), so the agent's send rule can be trained and tested across homes.

  videos  download exactly the videos these questions use (full resolution, for the exact-time frames and the
          crops), size checked against the data.bris listing. Never touches the question files. Resumable.
  check   STOP unless every question resolves (hdepic.select --ids), every video is complete, the face model exists.

    python src/plan_run.py videos --data $D --ids data/hdepic/plan817.txt
    python src/plan_run.py check  --data $D --ids data/hdepic/plan817.txt
"""
import os
import sys
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hdepic as H   # noqa: E402


def needed(a, r):
    """video -> home, for every input video of the listed questions."""
    byid = {q["id"]: q for q in H.questions(r)}
    want = [x.strip() for x in open(a.ids) if x.strip()]
    miss = [k for k in want if k not in byid]
    if miss:
        sys.exit(f"STOP: {len(miss)} ids not in the question files, e.g. {miss[:3]}")
    return {i["id"]: H.home_of(i["id"]) for k in want for i in byid[k]["inputs"].values()}


def videos(a):
    r = H.root(a)
    need = needed(a, r)
    if a.mock:                                               # plumbing test: no network, files must exist
        miss = [v for v in need if not os.path.exists(path(r, v))]
        if miss:
            sys.exit(f"STOP (mock): {len(miss)} videos missing, e.g. {miss[:2]}")
        print(f"{len(need)} videos needed, all present (mock: sizes not checked)\nvideos done", flush=True)
        return
    homes = sorted(set(need.values()))
    sizes = H.listing(argparse.Namespace(homes=homes, data=a.data))
    unknown = [v for v, h in need.items() if v not in sizes[h]]
    if unknown:
        sys.exit(f"STOP: {len(unknown)} videos not in the data.bris listing, e.g. {unknown[:3]}")
    todo = [v for v, h in sorted(need.items()) if not (os.path.exists(path(r, v)) and os.path.getsize(path(r, v)) == sizes[h][v])]
    print(f"{len(need)} videos needed, {len(todo)} to download, {sum(sizes[need[v]][v] for v in todo) / 1e9:.1f} GB", flush=True)
    for v in todo:
        h, dst = need[v], path(r, v)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) > sizes[h][v]:
            os.remove(dst)                                   # corrupt partial file; resume impossible
        if a.mock:
            sys.exit(f"STOP (mock): {dst} missing")
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-", "-o", dst, f"{H.BRIS}/{h}/{v}.mp4"], check=True)
        if os.path.getsize(dst) != sizes[h][v]:
            sys.exit(f"STOP: {v}: size {os.path.getsize(dst)} != listed {sizes[h][v]}")
        print("  ok", v, flush=True)
    print("videos done", flush=True)


def path(r, v):
    return os.path.join(r, "videos", H.home_of(v), v + ".mp4")


def check(a):
    r = H.root(a)
    need = needed(a, r)
    bad = [v for v in need if not os.path.exists(path(r, v))]
    if bad:
        sys.exit(f"STOP: {len(bad)} videos missing (run videos), e.g. {bad[:3]}")
    if not os.path.exists(os.path.join(a.data, "models", "face_detection_yunet_2023mar.onnx")):
        sys.exit("STOP: data/models/face_detection_yunet_2023mar.onnx missing")
    b = argparse.Namespace(ids=a.ids, variant="blur", nframes=32, limit=None)
    qs = H.select(b, r)                                      # STOP inside if a question has no extracted frames
    print(f"check passed: {len(qs)} questions, {len(need)} videos present", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["videos", "check"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    {"videos": videos, "check": check}[a.cmd](a)
