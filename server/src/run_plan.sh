#!/usr/bin/env bash
# The agent's send rule needs more than 277 questions from one home. This run gives the device (3B) and the cloud
# (7B: centre crop, objects only at 756 px) answers for the 817 other questions of the upload plan whose videos are all extracted
# (data/hdepic/plan817.txt: P01 300, P02-P09 517; the pilot rule: all videos of a question extracted), with exactly the pilot's prompts and settings.
#   A. CPU (starts at once, also while another run uses the GPUs):
#      full-resolution videos of these questions (about 2 GB, size checked) -> checks -> exact-time frames (dense)
#      -> centre and full-frame crops
#   B. GPUs, when free:  0, 1: object detector (OWLv2) on the questions' frames    2: 3B on raw frames (device)
#                        3: 7B on centre crops
#   C. objects-only images at 756 px (CPU) -> 7B on them (GPU 0)
# Outputs (data/hdepic/results/): qa_Qwen2.5-VL-3B-Instruct_raw_f32_dense_plan817.jsonl,
#   qa_Qwen2.5-VL-7B-Instruct_cropcenter_f32_dense_plan817.jsonl, qa_Qwen2.5-VL-7B-Instruct_cropobjfull_f32_dense_plan817.jsonl
# Resumes if interrupted. Logs: logs/plan_*.log.   Run inside tmux from gpu_package:   bash src/run_plan.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
IDS=data/hdepic/plan817.txt
SEL="--ids $IDS --dense --nframes 32"
M3=Qwen/Qwen2.5-VL-3B-Instruct
M7=Qwen/Qwen2.5-VL-7B-Instruct
TAG=f32_dense_plan817
R=data/hdepic/results
mkdir -p logs
X=${MOCK:+--mock}
N3=Qwen2.5-VL-3B-Instruct; N7=Qwen2.5-VL-7B-Instruct
[ -z "${MOCK:-}" ] || { N3=mock; N7=mock; echo "MOCK RUN: model outputs are random"; }

# ---- 0. checks
for f in src/plan_run.py src/hdepic.py src/pilot.py src/labels.py src/agent_run.py $IDS; do
  [ -f $f ] || { echo "STOP: $f missing"; exit 1; }
done
grep -q 'getattr(args, "ids", None)' src/hdepic.py || { echo "STOP: src/hdepic.py is the old version (no --ids)"; exit 1; }
grep -q 'crop_modes' src/pilot.py || { echo "STOP: src/pilot.py is the old version (no --crop_modes)"; exit 1; }
grep -q 'done = set(read_dets(r))' src/labels.py || { echo "STOP: src/labels.py is the old version"; exit 1; }
grep -q 'getattr(a, "ids", None)' src/agent_run.py || { echo "STOP: src/agent_run.py is the old version (no --ids)"; exit 1; }
[ "$(grep -c . $IDS)" -eq 817 ] || { echo "STOP: $IDS does not have 817 ids"; exit 1; }
avail=$(df -Pk . | awk 'NR==2 {print $4}')
[ "$avail" -ge 31457280 ] || { echo "STOP: only $((avail / 1048576)) GB free (need 30 GB: videos, frames, crops)"; exit 1; }
echo "start $(date) ($((avail / 1048576)) GB free)"

# ---- A. CPU
python src/plan_run.py videos --data $D --ids $IDS $X > logs/plan_videos.log 2>&1 || { tail -n 5 logs/plan_videos.log; echo "STOP: video download failed (logs/plan_videos.log); rerun to resume"; exit 1; }
tail -n 2 logs/plan_videos.log
python src/plan_run.py check --data $D --ids $IDS > logs/plan_check.log 2>&1 || true
tail -n 2 logs/plan_check.log
grep -q "check passed" logs/plan_check.log || { echo "STOP: check failed (logs/plan_check.log)"; exit 1; }
python src/hdepic.py dense --data $D $SEL > logs/plan_dense.log 2>&1 || { tail -n 5 logs/plan_dense.log; echo "STOP: dense frames failed"; exit 1; }
tail -n 1 logs/plan_dense.log
python src/pilot.py crops --data $D $SEL --crop_modes center full > logs/plan_crops.log 2>&1 || { tail -n 5 logs/plan_crops.log; echo "STOP: crops failed"; exit 1; }
tail -n 1 logs/plan_crops.log
grep -q " 0 missing" logs/plan_crops.log || { echo "STOP: some crops could not be made (logs/plan_crops.log)"; exit 1; }
for m in center full; do
  n=$(python - "$D" "$IDS" "$m" <<'EOF'
import os, sys
d, ids, m = sys.argv[1:]
print(sum(os.path.isdir(os.path.join(d, "hdepic", "crops", m, x.strip())) for x in open(ids) if x.strip()))
EOF
)
  [ "$n" -eq 817 ] || { echo "STOP: crops/$m exists for $n of 817 questions"; exit 1; }
done
echo "CPU part done $(date)"

# ---- B. wait for free GPUs (another run may still be using them)
if [ -z "${MOCK:-}" ]; then
  n=0
  while true; do
    busy=0
    pgrep -f "src/agent_run[23]\.py" > /dev/null && busy=1
    for g in 0 1 2 3; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
      [ "$free" -ge 20000 ] || busy=1
    done
    [ $busy -eq 0 ] && break
    [ $((n % 10)) -eq 0 ] && echo "waiting for free GPUs ($(date))"
    n=$((n + 1))
    sleep 60
  done
fi
echo "GPU part starts $(date)"
st=0
if [ -z "${MOCK:-}" ]; then
  CUDA_VISIBLE_DEVICES=0 python src/labels.py detect --data $D --ids $IDS --nshards 2 --shard 0 > logs/plan_det0.log 2>&1 &
  PD0=$!
  CUDA_VISIBLE_DEVICES=1 python src/labels.py detect --data $D --ids $IDS --nshards 2 --shard 1 > logs/plan_det1.log 2>&1 &
  PD1=$!
else
  python - <<'EOF' > logs/plan_det0.log 2>&1 &   # mock: fake detections for the questions' frames
import json, os, sys
sys.path.insert(0, "src")
import argparse, labels as L, hdepic as H
r = "data/hdepic"
a = argparse.Namespace(ids="data/hdepic/plan817.txt", data="data")
have = set(L.read_dets(r))
files = sorted({f for _, fs in L.pilot_frames(a, r) for _, f in fs})
with open(os.path.join(r, "labels", "det_owlv2_mockplan.jsonl"), "a") as fo:
    for f in files:
        if f not in have and f.replace(os.path.abspath("data"), "data") not in have:
            fo.write(json.dumps({"f": f, "d": [["cup", 0.5, 10, 10, 100, 100], ["hand", 0.6, 150, 150, 250, 260]]}) + "\n")
print("mock detections written")
EOF
  PD0=$!; PD1=$PD0
fi
CUDA_VISIBLE_DEVICES=2 python src/hdepic.py qa --data $D $SEL --model $M3 --variant raw ${X:+--dry} > logs/plan_qa3.log 2>&1 &
P3=$!
CUDA_VISIBLE_DEVICES=3 python src/pilot.py qa_crop --data $D $SEL --model $M7 --crop_mode center $X > logs/plan_qa7center.log 2>&1 &
P7C=$!
wait $PD0 || { echo "detector half 0 FAILED (logs/plan_det0.log)"; st=1; }
wait $PD1 || { echo "detector half 1 FAILED (logs/plan_det1.log)"; st=1; }

# ---- C. objects only at 756 px, then the 7B on them
if [ $st -eq 0 ]; then
  python src/agent_run.py objfull --data $D $SEL > logs/plan_objfull.log 2>&1 || { tail -n 3 logs/plan_objfull.log; echo "objects-only images FAILED"; st=1; }
  tail -n 1 logs/plan_objfull.log
fi
if [ $st -eq 0 ]; then
  CUDA_VISIBLE_DEVICES=0 python src/agent_run.py qa --data $D $SEL --model $M7 $X > logs/plan_qa7obj.log 2>&1 || { echo "7B objects only FAILED (logs/plan_qa7obj.log)"; st=1; }
fi
wait $P3 || { echo "3B FAILED (logs/plan_qa3.log)"; st=1; }
wait $P7C || { echo "7B centre crops FAILED (logs/plan_qa7center.log)"; st=1; }

# ---- summary (expect 817 per file)
echo "=== summary $(date)"
for f in "${N3}_raw" "${N7}_cropcenter" "${N7}_cropobjfull"; do
  p=$R/qa_${f}_$TAG.jsonl
  if [ -n "${MOCK:-}" ] && [ "$f" = "${N3}_raw" ]; then echo "mock: 3B prompt check only (hdepic.py qa --dry)"; continue; fi
  [ -f $p ] || { echo "$p missing"; st=1; continue; }
  python - "$p" <<'EOF'
import json, sys
rows = {}
for l in open(sys.argv[1]):
    if l.strip():
        r = json.loads(l); rows[r["id"]] = r
n = len(rows); ok = sum(r["pred"] == r["gold"] for r in rows.values())
print(f"{sys.argv[1].split('/')[-1]}: {n} questions, accuracy {100 * ok / max(n, 1):.1f}%")
EOF
done
echo "done. Copy back the three qa_*_$TAG.jsonl files"
exit $st
