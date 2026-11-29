#!/usr/bin/env bash
# HD-EPIC pilot, dev split of P01 (~277 questions, at most 30 per type), all steps in order.
# Run inside tmux from the gpu_package folder, AFTER the download + frames chain has finished:
#     bash src/pilot_run.sh
# Every step resumes if interrupted; rerunning the script skips finished work.
# Logs: logs/pilot_*.log      Results: data/hdepic/results/
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
D=$PWD/data
ALL="P01 P02 P03 P04 P05 P06 P07 P08 P09"
SEL="--homes P01 --split dev --per_type 30 --dense"
H="python src/hdepic.py"
P="python src/pilot.py"
M3=Qwen/Qwen2.5-VL-3B-Instruct; M7=Qwen/Qwen2.5-VL-7B-Instruct; M32=Qwen/Qwen2.5-VL-32B-Instruct
mkdir -p logs

# 0. checks: P01 videos must still be on disk (crops and dense frames are cut from them)
n_mp4=$(ls data/hdepic/videos/P01/*.mp4 2>/dev/null | wc -l)
n_done=$(ls data/hdepic/frames/raw/P01-*/done.json 2>/dev/null | wc -l)
echo "P01: $n_mp4 videos on disk, $n_done with frames extracted"
if [ "$n_mp4" -lt 27 ] || [ "$n_done" -lt 27 ]; then echo "STOP: P01 needs all 27 videos downloaded, kept and extracted"; exit 1; fi

# 1. dense frames for the pilot questions (CPU, minutes)
$H dense --data $D $SEL > logs/pilot_dense.log 2>&1

# 2. GPU 0-2: 32B on frames.   GPU 3: all 3B (edge) steps, then all 7B (cloud) steps.
( CUDA_VISIBLE_DEVICES=0,1,2 $H qa --data $D $SEL --model $M32 --variant blur > logs/pilot_qa32.log 2>&1 ) &
PID32=$!
(
  set -e
  export CUDA_VISIBLE_DEVICES=3
  $H qa --data $D $SEL --model $M3 --variant raw       > logs/pilot_qa3.log 2>&1   # local answer (edge, raw)
  $P evidence --data $D $SEL --model $M3               > logs/pilot_evidence.log 2>&1
  $P ground   --data $D $SEL --model $M3               > logs/pilot_ground.log 2>&1
  $P plan     --data $D $SEL --model $M3               > logs/pilot_plan.log 2>&1
  $P describe --data $D --homes $ALL --model $M3       > logs/pilot_describe.log 2>&1
  $P crops    --data $D $SEL                           > logs/pilot_crops.log 2>&1   # CPU, full-res video
  $H qa --data $D $SEL --model $M7 --variant blur      > logs/pilot_qa7.log 2>&1   # cloud: frames
  $P qa_text  --data $D $SEL --model $M7               > logs/pilot_qatext.log 2>&1 # cloud: text only
  $P qa_crop  --data $D $SEL --model $M7 --crop_mode guided > logs/pilot_qacrop.log 2>&1
  $P qa_crop  --data $D $SEL --model $M7 --crop_mode center >> logs/pilot_qacrop.log 2>&1
) &
PID3=$!
wait $PID3; echo "GPU 3 steps finished"
wait $PID32; echo "32B finished"

# 3. privacy B per form (all homes) and the policy replay
CUDA_VISIBLE_DEVICES=3 $P linkage --data $D --homes $ALL > logs/pilot_linkage.log 2>&1
$P sim --data $D $SEL > logs/pilot_sim.log 2>&1

# 4. summary
$H report --data $D > logs/pilot_report.log 2>&1
echo "=== accuracy";  cat logs/pilot_report.log
echo "=== linkage";   grep -E "rank-1|stopped" logs/pilot_linkage.log
echo "=== policies";  cat logs/pilot_sim.log
echo "=== planner";   python - <<'PY'
import json, glob
for f in glob.glob("data/hdepic/results/plan_*_dev.jsonl"):
    rows = [json.loads(l) for l in open(f)]
    cov = [r["covers_correct_time"] for r in rows if r["covers_correct_time"] is not None]
    print(f"{f}: {len(rows)} plans, valid JSON {sum(r['valid_json'] for r in rows)}, "
          f"window covers the correct time {sum(cov)}/{len(cov)}")
PY
echo "ALL PILOT STEPS DONE"
