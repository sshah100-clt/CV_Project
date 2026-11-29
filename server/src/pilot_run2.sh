#!/usr/bin/env bash
# Step 2 after the HD-EPIC pilot (same P01 dev questions): the fixed text test, the fixed planner test, the
# high-resolution full-frame control and the blind baselines. Run inside tmux from the gpu_package folder:
#     bash src/pilot_run2.sh
# Every step resumes if interrupted; rerunning skips finished work. Logs: logs/p2_*.log
#   GPU 0     3B evidence2 (options hidden) -> 7B answers from that text (form text2)
#   GPU 1     3B planner v2 -> 3B blind -> 7B blind
#   GPU 2,3   crops (CPU; makes the full-frame 756-px images) -> 7B on full frames (needs ~3x the image tokens)
#   then      32B blind on GPUs 0-2
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
SEL="--homes P01 --split dev --per_type 30 --dense"
P="python src/pilot.py"
M3=Qwen/Qwen2.5-VL-3B-Instruct; M7=Qwen/Qwen2.5-VL-7B-Instruct; M32=Qwen/Qwen2.5-VL-32B-Instruct
mkdir -p logs

# 0. checks: the new code is here, and the P01 videos are still on disk (full frames are cut from them)
grep -q "def evidence2" src/pilot.py || { echo "STOP: src/pilot.py is the old version; copy the new one first"; exit 1; }
n_mp4=$(ls data/hdepic/videos/P01/*.mp4 2>/dev/null | wc -l)
echo "P01: $n_mp4 videos on disk"
if [ "$n_mp4" -lt 27 ]; then echo "STOP: P01 needs all 27 videos (full-resolution frames are cut from them)"; exit 1; fi

( set -e; export CUDA_VISIBLE_DEVICES=0
  $P evidence2 --data $D $SEL --model $M3                         > logs/p2_evidence2.log 2>&1
  $P qa_text   --data $D $SEL --model $M7 --evidence_kind evidence2 > logs/p2_qatext2.log 2>&1
) &
PA=$!
( set -e; export CUDA_VISIBLE_DEVICES=1
  $P plan2    --data $D --homes P01 --split dev --model $M3        > logs/p2_plan2.log 2>&1
  $P qa_blind --data $D $SEL --model $M3                          > logs/p2_blind3.log 2>&1
  $P qa_blind --data $D $SEL --model $M7                          > logs/p2_blind7.log 2>&1
) &
PB=$!
( set -e; export CUDA_VISIBLE_DEVICES=2,3
  $P crops   --data $D $SEL                                       > logs/p2_crops.log 2>&1
  $P qa_crop --data $D $SEL --model $M7 --crop_mode full          > logs/p2_qafull.log 2>&1
) &
PC=$!
st=0
wait $PA || { echo "GPU 0 chain FAILED (see logs/p2_evidence2.log, logs/p2_qatext2.log)"; st=1; }
wait $PB || { echo "GPU 1 chain FAILED (see logs/p2_plan2.log, logs/p2_blind*.log)"; st=1; }
wait $PC || { echo "GPU 2,3 chain FAILED (see logs/p2_crops.log, logs/p2_qafull.log)"; st=1; }
CUDA_VISIBLE_DEVICES=0,1,2 $P qa_blind --data $D $SEL --model $M32 > logs/p2_blind32.log 2>&1 || { echo "32B blind FAILED"; st=1; }

echo "=== row counts (expect 277 each; plan2 = number of time-answer questions)"
for f in data/hdepic/results/evidence2_Qwen2.5-VL-3B-Instruct_f32_pt30_dense_dev.jsonl \
         data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_text2_f32_pt30_dense_dev.jsonl \
         data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_cropfull_f32_pt30_dense_dev.jsonl \
         data/hdepic/results/qa_Qwen2.5-VL-{3B,7B,32B}-Instruct_blind_f32_pt30_dense_dev.jsonl \
         data/hdepic/results/plan2_Qwen2.5-VL-3B-Instruct_pt60_dev.jsonl; do
  if [ -f "$f" ]; then echo "$(wc -l < "$f")  $(basename "$f")"; else echo "MISSING  $(basename "$f")"; fi
done
grep -h "crops:" logs/p2_crops.log || true
echo "=== planner";  grep -A 8 "planner v2" logs/p2_plan2.log || true
exit $st
