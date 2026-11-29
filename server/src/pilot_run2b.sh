#!/usr/bin/env bash
# Step 2b: the two step-2 prompts whose example leaked into the replies, fixed (v3), on the same P01 dev questions.
#   evidence2: 67/277 notes contained the example action -> evidence3 (format only) -> 7B answers from it (text3)
#   plan2: 4/62 replies copied the example windows, 29/62 were readable but not strict JSON -> plan3 (format only,
#          lenient parser), and all action-localization questions of the dev split instead of 60.
# Run inside tmux from the gpu_package folder:  bash src/pilot_run2b.sh      (resumes; logs: logs/p2b_*.log)
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
SEL="--homes P01 --split dev --per_type 30 --dense"
P="python src/pilot.py"
M3=Qwen/Qwen2.5-VL-3B-Instruct; M7=Qwen/Qwen2.5-VL-7B-Instruct
mkdir -p logs
grep -q "EVIDENCE3_ASK" src/pilot.py || { echo "STOP: src/pilot.py is the old version; copy the new one first"; exit 1; }

( set -e; export CUDA_VISIBLE_DEVICES=0
  $P evidence3 --data $D $SEL --model $M3                           > logs/p2b_evidence3.log 2>&1
  $P qa_text   --data $D $SEL --model $M7 --evidence_kind evidence3 > logs/p2b_qatext3.log 2>&1 ) &
PA=$!
( export CUDA_VISIBLE_DEVICES=1
  $P plan3 --data $D --homes P01 --split dev --model $M3 --plan_per_type 300 > logs/p2b_plan3.log 2>&1 ) &
PB=$!
st=0
wait $PA || { echo "evidence3 / text3 FAILED (logs/p2b_evidence3.log, logs/p2b_qatext3.log)"; st=1; }
wait $PB || { echo "plan3 FAILED (logs/p2b_plan3.log)"; st=1; }
wc -l data/hdepic/results/evidence3_Qwen2.5-VL-3B-Instruct_f32_pt30_dense_dev.jsonl \
      data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_text3_f32_pt30_dense_dev.jsonl \
      data/hdepic/results/plan3_Qwen2.5-VL-3B-Instruct_pt300_dev.jsonl || true
grep -A 6 "planner plan3" logs/p2b_plan3.log || true
exit $st
