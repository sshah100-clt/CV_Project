#!/usr/bin/env bash
# Step 3: privacy of device-to-cloud uploads (all 9 homes) and the on-device gate. No API key needed.
# Run inside tmux from the gpu_package folder:   bash src/privacy_run3.sh
# Every step resumes if interrupted; rerunning skips finished work. Logs: logs/p3_*.log
#   A  GPU 0: 3B ground -> 3B notes | GPU 1, 2: 3B gate (two halves) | GPU 3: 3B gate on the P01 pilot frames
#   B  gated frames + crops (CPU) -> SigLIP / DINOv2 / BGE embeddings (GPU 0)
#   C  CPU: embedding linkers | GPU 3: 7B as linker -> 7B answers the pilot questions from gated frames
#      GPU 0-2: 32B judge (sensitive content of every upload) -> 32B household profile
#   D  report -> data/hdepic/privacy3/report.md
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
P="python src/privacy3.py --data $D"
M3=Qwen/Qwen2.5-VL-3B-Instruct; M7=Qwen/Qwen2.5-VL-7B-Instruct; M32=Qwen/Qwen2.5-VL-32B-Instruct
mkdir -p logs

# checks: new code is here
grep -q "def ground_reply" src/pilot.py || { echo "STOP: src/pilot.py is the old version; copy the new one first"; exit 1; }
grep -q '"gated"' src/hdepic.py       || { echo "STOP: src/hdepic.py is the old version; copy the new one first"; exit 1; }
[ -f src/privacy3.py ]                 || { echo "STOP: src/privacy3.py missing"; exit 1; }

$P select | tee logs/p3_select.log

# A
( set -e; export CUDA_VISIBLE_DEVICES=0
  $P ground --model $M3 > logs/p3_ground.log 2>&1
  $P notes  --model $M3 > logs/p3_notes.log 2>&1 ) &
PA=$!
( export CUDA_VISIBLE_DEVICES=1; $P gate --model $M3 --nshards 2 --shard 0 > logs/p3_gate0.log 2>&1 ) &
PB=$!
( export CUDA_VISIBLE_DEVICES=2; $P gate --model $M3 --nshards 2 --shard 1 > logs/p3_gate1.log 2>&1 ) &
PC=$!
( export CUDA_VISIBLE_DEVICES=3; $P gate --model $M3 --pilot > logs/p3_gatepilot.log 2>&1 ) &
PD=$!
st=0
for p in $PA $PB $PC $PD; do wait $p || { echo "phase A: a job FAILED (see logs/p3_ground.log, p3_notes.log, p3_gate*.log)"; st=1; }; done
[ $st -eq 0 ] || exit 1

# B
$P make > logs/p3_make.log 2>&1
tail -3 logs/p3_make.log
CUDA_VISIBLE_DEVICES=0 $P embed > logs/p3_embed.log 2>&1

# C
( $P link > logs/p3_link.log 2>&1 ) &
PL=$!
( set -e; export CUDA_VISIBLE_DEVICES=3
  $P vlmlink --model $M7 > logs/p3_vlmlink.log 2>&1
  python src/hdepic.py qa --data $D --model $M7 --homes P01 --split dev --per_type 30 --dense --variant gated > logs/p3_qagated.log 2>&1 ) &
PV=$!
( set -e; export CUDA_VISIBLE_DEVICES=0,1,2
  $P judge   --model $M32 > logs/p3_judge.log 2>&1
  $P profile --model $M32 > logs/p3_profile.log 2>&1 ) &
PJ=$!
wait $PL || { echo "embedding linkers FAILED (logs/p3_link.log)"; st=1; }
wait $PV || { echo "7B linker or gated QA FAILED (logs/p3_vlmlink.log, logs/p3_qagated.log)"; st=1; }
wait $PJ || { echo "32B judge or profile FAILED (logs/p3_judge.log, logs/p3_profile.log)"; st=1; }

# D
$P report > logs/p3_report.log 2>&1 || st=1
echo "=== done; report: data/hdepic/privacy3/report.md; person check sheet: data/hdepic/privacy3/profile_check.csv"
wc -l data/hdepic/privacy3/*.jsonl data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_gated_f32_pt30_dense_dev.jsonl 2>/dev/null || true
exit $st
