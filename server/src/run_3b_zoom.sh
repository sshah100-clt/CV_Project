#!/usr/bin/env bash
# Can the device itself get the cloud's gain from image detail? The 3B (device model) answers the 277 P01 dev
# questions from the same zoomed inputs the 7B used: guided crops (box chosen by the 3B), centre crops, and whole
# frames at 756 px. Same code, prompts and crops as the 7B runs; only the model changes.
# Run inside tmux from the gpu_package folder:   bash src/run_3b_zoom.sh
# Resumes if interrupted. Logs: logs/zoom3b_*.log. Outputs: data/hdepic/results/qa_Qwen2.5-VL-3B-Instruct_crop*_f32_pt30_dense_dev.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
SEL="--homes P01 --split dev --per_type 30 --dense"
P="python src/pilot.py"
M3=Qwen/Qwen2.5-VL-3B-Instruct
TAG=f32_pt30_dense_dev
R=data/hdepic/results
mkdir -p logs

# checks: the 3B grounding boxes and the crops from the 7B runs are still on disk (nothing is recomputed)
[ -f $R/ground_Qwen2.5-VL-3B-Instruct_$TAG.jsonl ] || { echo "STOP: $R/ground_Qwen2.5-VL-3B-Instruct_$TAG.jsonl missing"; exit 1; }
for m in guided center full; do
  n=$(ls data/hdepic/crops/$m 2>/dev/null | wc -l)
  echo "crops/$m: $n questions"
  [ "$n" -ge 277 ] || { echo "STOP: crops/$m has fewer than 277 questions; run: $P crops --data $D $SEL"; exit 1; }
done
for m in guided center full; do
  [ ! -f $R/qa_Qwen2.5-VL-3B-Instruct_crop${m}_$TAG.jsonl ] || echo "note: crop$m output exists; resuming it"
done

# one GPU per form, in parallel (the 3B needs well under 24 GB even for 756-px frames)
CUDA_VISIBLE_DEVICES=0 $P qa_crop --data $D $SEL --model $M3 --crop_mode guided > logs/zoom3b_guided.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $P qa_crop --data $D $SEL --model $M3 --crop_mode center > logs/zoom3b_center.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $P qa_crop --data $D $SEL --model $M3 --crop_mode full   > logs/zoom3b_full.log   2>&1 &
wait

for m in guided center full; do
  f=$R/qa_Qwen2.5-VL-3B-Instruct_crop${m}_$TAG.jsonl
  python - "$f" <<'EOF'
import json, sys
rows = {}
for l in open(sys.argv[1]):
    if l.strip():
        r = json.loads(l); rows[r["id"]] = r
n = len(rows); ok = sum(r["pred"] == r["gold"] for r in rows.values())
print(f"{sys.argv[1].split('/')[-1]}: {n} questions, accuracy {100 * ok / max(n, 1):.1f}%  (3B raw frames: 39.0)")
EOF
done
echo "done $(date). Copy back: the three qa_Qwen2.5-VL-3B-Instruct_crop*_$TAG.jsonl files"
