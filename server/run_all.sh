#!/usr/bin/env bash
# Runs all GPU experiments. Safe to re-run: every job resumes where it stopped.
# Start inside tmux:  tmux new -s cv 'bash run_all.sh'
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"      # ~90 GB of model weights land here
D=$PWD/data
mkdir -p logs
NG=$(python -c "import torch; print(torch.cuda.device_count())")

shards () {  # shards <log-name> <command...>  : one shard per GPU, wait for all
  name=$1; shift
  for g in $(seq 0 $((NG-1))); do
    CUDA_VISIBLE_DEVICES=$g "$@" --shard $g --nshards $NG > logs/${name}_$g.log 2>&1 &
  done
  wait
}

echo "[1/4] STAR frames: sample, blur faces, link-break ($(date))"
python src/star_qa.py frames --data $D > logs/star_frames.log 2>&1

echo "[2/4] VLM attacker (Qwen2.5-VL-7B) on Charades-Link ($(date))"
for v in blur linkbreak raw; do
  shards attack_$v python src/vlm_attacker.py --data $D/charades_link --variant $v
done

echo "[3/4] STAR QA: 3B (edge stand-in) and 7B, three variants ($(date))"
for m in Qwen/Qwen2.5-VL-3B-Instruct Qwen/Qwen2.5-VL-7B-Instruct; do
  for v in raw blur linkbreak; do
    shards star_$(basename $m)_$v python src/star_qa.py run --data $D --model $m --variant $v
  done
done

echo "[4/4] STAR QA: 32B (cloud stand-in) split over all GPUs ($(date))"
for v in raw blur linkbreak; do
  python src/star_qa.py run --data $D --model Qwen/Qwen2.5-VL-32B-Instruct --variant $v \
    --shard 0 --nshards 1 > logs/star_32B_$v.log 2>&1
done

{
  echo "== VLM attacker (chance 0.25)"
  for v in blur linkbreak raw; do echo "-- $v"; python src/vlm_attacker.py --data $D/charades_link --variant $v --merge; done
  echo "== STAR val accuracy"
  python src/star_qa.py merge --data $D
} | tee results_summary.txt
echo "done $(date)"
