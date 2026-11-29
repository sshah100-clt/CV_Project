#!/usr/bin/env bash
# Baselines for the privacy-aware agent (one run): standard defences (low resolution 96 / 32 px, background blur with
# objects sharp) and a place-recognition linking model (MegaLoc).
#   0. checks + self-checks (CPU; STOP before any work if something is wrong). Safe while agent_run2 is still running.
#   1. CPU: images of the three defences (QA 756 px for the 277 pilot questions; linking 448 px for the 1,217 uploads;
#      Charades 60 homes)
#   2. waits until the agent_run2 run has finished and the 4 GPUs are free, then
#      GPUs 0-2: the 7B answers the 277 questions from each defence (largest question first)
#      GPU 3:    SigLIP (new forms) and MegaLoc (all forms) features, after a consistency check against the old features
# Resumes if interrupted (finished images, questions and feature files are skipped). Logs: logs/agent3_*.log
# Run inside tmux from the gpu_package folder:   bash src/run_agent3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
SEL="--homes P01 --split dev --per_type 30 --dense"
M7=Qwen/Qwen2.5-VL-7B-Instruct
TAG=f32_pt30_dense_dev
R=data/hdepic/results
mkdir -p logs
X=${MOCK:+--mock}
N7=Qwen2.5-VL-7B-Instruct
[ -z "${MOCK:-}" ] || { N7=mock; echo "MOCK RUN: model outputs are random"; }
WORKERS=${WORKERS:-16}

# ---- 0. checks
for f in src/agent_run3.py src/agent_run2.py src/agent_run.py src/linkers.py src/megaloc_model.py src/labels.py src/pilot.py src/hdepic.py; do
  [ -f $f ] || { echo "STOP: $f missing"; exit 1; }
done
grep -q "def letters_last" src/agent_run.py || { echo "STOP: src/agent_run.py is the old version (no letters_last)"; exit 1; }
[ -f data/hdepic/upload_plan.json ] || { echo "STOP: data/hdepic/upload_plan.json missing"; exit 1; }
[ -f $R/qa_Qwen2.5-VL-7B-Instruct_cropfull_$TAG.jsonl ] || { echo "STOP: $R/qa_Qwen2.5-VL-7B-Instruct_cropfull_$TAG.jsonl missing"; exit 1; }
avail=$(df -Pk . | awk 'NR==2 {print $4}')
[ "$avail" -ge 15728640 ] || { echo "STOP: only $((avail / 1048576)) GB free on this disk (need 15 GB: images, features, MegaLoc weights)"; exit 1; }
python src/agent_run3.py check --data $D $SEL $X > logs/agent3_check.log 2>&1 || true
grep -v "questions selected" logs/agent3_check.log | tail -n 12 || true
grep -q "check passed" logs/agent3_check.log || { echo "STOP: check failed (see the lines above, logs/agent3_check.log)"; exit 1; }
echo "checks passed $(date) ($((avail / 1048576)) GB free)"

# ---- 1. images (CPU)
python src/agent_run3.py prep --data $D $SEL --workers $WORKERS > logs/agent3_prep.log 2>&1 || true
grep -v "questions selected" logs/agent3_prep.log | tail -n 14 || true
grep -q "prep done" logs/agent3_prep.log || { echo "STOP: prep did not finish (see the lines above, logs/agent3_prep.log)"; exit 1; }

# ---- 2. wait for the agent_run2 run and free GPUs
if [ -z "${MOCK:-}" ]; then
  n=0
  while true; do
    busy=0
    pgrep -f "src/agent_run2\.py" > /dev/null && busy=1   # python workers only (tmux keeps the run_agent2.sh command line alive)
    for g in 0 1 2 3; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
      [ "$free" -ge 20000 ] || busy=1
    done
    [ $busy -eq 0 ] && break
    [ $((n % 10)) -eq 0 ] && echo "waiting for the agent_run2 run / free GPUs ($(date))"
    n=$((n + 1))
    sleep 60
  done
fi
for f in data/hdepic/emb_siglip_link4_objjit_mild.npz data/hdepic/emb_siglip_link4_objjit_strong.npz data/hdepic/emb_siglip_link4_qobj.npz \
         data/charades_link/emb_siglip_objjit_mild_bank.npz data/charades_link/emb_siglip_objjit_strong_bank.npz; do
  [ -f $f ] || { echo "STOP: $f missing (the agent_run2 run did not finish; see logs/agent2_embed.log)"; exit 1; }
done
echo "GPU jobs start $(date)"

# ---- 3. GPU jobs in parallel
st=0
CUDA_VISIBLE_DEVICES=0 python src/agent_run3.py qa --data $D $SEL --model $M7 --form down96  $X > logs/agent3_qa_down96.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 python src/agent_run3.py qa --data $D $SEL --model $M7 --form down32  $X > logs/agent3_qa_down32.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 python src/agent_run3.py qa --data $D $SEL --model $M7 --form objblur $X > logs/agent3_qa_objblur.log 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=3 python src/agent_run3.py embed --data $D $SEL $X > logs/agent3_embed.log 2>&1 &
P3=$!
wait $P0 || { echo "7B down96 FAILED (logs/agent3_qa_down96.log)"; st=1; }
wait $P1 || { echo "7B down32 FAILED (logs/agent3_qa_down32.log)"; st=1; }
wait $P2 || { echo "7B objblur FAILED (logs/agent3_qa_objblur.log)"; st=1; }
wait $P3 || { echo "features FAILED (logs/agent3_embed.log)"; st=1; }

# ---- summary (expect 277 per QA file)
echo "=== summary $(date)"
grep -E "check:|self-check|prep done" logs/agent3_check.log logs/agent3_prep.log || true
for f in down96 down32 objblur; do
  python - "$R/qa_${N7}_crop${f}_$TAG.jsonl" <<'EOF'
import json, sys
rows = {}
for l in open(sys.argv[1]):
    if l.strip():
        r = json.loads(l); rows[r["id"]] = r
n = len(rows); ok = sum(r["pred"] == r["gold"] for r in rows.values())
print(f"{sys.argv[1].split('/')[-1]}: {n} questions, accuracy {100 * ok / max(n, 1):.1f}%")
EOF
done
grep -E "consistency|wrote" logs/agent3_embed.log || true
echo "done. Copy back: qa_*_crop{down96,down32,objblur} files, data/hdepic/emb_*_link5_*.npz, data/charades_link/emb_*_bank.npz"
exit $st
