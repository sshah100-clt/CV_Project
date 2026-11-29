#!/usr/bin/env bash
# Privacy-aware agent, new upload forms (one run): colour-changed objects (mild / strong) and question-guided objects.
#   0. checks (STOP before any work if something is missing or a GPU is busy)
#   1. CPU: all images (QA 756 px for the 277 pilot questions; linking 448 px for 1,217 uploads of 9 homes; Charades
#      60 homes), after a self-check that the renderer rebuilds existing objects-only images exactly
#   2. GPUs 0-2: the 7B answers the 277 questions from each new form (largest question first)
#      GPU 3:    SigLIP features of the linking images
# Resumes if interrupted (finished images and questions are skipped). Logs: logs/agent2_*.log
# Run inside tmux from the gpu_package folder:   bash src/run_agent2.sh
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
for f in src/agent_run2.py src/agent_run.py src/labels.py src/pilot.py src/hdepic.py; do
  [ -f $f ] || { echo "STOP: $f missing"; exit 1; }
done
grep -q "def letters_last" src/agent_run.py || { echo "STOP: src/agent_run.py is the old version (no letters_last)"; exit 1; }
[ -f data/hdepic/upload_plan.json ] || { echo "STOP: data/hdepic/upload_plan.json missing (copy it from the Mac)"; exit 1; }
[ -f data/hdepic/upload_plan_nouns.csv ] || { echo "STOP: data/hdepic/upload_plan_nouns.csv missing (copy it from the Mac)"; exit 1; }
[ -f data/hdepic/labels/epic100_nouns.csv ] || { echo "STOP: data/hdepic/labels/epic100_nouns.csv missing"; exit 1; }
ls data/hdepic/labels/det_owlv2*.jsonl > /dev/null 2>&1 || { echo "STOP: OWLv2 detections missing"; exit 1; }
[ -f data/charades_link/emb_siglip_objonly_bank_rows.json ] || { echo "STOP: data/charades_link/emb_siglip_objonly_bank_rows.json missing (src/charades_bank_rows.py)"; exit 1; }
[ -d data/charades_link/objonly ] || { echo "STOP: data/charades_link/objonly missing"; exit 1; }
for m in full objfull; do
  n=$(ls data/hdepic/crops/$m 2>/dev/null | wc -l)
  [ "$n" -ge 277 ] || { echo "STOP: data/hdepic/crops/$m has $n questions (need 277)"; exit 1; }
done
[ -f $R/qa_Qwen2.5-VL-7B-Instruct_cropfull_$TAG.jsonl ] || { echo "STOP: $R/qa_Qwen2.5-VL-7B-Instruct_cropfull_$TAG.jsonl missing (used for the largest-first order)"; exit 1; }
if [ -z "${MOCK:-}" ]; then
  for g in 0 1 2 3; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    [ "$free" -ge 20000 ] || { echo "STOP: GPU $g has only $free MiB free (need 20000); is another job still running?"; exit 1; }
  done
fi
avail=$(df -Pk . | awk 'NR==2 {print $4}')
[ "$avail" -ge 10485760 ] || { echo "STOP: only $((avail / 1048576)) GB free on this disk (need 10 GB for about 41,600 images)"; exit 1; }
echo "checks passed $(date) ($((avail / 1048576)) GB free)"

# ---- 1. images (CPU)
python src/agent_run2.py prep --data $D $SEL --workers $WORKERS > logs/agent2_prep.log 2>&1 || true
grep -v "questions selected" logs/agent2_prep.log | tail -n 20 || true
grep -q "prep done" logs/agent2_prep.log || { echo "STOP: prep did not finish (see the lines above, logs/agent2_prep.log)"; exit 1; }

# ---- 2. GPU jobs in parallel
st=0
CUDA_VISIBLE_DEVICES=0 python src/agent_run2.py qa --data $D $SEL --model $M7 --form objjit_mild   $X > logs/agent2_qa_objjit_mild.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 python src/agent_run2.py qa --data $D $SEL --model $M7 --form objjit_strong $X > logs/agent2_qa_objjit_strong.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 python src/agent_run2.py qa --data $D $SEL --model $M7 --form qobj          $X > logs/agent2_qa_qobj.log 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=3 python src/agent_run2.py embed --data $D $SEL $X > logs/agent2_embed.log 2>&1 &
P3=$!
wait $P0 || { echo "7B objjit_mild FAILED (logs/agent2_qa_objjit_mild.log)"; st=1; }
wait $P1 || { echo "7B objjit_strong FAILED (logs/agent2_qa_objjit_strong.log)"; st=1; }
wait $P2 || { echo "7B qobj FAILED (logs/agent2_qa_qobj.log)"; st=1; }
wait $P3 || { echo "SigLIP features FAILED (logs/agent2_embed.log)"; st=1; }

# ---- summary (expect 277 per QA file)
echo "=== summary $(date)"
grep -E "self-check|written|prep done" logs/agent2_prep.log || true
for f in objjit_mild objjit_strong qobj; do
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
grep "wrote" logs/agent2_embed.log || true
echo "done. Copy back: the three qa_*_crop{objjit_mild,objjit_strong,qobj} files, qmeta_$TAG.jsonl, data/hdepic/emb_siglip_link4_*.npz, data/charades_link/emb_siglip_objjit_*_bank.npz"
exit $st
