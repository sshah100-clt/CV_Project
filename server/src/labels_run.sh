#!/usr/bin/env bash
# Label-only and objects-only uploads: OWLv2 detector -> label text per pilot question and label vectors per frame
# (all homes) -> 3B and 7B answer from the labels; objects-only images from the same detections -> their features
# (all homes) -> 7B answers from them. GPT-4o is separate (needs the API key). Resumes; logs: logs/lab_*.log
# Run inside tmux from the gpu_package folder, after step 3 has finished (or set GPUS to free cards):
#     bash src/labels_run.sh                 GPUS="0 1 2 3" by default: detector on the first two, 3B / 7B on the last two
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
read -r G0 G1 G2 G3 <<< "${GPUS:-0 1 2 3}"
SEL="--homes P01 --split dev --per_type 30 --dense"
mkdir -p logs
grep -q "def run_det" src/labels.py || { echo "STOP: src/labels.py missing or old"; exit 1; }
grep -q '"labels": "labels"' src/pilot.py || { echo "STOP: src/pilot.py is the old version"; exit 1; }
[ -f data/hdepic/emb_siglip_blur_s2.npz ] || { echo "STOP: data/hdepic/emb_siglip_blur_s2.npz missing"; exit 1; }

# 1. detector, two halves in parallel (also 60 public Charades homes for the device check, if data/charades_link exists)
( CUDA_VISIBLE_DEVICES=$G0 python src/labels.py detect --data data --nshards 2 --shard 0 --charades 60 > logs/lab_det0.log 2>&1 ) &
PA=$!
( CUDA_VISIBLE_DEVICES=$G1 python src/labels.py detect --data data --nshards 2 --shard 1 --charades 60 > logs/lab_det1.log 2>&1 ) &
PB=$!
st=0
wait $PA || { echo "detector half 0 FAILED (logs/lab_det0.log)"; st=1; }
wait $PB || { echo "detector half 1 FAILED (logs/lab_det1.log)"; st=1; }
[ $st -eq 0 ] || exit 1

# 2. label text and label vectors
python src/labels.py make --data data | tee logs/lab_make.log

# 3. 3B and 7B answer from the labels (same code path as the earlier text runs)
Q3="python src/pilot.py qa_text --data $D $SEL --model Qwen/Qwen2.5-VL-3B-Instruct --evidence_kind labels --evidence_model owlv2"
Q7="python src/pilot.py qa_text --data $D $SEL --model Qwen/Qwen2.5-VL-7B-Instruct --evidence_kind labels --evidence_model owlv2"
if [ "$G2" = "$G3" ]; then   # one card: 3B + 7B weights (~24 GB) do not fit together -> one after the other
  CUDA_VISIBLE_DEVICES=$G2 $Q3 > logs/lab_qa3.log 2>&1 || { echo "3B from labels FAILED (logs/lab_qa3.log)"; st=1; }
  CUDA_VISIBLE_DEVICES=$G3 $Q7 > logs/lab_qa7.log 2>&1 || { echo "7B from labels FAILED (logs/lab_qa7.log)"; st=1; }
else
  ( CUDA_VISIBLE_DEVICES=$G2 $Q3 > logs/lab_qa3.log 2>&1 ) &
  PC=$!
  ( CUDA_VISIBLE_DEVICES=$G3 $Q7 > logs/lab_qa7.log 2>&1 ) &
  PD=$!
  wait $PC || { echo "3B from labels FAILED (logs/lab_qa3.log)"; st=1; }
  wait $PD || { echo "7B from labels FAILED (logs/lab_qa7.log)"; st=1; }
fi
# 4. objects-only images from the same detections (room parts and large boxes grayed out), their SigLIP features
#    (all homes, for linking), and the 7B answering the pilot questions from them (same frames and prompt as `frames`)
python src/labels.py objonly --data data | tee logs/lab_objonly.log || { echo "objects-only images FAILED (logs/lab_objonly.log)"; exit 1; }
CUDA_VISIBLE_DEVICES=$G3 python src/labels.py objemb --data data > logs/lab_objemb.log 2>&1 || { echo "objects-only features FAILED (logs/lab_objemb.log)"; st=1; }
CUDA_VISIBLE_DEVICES=$G3 python src/hdepic.py qa --data $D --model Qwen/Qwen2.5-VL-7B-Instruct $SEL --variant objonly > logs/lab_qaobj7.log 2>&1 || { echo "7B objects-only FAILED (logs/lab_qaobj7.log)"; st=1; }

echo "=== rows (expect 277 per question file)"
wc -l data/hdepic/results/labels_owlv2_f32_pt30_dense_dev.jsonl data/hdepic/results/qa_Qwen2.5-VL-{3B,7B}-Instruct_labels_f32_pt30_dense_dev.jsonl data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_objonly_f32_pt30_dense_dev.jsonl || true
ls -la data/hdepic/emb_labels_s2.npz data/hdepic/emb_siglip_objonly_s2.npz data/charades_link/emb_labels_bank.npz data/charades_link/emb_siglip_objonly_bank.npz 2>/dev/null || true
exit $st
