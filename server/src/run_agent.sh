#!/usr/bin/env bash
# Device agent, HD-EPIC P01 pilot (277 questions). Everything the agent replay needs, in one run:
#   1. GPUs 0-2: the 3B (device model) answers from the zoomed inputs the 7B used (guided crops, centre crops,
#      756-px whole frames)                                    -> qa_Qwen2.5-VL-3B-Instruct_crop{guided,center,full}
#   2. GPU 3:    objects-only images at 756 px (room greyed; CPU), then the 7B answers from them
#                                                              -> qa_Qwen2.5-VL-7B-Instruct_cropobjfull
#   3. GPUs 0-2 (after 1): the 3B chooses its own next step (answer / look again / send), in 3 parts
#                                                              -> decide_Qwen2.5-VL-3B-Instruct_*_s{0,1,2}of3
# Nothing earlier is recomputed. Resumes if interrupted (finished questions are skipped).
# Run inside tmux from the gpu_package folder:   bash src/run_agent.sh        Logs: logs/agent_*.log
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
SEL="--homes P01 --split dev --per_type 30 --dense"
M3=Qwen/Qwen2.5-VL-3B-Instruct
M7=Qwen/Qwen2.5-VL-7B-Instruct
TAG=f32_pt30_dense_dev
R=data/hdepic/results
mkdir -p logs
X=${MOCK:+--mock}                       # MOCK=1: random model outputs (plumbing test on a copy, never for results)
N3=Qwen2.5-VL-3B-Instruct; N7=Qwen2.5-VL-7B-Instruct
[ -z "${MOCK:-}" ] || { N3=mock; N7=mock; echo "MOCK RUN: outputs are random"; }

# ---- checks (stop before any GPU work if something is missing)
grep -q "def crop_inputs" src/pilot.py && grep -q "FULL_SIDE = 756" src/pilot.py || { echo "STOP: src/pilot.py is not the pilot version"; exit 1; }
grep -q "def keep_boxes" src/labels.py || { echo "STOP: src/labels.py has no keep_boxes"; exit 1; }
[ -f src/agent_run.py ] || { echo "STOP: src/agent_run.py missing (copy it from the Mac)"; exit 1; }
for f in ground_Qwen2.5-VL-3B-Instruct_$TAG qa_${N3}_raw_$TAG qa_Qwen2.5-VL-7B-Instruct_cropcenter_$TAG; do
  [ -f $R/$f.jsonl ] || { echo "STOP: $R/$f.jsonl missing"; exit 1; }
done
ls data/hdepic/labels/det_owlv2*.jsonl > /dev/null 2>&1 || { echo "STOP: OWLv2 detections (data/hdepic/labels/det_owlv2*.jsonl) missing"; exit 1; }
[ -f data/hdepic/labels/epic100_nouns.csv ] || echo "note: data/hdepic/labels/epic100_nouns.csv missing; labels.py will download it"
for m in guided center full; do
  n=$(ls data/hdepic/crops/$m 2>/dev/null | wc -l)
  echo "crops/$m: $n questions"
  [ "$n" -ge 277 ] || { echo "STOP: crops/$m has fewer than 277 questions"; exit 1; }
done
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true
echo "start $(date)"

# ---- 1 and 2 in parallel
for m in guided center full; do
  [ ! -f $R/qa_${N3}_crop${m}_$TAG.jsonl ] || echo "note: 3B crop$m output exists; resuming it"
done
CUDA_VISIBLE_DEVICES=0 python src/pilot.py qa_crop --data $D $SEL --model $M3 --crop_mode guided $X > logs/agent_zoom_guided.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 python src/pilot.py qa_crop --data $D $SEL --model $M3 --crop_mode center $X > logs/agent_zoom_center.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=2 python src/pilot.py qa_crop --data $D $SEL --model $M3 --crop_mode full   $X > logs/agent_zoom_full.log   2>&1 &
P2=$!
( python src/agent_run.py objfull --data $D $SEL > logs/agent_objfull.log 2>&1 &&
  CUDA_VISIBLE_DEVICES=3 python src/agent_run.py qa --data $D $SEL --model $M7 $X > logs/agent_qa7_objfull.log 2>&1 ) &
P3=$!
st=0
wait $P0 || { echo "3B guided FAILED (logs/agent_zoom_guided.log)"; st=1; }
wait $P1 || { echo "3B center FAILED (logs/agent_zoom_center.log)"; st=1; }
wait $P2 || { echo "3B full FAILED (logs/agent_zoom_full.log)"; st=1; }
[ $st -eq 0 ] || { echo "STOP: fix the 3B zoom run first (the 7B job on GPU 3 keeps running)"; wait $P3 || true; exit 1; }
echo "3B zoom runs done $(date)"

# ---- 3 the agent's decisions (needs all three 3B zoom outputs)
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i python src/agent_run.py decide --data $D $SEL --model $M3 --shard $i --nshards 3 $X --local_name $N3 > logs/agent_decide_$i.log 2>&1 &
  eval "Q$i=\$!"
done
wait $Q0 || { echo "decide part 0 FAILED (logs/agent_decide_0.log)"; st=1; }
wait $Q1 || { echo "decide part 1 FAILED (logs/agent_decide_1.log)"; st=1; }
wait $Q2 || { echo "decide part 2 FAILED (logs/agent_decide_2.log)"; st=1; }
wait $P3 || { echo "objects-only 756 px / 7B FAILED (logs/agent_objfull.log, logs/agent_qa7_objfull.log)"; st=1; }

# ---- summary (expect 277 everywhere)
echo "=== summary $(date)"
tail -n 1 logs/agent_objfull.log
for f in qa_${N3}_cropguided qa_${N3}_cropcenter qa_${N3}_cropfull qa_${N7}_cropobjfull; do
  python - "$R/${f}_$TAG.jsonl" <<'EOF'
import json, sys
rows = {}
for l in open(sys.argv[1]):
    if l.strip():
        r = json.loads(l); rows[r["id"]] = r
n = len(rows); ok = sum(r["pred"] == r["gold"] for r in rows.values())
print(f"{sys.argv[1].split('/')[-1]}: {n} questions, accuracy {100 * ok / max(n, 1):.1f}%")
EOF
done
cat $R/decide_${N3}_${TAG}_s{0,1,2}of3.jsonl | wc -l | xargs echo "decisions (expect 277):"
grep -h "decisions:" logs/agent_decide_*.log || true
echo "done. Copy back the 3B crop*, the 7B cropobjfull and the three decide_* files."
exit $st
