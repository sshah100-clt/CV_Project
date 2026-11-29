#!/usr/bin/env bash
# After run_plan.sh: the 7B answers the 817 plan questions from QUESTION-GUIDED OBJECTS (qobj: only the kept boxes of
# the classes the question names, plus hands; all objects if it names none), the one upload form the stronger
# linking model (MegaLoc) could not link on the pilot. Exactly the pilot's renderer, prompt and settings
# (agent_run2.py, as run_agent2.sh). The linking images and features of these uploads already exist (pilot run, all
# 1,217 plan uploads of the 9 homes), so this is the only missing piece for the cross-home agent.
#   0. checks (STOP before any work): code version, upload plan = the Mac's, run_plan.sh outputs complete
#   1. CPU: crops/qobj/<question>/<j>.jpg for the 817 questions, after the self-check that the renderer rebuilds the
#      existing objects-only images exactly (now including the 817 questions' new crops/objfull)
#   2. one GPU (the first with >= 20 GB free): the 7B answers the 817 questions (largest first)
# Output: data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_cropqobj_f32_dense_plan817.jsonl
# Resumes if interrupted. Logs: logs/qobj817_*.log.   Run inside tmux from gpu_package:   bash src/run_qobj817.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$PWD/data
IDS=data/hdepic/plan817.txt
SEL="--ids $IDS --dense --nframes 32"
M7=Qwen/Qwen2.5-VL-7B-Instruct
TAG=f32_dense_plan817
R=data/hdepic/results
PLAN_MD5=d609a7f147d2aa9b25c609cb7954d924          # results/agent/upload_plan.json on the Mac
mkdir -p logs
X=${MOCK:+--mock}
N7=Qwen2.5-VL-7B-Instruct
[ -z "${MOCK:-}" ] || { N7=mock; echo "MOCK RUN: model outputs are random"; }
WORKERS=${WORKERS:-16}

# ---- 0. checks
for f in src/agent_run2.py src/agent_run.py src/labels.py src/pilot.py src/hdepic.py $IDS \
         data/hdepic/upload_plan.json data/hdepic/upload_plan_nouns.csv data/charades_link/emb_siglip_objonly_bank_rows.json; do
  [ -f $f ] || { echo "STOP: $f missing"; exit 1; }
done
grep -q 'with --ids, prep makes only the qobj images' src/agent_run2.py || { echo "STOP: src/agent_run2.py is the old version (no --ids)"; exit 1; }
grep -q 'getattr(args, "ids", None)' src/hdepic.py || { echo "STOP: src/hdepic.py is the old version (no --ids)"; exit 1; }
[ "$(grep -c . $IDS)" -eq 817 ] || { echo "STOP: $IDS does not have 817 ids"; exit 1; }
[ "$(md5sum data/hdepic/upload_plan.json | cut -d' ' -f1)" = "$PLAN_MD5" ] || { echo "STOP: data/hdepic/upload_plan.json is not the Mac's plan (md5)"; exit 1; }
pgrep -f "src/run_plan\.sh" > /dev/null && { echo "STOP: run_plan.sh is still running; start this after it finishes"; exit 1; }
for f in ${N7}_cropobjfull ${N7}_cropcenter; do          # run_plan.sh finished: its 7B outputs are complete
  p=$R/qa_${f}_$TAG.jsonl
  [ -f $p ] || { echo "STOP: $p missing (run_plan.sh not finished?)"; exit 1; }
  n=$(python -c "import json,sys; print(len({json.loads(l)['id'] for l in open(sys.argv[1]) if l.strip()}))" $p)
  [ "$n" -eq 817 ] || { echo "STOP: $p has $n of 817 questions (run_plan.sh not finished?)"; exit 1; }
done
for m in full objfull; do
  n=$(python - "$D" "$IDS" "$m" <<'EOF'
import os, sys
d, ids, m = sys.argv[1:]
print(sum(os.path.isdir(os.path.join(d, "hdepic", "crops", m, x.strip())) for x in open(ids) if x.strip()))
EOF
)
  [ "$n" -eq 817 ] || { echo "STOP: crops/$m exists for $n of 817 questions"; exit 1; }
done
GPU=0
if [ -z "${MOCK:-}" ]; then
  GPU=""
  for g in 0 1 2 3; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    [ "$free" -ge 20000 ] && { GPU=$g; break; }
  done
  [ -n "$GPU" ] || { echo "STOP: no GPU with 20000 MiB free"; exit 1; }
fi
avail=$(df -Pk . | awk 'NR==2 {print $4}')
[ "$avail" -ge 5242880 ] || { echo "STOP: only $((avail / 1048576)) GB free (need 5 GB for about 20,000 images)"; exit 1; }
echo "checks passed $(date) ($((avail / 1048576)) GB free, GPU $GPU)"

# ---- 1. images (CPU)
python src/agent_run2.py prep --data $D $SEL --form qobj --workers $WORKERS > logs/qobj817_prep.log 2>&1 || true
grep -v "questions selected" logs/qobj817_prep.log | tail -n 8 || true
grep -q "prep done" logs/qobj817_prep.log || { echo "STOP: prep did not finish (see the lines above, logs/qobj817_prep.log)"; exit 1; }
n=$(python - "$D" "$IDS" <<'EOF'
import os, sys
d, ids = sys.argv[1:]
c = os.path.join(d, "hdepic", "crops")
ok = 0
for x in (l.strip() for l in open(ids)):
    if x and os.path.isdir(os.path.join(c, "qobj", x)):
        ok += len(os.listdir(os.path.join(c, "qobj", x))) == len(os.listdir(os.path.join(c, "full", x)))
print(ok)
EOF
)
[ "$n" -eq 817 ] || { echo "STOP: crops/qobj complete for $n of 817 questions"; exit 1; }
echo "images done $(date)"

# ---- 2. the 7B on question-guided objects (one GPU)
CUDA_VISIBLE_DEVICES=$GPU python src/agent_run2.py qa --data $D $SEL --model $M7 --form qobj $X > logs/qobj817_qa.log 2>&1 \
  || { tail -n 5 logs/qobj817_qa.log; echo "STOP: 7B qobj FAILED (logs/qobj817_qa.log); rerun to resume"; exit 1; }

# ---- summary (expect 817)
echo "=== summary $(date)"
python - "$R/qa_${N7}_cropqobj_$TAG.jsonl" "$R/qa_${N7}_cropobjfull_$TAG.jsonl" <<'EOF'
import json, sys
def rd(p):
    d = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l); d[r["id"]] = r
    return d
q, o = rd(sys.argv[1]), rd(sys.argv[2])
ok = sum(r["pred"] == r["gold"] for r in q.values())
print(f"{sys.argv[1].split('/')[-1]}: {len(q)} questions, accuracy {100 * ok / max(len(q), 1):.1f}%, "
      f"same questions as objects-only: {set(q) == set(o)}, letter mass min {min(r['letter_mass'] for r in q.values()):.3f}")
sys.exit(0 if len(q) == 817 and set(q) == set(o) else 1)
EOF
echo "done. Copy back: $R/qa_${N7}_cropqobj_$TAG.jsonl and $R/qmeta_$TAG.jsonl"
