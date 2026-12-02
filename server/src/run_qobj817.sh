#!/usr/bin/env bash
# After run_plan.sh: the 7B answers the 817 plan questions from QUESTION-GUIDED OBJECTS (qobj: only the kept boxes of
# the classes the question names, plus hands; all objects if it names none), the one upload form the stronger
# linking model (MegaLoc) could not link on the pilot. Exactly the pilot's renderer, prompt and settings
# (agent_run2.py, as run_agent2.sh). The linking images and features of these uploads already exist (pilot run, all
# 1,217 plan uploads of the 9 homes), so this is the only missing piece for the cross-home agent.
#   0. checks (STOP before any work): code version, upload plan = the Mac's, run_plan.sh outputs complete
#   1. CPU: crops/qobj/<question>/<j>.jpg for the 817 questions, after the self-check that the renderer rebuilds the
#      existing objects-only images exactly (now including the 817 questions' new crops/objfull)
#   2. the 7B on TWO GPUs per run (device_map="auto" splits the same model; same weights, inputs and numbers): some
#      plan questions have ~40k input tokens and ran out of memory on one 24 GB card in run_plan.sh.
#        GPUs 0,1: resume the 7B on objects only (run_plan.sh stopped at 142 of 817 with out-of-memory)
#        GPUs 2,3: the 7B on question-guided objects (after the images of step 1)
#      A run that fails is retried automatically on all 4 GPUs once the other has finished (resumes; nothing redone).
# Outputs: data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_cropqobj_f32_dense_plan817.jsonl (new),
#          data/hdepic/results/qa_Qwen2.5-VL-7B-Instruct_cropobjfull_f32_dense_plan817.jsonl (completed to 817)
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
N3=Qwen2.5-VL-3B-Instruct; N7=Qwen2.5-VL-7B-Instruct
[ -z "${MOCK:-}" ] || { N3=mock; N7=mock; echo "MOCK RUN: model outputs are random"; }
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
# (the python steps of run_plan.sh carry --ids ...plan817.txt; a leftover tmux shell named run_plan.sh does not count)
pgrep -f "python src/.*plan817" > /dev/null && { echo "STOP: a run_plan.sh step is still running (pgrep -af plan817); start this after it finishes"; exit 1; }
for f in ${N3}_raw ${N7}_cropcenter; do                 # run_plan.sh finished: these two are complete
  p=$R/qa_${f}_$TAG.jsonl
  if [ -n "${MOCK:-}" ] && [ ! -f $p ]; then echo "mock: $p not checked"; continue; fi
  [ -f $p ] || { echo "STOP: $p missing (run_plan.sh not finished?)"; exit 1; }
  n=$(python -c "import json,sys; print(len({json.loads(l)['id'] for l in open(sys.argv[1]) if l.strip()}))" $p)
  [ "$n" -eq 817 ] || { echo "STOP: $p has $n of 817 questions (run_plan.sh not finished?)"; exit 1; }
done
OBJ=$R/qa_${N7}_cropobjfull_$TAG.jsonl
n0=0
[ -f $OBJ ] && n0=$(python -c "import json,sys; print(len({json.loads(l)['id'] for l in open(sys.argv[1]) if l.strip()}))" $OBJ)
echo "objects only: $n0 of 817 answered so far (the rest now)"
n=$(python - "$D" "$IDS" <<'EOF'
import os, sys
d, ids = sys.argv[1:]
c = os.path.join(d, "hdepic", "crops")
ok = 0
for x in (l.strip() for l in open(ids)):
    if x and os.path.isdir(os.path.join(c, "full", x)) and os.path.isdir(os.path.join(c, "objfull", x)):
        ok += len(os.listdir(os.path.join(c, "objfull", x))) == len(os.listdir(os.path.join(c, "full", x)))
print(ok)
EOF
)
[ "$n" -eq 817 ] || { echo "STOP: crops/objfull complete for $n of 817 questions (crops/full as reference)"; exit 1; }
if [ -z "${MOCK:-}" ]; then
  for g in 0 1 2 3; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    [ "$free" -ge 20000 ] || { echo "STOP: GPU $g has only $free MiB free (all 4 needed)"; exit 1; }
  done
fi
avail=$(df -Pk . | awk 'NR==2 {print $4}')
[ "$avail" -ge 5242880 ] || { echo "STOP: only $((avail / 1048576)) GB free (need 5 GB for about 20,000 images)"; exit 1; }
echo "checks passed $(date) ($((avail / 1048576)) GB free)"

# ---- 1. GPUs 0,1: resume the 7B on objects only (in the background, while the CPU makes the qobj images)
objfull() { CUDA_VISIBLE_DEVICES=$1 python src/agent_run.py qa --data $D $SEL --model $M7 $X > logs/qobj817_objfull_$2.log 2>&1; }
qobj()    { CUDA_VISIBLE_DEVICES=$1 python src/agent_run2.py qa --data $D $SEL --model $M7 --form qobj $X > logs/qobj817_qa_$2.log 2>&1; }
if [ -n "${MOCK:-}" ] && [ -n "${FAIL_FIRST:-}" ]; then      # plumbing test of the retry: first attempts fail
  objfull() { [ "$2" = a ] && { echo "mock failure" > logs/qobj817_objfull_a.log; return 1; }; CUDA_VISIBLE_DEVICES=$1 python src/agent_run.py qa --data $D $SEL --model $M7 $X > logs/qobj817_objfull_$2.log 2>&1; }
  qobj()    { [ "$2" = a ] && { echo "mock failure" > logs/qobj817_qa_a.log; return 1; }; CUDA_VISIBLE_DEVICES=$1 python src/agent_run2.py qa --data $D $SEL --model $M7 --form qobj $X > logs/qobj817_qa_$2.log 2>&1; }
fi
objfull 0,1 a &
PO=$!

# ---- 2. qobj images (CPU)
python src/agent_run2.py prep --data $D $SEL --form qobj --workers $WORKERS > logs/qobj817_prep.log 2>&1 || true
grep -v "questions selected" logs/qobj817_prep.log | tail -n 8 || true
pst=0
grep -q "prep done" logs/qobj817_prep.log || { echo "STOP: prep did not finish (see the lines above, logs/qobj817_prep.log)"; pst=1; }
if [ $pst -eq 0 ]; then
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
  [ "$n" -eq 817 ] || { echo "STOP: crops/qobj complete for $n of 817 questions"; pst=1; }
fi
if [ $pst -ne 0 ]; then
  echo "waiting for the objects-only run to finish before stopping ..."
  wait $PO || true
  exit 1
fi
echo "images done $(date)"

# ---- 3. GPUs 2,3: the 7B on question-guided objects; then retry any failed run on all 4 GPUs (resumes)
sq=0; so=0
qobj 2,3 a || sq=1
wait $PO || so=1
if [ $so -ne 0 ]; then
  echo "objects only stopped on GPUs 0,1 ($(tail -n 1 logs/qobj817_objfull_a.log | cut -c1-150)); retrying on all 4 GPUs $(date)"
  objfull 0,1,2,3 b || { tail -n 3 logs/qobj817_objfull_b.log; echo "STOP: 7B objects only FAILED twice (logs/qobj817_objfull_b.log)"; exit 1; }
fi
if [ $sq -ne 0 ]; then
  echo "qobj stopped on GPUs 2,3 ($(tail -n 1 logs/qobj817_qa_a.log | cut -c1-150)); retrying on all 4 GPUs $(date)"
  qobj 0,1,2,3 b || { tail -n 3 logs/qobj817_qa_b.log; echo "STOP: 7B qobj FAILED twice (logs/qobj817_qa_b.log)"; exit 1; }
fi

# ---- summary (expect 817 each)
echo "=== summary $(date)"
python - "$R/qa_${N7}_cropqobj_$TAG.jsonl" "$R/qa_${N7}_cropobjfull_$TAG.jsonl" "$IDS" <<'EOF'
import json, sys
def rd(p):
    d = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l); d[r["id"]] = r
    return d
want = {x.strip() for x in open(sys.argv[3]) if x.strip()}
bad = 0
for p in sys.argv[1:3]:
    q = rd(p)
    ok = sum(r["pred"] == r["gold"] for r in q.values())
    print(f"{p.split('/')[-1]}: {len(q)} questions, accuracy {100 * ok / max(len(q), 1):.1f}%, all 817 listed questions: "
          f"{set(q) == want}, letter mass min {min(r['letter_mass'] for r in q.values()):.3f}, "
          f"input tokens max {max(r['n_tokens'] for r in q.values())}")
    bad += set(q) != want
sys.exit(bad)
EOF
echo "done. Copy back: $R/qa_${N7}_cropqobj_$TAG.jsonl, $R/qa_${N7}_cropobjfull_$TAG.jsonl, $R/qmeta_$TAG.jsonl"
