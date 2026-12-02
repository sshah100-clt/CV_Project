#!/usr/bin/env bash
# A GPT model as the cloud model of the agent, on BOTH datasets, with exactly the inputs the 7B received. No GPU.
#   HD-EPIC: the three uploads the agent can send (centre crop, objects only, question-guided objects) for all 1,094
#            questions (pilot 277 + plan 817)  (gpt_qa.py forms crop_center, crop_objfull, crop_qobj)
#   STAR:    the 4 face-blurred frames + prompt of star_qa.py, all 7,098 val questions  (gpt_qa.py --form star)
#   MODEL=<api model name> bash src/run_gpt_cloud.sh          (run inside tmux, from gpu_package, key in the env)
# Optional env: WORKERS (per job, default 4), MAX_OUT (default 2000), REASONING (default low; dropped if the model
#   rejects it), DETAIL (default low), PRICE_IN/PRICE_OUT ($ per 1M tokens) + MAX_USD (spend cap per job).
# 6 jobs (3 forms x 2 question sets) run in parallel; each resumes, and is retried up to 3 passes for transient
# errors. Outputs: data/hdepic/results/qa_<MODEL>_crop{center,objfull,qobj}_{f32_pt30_dense_dev,f32_dense_plan817}.jsonl
# Logs: logs/gptcloud_*.log
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
: "${MODEL:?set MODEL, e.g. MODEL=gpt-4o-2024-11-20}"
WORKERS=${WORKERS:-4}; MAX_OUT=${MAX_OUT:-2000}; REASONING=${REASONING:-low}; DETAIL=${DETAIL:-low}
D=data; R=data/hdepic/results; IDS=data/hdepic/plan817.txt
mkdir -p logs

# ---- 0. checks (STOP before any API call)
[ -n "${OPENAI_API_KEY:-}" ] || { echo "STOP: OPENAI_API_KEY is not set in this window"; exit 1; }
grep -q 'AGENT_FORMS = ("crop_objfull", "crop_qobj")' src/gpt_qa.py || { echo "STOP: src/gpt_qa.py is the old version"; exit 1; }
[ "$(grep -c . $IDS)" -eq 817 ] || { echo "STOP: $IDS does not have 817 ids"; exit 1; }
for f in $R/qa_Qwen2.5-VL-7B-Instruct_cropcenter_f32_pt30_dense_dev.jsonl $R/qa_Qwen2.5-VL-7B-Instruct_cropobjfull_f32_pt30_dense_dev.jsonl \
         $R/qa_Qwen2.5-VL-7B-Instruct_cropqobj_f32_pt30_dense_dev.jsonl $R/qa_Qwen2.5-VL-7B-Instruct_cropcenter_f32_dense_plan817.jsonl \
         $R/qa_Qwen2.5-VL-7B-Instruct_cropobjfull_f32_dense_plan817.jsonl $R/qa_Qwen2.5-VL-7B-Instruct_cropqobj_f32_dense_plan817.jsonl; do
  [ -f "$f" ] || { echo "STOP: $f missing (the 7B answers these forms are paired with)"; exit 1; }
done
[ -f $D/star/STAR_val.json ] || { echo "STOP: $D/star/STAR_val.json missing"; exit 1; }
ns=$(ls $D/star_frames/blur | grep -c "_[0-3].jpg$"); nq=$(python -c "import json; print(len(json.load(open('$D/star/STAR_val.json'))))")
[ "$ns" -ge $((4 * nq)) ] || { echo "STOP: $D/star_frames/blur has $ns frames, need $((4 * nq))"; exit 1; }
ls $D/results/star_Qwen2.5-VL-7B-Instruct_blur_[0-9].jsonl > /dev/null 2>&1 || { echo "STOP: the 7B STAR answers ($D/results/star_Qwen2.5-VL-7B-Instruct_blur_*.jsonl) missing"; exit 1; }
PILOT="--homes P01 --split dev --per_type 30 --dense"
PLAN="--ids $IDS --dense --nframes 32"
COMMON="--data $D --model $MODEL --detail $DETAIL --max_out $MAX_OUT --reasoning_effort $REASONING --workers $WORKERS --no_logprobs"   # the cloud's own confidence is not used
[ -n "${PRICE_IN:-}" ] && [ -n "${PRICE_OUT:-}" ] && COMMON="$COMMON --price_in $PRICE_IN --price_out $PRICE_OUT ${MAX_USD:+--max_usd $MAX_USD}"
for sel in pilot plan; do
  S=$PILOT; [ $sel = plan ] && S=$PLAN
  for form in crop_center crop_objfull crop_qobj; do
    python src/gpt_qa.py $COMMON $S --form $form --dry > logs/gptcloud_dry_${sel}_${form}.log 2>&1 \
      || { tail -n 5 logs/gptcloud_dry_${sel}_${form}.log; echo "STOP: dry run failed for $sel $form"; exit 1; }
    n=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['n_images'])" <(sed -n '/^{/,$p' logs/gptcloud_dry_${sel}_${form}.log))
    echo "check $sel $form: one request built, $n images"
  done
done
python src/gpt_qa.py $COMMON --form star --dry > logs/gptcloud_dry_star.log 2>&1 || { tail -n 5 logs/gptcloud_dry_star.log; echo "STOP: dry run failed for star"; exit 1; }
echo "check star: one request built, $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['n_images'])" <(sed -n '/^{/,$p' logs/gptcloud_dry_star.log)) images, $nq questions"
echo "start $(date)  model $MODEL"

# ---- 1. the 6 jobs in parallel, up to 3 passes each (a pass resumes; only missing questions are sent)
job() {  # sel form
  local S=$PILOT; [ $1 = plan ] && S=$PLAN; [ $1 = star ] && S="--workers $((2 * WORKERS))"
  for pass in 1 2 3; do
    python src/gpt_qa.py $COMMON $S --form $2 >> logs/gptcloud_${1}_${2}.log 2>&1
    grep -q "^0 questions to send" <(tail -n 50 logs/gptcloud_${1}_${2}.log | grep "questions to send" | tail -n 1) && return 0
    tail -n 1 logs/gptcloud_${1}_${2}.log | grep -q "STOPPED: .*\(HTTP 401\|HTTP 403\|spend cap\)" && return 1
  done
}
pids=()
for sel in pilot plan; do for form in crop_center crop_objfull crop_qobj; do
  job $sel $form & pids+=($!)
done; done
job star star & pids+=($!)
wait "${pids[@]}"

# ---- 2. summary: rows per file vs expected, parsed, accuracy (7B on the same questions for comparison)
python - "$R" "$MODEL" <<'EOF'
import json, sys, os
R, M = sys.argv[1], sys.argv[2].replace("/", "_")
ok_all = True
for tag, n in (("f32_pt30_dense_dev", 277), ("f32_dense_plan817", 817)):
    for f in ("cropcenter", "cropobjfull", "cropqobj"):
        g = os.path.join(R, f"qa_{M}_{f}_{tag}.jsonl")
        q = os.path.join(R, f"qa_Qwen2.5-VL-7B-Instruct_{f}_{tag}.jsonl")
        rows = {json.loads(l)["id"]: json.loads(l) for l in open(g)} if os.path.exists(g) else {}
        ref = {json.loads(l)["id"]: json.loads(l) for l in open(q)}
        both = [k for k in rows if k in ref]
        acc = 100 * sum(rows[k]["pred"] == rows[k]["gold"] for k in both) / max(len(both), 1)
        acc7 = 100 * sum(ref[k]["pred"] == ref[k]["gold"] for k in both) / max(len(both), 1)
        unp = sum(not r["parsed"] for r in rows.values())
        err = os.path.exists(g + ".errors.jsonl") and sum(1 for _ in open(g + ".errors.jsonl"))
        good = len(rows) >= len(ref)
        ok_all &= good
        print(f"{'OK  ' if good else 'MISSING'} {f:12s} {tag:20s} rows {len(rows)}/{len(ref)}  unparsed {unp}  "
              f"acc {acc:.1f} (7B {acc7:.1f} on the same)  error lines {err or 0}")
import glob
g = os.path.join("data/results", f"star_{M}_blur_0.jsonl")
rows = {json.loads(l)["question_id"]: json.loads(l) for l in open(g)} if os.path.exists(g) else {}
ref = {}
for f in glob.glob("data/results/star_Qwen2.5-VL-7B-Instruct_blur_[0-9].jsonl"):
    ref.update({json.loads(l)["question_id"]: json.loads(l) for l in open(f)})
both = [k for k in rows if k in ref]
acc = 100 * sum(rows[k]["pred"] == rows[k]["gold"] for k in both) / max(len(both), 1)
acc7 = 100 * sum(ref[k]["pred"] == ref[k]["gold"] for k in both) / max(len(both), 1)
good = len(rows) >= len(ref)
ok_all &= good
print(f"{'OK  ' if good else 'MISSING'} star blurred frames  rows {len(rows)}/{len(ref)}  unparsed {sum(not r['parsed'] for r in rows.values())}  "
      f"acc {acc:.1f} (7B {acc7:.1f} on the same)")
print("ALL COMPLETE" if ok_all else "NOT COMPLETE: rerun the same command (it resumes)")
EOF
echo "end $(date)"
