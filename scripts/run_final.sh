#!/usr/bin/env bash
# Every number in the final report (report/main.pdf), from the saved model answers and image features.
# CPU only: no video, no GPU, no API key. Inputs: the data release (DATA.md, "Final results") and the HD-EPIC
# questions. Takes about 15 to 20 minutes on a laptop. Output: results/agent/*.json, logs/final_*.log,
# report/tables/*.tex and report/figures/tradeoff.pdf.
#   bash scripts/run_final.sh            # everything
#   bash scripts/run_final.sh --check    # also compare every output with the saved copy in results_saved/
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p logs results/agent
run() { name=$1; shift; echo "== $name"; "$@" > logs/final_$name.log 2>&1; }

# 1. Which frames make up each HD-EPIC upload, and which objects each question names. Built from the SigLIP frame
#    index (release) and the official EPIC-KITCHENS-100 noun list (downloaded here).
N=data/hdepic/labels/epic100_nouns.csv
[ -f $N ] || { mkdir -p "$(dirname $N)"; curl -fsSL -o $N \
  https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/master/EPIC_100_noun_classes.csv; }
[ -f results/agent/upload_plan.json ] || run upload_plan python -m src.agent.upload_plan --out results/agent/upload_plan.json

# 2. The agent on HD-EPIC (1,094 questions, 9 homes). Provider's linking model / guard's linking model.
A=results/agent
run v3_megaloc   python -m src.agent.agent_v3 --linker megaloc --device_linker megaloc --out $A/agent_v3_megaloc.json
run v3_siglip    python -m src.agent.agent_v3 --linker siglip  --device_linker siglip  --out $A/agent_v3_siglip.json
run v3_gsiglip   python -m src.agent.agent_v3 --linker megaloc --device_linker siglip  --out $A/agent_v3_megaloc_gsiglip.json
run v3_gpt       python -m src.agent.agent_v3 --linker megaloc --device_linker megaloc --cloud gpt-6.2-sol \
                   --out $A/agent_v3_megaloc_gpt-6.2-sol.json

# 3. The agent on Charades / STAR (140 homes). --prior: earlier uploads of each home the provider already holds.
for p in 0 8; do
  run star_mm_p$p python -m src.agent.agent_star --linker megaloc --device_linker megaloc --prior $p \
                    --out $A/agent_star_megaloc_gmegaloc_p$p.json
  run star_ms_p$p python -m src.agent.agent_star --linker megaloc --device_linker siglip --prior $p \
                    --out $A/agent_star_megaloc_gsiglip_p$p.json
  run star_ss_p$p python -m src.agent.agent_star --linker siglip --device_linker siglip --prior $p \
                    --out $A/agent_star_siglip_gsiglip_p$p.json
  run star_gpt_p$p python -m src.agent.agent_star --linker megaloc --device_linker megaloc --prior $p --cloud gpt-6.2-sol \
                    --out $A/agent_star_megaloc_gmegaloc_p${p}_gpt-6.2-sol.json
done

# 4. The worked example of the report (Figure 1): per-question decisions of one policy. Reruns agent_v3 and stops
#    if the rerun differs from agent_v3_megaloc.json.
run demo python -m src.agent.agent_demo --saved $A/agent_v3_megaloc.json --out $A/agent_demo_trail.json

# 5. Tables and figure of the report, written from the files above.
run tables python report/tables/make_tables.py $A
run figure python report/figures/make_fig_tradeoff.py $A

# 6. Optional check against the saved results (unpack results_saved.tar.gz from the release first).
if [ "${1:-}" = "--check" ]; then
  python - <<'EOF'
import json, glob, os
def norm(d):   # run settings: the output path and unset options (older runs predate --cloud) are not results
    if isinstance(d, dict) and isinstance(d.get("args"), dict):
        d["args"] = {k: v for k, v in d["args"].items() if v is not None and k != "out"}
    return d
bad = 0
for f in sorted(glob.glob("results_saved/agent/*.json")):
    g = os.path.join("results/agent", os.path.basename(f))
    same = os.path.exists(g) and norm(json.load(open(f))) == norm(json.load(open(g)))
    bad += not same
    print("identical" if same else "DIFFERENT", os.path.basename(f))
raise SystemExit(f"{bad} file(s) differ" if bad else 0)
EOF
fi
echo "done; logs in logs/final_*.log"
