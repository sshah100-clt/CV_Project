#!/usr/bin/env bash
# Pack the derived data (model answers, features, episode lists) into archives for a GitHub release.
# No video frames and no dataset annotations are included: those come from the official dataset pages.
# The 32B household-profile outputs (guesses about real participants) are left out on purpose.
#   bash scripts/make_release.sh [root with data/, default: repo root] [output dir, default: release/] [v1|final]
# v1 (default): the archives of release data-v1. final: the archives of release data-v2 (inputs of run_final.sh and
# our saved outputs, from <root>/results/agent/).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(cd "${1:-.}" && pwd)
OUT=$(mkdir -p "${2:-release}" && cd "${2:-release}" && pwd)
pack() {  # pack <archive name> <paths relative to ROOT...>
  name=$1; shift
  (cd "$ROOT" && tar -czhf "$OUT/$name" --exclude "._*" "$@")
  echo "$name  $(du -h "$OUT/$name" | cut -f1)"
}

cd "$ROOT"
if [ "${3:-v1}" = "final" ]; then
  R=data/hdepic/results
  pack final_inputs.tar.gz \
    $(ls $R/qa_{Qwen2.5-VL-3B-Instruct_raw,Qwen2.5-VL-7B-Instruct_crop{center,objfull,qobj}}_f32_{pt30_dense_dev,dense_plan817}.jsonl) \
    $(ls $R/qa_gpt-6.2-sol_crop{center,objfull,qobj}_f32_{pt30_dense_dev,dense_plan817}.jsonl{,.meta.json}) \
    $(ls data/star/results/star_{Qwen2.5-VL-3B-Instruct_raw,Qwen2.5-VL-7B-Instruct_blur}_[0-9].jsonl) \
    data/star/results/star_gpt-6.2-sol_blur_0.jsonl data/star/results/star_gpt-6.2-sol_blur_0.jsonl.meta.json \
    data/hdepic/emb_siglip_{blur,blur_center,objonly}_s2.npz data/hdepic/emb_siglip_link4_qobj.npz \
    data/hdepic/emb_megaloc_link5_{blur,center,objonly,qobj}.npz \
    data/charades_link/{frames.json,near_duplicates.json,emb_siglip_blur.npy,emb_megaloc_blur.npy}
  mkdir -p "$OUT/tmp/results_saved/agent"
  cp results/agent/{upload_plan,agent_demo_trail}.json results/agent/agent_v3_{megaloc,siglip,megaloc_gsiglip,megaloc_gpt-6.2-sol}.json \
     results/agent/agent_star_{megaloc_gmegaloc,megaloc_gsiglip,siglip_gsiglip}_p{0,8}.json \
     results/agent/agent_star_megaloc_gmegaloc_p{0,8}_gpt-6.2-sol.json "$OUT/tmp/results_saved/agent/"
  (cd "$OUT/tmp" && tar -czf "$OUT/results_saved.tar.gz" results_saved) && rm -rf "$OUT/tmp"
  echo "results_saved.tar.gz  $(du -h "$OUT/results_saved.tar.gz" | cut -f1)"
  (cd "$OUT" && shasum -a 256 final_inputs.tar.gz results_saved.tar.gz > SHA256SUMS_final.txt)
  echo "written to $OUT"
  exit 0
fi
pack hdepic_results.tar.gz \
  data/hdepic/results \
  $(ls data/hdepic/privacy/*.json data/hdepic/privacy/emb_*.npz data/hdepic/privacy/{gate,ground,notes,vlmlink}_*.jsonl)
pack hdepic_features.tar.gz data/hdepic/emb_*.npz
pack charades_link.tar.gz \
  data/charades_link/{frames.json,near_duplicates.json,person_present.json,person_area.npy,episodes_vlm.json} \
  data/charades_link/emb_*.npy data/charades_link/emb_*_bank.npz data/charades_link/vlm_*.jsonl
pack star_results.tar.gz data/star/results/star_*.jsonl
(cd "$OUT" && shasum -a 256 *.tar.gz > SHA256SUMS.txt)
echo "written to $OUT"
