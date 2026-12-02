# server/: the GPU server code, exactly as it was run

This folder is the working folder that ran on the GPU server (4 x 24 GB GPUs). It is kept **unchanged**, so every
number in the reports can be traced to the code that produced it. The model runs (Qwen2.5-VL 3B / 7B / 32B, OWLv2,
SigLIP, MegaLoc, GPT-4o, GPT-6.2 Sol) are here. The analyses of their outputs (linking metrics, the agent replay) run on a laptop
CPU from `src/` at the repository root.

`src/data`, `src/qa`, `src/linking` and the rest at the repository root hold cleaned, renamed copies of the older
server files (see "Server file -> release file" below). The newer agent work (from the P01 agent onward) exists only
here: `agent_run*.py`, `plan_run.py`, `linkers.py`, `megaloc_model.py`, `run_agent*.sh`, `run_plan.sh` and
`run_qobj817.sh`, `run_gpt_cloud.sh`, plus the `--ids` option in `hdepic.py`, `pilot.py` and `labels.py`.

## How to run

Run everything from inside `server/`. The scripts `cd` to this folder themselves.

```
cd server
bash setup.sh                       # once: .venv + packages (requirements.txt), GPU check
mkdir -p data/hdepic && cp data_plan817.txt data/hdepic/plan817.txt     # question list for run_plan.sh / run_qobj817.sh
tmux new -s run 'bash src/run_plan.sh; bash'                            # every run: inside tmux
```

- `data/`, `logs/` and `hf_cache/` (about 90 GB of model weights) are created here and are not in git.
- Every run script checks its inputs first and stops with `STOP: ...` before using a GPU if something is missing.
- Every run resumes if it is interrupted: finished questions and images are skipped.
- `MOCK=1 bash src/<run>.sh` tests the plumbing with random model outputs and no GPU.
- Data downloads are described in `../DATA.md`.

## The runs, in the order they were done

| run script | what it does | main outputs (in `data/`) |
|---|---|---|
| `run_all.sh` | Charades-Link VLM linking model; STAR questions with the 3B / 7B / 32B | `charades_link/vlm_*.jsonl`, `results/star_*.jsonl` |
| `python src/hdepic.py ...` | HD-EPIC listing, download, frames (face-blurred), dense exact-time frames, 3B / 7B answers (commands `listing download frames dense qa`) | `hdepic/frames/`, `hdepic/vqa/` |
| `src/pilot_run.sh` | HD-EPIC pilot (P01, 277 dev questions): 3B / 7B / 32B on frames, crops, notes, planner | `hdepic/results/qa_*_f32_pt30_dense_dev.jsonl` |
| `src/pilot_run2.sh`, `src/pilot_run2b.sh` | fixed text and planner tests, full-frame control, blind baselines | same folder |
| `src/labels_run.sh` | OWLv2 object detector -> label-only and objects-only uploads | `hdepic/labels/det_owlv2*.jsonl`, `qa_*_labels_*`, `qa_*_objonly_*` |
| `src/privacy_run3.sh` | privacy of each upload form over the 9 homes; on-device gate | `hdepic/privacy3/` |
| `src/run_3b_zoom.sh` | the 3B on the 7B's zoomed inputs (can the device get the gain itself?) | `qa_Qwen2.5-VL-3B-Instruct_crop*` |
| `src/run_agent.sh` | P01 agent: 3B on crops, objects-only at 756 px + 7B, the 3B's own decisions | `qa_*_cropobjfull_*`, `decide_*` |
| `src/run_agent2.sh` | new upload forms: colour-changed objects (mild / strong), question-guided objects (qobj); linking images for all 1,217 plan uploads | `qa_*_crop{objjit_mild,objjit_strong,qobj}_*`, `hdepic/emb_siglip_link4_*.npz` |
| `src/run_agent3.sh` | baselines: low resolution (96 / 32 px), background blur; MegaLoc features for every form | `qa_*_crop{down96,down32,objblur}_*`, `hdepic/emb_{siglip,megaloc}_link5_*.npz`, `charades_link/emb_*_bank.npz` |
| `src/run_plan.sh` | 817 more questions from all 9 homes: 3B raw frames; 7B centre crop and objects only | `qa_*_{raw,cropcenter,cropobjfull}_f32_dense_plan817.jsonl` |
| `src/run_qobj817.sh` | the 7B on question-guided objects for the same 817 questions (after `run_plan.sh`) | `qa_Qwen2.5-VL-7B-Instruct_cropqobj_f32_dense_plan817.jsonl` |
| `MODEL=gpt-6.2-sol bash src/run_gpt_cloud.sh` | GPT-6.2 Sol as a second cloud model, with exactly the 7B's inputs: the three HD-EPIC uploads for all 1,094 questions, and all 7,098 STAR questions (no GPU; needs `OPENAI_API_KEY`; paid) | `qa_gpt-6.2-sol_crop{center,objfull,qobj}_*.jsonl`, `results/star_gpt-6.2-sol_blur_0.jsonl`, each with a `.meta.json` of its settings |

`run_agent2.sh` reads `data/hdepic/upload_plan.json`, which is made on the laptop by `src/agent/upload_plan.py` at the
repository root and then copied here. It is the single list of which frames make up each upload.

## Files in `server/src/`

**HD-EPIC data and question answering**
- `hdepic.py`: download, frames, questions, prompts, 3B / 7B / 32B answers on frames (`--ids FILE`: exact question list)
- `pilot.py`: P01 pilot upload forms: crops (guided / centre / full), notes, planner, grounding
- `labels.py`: OWLv2 object detector, label-only uploads, objects-only images
- `gpt_qa.py`, `gpt_cost.py`: a GPT model (GPT-4o in the pilot, GPT-6.2 Sol as the agent's second cloud model) on the same questions, prompts and images as the Qwen models; cost audit (needs `OPENAI_API_KEY`)
- `bbox_check.py`, `blur_stats.py`, `sanity_vlm.py`: checks (box axis order, how often blurring changes a frame, the VLM read-out)
- `analyze_pilot.py`: summary of the pilot answers

**Privacy-aware agent (the method)**
- `agent_run.py`: objects-only images at 756 px and the 7B on them; the 3B's own decisions
- `agent_run2.py`: renderer for the new forms (colour-changed objects, question-guided objects), with a self-check that it rebuilds the existing objects-only images exactly; 7B answers; SigLIP linking features
- `agent_run3.py`: standard defences (`down96`, `down32`, `objblur`); MegaLoc and SigLIP features for every form
- `plan_run.py`: video download and checks for the 817-question run
- `linkers.py`: one place that computes linking features (SigLIP, MegaLoc), on the server and on the laptop alike
- `embed_megaloc_charades.py`: MegaLoc features of all 29,541 blurred Charades frames (run on the laptop CPU, about 2.5 h; same loader `linkers.py`), for `src/agent/agent_star.py`
- `megaloc_model.py`: MegaLoc place-recognition model, vendored from github.com/gmberton/MegaLoc (MIT), commit and weight revision in its header
- `operators.py`: upload-cleaning operators (low resolution, background blur, link-breaking edits)

**Charades and STAR (household linking at scale)**
- `charades_link.py`: Charades-Link benchmark (frames, homes from subject IDs, upload variants)
- `charades_bank_rows.py`: which Charades frame each row of the 60-home feature bank is
- `embed.py`, `embed_views.py`: image features (SigLIP, CLIP, DINOv2) of frames and narrower views
- `link_eval.py`, `link_metrics.py`, `link_cv.py`, `attacker_train.py`: nearest-neighbour and trained linking models, metrics
- `vlm_attacker.py`: a VLM as the linking model; `gpu_analysis.py`: summary of that run
- `star_qa.py`, `utility.py`: STAR question answering per upload variant; zero-shot action-recognition proxy
- `privacy3.py`, `privb_engine.py`, `selector_eval.py`: privacy of each upload form, the linking engine, the leakage predictor
- `meva.py`: MEVA annotation reader (early exploration; no reported result)

## Server file -> release file (`src/` at the repository root)

| server | release | | server | release |
|---|---|---|---|---|
| `hdepic.py` | `src/data/hdepic.py` | | `attacker_train.py` | `src/linking/train_linker.py` |
| `charades_link.py` | `src/data/charades_link.py` | | `link_eval.py`, `link_cv.py`, `link_metrics.py` | `src/linking/` (same names) |
| `operators.py` | `src/data/upload_variants.py` | | `selector_eval.py` | `src/linking/selector_eval.py` |
| `embed.py`, `embed_views.py`, `blur_stats.py` | `src/data/` (same names) | | `vlm_attacker.py` | `src/linking/vlm_linker.py` |
| `bbox_check.py` | `src/data/check_bbox_order.py` | | `privb_engine.py` | `src/linking/linking_engine.py` |
| `pilot.py` | `src/qa/hdepic_pilot.py` | | `privacy3.py` | `src/privacy/upload_privacy.py` |
| `labels.py` | `src/qa/object_labels.py` | | `gpu_analysis.py` | `src/analysis/analyze_star_run.py` |
| `star_qa.py`, `gpt_qa.py`, `gpt_cost.py` | `src/qa/` (same names) | | `analyze_pilot.py` | `src/analysis/analyze_pilot.py` |
| `utility.py` | `src/qa/action_proxy.py` | | `sanity_vlm.py` | `src/qa/check_vlm.py` |

The release copies date from the first release. The server versions of `hdepic.py`, `pilot.py` and `labels.py`
have since gained `--ids` (an exact question list) and other options, which only the agent runs use.
