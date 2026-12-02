# Can a cloud provider link home video uploads?

Code for our course project on privacy in edge–cloud video question answering. A small vision-language model (VLM)
on a home device answers questions about home video. When it is unsure, it sends a few frames to a larger model in
the cloud. Faces are blurred, and a relay hides who sent each request. We ask two questions:

1. Can the cloud provider still tell which uploads come from the same home, from the images alone? We call this
   *linking*.
2. Can the device still get help from the cloud while keeping linking low?

The final report is [`report/main.pdf`](report/main.pdf) (CVPR 2026 format).

Course project, ITCS 6169/8169 (Computer Vision), UNC Charlotte, Fall 2026.
Group 1: Swapn Shah, Omckar Savlani, Kevin Richard.

## Setting

- **Device:** Qwen2.5-VL-3B. It sees the raw frames and answers multiple-choice questions.
- **Cloud:** Qwen2.5-VL-7B, and GPT-6.2 Sol (through the OpenAI API). Both see exactly the same uploads.
- **Uploads:** face-blurred frames, a centre crop, only the detected objects (the room greyed out), or only the objects
  that the question names (question-guided objects).
- **Provider:** keeps the uploads it receives and links them with an existing image model, SigLIP or the place
  recognition model MegaLoc. It does no training on our homes. An upload counts as linked if it is more similar to
  earlier uploads of its own home than 99% of comparisons with other homes are (1 wrong link in 100 allowed).
- **Device agent (our method):** send only when the device is unsure (confidence below 0.6); try the centre crop,
  then objects only, then question-guided objects; before sending, a *guard* checks whether the provider could link
  the upload and blocks it if so; an optional *budget* lets a small share of blocked uploads through.
- **Data:** HD-EPIC (9 kitchens, 1,094 questions on long head-camera videos) and Charades with STAR questions
  (140 homes, 7,098 questions). 149 homes in total.

## Main results

All numbers below are in the report and are reproduced by `scripts/run_final.sh` (see "Reproduce").

**Linking and accuracy when every question is sent** (report Table 1). Linked: MegaLoc, 1% false links.

| upload | accuracy, 7B cloud | accuracy, GPT-6.2 Sol cloud | linked |
|---|---|---|---|
| HD-EPIC: device only | 40.1 | 40.1 | – |
| HD-EPIC: centre crop | 46.6 | 75.0 | 92.5% |
| HD-EPIC: objects only | 36.4 | 66.9 | 54.1% |
| HD-EPIC: question-guided objects | 33.7 | 59.9 | 3.7% |
| Charades: device only | 65.2 | 65.2 | – |
| Charades: face-blurred frames | 68.3 | 75.4 | 69.4% |

**The device agent on HD-EPIC** (report Table 2). Accuracy (change over the device alone).

| policy | 7B cloud | GPT-6.2 Sol cloud | linked |
|---|---|---|---|
| send when unsure (no guard) | 47.0 (+6.9) | 71.0 (+30.9) | 94.3% |
| + guard | 42.3 (+2.2) | 55.6 (+15.4) | 0.3% |
| + guard, budget 5% | 43.1 (+3.0) | 56.8 (+16.6) | 5.5% |

Findings:

- Blurring faces and hiding the sender do not stop linking: the provider links 92.5% of centre crops (HD-EPIC) and
  69.4% of face-blurred uploads (Charades) to their home.
- The upload that helps the answers most is the one that reveals the home. Showing only the objects lowers linking
  but does not stop it.
- The guard keeps linking low. With the 7B, it keeps a small part of the gain; with GPT-6.2 Sol, a large part.
- On Charades, the 0.6 rule sends few videos, so the guard keeps little of the gain (report Table 3).
- A guard with a weaker linking model (SigLIP) than the provider's (MegaLoc) lets more linked uploads through
  (report Table 4).

## Repository

```
report/         the final report: LaTeX source (CVPR 2026 template), main.pdf, and the scripts that write its
                tables (tables/make_tables.py) and figure (figures/make_fig_tradeoff.py) from results/agent/
scripts/        setup and run scripts; run_final.sh reproduces the final report
src/            analyses (laptop CPU), run as modules from the repository root
  agent/          the device agent, replayed from saved model answers and image features
    upload_plan.py    which frames make up each HD-EPIC upload; which objects each question names
    agent_v3.py       HD-EPIC, 9 homes, 1,094 questions: threshold rule, guard, budget, random baseline
    agent_star.py     Charades / STAR, 140 homes: the same agent
    agent_demo.py     the per-question decisions of one policy (the example in report Figure 1)
    agent_v2.py       the earlier pilot agent (one home, 277 questions); agent_v3.py reuses its linking code
  linking/        linking tests and metrics (upload_link.py, link_metrics.py, scale_homes.py, ...)
  data/, qa/      dataset preparation and question answering (copies of the server code, see server/README.md)
  routing/, privacy/, analysis/   earlier analyses (see "Earlier results")
server/         the GPU server code exactly as it was run: every model run (Qwen2.5-VL, OWLv2, SigLIP, MegaLoc,
                GPT); see server/README.md
DATA.md         datasets, the data release, and the folder layout
```

Each file starts with a short description of what it does and how to run it.

## Reproduce

There are three levels. Each one needs only the data of the level before it.

### 1. The final report from the data release (CPU, about 15–20 minutes)

```
git clone https://github.com/sshah100-clt/CV_Project.git && cd CV_Project
bash scripts/setup.sh                                  # .venv with the pinned packages
python -m src.data.hdepic --data data questions        # HD-EPIC questions (30 small files from the HD-EPIC GitHub)
# download final_inputs.tar.gz (and, for the check, results_saved.tar.gz) from the GitHub release data-v2,
# then unpack them in the repository root:
tar -xzf final_inputs.tar.gz && tar -xzf results_saved.tar.gz
bash scripts/run_final.sh --check
cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`run_final.sh` runs every analysis behind the report, writes `results/agent/*.json`, the report's tables and
figure, and with `--check` compares every output with the saved results (they are identical). The analyses use
fixed random seeds, and `requirements.txt` pins numpy, scikit-learn and scipy, so the numbers match exactly.

### 2. Earlier analyses (CPU)

The earlier results (pilot study, linking against many homes, upload forms) use the release `data-v1`:

```
bash scripts/run_analysis.sh
```

### 3. The model runs (GPU server and API)

Every model output in the release was made by the code in `server/`, on a server with four 24 GB GPUs. The runs, in
order, with their inputs and outputs, are listed in `server/README.md`. They need the videos (see DATA.md). GPT-6.2 Sol
runs need an `OPENAI_API_KEY` and are paid. Every run script checks its inputs first, resumes after an interruption,
and accepts `MOCK=1` to test the pipeline with random model outputs and no GPU.

## Earlier results

Before the final agent, we ran a pilot study on one HD-EPIC home (277 questions) and broader linking tests on
Charades. Two findings from the pilot shaped the final design. First, Qwen2.5-VL-7B, Qwen2.5-VL-32B and GPT-4o, given
the same face-blurred frames as the device, were not clearly more accurate than the device; more image detail (crops)
was what helped. Second, text uploads (the device's notes, object labels) were less accurate than the device alone.
`scripts/run_analysis.sh` reproduces these results (`logs/analysis_*.log`).

## Notes

- HD-EPIC boxes in the questions are `(ymin, xmin, ymax, xmax)` in original pixels, as in the official evaluation.
  `src/data/hdepic.py` rewrites them to `x1 y1 x2 y2` in the pixels of the frames shown.
- On HD-EPIC, the 7B and GPT-6.2 Sol use the official HD-EPIC system prompt (answer with one letter).
- We use the HD-EPIC questions as published on 1 December 2026; `python -m src.data.hdepic --data data questions`
  downloads them, and we checked that they are identical to the files we used.

## License

No license has been chosen yet; all rights are reserved by the authors. The datasets keep their own licenses.
