"""Figure 2 of the final report: accuracy against linking on HD-EPIC (1,094 questions, 9 homes), 7B and GPT cloud.
Reads the saved agent results (no model is run). Linked = share of sent uploads linked to their home across
sessions at 1% false links (MegaLoc provider and guard).
    python make_fig_tradeoff.py [RESULTS_DIR]     (default results/agent, run from the repository root)"""
import os
import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "results/agent"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tradeoff.pdf")
ROWS = [("always center", "Always centre crop"), ("always objfull", "Always objects only"),
        ("always qobj", "Always question-guided"), ("threshold 0.60 -> center", "Send when unsure"),
        ("threshold 0.60 + guard", "+ guard"), ("threshold 0.60 + guard budget 0.05", "+ budget 5%"),
        ("threshold 0.60 + guard budget 0.20", "+ budget 20%"), ("threshold 0.60 + guard budget 0.40", "+ budget 40%")]


def load(name):
    return {r["policy"]: r for r in json.load(open(os.path.join(D, name)))}


runs = [("Qwen2.5-VL-7B cloud", load("agent_v3_megaloc.json"), "#6E7275", "o"),
        ("GPT-6.2 Sol cloud", load("agent_v3_megaloc_gpt-6.2-sol.json"), "#005035", "s")]
dev = runs[0][1]["device only"]["acc"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.3, 2.45))
ax.axhline(dev, color="#999999", lw=0.8, ls="--")
ax.text(99, dev - 0.8, f"device only ({dev:.1f})", ha="right", va="top", fontsize=7, color="#555555")
for lab, R, col, mk in runs:
    xs = [100 * R[k]["link_other_video"]["tpr1"] for k, _ in ROWS]
    ys = [R[k]["acc"] for k, _ in ROWS]
    line = [4, 5, 6, 7, 3]                                       # guard, budgets 5/20/40%, then no guard
    ax.plot([xs[i] for i in line], [ys[i] for i in line], color=col, lw=0.8, zorder=1)
    ax.scatter(xs, ys, s=16, color=col, marker=mk, label=lab, zorder=2)
    if lab.startswith("GPT"):
        for (k, name), x, y in zip(ROWS, xs, ys):
            off = {"always center": (-6, -1), "always objfull": (-5, 3), "always qobj": (2, 5),
                   "threshold 0.60 -> center": (-6, 0), "threshold 0.60 + guard": (4, -9),
                   "threshold 0.60 + guard budget 0.05": (5, -3), "threshold 0.60 + guard budget 0.20": (4, -9),
                   "threshold 0.60 + guard budget 0.40": (5, -4)}[k]
            ax.annotate(name, (x, y), xytext=off, textcoords="offset points", fontsize=6,
                        ha="right" if off[0] < 0 else "left", color="#222222")
ax.set_xlim(-3, 100)
ax.set_ylim(30, 80)
ax.set_xlabel("Uploads linked to their home (%), 1% false links")
ax.set_ylabel("Accuracy (%)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", fontsize=6.5, frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT)
print("wrote", OUT)
