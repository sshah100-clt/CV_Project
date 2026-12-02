"""Tables of the final report, written from the saved agent results (no model is run, nothing is retyped by hand).
    python make_tables.py [RESULTS_DIR]     (default results/agent, run from the repository root)
Writes tab_linking.tex, tab_hdepic.tex, tab_star.tex, tab_guard.tex next to this script."""
import os
import sys
import json

D = sys.argv[1] if len(sys.argv) > 1 else "results/agent"
HERE = os.path.dirname(os.path.abspath(__file__))


def v3(name):
    return {r["policy"]: r for r in json.load(open(os.path.join(D, name)))}


def star(name):
    return {r["policy"]: r for r in json.load(open(os.path.join(D, name)))["rows"]}


H7, HG, HS = v3("agent_v3_megaloc.json"), v3("agent_v3_megaloc_gpt-6.2-sol.json"), v3("agent_v3_siglip.json")
HW = v3("agent_v3_megaloc_gsiglip.json")                 # provider MegaLoc, guard SigLIP
S7, SG = star("agent_star_megaloc_gmegaloc_p8.json"), star("agent_star_megaloc_gmegaloc_p8_gpt-6.2-sol.json")
S0 = star("agent_star_megaloc_gmegaloc_p0.json")
SS8, SS0 = star("agent_star_siglip_gsiglip_p8.json"), star("agent_star_siglip_gsiglip_p0.json")
SW8, SW0 = star("agent_star_megaloc_gsiglip_p8.json"), star("agent_star_megaloc_gsiglip_p0.json")

pc = lambda x: f"{100 * x:.1f}"
f1 = lambda x: f"{x:.1f}"


def acc(R, k, dev):
    a = R[k]["acc"]
    d = f"{a - dev:+.1f}".replace("-", "$-$")
    return f1(a) if k == "device only" else f"{a:.1f} ({d})"


def hlink(R, k, key="link_other_video"):
    return pc(R[k][key]["tpr1"]) if "tpr1" in R[k][key] else "--"


def write(name, s):
    open(os.path.join(HERE, name), "w").write(s)
    print("wrote", name)


# ---------------------------------------------------------------- Table 1: linking and accuracy by kind of upload
dev_h, dev_s = H7["device only"]["acc"], S7["device only"]["acc"]
rows = []
rows.append(r"\multicolumn{8}{l}{\emph{HD-EPIC, 1,094 questions, 9 homes (rank-1 among 9 homes, chance 11.1\%)}} \\")
rows.append(f"Device only (no upload) & {f1(dev_h)} & {f1(HG['device only']['acc'])} & -- & -- & -- & -- & -- \\\\")
for k, lab in [("always center", "Centre crop"), ("always objfull", "Objects only"), ("always qobj", "Question-guided objects")]:
    L, S = H7[k]["link_other_video"], HS[k]["link_other_video"]
    rows.append(f"{lab} & {acc(H7, k, dev_h)} & {acc(HG, k, dev_h)} & {pc(L['tpr1'])} & {pc(L['tpr01'])} & "
                f"{L['auc']:.2f} & {pc(L['rank1'])} & {pc(S['tpr1'])} \\\\")
rows.append(r"\midrule")
nh = S7["always"]["link"]["homes"]
rows.append(r"\multicolumn{8}{l}{\emph{Charades / STAR, 7,098 questions, 140 homes (rank-1 among about "
            f"{nh:.0f}" r" homes, chance under 1\%)}} \\")
rows.append(f"Device only (no upload) & {f1(dev_s)} & {f1(SG['device only']['acc'])} & -- & -- & -- & -- & -- \\\\")
for R, RS, lab in [(S7, SS8, "Face-blurred frames"), (S0, SS0, r"\quad provider holds no earlier uploads")]:
    L, S = R["always"]["link"], RS["always"]["link"]
    a7 = acc(S7, "always", dev_s) if R is S7 else ""
    ag = acc(SG, "always", dev_s) if R is S7 else ""
    rows.append(f"{lab} & {a7} & {ag} & {pc(L['tpr1'])} & {pc(L['tpr01'])} & {L['auc']:.2f} & {pc(L['rank1'])} & "
                f"{pc(S['tpr1'])} \\\\")
write("tab_linking.tex", "\n".join(rows) + "\n")
print("  HD-EPIC linking events (always):", H7["always center"]["link_other_video"]["n"],
      "Charades:", S7["always"]["link"]["n"], S0["always"]["link"]["n"], "homes p0", S0["always"]["link"]["homes"])

# ---------------------------------------------------------------- Table 2: the agent on HD-EPIC
P = [("device only", "Device only"), ("always center", "Always send (centre crop)"),
     ("threshold 0.60 -> center", "Send when unsure"), ("threshold 0.60 + guard", r"\quad + guard"),
     ("threshold 0.60 + guard budget 0.05", r"\quad + budget 5\%"), ("threshold 0.60 + guard budget 0.10", r"\quad + budget 10\%"),
     ("threshold 0.60 + guard budget 0.20", r"\quad + budget 20\%"), ("threshold 0.60 + guard budget 0.40", r"\quad + budget 40\%")]
rows = []
for k, lab in P:
    r7, rg = H7[k], HG[k]
    assert r7["sent"] == rg["sent"] and r7["link_other_video"] == rg["link_other_video"], k   # same uploads
    rnd = (f"{r7['random_same_counts_acc']:.1f} / {rg['random_same_counts_acc']:.1f}"
           if "random_same_counts_acc" in r7 else "--")
    lk = f"{hlink(H7, k)} ({r7['link_other_video']['n']})" if r7["sent"] else "--"
    rows.append(f"{lab} & {r7['sent']} & {acc(H7, k, dev_h)} & {acc(HG, k, dev_h)} & {rnd} & {lk} \\\\")
    if k == "threshold 0.60 -> center":
        rows.append(r"\midrule")
    if k == "always center":
        rows.append(r"\midrule")
write("tab_hdepic.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 3: the agent on Charades / STAR
P = [("device only", "Device only"), ("always", "Always send"), ("threshold 0.60", "Send when unsure"),
     ("threshold 0.60 + guard", r"\quad + guard"), ("threshold 0.60 + guard budget 0.05", r"\quad + budget 5\%"),
     ("threshold 0.60 + guard budget 0.10", r"\quad + budget 10\%"), ("threshold 0.60 + guard budget 0.20", r"\quad + budget 20\%"),
     ("threshold 0.60 + guard budget 0.40", r"\quad + budget 40\%")]
rows = []
for k, lab in P:
    r7, rg, r0 = S7[k], SG[k], S0[k]
    assert r7["sent_videos"] == rg["sent_videos"] and r7["link"] == rg["link"], k
    lk = f"{pc(r7['link']['tpr1'])} ({r7['link']['n']})" if "tpr1" in r7["link"] else "--"
    l0 = f"{pc(r0['link']['tpr1'])} ({r0['link']['n']})" if "tpr1" in r0["link"] else "--"
    rows.append(f"{lab} & {r7['sent_videos']} & {acc(S7, k, dev_s)} & {acc(SG, k, dev_s)} & {lk} & {l0} \\\\")
    if k in ("always", "threshold 0.60"):
        rows.append(r"\midrule")
write("tab_star.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 4: guard as strong as the provider or weaker
rows = []
for k, lab in [("threshold 0.60 + guard", "No budget"), ("threshold 0.60 + guard budget 0.05", r"Budget 5\%"),
               ("threshold 0.60 + guard budget 0.20", r"Budget 20\%")]:
    rows.append(f"{lab} & {hlink(H7, k)} & {hlink(HW, k)} & {pc(S7[k]['link']['tpr1'])} & {pc(SW8[k]['link']['tpr1'])} & "
                f"{pc(S0[k]['link']['tpr1'])} & {pc(SW0[k]['link']['tpr1'])} \\\\")
write("tab_guard.tex", "\n".join(rows) + "\n")
print("  weak guard sends HD-EPIC:", [HW[k]["sent"] for k in HW if "threshold" in k],
      "matched:", [H7[k]["sent"] for k in H7 if "threshold" in k])
