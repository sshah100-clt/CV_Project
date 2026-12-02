"""Per-question decisions of the agent, for the demo slides. Runs agent_v3.py unchanged (same data, same order, same
random numbers) and records, for one policy, what happened to every question: the device's answer and confidence, each
upload the agent tried, the guard's score and threshold, and what was sent. Then checks that every reported number is
identical to the saved agent_v3 run, so the demo shows exactly the run in the results.

    python -m src.agent.agent_demo [--linker megaloc] [--policy "threshold 0.60 + guard budget 0.05"]
Output: results/agent/agent_demo_trail.json
"""
import os
import json
import argparse
import types

from src.agent import agent_v3 as V3
from src.routing import route_select as RS


def main(a):
    V3.TRAIL["name"] = a.policy
    tmp = a.out + ".rerun.json"
    args = types.SimpleNamespace(plan=a.plan, vqa=a.vqa, linker=a.linker, device_linker=a.linker, mock_plan=False,
                                 out=tmp, plan_model={})
    V3.main(args)
    new, old = json.load(open(tmp)), json.load(open(a.saved))
    same = json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)
    print(f"rerun identical to {a.saved}: {same}")
    if not same:
        raise SystemExit("STOP: the rerun differs from the saved run")
    os.remove(tmp)
    Q = {}
    for f in os.listdir(a.vqa):
        if f.endswith(".json"):
            for k, v in json.load(open(os.path.join(a.vqa, f))).items():
                Q[k] = dict(v, prototype=f[:-5])

    def load(name):
        d = RS.read(V3.PILOT.format(name))
        d.update(RS.read(V3.PLAN.format(name)))
        return d
    raw = load(V3.DEVICE)
    ans = {f: load(n) for f, (n, _) in V3.FORMS.items()}
    rows = []
    for r in V3.TRAIL["rows"]:
        k = r["qid"]
        q = Q[k]
        rows.append(dict(r, question=q["question"], choices=q["choices"], gold=q["correct_idx"], type=q["prototype"],
                         video=next(iter(q["inputs"].values()))["id"],
                         device_pred=raw[k]["pred"], device_conf=max(raw[k]["probs"]),
                         cloud_pred={f: ans[f][k]["pred"] for f in V3.FORMS}))
    json.dump({"policy": a.policy, "linker": a.linker, "rows": rows}, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out, len(rows), "questions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="results/agent/upload_plan.json")
    ap.add_argument("--vqa", default="data/hdepic/vqa")
    ap.add_argument("--linker", default="megaloc")
    ap.add_argument("--policy", default="threshold 0.60 + guard budget 0.05")
    ap.add_argument("--saved", default="results/agent/agent_v3_megaloc.json")
    ap.add_argument("--out", default="results/agent/agent_demo_trail.json")
    main(ap.parse_args())
