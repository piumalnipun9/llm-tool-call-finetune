"""Run the agent on the test set and score it.

  python evaluate.py --data data --out results/baseline                      # untouched model
  python evaluate.py --data data --out results/baseline_prompt --better-prompt
  python evaluate.py --data data --out results/lora --adapter runs/lora_r16/final
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from agent import BETTER_PROMPT, MODEL_ID, run_agent, score, summarize
from tools import World, call_tool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--better-prompt", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--rescore", action="store_true", help="re-grade saved traces.jsonl without running the model")
    a = ap.parse_args()
    set_seed(42)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    exs = [json.loads(l) for l in open(Path(a.data) / f"{a.split}.jsonl")]
    if a.rescore:
        return write(out, exs, rescore_traces(out, exs))

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).cuda().eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()

    traces = run_agent(model, tok, exs, system_extra=BETTER_PROMPT if a.better_prompt else None, bs=a.bs)
    write(out, exs, traces)


def rescore_traces(out, exs):
    """Rebuild traces from traces.jsonl: replaying the saved calls on a fresh World gives the same end state."""
    saved = {x["id"]: x for x in map(json.loads, open(out / "traces.jsonl"))}
    traces = []
    for e in exs:
        s = saved[e["id"]]
        w = World(e["world_seed"], e["split"])
        calls = [c for t in s["turns"] if t["status"] == "valid" for c in t["calls"]]
        results = [call_tool(w, c["name"], c["arguments"]) for c in calls]
        traces.append({"turns": s["turns"], "calls": calls, "results": results, "final": s["final"],
                       "stop": s["stop"], "world": w})
    return traces


def write(out, exs, traces):
    rows = []
    with open(out / "traces.jsonl", "w") as f:
        for e, t in zip(exs, traces):
            r = score(e, t)
            rows.append(r)
            f.write(json.dumps({**r, "user": e["user"], "expected_calls": e["expected_calls"],
                                "check": e["check"], "turns": t["turns"], "final": t["final"],
                                "stop": t["stop"], "results": t["results"]}) + "\n")
    m = summarize(rows)
    json.dump(m, open(out / "metrics.json", "w"), indent=2)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
