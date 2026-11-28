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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--better-prompt", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    set_seed(42)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).cuda().eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()

    exs = [json.loads(l) for l in open(Path(a.data) / f"{a.split}.jsonl")]
    traces = run_agent(model, tok, [e["user"] for e in exs], system=BETTER_PROMPT if a.better_prompt else None,
                       bs=a.bs)
    rows = []
    with open(out / "traces.jsonl", "w") as f:
        for e, t in zip(exs, traces):
            r = score(e, t)
            rows.append(r)
            f.write(json.dumps({**r, "user": e["user"], "expected_calls": e["expected_calls"],
                                "check": e["check"], "turns": t["turns"], "final": t["final"],
                                "stop": t["stop"]}) + "\n")
    m = summarize(rows)
    json.dump(m, open(out / "metrics.json", "w"), indent=2)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
