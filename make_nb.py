"""Builds agent.ipynb (run: python make_nb.py)."""
import json

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n")})

md("""
# Tool agent — a 0.5B model learns to call tools (baseline vs LoRA)

**Model:** Qwen2.5-0.5B-Instruct (494M). **Tools (made-up data):** get_weather, get_price, calculator,
convert_units, get_events. **Data:** 1200 template-generated training conversations, 100 held-out test requests
with different phrasing (24 need no tool). **Seed:** 42. **Precision:** fp16 (T4).

Upload this repo to `MyDrive/tool-agent/` first (or clone it).
""")
code("""
from google.colab import drive; drive.mount('/content/drive')
import os, sys
ROOT = '/content/drive/MyDrive/tool-agent'      # code + data + runs + results live here
os.chdir(ROOT); sys.path.insert(0, ROOT)
!pip install -q peft
!pip uninstall -y -q torchao   # Colab's old torchao breaks recent peft
""")
md("## 1. Tools and the agent loop")
code("""
from tools import call_tool, TOOLS
print(call_tool('get_weather', {'city': 'Oslo', 'day': 'tomorrow'}))
print(call_tool('convert_units', {'value': 10, 'from_unit': 'km', 'to_unit': 'mi'}))
print(call_tool('get_events', {'date': '2026-12-02'}))
""")
md("## 2. Data (deterministic, seed 42)")
code("""
!python make_data.py --out data --train 1200 --seed 42
!head -c 700 data/train.jsonl
""")
md("""
## 3. Baseline: the untouched model in the agent loop
Default chat template + tool schemas only. A second run adds a carefully written system prompt
(rules + argument formats), which shows how far prompting alone gets.
""")
code("""
!python evaluate.py --out results/baseline
!python evaluate.py --out results/baseline_prompt --better-prompt
""")
md("## 4. LoRA finetuning (loss on assistant turns only)")
code("""
!python train.py --out runs/lora_r16 --rank 16 --alpha 32 --lr 2e-4 --epochs 2 --bs 1 --grad-accum 16 --grad-ckpt
""")
code("""
!python evaluate.py --out results/lora --adapter runs/lora_r16/final
!python evaluate.py --out results/lora_prompt --adapter runs/lora_r16/final --better-prompt
""")
md("## 5. Results")
code("""
import json, pandas as pd
runs = ['baseline', 'baseline_prompt', 'lora', 'lora_prompt']
keys = ['call_validity', 'first_call_accuracy', 'call_accuracy', 'abstention', 'task_success']
M = {r: json.load(open(f'results/{r}/metrics.json')) for r in runs}
pd.DataFrame({r: {k: M[r][k] for k in keys} for r in runs}).T
""")
code("""
pd.DataFrame({r: M[r]['by_type'] for r in runs})
""")
md("## 6. Failure analysis")
code("""
T = {r: {x['id']: x for x in map(json.loads, open(f'results/{r}/traces.jsonl'))} for r in runs}
cats = pd.DataFrame({r: M[r]['failure_categories'] for r in runs}).fillna(0).astype(int)
cats
""")
code("""
# which baseline failures did LoRA fix, which remain, which are new?
b, l = T['baseline'], T['lora']
fixed = [i for i in b if b[i]['category'] and not l[i]['category']]
kept = [i for i in b if b[i]['category'] and l[i]['category']]
new = [i for i in b if not b[i]['category'] and l[i]['category']]
print(f'fixed {len(fixed)}  still failing {len(kept)}  introduced {len(new)}')
pd.crosstab(pd.Series([b[i]['category'] or 'ok' for i in b], name='baseline'),
            pd.Series([l[i]['category'] or 'ok' for i in b], name='lora'))
""")
code("""
def show(run, n=10):
    fails = [x for x in T[run].values() if x['category']][:n]
    for x in fails:
        print(f"[{x['category']}] {x['user']}")
        for t in x['turns']: print('   ->', t['text'][:160].replace(chr(10), ' '))
        print('   expected:', x['expected_calls'] or 'no tool', '\\n')
show('baseline'); print('=' * 80); show('lora')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("agent.ipynb", "w"), indent=1)
print("wrote agent.ipynb")
