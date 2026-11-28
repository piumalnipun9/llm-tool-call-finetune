"""Builds agent.ipynb: every source file as a %%writefile cell, then data, baseline, LoRA and analysis.

  python make_nb.py
"""
import json
from pathlib import Path

SOURCES = ["tools.py", "make_data.py", "agent.py", "train.py", "evaluate.py"]
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n")})

md("""
# Scheduling agent: a 0.5B model learns to manage social media posts (baseline vs LoRA)

An agent for a social media scheduling app (brands = Facebook Pages with linked Instagram accounts).
It lists brands and posts, reads post stats and best posting times, creates posts, schedules and
unschedules them and edits captions. Brands and posts are simulated, so every request has a known
correct end state and tasks are graded automatically.

**Model:** Qwen2.5-0.5B-Instruct (494M). **Data:** 1,500 template conversations for training; 100 test
requests with brands never seen in training and different wording. **Seed:** 42. fp16.

Everything is in this notebook: section 1 writes the source files. About 30 minutes on a Colab T4. Finished steps are skipped, so it can be resumed.
""")
md("## 0. Setup")
code("""
import os, sys
IN_COLAB = 'google.colab' in sys.modules
ROOT = '/content/tool-agent' if IN_COLAB else os.getcwd()
os.makedirs(ROOT, exist_ok=True); os.chdir(ROOT); sys.path.insert(0, ROOT)
import importlib.metadata as md
def _v(p):
    try: return md.version(p)
    except md.PackageNotFoundError: return None
if (_v('transformers'), _v('peft'), _v('accelerate')) != ('5.22.1', '0.21.2', '1.16.0'):   # pinned versions
    !pip install -q transformers==5.22.1 peft==0.21.2 accelerate==1.16.0 pandas matplotlib
    !pip uninstall -y -q torchao   # an old torchao (Colab) breaks recent peft
import warnings; warnings.filterwarnings('ignore', message='IProgress not found')
import torch, transformers, peft
transformers.logging.set_verbosity_error(); transformers.logging.disable_progress_bar()
print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)
""")
md("## 1. Source code")
for src in SOURCES:
    md(f"### `{src}`")
    code(f"%%writefile {src}\n{Path(src).read_text().rstrip(chr(10))}")

md("## 2. The simulated app")
code("""
import importlib, json, tools; importlib.reload(tools)
w = tools.World(seed=1, split='test')
print(tools.call_tool(w, 'list_brands', {}))
print(json.dumps(tools.call_tool(w, 'list_posts', {'brand': 'Ember Pizza', 'status': 'draft'}), indent=1))
print(tools.call_tool(w, 'schedule_post', {'post_id': 'p_xxxxx', 'time': '2026-12-05T18:00'}))
""")
md("## 3. Data (deterministic, seed 42)")
code("""
!python make_data.py --out data --train 1500 --seed 42
ex = [json.loads(l) for l in open('data/train.jsonl')]
for m in next(e for e in ex if e['type'] == 'w_schedule')['messages']:
    print(f"{m['role']:>9}: {m['content'][:200]}")
""")
md("""
## 4. Baseline: the untouched model in the agent loop
Chat template + tool schemas + a one-line app system message (the same message the finetuned model sees).
A second run adds written rules (how to find post ids, time format, when not to call tools).
""")
code("""
# finished runs are skipped (delete results/ to rerun)
if not os.path.exists('results/baseline/metrics.json'):
    !python evaluate.py --out results/baseline
if not os.path.exists('results/baseline_prompt/metrics.json'):
    !python evaluate.py --out results/baseline_prompt --better-prompt
""")
md("## 5. LoRA finetuning (loss on assistant turns only)")
code("""
# effective batch 16; the reported run used batch 1 x 16 accumulation with gradient checkpointing (16 GB GPU)
if not os.path.exists('runs/lora_r16/run_config.json'):
    !python train.py --out runs/lora_r16 --rank 16 --alpha 32 --lr 2e-4 --epochs 2 --bs 1 --grad-accum 16 --grad-ckpt
if not os.path.exists('results/lora/metrics.json'):
    !python evaluate.py --out results/lora --adapter runs/lora_r16/final
if not os.path.exists('results/lora_prompt/metrics.json'):
    !python evaluate.py --out results/lora_prompt --adapter runs/lora_r16/final --better-prompt
""")
md("## 6. Results")
code("""
import pandas as pd
runs = ['baseline', 'baseline_prompt', 'lora', 'lora_prompt']
M = {r: json.load(open(f'results/{r}/metrics.json')) for r in runs}
keys = ['call_validity', 'call_accuracy', 'abstention', 'task_success']
display(pd.DataFrame({r: {k: M[r][k] for k in keys} | M[r]['by_group'] for r in runs}).T)
pd.DataFrame({r: M[r]['by_type'] for r in runs})
""")
code("""
log = json.load(open('runs/lora_r16/run_config.json'))
print({k: log[k] for k in ['train_examples', 'trainable_params', 'train_minutes', 'peak_gpu_gb']})
pd.DataFrame([h for h in log['log_history'] if 'loss' in h])[['epoch', 'loss']].plot(x='epoch', logy=True);
""")
md("## 7. Failure analysis")
code("""
T = {r: {x['id']: x for x in map(json.loads, open(f'results/{r}/traces.jsonl'))} for r in runs}
pd.DataFrame({r: M[r]['failure_categories'] for r in runs}).fillna(0).astype(int)
""")
code("""
b, l = T['baseline'], T['lora']
fixed = [i for i in b if b[i]['category'] and not l[i]['category']]
kept = [i for i in b if b[i]['category'] and l[i]['category']]
new = [i for i in b if not b[i]['category'] and l[i]['category']]
print(f'fixed {len(fixed)}  still failing {len(kept)}  introduced {len(new)}')
pd.crosstab(pd.Series([b[i]['category'] or 'ok' for i in b], name='baseline'),
            pd.Series([l[i]['category'] or 'ok' for i in b], name='lora'))
""")
code("""
def show(run, n=8):
    for x in [x for x in T[run].values() if x['category']][:n]:
        print(f"[{x['category']}] {x['user']}")
        for t, in zip(x['turns']): print('   ->', t['text'][:170].replace(chr(10), ' '))
        print('   gold:', [(c['name'], c['arguments']) for c in x['expected_calls']] or 'no tool', '\\n')
show('baseline', n=20); print('=' * 90); show('lora', n=20)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("agent.ipynb", "w"), indent=1)
print("wrote agent.ipynb")
