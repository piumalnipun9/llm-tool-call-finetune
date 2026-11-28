# tool-agent

A minimal tool-calling agent around a 0.5B model (Qwen2.5-0.5B-Instruct), and what LoRA finetuning
changes about it.

The agent loop: generate → parse `<tool_call>` blocks → run the tools → feed results back → repeat,
until the model answers in plain text (max 4 steps).

Five tools with made-up data, so answers can't come from memory: `get_weather`, `get_price`
(fictional catalogue), `calculator`, `convert_units`, `get_events` (fictional calendar).

## Results (100 held-out requests, different phrasing from training)

| | Untouched | + better prompt | LoRA |
|---|---|---|---|
| Call validity | 0.79 | 0.87 | **1.00** |
| Call accuracy (full trajectory) | 0.32 | 0.45 | **0.87** |
| Abstention (no tool when none needed) | 0.63 | 0.13 | **1.00** |
| Task success (end to end) | 0.40 | 0.40 | **0.87** |

Details and failure analysis: [REPORT.md](REPORT.md).

## Files

| File | What |
|---|---|
| `tools.py` | the five tools and their JSON schemas |
| `make_data.py` | template dataset: 1,200 train / 100 test conversations (seed 42) |
| `agent.py` | batched agent loop, call parsing, scoring, failure categories |
| `train.py` | LoRA SFT, loss on assistant turns only |
| `evaluate.py` | run the agent on the test set → `metrics.json`, `traces.jsonl` |
| `agent.ipynb` | end-to-end notebook (built by `make_nb.py`) |

```bash
python make_data.py --out data
python evaluate.py --out results/baseline
python train.py --out runs/lora_r16 --bs 1 --grad-accum 16 --grad-ckpt
python evaluate.py --out results/lora --adapter runs/lora_r16/final
```
