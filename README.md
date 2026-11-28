# tool-agent

A social media scheduling agent built on a 0.5B model (Qwen2.5-0.5B-Instruct), and what LoRA finetuning changes about it.

The agent works like the assistant of a content planner. One account runs several brands, each a Facebook Page
with a linked Instagram account. The agent can:
- list brands and posts
- read post stats and the best posting times
- create posts
- schedule and unschedule posts
- edit captions

Brands and posts are simulated, with a fresh world per request and a fixed "now" of 2026-12-01 09:00. So every
request has a known correct end state, and grading is automatic.

Agent loop: generate → parse `<tool_call>` blocks → run them → feed the results back → repeat, until a plain-text
answer (max 5 steps).

| Tool | Does |
|---|---|
| `list_brands` | brands on the account |
| `list_posts(brand, status?, date?)` | posts with their random ids (`p_7dw9b`), status, time, caption |
| `get_post_stats(post_id)` | reach, likes, comments, shares of a published post |
| `get_best_time(brand, platform)` | best weekday and hour from past results |
| `create_post(brand, platform, caption)` | new draft, returns its id |
| `schedule_post(post_id, time)` | `YYYY-MM-DDTHH:MM`; errors for past times or published posts |
| `unschedule_post(post_id)` | back to draft |
| `update_caption(post_id, caption)` | edit a draft or scheduled post |

## Results (100 test requests: unseen brands, different wording and date formats)

| | Untouched | + rules prompt | LoRA |
|---|---|---|---|
| Call validity | 0.90 | 0.76 | **0.98** |
| Call accuracy (whole call sequence) | 0.19 | 0.19 | **0.83** |
| Abstention (no tool when none needed) | 0.56 | 0.94 | **1.00** |
| Task success (end state + answer) | 0.26 | 0.30 | **0.85** |
| Success on writes | 0.02 | 0.00 | **0.86** |

**Untouched model:** it invents post ids instead of looking them up. It completed 1 of 42 write tasks.

**LoRA run:** 8.8M parameters, 2 epochs over 1,500 conversations, 31 minutes on an RTX 5000. It fixed 63 of the
baseline's 75 failures. The main remaining weakness is wording it was not trained on: "what is X *publishing*
on the 4th" was read as `status: "published"`.

## Files

| File | What |
|---|---|
| `tools.py` | simulated world (brands, posts) and the 8 tools with JSON schemas |
| `make_data.py` | template conversations: 1,500 train / 100 test (seed 42) |
| `agent.py` | batched agent loop, call parsing, end-state grading, failure categories |
| `train.py` | LoRA SFT, loss on assistant turns only |
| `evaluate.py` | run the agent → `metrics.json`, `traces.jsonl` (`--rescore` re-grades saved traces) |
| `agent.ipynb` | **all code + the whole experiment in one notebook** (built by `make_nb.py`) |

```bash
python make_data.py --out data
python evaluate.py --out results/baseline
python evaluate.py --out results/baseline_prompt --better-prompt
python train.py --out runs/lora_r16 --bs 1 --grad-accum 16 --grad-ckpt
python evaluate.py --out results/lora --adapter runs/lora_r16/final
```

Pinned: transformers 5.22.1, peft 0.21.2, accelerate 1.16.0, fp16.

`agent.ipynb` was run top to bottom on a free Colab T4 (torch 2.14.1): 29 minutes in total. Both baselines matched the
results above exactly; the retrained LoRA reached 0.83 task success and 0.82 call accuracy (GPU training is not bit-exact).
