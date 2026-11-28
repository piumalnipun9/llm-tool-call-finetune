# Teaching a 0.5B model to call tools with LoRA

**Setup.**
- **Model:** Qwen2.5-0.5B-Instruct (494M parameters). It uses its native chat template with Hermes-style `<tool_call>{json}</tool_call>` output.
- **Tools:** five Python tools with made-up data, so answers cannot come from memory: `get_weather(city, day)`, `get_price(item)` (a fictional catalogue), `calculator(expression)`, `convert_units(value, from_unit, to_unit)` and `get_events(date)` (a fictional calendar).
- **Agent loop:** generate, parse every `<tool_call>` block, execute, append the results as tool turns, and repeat. It stops on a plain-text answer, a malformed call, or after 4 steps. Decoding is greedy.
- **Data:** template-generated with seed 42.
  - **Train:** 1,200 conversations. 20% need no tool, and 15% need two chained calls (price → calculator, weather → °F conversion).
  - **Test:** 100 requests (76 need a tool, 24 don't), written from separate phrasing templates. No test request appears in training, and half of the test cities and products never occur in training.
- **LoRA:** r = 16, α = 32, dropout 0.05, applied to all attention and MLP projections. That is 8.8M trainable parameters (1.75%).
  - **Optimiser and schedule:** lr 2e-4 with cosine decay, 2 epochs, effective batch 16 (150 steps), fp16.
  - **Loss:** on assistant turns only, i.e. tool calls and final answers, located through the template's character offsets.
  - **Cost:** 29 min on a free-tier T4 (shared with another job), 2.6 GB peak memory.
- **Prompt baseline:** besides the untouched model, I evaluated a hand-written system prompt that spells out when to call a tool, the argument formats and the two-step chains. This answers the "would a better prompt be enough?" question with data.

| Test set (n = 100) | Baseline | Baseline + better prompt | **LoRA** | LoRA + prompt |
|---|---|---|---|---|
| Call validity (parses, known tool), n = 76 | 0.79 | 0.87 | **1.00** | 0.95 |
| Call accuracy, first call (right tool and arguments) | 0.38 | 0.51 | **0.89** | 0.89 |
| Call accuracy, full trajectory | 0.32 | 0.45 | **0.87** | 0.83 |
| Abstention (no tool when none needed), n = 24 | 0.63 | 0.13 | **1.00** | 1.00 |
| **Task success, end to end** | 0.40 | 0.40 | **0.87** | 0.85 |
| Task success, two-call chains, n = 18 | 0.00 | 0.00 | **0.83** | 0.83 |

**Failure analysis.** Each failing example gets one primary category; this reports all 64 baseline failures and all 14 LoRA failures. LoRA **fixed 52** failures, **12 remain** and it **introduced 2**.

| Category | Baseline | LoRA | Typical example |
|---|---|---|---|
| Wrong tool | 14 | 1 | kg → lb done in `calculator` with its own conversion factor; `calculator("9 * $10")` before looking up the price |
| Wrong argument | 17 | 7 | `day: "after_today"` / `"morning"`; year 2023; `"trekkahikingboots"`; `from_unit: "lbs"` |
| No call (answered directly) | 12 | 0 | "Could you specify today or tomorrow?" instead of calling `get_weather` |
| Unnecessary call | 9 | 0 | "Capital of Japan?" → `get_weather(Tokyo)`; "spider legs?" → `get_price("spider")` |
| Unknown tool name | 4 | 0 | `calculate` instead of `calculator` |
| Stopped early (2nd call missing) | 5 | 2 | Reports °C as "16 degrees Fahrenheit" without converting |
| Ignored or misread the tool result | 1 | 0 | Empty calendar turned into a question back to the user |
| Wrong answer, no tool needed | 2 | 4 | "Water freezes at 0 °F"; seasons "because the planet rotates" |

- **Fixed by LoRA:** every format and protocol error (unknown names, missing calls, unnecessary calls), choosing the dedicated tool over the calculator, and the two-step chains (0/18 → 15/18). Generalisation is not memorisation: success is 0.89 on unseen cities and products versus 0.75 on seen ones.
- **Not fixed:** arguments for test-only phrasing.
  - "Tomorrow morning" still becomes `day: "morning"`.
  - "Kilos" becomes `"kilo"`, because training only ever said "kg" or "kilograms".
  - One date, "5/12/2026", is genuinely ambiguous between day-first and month-first; that is a flaw in our test set.
  - Two weather → °F chains still skip the conversion.
- **Introduced by LoRA:** two general-knowledge answers got worse, a small cost to world knowledge. A riskier new behaviour also appeared. When a tool returns an error (e.g. `day: "morning"` is rejected), the LoRA model **makes up a fluent answer** ("It's today in Hanoi: 1 °C"). The baseline would at least apologise. Training never contained a tool error, so the model never learned to recover from one; adding error-and-retry turns is the obvious fix.

**Would a better prompt be enough?** No. The rules-based prompt raised first-call accuracy from 0.38 to 0.51 and removed answering without a tool. But it made the model trigger-happy: abstention fell from 0.63 to 0.13 ("Who discovered penicillin?" → `get_price("penicillin")`), so task success stayed at 0.40. It also produced new malformed JSON and fixed none of the two-call chains. At 0.5B parameters the model reads the instructions but cannot reliably apply them. LoRA learned both when to call and when not to; the prompt adds nothing on top of LoRA (0.85 vs 0.87).

*Reproduce:* `agent.ipynb` (`make_data.py` → `evaluate.py` baseline → `train.py` → `evaluate.py --adapter`). The full traces are in `results/*/traces.jsonl`.
