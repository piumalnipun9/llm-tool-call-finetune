"""Minimal tool-calling agent (Goal -> Act -> Observe -> ... -> Answer) and its evaluation metrics.

The agent loop is batched: every still-running conversation gets one generation step per round.
  generate -> parse <tool_call> blocks -> execute -> append tool results -> repeat
  stop when the model answers in plain text, emits a malformed call, or after MAX_STEPS rounds.
"""
from __future__ import annotations

import json
import re

import torch

from tools import FUNCTIONS, TOOLS, call_tool, safe_eval

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_STEPS = 4

BETTER_PROMPT = """You are a helpful assistant with access to tools. Follow these rules exactly:
1. If the request needs live or private data (weather, prices in our store, the user's calendar) or exact arithmetic or unit conversion, call the matching tool. Never guess these values.
2. If the request is general knowledge or conversation, answer directly and do NOT call any tool.
3. To call a tool, reply with only a <tool_call></tool_call> block containing JSON with "name" and "arguments". Use the exact argument names. Dates are YYYY-MM-DD and the year is 2026. Units must be one of: km, mi, kg, lb, m, ft, L, gal, C, F. Day is "today" or "tomorrow".
4. Some requests need two tools in sequence: get_price then calculator for several items; get_weather then convert_units for Fahrenheit.
5. After you receive tool results, answer the user in one short sentence using the exact numbers from the results."""

TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


# ------------------------------------------------------------------ parsing
def parse_calls(text: str):
    """-> (status, calls).  status: 'none' | 'valid' | 'invalid'.
    'invalid' = the model tried to call a tool but the output does not parse in the expected format."""
    blocks = TOOL_RE.findall(text)
    if not blocks:
        bare = text.strip().strip("`").removeprefix("json").strip()
        if "<tool_call>" in text or re.match(r"^\{\s*\"name\"", bare):
            return "invalid", _loose(bare)
        return "none", []
    calls = []
    for b in blocks:
        try:
            obj = json.loads(b.strip())
            name, args = obj["name"], obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if name not in FUNCTIONS or not isinstance(args, dict):
                return "invalid", calls + [{"name": name, "arguments": args}]
            calls.append({"name": name, "arguments": args})
        except Exception:
            return "invalid", calls + _loose(b)
    return "valid", calls


def _loose(s):
    try:
        o = json.loads(s.strip())
        return [{"name": o.get("name"), "arguments": o.get("arguments", {})}]
    except Exception:
        m = re.search(r'"name"\s*:\s*"([^"]+)"', s)
        return [{"name": m.group(1), "arguments": {}}] if m else []


# ------------------------------------------------------------------ agent loop
def render(tokenizer, messages, system=None, add_generation_prompt=True):
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    return tokenizer.apply_chat_template(msgs, tools=TOOLS, tokenize=False,
                                         add_generation_prompt=add_generation_prompt)


@torch.no_grad()
def run_agent(model, tokenizer, users: list[str], system=None, bs=16, max_new_tokens=256):
    """Run the agent on many requests. Returns one trace dict per request."""
    tokenizer.padding_side = "left"
    traces = [{"messages": [{"role": "user", "content": u}], "turns": [], "calls": [],
               "final": None, "stop": None} for u in users]
    for step in range(MAX_STEPS):
        active = [t for t in traces if t["final"] is None]
        if not active:
            break
        for i in range(0, len(active), bs):
            chunk = active[i:i + bs]
            prompts = [render(tokenizer, t["messages"], system) for t in chunk]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for t, text in zip(chunk, texts):
                text = text.strip()
                status, calls = parse_calls(text)
                t["turns"].append({"text": text, "status": status, "calls": calls})
                if status == "valid":
                    t["messages"].append({"role": "assistant", "content": text})
                    for c in calls:
                        t["calls"].append(c)
                        t["messages"].append({"role": "tool",
                                              "content": json.dumps(call_tool(c["name"], c["arguments"]))})
                else:
                    t["final"], t["stop"] = text, ("answer" if status == "none" else "invalid_call")
    for t in traces:
        if t["final"] is None:
            t["final"], t["stop"] = "", "max_steps"
    return traces


# ------------------------------------------------------------------ metrics
def _num_eq(a, b):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= max(0.011, 0.005 * abs(b))


def args_match(name, got: dict, want: dict) -> bool:
    if name == "calculator":
        try:
            return _num_eq(safe_eval(got.get("expression", "")), safe_eval(want["expression"]))
        except Exception:
            return False
    if name == "get_weather":
        got = {"day": "today", **got}
    if set(got) != set(want):
        return False
    for k, v in want.items():
        g = got[k]
        if isinstance(v, (int, float)):
            if not _num_eq(g, v):
                return False
        elif str(g).strip().lower() != str(v).strip().lower():
            return False
    return True


def calls_match(got, want) -> bool:
    return len(got) == len(want) and all(g["name"] == w["name"] and args_match(w["name"], g["arguments"], w["arguments"])
                                         for g, w in zip(got, want))


NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def answer_ok(text: str, check: dict) -> bool:
    t = (text or "").lower()
    if not t.strip():
        return False
    nums = [n.replace(",", "") for n in NUM_RE.findall(t)]
    for x in check.get("numbers", []):
        if not any(_num_eq(n, x) for n in nums):
            return False
    if any(w not in t for w in check.get("words", [])):
        return False
    if "any_words" in check and not any(w in t for w in check["any_words"]):
        return False
    for alt in check.get("alts", []):
        if not any(a in t for a in alt.split("|")):
            return False
    return True


def score(example: dict, trace: dict) -> dict:
    want = example["expected_calls"]
    first = trace["turns"][0]
    r = {"id": example["id"], "type": example["type"], "needs_tool": bool(want)}
    if want:
        r["valid"] = first["status"] == "valid"
        r["first_call_ok"] = r["valid"] and bool(first["calls"]) and calls_match(first["calls"][:1], want[:1])
        r["calls_ok"] = calls_match(trace["calls"], want)
        r["success"] = answer_ok(trace["final"], example["check"])
    else:
        r["abstain"] = all(t["status"] == "none" for t in trace["turns"])
        r["success"] = r["abstain"] and answer_ok(trace["final"], example["check"])
    r["category"] = None if r["success"] and (not want or r["calls_ok"]) else failure_category(example, trace, r)
    return r


def failure_category(ex, trace, r):
    want, turns = ex["expected_calls"], trace["turns"]
    if not want:
        return "unnecessary call" if not r["abstain"] else "wrong/empty answer (no tool)"
    if turns[0]["status"] == "none":
        return "no call (answered directly)"
    if any(t["status"] == "invalid" for t in turns):
        bad = next(t for t in turns if t["status"] == "invalid")
        return "unknown tool name" if bad["calls"] and bad["calls"][0]["name"] not in FUNCTIONS else "wrong format"
    got = trace["calls"]
    if trace["stop"] == "max_steps":
        return "looping (max steps)"
    if not got or got[0]["name"] != want[0]["name"]:
        return "wrong tool"
    if not args_match(want[0]["name"], got[0]["arguments"], want[0]["arguments"]):
        return "wrong argument"
    if len(got) < len(want):
        return "stopped early (missing 2nd call)"
    if not r["calls_ok"]:
        return "wrong 2nd call / extra call"
    return "ignored or misread tool result"


def summarize(rows: list[dict]) -> dict:
    tool = [r for r in rows if r["needs_tool"]]
    none = [r for r in rows if not r["needs_tool"]]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    out = {"n": len(rows), "n_tool": len(tool), "n_no_tool": len(none),
           "call_validity": mean([r["valid"] for r in tool]),
           "first_call_accuracy": mean([r["first_call_ok"] for r in tool]),
           "call_accuracy": mean([r["calls_ok"] for r in tool]),
           "abstention": mean([r["abstain"] for r in none]),
           "task_success": mean([r["success"] for r in rows]),
           "task_success_tool": mean([r["success"] for r in tool]),
           "task_success_no_tool": mean([r["success"] for r in none])}
    cats = {}
    for r in rows:
        if r["category"]:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
    out["failure_categories"] = dict(sorted(cats.items(), key=lambda kv: -kv[1]))
    out["by_type"] = {k: mean([r["success"] for r in rows if r["type"] == k])
                      for k in sorted({r["type"] for r in rows})}
    return out
