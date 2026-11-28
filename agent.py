"""Tool-calling agent loop for the social media scheduler, and how it is graded.

Batched loop: every unfinished conversation gets one generation per round.
  generate -> parse <tool_call> blocks -> run them on that conversation's World -> append results -> repeat
  stop on a plain-text answer, an unreadable call, or after MAX_STEPS rounds.

Grading (per test request):
  call validity  : the first reply of a tool task is a well-formed call to a real tool
  call accuracy  : the whole call sequence matches the gold one (names + key arguments, in order)
  abstention     : no-tool requests get a direct answer with no call
  task success   : write tasks -> end state of the World equals the gold end state (and an answer is given)
                   read tasks  -> the answer contains the facts from the tool results
                   no-tool     -> abstained and answered
"""
from __future__ import annotations

import datetime as dt
import json
import re

import torch

from tools import FUNCTIONS, TOOLS, WRITE_TOOLS, World, call_tool

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_STEPS = 5

BETTER_PROMPT = """Rules:
1. Post ids look like p_ab12c and are never known in advance. Before scheduling, unscheduling or editing a post, call list_posts for that brand and take the post_id of the post whose caption matches the topic the user names.
2. To create and schedule a new post: create_post, then schedule_post with the post_id it returns.
3. Times are "YYYY-MM-DDTHH:MM" in 24-hour time, year 2026 (6 pm = 18:00). Statuses: draft, scheduled, published. Platforms: instagram, facebook.
4. Stats (likes, reach, comments, shares) exist only for published posts: list_posts with status "published", then get_post_stats.
5. General marketing questions and small talk need no tool: answer directly.
6. To call a tool reply with only <tool_call>{"name": ..., "arguments": {...}}</tool_call>. After the results arrive, answer in one or two sentences with the exact facts. If a tool returns an error, tell the user it did not work and why."""

TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


# ------------------------------------------------------------------ parsing
def parse_calls(text: str):
    """-> (status, calls). status: 'none' | 'valid' | 'invalid' (tried to call, but not parseable / unknown tool)."""
    blocks = TOOL_RE.findall(text)
    if not blocks:
        bare = text.strip().strip("`").removeprefix("json").strip()
        if "<tool_call>" in text or re.match(r'^\{\s*"name"', bare):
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
def render(tokenizer, messages, system_extra=None, add_generation_prompt=True):
    msgs = [dict(m) for m in messages]
    if system_extra:
        msgs[0]["content"] = msgs[0]["content"] + "\n\n" + system_extra
    return tokenizer.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=add_generation_prompt)


@torch.no_grad()
def run_agent(model, tokenizer, examples: list[dict], system_extra=None, bs=16, max_new_tokens=256):
    """Run the agent on test examples (each brings its own World seed). Returns one trace per example."""
    tokenizer.padding_side = "left"
    traces = []
    for e in examples:
        traces.append({"messages": e["messages"][:2], "world": World(e["world_seed"], e["split"]),
                       "turns": [], "calls": [], "results": [], "final": None, "stop": None})
    for _ in range(MAX_STEPS):
        active = [t for t in traces if t["final"] is None]
        if not active:
            break
        for i in range(0, len(active), bs):
            chunk = active[i:i + bs]
            prompts = [render(tokenizer, t["messages"], system_extra) for t in chunk]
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
                        res = call_tool(t["world"], c["name"], c["arguments"])
                        t["calls"].append(c)
                        t["results"].append(res)
                        t["messages"].append({"role": "tool", "content": json.dumps(res)})
                else:
                    t["final"], t["stop"] = text, ("answer" if status == "none" else "invalid_call")
    for t in traces:
        if t["final"] is None:
            t["final"], t["stop"] = "", "max_steps"
    return traces


# ------------------------------------------------------------------ grading
def norm_text(s):
    s = re.sub(r"\s+", " ", str(s or "")).strip().strip("\"'").strip().lower()
    return s.rstrip(".!? ")


def norm_time(t):
    try:
        return dt.datetime.strptime(str(t).strip(), "%Y-%m-%dT%H:%M").strftime("%Y-%m-%dT%H:%M")
    except ValueError:
        return str(t)


PARAMS = {t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in TOOLS}
FAIL_WORDS = ["past", "passed", "cannot", "can't", "couldn't", "could not", "unable", "not possible", "error",
              "sorry", "failed", "didn't work", "did not work", "future"]


def args_match(name, got: dict, want: dict) -> bool:
    """Key arguments must match; optional filters of list_posts may be left out but must not contradict.
    Arguments the tool does not have are a mismatch."""
    if not set(got) <= PARAMS[name]:
        return False
    if name == "list_posts":
        if norm_text(got.get("brand")) != norm_text(want["brand"]):
            return False
        return all(got.get(k) in (None, want[k]) for k in ("status", "date") if k in want) and \
            all(got.get(k) is None for k in ("status", "date") if k not in want and k != "status")
    for k, v in want.items():
        g = got.get(k)
        if k == "time":
            if norm_time(g) != norm_time(v):
                return False
        elif k in ("caption", "brand"):
            if norm_text(g) != norm_text(v):
                return False
        elif str(g).strip().lower() != str(v).strip().lower():
            return False
    return True


def calls_match(got, want) -> bool:
    return len(got) == len(want) and all(
        g["name"] == w["name"] and args_match(w["name"], g["arguments"], w["arguments"]) for g, w in zip(got, want))


def expected_state(example):
    w = World(example["world_seed"], example["split"])
    for c in example["expected_calls"]:
        call_tool(w, c["name"], c["arguments"])
    return w.posts


def same_state(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if {**x, "caption": norm_text(x["caption"])} != {**y, "caption": norm_text(y["caption"])}:
            return False
    return True


NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def answer_ok(text: str, check: dict) -> bool:
    t = (text or "").lower()
    if not t.strip():
        return False
    nums = [n.replace(",", "").rstrip(".") for n in NUM_RE.findall(t)]
    for x in check.get("numbers", []):
        if not any(n and float(n) == float(x) for n in nums):
            return False
    if any(w not in t for w in check.get("words", [])):
        return False
    if "any_words" in check and not any(w in t for w in check["any_words"]):
        return False
    for alt in check.get("alts", []):
        if not any(a in t for a in alt.split("|")):
            return False
    return True


def is_write_task(example):
    return any(c["name"] in WRITE_TOOLS for c in example["expected_calls"])


def score(example: dict, trace: dict) -> dict:
    want = example["expected_calls"]
    first = trace["turns"][0]
    r = {"id": example["id"], "type": example["type"], "needs_tool": bool(want),
         "group": "no-tool" if not want else ("write" if is_write_task(example) else "read")}
    state_ok = same_state(trace["world"].posts, expected_state(example))
    r["state_ok"] = state_ok
    if want:
        r["valid"] = first["status"] == "valid"
        r["calls_ok"] = calls_match(trace["calls"], want)
        # the right end state, an answer with the facts, and at least one tool call actually made
        r["success"] = bool(trace["calls"]) and state_ok and answer_ok(trace["final"], example["check"])
    else:
        r["abstain"] = all(t["status"] == "none" for t in trace["turns"])
        r["success"] = r["abstain"] and answer_ok(trace["final"], example["check"])
    ok = r["success"] and (not want or r["calls_ok"])
    r["category"] = None if ok else failure_category(example, trace, r)
    return r


def failure_category(ex, trace, r):
    want, turns, got = ex["expected_calls"], trace["turns"], trace["calls"]
    if not want:
        return "unnecessary call" if not r["abstain"] else "wrong/empty answer (no tool)"
    if turns[0]["status"] == "none":
        return "no call (answered directly)"
    bad = next((t for t in turns if t["status"] == "invalid"), None)
    if bad:
        return "unknown tool name" if bad["calls"] and bad["calls"][0]["name"] not in FUNCTIONS else "wrong format"
    if trace["stop"] == "max_steps":
        return "looping (max steps)"
    # ids the model could have known: those returned by earlier tool results
    seen = set()
    for c, res in zip(got, trace["results"]):
        pid = c["arguments"].get("post_id")
        if pid is not None and pid not in seen:
            return "invented post id"
        seen |= set(re.findall(r"p_[a-z0-9]{5}", json.dumps(res)))
    errors = [res for res in trace["results"] if isinstance(res, dict) and "error" in res]
    admits = any(w in (trace["final"] or "").lower() for w in FAIL_WORDS)
    if ex["type"] == "w_past":
        if not got or got[0]["name"] != want[0]["name"]:
            return "wrong tool"
        if len(got) < len(want):
            return "stopped early"
        if errors and not admits:
            return "claimed success after error"
    if got and got[0]["name"] != want[0]["name"]:
        return "wrong tool"
    for g, w in zip(got, want):
        if g["name"] != w["name"]:
            return "wrong tool"
        if not args_match(w["name"], g["arguments"], w["arguments"]):
            if "post_id" in w["arguments"] and g["arguments"].get("post_id") != w["arguments"]["post_id"]:
                return "acted on wrong post"
            return "wrong argument"
    if len(got) < len(want):
        return "stopped early"
    if len(got) > len(want):
        return "extra calls"
    if not r["state_ok"]:
        return "wrong end state"
    if errors and not admits:
        return "claimed success after error"
    return "wrong answer (misread result)"


def summarize(rows: list[dict]) -> dict:
    tool = [r for r in rows if r["needs_tool"]]
    none = [r for r in rows if not r["needs_tool"]]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    out = {"n": len(rows), "n_tool": len(tool), "n_no_tool": len(none),
           "call_validity": mean([r["valid"] for r in tool]),
           "call_accuracy": mean([r["calls_ok"] for r in tool]),
           "abstention": mean([r["abstain"] for r in none]),
           "task_success": mean([r["success"] for r in rows])}
    out["by_group"] = {g: mean([r["success"] for r in rows if r["group"] == g]) for g in ("read", "write", "no-tool")}
    cats = {}
    for r in rows:
        if r["category"]:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
    out["failure_categories"] = dict(sorted(cats.items(), key=lambda kv: -kv[1]))
    out["by_type"] = {k: mean([r["success"] for r in rows if r["type"] == k]) for k in sorted({r["type"] for r in rows})}
    return out
