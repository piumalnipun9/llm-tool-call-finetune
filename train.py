"""LoRA-finetune Qwen2.5-0.5B-Instruct on scheduling-agent conversations; loss on assistant turns only.

  python train.py --data data --out runs/lora_r16
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from agent import MODEL_ID, render


def assistant_spans(tok, messages):
    """Full chat text + character spans of every assistant turn (content + <|im_end|>)."""
    full = render(tok, messages, add_generation_prompt=False)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        pre = render(tok, messages[:i], add_generation_prompt=True)
        upto = render(tok, messages[:i + 1], add_generation_prompt=False)
        assert full.startswith(pre) and full.startswith(upto), "chat template is not prefix-stable"
        end = upto.rstrip("\n")
        spans.append((len(pre), len(end)))
    return full, spans


class SFTData(Dataset):
    def __init__(self, path, tok, max_len=2048):
        self.items = []
        for line in open(path):
            ex = json.loads(line)
            text, spans = assistant_spans(tok, ex["messages"])
            enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
            labels = [tid if any(s <= a < e for s, e in spans) else -100
                      for tid, (a, _) in zip(enc["input_ids"], enc["offset_mapping"])]
            self.items.append((enc["input_ids"][:max_len], labels[:max_len]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(pad_id):
    def f(batch):
        L = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), L), pad_id)
        lab = torch.full((len(batch), L), -100)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for k, (x, y) in enumerate(batch):
            ids[k, :len(x)], lab[k, :len(y)], att[k, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/lora_r16")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-ckpt", action="store_true", help="save memory (needed when sharing the GPU)")
    a = ap.parse_args()
    set_seed(a.seed)
    out = Path(a.out)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).cuda()
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():  # fp16 AMP needs fp32 trainable params
        if p.requires_grad:
            p.data = p.data.float()
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    ds = SFTData(Path(a.data) / "train.jsonl", tok)
    lens = sorted(len(x) for x, _ in ds.items)
    n_lab = sum(sum(t != -100 for t in y) for _, y in ds.items)
    print(f"{len(ds)} conversations, tokens median {lens[len(lens) // 2]} max {lens[-1]}, "
          f"trained (assistant) tokens {n_lab}")

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=5, weight_decay=0.0, max_grad_norm=1.0, fp16=True, logging_steps=10,
        save_strategy="epoch", save_total_limit=1, report_to="none", remove_unused_columns=False,
        seed=a.seed, data_seed=a.seed)
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate(tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    model.save_pretrained(out / "final")
    tok.save_pretrained(out / "final")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    json.dump({**vars(a), "model": MODEL_ID, "train_examples": len(ds), "trainable_params": trainable,
               "total_params": total, "train_minutes": round(minutes, 1),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "log_history": trainer.state.log_history}, open(out / "run_config.json", "w"), indent=2)
    print(f"done in {minutes:.1f} min")


if __name__ == "__main__":
    main()
