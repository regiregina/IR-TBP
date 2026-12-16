"""Training QLoRA untuk B5 di Colab T4.

    python -m src.training.train_qlora --data /content/drive/MyDrive/IR-TBP-sft \
        --out /content/drive/MyDrive/IR-TBP-adapters/b5_qlora_v1

- Base model SAMA dengan B0-B4 (Qwen2.5-3B-Instruct), dimuat 4-bit NF4 (QLoRA), compute fp16 (T4 tanpa bf16).
- Loss HANYA pada token jawaban (assistant); prompt dimasking (-100).
- Contoh yang lebih panjang dari --max-len DILEWATI (tidak dipotong), jumlahnya dicatat.
- Checkpoint disimpan ke <out>/checkpoints setiap --save-steps; bila Colab putus, jalankan perintah yang
  sama lagi dan training dilanjutkan dari checkpoint terakhir.
- Hasil: adapter terbaik (eval_loss terendah) di <out>/, train_log.json, training_manifest.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.eval import manifest as mf


def ids_of(x):
    """apply_chat_template bisa mengembalikan list atau dict (transformers 5)."""
    if hasattr(x, "keys"):
        x = x["input_ids"]
    if hasattr(x, "tolist"):
        x = x.tolist()
    if x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def encode(tok, messages, max_len):
    prompt = ids_of(tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True))
    full = ids_of(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    if full[: len(prompt)] != prompt:
        raise ValueError("chat template tidak konsisten: prompt bukan awalan percakapan lengkap")
    if len(full) > max_len:
        return None
    labels = [-100] * len(prompt) + full[len(prompt):]
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": labels}


def load_rows(path, limit=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return rows[:limit] if limit else rows


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda seq, v: seq + [v] * (n - len(seq))
        return {"input_ids": torch.tensor([pad(b["input_ids"], self.pad_id) for b in batch]),
                "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch]),
                "labels": torch.tensor([pad(b["labels"], -100) for b in batch])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder berisi sft_train.jsonl, sft_val.jsonl, sft_manifest.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="uji cepat: hanya N baris")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-4bit", action="store_true", help="hanya untuk uji di CPU")
    a = ap.parse_args(argv)

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed)

    set_seed(a.seed)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def build(name):
        enc, skipped = [], 0
        for r in load_rows(data / f"{name}.jsonl", a.limit):
            e = encode(tok, r["messages"], a.max_len)
            if e is None:
                skipped += 1
            else:
                enc.append(e)
        return Dataset.from_list(enc), skipped

    train_ds, skip_tr = build("sft_train")
    if len(train_ds) == 0:
        raise SystemExit(f"Semua contoh lebih panjang dari --max-len {a.max_len}. Naikkan --max-len.")
    val_ds, skip_va = build("sft_val")
    lens = [len(x) for x in train_ds["input_ids"]]
    print(f"[data] train {len(train_ds)} (lewat {skip_tr}), val {len(val_ds)} (lewat {skip_va}), "
          f"token maks {max(lens)}, rata-rata {sum(lens) // len(lens)}")

    gpu = torch.cuda.is_available()
    kw = {"revision": a.revision}
    if not a.no_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if not a.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lcfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    ckpt_dir = out / "checkpoints"
    args = TrainingArguments(
        output_dir=str(ckpt_dir), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=0.05, weight_decay=0.0, logging_steps=5,
        eval_strategy="steps", eval_steps=a.save_steps, save_strategy="steps", save_steps=a.save_steps,
        save_total_limit=3, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        fp16=gpu and not a.no_4bit, gradient_checkpointing=not a.no_4bit,
        report_to="none", seed=a.seed, remove_unused_columns=False, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(tok.pad_token_id))
    has_ckpt = ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*"))
    if has_ckpt:
        print(f"[train] melanjutkan dari checkpoint di {ckpt_dir}")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if has_ckpt else None)
    model.save_pretrained(str(out))                       # adapter terbaik (load_best_model_at_end)
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    sft_man = json.loads((data / "sft_manifest.json").read_text(encoding="utf-8")) if (data / "sft_manifest.json").exists() else {}
    import peft
    import transformers
    mf.write(out / "training_manifest.json", {
        "finished_at": mf.now(), "seconds": round(time.time() - t0, 1), "base_model": a.model,
        "revision": a.revision, "quantization": "none" if a.no_4bit else "nf4 4-bit, double quant, compute fp16",
        "lora": {"r": a.r, "alpha": a.alpha, "dropout": a.dropout, "target_modules": lcfg.target_modules
                 if isinstance(lcfg.target_modules, list) else sorted(lcfg.target_modules)},
        "train": {"epochs": a.epochs, "lr": a.lr, "batch_size": a.batch_size, "grad_accum": a.grad_accum,
                  "max_len": a.max_len, "seed": a.seed, "max_steps": a.max_steps},
        "data": {"n_train": len(train_ds), "n_val": len(val_ds), "skipped_too_long": skip_tr + skip_va,
                 "train_sha256": sft_man.get("train_sha256"), "val_sha256": sft_man.get("val_sha256")},
        "best_checkpoint": trainer.state.best_model_checkpoint, "best_eval_loss": trainer.state.best_metric,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "gpu": torch.cuda.get_device_name(0) if gpu else "cpu"})
    print(f"[train] selesai. adapter -> {out} | eval_loss terbaik {trainer.state.best_metric}")


if __name__ == "__main__":
    main()
