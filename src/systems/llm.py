"""Generator bersama untuk B0-B6 (HF transformers). Satu base model, satu setelan presisi.

Dipakai di Colab (GPU). Seed per item = hash(seed, claim_id) supaya hasil tidak
bergantung pada urutan item atau resume run.
"""
from __future__ import annotations

import hashlib
import time

_CACHE = {}


def item_seed(seed: int, claim_id: str, step: str = "") -> int:
    return int(hashlib.sha256(f"{seed}|{claim_id}|{step}".encode()).hexdigest()[:8], 16)


class HFGenerator:
    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        m = cfg["model"]
        key = (m["name"], m.get("dtype", "float16"), m.get("load_in_4bit", False), m.get("adapter") or "")
        if key not in _CACHE:
            kw = {"device_map": "auto"}
            if m.get("load_in_4bit"):
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16)
            else:
                kw["dtype"] = getattr(torch, m.get("dtype", "float16"))  # transformers >= 4.56 / 5.x
            tok = AutoTokenizer.from_pretrained(m["name"], revision=m.get("revision"))
            model = AutoModelForCausalLM.from_pretrained(m["name"], revision=m.get("revision"), **kw)
            if m.get("adapter"):
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, m["adapter"])
            model.eval()
            _CACHE[key] = (tok, model)
        self.tok, self.model = _CACHE[key]
        self.torch = torch
        self.sampling = cfg["sampling"]
        self.cfg = cfg

    def info(self) -> dict:
        import torch
        import transformers
        m = self.cfg["model"]
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        return {"model": m["name"], "model_revision": m.get("revision") or "",
                "dtype": "nf4" if m.get("load_in_4bit") else m.get("dtype", "float16"),
                "adapter": m.get("adapter") or "", "sampling": self.sampling,
                "torch": torch.__version__, "transformers": transformers.__version__, "gpu": gpu}

    def chat(self, messages, seed: int) -> dict:
        torch = self.torch
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt").to(self.model.device)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        s = self.sampling
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=s.get("max_new_tokens", 512),
                do_sample=s.get("temperature", 0) > 0, temperature=s.get("temperature", 0.3),
                top_p=s.get("top_p", 0.9), pad_token_id=self.tok.eos_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        return {"text": self.tok.decode(new, skip_special_tokens=True),
                "tokens_in": int(enc["input_ids"].shape[1]), "tokens_out": int(new.shape[0]),
                "gen_s": time.time() - t0}
