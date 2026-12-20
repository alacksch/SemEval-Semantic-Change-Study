"""Train one final Qwen3-32B QLoRA Task 2 classifier on all Swedish dev labels.

This is a full-data fit, not a validation experiment: it produces an adapter,
but its training loss and in-sample predictions are not generalization metrics.
Run from the repository root with `modal run scripts/train_task2_qwen3_32b_lora_full_modal.py`.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA_PATH = ROOT / "dev.zip"
MODEL_ID = "Qwen/Qwen3-32B"
MODEL_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
RUN_TAG = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT_PATH = ROOT / f"outputs/metrics/task2_qwen3_32b_lora_full_{RUN_TAG}.json"
VOLUME_NAME = "semeval-task2-qwen3-32b-lora"
MAX_PER_WORD_LABEL = 8
GPU_TYPE = "H200"

app = modal.App("semeval-task2-qwen3-32b-lora-full")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.7.1", "transformers==4.53.2", "accelerate==1.9.0",
    "bitsandbytes==0.46.1", "peft==0.17.1",
)


def prompt(row: dict) -> str:
    return (
        "You are annotating Swedish word usages for a lexical semantics study. "
        "Decide whether the marked occurrence of the target word expresses the "
        "sense described by the definition. Use the sentence context; allow "
        "inflectional forms and contextually equivalent wording. Do not infer "
        "the answer from the target word alone. Reply with exactly YES or NO.\n\n"
        f"Target word: {row['word']}\nSense definition: {row['definition']}\n"
        f"Usage: {row['marked_sentence']}\n\n"
        "Does this usage express the defined sense?"
    )


def mark(text: str, start: int, end: int) -> str:
    return f"{text[:start]}⟦{text[start:end]}⟧{text[end:]}"


@app.cls(image=image, gpu=GPU_TYPE, cpu=16, memory=65536, timeout=25 * 60,
         max_containers=1, volumes={"/artifacts": volume})
class Trainer:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, padding_side="right")
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.base = AutoModelForCausalLM.from_pretrained(MODEL_ID,
            revision=MODEL_REVISION, quantization_config=quant,
            torch_dtype=torch.bfloat16, device_map={"": 0},
            low_cpu_mem_usage=True, attn_implementation="sdpa")
        self.base.config.use_cache = False
        self.base = prepare_model_for_kbit_training(self.base,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
        print(f"Loaded {MODEL_ID}@{MODEL_REVISION} on {torch.cuda.get_device_name(0)}")

    @modal.method()
    def train_and_save(self, rows: list[dict], run_tag: str) -> dict:
        import torch
        from torch.utils.data import DataLoader
        from peft import LoraConfig, TaskType, get_peft_model

        seed = 20270403
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        encoded = []
        for row in rows:
            templated = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt(row)}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            pids = self.tokenizer(templated, add_special_tokens=False)["input_ids"]
            answer = "YES" if int(row["label"]) == 1 else "NO"
            aids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
            aids.append(self.tokenizer.eos_token_id)
            ids = pids + aids
            if len(ids) > 512:
                raise ValueError("Training sequence exceeds 512 tokens")
            encoded.append((ids, [-100] * len(pids) + aids))

        def collate(batch):
            max_len = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), max_len), self.tokenizer.pad_token_id,
                             dtype=torch.long)
            mask = torch.zeros((len(batch), max_len), dtype=torch.long)
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
            for i, (seq, target) in enumerate(batch):
                ids[i, :len(seq)] = torch.tensor(seq)
                mask[i, :len(seq)] = 1
                labels[i, :len(target)] = torch.tensor(target)
            return {"input_ids": ids, "attention_mask": mask, "labels": labels}

        loader = DataLoader(encoded, batch_size=2, shuffle=True,
            generator=torch.Generator().manual_seed(seed), collate_fn=collate)
        lora = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
            lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj",
            "o_proj", "gate_proj", "up_proj", "down_proj"], bias="none")
        model = get_peft_model(self.base, lora)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
        accumulation, losses = 8, []
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            group_start = (i // accumulation) * accumulation
            group_size = min(accumulation, len(loader) - group_start)
            batch = {k: v.to("cuda") for k, v in batch.items()}
            out = model(**batch)
            losses.append(float(out.loss.detach().float().cpu()))
            (out.loss / group_size).backward()
            if (i + 1) % accumulation == 0 or i + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if (i + 1) % 50 == 0:
                print(f"training batch {i+1}/{len(loader)}; mean_loss={sum(losses)/len(losses):.5f}", flush=True)

        adapter_dir = f"/artifacts/{run_tag}"
        out_dir = Path(adapter_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(out_dir)
        volume.commit()
        result = {"run_tag": run_tag, "model": MODEL_ID,
            "model_revision": MODEL_REVISION, "gpu": GPU_TYPE,
            "training_examples": len(rows), "epochs": 1,
            "mean_training_loss": sum(losses) / len(losses),
            "adapter_volume": VOLUME_NAME, "adapter_path": adapter_dir,
            "warning": "Full-data fit; no held-out evaluation or generalization metric was computed."}
        print(f"Saved adapter to persistent volume {VOLUME_NAME}:{adapter_dir}; "
              f"mean_training_loss={result['mean_training_loss']:.5f}", flush=True)
        return result


@app.local_entrypoint()
def main():
    from semeval2027.data import load_usages
    from semeval2027.task2 import load_task2_data
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Expected {DATA_PATH}")
    usages = load_usages(DATA_PATH, member="SV/usages.jsonl")
    definitions, gold = load_task2_data(DATA_PATH, "SV")
    rows = [{"word": u.word, "sentence_id": u.sentence_id,
        "definition": definitions[u.word], "marked_sentence": mark(u.text, u.start, u.end),
        "label": int(gold[u.key])} for u in usages]
    strata = {}
    for row in rows:
        strata.setdefault((row["word"], row["label"]), []).append(row)
    rng = random.Random(20270403)
    sampled = []
    for key in sorted(strata):
        members = sorted(strata[key], key=lambda row: row["sentence_id"])
        sampled.extend(rng.sample(members, min(MAX_PER_WORD_LABEL, len(members))))
    rows = sorted(sampled, key=lambda row: (row["word"], row["sentence_id"]))
    candidate_count = len(usages)
    print(f"Training one QLoRA adapter on {len(rows)} of {candidate_count} usages; "
          f"cap={MAX_PER_WORD_LABEL} per word/label; no folds or held-out score.", flush=True)
    result = Trainer().train_and_save.remote(rows, RUN_TAG)
    result.update({"experiment_id": f"S2-20-{RUN_TAG}",
        "task": "Task 2 Swedish full-corpus sampled LoRA fit; not a validation experiment",
        "candidate_training_examples": candidate_count,
        "sampling": {"method": "deterministic sampling within each target word and label",
            "maximum_per_word_label": MAX_PER_WORD_LABEL,
            "seed": 20270403, "rare_strata_kept_intact": True},
        "training_configuration": {"quantization": "4-bit NF4; BF16 compute",
            "rank": 8, "alpha": 16, "dropout": 0.05, "learning_rate": 0.0002,
            "batch_size": 2, "gradient_accumulation_steps": 8,
            "prompt_id": "task2_yes_no_v1", "max_length": 512, "seed": 20270403}})
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved run metadata: {OUT_PATH.relative_to(ROOT)}")
