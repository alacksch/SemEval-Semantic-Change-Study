"""Three-fold target-word-grouped QLoRA comparison of Qwen3-32B for Task 2.

Each remote call receives labeled examples from six or seven target words and
unlabeled usages from the held-out group. Held-out gold labels stay local.
Run from the repository root with:
    modal run scripts/run_task2_qwen3_32b_lora_modal.py
"""

from __future__ import annotations

import json
import os
import re
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal
import numpy as np


MODEL_ID = "Qwen/Qwen3-32B"
MODEL_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
PROMPT_ID = "task2_yes_no_v1"
MAX_TRAIN_EXAMPLES_PER_WORD_LABEL = 8
GPU_TYPE = "H200"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA_PATH = ROOT / "dev.zip"
RUN_TAG = os.environ.get("SEMEVAL_RUN_TAG") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
PARTIAL_PATH = ROOT / f"outputs/metrics/task2_qwen3_32b_lora_{RUN_TAG}.partial.json"
OUTPUT_PATH = ROOT / f"outputs/metrics/task2_qwen3_32b_lora_{RUN_TAG}.json"

app = modal.App("semeval-task2-qwen3-32b-lora")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.53.2",
        "accelerate==1.9.0",
        "bitsandbytes==0.46.1",
        "peft==0.17.1",
    )
)


def _prompt(record: dict[str, str]) -> str:
    # Keep identical to scripts/run_task2_qwen3_32b_modal.py.
    return (
        "You are annotating Swedish word usages for a lexical semantics study. "
        "Decide whether the marked occurrence of the target word expresses the "
        "sense described by the definition. Use the sentence context; allow "
        "inflectional forms and contextually equivalent wording. Do not infer "
        "the answer from the target word alone. Reply with exactly YES or NO.\n\n"
        f"Target word: {record['word']}\n"
        f"Sense definition: {record['definition']}\n"
        f"Usage: {record['marked_sentence']}\n\n"
        "Does this usage express the defined sense?"
    )


@app.cls(
    image=image,
    gpu=GPU_TYPE,
    cpu=16,
    memory=65536,
    timeout=25 * 60,
    max_containers=1,
)
class QwenTask2LoRATrainer:
    @modal.enter()
    def load_base_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, padding_side="right"
        )
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.base = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            quantization_config=quantization,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        self.base.config.use_cache = False
        self.base.generation_config.temperature = None
        self.base.generation_config.top_p = None
        self.base.generation_config.top_k = None
        self.base = prepare_model_for_kbit_training(
            self.base,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        print(
            f"Loaded {MODEL_ID}@{MODEL_REVISION} on "
            f"{torch.cuda.get_device_name(0)} using NF4 QLoRA base weights"
        )

    def _encode_training_row(self, row: dict[str, str | int]) -> tuple[list[int], list[int]]:
        messages = [{"role": "user", "content": _prompt(row)}]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer = "YES" if int(row["label"]) == 1 else "NO"
        answer_ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        answer_ids.append(self.tokenizer.eos_token_id)
        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids.copy()
        if len(input_ids) > 512:
            raise ValueError("A Task 2 prompt plus answer exceeds the fixed 512-token limit")
        return input_ids, labels

    @modal.method()
    def train_fold_and_predict(
        self,
        fold_name: str,
        training_rows: list[dict[str, str | int]],
        test_rows: list[dict[str, str]],
        seed: int,
    ) -> dict:
        import torch
        from torch.utils.data import DataLoader
        from peft import LoraConfig, TaskType, get_peft_model

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        encoded = [self._encode_training_row(row) for row in training_rows]
        if not encoded:
            raise ValueError(f"No training records for fold {fold_name}")
        if any(not any(label != -100 for label in labels) for _, labels in encoded):
            raise ValueError(f"A training sequence has no supervised answer tokens in {fold_name}")

        def collate(batch):
            max_len = max(len(ids) for ids, _ in batch)
            pad_id = self.tokenizer.pad_token_id
            ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
            masks = torch.zeros((len(batch), max_len), dtype=torch.long)
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
            for i, (input_ids, target_ids) in enumerate(batch):
                size = len(input_ids)
                ids[i, :size] = torch.tensor(input_ids, dtype=torch.long)
                masks[i, :size] = 1
                labels[i, :size] = torch.tensor(target_ids, dtype=torch.long)
            return {"input_ids": ids, "attention_mask": masks, "labels": labels}

        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            encoded,
            batch_size=2,
            shuffle=True,
            generator=generator,
            collate_fn=collate,
            num_workers=0,
        )

        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            bias="none",
        )
        model = get_peft_model(self.base, lora)
        model.train()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError("LoRA setup created no trainable parameters")
        optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
        gradient_accumulation = 8
        losses = []
        optimizer.zero_grad(set_to_none=True)
        total_batches = len(loader)
        optimizer_steps = 0

        for batch_index, batch in enumerate(loader):
            group_start = (batch_index // gradient_accumulation) * gradient_accumulation
            group_size = min(gradient_accumulation, total_batches - group_start)
            batch = {key: value.to("cuda") for key, value in batch.items()}
            output = model(**batch)
            loss_value = float(output.loss.detach().float().cpu())
            losses.append(loss_value)
            (output.loss / group_size).backward()
            is_group_end = (
                (batch_index + 1) % gradient_accumulation == 0
                or batch_index + 1 == total_batches
            )
            if is_group_end:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            del batch, output

        mean_loss = float(np.mean(losses))
        model.eval()
        model.config.use_cache = True
        self.tokenizer.padding_side = "left"
        predictions = []
        invalid = []
        with torch.inference_mode():
            for start in range(0, len(test_rows), 4):
                rows = test_rows[start : start + 4]
                prompts = [self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": _prompt(row)}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ) for row in rows]
                inputs = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to("cuda")
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=6,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                new_tokens = generated[:, inputs["input_ids"].shape[1] :]
                answers = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for row, answer in zip(rows, answers):
                    answer = answer.strip()
                    match = re.match(r"^(YES|NO)\b", answer.upper())
                    if match is None:
                        invalid.append({"sentence_id": row["sentence_id"], "answer": answer})
                        label = 0
                    else:
                        label = int(match.group(1) == "YES")
                    predictions.append({
                        "word": row["word"],
                        "sentence_id": row["sentence_id"],
                        "answer": answer,
                        "prediction": label,
                    })
                del inputs, generated, new_tokens

        # Remove this fold's adapter before training the next fold. The frozen
        # quantized base model is unchanged and remains resident on the GPU.
        self.base = model.unload()
        # PEFT 0.17.1 removes the LoRA modules on unload but leaves a stale
        # peft_config attribute on the underlying model. Clear it before the
        # next fresh adapter to avoid PEFT's multiple-adapter warning.
        if hasattr(self.base, "peft_config"):
            delattr(self.base, "peft_config")
        self.base.config.use_cache = False
        del model, optimizer, trainable, loader, encoded
        torch.cuda.empty_cache()
        print(
            f"Finished fold={fold_name}; train_rows={len(training_rows)}; "
            f"optimizer_steps={optimizer_steps}; mean_loss={mean_loss:.5f}; "
            f"test_rows={len(predictions)}; invalid={len(invalid)}"
        )
        return {
            "held_out_word": fold_name,
            "training_rows": len(training_rows),
            "test_rows": len(predictions),
            "optimizer_steps": optimizer_steps,
            "mean_training_loss": mean_loss,
            "invalid_answer_count": len(invalid),
            "invalid_answers": invalid,
            "predictions": predictions,
        }


def _mark_target(text: str, start: int, end: int) -> str:
    return f"{text[:start]}⟦{text[start:end]}⟧{text[end:]}"


def _cap_training_rows(rows: list[dict], seed: int) -> list[dict]:
    """Deterministically cap each training word/label stratum, keeping rare strata intact."""
    strata: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        strata.setdefault((str(row["word"]), int(row["label"])), []).append(row)
    rng = random.Random(seed)
    selected = []
    for key in sorted(strata):
        values = sorted(strata[key], key=lambda row: row["sentence_id"])
        if len(values) > MAX_TRAIN_EXAMPLES_PER_WORD_LABEL:
            values = rng.sample(values, MAX_TRAIN_EXAMPLES_PER_WORD_LABEL)
        selected.extend(values)
    return sorted(selected, key=lambda row: (row["word"], row["sentence_id"]))


def _positive_f1(gold: list[int], predicted: list[int]) -> float:
    tp = sum(g == 1 and p == 1 for g, p in zip(gold, predicted))
    fp = sum(g == 0 and p == 1 for g, p in zip(gold, predicted))
    fn = sum(g == 1 and p == 0 for g, p in zip(gold, predicted))
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def _per_word_scores(usages, gold, predictions) -> dict[str, float]:
    scores = {}
    for word in sorted({usage.word for usage in usages}):
        word_usages = [usage for usage in usages if usage.word == word]
        scores[word] = _positive_f1(
            [gold[usage.key] for usage in word_usages],
            [predictions[usage.key] for usage in word_usages],
        )
    return scores


@app.local_entrypoint()
def main():
    from semeval2027.data import load_usages
    from semeval2027.task2 import load_task2_data

    from datetime import datetime, timezone
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Expected existing development archive at {DATA_PATH}")
    usages = load_usages(DATA_PATH, member="SV/usages.jsonl")
    definitions, gold = load_task2_data(DATA_PATH, "SV")
    words = sorted(definitions)
    if {usage.key for usage in usages} != set(gold):
        raise ValueError("Usage and Task 2 gold identifiers do not match")

    usage_map = {usage.key: usage for usage in usages}
    fold_groups = [words[:4], words[4:7], words[7:]]
    if sorted(word for group in fold_groups for word in group) != words:
        raise ValueError("Grouped fold plan does not cover each target word exactly once")
    partial = {"run_tag": RUN_TAG, "model_revision": MODEL_REVISION,
               "fold_groups": fold_groups, "completed_folds": []}
    if PARTIAL_PATH.exists():
        partial = json.loads(PARTIAL_PATH.read_text(encoding="utf-8"))
    done = {row["fold_name"] for row in partial["completed_folds"]}
    trainer = QwenTask2LoRATrainer()

    for fold_index, held_out_words in enumerate(fold_groups):
        fold_name = ",".join(held_out_words)
        if fold_name in done:
            print(f"Skipping already completed fold {fold_name}")
            continue
        held_out_set = set(held_out_words)
        train_keys = [key for key in usage_map if key[0] not in held_out_set]
        test_keys = [key for key in usage_map if key[0] in held_out_set]
        train_rows = []
        for key in train_keys:
            usage = usage_map[key]
            train_rows.append({
                "word": usage.word,
                "sentence_id": usage.sentence_id,
                "definition": definitions[usage.word],
                "marked_sentence": _mark_target(usage.text, usage.start, usage.end),
                "label": gold[key],
            })
        candidate_train_count = len(train_rows)
        train_rows = _cap_training_rows(train_rows, seed=20270403 + fold_index)
        test_rows = []
        for key in test_keys:
            usage = usage_map[key]
            test_rows.append({
                "word": usage.word,
                "sentence_id": usage.sentence_id,
                "definition": definitions[usage.word],
                "marked_sentence": _mark_target(usage.text, usage.start, usage.end),
            })
        # Critical leakage boundary: this call receives no gold for held-out words.
        print(
            f"Training grouped fold {fold_index + 1}/3; held-out={held_out_words}; "
            f"training words={len(words)-len(held_out_words)}; train rows={len(train_rows)}; "
            f"from {candidate_train_count} candidates after per-word/label cap; "
            f"test rows={len(test_rows)}; GPU={GPU_TYPE}"
        )
        result = trainer.train_fold_and_predict.remote(
            fold_name,
            train_rows,
            test_rows,
            seed=20270403 + fold_index,
        )
        result["fold_name"] = fold_name
        result["held_out_words"] = held_out_words
        result["candidate_training_rows"] = candidate_train_count
        result["sampling"] = f"at most {MAX_TRAIN_EXAMPLES_PER_WORD_LABEL} examples per training word and label; rare strata kept intact"
        partial["completed_folds"].append(result)
        PARTIAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        PARTIAL_PATH.write_text(json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved partial checkpoint: {PARTIAL_PATH.relative_to(ROOT)}")

    if len(partial["completed_folds"]) != len(fold_groups):
        raise RuntimeError("Not all grouped folds completed; partial artifact was retained")

    predictions = {
        (row["word"], row["sentence_id"]): int(row["prediction"])
        for fold in partial["completed_folds"]
        for row in fold["predictions"]
    }
    if len(predictions) != len(usages) or set(predictions) != set(gold):
        raise ValueError("Predictions do not cover every Task 2 usage exactly once")

    qwen_word = _per_word_scores(usages, gold, predictions)
    baseline_predictions = {usage.key: 1 for usage in usages}
    baseline_word = _per_word_scores(usages, gold, baseline_predictions)
    xl = json.loads((ROOT / "outputs/metrics/task2_xl_lexeme.json").read_text(encoding="utf-8"))
    zero_shot = json.loads((ROOT / "outputs/metrics/task2_qwen3_32b.json").read_text(encoding="utf-8"))
    word_list = sorted(qwen_word)
    delta_base = np.asarray([qwen_word[word] - baseline_word[word] for word in word_list])
    delta_xl = np.asarray([qwen_word[word] - xl["per_word_held_out_f1"][word] for word in word_list])
    delta_zero_shot = np.asarray([qwen_word[word] - zero_shot["per_word_f1"][word] for word in word_list])
    rng = np.random.default_rng(20270403)
    draws = rng.integers(0, len(word_list), size=(100_000, len(word_list)))

    def ci(delta: np.ndarray) -> list[float]:
        return [float(value) for value in np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])]

    macro_f1 = float(np.mean(list(qwen_word.values())))
    output = {
        "experiment_id": f"S2-19-{RUN_TAG}",
        "task": "Subtask 2; Swedish development; 3-fold grouped QLoRA classifier comparison",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "modal_gpu": GPU_TYPE,
        "quantization": "4-bit NF4 with double quantization; BF16 compute (QLoRA)",
        "lora": {"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "training": {"epochs": 1, "learning_rate": 0.0002, "weight_decay": 0.01, "batch_size": 2, "gradient_accumulation_steps": 8, "max_length": 512, "max_examples_per_training_word_label": MAX_TRAIN_EXAMPLES_PER_WORD_LABEL, "sampling": "deterministic per-fold subsampling by word and label; all strata smaller than the cap are retained", "prompt_id": PROMPT_ID, "seeds": "20270403 + grouped fold index"},
        "validation": "Three-fold grouped target-word CV with fixed sorted groups of 4, 3, and 3 words. Every word is held out once. Each separate remote call receives labels only from the other 6 or 7 words and receives held-out usages/definitions without labels. Estimates are less precise than 10-fold leave-one-word-out.",
        "words": len(words),
        "usages": len(usages),
        "macro_f1": macro_f1,
        "per_word_f1": qwen_word,
        "word_bootstrap_95ci": ci(np.asarray([qwen_word[word] for word in word_list])),
        "all_positive_macro_f1": float(np.mean(list(baseline_word.values()))),
        "all_positive_per_word_f1": baseline_word,
        "paired_gain_vs_all_positive": float(delta_base.mean()),
        "paired_gain_vs_all_positive_word_bootstrap_95ci": ci(delta_base),
        "xl_lexeme_macro_f1": float(xl["positive_f1_macro_word_held_out"]),
        "paired_gain_vs_xl_lexeme": float(delta_xl.mean()),
        "paired_gain_vs_xl_lexeme_word_bootstrap_95ci": ci(delta_xl),
        "zero_shot_qwen_macro_f1": float(zero_shot["macro_f1"]),
        "paired_gain_vs_zero_shot_qwen": float(delta_zero_shot.mean()),
        "paired_gain_vs_zero_shot_qwen_word_bootstrap_95ci": ci(delta_zero_shot),
        "invalid_answer_count": sum(fold["invalid_answer_count"] for fold in partial["completed_folds"]),
        "folds": partial["completed_folds"],
        "partial_artifact": PARTIAL_PATH.relative_to(ROOT).as_posix(),
        "caveat": "Single fixed LoRA setup on only ten Swedish words. This compares classifier systems under grouped validation but does not isolate parameter count; results are local estimates, not official scorer output.",
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: output[key] for key in (
        "experiment_id", "macro_f1", "word_bootstrap_95ci", "all_positive_macro_f1",
        "paired_gain_vs_all_positive", "paired_gain_vs_all_positive_word_bootstrap_95ci",
        "xl_lexeme_macro_f1", "paired_gain_vs_xl_lexeme",
        "paired_gain_vs_xl_lexeme_word_bootstrap_95ci", "zero_shot_qwen_macro_f1",
        "paired_gain_vs_zero_shot_qwen", "paired_gain_vs_zero_shot_qwen_word_bootstrap_95ci",
        "per_word_f1", "invalid_answer_count",
    )}, indent=2, ensure_ascii=False))
    print(f"Saved full results: {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
