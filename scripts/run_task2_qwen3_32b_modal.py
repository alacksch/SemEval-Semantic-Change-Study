"""Zero-shot Qwen3-32B Task 2 experiment on Modal H100.

Only unlabeled usages and definitions are sent to the remote GPU. Gold labels
are read locally after inference to compute target-word-held-out estimates.
Run with: modal run scripts/run_task2_qwen3_32b_modal.py
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import modal
import numpy as np


MODEL_ID = "Qwen/Qwen3-32B"
MODEL_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dev.zip"
OUTPUT_PATH = ROOT / "outputs/metrics/task2_qwen3_32b.json"

app = modal.App("semeval-task2-qwen3-32b")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.53.2",
        "accelerate==1.9.0",
    )
)


def _prompt(record: dict[str, str]) -> str:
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


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 60,
    memory=65536,
    max_containers=1,
)
def classify_usages(records: list[dict[str, str]]) -> list[dict[str, str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, padding_side="left"
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()
    # Qwen's generation config carries sampling defaults; greedy decoding does
    # not use them, so clear them to avoid misleading per-batch warnings.
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    results: list[dict[str, str]] = []
    batch_size = 4
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        prompts = []
        for record in batch:
            messages = [{"role": "user", "content": _prompt(record)}]
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            prompts.append(text)

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=12,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        answers = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for record, answer in zip(batch, answers):
            results.append({
                "word": record["word"],
                "sentence_id": record["sentence_id"],
                "answer": answer.strip(),
            })
        del inputs, generated, new_tokens
        torch.cuda.empty_cache()
    return results


def _insert_target(text: str, start: int, end: int) -> str:
    return f"{text[:start]}⟦{text[start:end]}⟧{text[end:]}"


def _positive_f1(gold: list[int], pred: list[int]) -> float:
    tp = sum(g == 1 and p == 1 for g, p in zip(gold, pred))
    fp = sum(g == 0 and p == 1 for g, p in zip(gold, pred))
    fn = sum(g == 1 and p == 0 for g, p in zip(gold, pred))
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def _summarize(rows: list[dict], predictions: dict[tuple[str, str], int], gold: dict) -> dict:
    per_word = {}
    for word in sorted({row["word"] for row in rows}):
        selected = [row for row in rows if row["word"] == word]
        keys = [(word, row["sentence_id"]) for row in selected]
        per_word[word] = _positive_f1([gold[key] for key in keys], [predictions[key] for key in keys])
    return {"macro_f1": sum(per_word.values()) / len(per_word), "per_word_f1": per_word}


@app.local_entrypoint()
def main():
    from semeval2027.data import load_usages
    from semeval2027.task2 import load_task2_data

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Expected development archive at {DATA_PATH}")
    usages = load_usages(DATA_PATH, member="SV/usages.jsonl")
    definitions, gold = load_task2_data(DATA_PATH, "SV")
    if {usage.key for usage in usages} != set(gold):
        raise ValueError("Usage and Task 2 gold identifiers do not match")

    records = [{
        "word": usage.word,
        "sentence_id": usage.sentence_id,
        "definition": definitions[usage.word],
        "marked_sentence": _insert_target(usage.text, usage.start, usage.end),
    } for usage in usages]
    print(f"Sending {len(records)} unlabeled usage/definition pairs to {MODEL_ID} on H100")
    outputs = classify_usages.remote(records)
    if len(outputs) != len(records):
        raise RuntimeError(f"Expected {len(records)} predictions; received {len(outputs)}")

    answer_map = {(row["word"], row["sentence_id"]): row["answer"] for row in outputs}
    predictions = {}
    invalid = []
    for key, answer in answer_map.items():
        normalized = answer.strip().upper()
        match = re.match(r"^(YES|NO)\b", normalized)
        if match:
            predictions[key] = int(match.group(1) == "YES")
        else:
            invalid.append({"key": list(key), "answer": answer})
            predictions[key] = 0  # conservative fallback; invalids are reported

    by_word: dict[str, list] = defaultdict(list)
    for usage in usages:
        by_word[usage.word].append(usage)
    row_dicts = [{"word": u.word, "sentence_id": u.sentence_id} for u in usages]
    qwen = _summarize(row_dicts, predictions, gold)
    baseline = _summarize(
        row_dicts,
        {u.key: 1 for u in usages},
        gold,
    )

    words = sorted(by_word)
    qwen_word = qwen["per_word_f1"]
    base_word = baseline["per_word_f1"]
    deltas = [qwen_word[word] - base_word[word] for word in words]
    rng = np.random.default_rng(20270403)
    draws = rng.integers(0, len(words), size=(20000, len(words)))
    delta_array = np.asarray(deltas)
    delta_boot = delta_array[draws].mean(axis=1)

    xl_path = ROOT / "outputs/metrics/task2_xl_lexeme.json"
    xl_result = json.loads(xl_path.read_text(encoding="utf-8"))
    xl_word = xl_result["per_word_held_out_f1"]
    xl_deltas = [qwen_word[word] - xl_word[word] for word in words]
    xl_boot = np.asarray(xl_deltas)[draws].mean(axis=1)

    output = {
        "task": "Subtask 2; Swedish development; zero-shot generative classification",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": "Modal H100 (BF16)",
        "inference": "One deterministic, zero-shot yes/no decision per usage using the supplied definition and exact marked target span; no gold labels are sent remotely and no threshold is fit.",
        "validation": "All ten target words are scored as held-out groups; zero-shot inference has no task-label fitting. This is not an independent test set.",
        "usages": len(usages),
        "macro_f1": qwen["macro_f1"],
        "per_word_f1": qwen_word,
        "all_positive_macro_f1": baseline["macro_f1"],
        "all_positive_per_word_f1": base_word,
        "paired_gain_vs_all_positive": sum(deltas) / len(deltas),
        "paired_gain_word_bootstrap_95ci": [float(x) for x in np.quantile(delta_boot, [0.025, 0.975])],
        "xl_lexeme_macro_f1": xl_result["positive_f1_macro_word_held_out"],
        "xl_lexeme_per_word_f1": xl_word,
        "paired_gain_vs_xl_lexeme": sum(xl_deltas) / len(xl_deltas),
        "paired_gain_vs_xl_lexeme_word_bootstrap_95ci": [
            float(x) for x in np.quantile(xl_boot, [0.025, 0.975])
        ],
        "invalid_answer_count": len(invalid),
        "invalid_answers": invalid,
        "answers": outputs,
        "caveat": "Exploratory single-model comparison on ten Swedish development words. Model size does not isolate parameter-count effects; prompt sensitivity and official-scorer parity are not assessed.",
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: output[key] for key in (
        "model", "device", "macro_f1", "all_positive_macro_f1",
        "paired_gain_vs_all_positive", "paired_gain_word_bootstrap_95ci",
        "xl_lexeme_macro_f1", "paired_gain_vs_xl_lexeme",
        "paired_gain_vs_xl_lexeme_word_bootstrap_95ci",
        "per_word_f1", "invalid_answer_count",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
