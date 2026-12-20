"""Create a SHA-256 manifest and concise archive inventory without extracting inputs."""

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "input_data_development.zip": ("sample", "https://www.codabench.org/datasets/download/id/934357/"),
    "dev.zip": ("train_dev", "https://www.codabench.org/datasets/download/e60f1c1d-98c3-4aba-b360-490f7f638f9e/"),
    "submission_dev_random.zip": ("example_submission", "https://www.codabench.org/datasets/download/6695d1d5-c196-448a-9f02-9af819e44d94/"),
    "sentences.zip": ("external_synthetic_sentences", "https://zenodo.org/records/21703081"),
    "metadata.zip": ("external_synthetic_metadata", "https://zenodo.org/records/21703081"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(path, phase, url):
    result = {"dataset_phase": phase, "source_url": url, "archive_filename": path.name,
              "file_size_bytes": path.stat().st_size, "sha256": sha256(path), "download_or_provision_date": "2026-12-18",
              "annotations_available": phase in {"train_dev", "external_synthetic_sentences", "external_synthetic_metadata"},
              "languages_found": [], "extraction_or_parsing_problems": []}
    with zipfile.ZipFile(path) as archive:
        entries = [n for n in archive.namelist() if not n.endswith("/")]
        result["archive_file_count"] = len(entries)
        result["archive_entries"] = entries if phase in {"sample", "train_dev", "example_submission"} else None
        language_codes = {"EN","SV","IT","ES","NL","RU"}
        found = set()
        for name in entries:
            first = name.split("/")[0]
            if first in language_codes:
                found.add(first)
            elif any(first.startswith(code + "_") for code in language_codes):
                found.add(first.split("_")[0])
        if phase in {"sample", "train_dev", "example_submission"}:
            found.add("SV")
        if phase.startswith("external_synthetic"):
            found.add("EN")
        result["languages_found"] = sorted(found)
        jsonl_entries = [n for n in entries if n.endswith(".jsonl")]
        if phase in {"sample", "train_dev"}:
            member = next((n for n in jsonl_entries if n.endswith("usages.jsonl")), None)
            if member:
                usages = [json.loads(x) for x in archive.read(member).decode("utf-8-sig").splitlines() if x.strip()]
                result["usage_count"] = len(usages)
                result["target_word_count"] = len({r.get("word", r.get("target")) for r in usages})
                result["targets"] = sorted({r.get("word", r.get("target")) for r in usages})
                result["period_labels"] = sorted({r["period_label"] for r in usages}, key=lambda x:int(x.split("-")[0]))
            if phase == "train_dev":
                label_path = next((n for n in jsonl_entries if n.endswith("subtask1.jsonl")), None)
                labels = [json.loads(x) for x in archive.read(label_path).decode("utf-8-sig").splitlines() if x.strip()]
                result["gold_usage_count"] = len(labels)
                result["gold_assignment_cardinalities"] = dict(Counter(str(len(x["label"])) for x in labels))
        elif phase == "external_synthetic_sentences":
            result["target_file_count"] = len(jsonl_entries)
            counts = Counter()
            years = set()
            usages = 0
            invalid_offsets = 0
            target_span_mismatch = 0
            for name in jsonl_entries:
                rows = [json.loads(x) for x in archive.read(name).decode("utf-8") .splitlines() if x.strip()]
                usages += len(rows)
                if rows:
                    lemma = rows[0]["lemma"]
                    counts[lemma] += len(rows)
                    for r in rows:
                        years.add(r["year"])
                        a, b = r.get("start", -1), r.get("end", -1)
                        if a < 0 or b <= a or b > len(r["text"]):
                            invalid_offsets += 1
                        elif r["lemma"].casefold() not in r["text"][a:b].casefold():
                            target_span_mismatch += 1
            result.update(usage_count=usages, target_word_count=len(counts), temporal_years=sorted(years),
                          temporal_slice_count=len(years), usage_count_min=min(counts.values()),
                          usage_count_median=sorted(counts.values())[len(counts)//2], usage_count_max=max(counts.values()),
                          invalid_offset_count=invalid_offsets, offset_span_differs_from_lemma_count=target_span_mismatch,
                          language="EN", licensing="CC BY 4.0", generated=True)
        elif phase == "external_synthetic_metadata":
            metadata_files = [n for n in entries if n.endswith(".json")]
            senses = 0
            slices = set()
            for name in metadata_files:
                obj = json.loads(archive.read(name).decode("utf-8"))
                senses += len(obj)
                for sense in obj.values():
                    slices.update(sense.get("frequencies", {}).keys())
            result.update(metadata_file_count=len(metadata_files), sense_entries=senses,
                          frequency_time_slices=sorted(slices), language="EN", licensing="CC BY 4.0",
                          annotation_note="OED sense identifiers and proxy frequency metadata; not Subtask 2 input")
    return result


def main():
    output = []
    for filename, (phase, url) in SOURCES.items():
        path = ROOT / filename
        if not path.exists():
            path = ROOT / "data" / "raw" / filename
        if path.exists():
            output.append(inspect(path, phase, url))
        else:
            output.append({"dataset_phase": phase, "source_url": url, "archive_filename": filename,
                           "downloaded": False, "extraction_or_parsing_problems": ["Archive not found"]})
    target = ROOT / "data/manifests/dataset_manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
