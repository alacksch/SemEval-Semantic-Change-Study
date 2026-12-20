"""Submission serialization matching the organizer's observed JSONL schema."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

from .data import Usage


def make_subtask1_records(usages: list[Usage], assignments: dict[tuple[str, str], set[str]]):
    expected = {u.key for u in usages}
    if set(assignments) != expected:
        raise ValueError(f"Prediction IDs differ: missing={len(expected-set(assignments))}, extra={len(set(assignments)-expected)}")
    records = []
    for usage in usages:
        labels = assignments[usage.key]
        if not labels:
            raise ValueError(f"Empty sense assignment for {usage.key}")
        try:
            label_ids = sorted({int(x) for x in labels})
        except ValueError as exc:
            raise ValueError("Predicted sense IDs must be integer-compatible for the observed organizer format") from exc
        records.append({"word": usage.word, "period_label": usage.period_label,
                        "sentence_id": usage.sentence_id, "label": label_ids})
    return records


def write_subtask1(usages: list[Usage], assignments, output: str | Path, language: str = "SV", archive: bool = True):
    records = make_subtask1_records(usages, assignments)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records)
    if archive:
        member = f"{language.upper()}_subtask1.jsonl"
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(member, payload)
    else:
        output.write_text(payload, encoding="utf-8")
    return records


def validate_subtask1(usages: list[Usage], path: str | Path, language: str = "SV") -> None:
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            members = [x for x in zf.namelist() if x.endswith(".jsonl")]
            expected_name = f"{language.upper()}_subtask1.jsonl"
            if members != [expected_name]:
                raise ValueError(f"Expected only {expected_name} in archive, found {members}")
            content = zf.read(expected_name).decode("utf-8-sig")
    else:
        content = path.read_text(encoding="utf-8-sig")
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    expected_keys = [u.key for u in usages]
    actual_keys = [(r.get("word"), r.get("sentence_id")) for r in rows]
    if len(actual_keys) != len(set(actual_keys)):
        raise ValueError("Submission contains duplicate usage IDs")
    if actual_keys != expected_keys:
        raise ValueError("Submission IDs/order do not match input usages")
    for row, usage in zip(rows, usages):
        if set(row) != {"word", "period_label", "sentence_id", "label"}:
            raise ValueError(f"Unexpected submission fields: {set(row)}")
        labels = row["label"]
        if row["period_label"] != usage.period_label or not isinstance(labels, list) or not labels:
            raise ValueError(f"Invalid prediction for {usage.key}")
        if any(not isinstance(x, int) or x < 0 for x in labels) or len(labels) != len(set(labels)):
            raise ValueError(f"Invalid sense IDs for {usage.key}: {labels}")


def write_subtask2(usages: list[Usage], predictions: dict[tuple[str, str], int],
                   output: str | Path, language: str = "SV", archive: bool = True):
    """Write the observed Task 2 binary schema from the supplied example ZIP."""
    expected = {u.key for u in usages}
    if set(predictions) != expected:
        raise ValueError(f"Prediction IDs differ: missing={len(expected-set(predictions))}, extra={len(set(predictions)-expected)}")
    records = []
    for usage in usages:
        label = predictions[usage.key]
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"Task 2 label must be integer 0 or 1 for {usage.key}: {label!r}")
        records.append({"word": usage.word, "sentence_id": usage.sentence_id, "label": label})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records)
    if archive:
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{language.upper()}_subtask2.jsonl", payload)
    else:
        output.write_text(payload, encoding="utf-8")
    return records


def validate_subtask2(usages: list[Usage], path: str | Path, language: str = "SV") -> None:
    """Validate Task 2 output against the supplied example's field schema/order."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            expected_name = f"{language.upper()}_subtask2.jsonl"
            members = [name for name in zf.namelist() if name.endswith(".jsonl")]
            if members != [expected_name]:
                raise ValueError(f"Expected only {expected_name} in archive, found {members}")
            payload = zf.read(expected_name).decode("utf-8-sig")
    else:
        payload = path.read_text(encoding="utf-8-sig")
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    keys = [(row.get("word"), row.get("sentence_id")) for row in rows]
    if keys != [usage.key for usage in usages] or len(keys) != len(set(keys)):
        raise ValueError("Task 2 rows are missing, duplicated, reordered or mismatched")
    for row in rows:
        if set(row) != {"word", "sentence_id", "label"} or type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError(f"Invalid Task 2 output row: {row}")


def write_rankings(scores, output: str | Path):
    """Write local 1b scores; the example upload archive contains no ranking file."""
    rows = sorted(scores, key=lambda x: (-x["score"], x["word"], x["period_from"]))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return rows


def validate_rankings(usages: list[Usage], scores, allow_language: bool = False):
    """Check local 1b transition completeness, uniqueness and score validity."""
    from .data import ordered_periods
    expected = set()
    for word, periods in ordered_periods(usages).items():
        expected.update((word, a, b) for a, b in zip(periods, periods[1:]))
    observed = []
    for row in scores:
        key = (row.get("word"), row.get("period_from"), row.get("period_to"))
        observed.append(key)
        value = row.get("score")
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid JSD ranking score: {value}")
        if allow_language and not row.get("language"):
            raise ValueError("Missing language code in multilingual ranking row")
    if len(observed) != len(set(observed)):
        raise ValueError("Duplicate word-period transition in rankings")
    if set(observed) != expected:
        raise ValueError(f"Transition mismatch: missing={expected-set(observed)}, extra={set(observed)-expected}")
