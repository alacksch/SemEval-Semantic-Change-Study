"""Data loading and validation. Subtask 1 inference deliberately ignores definitions."""

from __future__ import annotations

import json
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Usage:
    word: str
    sentence_id: str
    text: str
    period_label: str
    year: str | int | None
    start: int
    end: int
    pos: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.word, self.sentence_id


def _read_member(path: Path, member: str | None = None) -> list[dict[str, Any]]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            candidates = [n for n in archive.namelist() if n.endswith(".jsonl") and (member is None or n.endswith(member))]
            if len(candidates) != 1:
                raise ValueError(f"Expected exactly one matching JSONL member in {path}, found {candidates}")
            raw = archive.read(candidates[0]).decode("utf-8-sig")
    else:
        raw = path.read_text(encoding="utf-8-sig")
    rows = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")
        rows.append(value)
    return rows


def load_usages(path: str | Path, member: str = "usages.jsonl") -> list[Usage]:
    """Load supported organizer schemas; definitions are never opened or returned."""
    raw_rows = _read_member(Path(path), member)
    result: list[Usage] = []
    for i, row in enumerate(raw_rows, 1):
        word = row.get("target", row.get("word"))
        sentence = row.get("sentence", row.get("text"))
        required = {"sentence_id": row.get("sentence_id"), "period_label": row.get("period_label"), "word": word, "sentence": sentence}
        missing = [k for k, v in required.items() if v is None or v == ""]
        if missing:
            raise ValueError(f"Record {i} missing required fields: {missing}")
        try:
            start, end = int(row["start"]), int(row["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Record {i} has invalid start/end offsets") from exc
        if start < 0 or end <= start or end > len(sentence):
            raise ValueError(f"Record {i} offsets [{start}, {end}) outside sentence length {len(sentence)}")
        result.append(Usage(str(word), str(row["sentence_id"]), str(sentence), str(row["period_label"]), row.get("year"), start, end, row.get("pos")))
    validate_usages(result)
    return result


def usage_members(path: str | Path) -> list[str]:
    """List usage JSONL members; supports evaluation ZIPs with multiple languages."""
    path = Path(path)
    if not zipfile.is_zipfile(path):
        return [path.name]
    with zipfile.ZipFile(path) as archive:
        return sorted(n for n in archive.namelist() if n.endswith("usages.jsonl"))


def validate_usages(usages: Iterable[Usage]) -> None:
    seen: set[tuple[str, str]] = set()
    for u in usages:
        if u.key in seen:
            raise ValueError(f"Duplicate usage identifier: {u.key}")
        seen.add(u.key)


def load_gold(path: str | Path, member: str = "subtask1.jsonl") -> dict[tuple[str, str], set[str]]:
    rows = _read_member(Path(path), member)
    gold: dict[tuple[str, str], set[str]] = {}
    for i, row in enumerate(rows, 1):
        word = row.get("word", row.get("target"))
        sid = row.get("sentence_id")
        labels = row.get("label")
        if not word or not sid or not isinstance(labels, list) or not labels:
            raise ValueError(f"Invalid gold record {i}: expected word, sentence_id, and nonempty label list")
        key = (str(word), str(sid))
        if key in gold:
            raise ValueError(f"Duplicate gold identifier: {key}")
        gold[key] = {str(label) for label in labels}
    return gold


def safe_extract_zip(path: str | Path, destination: str | Path) -> list[Path]:
    """Extract a ZIP while rejecting path traversal and symlink entries."""
    path, destination = Path(path), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = Path(info.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe ZIP member path: {info.filename}")
            # Unix file mode in the upper 16 bits; reject symlinks.
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ValueError(f"ZIP symlink is not allowed: {info.filename}")
            target = (destination / name).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"ZIP member escapes extraction directory: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, open(target, "wb") as out:
                    while chunk := source.read(1024 * 1024):
                        out.write(chunk)
                extracted.append(target)
    return extracted


def period_start(label: str) -> int:
    """Organizer labels are year ranges; order by their numeric first year."""
    try:
        return int(label.split("-", 1)[0])
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Cannot determine chronological start year from period {label!r}") from exc


def ordered_periods(usages: Iterable[Usage]) -> dict[str, list[str]]:
    periods: dict[str, set[str]] = {}
    for usage in usages:
        periods.setdefault(usage.word, set()).add(usage.period_label)
    return {word: sorted(labels, key=lambda x: (period_start(x), x)) for word, labels in periods.items()}
