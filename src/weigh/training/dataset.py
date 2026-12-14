"""Load one JSON object per line for training, calibration and evaluation.

Each record shares context and images across questions. Supply a gold
value per question or a parallel golds array. Predicate indices use
0 for yes and 1 for no. Choice and score targets accept values or labels
and zero-based indices. Integer targets hold the actual number.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from ..inference.images import fit_to_detail
from ..models.spec import ImagePolicy

DETAIL_CHOICES = ("low", "auto", "high", "original", "none")


@dataclass(frozen=True)
class Record:
    id: str
    source: str
    context: str
    images: tuple[Path, ...]
    questions: list[dict]
    golds: list[int]


def load_jsonl(path: Path) -> list[Record]:
    """Resolve image paths relative to the JSONL file."""
    base = path.parent
    default_source = path.stem
    records: list[Record] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        loc = f"{path}:{line_no}"
        source = raw.get("source") or default_source
        record_id = raw.get("id") or f"{source}-{line_no}"
        context = raw.get("context") or ""
        raw_images = raw.get("images")
        if raw_images is None:
            raw_images = [raw["image"]] if raw.get("image") else []
        images = tuple(_resolve(base, p) for p in raw_images)
        raw_questions = raw["questions"]
        questions, golds = _extract_questions_and_golds(raw_questions, raw.get("golds"), loc)
        records.append(Record(record_id, source, context, images, questions, golds))
    return records


def load_many(paths: list[Path], limit_per_source: int | None = None) -> list[Record]:
    records: list[Record] = []
    for path in paths:
        records.extend(load_jsonl(path))
    if limit_per_source is None:
        return records
    taken: dict[str, int] = defaultdict(int)
    filtered: list[Record] = []
    for record in records:
        taken[record.source] += 1
        if taken[record.source] <= limit_per_source:
            filtered.append(record)
    return filtered


def open_images(
    paths: tuple[Path, ...],
    policy: ImagePolicy | None = None,
    detail: str = "auto",
) -> tuple[Image.Image, ...]:
    """Load RGB images and apply the policy unless resizing is disabled."""
    images = [Image.open(p).convert("RGB") for p in paths]
    if policy is not None and detail != "none":
        images = [fit_to_detail(img, detail, policy) for img in images]
    return tuple(images)


def normalize_gold(question: dict, raw_gold: Any, loc: str) -> int:
    """Normalize a target to an option index or the expected integer."""
    kind = question.get("type")
    if kind == "predicate":
        if isinstance(raw_gold, bool):
            return 0 if raw_gold else 1
        if isinstance(raw_gold, int) and raw_gold in (0, 1):
            return raw_gold
        raise ValueError(f"{loc}: predicate gold must be bool or 0/1, got {raw_gold!r}")

    if kind == "choice":
        choices = question.get("choices") or []
        for idx, choice in enumerate(choices):
            val = choice.get("value")
            if type(val) is type(raw_gold) and val == raw_gold:
                return idx
        if not isinstance(raw_gold, bool) and isinstance(raw_gold, int) and 0 <= raw_gold < len(choices):
            return raw_gold
        raise ValueError(f"{loc}: choice gold {raw_gold!r} does not match any choice value or valid index")

    if kind == "score":
        levels = question.get("levels") or []
        if isinstance(raw_gold, str):
            for idx, level in enumerate(levels):
                if level.get("label") == raw_gold:
                    return idx
            raise ValueError(f"{loc}: score gold label {raw_gold!r} does not match any level")
        if not isinstance(raw_gold, bool) and isinstance(raw_gold, int) and 0 <= raw_gold < len(levels):
            return raw_gold
        raise ValueError(f"{loc}: score gold {raw_gold!r} must be a level label or valid index")

    if kind == "integer":
        if not isinstance(raw_gold, bool) and isinstance(raw_gold, int):
            return raw_gold
        raise ValueError(f"{loc}: integer gold must be int, got {raw_gold!r}")

    raise ValueError(f"{loc}: unknown question type {kind!r}")


def _extract_questions_and_golds(
    raw_questions: list[dict], raw_golds: list[Any] | None, loc: str
) -> tuple[list[dict], list[int]]:
    has_inline = any("gold" in q for q in raw_questions)
    if raw_golds is not None and has_inline:
        raise ValueError(f"{loc}: specify either top-level 'golds' or inline question 'gold', not both")

    if raw_golds is not None:
        if len(raw_questions) != len(raw_golds):
            raise ValueError(f"{loc}: questions ({len(raw_questions)}) and golds ({len(raw_golds)}) length mismatch")
        golds = [
            normalize_gold(q, g, f"{loc}.questions[{i}]") for i, (q, g) in enumerate(zip(raw_questions, raw_golds))
        ]
        return list(raw_questions), golds

    questions: list[dict] = []
    golds = []
    for i, q in enumerate(raw_questions):
        if "gold" not in q:
            raise ValueError(f"{loc}.questions[{i}]: missing 'gold' (or top-level 'golds')")
        clean = {k: v for k, v in q.items() if k != "gold"}
        questions.append(clean)
        golds.append(normalize_gold(clean, q["gold"], f"{loc}.questions[{i}]"))
    return questions, golds


def _resolve(base: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else base / p
