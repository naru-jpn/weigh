"""Evaluate accuracy, ranking, calibration and latency on labeled JSONL records."""

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

from ..api import parse_question
from ..models.registry import resolve_model_dir
from ..models.spec import ModelSpec
from ..types import Context, Reading
from .dataset import DETAIL_CHOICES, load_many, open_images


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="One or more evaluation JSONL files")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", help="Built-in or user model name")
    selection.add_argument("--model-dir", type=Path, help="Directory containing weigh.json")
    parser.add_argument("--limit", type=int, default=None, help="Maximum records per source")
    parser.add_argument(
        "--detail",
        choices=DETAIL_CHOICES,
        default="auto",
        help="Image resizing policy (default: auto, none skips resizing)",
    )


def auroc(pairs: list[tuple[float, int]]) -> float:
    positives = [s for s, y in pairs if y]
    negatives = [s for s, y in pairs if not y]
    if not positives or not negatives:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def ece(pairs: list[tuple[float, int]], bins: int = 10) -> float:
    if not pairs:
        return float("nan")
    total, error = len(pairs), 0.0
    for k in range(bins):
        members = [(p, y) for p, y in pairs if k / bins <= p < (k + 1) / bins or (k == bins - 1 and p == 1.0)]
        if members:
            confidence = sum(p for p, _ in members) / len(members)
            accuracy = sum(y for _, y in members) / len(members)
            error += len(members) / total * abs(confidence - accuracy)
    return error


def run(args: argparse.Namespace) -> None:
    from ..inference.engine import DecisionEngine

    records = load_many(args.data, limit_per_source=args.limit)
    if not records:
        raise SystemExit("No evaluation records found. Check the JSONL files and --limit.")

    model_dir = resolve_model_dir(args.model_dir, name=args.model)
    spec = ModelSpec.load(model_dir)
    engine = DecisionEngine(spec)
    engine.warm_up()

    hits = defaultdict(lambda: [0, 0, 0.0])  # Correct, total and expected random hits per source and type.
    pairs_by_cell: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
    predicate_pairs: list[tuple[float, int]] = []
    integer_pairs: list[tuple[float, int]] = []

    started = time.perf_counter()
    for record in records:
        images = open_images(record.images, policy=spec.images, detail=args.detail)
        questions = [parse_question(q, record.id) for q in record.questions]
        answers, _, _ = engine.decide(Context(record.context, images), questions)
        for question, answer, gold in zip(questions, answers, record.golds):
            key = (record.source, question.kind)
            cell = hits[key]
            if isinstance(answer, Reading):
                correct = int(answer.value == gold)
                cell[0] += correct
                pair = (answer.confidence, correct)
                pairs_by_cell[key].append(pair)
                integer_pairs.append(pair)
            else:
                cell[0] += int(max(range(len(answer)), key=answer.__getitem__) == gold)
                cell[2] += 1 / len(answer)
                if question.kind == "predicate":
                    pair = (answer[0], int(gold == 0))
                    pairs_by_cell[key].append(pair)
                    predicate_pairs.append(pair)
            cell[1] += 1
    seconds = time.perf_counter() - started

    print(f"{'source':<32}{'type':<11}{'n':>6}{'acc':>8}{'chance':>8}{'AUROC':>8}")
    totals = defaultdict(lambda: [0, 0])
    for (source, kind), (right, count, chance) in sorted(hits.items()):
        auc = auroc(pairs_by_cell[(source, kind)]) if kind in ("predicate", "integer") else float("nan")
        auc_text = f"{auc:>8.3f}" if not math.isnan(auc) else f"{'-':>8}"
        chance_text = f"{chance / count:>8.2f}" if kind != "integer" else f"{'-':>8}"
        print(f"{source:<32}{kind:<11}{count:>6}{right / count:>8.3f}{chance_text}{auc_text}")
        totals[kind][0] += right
        totals[kind][1] += count

    print("total: " + ", ".join(f"{k}={r / n:.3f} (n={n})" for k, (r, n) in sorted(totals.items())))
    extras = []
    if predicate_pairs:
        extras.append(f"predicate ECE={ece(predicate_pairs):.3f}")
    if integer_pairs:
        extras.append(f"integer ECE={ece(integer_pairs):.3f}")
    extras.append(f"{len(records)} records in {seconds:.1f}s ({seconds / len(records) * 1000:.0f} ms/record)")
    print(" | ".join(extras))
