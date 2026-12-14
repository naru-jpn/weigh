"""Fit calibration parameters to model logits and update weigh.json."""

import argparse
import json
import math
from pathlib import Path

from ..api import parse_question
from ..models.registry import require_writable_model, resolve_model_dir
from ..models.spec import ModelSpec, sigmoid
from ..models.storage import write_config
from ..types import Context
from .dataset import DETAIL_CHOICES, load_many, open_images


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="One or more calibration JSONL files")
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


def fit_logistic(pairs: list[tuple[float, int]], steps: int = 4000, rate: float = 0.05) -> tuple[float, float]:
    a, b = 1.0, 0.0
    for _ in range(steps):
        grad_a = grad_b = 0.0
        for d, y in pairs:
            p = sigmoid(a * d + b)
            grad_a += (p - y) * d
            grad_b += p - y
        a -= rate * grad_a / len(pairs)
        b -= rate * grad_b / len(pairs)
    return a, b


def fit_temperature(items: list[tuple[list[float], int]]) -> float:
    def nll(t: float) -> float:
        total = 0.0
        for logits, gold in items:
            top = max(logits)
            log_sum = math.log(sum(math.exp((z - top) / t) for z in logits))
            total -= (logits[gold] - top) / t - log_sum
        return total / len(items)

    grid = [0.25 * 1.1**k for k in range(50)]  # Geometric grid from 0.25 to about 27.
    return min(grid, key=nll)


def calibrate(model_dir: Path, data: list[Path], limit: int | None = None, detail: str = "auto") -> dict:
    """Collect logits on labeled data and update calibration in the selected model directory."""
    model_dir = resolve_model_dir(model_dir)
    require_writable_model(model_dir)
    from ..inference.engine import DecisionEngine

    records = load_many(data, limit_per_source=limit)
    if not records:
        raise SystemExit("No calibration records found. Check the JSONL files and --limit.")

    spec = ModelSpec.load(model_dir)
    engine = DecisionEngine(spec)
    predicate: list[tuple[float, int]] = []
    choice: list[tuple[list[float], int]] = []
    score: list[tuple[list[float], int]] = []

    for record in records:
        images = open_images(record.images, policy=spec.images, detail=detail)
        questions = [parse_question(q, record.id) for q in record.questions]
        logits_list, _, _ = engine.score(Context(record.context, images), questions)
        for q, gold, z in zip(questions, record.golds, logits_list):
            if q.kind == "predicate":
                predicate.append((z[0] - z[1], int(gold == 0)))
            elif q.kind == "choice":
                choice.append((z, gold))
            elif q.kind == "score":
                score.append((z, gold))

    path = model_dir / "weigh.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    cal = config["calibration"]

    summary = []
    if predicate:
        a, b = fit_logistic(predicate)
        cal["predicate"] = {"a": round(a, 4), "b": round(b, 4)}
        summary.append(f"predicate a={a:.3f} b={b:.3f} (n={len(predicate)})")
    else:
        summary.append("predicate unchanged (n=0)")

    if choice:
        t = fit_temperature(choice)
        cal["choice"] = {"temperature": round(t, 4)}
        summary.append(f"choice T={t:.3f} (n={len(choice)})")
    else:
        summary.append("choice unchanged (n=0)")

    if score:
        t = fit_temperature(score)
        cal["score"] = {"temperature": round(t, 4)}
        summary.append(f"score T={t:.3f} (n={len(score)})")
    else:
        summary.append("score unchanged (n=0)")

    ModelSpec.from_config(config, model_dir)
    write_config(path, config)
    print(" | ".join(summary) + f" -> {path}", flush=True)
    return cal


def run(args: argparse.Namespace) -> None:
    model_dir = resolve_model_dir(args.model_dir, name=args.model)
    calibrate(model_dir, args.data, limit=args.limit, detail=args.detail)
