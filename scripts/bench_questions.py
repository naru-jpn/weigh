"""Time one loaded engine with and without the monitor image in its prefix cache."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
from PIL import Image

from weigh.inference.engine import DecisionEngine
from weigh.models.registry import resolve_model_dir
from weigh.models.spec import ModelSpec
from weigh.types import Context, Question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "examples/assets/monitor.png"
    context = Context("", (Image.open(path).convert("RGB"),))
    engine = DecisionEngine(ModelSpec.load(resolve_model_dir(name=args.model)))
    engine.warm_up()
    print(args.model, "questions | miss ms | hit ms | peak MLX GiB", flush=True)
    for count in (1, 8, 32, 100):
        questions = [Question("predicate", f"Are there more than {i} pending jobs?") for i in range(100, 100 + count)]
        samples = ([], [])
        engine.decide(context, questions)
        mx.reset_peak_memory()
        for _ in range(args.runs):
            engine._prefixes.clear()
            for hit, times in enumerate(samples):
                start = perf_counter()
                answers, _, cached = engine.decide(context, questions)
                elapsed = 1000 * (perf_counter() - start)
                if bool(cached) != bool(hit) or len(answers) != count:
                    raise RuntimeError("Unexpected cache state or answer count")
                times.append(elapsed)
        print(
            count, *(round(median(times), 1) for times in samples), round(mx.get_peak_memory() / 2**30, 2), flush=True
        )


if __name__ == "__main__":
    main()
