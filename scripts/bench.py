"""Benchmark a running weigh server on a synthetic 640 x 360 image.

Measure one or eight probability questions with fresh and cached input,
then read integers of different lengths. Use --wait-idle on macOS to
wait for low GPU utilization before each measurement.
"""

import argparse
import base64
import io
import os
import re
import statistics
import subprocess
import time

import httpx
from PIL import Image, ImageDraw, ImageFont


def make_bench_image() -> Image.Image:
    image = Image.new("RGB", (640, 360), "#f8fafc")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    lines = [
        "Region: ap-northeast",
        "Status: WARNING",
        "Pending Jobs: 142",
        "Error Count: 2849",
        "Request ID: 9048172",
    ]
    for i, text in enumerate(lines):
        draw.text((32, 32 + i * 56), text, fill="#0f172a", font=font)
    return image


PROBABILITY_QUESTIONS = [
    {"type": "predicate", "name": "q1", "instructions": "Is the status WARNING?"},
    {"type": "predicate", "name": "q2", "instructions": "Is the status OK?"},
    {"type": "predicate", "name": "q3", "instructions": "Are pending jobs over 100?"},
    {"type": "predicate", "name": "q4", "instructions": "Are pending jobs over 500?"},
    {
        "type": "choice",
        "name": "q5",
        "instructions": "Which region?",
        "choices": [{"value": "us-east"}, {"value": "ap-northeast"}, {"value": "eu-west"}],
    },
    {
        "type": "choice",
        "name": "q6",
        "instructions": "What is the error count?",
        "choices": [{"value": "2489"}, {"value": "2849"}, {"value": "2894"}, {"value": "8249"}],
    },
    {
        "type": "score",
        "name": "q7",
        "instructions": "How urgent is this?",
        "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high"}],
    },
    {"type": "predicate", "name": "q8", "instructions": "Is the request ID 9048172?"},
]

INTEGER_QUESTIONS = [
    ("pending", {"type": "integer", "name": "pending", "instructions": "What is Pending Jobs?"}),
    ("errors", {"type": "integer", "name": "errors", "instructions": "What is Error Count?"}),
    ("request_id", {"type": "integer", "name": "request_id", "instructions": "What is Request ID?"}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="weigh-2b-base")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--wait-idle",
        action="store_true",
        help="Wait for GPU usage below 15%% for five seconds before each measurement",
    )
    args = parser.parse_args()

    base_image = make_bench_image()
    key = os.getenv("WEIGH_API_KEY")
    client = httpx.Client(
        base_url=args.base_url, timeout=120, headers={"Authorization": f"Bearer {key}"} if key else {}
    )
    counter = iter(range(10**9))

    def encode(fresh: bool) -> str:
        image = base_image.copy()
        if fresh:
            n = next(counter)
            image.putpixel((n % image.width, n // image.width % image.height), (n % 251, 0, 0))
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    fixed_image = encode(False)

    def send(questions: list[dict], fresh: bool = True) -> tuple[float, dict]:
        image_url = encode(True) if fresh else fixed_image
        body = {
            "model": args.model,
            "questions": questions,
            "input": [{"role": "user", "content": [{"type": "input_image", "image_url": image_url}]}],
        }
        started = time.perf_counter()
        response = client.post("/v1/decisions", json=body)
        elapsed = (time.perf_counter() - started) * 1000
        response.raise_for_status()
        return elapsed, response.json()

    def measure(label: str, questions: list[dict], fresh: bool = True) -> list[float]:
        if args.wait_idle:
            wait_for_idle_gpu()
        for _ in range(args.warmup):
            send(questions, fresh)
        times = [send(questions, fresh)[0] for _ in range(args.runs)]
        label += "" if fresh else " (cached)"
        print(
            f"{label:<32} mean {statistics.mean(times):6.0f}  median {statistics.median(times):6.0f}  "
            f"min {min(times):6.0f}  max {max(times):6.0f}  stdev {statistics.stdev(times):5.0f}  (ms, n={len(times)})"
        )
        return times

    measure("probability 1q", PROBABILITY_QUESTIONS[:1])
    measure(f"probability {len(PROBABILITY_QUESTIONS)}q", PROBABILITY_QUESTIONS)
    measure("probability 1q", PROBABILITY_QUESTIONS[:1], fresh=False)
    measure(f"probability {len(PROBABILITY_QUESTIONS)}q", PROBABILITY_QUESTIONS, fresh=False)

    for name, question in INTEGER_QUESTIONS:
        _, response = send([question])
        tokens = response["usage"]["output_tokens"]
        measure(f"integer 1q ({name}, {tokens} tok)", [question])


def wait_for_idle_gpu(threshold: int = 15, seconds: int = 5, limit: int = 1800) -> None:
    quiet = 0
    for _ in range(limit):
        output = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True, check=False
        ).stdout
        found = re.search(r'"Device Utilization %"=(\d+)', output)
        if found is None:
            return
        quiet = quiet + 1 if int(found.group(1)) < threshold else 0
        if quiet >= seconds:
            return
        time.sleep(1)


if __name__ == "__main__":
    main()
