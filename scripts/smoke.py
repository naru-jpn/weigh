"""Check a running weigh server through the OpenAI Python SDK.

Send all four question types with a synthetic status image. Print answers
and elapsed time and exit with status 1 on a mismatch.
"""

import argparse
import base64
import io
import os
import sys
import time

from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont


def make_test_image() -> Image.Image:
    image = Image.new("RGB", (640, 360), "#f8fafc")
    draw = ImageDraw.Draw(image)
    font_lg = ImageFont.load_default(size=36)
    font_md = ImageFont.load_default(size=22)
    draw.rectangle((0, 0, 640, 64), fill="#0f172a")
    draw.text((24, 18), "Service Monitor - ap-northeast", fill="#ffffff", font=font_md)
    draw.rectangle((24, 88, 616, 172), fill="#fef2f2", outline="#dc2626", width=2)
    draw.text((40, 114), "WARNING: Queue latency high", fill="#b91c1c", font=font_md)
    draw.rectangle((24, 196, 308, 336), fill="#ffffff", outline="#cbd5e1", width=2)
    draw.text((44, 212), "Pending Jobs", fill="#475569", font=font_md)
    draw.text((44, 258), "142", fill="#0f172a", font=font_lg)
    draw.rectangle((332, 196, 616, 336), fill="#ffffff", outline="#cbd5e1", width=2)
    draw.text((352, 212), "Active Workers", fill="#475569", font=font_md)
    draw.text((352, 258), "8 / 12", fill="#0f172a", font=font_lg)
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="weigh-2b-base")
    args = parser.parse_args()

    buffer = io.BytesIO()
    make_test_image().save(buffer, "PNG")
    image_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    questions = [
        {"type": "predicate", "name": "has_warning", "instructions": "Is a warning displayed?"},
        {"type": "predicate", "name": "is_ok", "instructions": "Does it say maintenance mode?"},
        {
            "type": "choice",
            "name": "region",
            "instructions": "Which region is shown?",
            "choices": [{"value": "us-east"}, {"value": "ap-northeast"}, {"value": "eu-west"}],
        },
        {
            "type": "score",
            "name": "severity",
            "instructions": "Rate the severity of the warning.",
            "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high"}],
        },
        {
            "type": "integer",
            "name": "pending",
            "instructions": "How many pending jobs are shown?",
            "minimum": 0,
            "maximum": 10000,
        },
    ]
    expected = [True, False, "ap-northeast", None, 142]

    client = OpenAI(base_url=args.base_url, api_key=os.getenv("WEIGH_API_KEY") or "unused")
    started = time.perf_counter()
    decision = client.post(
        "/decisions",
        cast_to=dict,
        body={
            "model": args.model,
            "input": [{"role": "user", "content": [{"type": "input_image", "image_url": image_url}]}],
            "questions": questions,
        },
    )
    elapsed = (time.perf_counter() - started) * 1000
    failures = 0
    for question, gold, answer in zip(questions, expected, decision["answers"], strict=True):
        if answer["type"] == "integer":
            ok = answer["value"] == gold
        elif answer["type"] == "score":
            ok = 0 <= answer["score"] <= 2 and len(answer["probabilities"]) == 3
        elif answer["type"] == "predicate":
            ok = (answer["probability"] >= 0.5) == gold
        else:
            ok = answer["choice"] == gold
        ok = ok and question["name"] == answer["name"] and question["type"] == answer["type"]
        failures += not ok
        print("OK" if ok else "NG", answer)
    print(f"{len(expected)} answers in {elapsed:.0f} ms")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
