"""Run one question in process or through an explicitly selected server."""

import base64
import json
import os
from pathlib import Path

from .models.registry import resolve_model_dir
from .models.spec import ModelSpec


def arguments(parser):
    parser.add_argument("question", help="Question to ask about the input")
    parser.add_argument("--text", help="Shared input text")
    parser.add_argument("--image", action="append", type=Path, default=[], help="Local image file (repeatable)")
    kinds = parser.add_mutually_exclusive_group()
    kinds.add_argument("--choices", nargs="+", help="Choose among 2 to 255 unique values")
    kinds.add_argument("--levels", nargs="+", help="Score on 2 to 10 ordered levels, starting at zero")
    kinds.add_argument("--integer", action="store_true", help="Extract an integer with optional inclusive bounds")
    parser.add_argument("--minimum", type=int, help="Lowest allowed integer")
    parser.add_argument("--maximum", type=int, help="Highest allowed integer")
    parser.add_argument("--base-url", help="Use a server at this URL instead of loading a model")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", help="Model name or served ID")
    models.add_argument("--model-dir", type=Path, help="Local directory containing weigh.json")
    parser.add_argument("--json", action="store_true", help="Print the full answer as JSON")


def request_body(args, name):
    if args.text is None and not args.image:
        raise ValueError("Supply --text or --image")
    q = {"type": "predicate", "instructions": args.question}
    if args.choices:
        q.update(type="choice", choices=[{"value": c} for c in args.choices])
    if args.levels:
        q.update(type="score", levels=[{"label": c} for c in args.levels])
    if args.integer:
        q.update(type="integer", minimum=args.minimum, maximum=args.maximum)
    elif args.minimum is not None or args.maximum is not None:
        raise ValueError("--minimum and --maximum require --integer")
    parts = []
    if args.text is not None:
        parts.append({"type": "input_text", "text": args.text})
    for path in args.image:
        from .inference.images import MAX_DOWNLOAD_BYTES

        if path.stat().st_size > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"Image exceeds 20 MiB: {path}")
        encoded = base64.b64encode(path.read_bytes()).decode()
        parts.append({"type": "input_image", "image_url": "data:application/octet-stream;base64," + encoded})
    return {"model": name, "input": [{"role": "user", "content": parts}], "questions": [q]}


def remote(args):
    import httpx

    if args.model_dir:
        raise ValueError("Use --model to select a server model")
    base = args.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    headers = {}
    if key := os.getenv("WEIGH_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    with httpx.Client(base_url=base, headers=headers, timeout=120, trust_env=False) as client:
        name = args.model or os.getenv("WEIGH_MODEL")
        if not name:
            name = client.get("models").raise_for_status().json()["data"][0]["id"]
        response = client.post("decisions", json=request_body(args, name))
        if response.is_error:
            try:
                message = response.json()["error"]["message"]
            except (KeyError, ValueError, TypeError):
                response.raise_for_status()
            raise ValueError(message)
        return response.raise_for_status().json()["answers"][0]


def direct(args):
    from .api import build_response, parse_request

    spec = ModelSpec.load(resolve_model_dir(args.model_dir, name=args.model))
    parsed = parse_request(request_body(args, spec.name), spec.images)
    from .inference.engine import DecisionEngine

    engine = DecisionEngine(spec)
    return build_response(parsed, *engine.decide(parsed.context, parsed.questions))["answers"][0]


def run(args):
    answer = remote(args) if args.base_url else direct(args)
    if args.json:
        print(json.dumps(answer, ensure_ascii=False))
    elif answer["type"] == "integer":
        print(answer["value"])
    elif answer["type"] == "predicate":
        p = answer["probability"]
        print(f"Yes  {p:.4f}\nNo   {1 - p:.4f}")
    else:
        if answer["type"] == "score":
            print(f"Score  {answer['score']:.4f}")
        for option in answer["probabilities"]:
            print(f"{option.get('label', option['value'])}  {option['probability']:.4f}")
