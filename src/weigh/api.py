"""Translate Decisions API requests into shared context and typed questions.

Validation errors include the field path in ApiError.param. Responses
preserve request order and support bounded integer extraction.
"""

import json
from dataclasses import dataclass
from typing import Any

from .inference.images import ImageError, load_image
from .inference.integer import MAX_DIGITS
from .models.spec import ImagePolicy
from .types import Context, Question, Reading

MAX_QUESTIONS = 400
CHOICES_RANGE = (2, 255)
LEVELS_RANGE = (2, 10)
QUESTION_TYPES = ("predicate", "choice", "score", "integer")
INTEGER_LIMIT = 10**MAX_DIGITS - 1  # Applies to both bounds and decoded values.
DETAILS = ("low", "high", "auto", "original")
TOP_LEVEL_FIELDS = {"model", "input", "questions", "safety_identifier", "prompt_cache_key", "prompt_cache_options"}
ROLES = ("user", "assistant", "system", "developer")
TEXT_ONLY_ROLES = ("system", "developer")
TOOL_ITEMS = ("function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output")


class ApiError(Exception):
    def __init__(self, message: str, param: str | None = None, status: int = 400, code: str | None = None):
        super().__init__(message)
        self.message, self.param, self.status, self.code = message, param, status, code

    def body(self) -> dict:
        category = {401: "authentication_error", 429: "rate_limit_error", 500: "server_error"}.get(
            self.status, "invalid_request_error"
        )
        return {"error": {"message": self.message, "type": category, "param": self.param, "code": self.code}}


@dataclass
class ParsedRequest:
    model: str
    context: Context
    questions: list[Question]
    definitions: list[dict]  # Keep the original names, values and labels for serialization.


# Request validation


def parse_request(body: Any, policy: ImagePolicy) -> ParsedRequest:
    if not isinstance(body, dict):
        raise ApiError("The request body must be a JSON object.")
    unknown = sorted(set(body) - TOP_LEVEL_FIELDS)
    if unknown:
        raise ApiError(f"Unrecognized request argument supplied: {unknown[0]}", unknown[0])
    model = _require(body, "model", str, "model")
    context = _parse_input(_require(body, "input", (str, list), "input"), policy)
    definitions = _require(body, "questions", list, "questions")
    if not 1 <= len(definitions) <= MAX_QUESTIONS:
        raise ApiError(f"questions must contain 1 to {MAX_QUESTIONS} items.", "questions")
    questions = [parse_question(q, f"questions[{i}]") for i, q in enumerate(definitions)]
    return ParsedRequest(model, context, questions, definitions)


# Shared input


def _parse_input(value: str | list, policy: ImagePolicy) -> Context:
    if isinstance(value, str):
        return Context(value)
    texts: list[str] = []
    images: list = []  # Image parts append to this list in input order.
    for i, item in enumerate(value):
        path = f"input[{i}]"
        if not isinstance(item, dict):
            raise ApiError("Each input item must be an object.", path)
        kind = item.get("type", "message")
        if kind == "message":
            texts.append(_parse_message(item, path, images, policy))
        elif kind in TOOL_ITEMS:
            texts.append(_render_tool_item(item, kind))
        else:
            raise ApiError(f"Unsupported input item type: {kind}", f"{path}.type")
    if len(images) > policy.max_images:
        raise ApiError(f"A request can include at most {policy.max_images} images.", "input")
    return Context("\n\n".join(t for t in texts if t), tuple(images))


def _parse_message(item: dict, path: str, images: list, policy: ImagePolicy) -> str:
    """Render each message with a role prefix except for user messages."""
    role = item.get("role")
    if role not in ROLES:
        raise ApiError(f"role must be one of {', '.join(ROLES)}.", f"{path}.role")
    content = item.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = [_parse_part(part, f"{path}.content[{j}]", role, images, policy) for j, part in enumerate(content)]
        text = "\n".join(p for p in parts if p)
    else:
        raise ApiError("content must be a string or an array of parts.", f"{path}.content")
    return text if role == "user" else f"[{role}] {text}"


def _parse_part(part: Any, path: str, role: str, images: list, policy: ImagePolicy) -> str:
    """Return text for a part and collect images separately."""
    if not isinstance(part, dict):
        raise ApiError("Each content part must be an object.", path)
    kind = part.get("type")
    if kind in ("input_text", "output_text"):
        return _require(part, "text", str, f"{path}.text")
    if kind == "refusal":
        return _require(part, "refusal", str, f"{path}.refusal")
    if role in TEXT_ONLY_ROLES:
        raise ApiError(f"{role} messages accept text parts only.", f"{path}.type")
    if kind == "input_json":
        return json.dumps(_require(part, "data", (dict, list), f"{path}.data"), ensure_ascii=False)
    if kind == "input_image":
        if len(images) >= policy.max_images:
            raise ApiError(f"A request can include at most {policy.max_images} images.", "input")
        url = _require(part, "image_url", str, f"{path}.image_url")
        detail = part.get("detail") or "auto"
        if detail not in DETAILS:
            raise ApiError(f"detail must be one of {', '.join(DETAILS)}.", f"{path}.detail")
        try:
            images.append(load_image(url, detail, policy))
        except ImageError as error:
            raise ApiError(str(error), f"{path}.image_url") from error
        return ""
    raise ApiError(f"Unsupported content part type: {kind}", f"{path}.type")


def _render_tool_item(item: dict, kind: str) -> str:
    if kind.endswith("_output"):
        output = item.get("output")
        text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
        return f"[tool output {item.get('call_id', '')}] {text}"
    payload = item.get("arguments", item.get("input", ""))
    return f"[tool call {item.get('name', '')} {item.get('call_id', '')}] {payload}"


# Question definitions


def parse_question(raw: Any, path: str) -> Question:
    """Validate a question and render its options for inference or training."""
    if not isinstance(raw, dict):
        raise ApiError("Each question must be an object.", path)
    kind = raw.get("type")
    if kind not in QUESTION_TYPES:
        raise ApiError(f"type must be one of {', '.join(QUESTION_TYPES)}.", f"{path}.type")
    name = raw.get("name")
    if name is not None and not isinstance(name, str):
        raise ApiError("name must be a string.", f"{path}.name")
    instructions = _parse_instructions(raw.get("instructions"), f"{path}.instructions")
    if kind == "predicate":
        return Question("predicate", instructions)
    if kind == "choice":
        return Question("choice", instructions, _choice_options(raw, f"{path}.choices"))
    if kind == "integer":
        return Question(
            "integer", instructions, minimum=_bound(raw, "minimum", path), maximum=_bound(raw, "maximum", path)
        )
    return Question("score", instructions, _level_options(raw, f"{path}.levels"))


def _bound(raw: dict, key: str, path: str) -> int | None:
    value = raw.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ApiError(f"{key} must be an integer.", f"{path}.{key}")
    if abs(value) > INTEGER_LIMIT:
        raise ApiError(f"{key} must be between {-INTEGER_LIMIT} and {INTEGER_LIMIT}.", f"{path}.{key}")
    if (
        key == "maximum"
        and raw.get("minimum") is not None
        and isinstance(raw["minimum"], int)
        and value < raw["minimum"]
    ):
        raise ApiError("maximum must be greater than or equal to minimum.", f"{path}.maximum")
    return value


def _parse_instructions(value: Any, path: str) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or not value:
        raise ApiError("instructions must be a string or a non-empty array of parts.", path)
    texts = []
    for j, part in enumerate(value):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "input_text":
            texts.append(_require(part, "text", str, f"{path}[{j}].text"))
        elif kind == "input_json":
            texts.append(json.dumps(_require(part, "data", (dict, list), f"{path}[{j}].data"), ensure_ascii=False))
        elif kind == "input_image":
            raise ApiError(
                "Images inside question instructions are not supported. Put images in input.", f"{path}[{j}]"
            )
        else:
            raise ApiError(f"Unsupported instruction part type: {kind}", f"{path}[{j}].type")
    return "\n".join(texts)


def _choice_options(raw: dict, path: str) -> tuple[str, ...]:
    choices = _require(raw, "choices", list, path)
    _check_count(choices, CHOICES_RANGE, path)
    seen, options = set(), []
    for j, choice in enumerate(choices):
        value = _require(choice, "value", (str, bool), f"{path}[{j}].value")
        key = (type(value), value)  # Boolean true and the string "true" are distinct.
        if key in seen:
            raise ApiError("Choice values must be unique.", f"{path}[{j}].value")
        seen.add(key)
        text = ("true" if value else "false") if isinstance(value, bool) else value
        options.append(_with_description(text, choice, f"{path}[{j}]"))
    return tuple(options)


def _level_options(raw: dict, path: str) -> tuple[str, ...]:
    levels = _require(raw, "levels", list, path)
    _check_count(levels, LEVELS_RANGE, path)
    return tuple(
        _with_description(_require(level, "label", str, f"{path}[{j}].label"), level, f"{path}[{j}]")
        for j, level in enumerate(levels)
    )


def _with_description(text: str, item: dict, path: str) -> str:
    """Append the optional description to the option text."""
    description = item.get("description")
    if description is None:
        return text
    if not isinstance(description, str):
        raise ApiError("description must be a string.", f"{path}.description")
    return f"{text}: {description}"


def _check_count(items: list, bounds: tuple[int, int], path: str) -> None:
    low, high = bounds
    if not low <= len(items) <= high:
        raise ApiError(f"Provide between {low} and {high} items.", path)


def _require(obj: Any, key: str, kinds: type | tuple[type, ...], path: str):
    if not isinstance(obj, dict) or key not in obj:
        raise ApiError(f"Missing required parameter: {path}", path)
    if not isinstance(obj[key], kinds):
        raise ApiError(f"Invalid type for {path}.", path)
    return obj[key]


# Response construction


def build_response(
    request: ParsedRequest, results: list[list[float] | Reading], input_tokens: int, cached_tokens: int = 0
) -> dict:
    # Only integer extraction generates output tokens.
    output_tokens = sum(r.tokens for r in results if isinstance(r, Reading))
    return {
        "model": request.model,
        "answers": [_answer(d, r) for d, r in zip(request.definitions, results, strict=True)],
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 0},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens,
        },
    }


def _answer(definition: dict, probs: list[float] | Reading) -> dict:
    name, kind = definition.get("name"), definition["type"]
    if isinstance(probs, Reading):
        return {"type": "integer", "name": name, "value": probs.value, "confidence": probs.confidence}
    if kind == "predicate":
        return {"type": "predicate", "name": name, "probability": probs[0]}
    best = max(range(len(probs)), key=probs.__getitem__)
    if kind == "choice":
        values = [c["value"] for c in definition["choices"]]
        return {
            "type": "choice",
            "name": name,
            "choice": values[best],
            "confidence": probs[best],
            "probabilities": [{"value": v, "probability": p} for v, p in zip(values, probs)],
        }
    labels = [level["label"] for level in definition["levels"]]
    return {
        "type": "score",
        "name": name,
        "confidence": probs[best],
        "score": sum(i * p for i, p in enumerate(probs)),  # Expected zero-based level index.
        "probabilities": [
            {"value": i, "label": label, "probability": p} for i, (label, p) in enumerate(zip(labels, probs))
        ],
    }
