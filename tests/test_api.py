"""Verify the API contract with a recording engine and no model downloads."""

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from weigh.models.registry import DEFAULT_MODEL_DIR
from weigh.models.spec import ModelSpec
from weigh.server import create_app
from weigh.types import Context, Question, Reading


class FakeEngine:
    """Record inputs and produce deterministic predictions by option count."""

    def __init__(self):
        self.spec = ModelSpec.load(DEFAULT_MODEL_DIR)
        self.calls: list[tuple[Context, list[Question]]] = []

    def decide(self, context, questions):
        self.calls.append((context, questions))
        probabilities = []
        for q in questions:
            if q.kind == "integer":  # Return the maximum when supplied, otherwise 42.
                probabilities.append(Reading(q.maximum if q.maximum is not None else 42, 0.9, 2))
                continue
            n = 2 if q.kind == "predicate" else len(q.options)
            weights = list(range(1, n + 1))  # Give later options higher probabilities.
            probabilities.append([w / sum(weights) for w in weights])
        return probabilities, 123, 0


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine, aliases=("gpt-6-luna",), api_key="")) as c:
        yield c


def post(client, **body):
    return client.post("/v1/decisions", json={"model": "weigh-2b-base", "input": "text", **body})


def png_data_url(width=64, height=32) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


# Response shape and invariants


def test_answers_follow_the_openai_shape(client):
    response = post(
        client,
        questions=[
            {"type": "predicate", "name": "damaged", "instructions": "Is it damaged?"},
            {
                "type": "choice",
                "name": "queue",
                "instructions": "Which team?",
                "choices": [{"value": "billing", "description": "Refunds"}, {"value": "shipping"}],
            },
            {
                "type": "score",
                "name": "urgency",
                "instructions": "How urgent?",
                "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high"}],
            },
        ],
    )
    assert response.status_code == 200
    body = response.json()
    predicate, choice, score = body["answers"]

    assert predicate == {"type": "predicate", "name": "damaged", "probability": pytest.approx(1 / 3)}
    assert choice["choice"] == "shipping" and choice["confidence"] == pytest.approx(2 / 3)
    assert [p["value"] for p in choice["probabilities"]] == ["billing", "shipping"]
    assert [p["label"] for p in score["probabilities"]] == ["low", "medium", "high"]
    assert score["score"] == pytest.approx(sum(i * p["probability"] for i, p in enumerate(score["probabilities"])))
    assert body["usage"] == {
        "input_tokens": 123,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 123,
    }


def test_probabilities_sum_to_one(client):
    body = post(
        client, questions=[{"type": "choice", "instructions": "x", "choices": [{"value": str(i)} for i in range(7)]}]
    ).json()
    assert sum(p["probability"] for p in body["answers"][0]["probabilities"]) == pytest.approx(1.0)


def test_boolean_choice_values_stay_boolean_and_distinct_from_strings(client):
    body = post(
        client, questions=[{"type": "choice", "instructions": "x", "choices": [{"value": "true"}, {"value": True}]}]
    ).json()
    assert [p["value"] for p in body["answers"][0]["probabilities"]] == ["true", True]
    assert body["answers"][0]["choice"] is True


def test_unnamed_question_answers_with_null_name(client):
    assert post(client, questions=[{"type": "predicate", "instructions": "x"}]).json()["answers"][0]["name"] is None


def test_alias_model_name_is_accepted_and_echoed(client):
    response = client.post(
        "/v1/decisions",
        json={"model": "gpt-6-luna", "input": "t", "questions": [{"type": "predicate", "instructions": "x"}]},
    )
    assert response.status_code == 200 and response.json()["model"] == "gpt-6-luna"


# Input conversion


def test_messages_become_shared_text_and_images(client, engine):
    post(
        client,
        input=[
            {"role": "developer", "content": "Answer strictly."},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Receipt:"},
                    {"type": "input_image", "image_url": png_data_url(), "detail": "high"},
                    {"type": "input_json", "data": {"total": 1200}},
                ],
            },
        ],
        questions=[{"type": "predicate", "instructions": "x"}],
    )
    context, _ = engine.calls[-1]
    assert context.text == '[developer] Answer strictly.\n\nReceipt:\n{"total": 1200}'
    assert len(context.images) == 1 and context.images[0].size == (96, 48)  # High detail scales by 1.5.


def test_large_images_are_shrunk_to_the_detail_budget(client, engine):
    post(
        client,
        input=[
            {
                "role": "user",
                "content": [{"type": "input_image", "image_url": png_data_url(2000, 1000), "detail": "low"}],
            }
        ],
        questions=[{"type": "predicate", "instructions": "x"}],
    )
    image = engine.calls[-1][0].images[0]
    assert image.width * image.height <= engine.spec.images.max_pixels["low"]


def test_choice_descriptions_and_score_levels_become_options(client, engine):
    post(
        client,
        questions=[
            {
                "type": "choice",
                "instructions": "x",
                "choices": [{"value": "a", "description": "first"}, {"value": False}],
            },
            {
                "type": "score",
                "instructions": "y",
                "levels": [{"label": "low", "description": "calm"}, {"label": "high"}],
            },
        ],
    )
    choice, score = engine.calls[-1][1]
    assert choice.options == ("a: first", "false")
    assert score.options == ("low: calm", "high")


# Errors


@pytest.mark.parametrize(
    "questions, param",
    [
        ([], "questions"),
        ([{"type": "choice", "instructions": "x", "choices": [{"value": "a"}]}], "questions[0].choices"),
        (
            [{"type": "choice", "instructions": "x", "choices": [{"value": "a"}, {"value": "a"}]}],
            "questions[0].choices[1].value",
        ),
        (
            [{"type": "score", "instructions": "x", "levels": [{"label": str(i)} for i in range(11)]}],
            "questions[0].levels",
        ),
        ([{"type": "ranking", "instructions": "x"}], "questions[0].type"),
        ([{"type": "predicate"}], "questions[0].instructions"),
    ],
)
def test_invalid_questions_are_rejected_with_param(client, questions, param):
    response = post(client, questions=questions)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_unknown_model_is_404(client):
    response = client.post(
        "/v1/decisions", json={"model": "nope", "input": "t", "questions": [{"type": "predicate", "instructions": "x"}]}
    )
    assert response.status_code == 404 and response.json()["error"]["code"] == "model_not_found"


def test_unknown_top_level_argument_is_rejected(client):
    response = post(client, questions=[{"type": "predicate", "instructions": "x"}], temperature=0)
    assert response.status_code == 400 and response.json()["error"]["param"] == "temperature"


def test_unsupported_image_url_is_rejected(client):
    response = post(
        client,
        input=[{"role": "user", "content": [{"type": "input_image", "image_url": "file:///etc/hosts"}]}],
        questions=[{"type": "predicate", "instructions": "x"}],
    )
    assert response.status_code == 400 and response.json()["error"]["param"] == "input[0].content[0].image_url"


def test_invalid_json_is_rejected(client):
    response = client.post("/v1/decisions", content=b"{", headers={"content-type": "application/json"})
    assert response.status_code == 400


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok", "model": "weigh-2b-base"}
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == ["weigh-2b-base", "gpt-6-luna"]


# Bounded integer extraction


def test_integer_answers_carry_value_confidence_and_output_tokens(client, engine):
    response = post(
        client,
        questions=[
            {"type": "integer", "name": "total", "instructions": "合計金額は？"},
            {"type": "integer", "name": "count", "instructions": "How many?", "minimum": 0, "maximum": 9},
            {"type": "predicate", "instructions": "Is it damaged?"},
        ],
    ).json()
    assert response["answers"][:2] == [
        {"type": "integer", "name": "total", "value": 42, "confidence": 0.9},
        {"type": "integer", "name": "count", "value": 9, "confidence": 0.9},
    ]
    assert response["usage"]["output_tokens"] == 4
    assert response["usage"]["total_tokens"] == 123 + 4
    assert engine.calls[0][1][1] == Question("integer", "How many?", minimum=0, maximum=9)


@pytest.mark.parametrize(
    "bounds, param",
    [
        ({"minimum": 1.5}, "questions[0].minimum"),
        ({"maximum": True}, "questions[0].maximum"),
        ({"minimum": "1"}, "questions[0].minimum"),
        ({"minimum": 5, "maximum": 4}, "questions[0].maximum"),
        ({"maximum": 10**18}, "questions[0].maximum"),
    ],
)
def test_integer_bounds_are_validated(client, bounds, param):
    response = post(client, questions=[{"type": "integer", "instructions": "How many?", **bounds}])
    assert response.status_code == 400
    assert response.json()["error"]["param"] == param


def test_reused_prefix_tokens_are_reported_as_cached():
    class CachingEngine(FakeEngine):  # Reuse 100 prefix tokens after the first call.
        def decide(self, context, questions):
            results, tokens, _ = super().decide(context, questions)
            return results, tokens, 100 if len(self.calls) > 1 else 0

    with TestClient(create_app(CachingEngine(), api_key="")) as c:
        question = {"type": "predicate", "instructions": "Is it damaged?"}
        first, second = (post(c, questions=[question]).json()["usage"] for _ in range(2))
    assert first["input_tokens_details"]["cached_tokens"] == 0
    assert second["input_tokens_details"]["cached_tokens"] == 100 and second["input_tokens"] == 123


def test_official_sdk_strict_validation(client):
    import httpx
    import openai

    def local(request):
        result = client.request(request.method, request.url.path, content=request.content)
        return httpx.Response(result.status_code, headers=result.headers, content=result.content)

    with openai.OpenAI(
        base_url="http://testserver/v1",
        api_key="unused",
        http_client=httpx.Client(transport=httpx.MockTransport(local)),
        _strict_response_validation=True,
        max_retries=0,
    ) as sdk:
        model = sdk.models.list().data[0]
        assert model.id == "weigh-2b-base" and model.created > 0
        decision = sdk.decisions.create(
            model=model.id,
            input="sample",
            questions=[
                {"type": "predicate", "instructions": "Is this a sample?"},
                {"type": "choice", "instructions": "Which?", "choices": [{"value": True}, {"value": "true"}]},
                {"type": "score", "instructions": "Rate this", "levels": [{"label": "low"}, {"label": "high"}]},
            ],
        )
        assert [a.type for a in decision.answers] == ["predicate", "choice", "score"]
        assert decision.answers[1].choice == "true"
        assert decision.usage.total_tokens == 123
        with pytest.raises(openai.NotFoundError):
            sdk.decisions.create(model="unknown", input="x", questions=[{"type": "predicate", "instructions": "ok?"}])


def test_key_applies_to_all_endpoints(engine):
    with TestClient(create_app(engine=engine, api_key="test-key")) as app:
        for path in ("/health", "/v1/models", "/docs", "/openapi.json"):
            assert app.get(path).status_code == 401
            assert app.get(path, headers={"Authorization": "Bearer test-key"}).status_code == 200
        r = app.post("/v1/decisions", json={}, headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
        assert not engine.calls


def test_remote_bind_requires_both():
    from weigh.server import validate_bind

    for local in ["localhost", "127.0.0.1", "::1"]:
        validate_bind(local, False, None)
    for allow, key in [(False, None), (False, "key"), (True, None)]:
        with pytest.raises(ValueError):
            validate_bind("0.0.0.0", allow, key)
    validate_bind("::", True, "key")


def test_request_limits(client, monkeypatch):
    from weigh import server

    monkeypatch.setattr(server, "MAX_BODY_BYTES", 4)
    assert client.post("/v1/decisions", content=iter([b"123", b"45"])).status_code == 413
    assert client.post("/v1/decisions", content=b"{").status_code == 400
    assert client.get("/unknown").json()["error"]["type"] == "invalid_request_error"


def test_overload_and_recovery(engine, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from weigh import server

    monkeypatch.setattr(server, "MAX_IN_FLIGHT", 1)
    started, release = Event(), Event()
    original = engine.decide

    def wait(*args):
        started.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(engine, "decide", wait)
    questions = [{"type": "predicate", "instructions": "ok?"}]
    with TestClient(create_app(engine=engine, api_key="")) as app, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(post, app, questions=questions)
        try:
            assert started.wait(5)
            assert post(app, questions=questions).status_code == 429
            assert app.get("/health").status_code == 200
        finally:
            release.set()
        assert pending.result().status_code == 200
        assert post(app, questions=questions).status_code == 200


def test_failure_does_not_log_input(engine, client, monkeypatch, caplog):
    def fail(*_):
        raise RuntimeError("private-text")

    monkeypatch.setattr(engine, "decide", fail)
    result = post(client, input="private-text", questions=[{"type": "predicate", "instructions": "ok?"}])
    assert result.status_code == 500
    assert "private-text" not in result.text + caplog.text


@pytest.mark.parametrize(
    ("script", "kinds"),
    [
        ("quickstart", ["predicate"]),
        ("classify_image", ["choice"]),
        ("extract_integer", ["integer"]),
        ("batch_questions", ["predicate", "predicate", "choice", "score", "integer"]),
    ],
)
def test_example_requests(script, kinds, client, engine, monkeypatch):
    """Run the actual example scripts against the local API with no network or weights."""
    import runpy
    from functools import partial
    from pathlib import Path

    import httpx

    openai = pytest.importorskip("openai")
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.setenv("WEIGH_MODEL", "weigh-2b-base")
    monkeypatch.setenv("WEIGH_BASE_URL", "http://testserver/v1")

    def local_request(request):
        assert request.url.path == "/v1/decisions"
        result = client.post(request.url.path, content=request.content, headers={"content-type": "application/json"})
        return httpx.Response(result.status_code, content=result.content, headers=result.headers)

    with httpx.Client(transport=httpx.MockTransport(local_request)) as local:
        monkeypatch.setattr(httpx, "post", local.post)
        monkeypatch.setattr(openai, "OpenAI", partial(openai.OpenAI, http_client=local))
        runpy.run_path(str(examples / f"{script}.py"), run_name="__main__")
    ((context, questions),) = engine.calls
    assert [q.kind for q in questions] == kinds
    assert len(context.images) == (0 if script == "quickstart" else 1)
