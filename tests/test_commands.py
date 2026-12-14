"""CLI tests without model downloads or real network requests."""

import json
import sys
from types import SimpleNamespace

import pytest

from weigh.cli import main
from weigh.models.spec import Calibration, ModelSpec
from weigh.models.storage import staged_file


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("WEIGH_API_KEY", "WEIGH_MODEL", "WEIGH_MODEL_DIR"):
        monkeypatch.delenv(key, raising=False)


def test_model_commands(capsys, tmp_path, monkeypatch):
    main(["models", "init", "demo", "--base", "weigh-4b-base", "--json"])
    assert json.loads(capsys.readouterr().out)["name"] == "demo"
    main(["models", "list", "--json"])
    assert [m["name"] for m in json.loads(capsys.readouterr().out)] == ["weigh-2b-base", "weigh-4b-base", "demo"]
    main(["models", "show", "demo", "--json"])
    assert "4B" in json.loads(capsys.readouterr().out)["base_model"]
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", SimpleNamespace(get_model_path=lambda _: tmp_path))
    main(["models", "download", "demo", "--json"])
    assert json.loads(capsys.readouterr().out)["cache"] == str(tmp_path)
    with pytest.raises(SystemExit, match="1"):
        main(["models", "init", "demo"])
    assert "already exists" in capsys.readouterr().err
    assert "4B" in ModelSpec.load(tmp_path / ".weigh/models/demo").base_model


def test_version_and_errors(capsys):
    main(["version", "--json"])
    assert "python" in json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit, match="1"):
        main(["decide", "question"])
    assert "--text" in capsys.readouterr().err
    with pytest.raises(ValueError):
        main(["--debug", "decide", "question"])


def test_direct_and_server_decisions(capsys, monkeypatch):
    import httpx

    class Engine:
        def __init__(self, spec):
            self.spec = spec

        def decide(self, context, questions):
            assert context.text == "sample"
            return [[0.75, 0.25]], 1, 0

    monkeypatch.setitem(sys.modules, "weigh.inference.engine", SimpleNamespace(DecisionEngine=Engine))
    args = ["decide", "OK?", "--text", "sample", "--json"]
    main(args)
    answer = json.loads(capsys.readouterr().out)
    assert answer["probability"] == 0.75

    def handler(request):
        assert request.headers["authorization"] == "Bearer example"
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "custom"}]})
        assert request.url.path == "/v1/decisions"
        assert json.loads(request.content)["model"] == "custom"
        return httpx.Response(200, json={"answers": [answer]})

    monkeypatch.setenv("WEIGH_API_KEY", "example")
    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    main([*args, "--base-url", "http://testserver/v1"])
    assert json.loads(capsys.readouterr().out) == answer


def test_extreme_logits_and_invalid_temperature(tmp_path):
    assert Calibration(1, 0, 1, 1).apply("predicate", [-10000, 10000]) == [0, 1]
    main(["models", "init", "sample"])
    path = tmp_path / ".weigh/models/sample/weigh.json"
    cfg = json.loads(path.read_text())
    cfg["calibration"]["choice"]["temperature"] = 0
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="positive"):
        ModelSpec.load(path.parent)


def test_interrupted_save_keeps_original(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"original")
    with pytest.raises(RuntimeError), staged_file(path) as stage:
        stage.write_bytes(b"partial")
        raise RuntimeError("interrupted")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_doctor_is_offline(monkeypatch, capsys):
    from weigh import diagnostics

    metal = SimpleNamespace(is_available=lambda: True)
    core = SimpleNamespace(metal=metal)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setattr(diagnostics, "cached", lambda _: False)
    monkeypatch.setenv("WEIGH_PORT", "49151")
    main(["doctor", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["selected"] == "weigh-2b-base"
    assert not any(data["cached_weights"].values())
    assert data["port"] == 49151


@pytest.mark.parametrize(
    ("command", "description"),
    [
        ("decide", "inclusive bounds"),
        ("serve", "Listen port"),
        ("models init", "Built-in preset"),
        ("train", "training JSONL"),
        ("calibrate", "calibration JSONL"),
        ("evaluate", "evaluation JSONL"),
    ],
)
def test_help_without_inference(command, description, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    with pytest.raises(SystemExit) as exit_info:
        main([*command.split(), "--help"])
    assert exit_info.value.code == 0
    output = " ".join(capsys.readouterr().out.split())
    assert description in output
    assert output.isascii()


def test_doctor_reports_missing_metal(monkeypatch, capsys):
    from weigh import diagnostics

    monkeypatch.setitem(sys.modules, "mlx.core", None)
    monkeypatch.setattr(diagnostics, "cached", lambda _: False)
    with pytest.raises(SystemExit) as error:
        main(["doctor", "--json"])
    assert error.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["metal"] and not report["ready"]
    assert any("Metal unavailable" in message for message in report["errors"])
