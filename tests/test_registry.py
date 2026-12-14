"""Selection rules for local files, presets and named user models."""

import json
from pathlib import Path

import pytest

from weigh.cli import build_parser
from weigh.models.registry import BUILTINS, DEFAULT_MODEL_DIR, resolve_model_dir, user_models_dir
from weigh.models.spec import ModelSpec
from weigh.training.train import prepare_output_dir


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WEIGH_MODEL", raising=False)
    monkeypatch.delenv("WEIGH_MODEL_DIR", raising=False)


def custom(directory, name):
    directory.mkdir(parents=True)
    config = json.loads((DEFAULT_MODEL_DIR / "weigh.json").read_text())
    config["name"] = name
    config["calibration"]["choice"]["temperature"] = 1.5
    (directory / "weigh.json").write_text(json.dumps(config))
    return directory


def test_names_never_search_working_directory():
    custom(Path("models/example"), "example")
    with pytest.raises(FileNotFoundError):
        resolve_model_dir(name="example")
    home = custom(user_models_dir() / "example", "example")
    assert resolve_model_dir(name="example") == home
    assert ModelSpec.load(home).calibration.choice_temperature == 1.5
    assert ModelSpec.load(Path("models/example")).name == "example"


def test_environment_and_explicit_overrides(monkeypatch):
    local = custom(Path("local"), "demo")
    monkeypatch.setenv("WEIGH_MODEL", "weigh-4b-base")
    assert ModelSpec.load().name == "weigh-4b-base"
    assert ModelSpec.load(local).name == "demo"
    monkeypatch.setenv("WEIGH_MODEL_DIR", "local")
    with pytest.raises(ValueError, match="only one"):
        resolve_model_dir()
    assert resolve_model_dir(name="weigh-2b-base") == DEFAULT_MODEL_DIR
    assert resolve_model_dir(local) == local
    monkeypatch.delenv("WEIGH_MODEL")
    assert ModelSpec.load().name == "demo"


def test_reserved_names_and_read_only_configs(tmp_path):
    name = "weigh-2b-base"
    fake = custom(user_models_dir() / name, name)
    assert resolve_model_dir(name=name) == BUILTINS[name]
    with pytest.raises(ValueError, match="reserved"):
        ModelSpec.load(fake)
    with pytest.raises(ValueError, match="reserved"):
        prepare_output_dir(tmp_path / "custom", DEFAULT_MODEL_DIR, name)
    (tmp_path / "weigh.json").symlink_to(DEFAULT_MODEL_DIR / "weigh.json")
    with pytest.raises(ValueError, match="read-only"):
        prepare_output_dir(tmp_path, DEFAULT_MODEL_DIR)


@pytest.mark.parametrize("name", ["", ".", "..", "../outside", "/tmp/example", "a/b"])
def test_paths_are_not_model_names(name):
    with pytest.raises(ValueError):
        resolve_model_dir(name=name)


@pytest.mark.parametrize(
    "command,extra,flag",
    [
        ("serve", [], "--model-dir"),
        ("evaluate", ["--data", "test.jsonl"], "--model-dir"),
        ("calibrate", ["--data", "test.jsonl"], "--model-dir"),
        ("train", ["--data", "test.jsonl", "--out", "out"], "--base"),
    ],
)
def test_exclusive_model_flags(command, extra, flag):
    parser = build_parser()
    argv = [command, *extra, "--model", "example"]
    assert parser.parse_args(argv).model == "example"
    with pytest.raises(SystemExit):
        parser.parse_args([*argv, flag, "path"])
