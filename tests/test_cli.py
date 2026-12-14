"""Check command parsing and training output directory creation."""

import json
from pathlib import Path

from weigh.cli import build_parser
from weigh.training.train import prepare_output_dir, resolve_init_adapter


def _write_base_model(directory: Path, with_adapter: bool = True) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "name": "base-model",
        "base_model": "mlx-community/Qwen3.5-2B-4bit",
        "adapter": "adapter.safetensors" if with_adapter else None,
        "lora": {"rank": 16, "scale": 2.0},
        "calibration": {
            "predicate": {"a": 1.0, "b": 0.0},
            "choice": {"temperature": 1.0},
            "score": {"temperature": 1.0},
        },
        "images": {
            "max_images": 8,
            "max_pixels": {"low": 100, "auto": 200, "high": 300, "original": 400},
            "high_upscale": 1.5,
        },
    }
    (directory / "weigh.json").write_text(json.dumps(config), encoding="utf-8")
    if with_adapter:
        (directory / "adapter.safetensors").write_bytes(b"dummy")
    return directory


def test_serve_cli_arguments():
    parser = build_parser()
    args = parser.parse_args(
        ["serve", "--model-dir", "models/custom", "--host", "0.0.0.0", "--port", "9000", "--alias", "a", "--alias", "b"]
    )
    assert args.command == "serve"
    assert args.model_dir == Path("models/custom")
    assert args.host == "0.0.0.0" and args.port == 9000
    assert args.alias == ["a", "b"]


def test_train_calibrate_evaluate_cli_arguments():
    parser = build_parser()

    t = parser.parse_args(
        [
            "train",
            "--data",
            "a.jsonl",
            "b.jsonl",
            "--calib-data",
            "c.jsonl",
            "--out",
            "models/my-model",
            "--epochs",
            "2",
            "--scratch",
        ]
    )
    assert t.command == "train"
    assert t.data == [Path("a.jsonl"), Path("b.jsonl")]
    assert t.calib_data == [Path("c.jsonl")]
    assert t.out == Path("models/my-model")
    assert t.epochs == 2 and t.scratch is True

    c = parser.parse_args(
        ["calibrate", "--data", "c.jsonl", "--model-dir", "models/m", "--limit", "50", "--detail", "high"]
    )
    assert c.command == "calibrate" and c.data == [Path("c.jsonl")] and c.limit == 50 and c.detail == "high"

    e = parser.parse_args(["evaluate", "--data", "e.jsonl", "--model-dir", "models/m", "--detail", "none"])
    assert e.command == "evaluate" and e.data == [Path("e.jsonl")] and e.detail == "none"


def test_prepare_output_dir_auto_creates_weigh_json(tmp_path):
    base = _write_base_model(tmp_path / "base")
    out_dir, adapter_path, spec = prepare_output_dir(tmp_path / "my-model", base)
    assert out_dir == tmp_path / "my-model"
    assert adapter_path == tmp_path / "my-model" / "adapter.safetensors"
    assert spec.name == "my-model"
    assert spec.adapter == adapter_path

    # Support explicit adapter filenames and model ID overrides.
    out_dir2, adapter_path2, spec2 = prepare_output_dir(
        tmp_path / "custom" / "weights.safetensors", base, name="custom-v1"
    )
    assert out_dir2 == tmp_path / "custom"
    assert adapter_path2 == tmp_path / "custom" / "weights.safetensors"
    assert spec2.name == "custom-v1"
    assert spec2.adapter == adapter_path2


def test_resolve_init_adapter_defaults_to_base_and_respects_flags(tmp_path):
    base = _write_base_model(tmp_path / "base", with_adapter=True)
    custom = tmp_path / "other.safetensors"
    assert resolve_init_adapter(base, init=None, scratch=False) == base / "adapter.safetensors"
    assert resolve_init_adapter(base, init=custom, scratch=False) == custom
    assert resolve_init_adapter(base, init=custom, scratch=True) is None

    base_no_adapter = _write_base_model(tmp_path / "base_empty", with_adapter=False)
    assert resolve_init_adapter(base_no_adapter, init=None, scratch=False) is None
