"""Check model specifications, calibration and directory selection."""

import math

import pytest

from weigh.models.registry import DEFAULT_MODEL_DIR, resolve_model_dir
from weigh.models.spec import Calibration, ModelSpec


def test_calibration_apply_predicate_choice_and_score():
    cal = Calibration(predicate_a=0.5, predicate_b=0.2, choice_temperature=2.0, score_temperature=1.0)

    p = cal.apply("predicate", [2.0, 1.0])
    expected_yes = 1 / (1 + math.exp(-(0.5 * 1.0 + 0.2)))
    assert math.isclose(p[0], expected_yes)
    assert math.isclose(sum(p), 1.0)

    c = cal.apply("choice", [2.0, 0.0])
    assert math.isclose(c[0], math.exp(1.0) / (math.exp(1.0) + 1.0))
    assert math.isclose(sum(c), 1.0)

    s = cal.apply("score", [1.0, 1.0, 1.0])
    assert all(math.isclose(x, 1 / 3) for x in s)


def test_resolve_model_dir_ignores_cwd_and_missing_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WEIGH_MODEL", raising=False)
    monkeypatch.delenv("WEIGH_MODEL_DIR", raising=False)
    cwd_model = tmp_path / "models" / "weigh-2b-base"
    cwd_model.mkdir(parents=True)
    (cwd_model / "weigh.json").write_text("{}", encoding="utf-8")
    assert resolve_model_dir() == DEFAULT_MODEL_DIR

    with pytest.raises(FileNotFoundError, match="weigh.json not found"):
        ModelSpec.load(tmp_path / "nonexistent")


@pytest.mark.parametrize("name", ["weigh-2b-base", "weigh-4b-base"])
def test_bundled_presets_are_neutral_and_read_only(tmp_path, monkeypatch, name):
    from weigh.training.calibrate import calibrate
    from weigh.training.train import prepare_output_dir

    monkeypatch.chdir(tmp_path)
    path = resolve_model_dir(name=name)
    model = ModelSpec.load(path)
    assert model.name == name
    assert model.calibration == Calibration(1, 0, 1, 1)
    assert model.adapter is None
    with pytest.raises(ValueError, match="read-only"):
        calibrate(path, [])
    with pytest.raises(ValueError, match="read-only"):
        prepare_output_dir(model.directory, model.directory)
