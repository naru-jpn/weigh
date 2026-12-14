"""Read model settings from weigh.json."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .registry import resolve_model_dir, validate_name


def sigmoid(value: float) -> float:
    exp = math.exp(-abs(value))
    return 1 / (1 + exp) if value >= 0 else exp / (1 + exp)


@dataclass(frozen=True)
class Calibration:
    """Apply a logistic transform to predicate logit differences and temperature scaling to other options."""

    predicate_a: float
    predicate_b: float
    choice_temperature: float
    score_temperature: float

    def apply(self, kind: str, logits: list[float]) -> list[float]:
        """Convert raw option logits into calibrated probabilities."""
        if kind == "predicate":
            p_yes = sigmoid(self.predicate_a * (logits[0] - logits[1]) + self.predicate_b)
            return [p_yes, 1 - p_yes]
        temperature = self.choice_temperature if kind == "choice" else self.score_temperature
        top = max(logits)
        weights = [math.exp((z - top) / temperature) for z in logits]
        total = sum(weights)
        return [w / total for w in weights]


@dataclass(frozen=True)
class ImagePolicy:
    """Pixel budgets by detail level and the high-detail enlargement factor."""

    max_images: int
    max_pixels: dict[str, int]
    high_upscale: float


@dataclass(frozen=True)
class ModelSpec:
    name: str
    directory: Path
    base_model: str
    adapter: Path | None
    lora_rank: int
    lora_scale: float
    calibration: Calibration
    images: ImagePolicy

    @classmethod
    def load(cls, directory: Path | None = None) -> "ModelSpec":
        directory = resolve_model_dir(directory)
        config_path = directory / "weigh.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"weigh.json not found in {directory}. Specify a valid model directory via --model-dir or WEIGH_MODEL_DIR."
            )
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            return cls.from_config(raw, directory)
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid configuration at {config_path}: {exc}") from exc

    @classmethod
    def from_config(cls, raw: dict, directory: Path) -> "ModelSpec":
        validate_name(raw["name"], directory)
        cal, img = raw["calibration"], raw["images"]
        if not isinstance(raw["base_model"], str) or not raw["base_model"].strip():
            raise ValueError("base_model must be a nonempty string")
        adapter = raw.get("adapter")
        if adapter is not None and (
            not isinstance(adapter, str) or not adapter or Path(adapter).name != adapter or adapter == ".."
        ):
            raise ValueError("adapter must be a file name")

        def number(value, *, positive=True, integer=False):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or (integer and type(value) != int)
                or (positive and value <= 0)
            ):
                raise ValueError(
                    "Check numeric settings. Temperatures, dimensions and LoRA settings must be positive and finite."
                )
            return value

        return cls(
            name=raw["name"],
            directory=directory,
            base_model=raw["base_model"],
            adapter=directory / raw["adapter"] if raw.get("adapter") else None,
            lora_rank=number(raw["lora"]["rank"], integer=True),
            lora_scale=number(raw["lora"]["scale"]),
            calibration=Calibration(
                predicate_a=number(cal["predicate"]["a"], positive=False),
                predicate_b=number(cal["predicate"]["b"], positive=False),
                choice_temperature=number(cal["choice"]["temperature"]),
                score_temperature=number(cal["score"]["temperature"]),
            ),
            images=ImagePolicy(
                max_images=number(img["max_images"], integer=True),
                max_pixels={k: number(img["max_pixels"][k], integer=True) for k in ("low", "auto", "high", "original")},
                high_upscale=number(img["high_upscale"]),
            ),
        )
