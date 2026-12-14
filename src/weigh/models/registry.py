"""Select models without implicitly loading files from the working directory."""

import os
from pathlib import Path

PRESETS = Path(__file__).resolve().parent / "presets"
DEFAULT_MODEL_DIR = PRESETS / "weigh-2b-base"
BUILTINS = {p.parent.name: p.parent for p in PRESETS.glob("*/weigh.json")}


def user_models_dir() -> Path:
    return Path.home() / ".weigh" / "models"


def validate_name(name: str, directory: Path) -> None:
    if not isinstance(name, str) or not name.strip() or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"Invalid model name {name!r}")
    if name in BUILTINS and directory.resolve() != BUILTINS[name]:
        raise ValueError(f"{name} is reserved for a built-in preset. Rename the custom model.")


def resolve_model_dir(directory: Path | None = None, *, name: str | None = None) -> Path:
    """Explicit arguments override both environment variables as a group."""
    if directory is None and name is None:
        name = os.getenv("WEIGH_MODEL") or None
        if value := os.getenv("WEIGH_MODEL_DIR"):
            directory = Path(value)
        if name and directory:
            raise ValueError("Set only one of WEIGH_MODEL and WEIGH_MODEL_DIR")
    if directory is not None:
        if name is not None:
            raise ValueError("Specify either a model name or a directory")
        return Path(directory).expanduser()
    if name is None:
        return DEFAULT_MODEL_DIR
    if name in BUILTINS:
        return BUILTINS[name]
    path = user_models_dir() / name
    validate_name(name, path)
    if not (path / "weigh.json").is_file():
        raise FileNotFoundError(f"Unknown model {name!r}. Expected {path / 'weigh.json'}")
    return path


def require_writable_model(directory: Path) -> None:
    for path in (directory, directory / "weigh.json"):
        if path.resolve().is_relative_to(PRESETS):
            raise ValueError("Built-in presets are read-only. Use a local model directory instead.")
