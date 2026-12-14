"""Local model metadata and cache operations. Never construct an inference engine here."""

import json
from dataclasses import asdict
from pathlib import Path

from .registry import BUILTINS, resolve_model_dir, user_models_dir, validate_name
from .spec import ModelSpec
from .storage import write_config


def describe(directory: Path, source: str) -> dict:
    spec = ModelSpec.load(directory)
    return {
        "name": spec.name,
        "source": source,
        "base_model": spec.base_model,
        "directory": str(directory),
        "adapter": str(spec.adapter) if spec.adapter else None,
        "calibration": asdict(spec.calibration),
        "max_images": spec.images.max_images,
    }


def inventory() -> list[dict]:
    result = [describe(path, "built-in") for _, path in sorted(BUILTINS.items())]
    for source, root in (("user", user_models_dir()), ("project", Path.cwd() / "models")):
        for config in sorted(root.glob("*/weigh.json")):
            try:
                result.append(describe(config.parent, source))
            except (OSError, ValueError) as exc:
                result.append({"name": config.parent.name, "source": source, "error": str(exc)})
    return result


def initialize(name: str, base: str) -> Path:
    if base not in BUILTINS:
        raise ValueError("Select a built-in preset with --base")
    target = user_models_dir() / name
    validate_name(name, target)
    config = json.loads((BUILTINS[base] / "weigh.json").read_text())
    config["name"] = name
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise ValueError(f"Model directory already exists: {target}. Choose another name.") from None
    try:
        write_config(target / "weigh.json", config)
    except OSError:
        if not any(target.iterdir()):
            target.rmdir()
        raise
    return target


def cached(repo: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    if Path(repo).is_dir():
        return any(Path(repo).glob("*.safetensors"))
    config = try_to_load_from_cache(repo, "config.json")
    if not isinstance(config, str):
        return False
    root = Path(config).parent
    index = root / "model.safetensors.index.json"
    if index.is_file():
        files = set(json.loads(index.read_text())["weight_map"].values())
        return bool(files) and all((root / f).is_file() for f in files)
    return (root / "model.safetensors").is_file()


def manage(args) -> None:
    if args.action == "list":
        rows = inventory()
        if args.json:
            print(json.dumps(rows))
        else:
            print(f"{'NAME':24} {'SOURCE':12} BASE MODEL")
            for row in rows:
                print(f"{row['name']:24} {row['source']:12} {row.get('base_model') or row.get('error')}")
        return
    if args.action == "init":
        path = initialize(args.name, args.base)
        result = {"name": args.name, "directory": str(path)}
    else:
        path = resolve_model_dir(name=args.name)
        result = describe(path, "built-in" if args.name in BUILTINS else "user")
        if args.action == "download":
            from mlx_vlm.utils import get_model_path

            result = {"name": args.name, "cache": str(get_model_path(result["base_model"]))}
    if args.json:
        print(json.dumps(result))
    else:
        for key, value in result.items():
            print(f"{key:14} {value}")
