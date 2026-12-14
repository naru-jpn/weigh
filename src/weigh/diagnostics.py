"""Offline environment checks and build information."""

import json
import os
import platform
import socket
import sys
from importlib.metadata import PackageNotFoundError, version

from . import __version__
from .models.manage import cached
from .models.registry import BUILTINS, resolve_model_dir
from .models.spec import ModelSpec


def versions():
    result = {"weigh": __version__, "python": platform.python_version(), "platform": platform.platform()}
    for name in ("mlx", "mlx-lm", "mlx-vlm"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def show_version(args):
    if args.json:
        print(json.dumps(versions()))
    elif args.verbose:
        for k, v in versions().items():
            print(f"{k:12} {v or 'missing'}")
    else:
        print(f"weigh {__version__}")


def doctor(args):
    info = versions()
    errors = []
    if sys.platform != "darwin" or platform.machine() != "arm64":
        errors.append("Use a native arm64 environment on an Apple Silicon Mac.")
    if sys.version_info[:2] != (3, 12):
        errors.append("Select Python 3.12.")
    if not all(info.values()):
        errors.append("Install missing dependencies with uv sync.")
    try:
        import mlx.core as mx

        metal = mx.metal.is_available()
    except (ImportError, RuntimeError, OSError):
        metal = False
    if not metal:
        errors.append("MLX Metal unavailable. Check the native Python installation and GPU access.")
    try:
        selected = ModelSpec.load(resolve_model_dir())
        if selected.adapter and not selected.adapter.is_file():
            errors.append(f"Missing adapter: {selected.adapter}")
    except (ValueError, OSError) as exc:
        selected = None
        errors.append(str(exc))
    models = {}
    for name, path in BUILTINS.items():
        try:
            models[name] = cached(ModelSpec.load(path).base_model)
        except (OSError, KeyError, ValueError):
            models[name] = False
    port = int(os.getenv("WEIGH_PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("WEIGH_PORT must be between 1 and 65535")
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
        available = True
    except OSError:
        available = False
    result = {
        "versions": info,
        "metal": metal,
        "selected": selected.name if selected else None,
        "cached_weights": models,
        "port": port,
        "port_available": available,
        "errors": errors,
        "ready": not errors,
    }
    if args.json:
        print(json.dumps(result))
    else:
        for key, value in info.items():
            print(f"{key:12} {value or 'missing'}")
        print("Metal:", "available" if metal else "unavailable")
        print("Selected:", result["selected"])
        for name, found in models.items():
            print(name, "cached" if found else f"not cached (weigh models download {name})")
        print(f"Port {port}:", "available" if available else "busy or unavailable (try --port)")
        for error in errors:
            print(error, file=sys.stderr)
    if errors:
        raise SystemExit(1)
