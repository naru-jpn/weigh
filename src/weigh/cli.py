"""Command line entry point."""

import argparse
import sys
from pathlib import Path

from . import __version__, decide, diagnostics
from .models.manage import manage
from .models.registry import resolve_model_dir


def build_parser(command=None):
    parser = argparse.ArgumentParser(prog="weigh", description="Local decisions for images and text on Apple Silicon.")
    parser.add_argument(
        "--version", action="version", version=f"weigh {__version__}", help="Show the package version and exit"
    )
    parser.add_argument("--debug", action="store_true", help="Show Python tracebacks")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="Start the local decision server")
    selection = serve.add_mutually_exclusive_group()
    selection.add_argument("--model", help="Built-in or user model name")
    selection.add_argument("--model-dir", type=Path, help="Directory containing weigh.json")
    serve.add_argument("--host", help="Listen address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, help="Listen port (default: 8000)")
    serve.add_argument("--alias", action="append", help="Accept another model ID (repeatable)")
    serve.add_argument("--allow-remote", action="store_true", help="Allow non-loopback binding with WEIGH_API_KEY")
    serve.set_defaults(func=_run_serve)
    question = sub.add_parser(
        "decide",
        help="Ask one question locally or through a server",
        description="Provide --text, --image or both. The default question returns yes and no probabilities.",
        epilog='Example: weigh decide "Did the job fail?" --text "Job failed." --json',
    )
    decide.arguments(question)
    question.set_defaults(func=decide.run)
    models = sub.add_parser("models", help="Manage local models")
    actions = models.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("list", "List presets and local models"),
        ("show", "Inspect a named model"),
        ("init", "Create a user model from a preset"),
        ("download", "Cache base model files"),
    ):
        item = actions.add_parser(action, help=help_text)
        if action != "list":
            item.add_argument("name", help="Model name")
        if action == "init":
            item.add_argument(
                "--base", default="weigh-2b-base", help="Built-in preset to copy (default: weigh-2b-base)"
            )
        item.add_argument("--json", action="store_true", help="Print machine-readable JSON")
        item.set_defaults(func=manage)
    for name, desc in (
        ("train", "Fine-tune a model with LoRA"),
        ("calibrate", "Calibrate prediction probabilities"),
        ("evaluate", "Evaluate accuracy and calibration"),
    ):
        child = sub.add_parser(name, help=desc)
        if command in (None, name):
            from importlib import import_module

            module = import_module(f".training.{name}", __package__)
            module.add_arguments(child)
            child.set_defaults(func=module.run)
    doctor = sub.add_parser("doctor", help="Check the environment offline")
    doctor.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    doctor.set_defaults(func=diagnostics.doctor)
    version = sub.add_parser("version", help="Show version information")
    version.add_argument("--verbose", action="store_true", help="Include Python, platform and MLX versions")
    version.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    version.set_defaults(func=diagnostics.show_version)
    return parser


def _run_serve(args):
    from .server import serve

    serve(
        host=args.host,
        port=args.port,
        model_dir=resolve_model_dir(args.model_dir, name=args.model),
        aliases=tuple(args.alias) if args.alias else None,
        allow_remote=args.allow_remote,
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = next((arg for arg in argv if not arg.startswith("-")), "")
    parser = build_parser(command)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:
        if args.debug:
            raise
        print(f"Error: {exc}", file=sys.stderr)
        if isinstance(exc, FileNotFoundError):
            print("Check the file path or run 'weigh models list'.", file=sys.stderr)
        elif isinstance(exc, (ImportError, RuntimeError)):
            print("Run 'weigh doctor' to check the environment.", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
