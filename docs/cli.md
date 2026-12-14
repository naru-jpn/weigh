# CLI reference

Run `uv run weigh --help` from the repository root. Add `--help` after any command for its parser options. Place `--debug` before the command to show tracebacks.

## decide

```sh
uv run weigh decide "Is there a warning?" --image examples/assets/monitor.png
uv run weigh decide "Which region is shown?" --image examples/assets/monitor.png --choices us-east ap-northeast eu-west
uv run weigh decide "Rate urgency" --text "Queue latency high" --levels low medium high
uv run weigh decide "How many jobs?" --text "142 pending jobs" --integer --minimum 0 --maximum 10000 --json
```

Supply a question and at least one of `--text TEXT` or `--image PATH`. Repeat `--image` for multiple files. The default is a yes/no predicate. Select at most one alternative.

| Option | Output |
| --- | --- |
| `--choices VALUE …` | Probabilities for 2–255 unique strings |
| `--levels LABEL …` | Expected zero-based score and probabilities over 2–10 ordered labels |
| `--integer` | Integer value, optionally bounded by inclusive `--minimum` and `--maximum` |
| `--json` | The full answer object for any type, including integer confidence |

Direct mode loads the [selected model](models.md#selection-order) on each call. Use `--model NAME` or `--model-dir DIR` to override the default.

For a running server, pass `--base-url URL` with or without `/v1`. The client uses `--model`, then `WEIGH_MODEL`, then the first ID from `GET /v1/models`. Directory selection is unavailable remotely. Only send inputs and credentials to a trusted endpoint.

## serve

```sh
uv run weigh serve --model weigh-2b-base --port 8000
```

Choose `--model NAME` or `--model-dir DIR`. One process serves one model. Repeat `--alias NAME` to accept additional IDs for that model. Explicit aliases replace the environment list. Set `--host` and `--port` to override the defaults below. A non-loopback listener requires both `--allow-remote` and `WEIGH_API_KEY`. Review [access controls](api.md#access-and-limits) first.

## models

```sh
uv run weigh models list
uv run weigh models show weigh-2b-base --json
uv run weigh models download weigh-2b-base
uv run weigh models init demo --base weigh-2b-base
```

All four commands accept `--json`. `list` scans presets, user models and project configurations. `show` inspects a name, `download` caches its base weights and `init` creates a new user configuration from a built-in preset (default 2B). Choose an unused name. See [model locations](models.md).

## train

```sh
uv run weigh train --data examples/training/train.jsonl --out models/my-classifier --epochs 1
```

| Option | Meaning and default |
| --- | --- |
| `--data FILE …` | Required training JSONL files |
| `--out PATH` | Required output directory or adapter path ending in `.safetensors` |
| `--model NAME` or `--base DIR` | Starting model by name or directory |
| `--name NAME` | Model ID, defaults to the directory name for a new configuration |
| `--init FILE` | Start from this adapter, otherwise inherit the base adapter if present |
| `--scratch` | Start a fresh adapter, ignoring inherited and explicit initialization |
| `--calib-data FILE …` | Run calibration after training with separate files |
| `--calib-limit N` | Cap calibration records per source, unlimited by default |
| `--lr RATE` | Initial learning rate, `2e-5` with cosine decay |
| `--epochs N` / `--seed N` | One epoch and seed 1 |
| `--detail MODE` | Dataset image policy, default `auto` |
| `--multires` | Use `high` detail on alternating steps |
| `--checkpoint-every N` | Save progress every 100 steps by default |
| `--resume` | Restore an interrupted run from the output directory's `checkpoint/` |

## calibrate and evaluate

After training, run the following commands on separate splits.

```sh
uv run weigh calibrate --model-dir models/my-classifier --data examples/training/calibration.jsonl
uv run weigh evaluate --model-dir models/my-classifier --data examples/training/eval.jsonl
```

Both require `--data FILE …` and accept `--model NAME` or `--model-dir DIR`, `--limit N` per source (default unlimited) and `--detail MODE`. All three dataset commands support `low`, `auto`, `high`, `original` and `none` (skip resizing). Calibration updates a writable configuration. Evaluation reports [metrics](training.md#read-the-metrics).

## doctor and version

```sh
uv run weigh doctor --json
uv run weigh version --verbose
```

`doctor` checks the runtime, selected model, cached weights and port offline. `version` accepts `--verbose` and `--json`. Use `weigh --version` for the package version alone.

## Environment variables

| Variable | Default or purpose |
| --- | --- |
| `WEIGH_MODEL` | Model name, defaults locally to `weigh-2b-base` |
| `WEIGH_MODEL_DIR` | Directory instead of a name |
| `WEIGH_HOST` / `WEIGH_PORT` | Server address, `127.0.0.1` and `8000` |
| `WEIGH_MODEL_ALIASES` | Comma-separated server aliases |
| `WEIGH_API_KEY` | Optional bearer key for the server and remote CLI |

`WEIGH_BASE_URL` is read by the Python examples. The CLI requires an explicit `--base-url` to send a request.

[Documentation index](README.md) · [Troubleshooting](troubleshooting.md)
