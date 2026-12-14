# Models

A model directory describes which weights to load, which adapter to apply and how to interpret predictions. The two built-in presets ship as read-only configurations. Weights download separately on first use.

| Preset | Base model | When to try it |
| --- | --- | --- |
| `weigh-2b-base` | [Qwen3.5-2B-4bit](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit) | Start here for lower memory use and latency |
| `weigh-4b-base` | [Qwen3.5-4B-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit) | Compare accuracy on your validation data if memory allows |

See the [measured latency and memory](../README.md#benchmarks). Both presets start without an adapter and use identity calibration.

## Prepare for offline use

```sh
uv run weigh models list
uv run weigh models show weigh-2b-base --json
uv run weigh models download weigh-2b-base
uv run weigh doctor
HF_HUB_OFFLINE=1 uv run --offline weigh decide "Is there a warning?" --image examples/assets/monitor.png
```

Install dependencies and download the selected base weights while online. The Hugging Face cache is separate from user model directories. The final command checks a local image with both dependency and model downloads disabled. Remote image URLs still need network access.

## Selection order

1. Choose a name with `--model` or a directory with `--model-dir` (`--base` for training). An explicit selection overrides both environment variables.
2. Otherwise set either `WEIGH_MODEL` or `WEIGH_MODEL_DIR`. Setting both without an explicit selection is an error.
3. Local commands default to `weigh-2b-base`. For remote selection see [decide](cli.md#decide).

| Location | How to select |
| --- | --- |
| Built-in preset | `--model weigh-4b-base` |
| `~/.weigh/models/demo/weigh.json` | `--model demo` |
| `./models/demo/weigh.json` | `--model-dir ./models/demo` |
| Other directory containing `weigh.json` | `--model-dir` with its absolute path |

`models list` includes project directories under `./models/`. They require explicit paths. A project directory cannot silently override the default.

## Create a writable configuration

```sh
uv run weigh models init demo --base weigh-2b-base
uv run weigh models show demo
uv run weigh serve --model demo
```

Initialization copies a preset into `~/.weigh/models/demo/`. It refuses to overwrite an existing directory. Built-in names are reserved. Keep the directory name and configured `name` aligned. Clients see the configured name through `GET /v1/models`.

## Configuration

Use the [2B preset](../src/weigh/models/presets/weigh-2b-base/weigh.json) as a complete example. Edit only your own copy and restart the server to load changes.

| Field in `weigh.json` | Meaning |
| --- | --- |
| `name` | Model ID advertised by the server |
| `base_model` | Base weights identifier or local model path |
| `adapter` | Filename beside the configuration, or null |
| `lora.rank` / `lora.scale` | Adapter rank and scale, 16 and 2.0 in the presets |
| `calibration.predicate` | Logistic slope `a` and intercept `b`, initially 1 and 0 |
| `calibration.choice.temperature` | Positive temperature, initially 1 |
| `calibration.score.temperature` | Separate positive temperature, initially 1 |
| `images.max_images` | Maximum images in a request |
| `images.max_pixels` | Caps by [image detail](api.md#shared-input) |
| `images.high_upscale` | Scale factor applied before the high-detail cap |

Keep the adapter and configuration together when moving a [trained model](training.md). The destination still needs access to the base weights. Calibration updates the selected configuration in place.

[Documentation index](README.md) · [Troubleshooting](troubleshooting.md)
