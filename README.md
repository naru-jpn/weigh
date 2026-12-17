# <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/beam-dark.svg"><img align="absmiddle" src="docs/assets/beam.svg" width="44" height="44" alt=""></picture> weigh

**Local decisions for images and text on Apple Silicon.**

Ask up to 400 questions about the same input in one request. Get probabilities,
choices, scores and integers you can use directly in code.

![Night Watch — A lighthouse shines across the sea above a sailboat under the moon.](docs/assets/night-watch.svg)

[Install](#installation) · [Quick start](#quick-start) · [Examples](#examples) · [Python](#python) · [Benchmarks](#benchmarks) · [API](docs/api.md)

## Installation

You need an Apple Silicon Mac, Python 3.12 and [uv](https://docs.astral.sh/uv/).
Choose the CLI for your own inputs or clone the repository to run the bundled examples.

### Install the CLI

```sh
uv tool install --python 3.12 git+https://github.com/naru-jpn/weigh.git
weigh doctor
```

### From source

```sh
git clone https://github.com/naru-jpn/weigh.git
cd weigh
uv sync --python 3.12
uv run weigh doctor
```

## Quick start

Ask a yes-or-no question about a short report. If you installed from source,
use `uv run weigh` in place of `weigh` from the repository root.

```sh
weigh decide "Did the job fail?" --text "The job stopped with an error."
```

The first run downloads model weights from Hugging Face. Inference runs on
your Mac. The result gives a probability for each answer.

## Examples

The [bundled examples](examples/README.md) use the [source checkout](#from-source).
Try the sample dashboard from the repository root.

```sh
uv run weigh decide "Is a warning displayed?" --image examples/assets/monitor.png
```

```text
Yes  0.9767
No   0.0233
```

Choose from a list or read a number as JSON.

```sh
uv run weigh decide "Which region is shown?" --image examples/assets/monitor.png \
  --choices us-east ap-northeast eu-west

uv run weigh decide "How many pending jobs are shown?" --image examples/assets/monitor.png \
  --integer --minimum 0 --maximum 10000 --json
```

### Five questions about one image

![A fictional queue monitor showing a latency warning in ap-northeast, 142 pending jobs and 8 of 12 workers active](examples/assets/monitor.png)

Here’s what `weigh-2b-base` returned for [five questions in one request](examples/batch_questions.py).

| Question | Type | Result |
| --- | --- | --- |
| Is a warning displayed? | `predicate` | 97.67% probability of yes |
| Does it say maintenance mode? | `predicate` | 13.30% probability of yes |
| Which region is shown? | `choice` | `ap-northeast` (99.80%) |
| Rate the severity of the warning. | `score` | 1.83 / 2 |
| How many pending jobs are shown? | `integer` | **142** |

The score is the expected level on a scale from low (0) through medium (1)
to high (2). These are model predictions from one run. Check them against
your own data before choosing a threshold.

## Python

For repeated calls, keep the model loaded in a local server. From the
[source checkout](#from-source), install the example dependencies, including
the OpenAI Python SDK, and start the server.

```sh
uv sync --extra dev
uv run weigh serve --model weigh-2b-base
```

If port 8000 is busy, add `--port 8001` and run `export WEIGH_BASE_URL=http://127.0.0.1:8001/v1`
in the terminal running the examples.

In another terminal, run `uv run python examples/quickstart.py` from the repository root.
The [example](examples/quickstart.py) uses the OpenAI Python SDK with a local
base URL. The default server listens on loopback and needs no API key.
The placeholder satisfies the SDK.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
decision = client.decisions.create(
    model="weigh-2b-base",
    input="The job stopped with an error.",
    questions=[{"type": "predicate", "instructions": "Did the job fail?"}],
)
print(decision.answers[0].probability)
```

The typed SDK supports the `predicate`, `choice` and `score` subset of the
Decisions API. weigh extends this subset with [bounded integer extraction](docs/api.md#bounded-integer-extraction).
Use `integer` to read a whole number with optional inclusive bounds. Its confidence
is an uncalibrated sequence score. Use the CLI or send JSON to
`POST /v1/decisions`. Run the full dashboard example with the server still running.

```sh
uv run python examples/batch_questions.py
```

## Models

| Preset | Base weights |
| --- | --- |
| `weigh-2b-base` (default) | [Qwen3.5-2B-4bit](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit) |
| `weigh-4b-base` | [Qwen3.5-4B-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit) |

Both presets contain configuration only. They start with no adapter and
identity calibration. Use `uv run weigh models download weigh-4b-base` to
cache the larger model ahead of time. After downloading the weights, you
can work offline with local files and text. Remote image URLs require network access.

## How it works

```mermaid
flowchart LR
    CLI[weigh decide] --> Engine[Decision engine]
    Server[Local HTTP server] --> Engine
    Engine --> Prefix[Encode or reuse shared input]
    Prefix --> Batch[Batch questions in MLX]
    Batch --> Answers[Structured answers]
```

The engine processes the shared image and text once per batch. A running
server can reuse this work across requests with identical input, even when
the questions change. See the [architecture](docs/architecture.md) for details.

## Benchmarks

Median time per batch in milliseconds on an Apple M2 with 24 GiB of unified
memory. Each batch asks a series of yes/no questions about the pending job
count in the 960 × 400 image above.

| Questions | 2B miss | 2B hit | 4B miss | 4B hit |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 950.8 | 61.0 | 1757.4 | 132.7 |
| 8 | 1167.3 | 293.8 | 2285.5 | 751.6 |
| 32 | 2010.8 | 1152.2 | 4391.1 | 2844.4 |
| 100 | 4475.3 | 3571.8 | 10510.5 | 8837.0 |

A miss includes encoding the image. A hit reuses its cached prefix.
Peak memory tracked by MLX across these batches was 2.69 GiB for 2B and 4.71 GiB for 4B.
Total process memory can be higher.

The [benchmark](scripts/bench_questions.py) measures five pairs of calls per
batch size after warm-up, one process per model, using MLX 0.32.4.
It excludes model loading, file decoding and HTTP. Run each command separately.

```sh
uv run python scripts/bench_questions.py --model weigh-2b-base
uv run python scripts/bench_questions.py --model weigh-4b-base
```

## Fine-tuning and calibration

Train a LoRA adapter on labeled examples, then use a separate dataset to
adjust how predicted probabilities correspond to observed outcomes.
Keep a third split for evaluation.

```sh
uv run weigh train --data examples/training/train.jsonl --out models/my-classifier --epochs 1
uv run weigh calibrate --model-dir models/my-classifier --data examples/training/calibration.jsonl
uv run weigh evaluate --model-dir models/my-classifier --data examples/training/eval.jsonl
```

The [training example](examples/training/README.md) uses eight fictional job reports
to demonstrate the workflow. See the [training guide](docs/training.md) for larger datasets.

## Documentation

[Documentation index](docs/README.md) · [Troubleshooting](docs/troubleshooting.md)

[Getting started](docs/quickstart.md) · [CLI](docs/cli.md) · [HTTP API](docs/api.md) ·
[Model management](docs/models.md) · [Training](docs/training.md) · [Architecture](docs/architecture.md)

## Contributing

See the [contributing guide](CONTRIBUTING.md) for setup and hardware checks.
Include a small reproducible example with bug reports. For code changes,
add a test covering the behavior and run the following checks.

```sh
uv sync --extra dev
uv run ruff check
uv run ruff format --check
uv run pytest -q
```

## License

weigh is licensed under [the MIT License](LICENSE). See the linked model cards
for the terms that apply to the separately downloaded weights.
