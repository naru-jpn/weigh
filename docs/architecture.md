# Architecture

Both local entry points use the same decision engine. The CLI loads it on demand. A server keeps one loaded engine and its recent inputs across requests.

```mermaid
flowchart TD
    Direct[Direct CLI] --> Parse[Parse input and questions]
    Remote[Remote CLI or application] --> HTTP[HTTP server]
    HTTP --> Parse
    Parse --> Cache{Shared prefix cached?}
    Cache -->|No| Encode[Encode images and text]
    Encode --> Plan[Group questions by length]
    Cache -->|Yes| Plan
    Plan --> Options[Read option logits]
    Plan --> Integer[Decode bounded integers]
    Options --> Calibrate[Apply probability calibration]
    Calibrate --> Results[Restore request order]
    Integer --> Results
```

## Follow a request

1. [cli.py](../src/weigh/cli.py) dispatches commands. [decide.py](../src/weigh/decide.py) builds a single-question body for local inference or a remote server.
2. [server.py](../src/weigh/server.py) checks credentials, body size, concurrency and model ID. It runs image handling and inference in a worker thread. A lock serializes engine work.
3. [api.py](../src/weigh/api.py) validates the request and builds a shared `Context` and ordered `Question` objects from [types.py](../src/weigh/types.py).
4. [engine.py](../src/weigh/inference/engine.py) scores the questions. The API converts predictions into the [response schema](api.md#questions-and-answers) and records token usage.

## Reuse shared input

[images.py](../src/weigh/inference/images.py) loads and resizes images. [prompter.py](../src/weigh/inference/prompter.py) separates the shared prompt from each question. The engine keys its four-entry least-recently-used cache by prompt and processed image content.

On a miss, the engine processes the shared prefix once and saves model state. [FastVision](../src/weigh/inference/vision.py) accelerates supported vision towers with cached layout calculations and compiled operations. A hit skips the shared forward pass. Image transfer, decoding and question processing still take time.

## Batch and decode

[batching.py](../src/weigh/inference/batching.py) sorts suffixes by length and estimates the tradeoff between padding and additional model calls. It groups at most 16 questions per forward batch. A request can span many such batches.

The engine branches from the cached state for each group. For predicates, choices and scores it reads option logits at the final question position. [ModelSpec](../src/weigh/models/spec.py) applies the configured calibration to these logits.

Integer rows must end without padding because decoding continues from that position. [IntegerState](../src/weigh/inference/integer.py) tracks sign, digits and bounds. At each step the engine greedily selects an allowed action. It can stop only at a valid integer. See [bounded integer extraction](api.md#bounded-integer-extraction).

## Train and load a model

[Training](../src/weigh/training/train.py) shares the prefix across questions in a record, with a simpler path for short text. Finite choices use a target option. Integer supervision covers the signed numeral and end token. Checkpoints include optimizer and random state. The engine fuses the saved LoRA adapter into the loaded model for inference.

[Calibration](../src/weigh/training/calibrate.py) fits parameters from raw scores. [Evaluation](../src/weigh/training/evaluate.py) runs the configured engine on held-out examples. See [training and calibration](training.md).

## Verify a change

From the repository root, run the offline-capable tests and check freshly built packages.

```sh
uv sync --extra dev
uv run pytest -q
uv run ruff check
uv run ruff format --check
uv build
uv run python scripts/check_package.py dist/*.whl dist/*.tar.gz
```

For end-to-end checks, start the default 2B server as in the [quick start](quickstart.md), then use a second terminal.

```sh
uv run python scripts/smoke.py
uv run python scripts/bench.py
```

The HTTP benchmark includes the request path. To reproduce the [README measurements](../README.md#benchmarks), stop the server and run the in-process benchmark separately for each model.

```sh
uv run python scripts/bench_questions.py --model weigh-2b-base
uv run python scripts/bench_questions.py --model weigh-4b-base
```

[Documentation index](README.md)
