# Quick start

Run a text decision, read a number from a screenshot and send several questions to a local server. Start in the repository root on an Apple Silicon Mac with [uv](https://docs.astral.sh/uv/) and Python 3.12.

## Set up the environment

```sh
uv sync --extra dev
uv run weigh doctor
```

The development dependencies include the OpenAI Python SDK used in the examples. Look for `Metal: available`. The offline check reports whether the model files are cached. An empty cache is fine on a first run.

## Ask a question

```sh
uv run weigh decide "Did the job fail?" --text "The job stopped with an error."
```

The first inference downloads the default 2B weights from Hugging Face. The CLI prints probabilities for **Yes** and **No** and exits. No server or API key is required.

## Read a screenshot

![Queue monitor with 142 pending jobs](../examples/assets/monitor.png)

```sh
uv run weigh decide "How many pending jobs are shown?" \
  --image examples/assets/monitor.png --integer --minimum 0 --maximum 10000 --json
```

Look for `"value": 142`. The bounds constrain the output range. A model can still misread the display. See [bounded integer extraction](api.md#bounded-integer-extraction) for how to interpret confidence.

## Keep the model loaded

In one terminal, start the server and leave it running.

```sh
uv run weigh serve --model weigh-2b-base
```

In a second terminal at the repository root, check the server and send a question.

```sh
curl -fsS http://127.0.0.1:8000/health
uv run weigh decide "Which region is shown?" --image examples/assets/monitor.png \
  --choices us-east ap-northeast eu-west --base-url http://127.0.0.1:8000/v1
```

The health response should include `"status":"ok"` and the model name. The monitor shows `ap-northeast`. If port 8000 is busy, see [changing ports](troubleshooting.md#port-already-in-use).

## Use Python

Run these in the second terminal while the server is up.

```sh
uv run python examples/quickstart.py
uv run python examples/batch_questions.py
```

The [first script](../examples/quickstart.py) prints a text prediction using the SDK. The [second](../examples/batch_questions.py) sends the image once and prints five answers in order using HTTP. Stop the server with Ctrl+C when finished.

Next, explore the [CLI](cli.md), [HTTP API](api.md) or [training example](../examples/training/README.md).

[Documentation index](README.md)
