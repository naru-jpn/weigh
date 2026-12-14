# Troubleshooting

Start in the repository root. These checks run without loading model weights.

```sh
uv run weigh doctor
uv run weigh version --verbose
```

## Installation fails or Metal is unavailable

Use an Apple Silicon Mac and a native arm64 Python 3.12 environment. Check the interpreter that uv selected.

```sh
uv run python -c "import platform, sys; print(platform.machine(), sys.version)"
uv sync --python 3.12 --extra dev
```

If you see `x86_64`, reopen the terminal natively and select an arm64 interpreter. If Metal remains unavailable, check GPU access in the environment running Python. The SDK examples require the development dependencies.

## Model download fails

Check connectivity and available storage. With network access enabled, run `uv run weigh models download weigh-2b-base` and check `uv run weigh doctor` again. If `HF_HUB_OFFLINE` is set, downloads are disabled. A cached 2B model does not supply the 4B weights. Test [offline use](models.md#prepare-for-offline-use) with a local file.

## Port already in use

Leave the existing process running and choose a free port.

```sh
uv run weigh serve --port 8001
```

In the client terminal, set the URL for the examples. Pass it explicitly to the CLI.

```sh
export WEIGH_BASE_URL=http://127.0.0.1:8001/v1
uv run python examples/quickstart.py
uv run weigh decide "Is there a warning?" --text "Warning" --base-url "$WEIGH_BASE_URL"
```

## Model or adapter missing

Check `uv run weigh models list` and the [selection rules](models.md#selection-order). Use `--model-dir` for a project directory. Check that `weigh.json` references an existing adapter file beside it. For HTTP 404, check the IDs advertised by the running server with `GET /v1/models`.

## Memory pressure or slow inference

- Stop unused servers before training or running an in-process benchmark. Try the 2B preset and fewer images.
- For repeated calls, keep one server running and use `--base-url`. Send related questions together. Direct CLI calls reload the model.
- For large images, try `detail` set to `low` in the API. Check whether small text remains legible.
- Compare `usage.input_tokens_details.cached_tokens` on repeated requests. A changed image or shared prompt can cause a cache miss. See [benchmark conditions](../README.md#benchmarks).

## A request fails

Check `GET /health` on the server origin, outside `/v1`. If authentication is enabled, include the bearer key even for health checks. Keep `WEIGH_API_KEY` consistent across terminals. For HTTP 400, inspect `error.param` and verify that images are in shared input. For HTTP 429, reduce simultaneous calls. See [HTTP errors](api.md#errors).

If an SDK client fails to parse an integer answer, use the [HTTP example](../examples/extract_integer.py). To investigate a CLI failure, place `--debug` before the command. Remove keys and private inputs before sharing logs.

## Predictions look wrong

Check the source image and crop irrelevant content. Try `high` detail for small digits. Verify that bounds include the true value. Give choices distinct descriptions and order score levels consistently. Compare results against labeled examples before choosing a confidence threshold. See [evaluation metrics](training.md#read-the-metrics).

[Documentation index](README.md) · [Quick start](quickstart.md)
