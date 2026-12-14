# Examples

Run these commands from the repository root on an Apple Silicon Mac.
Start a local server in one terminal and leave it running.

```sh
uv sync --extra dev
uv run weigh serve --model weigh-2b-base
```

In a second terminal, pick a script.

| Command | What it does |
| --- | --- |
| `uv run python examples/quickstart.py` | Estimate the probability that a job failed from a short text report. |
| `uv run python examples/classify_image.py` | Choose one of three regions from the monitor image. |
| `uv run python examples/extract_integer.py` | Read the pending job count in the range 0–10,000. |
| `uv run python examples/batch_questions.py` | Ask all five questions from the [README](../README.md) in one request. |

The first two examples use the OpenAI Python SDK. The last two use HTTP
for [bounded integer extraction](../docs/api.md#bounded-integer-extraction). [monitor.py](monitor.py)
encodes the [fictional dashboard](assets/monitor.png) as a PNG data URL.
Regenerate it with `uv run python scripts/render_monitor.py`.

The scripts default to `WEIGH_BASE_URL=http://127.0.0.1:8000/v1` and
`WEIGH_MODEL=weigh-2b-base`. If you change the port or model, set these
variables in the second terminal to match. If you enable authentication,
set the same `WEIGH_API_KEY` in both terminals.

For a local workflow without a server, see [training and calibration](training/README.md).
