# weigh documentation

Start with the [queue monitor example](../README.md) to see five decisions from a single image.

| I want to… | Read |
| --- | --- |
| Run my first decision on a Mac | [Quick start](quickstart.md) |
| Ask questions in a shell or script | [CLI reference](cli.md) |
| Integrate a local server into an application | [HTTP API](api.md) |
| Choose a model or inspect its configuration | [Models](models.md) |
| Adapt predictions to my data | [Training and calibration](training.md) |
| Understand batching or contribute a change | [Architecture](architecture.md) |
| Diagnose a failed request or slow inference | [Troubleshooting](troubleshooting.md) |

## Pick a starting point

- **One question** — Run `weigh decide` directly. Each invocation loads its own model.
- **Repeated calls** — Keep `weigh serve` running and connect with the CLI or Python.
- **Several questions about one input** — Send one request with multiple questions. See the [five-question example](../examples/batch_questions.py).

The [runnable examples](../examples/README.md) use synthetic inputs. Commands in these guides assume a source checkout and run from the repository root. With a standalone CLI installation, replace `uv run weigh` with `weigh`. The examples and developer scripts require a checkout.
