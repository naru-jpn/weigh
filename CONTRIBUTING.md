# Contributing to weigh

For a first change, follow the [quick start](docs/quickstart.md) and read the
[architecture guide](docs/architecture.md) to find the relevant code path.

## Report a problem

Include a minimal command or request, what you expected and what happened.
Add the output of `weigh version --verbose` and any relevant diagnostics from
`weigh doctor`. Remove private paths, credentials and identifying data.
Use a synthetic input such as the [queue monitor](examples/assets/monitor.png)
when possible.

## Set up a checkout

Use a native arm64 environment on an Apple Silicon Mac with Python 3.12 and
[uv](https://docs.astral.sh/uv/). In the repository root, run

```sh
uv sync --locked --extra dev
uv run weigh doctor
```

The checks below use local fixtures and random weights. They do not download
model weights. Running a real decision or starting a server may download the
selected [base model](docs/models.md).

## Check a change

```sh
uv run ruff check
uv run ruff format --check
HF_HUB_OFFLINE=1 uv run pytest -q
uv build
uv run python scripts/check_package.py dist/*.whl dist/*.tar.gz
```

GitHub Actions CI runs on pull requests and pushes to main.
It omits the two modules that execute MLX operations so the hosted checks
can run without Metal. Run the full suite above on a Mac before submitting
changes to vision or training. To focus on those modules, run

```sh
uv run pytest -q tests/test_vision.py tests/test_checkpoint.py
```

For inference changes, try the [examples](examples/README.md). For performance
claims include the chip, memory, model, batch size and cache state. The
[benchmark guide](docs/architecture.md#verify-a-change) distinguishes HTTP
latency from engine time.

## Submit a pull request

- Explain the problem and the user-visible effect of the change.
- Include a regression test for a bug fix. Document new flags or API fields
  and update the relevant example.
- Keep help, errors, comments and documentation in English. Preserve localized
  prompts and multilingual test cases.
- Keep weights, adapters, checkpoints, private datasets and secrets out of Git.
- List the checks you ran and any that still require hardware or model files.

## Publishing

Maintainers run **Publish** on `main` after CI passes. Enter the exact
version from `pyproject.toml` and the reviewed 40-character commit SHA.
The workflow checks the package, publishes via the `pypi` environment
using PyPI Trusted Publishing, then attaches the same files to the
GitHub release. No token is stored in this repository. If only the
GitHub step fails, rerun failed jobs to avoid uploading to PyPI twice.
