"""Serve local decisions, model IDs and health checks with FastAPI.

Run uv run weigh serve --help for startup options.
"""

import hmac
import ipaddress
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .api import ApiError, build_response, parse_request
from .models.registry import resolve_model_dir
from .models.spec import ModelSpec
from .types import Context, Question, Reading

log = logging.getLogger("weigh")


MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_IN_FLIGHT = 4


def validate_bind(host: str, allow_remote: bool, api_key: str | None) -> None:
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host.lower() == "localhost"
    if not local and (not allow_remote or not api_key):
        raise ValueError("Non-loopback listeners require --allow-remote and WEIGH_API_KEY")


async def read_body(request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BODY_BYTES:
            raise ApiError("Body exceeds 32 MiB.", status=413, code="request_too_large")
        data.extend(chunk)
    try:
        return json.loads(data)
    except (ValueError, RecursionError) as error:
        raise ApiError("The request body is not valid JSON.") from error


class Engine(Protocol):
    spec: ModelSpec

    def decide(self, context: Context, questions: list[Question]) -> tuple[list[list[float] | Reading], int, int]: ...


def create_app(
    engine: Engine | None = None,
    aliases: tuple[str, ...] = (),
    model_dir: Path | None = None,
    *,
    api_key: str | None = None,
) -> FastAPI:
    """Use the supplied engine or load the selected model at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if engine is None:
            from .inference.engine import DecisionEngine  # Avoid importing MLX for injected engines.

            started = time.perf_counter()
            resolved = resolve_model_dir(model_dir)
            app.state.engine = DecisionEngine(ModelSpec.load(resolved))
            app.state.engine.warm_up()
            log.info("loaded %s in %.1fs", app.state.engine.spec.name, time.perf_counter() - started)
        else:
            app.state.engine = engine
        yield

    created = int(time.time())
    app = FastAPI(title="weigh", lifespan=lifespan)

    key = api_key if api_key is not None else os.getenv("WEIGH_API_KEY")
    if key and (not key.isascii() or not key.isprintable() or key.strip() != key):
        raise ValueError("WEIGH_API_KEY must be printable ASCII without leading or trailing whitespace")
    active = 0

    @app.middleware("http")
    async def access(request, call_next):
        if key and not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), b"Bearer " + key.encode()
        ):
            error = ApiError("Invalid or missing API key.", status=401, code="invalid_api_key")
            return JSONResponse(error.body(), status_code=401, headers={"WWW-Authenticate": "Bearer"})
        return await call_next(request)

    @app.exception_handler(HTTPException)
    async def http_error(_, error):
        return JSONResponse(
            ApiError(str(error.detail), status=error.status_code).body(),
            status_code=error.status_code,
            headers=error.headers,
        )

    @app.exception_handler(ApiError)
    async def api_error(_: Request, error: ApiError):
        return JSONResponse(error.body(), status_code=error.status)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": app.state.engine.spec.name}

    @app.get("/v1/models")
    def models():
        names = [app.state.engine.spec.name, *aliases]
        return {
            "object": "list",
            "data": [{"id": n, "object": "model", "owned_by": "weigh", "created": created} for n in names],
        }

    @app.post("/v1/decisions")
    async def decisions(request: Request):
        nonlocal active
        if active >= MAX_IN_FLIGHT:
            raise ApiError("Server busy. Try again later.", status=429, code="server_busy")
        active += 1
        try:
            return await process(await read_body(request))
        finally:
            active -= 1

    async def process(body):
        served = app.state.engine
        accepted = (served.spec.name, *aliases)
        if isinstance(body, dict) and isinstance(body.get("model"), str) and body["model"] not in accepted:
            raise ApiError(
                f"The model '{body['model']}' does not exist. Available: {', '.join(accepted)}",
                "model",
                status=404,
                code="model_not_found",
            )

        # Keep image I/O and GPU work off the event loop.
        def _run() -> dict:
            parsed = parse_request(body, served.spec.images)
            started = time.perf_counter()
            results, input_tokens, cached_tokens = served.decide(parsed.context, parsed.questions)
            log.info(
                "%d questions, %d images, %d tokens, %.0f ms",
                len(parsed.questions),
                len(parsed.context.images),
                input_tokens,
                (time.perf_counter() - started) * 1000,
            )
            return build_response(parsed, results, input_tokens, cached_tokens)

        try:
            return JSONResponse(await run_in_threadpool(_run))
        except ApiError:
            raise
        except Exception as exc:  # noqa: BLE001 - do not leak request details through server errors
            log.error("Decision failed (%s)", type(exc).__name__)
            raise ApiError("Decision failed.", status=500, code="inference_error") from None

    return app


def serve(
    *,
    host: str | None = None,
    port: int | None = None,
    model_dir: Path | None = None,
    aliases: tuple[str, ...] | None = None,
    allow_remote: bool = False,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    resolved_aliases = (
        aliases if aliases is not None else tuple(a for a in os.environ.get("WEIGH_MODEL_ALIASES", "").split(",") if a)
    )
    host = host if host is not None else os.getenv("WEIGH_HOST", "127.0.0.1")
    port = port if port is not None else int(os.getenv("WEIGH_PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    validate_bind(host, allow_remote, os.getenv("WEIGH_API_KEY"))
    ModelSpec.load(model_dir)
    uvicorn.run(
        create_app(aliases=resolved_aliases, model_dir=model_dir),
        host=host,
        access_log=False,
        port=port,
    )


def main() -> None:
    serve()


if __name__ == "__main__":
    main()
