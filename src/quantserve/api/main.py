import logging
from asyncio import timeout
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .backend import Backend, BackendError, BackendTimeout
from .metrics import Metrics
from .schemas import GenerateRequest, GenerateResponse
from .settings import Settings

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings if settings is not None else Settings()
        headers = {}
        if config.backend_api_key:
            headers["Authorization"] = (
                f"Bearer {config.backend_api_key.get_secret_value()}"
            )
        async with httpx.AsyncClient(
            base_url=str(config.backend_base_url).rstrip("/") + "/",
            headers=headers,
            timeout=httpx.Timeout(
                connect=config.backend_connect_timeout,
                read=config.backend_read_timeout,
                write=config.backend_write_timeout,
                pool=config.backend_pool_timeout,
            ),
        ) as client:
            app.state.backend = Backend(client, config.backend_model)
            app.state.readiness_timeout = min(config.backend_read_timeout, 5.0)
            yield

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        _request: Request, _error: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse({"detail": "Invalid request body"}, status_code=422)

    @app.middleware("http")
    async def observe_generation(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method != "POST" or request.url.path != "/v1/generate":
            return await call_next(request)

        request_id = uuid4().hex
        started = perf_counter()
        status = 500
        metrics.in_flight.inc()
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = perf_counter() - started
            metrics.in_flight.dec()
            metrics.requests.labels(
                method="POST", route="/v1/generate", status=str(status)
            ).inc()
            metrics.duration.observe(elapsed)
            logger.info(
                "generate request_id=%s status=%d duration_seconds=%.3f",
                request_id,
                status,
                elapsed,
            )

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    async def backend_is_ready(request: Request) -> bool:
        ready = await request.app.state.backend.ready(
            request.app.state.readiness_timeout
        )
        metrics.backend_ready.set(int(ready))
        return ready

    @app.get("/readyz")
    async def readiness(request: Request) -> dict[str, str]:
        if not await backend_is_ready(request):
            raise HTTPException(503, "Backend is not ready")
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics(request: Request) -> Response:
        try:
            async with timeout(2):
                await backend_is_ready(request)
        except TimeoutError:
            metrics.backend_ready.set(0)
        return Response(
            generate_latest(metrics.registry),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    @app.post("/v1/generate")
    async def generate(payload: GenerateRequest, request: Request) -> GenerateResponse:
        try:
            return await request.app.state.backend.generate(payload)
        except BackendTimeout:
            metrics.backend_failures.inc()
            metrics.backend_timeouts.inc()
            raise HTTPException(504, "Backend request timed out") from None
        except BackendError:
            metrics.backend_failures.inc()
            raise HTTPException(502, "Backend request failed") from None

    return app


app = create_app()
