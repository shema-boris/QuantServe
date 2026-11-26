import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
import respx

from quantserve.api.main import create_app
from quantserve.api.settings import Settings

BASE = "http://backend.test"
CHAT = f"{BASE}/v1/chat/completions"
MODELS = f"{BASE}/v1/models"


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        Settings(
            backend_base_url=BASE, backend_model="test-model", backend_api_key="secret"
        )
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        yield client


@pytest.mark.asyncio
@respx.mock
async def test_generation(client: httpx.AsyncClient) -> None:
    route = respx.post(CHAT).respond(
        json={
            "model": "test-model",
            "choices": [
                {"message": {"content": "A cache stores frequently used data."}}
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 8},
        }
    )
    payload = {"prompt": "Explain caches", "max_tokens": 32, "temperature": 0.0}
    response = await client.post("/v1/generate", json=payload)
    assert response.status_code == 200
    assert response.json() == {
        "text": "A cache stores frequently used data.",
        "model": "test-model",
        "usage": {"prompt_tokens": 4, "completion_tokens": 8},
    }
    assert response.headers["X-Request-ID"]
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer secret"
    assert json.loads(request.content) == {
        "model": "test-model",
        "messages": [{"role": "user", "content": payload["prompt"]}],
        "max_tokens": 32,
        "temperature": 0.0,
        "stream": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": " "},
        {"prompt": "hello", "max_tokens": 0},
        {"prompt": "hello", "temperature": 3},
    ],
)
async def test_invalid_request(
    client: httpx.AsyncClient, payload: dict[str, object]
) -> None:
    response = await client.post("/v1/generate", json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request body"}


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    ("upstream", "status"),
    [
        (httpx.ReadTimeout("private timeout details"), 504),
        (httpx.ConnectError("private connection details"), 502),
        (httpx.Response(401, text="private error details"), 502),
        (httpx.Response(503, text="private error details"), 502),
        (httpx.Response(200, text="private malformed body"), 502),
        (httpx.Response(200, json={"model": "test-model", "choices": []}), 502),
    ],
)
async def test_backend_failure(
    client: httpx.AsyncClient, upstream: httpx.Response | Exception, status: int
) -> None:
    respx.post(CHAT).mock(side_effect=upstream)
    response = await client.post("/v1/generate", json={"prompt": "hello"})
    assert response.status_code == status
    assert "private" not in response.text
    respx.get(MODELS).respond(503)
    metrics = (await client.get("/metrics")).text
    assert "quantserve_backend_failures_total 1.0" in metrics
    assert f"quantserve_backend_timeouts_total {float(status == 504)}" in metrics
    assert "quantserve_backend_ready 0.0" in metrics


@pytest.mark.asyncio
@respx.mock
async def test_readiness_and_metrics(client: httpx.AsyncClient) -> None:
    models = respx.get(MODELS).respond(503)
    assert (await client.get("/healthz")).status_code == 200
    assert (await client.get("/readyz")).status_code == 503
    models.respond(json={"data": [{"id": "another-model"}]})
    assert (await client.get("/readyz")).status_code == 503
    models.respond(json={"data": [{"id": "test-model"}]})
    assert (await client.get("/readyz")).status_code == 200

    respx.post(CHAT).respond(
        json={"model": "test-model", "choices": [{"message": {"content": "hello"}}]}
    )
    response = await client.post("/v1/generate", json={"prompt": "hello"})
    assert response.status_code == 200
    assert response.json()["usage"] is None

    for _ in range(2):
        metrics = await client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.headers["content-type"].startswith("text/plain")
        assert (
            'quantserve_generate_requests_total{method="POST",route="/v1/generate",status="200"} 1.0'
            in metrics.text
        )
        assert "quantserve_backend_ready 1.0" in metrics.text
        assert "quantserve_generate_duration_seconds_count 1.0" in metrics.text


@pytest.mark.asyncio
@respx.mock
async def test_in_flight_drops_when_generation_finishes(
    client: httpx.AsyncClient,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def respond(_request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "hello"}}],
            },
        )

    respx.post(CHAT).mock(side_effect=respond)
    respx.get(MODELS).respond(json={"data": [{"id": "test-model"}]})
    async with asyncio.TaskGroup() as group:
        request = group.create_task(
            client.post("/v1/generate", json={"prompt": "hello"})
        )
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert (
                "quantserve_generate_in_flight 1.0"
                in (await client.get("/metrics")).text
            )
        finally:
            release.set()
    assert request.result().status_code == 200
    assert "quantserve_generate_in_flight 0.0" in (await client.get("/metrics")).text
