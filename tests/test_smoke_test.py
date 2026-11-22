import json

import httpx
import pytest

from scripts.smoke_test import smoke_test


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "  "}, {}, None])
def test_smoke_rejects_missing_output(payload: object) -> None:
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path == "/v1/generate":
            return httpx.Response(200, content=json.dumps(payload))
        return httpx.Response(200)

    with (
        httpx.Client(
            base_url="http://gateway.test", transport=httpx.MockTransport(handle)
        ) as client,
        pytest.raises(ValueError, match="no generated text"),
    ):
        smoke_test(client)
    assert seen == [("GET", "/healthz"), ("GET", "/readyz"), ("POST", "/v1/generate")]
