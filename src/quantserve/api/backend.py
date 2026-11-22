import httpx
from pydantic import ValidationError

from .schemas import ChatCompletion, GenerateRequest, GenerateResponse, ModelList


class BackendError(Exception):
    """The upstream request failed or returned an invalid response."""


class BackendTimeout(BackendError):
    """The upstream request exceeded its timeout."""


class Backend:
    def __init__(self, client: httpx.AsyncClient, model: str) -> None:
        self.client = client
        self.model = model

    async def _request(
        self, method: str, path: str, **kwargs: object
    ) -> httpx.Response:
        try:
            response = await self.client.request(method, path, **kwargs)
            response.raise_for_status()
        except httpx.TimeoutException:
            raise BackendTimeout from None
        except httpx.HTTPError:
            raise BackendError from None
        return response

    async def ready(self, timeout: float) -> bool:
        try:
            response = await self._request("GET", "v1/models", timeout=timeout)
            models = ModelList.model_validate_json(response.content)
        except (BackendError, ValidationError):
            return False
        return any(model.id == self.model for model in models.data)

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        response = await self._request(
            "POST",
            "v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": request.prompt}],
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
                "stream": False,
            },
        )
        try:
            completion = ChatCompletion.model_validate_json(response.content)
        except ValidationError:
            raise BackendError from None
        return GenerateResponse(
            text=completion.choices[0].message.content,
            model=completion.model,
            usage=completion.usage,
        )
