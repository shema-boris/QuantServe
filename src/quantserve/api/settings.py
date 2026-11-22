from typing import Annotated

from pydantic import Field, HttpUrl, SecretStr, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

Timeout = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    backend_base_url: HttpUrl = HttpUrl("http://127.0.0.1:8080")
    backend_model: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1)
    ] = "quantserve"
    backend_api_key: SecretStr | None = None
    backend_connect_timeout: Timeout = 5.0
    backend_read_timeout: Timeout = 120.0
    backend_write_timeout: Timeout = 10.0
    backend_pool_timeout: Timeout = 5.0
