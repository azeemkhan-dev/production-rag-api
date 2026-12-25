"""Settings, read from RAGAPI_* environment variables or a .env file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAGAPI_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    subset_size: int = 200
    subset_seed: str = "repliqa-0"

    # Comma-separated name=key pairs. The name is what shows up in logs.
    api_keys: SecretStr = SecretStr("")
    # Optional key handed to visitors of the web page. It can ask questions but can't
    # add or delete documents.
    demo_key: SecretStr = SecretStr("")

    seed_file: Path | None = None  # documents to load at startup when there are none yet
    qdrant_url: str = ""  # empty: an embedded database under data_dir
    embedder: Literal["bge-small", "hash"] = "bge-small"
    provider: Literal["gemini", "extractive"] = "extractive"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_api_key: SecretStr = SecretStr("")

    redis_url: str = ""  # empty: no cache and no rate limit
    cache_ttl_s: int = 24 * 3600
    rate_limit: int = 60  # requests per window for each API key
    demo_rate_limit: int = 20  # the same for each visitor address using the demo key
    rate_window_s: float = 60.0
    rate_limit_fail_open: bool = True  # when Redis is down: let requests pass or refuse them

    top_k: int = 5
    answer_timeout_s: float = 30.0
    max_document_chars: int = 200_000
