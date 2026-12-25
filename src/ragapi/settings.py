"""Settings, read from RAGAPI_* environment variables or a .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAGAPI_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    subset_size: int = 200
    subset_seed: str = "repliqa-0"
