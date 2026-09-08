"""Typed application configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from RAGFORGE_* environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAGFORGE_", extra="ignore")

    environment: Literal["development", "test", "production"] = "development"
    database_url: str = "postgresql+psycopg://ragforge:ragforge_dev@localhost:5432/ragforge"
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "ragforge"
    minio_secret_key: SecretStr = SecretStr("ragforge_dev_secret")
    qdrant_url: str = "http://localhost:6333"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()
