"""Application settings, read from environment variables (or a local .env file).

Secrets are NEVER written in source code. Real values live in the environment or in
a secret manager; .env.example lists the names with placeholder values only.
"""
import logging
import secrets
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger("adip.config")
MIN_SECRET_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="ADIP_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    # SQLite keeps local development working with no installs. Production uses PostgreSQL.
    database_url: str = "sqlite:///./adip_dev.db"
    # Used to sign login tokens. Required (32+ characters) outside dev.
    secret_key: str | None = None
    access_token_minutes: int = Field(default=60, ge=1, le=24 * 60)
    cors_origins: list[str] = ["http://localhost:5173"]
    allow_registration: bool = True
    # Optional first admin, created at start-up if both are set.
    admin_email: str | None = None
    admin_password: str | None = None
    # Tables are created automatically in dev/test; production uses Alembic migrations.
    auto_create_tables: bool | None = None
    rate_limit_auth_per_minute: int = Field(default=10, ge=1)
    max_body_bytes: int = Field(default=1_000_000, ge=1_000)
    # Free-text analysis runs fully offline by default. Sending user text to an LLM is opt-in
    # and uses ADIP_OPENAI_API_KEY only (the generic OPENAI_API_KEY is deliberately ignored).
    enable_llm_extraction: bool = False
    openai_api_key: SecretStr | None = None
    # Gemini API (Interactions + Embeddings) for the RAG Architecture Advisor is also opt-in
    # and uses ADIP_GEMINI_API_KEY only (generic GEMINI_API_KEY / GOOGLE_API_KEY are ignored).
    enable_gemini: bool = False
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-4-hydrogen"
    gemini_embedding_model: str = "gemini-embedding-2"
    # Reserved for caching and shared rate limits (added in a later slice).
    redis_url: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.secret_key is None:
            if self.env == "prod":
                raise ValueError("ADIP_SECRET_KEY must be set in production")
            # Dev/test only: a random key per process. Tokens stop working on restart.
            self.secret_key = secrets.token_urlsafe(48)
            if self.env == "dev":
                log.warning("ADIP_SECRET_KEY not set: using a temporary key; logins reset on restart")
        elif len(self.secret_key) < MIN_SECRET_LENGTH:
            raise ValueError(f"ADIP_SECRET_KEY must be at least {MIN_SECRET_LENGTH} characters")
        if self.env == "prod" and "*" in self.cors_origins:
            raise ValueError("ADIP_CORS_ORIGINS must not contain '*' in production")
        if self.auto_create_tables is None:
            self.auto_create_tables = self.env != "prod"
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
