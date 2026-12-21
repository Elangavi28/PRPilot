"""Application configuration loaded from environment variables (.env)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings for PRPilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (Gemini)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # GitHub
    github_token: str = ""
    github_webhook_secret: str = ""
    github_mcp_enabled: bool = True
    github_mcp_command: str = "npx"

    # Database
    database_url: str = "sqlite:///./prpilot.db"

    # Application
    app_env: str = "development"
    log_level: str = "INFO"

    # Observability (optional)
    tracing_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_base_url: str = ""


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
