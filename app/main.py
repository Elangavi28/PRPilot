"""FastAPI entrypoint for PRPilot."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from app.api.drafts import router as drafts_router
from app.api.webhook import router as webhook_router
from app.config import Settings, get_settings
from app.db.session import init_db
from app.guardrails.policies import SecretRedactingFilter


def _install_log_redaction() -> None:
    """Attach SecretRedactingFilter to root and uvicorn log handlers."""
    redactor = SecretRedactingFilter()
    for logger_name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        target_logger = logging.getLogger(logger_name)
        if not any(isinstance(f, SecretRedactingFilter) for f in target_logger.filters):
            target_logger.addFilter(redactor)
        for handler in target_logger.handlers:
            if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
                handler.addFilter(redactor)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database tables and log redaction on application startup."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _install_log_redaction()
    init_db()
    yield


app = FastAPI(
    title="PRPilot",
    description="GitHub PR Review & Issue Triage Agent with Human-in-the-Loop Approval",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(webhook_router)
app.include_router(drafts_router)


@app.get("/health", tags=["health"])
def health_check(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok", "env": settings.app_env}
