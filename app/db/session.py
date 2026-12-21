"""Database engine and session management."""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.models import Base


def _build_engine():
    settings = get_settings()
    connect_args = {}
    if settings.database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(settings.database_url, connect_args=connect_args)


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def get_session_factory() -> sessionmaker:
    """Return the SQLAlchemy sessionmaker (overridable in tests)."""
    return SessionLocal


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session for a FastAPI request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
