"""Shared pytest fixtures for PRPilot tests."""

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.db.models import Base
from app.db.session import get_db, get_session_factory
from app.main import app

TEST_WEBHOOK_SECRET = "test-webhook-secret-123"


@pytest.fixture()
def db_session_factory() -> Generator[sessionmaker, None, None]:
    """Create a fresh in-memory SQLite sessionmaker for each test."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    try:
        yield TestingSessionLocal
    finally:
        Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def db_session(db_session_factory: sessionmaker) -> Generator[Session, None, None]:
    """Create a SQLAlchemy session from the test sessionmaker."""
    session = db_session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def client(
    db_session: Session,
    db_session_factory: sessionmaker,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the test DB and test settings."""

    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    def override_get_session_factory() -> sessionmaker:
        return db_session_factory

    def override_get_settings() -> Settings:
        return Settings(
            github_webhook_secret=TEST_WEBHOOK_SECRET,
            database_url="sqlite://",
            app_env="test",
        )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_session_factory] = override_get_session_factory
    app.dependency_overrides[get_settings] = override_get_settings

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
