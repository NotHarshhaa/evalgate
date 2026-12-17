"""FastAPI application factory and lifespan management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession

from evalgate import __version__
from evalgate.api.routes import get_db_session, router
from evalgate.storage.db import create_engine_and_session, get_session, init_db


def create_app(database_url: str | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    engine, session_factory = create_engine_and_session(database_url)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await init_db(engine)
        yield
        await engine.dispose()

    application = FastAPI(
        title="EvalGate API",
        description="Automated LLM & RAG Evaluation Framework with Regression Tracking and CI/CD Quality Gates.",
        version=__version__,
        lifespan=lifespan,
    )

    async def _override_session() -> AsyncIterator[AsyncSession]:
        async with get_session(session_factory) as session:
            yield session

    application.dependency_overrides[get_db_session] = _override_session
    application.include_router(router)
    return application


app = create_app()
