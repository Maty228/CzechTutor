from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from czechtutor.bootstrap import Application, build_application
from czechtutor.interfaces.api.errors import register_exception_handlers
from czechtutor.interfaces.api.routes.learners import router as learners_router
from czechtutor.interfaces.api.routes.sessions import router as sessions_router


PREFIX = "/api/v1"
def create_app(application_factory: Callable[[], Application] = build_application) -> FastAPI:
    """Create the CzechTutor HTTP application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        application = application_factory()
        app.state.application = application

        try:
            yield
        finally:
            try:
                application.close()
            finally:
                del app.state.application

    app = FastAPI(
        title="CzechTutor API",
        description="Conversational Czech language tutor with lexical substitution detection.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["System"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    register_exception_handlers(app)

    app.include_router(learners_router, prefix=PREFIX)

    app.include_router(sessions_router, prefix=PREFIX)

    return app

