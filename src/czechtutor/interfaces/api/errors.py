from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from czechtutor.domain.errors import (
    LearnerNotFoundError,
    SessionNotFoundError,
    SessionClosedError,
    SessionBusyError,
    InvalidUtteranceError,
)
from czechtutor.services.tutor import TutorGenerationError

ERROR_RESPONSES = {
    LearnerNotFoundError: (
        status.HTTP_404_NOT_FOUND,
        "Learner not found",
    ),
    SessionNotFoundError: (
        status.HTTP_404_NOT_FOUND,
        "Session not found",
    ),
    SessionClosedError: (
        status.HTTP_409_CONFLICT,
        "Session is closed",
    ),
    SessionBusyError: (
        status.HTTP_409_CONFLICT,
        "Session is busy",
    ),
    InvalidUtteranceError: (
        422,
        "Utterance must not be empty",
    ),
    TutorGenerationError: (
        status.HTTP_502_BAD_GATEWAY,
        "Tutor could not generate a response",
    ),
}

async def application_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Convert a known application error into an HTTP response."""
    status_code, detail = ERROR_RESPONSES[type(exc)]

    return JSONResponse(
        status_code=status_code,
        content={"detail": detail},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register application-specific HTTP error handlers."""

    for exception_type in ERROR_RESPONSES:
        app.add_exception_handler(exception_type, application_error_handler)
