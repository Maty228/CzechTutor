from typing import Annotated

from fastapi import Depends, Request

from czechtutor.bootstrap import Application
from czechtutor.application.conversation import ConversationService

def get_application(request: Request) -> Application:
    """Return the shared CzechTutor application."""

    return request.app.state.application

ApplicationDep = Annotated[
    Application,
    Depends(get_application),
]

def get_conversation_service(application: ApplicationDep) -> ConversationService:
    """Return the shared conversation service."""

    return application.conversation

ConversationDep = Annotated[
    ConversationService,
    Depends(get_conversation_service),
]