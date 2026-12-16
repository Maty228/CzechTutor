from fastapi import APIRouter, status

from czechtutor.interfaces.api.dependencies import ApplicationDep, ConversationDep

from czechtutor.interfaces.api.schemas import (
    CreateSessionRequest,
    SessionResponse,
    ChatRequest,
    ChatResponse,
    MessageResponse,
    ConversationHistoryResponse,
)

router = APIRouter(
    prefix="/sessions",
    tags=["Conversations"],

)

@router.post(
    "",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_session(request: CreateSessionRequest, application: ApplicationDep) -> SessionResponse:
    """Start a new conversation session."""

    conversation = application.conversation

    session_id = conversation.start_session(application.metadata, learner_id=request.learner_id)

    session = conversation.get_session(session_id)

    return SessionResponse.from_domain(session)

@router.get(
    "/{session_id}",
    response_model=SessionResponse,
)
def get_session(session_id: str, conversation: ConversationDep) -> SessionResponse:
    """Retrieve information about a conversation session."""
    session = conversation.get_session(session_id)

    return SessionResponse.from_domain(session)

@router.post(
    "/{session_id}/messages",
    response_model=ChatResponse,
)
def send_message(session_id: str, request: ChatRequest, conversation: ConversationDep) -> ChatResponse:
    """Send a learner message and generate a tutor reply."""

    result = conversation.chat(session_id, request.utterance)

    return ChatResponse(reply=result.reply)

@router.get(
    "/{session_id}/messages",
    response_model=ConversationHistoryResponse,
)
def get_history(session_id: str, conversation: ConversationDep) -> ConversationHistoryResponse:
    history = conversation.get_history(session_id)

    messages = [
        MessageResponse(role=message.role, content=message.content)
        for message in history
        if message.role in ("user", "assistant")
    ]

    return ConversationHistoryResponse(session_id=session_id, messages=messages)

@router.post(
    "/{session_id}/end",
    response_model=SessionResponse,
)
def end_session(session_id: str, conversation: ConversationDep) -> SessionResponse:
    """End an active conversation session."""

    conversation.end_session(session_id)

    session = conversation.get_session(session_id)

    return SessionResponse.from_domain(session)