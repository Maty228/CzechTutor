from fastapi import APIRouter, HTTPException, status

from czechtutor.domain.learner import LearnerProfile
from czechtutor.interfaces.api.dependencies import ConversationDep
from czechtutor.interfaces.api.schemas import LearnerProfileSchema, LearnerResponse

router = APIRouter(
    prefix="/learners",
    tags=["Learners"],
)

def parse_profile(schema: LearnerProfileSchema) -> LearnerProfile:
    """Convert and validate a learner profile."""

    try:
        return schema.to_domain()
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

@router.post("", response_model=LearnerResponse, status_code=status.HTTP_201_CREATED)
def create_learner(request: LearnerProfileSchema, conversation: ConversationDep) -> LearnerResponse:
    """Create a new learner profile."""

    profile = parse_profile(request)
    learner_id = conversation.create_learner(profile)

    return LearnerResponse(learner_id=learner_id, profile=LearnerProfileSchema.from_domain(profile))

@router.get("/{learner_id}", response_model=LearnerResponse)
def get_learner(learner_id: str, conversation: ConversationDep) -> LearnerResponse:
    """Retrieve an existing learner profile."""
    profile = conversation.get_learner_profile(learner_id)

    return LearnerResponse(learner_id=learner_id, profile=LearnerProfileSchema.from_domain(profile))

@router.put("/{learner_id}", response_model=LearnerResponse)
def update_learner(learner_id: str, request: LearnerProfileSchema, conversation: ConversationDep) -> LearnerResponse:
    """Replace and existing learner profile."""
    profile = parse_profile(request)

    conversation.update_learner_profile(learner_id, profile)

    return LearnerResponse(learner_id=learner_id, profile=LearnerProfileSchema.from_domain(profile))


