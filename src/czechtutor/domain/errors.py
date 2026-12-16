
class CzechTutorError(Exception):
    """Base exception for application-level errors."""


class LearnerNotFoundError(CzechTutorError):
    """The requested learner does not exist."""


class SessionNotFoundError(CzechTutorError):
    """The requested session does not exist."""


class SessionClosedError(CzechTutorError):
    """The session has already been closed."""


class SessionBusyError(CzechTutorError):
    """Another operation is running in this session."""


class InvalidUtteranceError(CzechTutorError):
    """The learner utterance is invalid."""
