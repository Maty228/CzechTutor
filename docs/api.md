# CzechTutor HTTP API

## Overview

CzechTutor exposes a versioned REST API for managing learner profiles and conducting personalized Czech conversations.

API version: `v1`

Development base URL: `http://127.0.0.1:8000`

Interactive documentation: `/docs`

OpenAPI specification: `/openapi.json`

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Server health |
| POST | `/api/v1/learners` | Create a learner |
| GET | `/api/v1/learners/{learner_id}` | Retrieve a learner |
| PUT | `/api/v1/learners/{learner_id}` | Replace a learner profile |
| POST | `/api/v1/sessions` | Start a conversation |
| GET | `/api/v1/sessions/{session_id}` | Retrieve session information |
| POST | `/api/v1/sessions/{session_id}/messages` | Generate a tutor reply |
| GET | `/api/v1/sessions/{session_id}/messages` | Retrieve conversation history |
| POST | `/api/v1/sessions/{session_id}/end` | End a conversation |

## Conversation lifecycle

1. Create a learner profile, if personalization is required.
2. Start a conversation using the learner identifier.
3. Send learner utterances and receive tutor replies.
4. Retrieve conversation history when necessary.
5. End the conversation.

Sessions retain an immutable snapshot of the learner profile created at session initialization. Subsequent learner profile updates affect newly created sessions.

Ended sessions remain readable but no longer accept new messages.

## Error handling

| HTTP status | Meaning |
|---|---|
| 200 | Successful operation |
| 201 | Resource created |
| 404 | Unknown learner or session |
| 409 | Session is busy or closed |
| 422 | Invalid input |
| 502 | Tutor generation failed |
| 500 | Unexpected internal error |

Detector failures do not necessarily interrupt conversation generation. The tutor attempts to continue without lexical analysis.

## Concurrency

Only one conversation turn or closing operation may execute within a session at a time.

Conflicting requests return HTTP 409. Independent sessions can execute concurrently within a single server process.

History reads return the currently stored complete conversation turns.

## Development limitations

The current API is intended for local development and research prototyping.

- Authentication and authorization are not implemented.
- Learner profiles, session state and conversation history are stored in memory.
- Research logs are persisted as JSON files but are not used to restore application state.
- Only a single server process is supported.
- Message streaming and idempotency are not implemented.
- The API must not be exposed publicly before production security measures are implemented.