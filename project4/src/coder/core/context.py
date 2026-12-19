import uuid
from enum import StrEnum

from pydantic import BaseModel, Field


class Role(StrEnum):
    """Enum for element types."""

    SYSTEM = "system"
    USER = "user"
    THINKING = "thinking"
    MODEL = "model"
    TOOL_RESULT = "tool_result"


class ToolCall(BaseModel):
    name: str
    arguments: dict
    metadata: dict = Field(default_factory=dict)


class Message(BaseModel):
    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    role: Role
    thinking: str | None = None
    content: str | None = None
    tool_name: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
