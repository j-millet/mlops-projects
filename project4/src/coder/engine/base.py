import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable

from coder.core.context import Role, Message
from coder.tool.base import Tool


class BaseEngine(ABC):
    """
    Base class for all engines.
    """

    STREAMING_SUPPORTED = False

    def __init__(
        self,
        model: str,
    ):
        self.model = model
        self.tools = {}

    def set_tools(self, tools: list[Tool]):
        """
        Set the tools for the engine.
        """
        self.tools = {tool.__class__.__name__: tool for tool in tools}

    @abstractmethod
    def generate(
        self,
        context: list[Message],
        on_generate_callback: Callable[[Role, str, uuid.UUID], None] = lambda role, content, message_id: None,
    ) -> Message:
        """
        Generate output based on the context.
        """
