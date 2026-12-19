import uuid
from collections.abc import Callable

from coder.core.context import Message, Role
from coder.engine.base import BaseEngine
from coder.tool.base import Tool


class Agent:
    def __init__(
        self,
        system_prompt: str,
        engine: BaseEngine,
        tools: list[Tool] | None = None,
        max_loops: int = 10,
        per_message_callback: Callable[[Role, str, uuid.UUID], None] | None = None,
    ):
        self.engine = engine

        self.engine.set_tools(tools or [])
        self.tools = {tool.__class__.__name__: tool for tool in tools} if tools else {}

        self.system_prompt = system_prompt
        self.context = []

        self.loops = 0
        self.max_loops = max_loops

        self.per_message_callback = per_message_callback

        self._add_message(Message(role=Role.SYSTEM, content=system_prompt))

    def _add_message(self, message: Message, handle_callback: bool = True):
        """
        Add a message to the context and handle the callback.
        """
        if self.per_message_callback and handle_callback:
            content = message.content if not "user_message" in message.metadata else message.metadata["user_message"]
            self.per_message_callback(message.role, content or "", message.id)
        self.context.append(message)

    def run(self, prompt: str):
        """
        Run the agent with the given prompt.
        """
        # Add user prompt to context
        self._add_message(Message(role=Role.USER, content=prompt))

        # Run the agent until it decides to stop
        while self.run_single():
            self.loops += 1
            if self.loops == self.max_loops - 1:
                self._add_message(
                    Message(
                        role=Role.SYSTEM,
                        content="You are reaching the maximum number of loops. Please provide a final response.",
                    )
                )
            if self.loops >= self.max_loops:
                break

    def run_single(self) -> bool:
        """
        Run the agent with the given context.
        Returns True if the agent should continue running, False otherwise.
        """
        # Generate model response
        model_response = self.engine.generate(
            self.context,
            on_generate_callback=self.per_message_callback or (lambda *args: None),
        )
        self._add_message(model_response, handle_callback=False)

        # Execute tool calls
        for tool_call in model_response.tool_calls or []:
            tool = self.tools.get(tool_call.name)
            if tool:
                try:
                    message = tool.execute(**tool_call.arguments)
                    message.metadata = message.metadata | tool_call.metadata
                    self._add_message(message)
                except Exception as e:
                    self._add_message(
                        Message(
                            role=Role.TOOL_RESULT,
                            tool_name=tool_call.name,
                            content=f"Error executing tool '{tool_call.name}': {str(e)}",
                        )
                    )
            else:
                self._add_message(Message(role=Role.TOOL_RESULT, tool_name=tool_call.name, content=f"Tool '{tool_call.name}' not found."))

        return bool(model_response.tool_calls)
