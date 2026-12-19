import inspect
import uuid
from collections.abc import Callable

from ollama import Message as OllamaMessage
from ollama import chat

from coder.core.context import Message, Role, ToolCall

from .base import BaseEngine


class OllamaEngine(BaseEngine):
    STREAMING_SUPPORTED = True

    def __init__(
        self,
        model: str = "qwen3",
    ):
        super().__init__(model)
        self._set_thinking = self._is_model_thinking()

    def set_tools(self, tools: list):
        """
        Set the tools for the engine.
        """
        super().set_tools(tools)
        self._tools_list = [tool.to_callable() for tool in self.tools.values()] if self.tools else []
        # for tool in self._tools_list:
        #     print(f"Tool '{tool.__name__}' is available for the model. with signature: {inspect.signature(tool)}")

    def _is_model_thinking(self) -> bool:
        try:
            chat(model=self.model, messages=[], think=True, stream=False)
            return True
        except Exception:
            return False

    def _convert_role(self, role: Role) -> str:
        return {
            Role.SYSTEM: "system",
            Role.USER: "user",
            Role.MODEL: "assistant",
            Role.TOOL_RESULT: "function_call",
        }.get(role, role)

    def _convert_message(self, message: Message) -> OllamaMessage:
        """
        Convert a Message instance to an OllamaMessage instance.
        """
        return OllamaMessage.model_validate(
            {
                "role": self._convert_role(message.role),
                "content": message.content,
                "tool_calls": [
                    {
                        "function": {
                            "name": tool_call.name,
                            "arguments": tool_call.arguments,
                        }
                    }
                    for tool_call in message.tool_calls
                ],
                "thinking": message.thinking,
            }
        )

    def generate(
        self,
        context: list[Message],
        on_generate_callback: Callable[[Role, str, uuid.UUID], None] = lambda *args: None,
    ) -> Message:
        """
        Generate output using the Ollama engine.
        """
        # Implement the logic to generate output using the Ollama engine
        # This is a placeholder implementation and should be replaced with actual logic
        model_stream = chat(
            self.model,
            [self._convert_message(message) for message in context],
            tools=self._tools_list,
            think=self._set_thinking,
            stream=True,
        )

        message_id = uuid.uuid4()

        role = Role.MODEL
        think = ""
        content = ""
        tool_calls = []

        for i, chunk in enumerate(model_stream):
            if chunk.message.thinking:
                think += chunk.message.thinking
                on_generate_callback(Role.THINKING, chunk.message.thinking, message_id)
            elif chunk.message.content:
                content += chunk.message.content
                on_generate_callback(role, chunk.message.content, message_id)
            elif chunk.message.tool_calls:
                tool_calls.extend(
                    [
                        ToolCall(
                            name=tool_call.function.name,
                            arguments=tool_call.function.arguments,
                        )
                        for tool_call in chunk.message.tool_calls
                    ]
                )

        return Message(role=role, content=content, tool_calls=tool_calls, thinking=think)
