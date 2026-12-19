import json
import os
from functools import reduce
from time import perf_counter

from google import genai
from google.genai import types

from coder.core.context import Message, Role, ToolCall
from coder.tool.base import Tool

from .base import BaseEngine


class GoogleEngine(BaseEngine):
    STREAMING_SUPPORTED = False

    def __init__(
        self,
        model: str,
    ):
        super().__init__(model)
        self.client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
        self._tool_definitions = []
        self.last_response_duration: float | None = None
        self.last_input_tokens: int | None = None
        self.last_output_tokens: int | None = None
        self.last_response_has_text = False
        self.response_count = 0

    def set_tools(self, tools: list[Tool]):
        """
        Set the tools available for the engine.
        """
        super().set_tools(tools)
        self._tool_definitions = [self._convert_tool(tool) for tool in tools]

    def _convert_tool(self, tool: Tool) -> dict:
        """
        Convert a Tool object to a dictionary format suitable for the Google API.
        """
        tool_func = tool.to_callable()

        return {
            "type": "function",
            **types.FunctionDeclaration.from_callable(
                callable=tool_func,
                client=self.client,
            ).to_json_dict(),
        }

    def _convert_role(self, role: Role) -> str:
        """
        Convert a Role enum to a string format suitable for the Google API.
        """
        return {
            Role.USER: "user_input",
            Role.MODEL: "assistant",
            Role.SYSTEM: "user_input",
            Role.TOOL_RESULT: "function_result",
        }.get(role, "unknown")

    def _convert_message(self, message: Message) -> list[dict]:
        """
        Convert a Message object to a dictionary format suitable for the Google API.
        """
        if "gemini_steps" in message.metadata:
            return message.metadata["gemini_steps"]
        if message.role == Role.TOOL_RESULT:
            return [
                {
                    "type": "function_result",
                    "name": message.tool_name,
                    "call_id": message.metadata.get("gemini_call_id", ""),
                    "result": [{"type": "text", "text": json.dumps(message.content)}],
                }
            ]
        return [
            {
                "type": self._convert_role(message.role),
                "content": [
                    {
                        "type": "text",
                        "text": message.content,
                    }
                ],
            }
        ]

    def generate(
        self,
        context: list[Message],
        on_generate_callback=lambda role, content, message_id: None,
    ) -> Message:
        """
        Generate output based on the context.
        """

        started_at = perf_counter()
        interaction = self.client.interactions.create(
            model=self.model,
            input=reduce(lambda acc, msg: acc + self._convert_message(msg), context, []),
            tools=self._tool_definitions,
            store=False,
        )

        thoughts = ""
        content = ""
        tool_calls = []
        for step in interaction.steps:
            if step.type == "model_output":
                content += step.content[0].text
            elif step.type == "function_call":
                tool_name = step.name
                arguments = step.arguments
                tool_calls.append(ToolCall(name=tool_name, arguments=arguments, metadata={"gemini_call_id": step.id}))
            elif step.type == "thought":
                thoughts += step.summary or ""

        self.last_response_duration = perf_counter() - started_at
        usage = getattr(interaction, "usage", None)
        self.last_input_tokens = getattr(usage, "total_input_tokens", None)
        self.last_output_tokens = getattr(usage, "total_output_tokens", None)
        self.last_response_has_text = bool(content)
        self.response_count += 1

        if thoughts:
            on_generate_callback(Role.THINKING, thoughts, interaction.id)

        if content:
            on_generate_callback(Role.MODEL, content, interaction.id)

        return Message(
            role=Role.MODEL,
            content=content,
            thinking=thoughts,
            tool_calls=tool_calls,
            metadata={"gemini_steps": interaction.steps},
        )
