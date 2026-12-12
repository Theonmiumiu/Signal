from collections.abc import Callable
from dataclasses import dataclass
import json
from typing import Literal, Optional, Union

MAX_MODEL_CALLS_PER_TURN = 8


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: Optional[str] = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, object]
    run: Callable[..., str]


class AgentLoop:
    """Run model calls with a separate message history for each agent."""

    def __init__(
        self,
        system_prompt: str,
        call_model: Callable[..., Union[str, Message]],
        *,
        tools: tuple[Tool, ...] = (),
    ) -> None:
        self._call_model = call_model
        self._tools = {tool.name: tool for tool in tools}
        self._messages = (Message("system", system_prompt),)

    def run_turn(self, user_input: str) -> str:
        """Execute requested tools and save the completed turn."""
        messages = [*self._messages, Message("user", user_input)]
        options = {"tools": tuple(self._tools.values())} if self._tools else {}
        for _ in range(MAX_MODEL_CALLS_PER_TURN):
            reply = self._call_model(tuple(messages), **options)
            if isinstance(reply, str):
                reply = Message("assistant", reply)
            messages.append(reply)
            if not reply.tool_calls:
                self._messages = tuple(messages)
                return reply.content

            for call in reply.tool_calls:
                messages.append(self._run_tool(call))

        raise RuntimeError("The model exceeded the per-turn call limit")

    def _run_tool(self, call: ToolCall) -> Message:
        try:
            tool = self._tools.get(call.name)
            if tool is None:
                raise ValueError("Tool is not available to this agent")
            arguments = json.loads(call.arguments)
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
            result = tool.run(**arguments)
        except (TypeError, ValueError) as error:
            result = json.dumps({"error": str(error)}, ensure_ascii=False)

        return Message("tool", result, tool_call_id=call.id)
