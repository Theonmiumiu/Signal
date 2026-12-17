from collections.abc import Callable
from dataclasses import dataclass
import json
from typing import Literal, Optional, Union

MAX_MODEL_CALLS_PER_TURN = 128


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
    reasoning_content: Optional[str] = None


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
        on_message: Optional[Callable[[Message], None]] = None,
        max_model_calls_per_turn: int = MAX_MODEL_CALLS_PER_TURN,
    ) -> None:
        if max_model_calls_per_turn < 1:
            raise ValueError("The model call limit must be positive")
        self._max_model_calls_per_turn = max_model_calls_per_turn
        self._call_model = call_model
        self._tools = {tool.name: tool for tool in tools}
        self._on_message = on_message
        self._messages = (self._record(Message("system", system_prompt)),)

    def _record(self, message: Message) -> Message:
        """Record each new message immediately, even if the turn later fails."""
        if self._on_message is not None:
            self._on_message(message)
        return message

    def run_turn(self, user_input: str) -> str:
        """Execute requested tools and save the completed turn."""
        messages = [*self._messages, self._record(Message("user", user_input))]
        options = {"tools": tuple(self._tools.values())} if self._tools else {}
        for _ in range(self._max_model_calls_per_turn):
            reply = self._call_model(tuple(messages), **options)
            if isinstance(reply, str):
                reply = Message("assistant", reply)
            messages.append(self._record(reply))
            if not reply.tool_calls:
                self._messages = tuple(messages)
                return reply.content

            for call in reply.tool_calls:
                result = self._run_tool(call)
                messages.append(self._record(result))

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
