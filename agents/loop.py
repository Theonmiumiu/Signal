from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


class AgentLoop:
    """Run model calls with a separate message history for each agent."""

    def __init__(
        self,
        system_prompt: str,
        call_model: Callable[[tuple[Message, ...]], str],
    ) -> None:
        self._call_model = call_model
        self._messages = (Message("system", system_prompt),)

    def run_turn(self, user_input: str) -> str:
        """Save the input and reply together after a successful call."""
        messages = (*self._messages, Message("user", user_input))
        reply = self._call_model(messages)
        self._messages = (*messages, Message("assistant", reply))
        return reply
