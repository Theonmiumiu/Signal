from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI, omit

from .loop import Message, Tool, ToolCall


def call_model(
    messages: tuple[Message, ...],
    *,
    tools: tuple[Tool, ...] = (),
) -> Message:
    """Return the assistant message with any reasoning and tool calls."""
    config = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
    settings: dict[str, str] = {}
    for name in ("BASE_URL", "API_KEY", "MODEL_NAME", "TEMPERATURE", "TOP_P"):
        value = config.get(name)
        if not value or not value.strip():
            raise ValueError(f"Missing {name} in .env")
        settings[name] = value

    request_messages = []
    for message in messages:
        payload: dict[str, object] = {"role": message.role, "content": message.content}
        if message.role == "assistant" and message.reasoning_content is not None:
            payload["reasoning_content"] = message.reasoning_content
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in message.tool_calls
            ]
        if message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id
        request_messages.append(payload)

    tool_definitions = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]

    with OpenAI(base_url=settings["BASE_URL"], api_key=settings["API_KEY"]) as client:
        completion = client.chat.completions.create(
            model=settings["MODEL_NAME"],
            messages=request_messages,
            tools=tool_definitions if tools else omit,
            temperature=float(settings["TEMPERATURE"]),
            top_p=float(settings["TOP_P"]),
        )

    if not completion.choices:
        raise ValueError("The model returned no text")
    reply = completion.choices[0].message
    calls = []
    for call in reply.tool_calls or ():
        if call.type != "function":
            raise ValueError("The model requested an unsupported tool type")
        calls.append(ToolCall(call.id, call.function.name, call.function.arguments))
    content = reply.content or ""
    if not calls and not content.strip():
        raise ValueError("The model returned no text")
    return Message(
        "assistant",
        content,
        tool_calls=tuple(calls),
        reasoning_content=getattr(reply, "reasoning_content", None),
    )
