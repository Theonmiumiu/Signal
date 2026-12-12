from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI

from .loop import Message


def call_model(messages: tuple[Message, ...]) -> str:
    """Send the agent's messages and return the model's text reply."""
    config = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
    settings: dict[str, str] = {}
    for name in ("BASE_URL", "API_KEY", "MODEL_NAME", "TEMPERATURE", "TOP_P"):
        value = config.get(name)
        if not value or not value.strip():
            raise ValueError(f"Missing {name} in .env")
        settings[name] = value

    with OpenAI(base_url=settings["BASE_URL"], api_key=settings["API_KEY"]) as client:
        completion = client.chat.completions.create(
            model=settings["MODEL_NAME"],
            messages=[{"role": message.role, "content": message.content} for message in messages],
            temperature=float(settings["TEMPERATURE"]),
            top_p=float(settings["TOP_P"]),
        )

    reply = completion.choices[0].message.content if completion.choices else None
    if not reply or not reply.strip():
        raise ValueError("The model returned no text")
    return reply
