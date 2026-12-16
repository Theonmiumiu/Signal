from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from .loop import Message


def append_message(path: Path, message: Message) -> None:
    """Append one timestamped message to the agent's UTF-8 JSONL transcript."""
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **asdict(message)}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
