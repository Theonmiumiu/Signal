from dataclasses import dataclass
from enum import Enum


class SignalHead(str, Enum):
    TAIL_EVENT = "tail_event"
    RANGE = "range"
    LEVEL = "level"


@dataclass(frozen=True)
class CandidateKey:
    """Identify a candidate by model family and output head."""

    model_family: str
    signal_head: SignalHead
