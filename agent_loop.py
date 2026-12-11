from collections.abc import Callable
from typing import TypeVar

Candidate = TypeVar("Candidate")


def run_agent_loop(
    propose: Callable[[tuple[int, ...]], tuple[Candidate, ...]],
    rank: Callable[[tuple[Candidate, ...]], tuple[int, ...]],
    rounds: int,
) -> list[tuple[int, ...]]:
    """Pass B's ordered candidate indices to A, starting with no ranking."""
    if rounds < 1:
        raise ValueError("rounds must be at least 1")

    ranking: tuple[int, ...] = ()
    history: list[tuple[int, ...]] = []
    for _ in range(rounds):
        candidates = propose(ranking)
        ranking = rank(candidates)
        history.append(ranking)
    return history
