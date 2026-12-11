from collections.abc import Callable
from typing import Optional, TypeVar

from candidate_key import CandidateKey

Candidate = TypeVar("Candidate")


def run_agent_loop(
    propose: Callable[[tuple[int, ...]], tuple[Candidate, ...]],
    rank: Callable[[tuple[Candidate, ...]], tuple[int, ...]],
    rounds: int,
    *,
    get_candidate_key: Optional[Callable[[Candidate], CandidateKey]] = None,
) -> list[tuple[int, ...]]:
    """Pass B's ranking to A and stop when consecutive candidate sets match.

    Without a key function, run all requested rounds.
    """
    if rounds < 1:
        raise ValueError("rounds must be at least 1")

    ranking: tuple[int, ...] = ()
    history: list[tuple[int, ...]] = []
    previous_keys: Optional[frozenset[CandidateKey]] = None
    for _ in range(rounds):
        candidates = propose(ranking)
        ranking = rank(candidates)
        history.append(ranking)

        if get_candidate_key is not None:
            current_keys = frozenset(get_candidate_key(candidate) for candidate in candidates)
            if current_keys == previous_keys:
                break
            previous_keys = current_keys
    return history
