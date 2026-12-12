from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Optional, TypeVar

from candidate_key import CandidateKey

Candidate = TypeVar("Candidate")
MAX_ROUNDS = 12
STABLE_ROUNDS = 4


@dataclass(frozen=True)
class ExperimentResult(Generic[Candidate]):
    final_candidates: tuple[Candidate, ...]
    rankings: tuple[tuple[int, ...], ...]


def run_experiment(
    propose: Callable[[tuple[int, ...]], tuple[Candidate, ...]],
    rank: Callable[[tuple[Candidate, ...]], tuple[int, ...]],
    *,
    get_candidate_key: Callable[[Candidate], CandidateKey],
) -> ExperimentResult[Candidate]:
    """Run the experiment and retain A's last submission for analysis."""
    ranking: tuple[int, ...] = ()
    rankings: list[tuple[int, ...]] = []
    previous_keys: Optional[frozenset[CandidateKey]] = None
    consecutive_rounds = 0

    for _ in range(MAX_ROUNDS):
        candidates = propose(ranking)
        current_keys = frozenset(get_candidate_key(candidate) for candidate in candidates)
        ranking = rank(candidates)
        rankings.append(ranking)

        if current_keys == previous_keys:
            consecutive_rounds += 1
        else:
            consecutive_rounds = 1
        if consecutive_rounds == STABLE_ROUNDS:
            break
        previous_keys = current_keys

    # todo 这里返回的东西真的是之后实验需要的吗？之后可能要改
    return ExperimentResult(final_candidates=candidates, rankings=tuple(rankings))
