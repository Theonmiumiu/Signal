from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Generic, Optional, TypeVar
from uuid import uuid4

from candidate_key import CandidateKey
from market_data.samples import write_samples

Candidate = TypeVar("Candidate")
MAX_ROUNDS = 12
STABLE_ROUNDS = 4


@dataclass(frozen=True)
class ExperimentResult(Generic[Candidate]):
    final_candidates: tuple[Candidate, ...]
    rankings: tuple[tuple[int, ...], ...]


def prepare_experiment_samples(
    price_path: Path,
    news_path: Path,
    output_root: Path,
    *,
    training_period: tuple[date, date],
    validation_period: tuple[date, date],
) -> tuple[Path, Path]:
    """Prepare both datasets and return their paths in training, validation order."""
    training_start, training_end = training_period
    validation_start, validation_end = validation_period
    if not training_start <= training_end < validation_start <= validation_end:
        raise ValueError("Training and validation must be valid date ranges with training before validation")

    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"samples-{uuid4().hex}"
    with TemporaryDirectory(dir=output_root) as directory:
        draft = Path(directory) / "samples"
        training = write_samples(
            price_path, news_path, draft / "training_samples.jsonl",
            start=training_start, end=training_end,
        )
        validation = write_samples(
            price_path, news_path, draft / "validation_samples.jsonl",
            start=validation_start, end=validation_end,
        )
        draft.rename(destination)

    return destination / training.name, destination / validation.name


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
