import json

from .loop import AgentLoop
from .proposals import CandidateSubmission
from .sandbox import DockerSandbox


def rank_candidates(
    agent: AgentLoop,
    candidates: tuple[CandidateSubmission, ...],
    *,
    sandbox: DockerSandbox,
) -> tuple[int, ...]:
    """Ask B to evaluate the published models and return their indices, best first."""
    k = len(candidates)
    if k == 0:
        raise ValueError("At least one candidate is required for ranking")

    models = [
        {
            "index": index,
            "model_family": candidate.key.model_family,
            "signal_head": candidate.key.signal_head.value,
            "model_path": str(candidate.model_path),
        }
        for index, candidate in enumerate(candidates)
    ]
    instructions = (
        f"Return only a JSON array of {k} integer indices, best first. "
        f"Include each index from 0 to {k - 1} exactly once."
    )
    request = (
        "Use Bash to load each fitted model and backtest it separately on the same dates "
        "in /workspace/b/validation_samples.jsonl. Keep the models and calibrations fixed. "
        "Use each day's headlines and only information available by 08:30 that day. "
        "A historical return is available only after both underlying intraday VWAPs are known. "
        "The previous trading day's forward_return still requires today's intraday VWAP. "
        "Use the model's signal and calibrated return distribution to choose a position "
        "before applying that row's forward_return to measure performance. "
        "Apply the risk preferences and evaluation rule in your system instructions "
        "consistently across candidates and rounds. Complete all evaluations and ensure "
        "all your processes have exited before submitting. "
        f"{instructions} Candidates in submission order follow.\n{json.dumps(models, ensure_ascii=False)}"
    )
    corrections_left = 2
    while True:
        reply = agent.run_turn(request)
        try:
            ranking = _parse_ranking(reply, k)
            sandbox.require_idle("b")
            return ranking
        except ValueError as error:
            if corrections_left == 0:
                raise
            corrections_left -= 1
            request = f"Ranking rejected. {error}. {instructions}"


def _parse_ranking(reply: str, k: int) -> tuple[int, ...]:
    ranking = json.loads(reply)
    if not isinstance(ranking, list) or len(ranking) != k:
        raise ValueError(f"Expected a JSON array with {k} entries")
    for position, index in enumerate(ranking):
        if type(index) is not int:
            raise ValueError(f"Ranking entry [{position}] must be an integer")
        if not 0 <= index < k:
            raise ValueError(f"Ranking entry [{position}] is outside the range 0 to {k - 1}")
    if len(set(ranking)) != k:
        raise ValueError("The ranking contains duplicate indices")
    return tuple(ranking)
