from dataclasses import dataclass
import json
from pathlib import PurePosixPath

from candidate_key import CandidateKey, SignalHead

from .loop import AgentLoop
from .sandbox import DockerSandbox

SIGNAL_HEADS = ", ".join(head.value for head in SignalHead)


@dataclass(frozen=True)
class CandidateSubmission:
    key: CandidateKey
    model_path: PurePosixPath


def propose_candidates(
    agent: AgentLoop,
    previous_ranking: tuple[int, ...],
    *,
    k: int,
    sandbox: DockerSandbox,
) -> tuple[CandidateSubmission, ...]:
    """Ask A for complete models and return the paths available to B."""
    if k < 1:
        raise ValueError("At least one candidate is required")

    request = (
        f"Submit {k} trained candidates using /workspace/a/training_samples.jsonl. "
        "Every candidate must use features derived from the news titles in the headlines field "
        "as inputs at prediction time. You may also use past returns available at prediction time. "
        "Use forward_return as the training label. "
        f"The previous ranking is {json.dumps(previous_ranking)}. "
        "It lists zero-based positions from your previous submission, best first. "
        "An empty ranking means this is the first round. "
        "Save one complete, fitted model file per candidate under /workspace/a/submissions/. "
        "Use a new file for each revision. Published files become read-only. "
        "Include the fitted headline preprocessing, predictor, signal head, any thresholds, "
        "and the calibrated distribution relating signals to returns. "
        "Verify that each file loads and predicts in a fresh Python process using just that file "
        "and the installed libraries. Finish saving the models and ensure all your processes, "
        "including other experiments, have exited before submitting. "
        "Set model_path relative to /workspace/a, for example submissions/linear.pkl. "
        f"Return only a JSON array of {k} entries with model_family, signal_head, and model_path fields. "
        f"Use one of {SIGNAL_HEADS} for signal_head. "
        "Use consistent model_family labels across rounds. "
        "Each entry must have a distinct combination of model_family and signal_head."
    )
    corrections_left = 2
    while True:
        reply = agent.run_turn(request)
        try:
            candidates = _parse_candidates(reply, k)
            sandbox.require_idle("a")
            paths = sandbox.publish_models(tuple(candidate.model_path for candidate in candidates))
        except ValueError as error:
            if corrections_left == 0:
                raise
            corrections_left -= 1
            request = f"Submission rejected. {error}. Correct the error and resubmit all {k} entries."
            continue
        return tuple(CandidateSubmission(candidate.key, path) for candidate, path in zip(candidates, paths))


def _parse_candidates(reply: str, k: int) -> tuple[CandidateSubmission, ...]:
    entries = json.loads(reply)
    if not isinstance(entries, list) or len(entries) != k:
        raise ValueError(f"The submission must be a JSON array of {k} candidates")

    candidates: list[CandidateSubmission] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Candidate [{index}] must be a JSON object")
        model_family = entry.get("model_family")
        if not isinstance(model_family, str) or not model_family.strip():
            raise ValueError(f"Candidate [{index}].model_family must be a nonempty string")
        try:
            head = SignalHead(entry.get("signal_head"))
        except ValueError:
            raise ValueError(f"Candidate [{index}].signal_head must be one of {SIGNAL_HEADS}") from None

        field = f"Candidate [{index}].model_path"
        path = entry.get("model_path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{field} must be a nonempty string")
        if chr(0) in path:
            raise ValueError(f"{field} contains a null character")
        model_path = PurePosixPath(path)
        if model_path.is_absolute():
            raise ValueError(f"{field} is absolute. Use a path relative to /workspace/a")
        if ".." in model_path.parts:
            raise ValueError(f"{field} must not contain '..'")
        if len(model_path.parts) < 2 or model_path.parts[0] != "submissions":
            raise ValueError(f"{field} must name a model file under submissions/")
        key = CandidateKey(model_family.strip(), head)
        candidates.append(CandidateSubmission(key, model_path))

    if len({candidate.key for candidate in candidates}) != k:
        raise ValueError("Each candidate must have a distinct model_family and signal_head combination")
    if len({candidate.model_path for candidate in candidates}) != k:
        raise ValueError("Each candidate must have its own model file")
    return tuple(candidates)
