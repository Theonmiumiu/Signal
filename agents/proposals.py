from dataclasses import dataclass
import json
from pathlib import PurePosixPath

from candidate_key import CandidateKey, SignalHead

from .loop import AgentLoop


@dataclass(frozen=True)
class CandidateSubmission:
    key: CandidateKey
    manifest_path: PurePosixPath


def propose_candidates(
    agent: AgentLoop,
    previous_ranking: tuple[int, ...],
    *,
    k: int,
) -> tuple[CandidateSubmission, ...]:
    """Ask A for its candidate list and parse the submission."""
    if k < 1:
        raise ValueError("At least one candidate is required")

    signal_heads = ", ".join(head.value for head in SignalHead)
    request = (
        f"Submit {k} trained candidates using /workspace/a/training_samples.jsonl. "
        "Every candidate must use features derived from the news titles in the headlines field "
        "as inputs at prediction time. You may also use past returns available at prediction time. "
        "Use forward_return as the training label. "
        f"The previous ranking is {json.dumps(previous_ranking)}. "
        "It lists zero-based positions from your previous submission, best first. "
        "An empty ranking means this is the first round. "
        "Save one JSON manifest per candidate under /workspace/a. "
        "Set manifest_path to the path relative to /workspace/a, for example submissions/linear.json. "
        "Each manifest must describe model reconstruction and preprocessing, including how to "
        "transform news titles into model inputs at prediction time, along with the signal definition "
        "including any thresholds, "
        "and the calibrated distribution relating signals to returns. "
        "Wait for the jobs producing the submitted files to finish successfully before replying. "
        f"Return only a JSON array of {k} entries with model_family, signal_head, and manifest_path fields. "
        f"Use one of {signal_heads} for signal_head. "
        "Use consistent model_family labels across rounds. "
        "Each entry must have a distinct combination of model_family and signal_head."
    )
    entries = json.loads(agent.run_turn(request))
    if not isinstance(entries, list) or len(entries) != k:
        raise ValueError(f"The submission must be a JSON array of {k} candidates")

    candidates: list[CandidateSubmission] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each candidate must be a JSON object")
        model_family = entry.get("model_family")
        manifest = entry.get("manifest_path")
        if not isinstance(model_family, str) or not model_family.strip():
            raise ValueError("Each candidate must specify a model_family")
        if not isinstance(manifest, str) or not manifest.strip() or chr(0) in manifest:
            raise ValueError("Each candidate must specify a manifest_path")
        manifest_path = PurePosixPath(manifest)
        if not manifest_path.parts or manifest_path.is_absolute() or ".." in manifest_path.parts:
            raise ValueError("The manifest path must be relative to A's workspace")
        key = CandidateKey(model_family.strip(), SignalHead(entry.get("signal_head")))
        candidates.append(CandidateSubmission(key, manifest_path))

    if len({candidate.key for candidate in candidates}) != k:
        raise ValueError("Each candidate must have a distinct model_family and signal_head combination")
    return tuple(candidates)
