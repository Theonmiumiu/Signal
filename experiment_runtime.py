from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from functools import partial
from pathlib import Path

from agents.loop import AgentLoop
from agents.proposals import CandidateSubmission, propose_candidates
from agents.rankings import rank_candidates
from agents.runtime import create_agent_loops
from agents.sandbox import DockerSandbox
from experiment import ExperimentResult, prepare_experiment_samples, run_experiment


@dataclass(frozen=True)
class ExperimentRuntime:
    agent_a: AgentLoop
    agent_b: AgentLoop
    sandbox: DockerSandbox

    def run(self, *, k: int) -> ExperimentResult[CandidateSubmission]:
        """Run all rounds with the same two agents and their shared sandbox."""
        return run_experiment(
            propose=partial(propose_candidates, self.agent_a, k=k, sandbox=self.sandbox),
            rank=partial(rank_candidates, self.agent_b),
            get_candidate_key=lambda candidate: candidate.key,
        )


@contextmanager
def open_experiment_runtime(
    price_path: Path,
    news_path: Path,
    output_root: Path,
    *,
    training_period: tuple[date, date],
    validation_period: tuple[date, date],
    system_prompt_a: str,
    system_prompt_b: str,
) -> Iterator[ExperimentRuntime]:
    """Prepare the inputs and keep the shared sandbox open for both agents."""
    training_samples, validation_samples = prepare_experiment_samples(
        price_path, news_path, output_root,
        training_period=training_period, validation_period=validation_period,
    )
    with DockerSandbox(training_samples=training_samples, validation_samples=validation_samples) as sandbox:
        agent_a, agent_b = create_agent_loops(
            sandbox, system_prompt_a=system_prompt_a, system_prompt_b=system_prompt_b,
        )
        yield ExperimentRuntime(agent_a=agent_a, agent_b=agent_b, sandbox=sandbox)
