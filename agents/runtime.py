from functools import partial
from pathlib import Path
from typing import Optional

from .file_tools import file_tools
from .loop import AgentLoop
from .model_api import call_model
from .sandbox import DockerSandbox
from .transcript import append_message


def create_agent_loops(
    sandbox: DockerSandbox,
    *,
    system_prompt_a: str,
    system_prompt_b: str,
    transcript_dir: Optional[Path] = None,
) -> tuple[AgentLoop, AgentLoop]:
    """Create A and B's private loops for the same running sandbox."""

    def create_agent(role: str, prompt: str) -> AgentLoop:
        tools = (*file_tools(sandbox, role), sandbox.bash_tool(role), sandbox.wait_job_tool(role))
        on_message = None
        if transcript_dir is not None:
            on_message = partial(append_message, transcript_dir / f"agent_{role}.jsonl")
        return AgentLoop(prompt, call_model, tools=tools, on_message=on_message)

    return create_agent("a", system_prompt_a), create_agent("b", system_prompt_b)
