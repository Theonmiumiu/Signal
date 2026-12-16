from .file_tools import file_tools
from .loop import AgentLoop, Tool
from .model_api import call_model
from .sandbox import DockerSandbox


def _tools(sandbox: DockerSandbox, role: str) -> tuple[Tool, ...]:
    return (*file_tools(sandbox, role), sandbox.bash_tool(role), sandbox.wait_job_tool(role))


def create_agent_loops(
    sandbox: DockerSandbox,
    *,
    system_prompt_a: str,
    system_prompt_b: str,
) -> tuple[AgentLoop, AgentLoop]:
    """Create A and B's private loops for the same running sandbox."""
    agent_a = AgentLoop(system_prompt_a, call_model, tools=_tools(sandbox, "a"))
    agent_b = AgentLoop(system_prompt_b, call_model, tools=_tools(sandbox, "b"))
    return agent_a, agent_b
