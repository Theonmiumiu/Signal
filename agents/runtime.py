from .loop import AgentLoop
from .model_api import call_model
from .sandbox import DockerSandbox


def create_agent_loops(
    sandbox: DockerSandbox,
    *,
    system_prompt_a: str,
    system_prompt_b: str,
) -> tuple[AgentLoop, AgentLoop]:
    """Create A and B's private loops for the same running sandbox."""
    agent_a = AgentLoop(system_prompt_a, call_model, tools=(sandbox.bash_tool("a"),))
    agent_b = AgentLoop(system_prompt_b, call_model, tools=(sandbox.bash_tool("b"),))
    return agent_a, agent_b
