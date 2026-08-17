from cat_agent.serve import AgentRegistry, create_app, run_app

import tools.open_alex  # noqa: F401
import tools.pdf_download  # noqa: F401
import tools.sedia  # noqa: F401

from agents.scout import build_scout
from observability import install_benchmark_observability

install_benchmark_observability()


def registry() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register_factory(build_scout, name="scout")
    return reg


if __name__ == "__main__":
    run_app(create_app(registry()))
