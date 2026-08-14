"""Register hypothesis benchmark handler when FUNDING_BENCHMARK=1."""

from __future__ import annotations

import os

from cat_agent.observability import register_handler

from observability.benchmark import HypothesisBenchmarkHandler


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def install_benchmark_observability() -> None:
    if not _truthy("FUNDING_BENCHMARK"):
        return
    level = (
        os.environ.get("CAT_AGENT_LOG_LEVEL")
        or os.environ.get("LOG_LEVEL")
        or "INFO"
    )
    if not os.environ.get("CAT_AGENT_LOG_LEVEL"):
        from cat_agent.log import setup_logger

        setup_logger(level=level)
    register_handler(HypothesisBenchmarkHandler(level=level))
