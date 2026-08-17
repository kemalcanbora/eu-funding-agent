#!/usr/bin/env python3
"""One-shot scout run with per-round token/latency metrics (hypothesis validation).

Usage:
  cd eu-funding-agent
  FUNDING_BENCHMARK=1 python3.10 scripts/benchmark_scout.py

Uses sync Agent.run + emit_stream_chunks so TTFT is measured on llm.chunk.
Production serve uses arun (no stream chunks); this script is for diagnosis.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("FUNDING_BENCHMARK", "1")

from cat_agent.llm.env_config import apply_agent_yaml_env  # noqa: E402
from cat_agent.llm.schema import USER  # noqa: E402

from agents.scout import build_scout  # noqa: E402
import tools.open_alex  # noqa: E402, F401 — register tools
import tools.pdf_download  # noqa: E402, F401 — register tools
import tools.sedia  # noqa: E402, F401 — register tools
from observability.benchmark import HypothesisBenchmarkHandler  # noqa: E402

CANONICAL_QUERY = (
    "Find open Horizon Europe calls about edge-cloud and agentic systems. "
    "Judge fit for our group and recommend which to pursue."
)


def _message_text(msg: Any) -> str:
    """Extract plain text from a Message object or dict (scout.run may return either)."""
    content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
            else:
                text = getattr(item, "text", None) or getattr(item, "content", "") or ""
            if text:
                parts.append(str(text))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def main() -> int:
    _load_dotenv()
    apply_agent_yaml_env(ROOT / "agent.yaml", override=False)

    if not os.environ.get("CAT_AGENT_LOG_LEVEL"):
        from cat_agent.log import setup_logger

        setup_logger(level=os.environ.get("LOG_LEVEL", "INFO"))

    handler = HypothesisBenchmarkHandler()

    scout = build_scout()
    messages = [{"role": USER, "content": CANONICAL_QUERY}]

    print(f"Model config: {scout.llm.model!r}", flush=True)
    print("Running scout (sync run, stream chunks for TTFT)...", flush=True)

    t0 = time.monotonic()
    final = None
    for chunk in scout.run(
        messages,
        handlers=[handler],
        emit_stream_chunks=True,
    ):
        final = chunk
    wall_ms = (time.monotonic() - t0) * 1000
    print(f"Done wall_ms={wall_ms:.0f}", flush=True)

    if final:
        text = _message_text(final[-1])
        words = len(text.split())
        print(f"\nReport length: {len(text)} chars, ~{words} words")
        if words < 150:
            print("WARNING: report looks very short — check table has one row per get_call")
        if "| Code |" not in text and "| code |" not in text.lower():
            print("WARNING: no markdown table found in final report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
