from pathlib import Path

from cat_agent.agents import Assistant
from cat_agent.llm.env_config import llm_config_from_env

from group_profile import load_group_profile, resolve_group

import os

_SYSTEM_MESSAGE_PATH = Path(__file__).with_name("system_message.md")


def load_system_message() -> str:
    text = _SYSTEM_MESSAGE_PATH.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"System message is empty: {_SYSTEM_MESSAGE_PATH}")
    return text


def _max_output_tokens() -> int:
    raw = os.environ.get("FUNDING_MAX_OUTPUT_TOKENS", "4096").strip()
    try:
        return max(512, int(raw))
    except ValueError:
        return 2048


def build_scout() -> Assistant:
    group = resolve_group()
    profile = load_group_profile(group)
    system = (
        f"{load_system_message()}\n\n"
        f"# Group profile ({group})\n\n"
        f"{profile}"
    )
    agent = Assistant(
        llm=llm_config_from_env(),
        name="Funding Scout",
        description="Screens EU funding calls against a research group profile.",
        system_message=system,
        function_list=["sedia_search", "sedia_get_call", "open_alex_search", "open_alex_check_credits"],
    )
    agent.extra_generate_cfg = {"max_tokens": _max_output_tokens()}
    return agent
