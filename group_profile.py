import os
from pathlib import Path

PROFILE_DIR = Path(__file__).parent / "profiles"


def resolve_group() -> str:
    return (
        os.environ.get("CAT_AGENT_GROUP")
        or os.environ.get("CAT_AGENT_PROFILE")
        or "computer-science"
    )


def load_group_profile(name: str) -> str:
    path = PROFILE_DIR / f"{name}.md"
    if not path.is_file():
        available = sorted(p.stem for p in PROFILE_DIR.glob("*.md"))
        raise FileNotFoundError(
            f"Group profile not found: {path}. "
            f"Set CAT_AGENT_GROUP to one of {available} or add profiles/{name}.md"
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Group profile is empty: {path}")
    return text
