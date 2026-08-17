from __future__ import annotations

import json
import os
import re

import pyalex
from cat_agent.tools import tool
from pyalex import Works

from tools.env_util import load_project_dotenv, parse_optional_bool, parse_optional_int

DEFAULT_ABSTRACT_MAX = 0
WORK_SELECT = [
    "id",
    "doi",
    "title",
    "abstract_inverted_index",
    "cited_by_count",
    "publication_year",
    "type",
    "open_access",
    "authorships",
    "primary_location",
    "primary_topic",
]


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _configure_openalex() -> None:
    load_project_dotenv()
    email = (
        os.environ.get("OPENALEX_EMAIL")
        or os.environ.get("UNPAYWALL_EMAIL")
        or ""
    ).strip()
    if email:
        pyalex.config.email = email
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if key:
        pyalex.config.api_key = key


def _reconstruct_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        for idx in idxs:
            positions.append((idx, word))
    positions.sort()
    return " ".join(word for _, word in positions)


def _format_authors(authorships: list[dict]) -> str:
    if not authorships:
        return ""
    names = [
        (a.get("author") or {}).get("display_name", "")
        for a in authorships[:3]
    ]
    names = [n for n in names if n]
    if not names:
        return ""
    if len(authorships) > 3:
        return f"{names[0]} et al."
    return ", ".join(names)


def _strip_doi(doi: str | None) -> str:
    if not doi:
        return ""
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)


def _format_citation_line(work: dict) -> str:
    title = work.get("title") or "Untitled"
    year = work.get("year") or "n.d."
    doi = work.get("doi") or ""
    authors = work.get("authors") or ""
    doi_part = f", doi:{doi}" if doi else ""
    author_part = f" — {authors}" if authors else ""
    return f"- {title} ({year}{doi_part}){author_part}"


def _format_work(work: dict, abstract_max: int) -> dict:
    oa = work.get("open_access") or {}
    loc = work.get("primary_location") or {}
    source = loc.get("source") or {}
    topic = work.get("primary_topic") or {}

    abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
    if abstract_max > 0 and len(abstract) > abstract_max:
        abstract = abstract[:abstract_max].rstrip() + "…"

    return {
        "openalex_id": (work.get("id") or "").replace("https://openalex.org/", ""),
        "title": work.get("title") or work.get("display_name") or "",
        "doi": _strip_doi(work.get("doi")),
        "year": work.get("publication_year"),
        "cited_by_count": work.get("cited_by_count"),
        "is_oa": oa.get("is_oa"),
        "oa_url": oa.get("oa_url"),
        "authors": _format_authors(work.get("authorships") or []),
        "venue": source.get("display_name") or "",
        "topic": topic.get("display_name") or "",
        "abstract": abstract,
    }


def _fetch_works(builder, per_page: int) -> list[dict]:
    return (
        builder.select(WORK_SELECT)
        .sort(cited_by_count="desc")
        .get(per_page=per_page)
    ) or []


def _search_works(query: str, filters: dict, per_page: int) -> tuple[list[dict], str, str | None]:
    """Try semantic similar(); on failure or empty, fall back to title/abstract."""
    similar_error: str | None = None
    try:
        works = _fetch_works(Works().similar(query).filter(**filters), per_page)
        if works:
            return works, "similar", None
    except Exception as error:
        similar_error = str(error)

    works = _fetch_works(
        Works().filter(title_and_abstract={"search": query}, **filters),
        per_page,
    )
    return works, "title_and_abstract", similar_error


@tool(name="open_alex_search", requires_network=True)
def open_alex_search(
    query: str,
    call_identifier: str = "",
    publication_year: int | None = None,
    is_oa: bool | None = None,
    per_page: int = 12,
):
    """Find scholarly works related to a funding-call topic via OpenAlex.

    Run this after sedia_get_call for calls rated apply or maybe — use 3–6
    keywords from the call scope/title (one search per promising call). Skips
    are not worth a literature pass. Returns up to per_page works; paste every
    line from ``citation_lines`` into the report under that call identifier.

    Args:
        query: Topic keywords or a paper title, e.g. "agentic systems
            multi-agent LLM". Prefer short phrases drawn from the call wording.
        call_identifier: Horizon topic id, e.g. HORIZON-CL4-2027-04-DATA-03 —
            echoed back so you can group citations under the right call.
        publication_year: Optional year filter, e.g. 2024 for recent work only.
        is_oa: If true, open-access works only; omit to include closed access.
        per_page: Number of hits to return (max 25); default 12 keeps context small.
    """
    query = (query or "").strip()
    if not query:
        return json.dumps({"error": "query is required"})

    try:
        per_page = max(1, min(parse_optional_int(per_page) or 12, 25))
        filters: dict = {"type": "article"}
        if publication_year is not None:
            filters["publication_year"] = parse_optional_int(publication_year)
        parsed_oa = parse_optional_bool(is_oa)
        if parsed_oa is not None:
            filters["is_oa"] = parsed_oa
    except ValueError as error:
        return json.dumps({"error": str(error), "query": query})

    _configure_openalex()
    abstract_max = _int_env("OPENALEX_ABSTRACT_MAX_CHARS", DEFAULT_ABSTRACT_MAX)

    try:
        works, mode, similar_error = _search_works(query, filters, per_page)
    except Exception as error:
        body: dict = {"error": str(error), "query": query}
        return json.dumps(body, ensure_ascii=False)

    formatted = [_format_work(work, abstract_max) for work in works]
    citation_lines = [_format_citation_line(w) for w in formatted]
    call_id = (call_identifier or "").strip()
    payload: dict = {
        "query": query,
        "call_identifier": call_id or None,
        "search_mode": mode,
        "returned": len(formatted),
        "filters": filters,
        "works": formatted,
        "citation_lines": citation_lines,
        "note": (
            "Paste citation_lines verbatim under #### call_identifier in "
            "Related literature — one bullet per line, no summarizing."
        ),
    }
    if similar_error and mode == "title_and_abstract":
        payload["similar_error"] = similar_error

    return json.dumps(payload, ensure_ascii=False)
