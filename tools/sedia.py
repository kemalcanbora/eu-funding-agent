import json
import os
import re
from datetime import date

import requests
from strip_tags import strip_tags

from cat_agent.tools import tool

URL = "https://api.tech.ec.europa.eu/search-api/prod/rest/search"

STATUS_IDS = {"forthcoming": "31094501", "open": "31094502", "closed": "31094503"}
STATUS_NAMES = {v: k for k, v in STATUS_IDS.items()}
HORIZON_EUROPE = "43108390"

# Scope/description is trimmed to cut Round-3 prefill; eligibility stays complete.
DEFAULT_DESCRIPTION_MAX = 4000
DEFAULT_CONDITIONS_MAX = 12000
DEFAULT_META_FIELD_MAX = 1000

HEADERS = {
    "Accept": "application/json",
    "Origin": "https://ec.europa.eu",
    "Referer": "https://ec.europa.eu/",
}

BLOCK_END = re.compile(r"(?i)</(p|div|h[1-6]|li|tr|ul|ol|table)>")
# Portal "open" status is often stale; competitive-call stubs also lack topic text.
COMPETITIVE_STUB = "competitive-calls-cs"


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _trim_text(value: str, limit: int) -> tuple[str, bool]:
    """Return text capped at limit chars; flag when truncated."""
    if limit <= 0 or len(value) <= limit:
        return value, False
    cut = value[:limit].rstrip()
    return f"{cut}\n[… description truncated at {limit} chars; conditions field is complete]", True


def search(query, text, page=1, size=20):
    resp = requests.post(
        URL,
        params={"apiKey": "SEDIA", "text": text, "pageSize": size, "pageNumber": page},
        headers=HEADERS,
        files={
            "query": (None, json.dumps(query), "application/json"),
            "languages": (None, json.dumps(["en"]), "application/json"),
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def one(meta, key):
    """Portal metadata wraps nearly every scalar in a single-element list."""
    value = meta.get(key)
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value) if value else ""


def text(raw):
    """HTML to text, keeping <h4> headings and list items.

    strip_tags handles the portal's malformed attributes (class="eui-u-mt-l>")
    but does not break lines at block boundaries, so paragraphs come out welded
    together. Adding a newline after each closing block tag fixes that.
    """
    if not raw:
        return ""
    spaced = BLOCK_END.sub(lambda m: m.group(0) + "\n", raw)
    out = strip_tags(spaced, keep_tags=["h4", "li"], remove_blank_lines=True)
    return out.replace("\ufeff", "").replace("\xa0", " ").strip()


def brief(item):
    meta = item.get("metadata", {})
    status = one(meta, "status")
    return {
        "identifier": one(meta, "identifier"),
        "title": one(meta, "title") or item.get("summary", "").strip(),
        "status": STATUS_NAMES.get(status, status),
        "deadline": one(meta, "deadlineDate")[:10],
        "deadline_model": one(meta, "deadlineModel"),
        "type_of_action": one(meta, "typesOfAction"),
        "programme": one(meta, "programmeDivision"),
        "call": one(meta, "callIdentifier"),
        "url": item.get("url", ""),
    }


def _keep_call(call: dict, *, drop_expired: bool, today: str) -> bool:
    url = call.get("url") or ""
    if COMPETITIVE_STUB in url:
        return False
    deadline = call.get("deadline") or ""
    if drop_expired and deadline and deadline < today:
        return False
    return True


def _query_tokens(keywords: str) -> list[str]:
    stop = {
        "and", "the", "for", "with", "from", "into", "about",
        "system", "systems", "model", "models", "modelling", "modeling",
        "open", "call", "calls", "horizon", "europe",
    }
    return [
        t.lower()
        for t in re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", keywords or "")
        if t.lower() not in stop
    ]


def _relevance(call: dict, tokens: list[str]) -> int:
    """Prefer title/identifier hits that actually mention the query terms."""
    if not tokens:
        return 0
    hay = f"{call.get('title', '')} {call.get('identifier', '')} {call.get('call', '')}".lower()
    return sum(1 for t in tokens if t in hay)


def _resolve_status_ids(status: str) -> tuple[list[str], set[str]] | tuple[None, str]:
    """Parse status filter into portal IDs and the named set used.

    Accepts a single value, comma-separated values, or "any".
    Default intent for scouting is open + forthcoming together.
    """
    raw = (status or "").strip().lower()
    if raw in {"", "active", "open+forthcoming"}:
        names = {"open", "forthcoming"}
    elif raw == "any":
        names = set(STATUS_IDS)
    else:
        names = {p.strip() for p in raw.replace("+", ",").split(",") if p.strip()}
        unknown = names - set(STATUS_IDS)
        if unknown:
            return None, (
                f"unknown status {sorted(unknown)!r}; "
                "use open, forthcoming, closed, active (open+forthcoming), or any"
            )
    return [STATUS_IDS[n] for n in sorted(names)], names


@tool(name="sedia_search", requires_network=True)
def sedia_search(
    keywords: str = "*",
    status: str = "active",
    page: int = 1,
    page_size: int = 15,
):
    """Search Horizon Europe funding calls on the EU Funding & Tenders Portal.

    Returns a shortlist with identifier, title, status, deadline and action
    type — enough to decide which calls are worth reading. It does NOT contain
    the topic description or the eligibility conditions; call sedia_get_call for
    those before judging whether a call is a fit.

    Important: the portal often leaves expired topics marked "open". This tool
    drops past-deadline results when filtering open/forthcoming, drops
    competitive-call stubs that have no topic text, and sorts by keyword match
    then deadline. Prefer short keyword phrases (e.g. "climate services")
    over long boolean queries; keep page_size small (10–15).

    Args:
        keywords: Free-text search terms, e.g. "quantum computing". Use "*" to
            match everything, which is right when filtering only by status.
        status: Default "active" (= open + forthcoming). Also accepts "open",
            "forthcoming", "closed", "any", or a comma list like
            "open,forthcoming".
        page: Page number over the *filtered* shortlist, starting at 1.
        page_size: Results per page after filtering (max 25).
    """
    resolved = _resolve_status_ids(status)
    if resolved[0] is None:
        return json.dumps({"error": resolved[1]})
    ids, names = resolved

    page = max(1, int(page))
    page_size = max(1, min(int(page_size), 25))
    today = date.today().isoformat()
    drop_expired = bool(names & {"open", "forthcoming"}) and "closed" not in names
    tokens = _query_tokens(keywords)

    query = {
        "bool": {
            "must": [
                {"terms": {"status": ids}},
                {"terms": {"frameworkProgramme": [HORIZON_EUROPE]}},
            ]
        }
    }

    # Portal pages mix expired "open" topics; walk API pages until the filtered
    # shortlist covers the requested slice (or we run out of hits).
    need_until = page * page_size
    kept: list[dict] = []
    dropped_expired = 0
    dropped_stub = 0
    api_page = 1
    api_total = 0
    fetch_size = 50

    while len(kept) < need_until and api_page <= 8:
        data = search(query, keywords or "*", api_page, fetch_size)
        api_total = data.get("totalResults", api_total)
        batch = data.get("results") or []
        if not batch:
            break
        for item in batch:
            call = brief(item)
            url = call.get("url") or ""
            deadline = call.get("deadline") or ""
            if COMPETITIVE_STUB in url:
                dropped_stub += 1
                continue
            if drop_expired and deadline and deadline < today:
                dropped_expired += 1
                continue
            kept.append(call)
        if len(batch) < fetch_size:
            break
        api_page += 1

    kept.sort(
        key=lambda c: (
            -_relevance(c, tokens),
            c.get("deadline") or "9999",
            c.get("identifier") or "",
        )
    )
    start = (page - 1) * page_size
    slice_ = kept[start : start + page_size]

    return json.dumps(
        {
            "total_portal": api_total,
            "returned": len(slice_),
            "page": page,
            "page_size": page_size,
            "status_filter": sorted(names),
            "dropped_expired": dropped_expired,
            "dropped_stub": dropped_stub,
            "note": (
                "Past-deadline topics and competitive-call stubs were removed; "
                "results are ranked by title/identifier keyword match, then by "
                "deadline. Read promising hits with sedia_get_call."
                if drop_expired
                else "Competitive-call stubs were removed; ranked by keyword match."
            ),
            "calls": slice_,
        },
        ensure_ascii=False,
    )


@tool(name="sedia_get_call", requires_network=True)
def sedia_get_call(identifier: str):
    """Read one Horizon Europe call in full, by its topic identifier.

    Returns scope/description (may be shortened for screening), the full
    admissibility and eligibility conditions, budget per grant, and keywords.
    Eligibility text is never shortened — only the scope/description field is
    capped to keep agent context smaller.

    Args:
        identifier: Topic identifier, e.g.
            "HORIZON-CL4-2026-05-DIGITAL-EMERGING-02". Take it from a
            sedia_search result.
    """
    desc_max = _int_env("FUNDING_DESCRIPTION_MAX_CHARS", DEFAULT_DESCRIPTION_MAX)
    cond_max = _int_env("FUNDING_CONDITIONS_MAX_CHARS", DEFAULT_CONDITIONS_MAX)
    meta_max = _int_env("FUNDING_META_FIELD_MAX_CHARS", DEFAULT_META_FIELD_MAX)

    query = {"bool": {"must": [{"terms": {"identifier": [identifier]}}]}}
    results = search(query, identifier, size=5).get("results", [])
    if not results:
        return json.dumps({"error": f"no call found with identifier {identifier!r}"})

    # SEDIA often returns two hits for one identifier: a short "submission
    # session" stub first, then the full topic with descriptionByte /
    # topicConditions. Prefer the full record.
    def _score(item: dict) -> int:
        meta = item.get("metadata") or {}
        return int(bool(meta.get("descriptionByte"))) + int(bool(meta.get("topicConditions")))

    item = max(results, key=_score)
    meta = item.get("metadata", {})

    detail = brief(item)
    raw_description = text(one(meta, "descriptionByte"))
    raw_conditions = text(one(meta, "topicConditions"))

    detail["description"], desc_truncated = _trim_text(raw_description, desc_max)
    detail["conditions"] = raw_conditions if cond_max <= 0 or len(raw_conditions) <= cond_max else raw_conditions[:cond_max]
    detail["keywords"] = meta.get("keywords", [])

    if desc_truncated:
        detail["description_truncated"] = True
    if cond_max > 0 and len(raw_conditions) > cond_max:
        detail["conditions_truncated"] = True

    if not detail["description"] and not detail["conditions"]:
        return json.dumps(
            {
                "error": (
                    f"identifier {identifier!r} resolved only to an empty stub "
                    "(no description/conditions). Pick a topic-details URL hit, "
                    "not a competitive-calls-cs stub."
                ),
                "identifier": identifier,
                "url": detail.get("url", ""),
            }
        )

    # If the portal still says open but the deadline has passed, correct it.
    today = date.today().isoformat()
    if detail.get("deadline") and detail["deadline"] < today and detail.get("status") == "open":
        detail["status"] = "closed"
        detail["status_note"] = "deadline passed; portal status was still marked open"

    for key in ("callTitle", "destination", "specificObjective", "focusArea",
                "crossCuttingPriorities", "supportInfo"):
        value = text(one(meta, key))
        if value:
            if meta_max > 0:
                value = value[:meta_max]
            detail[key] = value

    # budgetOverview is a JSON document embedded as a string, keyed by internal
    # action IDs. Only the contribution range and grant count matter here.
    budget = one(meta, "budgetOverview")
    if budget:
        actions = [
            {
                "action": entry.get("action"),
                "expected_grants": entry.get("expectedGrants"),
                "min_contribution": entry.get("minContribution"),
                "max_contribution": entry.get("maxContribution"),
            }
            for entries in json.loads(budget).get("budgetTopicActionMap", {}).values()
            for entry in entries
        ]
        detail["budget"] = actions

    if desc_truncated or detail.get("conditions_truncated"):
        detail["_note"] = (
            "Scope/description may be shortened for screening. "
            "Use the conditions field for eligibility; it is kept complete "
            "unless it exceeds FUNDING_CONDITIONS_MAX_CHARS."
        )

    return json.dumps(detail, ensure_ascii=False)
