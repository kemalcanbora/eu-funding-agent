from itertools import chain

import requests
from cat_agent.tools import tool
from pyalex import Works
from pyalex import config

config.api_key = "AUU40P0FjBcOLfhNvxRqoH"
config.max_retries = 2
config.retry_backoff_factor = 0.1
config.retry_http_codes = [429, 500, 503]


@tool(requires_network=True)
def open_alex_check_credits():
    """Check credis of OpenAlex."""
    r = requests.get(
        url="https://api.openalex.org/rate-limit",
        params={"api_key": config.api_key},
        timeout=10,
    )
    r.raise_for_status()
    return {"credits_limit": r.json()["rate_limit"]["credits_limit"],
            "credits_used": r.json()["rate_limit"]["credits_used"],
            "credits_remaining": r.json()["rate_limit"]["credits_remaining"],
            "resets_in_hours": r.json()["rate_limit"]["resets_in_seconds"] // 3600}


@tool(requires_network=True)
def open_alex_search(search_text: str = "Temporal fusion transformer",
           publication_year: str = "2024-2026",
           publication_language: str = "en",
           min_fetch: int = 10,
           max_fetch: int = 20,
           work_types: str = "article|book-chapter|conference-paper|preprint|proceedings-article",
           work_selected: list = ["doi", "title", "abstract_inverted_index", "publication_year"]
           ) -> list:
    """Search OpenAlex for open-access scholarly works on a topic.

        Args:
            search_text: Topic or phrase to search in title and abstract.
            publication_year: Year of publication to search for.
            publication_language: Language of publication to search for.
            min_fetch: Minimum number of articles to fetch.
            max_fetch: Maximum number of articles to fetch.
            work_types: Work types to search for.
            work_selected: Work types to search for.
    """

    filters = dict(publication_year=publication_year,
                   is_oa=True,
                   type=work_types,
                   language=publication_language)

    pager = (Works()
             .search_filter(title_and_abstract=search_text)
             .filter(**filters)
             .sort(publication_date="desc")
             .select(work_selected)
             .paginate(method="page",
                       per_page=min_fetch,
                       n_max=max_fetch))

    records = []
    for c in chain(*pager):
        record = {"doi": c["doi"],
                  "title": c["title"],
                  "abstract": c["abstract"],
                  "publication_year": c["publication_year"]}
        records.append(record)
    return records
