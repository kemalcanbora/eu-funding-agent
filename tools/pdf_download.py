from __future__ import annotations

import json
import os

from cat_agent.tools import tool

from tools.env_util import load_project_dotenv
from tools.pdf_resolver import PDFResolver


def _resolver() -> PDFResolver | tuple[None, str]:
    load_project_dotenv()
    email = (
        os.environ.get("OPENALEX_EMAIL")
        or os.environ.get("UNPAYWALL_EMAIL")
        or ""
    ).strip()
    if not email:
        return None, "Set OPENALEX_EMAIL or UNPAYWALL_EMAIL for PDF lookup."

    key = os.environ.get("OPENALEX_API_KEY", "").strip() or None
    output_dir = os.environ.get("PDF_OUTPUT_DIR", "tools/pdfs").strip() or "tools/pdfs"

    return PDFResolver(
        unpaywall_email=email,
        openalex_key=key,
        output_dir=output_dir,
    ), ""


@tool(name="pdf_download", requires_network=True)
def pdf_download(doi: str):
    """Download an open-access PDF for a scholarly work by DOI.

    Use after open_alex_search when full text is needed. Resolves PDF URLs via
    OpenAlex, Unpaywall, Semantic Scholar, Crossref, and publisher landing pages.
    Skips download if the file already exists locally.

    Args:
        doi: DOI string, e.g. "10.1007/s44336-024-00009-2" or a full doi.org URL.
    """
    resolver, err = _resolver()
    if resolver is None:
        return json.dumps({"error": err})

    normalized = PDFResolver.normalize_doi(doi)
    if not normalized:
        return json.dumps({"error": "doi is required", "doi": doi})

    try:
        path = resolver.download(normalized)
    except Exception as error:
        return json.dumps(
            {"doi": normalized, "success": False, "error": str(error)},
            ensure_ascii=False,
        )

    if path is None:
        return json.dumps(
            {
                "doi": normalized,
                "success": False,
                "error": "PDF not found from any source",
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "doi": normalized,
            "success": True,
            "path": str(path),
            "size_bytes": path.stat().st_size,
        },
        ensure_ascii=False,
    )
