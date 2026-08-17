from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlparse, quote

import requests as std_requests
from selectolax.parser import HTMLParser

try:
    from curl_cffi import requests as cffi_requests
    HAS_CFFI = True
except ImportError:  # pragma: no cover
    cffi_requests = None
    HAS_CFFI = False


BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "application/pdf;q=0.9,image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
    "Connection": "keep-alive",
}

SUPPLEMENT_PATTERN = re.compile(
    r"suppl|supporting|si_?\d|figure|graphic|/toc/|cover|erratum|corrigendum",
    re.IGNORECASE,
)


@dataclass
class Candidate:
    """Denenecek tek bir PDF adayi."""

    url: str
    source: str
    referer: str | None = None
    is_landing: bool = False


class PDFResolver:
    def __init__(
        self,
        unpaywall_email: str,
        openalex_key: str | None = None,
        output_dir: str = "pdfs",
        timeout: int = 30,
        max_redirects: int = 10,
        min_host_interval: float = 0.25,
        use_impersonation: bool = True,
        metadata_workers: int = 4,
        pdf_workers: int = 6,
        max_candidate_attempts: int = 15,
    ):
        self.unpaywall_email = unpaywall_email
        self.openalex_key = openalex_key
        self.output_dir = Path(output_dir)
        self.timeout = timeout
        self.max_redirects = max_redirects
        self.min_host_interval = min_host_interval
        self.impersonate = use_impersonation and HAS_CFFI
        self.metadata_workers = metadata_workers
        self.pdf_workers = pdf_workers
        self.max_candidate_attempts = max_candidate_attempts

        self.log = logging.getLogger("pdf_resolver")

        if use_impersonation and not HAS_CFFI:
            self.log.warning(
                "curl_cffi kurulu degil - Cloudflare korumali yayincilar "
                "403 verebilir. 'pip install curl_cffi' onerilir."
            )

        self._local = threading.local()
        self._host_lock = threading.Lock()
        self._host_last_hit: dict[str, float] = {}

        # Host bazli throttling. API'leri gereksiz yere birbirinden bagimsiz
        # olarak yavaslatmamak icin tek global interval yerine host bazli.
        self._host_intervals = {
            "api.openalex.org": 0.10,
            "api.unpaywall.org": 0.10,
            "api.semanticscholar.org": 0.10,
            "api.crossref.org": 0.10,
            "www.ebi.ac.uk": 0.10,
            "europepmc.org": 0.10,
            "export.arxiv.org": 0.25,
            "arxiv.org": 0.25,
            "doi.org": 0.25,
        }

    # ---------------------------------------------------------
    # HTTP katmani
    # ---------------------------------------------------------

    @property
    def session(self):
        """Thread basina ayri session."""
        session = getattr(self._local, "session", None)

        if session is None:
            if self.impersonate:
                session = cffi_requests.Session(impersonate="chrome")
                session.max_redirects = self.max_redirects
            else:
                session = std_requests.Session()
                session.max_redirects = self.max_redirects

            session.headers.update(BROWSER_HEADERS)
            self._local.session = session

        return session

    def _host_interval(self, host: str) -> float:
        host = host.lower().split(":", 1)[0]
        return self._host_intervals.get(host, self.min_host_interval)

    def _throttle(self, url: str) -> None:
        """Ayni host'a kontrollu hizda istek gonder."""
        host = urlparse(url).netloc.lower()
        interval = self._host_interval(host)

        with self._host_lock:
            last = self._host_last_hit.get(host, 0.0)
            now = time.monotonic()
            wait = interval - (now - last)

            if wait > 0:
                time.sleep(wait)

            self._host_last_hit[host] = time.monotonic()

    def get(
        self,
        url: str,
        referer: str | None = None,
        stream: bool = False,
        **kwargs,
    ):
        """Retry + backoff + redirect-loop korumasi olan GET."""
        headers = dict(kwargs.pop("headers", {}))

        if referer:
            headers["Referer"] = referer
            headers["Sec-Fetch-Site"] = "same-origin"

        for attempt in range(3):
            self._throttle(url)

            try:
                kw = dict(kwargs)

                if self.impersonate:
                    kw.setdefault("max_redirects", self.max_redirects)

                response = self.session.get(
                    url,
                    headers=headers,
                    timeout=self.timeout,
                    allow_redirects=True,
                    stream=stream,
                    **kw,
                )

            except Exception as error:
                message = str(error)

                if "redirect" in message.lower():
                    self.log.debug("Redirect dongusu: %s", url)

                    if attempt == 0:
                        self.session.cookies.clear()
                        continue

                    return None

                self.log.debug("Istek hatasi (%s): %s", url, message)
                time.sleep(2**attempt)
                continue

            status = response.status_code

            if status in (429, 500, 502, 503, 504):
                retry_after = response.headers.get("Retry-After")
                wait = (
                    int(retry_after)
                    if (retry_after or "").isdigit()
                    else 2**attempt
                )
                response.close()
                time.sleep(min(wait, 30))
                continue

            if status in (401, 403, 404, 451):
                self.log.debug("HTTP %s: %s", status, url)
                response.close()
                return None

            if 200 <= status < 300:
                return response

            response.close()
            return None

        return None

    def get_json(self, url: str, **kwargs):
        response = self.get(url, **kwargs)

        if not response:
            return None

        try:
            return response.json()
        except Exception:
            return None
        finally:
            response.close()

    # ---------------------------------------------------------
    # DOI
    # ---------------------------------------------------------

    @staticmethod
    def normalize_doi(doi: str) -> str:
        doi = (doi or "").strip()
        doi = re.sub(
            r"^https?://(dx\.)?doi\.org/",
            "",
            doi,
            flags=re.IGNORECASE,
        )
        doi = re.sub(r"^doi:\s*", "", doi, flags=re.IGNORECASE)
        return doi.strip().rstrip(".")

    @staticmethod
    def _normalize_title(title: str) -> str:
        return re.sub(
            r"[^a-z0-9]+",
            " ",
            (title or "").lower(),
        ).strip()

    # ---------------------------------------------------------
    # Kaynak 1: OpenAlex
    # ---------------------------------------------------------

    def from_openalex(self, doi: str) -> tuple[list[Candidate], dict]:
        url = f"https://api.openalex.org/works/https://doi.org/{doi}"
        params = {"mailto": self.unpaywall_email}

        if self.openalex_key:
            params["api_key"] = self.openalex_key

        data = self.get_json(url, params=params)

        if not data:
            return [], {}

        candidates: list[Candidate] = []
        seen: set[str] = set()

        locations = data.get("locations") or []
        best = data.get("best_oa_location")

        if best:
            locations = [best] + locations

        for location in locations:
            if not location:
                continue

            landing = location.get("landing_page_url")

            for key, is_landing in (
                ("pdf_url", False),
                ("landing_page_url", True),
            ):
                value = location.get(key)

                if not value or value in seen:
                    continue

                seen.add(value)
                candidates.append(
                    Candidate(
                        url=value,
                        source="openalex",
                        referer=landing if not is_landing else None,
                        is_landing=is_landing,
                    )
                )

        meta = {
            "title": data.get("title") or data.get("display_name"),
            "pmcid": (data.get("ids") or {}).get("pmcid"),
        }

        return candidates, meta

    # ---------------------------------------------------------
    # Kaynak 2: Unpaywall
    # ---------------------------------------------------------

    def from_unpaywall(self, doi: str) -> tuple[list[Candidate], dict]:
        data = self.get_json(
            f"https://api.unpaywall.org/v2/{doi}",
            params={"email": self.unpaywall_email},
        )

        if not data:
            return [], {}

        candidates: list[Candidate] = []
        seen: set[str] = set()

        locations = data.get("oa_locations") or []
        best = data.get("best_oa_location")

        if best:
            locations = [best] + locations

        for location in locations:
            if not location:
                continue

            landing = location.get("url_for_landing_page")

            for key, is_landing in (
                ("url_for_pdf", False),
                ("url_for_landing_page", True),
            ):
                value = location.get(key)

                if not value or value in seen:
                    continue

                seen.add(value)
                candidates.append(
                    Candidate(
                        url=value,
                        source="unpaywall",
                        referer=landing if not is_landing else None,
                        is_landing=is_landing,
                    )
                )

        return candidates, {"title": data.get("title")}

    # ---------------------------------------------------------
    # Kaynak 3: Semantic Scholar
    # ---------------------------------------------------------

    def from_semantic_scholar(self, doi: str) -> tuple[list[Candidate], dict]:
        data = self.get_json(
            "https://api.semanticscholar.org/graph/v1/paper/"
            f"DOI:{quote(doi, safe='')}",
            params={"fields": "title,openAccessPdf,externalIds"},
        )

        if not data:
            return [], {}

        candidates: list[Candidate] = []
        open_access = data.get("openAccessPdf") or {}

        if open_access.get("url"):
            candidates.append(
                Candidate(
                    url=open_access["url"],
                    source="semantic_scholar",
                )
            )

        external = data.get("externalIds") or {}
        arxiv_id = external.get("ArXiv")

        if arxiv_id:
            candidates.append(
                Candidate(
                    url=f"https://arxiv.org/pdf/{arxiv_id}",
                    source="arxiv(s2)",
                )
            )

        return candidates, {"title": data.get("title")}

    # ---------------------------------------------------------
    # Kaynak 4: Europe PMC
    # ---------------------------------------------------------

    def from_europe_pmc(self, doi: str) -> list[Candidate]:
        data = self.get_json(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": f'DOI:"{doi}"',
                "format": "json",
                "resultType": "core",
                "pageSize": 1,
            },
        )

        results = (
            ((data or {}).get("resultList") or {}).get("result") or []
        )

        if not results:
            return []

        record = results[0]
        candidates: list[Candidate] = []
        pmcid = record.get("pmcid")

        if pmcid:
            candidates.append(
                Candidate(
                    url=(
                        "https://www.ebi.ac.uk/europepmc/webservices/rest/"
                        f"{pmcid}/fullTextPDF"
                    ),
                    source="europe_pmc",
                )
            )
            candidates.append(
                Candidate(
                    url=f"https://europepmc.org/articles/{pmcid}?pdf=render",
                    source="europe_pmc",
                )
            )

        for item in (
            record.get("fullTextUrlList") or {}
        ).get("fullTextUrl", []):
            if item.get("documentStyle") == "pdf" and item.get("url"):
                candidates.append(
                    Candidate(
                        url=item["url"],
                        source="europe_pmc",
                    )
                )

        return candidates

    # ---------------------------------------------------------
    # Kaynak 5: Crossref
    # ---------------------------------------------------------

    def from_crossref(self, doi: str) -> tuple[list[Candidate], dict]:
        data = self.get_json(
            f"https://api.crossref.org/works/{quote(doi, safe='/')}",
            params={"mailto": self.unpaywall_email},
        )

        message = (data or {}).get("message") or {}
        candidates: list[Candidate] = []

        for link in message.get("link") or []:
            content_type = (link.get("content-type") or "").lower()
            url = link.get("URL")

            if url and ("pdf" in content_type or url.lower().endswith(".pdf")):
                candidates.append(
                    Candidate(url=url, source="crossref")
                )

        titles = message.get("title") or []

        return candidates, {"title": titles[0] if titles else None}

    # ---------------------------------------------------------
    # Kaynak 6: arXiv baslik aramasi
    # ---------------------------------------------------------

    def from_arxiv_title(self, title: str | None) -> list[Candidate]:
        if not title or len(title) < 15:
            return []

        clean = re.sub(r'["\\]', " ", title)

        response = self.get(
            "http://export.arxiv.org/api/query",
            params={
                "search_query": f'ti:"{clean}"',
                "max_results": 5,
            },
        )

        if not response:
            return []

        try:
            target = self._normalize_title(title)
            entries = re.findall(
                r"<entry>(.*?)</entry>",
                response.text,
                re.DOTALL,
            )

            for entry in entries:
                id_match = re.search(
                    r"<id>(https?://arxiv\.org/abs/[^<]+)</id>",
                    entry,
                )
                title_match = re.search(
                    r"<title>(.*?)</title>",
                    entry,
                    re.DOTALL,
                )

                if not id_match or not title_match:
                    continue

                found = self._normalize_title(title_match.group(1))

                if found != target and target not in found and found not in target:
                    continue

                arxiv_id = id_match.group(1).rsplit("/", 1)[-1]

                return [
                    Candidate(
                        url=f"https://arxiv.org/pdf/{arxiv_id}",
                        source="arxiv(title)",
                    )
                ]

            return []
        finally:
            response.close()

    # ---------------------------------------------------------
    # Landing page kazima
    # ---------------------------------------------------------

    def find_pdf_on_page(self, url: str) -> list[Candidate]:
        response = self.get(url)

        if not response:
            return []

        try:
            content_type = (
                response.headers.get("content-type") or ""
            ).lower()

            if "pdf" in content_type:
                return [
                    Candidate(
                        url=str(response.url),
                        source="landing(direct)",
                    )
                ]

            if "html" not in content_type:
                return []

            final_url = str(response.url)
            tree = HTMLParser(response.text)
            found: list[Candidate] = []
            seen: set[str] = set()

            meta_names = [
                "citation_pdf_url",
                "bepress_citation_pdf_url",
                "eprints.document_url",
                "wkhealth_pdf_url",
                "dc.identifier",
            ]

            for name in meta_names:
                for node in tree.css(f'meta[name="{name}" i]'):
                    content = node.attributes.get("content")

                    if content and content not in seen:
                        seen.add(content)
                        found.append(
                            Candidate(
                                url=urljoin(final_url, content),
                                source=f"landing({name})",
                                referer=final_url,
                            )
                        )

            for link in tree.css("a[href]"):
                href = link.attributes.get("href", "")
                text = (link.text() or "").lower()

                looks_like_pdf = (
                    ".pdf" in href.lower()
                    or "/pdf" in href.lower()
                    or "download" in href.lower()
                    or "pdf" in text
                )

                if not looks_like_pdf or SUPPLEMENT_PATTERN.search(href):
                    continue

                absolute = urljoin(final_url, href)

                if absolute in seen:
                    continue

                seen.add(absolute)
                found.append(
                    Candidate(
                        url=absolute,
                        source="landing(link)",
                        referer=final_url,
                    )
                )

            return found[:6]
        finally:
            response.close()

    def _scrape_html(
        self,
        response,
        url: str,
    ) -> list[Candidate]:
        """Elimizde HTML govdesi varsa tekrar indirmeden kazi."""
        try:
            tree = HTMLParser(response.text)
        except Exception:
            return []

        found: list[Candidate] = []
        final_url = str(response.url) if hasattr(response, "url") else url

        for node in tree.css('meta[name="citation_pdf_url" i]'):
            content = node.attributes.get("content")

            if content:
                found.append(
                    Candidate(
                        url=urljoin(final_url, content),
                        source="inline_html",
                        referer=final_url,
                    )
                )

        for link in tree.css("a[href]"):
            href = link.attributes.get("href", "")
            text = (link.text() or "").lower()

            looks_like_pdf = (
                ".pdf" in href.lower()
                or "/pdf" in href.lower()
                or "download" in href.lower()
                or "pdf" in text
            )

            if not looks_like_pdf or SUPPLEMENT_PATTERN.search(href):
                continue

            found.append(
                Candidate(
                    url=urljoin(final_url, href),
                    source="inline_html_link",
                    referer=final_url,
                )
            )

        return found[:6]

    # ---------------------------------------------------------
    # Candidate toplama - PARALEL
    # ---------------------------------------------------------

    def collect_candidates(
        self,
        doi: str,
    ) -> list[Candidate]:
        candidates: list[Candidate] = []
        title: str | None = None

        fetchers = [
            self.from_openalex,
            self.from_unpaywall,
            self.from_semantic_scholar,
            self.from_crossref,
        ]

        started = time.monotonic()

        # Bir DOI'nin metadata kaynaklari ayni anda sorgulaniyor.
        with ThreadPoolExecutor(
            max_workers=self.metadata_workers,
            thread_name_prefix="metadata",
        ) as pool:
            futures = {
                pool.submit(fetcher, doi): fetcher
                for fetcher in fetchers
            }

            for future in as_completed(futures):
                fetcher = futures[future]

                try:
                    found, meta = future.result()
                    candidates.extend(found)
                    title = title or meta.get("title")
                except Exception as error:
                    self.log.debug(
                        "%s hata verdi: %s",
                        fetcher.__name__,
                        error,
                    )

        # Europe PMC ve arXiv, arXiv title aramasi icin title gerektirdiginden
        # metadata asamasindan sonra fallback olarak calisiyor.
        fallback_fetchers = []

        if title:
            fallback_fetchers.append(
                lambda: self.from_arxiv_title(title)
            )

        fallback_fetchers.append(
            lambda: self.from_europe_pmc(doi)
        )

        with ThreadPoolExecutor(
            max_workers=len(fallback_fetchers),
            thread_name_prefix="fallback",
        ) as pool:
            futures = {
                pool.submit(fetcher): fetcher
                for fetcher in fallback_fetchers
            }

            for future in as_completed(futures):
                try:
                    candidates.extend(future.result())
                except Exception as error:
                    self.log.debug(
                        "Fallback hata verdi: %s",
                        error,
                    )

        # Son care: DOI landing page
        candidates.append(
            Candidate(
                url=f"https://doi.org/{doi}",
                source="doi.org",
                is_landing=True,
            )
        )

        unique: list[Candidate] = []
        seen: set[str] = set()

        for candidate in candidates:
            key = candidate.url.rstrip("/")

            if key in seen:
                continue

            seen.add(key)
            unique.append(candidate)

        # Dogrudan PDF adaylari landing page'lerden once.
        unique.sort(key=lambda c: c.is_landing)

        elapsed = time.monotonic() - started
        self.log.debug(
            "%s: %d candidate %.2fs",
            doi,
            len(unique),
            elapsed,
        )

        return unique

    # ---------------------------------------------------------
    # PDF download
    # ---------------------------------------------------------

    def _download_response_to_file(
        self,
        response,
        doi: str,
    ) -> Path | None:
        """PDF'i RAM'e komple almadan diske stream eder."""
        content_type = (
            response.headers.get("content-type") or ""
        ).lower()

        # Ilk chunk ile PDF magic bytes kontrolu.
        first_chunk = next(
            response.iter_content(chunk_size=8192),
            b"",
        )

        if not first_chunk:
            return None

        if (
            "pdf" not in content_type
            and b"%PDF" not in first_chunk[:2048]
        ):
            return None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / self._safe_name(doi)
        temp_path = path.with_suffix(".part")

        try:
            total = len(first_chunk)

            with temp_path.open("wb") as handle:
                handle.write(first_chunk)

                for chunk in response.iter_content(
                    chunk_size=64 * 1024
                ):
                    if not chunk:
                        continue

                    handle.write(chunk)
                    total += len(chunk)

            if total <= 2048:
                temp_path.unlink(missing_ok=True)
                return None

            temp_path.replace(path)
            return path

        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    def _try_candidate(
        self,
        candidate: Candidate,
        doi: str,
    ) -> tuple[Path | None, Candidate]:
        response = self.get(
            candidate.url,
            referer=candidate.referer,
            stream=True,
        )

        if not response:
            return None, candidate

        try:
            content_type = (
                response.headers.get("content-type") or ""
            ).lower()

            # HTML dondu: landing page olabilir.
            if "html" in content_type:
                # Streaming response'u burada tekrar content'e cevirmiyoruz.
                # HTML genelde kucuk; text'i okuyup aday PDF linklerini buluyoruz.
                html = response.text

                if not self._is_pdf(html.encode(errors="ignore")):
                    try:
                        inline_candidates = self._scrape_html(
                            response,
                            candidate.url,
                        )
                    except Exception:
                        inline_candidates = []

                    # Caller bu yeni adaylari bilmeyecek; landing sayfalari
                    # normal download akisinda ayrica ele alinacak.
                    if inline_candidates:
                        self.log.debug(
                            "HTML PDF adaylari buldu [%s]: %d",
                            candidate.source,
                            len(inline_candidates),
                        )

                    return None, candidate

            path = self._download_response_to_file(
                response,
                doi,
            )

            if path:
                return path, candidate

            return None, candidate

        except Exception as error:
            self.log.debug(
                "Candidate hata [%s] %s: %s",
                candidate.source,
                candidate.url,
                error,
            )
            return None, candidate
        finally:
            response.close()

    def _try_landing(
        self,
        candidate: Candidate,
    ) -> list[Candidate]:
        return self.find_pdf_on_page(candidate.url)

    def download(self, doi: str) -> Path | None:
        doi = self.normalize_doi(doi)

        if not doi:
            return None

        existing = self._existing_file(doi)

        if existing:
            self.log.info("Zaten var: %s", existing)
            return existing

        started = time.monotonic()
        queue = self.collect_candidates(doi)
        expanded_landings: set[str] = set()
        attempts = 0

        # Once direct PDF candidates are available, several candidates can
        # be tested simultaneously. Landing pages are expanded first/serially
        # because their discovered links become new candidates.
        while queue and attempts < self.max_candidate_attempts:
            direct = [
                c for c in queue
                if not c.is_landing
            ]
            landings = [
                c for c in queue
                if c.is_landing
            ]

            # Direct adaylar paralel deneniyor.
            if direct:
                batch = direct[: self.pdf_workers]

                for candidate in batch:
                    try:
                        queue.remove(candidate)
                    except ValueError:
                        pass

                with ThreadPoolExecutor(
                    max_workers=min(self.pdf_workers, len(batch)),
                    thread_name_prefix="pdf",
                ) as pool:
                    futures = {
                        pool.submit(
                            self._try_candidate,
                            candidate,
                            doi,
                        ): candidate
                        for candidate in batch
                    }

                    for future in as_completed(futures):
                        candidate = futures[future]
                        attempts += 1

                        try:
                            path, _ = future.result()
                        except Exception as error:
                            self.log.debug(
                                "PDF candidate hata [%s]: %s",
                                candidate.source,
                                error,
                            )
                            path = None

                        if path:
                            self.log.info(
                                "OK [%s] %s -> %s (%.1f MB, %.2fs)",
                                candidate.source,
                                doi,
                                path.name,
                                path.stat().st_size / 1_000_000,
                                time.monotonic() - started,
                            )
                            return path

                continue

            # Direct aday kalmadiysa landing page'i ac.
            if landings:
                candidate = landings.pop(0)

                try:
                    queue.remove(candidate)
                except ValueError:
                    pass

                attempts += 1

                if candidate.url in expanded_landings:
                    continue

                expanded_landings.add(candidate.url)

                found = self._try_landing(candidate)

                # Yeni bulunan PDF adaylarini basa koy.
                queue = found + queue
                continue

            break

        self.log.warning(
            "PDF bulunamadi: %s (%d aday denendi, %.2fs)",
            doi,
            attempts,
            time.monotonic() - started,
        )

        return None

    # ---------------------------------------------------------
    # Batch download
    # ---------------------------------------------------------

    def download_many(
        self,
        dois: list[str],
        workers: int = 8,
    ) -> dict[str, Path | None]:
        results: dict[str, Path | None] = {}

        # duplicate DOI'leri tek kere indir.
        normalized = []
        seen = set()

        for doi in dois:
            normalized_doi = self.normalize_doi(doi)

            if normalized_doi and normalized_doi not in seen:
                seen.add(normalized_doi)
                normalized.append(normalized_doi)

        started = time.monotonic()

        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="doi",
        ) as pool:
            futures = {
                pool.submit(self.download, doi): doi
                for doi in normalized
            }

            # as_completed ile biten sonucu hemen al.
            for future in as_completed(futures):
                doi = futures[future]

                try:
                    results[doi] = future.result()
                except Exception as error:
                    self.log.error(
                        "%s islenirken hata: %s",
                        doi,
                        error,
                    )
                    results[doi] = None

                success = sum(
                    1 for path in results.values() if path
                )

                self.log.info(
                    "Progress: %d/%d | success=%d | %.1fs",
                    len(results),
                    len(normalized),
                    success,
                    time.monotonic() - started,
                )

        return results

    # ---------------------------------------------------------
    # Yardimcilar
    # ---------------------------------------------------------

    @staticmethod
    def _is_pdf(content: bytes) -> bool:
        """PDF magic bytes ilk 2 KB icinde aranir."""
        return len(content) >= 4 and b"%PDF" in content[:2048]

    def _safe_name(self, doi: str) -> str:
        return re.sub(
            r"[^\w.-]",
            "_",
            doi,
        )[:120] + ".pdf"

    def _existing_file(self, doi: str) -> Path | None:
        path = self.output_dir / self._safe_name(doi)

        return (
            path
            if path.exists() and path.stat().st_size > 2048
            else None
        )
