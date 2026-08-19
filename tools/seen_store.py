from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone

import psycopg

from .env_util import load_project_dotenv

load_project_dotenv()

_DSN = os.environ.get(
    "SEEN_STORE_DSN",
    "postgresql://litellm:litellm@127.0.0.1:5432/funding_scout",
)


def _conn():
    conn = psycopg.connect(_DSN)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS marks(qid TEXT PRIMARY KEY, since TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS seen("
        "qid TEXT, key TEXT, call_id TEXT, first_seen_at TEXT, "
        "PRIMARY KEY(qid, key))"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS works("
        "key TEXT PRIMARY KEY, doi TEXT, title TEXT, abstract TEXT, "
        "publication_year INTEGER, first_seen_at TEXT)"
    )
    return conn


def work_key(work: dict) -> str:
    doi = (work.get("doi") or "").lower().removeprefix("https://doi.org/")
    return doi or work.get("id", "")


def query_id(*parts) -> str:
    return hashlib.sha256(json.dumps(list(parts), sort_keys=True).encode()).hexdigest()[:16]


def get_since(qid: str) -> str | None:
    conn = _conn()
    try:
        row = conn.execute("SELECT since FROM marks WHERE qid=%s", (qid,)).fetchone()
        conn.commit()
        return row[0] if row else None
    finally:
        conn.close()


def is_seen(qid: str, key: str) -> bool:
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT 1 FROM seen WHERE qid=%s AND key=%s", (qid, key)
        ).fetchone()
        conn.commit()
        return row is not None
    finally:
        conn.close()


def mark_seen(qid: str, key: str, call_id: str | None = None) -> None:
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO seen(qid, key, call_id, first_seen_at) VALUES(%s, %s, %s, %s) "
            "ON CONFLICT(qid, key) DO UPDATE SET "
            "call_id = COALESCE(seen.call_id, EXCLUDED.call_id)",
            (qid, key, call_id or None, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def save_work(key: str, record: dict) -> None:
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO works(key, doi, title, abstract, publication_year, first_seen_at) "
            "VALUES(%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT(key) DO NOTHING",
            (
                key,
                record.get("doi"),
                record.get("title"),
                record.get("abstract"),
                record.get("publication_year"),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def works_for_call(call_id: str) -> list[dict]:
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT w.doi, w.title, w.abstract, w.publication_year "
            "FROM seen s JOIN works w ON s.key = w.key "
            "WHERE s.call_id = %s ORDER BY w.publication_year DESC",
            (call_id,),
        ).fetchall()
        conn.commit()
        return [
            {"doi": doi, "title": title, "abstract": abstract, "publication_year": publication_year}
            for doi, title, abstract, publication_year in rows
        ]
    finally:
        conn.close()


def set_watermark(qid: str, days_back: int = 2) -> None:
    since = (date.today() - timedelta(days=days_back)).isoformat()
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO marks(qid, since) VALUES(%s, %s) "
            "ON CONFLICT(qid) DO UPDATE SET since=EXCLUDED.since",
            (qid, since),
        )
        conn.commit()
    finally:
        conn.close()
