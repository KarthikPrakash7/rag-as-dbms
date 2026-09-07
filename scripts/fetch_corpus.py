"""Fetch the PostgreSQL documentation + release notes corpus into data/corpus/.

Run once (host-side, not containerized): `python scripts/fetch_corpus.py`.
Writes one JSON record per page to data/corpus/*.json (gitignored). Each
record: {id, url, title, text, doc_type, published_date, version_tag, section_path}.

Kept deliberately small (a curated page list, not a full crawl) so the corpus
stays fast to re-fetch and cheap to re-embed while iterating on chunking/retrieval.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

DOCS_BASE = "https://www.postgresql.org/docs/current"
RELEASE_BASE = "https://www.postgresql.org/docs/release"

# Core concept pages: the "spec" content (MVCC, WAL, indexing, replication, ...).
CONCEPT_PAGES = [
    ("mvcc-intro.html", "MVCC"),
    ("wal-intro.html", "Write-Ahead Logging"),
    ("indexes.html", "Indexes"),
    ("indexes-types.html", "Index Types"),
    ("indexes-multicolumn.html", "Multicolumn Indexes"),
    ("high-availability.html", "High Availability, Load Balancing, and Replication"),
    ("warm-standby.html", "Log-Shipping Standby Servers"),
    ("runtime-config-replication.html", "Replication Runtime Config"),
    ("transaction-iso.html", "Transaction Isolation"),
    ("explicit-locking.html", "Explicit Locking"),
    ("mvcc-caveats.html", "MVCC Caveats"),
    ("storage-page-layout.html", "Database Page Layout"),
    ("planner-stats.html", "Planner Statistics"),
    ("using-explain.html", "Using EXPLAIN"),
    ("routine-vacuuming.html", "Routine Vacuuming"),
    ("sql-explain.html", "EXPLAIN"),
    ("functions-json.html", "JSON Functions and Operators"),
    ("datatype-json.html", "JSON Types"),
    ("textsearch-intro.html", "Full Text Search Introduction"),
    ("logical-replication.html", "Logical Replication"),
    ("backup.html", "Backup and Restore"),
    ("continuous-archiving.html", "Continuous Archiving and PITR"),
    ("sql-createindex.html", "CREATE INDEX"),
    ("gin-intro.html", "GIN Indexes"),
    ("gist-intro.html", "GiST Indexes"),
    ("btree-behavior.html", "B-Tree Index Behavior"),
]

# Release notes: naturally dated content, good for temporal-filter queries.
RELEASE_VERSIONS = ["17.0", "16.4", "16.0", "15.8", "15.0", "14.13", "13.16"]


def _clean_text(soup: BeautifulSoup) -> str:
    for tag in soup.select("script, style, nav, .navheader, .navfooter"):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _record_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def fetch_page(client: httpx.Client, url: str) -> BeautifulSoup | None:
    try:
        resp = client.get(url, timeout=30, follow_redirects=True)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        print(f"  ! failed {url}: {exc}", file=sys.stderr)
        return None
    return BeautifulSoup(resp.text, "html.parser")


def fetch_concepts(client: httpx.Client, out_dir: Path) -> int:
    count = 0
    for slug, title in CONCEPT_PAGES:
        url = f"{DOCS_BASE}/{slug}"
        print(f"fetching concept: {url}")
        soup = fetch_page(client, url)
        if soup is None:
            continue
        main = soup.select_one("#docContent") or soup
        text = _clean_text(main)
        if len(text) < 200:
            continue
        record = {
            "id": _record_id(url),
            "url": url,
            "title": title,
            "text": text,
            "doc_type": "concept",
            "published_date": None,
            "version_tag": "current",
            "section_path": slug.replace(".html", ""),
        }
        (out_dir / f"{record['id']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        count += 1
        time.sleep(0.3)
    return count


def fetch_release_notes(client: httpx.Client, out_dir: Path) -> int:
    count = 0
    for version in RELEASE_VERSIONS:
        url = f"{RELEASE_BASE}/{version}/"
        print(f"fetching release notes: {url}")
        soup = fetch_page(client, url)
        if soup is None:
            continue
        main = soup.select_one("#docContent") or soup
        text = _clean_text(main)
        if len(text) < 100:
            continue
        published = None
        match = re.search(r"Release date:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", text)
        if match:
            published = match.group(1)
        record = {
            "id": _record_id(url),
            "url": url,
            "title": f"PostgreSQL {version} Release Notes",
            "text": text,
            "doc_type": "release_notes",
            "published_date": published,
            "version_tag": version,
            "section_path": f"release/{version}",
        }
        (out_dir / f"{record['id']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        count += 1
        time.sleep(0.3)
    return count


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(headers={"User-Agent": "rag-dbms-project-corpus-fetcher/0.1"}) as client:
        n_concepts = fetch_concepts(client, out_dir)
        n_releases = fetch_release_notes(client, out_dir)

    print(f"\nWrote {n_concepts} concept pages + {n_releases} release-note pages to {out_dir}")


if __name__ == "__main__":
    main()
