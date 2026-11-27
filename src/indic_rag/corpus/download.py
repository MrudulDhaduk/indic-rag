"""Polite, resumable, verifying downloader for the corpus PDFs.

Failure modes handled (each has a test):
- transient network errors / 429 / 5xx  -> retry with exponential backoff
- an HTML error page served with 200    -> rejected (PDF magic-byte check)
- partial writes                        -> write to *.part, then atomic rename
- upstream file replaced in place       -> sha256 mismatch reported, not hidden
- re-runs                               -> files with matching sha256 are skipped
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from indic_rag.corpus.manifest import DocEntry, Manifest
from indic_rag.logging_utils import get_logger

log = get_logger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0 Safari/537.36 indic-rag/0.1 (research; public documents only)"
)
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


class NotAPdfError(ValueError):
    """Server answered 200 but the body is not a PDF (usually an HTML error page)."""


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS
    return isinstance(exc, httpx.TransportError)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_pdf(client: httpx.Client, url: str, *, attempts: int = 5, max_wait: float = 30) -> bytes:
    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(attempts),
        wait=wait_exponential_jitter(initial=1, max=max_wait),
        reraise=True,
        before_sleep=lambda rs: log.warning(
            "retrying %s (attempt %d): %r", url, rs.attempt_number, rs.outcome.exception()
        ),
    )
    def _get() -> bytes:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.content

    body = _get()
    if not body.lstrip()[:5].startswith(b"%PDF-"):
        raise NotAPdfError(f"{url} did not return a PDF (first bytes: {body[:20]!r})")
    return body


@dataclass
class DownloadResult:
    doc_id: str
    status: str  # downloaded | skipped | changed | failed
    detail: str = ""


def download_one(
    client: httpx.Client, doc: DocEntry, raw_dir: Path, *, force: bool = False, **fetch_kw
) -> DownloadResult:
    target = raw_dir / doc.filename
    if target.exists() and not force:
        have = sha256_bytes(target.read_bytes())
        if doc.sha256 is None or have == doc.sha256:
            doc.sha256, doc.bytes = have, target.stat().st_size
            return DownloadResult(doc.id, "skipped", "already on disk")
    try:
        body = fetch_pdf(client, doc.url, **fetch_kw)
    except (httpx.HTTPError, NotAPdfError) as exc:
        log.error("download failed for %s: %r", doc.id, exc)
        return DownloadResult(doc.id, "failed", repr(exc))

    digest = sha256_bytes(body)
    part = target.with_suffix(".part")
    part.write_bytes(body)
    part.replace(target)

    status = "downloaded"
    if doc.sha256 and doc.sha256 != digest:
        # Regulators sometimes update a PDF in place ("Updated as on ..."). Keep the
        # new file but make the drift loud: the golden set may need re-validation.
        status = "changed"
        log.warning("sha256 changed for %s: %s -> %s", doc.id, doc.sha256[:12], digest[:12])
    doc.sha256, doc.bytes = digest, len(body)
    return DownloadResult(doc.id, status, f"{len(body)} bytes")


def download_corpus(
    manifest: Manifest,
    raw_dir: Path,
    *,
    force: bool = False,
    delay_s: float = 1.0,
    client: httpx.Client | None = None,
    **fetch_kw,
) -> list[DownloadResult]:
    """Download every document; never raises for a single bad document."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True
    )
    results = []
    try:
        for doc in manifest.documents:
            result = download_one(client, doc, raw_dir, force=force, **fetch_kw)
            results.append(result)
            log.info("%-10s %s %s", result.status, doc.id, result.detail)
            if result.status != "skipped" and delay_s:
                time.sleep(delay_s)  # be polite to government servers
    finally:
        if own_client:
            client.close()
    return results
