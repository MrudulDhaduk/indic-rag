"""The corpus manifest: the single source of truth for *which* documents exist.

PDFs are not committed (size, and they are public and re-fetchable). The
manifest records where each one came from and its sha256, so a re-download
that silently changed (regulators do replace files in place) is detected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class DocEntry(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")  # stable slug, used in citations
    regulator: Literal["RBI", "SEBI"]
    title: str
    language: Literal["en", "hi"]
    doc_type: Literal["master_direction", "master_circular", "circular", "faq"]
    source_page: str  # human-facing page the PDF is linked from
    url: str  # direct PDF URL
    published: str | None = None  # ISO date if known
    sha256: str | None = None  # filled in after first successful download
    bytes: int | None = None

    @property
    def filename(self) -> str:
        return f"{self.id}.pdf"


class Manifest(BaseModel):
    version: int = 1
    documents: list[DocEntry]

    def by_id(self, doc_id: str) -> DocEntry:
        for doc in self.documents:
            if doc.id == doc_id:
                return doc
        raise KeyError(doc_id)


def load_manifest(path: Path) -> Manifest:
    manifest = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    ids = [d.id for d in manifest.documents]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate document ids in manifest: {dupes}")
    return manifest


def save_manifest(manifest: Manifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
