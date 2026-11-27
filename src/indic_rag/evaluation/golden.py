"""The golden set: 100 labelled questions, and the checks that keep the labels honest.

A golden case extends a retrieval case (question + gold doc/pages) with a reference
answer, so the same file drives retrieval metrics (M7) and answer metrics (M13).

Gold semantics
--------------
`gold` lists the passages that support the reference answer.

* ``multi_hop`` case: **all** of them are needed, so recall@k is the metric that matters.
* otherwise: **any one** of them is enough. Several usually means the same fact appears
  in an English FAQ and its Hindi twin, or in an FAQ and the master direction behind it;
  citing either is correct, so hit@k and MRR are the metrics that matter and recall@k is
  reported as coverage, not as a target.

`validate_cases` catches the label errors that would silently corrupt every later
number: a document that is not in the corpus, a page the document does not have, an
answerable case with no reference answer, an unanswerable case that smuggles in gold,
or a reference written in the wrong script.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from indic_rag.chunking import Chunk
from indic_rag.evaluation.retrieval import RetrievalCase
from indic_rag.ingest.clean import devanagari_ratio

LANGUAGES = ("en", "hi")
CATEGORIES = ("answerable_en", "answerable_hi", "cross_lingual", "multi_hop",
              "unanswerable_offtopic", "unanswerable_outside_corpus",
              "unanswerable_false_premise")


class GoldenCase(RetrievalCase):
    answerable: bool = True
    reference: str = ""  # reference answer, in the language of the question
    multi_hop: bool = False  # every gold source is needed, not just one
    notes: str = ""

    @property
    def unanswerable(self) -> bool:
        return not self.answerable

    @property
    def gold_doc_ids(self) -> list[str]:
        return [g.doc_id for g in self.gold]


class GoldenStats(dict):
    """Counts by category/language, printable as a short table."""

    def render(self) -> str:
        lines = [f"{self['n']} cases: {self['answerable']} answerable, "
                 f"{self['unanswerable']} unanswerable, {self['multi_hop']} multi-hop",
                 f"documents covered: {self['documents']} of {self['corpus_documents']}"]
        for field in ("by_category", "by_language"):
            lines.append("  " + "  ".join(f"{k}={v}" for k, v in sorted(self[field].items())))
        return "\n".join(lines)


def load_golden(path: Path) -> list[GoldenCase]:
    with Path(path).open(encoding="utf-8") as fh:
        return [GoldenCase(**json.loads(line)) for line in fh if line.strip()]


def _pages_of(chunks: Sequence[Chunk], doc_id: str) -> set[int]:
    pages: set[int] = set()
    for c in chunks:
        if c.doc_id == doc_id:
            pages.update(range(c.page_start, c.page_end + 1))
    return pages


def validate_cases(cases: Sequence[GoldenCase], chunks: Sequence[Chunk]) -> list[str]:
    """Return a list of problems; empty means the golden set is internally consistent
    and every gold label points at a page that exists in the corpus."""
    problems: list[str] = []
    pages_by_doc = {doc: _pages_of(chunks, doc) for doc in {c.doc_id for c in chunks}}

    def bad(case_id: str, msg: str) -> None:
        problems.append(f"{case_id}: {msg}")

    for cid, n in Counter(c.id for c in cases).items():
        if n > 1:
            problems.append(f"{cid}: duplicate id ({n} cases)")
    for question, n in Counter(c.question.strip().lower() for c in cases).items():
        if n > 1:
            problems.append(f"duplicate question ({n}x): {question[:60]}")

    for c in cases:
        if not c.question.strip():
            bad(c.id, "empty question")
        if c.language not in LANGUAGES:
            bad(c.id, f"unknown language {c.language!r}")
        if c.category not in CATEGORIES:
            bad(c.id, f"unknown category {c.category!r}")
        if c.answerable != bool(c.gold):
            bad(c.id, f"answerable={c.answerable} but {len(c.gold)} gold source(s)")
        if c.answerable and not c.reference.strip():
            bad(c.id, "answerable case without a reference answer")
        if c.unanswerable:
            if c.reference.strip():
                bad(c.id, "unanswerable case with a reference answer")
            if c.multi_hop:
                bad(c.id, "unanswerable case marked multi-hop")
        if c.multi_hop and len(c.gold) < 2:
            bad(c.id, "multi-hop case with fewer than 2 gold sources")
        if c.category == "multi_hop" and not c.multi_hop:
            bad(c.id, "category multi_hop but multi_hop flag is false")
        if c.language == "hi" and c.question and devanagari_ratio(c.question) < 0.3:
            bad(c.id, "language is hi but the question is not in Devanagari")
        if c.language == "en" and devanagari_ratio(c.question) >= 0.3:
            bad(c.id, "language is en but the question is in Devanagari")
        if c.reference and c.language == "hi" and devanagari_ratio(c.reference) < 0.3:
            bad(c.id, "reference answer is not in the language of the question")

        for g in c.gold:
            pages = pages_by_doc.get(g.doc_id)
            if pages is None:
                bad(c.id, f"gold doc {g.doc_id!r} is not in the corpus")
                continue
            missing = [p for p in g.pages if p not in pages]
            if missing:
                bad(c.id, f"gold doc {g.doc_id} has no page(s) {missing} "
                          f"(document has 1-{max(pages)})")
        for doc in c.exclude_docs:
            if doc not in pages_by_doc:
                bad(c.id, f"exclude_docs mentions unknown doc {doc!r}")
    return problems


def golden_stats(cases: Sequence[GoldenCase], chunks: Sequence[Chunk]) -> GoldenStats:
    docs = {g.doc_id for c in cases for g in c.gold}
    return GoldenStats(
        n=len(cases),
        answerable=sum(c.answerable for c in cases),
        unanswerable=sum(c.unanswerable for c in cases),
        multi_hop=sum(c.multi_hop for c in cases),
        documents=len(docs),
        corpus_documents=len({c.doc_id for c in chunks}),
        by_category=dict(sorted(Counter(c.category for c in cases).items())),
        by_language=dict(sorted(Counter(c.language for c in cases).items())),
        by_gold_doc=dict(sorted(Counter(g.doc_id for c in cases for g in c.gold).items())),
    )
