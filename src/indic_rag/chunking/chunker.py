"""Page-aware, structure-aware chunking of parsed pages.

Pipeline:  pages -> paragraphs (joined across page breaks) -> atoms (paragraphs, or
sentences of oversized paragraphs; each atom knows its pages and heading path)
-> greedy packing into chunks.

Rules that matter for retrieval quality and for citations:

* A chunk never mixes two FAQ entries; an FAQ entry that is too long is split by
  sentence and the question is repeated at the top of every piece.
* Headings are never left dangling at the end of a chunk, and a heading starts a
  new chunk once the current one has reached ``min_chars``.
* Every chunk records the exact pages it draws text from (``page_start`` /
  ``page_end`` are what the UI cites). A paragraph that runs across a page break
  is kept whole and carries both pages.
* Splits inside a paragraph overlap by ``overlap_chars`` so a fact on the boundary
  appears whole in one of the chunks; splits at paragraph boundaries do not.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel

from indic_rag.corpus.manifest import DocEntry, Manifest
from indic_rag.ingest.clean import DEVANAGARI, detect_language
from indic_rag.ingest.parse import PageRecord, load_pages

log = logging.getLogger(__name__)

CHUNKER_VERSION = 1


@dataclass(frozen=True)
class ChunkConfig:
    target_chars: int = 1100  # stop adding paragraphs once a chunk would pass this
    min_chars: int = 350  # do not close a chunk on a heading/paragraph before this
    max_chars: int = 1700  # hard ceiling (long paragraphs are split by sentence)
    overlap_chars: int = 160  # carried over when a paragraph is split mid-way


class Chunk(BaseModel):
    chunk_id: str  # "<doc_id>:<0000>"
    doc_id: str
    title: str
    regulator: str
    doc_type: str
    language: str  # detected on the chunk text ("en" | "hi")
    published: str | None = None
    source_url: str
    page_start: int  # 1-based PDF page indexes
    page_end: int
    heading_path: list[str]
    question: str | None = None  # FAQ entries only
    text: str
    n_chars: int
    n_words: int

    @property
    def pages(self) -> list[int]:
        return list(range(self.page_start, self.page_end + 1))

    @property
    def index_text(self) -> str:
        """What gets embedded / BM25-indexed: the chunk plus the context a reader
        would have from the page (document title and section path)."""
        context = " > ".join([self.title, *self.heading_path])
        return f"{context}\n{self.text}"


# --------------------------------------------------------------------------- lines

_TOC_LEADER = re.compile(r"(?:\.\s?){4,}\s*\d+\s*$")
_PAGE_NO = re.compile(r"^(?:page\s+)?\d{1,3}(?:\s+of\s+\d{1,3})?$", re.I)
_TERMINAL = tuple(".?!।:;)”\"'’")

_LEVEL1 = re.compile(
    r"^(?:chapter|part|section|annex(?:ure)?|appendix|schedule|"
    r"अध्याय|भाग|खंड|अनुबंध|परिशिष्ट|अनुलग्नक)\b", re.I)
_LEVEL2_ALPHA = re.compile(r"^[A-Z]\.\s+\S")
_LEVEL3_NUM = re.compile(r"^\d{1,3}\.\s+[A-Z]")

_FAQ_PREFIXED = re.compile(
    # OCR mangles the Hindi marker ("प्रश् न", "प्रशन"), so allow a few stray characters
    r"^(?:Q\.?\s*(\d+)\s*[.:]|प्र[\u0900-\u097F\u200d ]{0,6}?न\s*(\d+)\s*[.:]"
    r"|प्र\.\s*(\d+)\s*\.)\s*(?=\S)")
_FAQ_BARE = re.compile(r"^(\d{1,3})\.\s+(?=\S)")


def _heading_level(line: str, *, faq_doc: bool) -> int | None:
    """Level of a heading line (1 = chapter-like), or None for ordinary text."""
    if len(line) > 110 or line.endswith((".", ":", ";", ",", "।")) or _TOC_LEADER.search(line):
        return None
    if len(line.split()) > 16:
        return None
    if _LEVEL1.match(line):
        return 1
    if _LEVEL2_ALPHA.match(line):
        return 2
    if not faq_doc and _LEVEL3_NUM.match(line) and "," not in line and len(line.split()) <= 10:
        return 3
    return None


def _faq_number(line: str, last: int | None) -> int | None:
    """Question number if `line` opens an FAQ entry, using the running number
    to reject numbered list items inside answers."""
    m = _FAQ_PREFIXED.match(line)
    if m:
        return int(next(g for g in m.groups() if g))
    m = _FAQ_BARE.match(line)
    if not m:
        return None
    n = int(m.group(1))
    head = line[:400]
    question_like = "?" in head or (len(line) <= 160 and not line.endswith((".", "।")))
    if not question_like:
        # OCR can drop the "?" and fuse question and answer into one long line; the
        # running number is then the only evidence, so demand the exact next number
        return n if last is not None and n == last + 1 and len(line) > 160 else None
    if last is None or n == 1:
        return n if n == 1 or last is None else None
    return n if last < n <= last + 3 else None


def _clean_lines(page: PageRecord) -> list[str]:
    out = []
    for raw in page.text.split("\n"):
        line = raw.strip()
        if not line or _TOC_LEADER.search(line) or _PAGE_NO.match(line):
            continue
        out.append(line)
    return out


# -------------------------------------------------------------------------- blocks


@dataclass
class Block:
    """One paragraph; `segments` keeps the page of each piece so a paragraph that
    spans a page break can still be attributed correctly."""

    segments: list[tuple[int, str]]
    heading_level: int | None = None
    faq_number: int | None = None

    @property
    def text(self) -> str:
        return " ".join(t for _, t in self.segments)


def build_blocks(pages: Iterable[PageRecord], *, faq_doc: bool) -> list[Block]:
    blocks: list[Block] = []
    last_faq: int | None = None
    for page in pages:
        for i, line in enumerate(_clean_lines(page)):
            level = _heading_level(line, faq_doc=faq_doc)
            number = _faq_number(line, last_faq) if faq_doc and level is None else None
            if number is not None:
                last_faq = number
            if i == 0 and blocks and _continues(blocks[-1], line, level, number):
                blocks[-1].segments.append((page.page, line))
                continue
            blocks.append(Block([(page.page, line)], level, number))
    return blocks


def _continues(prev: Block, line: str, level: int | None, number: int | None) -> bool:
    """Does `line` (first on a new page) continue the paragraph `prev` left open?"""
    if prev.heading_level is not None or level is not None or number is not None:
        return False
    if prev.text.endswith(_TERMINAL):
        return False
    first = line[0]
    return first.islower() or bool(DEVANAGARI.match(first))


# --------------------------------------------------------------------------- atoms


@dataclass(frozen=True)
class Atom:
    text: str
    pages: tuple[int, ...]
    path: tuple[str, ...]  # heading path in force at this atom
    para_start: bool = True
    heading: bool = False
    faq_start: bool = False
    question: str | None = None


_SENTENCE_END = re.compile(r"(?<=[.?!।;])\s+(?=[\(\[\"“‘A-Z0-9ऀ-ॿ])")


def split_sentences(text: str, max_chars: int) -> list[str]:
    """Sentence-split `text`; any sentence still longer than `max_chars` is cut at
    whitespace. Never loses or alters characters other than the cut whitespace."""
    out: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            out.append(sentence[:cut].rstrip())
            sentence = sentence[cut:].lstrip()
        if sentence:
            out.append(sentence)
    return out


def question_of(text: str) -> str:
    """The question part of an FAQ entry's first line."""
    q = text.find("?")
    if 0 < q < 400:
        return text[: q + 1]
    head = text[:200]
    return head.rsplit(" ", 1)[0] if len(text) > 200 and " " in head else head


def _pages_between(segments: list[tuple[int, str]], start: int, end: int) -> tuple[int, ...]:
    pages, pos = [], 0
    for page, seg in segments:
        seg_start, seg_end = pos, pos + len(seg)
        if seg_start < end and seg_end > start:
            pages.append(page)
        pos = seg_end + 1  # the joining space
    return tuple(dict.fromkeys(pages)) or (segments[0][0],)


def build_atoms(blocks: list[Block], cfg: ChunkConfig) -> list[Atom]:
    atoms: list[Atom] = []
    stack: list[tuple[int, str]] = []
    for block in blocks:
        text = block.text
        if block.heading_level is not None:
            while stack and stack[-1][0] >= block.heading_level:
                stack.pop()
            stack.append((block.heading_level, text[:120]))
            atoms.append(Atom(text, (block.segments[0][0],), tuple(t for _, t in stack),
                              heading=True))
            continue
        path = tuple(t for _, t in stack)
        question = question_of(text) if block.faq_number is not None else None
        faq = block.faq_number is not None
        if len(text) <= cfg.max_chars:
            pages = tuple(dict.fromkeys(p for p, _ in block.segments))
            atoms.append(Atom(text, pages, path, faq_start=faq, question=question))
            continue
        pos = 0
        for n, sentence in enumerate(split_sentences(text, cfg.max_chars)):
            start = text.find(sentence[: min(len(sentence), 40)], pos)
            start = pos if start < 0 else start
            pos = start + len(sentence)
            atoms.append(Atom(sentence, _pages_between(block.segments, start, pos), path,
                              para_start=(n == 0), faq_start=faq and n == 0,
                              question=question))
    return atoms


# -------------------------------------------------------------------------- packing


def _join(atoms: list[Atom]) -> str:
    parts: list[str] = []
    for i, a in enumerate(atoms):
        parts.append(("\n" if a.para_start else " ") + a.text if i else a.text)
    return "".join(parts)


def _length(atoms: list[Atom]) -> int:
    return len(_join(atoms))


def pack_atoms(atoms: list[Atom], cfg: ChunkConfig) -> list[list[Atom]]:
    groups: list[list[Atom]] = []
    cur: list[Atom] = []
    question: Atom | None = None  # current FAQ question, repeated on split pieces

    def flush(next_atom: Atom, *, structural: bool) -> None:
        nonlocal cur
        carry: list[Atom] = []
        while len(cur) > 1 and cur[-1].heading:
            carry.insert(0, cur.pop())  # no dangling headings
        if cur:
            groups.append(cur)
        seed: list[Atom] = []
        if not structural and not carry:  # size-driven split
            if question is not None:  # inside an FAQ entry: restate the question
                seed = [replace(question, para_start=True, faq_start=False)]
            elif not next_atom.para_start:  # inside a paragraph: overlap
                seed = []
                tail: list[Atom] = []
                for a in reversed(cur):
                    if _length([a, *tail]) > cfg.overlap_chars:
                        break
                    tail.insert(0, a)
                    if a.para_start:
                        break
                if tail:
                    seed = [replace(tail[0], para_start=True), *tail[1:]]
        cur = seed + carry

    for atom in atoms:
        if atom.faq_start:
            question = replace(atom, text=atom.question or atom.text[:200])
        elif atom.heading:
            question = None
        if cur:
            size = _length(cur + [atom])
            if atom.faq_start or atom.heading and _length(cur) >= cfg.min_chars:
                flush(atom, structural=True)
            elif size > cfg.max_chars or (size > cfg.target_chars
                                          and _length(cur) >= cfg.min_chars):
                flush(atom, structural=False)
        cur.append(atom)
    if cur:
        groups.append(cur)
    return _merge_tail(groups, cfg)


def _merge_tail(groups: list[list[Atom]], cfg: ChunkConfig) -> list[list[Atom]]:
    """Fold a tiny trailing chunk into its predecessor when they share a section."""
    out: list[list[Atom]] = []
    for g in groups:
        if (out and _length(g) < cfg.min_chars // 2 and not g[0].faq_start
                and not any(a.faq_start for a in out[-1])
                and g[0].path == out[-1][-1].path
                and _length(out[-1] + g) <= cfg.max_chars):
            out[-1] = out[-1] + g
        else:
            out.append(g)
    return out


# ---------------------------------------------------------------------- public API


def chunk_document(doc: DocEntry, pages: list[PageRecord],
                   cfg: ChunkConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkConfig()
    blocks = build_blocks(pages, faq_doc=doc.doc_type == "faq")
    groups = pack_atoms(build_atoms(blocks, cfg), cfg)
    if groups and _length(groups[0]) < 80 and not groups[0][0].faq_start and len(groups) > 1:
        groups = groups[1:]  # a lone title line; the title is already in every chunk's context
    chunks: list[Chunk] = []
    for group in groups:
        text = _join(group)
        if sum(c.isalnum() for c in text) < 20:
            continue  # page numbers, rules, stray marks
        first = next((a for a in group if not a.heading), group[0])
        page_numbers = [p for a in group for p in a.pages]
        chunks.append(Chunk(
            chunk_id=f"{doc.id}:{len(chunks):04d}",
            doc_id=doc.id, title=doc.title, regulator=doc.regulator, doc_type=doc.doc_type,
            language=detect_language(text), published=doc.published, source_url=doc.url,
            page_start=min(page_numbers), page_end=max(page_numbers),
            heading_path=list(first.path),
            question=next((a.question for a in group if a.question), None),
            text=text, n_chars=len(text), n_words=len(text.split()),
        ))
    return chunks


def _stats(chunks: list[Chunk]) -> dict:
    sizes = sorted(c.n_chars for c in chunks)
    pick = (lambda q: sizes[min(len(sizes) - 1, int(q * len(sizes)))]) if sizes else (lambda q: 0)
    return {"chunks": len(chunks), "chars_min": sizes[0] if sizes else 0, "chars_p50": pick(0.5),
            "chars_p90": pick(0.9), "chars_max": sizes[-1] if sizes else 0}


def chunk_corpus(manifest: Manifest, parsed_dir: Path, chunks_dir: Path,
                 cfg: ChunkConfig | None = None) -> dict:
    """Chunk every parsed document; writes `<chunks_dir>/<doc_id>.jsonl` atomically."""
    cfg = cfg or ChunkConfig()
    chunks_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"chunker_version": CHUNKER_VERSION, "config": cfg.__dict__, "documents": {}}
    all_chunks: list[Chunk] = []
    for doc in manifest.documents:
        src = parsed_dir / f"{doc.id}.jsonl"
        if not src.exists():
            log.warning("no parsed pages for %s; run `indic-rag parse`", doc.id)
            continue
        chunks = chunk_document(doc, load_pages(src), cfg)
        _write_jsonl(chunks_dir / f"{doc.id}.jsonl", chunks)
        report["documents"][doc.id] = _stats(chunks)
        all_chunks.extend(chunks)
        log.info("chunked %s chunks=%d", doc.id, len(chunks))
    report["totals"] = {**_stats(all_chunks),
                        "documents": len(report["documents"]),
                        "hindi_chunks": sum(c.language == "hi" for c in all_chunks)}
    return report


def _write_jsonl(path: Path, chunks: list[Chunk]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_chunks(chunks_dir: Path, doc_ids: Iterable[str] | None = None) -> list[Chunk]:
    """Load chunks in a stable order (manifest-independent: sorted by file name)."""
    wanted = set(doc_ids) if doc_ids is not None else None
    out: list[Chunk] = []
    for path in sorted(chunks_dir.glob("*.jsonl")):
        if wanted is not None and path.stem not in wanted:
            continue
        with path.open(encoding="utf-8") as fh:
            out.extend(Chunk(**json.loads(line)) for line in fh if line.strip())
    return out


def chunk_fingerprint(chunks: list[Chunk]) -> str:
    """Hash of everything an index depends on; lets later stages detect stale indexes."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.index_text.encode())
    return h.hexdigest()[:16]
