"""Per-request tracing: one JSON line per answered question, joinable to the logs.

A trace is a flat, human-readable record of what the pipeline did for one request:

    retrieve ──> gate ──> llm ──> validate        (spans with offsets and durations)

plus everything needed to debug a bad answer without re-running it: every retrieved
passage with its score and per-retriever ranks, which passages reached the prompt, hashes
of the exact prompt/response (to match against the LLM disk cache), token counts, cache
hit, validation findings, and the final status/refusal reason.

Traces are appended to ``data/traces/traces-YYYY-MM-DD.jsonl`` (one file per UTC day, so
retention is "delete old files"). Writes are a single ``O_APPEND`` write under a lock, so
concurrent API requests cannot interleave lines. ``store_text=False`` drops the question
and answer text (keeping a hash) for deployments where questions may be sensitive.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from indic_rag.answering.pipeline import Answer
    from indic_rag.retrieval import ChunkFilter

log = logging.getLogger(__name__)

SPAN_ORDER = ("decompose", "retrieve", "gate", "llm", "validate")


@dataclass
class Span:
    name: str
    start_ms: float  # offset from the start of the request
    duration_ms: float
    attrs: dict = field(default_factory=dict)


@dataclass
class Trace:
    request_id: str
    ts: str  # UTC ISO-8601
    status: str
    refusal_reason: str | None
    language: str
    question: str | None
    question_sha: str
    answer: str | None
    total_ms: float
    spans: list[Span]
    retrieved: list[dict]  # every hit: chunk_id, score, ranks, used_in_prompt, cited
    filter: dict
    llm: dict
    validation: dict
    warnings: list[str]
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Trace:
        d = dict(d)
        d["spans"] = [Span(**s) for s in d.get("spans", [])]
        return cls(**d)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _filter_dict(flt: ChunkFilter | None) -> dict:
    if flt is None:
        return {}
    return {k: sorted(v) for k, v in vars(flt).items() if v}


def build_trace(ans: Answer, *, flt: ChunkFilter | None = None, store_text: bool = True) -> Trace:
    """Turn a finished Answer into a Trace. Spans are sequential, so offsets are cumulative."""
    t = ans.timings_ms
    gate_attrs = dict(ans.gate)
    gate_attrs["outcome"] = ("refused" if ans.refusal_reason == "low_retrieval_confidence"
                             else "passed" if ans.gate.get("applied") else "skipped")
    plan = [("decompose", t.get("decompose"), {"sub_queries": list(ans.sub_queries)}),
            ("retrieve", t.get("retrieve"), {"hits": len(ans.retrieved)}),
            ("gate", 0.0 if ans.gate else None, gate_attrs),
            ("llm", t.get("llm"), {k: ans.llm[k] for k in
                                   ("model", "calls", "cached", "prompt_tokens",
                                    "completion_tokens", "attempts", "prompt_sha",
                                    "response_sha") if k in ans.llm}),
            ("validate", t.get("validate"), {"ok": ans.validation.get("ok")}
             if ans.validation else {})]
    spans, cursor = [], 0.0
    for name, dur, attrs in plan:
        if dur is None:
            continue
        spans.append(Span(name, round(cursor, 1), dur, attrs))
        cursor += dur

    used = {c.chunk_id for c in ans.sources}
    cited = {c.chunk_id for c in ans.citations}
    retrieved = [{"rank": i, "chunk_id": c.chunk_id, "doc_id": c.doc_id,
                  "pages": [c.page_start, c.page_end], "score": c.score, "ranks": c.ranks,
                  "in_prompt": c.chunk_id in used, "cited": c.chunk_id in cited}
                 for i, c in enumerate(ans.retrieved, 1)]
    return Trace(
        request_id=ans.request_id, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        status=ans.status, refusal_reason=ans.refusal_reason, language=ans.language,
        question=ans.question if store_text else None, question_sha=_sha(ans.question),
        answer=ans.answer if store_text else None, total_ms=round(cursor, 1), spans=spans,
        retrieved=retrieved, filter=_filter_dict(flt), llm=dict(ans.llm),
        validation=dict(ans.validation), warnings=list(ans.warnings), error=ans.error)


class TraceStore:
    """Append-only JSONL trace store; also the ``TraceSink`` the pipeline records into."""

    def __init__(self, directory: Path, *, store_text: bool = True) -> None:
        self.dir = Path(directory)
        self.store_text = store_text
        self._lock = threading.Lock()

    def _file(self) -> Path:
        return self.dir / f"traces-{time.strftime('%Y-%m-%d', time.gmtime())}.jsonl"

    def record(self, answer: Answer, *, flt: ChunkFilter | None = None) -> Trace:
        trace = build_trace(answer, flt=flt, store_text=self.store_text)
        line = json.dumps(trace.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self._file(), "a", encoding="utf-8") as fh:
                fh.write(line)
        return trace

    def files(self) -> list[Path]:
        return sorted(self.dir.glob("traces-*.jsonl")) if self.dir.exists() else []

    def _iter(self) -> Iterator[Trace]:
        """Oldest first. A corrupt line (e.g. a crash mid-write) is skipped, not fatal."""
        for path in self.files():
            yield from self._read(path)

    def recent(self, n: int = 20) -> list[Trace]:
        """The newest ``n`` traces, newest first."""
        out: list[Trace] = []
        for path in reversed(self.files()):
            out.extend(reversed(list(self._read(path))))
            if len(out) >= n:
                break
        return out[:n]

    def _read(self, path: Path) -> Iterator[Trace]:
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    yield Trace.from_dict(json.loads(line))
                except (ValueError, TypeError):
                    log.warning("skipping unreadable trace line %s:%d", path.name, n)

    def get(self, request_id: str) -> Trace | None:
        """Look up by full id or unique prefix (newest match wins)."""
        found = None
        for t in self._iter():
            if t.request_id == request_id or (request_id and t.request_id.startswith(request_id)):
                found = t
        return found


def render_trace(t: Trace) -> str:
    """Compact terminal view of one trace."""
    lines = [f"request {t.request_id}  {t.ts}  {t.status}"
             + (f" / {t.refusal_reason}" if t.refusal_reason else "")
             + f"  lang={t.language}  total={t.total_ms:.0f} ms"]
    if t.question is not None:
        lines.append(f"  Q: {t.question}")
    for s in t.spans:
        extra = {k: v for k, v in s.attrs.items() if v not in (None, "")}
        lines.append(f"  {s.name:<9}+{s.start_ms:>7.1f} ms  {s.duration_ms:>8.1f} ms  "
                     + " ".join(f"{k}={v}" for k, v in extra.items()))
    lines.append("  retrieved:")
    for r in t.retrieved:
        flags = ("P" if r["in_prompt"] else "-") + ("C" if r["cited"] else "-")
        ranks = ",".join(f"{k}:{v}" for k, v in r["ranks"].items())
        lines.append(f"   {r['rank']:>2} [{flags}] {r['score']:.3f}  {r['chunk_id']}  "
                     f"p.{r['pages'][0]}-{r['pages'][1]}" + (f"  ({ranks})" if ranks else ""))
    lines.append("   (P = shown to the LLM, C = cited in the answer)")
    for w in t.warnings:
        lines.append(f"  warning: {w}")
    if t.error:
        lines.append(f"  error: {t.error}")
    return "\n".join(lines)
