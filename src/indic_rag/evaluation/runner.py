"""End-to-end evaluation on the golden set: one *arm* = one system configuration.

    for each arm:  for each golden case:
        answer = pipeline.answer(question)               (cached generator call)
        deterministic metrics from gold labels           (metrics.py)
        judged metrics for answered cases                (judge.py, cached judge calls)
    -> rows (one per case, kept for failure analysis)  -> summary  -> comparison table

Arms differ in exactly one thing at a time so the table reads as an ablation:

    bm25           BM25 only                              gate 2 only
    dense          dense only        = the BASELINE       gate 2 only
    hybrid         BM25 + dense, RRF                      gate 2 only
    dense_rerank   dense top-10 -> cross-encoder          gate 1 + gate 2
    rerank_nogate  BM25 + dense interleaved -> cross-encoder, gate 1 off
    rerank         the same with gate 1 on                gate 1 + gate 2

Gate 1 (refuse when the top reranker probability is low) needs calibrated scores, so it
exists only in the reranked arms; every arm keeps gate 2 (the model's own abstention)
and citation validation. Which arm is the shipped default is a setting
(`INDIC_RAG_ANSWER_MODE`), decided by this table.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from indic_rag.answering.pipeline import Answer, AnswerConfig, AnswerPipeline
from indic_rag.chunking import Chunk
from indic_rag.config import Settings
from indic_rag.evaluation import metrics as M
from indic_rag.evaluation.golden import GoldenCase
from indic_rag.evaluation.judge import Judge
from indic_rag.llm import LLMClient, LLMDailyQuotaError
from indic_rag.retrieval.hybrid import HybridRetriever, Retriever
from indic_rag.retrieval.types import ChunkFilter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Arm:
    name: str
    retriever: str  # bm25 | dense | hybrid | dense_rerank | rerank
    gate1: bool
    description: str
    decompose: bool = False


ARMS: dict[str, Arm] = {a.name: a for a in (
    Arm("bm25", "bm25", False, "BM25 only"),
    Arm("dense", "dense", False, "dense only (bge-m3) - baseline"),
    Arm("hybrid", "hybrid", False, "BM25 + dense, RRF"),
    Arm("dense_rerank", "dense_rerank", True, "dense top-10 -> reranker, gate 1"),
    Arm("rerank_nogate", "rerank", False, "BM25 + dense -> reranker, gate 1 off"),
    Arm("rerank", "rerank", True, "BM25 + dense -> reranker, gate 1"),
    Arm("dense_decompose", "dense", False, "dense, multi-fact questions split into sub-queries",
        decompose=True),
)}
BASELINE = "dense"


def build_retrievers(settings: Settings, chunks: Sequence[Chunk],
                     names: Sequence[str]) -> dict[str, Retriever]:
    """Every retriever the requested arms need, sharing one BM25 index, one dense index
    and one cross-encoder (loading bge-m3 twice would double memory)."""
    from indic_rag.retrieval.bm25 import BM25Index
    from indic_rag.retrieval.dense import DenseIndex
    from indic_rag.retrieval.factory import make_embedder
    from indic_rag.retrieval.reranker import CrossEncoderReranker, RerankedRetriever, ScoreCache

    wanted = set(names)
    out: dict[str, Retriever] = {}
    bm25 = BM25Index.load(settings.index_dir, chunks) if wanted - {"dense", "dense_rerank"} \
        else None
    dense = DenseIndex.load(settings.index_dir / "dense", make_embedder(settings), chunks) \
        if wanted - {"bm25"} else None
    depth = max(settings.bm25_top_k, settings.dense_top_k)
    if "bm25" in wanted:
        out["bm25"] = bm25
    if "dense" in wanted:
        out["dense"] = dense
    if "hybrid" in wanted:
        out["hybrid"] = HybridRetriever(bm25, dense, rrf_k=settings.rrf_k, depth=depth)
    if wanted & {"rerank", "dense_rerank"}:
        reranker = CrossEncoderReranker(settings.reranker_model, settings.models_dir,
                                        batch_size=settings.reranker_batch_size,
                                        max_length=settings.reranker_max_length)
        cache = ScoreCache(settings.cache_dir / "rerank_scores.sqlite")
        bases = {"rerank": lambda: HybridRetriever(bm25, dense, depth=depth, fusion="interleave"),
                 "dense_rerank": lambda: dense}
        for name in wanted & set(bases):
            out[name] = RerankedRetriever(bases[name](), reranker, chunks,
                                          candidates=settings.rerank_candidates, cache=cache)
    return out


def arm_pipeline(arm: Arm, retriever: Retriever, llm: LLMClient, chunks: Sequence[Chunk],
                 settings: Settings) -> AnswerPipeline:
    config = AnswerConfig(refusal_threshold=settings.refusal_threshold if arm.gate1 else None,
                          min_source_score=settings.min_source_score,
                          context_chunks=settings.rerank_top_n,
                          strict_citations=settings.strict_citations,
                          decompose=arm.decompose)
    return AnswerPipeline(retriever=retriever, llm=llm, chunks=chunks, config=config)


# ----------------------------------------------------------------------- one case


def evaluate_case(pipeline: AnswerPipeline, case: GoldenCase, judge: Judge | None,
                  by_id: dict[str, Chunk], *, arm: str = "") -> dict:
    flt = ChunkFilter.of(exclude_doc_ids=case.exclude_docs) if case.exclude_docs else None
    ans = pipeline.answer(case.question, flt=flt, request_id=f"eval-{arm}-{case.id}")
    return score_answer(ans, case, judge, by_id)


def score_answer(ans: Answer, case: GoldenCase, judge: Judge | None,
                 by_id: dict[str, Chunk]) -> dict:
    retrieved = [by_id[c.chunk_id] for c in ans.retrieved]
    # what the generator saw; for a gate-1 refusal, what it would have seen
    context = [by_id[c.chunk_id] for c in (ans.sources or ans.retrieved)]
    cited = [by_id[c.chunk_id] for c in ans.citations]
    row: dict = {
        "id": case.id, "category": case.category, "language": case.language,
        "answerable": case.answerable, "multi_hop": case.multi_hop, "question": case.question,
        "status": ans.status, "refusal_reason": ans.refusal_reason, "error": ans.error,
        "top_score": round(ans.top_score, 4), "gate1_applied": bool(ans.gate.get("applied")),
        "answer": ans.answer if ans.answered else "",
        "context": [c.chunk_id for c in context],
        "cited": [{"chunk_id": c.chunk_id, "pages": [c.page_start, c.page_end]} for c in cited],
        "warnings": ans.warnings,
        "generator": {k: ans.llm.get(k) for k in ("calls", "cached", "prompt_tokens",
                                                   "completion_tokens")} if ans.llm else {},
        "retrieve_ms": ans.timings_ms.get("retrieve"),
        "sub_queries": ans.sub_queries,
    }
    if case.answerable:
        row["first_relevant_rank"] = M.first_relevant_rank(retrieved, case)
        row["context_precision"] = round(M.context_precision(context, case), 4)
        row["context_recall"] = round(M.context_recall(context, case), 4)
    if not ans.answered:
        # a refusal of an answerable question is a wrong answer, not a missing value
        if case.answerable and ans.status == "refused":
            row["correctness"] = 0.0
        return row

    if case.answerable:
        row["citation_precision"] = M.citation_precision(cited, case)
        row["citation_recall"] = M.citation_recall(cited, case)
    if judge is None:
        return row
    faith = judge.faithfulness(ans.answer, context)
    if faith is not None:
        row["faithfulness"] = faith.score
        row["citation_judged"] = faith.citation_score
        row["claims"] = [c.model_dump() for c in faith.claims]
    if case.answerable:
        verdict = judge.correctness(case.question, case.reference, ans.answer)
        if verdict is not None:
            row["correctness"] = verdict.score
            row["correctness_verdict"] = verdict.model_dump()
        rel = judge.relevancy(case.question, ans.answer, ans.language)
        if rel is not None:
            row["relevancy"] = rel.score
            row["relevancy_questions"] = rel.questions
    return row


def is_complete(row: dict) -> bool:
    """A row that needs no re-run: generation did not fail and, if the arm is judged,
    every judgement that applies to the case is present."""
    if row["status"] == "error":
        return False
    if row["status"] != "answered" or not row.get("judged", True):
        return True
    if row.get("faithfulness") is None:
        return False
    return not row["answerable"] or (row.get("correctness") is not None
                                     and row.get("relevancy") is not None)


def run_arm(arm: Arm, pipeline: AnswerPipeline, cases: Sequence[GoldenCase],
            judge: Judge | None, by_id: dict[str, Chunk],
            progress: Callable[[int, dict], None] | None = None, *,
            existing: Sequence[dict] = (),
            checkpoint: Callable[[list[dict]], None] | None = None) -> tuple[list[dict], bool]:
    """Returns (rows, finished). Resumable: complete rows in `existing` are kept, not
    recomputed. A case that hits the exhausted daily LLM quota is left out (an error row
    would be noise, not data) and finished is False; the loop still visits the remaining
    cases, because those whose calls are all in the disk cache complete for free."""
    done = {r["id"]: r for r in existing
            if is_complete(r) and (r.get("judged", True) or judge is None)}
    fallback = {r["id"]: r for r in existing if is_complete(r)}  # e.g. unjudged rows
    rows: list[dict] = []
    skipped = 0
    for i, case in enumerate(cases, 1):
        row = done.get(case.id)
        if row is None:
            try:
                row = evaluate_case(pipeline, case, judge, by_id, arm=arm.name)
                quota = (row.get("error") or "").startswith(LLMDailyQuotaError.__name__)
            except LLMDailyQuotaError:
                quota = True
            if quota:
                skipped += 1
                log.warning("arm %s: daily quota spent, %s left for the next run",
                            arm.name, case.id)
                if case.id in fallback:  # never lose a row we already had
                    rows.append(fallback[case.id])
                continue
            row["judged"] = judge is not None
            rows.append(row)
            if checkpoint:
                checkpoint(rows)
        else:
            rows.append(row)
        if progress:
            progress(i, row)
    return rows, skipped == 0


# ----------------------------------------------------------------------- aggregation


def _answerable(rows: Sequence[dict]) -> list[dict]:
    return [r for r in rows if r["answerable"]]


def _answered(rows: Sequence[dict]) -> list[dict]:
    return [r for r in _answerable(rows) if r["status"] == "answered"]


def _avg(field: str, select: Callable[[Sequence[dict]], list[dict]]) -> M.Stat:
    return lambda rows: M.mean([r.get(field) for r in select(rows)])


def _end_to_end_correctness(rows: Sequence[dict]) -> float | None:
    """Mean correctness over all answerable questions, a refusal counting 0. Undefined
    for an arm that was not judged: its refusals alone would average to a false 0."""
    if all(r.get("correctness") is None for r in _answered(rows)):
        return None
    return M.mean([r.get("correctness") for r in _answerable(rows)])


# name -> statistic over rows. Scope is part of the definition:
#   end-to-end  = all answerable questions (a refusal scores 0)
#   answered    = answerable questions the system chose to answer
STATS: dict[str, M.Stat] = {
    "answer_correctness": lambda rows: _end_to_end_correctness(rows),
    "correctness_when_answered": _avg("correctness", _answered),
    "faithfulness": _avg("faithfulness", _answered),
    "answer_relevancy": _avg("relevancy", _answered),
    "citation_judged": _avg("citation_judged", _answered),
    "citation_precision": _avg("citation_precision", _answered),
    "citation_recall": _avg("citation_recall", _answered),
    "context_precision": _avg("context_precision", _answerable),
    "context_recall": _avg("context_recall", _answerable),
    "hit@1": lambda rows: M.mean([float(r.get("first_relevant_rank") == 1)
                                  for r in _answerable(rows)]),
    "answer_rate": lambda rows: M.mean([float(r["status"] == "answered")
                                        for r in _answerable(rows)]),
    "refusal_precision": lambda rows: M.refusal_metrics(rows)["refusal_precision"],
    "refusal_recall": lambda rows: M.refusal_metrics(rows)["refusal_recall"],
}
CI_STATS = ("answer_correctness", "faithfulness", "answer_relevancy", "citation_judged",
            "citation_precision", "context_precision", "context_recall", "refusal_precision",
            "refusal_recall")


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def summarise(rows: Sequence[dict], *, with_ci: bool = True) -> dict:
    out: dict = {"n": len(rows), "answerable": len(_answerable(rows)),
                 "unanswerable": len(rows) - len(_answerable(rows)),
                 "answered": sum(r["status"] == "answered" for r in rows),
                 "errors": sum(r["status"] == "error" for r in rows)}
    out["metrics"] = {name: _r(stat(rows)) for name, stat in STATS.items()}
    if with_ci:
        out["ci95"] = {name: [_r(x) for x in ci] if (ci := M.bootstrap_ci(rows, STATS[name]))
                       else None for name in CI_STATS}
    refusal = M.refusal_metrics(rows)
    out["refusal"] = {k: _r(v) if isinstance(v, float) else v for k, v in refusal.items()}
    reasons: dict[str, dict[str, int]] = {}
    for r in rows:
        if r["status"] == "refused":
            group = "answerable" if r["answerable"] else "unanswerable"
            reasons.setdefault(group, {}).setdefault(r["refusal_reason"], 0)
            reasons[group][r["refusal_reason"]] += 1
    out["refusal_reasons"] = reasons
    # real LLM calls: generation, JSON repairs and query decomposition (cached or not)
    out["generator_calls"] = sum((r["generator"] or {}).get("calls") or 0 for r in rows)
    out["judged"] = {f: sum(r.get(f) is not None for r in _answered(rows))
                     for f in ("faithfulness", "correctness", "relevancy")}
    lat = sorted(r["retrieve_ms"] for r in rows if r.get("retrieve_ms") is not None)
    out["retrieve_ms_p50"] = lat[len(lat) // 2] if lat else None
    by_cat: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        answered = sum(r["status"] == "answered" for r in sub)
        entry = {"n": len(sub), "answered": answered, "refused": len(sub) - answered}
        if sub[0]["answerable"]:
            entry.update({name: _r(STATS[name](sub)) for name in (
                "answer_correctness", "faithfulness", "citation_precision", "context_recall",
                "hit@1")})
        by_cat[cat] = entry
    out["by_category"] = by_cat
    return out


def compare(rows_a: Sequence[dict], rows_b: Sequence[dict],
            names: Sequence[str] = CI_STATS) -> dict:
    """Paired bootstrap of (b - a) for each metric."""
    out = {}
    for name in names:
        d = M.paired_bootstrap_diff(rows_a, rows_b, STATS[name])
        out[name] = {"diff": _r(d["diff"]), "ci95": [_r(x) for x in d["ci"]] if d["ci"] else None,
                     "significant": d.get("significant", False)}
    return out


def gate_sweep(rows: Sequence[dict], thresholds: Sequence[float] = (
        0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> list[dict]:
    """What gate 1 alone would do at each threshold, from the top reranker score of every
    case in a reranked arm: unanswerable questions stopped before the LLM (good) and
    answerable questions stopped (bad)."""
    ans = [r["top_score"] for r in rows if r["answerable"]]
    una = [r["top_score"] for r in rows if not r["answerable"]]
    return [{"threshold": t,
             "unanswerable_refused": sum(s < t for s in una), "unanswerable": len(una),
             "answerable_refused": sum(s < t for s in ans), "answerable": len(ans)}
            for t in thresholds]


# ----------------------------------------------------------------------- report

TABLE = (("answer_correctness", "Answer correctness (end-to-end)"),
         ("correctness_when_answered", "Correctness when answered"),
         ("faithfulness", "Faithfulness"),
         ("answer_relevancy", "Answer relevancy"),
         ("citation_judged", "Citation accuracy (judged)"),
         ("citation_precision", "Citation precision (gold pages)"),
         ("citation_recall", "Citation recall (gold pages)"),
         ("context_precision", "Context precision"),
         ("context_recall", "Context recall"),
         ("hit@1", "Retrieval hit@1"),
         ("answer_rate", "Answerable questions answered"),
         ("refusal_precision", "Refusal precision"),
         ("refusal_recall", "Refusal recall"))


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def render_markdown(summaries: dict[str, dict], comparison: dict | None = None,
                    *, baseline: str = BASELINE, final: str = "rerank") -> str:
    arms = list(summaries)
    lines = ["| Metric | " + " | ".join(arms) + " |", "|---|" + "---:|" * len(arms)]
    for key, label in TABLE:
        lines.append(f"| {label} | " + " | ".join(
            _fmt(summaries[a]["metrics"][key]) for a in arms) + " |")
    for key, label in (("answered_unanswerable", "Unanswerable questions answered"),
                       ("false_refusals", "Answerable questions refused")):
        lines.append(f"| {label} | " + " | ".join(
            str(summaries[a]["refusal"][key]) for a in arms) + " |")
    lines.append("| LLM calls (generation + decomposition) | " + " | ".join(
        str(summaries[a]["generator_calls"]) for a in arms) + " |")
    return "\n".join(lines) + "\n" + render_comparison(summaries, comparison, baseline, final)


def render_comparison(summaries: dict[str, dict], comparison: dict | None,
                      baseline: str = BASELINE, final: str = "rerank") -> str:
    lines: list[str] = []
    if comparison and baseline in summaries and final in summaries:
        lines += ["", f"**{final} vs {baseline}** (paired bootstrap, 95% CI of the difference)",
                  "", f"| Metric | {baseline} | {final} | diff | 95% CI | outside noise? |",
                  "|---|---:|---:|---:|---|---|"]
        for key, label in TABLE:
            c = comparison.get(key)
            if c is None or c["diff"] is None:  # e.g. judged metrics of an unjudged arm
                continue
            ci = f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]" if c["ci95"] else "n/a"
            diff = "n/a" if c["diff"] is None else f"{c['diff']:+.3f}"
            lines.append(f"| {label} | {_fmt(summaries[baseline]['metrics'][key])} | "
                         f"{_fmt(summaries[final]['metrics'][key])} | {diff} | {ci} | "
                         f"{'yes' if c['significant'] else 'no'} |")
    return "\n".join(lines) + "\n" if lines else ""


def save_rows(rows: Sequence[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def load_rows(path: Path) -> list[dict]:
    # split on "\n" only: str.splitlines() also breaks on U+2028/U+0085, which occur inside
    # answers and are legal, unescaped, in JSON written with ensure_ascii=False
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
