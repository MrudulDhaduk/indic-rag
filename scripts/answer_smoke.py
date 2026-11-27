"""End-to-end smoke measurement of answering + refusal (before the M12 golden set).

Runs the full pipeline on (a) the 25 hand-written unanswerable dev questions and (b) a
deterministic sample of answerable FAQ questions (every 24th case of the cross-lingual
benchmark, *without* hiding the source doc -- this is end-to-end, not a retrieval test).
Reports refusal/answer counts by reason and, for answered FAQ questions, whether a gold
page was cited. Small by design: ~30 LLM calls, all cached on disk.

Usage:  python scripts/answer_smoke.py  ->  eval/answer_smoke.json
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indic_rag.answering import build_pipeline  # noqa: E402
from indic_rag.config import get_settings  # noqa: E402
from indic_rag.evaluation.retrieval import load_cases  # noqa: E402


def main() -> None:
    pipeline = build_pipeline(get_settings())
    unans = load_cases(Path("eval/unanswerable_dev.jsonl"))
    ans = load_cases(Path("eval/retrieval_xl_pairs.jsonl"))[::24]
    rows = []
    for group, cases in (("unanswerable", unans), ("answerable", ans)):
        for c in cases:
            a = pipeline.answer(c.question)
            gold_cited = None
            if group == "answerable":
                # gold = the twin; also accept the question's own FAQ entry (same answer)
                gold_docs = {g.doc_id for g in c.gold} | set(c.exclude_docs)
                gold_cited = any(x.doc_id in gold_docs for x in a.citations)
            rows.append({"id": c.id, "group": group, "question": c.question,
                         "status": a.status, "reason": a.refusal_reason,
                         "top_score": round(a.top_score, 3), "gold_doc_cited": gold_cited,
                         "warnings": a.warnings, "answer": a.answer[:300]})
            print(f"{group:12} {a.status:8} {a.refusal_reason or '':26} {a.top_score:.3f} "
                  f"{'' if gold_cited is None else 'gold' if gold_cited else 'NOT-GOLD'} "
                  f"{c.question[:60]}", flush=True)
    summary: dict = {}
    for group in ("unanswerable", "answerable"):
        g = [r for r in rows if r["group"] == group]
        summary[group] = {"n": len(g), "outcomes": dict(collections.Counter(
            r["status"] + (f"/{r['reason']}" if r["reason"] else "") for r in g))}
        if group == "answerable":
            answered = [r for r in g if r["status"] == "answered"]
            summary[group]["answered_citing_gold_doc"] = sum(r["gold_doc_cited"] for r in answered)
            summary[group]["answered_with_warnings"] = sum(bool(r["warnings"]) for r in answered)
    report = {"llm_model": pipeline.llm.model, "summary": summary, "rows": rows}
    Path("eval/answer_smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
