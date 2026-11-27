"""Where should the retrieval-score gate sit?  (first input to the refusal design, M10)

For answerable queries (the cross-lingual FAQ-twin sample) and unanswerable ones
(`eval/unanswerable_dev.jsonl`: off-topic + near-topic), record the *top reranker
probability* of the reranked hybrid retriever, then report, for each threshold t:

  refuse_rate_unanswerable   share of unanswerable queries with top score < t  (want high)
  refuse_rate_answerable     share of answerable queries with top score < t    (want ~0)

Answerable queries are the xl pairs *with the query's own source document hidden*, i.e.
the answer exists only in the other language -- a hard case for a gate.

Usage:  python scripts/calibrate_refusal.py [--stride 3]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indic_rag.chunking import load_chunks  # noqa: E402
from indic_rag.config import get_settings  # noqa: E402
from indic_rag.evaluation.retrieval import load_cases  # noqa: E402
from indic_rag.retrieval import ChunkFilter  # noqa: E402
from indic_rag.retrieval.factory import load_retriever  # noqa: E402


def top_scores(retriever, cases) -> list[float]:
    out = []
    for c in cases:
        flt = ChunkFilter.of(exclude_doc_ids=c.exclude_docs) if c.exclude_docs else None
        hits = retriever.search(c.question, 1, flt)
        out.append(hits[0].score if hits else 0.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()
    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    retriever = load_retriever(settings, "rerank", chunks)
    answerable = load_cases(Path("eval/retrieval_xl_pairs.jsonl"))[:: args.stride]
    unanswerable = load_cases(Path("eval/unanswerable_dev.jsonl"))
    a, u = top_scores(retriever, answerable), top_scores(retriever, unanswerable)

    def summary(xs):
        xs = sorted(xs)
        return {"n": len(xs), "min": round(xs[0], 3), "p10": round(xs[len(xs) // 10], 3),
                "median": round(statistics.median(xs), 3), "p90": round(xs[9 * len(xs) // 10], 3),
                "max": round(xs[-1], 3)}

    table = []
    for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        table.append({"threshold": t,
                      "refuse_rate_unanswerable": round(sum(x < t for x in u) / len(u), 3),
                      "refuse_rate_answerable": round(sum(x < t for x in a) / len(a), 3)})
    by_cat: dict[str, list[float]] = {}
    for case, score in zip(unanswerable, u, strict=True):
        by_cat.setdefault(case.category, []).append(score)
    report = {"reranker": settings.reranker_model, "answerable": summary(a),
              "unanswerable": summary(u),
              "unanswerable_by_category": {k: summary(v) for k, v in by_cat.items()},
              "thresholds": table,
              "highest_unanswerable": sorted(
                  ((round(s, 3), c.id, c.question) for c, s in zip(unanswerable, u, strict=True)),
                  reverse=True)[:6]}
    Path("eval/refusal_calibration_dev.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
