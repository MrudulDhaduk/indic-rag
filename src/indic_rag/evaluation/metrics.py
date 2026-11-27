"""Deterministic answer-level metrics: no LLM, computed from gold labels.

Per case
--------
* context precision  -- average precision of the passages shown to the LLM, using the
  gold page labels as relevance: mean over relevant positions k of precision@k. 1.0 when
  every relevant passage is ranked above every irrelevant one, 0.0 when none is relevant.
  (RAGAS asks an LLM whether each passage was useful; with page-level gold we do not
  need to.)
* context recall     -- did the passages shown to the LLM contain what the reference
  answer needs? Multi-hop case: share of gold sources present. Otherwise any one gold
  source is enough (see `evaluation/golden.py`), so it is 0 or 1.
* citation precision -- share of the cited passages that lie on a gold page.
* citation recall    -- gold sources cited (multi-hop: share; otherwise any one).

Aggregates
----------
Refusal is scored as a detector whose positive class is "refuse":
precision = refused unanswerable / all refused, recall = refused unanswerable / all
unanswerable. Low precision means the system is uselessly cautious; low recall means it
answers questions the corpus cannot support.

`bootstrap_ci` gives percentile confidence intervals by resampling cases; with 100
questions a difference of a few points between two systems is usually inside the noise,
and the report should say so rather than hide it.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

from indic_rag.chunking import Chunk
from indic_rag.evaluation.golden import GoldenCase
from indic_rag.evaluation.retrieval import is_relevant


def _covered(chunks: Sequence[Chunk], case: GoldenCase) -> set[int]:
    return {gi for c in chunks if (gi := is_relevant(c, case.gold)) is not None}


def _recall(chunks: Sequence[Chunk], case: GoldenCase) -> float:
    covered = _covered(chunks, case)
    if case.multi_hop:
        return len(covered) / len(case.gold)
    return float(bool(covered))


def context_precision(context: Sequence[Chunk], case: GoldenCase) -> float:
    hits, total = 0, 0.0
    for k, chunk in enumerate(context, 1):
        if is_relevant(chunk, case.gold) is not None:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def context_recall(context: Sequence[Chunk], case: GoldenCase) -> float:
    return _recall(context, case)


def first_relevant_rank(ranked: Sequence[Chunk], case: GoldenCase) -> int | None:
    return next((k for k, c in enumerate(ranked, 1) if is_relevant(c, case.gold) is not None),
                None)


def citation_precision(cited: Sequence[Chunk], case: GoldenCase) -> float | None:
    if not cited:
        return None
    return sum(is_relevant(c, case.gold) is not None for c in cited) / len(cited)


def citation_recall(cited: Sequence[Chunk], case: GoldenCase) -> float:
    return _recall(cited, case)


# ------------------------------------------------------------------------ aggregates


def mean(values: Sequence[float | None]) -> float | None:
    """Mean of the non-None values; None if there are none."""
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def refusal_metrics(rows: Sequence[dict]) -> dict[str, float | int | None]:
    """Rows need `answerable` and `status`. Errors are neither answers nor refusals."""
    refused = [r for r in rows if r["status"] == "refused"]
    unanswerable = [r for r in rows if not r["answerable"]]
    tp = sum(not r["answerable"] for r in refused)
    precision = tp / len(refused) if refused else None
    recall = tp / len(unanswerable) if unanswerable else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall else (0.0 if refused and unanswerable else None))
    return {"refusal_precision": precision, "refusal_recall": recall, "refusal_f1": f1,
            "refused": len(refused), "false_refusals": len(refused) - tp,
            "answered_unanswerable": sum(r["status"] == "answered" for r in unanswerable)}


Stat = Callable[[Sequence[dict]], float | None]


def bootstrap_ci(rows: Sequence[dict], stat: Stat, *, n_resamples: int = 2000,
                 seed: int = 13, level: float = 0.95) -> tuple[float, float] | None:
    """Percentile bootstrap CI of `stat` over cases. None if the statistic is undefined
    on the full sample. Resamples on which it is undefined are skipped."""
    if not rows or stat(rows) is None:
        return None
    rng = random.Random(seed)
    n = len(rows)
    values = []
    for _ in range(n_resamples):
        v = stat([rows[rng.randrange(n)] for _ in range(n)])
        if v is not None:
            values.append(v)
    return _percentiles(values, level)


def paired_bootstrap_diff(rows_a: Sequence[dict], rows_b: Sequence[dict], stat: Stat, *,
                          n_resamples: int = 2000, seed: int = 13, level: float = 0.95) -> dict:
    """stat(b) - stat(a) with a CI, resampling the *same* cases for both systems (rows are
    matched by `id`). Pairing removes the between-question variance that both share."""
    b_by_id = {r["id"]: r for r in rows_b}
    pairs = [(a, b_by_id[a["id"]]) for a in rows_a if a["id"] in b_by_id]
    sa, sb = stat([a for a, _ in pairs]), stat([b for _, b in pairs])
    if not pairs or sa is None or sb is None:
        return {"diff": None, "ci": None, "n": len(pairs)}
    rng = random.Random(seed)
    n = len(pairs)
    diffs = []
    for _ in range(n_resamples):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        va, vb = stat([a for a, _ in sample]), stat([b for _, b in sample])
        if va is not None and vb is not None:
            diffs.append(vb - va)
    ci = _percentiles(diffs, level)
    return {"diff": sb - sa, "ci": ci, "n": n,
            "significant": bool(ci and (ci[0] > 0 or ci[1] < 0))}


def _percentiles(values: list[float], level: float) -> tuple[float, float] | None:
    if not values:
        return None
    values = sorted(values)
    lo = values[int((1 - level) / 2 * (len(values) - 1))]
    hi = values[int((1 + level) / 2 * (len(values) - 1))]
    return (lo, hi)
