"""LLM-judged answer metrics, RAGAS-style, implemented in-repo.

Three judgements, each one cached LLM call returning JSON:

* faithfulness      -- split the answer into atomic claims; a claim is *supported* if the
  passages shown to the generator state it. Score = supported / claims. This is the
  hallucination metric: it never looks at the reference answer, only at the context.
  The same call also records whether the passage a claim *cites* is one that supports
  it, which gives a judged citation accuracy (cited-and-supported / claims).
* answer correctness -- compare the answer with the hand-written reference answer:
  correct (1.0) / partial (0.5) / incorrect (0.0). This is the only metric that knows
  the right answer.
* answer relevancy  -- RAGAS's reverse-question trick: the judge sees ONLY the answer and
  writes the questions it would be an answer to; relevancy is the mean cosine similarity
  (local bge-m3) between those and the real question. An evasive or off-target answer
  yields questions unlike the one asked. The judge must not see the original question,
  or it would simply paraphrase it.

Known limits (see docs/DECISIONS.md D19): the judge is the same small model family as the
generator, so it shares its blind spots; verdicts are not ground truth, which is why the
deterministic, label-based metrics in `metrics.py` are reported next to them and a sample
of verdicts is audited by hand.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from indic_rag.answering.prompt import LANGUAGE_NAMES, format_source
from indic_rag.answering.validate import strip_refs
from indic_rag.chunking import Chunk
from indic_rag.llm import LLMClient, LLMDailyQuotaError, LLMError, LLMRequest, generate_json
from indic_rag.retrieval.embedder import Embedder

log = logging.getLogger(__name__)

VERDICT_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

_COMMON = ("You are a strict, careful evaluator of a question-answering system about Indian "
           "financial regulation (RBI and SEBI). Texts may be in English or Hindi; judge the "
           "meaning, not the wording or the language. Reply with JSON only.")

FAITHFULNESS_SYSTEM = _COMMON + """

You get numbered SOURCES and an ANSWER that was written from them. The answer marks its \
evidence with citations like [2] or [1][3].
1. Split the answer into atomic factual claims (at most 10; one fact each; skip greetings and \
sentences that state no fact). Write each claim as a short standalone sentence.
2. For each claim list "cites": the source numbers cited by the sentence the claim comes from.
3. "supported": true only if at least one source states the claim or it follows directly from \
one. Numbers, amounts, dates, time limits and conditions must match the source exactly. If \
the claim adds anything the sources do not say, it is false. Do not use outside knowledge.
4. "cited_supports": true only if the claim is supported by at least one of the sources in \
its own "cites" list (false if the list is empty).
Output: {"claims": [{"claim": "...", "cites": [1], "supported": true, "cited_supports": true}]}"""

CORRECTNESS_SYSTEM = _COMMON + """

You get a QUESTION, a REFERENCE answer written by an expert from the official documents \
(treat it as the truth) and a CANDIDATE answer. Decide whether the candidate answers the \
question correctly.
- "missing": key facts of the reference that the question asks for and the candidate lacks.
- "wrong": statements in the candidate that contradict the reference.
- "verdict":
  "correct"   - the candidate gives the facts the question asks for, consistent with the \
reference. Extra detail that does not contradict the reference is fine; different wording, \
language or level of detail is fine.
  "partial"   - on the right track but a key fact is missing, or one part is wrong.
  "incorrect" - contradicts the reference on the main point, answers a different question, \
or gives no answer.
Output: {"missing": ["..."], "wrong": ["..."], "verdict": "correct"}"""

RELEVANCY_SYSTEM = _COMMON + """

You get an ANSWER taken from a question-answering system. Write the 3 different questions \
that a user most plausibly asked to receive exactly this answer. Each question must be \
specific enough that this answer addresses it fully, and must be written in the requested \
language. Set "noncommittal" to true if the answer is evasive or says it does not know.
Output: {"questions": ["...", "...", "..."], "noncommittal": false}"""


class Claim(BaseModel):
    claim: str
    cites: list[int] = Field(default_factory=list)
    supported: bool
    cited_supports: bool = False


class FaithfulnessVerdict(BaseModel):
    claims: list[Claim] = Field(default_factory=list)

    @property
    def score(self) -> float | None:
        return (sum(c.supported for c in self.claims) / len(self.claims)
                if self.claims else None)

    @property
    def citation_score(self) -> float | None:
        """Share of claims whose own citation supports them (judged citation accuracy)."""
        return (sum(c.supported and c.cited_supports for c in self.claims) / len(self.claims)
                if self.claims else None)


class CorrectnessVerdict(BaseModel):
    missing: list[str] = Field(default_factory=list)
    wrong: list[str] = Field(default_factory=list)
    verdict: Literal["correct", "partial", "incorrect"]

    @property
    def score(self) -> float:
        return VERDICT_SCORES[self.verdict]


class ReverseQuestions(BaseModel):
    questions: list[str] = Field(default_factory=list)
    noncommittal: bool = False


class RelevancyVerdict(BaseModel):
    questions: list[str]
    similarities: list[float]
    noncommittal: bool = False

    @property
    def score(self) -> float | None:
        if self.noncommittal:
            return 0.0  # RAGAS convention: an evasive answer is not relevant
        return float(np.mean(self.similarities)) if self.similarities else None


_CLAIMS_SCHEMA = {"type": "object", "required": ["claims"], "properties": {"claims": {
    "type": "array", "items": {
        "type": "object", "required": ["claim", "cites", "supported", "cited_supports"],
        "properties": {"claim": {"type": "string"},
                       "cites": {"type": "array", "items": {"type": "integer"}},
                       "supported": {"type": "boolean"},
                       "cited_supports": {"type": "boolean"}}}}}}
_STRINGS = {"type": "array", "items": {"type": "string"}}
_CORRECTNESS_SCHEMA = {"type": "object", "required": ["missing", "wrong", "verdict"],
                       "properties": {"missing": _STRINGS, "wrong": _STRINGS,
                                      "verdict": {"type": "string",
                                                  "enum": list(VERDICT_SCORES)}}}
_QUESTIONS_SCHEMA = {"type": "object", "required": ["questions", "noncommittal"],
                     "properties": {"questions": _STRINGS,
                                    "noncommittal": {"type": "boolean"}}}


class Judge:
    """All judge calls go through `llm` (a `CachedLLM` in practice, so a re-run of the
    evaluation is free). A failed or unparseable judgement returns None and is counted
    by the caller -- one bad judge reply must not abort a 100-question run. Only an
    exhausted daily quota propagates."""

    def __init__(self, llm: LLMClient, embedder: Embedder | None = None) -> None:
        self.llm, self.embedder = llm, embedder
        self.failures = 0

    def faithfulness(self, answer: str, sources: Sequence[Chunk]) -> FaithfulnessVerdict | None:
        block = "\n\n".join(format_source(i, c) for i, c in enumerate(sources, 1))
        request = LLMRequest(prompt=f"SOURCES\n{block}\n\nANSWER\n{answer.strip()}",
                             system=FAITHFULNESS_SYSTEM, max_output_tokens=1500,
                             json_schema=_CLAIMS_SCHEMA, tag="judge:faithfulness")
        verdict = self._ask(request, FaithfulnessVerdict)
        if verdict is not None:  # a citation outside the source list can never support
            for c in verdict.claims:
                c.cites = [n for n in c.cites if 1 <= n <= len(sources)]
                c.cited_supports = c.cited_supports and bool(c.cites)
        return verdict

    def correctness(self, question: str, reference: str, answer: str) -> CorrectnessVerdict | None:
        prompt = (f"QUESTION\n{question.strip()}\n\nREFERENCE\n{reference.strip()}\n\n"
                  f"CANDIDATE\n{strip_refs(answer)}")
        return self._ask(LLMRequest(prompt=prompt, system=CORRECTNESS_SYSTEM,
                                    max_output_tokens=500, json_schema=_CORRECTNESS_SCHEMA,
                                    tag="judge:correctness"), CorrectnessVerdict)

    def relevancy(self, question: str, answer: str, language: str) -> RelevancyVerdict | None:
        if self.embedder is None:
            return None
        prompt = (f"ANSWER\n{strip_refs(answer)}\n\n"
                  f"Language of the questions: {LANGUAGE_NAMES.get(language, 'English')}.")
        reverse = self._ask(LLMRequest(prompt=prompt, system=RELEVANCY_SYSTEM,
                                       max_output_tokens=400, json_schema=_QUESTIONS_SCHEMA,
                                       tag="judge:relevancy"), ReverseQuestions)
        if reverse is None:
            return None
        generated = [q.strip() for q in reverse.questions if q.strip()][:3]
        sims: list[float] = []
        if generated:
            vecs = self.embedder.encode([question, *generated], query=True)
            sims = [round(float(vecs[0] @ v), 4) for v in vecs[1:]]
        return RelevancyVerdict(questions=generated, similarities=sims,
                                noncommittal=reverse.noncommittal)

    def _ask(self, request: LLMRequest, model_cls):
        try:
            return generate_json(self.llm, request, model_cls)
        except LLMDailyQuotaError:
            raise  # no judgement will succeed today; let the runner stop and resume later
        except LLMError as exc:
            self.failures += 1
            log.warning("judge call failed tag=%s: %s", request.tag, str(exc)[:200])
            return None
