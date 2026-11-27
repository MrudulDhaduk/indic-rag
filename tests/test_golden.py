import json
from pathlib import Path

import pytest

from indic_rag.chunking import Chunk
from indic_rag.evaluation.golden import (
    CATEGORIES,
    GoldenCase,
    golden_stats,
    load_golden,
    validate_cases,
)
from indic_rag.evaluation.retrieval import evaluate_retrieval, is_relevant
from indic_rag.retrieval import Hit

GOLDEN = Path("eval/golden.jsonl")


def chunk(doc, p0, p1=None, text="text", lang="en"):
    return Chunk(chunk_id=f"{doc}:{p0:04d}", doc_id=doc, title=doc, regulator="RBI",
                 doc_type="faq", language=lang, source_url=f"https://x/{doc}.pdf",
                 page_start=p0, page_end=p1 or p0, heading_path=[], text=text,
                 n_chars=len(text), n_words=1)


CHUNKS = [chunk("doc-en", 1), chunk("doc-en", 2, 3), chunk("doc-hi", 1, lang="hi")]


def mk(**kw):
    base = dict(id="c1", question="Is Aadhaar mandatory?", language="en",
                category="answerable_en", gold=[{"doc_id": "doc-en", "pages": [2]}],
                reference="No.", answerable=True)
    return GoldenCase(**{**base, **kw})


# ------------------------------------------------------------------ validation rules


def test_valid_case_has_no_problems():
    assert validate_cases([mk()], CHUNKS) == []


@pytest.mark.parametrize("kw, fragment", [
    ({"gold": [{"doc_id": "nope", "pages": [1]}]}, "not in the corpus"),
    ({"gold": [{"doc_id": "doc-en", "pages": [9]}]}, "no page(s) [9]"),
    ({"reference": ""}, "without a reference answer"),
    ({"gold": [], "answerable": True}, "answerable=True but 0 gold"),
    ({"gold": [], "answerable": False, "reference": "No."}, "unanswerable case with a reference"),
    ({"category": "nonsense"}, "unknown category"),
    ({"language": "fr"}, "unknown language"),
    ({"multi_hop": True}, "fewer than 2 gold sources"),
    ({"category": "multi_hop", "gold": [{"doc_id": "doc-en", "pages": [1]},
                                        {"doc_id": "doc-hi", "pages": [1]}]}, "flag is false"),
    ({"language": "hi"}, "not in Devanagari"),
    ({"exclude_docs": ["ghost"]}, "unknown doc"),
])
def test_each_label_error_is_reported(kw, fragment):
    problems = validate_cases([mk(**kw)], CHUNKS)
    assert any(fragment in p for p in problems), problems


def test_hindi_reference_must_be_in_hindi():
    hi = mk(id="h", question="क्या आधार अनिवार्य है?", language="hi", category="answerable_hi",
            reference="No, it is not.")
    assert any("reference answer is not in the language" in p for p in validate_cases([hi], CHUNKS))
    hi_ok = hi.model_copy(update={"reference": "नहीं, आधार अनिवार्य नहीं है।"})
    assert validate_cases([hi_ok], CHUNKS) == []


def test_duplicate_ids_and_questions_are_reported():
    problems = validate_cases([mk(), mk()], CHUNKS)
    assert any("duplicate id" in p for p in problems)
    assert any("duplicate question" in p for p in problems)


def test_page_span_of_a_chunk_counts_as_present():
    assert validate_cases([mk(gold=[{"doc_id": "doc-en", "pages": [3]}])], CHUNKS) == []


# ------------------------------------------------------------------ scoring semantics


def test_unanswerable_cases_are_skipped_by_the_retrieval_harness():
    cases = [mk(), mk(id="u", question="Capital of France?", category="unanswerable_offtopic",
                      gold=[], reference="", answerable=False)]
    res = evaluate_retrieval(lambda q, k, f: [Hit("doc-en:0002", 1.0, 1, "dense")], cases, CHUNKS)
    assert res["n"] == 1 and res["skipped_unanswerable"] == ["u"]
    assert res["overall"]["hit@1"] == 1.0


def test_multi_hop_recall_needs_every_gold_source():
    case = mk(id="m", category="multi_hop", multi_hop=True,
              gold=[{"doc_id": "doc-en", "pages": [2]}, {"doc_id": "doc-hi", "pages": [1]}])
    one = evaluate_retrieval(lambda q, k, f: [Hit("doc-en:0002", 1.0, 1, "dense")], [case], CHUNKS)
    assert one["overall"]["hit@1"] == 1.0 and one["overall"]["recall@1"] == 0.5
    both = evaluate_retrieval(
        lambda q, k, f: [Hit("doc-en:0002", 1.0, 1, "dense"), Hit("doc-hi:0001", 0.9, 2, "dense")],
        [case], CHUNKS)
    assert both["overall"]["recall@3"] == 1.0


def test_page_level_relevance_is_strict():
    case = mk()
    assert is_relevant(CHUNKS[1], case.gold) == 0  # pages 2-3 overlap gold page 2
    assert is_relevant(CHUNKS[0], case.gold) is None  # page 1 of the same doc does not


# ------------------------------------------------------------------ the committed set


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden set not present")
def test_committed_golden_set_is_well_formed():
    cases = load_golden(GOLDEN)
    assert len(cases) == 100
    assert {c.category for c in cases} <= set(CATEGORIES)
    assert sum(c.answerable for c in cases) == 75
    assert sum(c.multi_hop for c in cases) == 11
    assert all(c.id and c.question.strip() for c in cases)
    # every answerable case carries a reference answer and at least one gold page
    for c in cases:
        if c.answerable:
            assert c.reference.strip() and all(g.pages for g in c.gold), c.id
        else:
            assert not c.gold and not c.reference, c.id


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden set not present")
def test_golden_set_covers_every_question_type_and_both_languages():
    cases = load_golden(GOLDEN)
    stats = golden_stats(cases, [])
    for category in CATEGORIES:
        assert stats["by_category"].get(category, 0) >= 5, category
    assert stats["by_language"]["hi"] >= 30
    assert "cases" in stats.render() and "answerable_hi" in stats.render()


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden set not present")
def test_golden_file_is_the_output_of_the_builder_script():
    """The builder is the source of truth; a hand-edited JSONL would be silently lost."""
    import subprocess
    import sys

    before = GOLDEN.read_text(encoding="utf-8")
    subprocess.run([sys.executable, "scripts/build_golden.py"], check=True, capture_output=True)
    assert GOLDEN.read_text(encoding="utf-8") == before


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden set not present")
def test_golden_lines_are_json_with_stable_fields():
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert set(row) == {"id", "question", "language", "category", "answerable", "gold",
                            "reference", "multi_hop", "exclude_docs", "notes"}
