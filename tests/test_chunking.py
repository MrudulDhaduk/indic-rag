import json
from dataclasses import asdict

from indic_rag.chunking import (
    ChunkConfig,
    chunk_corpus,
    chunk_document,
    chunk_fingerprint,
    load_chunks,
)
from indic_rag.chunking.chunker import _faq_number, _heading_level, split_sentences
from indic_rag.corpus.manifest import DocEntry, Manifest
from indic_rag.ingest.parse import PageRecord


def doc(doc_type="master_direction", language="en", doc_id="doc-a"):
    return DocEntry(id=doc_id, regulator="RBI", title="Test Directions", language=language,
                    doc_type=doc_type, source_page="https://x", url="https://x/a.pdf",
                    published="2025-01-01")


def pages(*texts, language="en"):
    return [PageRecord(doc_id="doc-a", page=i + 1, text=t, language=language, method="text",
                       n_chars=len(t), warnings=[]) for i, t in enumerate(texts)]


SMALL = ChunkConfig(target_chars=300, min_chars=100, max_chars=500, overlap_chars=80)


def sentence(n):  # ~60 chars each, unique
    return f"Rule number {n} says the bank shall keep records for five years."


def test_headings_are_detected_conservatively():
    assert _heading_level("Chapter II - General", faq_doc=False) == 1
    assert _heading_level("A. Short Title and Commencement", faq_doc=False) == 2
    assert _heading_level("5. Notes which cannot withstand Normal Handling", faq_doc=False) == 3
    # sentences, list intros, and wrapped fragments are not headings
    assert _heading_level("9. The policy should, inter alia, cover the following aspects:",
                          faq_doc=False) is None
    assert _heading_level("5. In these Directions, unless the context otherwise requires",
                          faq_doc=False) is None
    assert _heading_level("Section 3 of the Act applies to all banks.", faq_doc=False) is None
    assert _heading_level("Chapter V - Reporting of Frauds ........ 16", faq_doc=False) is None
    # numbered lines in FAQ documents are questions, not headings
    assert _heading_level("3. Applicability", faq_doc=True) is None


def test_faq_numbering_rejects_list_items_inside_answers():
    assert _faq_number("Q 8. Is Aadhaar mandatory?", None) == 8
    assert _faq_number("प्रश्न 10. क्या आधार अनिवार्य है", None) == 10
    assert _faq_number("प्र.6. क्या कोई लक्ष्य है?", 5) == 6
    assert _faq_number("1. What is KYC?", None) == 1
    assert _faq_number("4. What is the limit?", 3) == 4
    # a numbered sub-item of an answer: no '?', long, ends with a period
    assert _faq_number("2. The customer shall submit the form within three months of the date.", 7) is None
    assert _faq_number("12. What is this?", 3) is None  # jump too large


def test_toc_lines_and_page_numbers_are_dropped():
    text = "Chapter I - Preliminary ........ 4\n12\nThe bank shall verify identity before opening an account."
    chunks = chunk_document(doc(), pages(text), SMALL)
    assert len(chunks) == 1
    assert "........" not in chunks[0].text and "\n12\n" not in chunks[0].text


def test_chunks_carry_metadata_pages_and_heading_path():
    p1 = "Chapter II - General\nA. Scope\n" + sentence(1) + " " + sentence(2)
    chunks = chunk_document(doc(), pages(p1), SMALL)
    c = chunks[0]
    assert (c.doc_id, c.regulator, c.title, c.published) == ("doc-a", "RBI", "Test Directions",
                                                            "2025-01-01")
    assert c.chunk_id == "doc-a:0000" and c.page_start == c.page_end == 1
    assert c.heading_path == ["Chapter II - General", "A. Scope"]
    assert c.language == "en" and c.n_chars == len(c.text)
    assert c.index_text.startswith("Test Directions > Chapter II - General > A. Scope\n")


def test_paragraph_running_over_a_page_break_stays_whole_and_cites_both_pages():
    p1 = "The bank shall not open an account unless the customer has submitted"
    p2 = "the officially valid document and the PAN or Form 60 in the prescribed manner."
    chunks = chunk_document(doc(), pages(p1, p2), SMALL)
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)
    assert "submitted the officially valid" in chunks[0].text


def test_new_sentence_on_next_page_is_not_glued_to_previous_paragraph():
    chunks = chunk_document(doc(), pages("First paragraph ends here.", "Second page starts."), SMALL)
    assert "here.\nSecond" in chunks[0].text


def test_packing_respects_max_chars_and_never_loses_text():
    paras = "\n".join(sentence(i) for i in range(40))
    chunks = chunk_document(doc(), pages(paras), SMALL)
    assert len(chunks) > 3
    assert all(c.n_chars <= SMALL.max_chars for c in chunks)
    joined = "\n".join(c.text for c in chunks)
    assert all(sentence(i) in joined for i in range(40))


def test_heading_is_never_left_at_the_end_of_a_chunk():
    body = "\n".join(sentence(i) for i in range(3))  # ~200 chars: past min_chars, under target
    text = f"{body}\nB. Next Topic\n{sentence(99)}"
    chunks = chunk_document(doc(), pages(text), SMALL)
    for c in chunks:
        assert not c.text.rstrip().endswith("B. Next Topic")
    assert any(c.text.startswith("B. Next Topic") for c in chunks)


def test_oversized_paragraph_is_split_by_sentence_with_overlap():
    para = " ".join(sentence(i) for i in range(20))  # one ~1200-char paragraph
    chunks = chunk_document(doc(), pages(para), SMALL)
    assert len(chunks) >= 3
    for a, b in zip(chunks, chunks[1:], strict=False):
        last_sentence = a.text.split(". ")[-1].strip()
        assert last_sentence[:30] in b.text  # overlap: boundary sentence repeated
    assert all(c.n_chars <= SMALL.max_chars for c in chunks)


def test_split_sentences_cuts_giant_sentences_without_losing_words():
    text = "word " * 400
    parts = split_sentences(text.strip(), 300)
    assert all(len(p) <= 300 for p in parts)
    assert " ".join(parts).split() == text.split()


def test_faq_entries_are_never_mixed_and_questions_are_recorded():
    text = ("Q 1. What is KYC?\nAns. Know Your Customer.\n"
            "Q 2. Is Aadhaar mandatory?\nAns. No.\n"
            "Q 3. Who is a customer?\nAns. A person with an account.")
    chunks = chunk_document(doc("faq"), pages(text), SMALL)
    assert len(chunks) == 3
    assert [c.question for c in chunks] == ["Q 1. What is KYC?", "Q 2. Is Aadhaar mandatory?",
                                            "Q 3. Who is a customer?"]
    assert "Q 2" not in chunks[0].text


def test_hindi_faq_pairs_stay_together_and_language_is_detected():
    text = ("प्रश्न 1. केवाईसी क्या है?\nउत्तर. अपने ग्राहक को जानिए।\n"
            "प्रश्न 2. क्या आधार अनिवार्य है?\nउत्तर. नहीं।")
    chunks = chunk_document(doc("faq", "hi"), pages(text, language="hi"), SMALL)
    assert len(chunks) == 2
    assert chunks[0].text.endswith("अपने ग्राहक को जानिए।") and chunks[0].language == "hi"


def test_long_faq_answer_is_split_and_every_piece_restates_the_question():
    answer = "\n".join(sentence(i) for i in range(20))
    text = f"1. What must banks record?\n{answer}\n2. Another question?\nShort answer here."
    chunks = chunk_document(doc("faq"), pages(text), SMALL)
    first_entry = [c for c in chunks if "Another question" not in c.text]
    assert len(first_entry) >= 3
    assert all(c.text.startswith("1. What must banks record?") for c in first_entry)
    assert all(c.question == "1. What must banks record?" for c in first_entry)
    assert chunks[-1].text.startswith("2. Another question?")


def test_numbered_list_inside_faq_answer_does_not_start_a_new_entry():
    text = ("1. What documents are accepted?\nAns. Any of the following:\n"
            "2. The passport issued by the government of India.\n"
            "3. The driving licence issued by the transport authority.\n"
            "2. Is a photograph needed?\nAns. Yes.")
    chunks = chunk_document(doc("faq"), pages(text), SMALL)
    assert len(chunks) == 2
    assert "driving licence" in chunks[0].text


def test_lone_title_line_before_the_first_entry_is_dropped():
    text = "ATM FAQs (Updated as on July 2025)\n1. What is an ATM?\nAns. A machine."
    chunks = chunk_document(doc("faq"), pages(text), SMALL)
    assert len(chunks) == 1 and chunks[0].text.startswith("1. What is an ATM?")


def test_chunking_is_deterministic_and_fingerprint_changes_with_content():
    p = pages("Chapter I - X\n" + "\n".join(sentence(i) for i in range(30)))
    a, b = chunk_document(doc(), p, SMALL), chunk_document(doc(), p, SMALL)
    assert a == b and chunk_fingerprint(a) == chunk_fingerprint(b)
    c = chunk_document(doc(), pages("Different text entirely, long enough to be kept."), SMALL)
    assert chunk_fingerprint(a) != chunk_fingerprint(c)


def test_chunk_corpus_roundtrip_through_disk(tmp_path):
    parsed, out = tmp_path / "parsed", tmp_path / "chunks"
    parsed.mkdir()
    d = doc()
    with (parsed / f"{d.id}.jsonl").open("w", encoding="utf-8") as fh:
        for p in pages("Chapter I - X\n" + "\n".join(sentence(i) for i in range(10))):
            fh.write(json.dumps(asdict(p)) + "\n")
    report = chunk_corpus(Manifest(documents=[d, doc(doc_id="doc-missing")]), parsed, out, SMALL)
    assert report["totals"]["documents"] == 1  # the missing one is skipped, not fatal
    loaded = load_chunks(out)
    assert loaded and loaded[0].chunk_id == "doc-a:0000"
    assert load_chunks(out, ["nope"]) == []


def test_real_corpus_invariants_if_chunks_are_built():
    import pytest

    from indic_rag.config import get_settings
    from indic_rag.ingest.parse import load_pages

    s = get_settings()
    chunks = load_chunks(s.chunks_dir)
    if not chunks:
        pytest.skip("run `indic-rag chunk` first")
    # the chunks are committed (runtime bundle) but parsed pages are not: a fresh clone has
    # chunks without the pages they were cut from
    if not all((s.parsed_dir / f"{d}.jsonl").exists() for d in {c.doc_id for c in chunks}):
        pytest.skip("parsed pages not present; run `indic-rag download && indic-rag parse`")
    max_page: dict[str, int] = {}
    for c in chunks:
        if c.doc_id not in max_page:
            max_page[c.doc_id] = max(p.page for p in load_pages(s.parsed_dir / f"{c.doc_id}.jsonl"))
        assert 1 <= c.page_start <= c.page_end <= max_page[c.doc_id]
        assert c.n_chars <= ChunkConfig().max_chars + 5 and c.n_chars >= 20
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert {c.language for c in chunks} == {"en", "hi"}


def test_faq_markers_survive_ocr_damage():
    assert _faq_number("प्रश् न 1. ऑटोमेटेड टेलर मशीन क्या है?", None) == 1  # stray space
    assert _faq_number("प्रशन 10. ऑन-अस और ऑफ-अस लेनदेन क्या है?", 9) == 10  # lost conjunct
    long_fused = "22. क्या शिकायत की कोई सीमा है " + "उत्तर शब्द " * 30  # '?' lost, Q+A fused
    assert _faq_number(long_fused, 21) == 22
    assert _faq_number(long_fused, 5) is None  # not the next number: stay an answer line


def test_faq_entry_keeps_its_question_when_a_section_heading_precedes_it():
    text = "A. Retail CBDC\n1. What is e-rupee?\nAns. Digital cash."
    (c,) = chunk_document(doc("faq"), pages(text), SMALL)
    assert c.question == "1. What is e-rupee?" and c.heading_path == ["A. Retail CBDC"]
