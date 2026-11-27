import math

import pytest

from indic_rag.chunking import Chunk
from indic_rag.retrieval import BM25Index, ChunkFilter, StaleIndexError, tokenize
from indic_rag.retrieval.tokenize import normalize, stem_english, stem_hindi


def mk(i, text, *, doc="d1", reg="RBI", lang="en", typ="circular", title="T"):
    return Chunk(chunk_id=f"{doc}:{i:04d}", doc_id=doc, title=title, regulator=reg,
                 doc_type=typ, language=lang, source_url="u", page_start=1, page_end=1,
                 heading_path=[], text=text, n_chars=len(text), n_words=len(text.split()))


# ------------------------------------------------------------------ tokenizer


def test_english_lowercases_drops_stopwords_and_strips_plurals():
    assert tokenize("The Banks shall maintain Accounts of Customers") == [
        "bank", "maintain", "account", "customer"]
    assert stem_english("policies") == "policy" and stem_english("class") == "class"
    assert stem_english("status") == "status" and stem_english("act") == "act"


def test_mixed_script_and_punctuated_tokens_are_split_not_glued():
    assert tokenize("सीटीएस-2010", stopwords=False, stem=False) == ["सीटीएस", "2010"]
    assert tokenize("Rs.50,000") == ["rs", "50", "000"]
    assert tokenize("DOR.STR.REC.51/21.04.048/2025-26") == [
        "dor", "str", "rec", "51", "21", "04", "048", "2025", "26"]


def test_devanagari_variants_collapse_to_one_token():
    # nukta, chandrabindu vs anusvara, zero-width joiners, Devanagari digits
    assert tokenize("ज़रूरी") == tokenize("जरूरी")
    assert normalize("हैँ") == normalize("हैं")
    assert tokenize("क\u200cर", stopwords=False) == tokenize("कर", stopwords=False)
    assert tokenize("धारा १५", stem=False) == ["धारा", "15"]
    assert tokenize("रिज़र्व बैंक।") == tokenize("रिजर्व बैंक")


def test_hindi_inflections_share_a_stem_and_english_stemmer_is_not_applied():
    assert stem_hindi("खाते") == stem_hindi("खाता") == stem_hindi("खातों")
    assert stem_hindi("बैंकों") == stem_hindi("बैंक") == "बैंक"
    assert stem_hindi("रुपये") == stem_hindi("रुपया")
    assert stem_hindi("का") == "का" and stem_hindi("बैंक") == "बैंक"  # too short to strip
    # a Devanagari token ending in "s"-like letters is untouched by English rules
    assert tokenize("कारणों", stopwords=False) == [stem_hindi("कारणों")]


def test_hindi_stopwords_removed():
    assert tokenize("क्या केवाईसी के लिए आधार अनिवार्य है") == [
        t for t in tokenize("केवाईसी आधार अनिवार्य")]
    assert tokenize("का की के में है") == []


# ----------------------------------------------------------------------- BM25


CORPUS = [
    mk(0, "Customer due diligence for individuals requires an officially valid document."),
    mk(1, "Aadhaar number is not mandatory for KYC. Aadhaar may be provided voluntarily."),
    mk(2, "Banks shall report counterfeit notes to the police.", doc="d2"),
    mk(3, "केवाईसी के लिए आधार संख्या अनिवार्य नहीं है।", doc="d3", lang="hi", typ="faq"),
    mk(4, "ग्राहक का खाता बैंक में खोला जाता है।", doc="d3", lang="hi", typ="faq"),
    mk(5, "SEBI investment advisers shall maintain records.", doc="d4", reg="SEBI"),
]


@pytest.fixture
def index():
    return BM25Index(CORPUS)


def test_exact_term_ranks_the_matching_chunk_first(index):
    hits = index.search("counterfeit notes", k=3)
    assert [h.chunk_id for h in hits] == ["d2:0002"]
    assert hits[0].rank == 1 and hits[0].source == "bm25" and hits[0].score > 0


def test_more_occurrences_and_rarer_terms_score_higher(index):
    hits = index.search("Aadhaar mandatory KYC", k=3)
    assert hits[0].chunk_id == "d1:0001"
    # idf: a term in 1 of 6 docs outweighs one that is in many
    assert index.idf("aadhaar") > 0


def test_idf_is_never_negative_and_matches_formula(index):
    n, N = len(index.postings["aadhaar"]), index.n_docs
    assert index.idf("aadhaar") == pytest.approx(math.log(1 + (N - n + 0.5) / (n + 0.5)))
    assert index.idf("unseen-term") > 0


def test_hindi_query_finds_hindi_chunk_through_normalisation(index):
    hits = index.search("आधार संख्या अनिवार्य", k=2)
    assert hits[0].chunk_id == "d3:0003"
    assert index.search("खाते", k=1)[0].chunk_id == "d3:0004"  # inflected query form


def test_no_match_empty_query_and_bad_k_return_nothing(index):
    assert index.search("zzzz qqqq") == []
    assert index.search("") == [] and index.search("the of and") == []
    assert index.search("aadhaar", k=0) == []


def test_k_limits_results_and_ranks_are_consecutive(index):
    hits = index.search("bank customer records notes aadhaar", k=2)
    assert len(hits) == 2 and [h.rank for h in hits] == [1, 2]


def test_ties_break_deterministically_by_index_order():
    idx = BM25Index([mk(0, "alpha beta"), mk(1, "alpha beta"), mk(2, "alpha beta")])
    assert [h.chunk_id for h in idx.search("alpha")] == ["d1:0000", "d1:0001", "d1:0002"]


def test_filters_are_applied_before_ranking(index):
    hits = index.search("records", k=5, flt=ChunkFilter.of(regulators=["SEBI"]))
    assert [h.chunk_id for h in hits] == ["d4:0005"]
    assert index.search("records", flt=ChunkFilter.of(regulators=["RBI"])) == []
    only_hi = index.search("आधार बैंक खाता", k=5, flt=ChunkFilter.of(languages=["hi"]))
    assert {h.chunk_id for h in only_hi} == {"d3:0003", "d3:0004"}
    assert index.search("aadhaar", flt=ChunkFilter.of(doc_ids=["d2"])) == []
    assert index.search("aadhaar", flt=ChunkFilter()) == index.search("aadhaar")


def test_filtered_topk_is_still_filled_from_eligible_chunks():
    chunks = [mk(i, "common term here", doc="a") for i in range(5)] + [
        mk(i, "common term here", doc="b") for i in range(5, 8)]
    idx = BM25Index(chunks)
    hits = idx.search("common term", k=3, flt=ChunkFilter.of(doc_ids=["b"]))
    assert len(hits) == 3 and all(h.chunk_id.startswith("b:") for h in hits)


def test_index_text_context_is_searchable():
    chunk = mk(0, "No. The customer may submit it later.", title="Master Direction on KYC")
    idx = BM25Index([chunk, mk(1, "Something else entirely.", doc="d2")])
    assert idx.search("KYC direction")[0].chunk_id == "d1:0000"


def test_save_load_roundtrip_gives_identical_results(tmp_path, index):
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path, CORPUS)
    for q in ["aadhaar", "आधार संख्या", "counterfeit notes", "records"]:
        assert loaded.search(q, k=5) == index.search(q, k=5)


def test_loading_against_changed_chunks_raises_stale(tmp_path, index):
    index.save(tmp_path)
    changed = [*CORPUS[:-1], mk(5, "different text", doc="d4", reg="SEBI")]
    with pytest.raises(StaleIndexError):
        BM25Index.load(tmp_path, changed)
    assert BM25Index.load(tmp_path).n_docs == len(CORPUS)  # no chunks given: no check


def test_empty_index_is_safe():
    assert BM25Index([]).search("anything") == []


def test_rarer_terms_have_higher_idf():
    idx = BM25Index([mk(0, "rare common"), mk(1, "common"), mk(2, "common")])
    assert idx.idf("rare") > idx.idf("common") > 0


def test_exclude_filter_hides_documents(index):
    assert index.search("aadhaar", flt=ChunkFilter.of(exclude_doc_ids=["d1"])) == []
    hits = index.search("aadhaar", flt=ChunkFilter.of(exclude_doc_ids=["d3"]))
    assert [h.chunk_id for h in hits] == ["d1:0001"]
