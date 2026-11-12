from indic_rag.ingest.clean import (
    corruption_score,
    detect_language,
    find_repeated_margin_lines,
    is_trusted_ascii,
    join_lines,
    normalize_text,
    reflow_lines,
    strip_margin_lines,
)

# Real output of PyMuPDF on rbi-faq-kyc-hi.pdf, page 1 (broken font maps).
CORRUPT = "िदनांक 25 फरवरी 2016 के माːर िनदेश पर केवाईसी संबंधी अƛर पूछे जाने वाले प्रʲ"
CLEAN = "दिनांक 25 फरवरी 2016 के मास्टर निदेश पर केवाईसी संबंधी अक्सर पूछे जाने वाले प्रश्न"


def test_normalize_folds_punctuation_and_whitespace():
    assert normalize_text("a  b\t c \n\n\n\n d") == "a b c\n\nd"
    assert normalize_text("“KYC” – bank’s​") == '"KYC" - bank\'s'


def test_normalize_keeps_rupee_and_superscripts_separate():
    # NFKC would produce "10 lakh1": a different amount.
    assert normalize_text("₹10 lakh¹") == "₹10 lakh¹"


def test_normalize_composes_devanagari_nukta():
    assert normalize_text("रिज़र्व") == normalize_text("रिज़र्व")


def test_detect_language():
    assert detect_language(CLEAN) == "hi"
    assert detect_language("Reserve Bank of India भारतीय रिज़र्व बैंक Master Direction on KYC") == "en"
    assert detect_language("12345 ---") == "en"


def test_corruption_score_separates_broken_from_clean_hindi():
    assert corruption_score(CORRUPT) > 0.3
    assert corruption_score(CLEAN) == 0
    assert corruption_score("plain English text 2025") == 0


def test_is_trusted_ascii():
    assert is_trusted_ascii("2016") and is_trusted_ascii("₹50,000/-") and is_trusted_ascii("(KYC)")
    assert not is_trusted_ascii("केवाईसी") and not is_trusted_ascii("माːर") and not is_trusted_ascii("")


def test_join_lines_dehyphenates_only_wrapped_words():
    assert join_lines(["a regu-", "lated entity"]) == "a regulated entity"
    assert join_lines(["2025-", "26 circular"]) == "2025- 26 circular"  # not a wrapped word
    assert join_lines(["Know-", "Your-Customer"]) == "Know- Your-Customer"


def test_reflow_joins_wrapped_lines_but_keeps_list_items_and_headings():
    text = "\n".join([
        "39. The bank shall undertake ongoing due diligence of customers to ensure that",
        "their transactions are consistent with their knowledge about the customers.",
        "(a) large and complex transactions, and those with unusual patterns which have",
        "no apparent economic rationale.",
        "E. On-going Due Diligence",
        "40. Another paragraph that is long enough to count as a full width line here.",
    ])
    out = reflow_lines(text).split("\n")
    assert len(out) == 4
    assert out[0].endswith("knowledge about the customers.")
    assert out[1].startswith("(a) large") and out[1].endswith("rationale.")
    assert out[2] == "E. On-going Due Diligence"


def test_reflow_hindi_faq_markers():
    text = "प्रश्न 1. केवाईसी क्या है?\nउत्तर. केवाईसी एक ऐसी प्रक्रिया है जिसके द्वारा एक\nविनियमित संस्था ग्राहक की पहचान करती है।"
    out = reflow_lines(text).split("\n")
    assert out[0] == "प्रश्न 1. केवाईसी क्या है?"
    assert out[1].startswith("उत्तर.") and out[1].endswith("करती है।")


def test_repeated_headers_and_footers_are_removed_but_content_is_not():
    pages = [f"RBI Master Direction\nUnique body text number {i} here.\nPage {i} of 40"
             for i in range(1, 9)]
    repeated = find_repeated_margin_lines(pages)
    assert repeated == {"rbi master direction", "page # of #"}
    assert strip_margin_lines(pages[2], repeated) == "Unique body text number 3 here."
    # too few pages to be sure -> do nothing
    assert find_repeated_margin_lines(pages[:2]) == set()
