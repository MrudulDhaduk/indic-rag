from indic_rag.ingest.ocr import Word, merge_words, parse_tsv, patch_digits, words_to_text


def W(x0, x1, text, y=100.0, conf=95.0):
    return Word(x0, y, x1, y + 12, text, conf)


def test_parse_tsv_keeps_words_scales_boxes_and_confidence():
    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    tsv = "\n".join([
        header,
        "4\t1\t1\t1\t1\t0\t0\t0\t900\t50\t-1\t",
        "5\t1\t1\t1\t1\t1\t300\t600\t150\t50\t96.5\tदिनांक",
        "5\t1\t1\t1\t1\t2\t500\t600\t80\t50\t12.0\tjunk",
        "5\t1\t1\t1\t1\t3\t600\t600\t80\t50\t91\t ",
    ])
    words = parse_tsv(tsv, scale=72 / 300)
    assert [w.text for w in words] == ["दिनांक", "junk"]
    assert words[0].x0 == 72 and words[0].y1 == 156 and words[1].conf == 12.0


def test_digits_come_from_text_layer_and_devanagari_from_ocr():
    # layer: broken Devanagari, correct digits. OCR: correct Devanagari, wrong digits.
    layer = [W(10, 50, "िदनांक"), W(55, 70, "25"), W(75, 110, "फरवरी"), W(115, 140, "2016"),
             W(145, 160, "के"), W(165, 200, "माːर")]
    ocr = [W(10, 50, "दिनांक"), W(55, 70, "25"), W(75, 110, "फरवरी"), W(116, 139, "206"),
           W(145, 160, "के"), W(165, 200, "मास्टर")]
    assert words_to_text(merge_words(layer, ocr)) == "दिनांक 25 फरवरी 2016 के मास्टर"


def test_layer_number_that_ocr_missed_entirely_is_kept():
    layer = [W(10, 40, "प्रʲ"), W(45, 55, "1.")]
    ocr = [W(10, 40, "प्रश्न")]  # tesseract dropped the "1."
    assert words_to_text(merge_words(layer, ocr)) == "प्रश्न 1."


def test_ascii_ocr_noise_from_logos_is_dropped():
    layer = [W(10, 80, "RESERVE"), W(85, 120, "BANK")]
    ocr = [W(10, 80, "RESERVE"), W(85, 120, "BANK"), W(200, 230, 'Cae"', y=40), W(10, 60, "बैंक", y=60)]
    assert words_to_text(merge_words(layer, ocr)) == "बैंक\nRESERVE BANK"


def test_mixed_script_word_low_confidence_ocr_is_rescued_with_layer_digits():
    layer = [W(10, 40, "केवल"), W(45, 110, "सीटीएस-2010"), W(115, 150, "मानकों")]
    ocr = [W(10, 40, "केवल"), W(46, 109, "सीटीएस-206", conf=8.0), W(115, 150, "मानकों")]
    assert words_to_text(merge_words(layer, ocr)) == "केवल सीटीएस-2010 मानकों"


def test_mixed_script_word_without_any_ocr_falls_back_to_layer_or_its_digits():
    clean = [W(10, 70, "सीटीएस-2010")]  # no corruption symptoms -> usable as is
    assert words_to_text(merge_words(clean, [])) == "सीटीएस-2010"
    broken = [W(10, 70, "माːर-2010")]  # corrupted -> keep at least the number
    assert words_to_text(merge_words(broken, [])) == "2010"


def test_patch_digits_only_when_runs_can_be_paired():
    assert patch_digits("सं.206/04", "xx.2016/04") == "सं.2016/04"
    assert patch_digits("धारा 5", "xx 51 और 52") == "धारा 5"  # 1 run vs 2: leave alone
    assert patch_digits("मानक", "2010") == "मानक"


def test_words_to_text_lines_and_paragraph_breaks():
    words = [W(10, 30, "a", y=100), W(35, 60, "b", y=101), W(10, 30, "c", y=114),
             W(10, 30, "d", y=128), W(10, 30, "e", y=170)]
    assert words_to_text(words) == "a b\nc\nd\n\ne"
    assert words_to_text([]) == ""


def test_clean_layer_word_shifted_against_its_ocr_twin_is_not_duplicated():
    # layer "रह" (275-291) vs OCR "रह" (283-291) + "रहा" (292-310): only the OCR words survive
    layer = [W(275, 291, "रह"), W(292, 310, "रहा")]
    ocr = [W(283, 291, "रह"), W(292, 310, "रहा")]
    assert words_to_text(merge_words(layer, ocr)) == "रह रहा"
