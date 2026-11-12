# PROGRESS

Newest entries first. (When the project is finished, the first line of this
file becomes `DONE`.)

## 2026-11-12 — Session 1
- Created PLAN.md (16 milestones), ASSUMPTIONS.md,
  PROGRESS.md; branch `build` created from `main`.
- **M1 done.** Scaffold: `pyproject.toml`, `src/indic_rag` (`config.py`,
  `logging_utils.py`, `cli.py`), 6 offline tests passing, ruff clean, CI
  workflow, docs skeletons in `/docs`.
- **M2 done.** Corpus: 37 public PDFs (14 RBI directions, 6 EN + 9 HI RBI FAQs,
  3 SEBI master circulars, 5 SEBI circulars), 1,180 pages, 21 MB. Manifest with
  sha256 at `data/manifest.json`, listing in `docs/CORPUS.md`,
  `scripts/build_manifest.py` to regenerate, `indic-rag download` to fetch.
  13 tests pass.
- **Finding for M3 (important):** PyMuPDF text from the Hindi PDFs is corrupted —
  short-i matra precedes its consonant (`िदनांक` for `दिनांक`) and many
  conjuncts come out as unrelated code points (`माːर` for `मास्टर`, `प्रʲ` for
  `प्रश्न`) because the embedded fonts have broken ToUnicode maps. M3 must fix
  this (candidates: OCR the Hindi pages with Tesseract `hin`; or matra
  reordering + a per-font glyph repair table) and measure the result.
- **Next:** M3 — parsing. Start by quantifying the Hindi corruption, then pick
  the fix; `pymupdf` is installed in the venv but not yet in `pyproject.toml`.
- **M3 done.** Parsing: `indic-rag parse` → `data/parsed/<doc>.jsonl`, one
  cleaned record per page (1,180 pages, ~2.0 M chars, 0 failures, 0 empty).
  Hindi fix = hybrid text-layer + Tesseract merge (95 pages). Measured against
  RBI's HTML versions of 3 FAQs (`eval/hindi_extraction.json`): words 71.9% →
  98.2%, numbers 95.7% (text layer 99.4%, OCR-only 59.0%). OCR TSV cached under
  `data/cache/ocr/`; re-parse takes ~9 s. 36 tests (+1 slow) pass.
- **Environment note:** Tesseract is a system dependency
  (`apt-get update && apt-get install -y tesseract-ocr tesseract-ocr-hin`);
  the container is ephemeral, so a new session must reinstall it and re-run
  `indic-rag download && indic-rag parse` (~6 min, mostly OCR) before M4+.
  The Dockerfile (M15) must install it too.
- **Known limits to revisit:** tables are flattened to text (no structure);
  2 scanned pages are OCR-only; reference numbers glued to Devanagari can drop.
- **Next:** M4 — chunking over `data/parsed/*.jsonl` (page-aware, keep
  `प्रश्न/उत्तर` pairs together for FAQs, carry section headings).
- **Idea parked for M15:** committing `data/parsed/*.jsonl` (~2 MB of public
  text) would let the Docker image / HF Space build indexes without PDFs or
  Tesseract. Decide when writing the Dockerfile; record in DECISIONS.md.
