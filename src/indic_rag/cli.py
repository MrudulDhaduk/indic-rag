"""Command-line entry point: `indic-rag <command>`.

Commands are added milestone by milestone (download, parse, chunk, index,
ask, eval, serve). Heavy imports stay inside the command functions so that
`indic-rag --help` is instant.
"""

from __future__ import annotations

import typer

from indic_rag import __version__
from indic_rag.config import get_settings
from indic_rag.logging_utils import setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


@app.callback()
def _main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)


@app.command()
def info() -> None:
    """Show version and effective (non-secret) configuration."""
    settings = get_settings()
    typer.echo(f"indic-rag {__version__}")
    for key, value in settings.model_dump().items():
        if key == "llm_api_key":
            value = "set" if settings.has_llm_key else "missing (mock LLM will be used)"
        typer.echo(f"  {key}: {value}")


@app.command()
def download(
    force: bool = typer.Option(False, help="Re-download even if the file is on disk."),
    delay: float = typer.Option(1.0, help="Seconds to wait between requests."),
) -> None:
    """Download the corpus PDFs listed in the manifest and record their checksums."""
    from indic_rag.corpus.download import download_corpus
    from indic_rag.corpus.manifest import load_manifest, save_manifest

    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    results = download_corpus(manifest, settings.raw_dir, force=force, delay_s=delay)
    save_manifest(manifest, settings.manifest_path)
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    typer.echo(f"{len(results)} documents: {counts}")
    failed = [r for r in results if r.status == "failed"]
    for r in failed:
        typer.echo(f"  FAILED {r.doc_id}: {r.detail}", err=True)
    if failed:
        raise typer.Exit(code=1)


@app.command()
def parse(
    force: bool = typer.Option(False, help="Ignore the per-document parse cache."),
    no_ocr: bool = typer.Option(False, help="Never call Tesseract (Hindi quality will suffer)."),
) -> None:
    """Extract cleaned page-level text from every PDF and write a quality report."""
    import json

    from indic_rag.corpus.manifest import load_manifest
    from indic_rag.ingest.parse import parse_corpus

    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    report = parse_corpus(manifest, settings.raw_dir, settings.parsed_dir, force=force,
                          allow_ocr=not no_ocr, ocr_cache_dir=settings.cache_dir / "ocr")
    path = settings.parsed_dir / "parse_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"{report['totals']} -> {path}")
    if report["totals"]["failed"]:
        raise typer.Exit(code=1)


@app.command()
def chunk() -> None:
    """Split parsed pages into page-aware chunks (data/chunks/<doc>.jsonl)."""
    import json

    from indic_rag.chunking import chunk_corpus
    from indic_rag.corpus.manifest import load_manifest

    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    report = chunk_corpus(manifest, settings.parsed_dir, settings.chunks_dir)
    path = settings.chunks_dir / "chunk_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"{report['totals']} -> {path}")


@app.command("index-bm25")
def index_bm25() -> None:
    """Build and save the BM25 index over data/chunks/."""
    from indic_rag.chunking import load_chunks
    from indic_rag.retrieval import BM25Index

    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    if not chunks:
        typer.echo("no chunks found; run `indic-rag chunk` first", err=True)
        raise typer.Exit(code=1)
    index = BM25Index(chunks)
    path = index.save(settings.index_dir)
    typer.echo(f"BM25: {index.n_docs} chunks, {len(index.postings)} terms, "
               f"avgdl={index.avgdl:.0f} -> {path}")


@app.command()
def search(
    query: str = typer.Argument(..., help="Question or keywords (English or Hindi)."),
    k: int = typer.Option(5, help="Number of results."),
    regulator: str = typer.Option("", help="Restrict to RBI or SEBI."),
    language: str = typer.Option("", help="Restrict to en or hi."),
) -> None:
    """Search the corpus (BM25 for now; hybrid arrives in M7)."""
    from indic_rag.chunking import load_chunks
    from indic_rag.retrieval import BM25Index, ChunkFilter

    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    by_id = {c.chunk_id: c for c in chunks}
    index = BM25Index.load(settings.index_dir, chunks)
    flt = ChunkFilter.of(regulators=[regulator] if regulator else (),
                         languages=[language] if language else ())
    for hit in index.search(query, k, flt):
        c = by_id[hit.chunk_id]
        snippet = c.text.replace("\n", " ")[:160]
        typer.echo(f"{hit.rank}. [{hit.score:.2f}] {c.doc_id} p.{c.page_start}-{c.page_end}"
                   f"  {snippet}")


if __name__ == "__main__":
    app()
