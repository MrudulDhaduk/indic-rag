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


if __name__ == "__main__":
    app()
