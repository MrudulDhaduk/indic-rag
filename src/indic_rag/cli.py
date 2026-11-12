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


if __name__ == "__main__":
    app()
