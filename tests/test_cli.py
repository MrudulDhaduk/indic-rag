from typer.testing import CliRunner

from indic_rag.cli import app


def test_info_does_not_print_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "super-secret-value")
    from indic_rag.config import get_settings

    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["info"])
    get_settings.cache_clear()
    assert result.exit_code == 0
    assert "indic-rag" in result.output
    assert "super-secret-value" not in result.output
