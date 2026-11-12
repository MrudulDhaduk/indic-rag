from pathlib import Path

from indic_rag.config import Settings


def test_defaults_and_derived_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    s = Settings(_env_file=None, data_dir=tmp_path)
    assert s.manifest_path == tmp_path / "manifest.json"
    assert s.raw_dir == tmp_path / "raw"
    assert not s.has_llm_key


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("INDIC_RAG_DATA_DIR", "/tmp/x")
    monkeypatch.setenv("INDIC_RAG_RERANK_TOP_N", "3")
    s = Settings(_env_file=None)
    assert s.data_dir == Path("/tmp/x")
    assert s.rerank_top_n == 3


def test_api_key_is_read_from_llm_api_key_and_never_leaks(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "super-secret-value")
    s = Settings(_env_file=None)
    assert s.has_llm_key
    assert "super-secret-value" not in repr(s)
    assert "super-secret-value" not in str(s.model_dump())
