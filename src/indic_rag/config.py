"""Typed, environment-driven settings.

Everything tunable lives here so that experiments (eval ablations) and
deployments (Docker / HF Spaces) change behaviour through env vars, not code.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INDIC_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- paths -----------------------------------------------------------
    data_dir: Path = Path("data")

    # --- LLM -------------------------------------------------------------
    # SecretStr so the key never shows up in repr(), logs or tracebacks.
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("LLM_API_KEY", "INDIC_RAG_LLM_API_KEY"),
    )
    # gemini-2.5-flash is retired for new keys; 3.5-flash-lite answered in ~1 s while other
    # free-tier models took 50-150 s (docs/DECISIONS.md D15).
    llm_model: str = "gemini-3.5-flash-lite"
    llm_backend: str = "gemini"  # "gemini" | "mock" (offline)
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 6
    llm_requests_per_minute: int = 8  # stay under the free-tier RPM limit

    # --- models (local, open source) --------------------------------------
    embedding_model: str = "BAAI/bge-m3"
    # Hugging Face commit of the weights the committed dense index was built with. Pinned
    # because the repo can change under the same name, and vectors from different weights
    # are silently incomparable; `indic-rag verify-bundle` proves the match.
    embedding_revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    embedding_batch_size: int = 16
    embedding_max_seq_length: int = 512
    models_dir: Path = Path("models")  # Hugging Face weights are cached here (git-ignored)
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_candidates: int = 10  # first-stage hits sent to the cross-encoder (CPU: ~0.5 s each)
    reranker_batch_size: int = 8
    reranker_max_length: int = 512

    # --- retrieval ---------------------------------------------------------
    bm25_top_k: int = 30
    dense_top_k: int = 30
    rrf_k: int = 60
    rerank_top_n: int = 6  # sources shown to the LLM
    # --- answering (M10) ---
    refusal_threshold: float = 0.3  # gate 1: min top reranker probability (D14, D16)
    min_source_score: float = 0.05  # drop reranked sources below this before prompting
    decompose_queries: bool = False  # one extra LLM call per question (D22)
    strict_citations: bool = False  # True: numbers absent from cited sources => refuse
    trace_enabled: bool = True  # append one JSONL trace per answered question
    trace_store_text: bool = True  # False: keep only a hash of question/answer text
    # default retriever for answering, chosen from the golden-set ablation (D19): dense-only
    # beat every reranked and hybrid variant; "rerank"/"dense_rerank" add gate 1 (fewer LLM
    # calls, slightly fewer unsupported answers, more false refusals, ~2 s CPU per query)
    answer_mode: str = "dense"
    golden_set: Path = Path("eval/golden.jsonl")  # the 100-question labelled set

    # --- API (M14) -----------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_max_question_chars: int = 1000
    # per client IP; the Gemini free tier is shared by every visitor, so this protects it
    api_rate_limit_per_minute: int = 10
    api_max_concurrent_answers: int = 4  # in-flight /ask requests; the rest wait, then 503
    api_queue_timeout_s: float = 30.0  # how long a request waits for a free slot
    api_trust_proxy: bool = False  # True behind a reverse proxy: client = X-Forwarded-For
    api_admin_token: SecretStr | None = None  # /traces needs it; unset = endpoint disabled
    api_cors_origins: str = ""  # comma-separated; empty = same-origin only

    # --- logging -----------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = False

    # --- derived paths -----------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "chunks"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key and self.llm_api_key.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
