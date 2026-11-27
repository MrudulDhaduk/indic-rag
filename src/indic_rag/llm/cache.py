"""Disk cache for LLM calls: one JSON file per request, keyed by a content hash.

Free-tier quotas are small, so *every* call is cached and evaluation re-runs cost
nothing. Files are human-readable (inspect or delete one to force a refresh) and
written atomically. The key covers everything that can change the output (model,
system prompt, prompt, temperature, token limit, schema, thinking budget) plus a
version, but not the `tag`.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from indic_rag.llm.base import LLMRequest, LLMResponse

CACHE_VERSION = 1


def cache_key(model: str, req: LLMRequest) -> str:
    payload = {
        "v": CACHE_VERSION, "model": model, "system": req.system, "prompt": req.prompt,
        "temperature": req.temperature, "max_output_tokens": req.max_output_tokens,
        "json_schema": req.json_schema, "thinking_budget": req.thinking_budget,
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


class DiskCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, model: str, key: str) -> Path:
        return self.root / model.replace("/", "_") / key[:2] / f"{key}.json"

    def get(self, model: str, key: str) -> LLMResponse | None:
        path = self._path(model, key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            resp = LLMResponse(**data["response"])
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
            return None  # missing or corrupt entries are simply misses
        resp.cached = True
        return resp

    def put(self, model: str, key: str, req: LLMRequest, resp: LLMResponse) -> None:
        path = self._path(model, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"request": {k: v for k, v in asdict(req).items() if k != "tag"},
                  "response": asdict(resp)}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def __len__(self) -> int:
        return sum(1 for _ in self.root.rglob("*.json")) if self.root.exists() else 0
