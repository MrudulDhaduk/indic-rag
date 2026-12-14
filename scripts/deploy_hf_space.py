"""Publish the app to a Hugging Face Docker Space. Works on Windows, macOS and Linux.

    pip install huggingface_hub
    set HF_TOKEN to a Hugging Face token with write access, then:
    python scripts/deploy_hf_space.py <user>/<space-name>          # e.g. dhadukmrudul/indic-rag
    python scripts/deploy_hf_space.py <user>/<space-name> --dry-run   # list what would be sent

Uploads exactly what the Dockerfile needs (no tests, docs or eval data) in one commit, with the
Space README (its YAML front matter configures the Space) as README.md. Text files are sent with
LF line endings, so a Windows checkout (CRLF) still builds on the Space's Linux builder.
Re-running updates the Space in place.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["Dockerfile", ".dockerignore", "pyproject.toml", "data/manifest.json"]
DIRS = ["src", "data/chunks", "data/index"]
TEXT = {".py", ".toml", ".md", ".json", ".jsonl", ".txt", ".html", ".js", ".css", ".yml", ".sh"}


def staged() -> list[tuple[str, bytes]]:
    """(path in the Space, content) for every file to upload."""
    pairs = [(f, ROOT / f) for f in FILES]
    for d in DIRS:
        pairs += [(p.relative_to(ROOT).as_posix(), p) for p in sorted((ROOT / d).rglob("*"))
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    pairs.append(("README.md", ROOT / "deploy" / "hf_space" / "README.md"))
    out = []
    for rel, path in pairs:
        if not path.exists():
            sys.exit(f"missing {path}; run this from a full clone of the repository")
        data = path.read_bytes()
        if path.suffix in TEXT or path.name in ("Dockerfile", ".dockerignore"):
            data = data.replace(b"\r\n", b"\n")
        out.append((rel, data))
    return out


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 or "/" not in args[0]:
        sys.exit(__doc__)
    space = args[0]
    files = staged()
    total = sum(len(d) for _, d in files)
    print(f"{len(files)} files, {total / 1e6:.1f} MB -> spaces/{space}")
    if "--dry-run" in sys.argv:
        for rel, data in files:
            print(f"  {len(data):>10,}  {rel}")
        return

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        sys.exit("set HF_TOKEN first (PowerShell: $env:HF_TOKEN = \"hf_...\")")
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.create_commit(repo_id=space, repo_type="space", commit_message="Deploy indic-rag",
                      operations=[CommitOperationAdd(path_in_repo=rel, path_or_fileobj=data)
                                  for rel, data in files])
    print(f"uploaded -> https://huggingface.co/spaces/{space}  (first build takes ~10-15 min)")


if __name__ == "__main__":
    main()
