#!/usr/bin/env bash
# Publish the app to a Hugging Face Docker Space.
#   HF_TOKEN=hf_... scripts/deploy_hf_space.sh <user>/<space-name>
# Stages exactly what the Dockerfile needs (no tests, docs or eval data), swaps in the Space
# README (its YAML front matter configures the Space), and uploads with the Hub API, which
# handles large files without git-lfs. Re-running updates the Space in place.
set -euo pipefail
SPACE="${1:?usage: HF_TOKEN=... $0 <user>/<space-name>}"
: "${HF_TOKEN:?set HF_TOKEN to a Hugging Face token with write access}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cd "$ROOT"
mkdir -p "$STAGE/data"
cp Dockerfile .dockerignore pyproject.toml "$STAGE/"
cp -r src "$STAGE/src"
cp -r data/manifest.json data/chunks data/index "$STAGE/data/"
cp deploy/hf_space/README.md "$STAGE/README.md"
find "$STAGE" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "staged $(du -sh "$STAGE" | cut -f1) in $STAGE"

python3 - "$SPACE" "$STAGE" <<'PY'
import os, sys
from huggingface_hub import HfApi
space, stage = sys.argv[1:3]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(folder_path=stage, repo_id=space, repo_type="space",
                  commit_message="Deploy indic-rag")
print(f"uploaded -> https://huggingface.co/spaces/{space}  (build takes ~10 min)")
PY
