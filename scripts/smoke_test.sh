#!/usr/bin/env bash
# Black-box check of a running instance: scripts/smoke_test.sh [base_url] [wait_seconds]
# Used by CI against the Docker image and by hand against a deployed Space.
# Needs no LLM key: /ask is only checked for a well-formed response (answer or a clear 503).
set -euo pipefail
BASE="${1:-http://127.0.0.1:8000}"
WAIT="${2:-300}"

echo "waiting for $BASE/healthz (up to ${WAIT}s)"
deadline=$((SECONDS + WAIT))
until status=$(curl -fsS "$BASE/healthz" 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])" 2>/dev/null) \
      && [ "$status" = "ok" ]; do
  if [ "$status" = "error" ]; then curl -s "$BASE/healthz"; echo; echo "FAIL: index failed to load"; exit 1; fi
  [ $SECONDS -ge $deadline ] && { echo "FAIL: not ready after ${WAIT}s"; exit 1; }
  sleep 3
done
echo "healthz ok"

curl -fsS "$BASE/" | grep -q "<title>indic-rag" && echo "ui ok"
curl -fsS "$BASE/static/app.js" -o /dev/null && echo "static ok"

hits=$(curl -fsS --get "$BASE/search" --data-urlencode "q=Is Aadhaar mandatory for KYC?" --data-urlencode "k=3" \
  | python3 -c "import sys,json; h=json.load(sys.stdin); assert h and h[0]['page_start']>=1 and h[0]['source_url'].startswith('http'); print(len(h))")
echo "search ok ($hits hits)"

hi=$(curl -fsS --get "$BASE/search" --data-urlencode "q=क्या केवाईसी के लिए आधार अनिवार्य है?" --data-urlencode "k=1" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)[0]['language'])")
echo "hindi search ok (top hit language: $hi)"

code=$(curl -s -o /tmp/ask.json -w '%{http_code}' -X POST "$BASE/ask" -H 'content-type: application/json' \
  -d '{"question":"Is Aadhaar mandatory for KYC?"}')
python3 - "$code" <<'PY'
import json, sys
code = int(sys.argv[1]); body = json.load(open("/tmp/ask.json"))
assert code in (200, 503, 429), f"unexpected status {code}: {body}"
assert code != 200 or body["status"] in ("answered", "refused"), body
print(f"ask ok (http {code}, status {body.get('status', body.get('detail'))})")
PY

[ "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/traces")" = "403" ] || [ "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/traces")" = "401" ]
echo "traces closed ok"
echo "SMOKE OK"
