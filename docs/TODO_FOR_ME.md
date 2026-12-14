# TODO FOR ME (the human)

Things the agent could not do itself. Each item has exact steps.

## 1. (Optional) Lift the Gemini daily quota to finish the evaluation in one go

The free tier allows 500 `generate_content` requests per day for `gemini-3.5-flash-lite`.
A full evaluation needs about 750 more calls, so it is spread over two days and resumes by
itself (`indic-rag eval` skips finished rows). Nothing is required from you. If you want it
faster:

1. Open https://aistudio.google.com/ -> API keys -> the project of your key -> "Set up billing".
2. Keep the same key; no code or config change is needed.
3. Cost of the remaining evaluation at flash-lite prices is well under USD 1.

Check current usage at https://ai.dev/rate-limit.

## 2. Re-check a sample of judge verdicts yourself — DONE 2026-12-14 (review sheet 14/14; blind check 11/11; eval/judge_audit.jsonl)

The LLM judge is the same model as the generator. I hand-checked 15 verdicts of the `dense`
arm and agreed with all 15 correctness calls; an interviewer may ask whether *you* checked.

1. Open `eval/results/dense.jsonl` (one JSON object per question) and `eval/golden.jsonl`.
2. For 10 rows with `"status": "answered"`, compare `answer` with the `reference` of the
   same `id` in the golden set and decide correct / partial / incorrect yourself.
3. Compare with `correctness_verdict.verdict`. Also read `claims` and check any claim marked
   `"supported": false` against the passage it cites (`indic-rag search` finds it).
4. Note disagreements in `docs/DECISIONS.md` under D19 "Known limits".

Cases worth reading: `mh-08` (faithfulness flag I think is too strict), `hi-cbdc-03`
(graded correct in `dense.jsonl`, partial in `rerank.jsonl` for almost the same answer),
`xl-en2hi-01` in `rerank.jsonl` (the ₹5,00,000 → ₹5,000,000 error).

## 3a. Deploy to Google Cloud Run (free tier; the route actually used)

See "Deploy to Google Cloud Run" at the end of this file.

## 3. Deploy to Hugging Face Spaces (needs a PRO subscription since late 2026)

I could not do this: it needs your Hugging Face login. Everything else is ready (the image was
built and smoke-tested locally; `scripts/deploy_hf_space.sh` stages and uploads it).

1. Create an account at https://huggingface.co (free) and a token with **write** access:
   Settings -> Access Tokens -> New token -> type "Write".
2. From the repository root (needs `pip install huggingface_hub`, already present with `.[ml]`):
   ```bash
   export HF_TOKEN=hf_xxxxxxxx          # never commit this
   scripts/deploy_hf_space.sh <your-username>/indic-rag
   ```
   On Windows (PowerShell) use the Python version instead:
   ```powershell
   $env:HF_TOKEN = "hf_xxxxxxxx"
   python scripts/deploy_hf_space.py <your-username>/indic-rag
   ```
3. Open https://huggingface.co/spaces/<your-username>/indic-rag -> Settings -> Variables and secrets:
   - secret `LLM_API_KEY` = your Google AI Studio key
   - variable `INDIC_RAG_API_TRUST_PROXY` = `true` (otherwise every visitor shares one rate limit)
   - optional secret `INDIC_RAG_API_ADMIN_TOKEN` = a long random string, to enable `/traces`
4. The first build takes ~10 minutes (it downloads bge-m3 and verifies the index against it).
   When the Space shows "Running", check it:
   ```bash
   scripts/smoke_test.sh https://<your-username>-indic-rag.hf.space
   ```
5. Put the Space URL at the top of README.md (the final review milestone expects it).

The free CPU Space sleeps after inactivity; the first request after waking takes ~1 minute.
Gemini's free tier allows 500 requests a day for the key, shared by all visitors.

## 4. Run the Docker image on your machine (optional)

```bash
echo "LLM_API_KEY=your-key" > .env     # compose reads it; .env is git-ignored
docker compose up --build              # ~10 min the first time; then http://localhost:8000
```

## Deploy to Google Cloud Run (~45 minutes, most of it waiting)

Hugging Face now charges for Docker Spaces, so the free route is Cloud Run: it scales to zero,
and the service is capped at one 2-CPU / 4 GB instance. Expected cost: Cloud Run and Secret
Manager stay inside the free tier for a demo; the ~5 GB image in Artifact Registry is above its
0.5 GB free storage, roughly USD 0.25-0.50 a month. Set a budget alert (step 2).

1. Account and project: https://console.cloud.google.com -> sign in -> accept the terms ->
   create a project (e.g. `indic-rag-demo`) -> note its **project ID** -> Billing -> link a
   billing account (a card is required even for the free tier).
2. Budget alert: Billing -> Budgets & alerts -> Create budget -> amount `100` (INR) or `1`
   (USD) -> alerts at 50%, 90%, 100% -> Finish.
3. Open **Cloud Shell** (the `>_` icon at the top right of the console). Then:
   ```bash
   gh auth login        # GitHub.com -> HTTPS -> Login with a web browser -> enter the code shown
   gh repo clone MrudulDhaduk/indic-rag && cd indic-rag
   deploy/cloudrun/deploy.sh <your-project-id>
   ```
   It asks once for your Gemini key (hidden input), builds the image in Cloud Build
   (~10-15 min) and prints the service URL.
4. Check: `scripts/smoke_test.sh <the URL>` should end with `SMOKE OK`. The first request
   after it has been idle takes 1-2 minutes (the model loads).
5. Update later: `git pull && deploy/cloudrun/deploy.sh <your-project-id>`.
6. Remove everything: delete the project (IAM & Admin -> Settings -> Shut down).
