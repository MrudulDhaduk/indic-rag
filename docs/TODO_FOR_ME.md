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

## 2. Re-check a sample of judge verdicts yourself (30 minutes)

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

## 3. Deploy to Hugging Face Spaces (needs your account, ~15 minutes)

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
