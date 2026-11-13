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
