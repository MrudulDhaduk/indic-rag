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

