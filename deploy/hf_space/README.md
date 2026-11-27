---
title: indic-rag
emoji: 📑
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: RBI/SEBI Q&A in English and Hindi, with page citations
---

# indic-rag

Grounded question answering over public RBI and SEBI documents (English and Hindi). Every
answer cites the document page it came from, or says the documents do not answer the question.

Source code, evaluation and design notes: the GitHub repository this Space was deployed from.

Configure under **Settings → Variables and secrets**:

| Name | Kind | Value |
|---|---|---|
| `LLM_API_KEY` | secret | Google AI Studio key (free tier) |
| `INDIC_RAG_API_TRUST_PROXY` | variable | `true` (so the rate limit applies per visitor) |
| `INDIC_RAG_API_ADMIN_TOKEN` | secret, optional | enables `/traces` |
