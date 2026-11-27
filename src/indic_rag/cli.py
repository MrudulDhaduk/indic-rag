"""Command-line entry point: `indic-rag <command>`.

Commands are added milestone by milestone (download, parse, chunk, index,
ask, eval, serve). Heavy imports stay inside the command functions so that
`indic-rag --help` is instant.
"""

from __future__ import annotations

import typer

from indic_rag import __version__
from indic_rag.config import get_settings
from indic_rag.logging_utils import setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


@app.callback()
def _main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)


@app.command()
def info() -> None:
    """Show version and effective (non-secret) configuration."""
    settings = get_settings()
    typer.echo(f"indic-rag {__version__}")
    for key, value in settings.model_dump().items():
        if key == "llm_api_key":
            value = "set" if settings.has_llm_key else "missing (mock LLM will be used)"
        typer.echo(f"  {key}: {value}")


@app.command()
def download(
    force: bool = typer.Option(False, help="Re-download even if the file is on disk."),
    delay: float = typer.Option(1.0, help="Seconds to wait between requests."),
) -> None:
    """Download the corpus PDFs listed in the manifest and record their checksums."""
    from indic_rag.corpus.download import download_corpus
    from indic_rag.corpus.manifest import load_manifest, save_manifest

    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    results = download_corpus(manifest, settings.raw_dir, force=force, delay_s=delay)
    save_manifest(manifest, settings.manifest_path)
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    typer.echo(f"{len(results)} documents: {counts}")
    failed = [r for r in results if r.status == "failed"]
    for r in failed:
        typer.echo(f"  FAILED {r.doc_id}: {r.detail}", err=True)
    if failed:
        raise typer.Exit(code=1)


@app.command()
def parse(
    force: bool = typer.Option(False, help="Ignore the per-document parse cache."),
    no_ocr: bool = typer.Option(False, help="Never call Tesseract (Hindi quality will suffer)."),
) -> None:
    """Extract cleaned page-level text from every PDF and write a quality report."""
    import json

    from indic_rag.corpus.manifest import load_manifest
    from indic_rag.ingest.parse import parse_corpus

    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    report = parse_corpus(manifest, settings.raw_dir, settings.parsed_dir, force=force,
                          allow_ocr=not no_ocr, ocr_cache_dir=settings.cache_dir / "ocr")
    path = settings.parsed_dir / "parse_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"{report['totals']} -> {path}")
    if report["totals"]["failed"]:
        raise typer.Exit(code=1)


@app.command()
def chunk() -> None:
    """Split parsed pages into page-aware chunks (data/chunks/<doc>.jsonl)."""
    import json

    from indic_rag.chunking import chunk_corpus
    from indic_rag.corpus.manifest import load_manifest

    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    report = chunk_corpus(manifest, settings.parsed_dir, settings.chunks_dir)
    path = settings.chunks_dir / "chunk_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"{report['totals']} -> {path}")


@app.command("index-bm25")
def index_bm25() -> None:
    """Build and save the BM25 index over data/chunks/."""
    from indic_rag.chunking import load_chunks
    from indic_rag.retrieval import BM25Index

    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    if not chunks:
        typer.echo("no chunks found; run `indic-rag chunk` first", err=True)
        raise typer.Exit(code=1)
    index = BM25Index(chunks)
    path = index.save(settings.index_dir)
    typer.echo(f"BM25: {index.n_docs} chunks, {len(index.postings)} terms, "
               f"avgdl={index.avgdl:.0f} -> {path}")


@app.command("index-dense")
def index_dense(
    model: str = typer.Option("", help="Override INDIC_RAG_EMBEDDING_MODEL."),
) -> None:
    """Embed all chunks (resumable, cached in data/cache/) and save the FAISS index."""
    import time

    from indic_rag.chunking import load_chunks
    from indic_rag.retrieval import DenseIndex, EmbeddingCache, SentenceTransformerEmbedder

    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    if not chunks:
        typer.echo("no chunks found; run `indic-rag chunk` first", err=True)
        raise typer.Exit(code=1)
    embedder = SentenceTransformerEmbedder(
        model or settings.embedding_model, settings.models_dir,
        batch_size=settings.embedding_batch_size, max_seq_length=settings.embedding_max_seq_length,
        revision=None if model else settings.embedding_revision or None)
    cache = EmbeddingCache(settings.cache_dir / "embeddings.sqlite")
    started = time.monotonic()

    def progress(done: int, total: int) -> None:
        if done == total or done % (settings.embedding_batch_size * 10) == 0:
            elapsed = time.monotonic() - started
            typer.echo(f"embedded {done}/{total} new chunks ({elapsed / 60:.1f} min)")

    index = DenseIndex.build(chunks, embedder, cache, batch_size=settings.embedding_batch_size,
                             progress=progress)
    path = index.save(settings.index_dir / "dense")
    typer.echo(f"dense: {len(index.chunk_ids)} vectors x {index.dim} ({index.model}) -> {path}")


@app.command()
def search(
    query: str = typer.Argument(..., help="Question or keywords (English or Hindi)."),
    k: int = typer.Option(5, help="Number of results."),
    mode: str = typer.Option("hybrid", help="bm25 | dense | hybrid."),
    regulator: str = typer.Option("", help="Restrict to RBI or SEBI."),
    language: str = typer.Option("", help="Restrict to en or hi."),
) -> None:
    """Search the corpus."""
    from indic_rag.chunking import load_chunks
    from indic_rag.retrieval import ChunkFilter
    from indic_rag.retrieval.factory import MODES, load_retriever

    if mode not in MODES:
        raise typer.BadParameter(f"mode must be one of {', '.join(MODES)}")
    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    by_id = {c.chunk_id: c for c in chunks}
    retriever = load_retriever(settings, mode, chunks)
    flt = ChunkFilter.of(regulators=[regulator] if regulator else (),
                         languages=[language] if language else ())
    for hit in retriever.search(query, k, flt):
        c = by_id[hit.chunk_id]
        snippet = c.text.replace("\n", " ")[:150]
        via = f" via {dict(hit.ranks)}" if hit.ranks else ""
        typer.echo(f"{hit.rank}. [{hit.score:.3f}] {c.doc_id} p.{c.page_start}-{c.page_end}"
                   f"{via}\n   {snippet}")


@app.command("eval-retrieval")
def eval_retrieval(
    cases: str = typer.Option("eval/retrieval_xl_pairs.jsonl", help="JSONL of retrieval cases."),
    modes: str = typer.Option("bm25,dense,hybrid", help="Comma-separated retrievers to compare."),
    out: str = typer.Option("", help="Write the JSON report here."),
    stride: int = typer.Option(1, help="Use every n-th case (cheap subsample for slow modes)."),
) -> None:
    """Score retrievers on labelled cases: hit@k, recall@k, MRR, latency."""
    import json
    from pathlib import Path

    from indic_rag.chunking import load_chunks
    from indic_rag.evaluation.retrieval import evaluate_retrieval, load_cases
    from indic_rag.retrieval.factory import load_retriever

    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    case_list = load_cases(Path(cases))[::max(1, stride)]
    report: dict = {"cases_file": cases, "stride": stride, "n_cases": len(case_list),
                    "chunks": len(chunks),
                    "retrievers": {}}
    for mode in [m.strip() for m in modes.split(",") if m.strip()]:
        retriever = load_retriever(settings, mode, chunks)
        res = evaluate_retrieval(lambda q, k, f, r=retriever: r.search(q, k, f), case_list, chunks)
        report["retrievers"][mode] = res
        typer.echo(f"\n== {mode}  (n={res['n']}, p50 {res['latency_ms']['p50']} ms)")
        for name, row in [("overall", res["overall"]), *res["by_category"].items()]:
            typer.echo(f"  {name:<14} hit@1 {row['hit@1']:.3f}  hit@5 {row['hit@5']:.3f}  "
                       f"hit@10 {row['hit@10']:.3f}  MRR {row['mrr']:.3f}")
    if out:
        Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        typer.echo(f"\nreport -> {out}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question in English or Hindi."),
    mode: str = typer.Option("", help="Retriever: bm25 | dense | hybrid | rerank | dense_rerank "
                                      "(default: INDIC_RAG_ANSWER_MODE)."),
    regulator: str = typer.Option("", help="Restrict to RBI or SEBI."),
    as_json: bool = typer.Option(False, "--json", help="Print the full Answer as JSON."),
) -> None:
    """Answer a question from the corpus with page-level citations (or refuse)."""
    from indic_rag.answering import build_pipeline
    from indic_rag.llm import LLMUnavailableError
    from indic_rag.retrieval import ChunkFilter

    settings = get_settings()
    try:
        pipeline = build_pipeline(settings, mode=mode or None)
    except LLMUnavailableError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    flt = ChunkFilter.of(regulators=[regulator]) if regulator else None
    ans = pipeline.answer(question, flt=flt)
    if as_json:
        typer.echo(ans.model_dump_json(indent=2))
        return
    typer.echo(f"request {ans.request_id}  (inspect: indic-rag trace {ans.request_id})")
    typer.echo(f"[{ans.status}{' / ' + ans.refusal_reason if ans.refusal_reason else ''}] "
               f"top_score={ans.top_score:.3f}\n\n{ans.answer}\n")
    for c in ans.citations:
        pages = f"p. {c.page_start}" if c.page_start == c.page_end else (
            f"pp. {c.page_start}-{c.page_end}")
        typer.echo(f"  [{c.n}] {c.title} ({c.regulator}), {pages}  <{c.source_url}>")
    for w in ans.warnings:
        typer.echo(f"  warning: {w}")
    if ans.error:
        typer.echo(f"  error: {ans.error}", err=True)
        raise typer.Exit(code=1)


@app.command()
def trace(
    request_id: str = typer.Argument("", help="Request id (or unique prefix). Empty: list recent."),
    last: int = typer.Option(10, "--last", "-n", help="How many recent traces to list."),
    as_json: bool = typer.Option(False, "--json", help="Print raw JSON."),
) -> None:
    """Inspect request traces written by `ask` / the API (data/traces/*.jsonl)."""
    import json as _json

    from indic_rag.answering import trace_store
    from indic_rag.tracing import render_trace

    store = trace_store(get_settings())
    if request_id:
        t = store.get(request_id)
        if t is None:
            typer.echo(f"no trace found for {request_id!r}", err=True)
            raise typer.Exit(code=1)
        typer.echo(_json.dumps(t.to_dict(), ensure_ascii=False, indent=2) if as_json
                   else render_trace(t))
        return
    for t in store.recent(last):
        q = (t.question or f"<sha {t.question_sha}>")[:60]
        typer.echo(f"{t.request_id}  {t.ts}  {t.status:<8} {t.total_ms:>7.0f} ms  "
                   f"{t.refusal_reason or '':<26} {q}")


@app.command("golden-check")
def golden_check(
    cases: str = typer.Option("", help="Golden set JSONL (default: the configured golden set)."),
    show: int = typer.Option(0, "--show", help="Print this many cases per category."),
) -> None:
    """Validate the golden set against the corpus: gold documents, pages, references, labels."""
    from pathlib import Path

    from indic_rag.chunking import load_chunks
    from indic_rag.evaluation.golden import golden_stats, load_golden, validate_cases

    settings = get_settings()
    path = Path(cases) if cases else settings.golden_set
    case_list = load_golden(path)
    chunks = load_chunks(settings.chunks_dir)
    problems = validate_cases(case_list, chunks)
    typer.echo(golden_stats(case_list, chunks).render())
    if show:
        seen: dict[str, int] = {}
        for c in case_list:
            if seen.get(c.category, 0) < show:
                seen[c.category] = seen.get(c.category, 0) + 1
                gold = ", ".join(f"{g.doc_id} p{g.pages}" for g in c.gold) or "-"
                typer.echo(f"\n[{c.category}] {c.id}  {c.question}\n  gold: {gold}"
                           + (f"\n  ref:  {c.reference[:160]}" if c.reference else ""))
    if problems:
        typer.echo(f"\n{len(problems)} problem(s):", err=True)
        for p in problems:
            typer.echo(f"  {p}", err=True)
        raise typer.Exit(code=1)
    typer.echo("\nno problems found")


@app.command("eval")
def eval_answers(
    arms: str = typer.Option("dense,rerank", help="Comma-separated arms (evaluation/runner.py)."),
    out: str = typer.Option("eval/results", help="Directory for rows, summary.json, RESULTS.md."),
    limit: int = typer.Option(0, help="Use only the first N cases of each category (smoke run)."),
    no_judge: bool = typer.Option(False, help="Skip LLM-judged metrics (labels only)."),
    report_only: bool = typer.Option(False, help="Rebuild summary/RESULTS.md from saved rows."),
    fresh: bool = typer.Option(False, help="Ignore saved rows and re-run every case."),
) -> None:
    """Answer the golden set with each arm and score it (baseline vs final, ablations).

    Resumable: finished rows are saved after every case and skipped on the next run, and
    every generator and judge call is cached on disk. When the daily free-tier quota runs
    out the run stops cleanly; re-run the same command the next day.
    """
    import json
    from pathlib import Path

    from indic_rag.evaluation import runner as R

    settings = get_settings()
    out_dir = Path(out)
    names = [a.strip() for a in arms.split(",") if a.strip()]
    unknown = [a for a in names if a not in R.ARMS]
    if unknown:
        typer.echo(f"unknown arm(s) {unknown}; choose from {list(R.ARMS)}", err=True)
        raise typer.Exit(code=2)

    if not report_only:
        from indic_rag.chunking import load_chunks
        from indic_rag.evaluation.golden import load_golden
        from indic_rag.evaluation.judge import Judge
        from indic_rag.llm import build_llm
        from indic_rag.retrieval.factory import make_embedder

        chunks = load_chunks(settings.chunks_dir)
        by_id = {c.chunk_id: c for c in chunks}
        cases = load_golden(settings.golden_set)
        if limit:
            per_category: dict[str, list] = {}
            for c in cases:
                per_category.setdefault(c.category, []).append(c)
            cases = [c for group in per_category.values() for c in group[:limit]]
        llm = build_llm(settings)
        judge = None if no_judge else Judge(llm, make_embedder(settings))
        retrievers = R.build_retrievers(settings, chunks, [R.ARMS[a].retriever for a in names])
        for name in names:
            arm = R.ARMS[name]
            pipeline = R.arm_pipeline(arm, retrievers[arm.retriever], llm, chunks, settings)

            def show(i: int, row: dict, name: str = name) -> None:
                typer.echo(f"[{name} {i}/{len(cases)}] {row['id']:22} {row['status']:8} "
                           f"{row.get('refusal_reason') or '':24} "
                           f"corr={row.get('correctness')} faith={row.get('faithfulness')}")

            path = out_dir / f"{name}.jsonl"
            existing = R.load_rows(path) if path.exists() and not fresh else []
            rows, finished = R.run_arm(arm, pipeline, cases, judge, by_id, show,
                                       existing=existing,
                                       checkpoint=lambda rs, path=path: R.save_rows(rs, path))
            R.save_rows(rows, path)
            typer.echo(f"{name}: llm calls={llm.stats.calls} cache hits={llm.stats.cache_hits} "
                       f"judge failures={judge.failures if judge else 0}")
            if not finished:
                typer.echo(f"STOPPED in arm {name} with {len(rows)}/{len(cases)} cases done: "
                           "the daily LLM quota is spent. Re-run the same command after it "
                           "resets; finished rows are kept.", err=True)
                break

    saved = {p.stem: R.load_rows(p) for p in sorted(out_dir.glob("*.jsonl"))}
    order = [a for a in R.ARMS if a in saved]
    if not order:
        typer.echo(f"no result rows in {out_dir}", err=True)
        raise typer.Exit(code=1)
    summaries = {a: R.summarise(saved[a]) for a in order}
    expected = max(len(rows) for rows in saved.values())
    for a in order:  # an arm with failed or missing cases is not a result; re-run it
        errors = summaries[a]["errors"]
        missing = sum(1 for r in saved[a] if r["status"] != "error" and not R.is_complete(r))
        absent = expected - len(saved[a])
        if errors or missing or absent:
            typer.echo(f"WARNING {a}: {errors} generation error(s), {missing} answered case(s) "
                       f"with a missing judgement, {absent} case(s) not run - re-run this arm",
                       err=True)
        summaries[a]["incomplete_cases"] = errors + missing + absent
        summaries[a]["judged"] = all(r.get("judged", True) for r in saved[a])
        if not summaries[a]["judged"] and any(r.get("judged") for r in saved[a]):
            typer.echo(f"WARNING {a}: only some rows are judged - re-run this arm", err=True)
            summaries[a]["incomplete_cases"] += sum(not r.get("judged", True) for r in saved[a])
    comparisons = ({a: R.compare(saved[R.BASELINE], saved[a]) for a in order if a != R.BASELINE}
                   if R.BASELINE in saved else {})
    report = {"golden_set": str(settings.golden_set), "llm_model": settings.llm_model,
              "baseline": R.BASELINE, "shipped_default": settings.answer_mode,
              "arms": {a: {"description": R.ARMS[a].description, **summaries[a]} for a in order},
              "vs_baseline": comparisons}
    for a in ("rerank_nogate", "rerank"):
        if a in saved:
            report["gate1_threshold_sweep"] = {"arm": a, "rows": R.gate_sweep(saved[a])}
            break
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    table = R.render_markdown(summaries) + "".join(
        R.render_comparison(summaries, c, final=a) for a, c in comparisons.items())
    table += f"\nShipped default retriever for answering: `{settings.answer_mode}`.\n"
    (out_dir / "RESULTS.md").write_text(
        f"# Golden-set results ({len(saved[order[0]])} questions, {settings.llm_model})\n\n"
        "Generated by `indic-rag eval`; do not edit. Definitions: `docs/LEARN.md` section 12.\n\n"
        + "".join(f"> **PARTIAL: `{a}` has {summaries[a]['incomplete_cases']} case(s) missing or "
                  "failed - its numbers are not final and not comparable yet.**\n\n"
                  for a in order if summaries[a]["incomplete_cases"])
        + table, encoding="utf-8")
    typer.echo("\n" + table)


@app.command()
def serve(
    host: str = typer.Option("", help="Bind address (default INDIC_RAG_API_HOST)."),
    port: int = typer.Option(0, help="Port (default INDIC_RAG_API_PORT)."),
) -> None:
    """Run the HTTP API and web UI (the index loads in the background after startup)."""
    import uvicorn

    settings = get_settings()
    uvicorn.run("indic_rag.api.app:app_from_env", factory=True,
                host=host or settings.api_host, port=port or settings.api_port,
                log_config=None, timeout_graceful_shutdown=10)


@app.command("verify-bundle")
def verify_bundle_cmd(
    samples: int = typer.Option(5, help="Chunks to re-embed and compare with stored vectors."),
    no_model: bool = typer.Option(False, help="Only check fingerprints (no model download)."),
) -> None:
    """Check that chunks, BM25 index, dense index and embedding weights all agree."""
    from indic_rag.bundle import verify_bundle
    from indic_rag.retrieval.factory import make_embedder

    settings = get_settings()
    report = verify_bundle(settings, None if no_model else make_embedder(settings),
                           samples=samples)
    cosine = "n/a" if report.min_cosine is None else f"{report.min_cosine:.5f}"
    typer.echo(f"chunks={report.chunks}  sampled={report.sampled}  min_cosine={cosine}")
    for problem in report.problems:
        typer.echo(f"PROBLEM: {problem}", err=True)
    if not report.ok:
        raise typer.Exit(code=1)
    typer.echo("bundle OK")


@app.command("llm-check")
def llm_check(prompt: str = typer.Argument("Reply with exactly: OK")) -> None:
    """Send one tiny prompt through the cached LLM client (verifies key, model, cache)."""
    from indic_rag.llm import LLMError, LLMRequest, build_llm

    settings = get_settings()
    try:
        llm = build_llm(settings)
        resp = llm.generate(LLMRequest(prompt=prompt, max_output_tokens=60, tag="llm-check"))
    except LLMError as exc:
        typer.echo(f"LLM error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{resp.model}: {resp.text.strip()!r} cached={resp.cached} "
               f"latency={resp.latency_ms:.0f}ms "
               f"tokens={resp.prompt_tokens}+{resp.completion_tokens}")


if __name__ == "__main__":
    app()
