"""Blind hand-audit of the LLM judge's correctness verdicts.

Shows one answered question at a time (question, reference answer, system answer), asks for YOUR
verdict, and only then reveals the judge's. Saves every decision and prints how often you and the
judge agreed. Standard library only, so it runs without installing the project.

    python scripts/review_judge.py                    # 10 random answered questions, dense arm
    python scripts/review_judge.py --n 5 --ids mh-08,hi-cbdc-03
    python scripts/review_judge.py --arm rerank --ids xl-en2hi-01

Decisions are appended to eval/judge_audit.jsonl; re-running skips questions already reviewed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHOICES = {"c": "correct", "p": "partial", "i": "incorrect"}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pick_cases(rows: list[dict], ids: list[str], n: int, seed: int,
               done: set[str]) -> list[dict]:
    """Requested ids first (if answered and judged), then a random sample of the rest."""
    judged = {r["id"]: r for r in rows
              if r["status"] == "answered" and r.get("correctness_verdict")}
    picked = [judged[i] for i in ids if i in judged and i not in done]
    rest = sorted(i for i in judged if i not in done and i not in ids)
    random.Random(seed).shuffle(rest)
    picked += [judged[i] for i in rest[:max(0, n - len(picked))]]
    return picked


def agreement(decisions: list[dict]) -> tuple[int, int, list[dict]]:
    scored = [d for d in decisions if d.get("yours") in CHOICES.values()]
    disagree = [d for d in scored if d["yours"] != d["judge"]]
    return len(scored), len(scored) - len(disagree), disagree


def show(case: dict, ref: str, k: int, total: int) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n[{k}/{total}] {case['id']}  ({case['category']})\n{bar}")
    print(f"QUESTION:\n  {case['question']}\n")
    print(f"REFERENCE (written from the documents):\n  {ref}\n")
    print(f"SYSTEM ANSWER:\n  {case['answer']}\n")


def reveal(case: dict) -> str:
    v = case["correctness_verdict"]
    print(f"  JUDGE SAID: {v['verdict']}")
    for m in v.get("missing") or []:
        print(f"    missing: {m}")
    for w in v.get("wrong") or []:
        print(f"    wrong:   {w}")
    flagged = [c for c in case.get("claims") or [] if not c.get("supported")]
    if flagged:
        print("  faithfulness judge flagged these claims as NOT supported by the passages:")
        for c in flagged:
            print(f"    - {c['claim']}")
    return v["verdict"]


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Hindi text on Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", default="dense")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ids", default="", help="comma-separated question ids to review first")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=str(ROOT / "eval" / "judge_audit.jsonl"))
    args = ap.parse_args()

    golden = {g["id"]: g for g in load_jsonl(ROOT / "eval" / "golden.jsonl")}
    rows = load_jsonl(ROOT / "eval" / "results" / f"{args.arm}.jsonl")
    out = Path(args.out)
    previous = load_jsonl(out) if out.exists() else []
    done = {d["id"] for d in previous if d["arm"] == args.arm}
    ids = [i.strip() for i in args.ids.split(",") if i.strip()]
    cases = pick_cases(rows, ids, args.n, args.seed, done)
    if not cases:
        print("nothing left to review for this arm (delete eval/judge_audit.jsonl to start over)")
        return

    print("For each question, decide whether the SYSTEM ANSWER gives what the question asks,")
    print("consistent with the REFERENCE: c = correct, p = partial (a key fact missing or one part")
    print("wrong), i = incorrect. s = skip, q = quit. The judge's verdict is shown afterwards.")
    session: list[dict] = []
    for k, case in enumerate(cases, 1):
        show(case, golden.get(case["id"], {}).get("reference", "(no reference)"), k, len(cases))
        while True:
            key = input("  Your verdict [c/p/i/s/q]: ").strip().lower()[:1]
            if key in (*CHOICES, "s", "q"):
                break
        if key == "q":
            break
        judge = reveal(case)
        if key == "s":
            continue
        note = input("  Note (optional, Enter to skip): ").strip()
        decision = {"id": case["id"], "arm": args.arm, "yours": CHOICES[key], "judge": judge,
                    "note": note}
        session.append(decision)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(decision, ensure_ascii=False) + "\n")

    n, agreed, disagree = agreement(previous + session)
    print(f"\nReviewed so far: {n}; you agreed with the judge on {agreed} "
          f"({agreed / n:.0%})." if n else "\nNo verdicts recorded.")
    for d in disagree:
        print(f"  {d['arm']}/{d['id']}: you {d['yours']}, judge {d['judge']}  {d['note']}")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
