import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "review_judge", Path(__file__).parent.parent / "scripts" / "review_judge.py")
rj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rj)


def row(i, status="answered", verdict="correct"):
    return {"id": i, "status": status,
            "correctness_verdict": {"verdict": verdict} if status == "answered" else None}


def test_requested_ids_come_first_then_a_reproducible_sample_skipping_reviewed():
    rows = [row(f"q{i}") for i in range(10)] + [row("refused", status="refused")]
    a = rj.pick_cases(rows, ["q7", "refused"], 4, 13, done={"q1"})
    b = rj.pick_cases(rows, ["q7", "refused"], 4, 13, done={"q1"})
    assert [c["id"] for c in a] == [c["id"] for c in b] and a[0]["id"] == "q7"
    assert len(a) == 4 and {c["id"] for c in a}.isdisjoint({"q1", "refused"})


def test_agreement_counts_only_real_verdicts():
    d = [{"id": "a", "yours": "correct", "judge": "correct"},
         {"id": "b", "yours": "partial", "judge": "correct"},
         {"id": "c", "yours": "skip", "judge": "correct"}]
    n, agreed, disagree = rj.agreement(d)
    assert (n, agreed, [x["id"] for x in disagree]) == (2, 1, ["b"])


def test_it_runs_on_the_committed_results():
    rows = rj.load_jsonl(rj.ROOT / "eval" / "results" / "dense.jsonl")
    cases = rj.pick_cases(rows, ["mh-08"], 3, 13, done=set())
    assert cases[0]["id"] == "mh-08" and all(c["answer"] for c in cases)
