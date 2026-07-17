from evaluation.run_evaluation import score_case
import json
from pathlib import Path


def test_score_case_checks_route_tools_keywords_and_citation():
    case = {"id": "demo", "expected_route": "rag", "expected_tools": ["rag_retriever"], "answer_keywords": ["precision"], "requires_citation": True}
    result = {"route": "rag", "tool_trace": [{"tool": "rag_retriever"}], "answer": "Precision and recall matter.", "sources": [{"filename": "paper.md"}]}
    score = score_case(case, result)
    assert score["passed"] is True
    assert all(score["checks"].values())


def test_evaluation_dataset_has_broad_route_coverage():
    dataset = json.loads((Path(__file__).parents[1] / "evaluation" / "dataset.json").read_text(encoding="utf-8"))
    assert len(dataset) >= 20
    assert {case["expected_route"] for case in dataset} == {"csv", "rag", "both"}
    assert sum(case.get("requires_citation", False) for case in dataset) >= 10
