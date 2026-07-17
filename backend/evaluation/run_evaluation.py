"""Run a small end-to-end Agent/RAG evaluation against real configured models."""
import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from knowledge_base import index_document, retrieve_knowledge, save_knowledge_file
from workflow import run_research_graph


def score_case(case: dict, result: dict) -> dict:
    tools = {item.get("tool") for item in result.get("tool_trace", [])}
    answer = result.get("answer", "").lower()
    expected_tools = set(case.get("expected_tools", []))
    keywords = [word.lower() for word in case.get("answer_keywords", [])]
    checks = {
        "route": result.get("route") == case["expected_route"],
        "tools": expected_tools.issubset(tools),
        "keywords": all(word in answer for word in keywords),
        "citation": bool(result.get("sources")) if case.get("requires_citation") else True,
    }
    return {"id": case["id"], "passed": all(checks.values()), "checks": checks, "route": result.get("route"), "tools": sorted(tool for tool in tools if tool), "answer": result.get("answer", "")}


def prepare_csv() -> str:
    file_id = "evaluation"
    destination = BASE_DIR / "uploads" / f"{file_id}_experiment_results.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BASE_DIR / "examples" / "experiment_results.csv", destination)
    return file_id


def prepare_knowledge() -> str:
    fixture = BASE_DIR / "evaluation" / "knowledge_fixture.md"
    knowledge_id, path = save_knowledge_file(fixture.name, fixture.read_bytes())
    index_document(knowledge_id, path)
    return knowledge_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate routing, tools, answer evidence, and citations.")
    parser.add_argument("--csv-only", action="store_true", help="Skip RAG cases and local embedding model setup.")
    parser.add_argument("--retrieval-only", action="store_true", help="Evaluate local RAG retrieval without calling a chat model.")
    args = parser.parse_args()
    cases = json.loads((BASE_DIR / "evaluation" / "dataset.json").read_text(encoding="utf-8"))
    file_id = prepare_csv()
    knowledge_id = "" if args.csv_only else prepare_knowledge()
    if args.retrieval_only:
        retrieval_cases = [case for case in cases if case["inputs"] == ["rag"]]
        retrieval_results = []
        for case in retrieval_cases:
            result = retrieve_knowledge(case["question"], knowledge_id)
            text = " ".join(source["content"] for source in result["sources"]).lower()
            hit = all(word.lower() in text for word in case.get("answer_keywords", []))
            retrieval_results.append({"id": case["id"], "hit_at_k": hit, "source_count": result["source_count"]})
            print(f"[{('PASS' if hit else 'FAIL')}] {case['id']} Hit@K")
        report = {"created_at": datetime.now(timezone.utc).isoformat(), "metric": "Hit@K", "passed": sum(item["hit_at_k"] for item in retrieval_results), "total": len(retrieval_results), "cases": retrieval_results}
        output = BASE_DIR / "outputs" / "retrieval-evaluation-latest.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Report: {output}")
        return 0 if report["passed"] == report["total"] else 1
    results = []
    for case in cases:
        if args.csv_only and "rag" in case["inputs"]:
            continue
        result = run_research_graph(case["question"], file_id if "csv" in case["inputs"] else "", knowledge_id if "rag" in case["inputs"] else "")
        results.append(score_case(case, result))
        print(f"[{('PASS' if results[-1]['passed'] else 'FAIL')}] {case['id']}")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "passed": sum(item["passed"] for item in results),
        "total": len(results),
        "score": round(sum(item["passed"] for item in results) / max(len(results), 1), 3),
        "metrics": {
            name: round(sum(item["checks"][name] for item in results) / max(len(results), 1), 3)
            for name in ("route", "tools", "keywords", "citation")
        },
        "cases": results,
    }
    output = BASE_DIR / "outputs" / "evaluation-latest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Score: {report['passed']}/{report['total']} ({report['score']:.1%})")
    print(f"Report: {output}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
