import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import httpx

import web_app
from answer import MODEL_NAME, read_groq_api_key

CASE_FILE = Path(__file__).resolve().parent / "eval" / "dev_questions.json"


def evidence_coverage(case, evidence):
    coverage = []
    for target in case["evidence"]:
        texts = [
            " ".join(chunk["text"].casefold().split())
            for chunk in evidence.values()
            if (chunk["source"], chunk["page"]) == (target["source"], target["pdf_page"])
        ]
        anchors = [target["anchor"], *target.get("additional_anchors", [])]
        missing = [anchor for anchor in anchors if not any(anchor.casefold() in text for text in texts)]
        coverage.append({"source": target["source"], "pdf_page": target["pdf_page"], "missing_anchors": missing})
    return coverage


async def run_cases(cases, output, *, split="development"):
    retrieve = web_app.retrieve_report_evidence
    generate = web_app.request_claims
    trace = {}

    def capture_retrieval(*args, **kwargs):
        started = perf_counter()
        evidence = retrieve(*args, **kwargs)
        trace["retrieval_ms"] = round((perf_counter() - started) * 1000, 2)
        trace["evidence"] = evidence
        return evidence

    def capture_generation(question, evidence, key):
        try:
            payload = generate(question, evidence, key)
        except RuntimeError as error:
            trace["generation_error"] = str(error)
            raise
        trace["model_claims"] = payload
        return payload

    runs = []
    with patch.object(web_app, "retrieve_report_evidence", capture_retrieval), patch.object(
        web_app, "request_claims", capture_generation
    ):
        async with web_app.lifespan(web_app.app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=web_app.app), base_url="http://report-lens.local"
        ) as client:
            for case in cases:
                started = perf_counter()
                for attempt in range(3):
                    trace.clear()
                    response = await client.post("/api/answer", json={"question": case["question"]})
                    if not trace.get("generation_error", "").startswith("Groq returned HTTP 429") or attempt == 2:
                        break
                    print(f'Rate limit on {case["id"]}; retrying after 45 seconds.', flush=True)
                    await asyncio.sleep(45)

                evidence = trace.get("evidence", {})
                runs.append({
                    "id": case["id"],
                    "http_status": response.status_code,
                    "elapsed_ms": round((perf_counter() - started) * 1000),
                    "labeled_evidence": evidence_coverage(case, evidence),
                    "response": response.json(),
                    **trace,
                })
                print(f'{case["id"]}: HTTP {response.status_code}, {len(evidence)} retrieved passages', flush=True)

    result = {"split": split, "model": MODEL_NAME, "cases": runs}
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Run labeled questions through the FastAPI answer route.")
    parser.add_argument("--cases", type=Path, default=CASE_FILE, help="Question set to run. Defaults to the development set.")
    parser.add_argument("--output", type=Path, required=True, help="Where to save retrieved passages and model responses.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file so earlier evaluation results are preserved.")
    if not read_groq_api_key():
        parser.error("Set GROQ_API_KEY in env/.env to run live generation.")

    case_set = json.loads(args.cases.read_text(encoding="utf-8"))
    cases, split = case_set["cases"], case_set["split"]
    print(f"Indexing the full reports for {len(cases)} live {split} questions...", flush=True)
    asyncio.run(run_cases(cases, args.output, split=split))
    print(f"Saved the live trace to {args.output}")


if __name__ == "__main__":
    main()
