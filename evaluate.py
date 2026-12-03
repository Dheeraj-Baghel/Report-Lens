import argparse
import json
from pathlib import Path

from pypdf.errors import PdfReadError

from answer import EVIDENCE_LIMIT, print_answer, read_groq_api_key, request_claims, retrieve_evidence, validated_claims
from chunk import make_chunks
from ingest import DOCS_DIR, load_documents

CASE_FILE = Path(__file__).resolve().with_name("eval_case.json")


def matches_label(chunk, target):
    return (
        chunk["id"] == target["id"]
        and chunk["source"] == target["source"]
        and chunk["page"] == target["pdf_page"]
        and chunk.get("statement_scope") == target["scope"]
        and target["contains"].casefold() in chunk["text"].casefold()
    )


def check_retrieval(case, chunks, evidence, debug=False):
    """Measure how many labeled evidence chunks reached each retrieval cutoff."""
    by_id = {chunk["id"]: chunk for chunk in chunks}
    ranks = {chunk["id"]: rank for rank, chunk in enumerate(evidence.values(), start=1)}
    expected = case["expected_evidence"]
    found_ranks = {}
    print("\nRetrieval")
    for target in expected:
        chunk_id = target["id"]
        chunk = by_id.get(chunk_id)
        rank = ranks.get(chunk_id)
        if chunk is None:
            status = "missing from extracted chunks"
        elif not matches_label(chunk, target):
            status = "extracted text or source metadata differs from the label"
        elif rank is None:
            status = f"outside the top {EVIDENCE_LIMIT}"
        else:
            found_ranks[chunk_id] = rank
            status = f"rank {rank}"
        print(f"  {chunk_id} | {status}")

    for cutoff in sorted({1, 5, EVIDENCE_LIMIT}):
        hits = sum(rank <= cutoff for rank in found_ranks.values())
        precision = f"Precision@{cutoff} = {hits}/{cutoff} ({hits / cutoff:.0%})"
        recall = f"Recall@{cutoff} = {hits}/{len(expected)} ({hits / len(expected):.0%})"
        print(f"  {precision} | {recall}")

    if debug:
        print("\nRanked candidates")
        expected_sources = {target["source"] for target in expected}
        for rank, chunk in enumerate(evidence.values(), start=1):
            status = "relevant" if chunk["id"] in found_ranks else "off target"
            if chunk["source"] not in expected_sources:
                status = "off target, different report"
            print(f"  {rank:>2}. {chunk['id']} | {status}")
            print(f"      {chunk['text'][:155]}")
    return len(found_ranks) == len(expected)


def check_citations(case, claims):
    """Check exact PDF locations and whether the cited chunks contain the labeled rule."""
    targets = {item["id"]: item for item in case["expected_evidence"]}
    expected = {(item["source"], item["pdf_page"]) for item in targets.values()}
    cited_chunks = [chunk for _, sources in claims for _, chunk in sources]
    cited = {(chunk["source"], chunk["page"]) for chunk in cited_chunks}
    supporting_pages = {
        (chunk["source"], chunk["page"])
        for chunk in cited_chunks
        if chunk["id"] in targets and matches_label(chunk, targets[chunk["id"]])
    }
    pages_match = cited == expected
    rule_found = expected <= supporting_pages
    print("\nCitations")
    print(f"  Exact PDF pages: {'PASS' if pages_match else 'FAIL'}")
    print(f"  Labeled evidence cited on each expected page: {'PASS' if rule_found else 'FAIL'}")
    for label, locations in (("Missing", expected - cited), ("Unexpected", cited - expected)):
        for source, page in sorted(locations, key=lambda location: (location[0], location[1] or 0)):
            print(f"  {label}: {source}, PDF page {page}")
    return pages_match and rule_found


def run_case(case, corpus, api_key, debug):
    print(f'\n[{case["id"]}] {case["question"]}')
    for source, pages in corpus.items():
        print(f'  {source}, PDF pages {", ".join(map(str, pages))}')
    chunks = make_chunks([
        document
        for source, pages in corpus.items()
        for document in load_documents(DOCS_DIR, source=source, pages=set(pages))
    ])
    evidence = retrieve_evidence(chunks, case["question"])
    retrieval_passed = check_retrieval(case, chunks, evidence, debug)
    if api_key is None:
        return retrieval_passed

    claims = []
    if evidence:
        payload = request_claims(case["question"], evidence, api_key)
        claims = validated_claims(payload, evidence)
    print("\nGroq answer")
    print_answer(claims, show_evidence=True)
    citations_passed = check_citations(case, claims)
    print("\nAnswer correctness (manual review)")
    print(f'  Reference: {case["reference_answer"]}')
    print("  Compare the answer with the reference and verify each claim against its cited evidence.")
    return retrieval_passed and citations_passed


def main():
    parser = argparse.ArgumentParser(description="Evaluate labeled questions on selected Infosys PDF pages.")
    parser.add_argument("--retrieve-only", action="store_true", help="Evaluate retrieval without calling Groq.")
    parser.add_argument("--case", help="Run one case by ID. Retrieval-only mode defaults to all cases.")
    parser.add_argument("--debug", action="store_true", help="Print ranked chunks and their relevance labels.")
    parser.add_argument("--source", help="Limit the selected case to one report. Requires --case.")
    args = parser.parse_args()
    if args.source and not args.case:
        parser.error("--source requires --case.")

    try:
        cases = json.loads(CASE_FILE.read_text(encoding="utf-8"))
        case_id = args.case or (None if args.retrieve_only else "currency-settlement")
        if case_id is not None:
            cases = [case for case in cases if case["id"] == case_id]
            if not cases:
                parser.error(f"Unknown evaluation case: {case_id}.")
        if args.source and args.source not in cases[0]["corpus"]:
            parser.error(f"The report {args.source} is outside this case's corpus.")

        api_key = None if args.retrieve_only else read_groq_api_key()
        if not args.retrieve_only and not api_key:
            raise ValueError("Set GROQ_API_KEY in env/.env or use --retrieve-only.")
        passed = []
        for case in cases:
            corpus = case["corpus"]
            if args.source:
                corpus = {args.source: corpus[args.source]}
            passed.append(run_case(case, corpus, api_key, args.debug))
        if args.retrieve_only:
            print("\nGeneration skipped (--retrieve-only).")
        return 0 if all(passed) else 1
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, PdfReadError) as error:
        raise SystemExit(f"Could not complete the evaluation: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
