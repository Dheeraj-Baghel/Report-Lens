import argparse
import json
from math import ceil
from statistics import mean
from time import perf_counter

from answer import EVIDENCE_LIMIT, retrieve_report_evidence
from chunk import make_chunks
from evaluate import CASE_FILE, matches_label
from ingest import DOCS_DIR, load_documents
from search import (
    HYBRID_CANDIDATES, hybrid_search, keyword_search,
    load_embedding_model, prepare_embeddings, vector_search,
)


def measure(methods, expected, cutoff, repeats, samples):
    rankings = {}
    for name, retrieve in methods.items():
        retrieve()  # Warm the retrieval path before timing it.
        for _ in range(repeats):
            start = perf_counter()
            ranked_ids = retrieve()[:cutoff]
            elapsed_ms = (perf_counter() - start) * 1000
            hits = len(expected.intersection(ranked_ids))
            samples[name].append((hits / cutoff, hits / len(expected), elapsed_ms))
        rankings[name] = ranked_ids
    return rankings


def ids(results):
    return [chunk["id"] for _, chunk in results]


def run_labeled(model, repeats):
    samples = {name: [] for name in ("Keyword", "Vector", "Hybrid")}
    cases = json.loads(CASE_FILE.read_text(encoding="utf-8"))
    indices = {}
    setup_seconds = 0.0
    for case in cases:
        corpus = tuple((source, tuple(pages)) for source, pages in case["corpus"].items())
        if corpus not in indices:
            start = perf_counter()
            chunks = make_chunks([
                page for source, pages in corpus
                for page in load_documents(DOCS_DIR, source=source, pages=set(pages))
            ])
            _, vectors = prepare_embeddings(chunks, model=model)
            indices[corpus] = chunks, vectors
            setup_seconds += perf_counter() - start
        chunks, vectors = indices[corpus]
        question = case["question"]
        by_id = {chunk["id"]: chunk for chunk in chunks}
        expected = {target["id"] for target in case["expected_evidence"]}
        for target in case["expected_evidence"]:
            chunk = by_id.get(target["id"])
            if chunk is None or not matches_label(chunk, target):
                raise ValueError(f'Evidence label no longer matches {target["id"]}. Review extraction and chunking.')

        def keyword():
            return keyword_search(chunks, question, limit=HYBRID_CANDIDATES)

        def vector():
            return vector_search(chunks, question, model, vectors, limit=HYBRID_CANDIDATES)

        methods = {
            "Keyword": lambda: ids(keyword()),
            "Vector": lambda: ids(vector()),
            "Hybrid": lambda: ids(hybrid_search(keyword(), vector())),
        }
        measure(methods, expected, 5, repeats, samples)
    print(f"Selected-page indexing and embeddings: {setup_seconds:.2f} s across {len(indices)} corpora.")
    print_results(samples, len(cases), repeats, cutoff=5, show_precision=True)


def run_web(model, repeats):
    from evaluate_web import CASES
    from web_app import load_report_chunks

    start = perf_counter()
    chunks = load_report_chunks()
    print(f"Full-report text indexing: {perf_counter() - start:.2f} s for {len(chunks)} chunks.")
    start = perf_counter()
    _, vectors = prepare_embeddings(chunks, model=model)
    print(f"Full-report embedding setup: {perf_counter() - start:.2f} s.")
    by_id = {chunk["id"]: chunk for chunk in chunks}
    samples = {name: [] for name in ("Keyword", "Vector", "Web hybrid")}
    cases = [case for case in CASES if case["evidence"]]
    for case in cases:
        question = case["question"]
        for chunk_id, excerpt in case["evidence"].items():
            if excerpt.casefold() not in by_id.get(chunk_id, {}).get("text", "").casefold():
                raise ValueError(f"Evidence label no longer matches {chunk_id}. Review extraction and chunking.")
        def retrieve():
            return [chunk["id"] for chunk in retrieve_report_evidence(chunks, question, model, vectors).values()]

        methods = {
            "Keyword": lambda: ids(keyword_search(chunks, question, limit=EVIDENCE_LIMIT)),
            "Vector": lambda: ids(vector_search(chunks, question, model, vectors, limit=EVIDENCE_LIMIT)),
            "Web hybrid": retrieve,
        }
        expected = set(case["evidence"])
        measure(methods, expected, EVIDENCE_LIMIT, repeats, samples)
    print_results(samples, len(cases), repeats, cutoff=EVIDENCE_LIMIT, show_precision=False)


def print_results(samples, cases, repeats, *, cutoff, show_precision):
    print(f"{cases} questions x {repeats} timed runs per method. Retrieval only.")
    for name, results in samples.items():
        precision, recall, times = zip(*results)
        p95 = sorted(times)[ceil(0.95 * len(times)) - 1]
        precision_label = f"Precision@{cutoff} {mean(precision):.1%} | " if show_precision else ""
        print(f"{name}: {precision_label}Recall@{cutoff} {mean(recall):.1%} | p95 {p95:.2f} ms")
    if not show_precision:
        print("Full-report recall uses known labeled passages. Precision needs additional relevance judgments.")


def main():
    parser = argparse.ArgumentParser(description="Benchmark retrieval quality and warmed query latency.")
    parser.add_argument("--web", action="store_true", help="Compare keyword and web reranking on both full reports.")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per question after one warmup.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")

    start = perf_counter()
    model = load_embedding_model()
    print(f"Embedding model setup: {perf_counter() - start:.2f} s.")
    if args.web:
        run_web(model, args.repeats)
    else:
        run_labeled(model, args.repeats)


if __name__ == "__main__":
    main()
