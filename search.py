import argparse
import re
from collections import Counter, OrderedDict
from math import log
from threading import Lock

from pypdf.errors import PdfReadError

from chunk import make_chunks
from ingest import DOCS_DIR, load_documents, split_fiscal_years

STOP_WORDS = set("a an and are about by for from how in is of on the to was were what which".split())
STATEMENT_SCOPES = {"standalone", "consolidated"}
STATEMENT_REQUEST = re.compile(
    r"\b(standalone|consolidated) (?:"
    r"(?:financial )?statements?|(?:foreign currency |accounting )?polic(?:y|ies)|transactions and translations)\b"
)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RESULT_LIMIT = 5
HYBRID_CANDIDATES = 20
RRF_OFFSET = 60


def requested_statement_scopes(query_words):
    """Treat explicit statement and policy references as filters."""
    if STATEMENT_SCOPES.issubset(query_words):
        return set()
    return set(STATEMENT_REQUEST.findall(" ".join(query_words)))


def matches_filters(chunk, scopes, years):
    return (len(scopes) != 1 or chunk.get("statement_scope") in scopes) and (
        not years or chunk.get("fiscal_year") in years
    )


def keyword_search(chunks, query, limit=RESULT_LIMIT, *, weight_distinctive=False):
    """Rank shared words and phrases, optionally favoring words seen in fewer chunks."""
    years, query_without_years = split_fiscal_years(query)
    query_words = re.findall(r"\w+", query.casefold())
    scopes = requested_statement_scopes(query_words)
    scope_terms = STATEMENT_SCOPES if STATEMENT_SCOPES.issubset(query_words) else scopes
    terms = set(query_words) - STOP_WORDS - scope_terms
    query_pairs = {
        (first, second)
        for first, second in zip(query_words, query_words[1:])
        if first in terms or second in terms
    }
    distinctive_terms = (
        terms.intersection(re.findall(r"\w+", query_without_years.casefold()))
        if weight_distinctive else set()
    )
    frequencies = Counter()
    eligible_count = 0
    candidates = []

    for chunk in chunks:
        if not matches_filters(chunk, scopes, years):
            continue
        eligible_count += 1
        words = re.findall(r"\w+", chunk["text"].casefold())
        matches = terms.intersection(words)
        if matches:
            pairs = set(zip(words, words[1:]))
            distinctive_matches = matches & distinctive_terms
            frequencies.update(distinctive_matches)
            candidates.append((len(matches) + 2 * len(query_pairs & pairs), distinctive_matches, chunk))

    rarity_bonus = {
        term: log((eligible_count + 1) / (frequency + 1))
        for term, frequency in frequencies.items()
    }
    results = [
        (score + sum(rarity_bonus[term] for term in sorted(matches)), chunk)
        for score, matches, chunk in candidates
    ]

    results.sort(key=lambda result: result[0], reverse=True)
    return results[:limit]


def normalize_vectors(vectors):
    import numpy as np

    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)


def load_embedding_model():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBEDDING_MODEL, threads=4)


def prepare_embeddings(chunks, model=None):
    import numpy as np

    print(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...", flush=True)
    if model is None:
        model = load_embedding_model()
    texts = [chunk["text"] for chunk in chunks]
    vectors = np.stack(list(model.passage_embed(texts, batch_size=32)))
    return model, normalize_vectors(vectors)


class PassageEmbeddingCache:
    """Reuse vectors for identical passage text within one embedding model instance."""

    def __init__(self, model, capacity=8192):
        if capacity < 1:
            raise ValueError("Embedding cache capacity must be positive.")
        self.model = model
        self.capacity = capacity
        self._entries = OrderedDict()
        self._lock = Lock()

    def vectors_for(self, chunks):
        import numpy as np

        texts = [chunk["text"] for chunk in chunks]
        with self._lock:
            missing = {chunk["text"]: chunk for chunk in chunks if chunk["text"] not in self._entries}
            if missing:
                _, vectors = prepare_embeddings(list(missing.values()), model=self.model)
                self._entries.update((text, vector.copy()) for text, vector in zip(missing, vectors))

            result = np.stack([self._entries[text] for text in texts])
            for text in texts:
                self._entries.move_to_end(text)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
        return result


def vector_search(chunks, query, model, vectors, limit=RESULT_LIMIT):
    """Rank passages by cosine similarity to the embedded query."""
    years, search_text = split_fiscal_years(query)
    query_words = re.findall(r"\w+", search_text.casefold())
    if not query_words or not chunks:
        return []

    scopes = requested_statement_scopes(query_words)
    embedding_query = search_text if len(scopes) == 1 else query
    query_vector = normalize_vectors(next(model.query_embed(embedding_query)))
    scores = vectors @ query_vector
    results = [
        (float(score), chunk)
        for score, chunk in zip(scores, chunks)
        if matches_filters(chunk, scopes, years)
    ]
    results.sort(key=lambda result: result[0], reverse=True)
    return results[:limit]


def hybrid_search(keyword_results, vector_results, limit=RESULT_LIMIT):
    """Combine ranked lists by summing rank contributions for each chunk ID."""
    scores = {}
    chunks_by_id = {}
    for results in (keyword_results, vector_results):
        for rank, (_, chunk) in enumerate(results, start=1):
            chunk_id = chunk["id"]
            chunks_by_id[chunk_id] = chunk
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (RRF_OFFSET + rank)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return [(scores[chunk_id], chunks_by_id[chunk_id]) for chunk_id in ranked_ids[:limit]]


def print_results(results, *, score_label="score", score_format=""):
    if not results:
        print("No chunks matched the query.")
        return

    for score, chunk in results:
        scope = chunk.get("statement_scope")
        scope_label = f" | {scope}" if scope else ""
        print(f'{chunk["id"]}{scope_label} | {score_label} {score:{score_format}}')
        print(chunk["text"])
        print()


def main():
    parser = argparse.ArgumentParser(description="Search Report Lens passages by keyword, vector, or hybrid ranking.")
    parser.add_argument("query", nargs="?", help="Search words. Omit to ask multiple queries.")
    parser.add_argument("--source", help="Load just one filename from the docs folder.")
    parser.add_argument(
        "--mode", choices=("keyword", "vector", "hybrid", "compare"), default="keyword",
        help="Choose a search method or display all three rankings side by side.",
    )
    args = parser.parse_args()

    print("Loading and chunking documents...", flush=True)
    try:
        chunks = make_chunks(load_documents(DOCS_DIR, source=args.source))
    except (OSError, UnicodeError, PdfReadError, ValueError) as error:
        raise SystemExit(f"Could not load passages: {error}") from error

    model, vectors = None, None
    if chunks and args.mode != "keyword":
        try:
            model, vectors = prepare_embeddings(chunks)
        except ImportError as error:
            raise SystemExit(
                "Install the vector dependencies with python -m pip install -r requirements.txt."
            ) from error
        except (OSError, RuntimeError, ValueError) as error:
            raise SystemExit(f"Could not prepare embeddings: {error}") from error
    print(f"Ready to search {len(chunks)} chunks.")

    def show_query(query):
        if args.mode == "keyword":
            print_results(keyword_search(chunks, query))
            return
        if args.mode == "vector":
            print_results(vector_search(chunks, query, model, vectors), score_label="cosine", score_format=".3f")
            return

        keyword_results = keyword_search(chunks, query, limit=HYBRID_CANDIDATES)
        vector_results = vector_search(chunks, query, model, vectors, limit=HYBRID_CANDIDATES)
        if args.mode == "compare":
            print("Keyword results")
            print_results(keyword_results[:RESULT_LIMIT])
            print("Vector results")
            print_results(vector_results[:RESULT_LIMIT], score_label="cosine", score_format=".3f")
            print("Hybrid results")
        print_results(hybrid_search(keyword_results, vector_results), score_label="RRF", score_format=".5f")

    if args.query is not None:
        show_query(args.query)
        return

    print("Enter a query or press Enter on a blank line to quit.")
    try:
        while query := input("Search> ").strip():
            show_query(query)
    except EOFError:
        pass


if __name__ == "__main__":
    main()
