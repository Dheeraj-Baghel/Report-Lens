import re

from pypdf.errors import PdfReadError

from ingest import DOCS_DIR, load_documents

MAX_WORDS = 70
OVERLAP_WORDS = 10


def make_chunks(documents, max_words=MAX_WORDS, overlap=OVERLAP_WORDS):
    """Split each paragraph into word windows and retain its source location."""
    if max_words < 1 or not 0 <= overlap < max_words:
        raise ValueError("Use a positive chunk size and an overlap smaller than it.")

    chunks = []
    for document in documents:
        source = document["source"]
        page = document["page"]
        location = f"{source}:p{page}" if page is not None else source
        chunk_number = 0

        for paragraph in re.split(r"\n(?:[^\S\n]*\n)+", document["text"]):
            words = paragraph.split()
            start = 0
            while start < len(words):
                end = min(start + max_words, len(words))
                chunk_number += 1
                chunks.append(
                    {
                        "id": f"{location}:c{chunk_number}",
                        "source": source,
                        "page": page,
                        "statement_scope": document.get("statement_scope"),
                        "fiscal_year": document.get("fiscal_year"),
                        "report_section": document.get("report_section"),
                        "text": " ".join(words[start:end]),
                    }
                )
                if end == len(words):
                    break
                start = end - overlap

    return chunks


def main():
    try:
        chunks = make_chunks(load_documents(DOCS_DIR))
    except (OSError, UnicodeError, PdfReadError, ValueError) as error:
        raise SystemExit(f"Could not build chunks: {error}") from error

    for chunk in chunks:
        print(f'{chunk["id"]} | {len(chunk["text"].split())} words')
        print(chunk["text"])
        print()

    pdf_count = sum(chunk["page"] is not None for chunk in chunks)
    print(f"Created {len(chunks)} chunks ({pdf_count} PDF chunks).")


if __name__ == "__main__":
    main()
