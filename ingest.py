import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

DOCS_DIR = Path(__file__).resolve().parent / "docs"
FISCAL_YEAR = re.compile(
    r"\b(?:FY\s*)?(20\d{2})\s*[-–—]\s*(20\d{2}|\d{2})\b|\bFY\s*(20\d{2}|\d{2})\b",
    re.IGNORECASE,
)


def split_fiscal_years(text):
    """Return the fiscal year-end numbers and the remaining text."""
    years = set()

    def remove_fiscal_year(match):
        start, end, single_year = match.groups()
        if single_year:
            years.add(int(single_year) + (2000 if len(single_year) == 2 else 0))
        else:
            end_year = int(start) + 1
            if int(end) != (end_year if len(end) == 4 else end_year % 100):
                return match.group()
            years.add(end_year)
        return " "

    remaining = FISCAL_YEAR.sub(remove_fiscal_year, text)
    return years, remaining.strip()


def report_fiscal_year(title_text):
    title = " ".join(line for line in title_text.splitlines() if "annual report" in line.casefold())
    years, _ = split_fiscal_years(title)
    return next(iter(years)) if len(years) == 1 else None


def iter_bookmarks(bookmarks):
    for bookmark in bookmarks:
        if isinstance(bookmark, list):
            yield from iter_bookmarks(bookmark)
        else:
            yield bookmark


def statement_boundaries(reader, bookmarks):
    """Map financial-statement and AGM bookmarks to one-based page numbers."""
    boundaries = {}
    for bookmark in iter_bookmarks(bookmarks):
        title = bookmark.title.casefold().strip()
        if title in ("standalone financial statements", "consolidated financial statements"):
            scope = title.split()[0]
        elif "annual general meeting" in title and "notice" in title:
            scope = None
        else:
            continue

        index = reader.get_destination_page_number(bookmark)
        if index is not None:
            boundaries[index + 1] = scope
    return boundaries


def load_documents(folder, source=None, pages=None):
    """Load one record per text file or non-empty PDF page."""
    documents = []

    paths = sorted(folder.glob("*.txt")) + sorted(folder.glob("*.pdf"))
    for path in paths:
        if source is not None and path.name.casefold() != source.casefold():
            continue
        if path.suffix.casefold() == ".txt":
            if pages is not None:
                continue
            text = path.read_text(encoding="utf-8-sig").strip()
            if text:
                documents.append({
                    "source": path.name,
                    "page": None,
                    "text": text,
                    "fiscal_year": report_fiscal_year(text.splitlines()[0]),
                })
            continue

        with path.open("rb") as file:
            reader = PdfReader(file)
            page_count = len(reader.pages)
            if pages is not None and any(not 1 <= page <= page_count for page in pages):
                raise ValueError(f"A requested page is outside {path.name}.")
            cover = reader.pages[0].extract_text().strip() if page_count else ""
            fiscal_year = report_fiscal_year(cover)
            bookmarks = reader.outline
            boundaries = statement_boundaries(reader, bookmarks)
            highlights = set()
            for bookmark in iter_bookmarks(bookmarks):
                if bookmark.title.casefold().strip() == "business highlights":
                    index = reader.get_destination_page_number(bookmark)
                    if index is not None:
                        highlights.add(index + 1)
            scope = None
            for page_number, page in enumerate(reader.pages, start=1):
                scope = boundaries.get(page_number, scope)
                if pages is not None and page_number not in pages:
                    continue
                text = cover if page_number == 1 else page.extract_text().strip()
                if text:
                    documents.append(
                        {
                            "source": path.name,
                            "page": page_number,
                            "text": text,
                            "statement_scope": scope,
                            "fiscal_year": fiscal_year,
                            "report_section": "business highlights" if page_number in highlights else None,
                        }
                    )

    return documents


def main():
    try:
        documents = load_documents(DOCS_DIR)
    except (OSError, UnicodeError, PdfReadError) as error:
        raise SystemExit(f"Could not read the documents: {error}") from error

    if not documents:
        print("Add a non-empty UTF-8 .txt or text-based .pdf file to the docs folder.")
        return

    for document in documents:
        preview = document["text"].splitlines()[0]
        location = document["source"]
        if document["page"] is not None:
            location += f' | PDF page {document["page"]}'
        print(f'{location} | {len(document["text"])} characters')
        print(f"  Preview: {preview}")

    print(f"Loaded {len(documents)} text files and PDF pages in total.")


if __name__ == "__main__":
    main()
