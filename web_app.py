import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from answer import read_groq_api_key, request_claims, retrieve_report_evidence, validated_claims
from chunk import make_chunks
from ingest import DOCS_DIR, load_documents
from search import prepare_embeddings

WEB_DIR = Path(__file__).resolve().parent / "web"
REPORTS = ("infosys-ar-24.pdf", "infosys-ar-25.pdf")
logger = logging.getLogger(__name__)


def load_report_chunks():
    documents = []
    for source in REPORTS:
        pages = load_documents(DOCS_DIR, source=source)
        if not pages:
            raise RuntimeError(f"Could not load readable pages from {source}.")
        documents.extend(pages)
    return make_chunks(documents)


@asynccontextmanager
async def lifespan(app):
    chunks = load_report_chunks()
    model, vectors = prepare_embeddings(chunks)
    app.state.chunks = chunks
    app.state.model = model
    app.state.vectors = vectors
    yield


app = FastAPI(title="Report Lens", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/", include_in_schema=False)
def question_page():
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/sources/{filename}")
def source_pdf(filename: str):
    if filename not in REPORTS:
        raise HTTPException(status_code=404, detail="Report not found.")
    path = DOCS_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(path, media_type="application/pdf", filename=filename, content_disposition_type="inline")


@app.post("/api/answer")
def answer_question(body: Question, request: Request):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Enter a question first.")

    try:
        key = read_groq_api_key()
        if not key:
            raise HTTPException(status_code=503, detail="Add GROQ_API_KEY to env/.env to generate an answer.")
        state = request.app.state
        evidence = retrieve_report_evidence(state.chunks, question, state.model, state.vectors)
        claims = validated_claims(request_claims(question, evidence, key), evidence) if evidence else []
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as error:
        logger.warning("Could not generate an answer: %s", error)
        raise HTTPException(status_code=502, detail="Report Lens couldn’t generate an answer. Try again.") from error

    answer = []
    for text, sources in claims:
        citations = {}
        for _, chunk in sources:
            source, page = chunk["source"], chunk["page"]
            path = request.url_for("source_pdf", filename=source).path
            citations[source, page] = {
                "source": source,
                "page": page,
                "scope": chunk["statement_scope"],
                "url": f"{path}#page={page}",
            }
        answer.append({"text": text, "citations": list(citations.values())})
    return {"claims": answer}
