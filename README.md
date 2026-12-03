# Report Lens

Report Lens is a local retrieval-augmented generation (RAG) web app for the Infosys FY2023–24 and FY2024–25 annual reports. Ask a question, inspect the claim-level citations, and open the original PDF at the cited page.

**Stack** · Python, FastAPI, pypdf, FastEmbed with BGE Small, NumPy, and GroqCloud.

[Run locally](#run-locally) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Interview demo](#interview-demo)

## Run locally

The project was tested on Windows with Python 3.14. Run these commands in PowerShell from the project root.

```powershell
python --version
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path docs, env | Out-Null
```

1. If the PDFs are missing, download the full reports with their default covers and save them under the names below. The demo and evaluation use the physical PDF page numbers from these editions.

   | Official report | Local file |
   |---|---|
   | [Infosys Integrated Annual Report FY2023–24](https://www.infosys.com/investors/reports-filings/annual-report/annual-reports/ar-2023-24.html) | `docs/infosys-ar-24.pdf` |
   | [Infosys Integrated Annual Report FY2024–25 (PDF)](https://www.infosys.com/investors/reports-filings/annual-report/annual/documents/infosys-ar-25.pdf) | `docs/infosys-ar-25.pdf` |

2. Set `GROQ_API_KEY` in `env/.env` using `GROQ_API_KEY=your_key_here`. Git ignores this file. An existing environment variable takes precedence.
3. Start the server.

   ```powershell
   & .\.venv\Scripts\python.exe -m uvicorn web_app:app --host 127.0.0.1 --port 8000
   ```

4. Wait for Uvicorn's **Application startup complete** message, then open [Report Lens](http://127.0.0.1:8000/).

FastEmbed caches the model files on first use. Each server start extracts the PDFs and builds the in-memory passage vectors. One measured build took about 6 minutes to extract and chunk the reports and 37½ minutes to embed 6,141 chunks on the test machine. Start the server ahead of a live demo and keep that process running.

## Architecture

```mermaid
flowchart LR
    PDFs[Two annual report PDFs] --> Parse[Extract page text and report metadata]
    Parse --> Chunks[Page-bounded chunks]
    Chunks --> Index[BGE Small passage vectors]
    Browser[Browser question] --> API[FastAPI]
    API --> Keyword[Filtered keyword search]
    API --> Vector[Filtered vector search]
    Chunks --> Keyword
    Index --> Vector
    Keyword --> Fusion[Reciprocal rank fusion and channel leaders]
    Vector --> Fusion
    Fusion --> Evidence[Up to 10 passages with evidence IDs]
    Evidence --> Groq[GroqCloud structured claims]
    Groq --> Cite[Resolve evidence IDs to PDF links]
    Cite --> Browser
```

- **Extraction and chunking.** [ingest.py](ingest.py) extracts page text and tracks fiscal year, statement scope, and available section metadata. [chunk.py](chunk.py) groups short paragraphs and splits longer text into windows of up to 70 words with 10 words of overlap. A chunk stays within one PDF page so each citation can point to a specific page.
- **Independent retrieval.** [search.py](search.py) scores exact words and phrases, with a bonus for distinctive terms. BGE Small embeds the passages at startup and embeds each question at query time. Vector search uses cosine similarity to surface related wording. Both channels rank eligible passages under the fiscal-year and statement-scope filters.
- **Fusion and context.** [answer.py](answer.py) fuses each channel's top 40 results. It prioritizes the first three fused hits and the top hit from each channel, deduplicates the anchors, and uses nearby chunks from the same page for context. A multi-year question gives each requested year a turn in the evidence list.
- **Generation and citations.** GroqCloud's `openai/gpt-oss-20b` receives the question and up to ten passages. It returns structured claims with evidence IDs or an empty answer when evidence is insufficient. [web_app.py](web_app.py) maps validated IDs to links such as `/sources/infosys-ar-25.pdf#page=323`. The saved evaluation traces let a reviewer check whether the cited text supports each claim.

## Evaluation

The corpus contains two reports and 6,141 chunks. The [development set](eval/dev_questions.json) has 12 questions used during iteration. The [second set](eval/holdout_questions.json) has 12 separate questions with paraphrases, tables, and unanswerable prompts. Its first run was on unseen questions. The results below are reruns of the same frozen questions.

### Latest comparison

The baseline used independent keyword and vector retrieval with fused ranking. The current version gives each channel's best hit priority when filling the final evidence.

| Metric | Development before → after | Second set before → after |
|---|---:|---:|
| Labeled PDF pages reaching Groq | 12/12 → 12/12 | 5/8 → 5/8 |
| Strict end-to-end passes | 12/12 → 12/12 | 8/12 → 8/12 |
| Passes accepting alternate supporting pages | 12/12 → 12/12 | 9/12 → 10/12 |
| Warmed retrieval p95 | 638 → 653 ms | 411 → 436 ms |
| Live request p95, including retries | 48.85 → 48.76 s | 49.44 → 52.55 s |

Labeled page recall counts pages whose expected passages reached Groq. Strict grading requires a complete answer supported by the requested source, or abstention for an unanswerable question. The alternate-page score credits a different page that supports the same facts. The warmed p95 uses 60 timings per method per set on the same local index, with five timed repeats per question after warmup. Live p95 uses 12 requests per set in separate runs and includes GroqCloud's rate-limit waits.

The fusion change recovered a correctly sourced trade-receivables answer from a financial note on FY2023–24 PDF page 302. The requested balance-sheet page remained outside the evidence, so strict grading still marked that case as a miss. The small p95 increases and unchanged labeled recall are part of the measured trade-off.

[Development responses](eval/development_run_fusion_channels.json) · [Second-set responses](eval/holdout_run_fusion_channels.json) · [Paired retrieval timings](eval/fusion_channels_retrieval_comparison.json)

### Reproduce the checks

```powershell
# Run each labeled set through the FastAPI answer route and GroqCloud.
& .\.venv\Scripts\python.exe -m evaluate_dev --output eval/dev_run_local.json
& .\.venv\Scripts\python.exe -m evaluate_dev --cases eval/holdout_questions.json --output eval/holdout_run_local.json

# Compare keyword, vector, and hybrid retrieval on four full-report checks.
& .\.venv\Scripts\python.exe -m benchmark --web --repeats 5
```

Each command builds its own index. Choose unused output filenames for live runs. The evaluator records the question ID, labeled evidence coverage, retrieved text, claims, citations, and timings. Review claims and citations against the answer key to score the live responses. Precision requires relevance judgments for the retrieved passages and is unscored in the full-report comparison.

## Interview demo

**Show a working citation.** Ask, “In FY2024-25 consolidated statements, when do realized foreign currency gains or losses count toward net profit?” The answer is **in the period in which the transaction is settled**. Click [PDF page 323](http://127.0.0.1:8000/sources/infosys-ar-25.pdf#page=323) and point to the sentence about transaction settlement.

**Explain a failure.** Ask, “Exactly how many employees took part in the initial DanskeGPT pilot, before the later rollout described in the FY2023-24 report?” The recorded answer says about 3,000 employees and cites [PDF page 4](http://127.0.0.1:8000/sources/infosys-ar-24.pdf#page=4). On that page, about 3,000 users refers to the later rollout. The initial pilot headcount is undisclosed. Open `danske-pilot-participants` in the [second-set trace](eval/holdout_run_fusion_channels.json) and show `E1`. Retrieval found the right passage. Generation assigned the number to the wrong event.

**Close with the trade-off.** “Giving keyword and vector search each a guaranteed top hit recovered one valid answer from an alternate page. Strict passes stayed flat and warmed retrieval p95 rose slightly. I measure retrieval, answer correctness, and citation support separately so I can tell which part needs work.”

## Scope

This version uses a fixed library of two text-based reports and an in-memory index. PDF extraction can flatten column order, detach table headers, and lose relationships between cells. A valid page link establishes where a claim came from, and its factual support still needs to be checked.

<details>
<summary>Learning notes from the first milestone</summary>

The original exercise loaded two fictional text reports. The current ingestion script also discovers PDFs and prints page previews. Run the index-free ingestion preview with `python ingest.py` after installing the dependencies above.

1. `DOCS_DIR` points to the `docs/` folder next to the script.
2. `folder.glob("*.txt")` finds text files in that folder.
3. `read_text()` turns a file into a Python string.
4. The dictionary keeps a source filename together with its text. Each chunk inherits the source so an answer can cite it.
5. `main()` prints what was loaded so you can verify the input to the pipeline.

**Exercise.** Copy one report into a new `.txt` file inside `docs/`. Change its first line and rerun the script. Then change the preview code so it shows the first 80 characters of the document using Python slicing.

</details>
