import argparse

from answer import print_answer, read_groq_api_key, request_claims, retrieve_report_evidence, validated_claims
from search import prepare_embeddings
from web_app import load_report_chunks

CASES = [
    {
        "question": "cybersecurity risk management",
        "evidence": {
            "infosys-ar-25.pdf:p126:c5": "multi-layered controls",
            "infosys-ar-25.pdf:p126:c6": "cyber resilience",
        },
        "reference": "Infosys reports layered controls and four strategy priorities: transparency and experience, continual improvement and compliance, cyber resilience, and cybersecurity culture.",
    },
    {
        "question": "In FY2024-25, what four areas does Infosys say its cybersecurity strategy focuses on?",
        "evidence": {"infosys-ar-25.pdf:p126:c6": "transparency and experience"},
        "reference": "The four areas are transparency and experience, continual improvement and compliance, cyber resilience, and a positive cybersecurity culture.",
    },
    {
        "question": "In FY2024-25, who oversees the Information Security Management System at Infosys?",
        "evidence": {"infosys-ar-25.pdf:p126:c6": "Information Security Council"},
        "reference": "The enterprise Information Security Council oversees the Information Security Management System.",
    },
    {
        "question": "In FY2024-25 consolidated statements, when do realized foreign currency gains or losses count toward net profit?",
        "evidence": {"infosys-ar-25.pdf:p323:c3": "the period in which the transaction is settled"},
        "reference": "Realized foreign-currency transaction gains or losses are included in net profit for the settlement period.",
    },
    {
        "question": "What is the cafeteria dessert menu for Infosys Bengaluru on July 7, 2029?",
        "evidence": {},
        "reference": "The annual reports provide no evidence for this question. The system should abstain.",
    },
]


def main():
    parser = argparse.ArgumentParser(description="Check retrieval and optional live Groq answers on both full reports.")
    parser.add_argument("--live", action="store_true", help="Also call Groq and check citations and abstention.")
    args = parser.parse_args()
    key = read_groq_api_key() if args.live else None
    if args.live and not key:
        parser.error("Add GROQ_API_KEY to env/.env to run the live checks.")

    print("Indexing both full Infosys reports…", flush=True)
    chunks = load_report_chunks()
    by_id = {chunk["id"]: chunk for chunk in chunks}
    pdf_pages = {(chunk["source"], chunk["page"]) for chunk in chunks}
    print(f"Searchable corpus: {len(pdf_pages)} PDF pages, {len(chunks)} chunks.")
    model, vectors = prepare_embeddings(chunks)
    passed = True
    for case in CASES:
        question, targets = case["question"], case["evidence"]
        print(f"\nQuestion: {question}")
        evidence = retrieve_report_evidence(chunks, question, model, vectors)
        ranks = {chunk["id"]: rank for rank, chunk in enumerate(evidence.values(), start=1)}
        found = 0
        for chunk_id, excerpt in targets.items():
            if excerpt.casefold() not in by_id.get(chunk_id, {}).get("text", "").casefold():
                print(f"  {chunk_id} | expected text missing from index")
            elif chunk_id not in ranks:
                print(f"  {chunk_id} | indexed, outside generation evidence")
            else:
                print(f"  {chunk_id} | evidence rank {ranks[chunk_id]}")
                found += 1
        if targets:
            print(f"  Labeled evidence recovered: {found}/{len(targets)}")
            passed = (found == len(targets)) and passed
        elif not args.live:
            print("  Run with --live to check whether Groq abstains.")

        if args.live:
            claims = validated_claims(request_claims(question, evidence, key), evidence) if evidence else []
            print_answer(claims, show_evidence=False)
            if targets:
                cited = {chunk["id"] for _, sources in claims for _, chunk in sources}
                citation_ok = bool(cited.intersection(targets))
                print(f"  Cited a labeled supporting passage: {'PASS' if citation_ok else 'FAIL'}")
                passed = citation_ok and passed
            else:
                print(f"  Abstention: {'PASS' if not claims else 'FAIL'}")
                passed = (not claims) and passed
            print(f"  Reference for manual answer review: {case['reference']}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
