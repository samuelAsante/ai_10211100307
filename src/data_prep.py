"""
data_prep.py — Data Engineering & Preparation
===============================================
Student: Samuel Owusu Asante | Roll: 10211100307 | CS4241

Handles:
  - CSV cleaning (column normalisation, type coercion, dedup)
  - PDF text extraction
  - Structured-to-text document conversion
  - Two chunking strategies with comparative quality analysis

Chunking Strategies
-------------------
Strategy A — "Focused" (450 words, 80-word overlap)
    Election CSV rows are short, self-contained facts. Grouping them into
    ~450-word blocks keeps a full region/year together without mixing
    unrelated data. This improves top-k precision for narrow fact-retrieval.

Strategy B — "Broad" (850 words, 150-word overlap)
    Budget PDF paragraphs are dense and cross-referential. Larger chunks
    preserve surrounding context, reducing the need for multi-hop retrieval
    on policy summarisation queries.

The pipeline defaults to Strategy A (precision-first for factual QA).
"""

import json
import re
import pandas as pd
from pypdf import PdfReader
from src.config import (
    CSV_PATH, PDF_PATH, OUTPUT_DIR,
    CLEANED_CSV, CHUNKS_A, CHUNKS_B, CHUNK_COMPARE,
)
from src.utils import ensure_dirs, write_jsonl

CHUNKING_RATIONALE = {
    "strategy_A": {
        "chunk_size_words": 450,
        "overlap_words": 80,
        "rationale": (
            "Tight chunks keep election region/year facts grouped together. "
            "Better precision for narrow fact-retrieval queries. "
            "Overlap prevents boundary-straddle loss."
        ),
        "best_for": "Narrow election fact queries (who won, vote count)",
    },
    "strategy_B": {
        "chunk_size_words": 850,
        "overlap_words": 150,
        "rationale": (
            "Larger chunks preserve cross-referential budget policy context. "
            "Reduces need for multi-hop retrieval on broad questions. "
            "Overlap maintains sentence-boundary coherence."
        ),
        "best_for": "Broad policy/budget summarisation queries",
    },
}


def clean_csv() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip().replace("\ufeff", "") for c in df.columns]
    df["New Region"] = (
        df["New Region"]
        .astype(str)
        .str.replace("?", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df["Votes"] = pd.to_numeric(df["Votes"], errors="coerce").fillna(0).astype(int)
    df["VotesPct"] = (
        df["Votes(%)"]
        .astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    df["VotesPct"] = pd.to_numeric(df["VotesPct"], errors="coerce").fillna(0.0)
    df = df.drop_duplicates()
    df = df.sort_values(
        ["Year", "New Region", "Votes"], ascending=[False, True, False]
    ).reset_index(drop=True)
    df.to_csv(CLEANED_CSV, index=False)
    return df


def pdf_to_text() -> list[dict]:
    reader = PdfReader(str(PDF_PATH))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def csv_to_docs(df: pd.DataFrame) -> list[dict]:
    docs = []
    grouped = df.groupby(["Year", "New Region"], dropna=False)
    for (year, region), g in grouped:
        lines = [f"Election results for {region} in {int(year)}:"]
        total_votes = g["Votes"].sum()
        for _, row in g.sort_values("Votes", ascending=False).iterrows():
            lines.append(
                f"- {row['Candidate']} ({row['Party']}): "
                f"{int(row['Votes'])} votes ({row['VotesPct']:.2f}%)"
            )
        lines.append(f"Total recorded votes in this table: {int(total_votes)}")
        docs.append({
            "source": "csv",
            "doc_id": f"csv_{int(year)}_{region.replace(' ', '_').lower()}",
            "text": "\n".join(lines),
            "metadata": {"year": int(year), "region": str(region)},
        })
    return docs


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    i = 0
    while i < len(words):
        piece = words[i: i + chunk_size]
        chunks.append(" ".join(piece))
        if i + chunk_size >= len(words):
            break
        i += max(1, chunk_size - overlap)
    return chunks


def build_chunks(docs: list[dict], strategy_name: str, chunk_size: int, overlap: int) -> list[dict]:
    out = []
    for d in docs:
        chunks = chunk_text(d["text"], chunk_size=chunk_size, overlap=overlap)
        for idx, ch in enumerate(chunks):
            out.append({
                "id": f"{d['doc_id']}_ch_{idx}",
                "text": ch,
                "metadata": {
                    **d["metadata"],
                    "source": d["source"],
                    "strategy": strategy_name,
                },
            })
    return out


def evaluate_chunking_quality(chunks_a: list[dict], chunks_b: list[dict]) -> dict:
    keywords = [
        "fiscal", "deficit", "revenue", "Nana Akufo Addo",
        "John Dramani Mahama", "votes", "NDC", "NPP", "budget", "region",
    ]

    def score(chunks: list[dict]) -> dict:
        lengths = [len(c["text"].split()) for c in chunks]
        all_text = " ".join(c["text"] for c in chunks).lower()
        coverage = sum(1 for k in keywords if k.lower() in all_text) / len(keywords)
        per_chunk = []
        for c in chunks:
            txt = c["text"].lower()
            per_chunk.append(sum(1 for k in keywords if k.lower() in txt) / len(keywords))
        precision = sum(per_chunk) / max(1, len(per_chunk))
        all_words = all_text.split()
        density = len(set(all_words)) / max(1, len(all_words))
        return {
            "num_chunks": len(chunks),
            "avg_chunk_words": round(sum(lengths) / max(1, len(lengths)), 1),
            "keyword_coverage": round(coverage, 4),
            "precision_proxy": round(precision, 4),
            "density_score": round(density, 4),
        }

    return {
        "strategy_a": score(chunks_a),
        "strategy_b": score(chunks_b),
        "justification": CHUNKING_RATIONALE,
        "recommendation": (
            "Use Strategy A (focused) for fact-lookup queries. "
            "Use Strategy B (broad) for policy summaries. "
            "Pipeline defaults to Strategy A."
        ),
    }


def main():
    ensure_dirs(OUTPUT_DIR)
    df = clean_csv()
    csv_docs = csv_to_docs(df)

    pdf_pages = pdf_to_text()
    pdf_docs = [
        {
            "source": "pdf",
            "doc_id": f"pdf_page_{p['page']}",
            "text": p["text"],
            "metadata": {"page": p["page"]},
        }
        for p in pdf_pages
    ]

    docs = csv_docs + pdf_docs
    chunks_a = build_chunks(docs, "A_small_precise", chunk_size=450, overlap=80)
    chunks_b = build_chunks(docs, "B_large_context", chunk_size=850, overlap=150)
    write_jsonl(CHUNKS_A, chunks_a)
    write_jsonl(CHUNKS_B, chunks_b)

    compare = evaluate_chunking_quality(chunks_a, chunks_b)
    with open(CHUNK_COMPARE, "w", encoding="utf-8") as f:
        json.dump(compare, f, indent=2, ensure_ascii=False)

    print("=== Data Preparation Complete ===")
    print(f"Strategy A chunks : {len(chunks_a)}")
    print(f"Strategy B chunks : {len(chunks_b)}")
    print(f"Chunking analysis : {CHUNK_COMPARE}")


if __name__ == "__main__":
    main()
