"""
architecture.py — System Design & Data Flow Specification
==========================================================
Student: Samuel Owusu Asante | Roll: 10211100307 | CS4241

Exports constants consumed by the Streamlit architecture view:
  ARCHITECTURE_MERMAID   — Mermaid flowchart rendered in the UI
  ARCHITECTURE_DESCRIPTION — structured walkthrough per stage
  DOMAIN_JUSTIFICATION   — rationale for design choices
  DATA_FLOW_STEPS        — ordered stage list for the pipeline trace panel
"""

ARCHITECTURE_MERMAID = """
flowchart LR
    subgraph Ingestion
      A[CSV + PDF] --> B[Clean & Parse]
      B --> C[Chunking A / B]
      C --> D[EmbeddingPipeline]
      D --> E[(VectorIndex)]
    end

    subgraph Query Processing
      U([User Query]) --> MEM[ConversationMemory]
      MEM --> EXP[Query Expansion]
      EXP --> QEMB[Query Embedding]
    end

    subgraph Retrieval
      QEMB --> VS[Vector Search]
      E --> VS
      VS --> HYB[Hybrid Re-rank]
      HYB --> DOM[Domain Boost]
      DOM --> FBK[Feedback Boost]
      FBK --> TOPK[Top-K Selection]
    end

    subgraph Generation
      TOPK --> CTX[Context Assembly]
      CTX --> PT[Prompt Template]
      PT --> LLM[LLM / Fallback]
      LLM --> ANS([Response + Citations])
    end

    ANS --> LOG[Pipeline Logger]
    ANS --> VOTE[User Feedback]
    VOTE --> FBK

    style U fill:#0d9488,color:#fff,stroke:none
    style ANS fill:#f59e0b,color:#fff,stroke:none
    style LLM fill:#0f172a,color:#fff
    style HYB fill:#134e4a,color:#fff
    style DOM fill:#7c3aed,color:#fff
    style FBK fill:#059669,color:#fff
    style MEM fill:#dc2626,color:#fff
"""

ARCHITECTURE_DESCRIPTION = """
## GhanaLens — System Architecture

### High-Level Overview
GhanaLens is a dual-corpus Retrieval-Augmented Generation system. It combines
**Ghana Presidential Election Results (CSV, 1992–2020)** with the
**2025 Ghana Budget Statement & Economic Policy (PDF)** into a unified
knowledge base queried through natural language.

### Stage-by-Stage Walkthrough

| # | Stage | Module | What Happens |
|---|-------|--------|--------------|
| 1 | User Query | Streamlit UI | Free-text question enters the pipeline |
| 2 | Memory Injection | `ConversationMemory` | Prior turns with term overlap are prepended for coreference resolution |
| 3 | Query Expansion | `RAGPipeline.retrieve()` | Domain keywords are appended for recall (e.g. "revenue mobilisation" queries) |
| 4 | Embedding | `EmbeddingPipeline` | Bigram HashingVectorizer + L2 normalisation produces a dense query vector |
| 5 | Vector Search | `CustomVectorStore` | Brute-force cosine over all indexed chunks; returns a candidate pool (top_k x 4) |
| 6 | Hybrid Re-rank | `HybridRetriever` | Blends vector score (0.75) with TF-IDF keyword score (0.25) |
| 7 | Domain Boost | `HybridRetriever.rerank()` | +0.05 for source-topic alignment, +0.03 for year-match in metadata |
| 8 | Feedback Boost | `FeedbackLoop` | Applies persistent user-vote bonus to previously upvoted chunks |
| 9 | Context Assembly | `build_context()` | Top-K chunks are packed into a word-budget-limited context block with source tags |
| 10 | Prompt Template | `PROMPT_REGISTRY` | Selected variant (strict / base / CoT) is populated with query + context |
| 11 | LLM Generation | `generate_answer()` | OpenAI gpt-4o-mini (temp 0.1) or deterministic grounded fallback |
| 12 | Logging | `log_jsonl()` | Full pipeline trace is appended to `logs/pipeline_logs.jsonl` |
| 13 | Response | Streamlit UI | Answer with source citations is displayed alongside retrieval trace |
| 14 | Feedback | `FeedbackLoop` | Thumbs up/down persisted to `logs/feedback.jsonl`, updates score cache |
"""

DOMAIN_JUSTIFICATION = """
## Design Rationale for the Ghana Policy & Elections Domain

### 1. Heterogeneous Corpus
Electoral CSV data is short, factual, and structured; budget PDF text is dense
and cross-referential. RAG cleanly separates **knowledge storage** from
**reasoning**, eliminating the need for domain fine-tuning.

### 2. Numerical Precision
Election queries demand exact vote counts. The strict prompt template and
source-citation mandate prevent the LLM from hallucinating numbers. The
year-matching domain boost ensures the correct election cycle surfaces first.

### 3. Offline Embeddings, Low Cost
The HashingVectorizer embedding is deterministic and runs locally — no API
embedding costs. Only final-answer generation calls the OpenAI API, keeping
per-query cost minimal.

### 4. Adversarial Resilience
A relevance threshold in the failure-case demo and the prompt's explicit
abstention phrase ("I do not have enough evidence…") guard against confidently
wrong answers on out-of-domain queries.

### 5. Continuous Improvement via Feedback
The FeedbackLoop learns from user signals without retraining, progressively
surfacing the most useful chunks — critical in a domain where factual trust
is paramount.
"""

DATA_FLOW_STEPS: list[dict] = [
    {"step": 1,  "name": "Query Received",      "component": "Streamlit UI"},
    {"step": 2,  "name": "Memory Injection",     "component": "ConversationMemory"},
    {"step": 3,  "name": "Query Expansion",      "component": "RAGPipeline.retrieve()"},
    {"step": 4,  "name": "Embedding",            "component": "EmbeddingPipeline"},
    {"step": 5,  "name": "Vector Search",        "component": "CustomVectorStore"},
    {"step": 6,  "name": "Hybrid Re-rank",       "component": "HybridRetriever"},
    {"step": 7,  "name": "Domain + FB Boost",    "component": "HybridRetriever + FeedbackLoop"},
    {"step": 8,  "name": "Context Assembly",     "component": "build_context()"},
    {"step": 9,  "name": "Prompt Construction",  "component": "PROMPT_REGISTRY"},
    {"step": 10, "name": "LLM Generation",       "component": "generate_answer()"},
    {"step": 11, "name": "Logging",              "component": "log_jsonl()"},
    {"step": 12, "name": "Response + Citation",  "component": "Streamlit UI"},
]
