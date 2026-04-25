## Architecture Overview

### Data Flow

```
User Query -> ConversationMemory -> Query Expansion -> Embedding
  -> Vector Search -> Hybrid Re-rank -> Domain Boost -> Feedback Boost
  -> Context Assembly -> Prompt Template -> LLM -> Response + Citations
```

### Components

| Module | Role |
|--------|------|
| `src/data_prep.py` | CSV cleaning, PDF extraction, chunking strategies A/B, quality comparison |
| `src/embedding.py` | HashingVectorizer bigrams + L2 normalisation for offline dense embeddings |
| `src/retrieval.py` | In-memory numpy vector store + hybrid TF-IDF/vector re-ranker with domain boosts |
| `src/prompting.py` | Three prompt templates (base, strict, CoT) + word-budget context builder |
| `src/llm.py` | OpenAI API wrapper with deterministic regex fallback when no key is set |
| `src/pipeline.py` | End-to-end orchestrator with per-stage timing and JSONL logging |
| `src/memory.py` | Session-scoped conversation memory + persistent feedback loop |
| `src/evaluation.py` | Automated benchmark, adversarial testing, prompt comparison |
| `src/architecture.py` | Mermaid diagram + textual design docs for the UI |
| `app.py` | Streamlit interface with chat, sidebar settings, pipeline trace, vote charts |

### Why This Design Fits the Domain

1. **Dual-source corpus** — tabular election data + long-form budget text are handled
   cleanly by the chunk-and-embed approach without domain fine-tuning.
2. **Numerical precision** — the strict prompt and source citation mandate prevent
   hallucinated vote counts or monetary figures.
3. **Hybrid retrieval** — blending vector + keyword scores recovers exact-match
   precision that hashing embeddings alone may miss.
4. **Adversarial resilience** — a relevance threshold and explicit abstention phrase
   guard against confidently wrong answers on out-of-domain queries.
