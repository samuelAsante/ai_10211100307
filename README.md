# GhanaLens — AI Research Assistant for Ghana Elections & Budget

**Student Name:** Samuel Owusu Asante
**Roll Number:** 10211100307
**Course:** CS4241 — Introduction to Artificial Intelligence

A complete Retrieval-Augmented Generation (RAG) system for querying
Ghana's electoral history (1992–2020) and the 2025 Budget Statement.

## Features

- Custom embedding pipeline (HashingVectorizer + L2 norm) — no API dependency
- Hybrid retrieval: vector similarity + TF-IDF keyword scoring + domain-aware boosts
- Three prompt strategies: base, strict (production default), chain-of-thought
- Conversational memory with recency-weighted turn injection
- Persistent user feedback loop for retrieval quality learning
- Adversarial evaluation and RAG vs pure-LLM baseline comparison
- Streamlit UI with dark/light mode, vote charts, and full pipeline tracing

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Build the Knowledge Base

```bash
python -m src.data_prep
python -m src.build_index
```

## Run Offline Evaluation

```bash
python -m src.evaluation
```

## Launch the App

```bash
streamlit run app.py
```

## Project Structure

```
app.py                  Streamlit UI
src/
  config.py             Centralised paths
  data_prep.py          CSV cleaning, PDF extraction, chunking
  embedding.py          Custom embedding pipeline
  retrieval.py          Vector store + hybrid retriever
  prompting.py          Prompt templates + context builder
  llm.py                OpenAI wrapper + grounded fallback
  pipeline.py           End-to-end RAG orchestrator
  memory.py             Conversation memory + feedback loop
  evaluation.py         Offline experiment runner
  architecture.py       Mermaid diagram + design docs
  build_index.py        Index builder
docs/
  architecture.md       Architecture overview
  rubric_report.md      Full rubric report (Parts A–G)
  manual_experiment_logs.md   Human experiment notes
  video_walkthrough_script.md  Walkthrough script
outputs/                Generated artefacts (chunks, index, eval results)
logs/                   Pipeline logs + user feedback
```
