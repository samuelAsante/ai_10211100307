"""
prompting.py — Prompt Templates & Context Window Management
============================================================
Student: Samuel Owusu Asante | Roll: 10211100307 | CS4241

Defines three prompt strategies with increasing levels of grounding constraint:

BASE_PROMPT
    Minimal instruction set. The model is told to use retrieved context and
    cite sources, but no explicit rules prevent hallucination.

STRICT_PROMPT (production default)
    Five numbered rules enforce: context-only answers, no invented figures,
    conflict disclosure, a deterministic abstention phrase, and mandatory
    source tags.  The fixed abstention string enables automated hallucination
    detection in the evaluation pipeline.

CHAIN_OF_THOUGHT_PROMPT
    Extends the strict template with a reasoning scaffold.  The model must
    articulate which evidence blocks it relies on *before* committing to a
    final answer.  This reduces numerical hallucination on aggregation
    queries (e.g. "total votes across all regions in 2020").

Context Window Management
--------------------------
build_context() packs retrieved chunks into a word-budget-limited string.
Higher-ranked chunks are included in full; the lowest-ranked chunk is
truncated (minimum 80 words) or dropped entirely if insufficient budget
remains.  Each block carries a [source_tag] score header for citation
traceability.
"""

BASE_PROMPT = """\
You are GhanaLens, an AI research assistant specialising in Ghana's elections and fiscal policy.
Answer using ONLY the provided context. If the answer is not in the context, say exactly:
"I do not have enough evidence in the retrieved sources."
Cite source hints like [csv:region/year] or [pdf:page-N] after each claim.

User Query:
{query}

Retrieved Context:
{context}

Answer:"""


STRICT_PROMPT = """\
You are GhanaLens, a factual research assistant for Ghana's elections and budget data.

Rules (follow without exception):
1. Base every claim ONLY on the evidence provided below — never use prior knowledge.
2. Never invent, estimate, or round vote counts or monetary figures.
3. When two evidence blocks conflict, state both values and cite both sources.
4. If the evidence does not contain the answer, output exactly:
   "I do not have enough evidence in the retrieved sources."
5. Append a source tag to every factual claim: [csv:region/year] or [pdf:page-N].

Question: {query}

Evidence:
{context}

Provide a concise, evidence-grounded answer with source tags:"""


CHAIN_OF_THOUGHT_PROMPT = """\
You are GhanaLens, a precise research assistant for Ghana's elections and fiscal policy.

Instructions:
1. Read the retrieved evidence carefully.
2. Reason step-by-step before writing your final answer.
3. Identify which evidence blocks are most relevant and explain why.
4. Use ONLY the retrieved evidence — never prior knowledge.
5. If the evidence is insufficient, say exactly:
   "I do not have enough evidence in the retrieved sources."
6. Tag every factual claim with [csv:region/year] or [pdf:page-N].

Question: {query}

Retrieved Evidence:
{context}

Step-by-step reasoning:
(Analyse the evidence before answering)

Final Answer:"""


PROMPT_REGISTRY: dict[str, str] = {
    "base": BASE_PROMPT,
    "strict": STRICT_PROMPT,
    "chain_of_thought": CHAIN_OF_THOUGHT_PROMPT,
}

PROMPT_DESCRIPTIONS: dict[str, str] = {
    "base": "Minimal grounded prompt — cite sources, no explicit hallucination rules.",
    "strict": "Production prompt — numbered rules, conflict disclosure, forced abstention.",
    "chain_of_thought": "CoT prompt — step-by-step reasoning scaffold before final answer.",
}


def build_context(retrieved_docs: list[dict], max_words: int = 1200) -> str:
    """
    Assemble the context string injected into prompts.

    Chunks are ordered by descending retrieval score.  A running word budget
    prevents exceeding the model's effective context window.  If the next
    chunk would overflow, it is truncated to the remaining allowance — but
    only when at least 80 words remain, to avoid feeding meaningless fragments.
    """
    chosen: list[tuple[dict, str]] = []
    used = 0

    for d in retrieved_docs:
        words = d["doc"]["text"].split()
        if used + len(words) > max_words:
            remaining = max_words - used
            if remaining >= 80:
                chosen.append((d, " ".join(words[:remaining])))
                used += remaining
            break
        chosen.append((d, d["doc"]["text"]))
        used += len(words)

    blocks = []
    for item, text in chosen:
        md = item["doc"]["metadata"]
        src = md.get("source")
        tag = f"pdf:page-{md.get('page')}" if src == "pdf" else f"csv:{md.get('region')}/{md.get('year')}"
        blocks.append(f"[{tag}] score={item['score']:.4f}\n{text}")

    return "\n\n".join(blocks)
