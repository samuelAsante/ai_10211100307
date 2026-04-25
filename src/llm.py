"""
llm.py — Language Model Interface & Grounded Fallback
======================================================
Student: Samuel Owusu Asante | Roll: 10211100307 | CS4241

Provides generate_answer() which tries OpenAI first, then falls back to
a deterministic regex-based generator that extracts structured answers
directly from retrieved context.  Also provides generate_without_retrieval()
for the RAG-vs-LLM baseline experiment.
"""

import os
import re
from dotenv import load_dotenv

load_dotenv()


def _grounded_fallback(query, context):
    """
    Deterministic answer generator that parses retrieved context blocks
    using regex patterns to produce structured, citation-backed responses.
    Used when no OpenAI API key is configured.
    """
    if not context.strip():
        return "I do not have enough evidence in the retrieved sources."

    blocks = []
    for raw in context.split("\n\n"):
        raw = raw.strip()
        if not raw:
            continue
        m = re.match(r"^\[(?P<tag>[^\]]+)\]\s+score=.*?\n(?P<body>.*)$", raw, flags=re.DOTALL)
        if m:
            blocks.append({"tag": m.group("tag"), "body": m.group("body").strip()})

    if not blocks:
        return "I do not have enough evidence in the retrieved sources."

    query_l = query.lower()
    query_terms = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 3]
    year_match = re.search(r"\b(19|20)\d{2}\b", query)
    target_year = int(year_match.group(0)) if year_match else None

    if (
        target_year is not None
        and "election" in query_l
        and ("results" in query_l or "result" in query_l)
    ):
        totals = {}
        tags_used = []
        matched = 0
        for b in blocks:
            tag_m = re.match(r"^csv:(.*)/(\d{4})$", b["tag"])
            if not tag_m:
                continue
            if int(tag_m.group(2)) != target_year:
                continue
            matched += 1
            if b["tag"] not in tags_used:
                tags_used.append(b["tag"])
            for name, party, votes in re.findall(
                r"-\s*([^(]+)\(([^)]+)\):\s*([0-9,]+)\s*votes", b["body"]
            ):
                key = (name.strip(), party.strip())
                try:
                    totals[key] = totals.get(key, 0) + int(votes.replace(",", ""))
                except ValueError:
                    pass
        if matched >= 2 and len(totals) >= 2:
            ranked = sorted(totals.items(), key=lambda x: x[1], reverse=True)
            lines = [f"{n} ({p}): {v:,} votes" for (n, p), v in ranked[:3]]
            return (
                f"For {target_year}, across retrieved regions, the leading totals are: "
                + "; ".join(lines)
                + f". Sources: {', '.join(f'[{t}]' for t in tags_used[:5])}"
            )

    if any(t in query_l for t in ["won", "winner", "more votes", "highest votes"]):
        best, best_score = None, -1
        for b in blocks:
            sc = sum(1 for t in query_terms if t in b["body"].lower() or t in b["tag"].lower())
            if sc > best_score:
                best_score, best = sc, b
        if best:
            parsed = []
            for name, party, votes in re.findall(
                r"-\s*([^(]+)\(([^)]+)\):\s*([0-9,]+)\s*votes", best["body"]
            ):
                try:
                    parsed.append((name.strip(), party.strip(), int(votes.replace(",", ""))))
                except ValueError:
                    pass
            if len(parsed) >= 2:
                parsed.sort(key=lambda x: x[2], reverse=True)
                top, second = parsed[0], parsed[1]
                return (
                    f"{top[0]} ({top[1]}) recorded the highest votes ({top[2]:,}), "
                    f"ahead of {second[0]} ({second[1]}) with {second[2]:,}. "
                    f"Sources: [{best['tag']}]"
                )

    if "revenue mobilization" in query_l or "revenue mobilisation" in query_l:
        for b in blocks:
            body = re.sub(r"\s+", " ", b["body"])
            match = re.search(
                r"(Government is proposing some revenue measures[^.]*\.)|"
                r"([^.]*improve domestic revenue mobili[sz]ation[^.]*\.)|"
                r"([^.]*commitment to revenue mobili[sz]ation[^.]*\.)",
                body, flags=re.IGNORECASE,
            )
            if match:
                snippet = next((g for g in match.groups() if g), "").strip()
                snippet = re.sub(r"\s+", " ", snippet)[:220].rstrip(" ,;:")
                if snippet:
                    if not snippet.endswith("."):
                        snippet += "."
                    return f"{snippet} Sources: [{b['tag']}]"

    scored = []
    for b in blocks:
        normalised = b["body"].replace("\n", " ").replace(" - ", ". ").replace(";", ". ")
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalised) if s.strip()]
        for sent in sentences[:12]:
            sc = sum(1 for t in query_terms if t in sent.lower())
            if sc == 0 or "table of contents" in sent.lower():
                continue
            if any(x in sent.lower() for x in ["table ", "figure ", "appendix "]):
                sc -= 1
            if "mobilization" in query_l or "mobilisation" in query_l:
                if "mobilization" in sent.lower() or "mobilisation" in sent.lower():
                    sc += 2
                if "revenue measures" in sent.lower():
                    sc += 2
            if sc > 0:
                scored.append((sc, sent, b["tag"]))

    if not scored:
        return "I do not have enough evidence in the retrieved sources."

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen, tags_used, seen = [], [], set()
    for _, sent, tag in scored:
        compact = re.sub(r"\s+", " ", sent).strip()[:180].rstrip(" ,;:")
        key = compact.lower()
        if len(compact) < 30 or key in seen:
            continue
        seen.add(key)
        chosen.append(compact)
        if tag not in tags_used:
            tags_used.append(tag)
        if len(chosen) == 2:
            break

    if not chosen:
        return "I do not have enough evidence in the retrieved sources."

    answer = " ".join(s if s.endswith((".", "!", "?")) else f"{s}." for s in chosen)
    return f"{answer} Sources: {', '.join(f'[{t}]' for t in tags_used[:3])}"


def generate_without_retrieval(query):
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return "I do not have enough evidence in the retrieved sources."

    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Answer the user question directly."},
            {"role": "user", "content": query},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content


def generate_answer(prompt, query, context):
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return _grounded_fallback(query, context)

    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a cautious, evidence-grounded research assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    return resp.choices[0].message.content
