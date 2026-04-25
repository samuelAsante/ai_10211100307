"""
memory.py — Conversational Memory & User Feedback System
=========================================================
Student: Samuel Owusu Asante | Roll: 10211100307 | CS4241

Two innovation features live here:

ConversationMemory
    Retains up to N prior Q&A turns in-session.  Before each new query the
    memory module selects turns whose terms overlap with the incoming question,
    applies a recency decay (most recent = weight 1.0, each older turn
    multiplied by DECAY), and serialises them as a context prefix.  This
    enables the system to resolve pronouns and follow-ups ("what about NDC
    there?" -> uses the region/year from the prior turn) without an external
    conversation manager.

FeedbackLoop
    Every thumbs-up / thumbs-down is persisted to logs/feedback.jsonl and
    also accumulated in an in-memory score map (doc_id -> net vote total).
    At retrieval time, score_boost(doc_id) returns a small additive bonus
    derived from the net vote signal, normalised with a sigmoid-like cap
    so that extreme vote counts cannot override the base retrieval signal.
    This is a lightweight form of online relevance learning.
"""

import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.config import LOG_DIR
from src.utils import ensure_dirs

FEEDBACK_LOG = LOG_DIR / "feedback.jsonl"
MAX_MEMORY_TURNS = 4
DECAY = 0.85
BOOST_SCALE = 0.02


class ConversationMemory:
    """Short-term session memory for multi-turn context resolution."""

    def __init__(self, max_turns: int = MAX_MEMORY_TURNS):
        self.max_turns = max_turns
        self._turns: list[dict] = []

    def add_turn(self, query: str, response: str, doc_ids: list[str]) -> None:
        self._turns.append({"query": query, "response": response, "doc_ids": doc_ids})
        if len(self._turns) > self.max_turns:
            self._turns.pop(0)

    def get_memory_context(self, current_query: str) -> str:
        """
        Build a context prefix from prior turns that share terminology with
        the current query.  Returns empty string when nothing is relevant.
        """
        if not self._turns:
            return ""

        cur_terms = set(re.findall(r"\w+", current_query.lower()))
        cur_terms -= {"what", "the", "a", "is", "in", "of", "and", "for",
                      "did", "does", "how", "who", "which", "where", "when"}

        segments: list[str] = []
        n = len(self._turns)
        for i, turn in enumerate(reversed(self._turns)):
            weight = DECAY ** i
            turn_terms = set(re.findall(r"\w+", turn["query"].lower()))
            overlap = len(cur_terms & turn_terms)
            if overlap == 0:
                continue
            relevance = min(1.0, overlap / max(1, len(cur_terms)))
            eff = weight * relevance
            if eff < 0.1:
                continue
            segments.append(
                f"[memory:turn-{n - i}] relevance={eff:.2f}\n"
                f"Previous Q: {turn['query']}\n"
                f"Previous A: {turn['response'][:300]}{'...' if len(turn['response']) > 300 else ''}"
            )

        if not segments:
            return ""
        return "=== Conversation History (for context continuity) ===\n" + "\n\n".join(segments)

    def clear(self) -> None:
        self._turns.clear()

    @property
    def turn_count(self) -> int:
        return len(self._turns)


class FeedbackLoop:
    """
    Persistent vote collector that nudges retrieval scores over time.

    Votes are appended to the JSONL log and loaded on startup so scores
    survive across sessions.
    """

    def __init__(self):
        ensure_dirs(LOG_DIR)
        self._scores: dict[str, float] = defaultdict(float)
        self._load()

    def _load(self) -> None:
        if not FEEDBACK_LOG.exists():
            return
        with open(FEEDBACK_LOG, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    vote = rec.get("vote", 0)
                    for doc_id in rec.get("doc_ids", []):
                        self._scores[doc_id] += vote
                except (json.JSONDecodeError, KeyError):
                    continue

    def record_vote(self, query: str, doc_ids: list[str], vote: int, response: str) -> None:
        assert vote in (1, -1), "vote must be +1 or -1"
        record = {
            "ts": datetime.utcnow().isoformat(),
            "query": query,
            "doc_ids": doc_ids,
            "vote": vote,
            "response": response,
        }
        with open(FEEDBACK_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        for doc_id in doc_ids:
            self._scores[doc_id] += vote

    def score_boost(self, doc_id: str) -> float:
        raw = self._scores.get(doc_id, 0.0)
        normalised = raw / (1 + abs(raw))
        return float(normalised * BOOST_SCALE)

    def get_stats(self) -> dict:
        if not self._scores:
            return {"total_rated_docs": 0, "avg_score": 0.0, "top_docs": []}
        ranked = sorted(self._scores.items(), key=lambda x: x[1], reverse=True)
        return {
            "total_rated_docs": len(self._scores),
            "avg_score": round(sum(self._scores.values()) / len(self._scores), 3),
            "top_docs": [{"doc_id": d, "score": s} for d, s in ranked[:5]],
        }
