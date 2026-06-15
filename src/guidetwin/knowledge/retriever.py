"""Module 2: retrieval over the guideline text (the RAG layer).

The retriever indexes the free-text body of every guideline rule and, given a
query built from the patient state, returns the most relevant passages. Those
passages become the citations attached to a recommendation, which is the "grounded
in a source" half of retrieval-augmented generation.

Two matching modes share one interface, in the same spirit as OncoTimeline's
harmonizer:

  * Embedding mode (Sentence-BERT, all-MiniLM-L6-v2): cosine similarity between
    the query and each rule's text. Handles paraphrase and loose wording.

  * Lexical mode (fallback): a transparent token-overlap score (a small TF-style
    weighting). Needs no model download, so CI and the offline demo always work.

The score that surfaced each passage is preserved, so a reader can see how
strongly the retrieval justified the citation. This is deliberately a small, clear
RAG implementation rather than a vector-database integration: the point is to show
the mechanism (embed the corpus, embed the query, rank by similarity, keep the
provenance), which is exactly the retrieval step the project is about.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from ..config import Settings, get_settings
from ..schema import Citation, GuidelineRule, PatientState

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def state_to_query(state: PatientState) -> str:
    """Build a retrieval query string from the structured patient state.

    We stitch together the facts a guideline would key on (condition, stage, the
    measurement names, the active flags, the problem list) into one short query.
    Keeping it to the structured facts keeps the retrieval focused rather than
    drowning in the full note.
    """
    parts: List[str] = []
    if state.condition:
        parts.append(state.condition)
    if state.stage:
        parts.append(f"stage {state.stage}")
    parts.extend(state.problems)
    parts.extend(m.replace("_", " ") for m in state.measurements)
    parts.extend(f.replace("_", " ") for f, on in state.flags.items() if on)
    if not parts:
        parts.append(state.source_text or "")
    return " ".join(parts)


class GuidelineRetriever:
    """Ranks guideline rules by relevance to a query. Embeddings with a fallback."""

    def __init__(
        self,
        rules: List[GuidelineRule],
        settings: Settings | None = None,
        use_embeddings: bool = True,
    ):
        self.settings = settings or get_settings()
        self.rules = rules
        self._model = None
        self._rule_embeddings = None  # numpy array aligned with self.rules
        self._df = self._document_frequencies()  # for the lexical fallback
        if use_embeddings:
            self._try_load_model()

    # -- model loading (best effort) -----------------------------------
    def _try_load_model(self) -> None:
        """Load Sentence-BERT if available; otherwise stay in lexical mode."""
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.settings.embedding_model)
            corpus = [self._rule_document(r) for r in self.rules]
            self._rule_embeddings = self._model.encode(
                corpus, convert_to_numpy=True, normalize_embeddings=True
            )
            print(f"[retriever] using embeddings: {self.settings.embedding_model}")
        except Exception as exc:  # noqa: BLE001 - any failure -> lexical fallback
            print(f"[retriever] embeddings unavailable ({exc}); using lexical matching.")
            self._model = None

    @property
    def mode(self) -> str:
        return "embedding" if self._model is not None else "lexical"

    # -- corpus helpers -------------------------------------------------
    @staticmethod
    def _rule_document(rule: GuidelineRule) -> str:
        """The text we index for a rule: its title, topic, and body."""
        return f"{rule.title}. {rule.condition_topic}. {rule.text}"

    def _document_frequencies(self) -> Dict[str, int]:
        df: Counter = Counter()
        for rule in self.rules:
            for tok in set(_tokenize(self._rule_document(rule))):
                df[tok] += 1
        return dict(df)

    # -- retrieval ------------------------------------------------------
    def retrieve(
        self, query: str, top_k: Optional[int] = None, min_score: Optional[float] = None
    ) -> List[Citation]:
        """Return the top_k guideline passages most relevant to the query."""
        top_k = top_k or self.settings.retrieval_top_k
        min_score = self.settings.retrieval_min_score if min_score is None else min_score

        scored = self._score_all(query)
        scored.sort(key=lambda kv: kv[1], reverse=True)

        citations: List[Citation] = []
        for rule, score in scored[:top_k]:
            if score < min_score:
                continue
            citations.append(
                Citation(
                    rule_id=rule.rule_id,
                    title=rule.title,
                    source=rule.source,
                    section=rule.section,
                    score=round(float(score), 4),
                    snippet=_first_sentence(rule.text),
                )
            )
        return citations

    def score_for_rule(self, query: str, rule_id: str) -> float:
        """The retrieval score the query gives one specific rule (0 if unknown)."""
        for rule, score in self._score_all(query):
            if rule.rule_id == rule_id:
                return float(score)
        return 0.0

    def _score_all(self, query: str) -> List[Tuple[GuidelineRule, float]]:
        if self._model is not None:
            return self._score_embedding(query)
        return self._score_lexical(query)

    def _score_embedding(self, query: str) -> List[Tuple[GuidelineRule, float]]:
        import numpy as np

        vec = self._model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        sims = self._rule_embeddings @ vec  # cosine (vectors are normalized)
        return [(rule, float(sims[i])) for i, rule in enumerate(self.rules)]

    def _score_lexical(self, query: str) -> List[Tuple[GuidelineRule, float]]:
        """A small TF-IDF-ish cosine over token counts. Transparent and offline."""
        n_docs = max(len(self.rules), 1)
        q_tokens = _tokenize(query)
        q_vec = self._tfidf_vector(Counter(q_tokens), n_docs)
        results: List[Tuple[GuidelineRule, float]] = []
        for rule in self.rules:
            d_tokens = _tokenize(self._rule_document(rule))
            d_vec = self._tfidf_vector(Counter(d_tokens), n_docs)
            results.append((rule, _cosine(q_vec, d_vec)))
        return results

    def _tfidf_vector(self, counts: Counter, n_docs: int) -> Dict[str, float]:
        vec: Dict[str, float] = {}
        for tok, tf in counts.items():
            df = self._df.get(tok, 0) + 1  # +1 so unseen query tokens still count
            idf = math.log((n_docs + 1) / df) + 1.0
            vec[tok] = (1.0 + math.log(tf)) * idf
        return vec


def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _first_sentence(text: str) -> str:
    text = text.strip()
    m = re.search(r"(.+?[.!?])(\s|$)", text)
    return m.group(1).strip() if m else text[:160]
