"""
Deterministic citation verification, groundedness checking, and abstention.

Validates structured JSON citations or inline [Source N] markers against
retrieved results and user/tenant-accessible documents before returning
answers to callers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Callable, Dict, List, Optional, Set

ABSTENTION_MESSAGE = (
    "I don't have enough verified evidence in your accessible documents to answer this question."
)

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "with",
}


def _meaningful_tokens(text: str) -> Set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _claim_support_score(answer: str, chunk_text: str) -> float:
    ans_tokens = _meaningful_tokens(answer)
    ctx_tokens = _meaningful_tokens(chunk_text)
    if not ans_tokens or not ctx_tokens:
        return 0.0
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)


@dataclass
class StructuredCitation:
    """Validated or rejected citation reference."""

    document_id: Optional[str] = None
    source_file: Optional[str] = None
    page_number: Optional[int] = None
    chunk_id: Optional[str] = None
    source_index: Optional[int] = None
    valid: bool = False
    support_score: float = 0.0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CitationVerificationReport:
    """Outcome of deterministic citation and groundedness validation."""

    final_answer: str
    is_valid: bool
    insufficient_evidence: bool
    groundedness_score: float
    verified_citations: List[StructuredCitation] = field(default_factory=list)
    invalid_citations: List[StructuredCitation] = field(default_factory=list)
    corrected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "insufficient_evidence": self.insufficient_evidence,
            "groundedness_score": round(self.groundedness_score, 4),
            "verified_citations": [c.to_dict() for c in self.verified_citations],
            "invalid_citations": [c.to_dict() for c in self.invalid_citations],
            "corrected": self.corrected,
        }


class CitationVerifier:
    """Validates generated answers and citations against retrieved chunks & tenant scope."""

    _SOURCE_TAG_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)
    _ABSTENTION_PHRASES = (
        "don't have enough information",
        "do not have enough information",
        "don't have any relevant documents",
        "insufficient evidence",
        "not mentioned in the provided context",
        "cannot answer based on the provided context",
    )

    def __init__(self, min_support_overlap: float = 0.08):
        self.min_support_overlap = min_support_overlap

    @staticmethod
    def _parse_structured_output(raw_output: str) -> Optional[Dict[str, Any]]:
        text = (raw_output or "").strip()
        if not text:
            return None
        # Strip markdown fences if present
        fenced = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, re.IGNORECASE)
        if fenced:
            text = fenced.group(1).strip()
        if not (text.startswith("{") and text.endswith("}")):
            return None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "answer" in parsed:
                return parsed
        except ValueError:
            return None
        return None

    @staticmethod
    def _belongs_to_scope(meta: Dict[str, Any], filter_metadata: Optional[Dict[str, Any]]) -> bool:
        if not filter_metadata:
            return True
        return all(meta.get(k) == v for k, v in filter_metadata.items())

    def _validate_one(
        self,
        raw_cit: Dict[str, Any],
        answer_text: str,
        retrieved_docs: List[Any],
        filter_metadata: Optional[Dict[str, Any]],
    ) -> StructuredCitation:
        doc_id = raw_cit.get("document_id")
        source_file = raw_cit.get("source_file")
        page_num = raw_cit.get("page_number")
        chunk_id = raw_cit.get("chunk_id")
        src_idx = raw_cit.get("source_index")

        matched_doc = None
        if src_idx is not None:
            if 1 <= int(src_idx) <= len(retrieved_docs):
                matched_doc = retrieved_docs[int(src_idx) - 1]
            else:
                return StructuredCitation(
                    source_index=int(src_idx),
                    valid=False,
                    reason=f"Source index {src_idx} out of range (1..{len(retrieved_docs)})",
                )
        else:
            for doc in retrieved_docs:
                meta = getattr(doc, "metadata", {}) or {}
                if chunk_id and getattr(doc, "id", None) == chunk_id:
                    matched_doc = doc
                    break
                if doc_id and meta.get("document_id") == doc_id:
                    if page_num is None or meta.get("page_number") == page_num:
                        matched_doc = doc
                        break
                elif source_file and meta.get("source_file") == source_file:
                    if page_num is None or meta.get("page_number") == page_num:
                        matched_doc = doc
                        break

        if matched_doc is None:
            return StructuredCitation(
                document_id=doc_id,
                source_file=source_file,
                page_number=page_num,
                chunk_id=chunk_id,
                valid=False,
                reason="Referenced document, page, or chunk does not exist in retrieved evidence",
            )

        meta = getattr(matched_doc, "metadata", {}) or {}
        if not self._belongs_to_scope(meta, filter_metadata):
            return StructuredCitation(
                document_id=meta.get("document_id") or doc_id,
                source_file=meta.get("source_file") or source_file,
                page_number=meta.get("page_number"),
                chunk_id=getattr(matched_doc, "id", chunk_id),
                valid=False,
                reason="Cited chunk is outside the user's accessible tenant scope",
            )

        if page_num is not None and meta.get("page_number") != page_num:
            return StructuredCitation(
                document_id=meta.get("document_id") or doc_id,
                source_file=meta.get("source_file") or source_file,
                page_number=page_num,
                chunk_id=getattr(matched_doc, "id", chunk_id),
                valid=False,
                reason=f"Page {page_num} does not match chunk page {meta.get('page_number')}",
            )

        if doc_id and meta.get("document_id") and meta.get("document_id") != doc_id:
            return StructuredCitation(
                document_id=doc_id,
                source_file=meta.get("source_file") or source_file,
                page_number=meta.get("page_number"),
                chunk_id=getattr(matched_doc, "id", chunk_id),
                valid=False,
                reason=f"Document ID {doc_id} does not match chunk document {meta.get('document_id')}",
            )

        chunk_text = getattr(matched_doc, "text", "") or ""
        support = _claim_support_score(answer_text, chunk_text)
        if support < self.min_support_overlap:
            return StructuredCitation(
                document_id=meta.get("document_id") or doc_id,
                source_file=meta.get("source_file") or source_file,
                page_number=meta.get("page_number"),
                chunk_id=getattr(matched_doc, "id", chunk_id),
                source_index=src_idx,
                valid=False,
                support_score=support,
                reason="Cited chunk does not lexically support the generated claim",
            )

        return StructuredCitation(
            document_id=meta.get("document_id") or doc_id,
            source_file=meta.get("source_file") or source_file,
            page_number=meta.get("page_number"),
            chunk_id=getattr(matched_doc, "id", chunk_id),
            source_index=src_idx,
            valid=True,
            support_score=support,
            reason="verified",
        )

    def verify(
        self,
        raw_output: str,
        retrieved_results: List[Any],
        filter_metadata: Optional[Dict[str, Any]] = None,
        correction_fn: Optional[Callable[[str], str]] = None,
    ) -> CitationVerificationReport:
        """Validate citations and groundedness, correcting or abstaining if invalid."""
        retrieved_docs = [getattr(r, "document", r) for r in (retrieved_results or [])]
        structured = self._parse_structured_output(raw_output)

        if structured is not None:
            answer_text = str(structured.get("answer") or "").strip()
            explicit_insufficient = bool(structured.get("insufficient_evidence", False))
            raw_citations = structured.get("citations") or []
        else:
            answer_text = (raw_output or "").strip()
            lower_ans = answer_text.lower()
            explicit_insufficient = any(p in lower_ans for p in self._ABSTENTION_PHRASES)
            tag_indices = [int(m) for m in self._SOURCE_TAG_RE.findall(answer_text)]
            raw_citations = [{"source_index": idx} for idx in dict.fromkeys(tag_indices)]

        if explicit_insufficient or not retrieved_docs:
            return CitationVerificationReport(
                final_answer=answer_text or ABSTENTION_MESSAGE,
                is_valid=True if explicit_insufficient else False,
                insufficient_evidence=True,
                groundedness_score=0.0,
                verified_citations=[],
                invalid_citations=[],
            )

        verified: List[StructuredCitation] = []
        invalid: List[StructuredCitation] = []
        for raw_cit in raw_citations:
            if not isinstance(raw_cit, dict):
                continue
            checked = self._validate_one(raw_cit, answer_text, retrieved_docs, filter_metadata)
            if checked.valid:
                verified.append(checked)
            else:
                invalid.append(checked)

        # If invalid citations were emitted and a correction callback exists, retry once
        if invalid and not verified and correction_fn is not None:
            revised = correction_fn(
                "Some cited sources were invalid or unsupported: "
                + "; ".join(c.reason for c in invalid)
                + ". Revise your answer using ONLY valid retrieved sources or state insufficient evidence."
            )
            retried = self.verify(
                revised,
                retrieved_results,
                filter_metadata=filter_metadata,
                correction_fn=None,
            )
            retried.corrected = True
            return retried

        # If model explicitly fabricated citations and none are valid -> refuse/abstain
        if invalid and not verified:
            return CitationVerificationReport(
                final_answer=ABSTENTION_MESSAGE,
                is_valid=False,
                insufficient_evidence=True,
                groundedness_score=0.0,
                verified_citations=[],
                invalid_citations=invalid,
            )

        # Groundedness across retrieved docs if model emitted plain prose without explicit tags
        if verified:
            groundedness = sum(c.support_score for c in verified) / len(verified)
        else:
            groundedness = max(
                (_claim_support_score(answer_text, getattr(d, "text", "")) for d in retrieved_docs),
                default=0.0,
            )
            # Attach implicit verified references for matching retrieved docs in scope
            for idx, doc in enumerate(retrieved_docs, 1):
                meta = getattr(doc, "metadata", {}) or {}
                if not self._belongs_to_scope(meta, filter_metadata):
                    continue
                score = _claim_support_score(answer_text, getattr(doc, "text", ""))
                if score >= self.min_support_overlap:
                    verified.append(
                        StructuredCitation(
                            document_id=meta.get("document_id"),
                            source_file=meta.get("source_file"),
                            page_number=meta.get("page_number"),
                            chunk_id=getattr(doc, "id", None),
                            source_index=idx,
                            valid=True,
                            support_score=score,
                            reason="implicit_support",
                        )
                    )

        return CitationVerificationReport(
            final_answer=answer_text,
            is_valid=len(invalid) == 0,
            insufficient_evidence=False,
            groundedness_score=groundedness,
            verified_citations=verified,
            invalid_citations=invalid,
        )
