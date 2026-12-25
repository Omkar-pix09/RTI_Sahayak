"""Answer standalone questions about the RTI Act, 2005 - grounded ONLY in
retrieved corpus text, never the model's own general knowledge.

This is a genuinely different question from agent.drafter's grounding
design: drafting a letter doesn't need the Act's text to resemble the
citizen's grievance (the Act covers almost any topic procedurally, see
agent/drafter.py's module docstring), but *answering a question about the
Act* does need the Act's own text to actually contain something relevant -
if nothing retrieves, there is genuinely nothing to answer from. A
retrieval-distance guard on the question itself is therefore the right
tool here, not the wrong one it was for drafting.
"""
import re
import sys
from dataclasses import dataclass, field

from llm.client import LLMError, generate, parse_json_object
from rag.retriever import RetrievedChunk, retrieve

# Matches an inline citation marker like "[2]" that the model places directly
# in its own answer text (see answer_question's prompt).
_MARKER_RE = re.compile(r"\[(\d+)\]")

ANSWER_TOP_K = 10
ANSWER_MAX_TOKENS = 900

_LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi (Devanagari script)",
    "mr": "Marathi (Devanagari script)",
}

LEGAL_DISCLAIMER = {
    "en": "General information only — not legal advice. Verify against the official RTI Act, 2005.",
    "hi": "यह केवल सामान्य जानकारी है — कानूनी सलाह नहीं। आधिकारिक आरटीआई अधिनियम, 2005 से पुष्टि करें।",
    "mr": "ही केवळ सामान्य माहिती आहे — कायदेशीर सल्ला नाही. अधिकृत माहितीचा अधिकार अधिनियम, 2005 मधून पडताळणी करा.",
}


@dataclass
class QAResult:
    # "ok" | "insufficient_grounding" | "error"
    status: str
    answer: str = ""
    citations: list[dict] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    disclaimer: str = ""
    error_message: str = ""
    error_code: str = ""


def _format_history(history: list[dict] | None) -> str:
    if not history:
        return ""
    lines = []
    for msg in history[-4:]:
        role = "Citizen" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content[:500]}")
    if not lines:
        return ""
    return "Recent conversation context (for understanding follow-up questions only; do NOT cite previous replies as law):\n" + "\n".join(lines) + "\n\n"


def answer_question(
    question: str,
    language: str = "en",
    history: list[dict] | None = None,
) -> QAResult:
    lang = language if language in _LANGUAGE_NAMES else "en"
    disclaimer = LEGAL_DISCLAIMER[lang]

    chunks = retrieve(question, top_k=ANSWER_TOP_K)
    if not chunks and history:
        # Short follow-up questions (e.g. "What about life or liberty?") often
        # omit the topic words from the previous turn; retry retrieval with the
        # most recent user question for context while keeping refusal honest if
        # even that retrieves nothing.
        prev_user = next(
            (str(m.get("content") or "").strip() for m in reversed(history) if m.get("role") == "user"),
            "",
        )
        if prev_user:
            chunks = retrieve(f"{prev_user} {question}", top_k=ANSWER_TOP_K)
    if not chunks:
        return QAResult(status="insufficient_grounding", disclaimer=disclaimer)

    context = "\n\n".join(f"[{i}] ({c.section}) {c.text}" for i, c in enumerate(chunks))
    history_block = _format_history(history)
    reply_lang = _LANGUAGE_NAMES[lang]
    prompt = (
        "Answer the citizen's question about the Right to Information Act, 2005 using "
        "ONLY the numbered excerpts below. Do not use any outside knowledge, even if you "
        "know the answer - if the excerpts don't fully answer the question or you are unsure, "
        "clearly say what they do cover and note what is missing rather than guessing.\n\n"
        f"Write your answer in {reply_lang}.\n\n"
        f"{history_block}"
        f"Excerpts:\n{context}\n\n"
        f'Question: "{question}"\n\n'
        "Immediately after every factual claim, insert the excerpt number it came from "
        "in square brackets, e.g. 'within thirty days [0]'. Use the number exactly as "
        "given above - do not renumber. If a claim draws on more than one excerpt, cite "
        "each, e.g. 'as amended [1][3]'.\n\n"
        'Respond with ONLY a JSON object: {"answer": "<answer text with inline [N] '
        'markers>"}'
    )

    def _call() -> str:
        return generate(
            prompt,
            system="You answer questions about Indian RTI law clearly and accurately using only the text you are given.",
            max_tokens=ANSWER_MAX_TOKENS,
        )

    try:
        response = _call()
    except LLMError as e:
        print(f"[qa] answer_question: LLM call failed: {e}", file=sys.stderr)
        return QAResult(
            status="error",
            disclaimer=disclaimer,
            error_message=str(e),
            error_code=getattr(e, "code", "provider_error"),
        )

    parsed = parse_json_object(response)

    if not parsed and response.strip():
        try:
            response = _call()
            parsed = parse_json_object(response)
        except LLMError as e:
            print(f"[qa] answer_question: retry after truncated response also failed: {e}", file=sys.stderr)
            return QAResult(
                status="error",
                disclaimer=disclaimer,
                error_message=str(e),
                error_code=getattr(e, "code", "provider_error"),
            )

    answer = str(parsed.get("answer") or "").strip() if parsed else ""
    if not answer:
        return QAResult(
            status="error",
            disclaimer=disclaimer,
            error_message="The AI returned an unreadable response. Please try asking again.",
            error_code="parse_error",
        )

    citations = []
    for match in _MARKER_RE.finditer(answer):
        idx = int(match.group(1))
        if 0 <= idx < len(chunks):
            citations.append({"text": match.group(0), "section": chunks[idx].section, "chunk_index": idx})

    return QAResult(status="ok", answer=answer, citations=citations, chunks=chunks, disclaimer=disclaimer)
