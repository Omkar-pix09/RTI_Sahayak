"""Document helper: analyze a public authority's RTI reply.

Summarizes the reply, flags whether it looks like a rejection, partial/
incomplete answer, transfer, or complete response, cites relevant RTI Act
2005 sections from retrieved corpus excerpts, and suggests practical next
steps. Every output carries a short "general information, not legal advice"
disclaimer.
"""
import sys
from dataclasses import dataclass, field

from llm.client import LLMError, generate, parse_json_object
from rag.retriever import RetrievedChunk, RetrieverError, retrieve

HELPER_MAX_TOKENS = 1200

VALID_CLASSIFICATIONS = (
    "complete",
    "partial",
    "incomplete",
    "rejection",
    "transfer",
    "unclear",
)

CLASSIFICATION_LABELS = {
    "en": {
        "complete": "Likely Complete Reply",
        "partial": "Partial Reply",
        "incomplete": "Incomplete / Evasive Answer",
        "rejection": "Likely Rejection / Denial",
        "transfer": "Transferred to Another Authority (Section 6(3))",
        "unclear": "Unclear / Needs Manual Review",
    },
    "hi": {
        "complete": "संभवतः पूर्ण उत्तर",
        "partial": "आंशिक उत्तर",
        "incomplete": "अपूर्ण / टालमटोल वाला उत्तर",
        "rejection": "संभवतः अस्वीकृति / इनकार",
        "transfer": "अन्य प्राधिकारी को अंतरित (धारा 6(3))",
        "unclear": "अस्पष्ट / मैन्युअल समीक्षा आवश्यक",
    },
    "mr": {
        "complete": "शक्यतो पूर्ण उत्तर",
        "partial": "अंशतः उत्तर",
        "incomplete": "अपूर्ण / टाळाटाळ करणारे उत्तर",
        "rejection": "शक्यतो नकार / नाकारले",
        "transfer": "दुसऱ्या प्राधिकरणाकडे हस्तांतरित (कलम 6(3))",
        "unclear": "अस्पष्ट / स्वतः तपासणी आवश्यक",
    },
}

LEGAL_DISCLAIMER = {
    "en": "General information only — not legal advice. Review the authority's official letter and verify sections before filing an appeal.",
    "hi": "यह केवल सामान्य जानकारी है — कानूनी सलाह नहीं। अपील दाखिल करने से पहले आधिकारिक पत्र और धाराओं की पुष्टि करें।",
    "mr": "ही केवळ सामान्य माहिती आहे — कायदेशीर सल्ला नाही. अपील करण्यापूर्वी अधिकृत पत्र आणि कलमांची पडताळणी करा.",
}

_LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi (Devanagari script)",
    "mr": "Marathi (Devanagari script)",
}

_GROUNDING_QUERIES = [
    "rejection of request communication reasons period for appeal section 7(8)",
    "exemption from disclosure of information section 8 section 9",
    "transfer of application to another public authority section 6(3) five days",
    "first appeal thirty days second appeal ninety days section 19",
]


@dataclass
class HelperResult:
    status: str  # "ok" | "error"
    summary: str = ""
    classification: str = "unclear"
    classification_label: str = ""
    classification_reason: str = ""
    red_flags: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    cited_sections: list[str] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = ""
    error_message: str = ""
    error_code: str = ""


def _gather_helper_chunks(reply_text: str) -> list[RetrievedChunk]:
    seen = set()
    collected: list[RetrievedChunk] = []
    queries = _GROUNDING_QUERIES + [reply_text[:400]]
    for q in queries:
        try:
            for c in retrieve(q, top_k=3):
                key = (c.source, c.page, c.text[:50])
                if key not in seen:
                    seen.add(key)
                    collected.append(c)
        except RetrieverError:
            continue
    return collected[:10]


def analyze_reply(
    reply_text: str,
    original_request: str = "",
    language: str = "en",
) -> HelperResult:
    lang = language if language in _LANGUAGE_NAMES else "en"
    disclaimer = LEGAL_DISCLAIMER[lang]
    chunks = _gather_helper_chunks(reply_text)
    warnings: list[str] = []

    if not chunks:
        warnings.append(
            "Could not retrieve RTI Act excerpts from the local index; please double-check section references manually."
        )

    context = "\n\n".join(f"[{i}] ({c.section}) {c.text}" for i, c in enumerate(chunks))
    orig_block = (
        f"Original RTI request (provided by citizen):\n{original_request.strip()[:2000]}\n\n"
        if original_request and original_request.strip()
        else ""
    )
    reply_lang = _LANGUAGE_NAMES[lang]

    prompt = (
        "You are helping an Indian citizen understand a reply received from a Public "
        "Information Officer (PIO) under the Right to Information Act, 2005.\n\n"
        "Analyze the reply carefully using ONLY the reply text, optional original request, "
        "and the RTI Act excerpts provided below. Do not invent facts or legal citations. "
        "If the reply text looks ambiguous, explicitly mark it as \"unclear\".\n\n"
        f"Write all prose fields in {reply_lang}.\n\n"
        f"{orig_block}"
        f"Authority's reply text:\n\"\"\"\n{reply_text.strip()[:12000]}\n\"\"\"\n\n"
        f"RTI Act, 2005 excerpts for grounding:\n{context}\n\n"
        "Respond with ONLY a JSON object with these exact keys:\n"
        "{\n"
        '  "summary": "<2-4 sentence plain-language summary of what the authority actually said>",\n'
        '  "classification": "complete" | "partial" | "incomplete" | "rejection" | "transfer" | "unclear",\n'
        '  "classification_reason": "<1-2 sentences explaining why>",\n'
        '  "red_flags": ["<specific concern such as missing reasons under Sec 7(8), blanket exemption without citing clause, missing appellate officer details, delayed reply past 30 days, etc.>"],\n'
        '  "next_steps": ["<concrete, practical step the citizen can take next>"],\n'
        '  "cited_sections": ["<only section names that appear in the excerpts above, e.g. Section 7, Section 8, Section 19>"]\n'
        "}"
    )

    def _call() -> str:
        return generate(
            prompt,
            system="You analyze Indian RTI replies accurately for citizens without giving legal advice.",
            max_tokens=HELPER_MAX_TOKENS,
        )

    try:
        response = _call()
    except LLMError as e:
        print(f"[helper] analyze_reply: LLM call failed: {e}", file=sys.stderr)
        return HelperResult(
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
            return HelperResult(
                status="error",
                disclaimer=disclaimer,
                error_message=str(e),
                error_code=getattr(e, "code", "provider_error"),
            )

    if not parsed or not str(parsed.get("summary") or "").strip():
        return HelperResult(
            status="error",
            disclaimer=disclaimer,
            error_message="The AI returned an unreadable analysis. Please try again.",
            error_code="parse_error",
        )

    cls = str(parsed.get("classification") or "unclear").strip().lower()
    if cls not in VALID_CLASSIFICATIONS:
        cls = "unclear"

    # Keep only section labels grounded in the retrieved chunks.
    available_sections = {c.section.lower(): c.section for c in chunks}
    cited_out: list[str] = []
    for raw_sec in parsed.get("cited_sections") or []:
        s = str(raw_sec).strip()
        if not s:
            continue
        match = available_sections.get(s.lower())
        if match and match not in cited_out:
            cited_out.append(match)
        elif not match:
            # Handle sub-section notation like "Section 7(8)" when chunk is labeled "Section 7".
            base = s.split("(")[0].strip().lower()
            if base in available_sections and s not in cited_out:
                cited_out.append(s)

    red_flags = [str(x).strip() for x in (parsed.get("red_flags") or []) if str(x).strip()][:8]
    next_steps = [str(x).strip() for x in (parsed.get("next_steps") or []) if str(x).strip()][:6]

    return HelperResult(
        status="ok",
        summary=str(parsed.get("summary") or "").strip(),
        classification=cls,
        classification_label=CLASSIFICATION_LABELS[lang][cls],
        classification_reason=str(parsed.get("classification_reason") or "").strip(),
        red_flags=red_flags,
        next_steps=next_steps,
        cited_sections=cited_out,
        chunks=chunks,
        warnings=warnings,
        disclaimer=disclaimer,
    )
