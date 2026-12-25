"""Statutory deadline grounding for /track (Gate 13).

Every deadline shown to the citizen is retrieved from the Act's own corpus,
never hardcoded from memory - see gather_deadline_rules(). A rule is only
included if a retrieved chunk actually contains the specific keywords that
back its claim (the same discipline as agent/drafter.py's
build_procedural_clauses()); a rule whose grounding can't be found in the
corpus is dropped and flagged as a warning, never guessed at.

Scope decision on second appeal: only deadlines computable from a single
"date filed" input get a specific computed date - the PIO response deadline
(Section 7(1)) and the first-appeal filing deadline (Section 19(1),
grounded in "thirty days from the expiry of such period"). The second
appeal (Section 19(3)) is shown as an explanatory, cited recourse WITHOUT a
computed date: its 90-day window runs from when the first appeal's own
decision was due (Section 19(6)), which depends on when the first appeal
was actually filed - a date this tracker doesn't collect. Chaining a
worst-case date off the original filing date alone would be exactly the
kind of unsupported precision the "no fabricated content" rule exists to
prevent - an invented date is still invented even if every individual
component of the chain is separately grounded.
"""
from dataclasses import dataclass

from rag.retriever import RetrievedChunk, RetrieverError, retrieve

# top_k values below were tuned against this project's actual corpus (see
# Gate 13 grounding investigation) - "free of charge...fails to comply"
# needed a higher top_k than the others to reliably surface Section 7(6),
# whose embedding doesn't score as close to natural-language phrasings of
# its own content as the other provisions do. Verified directly: with
# top_k=10 the target chunk appears at rank 3, well inside MAX_RELEVANT_DISTANCE.
RULE_DEFINITIONS = [
    {
        "id": "response_standard",
        "label": "PIO response deadline",
        "section": "Section 7(1)",
        "query": "time limit within which a public authority must respond to a request for information",
        "top_k": 5,
        "required_keywords": ["thirty days"],
        "offset_days": 30,
        "offset_hours": None,
        "anchor": "filed",
        "applies_when": "standard",
    },
    {
        "id": "response_life_liberty",
        "label": "PIO response deadline (life or liberty)",
        "section": "Section 7(1) proviso",
        # Same query as response_standard - after the Section 7 subsection
        # split, the Section 7(1) chunk ranks #6 for this query (distance
        # ~0.415), so top_k=10 ensures it is reliably retrieved.
        "query": "time limit within which a public authority must respond to a request for information",
        "top_k": 10,
        "required_keywords": ["forty-eight hours", "life or liberty"],
        "offset_days": None,
        "offset_hours": 48,
        "anchor": "filed",
        "applies_when": "life_liberty",
    },
    {
        "id": "fee_waiver",
        "label": "Fee waiver if the deadline is missed",
        "section": "Section 7(6)",
        "query": "free of charge failure to comply with time limit sub-section 1",
        "top_k": 10,
        "required_keywords": ["free of charge", "fails to comply"],
        "offset_days": None,
        "offset_hours": None,
        "anchor": None,  # informational only - not itself a deadline
        "applies_when": "always",
    },
    {
        "id": "first_appeal",
        "label": "Deadline to file a first appeal",
        "section": "Section 19(1)",
        "query": "first appeal time limit thirty days from the date of decision",
        "top_k": 5,
        "required_keywords": ["thirty days", "appeal"],
        "offset_days": 30,
        "offset_hours": None,
        "anchor": "response_deadline",  # chained: response deadline + 30 days
        "applies_when": "always",
    },
    {
        "id": "second_appeal",
        "label": "Second appeal to the Information Commission",
        "section": "Section 19(3)",
        "query": "second appeal to the Information Commission time limit ninety days",
        "top_k": 5,
        "required_keywords": ["ninety days", "second appeal"],
        "offset_days": None,
        "offset_hours": None,
        "anchor": None,  # informational only - see module docstring
        "applies_when": "always",
    },
]


@dataclass
class DeadlineRule:
    id: str
    label: str
    section: str
    chunk_index: int
    offset_days: int | None
    offset_hours: int | None
    anchor: str | None
    applies_when: str


def gather_deadline_rules() -> tuple[list[DeadlineRule], list[RetrievedChunk], list[str]]:
    """Retrieve and verify grounding for every rule in RULE_DEFINITIONS.

    Returns (grounded rules, the distinct chunks they cite - deduplicated
    and shared by chunk_index exactly like agent/drafter.py's clause links,
    warnings for any rule whose grounding couldn't be verified in the
    corpus). A rule is included only if at least one retrieved chunk
    contains every one of its required_keywords (case-insensitive substring
    match) - the same "verify before citing" discipline used throughout
    this project, not a new pattern invented for this gate.
    """
    chunks: list[RetrievedChunk] = []
    chunk_index_by_key: dict[tuple, int] = {}
    rules: list[DeadlineRule] = []
    warnings: list[str] = []

    for rule_def in RULE_DEFINITIONS:
        try:
            retrieved = retrieve(rule_def["query"], top_k=rule_def["top_k"])
        except RetrieverError:
            retrieved = []

        match_idx = None
        for c in retrieved:
            text_lower = c.text.lower()
            if all(kw in text_lower for kw in rule_def["required_keywords"]):
                key = (c.source, c.page, c.text[:50])
                if key not in chunk_index_by_key:
                    chunk_index_by_key[key] = len(chunks)
                    chunks.append(c)
                match_idx = chunk_index_by_key[key]
                break

        if match_idx is None:
            warnings.append(
                f"Could not verify {rule_def['section']} ({rule_def['label']}) in the retrieved "
                "grounding text - this deadline is omitted rather than shown unverified."
            )
            continue

        rules.append(
            DeadlineRule(
                id=rule_def["id"],
                label=rule_def["label"],
                section=rule_def["section"],
                chunk_index=match_idx,
                offset_days=rule_def["offset_days"],
                offset_hours=rule_def["offset_hours"],
                anchor=rule_def["anchor"],
                applies_when=rule_def["applies_when"],
            )
        )

    return rules, chunks, warnings


LEGAL_DISCLAIMER = {
    "en": "General information only — not legal advice. Verify citations and the First Appellate Authority address before filing.",
    "hi": "यह केवल सामान्य जानकारी है — कानूनी सलाह नहीं। दाखिल करने से पहले धाराओं और प्रथम अपीलीय प्राधिकारी के पते की पुष्टि करें।",
    "mr": "ही केवळ सामान्य माहिती आहे — कायदेशीर सल्ला नाही. दाखल करण्यापूर्वी कलमे आणि प्रथम अपीलीय प्राधिकाऱ्याच्या पत्त्याची पडताळणी करा.",
}

_APPEAL_STRINGS = {
    "en": {
        "to": "To,",
        "faa": "The First Appellate Authority,",
        "subject": "Subject: First Appeal under Section 19(1) of the Right to Information Act, 2005",
        "salutation": "Sir/Madam,",
        "intro": (
            "I, {applicant_name}, residing at {applicant_address}, filed an application under "
            "Section 6(1) of the Right to Information Act, 2005 on {date_filed}{ref_clause} "
            "before the Public Information Officer, {authority}, seeking information regarding: {subject}."
        ),
        "ref_fmt": " (Reference No.: {ref})",
        "grounds_no_reply_standard": (
            "Under Section 7(1) of the Act, the Public Information Officer is required to provide "
            "the requested information or give a decision within thirty days of receipt of the "
            "application. That statutory period has expired and no response has been received."
        ),
        "grounds_no_reply_life": (
            "As the information requested concerns the life or liberty of a person, under the "
            "proviso to Section 7(1) of the Act, the Public Information Officer is required to "
            "provide it within forty-eight hours of receipt. That statutory period has expired "
            "and no response has been received."
        ),
        "grounds_rejected": (
            "The Public Information Officer has rejected or refused my request.{reply_clause} "
            "I am aggrieved by this decision and submit this First Appeal under Section 19(1) of the Act."
        ),
        "grounds_incomplete": (
            "The information provided by the Public Information Officer is incomplete or does not "
            "address my original request.{reply_clause} I submit this First Appeal under Section 19(1) of the Act."
        ),
        "reply_fmt": " Summary of reply/grounds cited: {reply}",
        "fee_waiver": (
            "Under Section 7(6) of the Act, where a public authority fails to comply with the "
            "time limit in Section 7(1), the applicant is entitled to receive the information free of charge."
        ),
        "prayer": (
            "Prayer:\n"
            "1. Please direct the Public Information Officer to furnish complete and point-wise "
            "information as requested in my original RTI application dated {date_filed}.\n"
            "2. {fee_prayer}\n"
            "3. Please pass a reasoned order within the period specified under Section 19(6) of the Act."
        ),
        "fee_prayer_free": "Direct that the information be provided free of charge under Section 7(6) of the Act.",
        "fee_prayer_verify": "Review the grounds of refusal/incompleteness in light of the RTI Act, 2005.",
        "enclosures": (
            "Enclosures:\n"
            "1. Copy of the original RTI application dated {date_filed} and proof of submission/fee.\n"
            "2. Copy of any reply received from the PIO (if applicable)."
        ),
        "closing": "Yours faithfully,\n\n{applicant_name}\n{applicant_address}\nDate: {today}",
        "default_name": "[Your Full Name]",
        "default_address": "[Your Postal Address]",
        "default_authority": "[Public Authority Name]",
    },
    "hi": {
        "to": "प्रति,",
        "faa": "प्रथम अपीलीय प्राधिकारी,",
        "subject": "विषय: सूचना का अधिकार अधिनियम, 2005 की धारा 19(1) के अंतर्गत प्रथम अपील",
        "salutation": "महोदय/महोदया,",
        "intro": (
            "मैं, {applicant_name}, निवासी {applicant_address}, ने दिनांक {date_filed}{ref_clause} को "
            "लोक सूचना अधिकारी, {authority} के समक्ष सूचना का अधिकार अधिनियम, 2005 की धारा 6(1) के तहत "
            "आवेदन दाखिल कर निम्नलिखित विषय में सूचना माँगी थी: {subject}।"
        ),
        "ref_fmt": " (संदर्भ संख्या: {ref})",
        "grounds_no_reply_standard": (
            "अधिनियम की धारा 7(1) के अनुसार लोक सूचना अधिकारी को आवेदन प्राप्ति के 30 दिनों के भीतर "
            "सूचना देनी या निर्णय देना अनिवार्य है। निर्धारित समय-सीमा समाप्त हो चुकी है और मुझे कोई उत्तर प्राप्त नहीं हुआ है।"
        ),
        "grounds_no_reply_life": (
            "चूँकि माँगी गई सूचना किसी व्यक्ति के जीवन या स्वतंत्रता से संबंधित है, धारा 7(1) के परंतुक के अनुसार "
            "48 घंटों के भीतर सूचना देना अनिवार्य था। यह समय-सीमा समाप्त हो चुकी है और कोई उत्तर प्राप्त नहीं हुआ है।"
        ),
        "grounds_rejected": (
            "लोक सूचना अधिकारी ने मेरा अनुरोध अस्वीकार कर दिया है।{reply_clause} "
            "मैं इस निर्णय से असंतुष्ट हूँ और धारा 19(1) के अंतर्गत यह प्रथम अपील प्रस्तुत कर रहा/रही हूँ।"
        ),
        "grounds_incomplete": (
            "लोक सूचना अधिकारी द्वारा दी गई सूचना अपूर्ण है अथवा मेरे मूल आवेदन का उत्तर नहीं देती।{reply_clause} "
            "अतः मैं धारा 19(1) के अंतर्गत यह प्रथम अपील प्रस्तुत कर रहा/रही हूँ।"
        ),
        "reply_fmt": " प्राप्त उत्तर/कारणों का संक्षेप: {reply}",
        "fee_waiver": (
            "अधिनियम की धारा 7(6) के अनुसार, निर्धारित समय-सीमा में सूचना न देने पर आवेदक को सूचना निःशुल्क "
            "प्रदान की जानी चाहिए।"
        ),
        "prayer": (
            "प्रार्थना:\n"
            "1. कृपया लोक सूचना अधिकारी को निर्देशित करें कि वे दिनांक {date_filed} के मेरे मूल आवेदन की "
            "पूर्ण एवं बिंदुवार सूचना उपलब्ध कराएँ।\n"
            "2. {fee_prayer}\n"
            "3. कृपया अधिनियम की धारा 19(6) में निर्धारित समय-सीमा के भीतर सकारण आदेश पारित करें।"
        ),
        "fee_prayer_free": "धारा 7(6) के अंतर्गत सूचना निःशुल्क उपलब्ध कराने का निर्देश दें।",
        "fee_prayer_verify": "आरटीआई अधिनियम, 2005 के आलोक में अस्वीकृति/अपूर्ण उत्तर के आधारों की समीक्षा करें।",
        "enclosures": (
            "संलग्नक:\n"
            "1. दिनांक {date_filed} के मूल आरटीआई आवेदन और जमा/शुल्क रसीद की प्रति।\n"
            "2. लोक सूचना अधिकारी से प्राप्त उत्तर की प्रति (यदि कोई हो)।"
        ),
        "closing": "भवदीय,\n\n{applicant_name}\n{applicant_address}\nदिनांक: {today}",
        "default_name": "[आपका पूरा नाम]",
        "default_address": "[आपका डाक पता]",
        "default_authority": "[लोक प्राधिकारी का नाम]",
    },
    "mr": {
        "to": "प्रति,",
        "faa": "प्रथम अपीलीय प्राधिकारी,",
        "subject": "विषय: माहितीचा अधिकार अधिनियम, 2005 च्या कलम 19(1) अंतर्गत प्रथम अपील",
        "salutation": "महोदय/महोदया,",
        "intro": (
            "मी, {applicant_name}, राहणार {applicant_address}, यांनी दिनांक {date_filed}{ref_clause} रोजी "
            "जन माहिती अधिकारी, {authority} यांच्याकडे माहितीचा अधिकार अधिनियम, 2005 च्या कलम 6(1) अंतर्गत "
            "अर्ज करून खालील विषयाची माहिती मागितली होती: {subject}."
        ),
        "ref_fmt": " (संदर्भ क्रमांक: {ref})",
        "grounds_no_reply_standard": (
            "अधिनियमाच्या कलम 7(1) नुसार जन माहिती अधिकाऱ्याने अर्ज मिळाल्यापासून 30 दिवसांच्या आत माहिती "
            "देणे किंवा निर्णय देणे आवश्यक आहे. सदर मुदत संपून गेली असून अद्याप कोणतेही उत्तर मिळालेले नाही."
        ),
        "grounds_no_reply_life": (
            "मागितलेली माहिती व्यक्तीच्या जीवित किंवा स्वातंत्र्याशी संबंधित असल्याने, कलम 7(1) च्या परंतुकाप्रमाणे "
            "48 तासांत माहिती देणे आवश्यक होते. सदर मुदत संपली असून अद्याप उत्तर मिळालेले नाही."
        ),
        "grounds_rejected": (
            "जन माहिती अधिकाऱ्याने माझा अर्ज नाकारला आहे.{reply_clause} "
            "या निर्णयाविरुद्ध मी कलम 19(1) अंतर्गत हे प्रथम अपील सादर करत आहे."
        ),
        "grounds_incomplete": (
            "जन माहिती अधिकाऱ्याने दिलेली माहिती अपूर्ण आहे किंवा मूळ अर्जास अनुरूप नाही.{reply_clause} "
            "त्यामुळे मी कलम 19(1) अंतर्गत हे प्रथम अपील सादर करत आहे."
        ),
        "reply_fmt": " प्राप्त उत्तराचा/कारणांचा गोषवारा: {reply}",
        "fee_waiver": (
            "अधिनियमाच्या कलम 7(6) नुसार विहित मुदतीत माहिती न दिल्यास अर्जदाराला ती माहिती मोफत देणे बंधनकारक आहे."
        ),
        "prayer": (
            "विनंती:\n"
            "1. कृपया जन माहिती अधिकाऱ्यांना दिनांक {date_filed} च्या माझ्या मूळ अर्जातील संपूर्ण व मुद्देनिहाय "
            "माहिती देण्याचे निर्देश द्यावेत.\n"
            "2. {fee_prayer}\n"
            "3. कृपया अधिनियमाच्या कलम 19(6) मधील मुदतीत सकारण आदेश द्यावा."
        ),
        "fee_prayer_free": "कलम 7(6) नुसार माहिती मोफत देण्याचे निर्देश द्यावेत.",
        "fee_prayer_verify": "माहितीचा अधिकार अधिनियम, 2005 नुसार नकार/अपूर्ण उत्तराच्या कारणांचा आढावा घ्यावा.",
        "enclosures": (
            "सोबत जोडलेली कागदपत्रे:\n"
            "1. दिनांक {date_filed} च्या मूळ आरटीआय अर्जाची व शुल्क/दाखल पावतीची प्रत.\n"
            "2. जन माहिती अधिकाऱ्याकडून मिळालेल्या उत्तराची प्रत (असल्यास)."
        ),
        "closing": "आपला विश्वासू,\n\n{applicant_name}\n{applicant_address}\nदिनांक: {today}",
        "default_name": "[तुमचे पूर्ण नाव]",
        "default_address": "[तुमचा टपाल पत्ता]",
        "default_authority": "[सार्वजनिक प्राधिकरणाचे नाव]",
    },
}


def build_first_appeal_draft(
    *,
    authority: str,
    subject: str,
    date_filed: str,
    reference_number: str = "",
    applicant_name: str = "",
    applicant_address: str = "",
    first_appellate_authority: str = "",
    reason: str = "no_reply",
    reply_summary: str = "",
    life_liberty: bool = False,
    language: str = "en",
) -> dict:
    """Build a grounded First Appeal letter (Section 19(1)) without needing an LLM."""
    from datetime import date

    lang = language if language in _APPEAL_STRINGS else "en"
    s = _APPEAL_STRINGS[lang]
    rules, chunks, warnings = gather_deadline_rules()
    rule_by_id = {r.id: r for r in rules}

    name = (applicant_name or "").strip() or s["default_name"]
    addr = (applicant_address or "").strip() or s["default_address"]
    auth = (authority or "").strip() or s["default_authority"]
    faa_line = (first_appellate_authority or "").strip()
    ref_clause = s["ref_fmt"].format(ref=reference_number.strip()) if reference_number.strip() else ""
    reply_clause = s["reply_fmt"].format(reply=reply_summary.strip()) if reply_summary.strip() else ""

    header_lines = [s["to"], s["faa"]]
    if faa_line:
        header_lines.append(faa_line)
    header_lines.append(auth)

    intro = s["intro"].format(
        applicant_name=name,
        applicant_address=addr,
        date_filed=date_filed.strip(),
        ref_clause=ref_clause,
        authority=auth,
        subject=subject.strip(),
    )

    if reason == "rejected":
        grounds = s["grounds_rejected"].format(reply_clause=reply_clause)
        include_fee_waiver = False
    elif reason == "incomplete":
        grounds = s["grounds_incomplete"].format(reply_clause=reply_clause)
        include_fee_waiver = False
    else:
        grounds = s["grounds_no_reply_life"] if life_liberty else s["grounds_no_reply_standard"]
        include_fee_waiver = "fee_waiver" in rule_by_id

    clauses = []
    if "first_appeal" in rule_by_id:
        clauses.append({
            "text": s["subject"],
            "section": rule_by_id["first_appeal"].section,
            "chunk_index": rule_by_id["first_appeal"].chunk_index,
        })
    resp_rule_key = "response_life_liberty" if life_liberty else "response_standard"
    if reason == "no_reply" and resp_rule_key in rule_by_id:
        clauses.append({
            "text": grounds,
            "section": rule_by_id[resp_rule_key].section,
            "chunk_index": rule_by_id[resp_rule_key].chunk_index,
        })
    if include_fee_waiver:
        clauses.append({
            "text": s["fee_waiver"],
            "section": rule_by_id["fee_waiver"].section,
            "chunk_index": rule_by_id["fee_waiver"].chunk_index,
        })

    paragraphs = [
        "\n".join(header_lines),
        s["subject"],
        s["salutation"],
        intro,
        grounds,
    ]
    if include_fee_waiver:
        paragraphs.append(s["fee_waiver"])
    paragraphs.append(
        s["prayer"].format(
            date_filed=date_filed.strip(),
            fee_prayer=s["fee_prayer_free"] if include_fee_waiver else s["fee_prayer_verify"],
        )
    )
    paragraphs.append(s["enclosures"].format(date_filed=date_filed.strip()))
    paragraphs.append(
        s["closing"].format(
            applicant_name=name,
            applicant_address=addr,
            today=date.today().isoformat(),
        )
    )

    return {
        "appeal_text": "\n\n".join(paragraphs),
        "clauses": clauses,
        "chunks": chunks,
        "warnings": warnings,
        "disclaimer": LEGAL_DISCLAIMER[lang],
    }
