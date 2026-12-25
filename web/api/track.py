"""GET /api/track/deadline-rules - the Act-grounded statutory deadline rules
/track computes filings against.

No LLM call - pure retrieval against the corpus (see agent/deadlines.py),
so this is free to fetch on every /track page load without spending any
provider quota, same as web/api/act.py's browse endpoints. Not rate limited
for the same reason those aren't.
"""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

import llm.client as llm_client
from agent.deadlines import build_first_appeal_draft, gather_deadline_rules
from rag.retriever import RetrieverError
from web.schemas import (
    AppealDraftRequest,
    AppealDraftResponse,
    ChunkOut,
    ClauseOut,
    DeadlineRuleOut,
    TrackRulesResponse,
)

router = APIRouter()


@router.get("/api/track/deadline-rules", response_model=TrackRulesResponse)
def deadline_rules():
    try:
        rules, chunks, warnings = gather_deadline_rules()
    except RetrieverError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return TrackRulesResponse(
        rules=[
            DeadlineRuleOut(
                id=r.id,
                label=r.label,
                section=r.section,
                chunk_index=r.chunk_index,
                offset_days=r.offset_days,
                offset_hours=r.offset_hours,
                anchor=r.anchor,
                applies_when=r.applies_when,
            )
            for r in rules
        ],
        chunks=[ChunkOut(text=c.text, section=c.section, page=c.page, source=c.source, distance=c.distance) for c in chunks],
        warnings=warnings,
        status="ok",
    )


@router.post("/api/track/appeal-draft", response_model=AppealDraftResponse)
def appeal_draft(req: AppealDraftRequest):
    """Generate a ready-made First Appeal draft (Section 19(1)), grounded in
    the Act without requiring an LLM API key."""
    try:
        result = build_first_appeal_draft(
            authority=req.authority,
            subject=req.subject,
            date_filed=req.date_filed,
            reference_number=req.reference_number,
            applicant_name=req.applicant_name,
            applicant_address=req.applicant_address,
            first_appellate_authority=req.first_appellate_authority,
            reason=req.reason,
            reply_summary=req.reply_summary,
            life_liberty=req.life_liberty,
            language=req.language,
        )
    except RetrieverError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return AppealDraftResponse(
        appeal_text=result["appeal_text"],
        clauses=[ClauseOut(**c) for c in result["clauses"]],
        chunks=[
            ChunkOut(text=c.text, section=c.section, page=c.page, source=c.source, distance=c.distance)
            for c in result["chunks"]
        ],
        warnings=result["warnings"],
        disclaimer=result["disclaimer"],
        status="ok",
    )
