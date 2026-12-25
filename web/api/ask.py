"""POST /api/ask - conversational Q&A over the RTI Act, 2005.

Answers ONLY from retrieved corpus text - see agent/qa.py's module
docstring for why a retrieval-distance guard on the question itself is the
right check here, unlike for drafting.
"""
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

import llm.client as llm_client
from agent.qa import answer_question as run_qa
from web import state as web_state
from web.rate_limit import is_rate_limited
from web.schemas import AskRequest, AskResponse, ChunkOut, ClauseOut

router = APIRouter()


@router.post("/api/ask", response_model=AskResponse)
def ask_question(req: AskRequest, request: Request):
    t0 = time.perf_counter()

    client_ip = request.client.host if request.client else "unknown"
    if is_rate_limited(client_ip):
        return JSONResponse(
            status_code=429,
            content={"error": "Too many requests have come from this network in a short time. Please wait a few minutes and try again."},
        )

    if not web_state.ready.wait(web_state.READY_TIMEOUT_SECONDS):
        return AskResponse(
            answer="",
            citations=[],
            chunks=[],
            warnings=["The RTI Act knowledge base is still warming up. Please try again in a few seconds."],
            status="warming_up",
            meta={},
        )

    question = (req.question or "").strip()
    if len(question) < 2:
        return JSONResponse(status_code=422, content={"detail": "Please enter a question (at least 2 characters)."})

    history = [{"role": m.role, "content": m.content} for m in req.history]
    result = run_qa(question, language=req.language, history=history)

    if result.status == "insufficient_grounding":
        return AskResponse(
            answer="",
            citations=[],
            chunks=[],
            warnings=[],
            disclaimer=result.disclaimer,
            status="insufficient_grounding",
            meta={},
        )

    if result.status == "error":
        status_code = 429 if result.error_code == "rate_limit" else (
            503 if result.error_code in ("missing_key", "auth_error") else 502
        )
        msg = result.error_message or "Could not generate an answer. Please try again."
        if result.error_code == "missing_key":
            msg = "No LLM API key is configured yet. Add GROQ_API_KEY, GEMINI_API_KEY, or ANTHROPIC_API_KEY to .env and restart the server."
        elif result.error_code == "rate_limit":
            msg = "The AI provider is temporarily rate-limited. Please wait a moment and try again."
        return JSONResponse(status_code=status_code, content={"error": msg})

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return AskResponse(
        answer=result.answer,
        citations=[ClauseOut(text=c["text"], section=c["section"], chunk_index=c["chunk_index"]) for c in result.citations],
        chunks=[ChunkOut(text=c.text, section=c.section, page=c.page, source=c.source, distance=c.distance) for c in result.chunks],
        warnings=[],
        disclaimer=result.disclaimer,
        status="ok",
        meta={"provider": llm_client.LAST_PROVIDER_USED, "latency_ms": latency_ms},
    )
