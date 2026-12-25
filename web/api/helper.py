"""POST /api/helper/analyze and POST /api/helper/upload - Document Helper.

Accepts either pasted text or an uploaded .txt/.pdf reply from a public
authority, summarizes it, flags rejection/incompleteness/transfer, and
suggests next steps grounded in retrieved RTI Act, 2005 excerpts.
"""
import time

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

import llm.client as llm_client
from agent.helper import analyze_reply
from web import state as web_state
from web.rate_limit import is_rate_limited
from web.schemas import ChunkOut, HelperAnalyzeRequest, HelperAnalyzeResponse

router = APIRouter()

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_EXTENSIONS = (".txt", ".md", ".pdf")


def _extract_upload_text(filename: str, raw: bytes) -> tuple[str | None, str | None]:
    """Return (text, error_message)."""
    lower = (filename or "").lower()
    if not lower.endswith(ALLOWED_EXTENSIONS):
        return None, "Unsupported file type. Please upload a .txt or .pdf file, or paste the reply text directly."

    if len(raw) == 0:
        return None, "The uploaded file is empty."

    if len(raw) > MAX_UPLOAD_BYTES:
        return None, "File is too large (max 5 MB). Please paste the relevant text instead."

    if lower.endswith(".pdf"):
        try:
            import fitz  # pymupdf (installed in requirements-dev.txt)
        except ImportError:
            return (
                None,
                "PDF text extraction isn't installed in this environment. Please upload a .txt file or paste the text directly.",
            )
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
            text = "\n\n".join(page.get_text() for page in doc).strip()
            doc.close()
        except Exception:
            return None, "Could not read this PDF file. Please try pasting the reply text directly."
        if not text:
            return (
                None,
                "No readable text was found in this PDF (it may be a scanned image). Please copy/paste the text instead.",
            )
        return text, None

    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace").strip()

    if not text:
        return None, "The uploaded text file contains no readable text."
    return text, None


def _run_analysis(reply_text: str, original_request: str, language: str, request: Request):
    t0 = time.perf_counter()

    client_ip = request.client.host if request.client else "unknown"
    if is_rate_limited(client_ip):
        return JSONResponse(
            status_code=429,
            content={"error": "Too many requests have come from this network in a short time. Please wait a few minutes and try again."},
        )

    cleaned = (reply_text or "").strip()
    if len(cleaned) < 10:
        return JSONResponse(
            status_code=422,
            content={"error": "Please enter at least 10 characters of the authority's reply."},
        )

    if not web_state.ready.wait(web_state.READY_TIMEOUT_SECONDS):
        return JSONResponse(
            status_code=503,
            content={"error": "The RTI Act knowledge base is still warming up. Please try again in a few seconds."},
        )

    lang = language if language in ("en", "hi", "mr") else "en"
    result = analyze_reply(cleaned, original_request=original_request, language=lang)

    if result.status == "error":
        status_code = 429 if result.error_code == "rate_limit" else (
            503 if result.error_code in ("missing_key", "auth_error") else 502
        )
        msg = result.error_message or "Could not analyze the reply. Please try again."
        if result.error_code == "missing_key":
            msg = "No LLM API key is configured yet. Add GROQ_API_KEY, GEMINI_API_KEY, or ANTHROPIC_API_KEY to .env and restart the server."
        elif result.error_code == "rate_limit":
            msg = "The AI provider is temporarily rate-limited. Please wait a moment and try again."
        return JSONResponse(status_code=status_code, content={"error": msg})

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return HelperAnalyzeResponse(
        summary=result.summary,
        classification=result.classification,
        classification_label=result.classification_label,
        classification_reason=result.classification_reason,
        red_flags=result.red_flags,
        next_steps=result.next_steps,
        cited_sections=result.cited_sections,
        chunks=[
            ChunkOut(text=c.text, section=c.section, page=c.page, source=c.source, distance=c.distance)
            for c in result.chunks
        ],
        warnings=result.warnings,
        disclaimer=result.disclaimer,
        meta={"provider": llm_client.LAST_PROVIDER_USED, "latency_ms": latency_ms},
        status="ok",
    )


@router.post("/api/helper/analyze", response_model=HelperAnalyzeResponse)
def analyze_text(req: HelperAnalyzeRequest, request: Request):
    return _run_analysis(req.reply_text, req.original_request, req.language, request)


@router.post("/api/helper/upload", response_model=HelperAnalyzeResponse)
async def analyze_upload(
    request: Request,
    file: UploadFile = File(...),
    original_request: str = Form(""),
    language: str = Form("en"),
):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    text, err = _extract_upload_text(file.filename or "", raw)
    if err:
        return JSONResponse(status_code=400, content={"error": err})
    return _run_analysis(text or "", original_request, language, request)
