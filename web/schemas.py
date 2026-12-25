"""Pydantic request/response models for the web/ API layer."""
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class DraftRequest(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=150)
    address: str = Field(..., min_length=1, max_length=600)
    phone: str = Field("", max_length=40)
    email: str | None = Field(default=None, max_length=150)
    public_authority: str | None = Field(default=None, max_length=200)
    problem_description: str = Field(..., min_length=5, max_length=4000)
    locality: str | None = Field(default=None, max_length=200)
    timeframe: str | None = Field(default=None, max_length=150)
    is_bpl: bool = False
    pio: str = Field("", max_length=200)
    language: Literal["en", "hi", "mr"] = "en"


class ChunkOut(BaseModel):
    text: str
    section: str
    page: int
    source: str
    distance: float
    translations: dict[str, str] = {}  # unofficial hi/mr text, filled in below

    @model_validator(mode="after")
    def _add_translations(self):
        if not self.translations:
            from web.api.act import chunk_translations
            self.translations = chunk_translations(self.text)
        return self


class ClauseOut(BaseModel):
    text: str
    section: str
    chunk_index: int


class DraftResponse(BaseModel):
    application_text: str
    department_guess: str
    information_sought: list[str]
    chunks: list[ChunkOut]
    clauses: list[ClauseOut]
    warnings: list[str]
    meta: dict
    status: str = "ok"


class PdfRequest(BaseModel):
    application_text: str = Field(..., min_length=1, max_length=50000)


class AskMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    language: Literal["en", "hi", "mr"] = "en"
    history: list[AskMessage] = Field(default_factory=list, max_length=10)


class AskResponse(BaseModel):
    answer: str
    citations: list[ClauseOut]
    chunks: list[ChunkOut]
    warnings: list[str]
    meta: dict
    disclaimer: str = ""
    status: str = "ok"


class DeadlineRuleOut(BaseModel):
    id: str
    label: str
    section: str
    chunk_index: int
    offset_days: int | None = None
    offset_hours: int | None = None
    anchor: str | None = None
    applies_when: str


class TrackRulesResponse(BaseModel):
    rules: list[DeadlineRuleOut]
    chunks: list[ChunkOut]
    warnings: list[str]
    status: str = "ok"


class AppealDraftRequest(BaseModel):
    authority: str = Field(..., min_length=1, max_length=200)
    subject: str = Field(..., min_length=1, max_length=300)
    date_filed: str = Field(..., min_length=8, max_length=20)
    reference_number: str = Field("", max_length=100)
    applicant_name: str = Field("", max_length=150)
    applicant_address: str = Field("", max_length=600)
    first_appellate_authority: str = Field("", max_length=200)
    reason: Literal["no_reply", "rejected", "incomplete"] = "no_reply"
    reply_summary: str = Field("", max_length=1000)
    life_liberty: bool = False
    language: Literal["en", "hi", "mr"] = "en"


class AppealDraftResponse(BaseModel):
    appeal_text: str
    clauses: list[ClauseOut]
    chunks: list[ChunkOut]
    warnings: list[str]
    disclaimer: str
    status: str = "ok"


class HelperAnalyzeRequest(BaseModel):
    reply_text: str = Field(..., min_length=10, max_length=15000)
    original_request: str = Field("", max_length=2000)
    language: Literal["en", "hi", "mr"] = "en"


class HelperAnalyzeResponse(BaseModel):
    summary: str
    classification: str
    classification_label: str
    classification_reason: str
    red_flags: list[str]
    next_steps: list[str]
    cited_sections: list[str]
    chunks: list[ChunkOut]
    warnings: list[str]
    disclaimer: str
    meta: dict
    status: str = "ok"
