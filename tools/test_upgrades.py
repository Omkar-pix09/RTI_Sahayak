"""Self-check for the upgraded RTI Sahayak AI features (no live API calls).

Run: python -m tools.test_upgrades
"""
import json
import os
from unittest.mock import patch

from fastapi.testclient import TestClient

import llm.client as llm_client
from agent import deadlines, helper, qa
from web.main import app


def check_placeholder_keys():
    assert llm_client._is_missing_or_placeholder_key("") is True
    assert llm_client._is_missing_or_placeholder_key("   ") is True
    assert llm_client._is_missing_or_placeholder_key("YOUR_GROQ_API_KEY_HERE") is True
    assert llm_client._is_missing_or_placeholder_key("your-gemini-key-here") is True
    assert llm_client._is_missing_or_placeholder_key("fake-key-for-test") is False
    print("PASS: placeholder/empty key detection")


def check_deadlines_and_appeal():
    rules, chunks, warnings = deadlines.gather_deadline_rules()
    assert len(rules) == 5, f"Expected 5 rules, got {len(rules)}: {[r.id for r in rules]}"
    assert warnings == [], f"Unexpected warnings: {warnings}"
    for lang in ("en", "hi", "mr"):
        for reason in ("no_reply", "rejected", "incomplete"):
            draft = deadlines.build_first_appeal_draft(
                authority="Pune Municipal Corporation",
                subject="Road repair records",
                date_filed="2026-01-10",
                reference_number="RTI/2026/42",
                reason=reason,
                reply_summary="Denied without citing a clause" if reason != "no_reply" else "",
                life_liberty=(reason == "no_reply" and lang == "hi"),
                language=lang,
            )
            assert "19(1)" in draft["appeal_text"]
            assert draft["disclaimer"]
            assert draft["clauses"]
    print("PASS: all 5 deadline rules verified (0 warnings) & appeal drafts in en/hi/mr")


def check_qa_upgrades():
    captured_prompts = []

    def fake_generate(prompt, system=None, tools=None, max_tokens=None):
        captured_prompts.append(prompt)
        return json.dumps({"answer": "A PIO must respond within thirty days [0]."})

    with patch.object(qa, "generate", side_effect=fake_generate):
        res = qa.answer_question(
            "What about life or liberty?",
            language="hi",
            history=[
                {"role": "user", "content": "How many days does a PIO have to respond?"},
                {"role": "assistant", "content": "Thirty days."},
            ],
        )
    assert res.status == "ok"
    assert res.citations and res.citations[0]["text"] == "[0]"
    assert res.disclaimer and "कानूनी सलाह नहीं" in res.disclaimer
    assert "Hindi (Devanagari script)" in captured_prompts[0]
    assert "Recent conversation context" in captured_prompts[0]

    # Off-topic query refuses without calling LLM
    with patch.object(qa, "generate", side_effect=AssertionError("Should not call LLM")):
        refusal = qa.answer_question("quantum chromodynamics quarks gluon plasma physics")
    assert refusal.status == "insufficient_grounding"
    assert refusal.disclaimer

    # LLMError returns structured friendly error
    with patch.object(qa, "generate", side_effect=llm_client.LLMError("Missing key", code="missing_key")):
        err_res = qa.answer_question("How many days does a PIO have to respond?")
    assert err_res.status == "error"
    assert err_res.error_code == "missing_key"
    assert err_res.disclaimer
    print("PASS: Q&A chat history, language, citations, refusal & error handling")


def check_helper_analyzer():
    fake_reply = json.dumps({
        "summary": "The PIO rejected the request without stating a Section 8 exemption clause.",
        "classification": "rejection",
        "classification_reason": "It refuses disclosure outright without citing legal grounds.",
        "red_flags": ["No specific exemption clause cited", "Missing First Appellate Authority details under Section 7(8)"],
        "next_steps": ["File a First Appeal under Section 19(1) within 30 days."],
        "cited_sections": ["Section 7(8)", "Section 19", "Section 999"],
    })
    with patch.object(helper, "generate", return_value=fake_reply):
        res = helper.analyze_reply(
            "Your application is rejected because the department does not want to share internal files.",
            original_request="Inspection reports for Ward 12 road repairs.",
            language="mr",
        )
    assert res.status == "ok"
    assert res.classification == "rejection"
    assert res.classification_label
    assert "Section 999" not in res.cited_sections
    assert "Section 19" in res.cited_sections
    assert res.disclaimer and "कायदेशीर सल्ला नाही" in res.disclaimer

    with patch.object(helper, "generate", side_effect=llm_client.LLMError("Rate limited", code="rate_limit")):
        err_res = helper.analyze_reply("Your request is rejected outright.")
    assert err_res.status == "error"
    assert err_res.error_code == "rate_limit"
    print("PASS: document helper analysis, section filtering, disclaimer & error handling")


def check_endpoints():
    with TestClient(app) as client:
        for route in ("/", "/ask", "/draft", "/browse", "/track", "/helper", "/demo"):
            r = client.get(route)
            assert r.status_code == 200, f"GET {route} returned {r.status_code}"

        r_rules = client.get("/api/track/deadline-rules")
        assert r_rules.status_code == 200
        body = r_rules.json()
        assert len(body["rules"]) == 5 and body["warnings"] == []

        r_appeal = client.post("/api/track/appeal-draft", json={
            "authority": "Pune Municipal Corporation",
            "subject": "Road repair files",
            "date_filed": "2026-01-01",
            "reason": "no_reply",
            "language": "en",
        })
        assert r_appeal.status_code == 200
        assert "19(1)" in r_appeal.json()["appeal_text"]
        assert r_appeal.json()["disclaimer"]

        # Validation checks
        assert client.post("/api/ask", json={"question": "   "}).status_code == 422
        assert client.post("/api/draft", json={"full_name": "", "address": "", "problem_description": "hi"}).status_code == 422
        assert client.post("/api/helper/analyze", json={"reply_text": "short"}).status_code == 422

        # Unsupported upload check
        r_bad_file = client.post(
            "/api/helper/upload",
            files={"file": ("malware.exe", b"nope", "application/octet-stream")},
        )
        assert r_bad_file.status_code == 400

        # Placeholder keys return friendly 503 instead of crashing with 500
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "YOUR_GROQ_API_KEY_HERE",
            "GEMINI_API_KEY": "YOUR_GEMINI_API_KEY_HERE",
            "ANTHROPIC_API_KEY": "YOUR_ANTHROPIC_API_KEY_HERE",
        }):
            r_ask = client.post("/api/ask", json={"question": "How many days does a PIO have to respond?"})
            assert r_ask.status_code == 503, f"Expected 503, got {r_ask.status_code}: {r_ask.text}"
            r_help = client.post("/api/helper/analyze", json={"reply_text": "Your RTI request has been rejected without reasons."})
            assert r_help.status_code == 503, f"Expected 503, got {r_help.status_code}: {r_help.text}"
    print("PASS: API endpoints, validation, uploads & friendly missing-key responses")


if __name__ == "__main__":
    check_placeholder_keys()
    check_deadlines_and_appeal()
    check_qa_upgrades()
    check_helper_analyzer()
    check_endpoints()
    print("\nAll upgrade self-checks passed!")
