"""My tests. The offline ones need no model. The live ones run only when a model is configured."""
import json
import os
import re

import pytest

import assistant.qa as qa
from assistant.grounding import missing_exception, only_matching_row, unsupported_facts, wrong_period
from assistant.retrieval import normalise, search


def top_numbers(question: str) -> list[str]:
    handbook, index = qa.build_index()
    return [s.number for s in search(index, question, handbook)]


def fake_model(monkeypatch, **reply):
    monkeypatch.setattr(qa, "load_env_file", lambda: None)
    monkeypatch.setattr(qa, "chat", lambda *args, **kwargs: json.dumps(reply))


@pytest.mark.parametrize("question, section", [
    ("How many casual leaves do I get?", "4.1"),                  # direct fact
    ("What is the notice period for a manager?", "8.1"),          # table
    ("Can I take earned leave during probation?", "4.2"),         # exception
    ("Is paid freelancing allowed?", "12.2"),                     # condition
])
def test_search_finds_the_section(question, section):
    assert section in top_numbers(question)


def test_chapter_introduction_does_not_leak_into_previous_section():
    _, index = qa.build_index()
    assert not any("\n## " in s.text for s in index.sections)


@pytest.mark.parametrize("question, section", [
    ("My grandmother passed away. How many days can I take?", "4.6"),
    ("Can I pay to leave earlier than my notice?", "8.2"),
    ("When is salary credited?", "17.1"),
    ("Can I work from my hometown for two weeks?", "5.4"),
])
def test_search_handles_everyday_wording(question, section):
    assert section in top_numbers(question)


def test_quote_with_unusual_spaces_is_accepted():
    assert qa.is_quoted_from("16\u202fGB of memory", "The laptop has 16 GB of memory.")


def test_superseded_policies_are_not_indexed():
    _, index = qa.build_index()
    assert not any(s.number.startswith("A.") for s in index.sections)


def test_good_reply_is_accepted(monkeypatch):
    _, index = qa.build_index()
    section = next(s for s in index.sections if s.number == "4.1")
    quote = section.text.strip().split(".")[0]
    fake_model(monkeypatch, section="4.1", evidence=quote, answer="Casual leave answer.")
    assert qa.answer("How many casual leaves do I get?")["section"] == section.label


@pytest.mark.parametrize("reply", [
    {"section": None, "evidence": "", "answer": ""},                                      # model refuses
    {"section": "99.9", "evidence": "casual leave", "answer": "10 days"},                 # invented section
    {"section": "4.1", "evidence": "free gym membership for everyone", "answer": "Yes"},  # invented quote
])
def test_bad_reply_becomes_ask_hr(monkeypatch, reply):
    fake_model(monkeypatch, **reply)
    assert qa.answer("How many casual leaves do I get?") == qa.not_covered()


def test_model_failure_becomes_ask_hr(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no connection")
    monkeypatch.setattr(qa, "load_env_file", lambda: None)
    monkeypatch.setattr(qa, "chat", broken)
    assert qa.answer("How many casual leaves do I get?") == qa.not_covered()


qa.load_env_file()
@pytest.mark.parametrize("answer, section", [
    ("45 days", "Manager: 90 days"),
    ("Tuesday", "Monday to Friday"),
])
def test_invented_facts_are_caught(answer, section):
    assert unsupported_facts(answer, section, "a question")


def test_calculation_with_working_is_allowed():
    assert not unsupported_facts("3 x 100 = 300", "100 per night, for 3 nights", "cost?")


def test_missing_exception_is_found():
    text = "Leave starts after probation. The exception is a medical emergency."
    assert "medical" in missing_exception("No.", "Leave starts after probation.", text)


def test_plural_weekday_is_checked():
    assert unsupported_facts("On Wednesdays", "Monday to Friday", "which day?")


@pytest.mark.parametrize("evidence, answer", [
    ("casual leave", "8 days (4.1)."),                              # section number inside the answer
    ("[Section 4.1 Casual leave] Casual leave", "8 days."),          # our heading copied into the quote
])
def test_harmless_reply_styles_are_accepted(evidence, answer):
    section = qa.Section("4.1", "Casual leave", "4", "Every employee gets 8 days of casual leave in a year.")
    reply = json.dumps({"section": "4.1", "evidence": evidence, "answer": answer})
    assert qa.check_reply(reply, [section], "How many casual leaves in a year?")[1] == ""


def test_only_the_matching_table_row_is_kept():
    table = "| Status | Notice |\n|---|---|\n| On probation | 15 days |\n| Manager (G4) | 90 days |"
    narrowed = only_matching_row("Notice period for a manager?", table)
    assert "90 days" in narrowed and "15 days" not in narrowed
    assert only_matching_row("What are the notice periods?", table) == table


def test_exception_is_added_even_when_the_answer_repeats_the_rule():
    text = "Earned leave can be taken only after probation. The exception is a medical emergency, during probation."
    answer = "No, you cannot use earned leave during probation."
    assert "medical" in missing_exception(answer, "Earned leave can be taken only after probation.", text)


def test_monthly_sentence_does_not_answer_a_yearly_question():
    assert wrong_period("How much leave every year?", "builds up at 2 days for each month")
    assert not wrong_period("How much leave every year?", "gets 24 days in a leave year")


needs_model = pytest.mark.skipif(
    not any(os.environ.get(name) for name in ("GROQ_API_KEY", "LLM_BASE_URL")),
    reason="set GROQ_API_KEY or LLM_BASE_URL to run live tests")


@needs_model
@pytest.mark.parametrize("question, section, pattern", [
    ("How many casual leaves do I get?", "4.1", r"gets (\d+) days of casual"),
    ("Can I take earned leave during probation?", "4.2", r"(medical) emergency"),
    ("What is the notice period for a manager?", "8.1", r"manager \(grade g4\) \| (\d+)"),
])
def test_live_answer(question, section, pattern):
    _, index = qa.build_index()
    text = next(s.text for s in index.sections if s.number == section)
    fact = re.search(pattern, normalise(text)).group(1)
    got = qa.answer(question)
    assert str(got["section"]).startswith(section + " ")
    assert fact in normalise(got["answer"])


@needs_model
@pytest.mark.parametrize("question", [
    "Does the company pay for my gym?",
    "How many days of menstrual leave can I take?",  # near miss: looks like other leave types
])
def test_live_not_covered(question):
    assert qa.answer(question) == qa.not_covered()
