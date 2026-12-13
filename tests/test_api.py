"""
Web layer tests with FastAPI's TestClient (no real server, no network).

The pipeline and agent are replaced with fakes (monkeypatch), so these tests
check only HTTP concerns: routing, validation, status codes and SSE streaming.
"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from groq import APIStatusError

from research_agent.api import app as app_module
from research_agent.models import (
    AgentResult,
    DeepPlan,
    DeepReadingList,
    DeepReport,
    Paper,
    QueryPlan,
    RecentWindow,
    ReportSection,
    ResearchSummary,
    SearchResult,
    SubQuestion,
)
from research_agent.sources.openalex import OpenAlexRateLimitError

FAKE_RESULT = SearchResult(
    user_question="q",
    query_plan=QueryPlan(search_query="gnn drug discovery"),
    recent_window=RecentWindow(from_year=2024, source="default", explanation="default"),
    bucket_counts={"relevant": 1, "recent": 0, "highly_cited": 0},
    unique_candidates=1,
    papers=[Paper(title="A Paper", retrieval_reasons=["relevant"])],
    summary=ResearchSummary(answer="An answer."),
)


async def fake_search(question, *, on_step=lambda _: None, settings=None, client=None):
    on_step("1) planning")
    on_step("2) searching")
    return FAKE_RESULT


async def fake_agent(question, *, on_step=lambda _: None, settings=None):
    on_step("--- Agent step 1 ---")
    return AgentResult(
        answer=f"Agent answer to: {question} [W1] [W999]",
        sources=[Paper(openalex_id="https://openalex.org/W1", title="Real paper")],
        unverified_ids=["W999"],
    )


async def failing_search(question, **kwargs):
    raise OpenAlexRateLimitError("budget used up")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "run_paper_search", fake_search)
    monkeypatch.setattr(app_module, "run_tool_agent", fake_agent)
    with TestClient(app_module.app) as test_client:  # `with` runs startup/shutdown (lifespan)
        yield test_client


def parse_sse(text: str) -> list[tuple[str, object]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_index_serves_web_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Research Agent" in response.text


def test_an_empty_model_answer_is_a_502_with_its_explanation():
    from research_agent.api.streaming import to_http_error
    from research_agent.llm import EmptyAnswerError

    error = to_http_error(EmptyAnswerError("The model wrote no answer."))
    assert (error.status_code, error.detail) == (502, "The model wrote no answer.")


def test_page_assets_are_served(client):
    """index.html loads its CSS and scripts from /static; every one must exist."""
    page = client.get("/").text
    for asset in ("/static/app.css", "/static/render.js", "/static/app.js"):
        assert asset in page
        response = client.get(asset)
        assert response.status_code == 200, asset
        assert len(response.text) > 100
        # The browser must re-check each time, or an old app.js hides new buttons.
        assert response.headers["cache-control"] == "no-cache", asset
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/static/nope.js").status_code == 404


def test_search_returns_result(client):
    response = client.post("/api/search", json={"question": "graph neural networks"})
    assert response.status_code == 200
    assert response.json()["summary"]["answer"] == "An answer."


def test_search_validates_input(client):
    assert client.post("/api/search", json={"question": "x"}).status_code == 422  # too short


def test_agent_returns_answer_with_checked_sources(client):
    body = client.post("/api/agent", json={"question": "find attention papers"}).json()
    assert body["answer"] == "Agent answer to: find attention papers [W1] [W999]"
    assert [s["title"] for s in body["sources"]] == ["Real paper"]
    assert body["unverified_ids"] == ["W999"]


def test_agent_stream_result_includes_sources(client):
    response = client.get("/api/agent/stream", params={"question": "find attention papers"})
    events = dict(parse_sse(response.text))
    assert events["result"]["question"] == "find attention papers"
    assert events["result"]["unverified_ids"] == ["W999"]


def test_rate_limit_maps_to_429(client, monkeypatch):
    monkeypatch.setattr(app_module, "run_paper_search", failing_search)
    response = client.post("/api/search", json={"question": "graph neural networks"})
    assert response.status_code == 429
    assert "budget" in response.json()["detail"]


def _groq_error(status: int, message: str) -> APIStatusError:
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com"))
    return APIStatusError(message, response=response, body=None)


@pytest.mark.parametrize(("status", "words"), [(413, "too large"), (429, "Try again in 2m3s")])
def test_llm_limits_become_clear_errors(client, monkeypatch, status, words):
    async def failing_agent(question, **kwargs):
        raise _groq_error(status, "limit in organization `org_123`: try again in 2m3s.")

    monkeypatch.setattr(app_module, "run_tool_agent", failing_agent)
    response = client.post("/api/agent", json={"question": "graph neural networks"})
    assert response.status_code == status
    assert words in response.json()["detail"]
    assert "org_" not in response.json()["detail"]  # the account ID never reaches the browser

    stream = client.get("/api/agent/stream", params={"question": "graph neural networks"})
    ((name, data),) = parse_sse(stream.text)
    assert (name, data["status"]) == ("failure", status)


def test_deep_stream_sends_the_report_without_internal_candidates(client, monkeypatch):
    paper = Paper(openalex_id="https://openalex.org/W1000001", title="Real paper")

    async def fake_deep(question, *, on_step=lambda _: None, settings=None, client=None):
        on_step("Plan: 1 sub-question(s).")
        reading = DeepReadingList(
            question=question,
            plan=DeepPlan(sub_questions=[SubQuestion(question="sub q")]),
            findings=[],
            papers=[paper],
            candidates=[paper] * 50,
        )
        return DeepReport(
            question=question,
            title="A review",
            sections=[
                ReportSection(
                    index=0, aspect="Core", question="sub q", text="X [W1000001].", papers=[paper]
                )
            ],
            sources=[paper],
            paper_count=1,
            reading=reading,
        )

    monkeypatch.setattr(app_module, "run_deep_research", fake_deep)
    response = client.get("/api/deep/stream", params={"question": "broad question"})
    events = parse_sse(response.text)

    assert [name for name, _ in events] == ["step", "result"]
    result = events[-1][1]
    assert result["title"] == "A review"
    assert result["sections"][0]["text"] == "X [W1000001]."
    assert "reading" not in result  # ~100 candidates with abstracts stay server-side

    body = client.post("/api/deep", json={"question": "broad question"}).json()
    assert body["sections"][0]["aspect"] == "Core" and "reading" not in body


def test_search_stream_sends_steps_then_result(client):
    response = client.get("/api/search/stream", params={"question": "graph neural networks"})
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names == ["step", "step", "result"]
    assert events[-1][1]["summary"]["answer"] == "An answer."


def test_stream_reports_failure_event(client, monkeypatch):
    monkeypatch.setattr(app_module, "run_paper_search", failing_search)
    response = client.get("/api/search/stream", params={"question": "graph neural networks"})
    ((name, data),) = parse_sse(response.text)
    assert name == "failure"
    assert data["status"] == 429
