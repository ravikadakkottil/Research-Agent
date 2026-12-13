"""
Voice: speakable text (what the 🔊 buttons read), the Whisper hint, transcription, and the
two routes. Whisper is faked: no network, no audio quota.
"""

import asyncio
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from groq import RateLimitError

from research_agent.api import app as app_module
from research_agent.chat.context import Turn
from research_agent.config import Settings
from research_agent.models import AgentResult, DeepReport, Paper, ReportSection
from research_agent.voice import transcribe as transcribe_module
from research_agent.voice.speakable import speakable, speech_for
from research_agent.voice.transcribe import TranscriptionError, hint_from, transcribe
from tests.test_api import FAKE_RESULT

GAT = Paper(
    openalex_id="https://openalex.org/W2766453196", title="Graph Attention Networks", year=2017
)

# --- speakable text --------------------------------------------------------------------------


def test_citations_math_and_markup_are_not_read_aloud():
    md = (
        "## Key idea\n"
        "**GAT** adds *attention* to graphs [W2766453196], unlike GCN [W1, W2; W3].\n"
        "- uses $\\alpha_{ij}$ weights\n"
        "- see [the paper](https://example.org)\n\n"
        "| Model | Year |\n|---|---|\n| GAT | 2017 |\n\n"
        "```python\nprint('x')\n```\n"
        "The gpt_oss_20b model is `fast`."
    )
    assert speakable(md) == (
        "Key idea. GAT adds attention to graphs, unlike GCN. uses (formula) weights. "
        "see the paper. GAT: 2017. The gpt_oss_20b model is fast."
    )


def test_tables_are_read_row_by_row_without_the_header():
    """Seen in real agent answers: the main content ("Key strategies include:") was a table."""
    md = (
        "Key strategies include:\n\n"
        "| Strategy | How it works | Typical applications |\n"
        "|----------|:------------:|----------------------|\n"
        "| **Checkpoint inhibitors** | Block brake proteins [W1234567]. | Melanoma, lung |\n"
        "| CAR-T | Engineered T cells. | Leukemias |\n\n"
        "That's all."
    )
    assert speakable(md) == (
        "Key strategies include: Checkpoint inhibitors: Block brake proteins; Melanoma, lung. "
        "CAR-T: Engineered T cells; Leukemias. That's all."
    )


def test_display_math_and_parenthesised_citations():
    text = speakable("The loss \\[ L = \\sum_i x_i \\] is minimised (see [W2766453196]).")
    assert text == "The loss (formula) is minimised (see)."  # empty "(see)" is fine to hear
    assert "W27" not in speakable("A claim ([W2766453196]).")


def test_search_reads_the_summary_and_names_the_first_papers():
    speech = speech_for("search", FAKE_RESULT.model_dump(mode="json"))
    assert speech.summary[0] == "An answer."
    assert speech.summary[1].startswith(f"The reading list has {len(FAKE_RESULT.papers)} papers")
    assert speech.sections == []


def test_agent_reads_its_answer():
    result = AgentResult(answer="**GAT** [W2766453196] is key.", sources=[GAT])
    assert speech_for("agent", result.model_dump(mode="json")).summary == ["GAT is key."]


def test_deep_summary_has_key_points_and_each_section_reads_in_full():
    report = DeepReport(
        question="q",
        title="GNNs in drug discovery",
        introduction="Graphs model molecules [W2766453196].",
        sections=[
            ReportSection(
                index=0,
                aspect="Methods",
                question="q1",
                text="Long text one.",
                key_points=["MPNNs"],
            ),
            ReportSection(index=1, aspect="", question="Data sets?", text="Long text two."),
            ReportSection(index=2, aspect="Failed", question="q3", text="", error="boom"),
        ],
        open_problems=["data scarcity"],
    )
    speech = speech_for("deep", report.model_dump(mode="json"))
    assert speech.summary == [
        "GNNs in drug discovery.",
        "Graphs model molecules.",
        "Section 1, Methods. MPNNs.",
        "Open problems: data scarcity.",
    ]
    assert [(s.index, s.label) for s in speech.sections] == [(0, "Methods"), (1, "Data sets?")]
    assert speech.sections[1].text == "Section 2, Data sets? Long text two."


# --- Whisper hint + transcription --------------------------------------------------------------


def test_hint_has_recent_questions_first_then_titles_without_repeats_within_the_limit():
    turns = [
        Turn(question="what is GAT?", mode="agent", answer="", papers=[GAT]),
        Turn(question="and its variants?", mode="agent", answer="", papers=[GAT]),
    ]
    hint = hint_from(turns, max_chars=1000)
    assert hint.startswith(transcribe_module.BASE_HINT)
    assert hint.index("and its variants?") < hint.index("what is GAT?")  # newest first
    assert hint.count("Graph Attention Networks") == 1
    assert len(hint_from(turns, max_chars=70)) <= 70
    assert hint_from([], 1000) == transcribe_module.BASE_HINT


class FakeWhisper:
    def __init__(self, text: str = "graph neural networks", error: Exception | None = None):
        self.text, self.error, self.calls = text, error, []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def test_transcribe_sends_the_clip_language_and_hint(monkeypatch):
    fake = FakeWhisper("  graph   neural networks ")
    monkeypatch.setattr(transcribe_module, "get_client", lambda: fake)
    text = asyncio.run(
        transcribe(
            b"abc", filename="q.webm", content_type="audio/webm", hint="GAT", settings=Settings()
        )
    )
    assert text == "graph neural networks"
    (call,) = fake.calls
    assert call["model"] == "whisper-large-v3-turbo" and call["language"] == "en"
    assert call["file"] == ("q.webm", b"abc", "audio/webm") and call["prompt"] == "GAT"


def test_silence_is_an_error_not_an_empty_question(monkeypatch):
    monkeypatch.setattr(transcribe_module, "get_client", lambda: FakeWhisper("  "))
    with pytest.raises(TranscriptionError):
        asyncio.run(
            transcribe(
                b"x", filename="q.webm", content_type="audio/webm", hint="", settings=Settings()
            )
        )


# --- routes ----------------------------------------------------------------------------------


@pytest.fixture
def client():
    with TestClient(app_module.app) as c:
        yield c


def login(c) -> dict:
    return c.post("/auth/login", json={"email": f"{uuid.uuid4().hex}@example.com"}).json()


def upload(c, data=b"x" * 2000, content_type="audio/webm", **form):
    return c.post("/api/transcribe", files={"audio": ("q.webm", data, content_type)}, data=form)


def test_transcribe_needs_a_login(client):
    assert upload(client).status_code == 401


def test_transcribe_returns_text_with_hints_from_the_conversation(client, monkeypatch):
    fake = FakeWhisper("compare it with the newest one")
    monkeypatch.setattr(transcribe_module, "get_client", lambda: fake)
    user = login(client)
    store = client.app.state.chat_store
    conv = store.create_conversation(user["id"])
    store.add_message(conv.id, "user", "what is GAT?", mode="agent")
    result = {"question": "q", **AgentResult(answer="a", sources=[GAT]).model_dump(mode="json")}
    store.add_message(conv.id, "assistant", "a", mode="agent", result=result)

    response = upload(client, conversation_id=conv.id)
    assert response.status_code == 200
    assert response.json() == {"text": "compare it with the newest one"}
    assert "what is GAT?" in fake.calls[0]["prompt"]
    assert "Graph Attention Networks" in fake.calls[0]["prompt"]


def test_transcribe_rejects_bad_uploads(client, monkeypatch):
    monkeypatch.setattr(transcribe_module, "get_client", lambda: FakeWhisper())
    login(client)
    assert upload(client, content_type="text/plain").status_code == 415
    assert upload(client, data=b"").status_code == 422
    small = client.app.state.settings.model_copy(update={"stt_max_upload_mb": 0.001})
    monkeypatch.setattr(client.app.state, "settings", small)
    assert upload(client).status_code == 413  # 2000 bytes > ~1 KB


def test_transcribe_with_someone_elses_conversation_is_404(client, monkeypatch):
    monkeypatch.setattr(transcribe_module, "get_client", lambda: FakeWhisper())
    other = client.app.state.chat_store.get_or_create_user(f"{uuid.uuid4().hex}@example.com")
    theirs = client.app.state.chat_store.create_conversation(other.id)
    login(client)
    assert upload(client, conversation_id=theirs.id).status_code == 404


def test_whisper_rate_limit_is_a_429_with_a_readable_message(client, monkeypatch):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/audio/transcriptions")
    limit = RateLimitError(
        "Rate limit reached ... Please try again in 7m12s.",
        response=httpx.Response(429, request=request),
        body=None,
    )
    monkeypatch.setattr(transcribe_module, "get_client", lambda: FakeWhisper(error=limit))
    login(client)
    response = upload(client)
    assert response.status_code == 429
    assert (
        response.json()["detail"]
        == "The LLM provider's rate limit was reached. Try again in 7m12s."
    )


def test_speech_for_a_stored_answer_and_its_errors(client):
    user = login(client)
    store = client.app.state.chat_store
    conv = store.create_conversation(user["id"])
    store.add_message(conv.id, "user", "q", mode="search")
    ok = store.add_message(
        conv.id, "assistant", "a", mode="search", result=FAKE_RESULT.model_dump(mode="json")
    )
    failed = store.add_message(conv.id, "assistant", "Failed: x", mode="agent", status="failed")

    url = f"/api/conversations/{conv.id}/messages"
    assert client.get(f"{url}/{ok.id}/speech").json()["summary"][0] == "An answer."
    assert client.get(f"{url}/{failed.id}/speech").status_code == 409
    assert client.get(f"{url}/999999/speech").status_code == 404

    other = TestClient(app_module.app)  # another browser, another user: not their chat
    login(other)
    assert other.get(f"{url}/{ok.id}/speech").status_code == 404
