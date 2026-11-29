"""
Chat: storage, follow-up context, one chat turn, and the HTTP routes (login, ownership,
streaming). The research modes and the LLM are faked: no network, no tokens.
"""

import asyncio
import json
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from research_agent.api import app as app_module
from research_agent.chat import context, runner
from research_agent.chat.context import (
    agent_history,
    build_context,
    known_papers,
    rewrite_followup,
    turn_for_llm,
)
from research_agent.chat.store import ChatStore, normalize_email, title_from
from research_agent.config import Settings
from research_agent.models import AgentResult, DeepReport, Paper, ReportSection
from tests.test_api import FAKE_RESULT, parse_sse

GAT = Paper(
    openalex_id="https://openalex.org/W2766453196", title="Graph Attention Networks", year=2017
)
HAN = Paper(openalex_id="https://openalex.org/W2911286998", title="Heterogeneous GAT", year=2019)


@pytest.fixture
def store(tmp_path: Path):
    s = ChatStore(tmp_path / "chat.sqlite")
    yield s
    s.close()


def agent_payload(answer: str, sources: list[Paper]) -> dict:
    return {"question": "q", **AgentResult(answer=answer, sources=sources).model_dump(mode="json")}


# --- store -------------------------------------------------------------------------------


def test_emails_are_normalized_and_validated():
    assert normalize_email("  Ravi.K@Example.COM ") == "ravi.k@example.com"
    for bad in ("", "no-at-sign", "a@b", "two@@x.com", "sp ace@x.com"):
        with pytest.raises(ValueError):
            normalize_email(bad)


def test_same_email_is_the_same_user(store):
    a = store.get_or_create_user("me@example.com")
    assert store.get_or_create_user("ME@example.com ") == a
    assert store.get_user(a.id) == a and store.get_user(999) is None


def test_conversations_belong_to_their_user(store):
    me = store.get_or_create_user("me@example.com")
    other = store.get_or_create_user("other@example.com")
    mine = store.create_conversation(me.id, "x" * 100)
    assert len(mine.title) == 60 and mine.title.endswith("…")  # titles are shortened

    assert store.get_conversation(other.id, mine.id) is None  # not visible to others
    assert store.list_conversations(other.id) == []
    assert not store.rename_conversation(other.id, mine.id, "hijack")
    assert not store.delete_conversation(other.id, mine.id)
    assert store.get_conversation(me.id, mine.id).title == mine.title


def test_messages_keep_order_and_results_and_go_with_their_conversation(store, tmp_path):
    me = store.get_or_create_user("me@example.com")
    conv = store.create_conversation(me.id)
    store.add_message(conv.id, "user", "first", mode="agent")
    payload = agent_payload("answer [W2766453196]", [GAT])
    store.add_message(conv.id, "assistant", "answer", mode="agent", result=payload)

    reopened = ChatStore(tmp_path / "chat.sqlite")  # survives a restart
    msgs = reopened.messages(conv.id)
    reopened.close()
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].result == payload and msgs[1].status == "ok"

    assert store.delete_conversation(me.id, conv.id)
    assert store.messages(conv.id) == []  # ON DELETE CASCADE


def test_newest_conversation_first(store):
    me = store.get_or_create_user("me@example.com")
    old = store.create_conversation(me.id, "old")
    new = store.create_conversation(me.id, "new")
    time.sleep(0.01)  # Windows clocks can tick coarsely
    store.add_message(old.id, "user", "bump")  # activity moves it to the top
    assert [c.id for c in store.list_conversations(me.id)][0] == old.id
    assert {c.id for c in store.list_conversations(me.id)} == {old.id, new.id}


def test_title_from_question():
    assert title_from("  what   is  RAG? ") == "what is RAG?"


# --- context -----------------------------------------------------------------------------


def _conversation(store, *turns):
    """turns: (question, mode, status, payload) -> stored messages."""
    me = store.get_or_create_user(f"{uuid.uuid4().hex}@example.com")
    conv = store.create_conversation(me.id)
    for question, mode, status, payload in turns:
        store.add_message(conv.id, "user", question, mode=mode)
        store.add_message(conv.id, "assistant", "a", mode=mode, status=status, result=payload)
    return me, conv


def test_context_pairs_answered_turns_and_skips_failed_ones(store):
    _, conv = _conversation(
        store,
        ("q1", "agent", "ok", agent_payload("about GAT [W2766453196]", [GAT])),
        ("q2", "agent", "failed", None),
        ("q3", "search", "ok", FAKE_RESULT.model_dump(mode="json")),
        ("q4", "agent", "interrupted", None),
    )
    turns = build_context(store.messages(conv.id), max_turns=3)
    assert [(t.question, t.mode) for t in turns] == [("q1", "agent"), ("q3", "search")]
    assert turns[0].papers == [GAT]
    assert turns[1].answer == "An answer."  # the pipeline's summary
    assert build_context(store.messages(conv.id), max_turns=1)[0].question == "q3"


def test_deep_report_turns_use_the_report_text_and_its_sources():
    report = DeepReport(
        question="q",
        title="A review",
        sections=[ReportSection(index=0, aspect="Core", question="s", text="X [W2766453196].")],
        sources=[GAT],
    )
    turn = context.Turn(question="q", mode="deep", answer="", papers=[])
    answer, papers = context.answer_and_papers("deep", report.model_dump(mode="json"))
    assert answer.startswith("# A review") and papers == [GAT]
    assert turn.mode == "deep"


def test_agent_gets_earlier_turns_as_messages_plus_their_papers():
    turns = [context.Turn(question="q1", mode="agent", answer="x" * 50, papers=[GAT, HAN])]
    history = agent_history(turns, answer_chars=20)
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[0]["content"] == "q1"
    assistant = history[1]["content"]
    assert assistant.startswith("x" * 20 + " …")  # shortened
    assert "- Graph Attention Networks (2017) [W2766453196]" in assistant
    assert known_papers(turns) == [GAT, HAN]
    assert turn_for_llm(turns[0], 1000).count("[W") == 2


def test_rewrite_is_skipped_without_earlier_turns(monkeypatch):
    async def must_not_call(*a, **k):
        raise AssertionError("no LLM call for a first message")

    monkeypatch.setattr(context, "ask_json", must_not_call)
    assert asyncio.run(rewrite_followup("what is RAG?", [], answer_chars=100)) == "what is RAG?"


def test_rewrite_sends_the_shortened_turns_and_the_new_message(monkeypatch):
    sent = {}

    async def fake(system, user, schema, *, cache=None, model=None):
        sent.update(json.loads(user))
        return schema(question="  limitations of   graph attention networks ")

    monkeypatch.setattr(context, "ask_json", fake)
    turns = [context.Turn(question="what is GAT?", mode="agent", answer="y" * 500, papers=[GAT])]
    out = asyncio.run(rewrite_followup("what about its limitations?", turns, answer_chars=100))

    assert out == "limitations of graph attention networks"  # whitespace tidied
    assert sent["new_message"] == "what about its limitations?"
    assert sent["earlier_turns"][0]["question"] == "what is GAT?"
    assert len(sent["earlier_turns"][0]["answer"]) < 300  # shortened, + its paper list


# --- one turn ------------------------------------------------------------------------------


class Modes:
    """Fake research modes for the runner; records what each was asked."""

    def __init__(self, monkeypatch, *, fail: Exception | None = None, slow: bool = False):
        self.calls: list[tuple[str, dict]] = []
        self.fail, self.slow = fail, slow
        monkeypatch.setattr(runner, "run_tool_agent", self.agent)
        monkeypatch.setattr(runner, "run_paper_search", self.search)
        monkeypatch.setattr(runner, "run_deep_research", self.deep)

        async def rewrite(system, user, schema, *, cache=None, model=None):
            self.calls.append(("rewrite", json.loads(user)))
            return schema(question="standalone: " + json.loads(user)["new_message"])

        monkeypatch.setattr(context, "ask_json", rewrite)

    async def _maybe(self):
        if self.slow:
            await asyncio.sleep(10)
        if self.fail:
            raise self.fail

    async def agent(self, question, *, on_step, settings, history, known_papers):
        self.calls.append(("agent", {"q": question, "history": history, "known": known_papers}))
        await self._maybe()
        return AgentResult(answer=f"answer about GAT [W2766453196] for {question}", sources=[GAT])

    async def search(self, question, *, on_step, settings, client):
        self.calls.append(("search", {"q": question}))
        await self._maybe()
        return FAKE_RESULT

    async def deep(self, question, *, on_step, settings, client):
        self.calls.append(("deep", {"q": question}))
        await self._maybe()
        return DeepReport(question=question, title="Deep title", sections=[], sources=[HAN])


def turn(store, user, conv, mode, text, **kw):
    steps: list[str] = []
    settings = Settings(chat_context_turns=3, chat_context_answer_chars=200)
    out = asyncio.run(
        runner.run_turn(
            store, user.id, conv, mode, text, settings=settings, on_step=steps.append, **kw
        )
    )
    return out, steps


def test_first_message_needs_no_rewrite_and_names_the_conversation(store, monkeypatch):
    modes = Modes(monkeypatch)
    me = store.get_or_create_user("me@example.com")
    conv = store.create_conversation(me.id)
    out, _ = turn(store, me, conv, "search", "graph attention networks")

    assert modes.calls == [("search", {"q": "graph attention networks"})]  # no rewrite call
    assert out["conversation"]["title"] == "graph attention networks"
    assert out["message"]["standalone"] is None and out["message"]["mode"] == "search"
    msgs = store.messages(conv.id)
    assert [(m.role, m.status) for m in msgs] == [("user", "ok"), ("assistant", "ok")]
    assert msgs[1].result["summary"]["answer"] == "An answer."  # full result kept


def test_pipeline_follow_up_is_rewritten_with_the_earlier_turn(store, monkeypatch):
    modes = Modes(monkeypatch)
    me = store.get_or_create_user("me@example.com")
    conv = store.create_conversation(me.id)
    turn(store, me, conv, "agent", "what is GAT?")
    out, steps = turn(store, me, conv, "deep", "what about its limitations?")

    (_, rewrite), (_, deep_call) = modes.calls[1:]
    assert rewrite["earlier_turns"][0]["question"] == "what is GAT?"
    assert deep_call["q"] == "standalone: what about its limitations?"
    assert out["message"]["standalone"] == "standalone: what about its limitations?"
    assert out["message"]["content"] == "Deep title"
    assert any(s.startswith("Follow-up rewritten as a standalone question:") for s in steps)
    assert store.messages(conv.id)[2].content == "what about its limitations?"  # user's words kept


def test_agent_follow_up_reads_the_conversation_and_knows_its_papers(store, monkeypatch):
    modes = Modes(monkeypatch)
    me = store.get_or_create_user("me@example.com")
    conv = store.create_conversation(me.id)
    turn(store, me, conv, "deep", "CRISPR delivery and open problems")
    turn(store, me, conv, "agent", "explain section 1 more simply")

    name, call = modes.calls[-1]
    assert name == "agent" and call["q"] == "explain section 1 more simply"  # no rewrite
    assert [m["role"] for m in call["history"]] == ["user", "assistant"]
    assert call["history"][0]["content"] == "CRISPR delivery and open problems"
    assert call["known"] == [HAN]  # the deep report's cited paper
    assert not any(n == "rewrite" for n, _ in modes.calls)  # deep was the FIRST message


def test_failed_turn_is_saved_and_the_error_is_raised(store, monkeypatch):
    Modes(monkeypatch, fail=ValueError("boom"))
    me = store.get_or_create_user("me@example.com")
    conv = store.create_conversation(me.id)
    with pytest.raises(ValueError):
        turn(store, me, conv, "search", "graph attention networks")
    last = store.messages(conv.id)[-1]
    assert (last.role, last.status, last.content) == (
        "assistant",
        "failed",
        "Failed: ValueError: boom",
    )
    assert build_context(store.messages(conv.id), max_turns=3) == []  # not used as context


def test_cancelled_turn_is_saved_as_interrupted(store, monkeypatch):
    Modes(monkeypatch, slow=True)
    me = store.get_or_create_user("me@example.com")
    conv = store.create_conversation(me.id)
    settings = Settings()

    async def go():
        task = asyncio.create_task(
            runner.run_turn(store, me.id, conv, "deep", "broad q", settings=settings)
        )
        await asyncio.sleep(0.05)
        task.cancel()  # what the server does when the browser closes the stream
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    last = store.messages(conv.id)[-1]
    assert (last.status, last.content) == ("interrupted", runner.INTERRUPTED)


# --- HTTP ----------------------------------------------------------------------------------


@pytest.fixture
def client():
    with TestClient(app_module.app) as c:  # lifespan opens the TEST chat db (conftest)
        yield c


def login(c, email=None):
    email = email or f"{uuid.uuid4().hex}@example.com"
    r = c.post("/auth/login", json={"email": email})
    assert r.status_code == 200, r.text
    return r.json()


def test_login_me_logout(client):
    assert client.get("/auth/me").status_code == 401
    assert client.post("/auth/login", json={"email": "not-an-email"}).status_code == 422
    user = login(client, "Someone@Example.com")
    assert user["email"] == "someone@example.com"
    assert "ra_session" in client.cookies  # the signed session cookie
    assert client.get("/auth/me").json() == user
    client.post("/auth/logout")
    assert client.get("/auth/me").status_code == 401


def test_chat_routes_need_a_login(client):
    assert client.get("/api/conversations").status_code == 401
    assert client.post("/api/conversations").status_code == 401
    assert (
        client.get("/api/conversations/abc/stream", params={"question": "graph"}).status_code == 401
    )


def test_conversation_crud_and_other_users_get_404(client):
    login(client)
    conv = client.post("/api/conversations").json()
    assert conv["title"] == "New chat"
    assert [c["id"] for c in client.get("/api/conversations").json()] == [conv["id"]]
    renamed = client.patch(f"/api/conversations/{conv['id']}", json={"title": "GAT"}).json()
    assert renamed["title"] == "GAT"

    # A second browser (own cookies), another user. No `with`: it must not run the app's
    # startup/shutdown again (that would close the shared database under `client`).
    other = TestClient(app_module.app)
    login(other)
    assert other.get(f"/api/conversations/{conv['id']}").status_code == 404
    assert other.delete(f"/api/conversations/{conv['id']}").status_code == 404
    stream = other.get(f"/api/conversations/{conv['id']}/stream", params={"question": "graph"})
    assert stream.status_code == 404

    assert client.delete(f"/api/conversations/{conv['id']}").json() == {"ok": True}
    assert client.get(f"/api/conversations/{conv['id']}").status_code == 404


def test_chat_stream_runs_a_turn_and_saves_it(client, monkeypatch):
    Modes(monkeypatch)
    login(client)
    conv = client.post("/api/conversations").json()
    r = client.get(
        f"/api/conversations/{conv['id']}/stream",
        params={"question": "graph attention", "mode": "agent"},
    )
    events = parse_sse(r.text)
    assert events[-1][0] == "result"
    result = events[-1][1]
    assert result["message"]["mode"] == "agent"
    assert result["message"]["result"]["sources"][0]["title"] == "Graph Attention Networks"
    assert result["conversation"]["title"] == "graph attention"

    detail = client.get(f"/api/conversations/{conv['id']}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    bad = client.get(
        f"/api/conversations/{conv['id']}/stream", params={"question": "x", "mode": "agent"}
    )
    assert bad.status_code == 422  # too short


def test_chat_stream_failure_is_an_event_and_a_saved_message(client, monkeypatch):
    Modes(monkeypatch, fail=ValueError("boom"))
    login(client)
    conv = client.post("/api/conversations").json()
    r = client.get(
        f"/api/conversations/{conv['id']}/stream", params={"question": "graph attention"}
    )
    ((name, data),) = parse_sse(r.text)
    assert name == "failure" and data["status"] == 500
    msgs = client.get(f"/api/conversations/{conv['id']}").json()["messages"]
    assert msgs[-1]["status"] == "failed"
