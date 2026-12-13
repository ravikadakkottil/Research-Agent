"""
Agent loop tests: a scripted fake LLM + fake OpenAlex, no network.

Written against the hand-written loop BEFORE porting it to LangGraph
(characterization tests), so the graph version must behave the same:
the messages the LLM sees, the order of steps, parallel tool calls,
the step limit and the grounding check.
"""

import asyncio
import copy
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from research_agent.agent import loop
from research_agent.agent.history import estimate_tokens, shorten_tool_result
from research_agent.config import Settings
from research_agent.llm import EmptyAnswerError
from research_agent.models import Paper
from research_agent.prompts import AGENT_FINISH_PROMPT, AGENT_PROMPT
from tests.test_agent_grounding import FakeOpenAlex


class LoopOpenAlex(FakeOpenAlex):
    async def get_work(self, paper_id):
        # A full-length ID: grounding only counts W + 4 or more digits as a citation.
        return {"id": "https://openalex.org/W4200000042", "display_name": "Looked up"}


def tool_call(call_id: str, name: str, **args) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args))
    )


def reply(content: str | None = None, calls: list | None = None) -> SimpleNamespace:
    """A Groq-style completion with one choice."""
    message = SimpleNamespace(content=content, tool_calls=calls or None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class FakeLLM:
    """Returns the scripted replies in order; records what it was sent."""

    def __init__(self, replies: list) -> None:
        self._replies = list(replies)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))  # the loop keeps mutating `messages`
        return self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]


@pytest.fixture
def fake_llm(monkeypatch):
    """Install a FakeLLM with the given replies; returns it."""

    @asynccontextmanager
    async def fake_openalex(_settings):
        yield LoopOpenAlex()

    monkeypatch.setattr(loop, "create_openalex_client", fake_openalex)

    def install(replies: list) -> FakeLLM:
        llm = FakeLLM(replies)
        monkeypatch.setattr(loop, "get_client", lambda: llm)
        return llm

    return install


def settings(**overrides) -> Settings:
    return Settings(max_agent_steps=4, agent_default_limit=5, **overrides)


def run(question: str, **kw):
    steps: list[str] = []
    result = asyncio.run(
        loop.run_tool_agent(question, on_step=steps.append, settings=kw.pop("s", settings()))
    )
    return result, steps


def test_empty_reply_is_retried_with_low_reasoning_effort(fake_llm):
    """Seen live: all 2048 output tokens went to hidden reasoning -> no text, no tool call."""
    empty = reply("")
    empty.choices[0].finish_reason = "length"
    llm = fake_llm([empty, reply("GAT [W2766453196] compared with ...")])
    result, steps = run("compare the first paper with the newest one")

    assert result.answer == "GAT [W2766453196] compared with ..."
    first, second = llm.requests
    assert "reasoning_effort" not in first  # the model's default effort first
    assert second["reasoning_effort"] == "low"
    assert first["max_completion_tokens"] == second["max_completion_tokens"] == 2048
    assert any(s.startswith("The model wrote no answer (stopped: length;") for s in steps)


def test_empty_reply_twice_is_an_error_not_a_blank_answer(fake_llm):
    llm = fake_llm([reply(None)])  # always empty
    with pytest.raises(EmptyAnswerError, match="wrote no answer"):
        run("compare everything")
    assert len(llm.requests) == 2  # the original + one low-effort retry, no more


def test_tool_call_then_grounded_answer(fake_llm):
    llm = fake_llm(
        [
            reply(calls=[tool_call("c1", "search_papers", query="graph attention")]),
            reply("GAT [W2766453196] is key; also [W9999999]."),
        ]
    )
    result, steps = run("graph attention papers")

    # The answer and its grounding: W9999999 was never returned by a tool.
    assert result.answer == "GAT [W2766453196] is key; also [W9999999]."
    assert [p.title for p in result.sources] == ["Graph Attention Networks"]
    assert result.unverified_ids == ["W9999999"]

    # Step messages, in order (the web UI and CLI show these).
    assert steps[0] == "\n--- Agent step 1/4 ---"
    assert steps[1] == "Tool selection: 1 call(s)"
    assert steps[2] == '  -> search_papers({"query": "graph attention"})'
    assert steps[3].startswith("     search_papers result: ")
    assert steps[4:] == [
        "\n--- Agent step 2/4 ---",
        "No tool call -> final answer.",
        "Grounding check: 1 cited paper(s) verified, 1 unverified W9999999",
    ]

    # What the LLM saw: system + user first, then its own tool request + the tool result.
    assert len(llm.requests) == 2
    first, second = (r["messages"] for r in llm.requests)
    assert [m["role"] for m in first] == ["system", "user"]
    assert first[1]["content"] == "graph attention papers"
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
    assert second[2]["tool_calls"][0]["id"] == "c1"
    assert second[3]["tool_call_id"] == "c1"
    assert second[3]["name"] == "search_papers"
    assert json.loads(second[3]["content"])["count"] == 2
    for request in llm.requests:
        assert request["tool_choice"] == "auto"
        assert {t["function"]["name"] for t in request["tools"]} >= {"search_papers"}


def test_follow_up_sees_the_conversation_and_its_known_papers(fake_llm):
    # A chat follow-up: the model answers from the earlier turn, without calling a tool.
    llm = fake_llm([reply("As discussed, GAT [W2766453196] uses attention.")])
    history = [
        {"role": "user", "content": "what is GAT?"},
        {"role": "assistant", "content": "GAT ... [W2766453196]"},
    ]
    known = [
        Paper(openalex_id="https://openalex.org/W2766453196", title="Graph Attention Networks")
    ]
    steps: list[str] = []
    result = asyncio.run(
        loop.run_tool_agent(
            "explain it simply",
            on_step=steps.append,
            settings=settings(),
            history=history,
            known_papers=known,
        )
    )

    sent = llm.requests[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[1:3] == history and sent[3]["content"] == "explain it simply"
    assert [p.title for p in result.sources] == ["Graph Attention Networks"]  # verified
    assert result.unverified_ids == []
    assert steps[0] == "Conversation context: 1 recent turn(s), 1 known paper(s)"


def test_answer_citations_are_normalized(fake_llm):
    fake_llm(
        [
            reply(calls=[tool_call("c1", "search_papers", query="graph attention")]),
            reply("GAT and HAN [W2766453196, W2911286998]."),
        ]
    )
    result, _ = run("q")
    assert result.answer == "GAT and HAN [W2766453196] [W2911286998]."
    assert len(result.sources) == 2 and result.unverified_ids == []


def test_mislabeled_citation_is_reported(fake_llm):
    fake_llm(
        [
            reply(calls=[tool_call("c1", "search_papers", query="graph attention")]),
            reply("See *Deep Residual Learning for Images* [W2766453196]."),
        ]
    )
    result, steps = run("q")

    # The ID is real (a source), but the title written next to it is another paper's.
    assert [p.title for p in result.sources] == ["Graph Attention Networks"]
    (m,) = result.mislabeled
    assert (m.paper_id, m.reason, m.title) == ("W2766453196", "title", "Graph Attention Networks")
    assert steps[-2] == "Grounding check: 1 cited paper(s) verified, 0 unverified, 1 mislabeled"
    assert steps[-1].startswith('  ! W2766453196: labelled "Deep Residual Learning for Images"')


def test_parallel_tool_calls_keep_their_order(fake_llm):
    llm = fake_llm(
        [
            reply(
                calls=[
                    tool_call("a", "get_paper", paper_id="W4200000042"),
                    tool_call("b", "search_papers", query="x"),
                ]
            ),
            reply("Done [W4200000042]."),
        ]
    )
    result, steps = run("q")

    tool_msgs = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]  # same order as requested
    assert steps[1] == "Tool selection: 2 call(s)"
    assert [p.title for p in result.sources] == ["Looked up"]
    assert result.unverified_ids == []


def test_direct_answer_without_tools(fake_llm):
    llm = fake_llm([reply("No papers needed.")])
    result, steps = run("hi")

    assert len(llm.requests) == 1
    assert result.answer == "No papers needed."
    assert result.sources == [] and result.unverified_ids == []
    assert steps == [
        "\n--- Agent step 1/4 ---",
        "No tool call -> final answer.",
        "Grounding check: 0 cited paper(s) verified, 0 unverified",
    ]


def test_step_limit_stops_the_loop(fake_llm):
    # The model never stops asking for tools.
    llm = fake_llm([reply(calls=[tool_call("c", "search_papers", query="x")])])
    result, steps = run("q", s=Settings(max_agent_steps=2, agent_default_limit=5))

    assert len(llm.requests) == 2
    assert result.answer.startswith("Stopped: reached MAX_AGENT_STEPS")
    assert result.sources == []
    assert "\n--- Agent step 2/2 ---" in steps
    assert not any(s.startswith("Grounding check") for s in steps)


def test_many_steps_fit_inside_langgraphs_recursion_limit(fake_llm):
    # 15 steps = 30+ node runs: LangGraph's default limit (25) would raise
    # GraphRecursionError. Our own step limit must be the one that stops the run.
    llm = fake_llm([reply(calls=[tool_call("c", "search_papers", query="x")])])
    result, _ = run("q", s=Settings(max_agent_steps=15, agent_default_limit=5))

    assert len(llm.requests) == 15
    assert result.answer.startswith("Stopped: reached MAX_AGENT_STEPS")


def test_graph_shape():
    graph = loop.agent_graph().get_graph()
    edges = {(e.source, e.target) for e in graph.edges}
    assert edges == {
        ("__start__", "llm"),
        ("llm", "tools"),
        ("llm", "ground"),
        ("tools", "llm"),
        ("tools", "finish"),
        ("tools", "out_of_steps"),
        ("finish", "ground"),
        ("ground", "__end__"),
        ("out_of_steps", "__end__"),
    }


def _start_tokens() -> int:
    return estimate_tokens(
        [{"role": "system", "content": AGENT_PROMPT}, {"role": "user", "content": "q"}]
    )


def test_history_too_long_wraps_up_with_a_grounded_answer(fake_llm):
    # Budget: the first request fits, but not one more full search result.
    llm = fake_llm(
        [
            reply(calls=[tool_call("c1", "search_papers", query="graph attention")]),
            reply("From what I found: GAT [W2766453196]."),  # the wrap-up answer
        ]
    )
    s = Settings(
        max_agent_steps=8, agent_default_limit=5, agent_max_input_tokens=_start_tokens() + 100
    )
    result, steps = run("q", s=s)

    assert len(llm.requests) == 2
    finish = llm.requests[1]
    assert finish["tool_choice"] == "none"  # it must answer, not call tools
    assert finish["messages"][-1]["content"] == AGENT_FINISH_PROMPT
    shortened = json.loads(finish["messages"][-2]["content"])  # the search result
    assert "note" in shortened and "abstract" not in shortened["papers"][0]

    assert "\n--- Wrapping up: the history is at its size limit ---" in steps
    assert result.answer == "From what I found: GAT [W2766453196]."
    assert [p.title for p in result.sources] == ["Graph Attention Networks"]


def test_older_tool_results_are_shortened_before_sending(fake_llm):
    script = [
        reply(calls=[tool_call("c1", "search_papers", query="a")]),
        reply(calls=[tool_call("c2", "search_papers", query="b")]),
        reply("done [W2766453196]"),
    ]
    # Run 1, roomy budget: see the full third request.
    full = fake_llm(list(script))
    run("q")
    third = full.requests[2]["messages"]
    # Run 2, budget: exactly enough once the FIRST result is shortened.
    first_shortened = list(third)
    first_shortened[3] = {**third[3], "content": shorten_tool_result(third[3]["content"])}
    s = Settings(max_agent_steps=4, agent_default_limit=5)
    s = s.model_copy(update={"agent_max_input_tokens": estimate_tokens(first_shortened)})

    llm = fake_llm(list(script))
    result, steps = run("q", s=s)

    sent = llm.requests[2]["messages"]
    assert sent[3]["content"] == first_shortened[3]["content"]  # older result: shortened
    assert sent[5]["content"] == third[5]["content"]  # latest result: complete
    assert any(st.startswith("History shortened: 1 older tool result(s)") for st in steps)
    assert result.answer == "done [W2766453196]"  # still answered by the normal llm node


def test_tool_errors_go_back_to_the_model(fake_llm):
    llm = fake_llm([reply(calls=[tool_call("c", "no_such_tool")]), reply("ok")])
    run("q")

    tool_msg = llm.requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert "Unknown tool" in json.loads(tool_msg["content"])["error"]
