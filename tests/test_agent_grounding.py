"""Agent grounding: tools remember what they returned; cited IDs are checked against it."""

# Answer lines below are copied verbatim from live runs (table rows are long); wrapping
# them would change what the label check sees.
# ruff: noqa: E501

import asyncio

from research_agent.agent.grounding import (
    check_citations,
    check_labels,
    cited_ids,
    describe_mismatch,
    normalize_citations,
)
from research_agent.agent.tools import AgentTools
from research_agent.models import Paper

GAT = Paper(openalex_id="https://openalex.org/W2766453196", title="Graph Attention Networks")
HAN = Paper(
    openalex_id="https://openalex.org/W2911286998",
    title="Heterogeneous Graph Attention Network",
    abstract="x" * 2000,
)


def test_cited_ids_in_order_without_duplicates():
    answer = "GAT [W2766453196] and HAN (https://openalex.org/W2911286998); again [W2766453196]."
    assert cited_ids(answer) == ["W2766453196", "W2911286998"]
    assert cited_ids("no ids, not even W12 or WORD") == []


def test_check_citations_splits_verified_and_unverified():
    seen = {"W2766453196": GAT}
    sources, unverified = check_citations("GAT [W2766453196], made up [W1234567]", seen)
    assert sources == [GAT]
    assert unverified == ["W1234567"]


def _p(wid: str, title: str, year: int, authors: list[str] | None = None) -> Paper:
    return Paper(
        openalex_id=f"https://openalex.org/{wid}", title=title, year=year, authors=authors or []
    )


# Real papers and answer lines from live agent runs (2026-11-25).
REAL_SEEN = {
    p.openalex_id.rsplit("/", 1)[1]: p
    for p in [
        GAT.model_copy(update={"year": 2017, "authors": ["Petar Veličković", "Yoshua Bengio"]}),
        HAN.model_copy(update={"year": 2019}),
        _p(
            "W2916106175",
            "Simplifying Graph Convolutional Networks",
            2019,
            ["Felix Wu", "Tianyi Zhang"],
        ),
        _p("W3153880451", "Sparse Graph Attention Networks", 2021),
        _p("W1662382123", "Spectral Networks and Locally Connected Networks on Graphs", 2013),
        _p("W637153065", "Deep Convolutional Networks on Graph-Structured Data", 2015),
        _p(
            "W2104290444",
            "Manifold Regularization: A Geometric Framework for Learning from Labeled and Unlabeled Examples",
            2006,
        ),
        _p("W1501856433", "A new model for learning in graph domains", 2006),
        _p("W2064675550", "Long Short-Term Memory", 1997),
        _p("W3171970564", "How Attentive are Graph Attention Networks?", 2022),
        _p(
            "W2095705004", "Dropout: a simple way to prevent neural networks from overfitting", 2014
        ),
        _p("W2116341502", "The Graph Neural Network Model", 2008),
        _p("W2626778328", "Attention Is All You Need", 2017),
        _p(
            "W2963341956",
            "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            2019,
        ),
        _p(
            "W2896457183",
            "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            2018,
        ),
    ]
}

CORRECT_LINES = """
| **2017** | *Graph Attention Networks* [W2766453196] | The original GAT paper that introduced masked self‑attention layers. |
| **2019** | *Heterogeneous Graph Attention Network* [W2911286998] | Extends GAT to heterogeneous graphs. |
| **2022** | *How Attentive are Graph Attention Networks?* [W3171970564] | Analyzes the attention patterns of GATs. |
| **2008** | *The Graph Neural Network Model* [W2116341502] | Introduced the idea of learning representations on graphs. |
| **2014** | *Dropout: a simple way to prevent neural networks from overfitting* [W2095705004] | Dropout is employed in GAT. |
**Attention Is All You Need**
*Year:* 2017
*OpenAlex ID:* **[W2626778328]**
| 1 | BERT: Pre‑training of Deep Bidirectional Transformers for Language Understanding | 2019 | 101 311 | **[W2963341956]** |
| 2 | BERT: Pre‑training of Deep Bidirectional Transformers for Language Understanding | 2018 | 84 293 | **[W2896457183]** |
GAT [W2766453196] uses attention; Graph Attention Networks (2018) [W2766453196] is the ICLR version.
Since 2015 graph networks have grown fast, and the attention-based ones started with [W2766453196].
| 2017 | **Graph Attention Networks** – Petar Veličković et al. | [W2766453196] | The original GAT paper that introduced masked self‑attention on graph nodes |
| 2021 | **Sparse Graph Attention Networks** – Yang Ye & Shihao Ji | [W3153880451] | Addresses scalability of GAT by sparsifying attention weights |
| 2013 | **Spectral Networks and Locally Connected Networks on Graphs** – Joan Bruna et al. | [W1662382123] | Developed spectral graph convolutions |
| 2015 | **Deep Convolutional Networks on Graph‑Structured Data** – Mikael Henaff et al. | [W637153065] | Extended convolutional neural networks to irregular graph domains |
| 1997 | **Long Short‑Term Memory** – Sepp Hochreiter & Jürgen Schmidhuber | [W2064675550] | Provides the LSTM architecture |
| 2006 | **Manifold Regularization: A Geometric Framework for Learning from Labeled and Unlabeled Examples** – Mikhail Belkin et al. | [W2104290444] | Provides the manifold assumption |
| 2006 | **A new model for learning in graph domains** – Marco Gori et al. | [W1501856433] | Early work on learning with graph structures, influencing GNNs from 2008 on |
A short label is fine: *Simplifying GCNs* (Wu et al.) [W2916106175], and so is **Graph Attention Networks (Veličković et al.)** [W2766453196].
"""


def test_correct_labels_raise_no_warnings():
    assert check_labels(CORRECT_LINES, REAL_SEEN) == []


def test_wrong_years_from_a_real_answer_are_caught():
    answer = (
        "| **2017** | *Graph Convolutional Networks* [W2916106175] | The most direct predecessor to GAT |\n"
        "| **2017** | *Long Short‑Term Memory* [W2064675550] | Provides the LSTM architecture |\n"
    )
    gcn, lstm = check_labels(answer, REAL_SEEN)

    assert (gcn.paper_id, gcn.reason, gcn.written, gcn.year) == (
        "W2916106175",
        "year",
        "2017",
        2019,
    )
    assert gcn.title == "Simplifying Graph Convolutional Networks"
    assert describe_mismatch(gcn) == (
        'written as 2017, but this ID is "Simplifying Graph Convolutional Networks" (2019)'
    )
    assert (lstm.paper_id, lstm.written, lstm.year) == ("W2064675550", "2017", 1997)


def test_second_live_run_mislabel_is_caught():
    # Same wrong ID, now with Kipf & Welling's real title; the year cell is far from the ID.
    row = (
        "| 2016 | **Semi‑Supervised Classification with Graph Convolutional Networks** – "
        "Thomas N. Kipf & Max Welling | [W2916106175] | Provides the GCN framework |"
    )
    (m,) = check_labels(row, REAL_SEEN)
    assert (m.paper_id, m.reason, m.written, m.year) == ("W2916106175", "year", "2016", 2019)

    # Without any year, the title alone gives it away (3 extra words vs 3 shared).
    prose = "**Semi‑Supervised Classification with Graph Convolutional Networks** [W2916106175]"
    (m,) = check_labels(prose, REAL_SEEN)
    assert (m.reason, m.title) == ("title", "Simplifying Graph Convolutional Networks")


def test_another_papers_title_on_an_id_is_caught():
    # The original grounding bug: GAT's name, HAN's ID. Both were returned by tools.
    (m,) = check_labels("the *Graph Attention Networks* paper [W2911286998]", REAL_SEEN)
    assert (m.reason, m.written, m.title) == (
        "title",
        "Graph Attention Networks",
        "Heterogeneous Graph Attention Network",
    )


def test_unrelated_title_is_caught_but_unknown_ids_are_left_to_check_citations():
    answer = (
        "*Deep Residual Learning for Image Recognition* [W2766453196] and *Some Paper* [W1234567]"
    )
    (m,) = check_labels(answer, REAL_SEEN)
    assert (m.paper_id, m.reason) == ("W2766453196", "title")


def test_each_id_is_reported_once_and_only_its_own_label_counts():
    answer = (
        "*Graph Attention Networks* (2017) [W2766453196], then (2012) [W2766453196] [W2911286998]"
    )
    (m,) = check_labels(answer, REAL_SEEN)
    # The second GAT mention is wrong; HAN has no label of its own (the year before it
    # belongs to the previous ID), so it isn't judged.
    assert (m.paper_id, m.written) == ("W2766453196", "2012")


# --- citation format (strings from a live deep-research report, 2026-11-29) ------------


def test_wrapped_citations_lose_their_outer_brackets():
    wrapped = (
        "could enhance in‑vivo editing [Therapeutic genome editing by combined viral and "
        "non‑viral delivery of CRISPR system components in vivo (2016) [W2260024370]]."
    )
    assert normalize_citations(wrapped) == (
        "could enhance in‑vivo editing Therapeutic genome editing by combined viral and "
        "non‑viral delivery of CRISPR system components in vivo (2016) [W2260024370]."
    )
    two = (
        "[CRISPR/Cas9 Delivery Systems to Enhance Gene Editing Efficiency (2025) [W4410119703]; "
        "Strategies for nonviral nanoparticle‑based delivery of CRISPR/Cas9 therapeutics (2019) [W2989975297]]"
    )
    assert normalize_citations(two) == (
        "CRISPR/Cas9 Delivery Systems to Enhance Gene Editing Efficiency (2025) [W4410119703]; "
        "Strategies for nonviral nanoparticle‑based delivery of CRISPR/Cas9 therapeutics (2019) [W2989975297]"
    )


def test_id_lists_become_one_bracket_per_id():
    listed = "nanoparticles [W2073217307, W3015140168, W4402439666, W4410823748]."
    assert normalize_citations(listed) == (
        "nanoparticles [W2073217307] [W3015140168] [W4402439666] [W4410823748]."
    )
    assert (
        normalize_citations("risks [W3043842501; W4410119703]")
        == "risks [W3043842501] [W4410119703]"
    )


def test_correct_citations_and_other_brackets_are_left_alone():
    for text in (
        "Graph Attention Networks (2017) [W2766453196] and HAN [W2911286998].",
        "[W1000001] [W1000002]",
        "a [Markdown link](https://example.org) and [a note] and [W12]",  # W12: not an ID
        "",
    ):
        assert normalize_citations(text) == text


def test_normalized_text_lets_the_label_check_see_the_year():
    # Wrapped, the year sat inside a bracket with the ID; normalized, it's an ordinary label.
    text = normalize_citations("[Long Short‑Term Memory (2017) [W2064675550]]")
    (m,) = check_labels(text, REAL_SEEN)
    assert (m.paper_id, m.written, m.year) == ("W2064675550", "2017", 1997)


class FakeOpenAlex:
    async def search_works(self, query, *, per_page):
        return [GAT, HAN]

    async def get_work(self, paper_id):
        return {
            "id": "https://openalex.org/W42",
            "display_name": "Looked up",
            "referenced_works": [],
        }

    async def get_citing_works(self, paper_id, limit):
        return []

    async def get_referenced_works(self, paper_id, limit):
        return []


def test_tools_remember_results_and_show_short_ids_and_abstracts():
    tools = AgentTools(FakeOpenAlex(), default_limit=5)

    async def go():
        search = await tools.search_papers("graph attention")
        await tools.get_paper("W42")
        return search

    search = asyncio.run(go())

    assert set(tools.seen) == {"W2766453196", "W2911286998", "W42"}
    first, second = search["papers"]
    assert first["openalex_id"] == "W2766453196"  # the exact form the agent must cite
    assert len(second["abstract"]) == 300  # short abstract: what the paper is ABOUT
    assert "similarity" not in first  # pipeline-only fields stay out of the LLM context
