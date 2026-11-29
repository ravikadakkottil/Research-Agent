"""
Data shapes used across the app, as Pydantic models.

Why models instead of plain dicts?
  - paper.title instead of paper.get("title"): typos fail loudly, editors autocomplete.
  - LLM output is VALIDATED: if the model forgets a key or returns the wrong
    type, you get a clear error instead of a KeyError three functions later.
  - model_dump() / model_dump_json() convert back to dict / JSON for prompts and output.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# The three retrieval perspectives. Literal = only these exact strings are allowed.
# cited_by_top = found by citation expansion: cited by several of the best candidates.
RetrievalReason = Literal["relevant", "recent", "highly_cited", "cited_by_top"]

# Extra phrasings searched per question (each costs one OpenAlex search).
MAX_ALTERNATIVE_QUERIES = 2


# ---------------------------------------------------------------------------
# Papers
# ---------------------------------------------------------------------------
class Paper(BaseModel):
    """One scholarly work, simplified from OpenAlex's large payload."""

    openalex_id: str | None = None
    title: str | None = None
    year: int | None = None
    cited_by_count: int = 0
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    doi: str | None = None
    abstract: str = ""
    # Which bucket(s) found this paper. Filled during deduplication.
    retrieval_reasons: list[RetrievalReason] = Field(default_factory=list)
    # Meaning-match with the question (cosine, ~0..1). Filled by the semantic rerank.
    similarity: float | None = None
    # Citation expansion: how many of the top candidates cite this paper.
    cocited_by: int | None = None
    # OpenAlex IDs this paper cites (short form, W123). Internal input for citation
    # expansion; exclude=True keeps it out of API responses / JSON output.
    referenced_works: list[str] = Field(default_factory=list, exclude=True)
    # True when ONLY the Europe PMC search found it (no OpenAlex bucket did).
    europepmc_only: bool = False


# ---------------------------------------------------------------------------
# LLM #1 output: the search plan
# ---------------------------------------------------------------------------
class QueryPlan(BaseModel):
    """What the planning LLM returns for a user question."""

    # Three query shapes, because OpenAlex search requires EVERY word to match:
    #   search_query        3-6 keywords, full-text RELEVANCE search (forgiving: long
    #                       papers contain most words somewhere)
    #   core_query          2-4 words naming the topic, for the STRICT title+abstract
    #                       searches; one padding word ("stability", "deep learning")
    #                       would knock out a landmark paper that doesn't use it
    #   alternative_queries other names the field uses ("fake news" for
    #                       "misinformation"), so landmarks written in different
    #                       vocabulary are still found
    search_query: str = Field(min_length=1, description="3-6 academic keywords")
    core_query: str = ""  # empty -> falls back to search_query
    alternative_queries: list[str] = Field(default_factory=list)
    reason: str = ""

    # Option 1 — the USER stated a time range ("since 2020", "last 5 years").
    # user_time_phrase must be copied word-for-word from the question; Python
    # checks that, so the LLM cannot invent a time range the user never asked for.
    user_time_phrase: str | None = None
    user_from_year: int | None = None

    # Option 2 — the LLM's judgement of how fast this field moves.
    suggested_recent_years: int | None = None
    time_reason: str = ""

    # Biology / medicine / health topic -> also search Europe PMC (Step 5c).
    biomedical: bool = False

    @field_validator("core_query", "search_query")
    @classmethod
    def _strip(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("alternative_queries")
    @classmethod
    def _clean_alternatives(cls, values: list[str]) -> list[str]:
        """Strip, drop blanks/duplicates, cap the count (LLMs over-deliver; don't fail)."""
        seen: set[str] = set()
        cleaned = []
        for value in values:
            value = " ".join(value.split())
            if value and value.lower() not in seen:
                seen.add(value.lower())
                cleaned.append(value)
        return cleaned[:MAX_ALTERNATIVE_QUERIES]

    @property
    def strict_query(self) -> str:
        """Query for the title+abstract buckets."""
        return self.core_query or self.search_query

    @property
    def alternatives(self) -> list[str]:
        """
        Alternative phrasings worth an extra search. Dropped:
          - the core query again ("retrieval-augmented generation" vs "... augmented ...")
          - a SUPERSET of the core words ("CRISPR Cas9 system" vs "CRISPR Cas9"):
            every word must match, so it can only return a subset of the core's results
          - a lone short abbreviation ("ICI"): too ambiguous across fields
        """
        core_words = _words(self.strict_query)
        kept = []
        for query in self.alternative_queries:
            words = _words(query)
            if not words or words >= core_words:
                continue
            if len(words) == 1 and len(next(iter(words))) <= 3:
                continue
            kept.append(query)
        return kept

    def describe(self) -> str:
        """One-line summary for logs and eval reports."""
        parts = [f"relevance: {self.search_query}", f"core: {self.strict_query}"]
        if self.alternatives:
            parts.append("alt: " + " / ".join(self.alternatives))
        return " | ".join(parts)


def _words(text: str) -> set[str]:
    """Lowercase word set; hyphens and punctuation split words."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class RecentWindow(BaseModel):
    """The final decision on what counts as 'recent' for this question."""

    from_year: int
    source: Literal["user", "field_pace", "default"]
    explanation: str


# ---------------------------------------------------------------------------
# LLM #2 output: the research synthesis
# ---------------------------------------------------------------------------
class PaperUsed(BaseModel):
    title: str
    year: int | None = None
    why_relevant: str = ""


class ResearchSummary(BaseModel):
    answer: str
    foundational_findings: list[str] = Field(default_factory=list)
    recent_developments: list[str] = Field(default_factory=list)
    evolution_of_the_field: str = ""
    papers_used: list[PaperUsed] = Field(default_factory=list)
    gaps_or_cautions: str = ""


# ---------------------------------------------------------------------------
# Retrieval stage result (steps 1-4, before synthesis)
# ---------------------------------------------------------------------------
class ReadingList(BaseModel):
    query_plan: QueryPlan
    recent_window: RecentWindow
    bucket_counts: dict[str, int]
    candidates: list[Paper]  # every unique paper retrieved (with similarity if reranked)
    # Candidates that passed the semantic rerank; None = rerank skipped.
    shortlist: list[Paper] | None = None
    papers: list[Paper]  # the balanced final selection
    # What the Europe PMC search did: "ok (25 papers)", "skipped (...)", "failed (...)", "off".
    europepmc_status: str | None = None

    @property
    def selection_pool(self) -> list[Paper]:
        """What selection chose from: the shortlist if reranked, else all candidates."""
        return self.shortlist if self.shortlist is not None else self.candidates


# ---------------------------------------------------------------------------
# Deep research (deep.py)
# ---------------------------------------------------------------------------
class SubQuestion(BaseModel):
    """One focused part of a broad question, researched on its own."""

    aspect: str = ""  # short section name: "Delivery vectors"
    # Self-contained: the sub-researcher sees ONLY this, never the original question.
    question: str = Field(min_length=3)
    purpose: str = ""  # what this part adds to the whole answer


class DeepPlan(BaseModel):
    """What the deep-research planner LLM returns."""

    sub_questions: list[SubQuestion] = Field(min_length=1)
    reason: str = ""


class SubFinding(BaseModel):
    """One sub-question's research: its reading list, or why it failed."""

    index: int  # position in the plan (results arrive in any order)
    sub: SubQuestion
    reading: ReadingList | None = None
    error: str | None = None


class DeepReadingList(BaseModel):
    """All sub-questions' reading lists, merged without duplicates."""

    question: str
    plan: DeepPlan
    findings: list[SubFinding]  # in plan order
    papers: list[Paper]  # every sub-question's selected papers, each paper once
    candidates: list[Paper]  # every retrieved candidate, each paper once
    # paper_identity -> indices of the sub-questions that selected it
    sections_of: dict[str, list[int]] = Field(default_factory=dict)

    def as_reading_list(self) -> ReadingList:
        """One combined ReadingList, so the eval metrics can score deep mode unchanged."""
        done = [f.reading for f in self.findings if f.reading is not None]
        counts: dict[str, int] = {}
        for reading in done:
            for bucket, n in reading.bucket_counts.items():
                counts[bucket] = counts.get(bucket, 0) + n
        shortlists = [r.shortlist for r in done]
        return ReadingList(
            query_plan=QueryPlan(
                search_query=" | ".join(f.sub.question for f in self.findings),
                reason="deep research: one search per sub-question",
            ),
            recent_window=done[0].recent_window,
            bucket_counts=counts,
            candidates=self.candidates,
            shortlist=(
                None
                if any(s is None for s in shortlists)
                else _unique([p for s in shortlists for p in s or []])
            ),
            papers=self.papers,
            europepmc_status="; ".join(r.europepmc_status or "off" for r in done),
        )


class SectionDraft(BaseModel):
    """What a section writer LLM returns."""

    text: str = Field(min_length=1)  # Markdown; papers cited as [W123]
    key_points: list[str] = Field(default_factory=list)


class ReportFrame(BaseModel):
    """What the assemble LLM returns: everything around the sections."""

    title: str = Field(min_length=1)
    introduction: str = ""
    connections: str = ""  # how the sections relate (the cross-section synthesis)
    open_problems: list[str] = Field(default_factory=list)


class ReportSection(BaseModel):
    index: int
    aspect: str
    question: str
    text: str = ""  # Markdown with [W123] citations; empty if it couldn't be written
    key_points: list[str] = Field(default_factory=list)
    papers: list[Paper] = Field(default_factory=list)  # what the writer was given
    error: str | None = None  # research or writing failed
    unverified_ids: list[str] = Field(default_factory=list)  # cited, but not in `papers`


class DeepReport(BaseModel):
    """The deep-research result: a sectioned report with checked citations."""

    question: str
    title: str
    introduction: str = ""
    sections: list[ReportSection]
    connections: str = ""
    open_problems: list[str] = Field(default_factory=list)
    sources: list[Paper] = Field(default_factory=list)  # cited papers that were retrieved
    unverified_ids: list[str] = Field(default_factory=list)
    mislabeled: list[CitationMismatch] = Field(default_factory=list)
    paper_count: int = 0  # unique papers across all sections
    # The step-1 retrieval behind the report (~100 candidates with abstracts): kept for
    # Python callers and tests, left out of API responses.
    reading: DeepReadingList | None = Field(default=None, exclude=True)

    def to_markdown(self) -> str:
        """The whole report as one Markdown document (CLI, copy-paste)."""
        parts = [f"# {self.title}", self.introduction]
        for s in self.sections:
            parts.append(f"## {s.index + 1}. {s.aspect or s.question}")
            parts.append(s.text or f"*This section couldn't be written: {s.error}*")
        if self.connections:
            parts += ["## How the parts connect", self.connections]
        if self.open_problems:
            parts += ["## Open problems", "\n".join(f"- {p}" for p in self.open_problems)]
        return "\n\n".join(p for p in parts if p)


def _unique(papers: list[Paper]) -> list[Paper]:
    from research_agent.retrieval.selection import paper_identity  # no import cycle

    seen: dict[str, Paper] = {}
    for p in papers:
        seen.setdefault(paper_identity(p), p)
    return list(seen.values())


# ---------------------------------------------------------------------------
# Whole pipeline result
# ---------------------------------------------------------------------------
class SearchResult(BaseModel):
    user_question: str
    query_plan: QueryPlan
    recent_window: RecentWindow
    bucket_counts: dict[str, int]
    unique_candidates: int
    papers: list[Paper]
    summary: ResearchSummary


# ---------------------------------------------------------------------------
# Tool-calling agent output
# ---------------------------------------------------------------------------
class CitationMismatch(BaseModel):
    """A real ID whose label in the answer doesn't fit it: wrong year or another title."""

    paper_id: str  # W123
    reason: Literal["year", "title"]
    written: str  # what the answer says next to the ID ("2017", "Graph Attention Networks")
    title: str | None = None  # what the ID really is
    year: int | None = None


class AgentResult(BaseModel):
    """The agent's free-text answer plus the grounding check of its citations."""

    answer: str  # Markdown, papers cited as [W123]
    # Papers the answer cites that a tool really returned (real title/year/citations).
    sources: list[Paper] = Field(default_factory=list)
    # IDs cited in the answer that no tool returned: invented or from memory.
    unverified_ids: list[str] = Field(default_factory=list)
    # Real IDs labelled with the wrong year or title in the answer text.
    mislabeled: list[CitationMismatch] = Field(default_factory=list)
