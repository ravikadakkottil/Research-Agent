"""
Grounding check for the agent's free-text answer.

The pipeline's summary is validated JSON that can only cite retrieved papers.
The agent writes free Markdown, so "don't invent papers" was only a request in
the prompt, and it failed: one answer named Veličković's *Graph Attention
Networks* but gave the ID and abstract of *Heterogeneous Graph Attention
Network*.

So the contract is now:
  1. the prompt asks the agent to cite every paper as [W123] (an OpenAlex ID
     copied from a tool result)
  2. the tools record every paper they returned (AgentTools.seen)
  3. after the answer, THIS module checks every cited ID:
       returned by a tool -> a source, listed with its REAL title/year/citations
                             (a wrong label in the text becomes visible next to it)
       never returned     -> "unverified" (made up, or from memory)

What it cannot catch: papers named WITHOUT an ID. The prompt forbids that, and
the UI says when an answer cites nothing.

check_labels() closes a second gap: a REAL ID with the WRONG label. One answer wrote
"*Graph Convolutional Networks* (2017) [W2916106175]", but that ID is "Simplifying
Graph Convolutional Networks" (2019). The ID passes the check above; the label doesn't.
It looks at the text just before each ID (in a table: the whole row):
  year   the row's year cell, or the year nearest the ID, must be the paper's year, +-1
         (preprint vs. publication)
  title  an *italic* / **bold** / "quoted" title must mostly use the paper's title words,
         must not add as many other words as it shares (author names don't count), and
         must not be the exact title of a DIFFERENT paper the tools returned
It is deliberately cautious: a false warning on a correct answer would teach people to
ignore the warnings. Abbreviations ("GAT"), field labels ("*Year:*") and plain sentences
are not judged.
"""

from __future__ import annotations

import re
import unicodedata

from research_agent.models import CitationMismatch, Paper

# W followed by digits, bare or inside an OpenAlex URL ("openalex.org/W123").
OPENALEX_ID = re.compile(r"\bW\d{4,}\b")

LABEL_WINDOW = 120  # chars before an ID that may hold its title
YEAR_WINDOW = 60  # a year further away probably belongs to something else
YEAR_TOLERANCE = 1
# A whole number 1900-2099: not part of an ID (W2017...), a count (12,019) or a decimal.
_YEAR = re.compile(r"(?<![\w.,])(?:19|20)\d{2}(?!\w|[.,]\d)")
# *x*, **x**, "x", "x" (curly), _x_ ; one line, no nesting
_EMPHASIS = re.compile(
    r"\*\*([^*\n]+?)\*\*|\*([^*\n]+?)\*|\"([^\"\n]+?)\"|“([^”\n]+?)”|_([^_\n]+?)_"
)
_STOPWORDS = frozenset(
    "a an the of for in on and with to via by is are from using towards toward at as its "
    "into over under we our new".split()
)
MIN_LABEL_WORDS = 2  # one word is usually an abbreviation ("GAT", "BERT")
MIN_TITLE_OVERLAP = 0.5
MIN_EXTRA_WORDS = 2
_YEAR_CELL = re.compile(r"\s*\**\s*((?:19|20)\d{2})\s*\**\s*")  # a table cell that IS a year


# --- citation format -------------------------------------------------------------------
# LLMs don't always write "[W123]" as asked. Seen in a live deep-research report:
#   "[Therapeutic genome editing ... (2016) [W2260024370]]"   the whole citation wrapped
#   "[W2073217307, W3015140168, W4402439666]"                  several IDs in one bracket
# The checks find IDs anywhere, but the UI links only "[W123]", so these showed as plain
# text, and an unverified ID inside a list wasn't marked red in place.
_WRAPPED = re.compile(r"\[((?:[^\[\]\n]*\[W\d{4,}\])+[^\[\]\n]*)\]")  # [text [W1]; text [W2]]
_ID_LIST = re.compile(r"\[(W\d{4,}(?:\s*[,;]\s*W\d{4,})+)\]")  # [W1, W2; W3]


def normalize_citations(text: str) -> str:
    """One ID per bracket, no brackets around a whole citation: '[W1]' only."""
    if not text:
        return text
    text = _WRAPPED.sub(lambda m: m.group(1), text)
    return _ID_LIST.sub(
        lambda m: " ".join(f"[{i}]" for i in re.split(r"\s*[,;]\s*", m.group(1))), text
    )


def cited_ids(answer: str) -> list[str]:
    """OpenAlex IDs mentioned in the answer, in order of first appearance."""
    return list(dict.fromkeys(OPENALEX_ID.findall(answer or "")))


def check_citations(answer: str, seen: dict[str, Paper]) -> tuple[list[Paper], list[str]]:
    """Split the answer's IDs into (sources the tools returned, unverified IDs)."""
    sources, unverified = [], []
    for paper_id in cited_ids(answer):
        if paper_id in seen:
            sources.append(seen[paper_id])
        else:
            unverified.append(paper_id)
    return sources, unverified


# --- labels ---------------------------------------------------------------------------


def _words(text: str) -> set[str]:
    """Significant, comparable words: lowercase, no accents, no stopwords, no plural s."""
    # Strip accents only ("Veličković" -> "velickovic"); every other non-ASCII character
    # SPLITS words, e.g. the non-breaking hyphen LLMs like to write ("Semi‑Supervised").
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c)).lower()
    words = set()
    for w in re.findall(r"[a-z0-9]+", plain):
        if w in _STOPWORDS:
            continue
        words.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return words


def _label(context: str) -> str | None:
    """The last emphasised or quoted span before the ID that looks like a title."""
    for groups in reversed(_EMPHASIS.findall(context)):
        span = next(g for g in groups if g).strip()
        if span.endswith(":"):  # a field label: "*OpenAlex ID:*"
            continue
        if len({w for w in _words(span) if not w.isdigit()}) >= MIN_LABEL_WORDS:
            return span  # (a bold year "**2017**" or a single word is skipped)
    return None


def _written_year(context: str, in_table: bool) -> int | None:
    """In a table row: its year cell ("| 2016 |", "| **2017** |"). Else the nearest year."""
    if in_table:
        cells = [_YEAR_CELL.fullmatch(cell) for cell in context.split("|")]
        if years := [m.group(1) for m in cells if m]:
            return int(years[-1])
    years = _YEAR.findall(context[-YEAR_WINDOW:])
    return int(years[-1]) if years else None


def _year_problem(context: str, paper: Paper, in_table: bool) -> CitationMismatch | None:
    written = _written_year(context, in_table)
    if written is None or paper.year is None:
        return None
    if abs(written - paper.year) <= YEAR_TOLERANCE:
        return None
    return CitationMismatch(
        paper_id="", reason="year", written=str(written), title=paper.title, year=paper.year
    )


def _title_problem(
    context: str, paper: Paper, other_titles: dict[frozenset[str], str]
) -> CitationMismatch | None:
    label = _label(context)
    if label is None or not paper.title:
        return None
    written, real = _words(label), _words(paper.title)
    common = written & real
    # Words the label adds that are neither in the title nor the authors' names: a label
    # naming ANOTHER paper ("Semi-Supervised Classification with GCNs" on the ID of
    # "Simplifying GCNs") adds several; a correct short label ("Simplifying GCNs") few.
    extra = written - real - _words(" ".join(paper.authors)) - {"et", "al"}
    other = other_titles.get(frozenset(written))
    wrong = (
        len(common) / len(written) < MIN_TITLE_OVERLAP
        or (len(extra) >= MIN_EXTRA_WORDS and len(extra) >= len(common))
        or (other is not None and frozenset(real) != frozenset(written))  # a swap
    )
    if not wrong:
        return None
    return CitationMismatch(
        paper_id="", reason="title", written=label, title=paper.title, year=paper.year
    )


def describe_mismatch(m: CitationMismatch) -> str:
    """One line for people: what was written, and what the ID really is."""
    real = f'"{m.title}" ({m.year})' if m.year else f'"{m.title}"'
    if m.reason == "year":
        return f"written as {m.written}, but this ID is {real}"
    return f'labelled "{m.written}", but this ID is {real}'


def check_labels(answer: str, seen: dict[str, Paper]) -> list[CitationMismatch]:
    """Real IDs whose year or title in the answer text doesn't fit (first problem per ID)."""
    other_titles = {frozenset(_words(p.title)): p.title for p in seen.values() if p.title}
    problems: dict[str, CitationMismatch] = {}
    previous_end = 0
    for match in OPENALEX_ID.finditer(answer or ""):
        paper_id, start = match.group(), match.start()
        line_start = answer.rfind("\n", 0, start) + 1
        # Only this ID's own label: stop at the line start or the previous ID. A table
        # row is one paper, so all of it counts (title and year are in other cells);
        # in prose only the text just before the ID does.
        context = answer[max(line_start, previous_end) : start]
        in_table = answer[line_start:start].lstrip().startswith("|")
        if not in_table:
            context = context[-LABEL_WINDOW:]
        previous_end = match.end()
        paper = seen.get(paper_id)
        if paper is None or paper_id in problems:
            continue  # unknown IDs are check_citations' job
        problem = _year_problem(context, paper, in_table) or _title_problem(
            context, paper, other_titles
        )
        if problem:
            problems[paper_id] = problem.model_copy(update={"paper_id": paper_id})
    return list(problems.values())
