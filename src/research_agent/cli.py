"""
Terminal interface — the ONLY module that uses input() / print().

Usage:
    research-agent                       # pipeline mode, asks for a question
    research-agent "CRISPR since 2020"   # pipeline mode, question as argument
    research-agent --agent "..."         # tool-calling agent mode
    research-agent --no-cache "..."      # always hit OpenAlex (skip the cache)
    research-agent --clear-cache         # delete cached OpenAlex responses
    research-agent --graph               # print the pipeline graph (Mermaid), exit
    research-agent --graph agent         # print the agent graph (Mermaid), exit
    research-agent --deep "..."          # deep research: a sectioned report (1-2 min)
    research-agent --graph deep          # print the deep-research graph (Mermaid), exit
    python -m research_agent ...         # same as research-agent
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from groq import APIStatusError
from pydantic import ValidationError

from research_agent.agent.grounding import describe_mismatch
from research_agent.agent.loop import agent_graph, run_tool_agent
from research_agent.cache import ResponseCache
from research_agent.config import Settings, get_settings
from research_agent.deep import DeepResearchError, deep_graph, run_deep_research
from research_agent.embeddings import EmbeddingError
from research_agent.llm import EmptyAnswerError, LLMOutputError, describe_llm_limit
from research_agent.pipeline import run_paper_search, search_graph
from research_agent.sources.openalex import OpenAlexRateLimitError
from research_agent.tracing import flush_tracing

RULE = "=" * 60


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="research-agent",
        description="Find relevant, influential and recent papers and summarize them.",
    )
    parser.add_argument("question", nargs="*", help="research question (prompted if omitted)")
    parser.add_argument(
        "--agent",
        action="store_true",
        help="use the tool-calling agent (LLM chooses tools) instead of the fixed pipeline",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="deep research: split the question, research each part, write a sectioned "
        "report (1-2 min, ~20-25k LLM tokens)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="skip the OpenAlex + LLM caches (fresh results)"
    )
    parser.add_argument(
        "--clear-cache", action="store_true", help="delete cached OpenAlex + LLM responses, exit"
    )
    parser.add_argument(
        "--graph",
        nargs="?",
        const="search",  # bare --graph = the pipeline, as before
        choices=["search", "agent", "deep"],
        help="print the pipeline (default) or agent graph as Mermaid, exit",
    )
    return parser.parse_args(argv)


def _clear_cache(settings: Settings) -> None:
    for name in ("openalex.sqlite", "europepmc.sqlite", "llm.sqlite", "embeddings.sqlite"):
        path = settings.cache_dir / name
        cache = ResponseCache(path, ttl_seconds=0)
        cache.clear()
        cache.close()
        print(f"Cleared cache: {path}")


def _print_checks(sources, unverified_ids, mislabeled) -> None:
    print(f"\n{RULE}\nSOURCES (checked against the papers that were retrieved)\n{RULE}")
    for p in sources:
        print(f"- {p.title} ({p.year}) · cited by {p.cited_by_count} · {p.openalex_id}")
    if not sources:
        print("- none: the text cites no retrieved papers (general background only)")
    if unverified_ids:
        print(f"! Unverified IDs (not among the papers given): {', '.join(unverified_ids)}")
    for m in mislabeled:
        print(f"! Check label: {m.paper_id} is {describe_mismatch(m)}")


async def _run(question: str, *, agent: bool, deep: bool, settings: Settings) -> None:
    if deep:
        report = await run_deep_research(question, on_step=print, settings=settings)
        print(f"\n{RULE}\nREPORT\n{RULE}\n{report.to_markdown()}")
        _print_checks(report.sources, report.unverified_ids, report.mislabeled)
        return
    if agent:
        result = await run_tool_agent(question, on_step=print, settings=settings)
        print(f"\n{RULE}\nFINAL ANSWER\n{RULE}\n{result.answer}")
        _print_checks(result.sources, result.unverified_ids, result.mislabeled)
        return

    print()
    result = await run_paper_search(question, on_step=print, settings=settings)
    output = result.model_dump(mode="json", exclude={"papers"})
    output["paper_count"] = len(result.papers)
    print(f"\n{RULE}\nFINAL STRUCTURED RESULT\n{RULE}")
    print(json.dumps(output, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.graph:
        # Paste into https://mermaid.live (or a Markdown file) to see the diagram.
        graphs = {"search": search_graph, "agent": agent_graph, "deep": deep_graph}
        graph = graphs[args.graph]()
        print(graph.get_graph().draw_mermaid())
        return 0
    # Windows terminals can choke on emoji / non-ASCII titles; replace instead of crashing.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    try:
        settings = get_settings()
        if args.no_cache:
            # model_copy: same settings, one value changed (the original stays untouched)
            settings = settings.model_copy(update={"cache_enabled": False})
        if args.clear_cache:
            _clear_cache(settings)
            return 0

        mode = (
            "Deep research"
            if args.deep
            else "Tool-calling agent"
            if args.agent
            else "Research paper search"
        )
        print(f"{RULE}\n{mode}\n{RULE}")
        question = (
            " ".join(args.question).strip() or input("\nEnter your research question: ").strip()
        )
        if not question:
            print("No question entered. Exiting.")
            return 1

        # asyncio.run: start the event loop, run our async code, close the loop.
        try:
            asyncio.run(_run(question, agent=args.agent, deep=args.deep, settings=settings))
        finally:
            flush_tracing()  # send buffered spans before the process exits
    except OpenAlexRateLimitError as exc:
        print(f"\n{exc}")
        return 1
    except LLMOutputError as exc:
        print(f"\nThe LLM returned an unexpected format. Try again.\n{exc}")
        return 1
    except (DeepResearchError, EmptyAnswerError) as exc:
        print(f"\n{exc}")
        return 1
    except APIStatusError as exc:  # Groq refused the request
        if (message := describe_llm_limit(exc)) is None:
            raise
        print(f"\n{message}")
        return 1
    except EmbeddingError as exc:
        print(f"\n{exc}\n(Daily Gemini quota? Set RERANK_ENABLED=false in .env to run without it.)")
        return 1
    except ValidationError as exc:  # e.g. GROQ_API_KEY missing from .env
        print(f"\nConfiguration error (check your .env):\n{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
