"""Command line: `paperqa-intellicat` (or `python -m paperqa_intellicat`).

    paperqa-intellicat ask "QUESTION" [--paper-dir DIR] [--settings NAME] [--llm ...] [--set k=v]
    paperqa-intellicat pqa [pqa arguments ...]
    paperqa-intellicat dossier DOI [--json]
    paperqa-intellicat field DOI [DOI ...] [--grouping lineage] [--json]

`ask` runs PaperQA's own agent over a folder of papers with Intellicat: records looked up when
evidence is gathered, the prompts, and the field brief. These are Python objects that `pqa`
cannot load from a settings file, so `ask` is the command-line way to use them; it takes the
same base settings (`--settings`) and overrides as `pqa`. `pqa` is PaperQA's own command line
with Intellicat added: the same commands and flags as `pqa`, e.g.
`paperqa-intellicat pqa --settings high_quality --parsing.multimodal false ask "..."`.
`dossier` shows the note a paper's
citation would carry; `field` shows the field brief for a set of papers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import get_config


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Settings overrides from --llm/--summary-llm/--embedding/--paper-dir and --set k=v."""
    out: dict[str, Any] = {}

    def put(dotted: str, value: Any) -> None:
        *path, leaf = dotted.split(".")
        node = out
        for key in path:
            node = node.setdefault(key, {})
        node[leaf] = value

    for flag, dotted in (
        ("llm", "llm"),
        ("summary_llm", "summary_llm"),
        ("embedding", "embedding"),
    ):
        if value := getattr(args, flag):
            put(dotted, value)
    if args.llm:
        put("agent.agent_llm", args.llm)
    put("agent.index.paper_directory", str(Path(args.paper_dir).resolve()))
    for item in args.set or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        put(key.strip(), _value(value))
    return out


def ask_settings(args: argparse.Namespace) -> Any:
    """PaperQA settings for `ask`: a base preset, the overrides, then the Intellicat layer."""
    from paperqa import Settings

    from .settings import intellicat_settings

    # "default" is PaperQA's built-in settings, which `from_name` only builds for its own CLI.
    named = args.settings not in {None, "", "default"}
    base = Settings.from_name(args.settings) if named else Settings()
    return intellicat_settings(base, grouping=args.grouping, **_overrides(args))


def _ask(args: argparse.Namespace) -> int:
    from paperqa.agents.main import agent_query

    settings = ask_settings(args)
    response = asyncio.run(
        agent_query(args.question, settings, agent_type=settings.agent.agent_type)
    )
    print(response.session.formatted_answer or response.session.answer)
    return 0


def pqa_main(argv: Sequence[str]) -> int:
    """PaperQA's `pqa` command line, with `intellicat_settings` applied to its settings.

    Mirrors `paperqa.agents.main` (same commands, defaults and settings flags, read by PaperQA's
    own CliSettingsSource) and adds only the Intellicat layer. Needed while PaperQA cannot load
    callbacks or a context serializer from a settings file.
    """
    from paperqa import Settings
    from paperqa.agents import (
        ask,
        build_index,
        configure_cli_logging,
        save_settings,
        search_query,
    )
    from pydantic_settings import CliSettingsSource

    from .settings import intellicat_settings

    parser = argparse.ArgumentParser(
        prog="paperqa-intellicat pqa", description="PaperQA CLI, with Intellicat"
    )
    parser.add_argument(
        "--settings", "-s", default="high_quality", help="named settings to use"
    )
    parser.add_argument(
        "--index", "-i", default="default", help="index name to search or create"
    )
    sub = parser.add_subparsers(title="commands", dest="command")
    sub.add_parser("view", help="view the chosen settings")
    sub.add_parser(
        "save", help="save the chosen settings (without the Intellicat layer)"
    ).add_argument("location", help="name or absolute path for the settings file")
    sub.add_parser("ask", help="ask a question of the index").add_argument("query")
    sub.add_parser("search", help="search the index").add_argument("query")
    sub.add_parser("index", help="build a search index").add_argument("directory")
    cli_settings = CliSettingsSource[argparse.ArgumentParser](
        Settings, root_parser=parser
    )
    if not argv:
        parser.print_help()
        return 2
    args, _ = parser.parse_known_args(list(argv))
    # As `Settings.from_name` does, with the settings flags read from `argv`: from_name itself
    # always reads sys.argv, which here starts with "pqa".
    preset = (
        {}
        if args.settings == "default"
        else Settings.from_name(args.settings).model_dump()
    )
    plain = Settings(**preset, _cli_settings_source=cli_settings(args=list(argv)))
    if args.command == "save":
        # Saved as PaperQA settings: the layer is added again when they are used here
        # (`paperqa-intellicat pqa -s <name> ask ...`); a file cannot hold its callbacks.
        save_settings(plain, args.location)
        return 0
    settings = intellicat_settings(plain)
    match args.command:
        case "ask":
            ask(args.query, settings)
        case "view":
            configure_cli_logging(settings)
            print(settings.model_dump_json(indent=2))
            if get_config().active:
                print(
                    "(plus, not shown: the Intellicat callbacks and context serializer)",
                    file=sys.stderr,
                )
        case "search":
            search_query(args.query, args.index, settings)
        case "index":
            build_index(args.index, args.directory, settings)
        case _:
            parser.print_help()
            return 2
    return 0


def _failure(e: Exception) -> str:
    status = getattr(getattr(e, "response", None), "status_code", None)
    return f"{type(e).__name__}{f' (HTTP {status})' if status else ''}"


def _dossier(args: argparse.Namespace) -> int:
    from .dossier import get_dossier
    from .notes import full_note

    try:
        d = asyncio.run(get_dossier(args.doi))
    except Exception as e:  # report, do not dump a traceback
        print(
            f"Could not fetch {args.doi} from Intellicat: {_failure(e)}.",
            file=sys.stderr,
        )
        return 1
    if d is None:
        print("INTELLICAT_API_KEY is not set.", file=sys.stderr)
        return 2
    if args.json:
        print(d.model_dump_json(indent=1))
    elif not d.found:
        print(f"Intellicat holds no record for {args.doi}.")
    else:
        print(
            full_note(d)
            or f"{d.paper.short if d.paper else args.doi}: no concern found."
        )
    return 0


def _field(args: argparse.Namespace) -> int:
    from .brief import render_brief
    from .field import field_of

    rep = asyncio.run(field_of(args.dois, grouping=args.grouping))
    if rep.failed:
        print(
            f"Could not fetch {len(rep.failed)} of {rep.papers} papers from Intellicat:"
            f" {', '.join(rep.failed)}.",
            file=sys.stderr,
        )
        if len(rep.failed) == rep.papers:
            return 1
    if args.json:
        print(rep.model_dump_json(indent=1))
        return 0
    print(
        f"{rep.covered}/{rep.papers} papers on record; contamination {rep.contamination:.3f}"
        f" ({rep.band}, {rep.profile})"
    )
    brief = render_brief(rep, {m.doi: [m.short] for m in rep.members})
    print(brief or "No strand of discredited work worth reporting.")
    return 0


def _settings_arguments(p: argparse.ArgumentParser) -> None:
    """The PaperQA settings `ask` builds on (they also decide which index)."""
    p.add_argument(
        "--paper-dir", default=".", help="folder of papers (default: current)"
    )
    p.add_argument("--settings", default=None, help="PaperQA preset to start from")
    p.add_argument("--llm", default=None, help="answer and agent model")
    p.add_argument("--summary-llm", default=None, help="evidence summary model")
    p.add_argument("--embedding", default=None, help="embedding model")
    p.add_argument(
        "--grouping", default=None, help="strand grouping (default: lineage)"
    )
    p.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="any PaperQA setting, e.g. parsing.multimodal=false (repeatable)",
    )


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["pqa"]:  # everything after it is PaperQA's own command line
        return pqa_main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="paperqa-intellicat",
        description="Intellicat credibility evidence for PaperQA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "ask", help="ask PaperQA's agent, with Intellicat records and the field brief"
    )
    p.add_argument("question")
    _settings_arguments(p)
    p.set_defaults(run=_ask, needs_key=True)

    sub.add_parser(
        "pqa",
        help="PaperQA's pqa command line, with Intellicat (same commands and flags)",
        add_help=False,
    )

    p = sub.add_parser("dossier", help="show the note a paper's citation would carry")
    p.add_argument("doi")
    p.add_argument("--json", action="store_true", help="print the full dossier as JSON")
    p.set_defaults(run=_dossier, needs_key=True)

    p = sub.add_parser("field", help="show the field brief for a set of papers")
    p.add_argument("dois", nargs="+", metavar="DOI")
    p.add_argument(
        "--grouping", default=None, help="strand grouping (default: lineage)"
    )
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    p.set_defaults(run=_field, needs_key=True)

    args = parser.parse_args(argv)
    if args.needs_key and not get_config().active:
        print("INTELLICAT_API_KEY is not set.", file=sys.stderr)
        return 2
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
