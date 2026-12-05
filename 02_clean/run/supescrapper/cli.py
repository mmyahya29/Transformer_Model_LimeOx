#!/usr/bin/env python3
"""CLI entry point for supescrapper."""
from __future__ import annotations

import argparse
import re
import sys
import time
import os
from pathlib import Path
from typing import Any

import asyncio

# Suppress benign ProactorEventLoop cleanup error on Windows
# Occurs during interpreter shutdown when asyncio event loops are garbage-collected
# without explicit close(). Does not affect scraping results.
_original_loop_del = asyncio.base_events.BaseEventLoop.__del__


def _safe_loop_del(self):
    try:
        _original_loop_del(self)
    except AttributeError:
        pass


asyncio.base_events.BaseEventLoop.__del__ = _safe_loop_del
from urllib.parse import urljoin, urlparse

from rich.console import Console
from rich.table import Table

from . import config
from .classifier import INTERACTIVE_TYPES, get_classifier
from .exceptions import SupescrapperError
from .schema import (
    get_schema,
    load_schema_from_json,
    register_schema,
)
from .scraper import Scraper


# Built-in presets for news crawling
BUILTIN_PRESETS = {
    "news-crawl": {
        "crawl_concurrency": 4,
        "article_concurrency": 16,
        "crawl_depth": 4,
        "crawl_delay": 0.5,
        "impersonate": "chrome124",
        "playwright_headless": False,
        "playwright_stealth": True,
        "playwright_persistent": True,
        "playwright_context_storage": "auto",
        "captcha_timeout": 600,
        "checkpoint_interval": 25,
    }
}


def _load_yaml_config(path: str) -> dict:
    """Load a YAML config file."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _d(rel: str) -> str:
    """One default path, resolved against the data home (`supescrapper.config`).

    Inside a checkout this returns `rel` verbatim, so the documented commands and the TUI previews keep
    printing `1_scraping/exports/scraped.csv`; installed anywhere else it returns an absolute path under
    the configured home instead of creating `./1_scraping/` in the user's cwd. Called while the parser is
    built, which `main()` reaches only after `--data-home` has been read.
    """
    return config.default(rel)


def _apply_news_crawl_defaults(args) -> None:
    """Apply smart defaults for --news --crawl unless explicitly overridden."""
    # Track which args were explicitly provided (not using defaults)
    explicit_args = set()
    for action in _build_parser()._actions:
        if action.dest in vars(args):
            # Check if the value differs from default
            if getattr(args, action.dest) != action.default:
                explicit_args.add(action.dest)

    # Apply built-in preset if requested
    if args.preset and args.preset in BUILTIN_PRESETS:
        preset = BUILTIN_PRESETS[args.preset]
        for key, value in preset.items():
            if key not in explicit_args:
                setattr(args, key, value)

    # Apply YAML config if provided (overrides preset)
    if args.crawl_config:
        cfg = _load_yaml_config(args.crawl_config)
        for key, value in cfg.items():
            if key not in explicit_args:
                setattr(args, key, value)

    # Auto-apply news-crawl preset when --news --crawl used without explicit overrides
    if args.news and args.crawl and not args.preset and not args.crawl_config:
        # Only auto-apply if user didn't explicitly set these
        news_crawl_defaults = {
            "crawl_concurrency": 1,
            "article_concurrency": 16,
            "crawl_depth": 4,
            "crawl_delay": 0.5,
            "impersonate": "chrome124",
            "playwright_headless": False,
            "playwright_stealth": True,
            "playwright_persistent": True,
            "playwright_context_storage": "auto",
            "captcha_timeout": 600,
            "checkpoint_interval": 25,
        }
        for key, value in news_crawl_defaults.items():
            if key not in explicit_args:
                setattr(args, key, value)

    # Auto-generate checkpoint path if not specified
    if args.news and args.crawl and args.sources and not getattr(args, 'checkpoint', None):
        domain = urlparse(args.sources[0]).netloc.replace("www.", "")
        args.checkpoint = _d(f"{domain}_checkpoint.json")

    # Auto-generate context storage path
    if args.playwright_persistent and getattr(args, 'playwright_context_storage', None) == "auto":
        if args.sources:
            domain = urlparse(args.sources[0]).netloc.replace("www.", "")
            args.playwright_context_storage = _d(f".pw_context/{domain}/")
        elif args.url:
            domain = urlparse(args.url).netloc.replace("www.", "")
            args.playwright_context_storage = _d(f".pw_context/{domain}/")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="supescrapper",
        description="Universal web DOM scraper — fetch, query, extract, export.",
    )
    p.add_argument("url", nargs="?", help="URL to scrape")
    p.add_argument("--html-file", "-f", help="Local HTML file to parse instead of URL")
    p.add_argument("--select", "-s", help="CSS selector (default: entire page)")
    p.add_argument("--select-xpath", help="XPath selector")
    p.add_argument("--select-regex", help="Regex to match element text")
    p.add_argument("--search", help="Full-text search: find all elements containing this term")
    p.add_argument("--mode", choices=["css", "xpath", "regex"], default="css", help="Selector mode")
    p.add_argument("--extract", "-e", nargs="*", metavar="KEY=SPEC", help='Extract named fields, e.g. title="h2.text" price="span.price.text"')
    p.add_argument("--dynamic", "-d", action="store_true", help="Force Playwright (skip auto-detection)")
    p.add_argument("--static", action="store_true", help="Force static fetch only (never use Playwright)")
    p.add_argument("--wait-until", default="domcontentloaded", help="Playwright wait condition (default: domcontentloaded)")
    p.add_argument("--scroll", type=int, default=0, help="Wheel-scroll down N times to trigger lazy loading (Playwright)")
    p.add_argument("--wait-for", help="CSS selector to wait for before capturing HTML (Playwright)")
    p.add_argument("--wait-ms", type=int, help="Fixed wait in milliseconds after navigation (Playwright)")
    p.add_argument("--timeout", type=int, default=30, help="Request timeout in seconds (default: 30)")
    p.add_argument("--retries", type=int, default=3, help="Number of retries (default: 3)")
    p.add_argument("--user-agent", help="Custom user agent string")
    p.add_argument("--proxy", help="HTTP proxy URL")
    p.add_argument("--impersonate", nargs="?", const="chrome124", metavar="TARGET",
                   help="Use curl_cffi TLS impersonation (optional browser target, default chrome124)")
    p.add_argument("--proxy-pool", nargs="+", metavar="URL",
                   help="Rotating proxy pool (used with --impersonate or crawl)")
    p.add_argument("--where-text", nargs=2, metavar=("OP", "VALUE"), help='Filter by text: "contains|equals|matches" value')
    p.add_argument("--where-attr", nargs=3, metavar=("ATTR", "OP", "VALUE"), help='Filter by attr: attr "contains|equals|matches" value')
    p.add_argument("--where-tag", help="Filter by tag name")
    p.add_argument("--limit", "-n", type=int, help="Limit number of results")
    p.add_argument("--config", metavar="PATH", help="Run a scrape from a JSON/TOML config file (sources, limits, date range, export)")
    p.add_argument("--export", choices=["json", "csv", "sqlite", "xlsx", "xls"], help="Export format")
    p.add_argument("--output", "-o", help="Output file path (required when --export is set)")
    p.add_argument("--table", action="store_true", help="Print results as a table in the terminal")
    p.add_argument("--raw", action="store_true", help="Print raw JSON to stdout")
    p.add_argument("--extract-links", action="store_true", help="Extract all links from page")
    p.add_argument("--extract-images", action="store_true", help="Extract all images from page")
    p.add_argument("--extract-table", nargs="?", const="table", help="Extract HTML table (optional selector)")
    p.add_argument("--schema", metavar="NAME", help="Apply a named schema (e.g. news, article, product) for structured extraction")
    p.add_argument("--schema-file", metavar="PATH", help="Load a schema definition from a JSON file and apply it")
    p.add_argument("--strict-schema", action="store_true", help="Raise if required schema fields are missing")
    p.add_argument("--list-schemas", action="store_true", help="List registered schemas and exit")

    # --- Where the files go (resolved once, in supescrapper.config) ---
    home_grp = p.add_argument_group("data home")
    home_grp.add_argument("--data-home", metavar="PATH", default="",
                          help="Write every default output under PATH for this run — beats "
                               "SUPESCRAP_HOME, the config file and checkout detection")
    home_grp.add_argument("--paths", action="store_true",
                          help="Print the data home, the rule that chose it, the config file and the "
                               "step folders, then exit")
    home_grp.add_argument("--init-config", action="store_true",
                          help=f"Write the commented {config.CONFIG_NAME} template to the user config "
                               f"directory and exit (an existing file is never overwritten)")

    # --- Crawl (Level 4) ---
    crawl = p.add_argument_group("crawl")
    crawl.add_argument("--crawl", action="store_true", help="Crawl from URL, following links")
    crawl.add_argument("--concurrency", type=int, default=8, help="Concurrent crawl requests (default: 8)")
    crawl.add_argument("--max-urls", type=int, default=1000, help="Maximum URLs to crawl (default: 1000)")
    crawl.add_argument("--max-depth", type=int, help="Maximum link depth from the seed")
    crawl.add_argument("--download-delay", type=float, default=0.0, help="Delay between requests to the same host (seconds)")
    crawl.add_argument("--autothrottle", action="store_true", help="Adaptively adjust delay based on server response")
    crawl.add_argument("--allow-domains", nargs="+", metavar="DOMAIN", help="Restrict crawl to these domains")
    crawl.add_argument("--deny-patterns", nargs="+", metavar="REGEX", help="Skip URLs matching these regexes")
    crawl.add_argument("--allow-patterns", nargs="+", metavar="REGEX", help="Only crawl URLs matching these regexes")
    crawl.add_argument("--follow-selector", metavar="CSS", help="CSS selector for 'next page' links (pagination)")

    # --- Element detection ---
    detect = p.add_argument_group("element detection")
    detect.add_argument("--find", metavar="TYPE", help="Find all elements of a specific type (e.g., button, search_input, login_form)")
    detect.add_argument("--find-interactive", action="store_true", help="Find all interactive elements (buttons, inputs, links, etc.)")
    detect.add_argument("--classify", action="store_true", help="Classify all query results with element types")
    detect.add_argument("--list-types", action="store_true", help="List all supported element types and exit")

    # --- News & RSS Feeds ---
    feeds_grp = p.add_argument_group("feeds")
    feeds_grp.add_argument("--feeds", nargs="+", metavar="URL", help="Scrape multiple RSS/Atom feeds simultaneously")
    feeds_grp.add_argument("--feeds-file", metavar="PATH", help="File containing list of feed URLs (one per line)")
    feeds_grp.add_argument("--feed-concurrency", type=int, default=8, help="Concurrent feed workers (default: 8)")

    # --- News Articles from Website ---
    news_grp = p.add_argument_group("news articles")
    news_grp.add_argument("--news", action="store_true", help="Extract news articles from a website (ld+json + RSS fallback)")
    news_grp.add_argument("--target", type=int, help="Target articles for --news (default: 20); crawl goal for --news --crawl")
    news_grp.add_argument("--max-pages", type=int, default=5, help="Max section pages to scan for article links (default: 5)")
    news_grp.add_argument("--no-ldjson", action="store_true", help="Skip ld+json extraction, use CSS only")

    # --- News Crawling (large scale, requires --crawl) ---
    news_grp.add_argument("--sources", nargs="+", metavar="URL", help="Source URLs to crawl (defaults to the positional URL when omitted)")
    news_grp.add_argument("--sources-file", metavar="PATH", help="File containing source URLs (one per line) to crawl")
    news_grp.add_argument("--max-articles", type=int, help="Global article cap across all sources (default: --target or 100000)")
    news_grp.add_argument("--max-articles-per-source", type=int, help="Max articles per source (default: 1000, or --target split across sources)")
    news_grp.add_argument("--crawl-concurrency", type=int, default=20, help="Max concurrent source workers (default: 20)")
    news_grp.add_argument("--article-concurrency", type=int, default=16, help="Concurrent article fetches per source (default: 16)")
    news_grp.add_argument("--crawl-depth", type=int, default=3, help="Max crawl depth per source (default: 3)")
    news_grp.add_argument("--crawl-delay", type=float, default=1.0, help="Delay between requests per host in seconds (default: 1.0)")
    news_grp.add_argument("--checkpoint", metavar="PATH", help="Checkpoint file path for resume (default: .news_checkpoint.json)")
    news_grp.add_argument("--checkpoint-interval", type=int, default=25, help="Save checkpoint every N articles (default: 25)")
    news_grp.add_argument("--resume", action="store_true", help="Resume from checkpoint file")
    news_grp.add_argument("--proxy-strategy", choices=["round_robin", "random"], default="round_robin", help="Proxy rotation strategy (default: round_robin)")

    # --- Presets / Config ---
    news_grp.add_argument("--preset", choices=["news-crawl"], help="Use built-in preset: news-crawl (smart defaults for large-scale crawling)")
    news_grp.add_argument("--crawl-config", metavar="PATH", dest="crawl_config", help="YAML config file with crawl parameters (overrides preset defaults)")

    # --- Playwright / Anti-Bot ---
    news_grp.add_argument("--playwright-headless", action="store_true", default=True, help="Run Playwright headless (default: True)")
    news_grp.add_argument("--playwright-headed", action="store_false", dest="playwright_headless", help="Run Playwright headed (for manual CAPTCHA solving)")
    news_grp.add_argument("--playwright-stealth", action="store_true", default=True, help="Enable playwright-stealth anti-detection (default: True)")
    news_grp.add_argument("--no-playwright-stealth", action="store_false", dest="playwright_stealth", help="Disable playwright-stealth")
    news_grp.add_argument("--playwright-persistent", action="store_true", help="Reuse browser context for cookies/session persistence")
    news_grp.add_argument("--playwright-context-storage", metavar="PATH", help="Path to store/load browser context (cookies, localStorage)")
    news_grp.add_argument("--captcha-timeout", type=int, default=300, help="CAPTCHA wait timeout in seconds (default: 300)")
    news_grp.add_argument("--max-age-days", type=int, default=30, help="Max article age in days (default: 30)")
    news_grp.add_argument("--discover-only", action="store_true", help="Run discovery only and print per-source candidate counts (preflight)")

    # --- Volume harvest (feed/sitemap metadata as records) ---
    harvest_grp = p.add_argument_group("volume harvest")
    harvest_grp.add_argument("--harvest", action="store_true",
                             help="Harvest feed/news-sitemap metadata as records at volume (no article page fetches)")
    harvest_grp.add_argument("--harvest-db", metavar="PATH", default=_d("1_scraping/ledgers/harvest.db"),
                             help="Harvest SQLite database, resumable "
                                  f"(default: {_d('1_scraping/ledgers/harvest.db')})")
    harvest_grp.add_argument("--harvest-target", type=int, help="Alias for --target in --harvest mode")
    harvest_grp.add_argument("--harvest-wall-clock", type=float, default=5400,
                             help="Hard seconds budget for the whole harvest (default: 5400)")
    harvest_grp.add_argument("--harvest-domain-deadline", type=float, default=120.0,
                             help="Seconds budget per domain (default: 120)")
    harvest_grp.add_argument("--harvest-concurrency", type=int, default=16,
                             help="Domains harvested in each batch (default: 16)")
    harvest_grp.add_argument("--harvest-inflight", type=int, default=96,
                             help="Global concurrent requests (default: 96)")
    harvest_grp.add_argument("--harvest-host-interval", type=float, default=0.12,
                             help="Minimum seconds between requests to one host (default: 0.12)")
    harvest_grp.add_argument("--harvest-per-domain", type=int, default=12000,
                             help="Record cap per domain (default: 12000)")
    harvest_grp.add_argument("--harvest-timeout", type=float, default=9.0,
                             help="Per-request timeout in seconds (default: 9)")
    harvest_grp.add_argument("--harvest-slug-titles", action="store_true",
                             help="Also accept titles derived from URL slugs (fill pass, lower quality)")
    harvest_grp.add_argument("--harvest-redo", action="store_true",
                             help="Clear the finished-domain ledger and re-harvest")

    # --- Stage 2: fetch the article pages the harvester only indexed ---
    enrich_grp = p.add_argument_group("page enrichment")
    enrich_grp.add_argument("--enrich", action="store_true",
                            help="Fetch each contract article_url and recover body text + page summary")
    enrich_grp.add_argument("--enrich-csv", metavar="PATH",
                            default=_d("2_preprocessing/exports/articles_cli_100k_gold.csv"),
                            help="Nine-column contract input "
                                 f"(default: {_d('2_preprocessing/exports/articles_cli_100k_gold.csv')})")
    enrich_grp.add_argument("--enrich-db", metavar="PATH", default=_d("1_scraping/ledgers/enrich_30d.db"),
                            help=f"Resume ledger, SQLite (default: {_d('1_scraping/ledgers/enrich_30d.db')})")
    enrich_grp.add_argument("--enrich-max-age", type=float, default=30,
                            help="Skip rows older than N days at harvest time; 0 disables (default: 30)")
    enrich_grp.add_argument("--enrich-limit", type=int, default=0, help="Stop after N rows (0 = all)")
    enrich_grp.add_argument("--enrich-concurrency", type=int, default=40,
                            help="Hosts fetched in parallel (default: 40)")
    enrich_grp.add_argument("--enrich-host-interval", type=float, default=0.35,
                            help="Minimum seconds between requests to one host (default: 0.35)")
    enrich_grp.add_argument("--enrich-min-body", type=int, default=400,
                            help="Chars that count as a real body (default: 400)")
    enrich_grp.add_argument("--enrich-pw-slots", type=int, default=3,
                            help="Headless-Chromium retry tier size; 0 disables (default: 3)")
    enrich_grp.add_argument("--enrich-pw-max", type=int, default=0,
                             help="Browser attempts allowed this run (0 = unlimited)")
    enrich_grp.add_argument("--enrich-retry-states", metavar="LIST", default="new,failed,thin",
                             help="enrich_state values to attempt, for a targeted second pass "
                                  "(default: new,failed,thin)")
    enrich_grp.add_argument("--enrich-wall-clock", type=float, default=0,
                            help="Stop after N seconds (default: 0 = no limit)")
    enrich_grp.add_argument("--enrich-shuffle-hosts", action="store_true",
                            help="Spread load across publishers instead of big-hosts-first")
    enrich_grp.add_argument("--enrich-redo", action="store_true",
                            help="Refetch rows already marked ok/blocked")

    # --- Single-command crawl + scrape (feed crawling and page scraping concurrently) ---
    pipe_grp = p.add_argument_group("live pipeline")
    pipe_grp.add_argument("--pipeline", action="store_true",
                          help="Crawl publisher feeds and scrape the article pages in one run "
                               "(no intermediate CSV, no notebook)")
    pipe_grp.add_argument("--pipeline-db", metavar="PATH", default=_d("1_scraping/ledgers/news_live.db"),
                          help="Scrape ledger + resume state for the run "
                               f"(default: {_d('1_scraping/ledgers/news_live.db')})")
    pipe_grp.add_argument("--pipeline-index-db", metavar="PATH", default="",
                          help="Discovery index (feed/sitemap records). Kept in its own file: both "
                               "halves take BEGIN IMMEDIATE and SQLite allows one writer per file. "
                               "Default: --pipeline-db with an _index suffix")
    pipe_grp.add_argument("--pipeline-target", type=int,
                          help="Rows that must end with a real body; alias for --target")
    pipe_grp.add_argument("--pipeline-wall-clock", type=float, default=10800,
                          help="Hard seconds budget for the whole run (default: 10800)")
    pipe_grp.add_argument("--pipeline-max-age", type=float, default=0,
                          help="Only scrape articles published within N days (0 = no limit)")
    pipe_grp.add_argument("--pipeline-discovery-hosts", type=int, default=120,
                          help="Publishers crawled in each batch (default: 120)")
    pipe_grp.add_argument("--pipeline-discovery-inflight", type=int, default=200,
                          help="Global concurrent feed/sitemap requests (default: 200)")
    pipe_grp.add_argument("--pipeline-discovery-interval", type=float, default=0.05,
                          help="Minimum seconds between feed hits on one host (default: 0.05)")
    pipe_grp.add_argument("--pipeline-discovery-deadline", type=float, default=150.0,
                          help="Seconds one publisher may take over its feed/sitemap list")
    pipe_grp.add_argument("--pipeline-per-domain", type=int, default=12000,
                          help="Record cap per publisher (default: 12000)")
    pipe_grp.add_argument("--pipeline-scrape-concurrency", type=int, default=90,
                          help="Article-page workers (default: 90)")
    pipe_grp.add_argument("--pipeline-host-interval", type=float, default=0.25,
                          help="Minimum seconds between page hits on one host (default: 0.25)")
    pipe_grp.add_argument("--pipeline-queue-per-host", type=int, default=8,
                          help="Rows of one publisher allowed in the live queue; the rest wait in "
                               "the ledger so no single feed owns every worker (default: 8)")
    pipe_grp.add_argument("--pipeline-timeout", type=float, default=12.0,
                          help="Per-page timeout in seconds (default: 12)")
    pipe_grp.add_argument("--pipeline-min-body", type=int, default=400,
                          help="Chars that count as a real body (default: 400)")
    pipe_grp.add_argument("--pipeline-pw-slots", type=int, default=0,
                          help="Headless-Chromium retry tier size; 0 disables (default: 0)")
    pipe_grp.add_argument("--pipeline-pw-max", type=int, default=0,
                          help="Browser attempts allowed this run (0 = unlimited)")
    pipe_grp.add_argument("--pipeline-retry-states", metavar="LIST", default="new,failed,thin,blocked",
                          help="States to attempt when resuming or filling (default: new,failed,thin,blocked)")
    pipe_grp.add_argument("--pipeline-out-states", metavar="LIST", default="",
                          help="States to export; empty uses the engine default ok,thin,blocked,failed")
    pipe_grp.add_argument("--pipeline-slug-titles", action="store_true",
                          help="Also accept URL-slug titles during discovery (fill pass)")
    pipe_grp.add_argument("--pipeline-redo", action="store_true",
                          help="Re-crawl publishers already marked done in the index")

    # --- Terminal interface ---
    ui_grp = p.add_argument_group("terminal interface")
    ui_grp.add_argument("--ui", action="store_true",
                        help="Open the terminal interface: every mode, source, parameter and "
                             "artifact of the chain (needs the 'ui' extra)")
    ui_grp.add_argument("--ui-check", action="store_true",
                        help="Print the interface's launch readiness — textual, spec drift, "
                             "corpus files — and exit without opening a screen")

    return p


def main(argv: list[str] | None = None) -> None:
    """The console-script entry point.

    A bad `supescrapper.config.yaml` is the reader's mistake to fix, not a stack trace to explain, and
    on Windows a piped stdout is cp1252 by default — so the em dash in an engine's own line would land
    as a replacement byte on every modern terminal. Both are handled once, here, before argparse has
    even built the parser (building it is what resolves the path defaults, which is what reads the file).
    """
    for stream in ("stdout", "stderr"):
        try:  # a captured stream (notebook kernel, pytest) is not a TextIOWrapper and refuses reconfigure
            getattr(sys, stream).reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if sys.platform == "win32":
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        _cli(argv)
    except config.ConfigError as exc:
        Console(stderr=True).print(f"[bold red]supescrapper config:[/bold red] {exc}")
        sys.exit(2)


def _cli(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.data_home:
        # Every default was already computed against the auto-detected home, so rebuild the parser
        # once and re-read the same argv before any of them is used.
        config.set_home(args.data_home)
        parser = _build_parser()
        args = parser.parse_args(argv)
    console = Console()

    if args.paths:
        _print_paths(console)
        return

    if args.init_config:
        path, written = config.write_config()
        if written:
            console.print(f"[bold green]wrote[/bold green] {path}")
            console.print(f"[dim]Every key is commented out, so nothing about where files land has "
                          f"changed yet — uncomment `home:` to move the outputs.[/dim]")
        else:
            console.print(f"[yellow]already exists[/yellow] {path}")
            console.print("[dim]Edit it, or delete it and re-run --init-config.[/dim]")
        console.print(f"data home: {config.home()}  [dim]({config.why()})[/dim]")
        return

    if args.list_schemas:
        from .schema import list_schemas as _list_schemas
        console.print("[bold]Registered schemas:[/bold]")
        for name in _list_schemas():
            try:
                s = get_schema(name)
                console.print(f"  [cyan]{name}[/cyan] — {s.description or 'no description'}")
            except Exception:
                console.print(f"  [cyan]{name}[/cyan]")
        return

    if args.list_types:
        classifier = get_classifier()
        console.print("[bold]Supported element types:[/bold]")
        for name in sorted(set(classifier.registered_types)):
            console.print(f"  [cyan]{name}[/cyan]")
        console.print(f"\n[dim]Interactive types: {', '.join(sorted(INTERACTIVE_TYPES))}[/dim]")
        return

    if (not args.url and not args.html_file and not args.feeds and not args.feeds_file
            and not args.harvest and not args.enrich and not args.pipeline
            and not args.ui and not args.ui_check and not args.paths and not args.init_config
            and not (args.news and (args.sources or args.sources_file))):
        if args.data_home:
            # `--data-home` names no mode, so the no-args guard would otherwise answer "set the home"
            # with a usage dump. Setting it is worth a confirmation of where the files now go.
            _print_paths(console)
            return
        parser.print_help()
        sys.exit(1)

    # Apply smart defaults for news crawl
    if not args.ui and not args.ui_check and not args.paths and not args.init_config:
        _apply_news_crawl_defaults(args)

    try:
        _run(args, console)
    except SupescrapperError as exc:
        console.print(f"[bold red]{type(exc).__name__}:[/bold red] {exc}")
        sys.exit(1)


def _print_paths(console: Console) -> None:
    """Print where the files go and which rule decided — `supescrapper --paths`.

    A default that depends on five possible inputs has to be inspectable, otherwise the first question
    after an install is "where did it write". Every row is read from `supescrapper.config`, not retyped.
    """
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("what", style="cyan", max_width=26)
    table.add_column("where", overflow="fold")
    for label, value in config.describe():
        table.add_row(label, value)
    console.print(table)
    console.print("[dim]Precedence: --data-home > SUPESCRAP_HOME > home: in the config file > "
                  "a supescrapper checkout > the per-user data directory.[/dim]")


def _apply_filters(scraper: Scraper, args) -> None:
    """Apply --where-* and --limit to the currently active result set."""
    if args.where_text:
        scraper.where_text(args.where_text[0], args.where_text[1])
    if args.where_attr:
        scraper.where_attr(args.where_attr[0], args.where_attr[1], args.where_attr[2])
    if args.where_tag:
        scraper.where_tag(args.where_tag)
    if args.limit:
        scraper.limit(args.limit)


def _run_ui(args, console: Console) -> None:
    """Open the terminal interface.

    The import lives inside the branch because ``textual`` is the ``ui`` extra: every other mode of this
    CLI works without it, so a missing toolkit should name the install rather than raise from ``main()``.
    """
    try:
        from supescrapper.tui.app import main as launch
    except ImportError as exc:
        console.print('[bold red]--ui[/bold red] needs the terminal toolkit: '
                      '[bold]pip install -e ".\\[ui]"[/bold]')
        console.print(f"[dim]{type(exc).__name__}: {exc}[/dim]")
        sys.exit(1)
    sys.exit(launch())


def _run_ui_check(args, console: Console) -> None:
    """Say whether the interface would launch, and refuse to open a window to find out.

    ``--ui`` needs a terminal, so this is the arm that can be measured from a shell: the toolkit, the
    spec's own drift check over every mode, the chain's counts off the manifests, and the overwrite map —
    which of the eleven sheets sit, at their own defaults, on a file the next step reads back. A
    non-empty drift exits 1, because the interface gates Start on exactly that list. Having no checkout
    is not drift — the file modes are absent rather than wrong, so they are named as unstartable and the
    exit stays 0. Neither is an overwrite: each step's default input *is* the previous step's default
    output, so the map is printed and the exit stays where the drift put it.
    """
    from supescrapper.tui import browse, params

    try:
        import textual
        toolkit = f"textual {getattr(textual, '__version__', 'installed')}"
    except ImportError as exc:
        toolkit = f"MISSING ({type(exc).__name__}: {exc})"

    def count(value) -> str:
        return f"{value:,}" if isinstance(value, (int, float)) else "—"

    started = time.time()
    drift = params.problems()
    took = time.time() - started
    routes = {}
    for mode in params.MODES:
        routes[mode.route] = routes.get(mode.route, 0) + 1
    console.print(f"[bold]supescrapper --ui check[/bold]   {toolkit}")
    console.print(f"data home: {params.ROOT}  [dim]({config.why()})[/dim]")
    console.print(f"checkout:  {params.CHECKOUT or 'none — no step scripts or notebooks to run'}")
    console.print(f"{len(params.MODES)} modes on the sheet: "
                  + " · ".join(f"{route} {n}" for route, n in sorted(routes.items())))
    absent = params.unavailable()
    if drift:
        console.print(f"[bold red]SPEC DRIFT ({len(drift)})[/bold red] — Start would be refused:")
        for line in drift:
            console.print(f"  [red]{line}[/red]")
    else:
        console.print(f"[bold green]spec verified[/bold green] — "
                      + ("every flag, script, notebook and env knob the spec names exists"
                         if params.CHECKOUT else
                         f"every CLI flag the spec names exists; the file modes cannot be checked "
                         f"without a checkout to check them against")
                      + f" ({took:.1f}s to check)")
    if absent:
        console.print(f"[yellow]{len(absent)} modes need a checkout[/yellow] — listed, never started: "
                      + ", ".join(m.key for m in absent))
    for row in browse.funnel():
        console.print(f"  step {row['stage']} {row['title']:<16} in {count(row['in'])} -> "
                      f"accepted {count(row['accepted_rows'])} / "
                      f"rejected {count(row['rejected_rows'])} · "
                      f"{row['accepted_mb']}"
                      + ("" if row["written"] else " [red](not written)[/red]"))
    console.print(f"publisher lists: {len(browse.source_lists())} · "
                  f"ledgers: {len(browse.ledgers())} · "
                  f"profile: {params.PROFILE_PATH}")
    over = browse.chain_overwrites()
    if over:
        console.print(f"[yellow]{len(over)} modes at their own defaults write a file the chain "
                      f"reads back[/yellow] — Start names it and asks; edit Out, or set "
                      f"--data-home / SUPESCRAP_HOME, to write elsewhere:")
        for row in over:
            priced = (f"{count(row['rows'])} rows · {row['mb']} · {row['age']}" if row["exists"]
                      else "not written yet — this run creates it")
            console.print(f"  {row['mode']:<8} -> {row['path']}\n"
                          f"           {priced} · read by "
                          + (", ".join(row["reader_titles"]) or "no mode by default"))
    else:
        console.print("[green]no mode at its defaults replaces a chain file[/green] — each sheet "
                      "writes where its own step reads")
    sys.exit(1 if drift else 0)


def _run_harvest(args, console: Console) -> None:
    """Drive the volume harvester (feed/news-sitemap metadata as records) from the CLI."""
    import sys
    from pathlib import Path

    fmt = args.export or "csv"
    if fmt not in ("csv", "json"):
        console.print("[bold red]--harvest[/bold red] exports csv or json only; drop --export or use csv/json.")
        sys.exit(1)
    out = args.output or _d(f"1_scraping/exports/harvested.{fmt}")

    domains: list[str] = []
    if args.sources_file:
        if not Path(args.sources_file).is_file():
            console.print(f"[bold red]--sources-file[/bold red] not found: {args.sources_file}")
            sys.exit(1)
        domains.append(args.sources_file)
    domains.extend(args.sources or [])
    if not domains and args.url:
        domains.append(args.url)
    if not domains:
        fallback = _d("1_scraping/sources/sources.txt")
        if Path(fallback).is_file():
            domains.append(fallback)
    if not domains:
        console.print("[bold red]--harvest[/bold red] needs sources: --sources-file PATH or --sources HOST ...")
        sys.exit(1)

    target = args.harvest_target or args.target or args.max_articles or 100_000

    argv = [
        "--domains", *domains,
        "--target", str(target),
        "--db", args.harvest_db,
        "--wall-clock", str(args.harvest_wall_clock),
        "--domain-deadline", str(args.harvest_domain_deadline),
        "--concurrency", str(args.harvest_concurrency),
        "--inflight", str(args.harvest_inflight),
        "--host-interval", str(args.harvest_host_interval),
        "--per-domain", str(args.harvest_per_domain),
        "--timeout", str(args.harvest_timeout),
    ]
    if args.harvest_slug_titles:
        argv.append("--slug-titles")
    if args.harvest_redo:
        argv.append("--redo")
    argv += ["--csv", out] if fmt == "csv" else ["--csv", "", "--json", out]

    console.print(
        f"[bold]harvest[/bold] domains={len(domains)} target={target} "
        f"budget={args.harvest_wall_clock / 60:.0f}min db={args.harvest_db} out={out}"
    )
    try:
        from .harvest import main as harvest_main
    except ImportError as exc:
        console.print(f"[bold red]harvest unavailable:[/bold red] {exc}")
        sys.exit(1)

    total = harvest_main(argv)
    console.print(f"\n[bold green]{total} unique records[/bold green] -> {out}")
    if total < target:
        console.print(f"[yellow]Short of target {target} - add domains, raise --harvest-wall-clock, "
                      f"or re-run (the ledger in {args.harvest_db} resumes).[/yellow]")


def _run_enrich(args, console: Console) -> None:
    """Drive stage 2: open every contract article page and recover its body + summary."""
    import sys
    from pathlib import Path

    fmt = args.export or "csv"
    if fmt != "csv":
        console.print("[bold red]--enrich[/bold red] writes the contract plus audit columns as csv; "
                      "drop --export or use --export csv.")
        sys.exit(1)
    out = args.output or _d("1_scraping/exports/scraped.csv")

    src = Path(args.enrich_csv)
    if not src.is_file():
        console.print(f"[bold red]--enrich-csv[/bold red] not found: {src} "
                      f"(stage 1 output of 1_scraping/preprocess_articles.ipynb)")
        sys.exit(1)

    argv = [
        "--csv", str(src),
        "--db", args.enrich_db,
        "--max-age-days", str(args.enrich_max_age),
        "--limit", str(args.enrich_limit),
        "--concurrency", str(args.enrich_concurrency),
        "--host-interval", str(args.enrich_host_interval),
        "--min-body", str(args.enrich_min_body),
        "--pw-slots", str(args.enrich_pw_slots),
        "--pw-max", str(args.enrich_pw_max),
        "--retry-states", args.enrich_retry_states,
        "--wall-clock", str(args.enrich_wall_clock),
    ]
    if args.enrich_shuffle_hosts:
        argv.append("--shuffle-hosts")
    if args.enrich_redo:
        argv.append("--redo")
    argv += ["--out", out]

    console.print(
        f"[bold]enrich[/bold] in={src} budget={'unbounded' if not args.enrich_wall_clock else f'{args.enrich_wall_clock / 60:.0f}min'} "
        f"hosts={args.enrich_concurrency} age<={args.enrich_max_age}d pw_slots={args.enrich_pw_slots} "
        f"db={args.enrich_db} out={out}"
    )
    try:
        from .enrich import main as enrich_main
    except ImportError as exc:
        console.print(f"[bold red]enrich unavailable:[/bold red] {exc}")
        sys.exit(1)

    enrich_main(argv)


def _run_pipeline(args, console: Console) -> None:
    """Drive crawl + scrape concurrently: feeds/sitemaps crawled while pages are scraped."""
    import sys
    from pathlib import Path

    fmt = args.export or "csv"
    if fmt != "csv":
        console.print("[bold red]--pipeline[/bold red] exports csv only; drop --export or use csv.")
        sys.exit(1)
    out = args.output or _d("1_scraping/exports/scraped.csv")

    sources: list[str] = []
    if args.sources_file:
        if not Path(args.sources_file).is_file():
            console.print(f"[bold red]--sources-file[/bold red] not found: {args.sources_file}")
            sys.exit(1)
        sources.append(args.sources_file)
    sources.extend(args.sources or [])
    if not sources and args.url:
        sources.append(args.url)
    if not sources:
        for candidate in (_d("1_scraping/sources/sources_live.txt"), _d("1_scraping/sources/sources_all.txt"),
                          _d("1_scraping/sources/sources.txt")):
            if Path(candidate).is_file():
                sources.append(candidate)
                break
    if not sources:
        console.print("[bold red]--pipeline[/bold red] needs sources: --sources-file PATH or --sources HOST ...")
        sys.exit(1)

    target = args.pipeline_target or args.target or args.max_articles or 100_000
    index_db = args.pipeline_index_db or str(Path(args.pipeline_db).with_suffix("")) + "_index.db"

    argv = [
        "--sources", *sources,
        "--target", str(target),
        "--db", args.pipeline_db,
        "--index-db", index_db,
        "--out", out,
        "--max-age-days", str(args.pipeline_max_age),
        "--wall-clock", str(args.pipeline_wall_clock),
        "--discovery-hosts", str(args.pipeline_discovery_hosts),
        "--discovery-inflight", str(args.pipeline_discovery_inflight),
        "--discovery-host-interval", str(args.pipeline_discovery_interval),
        "--discovery-domain-deadline", str(args.pipeline_discovery_deadline),
        "--per-domain", str(args.pipeline_per_domain),
        "--scrape-concurrency", str(args.pipeline_scrape_concurrency),
        "--host-interval", str(args.pipeline_host_interval),
        "--queue-per-host", str(args.pipeline_queue_per_host),
        "--timeout", str(args.pipeline_timeout),
        "--min-body", str(args.pipeline_min_body),
        "--pw-slots", str(args.pipeline_pw_slots),
        "--pw-max", str(args.pipeline_pw_max),
        "--retry-states", args.pipeline_retry_states,
    ]
    # The engine's own default is what every documented run used, so an unset flag stays unset.
    if args.pipeline_out_states:
        argv += ["--out-states", args.pipeline_out_states]
    if args.pipeline_slug_titles:
        argv.append("--slug-titles")
    if args.pipeline_redo:
        argv.append("--redo")

    console.print(
        f"[bold]pipeline[/bold] sources={len(sources)} target={target} bodies "
        f"crawl={args.pipeline_discovery_hosts} publishers/batch scrape={args.pipeline_scrape_concurrency} "
        f"workers x{args.pipeline_queue_per_host}/publisher age<={args.pipeline_max_age or 'any'}d "
        f"budget={args.pipeline_wall_clock/60:.1f}min ledger={args.pipeline_db} index={index_db} out={out}"
    )
    try:
        from .pipeline import main as pipeline_main
    except ImportError as exc:
        console.print(f"[bold red]pipeline unavailable:[/bold red] {exc}")
        sys.exit(1)

    report: dict = {}
    pipeline_main(argv, report=report)
    got = int(report.get("ok_bodies", 0))
    console.print(f"\n[bold green]{got:,} articles with real body text[/bold green] -> {out}")
    if got < target:
        console.print(f"[yellow]Short of target {target} - re-run the same command: the index in "
                      f"{index_db} skips finished publishers and the ledger in {args.pipeline_db} "
                      f"skips scraped pages.[/yellow]")


def _run(args, console: Console) -> None:
    if getattr(args, "ui", False):
        _run_ui(args, console)
        return

    if getattr(args, "ui_check", False):
        _run_ui_check(args, console)
        return

    if getattr(args, "pipeline", False):
        _run_pipeline(args, console)
        return

    if getattr(args, "enrich", False):
        _run_enrich(args, console)
        return

    if getattr(args, "harvest", False):
        _run_harvest(args, console)
        return

    if args.config:
        from .feeds import load_config, run_config

        cfg = load_config(args.config)
        results = run_config(cfg)
        console.print(f"\n[bold green]{len(results)} records found.[/bold green]")
        if args.export or cfg.export:
            out = args.output or cfg.output or "results.csv"
            fmt = args.export or cfg.export or "csv"
            path = results.export(fmt, out)
            console.print(f"[bold green]Exported to:[/bold green] {path}")
        elif args.raw:
            console.print_json(results.to_json())
        else:
            if not results:
                console.print("[yellow]No results.[/yellow]")
                return
            from rich.table import Table
            table = Table(show_header=True, header_style="bold magenta")
            for col in results.keys()[:12]:
                table.add_column(col, max_width=40, overflow="fold")
            for rec in results:
                row = [str(rec.get(c, ""))[:120] for c in results.keys()[:12]]
                table.add_row(*row)
            console.print(table)
        return

    if args.crawl and not args.news:
        _run_crawl(args, console)
        return

    if args.feeds or args.feeds_file:
        _run_feeds(args, console)
        return

    if args.news:
        if getattr(args, "discover_only", False):
            _run_discover_only(args, console)
            return
        if args.crawl:
            _run_news_crawl(args, console)
        else:
            _run_news(args, console)
        return

    scraper = Scraper()

    if args.html_file:
        html = Path(args.html_file).read_text(encoding="utf-8")
        scraper.from_html(html)
    else:
        fetch_kwargs: dict = {}
        if args.timeout != 30:
            fetch_kwargs["timeout"] = args.timeout
        if args.retries != 3:
            fetch_kwargs["retries"] = args.retries
        if args.user_agent:
            fetch_kwargs["user_agent"] = args.user_agent
        if args.proxy:
            fetch_kwargs["proxies"] = {"http": args.proxy, "https": args.proxy}
        if args.impersonate:
            fetch_kwargs["impersonate"] = args.impersonate
        if args.proxy_pool:
            fetch_kwargs["proxy_pool"] = args.proxy_pool
        # dynamic: default is "auto", --dynamic forces True, --static forces False
        if args.dynamic:
            fetch_kwargs["dynamic"] = True
            fetch_kwargs["wait_until"] = args.wait_until
        elif args.static:
            fetch_kwargs["dynamic"] = False
        else:
            fetch_kwargs["dynamic"] = "auto"
        if fetch_kwargs.get("dynamic") is not False:
            if args.scroll:
                fetch_kwargs["scroll"] = args.scroll
            if args.wait_for:
                fetch_kwargs["wait_for"] = args.wait_for
            if args.wait_ms:
                fetch_kwargs["wait_ms"] = args.wait_ms
        console.print(f"[bold cyan]Fetching:[/bold cyan] {args.url}")
        scraper.fetch(args.url, **fetch_kwargs)

    # --- Schema extraction (structured) ---
    schema_name = None
    if args.schema_file:
        sch = load_schema_from_json(args.schema_file)
        register_schema(sch, replace=True)
        schema_name = sch.name
    elif args.schema:
        schema_name = args.schema
    if schema_name:
        if args.select or args.select_xpath or args.select_regex or args.search:
            if args.search:
                scraper.search(args.search)
            elif args.select_xpath:
                scraper.query(args.select_xpath, mode="xpath")
            elif args.select_regex:
                scraper.query(args.select_regex, mode="regex")
            elif args.select:
                scraper.query(args.select, mode=args.mode)
        _apply_filters(scraper, args)
        results = scraper.scrape(schema_name, strict=args.strict_schema)
        _output_schema(results, args, console)
        return

    # --- Element detection shortcuts ---
    if args.find:
        scraper.find_elements(args.find)
        _apply_filters(scraper, args)
        _output(scraper.extract(), args, console)
        return
    if args.find_interactive:
        scraper.find_interactive()
        _apply_filters(scraper, args)
        _output(scraper.extract(), args, console)
        return

    # --- Extract shortcuts ---
    if args.extract_links:
        results = scraper.extract_links()
        _output(results, args, console)
        return
    if args.extract_images:
        results = scraper.extract_images()
        _output(results, args, console)
        return
    if args.extract_table is not None:
        table_data = scraper.extract_table(args.extract_table)
        console.print_json(_list_of_dicts_to_json(table_data))
        return

    # --- Search mode ---
    if args.search:
        scraper.search(args.search)
    # --- Selector ---
    elif args.select or args.select_xpath or args.select_regex:
        selector = args.select
        mode = args.mode
        if args.select_xpath:
            selector = args.select_xpath
            mode = "xpath"
        elif args.select_regex:
            selector = args.select_regex
            mode = "regex"
        scraper.query(selector, mode=mode)
    else:
        return

    # --- Filters ---
    _apply_filters(scraper, args)

    # --- Classify ---
    if args.classify:
        scraper.classify()

    # --- Extract named fields ---
    field_selectors: dict[str, str] = {}
    if args.extract:
        for item in args.extract:
            if "=" in item:
                k, v = item.split("=", 1)
                field_selectors[k] = v.strip('"').strip("'")

    if field_selectors:
        results = scraper.extract(**field_selectors)
    else:
        results = scraper.extract()

    _output(results, args, console)


def _run_feeds(args, console: Console) -> None:
    from .feeds import scrape_feeds

    urls: list[str] = []
    if args.feeds:
        urls.extend(args.feeds)
    if args.feeds_file:
        p = Path(args.feeds_file)
        if not p.is_file():
            console.print(f"[red]Feeds file not found: {args.feeds_file}[/red]")
            sys.exit(1)
        urls.extend([line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")])

    if not urls:
        console.print("[red]No feed URLs specified via --feeds or --feeds-file.[/red]")
        sys.exit(1)

    schema_name = "rss"
    if args.schema_file:
        sch = load_schema_from_json(args.schema_file)
        register_schema(sch, replace=True)
        schema_name = sch.name
    elif args.schema:
        schema_name = args.schema

    console.print(f"[bold cyan]Scraping {len(urls)} feed(s) simultaneously (schema={schema_name})...[/bold cyan]")
    results = scrape_feeds(
        urls,
        schema=schema_name,
        concurrency=args.feed_concurrency,
        timeout=args.timeout,
        retries=args.retries,
        user_agent=args.user_agent,
        impersonate=args.impersonate,
        strict=args.strict_schema,
    )
    _output_schema(results, args, console)


def _run_news(args, console: Console) -> None:
    """Extract news articles from a website using ld+json with RSS fallback."""

    from .fetcher import _build_session, fetch_static
    from .parser import is_xml, parse
    from .schema import get_schema

    if not args.url:
        console.print("[red]--news requires a URL.[/red]")
        sys.exit(1)

    target = args.target or 20
    max_pages = args.max_pages
    use_ldjson = not args.no_ldjson

    console.print(f"[bold cyan]Extracting up to {target} news articles from:[/bold cyan] {args.url}")

    # Step 1: Try to find RSS feed from the URL
    base_url = args.url
    if not base_url.startswith(("http://", "https://")):
        base_url = "https://" + base_url

    session = _build_session(timeout=args.timeout, retries=args.retries)
    try:
        # Resolve redirects once so discovered links use the site's canonical
        # host — e.g. bbc.com 301s to www.bbc.com, which would otherwise add a
        # redirect round-trip to every article fetch.
        try:
            base_url = str(session.get(base_url, timeout=args.timeout).url)
        except Exception:
            pass

        rss_urls = _discover_rss_feeds(base_url, console, session=session)
        article_urls: list[str] = []
        seen_urls: set[str] = set()

        # Step 2: Get article URLs from RSS feeds
        for rss_url in rss_urls:
            if len(article_urls) >= target * 2:  # Get extra for filtering
                break
            try:
                html = fetch_static(rss_url, timeout=args.timeout, retries=args.retries, session=session)
                if is_xml(html):
                    soup = parse(html)
                    # Use rss schema to extract article URLs
                    rss_sch = get_schema("rss")
                    batch = rss_sch.extract(soup, base_url=rss_url)
                    for rec in batch:
                        url = rec.get("source_urls") or rec.get("url") or rec.get("link")
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            article_urls.append(url)
            except Exception as exc:
                console.print(f"[yellow]Failed to fetch RSS {rss_url}: {exc}[/yellow]")

        # Step 3: If not enough from RSS, scan homepage/section pages for article links
        if len(article_urls) < target:
            console.print(f"[yellow]Only {len(article_urls)} articles from RSS, scanning website for more...[/yellow]")
            article_urls.extend(_scan_for_article_links(base_url, max_pages, target - len(article_urls), args, console, seen_urls, session=session))

        if not article_urls:
            console.print("[red]No article URLs found.[/red]")
            return

        console.print(f"[bold cyan]Fetching {min(len(article_urls), target)} article pages...[/bold cyan]")

        # Step 4: Fetch each article page and extract using ld+json or CSS
        records = _fetch_and_extract_articles(
            article_urls[:target],
            target,
            use_ldjson,
            args,
            console,
            session=session,
        )
    finally:
        session.close()

    if not records:
        console.print("[yellow]No articles extracted.[/yellow]")
        return

    console.print(f"\n[bold green]{len(records)} articles extracted.[/bold green]")

    # Output
    if args.export:
        if not args.output:
            console.print("[red]--output is required when using --export.[/red]")
            sys.exit(1)
        # Convert to list of dicts for export
        from .exporters import export_records
        fmt = args.export
        if fmt == "xls":
            fmt = "xlsx"
        path = export_records(records, fmt, args.output)
        console.print(f"[bold green]Exported to:[/bold green] {path}")
    elif args.raw:
        import json
        console.print_json(json.dumps(records, indent=2, ensure_ascii=False))
    else:
        _print_table(records, console)


def _run_discover_only(args, console: Console) -> None:
    """Preflight: run discovery for all sources and print candidate counts."""
    from .news_crawler import NewsCrawlEngine, SourceConfig

    source_urls = [s for s in (args.sources or []) if s]
    if args.sources_file:
        try:
            with open(args.sources_file, "r", encoding="utf-8") as f:
                file_urls = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
            source_urls.extend(file_urls)
        except FileNotFoundError:
            console.print(f"[red]Sources file not found: {args.sources_file}[/red]")
            sys.exit(1)
    if not source_urls and args.url:
        source_urls = [args.url]
    if not source_urls:
        console.print("[red]--discover-only requires --sources or --sources-file[/red]")
        sys.exit(1)

    sources = [{"name": s.split("//")[-1].split("/")[0].replace("www.", ""), "base_url": s} for s in source_urls]
    engine = NewsCrawlEngine(
        sources=sources,
        max_articles=0,
        max_articles_per_source=0,
        max_workers=min(8, len(sources)),
        crawl_depth=args.crawl_depth if hasattr(args, "crawl_depth") else 2,
        crawl_delay=0.5,
        checkpoint_path=None,
        checkpoint_interval=25,
        export_format=None,
        output_path=None,
        console=console,
        resume=False,
        playwright_fallback=False,
        captcha_timeout_sec=0,
    )

    console.print(f"[bold cyan]Discover-only preflight: {len(sources)} sources[/bold cyan]")
    total_candidates = 0
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def discover_one(src):
        from supescrapper.news_crawler import ProgressTracker
        tracker = ProgressTracker(None, [src])
        tracker.init_source(src.name)
        seeds = engine._collect_seed_urls(src, tracker, used=set(), time_budget=30.0)
        return src.name, len(seeds)

    with ThreadPoolExecutor(max_workers=24) as pool:
        futures = {pool.submit(discover_one, src): src for src in engine.sources}
        for fut in as_completed(futures):
            try:
                name, count = fut.result()
                total_candidates += count
                console.print(f"  {name}: {count} candidate URLs")
            except Exception as exc:
                console.print(f"  {futures[fut].name}: error - {exc}")

    console.print(f"\n[bold]Total candidates: {total_candidates}[/bold]")
    if total_candidates >= 140000:
        console.print("[green]GO: >= 140k candidates (100k + ~30% attrition)[/green]")
    else:
        console.print(f"[yellow]NO-GO: need >= 140k candidates, got {total_candidates}. Add more sources.[/yellow]")


def _run_news_crawl(args, console: Console) -> None:
    """Run large-scale news crawling across multiple sources."""
    from .news_crawler import crawl_news_sources
    
    source_urls = [s for s in (args.sources or []) if s]
    # Load additional sources from file
    if args.sources_file:
        try:
            with open(args.sources_file, "r", encoding="utf-8") as f:
                file_urls = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
            source_urls.extend(file_urls)
            console.print(f"[dim]Loaded {len(file_urls)} additional sources from {args.sources_file}[/dim]")
        except FileNotFoundError:
            console.print(f"[red]Sources file not found: {args.sources_file}[/red]")
            sys.exit(1)
    if not source_urls and args.url:
        source_urls = [args.url]  # --news --crawl <single-url>
    if not source_urls:
        console.print("[red]--news --crawl requires a URL, --sources, or --sources-file (one or more URLs)[/red]")
        sys.exit(1)
    
    if args.export and not args.output:
        console.print("[red]--output is required when using --export.[/red]")
        sys.exit(1)
    
    # Parse sources
    sources = []
    for src in source_urls:
        url = src.strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        parsed = urlparse(url)
        name = parsed.netloc.replace("www.", "")
        sources.append({
            "name": name,
            "base_url": url,
            "allowed_domains": [parsed.netloc],
        })

    # --target drives the crawl goal; per-source default scales with it
    max_articles = args.target or args.max_articles or 100_000
    if args.max_articles_per_source is not None:
        per_source = args.max_articles_per_source
    elif args.target:
        per_source = max(1, (max_articles + len(sources) - 1) // len(sources))
    else:
        per_source = 1000
    
    checkpoint_path = args.checkpoint or ".news_checkpoint.json"
    
    if args.resume and not Path(checkpoint_path).exists():
        console.print(f"[red]Checkpoint file not found: {checkpoint_path}[/red]")
        sys.exit(1)
    
    console.print(f"[bold cyan]Starting news crawl: {len(sources)} sources, target {max_articles} articles ({per_source}/source)[/bold cyan]")
    console.print(f"[dim]Checkpoint: {checkpoint_path} (interval: {args.checkpoint_interval})[/dim]")
    if args.resume:
        console.print("[yellow]Resuming from checkpoint...[/yellow]")
    
    # Load .env for DB credentials (SUPESCRAP_* variables)
    def _load_env(path: str = ".env") -> None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
        except FileNotFoundError:
            pass

    _load_env()

    db_dsn = (
        f"host={os.getenv('SUPESCRAP_DB_HOST', 'localhost')} "
        f"port={os.getenv('SUPESCRAP_DB_PORT', '5432')} "
        f"dbname={os.getenv('SUPESCRAP_DB_NAME', 'supescrapper')} "
        f"user={os.getenv('SUPESCRAP_DB_USER', 'supescrapper')} "
        f"password={os.getenv('SUPESCRAP_DB_PASSWORD', '')}"
    ) if os.getenv("SUPESCRAP_DB_NAME") else None

    # Run the crawl
    records = crawl_news_sources(
        sources=sources,
        max_articles=max_articles,
        max_articles_per_source=per_source,
        max_workers=args.crawl_concurrency,
        crawl_depth=args.crawl_depth,
        crawl_delay=args.crawl_delay,
        checkpoint_path=checkpoint_path,
        checkpoint_interval=args.checkpoint_interval,
        proxy_pool=args.proxy_pool,
        proxy_strategy=args.proxy_strategy,
        impersonate=args.impersonate,
        timeout=args.timeout,
        retries=args.retries,
        export_format=args.export or "csv",
        output_path=args.output or _d("1_scraping/exports/news_articles.csv"),
        console=console,
        playwright_headless=args.playwright_headless,
        playwright_fallback=True,
        playwright_stealth=args.playwright_stealth,
        playwright_persistent=args.playwright_persistent,
        playwright_context_storage=args.playwright_context_storage,
        captcha_timeout_sec=args.captcha_timeout,
        max_age_days=getattr(args, "max_age_days", 30),
        article_concurrency=args.article_concurrency,
        db_dsn=db_dsn,
    )
    
    console.print(f"\n[bold green]{len(records)} articles extracted.[/bold green]")
    
    # Final output if not already exported
    if not args.export and records:
        if args.raw:
            import json
            console.print_json(json.dumps(records, indent=2, ensure_ascii=False))
        else:
            _print_table(records, console)


def _discover_rss_feeds(base_url: str, console: Console, session=None) -> list[str]:
    """Discover RSS feed URLs from a website."""

    from .fetcher import fetch_static
    from .news_crawler import KNOWN_FEEDS
    from .parser import is_xml, parse

    rss_urls: list[str] = []
    # curated cross-domain feeds first (discovery misses these)
    host = urlparse(base_url).netloc.replace("www.", "").lower()
    rss_urls.extend(KNOWN_FEEDS.get(host, ()))
    try:
        html = fetch_static(base_url, timeout=15, retries=2, session=session)
        soup = parse(html)

        # Look for <link rel="alternate" type="application/rss+xml">
        for link in soup.find_all("link", rel="alternate"):
            href = link.get("href")
            if href and ("rss" in link.get("type", "") or "xml" in link.get("type", "")):
                if not href.startswith(("http://", "https://")):
                    href = urljoin(base_url, href)
                rss_urls.append(href)

        # Also check for common RSS paths
        common_paths = ["/rss", "/feed", "/rss.xml", "/feed.xml", "/atom.xml", "/rss/", "/feed/"]
        for path in common_paths:
            test_url = urljoin(base_url, path)
            if test_url not in rss_urls:
                try:
                    test_html = fetch_static(test_url, timeout=10, retries=1, session=session)
                    if is_xml(test_html):
                        rss_urls.append(test_url)
                except Exception:
                    pass

    except Exception as exc:
        console.print(f"[yellow]RSS discovery failed: {exc}[/yellow]")

    return rss_urls[:5]  # Limit to 5 feeds


def _scan_for_article_links(base_url: str, max_pages: int, needed: int, args, console: Console, seen_urls: set[str], session=None) -> list[str]:
    """Scan homepage and section pages for article links."""
    from urllib.parse import urljoin

    from .fetcher import fetch_static
    from .parser import parse

    article_urls: list[str] = []
    section_paths = ["/news", "/world", "/latest", "/articles", "/stories", "/news/latest", "/news/world", "/business", "/politics", "/technology"]
    pages_to_try = [base_url] + [urljoin(base_url, p) for p in section_paths[:max_pages - 1]]

    for url in pages_to_try:
        if len(article_urls) >= needed:
            break
        try:
            html = fetch_static(url, timeout=args.timeout, retries=args.retries, session=session)
            soup = parse(html)

            # Common article link patterns
            selectors = [
                "a[href*='/news/articles/']",  # BBC
                "a[href*='/news/videos/']",
                "a[href*='/2024/']", "a[href*='/2025/']", "a[href*='/2026/']",
                "a[href*='/article/']",
                "a[href*='/news/'][href*='-']",
                "a[href*='/story/']",
                "a[href*='/post/']",
                "article a[href]",
                ".story a[href]",
                ".post a[href]",
                ".news-item a[href]",
                ".headline a[href]",
                "[data-testid*='headline'] a[href]",
                "h2 a[href]", "h3 a[href]",
            ]

            for sel in selectors:
                for a in soup.select(sel):
                    href = a.get("href", "")
                    if not href:
                        continue
                    if not href.startswith(("http://", "https://")):
                        href = urljoin(base_url, href)
                    parsed = urlparse(href)
                    base_parsed = urlparse(base_url)
                    if parsed.netloc != base_parsed.netloc:
                        continue
                    if any(skip in href for skip in ["/tag/", "/topic/", "/author/", "/section/", "/category/", "/search", "/video/", "/live/", "/gallery/", "/audio/", "/podcast/"]):
                        continue
                    path = parsed.path
                    if not (re.search(r"/\d{4}/\d{2}/\d{2}/", path) or
                            re.search(r"/\d{4}/\d{2}/", path) or
                            re.search(r"/(articles|videos)/[a-z0-9]{10,}", path) or
                            re.search(r"/\d{6,}", path) or
                            ("-" in path and len(path) > 20)):
                        continue
                    if href in seen_urls:
                        continue
                    seen_urls.add(href)
                    article_urls.append(href)
                    if len(article_urls) >= needed:
                        break
                if len(article_urls) >= needed:
                    break

        except Exception as exc:
            console.print(f"[yellow]Failed to scan {url}: {exc}[/yellow]")

    return article_urls


def _fetch_and_extract_articles(article_urls: list[str], target: int, use_ldjson: bool, args, console: Console, session=None, delay: float = 0.25) -> list[dict]:
    """Fetch article pages and extract data using ld+json or CSS fallback.

    All fetches share one keep-alive session (one TLS handshake per host
    instead of one per request) with a small delay between requests, and
    failed pages are reported on the console instead of being dropped
    silently.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datetime import datetime, timezone

    from .fetcher import _build_session, fetch_static
    from .parser import parse
    from .schema import NEWS_SCHEMA, extract_ld_json

    owns_session = session is None
    if session is None:
        session = _build_session(timeout=args.timeout, retries=args.retries)

    def _extract_full_text(soup) -> str:
        """Extract full article text content from common article containers."""
        selectors = [
            "article",
            "[itemprop='articleBody']",
            ".article-body",
            ".post-content",
            ".entry-content",
            ".article-content",
            ".content",
            "main",
            ".story-body",
            ".article__body",
        ]
        for sel in selectors:
            el = soup.select_one(sel)
            if el:
                text = el.get_text(" ", strip=True)
                if len(text) > 200:  # substantial content
                    return text
        # Fallback: get all paragraph text
        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text(" ", strip=True) for p in paragraphs)
        return text

    def _truncate_words(text: str, max_words: int = 1000) -> str:
        """Truncate text to max_words."""
        words = text.split()
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words]) + "..."

    def _get_author_name(author_data: Any) -> str:
        """Extract author name from string or object."""
        if not author_data:
            return ""
        if isinstance(author_data, str):
            return author_data
        if isinstance(author_data, dict):
            # Handle Schema.org Person object: {"@type": "Person", "name": "John"}
            return author_data.get("name", "")
        if isinstance(author_data, list):
            # Array of authors
            names = []
            for a in author_data:
                if isinstance(a, str):
                    names.append(a)
                elif isinstance(a, dict):
                    names.append(a.get("name", ""))
            return ", ".join(filter(None, names))
        return ""

    def _short_error(url: str, exc: Exception) -> str:
        msg = str(exc)
        prefix = f"Failed to fetch {url}: "
        if msg.startswith(prefix):
            msg = msg[len(prefix):]
        msg = re.sub(r"^HTTPS?ConnectionPool\(host='[^']+', port=\d+\):\s*", "", msg)
        return f"{type(exc).__name__}: {msg[:110]}"

    def fetch_one(url: str) -> tuple[list[dict], str | None]:
        if delay:
            time.sleep(delay)
        try:
            html = fetch_static(url, timeout=args.timeout, retries=args.retries, session=session)
        except Exception as exc:
            return [], _short_error(url, exc)
        try:
            soup = parse(html)
            results = []

            if use_ldjson:
                ld_items = extract_ld_json(soup)
                for art in ld_items:
                    title = art.get("headline", "")
                    if not title:
                        continue

                    # Get full article text
                    full_text = _extract_full_text(soup)
                    description = art.get("description", "")
                    # Use full text if description is short, otherwise use description
                    if len(full_text.split()) > len(description.split()):
                        content = _truncate_words(full_text, 1000)
                    else:
                        content = _truncate_words(description, 1000)

                    author = _get_author_name(art.get("author"))

                    results.append({
                        "source_url": url,
                        "title": title,
                        "description": content,
                        "author": author,
                        "time_published": art.get("datePublished", ""),
                        "scraped_at": datetime.now(timezone.utc).isoformat(),
                        "method": "ldjson",
                    })

            if not results:
                # CSS fallback
                batch = NEWS_SCHEMA.extract(soup, base_url=url)
                for rec in batch:
                    if rec.get("title"):
                        full_text = _extract_full_text(soup)
                        description = _truncate_words(full_text, 1000)
                        author = _get_author_name(rec.get("author"))

                        results.append({
                            "source_url": rec.get("source_urls", url),
                            "title": rec.get("title", ""),
                            "description": description,
                            "author": author,
                            "time_published": rec.get("published_at", ""),
                            "scraped_at": datetime.now(timezone.utc).isoformat(),
                            "method": "css",
                        })
            return results, None
        except Exception as exc:
            return [], _short_error(url, exc)

    records: list[dict] = []
    failures: list[tuple[str, str]] = []
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = {ex.submit(fetch_one, u): u for u in article_urls}
            for fut in as_completed(futures):
                url = futures[fut]
                res, err = fut.result()
                if err is not None:
                    failures.append((url, err))
                    continue
                if not res:
                    failures.append((url, "no article data (ld+json and CSS fallback both empty)"))
                    continue
                if len(records) >= target:
                    continue
                for r in res:
                    if len(records) >= target:
                        break
                    records.append(r)
    finally:
        if owns_session:
            session.close()

    if failures:
        console.print(f"[yellow]{len(failures)} of {len(article_urls)} article pages failed:[/yellow]")
        for url, msg in failures[:10]:
            console.print(f"  [dim]{url}[/dim]: {msg}")
        if len(failures) > 10:
            console.print(f"  [dim]... and {len(failures) - 10} more[/dim]")

    return records


def _run_crawl(args, console: Console) -> None:
    from .crawler import DEFAULT_USER_AGENT, CrawlConfig, CrawlEngine
    from .scraper import Scraper as _Scraper

    if not args.url:
        console.print("[red]--crawl requires a URL.[/red]")
        sys.exit(1)

    config = CrawlConfig(
        max_urls=args.max_urls,
        concurrency=args.concurrency,
        download_delay=args.download_delay,
        autothrottle=args.autothrottle,
        retries=args.retries,
        timeout=args.timeout,
        max_depth=args.max_depth,
        user_agent=args.user_agent or DEFAULT_USER_AGENT,
        impersonate=args.impersonate or None,
        proxy_pool=args.proxy_pool or [],
        allowed_domains=args.allow_domains or [],
        deny_patterns=args.deny_patterns or [],
        allow_patterns=args.allow_patterns or [],
        dynamic=bool(args.dynamic),
        follow_selector=args.follow_selector,
        schema=args.schema or None,
        strict_schema=args.strict_schema,
    )

    if args.schema_file and not args.schema:
        from .schema import load_schema_from_json, register_schema
        sch = load_schema_from_json(args.schema_file)
        register_schema(sch, replace=True)
        config.schema = sch.name
    elif args.schema:
        config.schema = args.schema

    # Build items using the selector/extract arguments if provided.
    selector = args.select
    mode = args.mode
    if args.select_xpath:
        selector, mode = args.select_xpath, "xpath"
    elif args.select_regex:
        selector, mode = args.select_regex, "regex"

    field_selectors: dict[str, str] = {}
    if args.extract:
        for spec in args.extract:
            if "=" in spec:
                k, v = spec.split("=", 1)
                field_selectors[k] = v.strip('"').strip("'")

    def item_builder(soup):
        sub = _Scraper().from_html(str(soup))
        try:
            if selector:
                sub.query(selector, mode=mode)
            if field_selectors:
                return list(sub.extract(**field_selectors))
            if selector:
                return list(sub.extract())
        except Exception:
            return []
        return []

    engine = CrawlEngine(config)
    console.print(f"[bold cyan]Crawling seed:[/bold cyan] {args.url}")
    crawl_results = list(engine.crawl(args.url, item_builder=item_builder if (selector or field_selectors) else None))

    items = []
    ok = sum(1 for r in crawl_results if r.status == "ok")
    err = sum(1 for r in crawl_results if r.status != "ok")
    for r in crawl_results:
        for it in r.items:
            if not it.url:
                it.url = r.url
            items.append(it)

    console.print(f"\n[bold green]Crawled {len(crawl_results)} URLs "
                  f"({ok} ok, {err} errors), {len(items)} items.[/bold green]")

    if args.export:
        if not args.output:
            console.print("[red]--output is required when using --export.[/red]")
            sys.exit(1)
        from .models import ScrapedResultSet
        rs = ScrapedResultSet(items)
        path = rs.export(args.export, args.output)
        console.print(f"[bold green]Exported to:[/bold green] {path}")


def _output_schema(results, args, console: Console) -> None:
    console.print(f"\n[bold green]{len(results)} records found.[/bold green]")
    if args.export:
        if not args.output:
            console.print("[red]--output is required when using --export.[/red]")
            sys.exit(1)
        path = results.export(args.export, args.output)
        console.print(f"[bold green]Exported to:[/bold green] {path}")
    elif args.raw:
        console.print_json(results.to_json())
    else:
        if not results:
            console.print("[yellow]No results.[/yellow]")
            return
        from rich.table import Table
        table = Table(show_header=True, header_style="bold magenta")
        for col in results.keys()[:12]:
            table.add_column(col, max_width=40, overflow="fold")
        for rec in results:
            row = [str(rec.get(c, ""))[:120] for c in results.keys()[:12]]
            table.add_row(*row)
        console.print(table)


def _output(results, args, console: Console) -> None:
    console.print(f"\n[bold green]{len(results)} results found.[/bold green]")

    if args.export:
        if not args.output:
            console.print("[red]--output is required when using --export.[/red]")
            sys.exit(1)
        path = results.export(args.export, args.output)
        console.print(f"[bold green]Exported to:[/bold green] {path}")
    elif args.raw:
        console.print_json(results.to_json())
    else:
        _print_table(results, console)


def _print_table(results, console: Console) -> None:
    if not results:
        console.print("[yellow]No results.[/yellow]")
        return
    sample = results[0]
    if hasattr(sample, "to_dict"):
        sample = sample.to_dict()
    table = Table(show_header=True, header_style="bold magenta")
    for col in list(sample.keys())[:8]:
        table.add_column(col, max_width=40, overflow="fold")
    for item in results:
        d = item.to_dict() if hasattr(item, "to_dict") else item
        row = [str(d.get(c, ""))[:80] for c in list(sample.keys())[:8]]
        table.add_row(*row)
    console.print(table)


def _list_of_dicts_to_json(data: list[dict]) -> str:
    import json
    return json.dumps(data, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
