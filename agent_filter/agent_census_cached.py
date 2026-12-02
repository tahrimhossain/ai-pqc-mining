#!/usr/bin/env python3
"""
Agent attribution census, rev 2.

Changes from rev 1, in response to review:

  - Evidence items are the primitive. Every label is derived from them and
    every derivation is auditable in agent_evidence.csv.
  - PR-wide evidence is never promoted to commit authorship. Commit labels
    and PR labels live in separate tables joined by commit_pr_membership.
  - Marker registry carries provenance and a verification status. Only
    verified markers enter the strict numerator. Two markers refuted by
    published validation are recorded as refuted so they are not re-added.
  - Agent scope separates implementation agents from review agents, and
    autonomous agents from interactive assistants.
  - Assistance mode separates autonomous execution from AI co-author
    disclosure. A trailer is a positive, but it is not the same construct
    as a bot-authored PR.
  - GraphQL truncation is detected and flagged for both associated PRs
    and PR commit lists.
  - Config-file scan reads history, not just HEAD.
  - PR-ref fetch success is recorded per repository.
  - Pickaxe is one invocation per term, opt-in, pilot only.
  - Validation sample explodes (evidence_type x agent) properly and
    stratifies the UNKNOWN recall block.

Usage:
    export GITHUB_TOKEN=...
    python agent_census.py --repos filter1_union_repositories.csv \
        --out census_results --since 2025-06-01 --until 2026-05-31
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd
import requests
from dotenv import load_dotenv

RULE_VERSION = "2026-07-28.r6-cache"

# Rename detection is explicit and its similarity threshold is pinned.
# Whether git performs rename detection at all depends on configuration
# (diff.renames), and the threshold decides whether an event surfaces as
# one R record or as a separate D and A pair. Both change the
# reconstructed presence spans, so the value is part of the method and is
# written into every config row.
RENAME_THRESHOLD = 50  # percent similarity, git default

GRAPHQL_URL = "https://api.github.com/graphql"
RECORD_SEP = "\x1e"
FIELD_SEP = "\x1f"
GIT_FORMAT = FIELD_SEP.join(
    ["%H", "%aI", "%an", "%ae", "%cn", "%ce", "%s", "%B"]
) + RECORD_SEP


# ============================================================
# AGENT SCOPE
# ============================================================
# Counting a review agent as an implementation author conflates two
# populations. Counting an interactive assistant as an autonomous agent
# conflates two constructs. Both distinctions are made here, once.

AUTONOMOUS = "autonomous_implementation"
INTERACTIVE = "interactive_assistant"
REVIEW = "review_agent"

AGENT_SCOPE = {
    "Devin": AUTONOMOUS,
    "GitHub Copilot": AUTONOMOUS,      # coding agent, not inline completion
    "OpenAI Codex": AUTONOMOUS,
    "Jules": AUTONOMOUS,
    "OpenHands": AUTONOMOUS,
    "Sweep": AUTONOMOUS,
    "Codegen": AUTONOMOUS,
    "Replit": AUTONOMOUS,
    "Claude Code": INTERACTIVE,
    "Cursor": INTERACTIVE,
    "Aider": INTERACTIVE,
    "Gemini CLI": INTERACTIVE,
    "Windsurf": INTERACTIVE,
    "Junie": INTERACTIVE,
    "CodeRabbit": REVIEW,
    "PR-Agent": REVIEW,
    "DeepSource": REVIEW,
    "Sourcery": REVIEW,
}

# Evidence classes, ordered strongest to weakest.
DIRECT_IDENTITY = "DIRECT_IDENTITY"
PLATFORM_WORKFLOW = "PLATFORM_WORKFLOW"
STRUCTURED_ATTRIBUTION = "STRUCTURED_ATTRIBUTION"
WEAK_CONTEXT = "WEAK_CONTEXT"

# Implementation = the tool authored the change. Autonomy is a separate
# axis, reported inside the implementation numerator rather than as a
# gate on it. Review agents are excluded from implementation entirely.
IMPLEMENTATION_SCOPES = {AUTONOMOUS, INTERACTIVE}

CLASS_RANK = {
    DIRECT_IDENTITY: 0,
    PLATFORM_WORKFLOW: 1,
    STRUCTURED_ATTRIBUTION: 2,
    WEAK_CONTEXT: 3,
}


# ============================================================
# MARKER REGISTRY
# ============================================================
# status:
#   verified    documented in a published detector or dataset method
#   provisional plausible, not yet sourced; EXCLUDED from strict counts
#   refuted     tested by published validation and found to yield nothing
#
# Verify provisional entries against the AIDev replication package
# (arXiv:2507.15003) and the WoC census replication package
# (arXiv:2606.24429) before publishing any number.

REGISTRY: list[dict[str, Any]] = [
    # --- author / committer email, case-insensitive substring ----------
    dict(marker="noreply@anthropic.com", agent="Claude Code",
         evidence_type="commit_author_email", evidence_class=DIRECT_IDENTITY,
         status="verified", source="WoC census correction 3"),
    dict(marker="devin-ai-integration", agent="Devin",
         evidence_type="commit_author_email", evidence_class=DIRECT_IDENTITY,
         status="verified", source="WoC census correction 6; AIDev Table 2"),
    dict(marker="copilot-swe-agent", agent="GitHub Copilot",
         evidence_type="commit_author_email", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="openhands@all-hands.dev", agent="OpenHands",
         evidence_type="commit_author_email", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="agent@cursor.com", agent="Cursor",
         evidence_type="commit_author_email", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="labs-jules", agent="Jules",
         evidence_type="commit_author_email", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="coderabbitai", agent="CodeRabbit",
         evidence_type="commit_author_email", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="codex-ai", agent="OpenAI Codex",
         evidence_type="commit_author_email", evidence_class=DIRECT_IDENTITY,
         status="refuted",
         source="WoC census correction 4: zero matches, Codex has no bot account"),

    # --- GitHub login, exact ------------------------------------------
    dict(marker="devin-ai-integration[bot]", agent="Devin",
         evidence_type="github_login", evidence_class=DIRECT_IDENTITY,
         status="verified", source="AIDev Table 2 collection query"),
    dict(marker="copilot-swe-agent[bot]", agent="GitHub Copilot",
         evidence_type="github_login", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="chatgpt-codex-connector[bot]", agent="OpenAI Codex",
         evidence_type="github_login", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="google-labs-jules[bot]", agent="Jules",
         evidence_type="github_login", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="cursoragent", agent="Cursor",
         evidence_type="github_login", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="claude[bot]", agent="Claude Code",
         evidence_type="github_login", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="openhands-agent", agent="OpenHands",
         evidence_type="github_login", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),
    dict(marker="coderabbitai[bot]", agent="CodeRabbit",
         evidence_type="github_login", evidence_class=DIRECT_IDENTITY,
         status="provisional", source="observed; unsourced"),

    # --- commit message signature, regex ------------------------------
    dict(marker=r"co-?authored-?by\s*:\s*claude", agent="Claude Code",
         evidence_type="commit_trailer", evidence_class=STRUCTURED_ATTRIBUTION,
         status="verified", source="AIDev Table 2 collection query"),
    dict(marker=r"generated with .{0,12}claude code", agent="Claude Code",
         evidence_type="message_signature", evidence_class=STRUCTURED_ATTRIBUTION,
         status="verified", source="WoC census Finding 4"),
    dict(marker=r"generated by replit|replit-commit-author\s*:", agent="Replit",
         evidence_type="message_signature", evidence_class=DIRECT_IDENTITY,
         status="verified", source="WoC census correction 2"),
    dict(marker=r"generated by codex|codex-cli", agent="OpenAI Codex",
         evidence_type="message_signature", evidence_class=DIRECT_IDENTITY,
         status="verified", source="WoC census correction 1"),
    dict(marker=r"^\s*aider:", agent="Aider",
         evidence_type="message_signature", evidence_class=STRUCTURED_ATTRIBUTION,
         status="verified", source="WoC census Type B"),
    dict(marker=r"co-?authored-?by\s*:.*copilot", agent="GitHub Copilot",
         evidence_type="commit_trailer", evidence_class=STRUCTURED_ATTRIBUTION,
         status="provisional", source="observed; unsourced"),
    dict(marker=r"co-?authored-?by\s*:\s*cursor", agent="Cursor",
         evidence_type="commit_trailer", evidence_class=STRUCTURED_ATTRIBUTION,
         status="provisional", source="observed; unsourced"),
    dict(marker=r"co-?authored-?by\s*:.*devin", agent="Devin",
         evidence_type="commit_trailer", evidence_class=STRUCTURED_ATTRIBUTION,
         status="provisional", source="observed; unsourced"),
    dict(marker=r"co-?authored-?by\s*:.*openhands", agent="OpenHands",
         evidence_type="commit_trailer", evidence_class=STRUCTURED_ATTRIBUTION,
         status="provisional", source="observed; unsourced"),

    # --- git author NAME suffix (matched on unresolved string) --------
    dict(marker=r"\(aider(\s|\)|,)", agent="Aider",
         evidence_type="author_name_suffix", evidence_class=STRUCTURED_ATTRIBUTION,
         status="verified", source="WoC census Type C"),
    dict(marker=r"aider\s*\((gpt|claude|o\d|deepseek|gemini|sonnet)", agent="Aider",
         evidence_type="author_name_suffix", evidence_class=STRUCTURED_ATTRIBUTION,
         status="provisional", source="observed; unsourced"),
    dict(marker=r"\[cursor\]", agent="Cursor",
         evidence_type="author_name_suffix", evidence_class=STRUCTURED_ATTRIBUTION,
         status="refuted",
         source="WoC census correction 5: zero matches, no such convention"),

    # --- PR head branch prefix ----------------------------------------
    dict(marker="codex/", agent="OpenAI Codex",
         evidence_type="pr_branch_prefix", evidence_class=PLATFORM_WORKFLOW,
         status="verified", source="AIDev Table 2 collection query"),
    dict(marker="copilot/", agent="GitHub Copilot",
         evidence_type="pr_branch_prefix", evidence_class=PLATFORM_WORKFLOW,
         status="verified", source="AIDev Table 2 collection query"),
    dict(marker="cursor/", agent="Cursor",
         evidence_type="pr_branch_prefix", evidence_class=PLATFORM_WORKFLOW,
         status="verified", source="AIDev Table 2 collection query"),
    dict(marker="devin/", agent="Devin",
         evidence_type="pr_branch_prefix", evidence_class=PLATFORM_WORKFLOW,
         status="provisional", source="observed; unsourced"),
    dict(marker="jules/", agent="Jules",
         evidence_type="pr_branch_prefix", evidence_class=PLATFORM_WORKFLOW,
         status="provisional", source="observed; unsourced"),
    dict(marker="openhands/", agent="OpenHands",
         evidence_type="pr_branch_prefix", evidence_class=PLATFORM_WORKFLOW,
         status="provisional", source="observed; unsourced"),
    dict(marker="sweep/", agent="Sweep",
         evidence_type="pr_branch_prefix", evidence_class=PLATFORM_WORKFLOW,
         status="provisional", source="observed; unsourced"),

    # --- PR body session URL ------------------------------------------
    dict(marker=r"app\.devin\.ai/sessions/", agent="Devin",
         evidence_type="pr_session_url", evidence_class=PLATFORM_WORKFLOW,
         status="provisional", source="observed; unsourced"),
    dict(marker=r"chatgpt\.com/codex/tasks/", agent="OpenAI Codex",
         evidence_type="pr_session_url", evidence_class=PLATFORM_WORKFLOW,
         status="provisional", source="observed; unsourced"),
    dict(marker=r"cursor\.com/(agents|bc)\?", agent="Cursor",
         evidence_type="pr_session_url", evidence_class=PLATFORM_WORKFLOW,
         status="provisional", source="observed; unsourced"),
    dict(marker=r"jules\.google\.com/task/", agent="Jules",
         evidence_type="pr_session_url", evidence_class=PLATFORM_WORKFLOW,
         status="provisional", source="observed; unsourced"),
]

ACTIVE = [r for r in REGISTRY if r["status"] in {"verified", "provisional"}]


def _compiled(evidence_type: str, escape: bool) -> list[tuple[Any, dict]]:
    out = []
    for rule in ACTIVE:
        if rule["evidence_type"] != evidence_type:
            continue
        pattern = re.escape(rule["marker"]) if escape else rule["marker"]
        out.append((re.compile(pattern, re.I | re.M), rule))
    return out


EMAIL_RULES_C = _compiled("commit_author_email", escape=True)
LOGIN_RULES_C = {
    r["marker"].lower(): r for r in ACTIVE if r["evidence_type"] == "github_login"
}
MESSAGE_RULES_C = _compiled("message_signature", escape=False) + _compiled(
    "commit_trailer", escape=False
)
NAME_RULES_C = _compiled("author_name_suffix", escape=False)
BRANCH_RULES_C = [
    r for r in ACTIVE if r["evidence_type"] == "pr_branch_prefix"
]
SESSION_RULES_C = _compiled("pr_session_url", escape=False)


# --- rule-based automation, excluded from every agent numerator -------

NON_AGENT_BOT_LOGINS = {
    "dependabot[bot]", "dependabot-preview[bot]", "renovate[bot]",
    "github-actions[bot]", "pre-commit-ci[bot]", "mergify[bot]",
    "snyk-bot", "pyup-bot", "greenkeeper[bot]", "restyled-io[bot]",
    "allcontributors[bot]", "imgbot[bot]", "codecov[bot]",
    "sonarcloud[bot]", "web-flow",
}

NON_AGENT_BOT_EMAIL = re.compile(
    r"dependabot|renovate|github-actions|pre-commit-ci|snyk-bot|pyup|greenkeeper",
    re.I,
)


# --- Type D configuration files, repo-level adoption only -------------

CONFIG_FILES = {
    "CLAUDE.md": "Claude Code",
    ".claude": "Claude Code",
    "AGENTS.md": "OpenAI Codex",
    "copilot-instructions.md": "GitHub Copilot",
    ".cursorrules": "Cursor",
    ".cursor": "Cursor",
    ".windsurfrules": "Windsurf",
    ".aider.conf.yml": "Aider",
    ".replit": "Replit",
    "GEMINI.md": "Gemini CLI",
    ".coderabbit.yaml": "CodeRabbit",
    ".junie": "Junie",
    ".devin.yaml": "Devin",
    "sweep.yaml": "Sweep",
    ".pr_agent.toml": "PR-Agent",
    ".sourcery.yaml": "Sourcery",
    ".deepsource.toml": "DeepSource",
}

MARKER_AVAILABILITY = {
    "Aider": "2024-06", "OpenHands": "2024-08", "Devin": "2024-12",
    "GitHub Copilot": "2025-01", "Cursor": "2025-01",
    "Claude Code": "2025-02", "Jules": "2025-02", "OpenAI Codex": "2025-05",
}


# ============================================================
# EVIDENCE COLLECTION
# ============================================================

def _low(value: Any) -> str:
    return (value or "").strip().lower()


def match_context(text: str, start: int, end: int, radius: int = 200) -> str:
    """Bounded window around the match. Trailers and generated-by footers
    sit at the END of a message, so a head-anchored excerpt omits exactly
    the text a labeler needs to adjudicate."""
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(text) else ""
    return f"{prefix}{text[left:right]}{suffix}"


def context_hash(context: str) -> str:
    if not context:
        return ""
    return hashlib.sha256(context.encode("utf-8", errors="replace")).hexdigest()


def evidence_item(
    rule: dict,
    value: str,
    channel: str,
    context: str = "",
    match_start: int = -1,
    match_end: int = -1,
) -> dict[str, Any]:
    return {
        "evidence_context": context,
        "context_hash": context_hash(context),
        "match_start": match_start,
        "match_end": match_end,
        "agent": rule["agent"],
        "agent_scope": AGENT_SCOPE.get(rule["agent"], "unknown"),
        "evidence_type": rule["evidence_type"],
        "evidence_class": rule["evidence_class"],
        "evidence_value": value[:200],
        "marker_status": rule["status"],
        "source_channel": channel,
        "rule_version": RULE_VERSION,
    }


def commit_evidence(commit: dict[str, Any]) -> tuple[list[dict], list[str]]:
    """Evidence attributable to THIS commit only. No PR context."""
    found: list[dict] = []
    excluded: list[str] = []

    for login_key, email_key, name_key in (
        ("author_login", "author_email", "author_name"),
        ("committer_login", "committer_email", "committer_name"),
    ):
        login = _low(commit.get(login_key))
        email = commit.get(email_key) or ""
        name = commit.get(name_key) or ""

        if login in NON_AGENT_BOT_LOGINS or NON_AGENT_BOT_EMAIL.search(email):
            excluded.append(login or email)
            continue

        if login in LOGIN_RULES_C:
            found.append(evidence_item(LOGIN_RULES_C[login], login, "commit"))

        for pattern, rule in EMAIL_RULES_C:
            if pattern.search(email):
                found.append(evidence_item(rule, email, "commit"))

        for pattern, rule in NAME_RULES_C:
            if pattern.search(name):
                found.append(evidence_item(rule, name, "commit"))

    body = commit.get("full_message") or ""

    for pattern, rule in MESSAGE_RULES_C:
        match = pattern.search(body)
        if match:
            found.append(evidence_item(
                rule, match.group(0), "commit",
                match_context(body, match.start(), match.end()),
                match.start(), match.end(),
            ))

    return found, excluded


def pr_context_evidence(pull_request: dict[str, Any]) -> tuple[list[dict], list[str]]:
    """Evidence from the PR envelope. Never attributed to a single commit."""
    found: list[dict] = []
    excluded: list[str] = []

    head = _low((pull_request.get("head") or {}).get("ref"))

    for rule in BRANCH_RULES_C:
        if head.startswith(rule["marker"]):
            found.append(evidence_item(rule, head, "pr"))

    body = pull_request.get("body") or ""

    for pattern, rule in SESSION_RULES_C:
        match = pattern.search(body)
        if match:
            found.append(evidence_item(
                rule, match.group(0), "pr",
                match_context(body, match.start(), match.end()),
                match.start(), match.end(),
            ))

    for pattern, rule in MESSAGE_RULES_C:
        match = pattern.search(body)
        if match:
            item = evidence_item(
                rule, match.group(0), "pr",
                match_context(body, match.start(), match.end()),
                match.start(), match.end(),
            )
            item["evidence_type"] = "pr_body_" + rule["evidence_type"]
            item["evidence_class"] = WEAK_CONTEXT
            found.append(item)

    user = pull_request.get("user") or {}
    login = _low(user.get("login"))

    if login in NON_AGENT_BOT_LOGINS:
        excluded.append(login)
    elif login in LOGIN_RULES_C:
        found.append(evidence_item(LOGIN_RULES_C[login], login, "pr"))
    elif user.get("type") == "Bot" and login:
        found.append(
            {
                "evidence_context": "", "context_hash": "",
                "match_start": -1, "match_end": -1,
                "agent": "",
                "agent_scope": "unknown",
                "evidence_type": "pr_unidentified_bot_author",
                "evidence_class": WEAK_CONTEXT,
                "evidence_value": login,
                "marker_status": "unidentified",
                "source_channel": "pr",
                "rule_version": RULE_VERSION,
            }
        )

    return found, excluded


# ============================================================
# LABEL DERIVATION
# ============================================================

def filter_items(
    items: Iterable[dict],
    *,
    scopes: set[str] | None = None,
    verified_only: bool = False,
) -> list[dict]:
    """Select evidence items by agent scope and marker verification status."""
    selected = [
        item for item in items
        if item.get("agent")
        and (scopes is None or item["agent_scope"] in scopes)
    ]

    if verified_only:
        selected = [i for i in selected if i["marker_status"] == "verified"]

    return selected


def assistance_modes(items: Iterable[dict]) -> set[str]:
    """All constructs the evidence supports. A commit can support several:
    a Devin identity plus a Claude trailer is autonomous execution AND a
    co-author disclosure, and collapsing that to one label loses a fact."""
    modes: set[str] = set()

    for item in items:
        if not item.get("agent"):
            continue

        scope = item["agent_scope"]
        klass = item["evidence_class"]

        if scope == REVIEW:
            modes.add("REVIEW_AGENT")
        elif klass in {DIRECT_IDENTITY, PLATFORM_WORKFLOW}:
            modes.add(
                "AUTONOMOUS_AGENT" if scope == AUTONOMOUS
                else "INTERACTIVE_AI_ASSISTANCE"
            )
        elif klass == STRUCTURED_ATTRIBUTION:
            modes.add("AI_COAUTHOR_DISCLOSURE")

    return modes


def summarize_evidence(items: list[dict], excluded: list[str]) -> dict[str, Any]:
    """Scope-aware roll-up. Every numerator downstream reads from here."""
    impl_all = filter_items(items, scopes=IMPLEMENTATION_SCOPES)
    impl_strict = filter_items(
        items, scopes=IMPLEMENTATION_SCOPES, verified_only=True
    )
    autonomous = filter_items(items, scopes={AUTONOMOUS})
    interactive = filter_items(items, scopes={INTERACTIVE})
    review = filter_items(items, scopes={REVIEW})
    every = filter_items(items)

    best = min((CLASS_RANK[i["evidence_class"]] for i in impl_all), default=None)
    modes = assistance_modes(every)

    return {
        "n_evidence": len(items),
        # implementation numerators
        "has_implementation_strict": int(bool(impl_strict)),
        "has_implementation_any": int(bool(impl_all)),
        "implementation_agents_strict": ";".join(sorted({i["agent"] for i in impl_strict})),
        "implementation_agents": ";".join(sorted({i["agent"] for i in impl_all})),
        # constructs, reported separately, never summed into the above
        "has_autonomous_agent": int(bool(autonomous)),
        "has_interactive_assistance": int(bool(interactive)),
        "has_coauthor_disclosure": int("AI_COAUTHOR_DISCLOSURE" in modes),
        "has_review_agent": int(bool(review)),
        "review_agents": ";".join(sorted({i["agent"] for i in review})),
        # provenance
        "agents_all": ";".join(sorted({i["agent"] for i in every})),
        "evidence_types": ";".join(sorted({i["evidence_type"] for i in items})),
        "strongest_impl_class": (
            next(k for k, v in CLASS_RANK.items() if v == best)
            if best is not None else ""
        ),
        "assistance_modes": ";".join(sorted(modes)),
        "excluded_bots": ";".join(sorted(set(excluded))),
        "rule_version": RULE_VERSION,
    }


def commit_label(
    own: dict[str, Any],
    sibling_implementation: bool,
    pr_implementation: bool,
) -> str:
    """Commit-level label. Only implementation-scope evidence promotes a
    commit. Review-agent activity never produces an authorship label."""
    if own["has_implementation_any"]:
        return "DIRECT_AGENT_COMMIT"

    if own["excluded_bots"]:
        return "AUTOMATION_BOT"

    if own["has_review_agent"]:
        return "REVIEW_AGENT_TOUCHED"

    if sibling_implementation:
        return "HUMAN_COMMIT_IN_MIXED_PR"

    if pr_implementation:
        return "COMMIT_IN_AGENT_PR"

    return "UNKNOWN"


# ============================================================
# GIT
# ============================================================

def run_git(args: list[str], cwd: Path | None = None, timeout: int = 3600) -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True, text=True, timeout=timeout, check=False,
    )

    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:4])} failed: {done.stderr[-1500:]}")

    return done.stdout


def history_revisions(scope: str) -> list[str]:
    """Translate the explicit study scope into Git revision arguments.

    branches is the recommended census scope: it includes every ordinary
    branch while excluding refs/pull/*, tags, and other auxiliary refs.
    """
    if scope == "head":
        return ["HEAD"]
    if scope == "branches":
        return ["--branches"]
    if scope == "all":
        return ["--all"]
    raise ValueError(f"Unknown history scope: {scope}")


def prepare_clone(
    repository: str,
    clone_root: Path,
    *,
    fetch_pr_refs: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Prepare a blobless bare clone.

    PR refs are deliberately opt-in. Pull-request association and commit lists
    are collected through GraphQL, so fetching refs/pull/* only enlarges every
    local history traversal without adding information to the normal pipeline.
    """
    path = clone_root / repository.replace("/", "__")

    if path.exists():
        run_git(
            ["fetch", "--prune", "--force", "--quiet", "origin"],
            cwd=path,
        )
    else:
        run_git([
            "clone", "--bare", "--filter=blob:none", "--no-tags", "--quiet",
            f"https://github.com/{repository}.git", str(path),
        ])

    status = {
        "pr_ref_fetch_requested": int(fetch_pr_refs),
        "pr_ref_fetch_success": 0,
        "pr_ref_fetch_error": "",
    }

    if not fetch_pr_refs:
        return path, status

    done = subprocess.run(
        ["git", "fetch", "--quiet", "origin", "+refs/pull/*/head:refs/pull/*"],
        cwd=str(path), capture_output=True, text=True,
        timeout=1800, check=False,
    )
    status["pr_ref_fetch_success"] = int(done.returncode == 0)
    status["pr_ref_fetch_error"] = (done.stderr or "").strip()[:300]

    if done.returncode != 0:
        time.sleep(5)
        retry = subprocess.run(
            ["git", "fetch", "--quiet", "origin", "+refs/pull/*/head:refs/pull/*"],
            cwd=str(path), capture_output=True, text=True,
            timeout=1800, check=False,
        )
        status["pr_ref_fetch_success"] = int(retry.returncode == 0)
        status["pr_ref_fetch_error"] = (
            "" if retry.returncode == 0 else (retry.stderr or "").strip()[:300]
        )

    return path, status


def parse_log(output: str) -> Iterator[dict[str, Any]]:
    for record in output.split(RECORD_SEP):
        if not record.strip():
            continue

        fields = record.strip("\n").split(FIELD_SEP)

        if len(fields) < 8:
            continue

        yield {
            "commit_sha": fields[0], "authored_at": fields[1],
            "author_name": fields[2], "author_email": fields[3],
            "committer_name": fields[4], "committer_email": fields[5],
            "commit_subject": fields[6], "full_message": fields[7],
            "author_login": "", "committer_login": "",
        }


def iter_commits(
    path: Path,
    since: str,
    until: str,
    pickaxe_terms: list[str] | None,
    history_scope: str,
) -> tuple[dict[str, dict], int]:
    """Non-merge commits in the window. Merge count reported separately."""
    revisions = history_revisions(history_scope)
    base = [
        "log", *revisions, f"--since={since}", f"--until={until}",
        "--date=iso-strict", f"--format={GIT_FORMAT}",
    ]

    commits: dict[str, dict] = {}

    if pickaxe_terms:
        # One invocation per term. Multiple -S in one git log is not a
        # documented union, so the terms are unioned here on SHA.
        for term in pickaxe_terms:
            for row in parse_log(
                run_git(base + ["--no-merges", "-S", term], cwd=path)
            ):
                commits.setdefault(row["commit_sha"], row)
    else:
        for row in parse_log(run_git(base + ["--no-merges"], cwd=path)):
            commits[row["commit_sha"]] = row

    merge_count = int(
        run_git(
            ["rev-list", *revisions, "--merges", "--count",
             f"--since={since}", f"--until={until}"],
            cwd=path,
        ).strip() or "0"
    )

    return commits, merge_count


DIRECTORY_MARKERS = {".claude", ".cursor", ".junie"}


def config_pathspecs(marker: str) -> list[str]:
    """Git tracks files, not directories. Directory markers need globs."""
    if marker in DIRECTORY_MARKERS:
        return [f":(glob){marker}/**", f":(glob)**/{marker}/**"]

    return [marker, f":(glob)**/{marker}"]


def path_matches_marker(path_name: str, marker: str) -> bool:
    parts = path_name.split("/")
    if marker in DIRECTORY_MARKERS:
        return marker in parts
    return path_name == marker or path_name.endswith("/" + marker)


def presence_intervals(events: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Reconstruct [present_from, present_until] spans for one path."""
    spans: list[tuple[str, str]] = []
    open_at: str | None = None

    for stamp, action in sorted(events):
        if action == "A" and open_at is None:
            open_at = stamp
        elif action == "D" and open_at is not None:
            spans.append((open_at, stamp))
            open_at = None

    if open_at is not None:
        spans.append((open_at, ""))

    return spans


def overlaps_window(spans: list[tuple[str, str]], since: str, until: str) -> bool:
    for begins, ends in spans:
        if begins[:10] > until:
            continue
        if ends and ends[:10] < since:
            continue
        return True

    return False


def all_config_path_events(
    path: Path,
    history_scope: str,
) -> dict[str, list[tuple[str, str]]]:
    """Collect A/D/rename events for every configuration marker in one walk."""
    pathspecs = sorted({
        spec
        for marker in CONFIG_FILES
        for spec in config_pathspecs(marker)
    })
    output = run_git(
        ["log", *history_revisions(history_scope),
         f"-M{RENAME_THRESHOLD}%", "--diff-filter=ADR",
         "--name-status", f"--format={RECORD_SEP}%aI", "--", *pathspecs],
        cwd=path, timeout=3600,
    )

    events: dict[str, list[tuple[str, str]]] = {}

    for block in output.split(RECORD_SEP):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue

        stamp = lines[0].strip()

        for line in lines[1:]:
            parts = line.split("\t")
            status = parts[0].strip()

            if status.startswith("R") and len(parts) >= 3:
                events.setdefault(parts[1], []).append((stamp, "D"))
                events.setdefault(parts[2], []).append((stamp, "A"))
            elif status.startswith("A") and len(parts) >= 2:
                events.setdefault(parts[1], []).append((stamp, "A"))
            elif status.startswith("D") and len(parts) >= 2:
                events.setdefault(parts[1], []).append((stamp, "D"))

    return events


def scan_config_history(
    path: Path,
    repository: str,
    since: str,
    until: str,
    history_scope: str,
) -> list[dict[str, Any]]:
    """Type D repository-adoption evidence, produced by one Git traversal."""
    try:
        head_listing = set(
            run_git(["ls-tree", "-r", "--name-only", "HEAD"], cwd=path, timeout=600)
            .splitlines()
        )
    except RuntimeError:
        head_listing = set()

    try:
        every_event = all_config_path_events(path, history_scope)
    except RuntimeError:
        return []

    rows: list[dict[str, Any]] = []

    for marker, agent in CONFIG_FILES.items():
        events = {
            path_name: path_events
            for path_name, path_events in every_event.items()
            if path_matches_marker(path_name, marker)
        }

        if not events:
            continue

        per_path = {p: presence_intervals(e) for p, e in events.items()}
        in_window = any(
            overlaps_window(spans, since, until) for spans in per_path.values()
        )

        all_adds = [t for e in events.values() for t, action in e if action == "A"]
        all_dels = [t for e in events.values() for t, action in e if action == "D"]

        if not all_adds:
            continue

        at_head = any(path_matches_marker(p, marker) for p in head_listing)
        live_paths = [p for p, spans in per_path.items() if spans and not spans[-1][1]]

        rows.append({
            "repository": repository,
            "agent": agent,
            "agent_scope": AGENT_SCOPE.get(agent, "unknown"),
            "config_marker": marker,
            "n_paths": len(per_path),
            "n_paths_still_present": len(live_paths),
            "example_paths": ";".join(sorted(per_path)[:5]),
            "first_added": min(all_adds),
            "last_deleted": max(all_dels) if all_dels else "",
            "present_at_head": int(at_head),
            "possibly_present_during_window": int(in_window),
            "config_history_scope": history_scope,
            "evidence_type": "config_file",
            "evidence_class": "REPO_ADOPTION",
            "rename_threshold_pct": RENAME_THRESHOLD,
            "rule_version": RULE_VERSION,
        })

    return rows

# ============================================================
# PERSISTENT ENTITY CACHE
# ============================================================


def stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8", errors="replace")
    return hashlib.sha256(encoded).hexdigest()


def commit_analysis_input(commit: dict[str, Any]) -> dict[str, Any]:
    return {
        key: commit.get(key, "")
        for key in [
            "commit_sha", "full_message", "author_name", "author_email",
            "author_login", "committer_name", "committer_email",
            "committer_login",
        ]
    }


def pr_analysis_input(pr: dict[str, Any]) -> dict[str, Any]:
    return {
        "number": pr.get("number"),
        "body": pr.get("body", ""),
        "head": pr.get("head", {}),
        "user": pr.get("user", {}),
        "commits": [
            commit_analysis_input(commit)
            for commit in pr.get("commits", [])
        ],
    }


class CensusCache:
    """SQLite cache for raw GitHub entities and rule-versioned analyses."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self._pending_analysis = 0
        self._initialize()

    def _initialize(self) -> None:
        self.connection.executescript("""
        CREATE TABLE IF NOT EXISTS commit_discovery (
            repository TEXT NOT NULL,
            commit_sha TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            associated_prs_total INTEGER NOT NULL,
            complete INTEGER NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (repository, commit_sha)
        );

        CREATE TABLE IF NOT EXISTS commit_pr_map (
            repository TEXT NOT NULL,
            commit_sha TEXT NOT NULL,
            pr_number INTEGER NOT NULL,
            PRIMARY KEY (repository, commit_sha, pr_number)
        );

        CREATE TABLE IF NOT EXISTS pull_requests (
            repository TEXT NOT NULL,
            pr_number INTEGER NOT NULL,
            github_updated_at TEXT,
            payload_json TEXT NOT NULL,
            complete INTEGER NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (repository, pr_number)
        );

        CREATE TABLE IF NOT EXISTS commit_analysis (
            repository TEXT NOT NULL,
            commit_sha TEXT NOT NULL,
            rule_version TEXT NOT NULL,
            input_hash TEXT NOT NULL,
            result_json TEXT NOT NULL,
            PRIMARY KEY (repository, commit_sha, rule_version, input_hash)
        );

        CREATE TABLE IF NOT EXISTS pr_analysis (
            repository TEXT NOT NULL,
            pr_number INTEGER NOT NULL,
            rule_version TEXT NOT NULL,
            input_hash TEXT NOT NULL,
            result_json TEXT NOT NULL,
            PRIMARY KEY (repository, pr_number, rule_version, input_hash)
        );
        """)
        self.connection.commit()

    def get_commit_discovery(
        self, repository: str, commit_sha: str,
    ) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT payload_json, associated_prs_total, complete
            FROM commit_discovery
            WHERE repository = ? AND commit_sha = ? AND complete = 1
            """,
            (repository, commit_sha),
        ).fetchone()
        if row is None:
            return None

        numbers = [
            int(item["pr_number"])
            for item in self.connection.execute(
                """
                SELECT pr_number FROM commit_pr_map
                WHERE repository = ? AND commit_sha = ?
                ORDER BY pr_number
                """,
                (repository, commit_sha),
            ).fetchall()
        ]
        return {
            "commit": json.loads(row["payload_json"]),
            "pr_numbers": numbers,
            "associated_prs_total": int(row["associated_prs_total"]),
            "associated_prs_truncated": 0,
        }

    def put_commit_discovery(
        self,
        repository: str,
        commit_sha: str,
        commit: dict[str, Any],
        pr_numbers: Iterable[int],
        associated_prs_total: int,
        complete: bool,
    ) -> None:
        numbers = sorted({int(number) for number in pr_numbers})
        with self.connection:
            self.connection.execute(
                """
                INSERT OR REPLACE INTO commit_discovery (
                    repository, commit_sha, payload_json,
                    associated_prs_total, complete, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    repository, commit_sha, json.dumps(commit),
                    int(associated_prs_total), int(complete), utc_now(),
                ),
            )
            self.connection.execute(
                "DELETE FROM commit_pr_map WHERE repository = ? AND commit_sha = ?",
                (repository, commit_sha),
            )
            self.connection.executemany(
                """
                INSERT OR IGNORE INTO commit_pr_map (
                    repository, commit_sha, pr_number
                ) VALUES (?, ?, ?)
                """,
                [(repository, commit_sha, number) for number in numbers],
            )

    def get_pr(self, repository: str, number: int) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT payload_json FROM pull_requests
            WHERE repository = ? AND pr_number = ? AND complete = 1
            """,
            (repository, int(number)),
        ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def put_pr(self, repository: str, pr: dict[str, Any]) -> None:
        with self.connection:
            self.connection.execute(
                """
                INSERT OR REPLACE INTO pull_requests (
                    repository, pr_number, github_updated_at,
                    payload_json, complete, fetched_at
                ) VALUES (?, ?, ?, ?, 1, ?)
                """,
                (
                    repository, int(pr["number"]), pr.get("updated_at", ""),
                    json.dumps(pr), utc_now(),
                ),
            )

    def get_commit_analysis(
        self,
        repository: str,
        commit_sha: str,
        input_hash: str,
    ) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT result_json FROM commit_analysis
            WHERE repository = ? AND commit_sha = ?
              AND rule_version = ? AND input_hash = ?
            """,
            (repository, commit_sha, RULE_VERSION, input_hash),
        ).fetchone()
        return json.loads(row["result_json"]) if row else None

    def put_commit_analysis(
        self,
        repository: str,
        commit_sha: str,
        input_hash: str,
        result: dict[str, Any],
    ) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO commit_analysis (
                repository, commit_sha, rule_version, input_hash, result_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                repository, commit_sha, RULE_VERSION,
                input_hash, json.dumps(result),
            ),
        )
        self._analysis_written()

    def get_pr_analysis(
        self,
        repository: str,
        number: int,
        input_hash: str,
    ) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT result_json FROM pr_analysis
            WHERE repository = ? AND pr_number = ?
              AND rule_version = ? AND input_hash = ?
            """,
            (repository, int(number), RULE_VERSION, input_hash),
        ).fetchone()
        return json.loads(row["result_json"]) if row else None

    def put_pr_analysis(
        self,
        repository: str,
        number: int,
        input_hash: str,
        result: dict[str, Any],
    ) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO pr_analysis (
                repository, pr_number, rule_version, input_hash, result_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                repository, int(number), RULE_VERSION,
                input_hash, json.dumps(result),
            ),
        )
        self._analysis_written()

    def _analysis_written(self) -> None:
        self._pending_analysis += 1
        if self._pending_analysis >= 500:
            self.flush()

    def flush(self) -> None:
        self.connection.commit()
        self._pending_analysis = 0

    def close(self) -> None:
        self.flush()
        self.connection.close()


# ============================================================
# GITHUB GRAPHQL
# ============================================================

COMMIT_FRAGMENT = """
fragment C on Commit {
  oid
  message
  author { name email user { login } }
  committer { name email user { login } }
  associatedPullRequests(first: 100) {
    totalCount
    pageInfo { hasNextPage endCursor }
    nodes { number }
  }
}
"""

COMMIT_PRS_QUERY = """
query($owner:String!,$name:String!,$oid:GitObjectID!,$cursor:String){
  repository(owner:$owner,name:$name){
    object(oid:$oid){
      ... on Commit {
        associatedPullRequests(first:100, after:$cursor){
          pageInfo { hasNextPage endCursor }
          nodes { number }
        }
      }
    }
  }
}
"""

PULL_REQUEST_QUERY = """
query($owner:String!,$name:String!,$number:Int!){
  repository(owner:$owner,name:$name){
    pullRequest(number:$number){
      number state merged mergedAt createdAt updatedAt
      title body url headRefName
      author { login __typename }
      commits(first:100){
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes { commit {
          oid message
          author { name email user { login } }
          committer { name email user { login } }
        } }
      }
    }
  }
}
"""

PR_COMMITS_QUERY = """
query($owner:String!,$name:String!,$number:Int!,$cursor:String){
  repository(owner:$owner,name:$name){
    pullRequest(number:$number){
      commits(first:100, after:$cursor){
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes { commit {
          oid message
          author { name email user { login } }
          committer { name email user { login } }
        } }
      }
    }
  }
}
"""


def build_commit_query(shas: list[str]) -> str:
    selections = "\n".join(
        f'  c{i}: object(oid: "{sha}") {{ ... on Commit {{ ...C }} }}'
        for i, sha in enumerate(shas)
    )
    return (
        "query($owner:String!,$name:String!){\n"
        "  repository(owner:$owner,name:$name){\n"
        f"{selections}\n  }}\n}}\n{COMMIT_FRAGMENT}"
    )


def graphql(session: requests.Session, query: str, variables: dict) -> dict:
    for attempt in range(6):
        try:
            response = session.post(
                GRAPHQL_URL,
                data=json.dumps({"query": query, "variables": variables}),
                timeout=120,
            )
        except requests.RequestException as error:
            wait = min(15 * (2 ** attempt), 240)
            print(
                f"    GraphQL transport error: {error}; retrying in {wait}s",
                flush=True,
            )
            time.sleep(wait)
            continue

        if response.status_code == 401:
            raise RuntimeError("GitHub rejected the token.")

        if response.status_code in {403, 429} or response.status_code >= 500:
            wait = min(30 * (2 ** attempt), 900)
            print(
                f"    GraphQL HTTP {response.status_code}; retrying in {wait}s",
                flush=True,
            )
            time.sleep(wait)
            continue

        response.raise_for_status()
        payload = response.json()

        if "errors" in payload:
            messages = "; ".join(e.get("message", "") for e in payload["errors"])
            if "rate limit" in messages.lower() or "timeout" in messages.lower():
                print(
                    f"    GraphQL error: {messages}; retrying in 60s",
                    flush=True,
                )
                time.sleep(60)
                continue
            raise RuntimeError(f"GraphQL: {messages}")

        repository = (payload.get("data") or {}).get("repository")
        if repository is None:
            raise RuntimeError("GraphQL repository was not returned.")
        return repository

    raise RuntimeError("GraphQL failed after retries.")


def flatten(node: dict) -> dict[str, Any]:
    author = node.get("author") or {}
    committer = node.get("committer") or {}
    return {
        "commit_sha": node.get("oid", ""),
        "full_message": node.get("message", ""),
        "author_name": author.get("name", ""),
        "author_email": author.get("email", ""),
        "author_login": (author.get("user") or {}).get("login") or "",
        "committer_name": committer.get("name", ""),
        "committer_email": committer.get("email", ""),
        "committer_login": (committer.get("user") or {}).get("login") or "",
    }


def page_commit_pr_numbers(
    session: requests.Session,
    repository: str,
    commit_sha: str,
    cursor: str,
) -> list[int]:
    owner, name = repository.split("/", 1)
    numbers: list[int] = []
    previous_cursor = ""

    while cursor:
        if cursor == previous_cursor:
            raise RuntimeError(
                f"Associated-PR pagination stopped advancing for {commit_sha}"
            )
        previous_cursor = cursor

        data = graphql(
            session, COMMIT_PRS_QUERY,
            {"owner": owner, "name": name, "oid": commit_sha, "cursor": cursor},
        )
        obj = data.get("object") or {}
        block = obj.get("associatedPullRequests") or {}
        numbers.extend(
            int(node["number"])
            for node in block.get("nodes", [])
            if node.get("number") is not None
        )
        info = block.get("pageInfo") or {}
        cursor = info.get("endCursor") if info.get("hasNextPage") else ""

    return numbers


def discover_commits(
    session: requests.Session,
    cache: CensusCache,
    repository: str,
    shas: list[str],
    *,
    batch: int,
    refresh_cache: bool,
) -> dict[str, dict[str, Any]]:
    """Fetch each commit identity and its complete associated-PR number set."""
    owner, name = repository.split("/", 1)
    out: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    if not refresh_cache:
        for sha in shas:
            cached = cache.get_commit_discovery(repository, sha)
            if cached is None:
                missing.append(sha)
            else:
                out[sha] = cached
    else:
        missing = list(shas)

    print(
        f"    commit discovery: {len(out):,} cache hits, "
        f"{len(missing):,} API fetches",
        flush=True,
    )

    total_batches = (len(missing) + batch - 1) // batch if missing else 0

    for batch_number, start in enumerate(range(0, len(missing), batch), start=1):
        window = missing[start:start + batch]
        print(
            f"    commit GraphQL batch {batch_number}/{total_batches}",
            flush=True,
        )
        data = graphql(
            session, build_commit_query(window),
            {"owner": owner, "name": name},
        )

        for index, sha in enumerate(window):
            node = data.get(f"c{index}")
            if not node:
                # Preserve the commit in the result, but mark PR ascertainment
                # incomplete. This row is intentionally not cache-reused.
                out[sha] = {
                    "commit": {},
                    "pr_numbers": [],
                    "associated_prs_total": 0,
                    "associated_prs_truncated": 1,
                }
                continue

            associated = node.get("associatedPullRequests") or {}
            numbers = [
                int(item["number"])
                for item in associated.get("nodes", [])
                if item.get("number") is not None
            ]
            info = associated.get("pageInfo") or {}

            if info.get("hasNextPage"):
                numbers.extend(
                    page_commit_pr_numbers(
                        session, repository, sha, info.get("endCursor") or "",
                    )
                )

            numbers = sorted(set(numbers))
            total = int(associated.get("totalCount", len(numbers)))
            complete = len(numbers) == total
            record = {
                "commit": flatten(node),
                "pr_numbers": numbers,
                "associated_prs_total": total,
                "associated_prs_truncated": int(not complete),
            }
            out[sha] = record
            cache.put_commit_discovery(
                repository, sha, record["commit"], numbers, total, complete,
            )

    return out


def page_pr_commits(
    session: requests.Session,
    repository: str,
    number: int,
    cursor: str,
) -> list[dict[str, Any]]:
    owner, name = repository.split("/", 1)
    commits: dict[str, dict[str, Any]] = {}
    previous_cursor = ""

    while cursor:
        if cursor == previous_cursor:
            raise RuntimeError(
                f"PR commit pagination stopped advancing for PR #{number}"
            )
        previous_cursor = cursor

        data = graphql(
            session, PR_COMMITS_QUERY,
            {"owner": owner, "name": name, "number": number, "cursor": cursor},
        )
        block = ((data.get("pullRequest") or {}).get("commits") or {})

        for entry in block.get("nodes", []):
            node = entry.get("commit")
            if node:
                commit = flatten(node)
                commits[commit["commit_sha"]] = commit

        info = block.get("pageInfo") or {}
        cursor = info.get("endCursor") if info.get("hasNextPage") else ""

    return list(commits.values())


def fetch_complete_pr(
    session: requests.Session,
    repository: str,
    number: int,
) -> dict[str, Any]:
    owner, name = repository.split("/", 1)
    data = graphql(
        session, PULL_REQUEST_QUERY,
        {"owner": owner, "name": name, "number": int(number)},
    )
    node = data.get("pullRequest")
    if not node:
        raise RuntimeError(f"Pull request #{number} was not returned.")

    block = node.get("commits") or {}
    commits: dict[str, dict[str, Any]] = {}
    for entry in block.get("nodes", []):
        commit_node = entry.get("commit")
        if commit_node:
            commit = flatten(commit_node)
            commits[commit["commit_sha"]] = commit

    info = block.get("pageInfo") or {}
    if info.get("hasNextPage"):
        for commit in page_pr_commits(
            session, repository, number, info.get("endCursor") or "",
        ):
            commits[commit["commit_sha"]] = commit

    total = int(block.get("totalCount", len(commits)))
    if len(commits) != total:
        raise RuntimeError(
            f"PR #{number} pagination returned {len(commits)} of {total} commits."
        )

    author = node.get("author") or {}
    return {
        "number": int(node.get("number", number)),
        "state": node.get("state"),
        "merged": node.get("merged"),
        "merged_at": node.get("mergedAt"),
        "created_at": node.get("createdAt"),
        "updated_at": node.get("updatedAt"),
        "title": node.get("title"),
        "body": node.get("body") or "",
        "html_url": node.get("url"),
        "head": {"ref": node.get("headRefName") or ""},
        "user": {
            "login": author.get("login") or "",
            "type": "Bot" if author.get("__typename") == "Bot" else "User",
        },
        "commits": list(commits.values()),
        "n_commits_total": total,
        "commits_truncated": 0,
    }


def fetch_unique_prs(
    session: requests.Session,
    cache: CensusCache,
    repository: str,
    numbers: Iterable[int],
    *,
    refresh_cache: bool,
) -> dict[int, dict[str, Any]]:
    unique = sorted({int(number) for number in numbers})
    out: dict[int, dict[str, Any]] = {}
    missing: list[int] = []

    if not refresh_cache:
        for number in unique:
            cached = cache.get_pr(repository, number)
            if cached is None:
                missing.append(number)
            else:
                out[number] = cached
    else:
        missing = unique

    print(
        f"    unique PRs: {len(unique):,}; {len(out):,} cache hits, "
        f"{len(missing):,} API fetches",
        flush=True,
    )

    for index, number in enumerate(missing, start=1):
        if index == 1 or index % 25 == 0 or index == len(missing):
            print(f"    PR fetch {index}/{len(missing)}", flush=True)
        pr = fetch_complete_pr(session, repository, number)
        cache.put_pr(repository, pr)
        out[number] = pr

    return out


def merge_records(local: dict, remote: dict | None) -> dict:
    merged = dict(local)

    if remote:
        for key, value in remote.items():
            if value:
                merged[key] = value
        if local.get("full_message"):
            merged["full_message"] = local["full_message"]  # %B is authoritative

    return merged


def analyze_commit_cached(
    cache: CensusCache,
    repository: str,
    commit: dict[str, Any],
    *,
    refresh_cache: bool,
) -> dict[str, Any]:
    sha = str(commit.get("commit_sha", ""))
    input_hash = stable_hash(commit_analysis_input(commit))

    if not refresh_cache:
        cached = cache.get_commit_analysis(repository, sha, input_hash)
        if cached is not None:
            return cached

    items, excluded = commit_evidence(commit)
    result = {
        "items": items,
        "excluded": excluded,
        "summary": summarize_evidence(items, excluded),
    }
    cache.put_commit_analysis(repository, sha, input_hash, result)
    return result


def analyze_pr_cached(
    cache: CensusCache,
    repository: str,
    pr: dict[str, Any],
    commit_analyses: dict[str, dict[str, Any]],
    *,
    refresh_cache: bool,
) -> dict[str, Any]:
    number = int(pr["number"])
    input_hash = stable_hash(pr_analysis_input(pr))

    if not refresh_cache:
        cached = cache.get_pr_analysis(repository, number, input_hash)
        if cached is not None:
            return cached

    envelope_items, excluded = pr_context_evidence(pr)
    all_commit_items: list[dict[str, Any]] = []
    implementation_commit_shas: list[str] = []

    for commit in pr.get("commits", []):
        sha = commit["commit_sha"]
        analysis = commit_analyses[sha]
        all_commit_items.extend(analysis["items"])
        if analysis["summary"]["has_implementation_any"]:
            implementation_commit_shas.append(sha)

    result = {
        "envelope_items": envelope_items,
        "excluded": excluded,
        "summary": summarize_evidence(
            envelope_items + all_commit_items, excluded,
        ),
        "implementation_commit_shas": sorted(set(implementation_commit_shas)),
    }
    cache.put_pr_analysis(repository, number, input_hash, result)
    return result

# ============================================================
# PER-REPOSITORY
# ============================================================

def process_repository(
    session: requests.Session,
    cache: CensusCache,
    repository: str,
    tier: str,
    clone_root: Path,
    since: str,
    until: str,
    pickaxe: list[str] | None,
    keep_clone: bool,
    *,
    history_scope: str,
    config_history_scope: str,
    fetch_pr_refs: bool,
    graphql_batch: int,
    refresh_cache: bool,
) -> dict[str, list[dict]]:
    print("    preparing clone", flush=True)
    path, fetch_status = prepare_clone(
        repository, clone_root, fetch_pr_refs=fetch_pr_refs,
    )

    print("    scanning config history in one traversal", flush=True)
    config_rows = scan_config_history(
        path, repository, since, until, config_history_scope,
    )

    print("    enumerating commits", flush=True)
    local, merge_count = iter_commits(
        path, since, until, pickaxe, history_scope,
    )

    print(
        f"    commits={len(local)} merges={merge_count} "
        f"config={len(config_rows)}",
        flush=True,
    )

    commit_rows: list[dict] = []
    pr_rows: list[dict] = []
    membership_rows: list[dict] = []
    evidence_rows: list[dict] = []

    if local:
        discovered = discover_commits(
            session, cache, repository, list(local),
            batch=graphql_batch, refresh_cache=refresh_cache,
        )

        unique_pr_numbers = {
            number
            for record in discovered.values()
            for number in record.get("pr_numbers", [])
        }
        prs_by_number = fetch_unique_prs(
            session, cache, repository, unique_pr_numbers,
            refresh_cache=refresh_cache,
        )

        # One canonical record per SHA. Local %B messages take precedence;
        # PR-only siblings remain available through the cached PR payload.
        commit_records: dict[str, dict[str, Any]] = {}
        for sha, base in local.items():
            remote = (discovered.get(sha) or {}).get("commit")
            commit_records[sha] = merge_records(base, remote)

        for pr in prs_by_number.values():
            for pr_commit in pr.get("commits", []):
                sha = pr_commit["commit_sha"]
                if sha in local:
                    commit_records[sha] = merge_records(local[sha], pr_commit)
                else:
                    commit_records.setdefault(sha, pr_commit)

        print(
            f"    analyzing {len(commit_records):,} unique commits once",
            flush=True,
        )
        commit_analyses = {
            sha: analyze_commit_cached(
                cache, repository, commit,
                refresh_cache=refresh_cache,
            )
            for sha, commit in commit_records.items()
        }

        print(
            f"    analyzing {len(prs_by_number):,} unique PRs once",
            flush=True,
        )
        pr_analyses = {
            number: analyze_pr_cached(
                cache, repository, pr, commit_analyses,
                refresh_cache=refresh_cache,
            )
            for number, pr in prs_by_number.items()
        }
        cache.flush()

        # Commit-level evidence is emitted once for every census commit.
        for sha in local:
            for item in commit_analyses[sha]["items"]:
                evidence_rows.append({
                    "repository": repository,
                    "commit_sha": sha,
                    "pr_number": "",
                    "evidence_role": "focal_commit",
                    "inside_study_window": 1,
                    **item,
                })

        # PR envelope and member-commit evidence are emitted once per PR.
        for number, pr in prs_by_number.items():
            analysis = pr_analyses[number]
            summary = analysis["summary"]

            for item in analysis["envelope_items"]:
                evidence_rows.append({
                    "repository": repository,
                    "commit_sha": "",
                    "pr_number": number,
                    "evidence_role": "pr_envelope",
                    "inside_study_window": "",
                    **item,
                })

            for pr_commit in pr.get("commits", []):
                member_sha = pr_commit["commit_sha"]
                for item in commit_analyses[member_sha]["items"]:
                    evidence_rows.append({
                        "repository": repository,
                        "commit_sha": member_sha,
                        "pr_number": number,
                        "evidence_role": "pr_member_commit",
                        "inside_study_window": int(member_sha in local),
                        **item,
                    })

            pr_rows.append({
                "repository": repository,
                "candidate_tier": tier,
                "pr_number": number,
                "pr_state": pr["state"],
                "pr_merged": int(bool(pr["merged"])),
                "pr_created_at": pr["created_at"],
                "pr_updated_at": pr.get("updated_at", ""),
                "pr_merged_at": pr["merged_at"],
                "pr_author": pr["user"]["login"],
                "pr_head_ref": pr["head"]["ref"],
                "pr_title": pr["title"],
                "pr_url": pr["html_url"],
                "pr_n_commits_seen": len(pr["commits"]),
                "pr_n_commits_total": pr["n_commits_total"],
                "pr_commits_truncated": pr["commits_truncated"],
                "pr_has_implementation": summary["has_implementation_any"],
                "pr_has_implementation_strict": summary["has_implementation_strict"],
                "pr_implementation_agents": summary["implementation_agents"],
                "pr_implementation_agents_strict": summary[
                    "implementation_agents_strict"
                ],
                "pr_has_review_agent": summary["has_review_agent"],
                "pr_review_agents": summary["review_agents"],
                "pr_evidence_types": summary["evidence_types"],
                "pr_assistance_modes": summary["assistance_modes"],
                "pr_body_excerpt": (pr["body"] or "")[:400],
                "collected_at_utc": utc_now(),
            })

        for sha, base in local.items():
            record = discovered.get(sha, {})
            commit = commit_records[sha]
            own = commit_analyses[sha]["summary"]
            pr_numbers = [
                number
                for number in record.get("pr_numbers", [])
                if number in pr_analyses
            ]

            pr_implementation = False
            sibling_implementation = False

            for number in pr_numbers:
                pr_summary = pr_analyses[number]["summary"]
                implementation_shas = set(
                    pr_analyses[number]["implementation_commit_shas"]
                )

                pr_implementation |= bool(pr_summary["has_implementation_any"])
                sibling_implementation |= bool(implementation_shas - {sha})

                membership_rows.append({
                    "repository": repository,
                    "commit_sha": sha,
                    "pr_number": number,
                    "commit_has_direct_implementation": own[
                        "has_implementation_any"
                    ],
                    "commit_direct_agents": own["implementation_agents"],
                    "pr_has_implementation": pr_summary["has_implementation_any"],
                    "pr_implementation_agents": pr_summary[
                        "implementation_agents"
                    ],
                    "pr_has_review_agent": pr_summary["has_review_agent"],
                    "rule_version": RULE_VERSION,
                })

            commit_rows.append({
                "repository": repository,
                "candidate_tier": tier,
                "commit_sha": sha,
                "authored_at": base["authored_at"],
                "author_month": base["authored_at"][:7],
                "commit_subject": base["commit_subject"],
                "author_email": commit.get("author_email", ""),
                "author_login": commit.get("author_login", ""),
                "n_associated_prs": len(pr_numbers),
                "associated_prs_total": record.get(
                    "associated_prs_total", len(pr_numbers)
                ),
                "associated_prs_truncated": record.get(
                    "associated_prs_truncated", 1
                ),
                "direct_authorship_label": commit_label(
                    own, sibling_implementation, pr_implementation
                ),
                "direct_agents": own["implementation_agents"],
                "direct_agents_strict": own["implementation_agents_strict"],
                "has_implementation_strict": own["has_implementation_strict"],
                "has_implementation_any": own["has_implementation_any"],
                "has_autonomous_agent": own["has_autonomous_agent"],
                "has_interactive_assistance": own["has_interactive_assistance"],
                "has_coauthor_disclosure": own["has_coauthor_disclosure"],
                "has_review_agent": own["has_review_agent"],
                "review_agents": own["review_agents"],
                "direct_evidence_types": own["evidence_types"],
                "direct_strongest_class": own["strongest_impl_class"],
                "assistance_modes": own["assistance_modes"],
                "excluded_bots": own["excluded_bots"],
                "author_name": commit.get("author_name", ""),
                "commit_url": f"https://github.com/{repository}/commit/{sha}",
                "message_excerpt": (commit.get("full_message") or "")[:400],
                **fetch_status,
                "history_scope": history_scope,
                "n_merge_commits_in_repo": merge_count,
                "rule_version": RULE_VERSION,
                "collected_at_utc": utc_now(),
            })

    if not keep_clone and path.exists():
        shutil.rmtree(path, ignore_errors=True)

    return {
        "commits": commit_rows,
        "pull_requests": pr_rows,
        "commit_pr_membership": membership_rows,
        "agent_evidence": evidence_rows,
        "repo_config": config_rows,
    }

# ============================================================
# IO
# ============================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_rows(path: Path, rows: list[dict], keys: list[str]) -> None:
    """Append one completed repository without rereading the whole dataset.

    Deduplication is performed once at the end. If a schema changes inside an
    existing output directory, fall back to one union rewrite so columns remain
    aligned.
    """
    if not rows:
        return

    frame = pd.DataFrame(rows)

    if not path.exists() or path.stat().st_size == 0:
        frame.to_csv(path, index=False)
        return

    existing_columns = list(pd.read_csv(path, nrows=0).columns)
    if existing_columns == list(frame.columns):
        frame.to_csv(path, mode="a", header=False, index=False)
        return

    old = pd.read_csv(path)
    combined = pd.concat([old, frame], ignore_index=True, sort=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(tmp, index=False)
    tmp.replace(path)


def compact_csv(path: Path, keys: list[str]) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return

    frame = pd.read_csv(path)
    usable = [key for key in keys if key in frame.columns]
    if usable:
        frame = frame.drop_duplicates(subset=usable, keep="first")

    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def compact_outputs(out_dir: Path) -> None:
    print("\nCompacting output tables once...", flush=True)
    for name, keys in DEDUP_KEYS.items():
        compact_csv(out_dir / f"{name}.csv", keys)
    compact_csv(out_dir / "errors.csv", ["repository", "error"])


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


DEDUP_KEYS = {
    "commits": ["repository", "commit_sha"],
    "pull_requests": ["repository", "pr_number"],
    "commit_pr_membership": ["repository", "commit_sha", "pr_number"],
    "agent_evidence": [
        "repository", "commit_sha", "pr_number", "evidence_role",
        "evidence_type", "evidence_value",
    ],
    "repo_config": ["repository", "config_marker"],
}

# ============================================================
# VALIDATION SAMPLE
# ============================================================

PUBLIC_COLUMNS = [
    "repository", "commit_sha", "pr_number", "evidence_role",
    "inside_study_window", "agent", "agent_scope", "evidence_type",
    "evidence_class", "evidence_value", "marker_status", "source_channel",
    "rule_version", "commit_url", "pr_url", "context_hash",
    "match_start", "match_end", "cell", "direct_authorship_label",
]

# Columns that can carry unrelated repository prose or personal data.
PRIVATE_ONLY = {"evidence_context", "message_excerpt", "pr_body_excerpt"}


def sanitize_evidence_value(row: pd.Series) -> str:
    """Keep the matched attribution signal, drop the personal payload.

    evidence_value is normally the narrow marker itself, which is safe and
    necessary for reproduction. Two evidence types are exceptions: an
    author email is the person, and an author-name suffix carries the
    person's name alongside the tool tag.
    """
    kind = str(row.get("evidence_type", ""))
    value = str(row.get("evidence_value", ""))

    if kind == "commit_author_email":
        domain = value.rsplit("@", 1)[-1] if "@" in value else ""
        digest = hashlib.sha256(value.lower().encode()).hexdigest()[:16]
        return f"@{domain}|sha256:{digest}"

    if kind == "author_name_suffix":
        # Report the rule that fired, not the observed personal name.
        return "[matched author-name suffix rule]"

    return value


def split_public_private(sample: pd.DataFrame, out_dir: Path) -> None:
    """Two-tier release.

    private: full context windows, for hand labeling and error analysis.
    public:  matched signal, provenance, rule version, source URL, and a
             hash of the context. Replicators recover the surrounding
             public text from the commit or PR URL.
    """
    private_path = out_dir / "validation_sample_private.csv"
    sample.to_csv(private_path, index=False)

    public = sample.copy()

    if "evidence_value" in public.columns:
        public["evidence_value"] = public.apply(sanitize_evidence_value, axis=1)

    for column in PRIVATE_ONLY:
        if column in public.columns:
            public = public.drop(columns=[column])

    keep = [c for c in PUBLIC_COLUMNS if c in public.columns]
    public = public[keep]
    public["hand_label"] = ""
    public.to_csv(out_dir / "validation_sample_public.csv", index=False)

    print(f"  private (full context): {private_path.name}")
    print(f"  public  (hashed context, {len(keep)} cols): "
          "validation_sample_public.csv")


def write_validation_sample(out_dir: Path, per_cell: int, seed: int) -> None:
    """Denormalized adjudication artifact.

    The evidence table stays normalized. The sample is joined against
    commits and pull_requests so a labeler can tell genuine attribution
    from a quoted trailer, a revert of an agent commit, or PR-template
    residue without opening the repository.
    """
    evidence_path = out_dir / "agent_evidence.csv"
    commits_path = out_dir / "commits.csv"
    prs_path = out_dir / "pull_requests.csv"

    commits = (
        pd.read_csv(commits_path).fillna("") if commits_path.exists()
        else pd.DataFrame()
    )
    prs = pd.read_csv(prs_path).fillna("") if prs_path.exists() else pd.DataFrame()

    blocks: list[pd.DataFrame] = []

    if evidence_path.exists():
        evidence = pd.read_csv(evidence_path).fillna("")
        evidence["cell"] = (
            evidence["evidence_type"] + " | "
            + evidence["agent"].replace("", "?") + " | "
            + evidence["marker_status"]
        )

        picked = pd.concat(
            [
                group.sample(min(per_cell, len(group)), random_state=seed)
                for _, group in evidence.groupby("cell")
            ],
            ignore_index=True,
        )

        commit_cols = [
            c for c in [
                "commit_sha", "repository", "commit_subject",
                "commit_url", "author_name", "author_login", "author_email",
                "authored_at", "direct_authorship_label", "assistance_modes",
            ] if not commits.empty and c in commits.columns
        ]

        if commit_cols:
            picked = picked.merge(
                commits[commit_cols], on=["repository", "commit_sha"],
                how="left", suffixes=("", "_commit"),
            )

        pr_cols = [
            c for c in [
                "pr_number", "repository", "pr_title", "pr_url", "pr_author",
                "pr_head_ref", "pr_body_excerpt", "pr_implementation_agents",
            ] if not prs.empty and c in prs.columns
        ]

        if pr_cols:
            picked["pr_number"] = pd.to_numeric(
                picked["pr_number"], errors="coerce"
            )
            prs = prs.copy()
            prs["pr_number"] = pd.to_numeric(prs["pr_number"], errors="coerce")
            picked = picked.merge(
                prs[pr_cols], on=["repository", "pr_number"],
                how="left", suffixes=("", "_pr"),
            )

        blocks.append(picked)

    if not commits.empty:
        unknown = commits[commits["direct_authorship_label"] == "UNKNOWN"].copy()

        if len(unknown):
            unknown["stratum"] = (
                "m=" + unknown["author_month"].astype(str)
                + " pr=" + (unknown["n_associated_prs"] > 0).astype(int).astype(str)
            )

            per_stratum = max(2, 200 // max(1, unknown["stratum"].nunique()))
            block = pd.concat(
                [
                    group.sample(min(per_stratum, len(group)), random_state=seed)
                    for _, group in unknown.groupby("stratum")
                ],
                ignore_index=True,
            )
            block["cell"] = "UNKNOWN recall | " + block["stratum"]
            blocks.append(block)

    if not blocks:
        print("Nothing to sample.")
        return

    sample = pd.concat(blocks, ignore_index=True)
    front = [c for c in ["cell", "evidence_role", "evidence_context",
                         "evidence_value", "agent", "marker_status"]
             if c in sample.columns]
    sample = sample[front + [c for c in sample.columns if c not in front]]
    sample["hand_label"] = ""      # TP / FP / UNCERTAIN
    sample["hand_agent"] = ""
    sample["hand_construct"] = ""  # autonomous / interactive / disclosure / review
    sample["label_note"] = ""
    print(f"Validation sample: {len(sample)} rows, {sample['cell'].nunique()} cells")
    split_public_private(sample, out_dir)


# ============================================================
# SUMMARY
# ============================================================

def summarize(out_dir: Path) -> None:
    print("\n" + "=" * 70)
    print(f"SUMMARY   rule_version={RULE_VERSION}")
    print("=" * 70)

    commits_path = out_dir / "commits.csv"

    if not commits_path.exists():
        print("No commits collected.")
        return

    commits = pd.read_csv(commits_path).fillna("")
    total = max(len(commits), 1)

    print(f"\nCommits in window: {len(commits):,}")
    print(commits["direct_authorship_label"].value_counts().to_string())

    verified = commits["has_implementation_strict"].astype(int).sum()
    expanded = commits["has_implementation_any"].astype(int).sum()
    workflow = expanded + len(
        commits[commits["direct_authorship_label"].isin(
            ["COMMIT_IN_AGENT_PR", "HUMAN_COMMIT_IN_MIXED_PR"]
        )]
    )

    print("\nIMPLEMENTATION-AGENT MEASURES (review agents excluded)")
    print(f"  verified direct trace     {verified:>8,}  {verified / total:6.2%}")
    print("    commit has direct evidence from a verified marker")
    print(f"  expanded direct trace     {expanded:>8,}  {expanded / total:6.2%}")
    print("    direct evidence from a verified or provisional marker")
    print(f"  workflow-inclusive trace  {workflow:>8,}  {workflow / total:6.2%}")
    print("    direct evidence, or the commit sits in an agent-involved PR")
    print("\n  The workflow-inclusive figure counts commits participating in")
    print("  agent-involved development workflows. It is NOT a count of")
    print("  agent-authored commits, and must not be reported as one.")

    print("\nBY CONSTRUCT (a commit can satisfy several)")
    for column, label in [
        ("has_autonomous_agent", "autonomous implementation"),
        ("has_interactive_assistance", "interactive assistance"),
        ("has_coauthor_disclosure", "co-author disclosure"),
        ("has_review_agent", "review-agent activity"),
    ]:
        if column in commits.columns:
            count = commits[column].astype(int).sum()
            print(f"  {label:<28}{count:>8,}  {count / total:6.2%}")

    impl = commits[commits["direct_agents"] != ""]

    if len(impl):
        print("\nImplementation agents, direct evidence:")
        print(impl["direct_agents"].str.split(";").explode()
              .value_counts().to_string())

    review = commits[commits["review_agents"] != ""]

    if len(review):
        print("\nReview agents (reported separately, never summed in):")
        print(review["review_agents"].str.split(";").explode()
              .value_counts().to_string())

    print("\nASCERTAINMENT")

    truncated = int((commits["associated_prs_truncated"].astype(int) == 1).sum())

    if truncated:
        print(f"  {truncated:,} commits have >20 associated PRs. Associated-PR")
        print("  enumeration is INCOMPLETE for these. Exclude them from any")
        print("  analysis requiring complete PR-channel ascertainment.")
    else:
        print("  No commit exceeded 20 associated PRs.")

    if "pr_ref_fetch_requested" in commits.columns:
        requested = commits[commits["pr_ref_fetch_requested"].astype(int) == 1]
        failed = requested[requested["pr_ref_fetch_success"].astype(int) == 0]
        if len(failed):
            print(f"  Optional PR-ref fetch failed for "
                  f"{failed['repository'].nunique()} repositories.")
    else:
        failed = commits[commits["pr_ref_fetch_success"].astype(int) == 0]
        if len(failed):
            print(f"  PR-ref fetch failed for {failed['repository'].nunique()} "
                  "repositories; their recall is not comparable.")

    prs_path = out_dir / "pull_requests.csv"

    if prs_path.exists():
        prs = pd.read_csv(prs_path).fillna("")
        print(f"\nPull requests: {len(prs):,}   with implementation agent: "
              f"{int(prs['pr_has_implementation'].astype(int).sum()):,}")

        cut = int((prs["pr_commits_truncated"].astype(int) == 1).sum())

        if cut:
            print(f"  WARNING: {cut} PRs had unrecoverable commit pagination.")

    config_path = out_dir / "repo_config.csv"

    if config_path.exists():
        config = pd.read_csv(config_path)
        print("\nType D config adoption (repository-level, NOT a numerator):")
        print(config.groupby(["agent", "present_at_head"]).size().to_string())
        print("  possibly_present_during_window unions per-path presence")
        print("  spans, but pools A/D events across all refs, so a delete on")
        print("  an abandoned branch can close a span main still holds open.")

    provisional = [r for r in ACTIVE if r["status"] == "provisional"]
    refuted = [r for r in REGISTRY if r["status"] == "refuted"]
    print(f"\nRegistry: {len(ACTIVE) - len(provisional)} verified, "
          f"{len(provisional)} provisional, {len(refuted)} refuted.")
    print("  Provisional markers count only toward the expanded measure.")

    print("\nMarker availability. Curves are structurally zero before these:")
    for agent, month in sorted(MARKER_AVAILABILITY.items(), key=lambda x: x[1]):
        print(f"  {month}  {agent}")


# ============================================================
# MAIN
# ============================================================

def write_public_evidence(out_dir: Path) -> None:
    """Sanitized copy of the full evidence table for the replication package.
    agent_evidence.csv itself stays internal because it holds context windows."""
    source = out_dir / "agent_evidence.csv"

    if not source.exists():
        return

    evidence = pd.read_csv(source).fillna("")
    evidence["evidence_value"] = evidence.apply(sanitize_evidence_value, axis=1)

    for column in PRIVATE_ONLY:
        if column in evidence.columns:
            evidence = evidence.drop(columns=[column])

    target = out_dir / "agent_evidence_public.csv"
    evidence.to_csv(target, index=False)
    print(f"\nPublic evidence table: {target.name} "
          f"({len(evidence):,} rows, context replaced by context_hash)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repos", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("./census_results"))
    parser.add_argument("--since", default="2025-06-01")
    parser.add_argument("--until", default="2026-05-31")
    parser.add_argument("--tiers", nargs="*", default=None)
    parser.add_argument("--max-repos", type=int, default=None)
    parser.add_argument(
        "--pickaxe", nargs="*", default=None,
        help="PILOT ONLY. Restrict to commits touching these terms. "
             "Omit for the census: full enumeration is the census mode.",
    )
    parser.add_argument(
        "--history-scope", choices=["head", "branches", "all"],
        default="branches",
        help="Commit denominator. 'branches' excludes pull refs and tags.",
    )
    parser.add_argument(
        "--config-history-scope", choices=["head", "branches", "all"],
        default="branches",
        help="Revision scope for the single-pass config-history scan.",
    )
    parser.add_argument(
        "--fetch-pr-refs", action="store_true",
        help="Opt in to refs/pull/* fetching. Not needed for GraphQL PR analysis.",
    )
    parser.add_argument(
        "--graphql-batch", type=int, default=20,
        help="Operational batch size only; it does not truncate traversal.",
    )
    parser.add_argument(
        "--cache", type=Path, default=None,
        help="SQLite entity cache. Default: <out>/census_cache.sqlite",
    )
    parser.add_argument(
        "--refresh-cache", action="store_true",
        help="Refetch raw GitHub entities and recompute cached analyses.",
    )
    parser.add_argument("--keep-clones", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-cell", type=int, default=30)
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--dump-registry", action="store_true")
    args = parser.parse_args()

    if args.graphql_batch < 1:
        parser.error("--graphql-batch must be at least 1")

    args.out.mkdir(parents=True, exist_ok=True)

    if args.dump_registry:
        pd.DataFrame(REGISTRY).to_csv(args.out / "marker_registry.csv", index=False)
        print(f"Wrote {args.out / 'marker_registry.csv'}")
        return

    if args.sample_only:
        write_validation_sample(args.out, args.per_cell, args.seed)
        return

    load_dotenv("../../.env")
    load_dotenv()
    token = os.getenv("GITHUB_TOKEN")

    if not token:
        sys.exit("GITHUB_TOKEN is not set.")

    if shutil.which("git") is None:
        sys.exit("git is not on PATH.")

    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "pqc-agent-census",
    })

    repositories = pd.read_csv(args.repos).drop_duplicates(subset=["repository"])

    if args.tiers:
        repositories = repositories[
            repositories["candidate_tier"].isin(args.tiers)
        ]

    if args.max_repos:
        repositories = repositories.head(args.max_repos)

    repositories = repositories.reset_index(drop=True)

    clone_root = args.out / "repositories"
    clone_root.mkdir(parents=True, exist_ok=True)

    progress_path = args.out / "progress.json"
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        prior_version = progress.get("rule_version")
        if prior_version and prior_version != RULE_VERSION:
            sys.exit(
                f"Output directory uses rule version {prior_version}, but this "
                f"script uses {RULE_VERSION}. Use a new --out directory or "
                "remove the prior output tables and progress.json."
            )
    else:
        progress = {"rule_version": RULE_VERSION, "done": [], "failed": {}}

    progress.setdefault("rule_version", RULE_VERSION)
    progress.setdefault("done", [])
    progress.setdefault("failed", {})
    done = set(progress["done"])

    pd.DataFrame(REGISTRY).to_csv(args.out / "marker_registry.csv", index=False)

    cache_path = args.cache or (args.out / "census_cache.sqlite")
    cache = CensusCache(cache_path)

    mode = "PILOT pickaxe" if args.pickaxe else "CENSUS full enumeration"
    print(
        f"{mode} | {len(repositories)} repos | {args.since}..{args.until} "
        f"| history={args.history_scope} | cache={cache_path}",
        flush=True,
    )

    try:
        for index, row in repositories.iterrows():
            repository = str(row["repository"])
            print(f"\n[{index + 1}/{len(repositories)}] {repository}", flush=True)

            if repository in done:
                print("    done already", flush=True)
                continue

            try:
                tables = process_repository(
                    session, cache, repository,
                    str(row.get("candidate_tier", "")),
                    clone_root, args.since, args.until,
                    args.pickaxe, args.keep_clones,
                    history_scope=args.history_scope,
                    config_history_scope=args.config_history_scope,
                    fetch_pr_refs=args.fetch_pr_refs,
                    graphql_batch=args.graphql_batch,
                    refresh_cache=args.refresh_cache,
                )

                for name, rows in tables.items():
                    append_rows(
                        args.out / f"{name}.csv", rows, DEDUP_KEYS[name],
                    )

                progress["done"].append(repository)
                progress["failed"].pop(repository, None)
                done.add(repository)

            except Exception as error:  # noqa: BLE001
                print(f"    ERROR: {error}", flush=True)
                progress["failed"][repository] = {
                    "error": str(error), "at": utc_now(),
                }
                append_rows(
                    args.out / "errors.csv",
                    [{"repository": repository,
                      "error": str(error), "at": utc_now()}],
                    ["repository", "error"],
                )

            write_json_atomic(progress_path, progress)
            cache.flush()
    finally:
        cache.close()

    compact_outputs(args.out)
    summarize(args.out)
    write_validation_sample(args.out, args.per_cell, args.seed)
    write_public_evidence(args.out)

if __name__ == "__main__":
    main()