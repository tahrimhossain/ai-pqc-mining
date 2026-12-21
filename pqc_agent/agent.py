"""LangChain agent connected to a read-only GitHub MCP and an isolated shell."""

import asyncio
import json
import os
import re
from pathlib import Path

from .models import Classification
from .sandbox import Sandbox


class SourceUnavailable(RuntimeError):
    """GitHub could not provide the assigned repository or commit."""


class GitHubRequestFailed(RuntimeError):
    """A GitHub request failed for a reason other than a missing source."""


def response_text(output):
    """Flatten an MCP tool response to plain text. Content is untrusted data."""
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts = [str(block["text"]) for block in output
                 if isinstance(block, dict) and "text" in block]
        if parts:
            return "\n".join(parts)
    return str(output)


def _error_candidates(text):
    """Yield the whole text and any content-block texts it wraps as JSON."""
    yield str(text).strip()
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return
    if isinstance(data, list):
        for block in data:
            if isinstance(block, dict) and "text" in block:
                yield str(block["text"]).strip()


def github_error(text):
    """Return a GitHub error category for an MCP error response, else None.

    Only responses beginning with GitHub MCP error prefixes are treated as
    errors, so commit or file content that merely mentions "404" is not
    misread as a failed request. Responses that arrive wrapped as a JSON
    list of content blocks are unwrapped before the prefix check.
    """
    for candidate in _error_candidates(text):
        t = candidate.lstrip().lower()
        if t.startswith("no commit found"):
            return "not_found"
        if t.startswith(("failed to get", "failed to list", "failed to read")):
            if "404" in t or "not found" in t or "no commit found" in t:
                return "not_found"
            if "403" in t or "forbidden" in t or "not accessible" in t:
                return "forbidden"
            if "429" in t or "rate limit" in t:
                return "rate_limited"
            return "github_error"
    return None


def commit_page_info(output):
    """Return (file_count, patchless_filenames), or (None, None) if unparseable.

    Binary and renamed files legitimately have no patch field; they are
    reported separately instead of failing the whole page.
    """
    try:
        data = json.loads(output) if isinstance(output, str) else output
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict) and "text" in data[0]:
            data = json.loads(data[0]["text"])
        files = data.get("files") if isinstance(data, dict) else None
        if not isinstance(files, list):
            return None, None
        patchless = [f.get("filename", "?") for f in files
                     if isinstance(f, dict) and not isinstance(f.get("patch"), str)]
        return len(files), patchless
    except (ValueError, TypeError):
        return None, None


_API_EVIDENCE_RE = re.compile(
    r"(?:^|/)repos/[^/\s]+/[^/\s]+/(?:commits|git/trees|git/blobs|contents)/",
    re.IGNORECASE,
)


def is_url_like_path(path):
    """Reject API endpoint strings posing as repository file paths."""
    p = str(path).strip()
    low = p.lower()
    if "://" in low or "api.github.com" in low:
        return True
    return _API_EVIDENCE_RE.search(p) is not None


def validate_evidence(classification, calls, commit_sha):
    """Every cited path and revision must appear in retrievable material.

    Responses flagged as GitHub errors are ignored: an error message that
    echoes the requested API URL is not evidence of a repository file.
    """
    retrievable = [c for c in calls if not c["error"]]
    for evidence in classification.evidence:
        if is_url_like_path(evidence.path):
            raise ValueError("evidence path is an API URL, not a repository file path")
        path_seen = any(evidence.path in c["text"] for c in retrievable)
        revision_seen = (
            evidence.revision.lower() == commit_sha.lower()
            or any(evidence.revision.lower() in c["text"].lower() for c in retrievable)
            or any(c["kind"] == "file" and str(c["target"]).lower() == evidence.revision.lower()
                   for c in retrievable))
        if not path_seen or not revision_seen:
            raise ValueError("evidence path or revision not found in retrieved material")


def commit_source_status(commit_calls):
    """Classify recorded commit-page outcomes: ok | source_unavailable | rate_limited | failed.

    A single 404/403 among otherwise-failed requests is definitive: GitHub
    has told us the source does not exist or is inaccessible.
    """
    if not commit_calls:
        return "ok"
    if not all(c["error"] for c in commit_calls):
        return "ok"  # at least one page retrieved; completeness handles the rest
    error_kinds = {c["error"] for c in commit_calls if c["error"]}
    if error_kinds & {"not_found", "forbidden"}:
        return "source_unavailable"
    if "rate_limited" in error_kinds:
        return "rate_limited"
    return "failed"


def evidence_completeness(calls, max_tool_chars):
    """Return (complete, problems, patchless_files) for recorded GitHub calls.

    Agents may probe one page past the end of the file list; errored or
    unparsed pages beyond the last confirmed page are expected and are not
    counted as missing evidence. Binary and renamed files legitimately lack
    patches; they are reported separately, not treated as missing evidence,
    provided the file list itself is complete and untruncated.
    """
    problems = []
    commit_calls = [c for c in calls if c["kind"] == "commit"]
    parsed = {c["target"]: c for c in commit_calls if c["file_count"] is not None}
    terminal = [n for n, c in parsed.items() if c["file_count"] < c.get("per_page", 100)]
    last_page = min(terminal) if terminal else None
    paginated = bool(terminal) and all(n in parsed for n in range(1, last_page + 1))
    if not paginated:
        problems.append("patch pagination was not fully verified")
    if any(len(c["text"]) > max_tool_chars for c in calls):
        problems.append("a tool response was truncated")
    patchless = []
    for c in commit_calls:
        if last_page is not None and isinstance(c["target"], int) and c["target"] > last_page:
            continue
        if c["file_count"] is None:
            if "a commit response could not be parsed" not in problems:
                problems.append("a commit response could not be parsed")
        else:
            patchless.extend(c.get("patchless") or [])
    return (not problems), problems, patchless


def failure_category(exc):
    """Map an exception to a sanitized (category, reason) pair for the ledger.

    Messages raised by this harness are safe to store. Provider, transport,
    and tool exceptions are reduced to a category so credentials, prompts,
    or repository content never reach the ledger.
    """
    name = type(exc).__name__
    if isinstance(exc, SourceUnavailable):
        return "source_unavailable", str(exc)
    if isinstance(exc, GitHubRequestFailed):
        return "github_request_failed", str(exc)
    if name == "ValidationError":
        return "invalid_agent_output", "model output failed schema validation"
    if isinstance(exc, ValueError):
        return "classification_rejected", str(exc)
    if name == "ModelCallLimitExceededError":
        return "agent_budget_exceeded", "model call limit reached before completion"
    if name == "ToolCallLimitExceededError":
        return "agent_budget_exceeded", "tool call limit reached before completion"
    if isinstance(exc, TimeoutError) or "Timeout" in name:
        return "timeout", "attempt or provider call exceeded its timeout"
    return "internal_error", name


class RateGate:
    def __init__(self, interval):
        self.interval = interval
        self.lock = asyncio.Lock()
        self.next_time = 0.0

    async def wait(self):
        async with self.lock:
            loop = asyncio.get_running_loop()
            delay = self.next_time - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            self.next_time = loop.time() + self.interval


async def classify(job, config):
    from langchain.agents import create_agent
    from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware, ToolErrorMiddleware
    from langchain.agents.structured_output import ToolStrategy
    from langchain.mcp import MCPAdapter
    from langchain.tools import tool
    from langchain_openai import ChatOpenAI
    from fastmcp.client.transports import StreamableHttpTransport

    owner, repo = job["repository"].split("/", 1)
    github_token = os.environ["GITHUB_TOKEN"]
    model_key = os.environ["ZAI_API_KEY"]
    transport = StreamableHttpTransport(
        url=config["github_mcp_url"],
        headers={"Authorization": f"Bearer {github_token}", "X-MCP-Readonly": "true",
                 "X-MCP-Tools": "get_commit,get_file_contents"},
    )
    with Sandbox(config["sandbox_image"], config["shell_timeout"]) as sandbox:
        async with MCPAdapter(transport) as adapter:
            advertised = {t.name: t for t in await adapter.list_tools()}
            required = {"get_commit", "get_file_contents"}
            missing = required - advertised.keys()
            if missing:
                raise RuntimeError(f"GitHub MCP missing required tools: {sorted(missing)}")
            calls = []

            @tool
            async def github_commit(page: int = 1) -> str:
                """Inspect the assigned commit and its changed files with full patches, paginated."""
                if page < 1 or page > 60:
                    raise ValueError("page must be between 1 and 60")
                await config["github_gate"].wait()
                out = await advertised["get_commit"].ainvoke(
                    {"owner": owner, "repo": repo, "sha": job["sha"],
                     "page": page, "perPage": config["files_per_page"], "detail": "full_patch"})
                text = response_text(out)
                file_count, patchless = commit_page_info(out)
                calls.append({"kind": "commit", "target": page, "text": text,
                              "file_count": file_count, "patchless": patchless or [],
                              "per_page": config["files_per_page"],
                              "error": github_error(text)})
                return text[:config["max_tool_chars"]]

            @tool
            async def github_file(path: str, revision: str) -> str:
                """Read a file in the assigned repository at a full immutable commit SHA."""
                import re
                if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                    raise ValueError("revision must be a full SHA")
                if not path or len(path) > 1024 or path.startswith("/") or ".." in path.split("/"):
                    raise ValueError("invalid path")
                await config["github_gate"].wait()
                out = await advertised["get_file_contents"].ainvoke(
                    {"owner": owner, "repo": repo, "path": path, "sha": revision})
                text = response_text(out)
                calls.append({"kind": "file", "target": revision, "text": text,
                              "file_count": None, "patchless": [], "per_page": None,
                              "error": github_error(text)})
                return text[:config["max_tool_chars"]]

            @tool
            async def sandbox_bash(command: str, input_data: str = "") -> str:
                """Run Bash offline; optional input_data is saved as /tmp/evidence.txt. Do not execute repository code."""
                return await asyncio.to_thread(sandbox.execute, command, input_data)

            model = ChatOpenAI(model=config["model"], api_key=model_key,
                               base_url=config["model_base_url"], max_retries=0,
                               timeout=config["model_timeout"])
            rubric = Path(__file__).with_name("rubric.txt").read_text(encoding="utf-8")

            def handle_invalid_tool_input(error, request):
                if isinstance(error, ValueError):
                    return ("Invalid tool input. For github_file, provide a valid repository path "
                            "and full 40-character revision SHA. For github_commit, page must be 1–60.")
                return None

            agent = create_agent(
                model=model, tools=[github_commit, github_file, sandbox_bash],
                system_prompt=rubric,
                # Give the agent a chance to correct malformed output; model and
                # tool call limits still bound the number of repair attempts.
                response_format=ToolStrategy(Classification, handle_errors=True),
                middleware=[ToolErrorMiddleware(on_error=handle_invalid_tool_input),
                            ModelCallLimitMiddleware(run_limit=config["max_model_calls"], exit_behavior="error"),
                            ToolCallLimitMiddleware(run_limit=config["max_tool_calls"], exit_behavior="error")],
            )
            callbacks = []
            if config.get("langfuse"):
                from langfuse.langchain import CallbackHandler
                callbacks.append(CallbackHandler())
            result = await asyncio.wait_for(
                agent.ainvoke({"messages": [{"role": "user", "content":
                    f"Classify commit {job['sha']} in {job['repository']}. "
                    f"Call github_commit to inspect its actual patch before deciding. "
                    f"Each github_commit response lists up to {config['files_per_page']} changed "
                    "files with full patches; when a response lists fewer than that, that "
                    "page is the last one — do not fetch further pages. If a response says "
                    "it was truncated, fetch the next page with github_commit(page=N+1) and "
                    "continue until you have every changed file. Do not decide from "
                    "truncated content. "
                    "Cite the commit's own full SHA as the evidence revision — never invent "
                    "a parent or branch revision you have not retrieved. "
                    "The response may be paginated or truncated; report limitations."}]},
                    config={"callbacks": callbacks}),
                timeout=config["attempt_timeout"])

            commit_calls = [c for c in calls if c["kind"] == "commit"]
            if not commit_calls:
                raise ValueError("agent did not inspect the commit")
            status = commit_source_status(commit_calls)
            if status == "source_unavailable":
                raise SourceUnavailable(
                    "GitHub reported the assigned commit as not found or inaccessible")
            if status == "rate_limited":
                raise GitHubRequestFailed(
                    "GitHub rate limit was reached while retrieving the commit")
            if status == "failed":
                raise GitHubRequestFailed("GitHub request for the assigned commit failed")

            obj = result.get("structured_response")
            classification = Classification.model_validate(obj)
            validate_evidence(classification, calls, job["sha"])
            complete, problems, patchless = evidence_completeness(calls, config["max_tool_chars"])
            if not complete and classification.label == "NEITHER":
                raise ValueError("cannot accept NEITHER with incomplete evidence: "
                                 + "; ".join(problems))
            final = classification.model_dump() | {
                "evidence_completeness": "patch_fields_present" if complete else "incomplete_or_unknown",
                "github_tool_calls": len(calls),
            }
            if patchless:
                # Binary or renamed files: no patch exists, but the file list
                # is complete, so the classification stands with a recorded note.
                final["patchless_files"] = patchless[:10]
                if complete:
                    final["evidence_completeness"] = "complete_with_patchless_files"
            return final
