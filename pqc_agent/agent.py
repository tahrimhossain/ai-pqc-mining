"""LangChain agent connected to a read-only GitHub MCP and an isolated shell."""

import asyncio
import json
import os
from pathlib import Path

from .models import Classification
from .sandbox import Sandbox


def commit_page_info(output):
    """Return page count and completeness of patch fields, or unknown."""
    try:
        data = json.loads(output) if isinstance(output, str) else output
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict) and "text" in data[0]:
            data = json.loads(data[0]["text"])
        files = data.get("files") if isinstance(data, dict) else None
        if not isinstance(files, list):
            return None, False
        return len(files), all(isinstance(f, dict) and isinstance(f.get("patch"), str) for f in files)
    except (ValueError, TypeError):
        return None, False


def validate_evidence(classification, calls, commit_sha):
    for evidence in classification.evidence:
        path_seen = any(evidence.path in c[2] for c in calls)
        revision_seen = (evidence.revision.lower() == commit_sha.lower()
                         or any(evidence.revision.lower() in c[2].lower()
                                or (c[0] == "file" and c[1].lower() == evidence.revision.lower())
                                for c in calls))
        if not path_seen or not revision_seen:
            raise ValueError("evidence path or revision not found in retrieved material")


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
                if page < 1 or page > 30:
                    raise ValueError("page must be between 1 and 30")
                await config["github_gate"].wait()
                out = await advertised["get_commit"].ainvoke(
                    {"owner": owner, "repo": repo, "sha": job["sha"],
                     "page": page, "perPage": 100, "detail": "full_patch"})
                text = str(out)
                calls.append(("commit", page, text, *commit_page_info(out)))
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
                text = str(out)
                calls.append(("file", revision, text, None, True))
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
                            "and full 40-character revision SHA. For github_commit, page must be 1–30.")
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
                    "Call github_commit to inspect its actual patch before deciding. "
                    "The response may be paginated or truncated; report limitations."}]},
                    config={"callbacks": callbacks}),
                timeout=config["attempt_timeout"])
            if not any(c[0] == "commit" for c in calls):
                raise ValueError("agent did not inspect the commit")
            obj = result.get("structured_response")
            classification = Classification.model_validate(obj)
            validate_evidence(classification, calls, job["sha"])
            # Truncation can hide changed files or patches: reject definitive negatives.
            pages = {c[1]: c for c in calls if c[0] == "commit"}
            terminal = [n for n, c in pages.items() if c[3] is not None and c[3] < 100]
            paginated = bool(terminal) and all(n in pages for n in range(1, min(terminal) + 1))
            incomplete = (not paginated or any(len(c[2]) > config["max_tool_chars"]
                          or not c[4] for c in calls))
            if incomplete and classification.label == "NEITHER":
                raise ValueError("cannot accept NEITHER without a complete paginated patch")
            return classification.model_dump() | {
                "evidence_completeness": "incomplete_or_unknown" if incomplete else "patch_fields_present",
                "github_tool_calls": len(calls),
            }
