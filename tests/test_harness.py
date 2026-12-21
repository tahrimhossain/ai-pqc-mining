import asyncio
import csv
import json
import time

import pytest
from pydantic import ValidationError

from pqc_agent import storage
from pqc_agent.cli import main
from pqc_agent.models import Classification
from pqc_agent.sandbox import Sandbox, cleanup_stopped
from pqc_agent.agent import commit_page_info, evidence_completeness, failure_category
from pqc_agent.agent import github_error, is_url_like_path, response_text, validate_evidence
from pqc_agent.evaluation import report

SHA = "a" * 40


def write_input(path, duplicate=False, rows=1):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["repository", "commit_sha", "message_excerpt"])
        w.writeheader()
        w.writerow({"repository": "owner/repo", "commit_sha": SHA, "message_excerpt": "line one\nline two"})
        if duplicate:
            w.writerow({"repository": "owner/repo", "commit_sha": SHA})
        for i in range(1, rows):
            w.writerow({"repository": f"owner/repo{i}", "commit_sha": SHA})


def test_csv_multiline_claim_finish_and_export(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    write_input(source)
    db = storage.connect(tmp_path / "ledger.sqlite")
    run = storage.create_run(db, source, {"model": "test"})
    job = storage.claim(db, run, 60, 3)
    assert json.loads(job["input_json"])["message_excerpt"] == "line one\nline two"
    storage.finish(db, job, result={"label": "NEITHER"})
    assert storage.claim(db, run, 60, 3) is None
    with pytest.raises(RuntimeError, match="lease lost"):
        storage.finish(db, job, result={"label": "NEITHER"})
    db.close()
    out = tmp_path / "output.jsonl"
    monkeypatch.setattr("sys.argv", ["pqc_agent", "--db", str(tmp_path / "ledger.sqlite"),
                                    "export", "--run-id", run, "--output", str(out)])
    assert main() == 0
    item = json.loads(out.read_text())
    assert item["result"]["label"] == "NEITHER"
    assert item["input"]["message_excerpt"] == "line one\nline two"


def test_duplicate_input_rolls_back_entire_run(tmp_path):
    source = tmp_path / "input.csv"
    write_input(source, duplicate=True)
    db = storage.connect(tmp_path / "ledger.sqlite")
    with pytest.raises(Exception):
        storage.create_run(db, source, {})
    assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


def test_expired_lease_recovered_and_stale_worker_cannot_write(tmp_path):
    source = tmp_path / "input.csv"
    write_input(source)
    db = storage.connect(tmp_path / "ledger.sqlite")
    run = storage.create_run(db, source, {})
    first = storage.claim(db, run, 10, 3)
    db.execute("UPDATE jobs SET lease_until=?", (time.time() - 1,))
    second = storage.claim(db, run, 10, 3)
    assert first["lease_token"] != second["lease_token"]
    with pytest.raises(RuntimeError):
        storage.finish(db, first, result={"label": "NEITHER"})
    storage.finish(db, second, result={"label": "NEITHER"})
    assert db.execute("SELECT status FROM attempts WHERE id=?", (first["lease_token"],)).fetchone()[0] == "interrupted"


def test_schema_requires_immutable_evidence_and_migration_behavior():
    evidence = {"revision": SHA, "path": "a.py", "observation": "change"}
    with pytest.raises(ValidationError):
        Classification(label="PQC migration", reason="test", evidence=[evidence])
    with pytest.raises(ValidationError):
        Classification(label="NEITHER", reason="test", evidence=[evidence | {"revision": "main"}])
    obj = Classification(label="PQC migration", reason="test", evidence=[evidence],
                         before_behavior="classical", after_behavior="hybrid")
    assert obj.label == "PQC migration"


def test_cleanup_only_targets_stopped_labelled_containers(monkeypatch):
    calls = []
    class Result:
        stdout = "abc123\tpqc-agent-test\tExited (0)\n"
    def fake(*args, **kwargs):
        calls.append(args)
        return Result()
    monkeypatch.setattr("pqc_agent.sandbox.docker", fake)
    assert cleanup_stopped() == ["abc123"]
    assert "--filter" in calls[0] and "status=exited" in calls[0]
    assert calls[1] == ("rm", "abc123")


def test_container_removed_on_error(monkeypatch):
    calls = []
    class Result:
        returncode = 0
        stderr = ""
    def fake(*args, **kwargs):
        calls.append(args)
        return Result()
    monkeypatch.setattr("pqc_agent.sandbox.docker", fake)
    with pytest.raises(RuntimeError, match="deliberate"):
        with Sandbox() as box:
            raise RuntimeError("deliberate")
    assert calls[-1] == ("rm", "-f", box.name)


def test_patch_completeness_parsing():
    assert commit_page_info('{"files":[{"patch":"+x"}]}') == (1, [])
    assert commit_page_info('{"files":[{"filename":"img.png"}]}') == (1, ["img.png"])
    assert commit_page_info("server error") == (None, None)


def test_weighted_evaluation(tmp_path):
    path = tmp_path / "annotations.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["predicted", "reference", "inclusion_probability"])
        writer.writeheader()
        writer.writerow({"predicted": "NEITHER", "reference": "NEITHER", "inclusion_probability": "0.1"})
        writer.writerow({"predicted": "NEITHER", "reference": "PQC migration", "inclusion_probability": "0.5"})
    result = report(path)
    assert result["weighted_confusion"]["PQC migration -> NEITHER"] == 2
    assert result["weighted_metrics"]["NEITHER"]["precision"] == pytest.approx(10 / 12)


# ── GitHub error and evidence hardening ──────────────────────────────────────

def test_github_error_and_response_text():
    assert github_error("failed to get commit: abc: GET https://api.github.com/x 404 Not Found []") == "not_found"
    assert github_error("No commit found for SHA: abc") == "not_found"
    assert github_error("failed to get commit: abc: No commit found for SHA: abc") == "not_found"
    assert github_error("failed to get file contents: 403 Forbidden") == "forbidden"
    assert github_error("failed to get commit: 429 rate limit exceeded") == "rate_limited"
    assert github_error('{"files":[{"patch":"release 404 notes"}]}') is None
    assert response_text([{"type": "text", "text": "hello"}]) == "hello"
    assert response_text("raw") == "raw"


def test_url_like_evidence_rejected_and_error_calls_ignored():
    assert is_url_like_path("repos/o/r/commits/" + SHA)
    assert is_url_like_path("https://api.github.com/repos/o/r")
    assert is_url_like_path("/repos/o/r/git/trees/" + SHA)
    assert not is_url_like_path("src/commits/handler.py")
    obj = Classification(label="NEITHER", reason="test", evidence=[
        {"revision": SHA, "path": "repos/o/r/commits/" + SHA, "observation": "api"}])
    with pytest.raises(ValueError, match="API URL"):
        validate_evidence(obj, [], SHA)
    obj2 = Classification(label="NEITHER", reason="test", evidence=[
        {"revision": SHA, "path": "src/a.py", "observation": "x"}])
    error_call = {"kind": "commit", "target": 1, "text": "src/a.py missing",
                  "file_count": None, "patchless": [], "error": "not_found"}
    with pytest.raises(ValueError, match="not found in retrieved material"):
        validate_evidence(obj2, [error_call], SHA)
    ok = {"kind": "commit", "target": 1, "text": "src/a.py", "file_count": 1,
          "patchless": [], "error": None}
    validate_evidence(obj2, [ok], SHA)


def test_evidence_must_appear_in_tool_results():
    obj = Classification(label="NEITHER", reason="test", evidence=[
        {"revision": SHA, "path": "src/a.py", "observation": "unrelated"}])
    with pytest.raises(ValueError, match="evidence"):
        validate_evidence(obj, [{"kind": "commit", "target": 1, "text": "other.py",
                                 "file_count": 1, "patchless": [], "error": None}], SHA)
    validate_evidence(obj, [{"kind": "commit", "target": 1, "text": "src/a.py",
                             "file_count": 1, "patchless": [], "error": None}], SHA)


def test_evidence_completeness_detection():
    def commit(page, count, patchless=None, text="x", error=None, pp=100):
        return {"kind": "commit", "target": page, "text": text, "file_count": count,
                "patchless": patchless or [], "per_page": pp, "error": error}
    complete, problems, patchless = evidence_completeness([commit(1, 3)], 1000)
    assert complete and problems == [] and patchless == []
    complete, problems, _ = evidence_completeness([commit(1, 120)], 1000)
    assert not complete and "pagination" in problems[0]
    complete, problems, patchless = evidence_completeness(
        [commit(1, 2, patchless=["img.png", "data.bin"])], 1000)
    # Binary/renamed files are recorded, not treated as missing evidence.
    assert complete and patchless == ["img.png", "data.bin"]
    complete, problems, _ = evidence_completeness([commit(1, None)], 1000)
    assert not complete
    complete, problems, _ = evidence_completeness([commit(1, 3, text="y" * 1001)], 1000)
    assert not complete and "truncated" in problems[0]


def test_over_pagination_beyond_last_page_is_not_incomplete():
    def commit(page, count=None, error=None, pp=100):
        return {"kind": "commit", "target": page, "text": "x", "file_count": count,
                "patchless": [], "per_page": pp, "error": error}
    # Agent fetched the complete single page, then probed a nonexistent page 2.
    complete, problems, _ = evidence_completeness(
        [commit(1, 5), commit(2, error="not_found")], 1000)
    assert complete and problems == []
    # A full first page (100 files) means more pages may exist: an errored
    # page 2 within the expected range counts as missing evidence.
    complete, problems, _ = evidence_completeness(
        [commit(1, 100), commit(2, error="not_found")], 1000)
    assert not complete
    # But a full page followed by a parsed partial page is complete.
    complete, problems, _ = evidence_completeness([commit(1, 100), commit(2, 60)], 1000)
    assert complete and problems == []
    # No terminal page at all: still incomplete.
    complete, _, _ = evidence_completeness([commit(1, None, error="not_found")], 1000)
    assert not complete


def test_per_page_aware_pagination():
    def commit(page, count, pp=10, error=None):
        return {"kind": "commit", "target": page, "text": "x", "file_count": count,
                "patchless": [], "per_page": pp, "error": error}
    # 10-file pages: two full pages then a 4-file page is a complete traversal.
    complete, problems, _ = evidence_completeness(
        [commit(1, 10), commit(2, 10), commit(3, 4)], 400000)
    assert complete and problems == []
    # A full page followed by an errored next page is still incomplete.
    complete, problems, _ = evidence_completeness(
        [commit(1, 10), commit(2, None, error="not_found")], 400000)
    assert not complete and "pagination" in problems[0]
    # A single partial page is complete on its own.
    complete, problems, _ = evidence_completeness([commit(1, 7)], 400000)
    assert complete and problems == []


def test_commit_source_status():
    from pqc_agent.agent import commit_source_status
    def commit(error=None):
        return {"kind": "commit", "target": 1, "text": "x",
                "file_count": None, "patchless": [], "error": error}
    assert commit_source_status([]) == "ok"
    assert commit_source_status([commit()]) == "ok"
    assert commit_source_status([commit(), commit("not_found")]) == "ok"
    assert commit_source_status([commit("not_found")]) == "source_unavailable"
    # Mixed 404 + other errors is still a definitive missing source.
    assert commit_source_status([commit("not_found"), commit("github_error")]) == "source_unavailable"
    assert commit_source_status([commit("forbidden")]) == "source_unavailable"
    assert commit_source_status([commit("rate_limited")]) == "rate_limited"
    assert commit_source_status([commit("github_error")]) == "failed"


def test_timeout_category_catches_provider_timeouts():
    OpenAITimeout = type("OpenAITimeoutError", (Exception,), {})
    assert failure_category(OpenAITimeout())[0] == "timeout"
    assert failure_category(TimeoutError())[0] == "timeout"


def test_failure_category_mapping():
    from pqc_agent.agent import GitHubRequestFailed, SourceUnavailable
    category, reason = failure_category(SourceUnavailable("GitHub reported the assigned commit as not found or inaccessible"))
    assert category == "source_unavailable"
    assert failure_category(ValueError("cannot accept NEITHER with incomplete evidence: pagination"))[0] == "classification_rejected"
    PydanticVT = type("ValidationError", (Exception,), {})
    assert failure_category(PydanticVT())[0] == "invalid_agent_output"
    Limit = type("ModelCallLimitExceededError", (Exception,), {})
    assert failure_category(Limit())[0] == "agent_budget_exceeded"
    TLimit = type("ToolCallLimitExceededError", (Exception,), {})
    assert failure_category(TLimit())[0] == "agent_budget_exceeded"
    assert failure_category(TimeoutError())[0] == "timeout"
    Unknown = type("SomethingElse", (Exception,), {})
    assert failure_category(Unknown("raw detail")) == ("internal_error", "SomethingElse")
    assert failure_category(GitHubRequestFailed("GitHub rate limit was reached while retrieving the commit"))[0] == "github_request_failed"


# ── Live-loop shape with fakes ───────────────────────────────────────────────

def _fake_harness(monkeypatch, commit_text, final_args):
    pytest.importorskip("fastmcp")
    from langchain.messages import AIMessage
    from langchain.tools import tool
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from pqc_agent.agent import RateGate

    seen = {}

    @tool
    def get_commit(owner: str, repo: str, sha: str, page: int, perPage: int, detail: str) -> str:
        """Return a commit."""
        seen["commit"] = (owner, repo, sha, detail)
        return commit_text

    @tool
    def get_file_contents(owner: str, repo: str, path: str, sha: str) -> str:
        """Return a file."""
        seen["file"] = (owner, repo, path, sha)
        return "contents"

    class Adapter:
        def __init__(self, transport):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def list_tools(self):
            return [get_commit, get_file_contents]

    class FakeSandbox:
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, *args):
            return "safe"

    class FakeModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = FakeModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "github_commit", "args": {"page": 1}, "id": "call1"}]),
        AIMessage(content="", tool_calls=[{"name": "Classification", "id": "call2", "args": final_args}]),
    ])
    monkeypatch.setenv("GITHUB_TOKEN", "test")
    monkeypatch.setenv("ZAI_API_KEY", "test")
    monkeypatch.setattr("pqc_agent.agent.Sandbox", FakeSandbox)
    monkeypatch.setattr("langchain.mcp.MCPAdapter", Adapter)
    monkeypatch.setattr("langchain_openai.ChatOpenAI", lambda **kwargs: model)
    config = {"github_mcp_url": "https://example.invalid", "sandbox_image": "unused",
              "shell_timeout": 1, "model": "test", "model_base_url": "https://example.invalid",
              "model_timeout": 1, "attempt_timeout": 10, "max_model_calls": 5,
              "max_tool_calls": 5, "max_tool_chars": 10000, "files_per_page": 10,
              "github_gate": RateGate(0)}
    return seen, config


def test_real_langchain_agent_loop_with_fake_model_and_mcp(monkeypatch):
    seen, config = _fake_harness(monkeypatch,
        json.dumps({"files": [{"filename": "a.py", "patch": "-x\n+y"}]}),
        {"label": "NEITHER", "reason": "unrelated", "change_kind": ["code"],
         "evidence": [{"revision": SHA, "path": "a.py", "observation": "unrelated"}],
         "before_behavior": None, "after_behavior": None, "limitations": []})
    from pqc_agent.agent import classify
    result = asyncio.run(classify({"repository": "owner/repo", "sha": SHA}, config))
    assert result["label"] == "NEITHER"
    assert result["evidence_completeness"] == "patch_fields_present"
    assert seen["commit"] == ("owner", "repo", SHA, "full_patch")


def test_classify_rejects_unavailable_source_as_failure(monkeypatch):
    from pqc_agent.agent import SourceUnavailable, classify
    error_text = json.dumps([{"type": "text", "text":
        f"failed to get commit: {SHA}: GET https://api.github.com/repos/owner/repo/commits/{SHA}?page=1: 404 Not Found []"}])
    _seen, config = _fake_harness(monkeypatch, error_text,
        {"label": "UNCERTAIN", "reason": "could not inspect", "change_kind": [],
         "evidence": [{"revision": SHA, "path": f"repos/owner/repo/commits/{SHA}",
                       "observation": "404"}],
         "before_behavior": None, "after_behavior": None, "limitations": ["404"]})
    with pytest.raises(SourceUnavailable):
        asyncio.run(classify({"repository": "owner/repo", "sha": SHA}, config))


# ── Ledger records sanitized reasons; retry skips unavailable sources ────────

def test_failure_reason_recorded(tmp_path):
    source = tmp_path / "input.csv"
    write_input(source)
    db = storage.connect(tmp_path / "ledger.sqlite")
    run = storage.create_run(db, source, {})
    job = storage.claim(db, run, 60, 3)
    storage.finish(db, job, error="source_unavailable: GitHub reported the assigned commit as not found or inaccessible")
    row = db.execute("SELECT state, error FROM jobs WHERE run_id=?", (run,)).fetchone()
    db.close()
    assert row["state"] == "failed"
    assert row["error"].startswith("source_unavailable:")


def test_retry_skips_source_unavailable(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    write_input(source, rows=2)
    dbp = tmp_path / "ledger.sqlite"
    db = storage.connect(dbp)
    run = storage.create_run(db, source, {})
    jobs = [storage.claim(db, run, 60, 3) for _ in range(2)]
    storage.finish(db, jobs[0], error="source_unavailable: GitHub reported the assigned commit as not found or inaccessible")
    storage.finish(db, jobs[1], error="classification_rejected: evidence path or revision not found in retrieved material")
    db.close()
    monkeypatch.setattr("sys.argv", ["pqc_agent", "--db", str(dbp), "retry", "--run-id", run])
    assert main() == 0
    db = storage.connect(dbp)
    states = {r["repository"]: (r["state"], r["error"])
              for r in db.execute("SELECT repository, state, error FROM jobs")}
    db.close()
    assert states["owner/repo"][0] == "failed"
    assert states["owner/repo"][1].startswith("source_unavailable:")
    assert states["owner/repo1"][0] == "queued"
    assert states["owner/repo1"][1] is None
