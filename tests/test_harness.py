import csv
import asyncio
import json
import time

import pytest
from pydantic import ValidationError

from pqc_agent import storage
from pqc_agent.cli import main
from pqc_agent.models import Classification
from pqc_agent.sandbox import Sandbox, cleanup_stopped
from pqc_agent.agent import commit_page_info, validate_evidence
from pqc_agent.evaluation import report

SHA = "a" * 40


def write_input(path, duplicate=False):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["repository", "commit_sha", "message_excerpt"])
        w.writeheader()
        w.writerow({"repository": "owner/repo", "commit_sha": SHA, "message_excerpt": "line one\nline two"})
        if duplicate:
            w.writerow({"repository": "owner/repo", "commit_sha": SHA})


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
    assert commit_page_info('{"files":[{"patch":"+x"}]}') == (1, True)
    assert commit_page_info('{"files":[{"filename":"binary"}]}') == (1, False)
    assert commit_page_info("server error") == (None, False)


def test_evidence_must_appear_in_tool_results():
    obj = Classification(label="NEITHER", reason="test", evidence=[
        {"revision": SHA, "path": "src/a.py", "observation": "unrelated"}])
    with pytest.raises(ValueError, match="evidence"):
        validate_evidence(obj, [("commit", 1, "other.py", 1, True)], SHA)
    validate_evidence(obj, [("commit", 1, "src/a.py", 1, True)], SHA)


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


def test_real_langchain_agent_loop_with_fake_model_and_mcp(monkeypatch):
    pytest.importorskip("fastmcp")
    from langchain.tools import tool
    from langchain.messages import AIMessage
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from pqc_agent.agent import RateGate, classify

    @tool
    def get_commit(owner: str, repo: str, sha: str, page: int, perPage: int, detail: str) -> str:
        """Return a commit."""
        assert (owner, repo, sha, detail) == ("owner", "repo", SHA, "full_patch")
        return json.dumps({"files": [{"filename": "a.py", "patch": "-x\n+y"}]})

    @tool
    def get_file_contents(owner: str, repo: str, path: str, sha: str) -> str:
        """Return a file."""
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
        AIMessage(content="", tool_calls=[{"name": "github_file", "args": {"path": "a.py", "revision": "HEAD^"}, "id": "bad-revision"}]),
        AIMessage(content="", tool_calls=[{"name": "Classification", "id": "call2", "args": {
            "label": "NEITHER", "reason": "unrelated", "change_kind": ["code"],
            "evidence": [{"revision": SHA, "path": "a.py", "observation": "unrelated"}],
            "before_behavior": None, "after_behavior": None, "limitations": []}}])
    ])
    monkeypatch.setenv("GITHUB_TOKEN", "test")
    monkeypatch.setenv("ZAI_API_KEY", "test")
    monkeypatch.setattr("pqc_agent.agent.Sandbox", FakeSandbox)
    monkeypatch.setattr("langchain.mcp.MCPAdapter", Adapter)
    monkeypatch.setattr("langchain_openai.ChatOpenAI", lambda **kwargs: model)
    config = {"github_mcp_url": "https://example.invalid", "sandbox_image": "unused",
              "shell_timeout": 1, "model": "test", "model_base_url": "https://example.invalid",
              "model_timeout": 1, "attempt_timeout": 10, "max_model_calls": 5,
              "max_tool_calls": 5, "max_tool_chars": 10000, "github_gate": RateGate(0)}
    result = asyncio.run(classify({"repository": "owner/repo", "sha": SHA}, config))
    assert result["label"] == "NEITHER"
    assert result["evidence_completeness"] == "patch_fields_present"
