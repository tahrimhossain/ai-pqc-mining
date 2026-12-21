"""Command-line interface for safe, explicit classification runs."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

from . import __version__, storage

DEFAULT_DB = "pqc_agent_runs/ledger.sqlite"


def defaults(args):
    return {
        "model": args.model, "model_base_url": args.model_base_url,
        "github_mcp_url": args.github_mcp_url, "sandbox_image": args.sandbox_image,
        "shell_timeout": 20, "model_timeout": 120, "attempt_timeout": args.attempt_timeout,
        "max_tool_chars": args.max_tool_chars, "max_model_calls": args.max_model_calls,
        "max_tool_calls": args.max_tool_calls, "files_per_page": args.files_per_page,
        "langfuse": args.langfuse,
        "github_interval": args.github_interval,
    }


def db_open(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return storage.connect(path)


def init(args):
    config = defaults(args)
    config["harness_version"] = __version__
    config["rubric_sha256"] = hashlib.sha256(Path(__file__).with_name("rubric.txt").read_bytes()).hexdigest()
    db = db_open(args.db)
    try:
        print(storage.create_run(db, args.input, config))
    finally:
        db.close()


def sample(args):
    if Path(args.output).exists():
        raise ValueError("sample output already exists")
    rng = random.Random(args.seed)
    reservoir = []
    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        if not fields:
            raise ValueError("CSV has no header")
        for n, row in enumerate(reader, 1):
            if n <= args.size:
                reservoir.append(row)
            else:
                j = rng.randrange(n)
                if j < args.size:
                    reservoir[j] = row
    with open(args.output, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(reservoir)
    print(json.dumps({"input_rows": n if 'n' in locals() else 0, "sample_rows": len(reservoir), "seed": args.seed}))


async def run_async(args):
    from .agent import RateGate, classify, failure_category
    from .sandbox import docker
    db = db_open(args.db)
    row = db.execute("SELECT config_json FROM runs WHERE id=?", (args.run_id,)).fetchone()
    if row is None:
        raise ValueError("unknown run ID")
    config = json.loads(row["config_json"])
    current_rubric = hashlib.sha256(Path(__file__).with_name("rubric.txt").read_bytes()).hexdigest()
    if config["rubric_sha256"] != current_rubric:
        raise ValueError("rubric changed since initialization; create a new run")
    if not os.environ.get("GITHUB_TOKEN") or not os.environ.get("ZAI_API_KEY"):
        raise ValueError("GITHUB_TOKEN and ZAI_API_KEY must be set")
    try:
        docker("image", "inspect", config["sandbox_image"])
    except Exception as e:
        raise ValueError(f"sandbox image {config['sandbox_image']} unavailable — run: docker pull {config['sandbox_image']}") from e
    config["github_gate"] = RateGate(config["github_interval"])
    lease_seconds = config["attempt_timeout"] + 120
    counter = 0
    lock = asyncio.Lock()

    async def worker():
        nonlocal counter
        conn = storage.connect(args.db)
        try:
            while True:
                async with lock:
                    if counter >= args.max_jobs:
                        return
                    job = storage.claim(conn, args.run_id, lease_seconds, args.max_attempts)
                    if job is None:
                        return
                    counter += 1
                try:
                    result = await classify(job, config)
                except Exception as e:
                    # Provider and tool exceptions can contain secrets or source
                    # content; failure_category returns sanitized text only.
                    category, reason = failure_category(e)
                    storage.finish(conn, job, error=f"{category}: {reason}")
                    print(f"FAILED {job['repository']}@{job['sha']} ({category})", file=sys.stderr)
                else:
                    storage.finish(conn, job, result=result)
                    print(f"{result['label']} {job['repository']}@{job['sha']}", flush=True)
        finally:
            conn.close()

    try:
        await asyncio.gather(*(worker() for _ in range(args.workers)))
    finally:
        db.close()
        if config.get("langfuse"):
            from langfuse import get_client
            get_client().shutdown()


def status(args):
    db = db_open(args.db)
    try:
        if not db.execute("SELECT 1 FROM runs WHERE id=?", (args.run_id,)).fetchone():
            raise ValueError("unknown run ID")
        rows = db.execute("SELECT state, COUNT(*) n FROM jobs WHERE run_id=? GROUP BY state", (args.run_id,))
        print(json.dumps({r["state"]: r["n"] for r in rows}, indent=2))
    finally:
        db.close()


def export(args):
    if Path(args.output).exists():
        raise ValueError("output already exists")
    db = db_open(args.db)
    try:
        if not db.execute("SELECT 1 FROM runs WHERE id=?", (args.run_id,)).fetchone():
            raise ValueError("unknown run ID")
        with open(args.output, "x", encoding="utf-8") as f:
            for row in db.execute("SELECT * FROM jobs WHERE run_id=? ORDER BY rowid", (args.run_id,)):
                item = dict(row)
                item["input"] = json.loads(item.pop("input_json"))
                item["result"] = json.loads(item.pop("result_json")) if item["result_json"] else None
                item.pop("lease_token", None)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    finally:
        db.close()


def retry(args):
    db = db_open(args.db)
    try:
        cur = db.execute("""UPDATE jobs SET state='queued', attempts=0, error=NULL
          WHERE run_id=? AND state='failed'
            AND (error IS NULL OR error NOT LIKE 'source_unavailable:%')""", (args.run_id,))
        skipped = db.execute("""SELECT COUNT(*) n FROM jobs WHERE run_id=? AND state='failed'
          AND error LIKE 'source_unavailable:%'""", (args.run_id,)).fetchone()["n"]
        print(f"Requeued {cur.rowcount} failed jobs; skipped {skipped} unavailable sources")
    finally:
        db.close()


def doctor(args):
    import importlib.util
    for name in ("pydantic", "langchain", "langchain_openai", "fastmcp"):
        print(f"{name}: {'available' if importlib.util.find_spec(name) else 'missing'}")
    print(f"docker: {shutil.which('docker') or 'missing'}")
    from .sandbox import docker
    try:
        docker("info", "--format", "{{.ServerVersion}}", timeout=10)
        print("docker daemon: available")
    except Exception:
        print("docker daemon: unavailable")
    for key in ("GITHUB_TOKEN", "ZAI_API_KEY"):
        print(f"{key}: {'set' if os.environ.get(key) else 'not set'}")


def positive(value):
    val = int(value)
    if val < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return val


def parser():
    p = argparse.ArgumentParser(prog="python -m pqc_agent")
    p.add_argument("--db", default=DEFAULT_DB)
    sub = p.add_subparsers(dest="command", required=True)
    x = sub.add_parser("init")
    x.add_argument("--input", default="cleaned/commits_clean.csv")
    x.add_argument("--model", default="glm-5.3-flash")
    x.add_argument("--model-base-url", default="https://api.z.ai/api/coding/paas/v4")
    x.add_argument("--github-mcp-url", default="https://api.githubcopilot.com/mcp/readonly")
    x.add_argument("--sandbox-image", default="bash:5.2")
    x.add_argument("--attempt-timeout", type=positive, default=300)
    x.add_argument("--max-model-calls", type=positive, default=16)
    x.add_argument("--max-tool-calls", type=positive, default=30)
    x.add_argument("--files-per-page", type=positive, default=10,
                   help="changed files per github_commit page; smaller pages keep responses under the character cap")
    x.add_argument("--max-tool-chars", type=positive, default=100000,
                   help="cap per GitHub tool response, in characters")
    x.add_argument("--github-interval", type=float, default=1.0)
    x.add_argument("--langfuse", action="store_true")
    x.set_defaults(func=init)
    x = sub.add_parser("sample")
    x.add_argument("--input", default="cleaned/commits_clean.csv")
    x.add_argument("--output", required=True)
    x.add_argument("--size", type=positive, required=True)
    x.add_argument("--seed", type=int, default=42)
    x.set_defaults(func=sample)
    x = sub.add_parser("run")
    x.add_argument("--run-id", required=True)
    x.add_argument("--max-jobs", type=positive, required=True)
    x.add_argument("--workers", type=positive, default=1)
    x.add_argument("--max-attempts", type=positive, default=3)
    x.set_defaults(func=lambda a: asyncio.run(run_async(a)))
    for command, fn in (("status", status), ("retry", retry)):
        x = sub.add_parser(command)
        x.add_argument("--run-id", required=True)
        x.set_defaults(func=fn)
    x = sub.add_parser("export")
    x.add_argument("--run-id", required=True)
    x.add_argument("--output", required=True)
    x.set_defaults(func=export)
    x = sub.add_parser("doctor")
    x.set_defaults(func=doctor)
    x = sub.add_parser("evaluate")
    x.add_argument("--annotations", required=True, help="CSV: predicted,reference,inclusion_probability")
    def evaluate(a):
        from .evaluation import report
        print(json.dumps(report(a.annotations), indent=2))
    x.set_defaults(func=evaluate)
    x = sub.add_parser("cleanup")
    x.add_argument("--apply", action="store_true", help="remove stopped harness-owned containers")
    def cleanup(a):
        from .sandbox import cleanup_stopped, list_stopped
        print("\n".join(cleanup_stopped() if a.apply else list_stopped()) or "No stopped harness containers.")
    x.set_defaults(func=cleanup)
    return p


def main():
    args = parser().parse_args()
    try:
        if getattr(args, "github_interval", 1) < 0.5:
            raise ValueError("github interval must be at least 0.5 seconds")
        args.func(args)
    except (ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0
