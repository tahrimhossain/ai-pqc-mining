"""Transactional SQLite run ledger; no input datasets are modified."""

import csv
import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path


def connect(path):
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=30000")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS runs(
      id TEXT PRIMARY KEY, input_path TEXT NOT NULL, input_sha256 TEXT NOT NULL,
      created REAL NOT NULL, config_json TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS jobs(
      run_id TEXT NOT NULL, repository TEXT NOT NULL, sha TEXT NOT NULL,
      input_json TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
      attempts INTEGER NOT NULL DEFAULT 0, lease_token TEXT, lease_until REAL,
      result_json TEXT, error TEXT, PRIMARY KEY(run_id, repository, sha));
    CREATE TABLE IF NOT EXISTS attempts(
      id TEXT PRIMARY KEY, run_id TEXT NOT NULL, repository TEXT NOT NULL,
      sha TEXT NOT NULL, started REAL NOT NULL, finished REAL,
      status TEXT NOT NULL, error TEXT);
    CREATE INDEX IF NOT EXISTS jobs_state ON jobs(run_id, state);
    """)
    return db


def create_run(db, input_path, config):
    path = Path(input_path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    run_id = uuid.uuid4().hex
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("INSERT INTO runs VALUES(?,?,?,?,?)", (run_id, str(path), digest.hexdigest(), time.time(), json.dumps(config)))
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not {"repository", "commit_sha"} <= set(reader.fieldnames):
                raise ValueError("CSV must contain repository and commit_sha columns")
            for row in reader:
                repo, sha = row["repository"].strip(), row["commit_sha"].strip().lower()
                import re
                if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch(r"[0-9a-f]{40}", sha):
                    raise ValueError(f"invalid repository or SHA: {repo!r} {sha!r}")
                db.execute("INSERT INTO jobs(run_id,repository,sha,input_json) VALUES(?,?,?,?)",
                           (run_id, repo, sha, json.dumps(row, ensure_ascii=False)))
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return run_id


def claim(db, run_id, lease_seconds, max_attempts):
    now = time.time()
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("""UPDATE attempts SET status='interrupted',finished=?
          WHERE status='running' AND id IN (
            SELECT lease_token FROM jobs WHERE run_id=? AND state='running' AND lease_until < ?)""",
                   (now, run_id, now))
        db.execute("""UPDATE jobs SET state=CASE WHEN attempts>=? THEN 'failed' ELSE 'queued' END,
          error='lease expired', lease_token=NULL, lease_until=NULL
          WHERE run_id=? AND state='running' AND lease_until < ?""", (max_attempts, run_id, now))
        job = db.execute("SELECT * FROM jobs WHERE run_id=? AND state='queued' AND attempts<? ORDER BY rowid LIMIT 1",
                         (run_id, max_attempts)).fetchone()
        if job is None:
            db.execute("COMMIT")
            return None
        token = uuid.uuid4().hex
        db.execute("""UPDATE jobs SET state='running', attempts=attempts+1, lease_token=?, lease_until=?
                      WHERE run_id=? AND repository=? AND sha=?""",
                   (token, now + lease_seconds, run_id, job["repository"], job["sha"]))
        db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?)",
                   (token, run_id, job["repository"], job["sha"], now, None, "running", None))
        db.execute("COMMIT")
        return dict(job) | {"lease_token": token}
    except BaseException:
        db.execute("ROLLBACK")
        raise


def finish(db, job, result=None, error=None, retry=False):
    state = "succeeded" if result is not None else ("queued" if retry else "failed")
    token = job["lease_token"]
    db.execute("BEGIN IMMEDIATE")
    try:
        cur = db.execute("""UPDATE jobs SET state=?, result_json=?, error=?, lease_token=NULL, lease_until=NULL
          WHERE run_id=? AND repository=? AND sha=? AND state='running' AND lease_token=?""",
                         (state, json.dumps(result, ensure_ascii=False) if result is not None else None,
                          error, job["run_id"], job["repository"], job["sha"], token))
        if cur.rowcount != 1:
            raise RuntimeError("job lease lost; refusing stale result")
        db.execute("UPDATE attempts SET finished=?,status=?,error=? WHERE id=?",
                   (time.time(), state, error, token))
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
