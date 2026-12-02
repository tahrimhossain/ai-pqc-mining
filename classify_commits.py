"""
classify_commits.py
────────────────────────────────────────────────────────────────────────────────
For each DIRECT_AGENT_COMMIT in commits_clean.csv, fetches the file list and
diff patches from the GitHub API, then classifies each commit on two axes:

  has_py_file   — at least one touched file ends in .py
  has_pqc       — a .py file's patch or filename matches a PQC keyword

Results are written to:
  commit_classifications.csv   — one row per commit
  commits_with_py.csv          — subset: has_py_file == True
  commits_py_pqc.csv           — subset: has_py_file AND has_pqc

All API responses are cached in classify_cache.sqlite so the script can be
interrupted and resumed at any point without re-fetching.

Usage:
  python classify_commits.py [--all]   # --all processes all commits, not just agent ones

Reads GITHUB_TOKEN from ../.env (same pattern as agent_census_cached.py / main.py).
"""

import os
import sys
import csv
import json
import time
import sqlite3
import argparse
import re
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# ── Config ────────────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent
CLEAN_DIR  = BASE_DIR / "cleaned"
CACHE_DB   = BASE_DIR / "classify_cache.sqlite"
OUT_DIR    = BASE_DIR / "classified"

COMMITS_CSV = CLEAN_DIR / "commits_clean.csv"

# PQC keyword patterns (applied to patch text + filenames, case-insensitive)
PQC_PATTERNS = [
    # Libraries / toolkits
    r"\bliboqs\b",
    r"\boqs\b",                    # import oqs / from oqs
    r"open.quantum.safe",
    r"\bpqcrypto\b",
    r"\bpqclean\b",
    r"\bpqc\b",
    r"kyber(?:lib)?",
    # NIST algorithms (pre- and post-standardisation names)
    r"\bkyber\b",
    r"\bdilithium\b",
    r"\bfalcon\b",
    r"\bsphincs",
    r"\bntru\b",
    r"\bsaber\b",
    r"\bfrodokem\b",
    r"ml.kem",
    r"ml.dsa",
    r"slh.dsa",
    r"fips.203",
    r"fips.204",
    r"fips.205",
    r"\bbike\b",                   # BIKE KEM
    r"\bhqc\b",
    r"\bcmce\b",                   # Classic McEliece
    # General PQC terms
    r"post.quantum",
    r"post_quantum",
    r"lattice.based",
    r"lattice_based",
    r"\bisogeny\b",
    r"\bsidh\b",
    r"\bsike\b",
    r"code.based.crypt",
    r"hash.based",
]

PQC_RE = re.compile("|".join(PQC_PATTERNS), re.IGNORECASE)

GITHUB_API = "https://api.github.com"
RATE_LIMIT_PAUSE = 0.75        # seconds between requests (safe for 5k/hr)
RATE_LIMIT_RETRY_AFTER = 60    # seconds to wait on 403/429

# ── SQLite cache ───────────────────────────────────────────────────────────────

def init_cache(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS commit_cache (
            repository  TEXT NOT NULL,
            commit_sha  TEXT NOT NULL,
            status_code INTEGER,
            response    TEXT,
            fetched_at  TEXT,
            PRIMARY KEY (repository, commit_sha)
        )
    """)
    conn.commit()
    return conn


def cache_get(conn, repo, sha):
    row = conn.execute(
        "SELECT status_code, response FROM commit_cache WHERE repository=? AND commit_sha=?",
        (repo, sha)
    ).fetchone()
    return row  # (status_code, response_json_str) or None


def cache_set(conn, repo, sha, status_code, response_text):
    conn.execute(
        """INSERT OR REPLACE INTO commit_cache (repository, commit_sha, status_code, response, fetched_at)
           VALUES (?, ?, ?, ?, ?)""",
        (repo, sha, status_code, response_text, datetime.utcnow().isoformat())
    )
    conn.commit()

# ── GitHub API ─────────────────────────────────────────────────────────────────

def make_session(token: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    return s


def fetch_commit(session, repo, sha, conn) -> dict | None:
    """Return parsed commit JSON (or None on error), using cache when available."""
    cached = cache_get(conn, repo, sha)
    if cached:
        status, body = cached
        if status == 200:
            return json.loads(body)
        return None  # previously errored — skip

    url = f"{GITHUB_API}/repos/{repo}/commits/{sha}"
    for attempt in range(3):
        try:
            resp = session.get(url, timeout=30)
        except requests.RequestException as e:
            print(f"  [network error] {repo}@{sha[:8]}: {e}")
            time.sleep(5)
            continue

        if resp.status_code == 200:
            cache_set(conn, repo, sha, 200, resp.text)
            time.sleep(RATE_LIMIT_PAUSE)
            return resp.json()

        if resp.status_code in (403, 429):
            retry_after = int(resp.headers.get("Retry-After", RATE_LIMIT_RETRY_AFTER))
            print(f"  [rate limited] sleeping {retry_after}s …")
            time.sleep(retry_after)
            continue

        if resp.status_code in (404, 422, 451):
            cache_set(conn, repo, sha, resp.status_code, "")
            return None

        # Other errors — cache and skip
        cache_set(conn, repo, sha, resp.status_code, "")
        print(f"  [HTTP {resp.status_code}] {repo}@{sha[:8]}")
        return None

    return None

# ── Classification ─────────────────────────────────────────────────────────────

def classify(commit_json: dict) -> dict:
    files = commit_json.get("files", [])
    py_files = [f for f in files if f.get("filename", "").endswith(".py")]

    has_py = len(py_files) > 0

    pqc_matches = []
    if has_py:
        for f in py_files:
            fname = f.get("filename", "")
            patch = f.get("patch", "")
            text  = fname + "\n" + patch
            hits  = PQC_RE.findall(text)
            if hits:
                pqc_matches.append({"file": fname, "matches": list(set(hits))})

    return {
        "has_py_file":   has_py,
        "n_py_files":    len(py_files),
        "py_filenames":  ";".join(f["filename"] for f in py_files),
        "has_pqc":       len(pqc_matches) > 0,
        "pqc_matches":   json.dumps(pqc_matches) if pqc_matches else "",
        "n_total_files": len(files),
        "all_extensions": ";".join(
            sorted(set(
                Path(f.get("filename", "")).suffix or "(none)"
                for f in files
            ))
        ),
    }

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true",
                        help="Process all commits (default: only DIRECT_AGENT_COMMIT)")
    args = parser.parse_args()

    load_dotenv(Path(__file__).parent / "../.env")
    load_dotenv()  # fallback to local .env or environment
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        sys.exit("Error: GITHUB_TOKEN not found in ../.env or environment.")

    OUT_DIR.mkdir(exist_ok=True)

    # Load commits
    print("Loading commits …")
    commits = pd.read_csv(COMMITS_CSV, low_memory=False)

    if not args.all:
        commits = commits[commits["direct_authorship_label"] == "DIRECT_AGENT_COMMIT"].copy()
        print(f"Filtered to DIRECT_AGENT_COMMIT: {len(commits):,} commits")
    else:
        print(f"Processing all commits: {len(commits):,}")

    # Drop rows without a SHA
    commits = commits.dropna(subset=["commit_sha"])
    total = len(commits)
    print(f"Commits to process: {total:,}")

    # Init cache + session
    conn    = init_cache(CACHE_DB)
    session = make_session(token)

    # Check how many are already cached
    cached_count = conn.execute("SELECT COUNT(*) FROM commit_cache").fetchone()[0]
    print(f"Already cached: {cached_count:,}\n")

    results = []
    out_csv = OUT_DIR / "commit_classifications.csv"

    # Resume: load already-written results to skip
    done_keys = set()
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        done_keys = set(zip(existing["repository"], existing["commit_sha"]))
        results = existing.to_dict("records")
        print(f"Resuming — {len(done_keys):,} already classified\n")

    try:
        for i, row in enumerate(commits.itertuples(index=False), 1):
            repo = row.repository
            sha  = row.commit_sha

            if (repo, sha) in done_keys:
                continue

            if i % 100 == 0 or i == 1:
                pct = i / total * 100
                py_count  = sum(1 for r in results if r.get("has_py_file"))
                pqc_count = sum(1 for r in results if r.get("has_pqc"))
                print(f"[{i:>6}/{total}  {pct:5.1f}%]  .py commits: {py_count}  PQC commits: {pqc_count}")

            commit_json = fetch_commit(session, repo, sha, conn)
            if commit_json is None:
                clf = {
                    "has_py_file": None, "n_py_files": None, "py_filenames": None,
                    "has_pqc": None, "pqc_matches": None,
                    "n_total_files": None, "all_extensions": None,
                    "api_error": True,
                }
            else:
                clf = classify(commit_json)
                clf["api_error"] = False

            record = {
                "repository":             repo,
                "commit_sha":             sha,
                "authored_at":            row.authored_at,
                "direct_authorship_label": row.direct_authorship_label,
                "direct_agents":          row.direct_agents,
                "commit_subject":         row.commit_subject,
                **clf,
            }
            results.append(record)
            done_keys.add((repo, sha))

    except KeyboardInterrupt:
        print("\nInterrupted — saving progress …")

    finally:
        # Write full results
        df = pd.DataFrame(results)
        df.to_csv(out_csv, index=False)
        print(f"\nSaved {len(df):,} rows → {out_csv}")

        # Subsets
        if "has_py_file" in df.columns:
            py_df = df[df["has_py_file"] == True]
            py_df.to_csv(OUT_DIR / "commits_with_py.csv", index=False)
            print(f"  .py commits     : {len(py_df):,} → commits_with_py.csv")

            pqc_df = py_df[py_df["has_pqc"] == True]
            pqc_df.to_csv(OUT_DIR / "commits_py_pqc.csv", index=False)
            print(f"  PQC .py commits : {len(pqc_df):,} → commits_py_pqc.csv")

        conn.close()
        print("Done.")


if __name__ == "__main__":
    main()
