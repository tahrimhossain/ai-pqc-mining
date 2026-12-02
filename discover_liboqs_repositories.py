#!/usr/bin/env python3
"""Fresh GitHub discovery run for repositories using liboqs-python.

The script independently reruns:
  Filter 1a: dependency/package evidence
  Filter 1b: Python import evidence

It then writes the union of both repository sets.

Requirements:
  pip install requests
  export GITHUB_TOKEN="..."

Run:
  python discover_liboqs_repositories.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

import requests

API_URL = "https://api.github.com/search/code"
API_VERSION = "2022-11-28"
PER_PAGE = 100
MAX_PAGES = 10  # GitHub search returns at most 1,000 results per query.
REQUEST_PAUSE_SECONDS = 7.0

OUTPUT_DIR = Path("liboqs_discovery")

# Filter 1a: dependency/package evidence. Each query is kept separate so that
# its evidence and any truncation can be audited independently.
FILTER_1A_QUERIES = {
    "REQ_TXT_PACKAGE": '"liboqs-python" filename:requirements.txt',
    "PYPROJECT_PACKAGE": '"liboqs-python" filename:pyproject.toml',
    "SETUP_PY_PACKAGE": '"liboqs-python" filename:setup.py',
    "SETUP_CFG_PACKAGE": '"liboqs-python" filename:setup.cfg',
    "PIPFILE_PACKAGE": '"liboqs-python" filename:Pipfile',
    "PIPFILE_LOCK_PACKAGE": '"liboqs-python" filename:Pipfile.lock',
    "POETRY_LOCK_PACKAGE": '"liboqs-python" filename:poetry.lock',
    "UV_LOCK_PACKAGE": '"liboqs-python" filename:uv.lock',
    "ENV_YML_PACKAGE": '"liboqs-python" filename:environment.yml',
    "ENV_YAML_PACKAGE": '"liboqs-python" filename:environment.yaml',
    "CONDA_YML_PACKAGE": '"liboqs-python" filename:conda.yml',
    "CONDA_YAML_PACKAGE": '"liboqs-python" filename:conda.yaml',
    "LIBOQS_PYTHON_URL": '"open-quantum-safe/liboqs-python"',
}

# Filter 1b: direct Python import evidence.
FILTER_1B_QUERIES = {
    "IMPORT_OQS": '"import oqs" language:Python',
    "FROM_OQS": '"from oqs import" language:Python',
    "FROM_OQS_OQS": '"from oqs.oqs import" language:Python',
    "FROM_OQS_RAND": '"from oqs.rand import" language:Python',
    "FROM_OQS_SERIALIZE": '"from oqs.serialize import" language:Python',
}


class GitHubSearchError(RuntimeError):
    pass


def make_session() -> requests.Session:
    load_dotenv("../.env")
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise RuntimeError(
            "GITHUB_TOKEN is not set.\n"
            'Example: export GITHUB_TOKEN="github_pat_..."'
        )

    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "liboqs-python-discovery-study",
        }
    )
    return session


def request_page(
    session: requests.Session,
    query: str,
    page: int,
    retries: int = 5,
) -> dict[str, Any]:
    params = {"q": query, "per_page": PER_PAGE, "page": page}

    for attempt in range(1, retries + 1):
        try:
            response = session.get(API_URL, params=params, timeout=60)
        except requests.RequestException as exc:
            if attempt == retries:
                raise GitHubSearchError(str(exc)) from exc
            delay = min(60, 2**attempt)
            print(f"    Network error; retrying in {delay}s")
            time.sleep(delay)
            continue

        if response.status_code == 200:
            return response.json()

        if response.status_code in {403, 429}:
            reset = response.headers.get("X-RateLimit-Reset")
            retry_after = response.headers.get("Retry-After")

            if retry_after:
                delay = int(retry_after) + 2
            elif reset:
                delay = max(2, int(reset) - int(time.time()) + 2)
            else:
                delay = min(120, 10 * attempt)

            if attempt == retries:
                raise GitHubSearchError(
                    f"Rate-limited after {retries} attempts: {response.text[:500]}"
                )

            print(f"    Rate-limited; waiting {delay}s")
            time.sleep(delay)
            continue

        if response.status_code >= 500 and attempt < retries:
            delay = min(60, 2**attempt)
            print(f"    GitHub HTTP {response.status_code}; retrying in {delay}s")
            time.sleep(delay)
            continue

        try:
            message = response.json().get("message", response.text)
        except ValueError:
            message = response.text

        raise GitHubSearchError(f"GitHub HTTP {response.status_code}: {message}")

    raise GitHubSearchError("Request failed after all retries")


def search_one_query(
    session: requests.Session,
    filter_id: str,
    query_id: str,
    query: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total_count = 0
    incomplete_results = False
    pages_fetched = 0

    for page in range(1, MAX_PAGES + 1):
        print(f"    page {page}")
        payload = request_page(session, query, page)

        if page == 1:
            total_count = int(payload.get("total_count", 0))
            incomplete_results = bool(payload.get("incomplete_results", False))
            print(f"    GitHub reports {total_count} results")

        items = payload.get("items", [])
        pages_fetched += 1

        for item in items:
            repository = item.get("repository", {})
            owner = repository.get("owner", {})
            rows.append(
                {
                    "filter_id": filter_id,
                    "query_id": query_id,
                    "query": query,
                    "repository": repository.get("full_name", ""),
                    "owner": owner.get("login", ""),
                    "repository_name": repository.get("name", ""),
                    "file_path": item.get("path", ""),
                    "file_name": item.get("name", ""),
                    "file_sha": item.get("sha", ""),
                    "file_url": item.get("html_url", ""),
                    "repository_url": repository.get("html_url", ""),
                    "default_branch": repository.get("default_branch", ""),
                }
            )

        if len(items) < PER_PAGE:
            break
        time.sleep(REQUEST_PAUSE_SECONDS)

    metadata = {
        "filter_id": filter_id,
        "query_id": query_id,
        "query": query,
        "status": "COMPLETED",
        "github_total_count": total_count,
        "retrieved_rows": len(rows),
        "pages_fetched": pages_fetched,
        "incomplete_results": incomplete_results,
        "truncated_at_1000": total_count > PER_PAGE * MAX_PAGES,
    }
    return rows, metadata


def run_filter(
    session: requests.Session,
    filter_id: str,
    queries: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    registry: list[dict[str, Any]] = []

    for index, (query_id, query) in enumerate(queries.items(), start=1):
        print(f"\n[{filter_id} {index}/{len(queries)}] {query_id}")
        print(f"  {query}")
        try:
            rows, metadata = search_one_query(session, filter_id, query_id, query)
            all_rows.extend(rows)
            registry.append(metadata)
        except GitHubSearchError as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
            registry.append(
                {
                    "filter_id": filter_id,
                    "query_id": query_id,
                    "query": query,
                    "status": "FAILED",
                    "error": str(exc),
                }
            )
        time.sleep(REQUEST_PAUSE_SECONDS)

    return deduplicate_matches(all_rows), registry


def deduplicate_matches(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Preserve distinct query evidence while removing repeated API rows.
    unique: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row["filter_id"]),
            str(row["query_id"]),
            str(row["repository"]).lower(),
            str(row["file_path"]),
        )
        unique[key] = row

    return sorted(
        unique.values(),
        key=lambda r: (
            str(r["repository"]).lower(),
            str(r["file_path"]),
            str(r["query_id"]),
        ),
    )


def aggregate_repositories(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    canonical_names: dict[str, str] = {}

    for row in rows:
        repo = str(row["repository"])
        key = repo.lower()
        grouped[key].append(row)
        canonical_names.setdefault(key, repo)

    output: list[dict[str, Any]] = []
    for key, repo_rows in grouped.items():
        paths = sorted({str(r["file_path"]) for r in repo_rows})
        query_ids = sorted({str(r["query_id"]) for r in repo_rows})
        file_urls = sorted({str(r["file_url"]) for r in repo_rows if r["file_url"]})

        output.append(
            {
                "repository": canonical_names[key],
                "repository_url": repo_rows[0]["repository_url"],
                "default_branch": repo_rows[0]["default_branch"],
                "matching_file_count": len(paths),
                "evidence_type_count": len(query_ids),
                "evidence_types": ";".join(query_ids),
                "matching_files": ";".join(paths),
                "matching_file_urls": ";".join(file_urls),
            }
        )

    return sorted(
        output,
        key=lambda r: (-int(r["matching_file_count"]), str(r["repository"]).lower()),
    )


def build_union(
    filter_1a_repos: list[dict[str, Any]],
    filter_1b_repos: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    a = {str(r["repository"]).lower(): r for r in filter_1a_repos}
    b = {str(r["repository"]).lower(): r for r in filter_1b_repos}

    union_rows: list[dict[str, Any]] = []
    for key in sorted(set(a) | set(b)):
        a_row = a.get(key)
        b_row = b.get(key)
        base = a_row or b_row
        assert base is not None

        package_evidence = a_row is not None
        import_evidence = b_row is not None
        sources = []
        if package_evidence:
            sources.append("FILTER_1A_PACKAGE")
        if import_evidence:
            sources.append("FILTER_1B_IMPORT")

        union_rows.append(
            {
                "repository": base["repository"],
                "repository_url": base["repository_url"],
                "default_branch": base["default_branch"],
                "package_evidence": package_evidence,
                "import_evidence": import_evidence,
                "discovery_sources": ";".join(sources),
                "package_matching_file_count": (
                    int(a_row["matching_file_count"]) if a_row else 0
                ),
                "import_matching_file_count": (
                    int(b_row["matching_file_count"]) if b_row else 0
                ),
                "package_evidence_types": a_row["evidence_types"] if a_row else "",
                "import_evidence_types": b_row["evidence_types"] if b_row else "",
                "package_matching_files": a_row["matching_files"] if a_row else "",
                "import_matching_files": b_row["matching_files"] if b_row else "",
            }
        )

    return union_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()

    filter_1a_matches, registry_1a = run_filter(
        session, "FILTER_1A_PACKAGE", FILTER_1A_QUERIES
    )
    filter_1b_matches, registry_1b = run_filter(
        session, "FILTER_1B_IMPORT", FILTER_1B_QUERIES
    )

    filter_1a_repos = aggregate_repositories(filter_1a_matches)
    filter_1b_repos = aggregate_repositories(filter_1b_matches)
    union_repos = build_union(filter_1a_repos, filter_1b_repos)

    match_fields = [
        "filter_id",
        "query_id",
        "query",
        "repository",
        "owner",
        "repository_name",
        "file_path",
        "file_name",
        "file_sha",
        "file_url",
        "repository_url",
        "default_branch",
    ]
    repo_fields = [
        "repository",
        "repository_url",
        "default_branch",
        "matching_file_count",
        "evidence_type_count",
        "evidence_types",
        "matching_files",
        "matching_file_urls",
    ]
    union_fields = [
        "repository",
        "repository_url",
        "default_branch",
        "package_evidence",
        "import_evidence",
        "discovery_sources",
        "package_matching_file_count",
        "import_matching_file_count",
        "package_evidence_types",
        "import_evidence_types",
        "package_matching_files",
        "import_matching_files",
    ]

    write_csv(OUTPUT_DIR / "filter1a_package_matches.csv", filter_1a_matches, match_fields)
    write_csv(
        OUTPUT_DIR / "filter1a_package_repositories.csv", filter_1a_repos, repo_fields
    )
    write_csv(OUTPUT_DIR / "filter1b_import_matches.csv", filter_1b_matches, match_fields)
    write_csv(
        OUTPUT_DIR / "filter1b_import_repositories.csv", filter_1b_repos, repo_fields
    )
    write_csv(
        OUTPUT_DIR / "filter1_union_repositories.csv", union_repos, union_fields
    )

    registry = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "github_api_version": API_VERSION,
        "filter_1a": {
            "description": "Dependency/package evidence for liboqs-python",
            "query_results": registry_1a,
            "file_evidence_rows": len(filter_1a_matches),
            "unique_repositories": len(filter_1a_repos),
        },
        "filter_1b": {
            "description": "Direct Python import evidence for oqs or oqs submodules",
            "query_results": registry_1b,
            "file_evidence_rows": len(filter_1b_matches),
            "unique_repositories": len(filter_1b_repos),
        },
        "union": {
            "unique_repositories": len(union_repos),
            "package_only": sum(
                1
                for r in union_repos
                if r["package_evidence"] and not r["import_evidence"]
            ),
            "import_only": sum(
                1
                for r in union_repos
                if r["import_evidence"] and not r["package_evidence"]
            ),
            "package_and_import": sum(
                1
                for r in union_repos
                if r["package_evidence"] and r["import_evidence"]
            ),
        },
    }
    (OUTPUT_DIR / "filter1_query_registry.json").write_text(
        json.dumps(registry, indent=2), encoding="utf-8"
    )

    print("\nCompleted fresh discovery run")
    print(f"Filter 1a repositories: {len(filter_1a_repos)}")
    print(f"Filter 1b repositories: {len(filter_1b_repos)}")
    print(f"Union repositories:     {len(union_repos)}")
    print(f"Outputs: {OUTPUT_DIR.resolve()}")

    truncated = [
        q["query_id"]
        for q in registry_1a + registry_1b
        if q.get("truncated_at_1000")
    ]
    if truncated:
        print("WARNING: queries exceeding GitHub's 1,000-result cap:")
        for query_id in truncated:
            print(f"  - {query_id}")

    failed = [
        q["query_id"]
        for q in registry_1a + registry_1b
        if q.get("status") == "FAILED"
    ]
    if failed:
        print("WARNING: failed queries:")
        for query_id in failed:
            print(f"  - {query_id}")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
