# PQC / AI Repository Mining Pipeline

For the separate experimental LangChain commit-classification harness, see
[`AGENT_HARNESS.md`](AGENT_HARNESS.md). It does not overwrite existing datasets.

Collect GitHub repositories using `liboqs-python`, identify commits with evidence of AI assistance, and flag Python changes containing post-quantum cryptography (PQC) keywords.

## Code

- `discover_liboqs_repositories.py`: searches GitHub for package/import evidence and exports matching repositories.
- `agent_filter/agent_census_cached.py`: reads Git history and GitHub commit/PR metadata, matches AI-attribution markers, and caches results in SQLite.
- `classify_commits.py`: selects direct-agent-labeled commits from `cleaned/commits_clean.csv`, retrieves changed files/patches, and flags Python/PQC matches.
- `agent_filter/main.py` and `main_updated.py`: identical older census scripts; use the cached implementation for new collection runs.

## Existing Data

- `liboqs_discovery/`: 876 discovered repositories and supporting search evidence.
- `cleaned/`: 130,259 commits, 10,896 PRs, attribution evidence, commit–PR links, and configuration history.
- `classified/commit_classifications.csv`: 17,913 direct-agent-labeled commits.
- `classified/commits_with_py.csv`: 8,864 commits touching Python.
- `classified/commits_py_pqc.csv`: **1,320 Python/PQC candidates across 68 repositories**.
- `agent_filter/census_results_cached/`: raw census exports, validation samples, progress/errors, and `census_cache.sqlite`.
- `classify_cache.sqlite`: downloaded commit responses, including file lists and patches.

Original, cleaned, and filtered exports overlap; do not sum them as independent records.

## Setup and Usage

Requires Python 3.10+, Git, and a GitHub token with access to the required APIs.

```bash
python3 -m pip install requests pandas python-dotenv
```

Set `GITHUB_TOKEN` in your environment or private `.env` configuration. Never commit its value. The scripts use relative `.env` paths, so working directories matter.

From the project root, run discovery:

```bash
python3 discover_liboqs_repositories.py
```

Run the cached census from `agent_filter/` using a fresh output directory:

```bash
cd agent_filter
python3 agent_census_cached.py \
  --repos ../liboqs_discovery/filter1_union_repositories.csv \
  --out census_results_new \
  --since 2025-06-01 --until 2026-05-31
```

From the project root, classify the existing cleaned commits:

```bash
python3 classify_commits.py
```

Discovery rewrites its exports. Classification resumes existing results and writes to `classified/`. Back up existing outputs before rerunning. Census output is not automatically converted to `cleaned/`; a cleaning report exists, but no cleaning script was found.

## Limitations

AI labels and PQC matches are heuristics. They do not establish generated lines, actual migrations, or vulnerabilities. Discovery hit a search-result cap, and 12 repositories failed census collection. The validation sample has no completed manual labels. Raw data includes personal metadata and potentially sensitive source content; review and redact before sharing.
