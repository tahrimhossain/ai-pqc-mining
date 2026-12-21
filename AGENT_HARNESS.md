# PQC commit classification harness

This is an initial LangChain agent harness, separate from the original pipeline.
It does not launch a batch automatically. Until the live integration and pilot
have been verified, do not use it as a research dataset or run the full corpus.

## Setup

Python 3.11+ and Docker are required. Create a virtual environment and install
the dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-agent.txt
docker pull bash:5.2
```

The sandbox uses `--pull never` at runtime; install and review the image ahead of
time. For reproducible research, specify a vetted image digest with
`init --sandbox-image`. The image needs Bash, `timeout`, `head`, `cat`, `sleep`
and `rm`.

Set `GITHUB_TOKEN` and `ZAI_API_KEY` privately in the environment. A GitHub
credential should have only the permissions needed for the target repositories.
`ZAI_API_KEY` must match your intended Z.ai endpoint and billing arrangement.
Check Z.ai's current subscription terms for the intended application and account
before using a Coding Plan key. Never pass credentials in command-line arguments.

```bash
.venv/bin/python -m pqc_agent doctor
```

## Pilot

Create a reproducible simple random sample; separately select and annotate
edge cases if desired. The sample output must not already exist.

```bash
mkdir -p pqc_agent_runs
.venv/bin/python -m pqc_agent sample --size 100 --seed 42 --output pqc_agent_runs/pilot.csv
.venv/bin/python -m pqc_agent init --input pqc_agent_runs/pilot.csv
```

Copy the printed run ID into the following commands:

```bash
.venv/bin/python -m pqc_agent run --run-id RUN_ID --max-jobs 5
.venv/bin/python -m pqc_agent status --run-id RUN_ID
.venv/bin/python -m pqc_agent export --run-id RUN_ID --output pqc_agent_runs/pilot.jsonl
```

The input hash, model configuration, and rubric hash are saved in the run.
Resuming checks that the rubric has not changed. `--max-jobs` limits attempts
started in that invocation, not model calls or token expenditure; configure
per-attempt call limits at `init`. Failed jobs are not automatically retried:
after investigating failures, explicitly requeue them with `retry --run-id`.
Each retry can incur model and GitHub usage. Rate limits are not automatically
interpreted from MCP responses; stop and investigate if rate limiting occurs.

The optional `--langfuse` init flag enables Langfuse callbacks. Configure its
credentials separately, and decide on retention and privacy before enabling it:
traces may include repository content. The ledger is authoritative.

Failed jobs record a sanitized category and reason instead of a bare exception
type: `source_unavailable` (GitHub reported the commit not found or
inaccessible; excluded by `retry`), `github_request_failed`,
`classification_rejected`, `invalid_agent_output`, `agent_budget_exceeded`,
`timeout`, and `internal_error`. Reasons never include provider messages,
repository content, or credentials. An unavailable source is recorded as a
processing failure with no classification — never as NEITHER or UNCERTAIN.

`evaluate --annotations FILE.csv` expects columns `predicted`, `reference`, and
`inclusion_probability`; it prints raw and inverse-probability-weighted
confusion matrices and per-class precision/recall. It does not calculate
confidence intervals and does not make a non-probability sample representative.

## Cleanup

Each attempt creates a randomly named, labeled Docker container and removes it
in a `finally` block, including when classification fails. Source material is
copied into the container only through agent-provided input; the harness does
not clone repositories onto the host. If the process is killed abruptly, the
container's one-hour sleep expires and it stops. List stopped leftovers with:

```bash
.venv/bin/python -m pqc_agent cleanup
```

Remove **only stopped containers carrying this harness's ownership label**:

```bash
.venv/bin/python -m pqc_agent cleanup --apply
```

Running containers and existing project/repository directories are never
targeted by this command. Docker images, logs, databases, exports, and samples
are not automatically deleted.

## Limitations

The MCP adapter, provider tool calling, GitHub pagination and Docker isolation
must be tested end-to-end in your environment before a pilot. Missing or
unparseable patches are flagged as incomplete; an incomplete response cannot
produce a definitive `NEITHER`. Other labels can still contain incomplete
evidence, so inspect completeness and perform human review. Citation checks
verify only that cited path and revision appear in retrieved material, not
that the line numbers or claims are correct. The agent is instructed not to
run repository code, but shell access cannot enforce that instruction alone;
the sandbox reduces the consequences. Do not mount credentials or host paths.

The harness has no automatic local Git fallback for incomplete GitHub diffs,
and cannot guarantee first-parent merge semantics from the MCP response alone.
It does not yet provide a human annotation interface, confidence intervals,
or an automatic pilot report. The built-in sample is simple random sampling,
not a stratified evaluation design.
