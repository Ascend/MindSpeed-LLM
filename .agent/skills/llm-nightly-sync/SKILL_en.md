---
name: llm-nightly-sync
description: Daily consumption of MindSpeed-LLM nightly PIPELINE artifacts, linking the MindSpeed/FSDPTurbo upstream delta, deterministic attribution + LLM diagnosis to locate the breaking commit, then generating fixes, revalidation, and Issue/PR submission. Trigger words: llm-nightly, nightly inspection, upstream linkage verification.
---

# MindSpeed-LLM Nightly Inspection (llm-nightly-sync)

## Background

MindSpeed-LLM and its dependencies form a dependency chain of **downstream suite → rolling upstream → fixed base**:

```text
MindSpeed-LLM (master, inspection subject)
  ├─→ MindSpeed (master, rolling daily)     ← main breaking source (features_manager operators/features keep evolving)
  ├─→ FSDPTurbo (main, rolling)             ← breaking source of fsdp2-related cases
  ├─→ Megatron-LM (core_v0.12.1 fixed)      ← not rolling; verified only when the submodule tag is upgraded
  └─→ torch_npu 2.7.1 → CANN → 910B3/A3 ← environment base
```

| Repo | Positioning | Role in inspection |
|---|---|---|
| **mindspeed_llm** | Large-model distributed training suite | Inspection subject; all cases in `tests/pipeline` run nightly |
| **mindspeed** | Training acceleration library (core) | Rolling master daily, the first suspect in delta attribution |
| **fsdpturbo** | FSDP2 acceleration library | Rolling main daily, affects fsdp2 cases |
| **megatron_lm** | NVIDIA training framework | Fixed tag `core_v0.12.1`, daily delta=0 |

**Core conflict**: MindSpeed / FSDPTurbo update daily without considering LLM compatibility; LLM's own master also merges PRs daily that may introduce regressions. The repository **already has** a nightly PIPELINE (`tests/pipeline/`, launched by `tests/test_run.sh`, producing a test report the next day), but it only "runs cases + baseline comparison + packs logs". After a failure, someone must manually review the report — without knowing what upstream changed that day, which repo to look into, and with no fix loop.

**Therefore, the goal of inspection is**: to build on the existing nightly PIPELINE with "upstream commit snapshot + delta attribution + LLM diagnosis and fix + Issue/PR loop + flywheel", ensuring that every day there is a MindSpeed-LLM that matches the latest upstream and whose full pipeline cases are usable.

## Inspection Design Overview

Inspection does not rebuild the execution layer; it builds a complete chain of "detect → attribute → fix → close the loop → accumulate" around five links:

| Link | Design |
|---|---|
| Case execution | Consume existing nightly PIPELINE artifacts (clone + install + full cases + baseline comparison), without burning cards redundantly |
| Delta calculation | 3 rolling repos have independent last_good (LLM/MindSpeed/FSDPTurbo); the MLM fixed tag does not participate; the commit set from `last_good → target` for each repo is the delta of this change, calculated independently per repo |
| Failure detection | Reuse the five baseline comparisons of `test_ci_st.py` (loss/grad_norm/throughput/time/memory) + case exit codes |
| Attribution | The deterministic attribution tree runs before LLM: the dual axis of three-repo delta × case features first filters out three types of "false regressions" (environment/data/stale baseline); only real regressions enter LLM diagnosis |
| Flywheel | All green → last_good advances → smaller delta window; failure → case is stored in the library → similar failures hit instantly; stale baseline goes through an independent refresh process (a type of "false failure" unique to LLM) |

## Environment Requirements

- Inspection and the existing PIPELINE are **deployed on the same machine** (or have shared storage readable for its `/home/pipeline_log`), directly reusing its artifacts and data
- The Python environment aligns with the pipeline: **conda env inside the execution container (where torch 2.x/torch_npu reside) + CANN**; the container name/conda env name/conda root default to `llm_ci_q4` / `llm_test` / `/root/miniconda3`, configurable per deployment through deploy wizard items ①②③ or the environment variables `DOCKER` / `CONDA_ENV` / `CONDA_HOME`, passed to the orchestrator via the cron line `docker exec -e`; cron is non-interactive and does not read .bashrc, and the orchestrator has built-in explicit loading (conda activate + CANN set_env)
- Shared data resource `/data/ci` (weights/datasets) is already in place and registered in `tests/resource_record.md` — revalidation cases reuse it directly
- gitcode credentials (username+token) and the CI fork loop repo: via deploy wizard ⑧ or manually fill `.push_config.json` (after configuring `repos.<key>.ci_fork_url`, use the CI fork loop: synchronize the upstream base to the fork each time, branch `ci_repair_<YYMMDD>`, and submit both Issue/PR to the CI fork; if not configured, degrade to local commit + NEEDS_HUMAN)
- Agent runtime environment (Step 2 diagnosis): Claude Code installed via the `setup-cc-ds.sh` domestic mirror, API through the Anthropic-compatible endpoint of the Zhipu **GLM Coding Plan** (`open.bigmodel.cn/api/anthropic`, reachable domestically; the DeepSeek endpoint is an alternative, switchable with two lines); **cron is a non-interactive shell and does not load `~/.bashrc`**, so token and other variables are fixed in `scripts/.cc_env` (generated by `gen_cc_env.sh`, permission 600, excluded by gitignore), explicitly sourced by the orchestrator at startup, with PATH completed (cron does not include /usr/local/bin by default)
- Revalidation workspace: under `/home/llm_nightly/workspace/`, maintain four repo clones according to `repo_matrix.json` (MLM checks out a fixed tag, the rest follow the remote)

## Input

The skill asks the user two questions at startup (if unanswered, it runs fully automatically):

**Question 1**: What is the last fully green commit of each repo?

- A: the user enters per repo; B default: read `state/last_good.json` (flywheel record); if no record, take the first commit of each repo after 0:00 yesterday

**Question 2**: What is the target commit to be validated?

- A: the user enters it; B default: the commit of each repo actually used by the PIPELINE that day (recorded in the SNAPSHOT phase)

The commit set between each repo's `last_good → target` is the change delta of interest, **calculated independently per repo**.

## Core Logic

**The last fully green combination → today's combination has failures → delta = the commit that may have introduced the problem (attributed per repo).**

After a failure, obtain the delta MR diff of the corresponding repo + the failure log, first go through the deterministic attribution tree (environment/data/stale baseline/real regression); only real regressions enter LLM diagnosis: the search space is compressed from the whole codebase to "dozens of commits within 24 hours + a single case log". The diagnosis produces a fix → AST/gate verification → revalidate only the failed case (`test_run.sh -k`) → Issue/PR loop.

**Flywheel**: all green → each repo's last_good advances → smaller delta window; failure → case stored in the library → the next similar failure hits instantly. Each rotation of the flywheel makes the system smarter.

## Pipeline

```mermaid
flowchart TD
    P["Existing nightly PIPELINE<br/>tests/test_run.sh: clone+install+full cases+baseline comparison<br/>(steps 1~4: FETCH+SETUP / smoke / LAUNCH / VERIFY already undertaken)"]
    P -- "/home/pipeline_log/YYYY-MM-DD/ + tar.gz completion signal" --> A{"5 SNAPSHOT + 6 ATTRIBUTION<br/>deterministic attribution tree"}

    A -- "all green" --> R["10 REPORT"]
    A -- "environment/data/stale baseline" --> R2["record NEEDS_HUMAN/SKIP<br/>no LLM diagnosis"]
    A -- "real regression" --> F["7 FETCH_MRS three-repo delta scan"]

    F --> F5{"7.1 BISECT?"}
    F5 -- "single repo delta>10 / not located" --> F5R["git bisect run<br/>(executed in the revalidation workspace)"]
    F5R --> D
    F5 -- "delta≤10" --> D["8 DIAG deterministic attribution+LLM diagnosis"]
    D --> G["9 PATCH + AST verification"]
    G -- "AST FAIL" --> G
    G -- "AST OK" --> RELAUNCH["revalidate: bash tests/test_run.sh<br/>--pipeline-st/-ut -k failed case"]
    RELAUNCH -- FAIL --> D
    RELAUNCH -- PASS --> PUSH["push + Issue/PR (attribution repo)"]

    R --> CI["11 CI_REPORT push inspection report repo"]
    R2 --> R
    PUSH --> R

    style P fill:#e3f2fd
    style R fill:#c8e6c9
    style CI fill:#c8e6c9
    style A fill:#fff9c4
    style G fill:#ffcdd2
```

Steps 1~4 are undertaken by the existing nightly PIPELINE; this skill implements 5~11.

### Step Overview

| Step | Undertaker | Script/Artifact | Failure destination |
|---|---|---|---|
| 1~4 | Existing PIPELINE | `tests/test_run.sh` + `tests/test_tools/*` | Artifacts land in `/home/pipeline_log/<date>/` |
| 5 SNAPSHOT | Inspection | `nightly_postprocess.py` → `env_report.json` (three-repo commit snapshot) | — |
| 6 ATTRIBUTION | Inspection | `attribution_report.json` (deterministic attribution) | environment type→NEEDS_HUMAN; regression→7 |
| 7 FETCH_MRS | Inspection | `fetch_mrs.py` → `diff_report.json` (per-repo delta + cross-comparison of LLM call points) | → 7.1 or 8 |
| 7.1 BISECT | Inspection | `bisect_report.json` | → 8 |
| 8 DIAG | Inspection+LLM | `diag_report.json` (breaking_mrs/root_cause/fix_repo) | → 9 |
| 9 PATCH | Inspection+LLM | Fixed code + AST verification + revalidation | revalidation→8 (≤3 rounds)→NEEDS_HUMAN |
| 10 REPORT | Inspection | `final_report.json` + append flywheel | — |
| 11 CI_REPORT | Inspection | Push to inspection report repo `sync_build_results/YYYY-MM/MM-DD/` | — |

### 5 SNAPSHOT——commit snapshot (post-hoc snapshot unique to LLM)

`test_run.sh` of the existing PIPELINE clones each repo at the beginning but does not record commits. Inspection uses a **post-hoc snapshot**: postprocess immediately runs `git ls-remote` to take the current HEAD of the three repos after the PIPELINE completion signal (the day's `*.tar.gz` is generated) — the error between the early-morning launch and the inspection reading is only the small number of pushes within the PIPELINE run time, which is acceptable; postprocess already supports reading `commits.txt` first, and automatically switches to an exact snapshot after `test_run.sh` records each repo's commit.

### 6 ATTRIBUTION——deterministic attribution tree (before LLM)

Let the program judge problems that can be seen at a glance, without wasting the large model:

1. The log contains `FileNotFoundError` / `No such file or directory` and the path is under `/data/ci` → **DATA** (shared data resource missing, NEEDS_HUMAN, no diagnosis)
2. `hcclCommInitRootInfoConfig` / `EI0020` / HCCL port occupation → **ENV** (occupied by another tenant or environment failure, SKIP that day)
3. **Zero delta** (none of the three repo commits changed) yet failing → **BASELINE_DRIFT / FLAKY**: for performance-type metrics (throughput/time exceeding 5% margin), first determine stale baseline → go through the refresh process; for sporadic loss/exit-code types → rerun once to determine FLAKY
4. delta only in `mindspeed_llm` → **fix_repo=mindspeed_llm** (regression of the PR merged that day)
5. delta only in `mindspeed` → **fix_repo=mindspeed** (MindSpeed operators/features break LLM; the fix lands in the attribution repo)
6. delta only in `fsdpturbo` and all failed cases are fsdp2-type (`*_fsdp2*` / `train_fsdp2`) → **fix_repo=fsdpturbo**
7. Multiple repos have deltas simultaneously → refine by case features: only fsdp2 cases fail→FSDPTurbo prior; all/most fail→MindSpeed or environment prior; a single model's single case fails→the LLM's own module for that model prior; still unclear→enter 8 and let LLM judge with the diff

### 7 FETCH_MRS——per-repo delta scan

For each repo with a delta: `git log last_good..target` to get the commit list and MR titles, scan the interval diff to extract changed symbols, cross-compare with the call points of that repo's API in `mindspeed_llm` (import/patch registration of `mindspeed.core`, `fsdpturbo`, `megatron`), and produce a "suspect commit × failed case" association matrix. **This set of commits is the only variable between today's failure and yesterday's full green.**

### 7.1 BISECT——only when a single repo attribution is clear and delta > 10

In the revalidation workspace, run `git bisect run` with the failed case revalidation script as the criterion (only run the `-k` single case, each round controlled within 10 minutes), binary-search to locate the breaking commit, and feed the result directly into 8.

### 8 DIAG——LLM diagnosis

Input: the delta diff of 7 (or bisect result) + the failed case log (the first real Python exception at the tail of `[PIPELINE_ST]<name>.log`, penetrating the `ChildFailedError` wrapper) + attribution prior. Core question: "It was fully green yesterday and failed today. The following is the commit diff that introduced the problem. Analyze how the change causes this case to fail, and give the fix repo and fix solution."

Fix ownership decision (the fix lands in the attribution repo):

- **MindSpeed regression** → fix MindSpeed first (raise a PR to Ascend/MindSpeed); when MindSpeed's behavior is uncontrollable and the community semantics are so, make it compatible on the LLM side in `mindspeed_llm/features_manager`
- **FSDPTurbo regression** → fix FSDPTurbo; when uncontrollable, be compatible on the LLM side + raise an upstream Issue
- **LLM's own regression** → fix `mindspeed_llm` directly, go through the LLM repo PR (must also pass the CI gate cases, see `tests/README.md` "features must go online together with guard cases")
- **Stale baseline (trend drift of metrics, not a code bug)** → use `transfer_logs_as_json` of `tests/test_tools/acquire_json.py` to re-record the baseline json, and raise a PR together with the margin description
- **CANN/driver/hardware problem** → NEEDS_HUMAN, skip

> Before diagnosis, read the trap list and case library: `references/operations.md` has a "Diagnosis traps" section; the case library is **local runtime data** (`state/nightly_case_library.jsonl`, not committed), and historical experience can be imported through `EXPERIENCE_DIR` of `deploy.sh`.

### 9 PATCH + revalidation

**Recurrence short-circuit for existing defects (judge before fixing)**: when the failure signature matches history, the attribution is unchanged, and the CI fork already has an open PR covering the root cause, do not rebuild the branch/do not revalidate/do not create a new PR — mark `recurrence_short_circuit: true` + `reuse_pr` in diag_report, and only append a "Recurred, waiting for merge" comment to the existing Issue (`create_issue_pr.py` only comments and does not push a PR based on this). Avoid repeatedly creating PRs nightly for the same unmerged fix; if the signature is new or the old PR has been merged/closed yet still fails, return to the full flow.

Fix loop (at most 3 rounds per failed case): generate a fix → `python -m py_compile` / AST verification → **revalidate only the failed case**:

```bash
bash tests/test_run.sh --pipeline-st -k <failed case keyword>   # ST case
bash tests/test_run.sh --pipeline-ut -f <failed case filename>   # UT case
```

Revalidation runs in the inspection workspace (four-repo environment assembled according to `repo_matrix.json` + shared `/data/ci`), equivalent to the PIPELINE environment. PASS → push + `create_issue_pr.py` idempotently creates the Issue/PR (CI fork loop: first synchronize the upstream base to the CI fork (such as Rostellaria/MindSpeed-LLM_ci), push the fix branch `ci_repair_<YYMMDD>` to the fork, and submit both Issue/PR to the fork; for PRs in the same repo, head=branch name; if ci_fork_url is not configured, use the fork→upstream main repo mode; Issue granularity=problem level, only one Issue is created across days for the same root cause); if still failing after 3 rounds → NEEDS_HUMAN. For multiple rounds of fixes, use `git commit --amend` to ensure a single clean commit, and push all at once after everything passes.

### 10 REPORT / 11 CI_REPORT

Synthesize the day's PIPELINE results + snapshot + attribution + fix status into `final_report.json`; if all green, advance each repo's last_good. `push_sync_ci_results.py` pushes the Markdown summary + `DIAGNOSIS_AND_FIX.md` + case library to the inspection report repo `sync_build_results/YYYY-MM/MM-DD/` (credentials read from `scripts/.push_config.json`).

## Key Design

- **Consumption-style inspection**: do not rebuild the execution layer. The existing PIPELINE is already "daily rolling upstream + full cases + baseline comparison"; inspection only adds what it lacks (commit recording, attribution, diagnosis and fix, closed loop), saving half the card hours of the 60+ cases that take hours
- **Compress degrees of freedom: compress the search space with per-repo delta** — what LLM diagnoses is not "three-repo full code + 60 case logs", but "the commit diff of the attribution repo within 24h + a single case log"
- **Determinism first**: the attribution tree first intercepts three types of "false regressions" (environment/data/stale baseline), avoiding burning LLM output into NEEDS_HUMAN noise
- **Baseline dual semantics**: the five-metric comparison is both a failure signal (real drift must be caught) and needs a maintenance refresh process (performance trend drift is a source of false failures unique to LLM; margin: loss rel 0.02 / grad_norm 0.1 / throughput 0.05 / time 0.05 / memory 0.1)
- **Two-way flywheel**: success→last_good advances→smaller delta; failure→attribution+diagnosis+fix stored in the library→similar failures hit instantly

## Evals

| ID | Name | Threshold | Axis |
|----|------|------|-----|
| N001 | nightly_run_success_rate | 0.95 | correct or not |
| N002 | pipeline_completion_rate | 0.95 | correct or not |
| N003 | test_pass_rate | 0.90 (aligned with the repository gate requirements) | correct or not |
| N004 | no_false_pass | true | correct or not |
| N005 | attribution_latency | 600s (consumption-style inspection, only postprocessing+attribution time) | cost or not |
| N006 | diagnosis_accuracy | 0.70 | cost or not |

Threshold configuration → `scripts/nightly_eval_set.json`.

## Scheduling

- **Cron automation** (**daily at 06:00** starts and polls for the tar.gz completion signal; inspection starts when the PIPELINE completes, also covering late returns; `llm_nightly_orchestrator.sh`, flock prevents re-entry):
  0. Step 0 revalidation artifact cleanup: automatically delete `output/` training artifacts in the workspace with mtime > 5 days (checkpoints/HF exports, a single round can reach tens of GB; do not touch source/state/evidence)
  1. Poll and wait for the PIPELINE completion signal (`/home/pipeline_log/<date>/*.tar.gz` appears, give up after 6h timeout and alert)
  2. Step1 deterministic postprocessing `nightly_postprocess.py` (exit 0=all green / 2=environment SKIP / 1=diagnosis needed; failures land in the case library + recurrence matching)
  3. Step2 only when exit 1: first wait for NPU idle (npu-smi AICore<10%, dial before burning cards for revalidation; timeout → NEEDS_HUMAN and keep the prompt) → `fetch_mrs.py` delta scan → agent reads `state/diag_prompt.txt` for diagnosis and fix
  4. Step 2.5 idempotent Issue/PR (`create_issue_pr.py`, run formally after dry-run pre-check, route to multiple repos by fix_repo; when diag_report marks `recurrence_short_circuit=true`, only append a comment to the existing Issue, no branch push and no new PR)
  5. Step3 report push (`push_sync_ci_results.py`) + flywheel
- **Manual**: `/llm-nightly` (agent-driven full flow, including diagnosis and fix); rerun a single day with `nightly_postprocess.py --date <date> --no-wait`; use `DRY_RUN=1` to skip NPU waiting for debugging

## Files

```text
.agent/skills/llm-nightly-sync/
├── SKILL.md                        ← this document (overall solution outline)
├── scripts/
│   ├── deploy.sh                   ← one-click deployment (default root /home/llm_nightly; container name/conda env name/
│   │                                  conda root/deployment root all configurable; idempotent, rerun after container rebuild fixes it)
│   ├── repo_matrix.json            ← four-repo configuration (the only authority: url/ref/rolling or not)
│   ├── nightly_eval_set.json       ← Evals threshold configuration
│   ├── nightly_postprocess.py      ← core of 5/6/10: wait for completion signal/snapshot/attribution/report+case library persistence
│   ├── fetch_mrs.py                ← 7 per-repo delta scan + cross-comparison of LLM call points
│   ├── llm_nightly_orchestrator.sh ← Cron orchestration entry (flock prevents re-entry + NPU wait + Step1/2/2.5/3, sources .cc_env)
│   ├── gen_cc_env.sh               ← interactively generate .cc_env (agent environment, default GLM, 600)
│   ├── .cc_env.example             ← agent environment template (GLM default / DeepSeek alternative switchable + PATH completion)
│   ├── create_issue_pr.py          ← Step 2.5 idempotent Issue/PR (multi-repo routing + ensure_pushed)
│   ├── push_sync_ci_results.py     ← 11 report synthesis+push (local by default, pushed only when ci_repo.enabled)
│   └── .push_config.example.json   ← credentials/CLA identity/report repo configuration template
├── references/
│   └── operations.md               ← manual execution/revalidation/CLA commit/refresh baseline/Issue-PR flow
└── state/                          ← local runtime data (not committed: last_good/case library/each report;
                                       historical experience can be imported via EXPERIENCE_DIR of deploy.sh)
```

## references index

| File | Content | When to read |
|---|---|---|
| `scripts/repo_matrix.json` | Four-repo configuration (the only authority) | at startup |
| `references/operations.md` | Manual execution/revalidation/refresh baseline/Issue-PR commands | in step 9 and the manual execution phase |
| `tests/README.md` (in the repo) | Case contribution specification/resource registration/gate requirements | before writing a fix PR |
| `docs/zh/pytorch/training/install_guide.md` (in the repo) | Environment installation guidance | when assembling the revalidation workspace |
