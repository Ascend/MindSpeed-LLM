# llm-nightly-sync Operations Manual

> Complete bash commands for each stage. For environment assembly, refer to `docs/zh/pytorch/training/install_guide.md` in the repo (Method 3: unified Submodule installation is closest to the inspection workspace scenario).

## 0. First Deployment (Recommended: one-click deployment)

```bash
# Interactive (will prompt to fill in the GLM API Key, etc.):
bash scripts/deploy.sh

# Non-interactive (CI/redeployment/repair after container rebuild):
GLM_API_KEY=<key> bash scripts/deploy.sh                # deploy but not connect to cron
GLM_API_KEY=<key> INSTALL_CRON=1 bash scripts/deploy.sh # deploy and connect to cron (0 6 * * *)
```

deploy.sh is an **interactive wizard** (①container name/②conda env/③conda root/④deployment root/⑤PIPELINE log directory/⑥historical experience import/⑦GLM key/⑧gitcode credentials/⑨cron time/⑩whether to connect to cron): it shows the default value for each item, and **pressing Enter directly adopts it**; pre-exporting an environment variable with the same name skips the corresponding prompt (CI form). It completes: environment validation (container/conda/PIPELINE directory)→historical experience import (optional, EXPERIENCE_DIR=old state directory or interactive input; case library + last_good, jsonl deduplication and merge, stored only locally not on the repo)→implement the agreed root `/home/llm_nightly` in the container (the actual directory is automatically soft-linked and adapted)→three-repo clone in the workspace→`.cc_env` generation (when ⑧ fills in the token, .push_config.json is also generated, 600)→install claude code in the container→smoke validation→(optional) connect to `/etc/cron.d/llm-nightly-sync`. **Idempotent**, rerunning after a container rebuild completes the repair. Overridable parameters: DEPLOY_ROOT/DOCKER/CONDA_ENV/CONDA_HOME/PIPELINE_LOG_BASE/CRON_SCHEDULE/INSTALL_CRON/EXPERIENCE_DIR/GLM_API_KEY/SKIP_PUSHCONF.

The following step-by-step instructions are only a reference for troubleshooting/special environments:

```bash
# 1) Deployment root directory: this skill uniformly uses /home/llm_nightly as the deployment root (same below); this root must be
#    visible to the llm_ci_q4 container (host -v mount); when the actual mount point differs, use environment variables
#    (REVERIFY_WS/PIPELINE_LOG_BASE, etc.) or equivalent paths as a substitute, without affecting the skill itself.
#    The skill is in place with the repo: /home/llm_nightly/MindSpeed-LLM/.agent/skills/llm-nightly-sync/
#    Deployment on another machine: git clone <your fork>/MindSpeed-LLM.git /home/llm_nightly/MindSpeed-LLM

# 2) Assemble the revalidation workspace (fetch_mrs delta scan + 9 PATCH revalidation; must be inside the deployment root visible to the container)
mkdir -p /home/llm_nightly/workspace && cd /home/llm_nightly/workspace
git clone https://gitcode.com/ascend/MindSpeed.git
git clone https://gitcode.com/Ascend/FSDPTurbo.git
git clone https://gitcode.com/ascend/MindSpeed-LLM.git
# megatron_lm is pinned (does not participate in daily delta); clone and checkout core_v0.12.1 when revalidation needs it

# 3) Installation (conda env consistent with the pipeline environment)
pip3 install -r MindSpeed/requirements.txt && pip3 install -e MindSpeed
pip3 install -e FSDPTurbo
ln -s Megatron-LM/megatron MindSpeed-LLM/megatron
pip3 install -r MindSpeed-LLM/requirements.txt

# 4) Agent runtime environment (for Step 2 diagnosis)
#    First-time Claude Code installation (full-chain domestic mirror): bash setup-cc-ds.sh
#    (its DeepSeek variable section is unrelated to inspection; the key can be entered arbitrarily; the inspection API endpoint follows .cc_env)
#    ⚠️ cron is a non-interactive shell and does not load ~/.bashrc; you must separately generate a cron-safe env file
#    (explicitly sourced by the orchestrator at startup, PATH completed as well; default GLM Coding Plan):
bash scripts/gen_cc_env.sh     # interactively enter the Zhipu GLM Coding Plan API Key to generate scripts/.cc_env (600)
#    Non-interactive (batch deployment/CI): GLM_API_KEY=<key> bash scripts/gen_cc_env.sh
#    (the key still needs to be created once manually on the Zhipu platform; this step only avoids interactive input)
#    Models: glm-5.3[1m] (primary) / glm-5.3-flash (subagent); to switch back to DeepSeek, see the .cc_env.example comments

# 5) Connect to cron (host root crontab; starting daily at 06:00, poll for the PIPELINE completion signal; inspection starts when complete)
#    Recommended: deploy.sh (⑩connect to cron) generates /etc/cron.d/llm-nightly-sync; the container name and conda
#    configuration are automatically passed through -e; manual example (container name defaults to llm_ci_q4, subject to deploy item ①):
# 0 6 * * * docker exec llm_ci_q4 bash /home/llm_nightly/MindSpeed-LLM/.agent/skills/llm-nightly-sync/scripts/llm_nightly_orchestrator.sh >> /home/llm_nightly/cron.log 2>&1

#### Execution environment: the same container and the same conda env as the PIPELINE (default llm_ci_q4 + llm_test, configurable)

Inspection runs directly in the same container and the same conda env as the PIPELINE: `/home/pipeline_log`, `/data/ci` are both inside this container; **the execution environment is the conda env in the container (default `/root/miniconda3/envs/llm_test`, where torch/torch_npu reside; required for revalidation to run test_run.sh)**; the skill and `.cc_env` are directly shared through the deployment root mount (`-v /home/llm_nightly:/home/llm_nightly` or an equivalent approach), and node v22.14.0 + claude code 2.1.247 (Huawei Cloud mirror + npmmirror) are installed in the container.
⚠️ cron is non-interactive and does not read .bashrc: neither conda init nor CANN set_env takes effect automatically; the orchestrator has built-in explicit loading (conda activate $CONDA_ENV + source CANN/NNAL set_env.sh).
The container name/conda env name/conda root are configured through deploy wizard items ①②③ (environment variables DOCKER/CONDA_ENV/CONDA_HOME, passed from deployment time to runtime time through the cron line `docker exec -e`; the old name CONDA_ENV_NAME remains compatible); the Step2 smoke test of the same form has passed (source .cc_env + IS_SANDBOX=1).

```bash
# Host cron (recommended, automatically generated by deploy.sh ⑩; the container name/conda variables in the example below follow deploy items ①②③):
0 6 * * * docker exec -e CONDA_ENV=<conda env name> -e CONDA_HOME=<conda root> <container name> bash /home/llm_nightly/MindSpeed-LLM/.agent/skills/llm-nightly-sync/scripts/llm_nightly_orchestrator.sh >> /home/llm_nightly/cron.log 2>&1

# Manually rerun a certain day (inside the container; <container name> defaults to llm_ci_q4, consistent with deploy item ①):
docker exec <container name> bash -c 'bash /home/llm_nightly/MindSpeed-LLM/.agent/skills/llm-nightly-sync/scripts/llm_nightly_orchestrator.sh <YYYY-MM-DD>'
```

⚠️ After a container rebuild, node/claude under `/usr/local` do not persist (outside the deployment root mount area); after the rebuild, rerun the in-container installation section (Huawei Cloud node tar.xz + npmmirror to install claude-code, see the deployment record of this repo), or docker commit to solidify it into an image.

## 1. Manual trigger / rerun a historical date

```bash
# Wait for the night's PIPELINE to complete, then run fully automatically (cron path)
bash scripts/llm_nightly_orchestrator.sh

# Rerun a day's postprocessing (no wait; artifacts already exist)
python3 scripts/nightly_postprocess.py --date 2026-08-24 --no-wait

# Specify a non-default path
python3 scripts/nightly_postprocess.py --date 2026-08-24 \
    --pipeline-log-base /home/pipeline_log --state-dir ./state --no-wait
```

Exit codes: `0` all green (last_good has advanced) / `1` diagnosis needed (including baseline drift and missing-data types; see the overall field breakdown of attribution_report.json) / `2` environment SKIP / `3` PIPELINE incomplete.

## 2. Revalidate the failed case (within the 9 PATCH loop)

```bash
cd /home/llm_nightly/workspace/MindSpeed-LLM
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source "$CONDA_HOME/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV"   # conda root/env name default /root/miniconda3/llm_test (where torch/torch_npu reside), subject to deploy items ②③

# Rerun only the failed ST case (test_run.sh native -k/-f filtering)
bash tests/test_run.sh --pipeline-st -k pretrain_qwen3_8b_general_cp_ring

# Rerun only the failed UT case
bash tests/test_run.sh --pipeline-ut -f test_checkpoint.py
```

Note: before revalidation, confirm that the checkout of each repo in the workspace matches the day's snapshot (the commits of `state/env_report.json`); use `git commit --amend` for fix commits to keep a single commit, and push only after validation passes.

**Revalidation training artifact cleanup rule**: revalidation drops `output/checkpoints/*.distcp` and HF exports `*.safetensors` at the root of each repo (including nested clones); a single round can reach tens of GB and, due to directory nesting, is often stored twice. The orchestrator Step 0 automatically cleans up `output/` directories with **mtime > 5 days** every night (only deletes the output at the repo root/nested repo root one level, without touching .git/source/state/evidence; `DRY_RUN=1` only reports and does not delete); after manual revalidation you can also directly `rm -rf <repo>/output/`; the validation conclusion follows the logs and baseline comparison, and does not depend on checkpoint files.

**⚠️ CLA identity hard requirement** (the author and committer of the commit must both use the CLA-signed identity, otherwise the PR CLA check fails. The signed identity = the real email bound to the GitCode account; when author_email fills in a self-created noreply email (such as user@noreply.gitcode.com), the platform cannot associate the account (the commit shows gitcode_user=None), and the CLA will definitely fail):

```bash
# Commit reading repos.<fix_repo>.author_name/author_email from .push_config.json
A_NAME=<CLA-signed-name>; A_MAIL=<CLA-signed-email>
git -c user.name="$A_NAME" -c user.email="$A_MAIL" commit --amend --no-edit
# push is automatically completed by ensure_pushed of create_issue_pr.py; the agent does not push manually
```

## 3. Manually run the delta scan (7 FETCH_MRS)

```bash
python3 scripts/fetch_mrs.py --state-dir ./state --workspace /home/llm_nightly/workspace
# Artifact diff_report.json: per-repo commit list + changed symbols + cross hits with the LLM import surface (severity high/medium)
```

## 4. Refresh the baseline (BASELINE_DRIFT handling flow)

```bash
# 1) Re-extract metrics with the day's logs (tests/test_tools/acquire_json.py)
cd /home/llm_nightly/workspace/MindSpeed-LLM
python3 -c "from tests.test_tools.acquire_json import transfer_logs_as_json; \
transfer_logs_as_json('/home/pipeline_log/<date>/[PIPELINE_ST]<name>.log', '/tmp/<name>.json')"

# 2) Manually confirm the drift is reasonable (performance trend/precision margin), then replace the baseline json
cp /tmp/<name>.json tests/pipeline/st/baseline/<name>.json   # or tests/st/baseline_results/

# 3) Raise a PR together with the description (state the margin and the drift cause; do not mix in code changes)
```

## 5. Diagnosis traps quick reference (must read before DIAG)

1. **Read the attribution prior first, then read the diff** — the suspects of attribution_report.json are already sorted by case features; do not scan everything from the beginning
2. **Penetrate ChildFailedError** — a torchrun wrapper error is common at the log tail; the real exception is in the traceback above it
3. **Zero-delta failures should first suspect environment/data/baseline**; do not assume "hidden breakage"
4. **The fix lands in the attribution repo**: MindSpeed/FSDPTurbo regressions are fixed upstream and raise a PR; when uncontrollable, be compatible on the LLM side + raise an upstream Issue; LLM's own regressions are fixed in this repo, and **features must go online together with guard cases** (tests/README.md gate requirement)
5. **margin semantics**: loss rel 0.02 / grad_norm 0.1 / throughput 0.05 / time 0.05 / memory 0.1 (tests/test_tools/test_ci_st.py); a slight line crossing without a crash → baseline flow, not a code bug
6. **Recurrence prevention and short-circuit**: for a similar failure, first check `state/nightly_case_library.jsonl` (postprocess has automatically matched similar_case), the signatures of historical `evidence_*_ORIGINAL.log` and git reflog (whether yesterday's fix was overwritten). **All must be satisfied**: a) the day's failure signature is identical to the historical one, signature by signature; b) the attribution conclusion is unchanged (the same breaking commit or the same existing defect, and the day's delta has no new suspect changes); c) the CI fork has an open PR covering the root cause — determine **recurrence of an old problem**, take the short circuit: do not rebuild the fix branch, do not revalidate, do not create a new PR; write `recurrence_short_circuit: true` and `reuse_pr` in diag_report.json, and only append a comment to the existing Issue "`<date>` recurred, the signature is consistent with history, the fix is already in PR !`<N>`, waiting for the merge to close the loop"; DIAGNOSIS_AND_FIX.md still records the recurrence fact as usual and points to the old PR. If any condition is not satisfied (new signature / the PR has been merged or closed but the case still fails = the fix is ineffective / no open PR) → go through the full fix flow

## 6. Issue/PR and report push

```bash
# Step 2.5 idempotently create the Issue/PR (the orchestrator calls it automatically; manual rerun:)
#   Prerequisites: state/diag_report.json (agent diagnosis output, including fix_repo/root_cause)
#         state/fixed_tests.json —— the list of real problem case names confirmed fixed, such as ["pretrain_qwen3_8b_general_cp_ring"]
python3 scripts/create_issue_pr.py --date 2026-08-27 --state-dir ./state --dry-run   # pre-check first
python3 scripts/create_issue_pr.py --date 2026-08-27 --state-dir ./state             # formal run
# Issue granularity = (repo, problem level): only one is created across days for the same root cause, and daily comments are appended for the rest; PRs are checked and reused by fork branch
# Recurrence short-circuit of old problems: when diag_report.json contains recurrence_short_circuit=true, the script only appends a comment to the existing Issue
#   (the comment body contains reuse_pr), and does not push a branch or create a new PR —— avoiding repeatedly creating PRs nightly for the same unmerged fix

# 11 report push (the orchestrator calls it automatically; manual rerun:)
python3 scripts/push_sync_ci_results.py --date 2026-08-27 --state-dir ./state
# By default ci_repo.enabled=false, only local SYNC_SUMMARY_<date>.md; after setting it to true, push to sync_build_results/YYYY-MM/DD/
```

After the fix is complete, you must write `DIAGNOSIS_AND_FIX.md` (Chinese body; code/log excerpts keep the original text) into `state/`, and archive and push it with 11.
