# Feature → review-loop playbook

Applies to: any feature commit in this repo (scripts under `scripts/`, records under `runs/*/metrics.json`)
Proven on: step-2 baselines (`03a0cbb` → `4c557b5`/`662c0be` → `690b076`/`11a9d70`, 2026-12-19)
Tooling: pi-subagents extension (`delegate` agent, read-only), lab models via `strata*`/`lab-vllm` providers

## Hard rules (from AGENTS.md, non-negotiable)

- `./data` is read-only; never add external datasets.
- All experiment outputs go to `runs/<run_id>/`; only `runs/**/metrics.json` is git-tracked
  (`.gitignore`: `runs/**` + `!runs/**/metrics.json`). Never commit raw CSVs, submissions,
  summaries, plots, or anything else from `runs/`.
- Every metric in any report comes from `runs/*/metrics.json`, never from memory or logs.
- Evaluation only through `src/metrics_qwk.py` (frozen, mode 0444) and frozen folds
  (`scripts/freeze_folds.load_frozen_folds()` + `fold_column_aligned_to_train()`).
- Gates before any push: `validate_submission.py --submission <sub> --train data/train.csv`,
  `.venv/bin/python src/run_schema.py` (non-strict: every record valid; `--strict` exits 1 on
  ANY warning — that is by design, the accepted advisory set must be listed in the commit msg).

## Phase 1 — implement, gate, push the feature commit

1. Write scripts following the import-by-path convention (`load_sibling_module` for `scripts/`,
   `load_src_module` for `src/`, and for repo-root files like `validate_submission.py` load by
   `BASE_DIR / "<name>.py"` — it is NOT in `scripts/`).
2. Every script that preflight-verifies (`verify_data.verify`) must write only under `runs/`.
   Write `metrics.json` via `run_schema.write_metrics(..., overwrite=args.overwrite)`; note
   `run_schema` errors if any `runs/*` dir lacks `metrics.json`, so non-model dirs (e.g. EDA)
   need an honest, clearly labeled sanity record instead of being skipped.
3. Run the gates (pytest, run_schema both modes, validate_submission), then stage and CHECK
   the staged set: `git add <paths> && git diff --cached --name-only` — it must be exactly the
   scripts + `runs/*/metrics.json`. Commit message must disclose every warning class that
   `--strict` trips and why it is accepted.

## Phase 2 — fan out a review wave (one reviewer per seam)

Use pi-subagents. Reviewers are `agent: "delegate"` (read-only: read/search/list — no shell,
no git, no writes) with `model:` pinned per lane. Good split (three orthogonal seams, one lane each):

| Lane | Model example | Seam |
| --- | --- | --- |
| code | `lab-vllm/qwen3.8-27b-128k` | logic bugs, API misuse, determinism, leakage |
| method | `strata-qwen4/qwen4-35b-a3b-gsq-q4_ks` | eval integrity: frozen folds/metric, threshold/CI semantics, optimism disclosure |
| repo | `strata/qwen3.8-flash-next-iq3_s` | artifact hygiene, schema keys, commit contents, submission contract |

Brief requirements (delegates start cold and have no shell — everything must be verifiable
from files):
- State the commit under review, repo path, READ-ONLY boundary, and that all evidence is on disk
  (list the files: scripts, metrics, src, tests, .gitignore, AGENTS.md).
- Ask for findings tagged BLOCKER/MAJOR/MINOR with file:line evidence + concrete fix, and
  explicitly: "do not pad; empty findings + a 'what I verified' paragraph is valid", end with
  verdict approve / approve-with-minors / request-changes.
- Give the reviewers the mandated facts (e.g. task mandated the `np.rint` helper) so they
  flag consequences instead of relitigating the mandate.

Mechanics that bite (learned the hard way):
- `{workflow:"parallel", args:{tasks:[...]}}` items accept only `agent/task/cwd/model/label` —
  NO `output`. For per-lane output files, write a ```js script with `runs.all([{key,label,
  agent,model,task,output}])`, launch with `subagent({workflow:"<path>"})`.
- Raw scripts are statement bodies: no `export const meta`, no `phase()`; every `runs.all`
  item needs a stable `key`; validate first via `subagent({action:"validate", workflow:"<path>"})`
  — it returns per-field errors including unknown agents/models without launching anything.
- `runs.all` result items may not expose `status` as expected; a strict status guard can fail
  the workflow AFTER all children succeeded. Return the lane metadata and check the
  completion notification instead of throwing.
- Children write reports to gitignored `outputs/drafts/review-<lane>.md` (absolute path);
  delete the scratch script afterwards, keep the reports.

## Phase 3 — triage findings before fixing

- Verify every finding against the frozen code before acting — reviewers can be wrong about
  contracts (e.g. a prompt said submission ids align with train.csv; `validate_submission.py`
  actually checks test.csv/sample_submission.csv, and the code was right).
- Task-mandated behavior wins even when suboptimal: if the mandate causes a defect (e.g. the
  mandated `np.rint` helper diverges from scored `searchsorted` cutoffs at exact 4.5/6.5),
  disclose it in the record `notes` instead of changing the mandated code.
- Fix real defects at the generator, never by hand-editing `runs/*/metrics.json`.

## Phase 4 — fix with a provenance-clean two-commit flow

`_git_commit` in the records is `git rev-parse HEAD` at generation time, so:
1. Commit A: script fixes only.
2. With a CLEAN tree at commit A, rerun the generators (`--overwrite`) — regenerated records
   then carry commit A's SHA, i.e. provenance points at the committed generating code.
   (Rerunning before committing the fix leaves records pointing at a stale/parent tree —
   that was a wave-1 finding itself.)
3. Re-run all gates (numbers must be bit-identical; only notes/timestamps/runtime change),
   commit B: regenerated `runs/*/metrics.json`. Push both.
If a commit was already pushed, do NOT amend — add a follow-up commit.

## Phase 5 — re-verify and close the loop

- Next wave = a single lane (usually the methodology model) briefed with the numbered findings
  and instructed: "PASS/FAIL each with file:line; a finding counts as resolved only if the
  exact defect is gone, not reworded away; check for regressions" (headline numbers, key sets,
  warning counts unchanged).
- If a wave finds a residual (our wave 2 found the disclosure reached 4/6 records because the
  note string was injected only in the main loop), fix → rerun → push → verify with the cheap
  model (wave 3). Close the loop when a wave returns **approve** with no open findings.
- Typical cost: 3 lanes + 1–2 narrow lanes; each lane ~2–10 min, fully parallel for wave 1.

## Gotchas this repo's step-2 review surfaced (check for these in future reviews)

- `paired_bootstrap_qwk_difference` (frozen) resamples ROWS, not fold blocks, and its CI is on
  the paired DIFFERENCE — describe it that way in notes; with a constant dummy baseline the CI
  numerically equals the model-only CI.
- `np.rint` (banker's rounding) vs `searchsorted(side="right")` midpoint cutoffs disagree only at
  exact 4.5/6.5; HGB leaf means can be exact halves, so it is reachable in principle.
- Any Nelder-Mead / threshold search fit ON the OOF predictions is optimistically biased
  (0.3313 → 0.4107 for us); label the run_id, put the bias in notes, never quote it as held-out;
  a usable version needs cross-fitted cutoffs.
- Degraded/failure branches in report renderers must be tested by reading: a success-only key
  (`summary['sanity_oof_qwk']`) in `render_markdown` defeats the try/except that guards it.
- Generated submissions should self-gate: call `validate_submission.main([...])` after writing
  and fail the run on non-zero exit.
- Reviewer tooling: `delegate` children are read-only and cannot run pytest/validators — make
  briefs verifiable from file contents, and run the dynamic gates yourself separately.
