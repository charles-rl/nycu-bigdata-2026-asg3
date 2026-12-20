# Feature → review-loop playbook

Task-agnostic playbook for running a review loop on a feature commit: when to fan out
read-only reviewer subagents, how to brief them, how to triage, fix, and close the loop.

Repo-specific hard rules, gates, and conventions live in AGENTS.md / the system prompt —
do NOT restate them here. Instead, **hand them to every subagent in its brief**: delegates
start cold and do not inherit the system prompt or AGENTS.md, so the hard rules only reach
them if the brief carries them.

Tooling: pi-subagents extension (`delegate` agent, read-only), model pinned per lane.

## Phase 1 — implement, gate, commit the feature

1. Follow the repo's conventions and run the repo's gates (whatever AGENTS.md mandates:
   tests, validators, schema checks) before committing.
2. Stage and CHECK the staged set: `git add <paths> && git diff --cached --name-only` —
   it must be exactly the intended files, nothing extra.
3. The commit message discloses every warning class the strict gates trip and why it is
   accepted.

## Phase 2 — fan out a review wave (one reviewer per seam)

Use pi-subagents. Reviewers are `agent: "delegate"` (read-only: read/search/list — no
shell, no git, no writes) with `model:` pinned per lane. Good default split — three
orthogonal seams, one lane each:

| Lane | Seam |
| --- | --- |
| code | logic bugs, API misuse, determinism, leakage |
| method | eval integrity: metric/fold semantics, threshold/CI semantics, optimism disclosure |
| repo | artifact hygiene, schema keys, commit contents, output contract |

Pin an explicit model per lane (e.g. a stronger model for the method seam, a cheaper one
for repo hygiene). The seam definitions above are the stable part; model choice is not.

Model availability: the lane models are already registered in pi's
`~/.pi/agent/models.json` (`strata/qwen3.8-flash-next-iq3_s`, `lab-vllm/qwen3.8-27b-128k`,
`strata-qwen4/qwen4-35b-a3b-gsq-q4_ks`) — pin them directly. `docs/temp/lab-llm.md`
(machine-local, gitignored runbook) is the runbook for the lab-shared Qwen3.8-27B vLLM
endpoint behind the `lab-vllm` provider; consult it if that endpoint is down or needs
(re)starting. It does not cover the strata models.

Brief requirements (delegates start cold and have no shell — everything must be verifiable
from files):
- Include the repo's hard rules and mandated gates (from AGENTS.md / system prompt) in
  every brief.
- State the commit under review, the repo path, the READ-ONLY boundary, and that all
  evidence is on disk (list the files: changed scripts, generated artifacts, tests,
  .gitignore, AGENTS.md).
- Ask for findings tagged BLOCKER/MAJOR/MINOR with file:line evidence + concrete fix, and
  explicitly: "do not pad; empty findings + a 'what I verified' paragraph is valid", end
  with verdict approve / approve-with-minors / request-changes.
- Give the reviewers the mandated facts (what the task/mandate required) so they flag
  consequences instead of relitigating the mandate.

## Subagent mechanics that bite (learned the hard way)

- `{workflow:"parallel", args:{tasks:[...]}}` items accept only `agent/task/cwd/model/label`
  — NO `output`. For per-lane output files, write a ```js script with `runs.all([{key,
  label, agent, model, task, output}])`, launch with `subagent({workflow:"<path>"})`.
- Raw scripts are statement bodies: no `export const meta`, no `phase()`; every `runs.all`
  item needs a stable `key`; validate first via `subagent({action:"validate",
  workflow:"<path>"})` — it returns per-field errors including unknown agents/models
  without launching anything.
- `runs.all` result items may not expose `status` as expected; a strict status guard can
  fail the workflow AFTER all children succeeded. Return the lane metadata and check the
  completion notification instead of throwing.
- Children write reports to a gitignored scratch path (absolute path); delete the scratch
  script afterwards, keep the reports.

## Phase 3 — triage findings before fixing

- Verify every finding against the frozen code before acting — reviewers can be wrong
  about contracts, and a brief that misstates a contract manufactures phantom findings.
- Task-mandated behavior wins even when suboptimal: if the mandate causes a defect,
  disclose it in the record `notes` instead of changing the mandated code.
- Fix real defects at the generator, never by hand-editing generated artifacts (records,
  metrics, submissions).

## Phase 4 — fix with a provenance-clean two-commit flow

If generated artifacts embed the generating commit's SHA (e.g. records carry
`git rev-parse HEAD` at generation time):
1. Commit A: script fixes only.
2. With a CLEAN tree at commit A, rerun the generators (`--overwrite`) — regenerated
   records then carry commit A's SHA, i.e. provenance points at the committed generating
   code. (Rerunning before committing the fix leaves records pointing at a stale/parent
   tree.)
3. Re-run all gates (numbers must be bit-identical; only notes/timestamps/runtime change),
   commit B: regenerated artifacts. Push both.

If a commit was already pushed, do NOT amend — add a follow-up commit.

## Phase 5 — re-verify and close the loop

- Next wave = a single lane (usually the method model) briefed with the numbered findings
  and instructed: "PASS/FAIL each with file:line; a finding counts as resolved only if
  the exact defect is gone, not reworded away; check for regressions" (headline numbers,
  key sets, warning counts unchanged).
- If a wave finds a residual, fix → rerun → push → verify with the cheap model. Close the
  loop when a wave returns **approve** with no open findings.
- Typical cost: 3 lanes + 1–2 narrow lanes; each lane ~2–10 min, fully parallel for wave 1.