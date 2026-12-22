# nycu-bigdata-2026-asg3 — Ordinal Wine-Quality Regression (QWK)

NYCU Big Data 2026 · Assignment 3 · Team **314540049**

> **Agent orientation:** this repository is a **locked final release**. Read this
> file fully before doing anything. `main` is the release branch; the only other
> branch (`gating-network`) is an **archived, rejected experiment branch that must
> never be merged** (§5). All model numbers live in `runs/*/metrics.json` and are
> the only quotable provenance (§7, §10).

---

## 1. Project overview

Task: predict integer wine-**quality** labels (3–8) for 10,000 test rows from 11
physicochemical features, scored with **Quadratic Weighted Kappa (QWK)**.

- **Locked final model** (`runs/step5_final_lgbm_nm/`): LightGBM regressor on the
  raw 11 features, seed 42, honest nested-OOF Nelder-Mead cutoffs on the frozen
  5-fold stratified split. Nested OOF QWK **0.396371**
  (per-fold: 0.394229 / 0.394356 / 0.404961 / 0.408761 / 0.379791).
- **Best LB-push candidate** (`runs/lb_push_best/`): tuned LGBM CORAL
  expected-grade regressor, quantile-initialised NM cutoffs (`tail_restricted=False`).
  Nested OOF QWK **0.418133**. Carries a **selection-optimism caveat**: HPO, family,
  cutoff-regime and blend selection all read the same frozen-fold OOF, so the
  bootstrap CIs cover sampling noise only, not search multiplicity.
- Assignment-reference Kaggle leaderboard baselines (TEST-set scores, cross-set —
  not directly comparable to our OOF numbers): **0.2895 / 0.3872 / 0.4364**
  (recorded in `scripts/run_step3_winner_baseline.py`).

Pipeline history: step2 baselines → step3 winner baseline (XGB + nested NM cutoffs)
→ step4 ablations (family/cutoff/blend) → **step5 lock** → step6 explainability →
LB-push Part A (diag/HPO/cutoffs/blend/best) → LB-push Part B (figures) →
gating-network experiment (**rejected**, archived).

## 2. Hard constraints (assignment contract)

| Constraint | Value |
| --- | --- |
| Train / test size | **15,000** train rows / **10,000** test rows (test ids 15000–24999) |
| Target | `quality`, integer labels in **{3, 4, 5, 6, 7, 8}** |
| Train label census | {3: 87, 4: 459, 5: 6307, 6: 6059, 7: 1884, 8: 204} (from `runs/step5_final_lgbm_nm/metrics.json`) |
| Features | raw 11: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol |
| Metric | QWK via `src/metrics_qwk.py` (`evaluate_out_of_fold`, `paired_bootstrap_qwk_difference`, `validate_integer_labels`) — never hand-rolled |
| CV split | **Frozen** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `quality` → `splits/train_folds.csv` (`id,quality,fold`; 3000 rows/fold). **Verify only — never regenerate** (§3.3) |
| Split SHA-256 | `08a2a86d7d87fd16d0c20995739a8a57e5c26cbca97e0223131091bc64a0319c` |
| External data | **None.** `./data` is read-only and locked to the 3 assignment CSVs |
| Team | 314540049 |
| Submission format | `id,quality` header, int64 `quality`, row order identical to `data/sample_submission.csv` |
| GPU policy | **GPU 2 only** (§4.2) |
| Assignment brief | `docs/temp/BigData_Assignment 3.pdf` (local, gitignored) |

## 3. Data setup (MANUAL — Kaggle upload required)

### 3.1 Raw data is gitignored

`data/` is in `.gitignore` (`.gitignore:2`). **The raw Kaggle CSVs are NOT in git.**
Before reproducing any training or validation run, a human must download the
assignment dataset from the Kaggle competition linked in the assignment brief and
place the files manually:

```text
data/train.csv              # 15,001 lines (header + 15,000 rows)
data/test.csv               # 10,001 lines (header + 10,000 rows)
data/sample_submission.csv  # 10,001 lines; columns exactly id,quality; ids 15000..24999
```

Expected SHA-256 (also the values printed by the preflight; see
`docs/data-integrity.md`):

```text
dea87d5921049e0e0e8f1369eaaa28dbfae1022f399aad1f2d010937e9721797  ./data/sample_submission.csv
182a2047ead87dfb46da98084ee621318eba3b1fa1c20e63d778fa66185a1cf8  ./data/test.csv
758dbf17caa8db4ef2e58f51900375d4f39f58377e9f9da06457995af7f7fb57  ./data/train.csv
```

### 3.2 Integrity lock and manifests

`./data` is locked read-only (`chmod 555` dir / `0444` files) and pinned by an
**external** manifest directory `~/.asg3_manifests/` (outside the repo, mode
`0555`, files `0444`): `data.sha256`, `data.dirinfo` (dev+inode dir identity),
`INDEX.sha256` (manifest tamper detection), `frozen_split.sha256` +
`frozen_split.geninfo` (frozen CV split), `frozen_eval.sha256`. Full write-up:
`docs/data-integrity.md`.

Preflight (strictly read-only; never repairs or synthesizes data):

```bash
.venv/bin/python scripts/verify_data.py        # exit 0 pass / 1 integrity mismatch / 2 setup error
sha256sum -c ~/.asg3_manifests/data.sha256     # independent check
```

If `~/.asg3_manifests` is absent (e.g., a fresh clone on another machine),
`verify_data.py` exits **2** — that is a setup error, not a licence to generate
substitute data. Re-locking is a deliberate, documented window
(`docs/data-integrity.md` §2; `scripts/verify_data.py --allow-writable-data`).

### 3.3 Frozen CV split

`splits/train_folds.csv` **is tracked in git** (read-only, `0444`) and produced
exactly once by `scripts/freeze_folds.py`
(`StratifiedKFold(5, shuffle=True, random_state=42)` on `y=quality`; `id` fixes
row order only). Row order is identical to `data/train.csv`. Verify, never
regenerate:

```bash
.venv/bin/python scripts/freeze_folds.py --check   # read-only verification
sha256sum -c ~/.asg3_manifests/frozen_split.sha256
```

## 4. Environment setup

### 4.1 Python / uv

- **uv**-managed project, `requires-python >= 3.12` (reference venv here:
  `.venv` = Python 3.12.3). Pinned deps (`pyproject.toml`, mirror:
  `requirements.txt`, lockfile: `uv.lock`): `catboost>=1.2.10`,
  `lightgbm>=4.7.0`, `numpy==2.5.5`, `pandas==3.1.2`, `pytest==9.2.0`,
  `scikit-learn==1.10.0`, `scipy==1.18.1`, `xgboost>=3.4.1`.

```bash
uv sync                      # creates .venv from uv.lock  (or: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt)
.venv/bin/python -m pytest tests/ -q   # contract tests (data/submission + run schema)
```

### 4.2 GPU policy: GPU 2 only

All GPU/CUDA execution in this repo is restricted to **GPU 2**. Prefix any
command that could touch a GPU with:

```bash
export CUDA_VISIBLE_DEVICES=2 HIP_VISIBLE_DEVICES=2 ROCR_VISIBLE_DEVICES=2
```

(`CUDA_VISIBLE_DEVICES` for NVIDIA, `HIP_VISIBLE_DEVICES` for ROCm,
`ROCR_VISIBLE_DEVICES` as belt-and-braces.) The locked final model itself is
CPU LightGBM (`n_jobs=1`, `deterministic=True`), but the policy applies to every
CUDA execution here — training, HPO, or diagnostics.

## 5. Branch map and no-merge policy

| Branch | Head | Role |
| --- | --- | --- |
| `main` | `d08c9ff` (tracks `origin/main`) | **Locked release branch.** Frozen assets, all pipeline scripts, every `runs/*/metrics.json` provenance record, this README. |
| `gating-network` | `a85f777` (tracks `origin/gating-network`, pushed 2026-12-22) | **Archived / REJECTED experiment branch. Never merge into `main`.** |

`gating-network` outcome (provenance only):

- `gating_exp_*` (gated OOF/Bayes candidates): **REJECTED** at the acceptance
  gate — nested OOF QWK 0.371233 (nm) / 0.311609 (bayes) vs incumbent 0.418133,
  bootstrap CIs entirely negative. Records: `runs/gating_exp_{oof,nm,bayes,best,diag}/metrics.json`
  (tracked **on that branch only**).
- Tail EDA (`quality <= 4` separability): verdict **STOP** — best OOF ROC-AUC
  0.5229 < 0.62 bar, PR-AUC 1.08× < 2× bar; tail-branch modeling CLOSED.
  Artifacts `runs/gating_tail_eda/{report.md,summary.json,fig1–5.png,console.log}`
  and `runs/gating_ledger.tsv` are **untracked local files** (gitignored) — they
  exist only in the original working tree, not in any branch.
- Branch-only scripts: `scripts/run_gating_experiment.py`, `scripts/run_tail_eda.py`.

**Policy:** experiment work happens on its own branch and is archived, not
merged. `main` receives only locked-release commits.

## 6. Repo layout and script map

```text
AGENTS.md                     repo hard rules (read first)
README.md                     this file
validate_submission.py        submission gate — mandatory before ANY Kaggle upload (read-only)
src/metrics_qwk.py            frozen QWK metric module
src/run_schema.py             runs/<run_id>/metrics.json schema + writer + validator (--strict)
scripts/verify_data.py        read-only ./data preflight vs ~/.asg3_manifests
scripts/freeze_folds.py       frozen CV split: freeze once / --check verify
scripts/eda_preliminary.py    preliminary EDA (runs/step2_eda)
scripts/run_step2_baselines.py    step-2 baselines (dummy mean/median, ridge, HGB variants)
scripts/run_step3_winner_baseline.py  step-3 winner baseline (XGB + nested NM cutoffs)
scripts/run_step4_ablations.py      step-4 ablations (families, cutoff regimes, blends)
scripts/run_step5_lock.py          step-5 LOCK: reproduce step4_lgbm_nm → runs/step5_final_lgbm_nm/
scripts/run_step6_explainability.py step-6 explainability → runs/step6_explainability/
scripts/run_lb_push_a.py           LB-push Part A heavy compute (diag,hpo,cutoffs,blend,best)
scripts/run_lb_push_b.py           LB-push Part B visual diagnostics → runs/lb_push_b_figs/
splits/train_folds.csv        frozen fold assignment (tracked, 0444)
tests/                        contract tests
data/                         GITIGNORED — manual Kaggle placement (§3)
runs/                         GITIGNORED except runs/*/metrics.json (the provenance record)
outputs/, docs/temp/          GITIGNORED — literature notes / review drafts / brief PDF
```

All runner scripts: preflight `verify_data` + `freeze_folds` first, then fail
fast (FATAL, exit 1) on any contract violation **before** writing artifacts.
Outputs go only to `runs/<run_id>/`; `./data` and `splits/` are never written.

## 7. Artifact map (`runs/`)

Tracked in git: every `runs/*/metrics.json`. Everything else under `runs/`
(submission CSVs, score tables, figures) is gitignored and regenerated by the
scripts, or (for `gating_tail_eda`) local-only.

| Run dir | What it is | Key numbers (read from `metrics.json`) |
| --- | --- | --- |
| `runs/step5_final_lgbm_nm/` | **Locked final model** + `submission.csv` | nested OOF QWK 0.396371; midpoint baseline 0.322286; full-OOF NM cutoffs [3.6116, 4.6965, 5.5987, 5.9779, 7.4818]; submission label census {5: 5431, 6: 2461, 7: 2108}; blend rejected (Δ +0.002007, CI95 [−0.003421, +0.007776]); runtime 40.9 s |
| `runs/lb_push_best/` | **Best LB-push candidate** + `submission.csv` (lgbm_coral, quantiles_nm, tail_restricted=False) | nested OOF QWK 0.418133; midpoint 0.312573; submission census {5: 5371, 6: 2420, 7: 1894, 8: 315}; bytes differ from step5 submission; selection-optimism caveat (§1) |
| `runs/lb_push_hpo/` | **Cached HPO provenance** | `hpo_trials.json` (seed 42; time-budgeted random search; families lgbm_reg, cat_reg, xgb_mc, lgbm_coral, xgb_coral), `scores/params.json` (selected hyperparameters), `scores/*.npy` (final per-family OOF score tables). `metrics.json` is the *selection-run* summary — its metrics are the selected family's, not an independent model |
| `runs/step6_explainability/` | Explainability for the locked model | `diagnostics.json`, `summary.md`, `case_studies.md`, `oof_confusion_matrix.png`, `feature_importance_and_pdp.png` (+ metrics.json) |
| `runs/lb_push_b_figs/` | Part B visual diagnostics (lb_push_best vs locked step5) | `leaderboard_delta_forest.png`, `confusion_matrix_delta.png`, `cutoff_shift_comparison.png`, `census_and_error_shares.png` (+ metrics.json) |
| `runs/gating_tail_eda/` | **Rejected branch** tail EDA (local-only, untracked) | `report.md`, `summary.json`, `fig1–5.png`, `console.log`; verdict STOP (§5) |
| `runs/step2_*`, `runs/step3_xgb_nm`, `runs/step4_*`, `runs/lb_push_{diag,lgbm_reg,cat_reg,xgb_mc,lgbm_coral,xgb_coral,cutoffs,blend_equal,blend_ridge,blend_slsqp_simplex}` | Earlier pipeline provenance records | metrics.json only |

Local-only residues of the rejected branch (untracked, gitignored, kept for
provenance — see §5 and §8.3): `runs/gating_ledger.tsv` (decision ledger),
`runs/gating_exp_oof/` (rejected experiment's `.npy` OOF/probability tables +
`console.log`; its tracked `metrics.json` records live on `gating-network`).

Known structural limitation (disclosed in the locked record): LightGBM
squared-error leaf values keep test scores inside the train-target hull, and the
fitted NM cutoffs fall strictly inside the label span, so the digitize mapping
structurally never emits labels 3, 4, or 8 on this test set.

## 8. Exact commands (repo root)

### 8.1 Preflight — always first

```bash
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/verify_data.py
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/freeze_folds.py --check
```

### 8.2 Final reproduction / lock

```bash
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/run_step5_lock.py
```

The script's **own lock check** refuses to touch existing
`runs/step5_final_lgbm_nm/metrics.json` / `runs/step5_final_blend/metrics.json`
records (exit 1, nothing written). That refusal is the intended protection of
validated artifacts. Regeneration requires the deliberate
`--overwrite` flag, which rewrites provenance fields (git_commit, timestamp) and
should only be used when intentionally re-locking.

### 8.3 Submission + schema gates (mandatory before any Kaggle upload)

```bash
CUDA_VISIBLE_DEVICES=2 .venv/bin/python validate_submission.py --submission runs/lb_push_best/submission.csv --train data/train.csv
CUDA_VISIBLE_DEVICES=2 .venv/bin/python validate_submission.py --submission runs/step5_final_lgbm_nm/submission.csv --train data/train.csv
CUDA_VISIBLE_DEVICES=2 .venv/bin/python src/run_schema.py --strict
```

`validate_submission.py` checks: CSV parse; exact column names/order vs
`sample_submission.csv`; row-count agreement; no NaN anywhere; no duplicate ids;
exact id alignment (values + order) vs both reference files; finite **integer**
`quality` in integer dtype (float `5.0` fails); label set read from `--train` at
runtime (never hardcoded). Exit: 0 pass / 1 fail / 2 setup error.

`src/run_schema.py --strict` validates every `runs/*/metrics.json` and promotes
warnings to failures. **Expected state on `main` (verified 2026-12-22):**

- Non-strict (`src/run_schema.py`): **exit 0** — 34/36 records valid, zero
  record schema errors, 37 warnings tolerated.
- `--strict`: **exit 1** — every record trips only *disclosed warning classes*:
  fractional NM cutoffs (by design; stated in each record's `notes`), plus the
  expected `fold_qwk == 0.0` warnings on the step-2 dummy/EDA baselines. In this
  working tree two further directory-level annotations appear —
  `runs/gating_exp_oof/` and `runs/gating_tail_eda/` hold **untracked local
  artifacts of the rejected `gating-network` branch** (their `metrics.json`
  records exist on that branch only) and are flagged as unquotable dirs.
  On a fresh clone of `main` those directories do not exist.

So a `--strict` exit 1 whose output contains only the fractional-cutoff /
zero-fold-QWK warning classes (and, locally, the two gating-dir annotations)
is the documented, accepted handoff state — not a regression. Inspect the
printed warnings before treating any exit 1 as a failure.

### 8.4 Optional heavy pipelines (need `./data` placed first, §3)

```bash
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/run_lb_push_a.py    # stages diag,hpo,cutoffs,blend,best; reuses cached HPO provenance
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/run_lb_push_b.py    # Part B figures (recomputes locked OOF for grounding)
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/run_step6_explainability.py
```

## 9. Exit-code semantics

| Tool | 0 | 1 | 2 |
| --- | --- | --- | --- |
| `scripts/verify_data.py`, `scripts/freeze_folds.py` | pass | integrity/contract failure | setup error (missing data/manifest) |
| `validate_submission.py` | PASS | validation FAIL | setup error |
| `src/run_schema.py` | all valid | ≥1 invalid record (or any warning under `--strict`) | setup error |
| `scripts/run_step5_lock.py` | lock written/verified | reproduction or contract violation, or lock-check refusal | — |

## 10. Agent operating rules (from `AGENTS.md` + repo contract)

1. Treat `./data` as **read-only**; **no external datasets**; never synthesize,
   repair, or substitute data files.
2. Evaluate every model with `src/metrics_qwk.py`; run `validate_submission.py`
   **before any Kaggle upload**.
3. Write all experiment outputs, OOF predictions, and plots to `runs/<run_id>/`;
   every run leaves a schema-valid `runs/<run_id>/metrics.json`
   (`src/run_schema.py`).
4. **Every metric or table drafted for the report must be read directly from
   `runs/*/metrics.json`** — never from memory, logs, or this README's summaries.
5. Never regenerate `splits/train_folds.csv`; verify it only.
6. GPU: **GPU 2 only** (`CUDA_VISIBLE_DEVICES=2`, `HIP_VISIBLE_DEVICES=2`,
   `ROCR_VISIBLE_DEVICES=2`).
7. `main` is a locked release branch: no merges of experiment branches; new
   experiment work goes on its own branch.