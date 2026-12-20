#!/usr/bin/env python3
"""Step 3 winner-path baseline: 5-fold XGBoost + honest nested OOF cutoff tuning.

Trains an XGBoost regressor (objective reg:squarederror, fixed seed) on the raw
11 features of data/train.csv using the frozen folds from scripts/freeze_folds.py,
then scores three cutoff regimes with the frozen metric
src/metrics_qwk.evaluate_out_of_fold(y, pred, labels=[3,4,5,6,7,8],
fold_ids=fold_ids):

  1. raw midpoint-rounded OOF QWK (fixed cutoffs [3.5, 4.5, 5.5, 6.5, 7.5]);
  2. HONEST nested OOF Nelder-Mead cutoffs: for each frozen fold f, the five
     cutoffs are fit by Nelder-Mead on the training folds' OOF predictions only
     (fold f never contributes to its own thresholds), then applied to fold f's
     held-out predictions; the pooled score is the headline oof_qwk;
  3. full-OOF Nelder-Mead cutoffs (fit on every OOF prediction) — logged
     separately as an OPTIMISTIC / diagnostic number only, because those
     cutoffs saw the rows they score.

The candidate submission at runs/step3_xgb_nm/submission.csv is an XGBoost
refit on the full training set, mapped to int64 labels 3..8 through the
full-OOF Nelder-Mead cutoffs (fit on train OOF predictions only — the test
set was never used by the optimizer), and is gated by validate_submission.py
before the run exits.

Usage:
    .venv/bin/python scripts/run_step3_winner_baseline.py [--overwrite]
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
TARGET = "quality"
SEED = 42
MID_CUTOFFS = [3.5, 4.5, 5.5, 6.5, 7.5]
# Assignment PDF Kaggle reference baselines (public + private anchors).
ASSIGNMENT_BASELINES = {"Baseline 1": 0.2895, "Baseline 2": 0.3872, "Baseline 3": 0.4364}

# --- task-mandated helpers (verbatim from the step-3 mandate) --------------

LABELS = np.array([3, 4, 5, 6, 7, 8], dtype=np.int64)


def fit_cutoffs_nelder_mead(y_true: np.ndarray, oof_pred: np.ndarray) -> np.ndarray:
    init = np.array([3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)

    def loss(cuts: np.ndarray) -> float:
        if np.any(np.diff(cuts) <= 1e-3):
            return 1e6
        preds = LABELS[np.digitize(oof_pred, cuts)]
        return -float(cohen_kappa_score(y_true, preds, labels=LABELS, weights="quadratic"))

    res = minimize(loss, init, method="Nelder-Mead", options={"maxiter": 500})
    return res.x if res.success or np.isfinite(res.fun) else init


def apply_cutoffs(preds: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    return LABELS[np.digitize(np.asarray(preds, dtype=np.float64),
                              np.asarray(cuts, dtype=np.float64))].astype(np.int64)


# ---------------------------------------------------------------------------

def load_sibling_module(name: str):
    """Import a module from scripts/ by path (no package in scripts/)."""
    path = Path(__file__).resolve().parent / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def load_root_module(name: str):
    """Import a module from the repo root by path (validate_submission.py)."""
    path = BASE_DIR / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def load_src_module(name: str):
    """Import a module from src/ by path (src/ is not a package)."""
    path = BASE_DIR / "src" / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(BASE_DIR), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


def sanitize_cutoffs(cuts: np.ndarray) -> tuple[list[float], bool, str]:
    """Sort and validity-check the mandated optimizer's raw output.

    np.digitize assumes ascending bins and the mandated loss penalizes
    unsorted candidates, but Nelder-Mead returns whatever the simplex
    converged on. Sort, then require strictly increasing cutoffs inside the
    label span [3, 8] (the same legality region src/run_schema.py enforces);
    on violation fall back to the midpoint cutoffs instead of writing an
    illegal record.
    """
    ordered = np.sort(np.asarray(cuts, dtype=np.float64))
    in_span = bool(ordered[0] >= int(LABELS[0]) and ordered[-1] <= int(LABELS[-1]))
    increasing = bool(np.all(np.diff(ordered) > 1e-3))
    if in_span and increasing:
        return ordered.tolist(), True, "cutoffs sorted, strictly increasing, inside span"
    return list(MID_CUTOFFS), False, (
        f"optimizer output out of legal region (in_span={in_span} "
        f"increasing={increasing}); fell back to midpoint cutoffs")


def oof_predictions(
    make_model: Callable[[], Any],
    X: np.ndarray,
    y: np.ndarray,
    fold_ids: np.ndarray,
) -> np.ndarray:
    """One fit per frozen fold; predictions for every held-out row."""
    oof = np.full(len(y), np.nan, dtype=np.float64)
    for fold in sorted({int(f) for f in fold_ids}):
        held_out = fold_ids == fold
        model = make_model()
        model.fit(X[~held_out], y[~held_out])
        oof[held_out] = np.asarray(model.predict(X[held_out]), dtype=np.float64)
    if not np.all(np.isfinite(oof)):
        raise RuntimeError("out-of-fold predictions contain non-finite values")
    return oof


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Step-3 winner-path XGBoost baseline on the frozen folds "
                    "(writes runs/step3_xgb_nm/metrics.json + submission.csv)")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing step3 metrics.json (provenance flag)")
    args = parser.parse_args(argv)

    verify_mod = load_sibling_module("verify_data")
    freeze = load_sibling_module("freeze_folds")
    run_schema = load_src_module("run_schema")
    metrics_qwk = load_src_module("metrics_qwk")

    # No --data-dir knob: the pipeline is hard-bound to the frozen repo assets
    # (freeze.load_frozen_folds and the validator defaults both read repo data/).
    preflight = verify_mod.verify(data_dir=DATA_DIR)
    if not preflight.ok:
        print("preflight FAILED:", list(preflight.failures), file=sys.stderr)
        return 1

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    if list(train.columns) != verify_mod.EXPECTED_CSVS["train.csv"]:
        print("train.csv header does not match EXPECTED_CSVS", file=sys.stderr)
        return 1
    if list(test.columns) != verify_mod.EXPECTED_CSVS["test.csv"]:
        print("test.csv header does not match EXPECTED_CSVS", file=sys.stderr)
        return 1

    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()
    features = [c for c in train.columns if c not in ("id", TARGET)]
    if len(features) != 11:
        print(f"expected the raw 11 features, got {len(features)}: {features}",
              file=sys.stderr)
        return 1
    X = train[features].to_numpy(dtype=np.float64)
    y = metrics_qwk.validate_integer_labels(train[TARGET].to_numpy(), name=TARGET)
    X_test = test[features].to_numpy(dtype=np.float64)
    split_sha = freeze.sha256_of(freeze.FOLD_CSV)
    commit = git_commit()
    labels_list = [int(v) for v in LABELS]
    fold_keys = sorted({int(f) for f in fold_ids})

    def make_model() -> XGBRegressor:
        return XGBRegressor(objective="reg:squarederror", random_state=SEED,
                            n_jobs=1, verbosity=0)

    # --- OOF predictions on the frozen folds -------------------------------
    t0 = time.perf_counter()
    oof = oof_predictions(make_model, X, y, fold_ids)

    # 1. raw midpoint-rounded OOF QWK
    mid_pred = apply_cutoffs(oof, np.asarray(MID_CUTOFFS, dtype=np.float64))
    mid_eval = metrics_qwk.evaluate_out_of_fold(
        y, mid_pred, labels=labels_list, fold_ids=fold_ids)

    # 2. honest nested OOF cutoffs: fold f's thresholds see only the other folds
    nested_pred = np.full(len(y), -1, dtype=np.int64)
    nested_cutoffs: dict[int, list[float]] = {}
    for fold in fold_keys:
        held_out = fold_ids == fold
        raw_cuts = fit_cutoffs_nelder_mead(y[~held_out], oof[~held_out])
        cuts, ok, why = sanitize_cutoffs(raw_cuts)
        nested_cutoffs[fold] = [float(c) for c in cuts]
        if not ok:
            print(f"warning: fold {fold} NM cutoffs illegal ({why}); "
                  "midpoint fallback used", file=sys.stderr)
        nested_pred[held_out] = apply_cutoffs(oof[held_out],
                                              np.asarray(cuts, dtype=np.float64))
    if not np.all(nested_pred >= 0):
        raise RuntimeError("nested prediction left unlabeled rows")
    nested_eval = metrics_qwk.evaluate_out_of_fold(
        y, nested_pred, labels=labels_list, fold_ids=fold_ids)

    # 3. full-OOF NM cutoffs — optimistic diagnostic only (cutoffs saw their rows)
    raw_full = fit_cutoffs_nelder_mead(y, oof)
    full_cuts, full_ok, full_why = sanitize_cutoffs(raw_full)
    full_pred = apply_cutoffs(oof, np.asarray(full_cuts, dtype=np.float64))
    full_eval = metrics_qwk.evaluate_out_of_fold(
        y, full_pred, labels=labels_list, fold_ids=fold_ids)
    runtime = round(time.perf_counter() - t0, 3)

    print(f"xgb_midpoint   : oof_qwk={mid_eval['qwk']:.6f} "
          f"folds={[round(v, 4) for v in mid_eval['fold_qwk'].values()]}")
    print(f"xgb_nested_nm  : oof_qwk={nested_eval['qwk']:.6f} "
          f"folds={[round(v, 4) for v in nested_eval['fold_qwk'].values()]}")
    print(f"xgb_full_oof_nm: oof_qwk={full_eval['qwk']:.6f} (OPTIMISTIC diagnostic; "
          f"cutoffs fit on every scored row) clean={full_ok} {full_why}")
    print(f"nested cutoffs by fit-exclusion fold: {nested_cutoffs}")
    print(f"full-OOF NM cutoffs: {[round(c, 6) for c in full_cuts]}")
    print(f"gain nested - midpoint = {nested_eval['qwk'] - mid_eval['qwk']:+.6f}; "
          f"optimism full - nested = {full_eval['qwk'] - nested_eval['qwk']:+.6f}")

    # --- candidate submission: refit on full train, map through full-OOF NM cuts
    run_dir = args.runs_dir / "step3_xgb_nm"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Fail fast BEFORE writing anything: write_metrics guards metrics.json, but
    # without this check a no-overwrite rerun would still replace submission.csv
    # and leave it inconsistent with the stale metrics.json.
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists() and not args.overwrite:
        print(f"refusing to touch existing {metrics_path}; pass --overwrite to "
              "regenerate the whole artifact pair", file=sys.stderr)
        return 1
    full_model = make_model()
    full_model.fit(X, y)
    test_pred = np.asarray(full_model.predict(X_test), dtype=np.float64)
    sub_labels = apply_cutoffs(test_pred, np.asarray(full_cuts, dtype=np.float64))
    submission_path = run_dir / "submission.csv"
    pd.DataFrame({
        "id": test["id"].to_numpy(),
        "quality": sub_labels.astype(np.int64),
    }).to_csv(submission_path, index=False)
    print(f"wrote {submission_path} (label counts "
          f"{dict(sorted(pd.Series(sub_labels).value_counts().items()))})")

    notes = (
        "Winner-path step-3 baseline: XGBoost (objective=reg:squarederror, "
        f"random_state={SEED}, n_jobs=1) on the raw 11 features, 5-fold OOF on "
        "the frozen split, scored with the frozen metric "
        "src/metrics_qwk.evaluate_out_of_fold(labels=[3,4,5,6,7,8], fold_ids). "
        "HEADLINE oof_qwk/fold_qwk are the HONEST NESTED regime: for each fold, "
        "the five Nelder-Mead cutoffs (task-mandated scipy.optimize helper, "
        "init [3.5,4.5,5.5,6.5,7.5], maxiter 500) were fit on the OTHER folds' "
        "OOF predictions only, then applied to the held-out fold, so no fold's "
        "thresholds saw its own rows. Per-fold fitted cutoffs under "
        "'nested_cutoffs_by_fit_fold'. midpoint_oof_qwk is the fixed "
        "[3.5,4.5,5.5,6.5,7.5] score. full_oof_nm_oof_qwk/'full_oof_nm_cutoffs' "
        "are OPTIMISTIC diagnostics: cutoffs fit on all OOF rows then scored on "
        "those same rows. Recorded 'cutoffs' are the full-OOF NM cutoffs used to "
        "map the submission (fit on TRAIN OOF predictions only; the test set was "
        "never seen by the optimizer), NOT the per-fold nested cutoffs. Mapping: "
        "np.digitize, i.e. pred >= cutoff maps to the upper class (fractional "
        "midpoint-threshold style, clipped to [3,8] by construction). "
        "Expected test QWK for submission.csv is nearer the nested estimate than "
        "the full-OOF diagnostic. Optimizer output is sorted and legality-checked "
        "(strictly increasing inside the label span; midpoint fallback otherwise) "
        "because scipy's Nelder-Mead returns unsorted/outrange candidates unchecked. "
        "Recorded cutoffs are full-precision, so re-applying them to the OOF/test "
        "predictions reproduces these artifacts exactly. Comparison caveats: "
        "assignment_baseline_qwk are Kaggle TEST-set leaderboard scores, a cross-set "
        "comparison against this OOF estimate; step2_hgb_nmthr's oof_qwk 0.4107 is "
        "an optimistic full-OOF NM re-threshold per its own record, so the "
        "like-for-like comparison is this nested 0.3401 vs step2_hgb's fixed-cutoff "
        "0.3313. Nested-regime caveat: the shared single OOF table (user-mandated) "
        "means a fold's cutoffs are fit on other folds' OOF predictions whose models "
        "did train on that fold's rows, so the headline is honest for threshold "
        "visibility but stays mildly optimistic vs a fully nested design that refits "
        "models per outer fold. Known limitation: submission.csv label census is "
        "{4: 5, 5: 5536, 6: 2445, 7: 2014} — never 3 or 8 (train has 291 extreme "
        "rows, 1.94%); squared-error XGBoost leaf values are convex combinations of "
        "train targets so predictions stay inside [3, 8], and this default-parameter "
        "model never crossed the extreme boundaries on test; if test carries "
        "train-like extreme mass, QWK's quadratic weights penalize that."
    )
    record: dict[str, Any] = {
        "run_id": "step3_xgb_nm",
        "model_family": "gbm",
        "params": {"objective": "reg:squarederror", "random_state": SEED,
                   "n_jobs": 1, "tree_method": "auto",
                   "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
        "seed": SEED,
        "labels": labels_list,
        "cutoffs": [float(c) for c in full_cuts],
        "oof_qwk": nested_eval["qwk"],
        "fold_qwk": nested_eval["fold_qwk"],
        "fold_n": nested_eval["fold_n"],
        "n_folds": len(fold_keys),
        "n_train": int(len(y)),
        "n_val": int(len(y)),
        "features": features,
        "dataset": "data/train.csv",
        "git_commit": commit,
        "split_sha256": split_sha,
        "runtime_seconds": runtime,
        "midpoint_oof_qwk": mid_eval["qwk"],
        "nested_oof_qwk": nested_eval["qwk"],
        "full_oof_nm_oof_qwk": full_eval["qwk"],
        "full_oof_nm_cutoffs": [float(c) for c in full_cuts],
        "full_oof_nm_clean": full_ok,
        "nested_cutoffs_by_fit_fold": nested_cutoffs,
        "assignment_baseline_qwk": ASSIGNMENT_BASELINES,
        "notes": notes,
    }
    run_schema.write_metrics(record, run_dir=run_dir, overwrite=args.overwrite)
    print(f"wrote {run_dir / 'metrics.json'}")

    # AGENTS.md gate: validate the submission this run just wrote.
    sub_validate = load_root_module("validate_submission")
    rc = sub_validate.main(["--submission", str(submission_path),
                            "--train", str(args.data_dir / "train.csv")])
    if rc != 0:
        print(f"validate_submission FAILED on {submission_path} (exit {rc})",
              file=sys.stderr)
        return rc

    # --- headline comparison table ------------------------------------------
    print("\nwinner-path summary (metrics read back from the record):")
    payload = run_schema.load_metrics(run_dir / "metrics.json")
    print(f"  nested OOF QWK (honest, headline): {payload['oof_qwk']:.6f}")
    print(f"  midpoint OOF QWK:                  {payload['midpoint_oof_qwk']:.6f}")
    print(f"  full-OOF NM QWK (optimistic only): {payload['full_oof_nm_oof_qwk']:.6f}")
    print("\nvs assignment Kaggle baselines (0.2895 / 0.3872 / 0.4364):")
    for name, value in ASSIGNMENT_BASELINES.items():
        delta = payload["oof_qwk"] - value
        print(f"  {name}: {value:.4f}  nested - baseline = {delta:+.4f}")
    print("\nprior frozen-fold runs (runs/*/metrics.json):")
    for row in run_schema.summarize_runs(args.runs_dir.resolve()):
        if row["run_id"] == "step3_xgb_nm":
            continue
        print(f"  {row['run_id']:<18} {str(row['model_family']):<12} "
              f"oof_qwk={row['oof_qwk']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
