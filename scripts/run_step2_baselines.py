#!/usr/bin/env python3
"""Step 2 baselines: pure-sklearn regressors scored on the frozen folds.

Loads the frozen stratified folds via scripts/freeze_folds.py, trains three
baseline regressors out-of-fold on data/train.csv, converts continuous
predictions to integer labels 3..8 with the fixed midpoint cutoffs
[3.5, 4.5, 5.5, 6.5, 7.5] (clip [3, 8]), scores every fold with the frozen
metric src/metrics_qwk.evaluate_out_of_fold, and writes one run_schema
metrics.json per baseline under runs/step2_*/.

Additionally:
  * an optional out-of-fold Nelder-Mead cutoff search on the HGB predictions
    (run step2_hgb_nmthr; written only when it converges to strictly
    increasing in-span cutoffs AND improves OOF QWK; the cutoffs are fit on
    OOF data so the improvement is optimistically biased by construction);
  * a paired row-level bootstrap QWK difference HGB vs DummyRegressor(median),
    recorded as bootstrap_ci95 on the HGB run (the frozen src/metrics_qwk helper
    resamples rows with replacement; fold_ids feed only per-fold diagnostics);
  * one candidate submission at runs/step2_hgb/submission.csv, with quality
    cast to int64 by write_int_submission() and self-validated via
    validate_submission.py before the run exits.

Usage:
    .venv/bin/python scripts/run_step2_baselines.py [--overwrite] [--no-nm]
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
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
TARGET = "quality"
LABELS = [3, 4, 5, 6, 7, 8]
MID_CUTOFFS = [3.5, 4.5, 5.5, 6.5, 7.5]
SEED = 42
FRACTIONAL_CUTOFF_NOTE = (
    "cutoffs are fractional midpoint thresholds by design (task mandate): a "
    "prediction >= cutoff maps to the upper class, predictions clipped to [3, 8]; "
    "the submission helper instead rounds with np.rint, which agrees with the "
    "cutoff mapping at 3.5/5.5/7.5 but maps an exact 4.5 to 4 and an exact 6.5 "
    "to 6, one class below the scored mapping"
)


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
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


def write_int_submission(test_ids: pd.Series, preds: np.ndarray, out_path: str) -> None:
    sub = pd.DataFrame({
        "id": test_ids.to_numpy(),
        "quality": np.rint(preds).clip(3, 8).astype(np.int64),
    })
    sub.to_csv(out_path, index=False)


def as_series(df: pd.DataFrame, col: str) -> pd.Series:
    values = df[col]
    if not isinstance(values, pd.Series):
        raise TypeError(f"column {col!r} is not a Series")
    return values


def apply_cutoffs(preds: np.ndarray, cutoffs: list[float]) -> np.ndarray:
    """Map continuous predictions to integer labels via >= midpoint thresholds."""
    arr = np.asarray(preds, dtype=np.float64)
    edges = np.asarray(cutoffs, dtype=np.float64)
    idx = np.searchsorted(edges, arr, side="right")
    return np.clip(LABELS[0] + idx, LABELS[0], LABELS[-1]).astype(np.int64)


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


def optimize_cutoffs_nm(
    metrics_qwk: Any, y: np.ndarray, preds: np.ndarray
) -> tuple[list[float], bool, str]:
    """Nelder-Mead over the five cutoffs maximizing OOF QWK.

    Returns (sorted cutoffs, clean, reason). clean is False when the search
    leaves the legal region (strictly increasing, inside the label span).
    """

    def objective(t: np.ndarray) -> float:
        ts = np.sort(np.asarray(t, dtype=np.float64))
        if ts[0] < LABELS[0] or ts[-1] > LABELS[-1] or np.any(np.diff(ts) < 1e-9):
            return 1.0
        pred = apply_cutoffs(preds, ts.tolist())
        return -metrics_qwk.quadratic_weighted_kappa(y, pred, labels=LABELS)

    result = minimize(
        objective,
        np.asarray(MID_CUTOFFS, dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 4000, "maxfev": 8000},
    )
    ts = np.sort(np.asarray(result.x, dtype=np.float64))
    clean = bool(
        ts[0] >= LABELS[0]
        and ts[-1] <= LABELS[-1]
        and np.all(np.diff(ts) > 1e-9)
    )
    reason = (
        f"status={result.status} nit={result.nit} nfev={result.nfev}"
        if clean
        else "search left the legal cutoff region"
    )
    return ts.tolist(), clean, reason


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Frozen-fold step-2 baselines (writes runs/step2_*/metrics.json)"
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing runs/*/metrics.json (provenance flag)")
    parser.add_argument("--no-nm", action="store_true",
                        help="skip the OOF Nelder-Mead cutoff search")
    parser.add_argument("--n-resamples", type=int, default=2000,
                        help="bootstrap resamples for the paired QWK difference")
    args = parser.parse_args(argv)

    verify_mod = load_sibling_module("verify_data")
    freeze = load_sibling_module("freeze_folds")
    run_schema = load_src_module("run_schema")
    metrics_qwk = load_src_module("metrics_qwk")

    preflight = verify_mod.verify(data_dir=args.data_dir)
    if not preflight.ok:
        print("preflight FAILED:", list(preflight.failures), file=sys.stderr)
        return 1

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    if list(train.columns) != verify_mod.EXPECTED_CSVS["train.csv"]:
        print("train.csv header does not match EXPECTED_CSVS", file=sys.stderr)
        return 1
    if list(test.columns) != verify_mod.EXPECTED_CSVS["test.csv"]:
        print("test.csv header does not match EXPECTED_CSVS", file=sys.stderr)
        return 1

    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()
    features = [c for c in train.columns if c not in ("id", TARGET)]
    X = train[features].to_numpy(dtype=np.float64)
    y = metrics_qwk.validate_integer_labels(train[TARGET].to_numpy(), name=TARGET)
    X_test = test[features].to_numpy(dtype=np.float64)
    split_sha = freeze.sha256_of(freeze.FOLD_CSV)
    commit = git_commit()

    baselines: dict[str, dict[str, Any]] = {
        "step2_dummy_median": {
            "model_family": "dummy",
            "make_model": lambda: DummyRegressor(strategy="median"),
            "params": {"strategy": "median"},
        },
        "step2_dummy_mean": {
            "model_family": "dummy",
            "make_model": lambda: DummyRegressor(strategy="mean"),
            "params": {"strategy": "mean"},
        },
        "step2_ridge": {
            "model_family": "linear",
            "make_model": lambda: Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=1.0)),
                ]
            ),
            "params": {"alpha": 1.0, "imputer": "median", "scaler": "standard"},
        },
        "step2_hgb": {
            "model_family": "gbm",
            "make_model": lambda: HistGradientBoostingRegressor(random_state=SEED),
            "params": {"loss": "squared_error", "max_iter": 100,
                       "learning_rate": 0.1, "random_state": SEED},
        },
    }

    results: dict[str, dict[str, Any]] = {}
    for run_id, spec in baselines.items():
        t0 = time.perf_counter()
        oof = oof_predictions(spec["make_model"], X, y, fold_ids)
        pred_labels = apply_cutoffs(oof, MID_CUTOFFS)
        evaluation = metrics_qwk.evaluate_out_of_fold(
            y, pred_labels, fold_ids=fold_ids, labels=LABELS
        )
        results[run_id] = {
            "spec": spec,
            "oof": oof,
            "pred_labels": pred_labels,
            "evaluation": evaluation,
            "runtime": round(time.perf_counter() - t0, 3),
        }
        print(f"{run_id}: oof_qwk={evaluation['qwk']:.6f} "
              f"folds={[round(v, 4) for v in evaluation['fold_qwk'].values()]} "
              f"({results[run_id]['runtime']}s)")

    bootstrap = metrics_qwk.paired_bootstrap_qwk_difference(
        y,
        results["step2_hgb"]["pred_labels"],
        results["step2_dummy_median"]["pred_labels"],
        fold_ids=fold_ids,
        n_resamples=args.n_resamples,
        seed=SEED,
        labels=LABELS,
    )

    base_record = {
        "seed": SEED,
        "labels": LABELS,
        "cutoffs": MID_CUTOFFS,
        "n_train": int(len(y)),
        "n_val": int(len(y)),
        "n_folds": len({int(f) for f in fold_ids}),
        "features": features,
        "dataset": "data/train.csv",
        "git_commit": commit,
        "split_sha256": split_sha,
    }

    for run_id, res in results.items():
        notes = f"{run_id}: pure-sklearn baseline, frozen folds + frozen metric; {FRACTIONAL_CUTOFF_NOTE}."
        if res["spec"]["model_family"] == "dummy":
            notes += (" Constant predictor: identical fold_qwk of 0.0 across folds "
                      "is expected by construction, not a validation bug.")
        record: dict[str, Any] = {
            **base_record,
            "run_id": run_id,
            "model_family": res["spec"]["model_family"],
            "params": res["spec"]["params"],
            "oof_qwk": res["evaluation"]["qwk"],
            "fold_qwk": res["evaluation"]["fold_qwk"],
            "fold_n": res["evaluation"]["fold_n"],
            "runtime_seconds": res["runtime"],
            "notes": notes,
        }
        if run_id == "step2_hgb":
            record["bootstrap_ci95"] = [bootstrap["ci_low"], bootstrap["ci_high"]]
            record["notes"] += (
                f" bootstrap_ci95 = 95% CI of the PAIRED DIFFERENCE "
                f"QWK(HGB) - QWK(dummy-median), not a per-run CI: row-level "
                f"paired bootstrap ({args.n_resamples} resamples, seed {SEED}; "
                "frozen src/metrics_qwk resamples rows with replacement, "
                "fold_ids only feed per-fold diagnostics). The dummy side is a "
                "constant label, so this CI numerically equals the HGB-only "
                "QWK CI around the difference point estimate."
            )
        run_schema.write_metrics(record, run_dir=args.runs_dir / run_id,
                                 overwrite=args.overwrite)
        print(f"wrote {args.runs_dir / run_id / 'metrics.json'}")

    nm_summary: dict[str, Any] | None = None
    if not args.no_nm:
        t0 = time.perf_counter()
        cutoffs, clean, reason = optimize_cutoffs_nm(
            metrics_qwk, y, results["step2_hgb"]["oof"]
        )
        runtime = round(time.perf_counter() - t0, 3)
        if clean:
            pred_labels = apply_cutoffs(results["step2_hgb"]["oof"], cutoffs)
            evaluation = metrics_qwk.evaluate_out_of_fold(
                y, pred_labels, fold_ids=fold_ids, labels=LABELS
            )
            fixed_qwk = results["step2_hgb"]["evaluation"]["qwk"]
            improved = evaluation["qwk"] > fixed_qwk
            nm_summary = {
                "cutoffs": [round(c, 6) for c in cutoffs],
                "oof_qwk": evaluation["qwk"],
                "fixed_oof_qwk": fixed_qwk,
                "improved": improved,
                "reason": reason,
            }
            if improved:
                run_schema.write_metrics(
                    {
                        **base_record,
                        "run_id": "step2_hgb_nmthr",
                        "model_family": "gbm",
                        "params": baselines["step2_hgb"]["params"]
                                  | {"threshold_optimizer": "Nelder-Mead on OOF"},
                        "cutoffs": [round(c, 6) for c in cutoffs],
                        "oof_qwk": evaluation["qwk"],
                        "fold_qwk": evaluation["fold_qwk"],
                        "fold_n": evaluation["fold_n"],
                        "runtime_seconds": runtime,
                        "notes": (
                            "Same step2_hgb out-of-fold predictions re-thresholded "
                            "at Nelder-Mead cutoffs fit ON the OOF predictions "
                            "(optimistically biased; the test set was not used by "
                            f"the optimizer). {reason}. Fixed-cutoff OOF QWK was "
                            f"{fixed_qwk:.6f}. Scoring maps pred >= cutoff to the "
                            "upper class; the task-mandated np.rint submission "
                            "helper can map exact boundary predictions to a "
                            "different class (the step2_hgb midpoint-cutoff note "
                            "quantifies it). No submission is written at these "
                            "NM cutoffs."
                        ),
                    },
                    run_dir=args.runs_dir / "step2_hgb_nmthr",
                    overwrite=args.overwrite,
                )
                print(f"wrote NM cutoff run: {nm_summary}")
            else:
                print(f"NM converged but no OOF improvement: {nm_summary}")
        else:
            nm_summary = {"cutoffs": [round(c, 6) for c in cutoffs],
                          "improved": False, "reason": reason}
            print(f"NM cutoff search not clean, skipped: {nm_summary}")

    # candidate submission: HGB fit on the full train set
    hgb_dir = args.runs_dir / "step2_hgb"
    hgb_dir.mkdir(parents=True, exist_ok=True)
    full_model = baselines["step2_hgb"]["make_model"]()
    full_model.fit(X, y)
    test_pred = np.asarray(full_model.predict(X_test), dtype=np.float64)
    submission_path = hgb_dir / "submission.csv"
    write_int_submission(as_series(test, "id"), test_pred, str(submission_path))
    print(f"wrote {submission_path}")

    # AGENTS.md gate: validate the submission this run just wrote; fail the run
    # if the Kaggle-upload gate would reject it.
    sub_validate = load_root_module("validate_submission")
    rc = sub_validate.main(["--submission", str(submission_path),
                            "--train", str(args.data_dir / "train.csv")])
    if rc != 0:
        print(f"validate_submission FAILED on {submission_path} (exit {rc})",
              file=sys.stderr)
        return rc

    print("\nOOF QWK table (summarize_runs):")
    rows = run_schema.summarize_runs(args.runs_dir.resolve())
    header = (f"{'run_id':<18} {'family':<12} {'oof_qwk':>9} {'mean':>8} "
              f"{'min':>8} {'max':>8}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['run_id']:<18} {str(row['model_family']):<12} "
              f"{row['oof_qwk']:>9.6f} {row['fold_qwk_mean']:>8.4f} "
              f"{row['fold_qwk_min']:>8.4f} {row['fold_qwk_max']:>8.4f}")

    print("\npaired bootstrap QWK difference "
          "(HistGradientBoostingRegressor - DummyRegressor[median]):")
    print(f"  qwk_hgb={bootstrap['qwk_a']:.6f}  qwk_dummy={bootstrap['qwk_b']:.6f}")
    print(f"  point_estimate={bootstrap['point_estimate']:.6f}  "
          f"95% CI=[{bootstrap['ci_low']:.6f}, {bootstrap['ci_high']:.6f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
