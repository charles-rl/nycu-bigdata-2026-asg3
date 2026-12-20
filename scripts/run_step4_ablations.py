#!/usr/bin/env python3
"""Step-4 controlled single-factor ablations on the frozen 5-fold split.

Foundation (kept identical to the step-3 winner path): regression + honest
nested OOF cutoff evaluation with the frozen metric
``src/metrics_qwk.evaluate_out_of_fold(y, pred, labels=[3,4,5,6,7,8],
fold_ids=fold_ids)`` and ``paired_bootstrap_qwk_difference`` vs the
``step3_xgb_nm`` nested-OOF predictions (recomputed here and asserted to match
the recorded baseline, then used as the paired reference for every variant).

Every variant changes exactly ONE factor vs the control (XGBoost
reg:squarederror on the raw 11 features, Nelder-Mead nested OOF cutoffs):

  control_xgb      control re-run (sanity: delta must be exactly 0)
  lgbm_nm          LightGBM regressor, raw 11 features, nested OOF NM cutoffs
  cat_nm           CatBoost regressor, raw 11 features, nested OOF NM cutoffs
  xgb_ev           XGBoost multiclass, expected-value decoding sum(k*p_k), NM
  xgb_coral        CORAL-style ordinal (5 cumulative P(y>t) classifiers),
                   EV = 3 + sum_t P(y>t), NM; direct >=0.5 cumulative-threshold
                   decode reported as a diagnostic in notes
  xgb_featratio    raw 11 + 3 chemistry-ratio features (collinearity pair free
                   vs total SO2 reported in notes)
  xgb_targetenc    raw 11 + fold-local (leak-safe) target-encoded bucket means
                   + bucket-digit features
  xgb_de           same OOF scores as control, scipy differential_evolution
                   instead of Nelder-Mead (cma package unavailable -> the
                   mandate's scipy fallback)
  xgb_clip38       same as control, predictions clipped to [3, 8] before
                   thresholding (expected bit-identical: squared-error XGB
                   leaves are convex combinations of train targets)
  blend_equal      equal-weight blend of XGB+LGBM+CatBoost OOF, NM cutoffs
  blend_oofw       NNLS OOF-weighted blend (weights fit on training folds
                   only), NM cutoffs

A variant is ACCEPTED only if it beats the control on nested OOF QWK AND the
95% paired-bootstrap CI lower bound of the QWK delta (frozen
``paired_bootstrap_qwk_difference``, seed 42, 2000 resamples) is > 0.

Every run is logged to ``runs/step4_<variant>/metrics.json`` through
``run_schema.write_metrics()``. One candidate submission is written to
``runs/step4_best/submission.csv`` (refit on full train, mapped through that
variant's full-OOF NM cutoffs; falls back to the control path when nothing
clears the bar) and gated by validate_submission.py before the run exits.

Usage:
    .venv/bin/python scripts/run_step4_ablations.py [--overwrite]
        [--variants control_xgb,lgbm_nm,...] [--skip-best]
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
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import differential_evolution, nnls
from sklearn.model_selection import KFold
from xgboost import XGBClassifier, XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
TARGET = "quality"
SEED = 42
MID_CUTOFFS = [3.5, 4.5, 5.5, 6.5, 7.5]

LABELS = [3, 4, 5, 6, 7, 8]          # the mandate's LABELS (plain list)
LABELS_ARR = np.array(LABELS, dtype=np.int64)

# --- task-mandated ablation-logging helper (verbatim from the step-4 mandate) --

LABELS_LIST = LABELS


def score_and_compare(y_true: np.ndarray, oof_pred_int: np.ndarray,
                      fold_ids: np.ndarray, ref_pred_int: np.ndarray) -> dict:
    oof_res = evaluate_out_of_fold(y_true, oof_pred_int, labels=LABELS,
                                   fold_ids=fold_ids)
    delta = paired_bootstrap_qwk_difference(y_true, oof_pred_int, ref_pred_int,
                                            labels=LABELS)
    return {"oof": oof_res, "delta_vs_step3": delta}


# ---------------------------------------------------------------------------

def load_sibling_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def load_root_module(name: str):
    path = BASE_DIR / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def load_src_module(name: str):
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
        out = subprocess.run(["git", "-C", str(BASE_DIR), "rev-parse", "HEAD"],
                             check=True, capture_output=True, text=True).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


# Reuse the step-3 winner-path helpers so the control is bit-identical code.
step3 = load_sibling_module("run_step3_winner_baseline")
fit_cutoffs_nelder_mead = step3.fit_cutoffs_nelder_mead
apply_cutoffs = step3.apply_cutoffs
sanitize_cutoffs = step3.sanitize_cutoffs
oof_predictions = step3.oof_predictions

# Frozen evaluation module bound at import time so the mandated helper below
# resolves to real callables for both the runtime and the type checker.
metrics_qwk = load_src_module("metrics_qwk")
evaluate_out_of_fold = metrics_qwk.evaluate_out_of_fold
paired_bootstrap_qwk_difference = metrics_qwk.paired_bootstrap_qwk_difference


def cutoffs_loss(cuts: np.ndarray, y_true: np.ndarray, oof_pred: np.ndarray) -> float:
    if np.any(np.diff(cuts) <= 1e-3) or cuts[0] < 3.0 or cuts[-1] > 8.0:
        return 1e6
    preds = LABELS_ARR[np.digitize(oof_pred, cuts)]
    from sklearn.metrics import cohen_kappa_score
    return -float(cohen_kappa_score(y_true, preds, labels=LABELS, weights="quadratic"))


def fit_cutoffs_differential_evolution(y_true: np.ndarray,
                                       oof_pred: np.ndarray) -> np.ndarray:
    """CMA-ES stand-in: the mandate's scipy fallback (cma is not installed)."""
    # ``seed=`` still works at runtime in scipy 1.18 but is gone from the type
    # stubs; the modern ``rng=`` parameter is the supported spelling.
    res = differential_evolution(
        cutoffs_loss, bounds=[(3.0, 8.0)] * 5, args=(y_true, oof_pred),
        rng=np.random.default_rng(SEED), maxiter=60, popsize=12, polish=False,
        tol=1e-6, init="sobol")
    return np.asarray(res.x, dtype=np.float64)


def nested_cutoff_predictions(oof: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
                              fit_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
                              ) -> tuple[np.ndarray, dict[int, list[float]], list[str]]:
    """Honest nested regime: fold f's cutoffs are fit on the OTHER folds only."""
    fold_keys = sorted({int(f) for f in fold_ids})
    pred = np.full(len(y), -1, dtype=np.int64)
    per_fold: dict[int, list[float]] = {}
    problems: list[str] = []
    for fold in fold_keys:
        held_out = fold_ids == fold
        cuts, ok, why = sanitize_cutoffs(fit_fn(y[~held_out], oof[~held_out]))
        per_fold[fold] = [float(c) for c in cuts]
        if not ok:
            problems.append(f"fold {fold}: {why}")
        pred[held_out] = apply_cutoffs(oof[held_out], np.asarray(cuts, dtype=np.float64))
    if not np.all(pred >= 0):
        raise RuntimeError("nested prediction left unlabeled rows")
    return pred, per_fold, problems


# ---------------------------------------------------------------------------
# Feature builders

def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Chemistry ratios with strictly-positive train denominators (checked)."""
    out = df.copy()
    for den in ("total sulfur dioxide", "density", "chlorides"):
        vals = out[den].to_numpy(dtype=np.float64)
        if not bool((vals > 0.0).all()):
            raise ValueError(f"non-positive ratio denominator in column {den!r}")
    out["so2_free_over_total"] = out["free sulfur dioxide"] / out["total sulfur dioxide"]
    out["alcohol_over_density"] = out["alcohol"] / out["density"]
    out["volatile_over_chlorides"] = out["volatile acidity"] / out["chlorides"]
    return out


def frame_rows(df: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Boolean-row subset with an explicit DataFrame narrowing for type checkers."""
    rows = df[mask]
    assert isinstance(rows, pd.DataFrame)
    return rows


ENC_COLS = ["alcohol", "volatile acidity", "sulphates", "citric acid"]
ENC_BINS = 5
ENC_SMOOTHING = 10.0


def fold_local_target_features(train_df: pd.DataFrame, y: np.ndarray,
                               val_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Leak-safe fold-local bucket-digit + target-encoding features.

    Bucket edges and encodings come from the TRAINING rows only. Training rows
    are encoded via an inner KFold so no row sees its own label; validation
    rows are encoded with the full-training-fold bucket means (never their own).
    Returns (train_features, val_features) with 2*len(ENC_COLS) columns.
    """
    n_tr, n_val = len(train_df), len(val_df)
    digits_tr = np.zeros((n_tr, len(ENC_COLS)))
    digits_val = np.zeros((n_val, len(ENC_COLS)))
    enc_tr = np.zeros((n_tr, len(ENC_COLS)))
    enc_val = np.zeros((n_val, len(ENC_COLS)))
    for j, col in enumerate(ENC_COLS):
        x_tr = train_df[col].to_numpy(dtype=np.float64)
        x_val = val_df[col].to_numpy(dtype=np.float64)
        edges = np.quantile(x_tr, [i / ENC_BINS for i in range(1, ENC_BINS)])
        b_tr = np.digitize(x_tr, edges)
        b_val = np.digitize(x_val, edges)
        digits_tr[:, j] = b_tr
        digits_val[:, j] = b_val
        gmean = float(y.mean())
        # inner KFold encoding for training rows (no row sees its own label)
        inner = KFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr_idx, va_idx in inner.split(np.arange(n_tr)):
            counts = np.bincount(b_tr[tr_idx], minlength=ENC_BINS)
            sums = np.bincount(b_tr[tr_idx], weights=y[tr_idx], minlength=ENC_BINS)
            means = (sums + ENC_SMOOTHING * gmean) / (counts + ENC_SMOOTHING)
            enc_tr[va_idx, j] = means[b_tr[va_idx]]
        counts = np.bincount(b_tr, minlength=ENC_BINS)
        sums = np.bincount(b_tr, weights=y, minlength=ENC_BINS)
        means = (sums + ENC_SMOOTHING * gmean) / (counts + ENC_SMOOTHING)
        enc_val[:, j] = means[b_val]
    return (np.hstack([digits_tr, enc_tr]), np.hstack([digits_val, enc_val]))


# ---------------------------------------------------------------------------
# Model factories

def make_xgb_reg() -> XGBRegressor:
    return XGBRegressor(objective="reg:squarederror", random_state=SEED,
                        n_jobs=1, verbosity=0)


def make_lgbm_reg() -> LGBMRegressor:
    return LGBMRegressor(random_state=SEED, verbosity=-1, n_jobs=1,
                         force_row_wise=True, deterministic=True)


def make_cat_reg() -> CatBoostRegressor:
    return CatBoostRegressor(random_seed=SEED, verbose=0, thread_count=1,
                             allow_writing_files=False)


def coral_oof(train_x: np.ndarray, y: np.ndarray,
              val_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CORAL-style cumulative probabilities P(y > t).

    Returns (ev_score, q_val) with ev_score = clip(3 + sum_t P(y > t), 3, 8).
    """
    q_val = np.zeros((len(val_x), len(LABELS_ARR) - 1), dtype=np.float64)
    for j, t in enumerate(LABELS_ARR[:-1]):
        clf = XGBClassifier(objective="binary:logistic", random_state=SEED,
                            n_jobs=1, verbosity=0)
        clf.fit(train_x, (y > t).astype(np.int64))
        q_val[:, j] = clf.predict_proba(val_x)[:, 1]
    ev = 3.0 + q_val.sum(axis=1)
    return np.clip(ev, 3.0, 8.0), q_val


def multiclass_ev_oof(train_x: np.ndarray, y: np.ndarray,
                      val_x: np.ndarray) -> np.ndarray:
    clf = XGBClassifier(objective="multi:softprob", random_state=SEED,
                        n_jobs=1, verbosity=0)
    clf.fit(train_x, y - LABELS[0])
    proba = clf.predict_proba(val_x)
    # Align probability columns to LABELS even if a training fold is missing
    # a class (proba columns follow clf.classes_, the encoded labels 0..5).
    classes = [int(c) for c in clf.classes_]
    aligned = np.zeros((len(val_x), len(LABELS_ARR)), dtype=np.float64)
    for lab_idx in range(len(LABELS_ARR)):
        if lab_idx in classes:
            aligned[:, lab_idx] = proba[:, classes.index(lab_idx)]
    return aligned @ LABELS_ARR.astype(np.float64)


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Step-4 controlled ablations on the frozen folds "
                    "(writes runs/step4_<variant>/metrics.json + runs/step4_best/)")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing step4 metrics.json records")
    parser.add_argument("--variants", type=str, default=None,
                        help="comma-separated subset of variant keys to run "
                             "(smoke-test knob; control_xgb always runs)")
    parser.add_argument("--skip-best", action="store_true",
                        help="skip the runs/step4_best submission stage "
                             "(smoke-test knob)")
    args = parser.parse_args(argv)

    verify_mod = load_sibling_module("verify_data")
    freeze = load_sibling_module("freeze_folds")
    run_schema = load_src_module("run_schema")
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
    raw_features = [c for c in train.columns if c not in ("id", TARGET)]
    if len(raw_features) != 11:
        print(f"expected the raw 11 features, got {len(raw_features)}", file=sys.stderr)
        return 1
    y = metrics_qwk.validate_integer_labels(train[TARGET].to_numpy(), name=TARGET)
    split_sha = freeze.sha256_of(freeze.FOLD_CSV)
    commit = git_commit()
    fold_keys = sorted({int(f) for f in fold_ids})

    train_raw = train[raw_features]
    assert isinstance(train_raw, pd.DataFrame)
    test_raw = test[raw_features]
    assert isinstance(test_raw, pd.DataFrame)
    X_raw = train_raw.to_numpy(dtype=np.float64)
    X_test_raw = test_raw.to_numpy(dtype=np.float64)

    selected = None
    if args.variants:
        selected = {v.strip() for v in args.variants.split(",") if v.strip()}
        selected.add("control_xgb")

    order = ["control_xgb", "lgbm_nm", "cat_nm", "xgb_ev", "xgb_coral",
             "xgb_featratio", "xgb_targetenc", "xgb_de", "xgb_clip38",
             "blend_equal", "blend_oofw"]

    # Pair protection (mirrors run_step3_winner_baseline.py): refuse to rewrite
    # any existing step4 record without --overwrite BEFORE anything is trained
    # or written (wave-2 review N-1).
    target_runs = [k for k in order if selected is None or k in selected]
    if not args.skip_best:
        target_runs.append("best")
    if not args.overwrite:
        existing = [str(args.runs_dir / f"step4_{rid}" / "metrics.json")
                    for rid in target_runs
                    if (args.runs_dir / f"step4_{rid}" / "metrics.json").exists()]
        if existing:
            print("refusing to touch existing records: "
                  + ", ".join(existing)
                  + "; pass --overwrite to regenerate the whole suite",
                  file=sys.stderr)
            return 1

    # ---------------- base OOF tables (also blend members) ----------------
    t0 = time.perf_counter()
    oof_xgb = oof_predictions(make_xgb_reg, X_raw, y, fold_ids)
    oof_lgbm = oof_predictions(make_lgbm_reg, X_raw, y, fold_ids)
    oof_cat = oof_predictions(make_cat_reg, X_raw, y, fold_ids)

    # ---------------- reference: recompute the step3 nested predictions ----
    ref_pred, ref_per_fold_cuts, ref_problems = nested_cutoff_predictions(
        oof_xgb, y, fold_ids, fit_cutoffs_nelder_mead)
    ref_eval = evaluate_out_of_fold(y, ref_pred, labels=LABELS_LIST, fold_ids=fold_ids)
    try:
        recorded = run_schema.load_metrics(args.runs_dir / "step3_xgb_nm")
    except (OSError, ValueError) as exc:
        print("FATAL: cannot load runs/step3_xgb_nm/metrics.json (the ablation "
              f"reference): {exc}", file=sys.stderr)
        return 1
    if abs(ref_eval["qwk"] - float(recorded["oof_qwk"])) > 1e-9:
        print(f"FATAL: recomputed control nested OOF QWK {ref_eval['qwk']:.6f} "
              f"does not match recorded step3_xgb_nm {recorded['oof_qwk']:.6f}; "
              "environment drift?", file=sys.stderr)
        return 1
    if ref_problems:
        print(f"FATAL: control cutoff sanitization problems: {ref_problems}",
              file=sys.stderr)
        return 1
    print(f"control_xgb recomputed: nested oof_qwk={ref_eval['qwk']:.6f} "
          "(matches runs/step3_xgb_nm/metrics.json)")

    base_notes_common = (
        "Fractional midpoint-threshold cutoffs (np.digitize, pred >= cutoff -> "
        "upper class) are the chosen mapping, so the run_schema fractional-cutoff "
        "warning is expected and disclosed. Reference is the recomputed "
        "step3_xgb_nm nested predictions (asserted bit-equal to the record). "
        "Acceptance bar: nested OOF QWK > control AND paired-bootstrap 95% CI "
        "lower bound (frozen metrics_qwk.paired_bootstrap_qwk_difference, "
        "seed 42, n=2000) > 0. Nested-regime caveat (same as step3): fold f's "
        "cutoffs are fit on other folds' OOF predictions whose models trained "
        "on fold f's rows, so the headline is honest for threshold visibility "
        "but mildly optimistic vs a fully nested design.")

    leaderboard: list[dict[str, Any]] = []

    def log_variant(key: str, family: str, oof: np.ndarray, features: list[str],
                    params: dict[str, Any], variant_note: str,
                    fit_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] = fit_cutoffs_nelder_mead,
                    ) -> dict[str, Any]:
        run_id = f"step4_{key}"
        t_v = time.perf_counter()
        mid_pred = apply_cutoffs(oof, np.asarray(MID_CUTOFFS, dtype=np.float64))
        mid_eval = evaluate_out_of_fold(y, mid_pred, labels=LABELS_LIST, fold_ids=fold_ids)
        nested_pred, per_fold_cuts, problems = nested_cutoff_predictions(
            oof, y, fold_ids, fit_fn)
        sc = score_and_compare(y, nested_pred, fold_ids, ref_pred)
        oof_res = sc["oof"]
        delta = sc["delta_vs_step3"]
        raw_full = fit_fn(y, oof)
        full_cuts, full_ok, full_why = sanitize_cutoffs(raw_full)
        full_fit_qwk = evaluate_out_of_fold(
            y, apply_cutoffs(oof, np.asarray(full_cuts, dtype=np.float64)),
            labels=LABELS_LIST, fold_ids=fold_ids)["qwk"]
        accepted = (oof_res["qwk"] > ref_eval["qwk"] and delta["ci_low"] > 0.0)
        verdict = (f"VERDICT accepted: nested {oof_res['qwk']:.6f} > control "
                   f"{ref_eval['qwk']:.6f}, delta {delta['point_estimate']:+.6f} "
                   f"CI95 [{delta['ci_low']:+.6f}, {delta['ci_high']:+.6f}] > 0"
                   if accepted else
                   f"VERDICT rejected: nested {oof_res['qwk']:.6f} vs control "
                   f"{ref_eval['qwk']:.6f}, delta {delta['point_estimate']:+.6f} "
                   f"CI95 [{delta['ci_low']:+.6f}, {delta['ci_high']:+.6f}]"
                   f"{'' if delta['ci_low'] <= 0 else ' (CI lower bound cleared)'}"
                   f"{'' if oof_res['qwk'] > ref_eval['qwk'] else ' (nested OOF not higher)'}")
        problem_note = (f"Nested-fit sanitization issues: {problems}. "
                        if problems else "")
        notes = (f"Step-4 single-factor ablation '{key}' vs control "
                 f"(XGBoost reg:squarederror raw 11 features, nested NM cutoffs; "
                 f"identical model/folds/seed elsewhere). {variant_note} "
                 f"{base_notes_common} "
                 f"Cutoff legality: full-OOF fit clean={full_ok} ({full_why}). "
                 f"{problem_note}{verdict}")
        runtime = round(time.perf_counter() - t_v, 3)
        record: dict[str, Any] = {
            "run_id": run_id,
            "model_family": family,
            "params": params,
            "seed": SEED,
            "labels": LABELS_LIST,
            "cutoffs": [float(c) for c in full_cuts],
            "oof_qwk": oof_res["qwk"],
            "fold_qwk": oof_res["fold_qwk"],
            "fold_n": oof_res["fold_n"],
            "n_folds": len(fold_keys),
            "n_train": int(len(y)),
            "n_val": int(len(y)),
            "features": features,
            "dataset": "data/train.csv",
            "git_commit": commit,
            "split_sha256": split_sha,
            "runtime_seconds": runtime,
            "midpoint_oof_qwk": mid_eval["qwk"],
            "nested_oof_qwk": oof_res["qwk"],
            "full_oof_nm_oof_qwk": full_fit_qwk,
            "full_oof_nm_cutoffs": [float(c) for c in full_cuts],
            "full_oof_nm_clean": full_ok,
            "nested_cutoffs_by_fit_fold": per_fold_cuts,
            "nested_cutoff_problems": [str(p) for p in problems],
            "bootstrap_ci95": [float(delta["ci_low"]), float(delta["ci_high"])],
            "notes": notes,
        }
        run_schema.write_metrics(record, run_dir=args.runs_dir / run_id,
                                 overwrite=args.overwrite)
        print(f"{run_id:<20} nested_oof={oof_res['qwk']:.6f} "
              f"mid={mid_eval['qwk']:.6f} delta={delta['point_estimate']:+.6f} "
              f"CI[{delta['ci_low']:+.6f},{delta['ci_high']:+.6f}] "
              f"{'ACCEPTED' if accepted else 'rejected'}")
        row = {"run_id": run_id, "oof": oof_res["qwk"], "accepted": accepted,
               "delta": float(delta["point_estimate"]),
               "ci": [float(delta["ci_low"]), float(delta["ci_high"])],
               "oof_scores": oof, "nested_pred": nested_pred,
               "full_cuts": full_cuts, "full_oof_qwk": full_fit_qwk,
               "full_ok": full_ok,
               "optimizer_short": ("differential_evolution"
                                   if fit_fn is fit_cutoffs_differential_evolution
                                   else "Nelder-Mead"),
               "family": family, "features": features}
        leaderboard.append(row)
        return row

    # ---------------- variant definitions ----------------
    def define_variant(key: str) -> None:
        if key == "control_xgb":
            log_variant(
                key, "gbm", oof_xgb, raw_features,
                {"objective": "reg:squarederror", "random_state": SEED, "n_jobs": 1,
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Control re-run in this script's harness; the delta vs the "
                "step3 reference is expected to be exactly 0 and is a "
                "harness-integrity check, not an ablation.")
        elif key == "lgbm_nm":
            log_variant(
                key, "gbm", oof_lgbm, raw_features,
                {"model": "LGBMRegressor", "random_state": SEED, "n_jobs": 1,
                 "deterministic": True, "force_row_wise": True,
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Model-family factor only: LightGBM regressor replaces XGBoost.")
        elif key == "cat_nm":
            log_variant(
                key, "gbm", oof_cat, raw_features,
                {"model": "CatBoostRegressor", "random_seed": SEED,
                 "thread_count": 1,
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Model-family factor only: CatBoost regressor replaces XGBoost.")
        elif key == "xgb_ev":
            def ev_oof() -> np.ndarray:
                oof = np.full(len(y), np.nan, dtype=np.float64)
                for fold in fold_keys:
                    held_out = fold_ids == fold
                    oof[held_out] = multiclass_ev_oof(X_raw[~held_out],
                                                      y[~held_out],
                                                      X_raw[held_out])
                return oof
            log_variant(
                key, "gbm-multiclass", ev_oof(), raw_features,
                {"objective": "multi:softprob", "decoding": "expected value sum(k*p_k)",
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Objective/decoding factor only: same XGBoost family, multiclass "
                "softprob with expected-value scores instead of squared-error "
                "regression.")
        elif key == "xgb_coral":
            oof_c = np.full(len(y), np.nan, dtype=np.float64)
            direct = np.full(len(y), -1, dtype=np.int64)
            all_mono = True
            for fold in fold_keys:
                held_out = fold_ids == fold
                ev, q = coral_oof(X_raw[~held_out], y[~held_out], X_raw[held_out])
                oof_c[held_out] = ev
                direct[held_out] = (3 + (q >= 0.5).sum(axis=1)).astype(np.int64)
                all_mono = all_mono and bool(np.all(np.diff(q, axis=1) <= 1e-9))
            direct_qwk = evaluate_out_of_fold(
                y, direct, labels=LABELS_LIST, fold_ids=fold_ids)["qwk"]
            if all_mono:
                coral_note = (
                    "Cumulative probabilities were monotone in t for every row "
                    "(clean), so the simple >=0.5 cumulative-threshold decode "
                    f"is well-defined: its OOF QWK is {direct_qwk:.6f} "
                    "(diagnostic only; the headline stays EV + Nelder-Mead for "
                    "comparability).")
            else:
                coral_note = (
                    "Cumulative probabilities were NOT monotone in t for some "
                    "rows, so the direct >=0.5 cumulative-threshold decode is "
                    "ill-conditioned; the 'if clean' gate failed and the raw "
                    f"decode QWK is reported unqualified: {direct_qwk:.6f}.")
            log_variant(
                key, "gbm-ordinal-coral", oof_c, raw_features,
                {"objective": "binary:logistic x5 cumulative P(y>t)",
                 "decoding": "EV = 3 + sum_t P(y>t), clipped to [3,8]",
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Objective/decoding factor only: CORAL-style ordinal decoding. "
                + coral_note)
        elif key == "xgb_featratio":
            train_r = add_ratio_features(train_raw)
            feats = raw_features + ["so2_free_over_total", "alcohol_over_density",
                                    "volatile_over_chlorides"]
            oof = oof_predictions(make_xgb_reg, train_r.to_numpy(dtype=np.float64),
                                  y, fold_ids)
            log_variant(
                key, "gbm", oof, feats,
                {"objective": "reg:squarederror",
                 "extra_features": "free/total SO2, alcohol/density, "
                                   "volatile/chlorides (denominators asserted "
                                   "strictly positive at build time; train "
                                   "mins total SO2 6.0, chlorides 0.012, "
                                   "density 0.99064; test mins 5.0, 0.038, "
                                   "0.99242)",
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Feature factor only: chemistry ratios targeting the top "
                "collinear pairs (|r|: free vs total SO2 0.709, volatile vs "
                "citric 0.66, fixed vs citric 0.61). No fold-local fitting "
                "needed (ratios are unsupervised).")
        elif key == "xgb_targetenc":
            feat_names = (raw_features
                          + [f"digit_{c}" for c in ENC_COLS]
                          + [f"enc_{c}" for c in ENC_COLS])
            # One augmented matrix PER outer fold: fold f's model trains and
            # scores on features encoded only from folds != f (training rows
            # inner-CV encoded within the training folds, held-out rows from
            # training-fold bucket means). A single shared X_aug would let
            # later folds' encodings overwrite earlier folds' rows and leak
            # same-fold validation labels into training features (review
            # BLOCKER-1).
            oof = np.full(len(y), np.nan, dtype=np.float64)
            for fold in fold_keys:
                held_out = fold_ids == fold
                tr_feats, va_feats = fold_local_target_features(
                    frame_rows(train_raw, ~held_out), y[~held_out],
                    frame_rows(train_raw, held_out))
                X_tr = np.hstack([
                    frame_rows(train_raw, ~held_out).to_numpy(dtype=np.float64),
                    tr_feats])
                X_va = np.hstack([
                    frame_rows(train_raw, held_out).to_numpy(dtype=np.float64),
                    va_feats])
                oof[held_out] = make_xgb_reg().fit(X_tr, y[~held_out]).predict(X_va)
            log_variant(
                key, "gbm", oof, feat_names,
                {"objective": "reg:squarederror",
                 "extra_features": f"fold-local bucket-digit + smoothed target "
                                   f"encodings for {ENC_COLS} (inner 5-fold "
                                   "within each training fold, smoothing 10.0)",
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Feature factor only: leak-safe fold-local target encodings + "
                "quintile bucket digits, with a per-fold augmented matrix: "
                "fold f's model trains and scores on features encoded only "
                "from folds != f (training rows inner-CV encoded, held-out "
                "rows from training-fold bucket means). An earlier revision "
                "shared one X_aug across folds and leaked folds 0-3 "
                "(review BLOCKER-1); fixed here and the whole suite rerun.")
        elif key == "xgb_de":
            log_variant(
                key, "gbm", oof_xgb, raw_features,
                {"objective": "reg:squarederror",
                 "threshold_optimizer": "scipy differential_evolution (nested "
                                        "OOF; cma package not installed -> "
                                        "mandate's scipy fallback, maxiter 60, "
                                        "popsize 12, sobol init, rng seed 42)"},
                "Optimizer factor only: identical control OOF scores, only the "
                "nested cutoff optimizer changes (differential_evolution vs "
                "Nelder-Mead). Powell was not needed as a secondary fallback.",
                fit_fn=fit_cutoffs_differential_evolution)
        elif key == "xgb_clip38":
            log_variant(
                key, "gbm", np.clip(oof_xgb, 3.0, 8.0), raw_features,
                {"objective": "reg:squarederror",
                 "prediction_clipping": "[3, 8] before thresholding",
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Decoding-prep factor only: clip to [3,8] before thresholding. "
                "Squared-error XGBoost leaf values are convex combinations of "
                "train targets in [3,8], so clipping is expected to be a "
                "bit-identical no-op and delta 0 is the finding.")
        elif key == "blend_equal":
            oof = (oof_xgb + oof_lgbm + oof_cat) / 3.0
            log_variant(
                key, "ensemble", oof, raw_features,
                {"members": ["xgb reg", "lgbm", "catboost"],
                 "weights": [1 / 3, 1 / 3, 1 / 3],
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Blending factor only: equal-weight average of the three raw-"
                "feature GBM OOF scores (the same OOF tables the family "
                "ablations logged).")
        elif key == "blend_oofw":
            oof = np.full(len(y), np.nan, dtype=np.float64)
            per_fold_w: dict[int, list[float]] = {}
            stack = np.column_stack([oof_xgb, oof_lgbm, oof_cat])
            for fold in fold_keys:
                held_out = fold_ids == fold
                w, _ = nnls(stack[~held_out],
                            y[~held_out] - float(y[~held_out].mean()))
                w = np.where(w > 0, w, 0.0)
                w = w / w.sum() if w.sum() > 0 else np.ones(3) / 3.0
                per_fold_w[fold] = [float(v) for v in w]
                oof[held_out] = stack[held_out] @ w
            log_variant(
                key, "ensemble", oof, raw_features,
                {"members": ["xgb reg", "lgbm", "catboost"],
                 "weights_by_fit_fold": per_fold_w,
                 "weight_fitter": "NNLS on training folds only (non-negative, "
                                  "renormalized to sum 1)",
                 "threshold_optimizer": "Nelder-Mead (nested OOF, honest)"},
                "Blending factor only: OOF-weighted blend with weights fit by "
                "NNLS on the training folds' OOF rows per frozen fold (never "
                "the held-out fold), then nested NM cutoffs.")
        else:
            raise ValueError(f"unknown variant {key!r}")

    for key in order:
        if selected is not None and key not in selected:
            continue
        define_variant(key)

    total_runtime = round(time.perf_counter() - t0, 3)
    print(f"\nall variants done in {total_runtime}s")

    # ---------------- best candidate submission ----------------
    if args.skip_best:
        print("(--skip-best: submission stage skipped)")
        return 0

    accepted_rows = [r for r in leaderboard
                     if r["accepted"] and r["run_id"] != "step4_control_xgb"]
    if accepted_rows:
        best = max(accepted_rows, key=lambda r: r["oof"])
        best_key = best["run_id"].removeprefix("step4_")
        best_source = f"{best['run_id']} (accepted single-factor ablation)"
    else:
        best_key = "control_xgb"
        best_source = ("control_xgb / step3_xgb_nm path: no ablation cleared the "
                       "nested OOF + bootstrap bar")

    # Refit the winning pipeline on the full train set and map test through the
    # variant's full-OOF NM cutoffs (fit on train OOF only; test never seen).
    best_row = next(r for r in leaderboard if r["run_id"] == f"step4_{best_key}")
    full_cuts = np.asarray(best_row["full_cuts"], dtype=np.float64)
    opt_word = best_row["optimizer_short"]
    best_full_ok = bool(best_row["full_ok"])
    if best_key in ("control_xgb", "xgb_clip38"):
        test_scores = make_xgb_reg().fit(X_raw, y).predict(X_test_raw)
        if best_key == "xgb_clip38":
            test_scores = np.clip(test_scores, 3.0, 8.0)
        members_for_best = None
    elif best_key == "lgbm_nm":
        test_scores = np.asarray(
            make_lgbm_reg().fit(X_raw, y).predict(X_test_raw), dtype=np.float64)
        members_for_best = None
    elif best_key == "cat_nm":
        test_scores = make_cat_reg().fit(X_raw, y).predict(X_test_raw)
        members_for_best = None
    elif best_key == "xgb_ev":
        test_scores = multiclass_ev_oof(X_raw, y, X_test_raw)
        members_for_best = None
    elif best_key == "xgb_coral":
        test_scores, _ = coral_oof(X_raw, y, X_test_raw)
        members_for_best = None
    elif best_key == "xgb_featratio":
        test_scores = make_xgb_reg().fit(
            add_ratio_features(train_raw).to_numpy(dtype=np.float64), y).predict(
            add_ratio_features(test_raw).to_numpy(dtype=np.float64))
        members_for_best = None
    elif best_key == "xgb_targetenc":
        tr_feats, te_feats = fold_local_target_features(train_raw, y, test_raw)
        X_aug_tr = np.hstack([train_raw.to_numpy(dtype=np.float64), tr_feats])
        X_aug_te = np.hstack([test_raw.to_numpy(dtype=np.float64), te_feats])
        test_scores = make_xgb_reg().fit(X_aug_tr, y).predict(X_aug_te)
        members_for_best = None
    elif best_key in ("blend_equal", "blend_oofw"):
        members = [make_xgb_reg().fit(X_raw, y).predict(X_test_raw),
                   np.asarray(make_lgbm_reg().fit(X_raw, y).predict(X_test_raw),
                              dtype=np.float64),
                   make_cat_reg().fit(X_raw, y).predict(X_test_raw)]
        if best_key == "blend_equal":
            w = np.ones(3) / 3.0
        else:
            stack = np.column_stack([oof_xgb, oof_lgbm, oof_cat])
            w, _ = nnls(stack, y - float(y.mean()))
            w = w / w.sum() if w.sum() > 0 else np.ones(3) / 3.0
        members_for_best = [float(v) for v in w]
        test_scores = np.column_stack(members) @ w
    else:  # xgb_de reuses control model; covered above via control fallback
        test_scores = make_xgb_reg().fit(X_raw, y).predict(X_test_raw)
        members_for_best = None

    if not np.all(np.isfinite(test_scores)):
        print("FATAL: non-finite test scores", file=sys.stderr)
        return 1
    sub_labels = apply_cutoffs(test_scores, full_cuts)

    best_dir = args.runs_dir / "step4_best"
    best_metrics = best_dir / "metrics.json"
    if best_metrics.exists() and not args.overwrite:
        print(f"refusing to touch existing {best_metrics}; pass --overwrite to "
              "regenerate the whole artifact pair", file=sys.stderr)
        return 1
    best_dir.mkdir(parents=True, exist_ok=True)
    submission_path = best_dir / "submission.csv"
    pd.DataFrame({"id": test["id"].to_numpy(),
                  "quality": sub_labels.astype(np.int64)}).to_csv(
        submission_path, index=False)
    print(f"wrote {submission_path} (label counts "
          f"{dict(sorted(pd.Series(sub_labels).value_counts().items()))})")

    # Gate the submission (AGENTS.md) BEFORE writing the best record.
    sub_validate = load_root_module("validate_submission")
    rc = sub_validate.main(["--submission", str(submission_path),
                            "--train", str(DATA_DIR / "train.csv")])
    if rc != 0:
        print(f"validate_submission FAILED on {submission_path} (exit {rc})",
              file=sys.stderr)
        return rc

    best_oof_eval = evaluate_out_of_fold(y, best_row["nested_pred"],
                                         labels=LABELS_LIST, fold_ids=fold_ids)
    best_delta = paired_bootstrap_qwk_difference(y, best_row["nested_pred"],
                                                 ref_pred, labels=LABELS_LIST)
    best_notes = (
        f"Best step-4 candidate: {best_source}. Submission pipeline: full-train "
        f"refit of the winning variant ({best_key}), mapped through the variant's "
        f"full-OOF {opt_word} cutoffs (fit on train OOF only; test never used "
        f"by the optimizer). Headline nested OOF QWK is the same honest nested "
        f"regime as the ablation records. "
        f"delta_vs_step3 point {best_delta['point_estimate']:+.6f}, CI95 "
        f"[{best_delta['ci_low']:+.6f}, {best_delta['ci_high']:+.6f}]. "
        f"{base_notes_common} Fractional-cutoff warning expected and disclosed.")
    run_schema.write_metrics({
        "run_id": "step4_best",
        "model_family": best_row["family"],
        "params": {"best_variant": best_key,
                   "submission_refit": "full train.csv",
                   "submission_cutoffs": f"full-OOF {opt_word} (train OOF only)",
                   "blend_weights": members_for_best},
        "seed": SEED,
        "labels": LABELS_LIST,
        "cutoffs": [float(c) for c in full_cuts],
        "oof_qwk": best_oof_eval["qwk"],
        "fold_qwk": best_oof_eval["fold_qwk"],
        "fold_n": best_oof_eval["fold_n"],
        "n_folds": len(fold_keys),
        "n_train": int(len(y)),
        "n_val": int(len(y)),
        "features": best_row["features"],
        "dataset": "data/train.csv",
        "git_commit": commit,
        "split_sha256": split_sha,
        "runtime_seconds": total_runtime,
        "full_oof_nm_oof_qwk": best_row.get("full_oof_qwk", best_oof_eval["qwk"]),
        "full_oof_nm_cutoffs": [float(c) for c in full_cuts],
        "full_oof_nm_clean": best_full_ok,
        "bootstrap_ci95": [float(best_delta["ci_low"]), float(best_delta["ci_high"])],
        "validation_passed": True,
        "notes": best_notes,
    }, run_dir=best_dir, overwrite=args.overwrite)
    print(f"wrote {best_metrics}")

    # ---------------- leaderboard ----------------
    print("\nstep-4 leaderboard (oof_qwk = honest nested OOF; delta vs step3):")
    print(f"{'run_id':<20} {'nested':>8} {'delta':>9} {'CI95 low':>9} verdict")
    for row in sorted(leaderboard, key=lambda r: r["oof"], reverse=True):
        if row["run_id"] == "step4_control_xgb":
            print(f"{row['run_id']:<20} {row['oof']:>8.6f} {row['delta']:>+9.6f} "
                  f"{row['ci'][0]:>+9.6f} control")
        else:
            print(f"{row['run_id']:<20} {row['oof']:>8.6f} {row['delta']:>+9.6f} "
                  f"{row['ci'][0]:>+9.6f} {'ACCEPTED' if row['accepted'] else 'rejected'}")
    print(f"\nbest -> {best_source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
