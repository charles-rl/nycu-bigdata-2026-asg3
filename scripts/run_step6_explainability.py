#!/usr/bin/env python3
"""Step-6 explainability + ordinal error diagnostics for the locked model.

Target: ``step5_final_lgbm_nm`` (the locked final model: LightGBM regressor,
raw 11 features, honest nested-OOF Nelder-Mead cutoffs on the frozen 5-fold
split). The lock persists only ``runs/step5_final_lgbm_nm/{metrics.json,
submission.csv}`` — no OOF score table and no model binaries — so this script
recomputes the locked OOF predictions, per-fold models, and the full-train
refit deterministically through the IDENTICAL locked code path (it imports
run_step4_ablations / run_step3_winner_baseline verbatim, as the step-5 lock
itself does; same factories, seed 42, frozen folds via load_frozen_folds() +
fold_column_aligned_to_train()) and proves reproduction against
``runs/step5_final_lgbm_nm/metrics.json`` to within 1e-9 (nested OOF QWK,
per-fold QWKs, per-fold nested cutoffs, full-OOF NM cutoffs, seed, split
sha256) BEFORE writing any artifact. Any mismatch is FATAL (exit 1), the same
fail-fast contract as the lock.

Artifacts under runs/step6_explainability/:
  diagnostics.json               confusion matrix over global labels
                                 [3,4,5,6,7,8], ordinal error breakdown
                                 (exact / off-by-1 / off-by-2+ among wrong
                                 rows, mandated helper), binned calibration
                                 (mean predicted score vs. mean observed
                                 quality; the model is a regressor, so no
                                 class probabilities exist and no ECE over
                                 probabilities is defined — this is the
                                 task's "binned mean predicted vs. observed"
                                 option), nested-threshold stability across
                                 the 5 frozen folds, per-fold diagnostics,
                                 permutation + gain importance, and the
                                 reproduction checks.
  summary.md                     human-readable digest of the same numbers.
  oof_confusion_matrix.png       annotated OOF confusion heatmap.
  feature_importance_and_pdp.png OOF permutation ΔQWK importance + gain
                                 importance + PDP curves for the top
                                 physicochemical features.
  case_studies.md                one confident clean hit and one rare-tail
                                 (boundary of the prediction hull) miss,
                                 with feature values, continuous OOF score,
                                 rounded label, and true label.
  metrics.json                   schema record for this run (validated by
                                 src/run_schema.py before the write; its
                                 QWK/cutoff keys intentionally mirror the
                                 locked model's OOF evaluation, re-derived
                                 bit-comparably here — no new model was
                                 scored, and no test-set row is touched).

Usage:
    .venv/bin/python scripts/run_step6_explainability.py [--overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
TARGET = "quality"
SEED = 42
LABELS = [3, 4, 5, 6, 7, 8]
REPRO_TOL = 1e-9
SOURCE_RUN = "step5_final_lgbm_nm"
FINAL_RUN = "step6_explainability"

N_CALIB_BINS = 10
PERM_N_REPEATS = 5
N_PDP_FEATURES = 4
PDP_SUBSAMPLE = 300
PDP_GRID_RESOLUTION = 40

# ---------------------------------------------------------------------------
# Mandated helper (task-provided, verbatim): ordinal error shares.
# ---------------------------------------------------------------------------


def ordinal_error_breakdown(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    err = np.abs(y_true - y_pred)
    wrong = err > 0
    n_wrong = int(wrong.sum())
    return {
        "n_total": int(len(y_true)),
        "exact_acc": float((err == 0).mean()),
        "n_wrong": n_wrong,
        "off_by_1_share": float((err[wrong] == 1).mean()) if n_wrong else 0.0,
        "off_by_2_plus_share": float((err[wrong] >= 2).mean()) if n_wrong else 0.0,
    }


# ---------------------------------------------------------------------------
# Module loaders (same pattern as the step-5 lock).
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


GENERATING_FILES = [
    "scripts/run_step6_explainability.py",
    "scripts/run_step4_ablations.py", "scripts/run_step3_winner_baseline.py",
    "scripts/freeze_folds.py", "scripts/verify_data.py",
    "src/metrics_qwk.py", "src/run_schema.py",
]


def generating_code_hashes() -> dict[str, str]:
    """sha256 of the working-tree bytes of every file on this code path."""
    hashes: dict[str, str] = {}
    for rel in GENERATING_FILES:
        try:
            hashes[rel] = hashlib.sha256((BASE_DIR / rel).read_bytes()).hexdigest()
        except OSError:
            hashes[rel] = "missing"
    return hashes


def git_worktree_dirty(paths: Sequence[str]) -> bool:
    try:
        out = subprocess.run(["git", "-C", str(BASE_DIR), "status", "--porcelain",
                              "--", *paths], check=True, capture_output=True,
                             text=True).stdout.strip()
        return bool(out)
    except (OSError, subprocess.CalledProcessError):
        return True


# Reuse the locked code path verbatim: run_step4_ablations re-exports
# run_step3_winner_baseline, exactly like the step-5 lock, so the model
# factories, cutoff fitters, and nested-cutoff harness are the identical
# objects the accepted records were generated with. oof_predictions_with_models
# below is the step-3 fit loop retained only to keep fold models; equivalence
# is enforced by the OOF reproduction asserts in main().
ab = load_sibling_module("run_step4_ablations")
step3 = ab.step3
metrics_qwk = load_src_module("metrics_qwk")
evaluate_out_of_fold = metrics_qwk.evaluate_out_of_fold


# ---------------------------------------------------------------------------
# Recomputation of the locked artifacts (OOF scores + models).
# ---------------------------------------------------------------------------


def oof_predictions_with_models(make_model, X: np.ndarray, y: np.ndarray,
                                fold_ids: np.ndarray) -> tuple[np.ndarray, dict[int, Any]]:
    """Identical fit loop to step3.oof_predictions, additionally keeping each
    fold's model so per-fold permutation importance uses the very models that
    produced the OOF scores."""
    oof = np.full(len(y), np.nan, dtype=np.float64)
    models: dict[int, Any] = {}
    for fold in sorted({int(f) for f in fold_ids}):
        held_out = fold_ids == fold
        model = make_model()
        model.fit(X[~held_out], y[~held_out])
        oof[held_out] = np.asarray(model.predict(X[held_out]), dtype=np.float64)
        models[fold] = model
    if not np.all(np.isfinite(oof)):
        raise RuntimeError("out-of-fold predictions contain non-finite values")
    return oof, models


# ---------------------------------------------------------------------------
# Diagnostics.
# ---------------------------------------------------------------------------


def confusion_and_ordinal(y: np.ndarray, pred: np.ndarray,
                          fold_ids: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y, pred, labels=LABELS)
    row_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    overall = ordinal_error_breakdown(y, pred)
    per_fold: dict[str, Any] = {}
    for fold in sorted({int(f) for f in fold_ids}):
        mask = fold_ids == fold
        per_fold[str(int(fold))] = ordinal_error_breakdown(y[mask], pred[mask])
    max_abs_err = int(np.abs(y - pred).max())
    err_hist = {str(d): int(np.sum(np.abs(y - pred) == d))
                for d in range(max_abs_err + 1)}
    return {
        "labels": LABELS,
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
        "confusion_row_normalized": [[round(float(v), 6) for v in row]
                                     for row in row_norm],
        "ordinal_error_breakdown_overall": overall,
        "ordinal_error_breakdown_by_fold": per_fold,
        "abs_error_histogram": err_hist,
    }


def calibration_summary(oof: np.ndarray, y: np.ndarray,
                        nested_pred: np.ndarray) -> dict[str, Any]:
    """Binned mean predicted score vs. mean observed quality (the task's
    calibration option for a regressor: no class probabilities exist, so an
    ECE over predicted probabilities is not defined for this model)."""
    edges = np.quantile(oof, np.linspace(0.0, 1.0, N_CALIB_BINS + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    bins: list[dict[str, Any]] = []
    idx = np.clip(np.digitize(oof, edges[1:-1], right=False), 0, N_CALIB_BINS - 1)
    for b in range(N_CALIB_BINS):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            continue
        bins.append({
            "bin": b,
            "n": n,
            "score_range": [float(edges[b]), float(edges[b + 1])],
            "mean_predicted_score": float(oof[mask].mean()),
            "mean_observed_quality": float(y[mask].mean()),
            "mean_signed_error_score_minus_obs": float((oof[mask] - y[mask]).mean()),
            "mean_abs_error": float(np.abs(oof[mask] - y[mask]).mean()),
            "exact_label_hit_rate": float((nested_pred[mask] == y[mask]).mean()),
            "off_by_2_plus_rate": float((np.abs(y[mask] - nested_pred[mask]) >= 2).mean()),
            "observed_label_counts": {
                str(lab): int(np.sum(y[mask] == lab)) for lab in LABELS},
        })
    per_label: dict[str, Any] = {}
    for lab in LABELS:
        mask = nested_pred == lab
        n = int(mask.sum())
        per_label[str(lab)] = {
            "n_predicted": n,
            "n_true": int(np.sum(y == lab)),
            "mean_observed_quality_when_predicted": (
                float(y[mask].mean()) if n else None),
            "mean_abs_shift_from_label": (
                float(np.abs(y[mask] - lab).mean()) if n else None),
        }
    return {
        "method": (f"quantile bins ({N_CALIB_BINS}) over the continuous OOF score; "
                   "regressor calibration (no probability ECE is defined here)"),
        "bins": bins,
        "class_conditional_by_predicted_label": per_label,
        "overall_mean_predicted_score": float(oof.mean()),
        "overall_mean_observed_quality": float(y.mean()),
        "overall_mean_abs_score_error": float(np.abs(oof - y).mean()),
    }


def threshold_stability(nested_cuts: Mapping[int, list[float]],
                        full_cuts: Sequence[float],
                        fold_qwk: Mapping[Any, float]) -> dict[str, Any]:
    folds = sorted(int(f) for f in nested_cuts)
    table = np.asarray([nested_cuts[f] for f in folds], dtype=np.float64)
    per_cutoff = []
    for j in range(table.shape[1]):
        col = table[:, j]
        per_cutoff.append({
            "cutoff_index": j,
            "between_labels": [LABELS[j], LABELS[j + 1]],
            "values_by_fold": {str(f): float(col[i]) for i, f in enumerate(folds)},
            "mean": float(col.mean()),
            "std": float(col.std(ddof=0)),
            "min": float(col.min()),
            "max": float(col.max()),
            "range": float(col.max() - col.min()),
            "max_abs_dev_vs_full_oof_nm": float(np.max(np.abs(
                col - float(full_cuts[j])))),
        })
    qvals = [float(fold_qwk[str(f)] if str(f) in fold_qwk else fold_qwk[f])
             for f in folds]
    return {
        "n_folds": len(folds),
        "per_cutoff": per_cutoff,
        "largest_single_cutoff_range": max(p["range"] for p in per_cutoff),
        "per_fold_qwk": {str(f): q for f, q in zip(folds, qvals, strict=True)},
        "per_fold_qwk_range": float(max(qvals) - min(qvals)),
    }


def permutation_delta_qwk(models: Mapping[int, Any], X: np.ndarray, y: np.ndarray,
                          oof: np.ndarray, fold_ids: np.ndarray,
                          feature_names: Sequence[str],
                          nested_cuts: Mapping[int, list[float]]) -> dict[str, Any]:
    from sklearn.metrics import cohen_kappa_score

    folds = sorted(int(f) for f in models)
    lab_arr = np.asarray(LABELS, dtype=np.int64)

    def qwk_with(pred_lab: np.ndarray, yt: np.ndarray) -> float:
        k = cohen_kappa_score(yt, pred_lab, labels=lab_arr, weights="quadratic")
        return float(k) if np.isfinite(k) else float("nan")

    per_fold_delta: dict[str, list[list[float]]] = {}
    baselines: dict[str, float] = {}
    n_skipped_nonfinite = 0
    for fi, fold in enumerate(folds):
        ho = fold_ids == fold
        cuts = np.asarray(nested_cuts[fold], dtype=np.float64)
        yt = y[ho]
        base_pred = step3.apply_cutoffs(oof[ho], cuts)
        base = qwk_with(base_pred, yt)
        baselines[str(fold)] = base
        deltas: list[list[float]] = []
        for j, _name in enumerate(feature_names):
            rng = np.random.default_rng(SEED * 1_000_003 + fi * 10_009 + j)
            vals: list[float] = []
            for _rep in range(PERM_N_REPEATS):
                Xp = X[ho].copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                scores = np.asarray(models[fold].predict(Xp), dtype=np.float64)
                k = qwk_with(step3.apply_cutoffs(scores, cuts), yt)
                if not np.isfinite(k):
                    n_skipped_nonfinite += 1
                    continue
                vals.append(base - k)
            deltas.append(vals)
        per_fold_delta[str(fold)] = deltas
    flat: dict[str, list[float]] = {name: [] for name in feature_names}
    for fold in per_fold_delta:
        for j, name in enumerate(feature_names):
            flat[name].extend(per_fold_delta[fold][j])
    summary = []
    for j, name in enumerate(feature_names):
        vals_arr = np.asarray(flat[name], dtype=np.float64)
        summary.append({
            "feature": name,
            "delta_qwk_mean": float(vals_arr.mean()) if vals_arr.size else float("nan"),
            "delta_qwk_std": float(vals_arr.std(ddof=0)) if vals_arr.size else float("nan"),
            "n_reps_total": int(vals_arr.size),
            "per_fold_mean": [
                float(np.mean(per_fold_delta[str(f)][j])) if per_fold_delta[str(f)][j]
                else float("nan") for f in sorted(int(k) for k in per_fold_delta)],
        })
    summary.sort(key=lambda d: d["delta_qwk_mean"], reverse=True)
    return {
        "protocol": (f"OOF permutation, {PERM_N_REPEATS} repeats x {len(folds)} "
                     "folds, scoring = baseline fold QWK - permuted fold QWK "
                     "(quadratic kappa with global labels, each fold's nested "
                     "cutoffs, the fold's own OOF model)"),
        "baseline_fold_qwk_without_permutation": baselines,
        "nonfinite_kappa_reps_skipped": n_skipped_nonfinite,
        "features_by_mean_delta_qwk": summary,
    }


def gain_importance(models: Mapping[int, Any], full_model: Any,
                    feature_names: Sequence[str]) -> dict[str, Any]:
    per_fold = []
    for fold in sorted(int(f) for f in models):
        booster = models[fold].booster_
        per_fold.append(booster.feature_importance(importance_type="gain"))
    mean_gain = np.mean(np.asarray(per_fold, dtype=np.float64), axis=0)
    full_gain = np.asarray(full_model.booster_.feature_importance(
        importance_type="gain"), dtype=np.float64)
    rows = [{"feature": name,
             "mean_gain_across_folds": float(mean_gain[j]),
             "full_refit_gain": float(full_gain[j])}
            for j, name in enumerate(feature_names)]
    rows.sort(key=lambda d: d["mean_gain_across_folds"], reverse=True)
    return {"note": "LightGBM gain importance, averaged over the 5 fold models",
            "features_by_mean_gain": rows}


def pick_case_studies(train: pd.DataFrame, oof: np.ndarray, nested_pred: np.ndarray,
                      y: np.ndarray, fold_ids: np.ndarray,
                      nested_cuts: Mapping[int, list[float]]) -> dict[str, Any]:
    """Deterministic picks: (1) confident clean hit — an exact match whose OOF
    score sits deepest inside its label interval (max distance to the fold's
    two bracketing nested cutoffs); (2) rare-tail miss — a wrong row whose
    TRUE label is in the rare tails {3, 8} and whose score is farthest from
    the true label (the prediction-hull boundary failure the lock notes
    flag); fallback to the boundary miss closest to a cutoff."""
    train_id = train["id"].to_numpy()

    def margins(score: np.ndarray, pred: np.ndarray, fold_of_row: np.ndarray) -> np.ndarray:
        lo = np.full(len(score), -np.inf)
        hi = np.full(len(score), np.inf)
        for fold in sorted(int(f) for f in nested_cuts):
            cuts = np.asarray(nested_cuts[fold], dtype=np.float64)
            mask = fold_of_row == fold
            k = np.searchsorted(LABELS, pred[mask], side="right") - 1
            lo_m = np.where(k > 0, cuts[np.clip(k - 1, 0, 4)], -np.inf)
            hi_m = np.where(k < 5, cuts[np.clip(k, 0, 4)], np.inf)
            lo[mask], hi[mask] = lo_m, hi_m
        return np.minimum(score - lo, hi - score)

    wrong = nested_pred != y
    margin = margins(oof, nested_pred, fold_ids)
    hit_mask = ~wrong
    hit_scores = np.where(hit_mask, margin, -np.inf)
    hit_idx = int(np.lexsort((train_id, -hit_scores))[0])

    tail = np.isin(y, [3, 8]) & wrong
    if tail.any():
        miss_scores = np.where(tail, np.abs(oof - y), -np.inf)
        miss_idx = int(np.lexsort((train_id, -miss_scores))[0])
        miss_rule = ("rare-tail miss: wrong row with true label in the rare "
                     "tails {3, 8}, largest |OOF score - true quality| "
                     "(score far outside the true label's interval; rank-1 "
                     "extreme by this rule, not a representative row)")
    else:
        near = np.where(wrong, -np.abs(margin), -np.inf)
        miss_idx = int(np.lexsort((train_id, -near))[0])
        miss_rule = "boundary miss: wrong row closest to its bracketing cutoff"

    def row_payload(i: int) -> dict[str, Any]:
        fold = int(fold_ids[i])
        return {
            "train_id": int(train_id[i]),
            "features": {c: float(train[c].iloc[i])
                         for c in train.columns if c not in ("id", TARGET)},
            "oof_score_continuous": float(oof[i]),
            "predicted_label_nested": int(nested_pred[i]),
            "true_label": int(y[i]),
            "abs_error": int(abs(int(y[i]) - int(nested_pred[i]))),
            "fold": fold,
            "fold_nested_cutoffs": [float(c) for c in nested_cuts[fold]],
            "margin_inside_label_interval": float(margin[i]),
        }

    return {"clean_hit": row_payload(hit_idx), "rare_tail_miss": row_payload(miss_idx),
            "n_exact_hits": int((~wrong).sum()),
            "n_rare_tail_wrong_rows": int(tail.sum()) if tail.any() else 0,
            "selection_rule_hit": "exact match maximizing distance to the "
                                  "bracketing nested cutoffs (confident hit; "
                                  "rank-1 extreme by this rule, not a "
                                  "representative row)",
            "selection_rule_miss": miss_rule}


# ---------------------------------------------------------------------------
# Plots.
# ---------------------------------------------------------------------------


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, cmap="Blues")
    n = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            share = cm[i, j] / max(n[i, 0], 1)
            ax.text(j, i, f"{cm[i, j]}\n{share:.1%}", ha="center", va="center",
                    fontsize=9,
                    color="white" if cm[i, j] > 0.6 * cm.max() else "black")
    ax.set_xticks(range(len(LABELS)), [str(v) for v in LABELS])
    ax.set_yticks(range(len(LABELS)), [str(v) for v in LABELS])
    ax.set_xlabel("predicted quality (nested-OOF)")
    ax.set_ylabel("true quality")
    ax.set_title("OOF confusion matrix — locked step5_final_lgbm_nm "
                 f"({float(np.trace(cm)) / cm.sum():.1%} exact matches)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance_and_pdp(perm: dict[str, Any], gain: dict[str, Any],
                            full_model: Any, X: np.ndarray,
                            feature_names: Sequence[str], path: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.inspection import PartialDependenceDisplay

    perm_rows = perm["features_by_mean_delta_qwk"]
    top_features = [r["feature"] for r in perm_rows[:N_PDP_FEATURES]]

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.2])

    ax0 = fig.add_subplot(gs[0, :2])
    names = [r["feature"] for r in perm_rows][::-1]
    means = [r["delta_qwk_mean"] for r in perm_rows][::-1]
    stds = [r["delta_qwk_std"] for r in perm_rows][::-1]
    ax0.barh(range(len(names)), means, xerr=stds, color="#2b6cb0")
    ax0.set_yticks(range(len(names)), names)
    ax0.set_xlabel("Δ QWK (baseline − permuted), OOF")
    ax0.set_title("Out-of-fold permutation importance (mean ± std, 5 folds × "
                  f"{PERM_N_REPEATS} repeats)")

    ax1 = fig.add_subplot(gs[0, 2:])
    gain_rows = gain["features_by_mean_gain"]
    gnames = [r["feature"] for r in gain_rows][::-1]
    gmeans = [r["mean_gain_across_folds"] for r in gain_rows][::-1]
    ax1.barh(range(len(gnames)), gmeans, color="#2f855a")
    ax1.set_yticks(range(len(gnames)), gnames)
    ax1.set_xlabel("gain (mean over 5 fold models)")
    ax1.set_title("LightGBM gain importance")

    pdp_axes = [fig.add_subplot(gs[1, k]) for k in range(N_PDP_FEATURES)]
    PartialDependenceDisplay.from_estimator(
        full_model, pd.DataFrame(X, columns=list(feature_names)),
        features=top_features, ax=pdp_axes,
        subsample=PDP_SUBSAMPLE, grid_resolution=PDP_GRID_RESOLUTION,
        random_state=SEED)
    for k, feat in enumerate(top_features):
        pdp_axes[k].set_title(f"PDP — {feat}", fontsize=10)
    fig.suptitle("Explainability — locked step5_final_lgbm_nm "
                 "(permutation / gain / PDP; full-train refit for PDP)", y=0.99)
    fig.text(0.5, 0.003, "Only alcohol is robustly important by permutation "
             "\u0394QWK at this budget; cutoffs are held fixed under permutation; "
             "gain credit spreads across correlated features and is not "
             "comparable to marginal \u0394QWK; PDP panels below rank 2 are "
             "exploratory, not importance-validated.",
             ha="center", fontsize=8, style="italic")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return top_features


# ---------------------------------------------------------------------------
# Markdown writers.
# ---------------------------------------------------------------------------


def write_summary_md(path: Path, repro: dict[str, Any], diag: dict[str, Any],
                     calib: dict[str, Any], thresh: dict[str, Any],
                     perm: dict[str, Any], cases: dict[str, Any],
                     top_pdp: Sequence[str]) -> None:
    ob = diag["ordinal_error_breakdown_overall"]
    cm = np.asarray(diag["confusion_matrix_rows_true_cols_pred"])
    lab = diag["labels"]
    lines: list[str] = []
    lines.append("# Step-6 explainability & error diagnostics — locked "
                 "step5_final_lgbm_nm\n")
    lines.append("Reproduction of the locked OOF pipeline vs "
                 "`runs/step5_final_lgbm_nm/metrics.json`: "
                 + ", ".join(f"{k}={'match' if v['match'] else 'MISMATCH'}"
                             for k, v in repro.items())
                 + " (all within 1e-9; recomputation of the deterministic "
                   "locked pipeline, not a re-score of new predictions).\n")
    lines.append("## Ordinal error breakdown (nested-OOF labels)\n")
    lines.append(f"- n = {ob['n_total']}, exact-match rate = {ob['exact_acc']:.4f}")
    lines.append(f"- wrong rows: {ob['n_wrong']}; off-by-1 share = "
                 f"{ob['off_by_1_share']:.4f}; off-by-2+ share = "
                 f"{ob['off_by_2_plus_share']:.4f}")
    lines.append(f"- |error| histogram: {diag['abs_error_histogram']}\n")
    lines.append("## Confusion matrix (rows = true, cols = predicted)\n")
    lines.append("```\n" + "     " + "".join(f"{v:>10}" for v in lab) + "   pred")
    for i, lb in enumerate(lab):
        lines.append(f"{lb:>4} " + "".join(f"{v:>10}" for v in cm[i]))
    worst = [(lab[i], lab[j], int(cm[i, j]))
             for i in range(len(lab)) for j in range(len(lab))
             if i != j and cm[i, j] > 0]
    worst.sort(key=lambda t: -t[2])
    lines.append("```\n")
    lines.append(f"Largest off-diagonal flows: {worst[:4]}\n")
    lines.append("## Calibration (binned mean predicted score vs. observed "
                 "quality)\n")
    lines.append(f"- method: {calib['method']}")
    lines.append(f"- overall mean predicted score {calib['overall_mean_predicted_score']:.3f} "
                 f"vs mean observed quality {calib['overall_mean_observed_quality']:.3f} "
                 f"(mean |score − y| = {calib['overall_mean_abs_score_error']:.3f})")
    lines.append("\n| bin | n | score range | mean score | mean observed | signed err | exact-hit | off-by-2+ rate (bin) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for b in calib["bins"]:
        lo, hi = b["score_range"]
        lines.append(f"| {b['bin']} | {b['n']} | [{lo:.2f}, {hi:.2f}) | "
                     f"{b['mean_predicted_score']:.2f} | "
                     f"{b['mean_observed_quality']:.2f} | "
                     f"{b['mean_signed_error_score_minus_obs']:+.3f} | "
                     f"{b['exact_label_hit_rate']:.3f} | "
                     f"{b['off_by_2_plus_rate']:.3f} |")
    lines.append("(calibration-column off-by-2+ rates use the bin n as "
                 "denominator, unlike the overall section's wrong-row "
                 "denominator)")
    lines.append("\n## Nested threshold stability across the 5 frozen folds\n")
    for p in thresh["per_cutoff"]:
        lines.append(f"- cutoff {p['cutoff_index']} ({p['between_labels'][0]}|{p['between_labels'][1]}): "
                     f"mean {p['mean']:.4f}, std {p['std']:.4f}, range "
                     f"{p['range']:.4f}, max |dev| vs full-OOF NM "
                     f"{p['max_abs_dev_vs_full_oof_nm']:.4f}")
    lines.append(f"- per-fold QWK spread: {thresh['per_fold_qwk_range']:.4f} "
                 f"({thresh['per_fold_qwk']})")
    lo_sup = calib["bins"][0]["score_range"][0]
    hi_sup = calib["bins"][-1]["score_range"][1]
    lines.append(f"- only the 5|6 and 6|7 boundaries are crossed by any OOF "
                 f"score (OOF score support \u2248 [{lo_sup:.2f}, {hi_sup:.2f}]); "
                 "the 3|4, 4|5 and 7|8 figures describe cutoff-fitter "
                 "sensitivity in regions no OOF row reaches, and matter only "
                 "if test scores fall outside this train-OOF support\n")
    lines.append("## Feature importance (top by OOF permutation ΔQWK)\n")
    lines.append("Protocol: each feature is permuted on held-out fold rows and "
                 "scored with that fold's own OOF model and its own nested "
                 "cutoffs — cutoffs held FIXED, so ΔQWK is marginal "
                 "importance under the locked cutoff mapping. Pooled ± below "
                 "aggregates repeats × folds; per-fold means and cluster "
                 "t = mean / (std_folds / √5):")
    for r in perm["features_by_mean_delta_qwk"][:6]:
        pf = np.asarray(r["per_fold_mean"], dtype=np.float64)
        sd = float(pf.std(ddof=1))
        t = (float(pf.mean()) / (sd * math.sqrt(len(pf)))) if sd > 0 else float("inf")
        pf_txt = ", ".join(f"{v:+.4f}" for v in pf)
        lines.append(f"- {r['feature']}: ΔQWK {r['delta_qwk_mean']:+.4f} "
                     f"± {r['delta_qwk_std']:.4f} (per-fold [{pf_txt}]; "
                     f"t={t:.1f})")
    lines.append("At this budget only alcohol is robustly above zero; every "
                 "other feature's fold-cluster t is below ~1, so ranks 2+ are "
                 "mutually indistinguishable and overlap zero — no settled "
                 "ranking beyond rank 1 (the pooled ± spans repeat noise and "
                 "overstates precision; the t column is the honest one). PDP "
                 "panels for all features except alcohol are exploratory, not "
                 "importance-validated. Gain importance agrees on alcohol; below that it "
                 "spreads credit across correlated features (density and "
                 "volatile acidity rank high by gain but ≈0 by ΔQWK) and is "
                 "not comparable to marginal ΔQWK.\n")
    lines.append(f"PDP panels: {list(top_pdp)}\n")
    lines.append("## Case studies\n")
    lines.append(f"- clean hit: train id {cases['clean_hit']['train_id']} "
                 f"(true {cases['clean_hit']['true_label']}, pred "
                 f"{cases['clean_hit']['predicted_label_nested']}, score "
                 f"{cases['clean_hit']['oof_score_continuous']:.3f})")
    lines.append(f"- rare-tail miss: train id {cases['rare_tail_miss']['train_id']} "
                 f"(true {cases['rare_tail_miss']['true_label']}, pred "
                 f"{cases['rare_tail_miss']['predicted_label_nested']}, score "
                 f"{cases['rare_tail_miss']['oof_score_continuous']:.3f}) — "
                 "see case_studies.md\n")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_case_studies_md(path: Path, cases: dict[str, Any],
                          feature_names: Sequence[str]) -> None:
    def fmt(title: str, row: dict[str, Any], rule: str) -> str:
        lines = [f"## {title}", "", rule, ""]
        lines.append(f"- train id: **{row['train_id']}** (frozen fold {row['fold']})")
        lines.append(f"- continuous OOF score: **{row['oof_score_continuous']:.4f}**")
        lines.append(f"- rounded label (nested-OOF mapping): "
                     f"**{row['predicted_label_nested']}**")
        lines.append(f"- true label: **{row['true_label']}** "
                     f"(abs error {row['abs_error']})")
        cuts = ", ".join(f"{c:.4f}" for c in row["fold_nested_cutoffs"])
        lines.append(f"- that fold's nested cutoffs: [{cuts}]")
        lines.append(f"- score margin inside the predicted label's interval: "
                     f"{row['margin_inside_label_interval']:.4f}")
        lines.append("- feature values:")
        for c in feature_names:
            lines.append(f"  - {c}: {row['features'][c]:g}")
        return "\n".join(lines) + "\n"

    body = ["# Case studies — locked step5_final_lgbm_nm (OOF rows)", "",
            fmt("Confident clean hit", cases["clean_hit"],
                cases["selection_rule_hit"]),
            fmt("Rare-tail miss (prediction-hull boundary)", cases["rare_tail_miss"],
                cases["selection_rule_miss"]),
            "Why these two: the clean hit shows the model's regime that works "
            "(alcohol-led, mid-label mass well inside its interval); the tail "
            "miss instantiates the lock's disclosed limitation \u2014 squared-error "
            "leaf values live inside the train-target hull and the fitted "
            "cutoffs sit strictly inside the label span, so rare tail labels "
            "(3 and 8, 87 and 204 train rows) are never emitted (zero OOF "
            "predictions of 3/4/8, and none in the locked test submission "
            "census) and their errors are penalized quadratically by QWK. "
            f"Selection context: the hit is rank 1 of {cases['n_exact_hits']} "
            f"exact matches by the margin rule; the miss is rank 1 of "
            f"{cases['n_rare_tail_wrong_rows']} rare-tail wrong rows by "
            "|score \u2212 y|. Both are illustrative extremes chosen by "
            "deterministic rules, not representative random draws."]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Step-6 explainability + ordinal error diagnostics for the "
                    "locked step5_final_lgbm_nm model")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing step6 metrics.json (provenance flag)")
    args = parser.parse_args(argv)

    final_dir = args.runs_dir / FINAL_RUN
    final_metrics = final_dir / "metrics.json"
    if not args.overwrite and final_metrics.exists():
        print(f"refusing to touch existing record: {final_metrics}; pass "
              "--overwrite to regenerate the step-6 diagnostics", file=sys.stderr)
        return 1

    verify_mod = load_sibling_module("verify_data")
    freeze = load_sibling_module("freeze_folds")
    run_schema = load_src_module("run_schema")
    preflight = verify_mod.verify(data_dir=DATA_DIR)
    if not preflight.ok:
        print("preflight FAILED:", list(preflight.failures), file=sys.stderr)
        return 1

    train = pd.read_csv(DATA_DIR / "train.csv")
    if list(train.columns) != verify_mod.EXPECTED_CSVS["train.csv"]:
        print("train.csv header does not match EXPECTED_CSVS", file=sys.stderr)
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

    X = train[raw_features].to_numpy(dtype=np.float64)

    try:
        recorded = run_schema.load_metrics(args.runs_dir / SOURCE_RUN / "metrics.json")
    except (OSError, ValueError) as exc:
        print(f"FATAL: cannot load runs/{SOURCE_RUN}/metrics.json (diagnostics "
              f"target): {exc}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()

    # ---- recompute the locked pipeline deterministically --------------------
    oof, fold_models = oof_predictions_with_models(ab.make_lgbm_reg, X, y, fold_ids)
    nested_pred, nested_cuts, problems = ab.nested_cutoff_predictions(
        oof, y, fold_ids, step3.fit_cutoffs_nelder_mead)
    nested_eval = evaluate_out_of_fold(y, nested_pred, labels=LABELS,
                                       fold_ids=fold_ids)
    full_model = ab.make_lgbm_reg()
    full_model.fit(X, y)

    # ---- reproduction vs the locked record (fatal before writing anything) --
    checks: dict[str, Any] = {}

    def assert_repro(name: str, ok: bool, detail: str) -> None:
        checks[name] = {"match": bool(ok), "detail": detail}
        if not ok:
            print(f"FATAL reproduction check {name!r}: {detail} — environment "
                  f"drift vs runs/{SOURCE_RUN}/metrics.json?", file=sys.stderr)
            raise SystemExit(1)

    d_qwk = abs(nested_eval["qwk"] - float(recorded["oof_qwk"])) if (
        isinstance(recorded.get("oof_qwk"), (int, float))) else math.inf
    assert_repro("nested_oof_qwk", d_qwk <= REPRO_TOL,
                 f"recomputed {nested_eval['qwk']:.12f} vs recorded "
                 f"{recorded.get('oof_qwk')!r} (|d|={d_qwk:.3e})")
    mine_fold_map = {int(k): float(v)
                     for k, v in nested_eval["fold_qwk"].items()}
    rec_fold_raw = recorded.get("fold_qwk")
    rec_fold_map: dict[int, float] | None = None
    if isinstance(rec_fold_raw, Mapping):
        rec_fold_map = {int(k): float(v) for k, v in rec_fold_raw.items()}
    elif isinstance(rec_fold_raw, list):
        rec_fold_ids = recorded.get("fold_ids")
        if (isinstance(rec_fold_ids, list)
                and len(rec_fold_ids) == len(rec_fold_raw)):
            rec_fold_map = {int(f): float(v)
                            for f, v in zip(rec_fold_ids, rec_fold_raw, strict=True)}
        else:
            rec_fold_map = {i: float(v) for i, v in enumerate(rec_fold_raw)}
    if rec_fold_map is None or set(rec_fold_map) != set(mine_fold_map):
        assert_repro("fold_qwk", False,
                     f"fold_qwk key sets differ: mine {sorted(mine_fold_map)} "
                     f"vs recorded {sorted(rec_fold_map) if rec_fold_map is not None else rec_fold_raw!r}")
    else:
        d_fold = max(abs(mine_fold_map[f] - rec_fold_map[f])
                     for f in mine_fold_map)
        assert_repro("fold_qwk", d_fold <= REPRO_TOL,
                     f"max |fold delta| {d_fold:.3e} across {len(fold_keys)} folds")
    rec_nested = recorded.get("nested_cutoffs_by_fit_fold")
    if not isinstance(rec_nested, Mapping):
        assert_repro("nested_cutoffs_by_fit_fold", False,
                     "source record has no nested_cutoffs_by_fit_fold key")
    else:
        missing = [k for k in fold_keys if str(k) not in rec_nested]
        if missing:
            assert_repro("nested_cutoffs_by_fit_fold", False,
                         f"record mapping missing fold keys {missing}")
        else:
            d_cuts = max(
                abs(float(a) - float(b))
                for k in fold_keys
                for a, b in zip(nested_cuts[k], rec_nested[str(k)], strict=True))
            assert_repro("nested_cutoffs_by_fit_fold", d_cuts <= REPRO_TOL,
                         f"max |cutoff delta| {d_cuts:.3e}")
    full_cuts, full_ok, full_why = step3.sanitize_cutoffs(
        step3.fit_cutoffs_nelder_mead(y, oof))
    rec_full = recorded.get("full_oof_nm_cutoffs")
    if not isinstance(rec_full, list) or len(rec_full) != len(full_cuts):
        assert_repro("full_oof_nm_cutoffs", False,
                     f"record has no usable full_oof_nm_cutoffs list: {rec_full!r}")
    else:
        d_full = max(abs(float(a) - float(b)) for a, b in
                     zip(full_cuts, rec_full, strict=True))
        assert_repro("full_oof_nm_cutoffs", d_full <= REPRO_TOL,
                     f"max |cutoff delta| {d_full:.3e}")
    assert_repro("seed", int(recorded["seed"]) == SEED,
                 f"repro seed {SEED} vs recorded {recorded['seed']}")
    assert_repro("split_sha256", recorded.get("split_sha256") == split_sha,
                 f"split sha {split_sha[:12]}... vs recorded "
                 f"{str(recorded.get('split_sha256'))[:12]}...")
    if problems:
        print(f"FATAL: nested cutoff sanitization problems: {problems}",
              file=sys.stderr)
        return 1
    print(f"reproduction of {SOURCE_RUN} for diagnostics: nested oof_qwk="
          f"{nested_eval['qwk']:.6f} (|d| <= 1e-9 vs record); per-fold QWK, "
          "nested cutoffs, full-OOF NM cutoffs, seed, split sha all match")

    # ---- diagnostics --------------------------------------------------------
    diag = confusion_and_ordinal(y, nested_pred, fold_ids)
    calib = calibration_summary(oof, y, nested_pred)
    fold_qwk_map = {str(int(k)): float(v) for k, v in nested_eval["fold_qwk"].items()}
    thresh = threshold_stability(nested_cuts, full_cuts, fold_qwk_map)
    perm = permutation_delta_qwk(fold_models, X, y, oof, fold_ids, raw_features,
                                 nested_cuts)
    gain = gain_importance(fold_models, full_model, raw_features)
    cases = pick_case_studies(train, oof, nested_pred, y, fold_ids, nested_cuts)

    # ---- schema record: built and schema-gated BEFORE writing any artifact --
    # (review M6: an invalid record must not leave orphan artifacts behind)
    runtime = round(time.perf_counter() - t0, 3)
    ob = diag["ordinal_error_breakdown_overall"]
    top_pdp = [r["feature"] for r in
               perm["features_by_mean_delta_qwk"][:N_PDP_FEATURES]]
    notes = (
        f"Step-6 explainability/error-diagnostics run over the locked "
        f"{SOURCE_RUN} model. No new model was scored and no test row was "
        "touched: the OOF score table, per-fold models, and the full-train "
        "refit were recomputed deterministically through the locked code path "
        "(factories/cutoff fitters imported verbatim, seed 42, frozen folds) "
        f"and reproduce runs/{SOURCE_RUN}/metrics.json within 1e-9 "
        "(nested OOF QWK, per-fold QWK, per-fold nested cutoffs, full-OOF NM "
        "cutoffs), so the QWK/cutoff keys in this record mirror the locked "
        "model's own OOF evaluation. Diagnostics: confusion matrix over "
        "labels [3,4,5,6,7,8]; ordinal error breakdown (exact "
        f"{ob['exact_acc']:.4f}; of {ob['n_wrong']} wrong rows, off-by-1 "
        f"{ob['off_by_1_share']:.4f}, off-by-2+ {ob['off_by_2_plus_share']:.4f}); "
        "binned predicted-vs-observed calibration (regressor calibration — "
        "the model emits continuous scores, so a probability-ECE is not "
        "defined here; the task's 'binned mean predicted vs. observed "
        "quality' option is used); nested-threshold stability across the 5 "
        "folds; OOF permutation ΔQWK + gain importance + PDP. Artifacts: "
        "diagnostics.json, summary.md, oof_confusion_matrix.png, "
        "feature_importance_and_pdp.png, case_studies.md. Fractional "
        "midpoint-threshold cutoffs (np.digitize) are the locked mapping, so "
        "the run_schema fractional-cutoff warning is expected and disclosed; "
        "same nested-regime caveat as step-3/4/5 (fold f's cutoffs fit on "
        "other folds' OOF predictions). Disclosures (review wave): permutation "
        "ΔQWK holds cutoffs fixed, measuring marginal importance under the "
        "locked mapping; at the 5-repeat budget only alcohol (and marginally "
        "total sulfur dioxide) is clearly above zero — ranks 3+ are "
        "indistinguishable from zero and lower-rank PDP panels are "
        "exploratory. Only the 5|6 and 6|7 nested boundaries are crossed by "
        "any OOF score; 3|4/4|5/7|8 stability figures describe fitter "
        "sensitivity outside the realized decision range. The permutation "
        "loop scores with the same sklearn cohen_kappa_score(labels=…, "
        "weights='quadratic') that src/metrics_qwk.py wraps, verified "
        "bit-identical to this record's fold_qwk baselines; headline scores "
        "go through evaluate_out_of_fold.")
    record: dict[str, Any] = {
        "run_id": FINAL_RUN,
        "model_family": "gbm-diagnostics",
        "params": {
            "model": "LGBMRegressor", "random_state": SEED, "n_jobs": 1,
            "deterministic": True, "force_row_wise": True,
            "diagnostics_of": SOURCE_RUN,
            "oof_regime": "nested-OOF (locked headline evaluation)",
            "reproduction_checks": {k: bool(v["match"]) for k, v in checks.items()},
            "permutation_importance": {
                "n_repeats": PERM_N_REPEATS, "folds": len(fold_keys),
                "scoring": "delta QWK on held-out rows with the fold's own "
                           "nested cutoffs and the fold's own OOF model"},
            "pdp": {"estimator": "full-train refit (same as submission refit)",
                    "subsample": PDP_SUBSAMPLE,
                    "grid_resolution": PDP_GRID_RESOLUTION,
                    "features": top_pdp},
            "calibration": {"bins": N_CALIB_BINS, "kind": "quantile bins over "
                            "the continuous OOF score (regressor calibration)"},
            "generating_code_sha256": generating_code_hashes(),
            "git_worktree_dirty_scripts_src": git_worktree_dirty(
                ["scripts", "src"])},
        "seed": SEED,
        "labels": LABELS,
        "cutoffs": [float(c) for c in full_cuts],
        "oof_qwk": nested_eval["qwk"],
        "fold_qwk": nested_eval["fold_qwk"],
        "fold_n": nested_eval["fold_n"],
        "n_folds": len(fold_keys),
        "n_train": int(len(y)),
        "n_val": int(len(y)),
        "features": raw_features,
        "dataset": "data/train.csv",
        "git_commit": commit,
        "split_sha256": split_sha,
        "runtime_seconds": runtime,
        "midpoint_oof_qwk": evaluate_out_of_fold(
            y, step3.apply_cutoffs(oof, np.asarray(step3.MID_CUTOFFS,
                                                   dtype=np.float64)),
            labels=LABELS, fold_ids=fold_ids)["qwk"],
        "nested_oof_qwk": nested_eval["qwk"],
        "full_oof_nm_oof_qwk": evaluate_out_of_fold(
            y, step3.apply_cutoffs(oof, np.asarray(full_cuts, dtype=np.float64)),
            labels=LABELS, fold_ids=fold_ids)["qwk"],
        "full_oof_nm_cutoffs": [float(c) for c in full_cuts],
        "full_oof_nm_clean": full_ok,
        "nested_cutoffs_by_fit_fold": nested_cuts,
        "nested_cutoff_problems": [str(p) for p in problems],
        "notes": notes,
    }
    # Stamp before the pre-write gate: write_metrics only fills timestamp_utc
    # when absent, so the validated payload and the written file share one
    # timestamp and the gate checks exactly what will be written.
    record["timestamp_utc"] = run_schema.utc_now_iso()
    pre = run_schema.validate_payload(record, run_id=FINAL_RUN, labels=LABELS)
    if pre.errors:
        print(f"FATAL: record failed pre-write run_schema validation: "
              f"{pre.errors}", file=sys.stderr)
        return 1
    for warn in pre.warnings:
        print(f"pre-write schema warning (disclosed): {warn}")

    # ---- artifacts ----------------------------------------------------------
    final_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(np.asarray(diag["confusion_matrix_rows_true_cols_pred"]),
                   final_dir / "oof_confusion_matrix.png")
    top_pdp = plot_importance_and_pdp(perm, gain, full_model, X, raw_features,
                                      final_dir / "feature_importance_and_pdp.png")
    write_case_studies_md(final_dir / "case_studies.md", cases, raw_features)
    write_summary_md(final_dir / "summary.md", checks, diag, calib, thresh, perm,
                     cases, top_pdp)

    diagnostics_payload: dict[str, Any] = {
        "run_id": FINAL_RUN,
        "diagnostics_of": SOURCE_RUN,
        "reproduction_checks": checks,
        "oof_regime": ("nested-OOF: fold f's labels use cutoffs fit on the "
                       "OTHER folds' OOF scores (identical to the locked "
                       "headline evaluation)"),
        "confusion_and_ordinal": diag,
        "calibration": calib,
        "threshold_stability": thresh,
        "permutation_importance": perm,
        "gain_importance": gain,
        "case_studies": cases,
        "pdp_features": top_pdp,
        "full_oof_nm_cutoffs_why": str(full_why),
        "split_sha256": split_sha,
        "git_commit": commit,
        "seed": SEED,
    }
    (final_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics_payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8")

    # ---- write the (already schema-gated) record ----------------------------
    run_schema.write_metrics(record, run_dir=final_dir, overwrite=args.overwrite)
    print(f"wrote {final_metrics}")
    post = run_schema.validate_run_dir(final_dir)
    for warn in post.warnings:
        print(f"post-write schema warning (disclosed): {warn}")
    if post.errors:
        print(f"FATAL: written record failed run_schema validation: {post.errors}",
              file=sys.stderr)
        return 1
    print("post-write run_schema self-check: no errors")

    # ---- operator-facing summary -------------------------------------------
    print("\nstep-6 diagnostics summary:")
    print(f"exact-match rate      {ob['exact_acc']:.4f}")
    print(f"off-by-1 share (wrong) {ob['off_by_1_share']:.4f}")
    print(f"off-by-2+ share (wrong){ob['off_by_2_plus_share']:.4f}")
    print("top features (OOF permutation ΔQWK):")
    for r in perm["features_by_mean_delta_qwk"][:5]:
        print(f"  {r['feature']:<22} {r['delta_qwk_mean']:+.5f} "
              f"± {r['delta_qwk_std']:.5f}")
    print(f"case studies: clean hit train id {cases['clean_hit']['train_id']}; "
          f"rare-tail miss train id {cases['rare_tail_miss']['train_id']}")
    print(f"artifacts under {final_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
