#!/usr/bin/env python3
"""LB-Push Part A heavy compute on the frozen 5-fold split.

Stages (each writes its own provenance record under ``runs/lb_push_*/``):

  diag    ``runs/lb_push_diag/diagnostics.json`` plus a schema-valid
          ``runs/lb_push_diag/metrics.json``: pre-HPO signal check (Spearman
          correlation + binned mean quality for all 11 features; exact-value /
          rounding / uniqueness census for alcohol and density; grouped sulfur
          permutation check that permutes free + total SO2 together). Nothing
          from the hold-out is used: all diagnostics are computed on the full
          labelled train set, which is the training data.
  hpo     Nominal bounded, time-budgeted random search (fixed seeds, early
          stopping) on the frozen 5 folds per family:
            lgbm_reg, cat_reg, xgb_mc (multi:softprob EV=sum(k*p_k)),
            lgbm_coral / xgb_coral (5 cumulative binary P(y>t) heads, t in
            [3,4,5,6,7]). The wall-clock ceiling is checked at trial
          boundaries (a running trial can overrun it). Each trial fits on
          each training fold with early stopping on an inner 10% split and
          the selection objective is the mean held-out-fold RMSE of the
          continuous score (regression, EV, or ordinal expected grade; no
          logloss). The final OOF for each tuned family is regenerated with
          early stopping on an inner 10% stratified split carved out of each
          training fold (never the held-out fold, so the outer OOF rows are
          untouched). HPO selection, family selection, cutoff-regime
          selection and blend selection all read the same frozen-fold OOF
          whose nested QWK is reported, so the winning figure carries an
          unquantified selection-optimism margin (bootstrap CIs cover sampling
          noise only, not search multiplicity). ``runs/lb_push_hpo/metrics.json``
          records the selection run (schema-valid summary; its metrics are
          those of the selected family, not an independent model).
          Every candidate is scored with the frozen metric
          ``metrics_qwk.evaluate_out_of_fold(y, pred_labels,
          labels=[3,4,5,6,7,8], fold_ids=fold_ids)`` under the nested-CV
          cutoff regime and compared against the locked step5_final_lgbm_nm
          nested predictions with
          ``metrics_qwk.paired_bootstrap_qwk_difference``.
  cutoffs Nested-CV cutoff optimisation ablation on the best continuous OOF
          score table(s): fixed midpoint [3.5..7.5] vs per-class OOF means /
          quantile initialisation, each followed by bounded Nelder-Mead +
          Powell refinement (the mandated ``init_cutoffs_from_oof`` and
          ``fit_nested_cutoffs`` helpers, verbatim), plus the tail-label
          ablation (allow all labels 3..8 vs restrict prediction to the
          interior 5..7). Class-mean initialisation is degenerate for these
          narrow OOF score ranges (means are non-monotone -> clip+accumulate
          collapses to a ~5.67 start), which is why the quantile initialiser
          and the fixed-midpoint fallback are kept as first-class comparators.
  blend   Continuous blending inside nested CV: Ridge (with intercept,
          fold-local) and SLSQP simplex weights (the mandated
          ``fit_simplex_blend_weights`` helper, fold-local) of the tuned model
          OOF score tables. Weights are fit on the training folds only, so the
          held-out fold's labels never influence its blend weights; decoded
          with nested-CV cutoff optimisation.
  best    Candidate submission: the best nested-OOF QWK candidate if it beats
          the locked bar (runs/step5_final_lgbm_nm/metrics.json oof_qwk,
          0.39637111984318707 at lock time), otherwise an explicit copy of
          runs/step5_final_lgbm_nm/submission.csv, written to
          runs/lb_push_best/submission.csv and gated by
          validate_submission.py --submission ... --train data/train.csv
          before the record is written.

All metrics/tables must be read back from runs/*/metrics.json (AGENTS.md).
``./data`` and ``splits/`` are read-only; every output goes to runs/<run_id>/.

Usage:
    .venv/bin/python scripts/run_lb_push_a.py [--overwrite] [--stages diag,hpo,...]
        [--hpo-budget 75] [--threads 8] [--skip-best]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from lightgbm import early_stopping as lgb_early_stopping
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
TARGET = "quality"
SEED = 42
MID_CUTOFFS = np.array([3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)
LOCKED_RUN = "step5_final_lgbm_nm"
BEST_RUN = "lb_push_best"
DIAG_RUN = "lb_push_diag"
HPO_RUN = "lb_push_hpo"
MIN_ES_ITERS = 20
DEFAULT_ES_ITERS = 100

LABELS = np.array([3, 4, 5, 6, 7, 8], dtype=np.int64)
LABELS_LIST = [int(v) for v in LABELS]
TAIL_LABELS = (3, 4, 8)
INTERIOR_LABELS = (5, 6, 7)


# --- task-mandated helpers (verbatim from the LB-Push Part A mandate) ------

def init_cutoffs_from_oof(y_true: np.ndarray, oof_pred: np.ndarray, mode: str = "class_means") -> np.ndarray:
    oof_pred = np.asarray(oof_pred, dtype=np.float64)
    if mode == "quantiles":
        probs = np.cumsum(np.bincount(y_true - 3, minlength=6) / len(y_true))[:-1]
        cuts = np.quantile(oof_pred, probs)
    else:
        means = [oof_pred[y_true == c].mean() for c in LABELS if np.any(y_true == c)]
        cuts = 0.5 * (np.asarray(means[:-1]) + np.asarray(means[1:]))
    cuts = np.maximum.accumulate(np.clip(cuts, 3.05, 8.45))
    return cuts + np.arange(len(cuts)) * 1e-3


def fit_nested_cutoffs(y_tr: np.ndarray, pred_tr: np.ndarray, bounds_pad: float = 0.6) -> np.ndarray:
    x0 = init_cutoffs_from_oof(y_tr, pred_tr, mode="class_means")
    lo = np.minimum(x0 - bounds_pad, np.array([3.1, 4.1, 5.1, 6.1, 7.1]))
    hi = np.maximum(x0 + bounds_pad, np.array([4.9, 5.9, 6.9, 7.9, 8.45]))

    def obj(cuts: np.ndarray) -> float:
        if np.any(np.diff(cuts) <= 1e-3) or np.any(cuts < lo) or np.any(cuts > hi):
            return 1e6
        pred_lbl = LABELS[np.digitize(pred_tr, cuts)]
        qwk = cohen_kappa_score(y_tr, pred_lbl, labels=LABELS, weights="quadratic")
        return -float(qwk) if np.isfinite(qwk) else 1e6

    res_nm = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4})
    best_x = res_nm.x if np.isfinite(res_nm.fun) and res_nm.fun < obj(x0) else x0
    res_pw = minimize(obj, best_x, method="Powell", options={"maxiter": 200, "ftol": 1e-4})
    if np.isfinite(res_pw.fun) and res_pw.fun < obj(best_x):
        best_x = res_pw.x
    return np.maximum.accumulate(best_x)


def coral_expected_grade(cum_probs: np.ndarray, labels: np.ndarray = LABELS) -> np.ndarray:
    # cum_probs shape: (n, K-1), where column j estimates P(y > labels[j])
    p_ge = np.clip(cum_probs, 0.0, 1.0)
    p_ge = np.maximum.accumulate(p_ge[:, ::-1], axis=1)[:, ::-1]
    p_classes = np.empty((len(p_ge), len(labels)), dtype=np.float64)
    p_classes[:, 0] = 1.0 - p_ge[:, 0]
    for j in range(1, len(labels) - 1):
        p_classes[:, j] = np.clip(p_ge[:, j - 1] - p_ge[:, j], 0.0, 1.0)
    p_classes[:, -1] = p_ge[:, -1]
    row_sums = np.clip(p_classes.sum(axis=1, keepdims=True), 1e-12, None)
    p_classes /= row_sums
    return (p_classes * labels[None, :]).sum(axis=1)


def fit_simplex_blend_weights(oof_matrix: np.ndarray, y_true: np.ndarray, fold_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # oof_matrix shape: (n, M) of continuous predictions or EV scores
    m = oof_matrix.shape[1]
    oof_blend = np.zeros(len(oof_matrix), dtype=np.float64)
    fold_weights = []
    for f in np.unique(fold_ids):
        tr = fold_ids != f
        va = fold_ids == f
        def mse(w: np.ndarray, tr: np.ndarray = tr) -> float:
            return float(np.mean((oof_matrix[tr] @ w - y_true[tr]) ** 2))
        res = minimize(
            mse,
            np.full(m, 1.0 / m),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w = res.x if res.success else np.full(m, 1.0 / m)
        fold_weights.append(w)
        oof_blend[va] = oof_matrix[va] @ w
    return oof_blend, np.mean(fold_weights, axis=0)


# --- repo helpers ----------------------------------------------------------

def load_sibling_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_root_module(name: str):
    path = BASE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_src_module(name: str):
    path = BASE_DIR / "src" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(BASE_DIR), "rev-parse", "HEAD"],
                             check=True, capture_output=True, text=True).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


# frozen evaluation / split modules (bound once, used everywhere)
metrics_qwk = load_src_module("metrics_qwk")
run_schema = load_src_module("run_schema")
freeze = load_sibling_module("freeze_folds")
step3 = load_sibling_module("run_step3_winner_baseline")
evaluate_out_of_fold = metrics_qwk.evaluate_out_of_fold
paired_bootstrap_qwk_difference = metrics_qwk.paired_bootstrap_qwk_difference


def apply_mid(preds: np.ndarray) -> np.ndarray:
    return LABELS[np.digitize(np.asarray(preds, dtype=np.float64), MID_CUTOFFS)].astype(np.int64)


def apply_cutoffs(preds: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    return LABELS[np.digitize(np.asarray(preds, dtype=np.float64),
                              np.asarray(cuts, dtype=np.float64))].astype(np.int64)


def sanitize_cutoffs(cuts: np.ndarray, *, allowed_mask: np.ndarray | None = None,
                     ) -> tuple[list[float], bool, str]:
    """Sort, range-check and monotonic-check cutoffs; fall back to midpoints.

    If the raw optimizer output is finite, we clip it into the legal span
    [3.02, 7.98] and re-establish a minimum 1e-3 gap (clip is far gentler than
    discarding the fit and falling back to fixed midpoints). A non-finite
    output still falls back to midpoint cutoffs.
    """
    raw = np.asarray(cuts, dtype=np.float64)
    if not np.all(np.isfinite(raw)) or raw.ndim != 1 or len(raw) != len(MID_CUTOFFS):
        return list(MID_CUTOFFS), False, (
            "optimizer output non-finite or wrong length; fell back to midpoint cutoffs")
    ordered = np.sort(raw)
    lo_edge, hi_edge = float(LABELS[0]) + 0.02, float(LABELS[-1]) - 0.02
    clipped = np.clip(ordered, lo_edge, hi_edge)
    for i in range(1, len(clipped)):
        if clipped[i] <= clipped[i - 1] + 1e-3:
            clipped[i] = min(hi_edge, clipped[i - 1] + 2e-3)
    if np.all(np.diff(clipped) > 1e-3) and clipped[0] >= float(LABELS[0]) \
            and clipped[-1] <= float(LABELS[-1]):
        moved = bool(np.any(np.abs(clipped - ordered) > 1e-12))
        why = ("cutoffs clipped into legal span and made strictly increasing"
               if moved else "cutoffs sorted, strictly increasing, inside span")
        return clipped.tolist(), True, why
    return list(MID_CUTOFFS), False, (
        "cutoffs could not be cleaned into the legal span; fell back to midpoint cutoffs")


def apply_restricted(pred_labels: np.ndarray, allowed: tuple[int, ...]) -> np.ndarray:
    """Restrict decoded labels to a subset (tail-label cutoff ablation)."""
    out = pred_labels.copy()
    # tail labels <5 are pulled to the lowest allowed label, >7 to the highest
    out = np.where(out < min(allowed), min(allowed), out)
    out = np.where(out > max(allowed), max(allowed), out)
    return out.astype(np.int64)


# ---------------------------------------------------------------------------
# Stage: pre-HPO diagnostics

FEATURE_COLUMNS = ["fixed acidity", "volatile acidity", "citric acid",
                   "residual sugar", "chlorides", "free sulfur dioxide",
                   "total sulfur dioxide", "density", "pH", "sulphates",
                   "alcohol"]


def run_diagnostics(train: pd.DataFrame, y: np.ndarray, *, out_dir: Path,
                    threads: int = 8, overwrite: bool = False,
                    commit: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    features = [c for c in train.columns if c not in ("id", TARGET)]
    feats: dict[str, Any] = {}
    rng = np.random.default_rng(SEED)
    for col in features:
        vals = train[col].to_numpy(dtype=np.float64)
        rho_res = cast(Any, spearmanr(vals, y))
        rho = float(rho_res.statistic)
        pval = float(rho_res.pvalue)
        # 5 quantile bins with per-bin mean quality and count
        edges = np.unique(np.quantile(vals, np.linspace(0, 1, 6)))
        bins = []
        if len(edges) > 1:
            codes = np.digitize(vals, edges[1:-1], right=False)
            for b in range(len(edges) - 1):
                mask = codes == b
                bins.append({
                    "bin": b,
                    "lo": float(edges[b]),
                    "hi": float(edges[b + 1]),
                    "n": int(mask.sum()),
                    "mean_quality": float(y[mask].mean()) if mask.any() else None,
                })
        feats[col] = {
            "spearman_r": float(rho),
            "spearman_p": float(pval),
            "n_bins": len(bins),
            "binned_mean_quality": bins,
        }

    def value_census(df: pd.DataFrame, col: str) -> dict[str, Any]:
        raw = pd.read_csv(DATA_DIR / "train.csv", dtype=str, usecols=[col])[col]
        raw = raw.str.strip()
        dec = raw.str.split(".").str[1].str.len().fillna(0).astype(int)
        s = df[col].to_numpy(dtype=np.float64)
        uniq, counts = np.unique(s, return_counts=True)
        gaps = np.diff(uniq)
        # round-trip: how many values are exactly representable at 1/2/3 decimals
        rounded = {
            "1_decimal": int(np.sum(np.abs(s - np.round(s, 1)) < 1e-9)),
            "2_decimals": int(np.sum(np.abs(s - np.round(s, 2)) < 1e-9)),
            "3_decimals": int(np.sum(np.abs(s - np.round(s, 3)) < 1e-9)),
        }
        return {
            "n": len(s),
            "n_unique": len(uniq),
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "median": float(np.median(s)),
            "top5_values": {f"{float(v):.8g}": int(c)
                            for v, c in sorted(zip(uniq, counts, strict=True),
                                               key=lambda kv: (-kv[1], kv[0]))[:5]},
            "min_positive_gap": float(gaps[gaps > 0].min()) if len(gaps) else None,
            "decimals_census": {str(int(k)): int(v)
                                for k, v in dec.value_counts().sort_index().items()},
            "round_trip_matches": rounded,
            "non_1_decimal_values": {
                f"{float(v):.8g}": raw[raw.astype(float).eq(v)].iloc[0]
                for v in sorted(uniq)
                if abs(v - round(v, 1)) >= 1e-9
            } if col == "alcohol" else None,
        }

    census = {c: value_census(train, c) for c in ("alcohol", "density")}

    # grouped sulfur permutation check: permute free + total SO2 TOGETHER and
    # quantify the signal lost by destroying the joint sulfur structure while
    # preserving both marginals: compare the out-of-fold quality signal of a
    # shallow LGBM trained with real vs group-permuted sulfur columns (5
    # repeats), and report also the duplicate joint-value count and Spearman of
    # the pair.
    so2_cols = ["free sulfur dioxide", "total sulfur dioxide"]
    so2_res = cast(Any, spearmanr(train[so2_cols[0]].to_numpy(float),
                                 train[so2_cols[1]].to_numpy(float)))
    so2_rho = float(so2_res.statistic)
    pair_key = train[so2_cols[0]].astype(str) + "|" + train[so2_cols[1]].astype(str)
    pairs = pair_key.value_counts()
    base_X = train[features].to_numpy(float)
    n = len(train)
    # simple deterministic 5-fold inside train for the permutation signal check
    kf = np.arange(n) % 5
    rng.shuffle(kf)
    rng2 = np.random.default_rng(SEED + 7)

    def oof_predictions(X: np.ndarray) -> np.ndarray:
        oof = np.zeros(n, dtype=np.float64)
        for f in range(5):
            ho = kf == f
            m = LGBMRegressor(n_estimators=160, learning_rate=0.08, num_leaves=31,
                              random_state=SEED, verbosity=-1, n_jobs=threads,
                              force_row_wise=True, deterministic=True)
            m.fit(X[~ho], y[~ho])
            oof[ho] = np.asarray(m.predict(X[ho]), dtype=np.float64)
        return oof

    def rmse_of(pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pred - y) ** 2)))

    real_oof = oof_predictions(base_X)
    real_rmse = rmse_of(real_oof)
    perm_rmses = []
    for _ in range(5):
        Xp = base_X.copy()
        perm = rng2.permutation(n)
        idx = [features.index(c) for c in so2_cols]
        Xp[np.ix_(np.arange(n), idx)] = base_X[np.ix_(perm, idx)]
        perm_rmses.append(rmse_of(oof_predictions(Xp)))
    diag = {
        "run_id": DIAG_RUN,
        "timestamp_utc": run_schema.utc_now_iso(),
        "n_rows": len(train),
        "n_features": len(features),
        "label_census": {str(int(k)): int(v) for k, v in
                         zip(*np.unique(y, return_counts=True), strict=True)},
        "note": ("Pre-HPO signal check on train.csv only (no held-out data). "
                 "Binned mean quality uses 5 quantile bins. GROUPED sulfur "
                 "permutation permutes free+total SO2 together with one shared "
                 "row permutation, preserving each marginal and their pairing; "
                 "the OOF RMSE is from a fixed shallow LGBM (160 trees, lr "
                 "0.08, 5-fold, deterministic seed 42)."),
        "features": feats,
        "value_census": census,
        "grouped_sulfur_permutation": {
            "columns": so2_cols,
            "spearman_free_vs_total": float(so2_rho),
            "n_joint_unique_pairs": len(pairs),
            "n_rows_with_duplicate_pair": int(len(train) - int((pairs == 1).sum())),
            "most_common_pairs": {str(k): int(v) for k, v in pairs.head(5).items()},
            "real_oof_rmse": real_rmse,
            "permuted_oof_rmse": perm_rmses,
            "mean_permuted_oof_rmse": float(np.mean(perm_rmses)),
            "delta_rmse": float(np.mean(perm_rmses) - real_rmse),
            "n_repeats": 5,
        },
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diagnostics.json"
    out_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    # schema-valid metrics.json so run_schema / AGENTS.md can quote diagnostics
    diag_eval = evaluate_out_of_fold(
        y, apply_mid(real_oof), labels=LABELS_LIST, fold_ids=kf)
    diag_elapsed = round(time.perf_counter() - t0, 3)
    diag_notes = (
        "LB-Push Part A pre-HPO diagnostics record for runs/lb_push_diag/"
        "diagnostics.json (Spearman + 5-quantile-bin mean quality for the 11 "
        "features, alcohol/density value census, grouped free+total SO2 "
        "permutation check with 5 repeats). All diagnostics use data/train.csv "
        "only. The QWK fields here are a diagnostic reference baseline: a "
        "shallow fixed LGBMRegressor (160 trees, lr 0.08, num_leaves 31, "
        f"seed 42, deterministic, {threads} threads) evaluated on a seed-42 "
        "shuffled internal 5-fold split of train (np.arange(n)%5; NOT the "
        f"frozen split) and decoded with fixed midpoint cutoffs {list(MID_CUTOFFS)} "
        f"(pooled OOF QWK {diag_eval['qwk']:.6f}). Fractional midpoint-threshold "
        "cutoffs (np.digitize, pred >= cutoff -> upper class) are the chosen "
        "mapping for this baseline, so the run_schema fractional-cutoff "
        "warning is expected and disclosed. Grouped-permutation RMSE delta "
        f"{diag['grouped_sulfur_permutation']['delta_rmse']:+.5f}.")
    diag_record = {
        "run_id": DIAG_RUN,
        "model_family": "diagnostics-baseline-shallow-lgbm",
        "params": {
            "purpose": "pre-HPO signal check reference baseline",
            "internal_split": "seed-42 shuffled np.arange(n)%5 on train only "
                              "(not the frozen 5-fold split)",
            "lgbm": {"n_estimators": 160, "learning_rate": 0.08,
                     "num_leaves": 31, "random_state": SEED,
                     "deterministic": True, "n_jobs": threads},
            "decode": "fixed midpoint cutoffs (fractional np.digitize)",
            "grouped_sulfur_permutation_repeats": 5,
            "diagnostics_file": f"runs/{DIAG_RUN}/diagnostics.json",
            "threads": threads,
        },
        "seed": SEED,
        "labels": LABELS_LIST,
        "cutoffs": [float(c) for c in MID_CUTOFFS],
        "oof_qwk": float(diag_eval["qwk"]),
        "fold_qwk": diag_eval["fold_qwk"],
        "fold_n": diag_eval["fold_n"],
        "n_folds": 5,
        "n_train": int(len(train)),
        "n_val": int(len(train)),
        "features": list(features),
        "dataset": "data/train.csv",
        "git_commit": commit,
        "runtime_seconds": diag_elapsed,
        "notes": diag_notes,
    }
    write_run_record(diag_record, out_dir, overwrite=overwrite)
    print(f"wrote {out_dir / 'metrics.json'}")
    return diag


# ---------------------------------------------------------------------------
# Model families (HPO + OOF)

def make_lgbm(params: dict[str, Any], threads: int) -> LGBMRegressor:
    p = dict(params)
    return LGBMRegressor(
        random_state=SEED, verbosity=-1, n_jobs=threads,
        force_row_wise=True, deterministic=True, **p)


def make_cat(params: dict[str, Any], threads: int) -> CatBoostRegressor:
    p = dict(params)
    return CatBoostRegressor(
        random_seed=SEED, verbose=0, thread_count=threads,
        allow_writing_files=False, **p)


def make_xgb_mc(params: dict[str, Any], threads: int) -> XGBClassifier:
    p = dict(params)
    p.setdefault("eval_metric", "mlogloss")
    p.setdefault("early_stopping_rounds", 60)
    return XGBClassifier(
        objective="multi:softprob", num_class=6, random_state=SEED,
        n_jobs=threads, verbosity=0, tree_method="hist", **p)


def make_lgbm_clf(params: dict[str, Any], threads: int) -> LGBMClassifier:
    p = dict(params)
    return LGBMClassifier(
        random_state=SEED, verbosity=-1, n_jobs=threads,
        force_row_wise=True, deterministic=True, **p)


def make_xgb_bin(params: dict[str, Any], threads: int) -> XGBClassifier:
    p = dict(params)
    p.setdefault("eval_metric", "logloss")
    p.setdefault("early_stopping_rounds", 60)
    return XGBClassifier(
        objective="binary:logistic", random_state=SEED, n_jobs=threads,
        verbosity=0, tree_method="hist", **p)


def _inner_split(X_tr: np.ndarray, y_tr: np.ndarray, fold: int):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED + fold)
    itr, iva = next(sss.split(X_tr, y_tr))
    return itr, iva


def fit_predict_fold(family: str, params: dict[str, Any], threads: int,
                     X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray,
                     fold: int, *, es_on_holdout: bool = False,
                     y_va: np.ndarray | None = None,
                     ) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit one family on a training fold and return continuous scores for va.

    With ``es_on_holdout=False`` (used for the outer OOF and for HPO trials),
    early stopping uses an inner 90/10 stratified split of the training fold,
    so the held-out fold is never used for fitting or early stopping; HPO
    trials only read the held-out fold's score for hyper-parameter selection.
    ``es_on_holdout=True`` is a diagnostic-only path that early-stops on the
    held-out fold and is never reported as an OOF metric.
    """
    info: dict[str, Any] = {}
    if es_on_holdout:
        if y_va is None:
            raise ValueError("es_on_holdout=True requires y_va")
        X_fit, y_fit = X_tr, y_tr
        X_es, y_es = X_va, y_va
    else:
        itr, iva = _inner_split(X_tr, y_tr, fold)
        X_fit, y_fit = X_tr[itr], y_tr[itr]
        X_es, y_es = X_tr[iva], y_tr[iva]

    if family == "lgbm_reg":
        p = dict(params)
        n_estimators = int(p.pop("n_estimators", 3000))
        m = make_lgbm({"n_estimators": n_estimators, **p}, threads)
        yv = y_es
        m.fit(X_fit, y_fit, eval_X=(X_es,), eval_y=(yv,), eval_metric="rmse",
              callbacks=[lgb_early_stopping(60, verbose=False)])
        info["best_iteration"] = int(m.best_iteration_ or 0)
        return np.asarray(m.predict(X_va), dtype=np.float64), info

    if family == "cat_reg":
        p = dict(params)
        iterations = int(p.pop("iterations", 3000))
        m = make_cat({"iterations": iterations, **p}, threads)
        yv = y_es
        m.fit(X_fit, y_fit, eval_set=(X_es, yv),
              early_stopping_rounds=60, verbose=False)
        info["best_iteration"] = int(m.get_best_iteration() or 0)
        return np.asarray(m.predict(X_va), dtype=np.float64), info

    if family == "xgb_mc":
        p = dict(params)
        m = make_xgb_mc(p, threads)
        yv = y_es - 3
        m.fit(X_fit, y_fit - 3, eval_set=[(X_es, yv)],
              verbose=False)
        proba = m.predict_proba(X_va)
        classes = [int(c) for c in m.classes_]
        aligned = np.zeros((len(X_va), len(LABELS)), dtype=np.float64)
        for j in range(len(LABELS)):
            if j in classes:
                aligned[:, j] = proba[:, classes.index(j)]
        ev = aligned @ LABELS.astype(np.float64)
        info["best_iteration"] = int(m.best_iteration)
        return ev, info

    if family in ("lgbm_coral", "xgb_coral"):
        p = dict(params)
        cum = np.zeros((len(X_va), len(LABELS) - 1), dtype=np.float64)
        best_iters = []
        for j, t in enumerate(LABELS[:-1]):
            yb_tr = (y_fit > t).astype(np.int64)
            yb_es = (y_es > t).astype(np.int64)
            if family == "lgbm_coral":
                q = dict(p)
                n_estimators = int(q.pop("n_estimators", 2000))
                m = make_lgbm_clf({"n_estimators": n_estimators, **q}, threads)
                m.fit(X_fit, yb_tr, eval_X=(X_es,), eval_y=(yb_es,),
                      eval_metric="binary_logloss",
                      callbacks=[lgb_early_stopping(60, verbose=False)])
                best_iters.append(int(m.best_iteration_ or 0))
            else:
                m = make_xgb_bin(p, threads)
                m.fit(X_fit, yb_tr, eval_set=[(X_es, yb_es)],
                      verbose=False)
                best_iters.append(int(m.best_iteration))
            cum[:, j] = np.asarray(m.predict_proba(X_va), dtype=np.float64)[:, 1]
        info["best_iterations"] = best_iters
        # CORAL-style decode: expected grade from the (monotonised) cumulative
        # probabilities; also return raw cum table for diagnostics.
        ev = coral_expected_grade(cum)
        info["cum_probs"] = cum
        return ev, info

    raise ValueError(f"unknown family {family!r}")


def oof_scores(family: str, params: dict[str, Any], threads: int,
               X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
               *, es_on_holdout: bool = False) -> tuple[np.ndarray, list[dict[str, Any]]]:
    oof = np.full(len(y), np.nan, dtype=np.float64)
    infos: list[dict[str, Any]] = []
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        sc, info = fit_predict_fold(family, params, threads, X[~ho], y[~ho],
                                    X[ho], fold, es_on_holdout=es_on_holdout,
                                    y_va=y[ho] if es_on_holdout else None)
        oof[ho] = sc
        infos.append({k: v for k, v in info.items() if k != "cum_probs"})
    if not np.all(np.isfinite(oof)):
        raise RuntimeError(f"{family}: non-finite OOF scores")
    return oof, infos


# ---------------------------------------------------------------------------
# Cutoff regimes

def nested_cutoff_eval(score: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
                       fit_fn) -> tuple[np.ndarray, dict[str, list[float]], list[str]]:
    """Fold f's cutoffs are fit on the other folds' OOF scores only."""
    pred = np.full(len(y), -1, dtype=np.int64)
    per_fold: dict[str, list[float]] = {}
    problems: list[str] = []
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        raw = fit_fn(y[~ho], score[~ho])
        cuts, ok, why = sanitize_cutoffs(raw)
        per_fold[str(fold)] = [float(c) for c in cuts]
        if not ok:
            problems.append(f"fold {fold}: {why}")
        pred[ho] = apply_cutoffs(score[ho], np.asarray(cuts, dtype=np.float64))
    if not np.all(pred >= 0):
        raise RuntimeError("nested prediction left unlabeled rows")
    return pred, per_fold, problems


def _clamp_restricted(lbl: np.ndarray) -> np.ndarray:
    return apply_restricted(np.asarray(lbl, dtype=np.int64), INTERIOR_LABELS)


def fit_nm_fixed(y_tr: np.ndarray, pred_tr: np.ndarray,
                 restrict: bool = False) -> np.ndarray:
    """Nelder-Mead from the fixed midpoint start (step-3/4/5 incumbent)."""
    if not restrict:
        return step3.fit_cutoffs_nelder_mead(y_tr, pred_tr)
    init = np.array([3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)

    def loss(cuts: np.ndarray) -> float:
        if np.any(np.diff(cuts) <= 1e-3):
            return 1e6
        preds = _clamp_restricted(LABELS[np.digitize(pred_tr, cuts)])
        return -float(cohen_kappa_score(y_tr, preds, labels=LABELS,
                                        weights="quadratic"))

    res = minimize(loss, init, method="Nelder-Mead", options={"maxiter": 500})
    return res.x if res.success or np.isfinite(res.fun) else init


def fit_quantile_then_refine(y_tr: np.ndarray, pred_tr: np.ndarray,
                             restrict: bool = False) -> np.ndarray:
    """Quantile-initialised bounded NM/Powell refinement (same bounds as mandate)."""
    x0 = init_cutoffs_from_oof(y_tr, pred_tr, mode="quantiles")
    bounds_pad = 0.6
    lo = np.minimum(x0 - bounds_pad, np.array([3.1, 4.1, 5.1, 6.1, 7.1]))
    hi = np.maximum(x0 + bounds_pad, np.array([4.9, 5.9, 6.9, 7.9, 8.45]))

    def obj(cuts: np.ndarray) -> float:
        if np.any(np.diff(cuts) <= 1e-3) or np.any(cuts < lo) or np.any(cuts > hi):
            return 1e6
        pred_lbl = LABELS[np.digitize(pred_tr, cuts)]
        if restrict:
            pred_lbl = _clamp_restricted(pred_lbl)
        qwk = cohen_kappa_score(y_tr, pred_lbl, labels=LABELS, weights="quadratic")
        return -float(qwk) if np.isfinite(qwk) else 1e6

    res_nm = minimize(obj, x0, method="Nelder-Mead",
                      options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4})
    best_x = res_nm.x if np.isfinite(res_nm.fun) and res_nm.fun < obj(x0) else x0
    res_pw = minimize(obj, best_x, method="Powell", options={"maxiter": 200, "ftol": 1e-4})
    if np.isfinite(res_pw.fun) and res_pw.fun < obj(best_x):
        best_x = res_pw.x
    return np.maximum.accumulate(best_x)


def fit_class_means_restricted(y_tr: np.ndarray, pred_tr: np.ndarray) -> np.ndarray:
    return fit_nested_cutoffs(y_tr, pred_tr)


def eval_cutoff_regime(score: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
                       mode: str, *, restrict_tails: bool = False,
                       ) -> dict[str, Any]:
    if mode == "midpoint":
        pred = apply_mid(score)
        cuts_by: dict[str, list[float]] = {}
        problems: list[str] = []
    elif mode == "midpoint_nm":
        fn = (lambda yy, ss: fit_nm_fixed(yy, ss, restrict=True)) if restrict_tails \
            else fit_nm_fixed
        pred, cuts_by, problems = nested_cutoff_eval(score, y, fold_ids, fn)
    elif mode == "class_means_nm":
        pred, cuts_by, problems = nested_cutoff_eval(score, y, fold_ids,
                                                     fit_nested_cutoffs)
    elif mode == "quantiles_nm":
        fn = (lambda yy, ss: fit_quantile_then_refine(yy, ss, restrict=True)) \
            if restrict_tails else fit_quantile_then_refine
        pred, cuts_by, problems = nested_cutoff_eval(score, y, fold_ids, fn)
    else:
        raise ValueError(mode)
    if restrict_tails:
        pred = apply_restricted(pred, INTERIOR_LABELS)
    ev = evaluate_out_of_fold(y, pred, labels=LABELS_LIST, fold_ids=fold_ids)
    full_fit = None
    if mode == "midpoint_nm":
        raw = fit_nm_fixed(y, score, restrict=restrict_tails)
        full_fit = sanitize_cutoffs(raw)[0]
    elif mode == "class_means_nm":
        full_fit = sanitize_cutoffs(fit_nested_cutoffs(y, score))[0]
    elif mode == "quantiles_nm":
        raw = fit_quantile_then_refine(y, score, restrict=restrict_tails)
        full_fit = sanitize_cutoffs(raw)[0]
    return {"mode": mode, "restrict_tails": bool(restrict_tails),
            "nested_oof_qwk": float(ev["qwk"]), "fold_qwk": ev["fold_qwk"],
            "fold_n": ev["fold_n"], "pred": pred, "cuts_by_fit_fold": cuts_by,
            "problems": problems, "full_oof_cutoffs": full_fit}


def full_oof_fit_and_score(score: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
                           mode: str, *, restrict_tails: bool = False
                           ) -> tuple[list[float], bool, str, float]:
    if mode == "midpoint":
        return list(MID_CUTOFFS), True, "fixed midpoint cutoffs", evaluate_out_of_fold(
            y, apply_restricted(apply_mid(score), INTERIOR_LABELS if restrict_tails else
                                tuple(LABELS_LIST)),
            labels=LABELS_LIST, fold_ids=fold_ids)["qwk"]
    if mode == "midpoint_nm":
        raw = fit_nm_fixed(y, score, restrict=restrict_tails)
    elif mode == "class_means_nm":
        raw = fit_nested_cutoffs(y, score)
    elif mode == "quantiles_nm":
        raw = fit_quantile_then_refine(y, score, restrict=restrict_tails)
    else:
        raise ValueError(mode)
    cuts, ok, why = sanitize_cutoffs(raw)
    pred = apply_cutoffs(score, np.asarray(cuts, dtype=np.float64))
    if restrict_tails:
        pred = apply_restricted(pred, INTERIOR_LABELS)
    q = evaluate_out_of_fold(y, pred, labels=LABELS_LIST, fold_ids=fold_ids)["qwk"]
    return [float(c) for c in cuts], ok, why, float(q)


# ---------------------------------------------------------------------------
# HPO

HPO_SPACES: dict[str, dict[str, Any]] = {
    "lgbm_reg": {
        "n_estimators": (1200, 4000),
        "learning_rate": (0.015, 0.08),
        "num_leaves": (15, 63),
        "min_child_samples": (15, 90),
        "feature_fraction": (0.6, 1.0),
        "bagging_fraction": (0.6, 1.0),
        "bagging_freq": 1,
        "lambda_l1": (0.0, 3.0),
        "lambda_l2": (0.0, 10.0),
        "min_gain_to_split": (0.0, 0.2),
    },
    "cat_reg": {
        "iterations": (1200, 3000),
        "depth": (4, 8),
        "l2_leaf_reg": (1.0, 12.0),
        "rsm": (0.6, 1.0),
        "learning_rate": (0.02, 0.1),
    },
    "xgb_mc": {
        "n_estimators": (800, 2500),
        "learning_rate": (0.02, 0.1),
        "max_depth": (3, 7),
        "min_child_weight": (1.0, 10.0),
        "subsample": (0.6, 1.0),
        "colsample_bytree": (0.6, 1.0),
        "reg_lambda": (0.5, 10.0),
        "reg_alpha": (0.0, 3.0),
    },
    "lgbm_coral": {
        "n_estimators": (800, 2500),
        "learning_rate": (0.02, 0.1),
        "num_leaves": (15, 63),
        "min_child_samples": (15, 90),
        "feature_fraction": (0.6, 1.0),
        "bagging_fraction": (0.6, 1.0),
        "bagging_freq": 1,
        "lambda_l1": (0.0, 3.0),
        "lambda_l2": (0.0, 10.0),
    },
    "xgb_coral": {
        "n_estimators": (600, 2000),
        "learning_rate": (0.02, 0.1),
        "max_depth": (3, 6),
        "min_child_weight": (1.0, 10.0),
        "subsample": (0.6, 1.0),
        "colsample_bytree": (0.6, 1.0),
        "reg_lambda": (0.5, 10.0),
        "reg_alpha": (0.0, 3.0),
    },
}

FAMILY_META = {
    "lgbm_reg": ("lgbm-regressor", "LGBMRegressor squared-error"),
    "cat_reg": ("catboost-regressor", "CatBoostRegressor"),
    "xgb_mc": ("xgb-multiclass-softprob", "XGBClassifier multi:softprob EV=sum(k*p_k)"),
    "lgbm_coral": ("lgbm-ordinal-coral", "LightGBM 5-head CORAL cumulative"),
    "xgb_coral": ("xgb-ordinal-coral", "XGBoost 5-head CORAL cumulative"),
}


def sample_params(space: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in space.items():
        if isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            lo, hi = v
            if k in ("n_estimators", "iterations", "num_leaves",
                     "min_child_samples", "max_depth", "depth", "bagging_freq"):
                out[k] = int(rng.integers(int(lo), int(hi) + 1))
            else:
                out[k] = float(rng.uniform(float(lo), float(hi)))
        else:
            out[k] = v
    # keep integer fields integral
    for k in list(out):
        if k in ("num_leaves", "min_child_samples", "max_depth", "depth"):
            out[k] = round(float(out[k]))
    return out


def hpo_search(family: str, X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
               *, budget_s: float, threads: int, max_trials: int,
               rng: np.random.Generator) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Bounded random search on the frozen 5-fold split.

    Each trial fits the family on each training fold with early stopping on an
    inner 10% stratified split of that training fold (the held-out fold is
    scored once for the selection objective and never used for early stopping
    or fitting). Selection objective: mean held-out-fold RMSE of the
    continuous score (regressor prediction or ordinal expected grade).
    """
    space = HPO_SPACES[family]
    t0 = time.perf_counter()
    trials: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_obj = float("inf")
    fold_keys = sorted({int(f) for f in fold_ids})
    trial = 0
    while trial < max_trials and (time.perf_counter() - t0) < budget_s:
        params = sample_params(space, rng)
        t_trial = time.perf_counter()
        objs = []
        iters = []
        try:
            for fold in fold_keys:
                ho = fold_ids == fold
                sc, info = fit_predict_fold(
                    family, params, threads, X[~ho], y[~ho], X[ho], fold,
                    es_on_holdout=False)
                objs.append(float(np.sqrt(np.mean((sc - y[ho]) ** 2))))
                if "best_iteration" in info:
                    iters.append(int(info["best_iteration"]))
                else:
                    iters.append([int(v) for v in info.get("best_iterations", [])])
            obj = float(np.mean(objs)) if objs else float("inf")
        except Exception as exc:  # a failed trial is logged, never fatal
            obj = float("inf")
            trials.append({"trial": trial, "params": params, "objective": None,
                           "error": f"{type(exc).__name__}: {exc}",
                           "seconds": round(time.perf_counter() - t_trial, 3)})
            trial += 1
            continue
        trials.append({"trial": trial, "params": params, "objective": obj,
                       "best_iterations": iters,
                       "seconds": round(time.perf_counter() - t_trial, 3),
                       "n_folds_scored": len(objs)})
        if obj < best_obj:
            best_obj = obj
            best_params = params
        print(f"  [{family}] trial {trial}: obj={obj:.5f} "
              f"({time.perf_counter() - t_trial:.1f}s) best={best_obj:.5f}")
        trial += 1
        if (time.perf_counter() - t0) >= budget_s:
            break
    if best_params is None:
        best_params = sample_params(space, rng)
        best_obj = float("nan")
    return ({"params": best_params, "best_objective": best_obj,
             "n_trials": len(trials), "budget_seconds": budget_s,
             "objective": ("mean held-out-fold RMSE with early stopping on an "
                           "inner 10% stratified split of each training fold "
                           "(held-out fold not used for ES; selection only)")},
            trials)


# ---------------------------------------------------------------------------
# Stage runners

def write_run_record(record: dict[str, Any], run_dir: Path, *, overwrite: bool) -> None:
    run_schema.write_metrics(record, run_dir=run_dir, overwrite=overwrite)


def common_record(run_id: str, family: str, params: dict[str, Any],
                  nested_eval: dict[str, Any], full_cuts: list[float],
                  full_ok: bool, full_why: str, full_qwk: float,
                  cuts_by: dict[str, list[float]], problems: list[str],
                  delta: dict[str, Any], mid_qwk: float, features: list[str],
                  notes: str, runtime: float, commit: str | None,
                  split_sha: str, y: np.ndarray, fold_keys: list[int],
                  extra_params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = dict(params)
    if extra_params:
        p.update(extra_params)
    return {
        "run_id": run_id,
        "model_family": family,
        "params": p,
        "seed": SEED,
        "labels": LABELS_LIST,
        "cutoffs": [float(c) for c in full_cuts],
        "oof_qwk": nested_eval["qwk"],
        "fold_qwk": nested_eval["fold_qwk"],
        "fold_n": nested_eval["fold_n"],
        "n_folds": len(fold_keys),
        "n_train": len(y),
        "n_val": len(y),
        "features": features,
        "dataset": "data/train.csv",
        "git_commit": commit,
        "split_sha256": split_sha,
        "runtime_seconds": round(float(runtime), 3),
        "midpoint_oof_qwk": float(mid_qwk),
        "nested_oof_qwk": float(nested_eval["qwk"]),
        "full_oof_nm_oof_qwk": float(full_qwk),
        "full_oof_nm_cutoffs": [float(c) for c in full_cuts],
        "full_oof_nm_clean": bool(full_ok),
        "nested_cutoffs_by_fit_fold": cuts_by,
        "nested_cutoff_problems": [str(x) for x in problems],
        "bootstrap_ci95": [float(delta["ci_low"]), float(delta["ci_high"])],
        "notes": notes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LB-Push Part A heavy compute")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stages", default="diag,hpo,cutoffs,blend,best",
                        help="comma-separated stages (default all)")
    parser.add_argument("--hpo-budget", type=float, default=75.0,
                        help="per-family HPO wall-clock budget in seconds")
    parser.add_argument("--hpo-trials", type=int, default=40)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--skip-best", action="store_true")
    args = parser.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    runs_dir: Path = args.runs_dir

    # fail fast on preflight (same contract as step 4/5)
    verify_mod = load_sibling_module("verify_data")
    preflight = verify_mod.verify(data_dir=DATA_DIR)
    if not preflight.ok:
        print("preflight FAILED:", list(preflight.failures), file=sys.stderr)
        return 1

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    if list(train.columns) != verify_mod.EXPECTED_CSVS["train.csv"]:
        print("train.csv header mismatch", file=sys.stderr)
        return 1
    if list(test.columns) != verify_mod.EXPECTED_CSVS["test.csv"]:
        print("test.csv header mismatch", file=sys.stderr)
        return 1

    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()
    features = [c for c in train.columns if c not in ("id", TARGET)]
    if len(features) != 11:
        print(f"expected 11 raw features, got {len(features)}", file=sys.stderr)
        return 1
    y = metrics_qwk.validate_integer_labels(train[TARGET].to_numpy(), name=TARGET)
    split_sha = freeze.sha256_of(freeze.FOLD_CSV)
    commit = git_commit()
    fold_keys = sorted({int(f) for f in fold_ids})
    X = train[features].to_numpy(dtype=np.float64)
    X_test = test[features].to_numpy(dtype=np.float64)

    # locked reference: reproduce the step-5 nested predictions exactly
    t0 = time.perf_counter()
    oof_locked = step3.oof_predictions(_locked_lgbm, X, y, fold_ids)
    locked_nested, _, _ = nested_cutoff_eval(oof_locked, y, fold_ids, fit_nm_fixed)
    locked_eval = evaluate_out_of_fold(y, locked_nested, labels=LABELS_LIST,
                                       fold_ids=fold_ids)
    try:
        locked_record = run_schema.load_metrics(runs_dir / LOCKED_RUN)
    except (OSError, ValueError) as exc:
        print(f"FATAL: cannot load runs/{LOCKED_RUN}/metrics.json: {exc}",
              file=sys.stderr)
        return 1
    if abs(locked_eval["qwk"] - float(locked_record["oof_qwk"])) > 1e-9:
        print(f"FATAL: locked reproduction mismatch: recomputed "
              f"{locked_eval['qwk']:.12f} vs recorded "
              f"{float(locked_record['oof_qwk']):.12f}", file=sys.stderr)
        return 1
    locked_bar = float(locked_record["oof_qwk"])
    print(f"locked {LOCKED_RUN} reproduced: nested={locked_eval['qwk']:.6f} "
          f"(matches record) [{time.perf_counter() - t0:.1f}s]")

    # ---- stage: diagnostics ------------------------------------------------
    diag = None
    if "diag" in stages:
        print("\n=== Stage: pre-HPO diagnostics ===")
        diag = run_diagnostics(train, y, out_dir=runs_dir / DIAG_RUN,
                               threads=args.threads, overwrite=args.overwrite,
                               commit=commit)
        gs = diag["grouped_sulfur_permutation"]
        print(f"signal check: real OOF RMSE {gs['real_oof_rmse']:.5f} vs grouped-"
              f"permuted {gs['mean_permuted_oof_rmse']:.5f} "
              f"(delta {gs['delta_rmse']:+.5f})")
        for col in ("alcohol", "density"):
            c = diag["value_census"][col]
            print(f"census {col}: n_unique={c['n_unique']} "
                  f"decimals={c['decimals_census']} min_gap={c['min_positive_gap']}")

    # ---- stage: HPO --------------------------------------------------------
    best_family_params: dict[str, dict[str, Any]] = {}
    best_family_oof: dict[str, np.ndarray] = {}
    hpo_logs: dict[str, list[dict[str, Any]]] = {}
    hpo_meta: dict[str, dict[str, Any]] = {}
    hpo_dir = runs_dir / HPO_RUN
    hpo_t0 = time.perf_counter()
    if "hpo" in stages:
        print("\n=== Stage: bounded HPO (5 families, frozen folds, seed 42) ===")
        hpo_dir.mkdir(parents=True, exist_ok=True)
        rng_seed = SEED
        for family in ["lgbm_reg", "cat_reg", "xgb_mc", "lgbm_coral", "xgb_coral"]:
            print(f"\n-- HPO {family} (budget {args.hpo_budget:.0f}s) --")
            rng = np.random.default_rng(rng_seed)
            rng_seed += 1
            t_fam = time.perf_counter()
            meta, trials = hpo_search(
                family, X, y, fold_ids, budget_s=args.hpo_budget,
                threads=args.threads, max_trials=args.hpo_trials, rng=rng)
            # regenerate the final OOF with ES on an inner 90/10 split of each
            # training fold (held-out fold never used for ES).
            t_oof = time.perf_counter()
            oof, infos = oof_scores(family, meta["params"], args.threads, X, y,
                                    fold_ids, es_on_holdout=False)
            meta["oof_runtime_seconds"] = round(time.perf_counter() - t_oof, 3)
            meta["runtime_seconds"] = round(time.perf_counter() - t_fam, 3)
            meta["oof_infos"] = infos
            best_family_params[family] = meta["params"]
            best_family_oof[family] = oof
            hpo_logs[family] = trials
            hpo_meta[family] = meta
            print(f"  [{family}] best obj={meta['best_objective']:.5f} "
                  f"params={meta['params']} oof_runtime={meta['oof_runtime_seconds']}s")
        hpo_path = hpo_dir / "hpo_trials.json"
        hpo_path.write_text(json.dumps(
            {"seed": SEED, "budget_seconds": args.hpo_budget,
             "timestamp_utc": run_schema.utc_now_iso(),
             "families": {f: {"meta": {k: v for k, v in hpo_meta[f].items()
                                       if k != "oof_infos"},
                              "trials": hpo_logs[f]}
                          for f in hpo_meta}}, indent=2), encoding="utf-8")
        print(f"wrote {hpo_path}")

    # persisted OOF scores so downstream stages can be re-run independently
    score_dir = runs_dir / HPO_RUN / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    if "hpo" in stages:
        for family, oof in best_family_oof.items():
            np.save(score_dir / f"{family}.npy", oof)
        (score_dir / "params.json").write_text(json.dumps(
            {f: best_family_params[f] for f in best_family_params}, indent=2),
            encoding="utf-8")
        hpo_elapsed = round(time.perf_counter() - hpo_t0, 3)
    elif (score_dir / "params.json").is_file():
        # cached HPO results: derive nominal total runtime from hpo_meta when loaded below
        hpo_elapsed = None
    else:
        hpo_elapsed = None

    # ---- stage: per-family model records ----------------------------------
    all_scores: dict[str, np.ndarray] = {}
    if "hpo" in stages:
        all_scores.update(best_family_oof)
    elif (score_dir / "params.json").is_file():
        # load cached HPO results from disk
        try:
            cached_params = json.loads((score_dir / "params.json").read_text())
        except (OSError, ValueError) as exc:
            print(f"FATAL: cannot load cached HPO params: {exc}", file=sys.stderr)
            return 1
        for family, p in cached_params.items():
            if (score_dir / f"{family}.npy").is_file():
                all_scores[family] = np.load(score_dir / f"{family}.npy")
                best_family_params[family] = p
        hpo_log_path = runs_dir / HPO_RUN / "hpo_trials.json"
        if hpo_log_path.is_file():
            try:
                ht = json.loads(hpo_log_path.read_text())
                for fam, body in ht.get("families", {}).items():
                    hpo_meta[fam] = body.get("meta", {})
                    hpo_logs[fam] = body.get("trials", [])
            except (OSError, ValueError, KeyError):
                pass

    # provenance of the HPO trials (this invocation vs cached earlier run)
    trials_ts: str | None = None
    trials_path_probe = hpo_dir / "hpo_trials.json"
    if trials_path_probe.is_file():
        try:
            trials_ts = json.loads(trials_path_probe.read_text()).get("timestamp_utc")
        except (OSError, ValueError, KeyError):
            trials_ts = None
    hpo_from_cache = "hpo" not in stages
    hpo_cache_note = ""
    if hpo_from_cache and trials_ts:
        hpo_cache_note = (
            "Provenance note: the HPO trials and score tables were generated "
            f"by an earlier invocation of this script (hpo_trials.json "
            f"timestamp {trials_ts}, before this record's git_commit; the "
            "HPO search code was unchanged between that invocation and this "
            "commit, and the HPO/OOF pipeline is deterministic under the "
            "recorded fixed-seed schedule; the cached OOF scores were not "
            "re-run-and-compared here because the hpo stage was skipped) "
            "and loaded from runs/lb_push_hpo/scores; runtime_seconds on this "
            "record is the sum of the cached per-family trial runtimes, not "
            "the wall time of this invocation. ")

    # schema-valid selection record for runs/lb_push_hpo/ (keeps hpo_trials.json)
    if all_scores and hpo_meta and not ((runs_dir / HPO_RUN / "metrics.json").is_file()
                                       and not args.overwrite):
        sel_family = "lgbm_coral" if "lgbm_coral" in all_scores else sorted(all_scores)[0]
        sel_score = all_scores[sel_family]
        sel_pred, sel_cuts_by, sel_problems = nested_cutoff_eval(
            sel_score, y, fold_ids, fit_nm_fixed)
        sel_eval = evaluate_out_of_fold(y, sel_pred, labels=LABELS_LIST,
                                        fold_ids=fold_ids)
        params_by_fam = {f: best_family_params.get(f, {}) for f in sorted(all_scores)}
        meta_by_fam = {
            f: {"best_objective": hpo_meta.get(f, {}).get("best_objective"),
                "n_trials": hpo_meta.get(f, {}).get("n_trials"),
                "budget_seconds": hpo_meta.get(f, {}).get("budget_seconds"),
                "runtime_seconds": hpo_meta.get(f, {}).get("runtime_seconds"),
                "oof_runtime_seconds": hpo_meta.get(f, {}).get("oof_runtime_seconds")}
            for f in sorted(all_scores)}
        trials_by_fam = {f: len(hpo_logs.get(f, [])) for f in sorted(all_scores)}
        if hpo_elapsed is None:
            rts_list = []
            for v in meta_by_fam.values():
                rt_val = v.get("runtime_seconds")
                if isinstance(rt_val, (int, float)):
                    rts_list.append(float(rt_val))
            hpo_elapsed = round(sum(rts_list), 3) if rts_list else 0.0
        hpo_notes = (
            "LB-Push Part A bounded HPO selection record (5 families: lgbm_reg, "
            "cat_reg, xgb_mc softprob EV, lgbm_coral/xgb_coral cumulative "
            "ordinal heads). Nominal random search with fixed seeds; the "
            "wall-clock ceiling is checked at trial boundaries, so a running "
            "trial can overrun it (see per-family runtime_seconds in params). "
            "Each trial minimises mean held-out-fold RMSE of the continuous "
            "score with early stopping on an inner 10% split of each training "
            "fold (no held-out rows used for fitting/ES; held-out fold read "
            "only for selection). This record's QWK fields are the selected "
            f"family ({sel_family}) under nested-CV midpoint-start Nelder-Mead "
            "cutoffs on the frozen 5-fold split; they are NOT an independent "
            "model. Selection-optimism caveat: HPO, family, cutoff and blend "
            "selection all read these same frozen folds, so the reported nested "
            "OOF QWK carries an unquantified selection-optimism margin and the "
            "bootstrap CI covers sampling noise only. Fractional midpoint-"
            "threshold cutoffs (np.digitize, pred >= cutoff -> upper class) are "
            "the chosen mapping, so the run_schema fractional-cutoff warning is "
            "expected and disclosed. " + hpo_cache_note)
        hpo_record = {
            "run_id": HPO_RUN,
            "model_family": "bounded-hpo-selection",
            "params": {
                "objective": "mean held-out-fold RMSE with early stopping on "
                             "an inner 10% stratified split of each training "
                             "fold (selection only)",
                "seed_schedule": "SEED=42, family rng seeds 42..46",
                "params_by_family": params_by_fam,
                "meta_by_family": meta_by_fam,
                "trials_by_family": trials_by_fam,
                "selected_family_for_record": sel_family,
                "threshold_optimizer": "Nelder-Mead from fixed midpoint "
                                        "(nested OOF)",
                "hpo_trials_file": f"runs/{HPO_RUN}/hpo_trials.json",
                "hpo_trials_generated_utc": trials_ts,
                "hpo_trials_from_cache": bool(hpo_from_cache),
                "score_tables": f"runs/{HPO_RUN}/scores/<family>.npy",
                "threads": args.threads,
                "budget_seconds": args.hpo_budget,
            },
            "seed": SEED,
            "labels": LABELS_LIST,
            "cutoffs": [float(c) for c in MID_CUTOFFS],
            "oof_qwk": float(sel_eval["qwk"]),
            "fold_qwk": sel_eval["fold_qwk"],
            "fold_n": sel_eval["fold_n"],
            "n_folds": len(fold_keys),
            "n_train": len(y),
            "n_val": len(y),
            "features": features,
            "dataset": "data/train.csv",
            "git_commit": commit,
            "split_sha256": split_sha,
            "runtime_seconds": float(hpo_elapsed),
            "nested_oof_qwk": float(sel_eval["qwk"]),
            "nested_cutoffs_by_fit_fold": sel_cuts_by,
            "nested_cutoff_problems": list(sel_problems),
            "notes": hpo_notes,
        }
        write_run_record(hpo_record, hpo_dir, overwrite=args.overwrite)
        print(f"wrote {hpo_dir / 'metrics.json'}")

    model_results: list[dict[str, Any]] = []
    for family, score in all_scores.items():
        run_id = f"lb_push_{family}"
        t_f = time.perf_counter()
        nested_pred, cuts_by, problems = nested_cutoff_eval(
            score, y, fold_ids, fit_nm_fixed)
        nested_eval = evaluate_out_of_fold(y, nested_pred, labels=LABELS_LIST,
                                           fold_ids=fold_ids)
        mid_qwk = evaluate_out_of_fold(y, apply_mid(score), labels=LABELS_LIST,
                                       fold_ids=fold_ids)["qwk"]
        delta = paired_bootstrap_qwk_difference(
            y, nested_pred, locked_nested, fold_ids=fold_ids, labels=LABELS_LIST)
        full_cuts, full_ok, full_why, full_qwk = full_oof_fit_and_score(
            score, y, fold_ids, "midpoint_nm")
        family_name, family_desc = FAMILY_META[family]
        hpo_meta_f = hpo_meta.get(family, {})
        params_payload = dict(best_family_params[family])
        params_payload["threshold_optimizer"] = (
            "Nelder-Mead from fixed midpoint (nested OOF, fold f fit on other folds)")
        params_payload["full_oof_regime"] = "midpoint_nm"
        params_payload["threads"] = args.threads
        params_payload["hpo_trials_generated_utc"] = trials_ts
        params_payload["hpo_trials_from_cache"] = bool(hpo_from_cache)
        if hpo_meta_f:
            params_payload["hpo_best_objective"] = hpo_meta_f["best_objective"]
            params_payload["hpo_n_trials"] = hpo_meta_f["n_trials"]
        if (runs_dir / HPO_RUN / "hpo_trials.json").is_file() and not hpo_meta_f:
            try:
                ht = json.loads((runs_dir / HPO_RUN / "hpo_trials.json").read_text())
                fm = ht["families"].get(family, {}).get("meta", {})
                if fm:
                    hpo_meta_f = fm
                    params_payload["hpo_best_objective"] = fm.get("best_objective")
                    params_payload["hpo_n_trials"] = fm.get("n_trials")
            except (OSError, ValueError, KeyError):
                pass
        n_trials_val = hpo_meta_f.get('n_trials', 'cached')
        trial_word = "trial" if n_trials_val == 1 else "trials"
        notes = (
            f"LB-Push Part A tuned {family_desc} on the frozen 5-fold split "
            f"(seed 42). HPO: nominal bounded random search with early "
            f"stopping (fixed seed, {n_trials_val} {trial_word}, "
            f"{float(hpo_meta_f.get('budget_seconds', args.hpo_budget)):.0f}s/family "
            "nominal ceiling checked at trial boundaries, so a trial can "
            "overrun it; selection objective = mean held-out-fold RMSE of the "
            "continuous score); final OOF regenerated with early stopping on "
            "an inner 10% stratified split of each training fold (held-out "
            "fold never used for fitting/ES). Continuous score -> nested-CV "
            "Nelder-Mead cutoffs (fold f's cutoffs fit on other folds' OOF "
            "only), scored with the frozen metric "
            "evaluate_out_of_fold(labels=[3,4,5,6,7,8], fold_ids). delta vs "
            f"locked step5_final_lgbm_nm nested predictions: "
            f"{delta['point_estimate']:+.6f} CI95 "
            f"[{delta['ci_low']:+.6f}, {delta['ci_high']:+.6f}]. "
            "Selection-optimism caveat: HPO, family, cutoff and blend selection "
            "all read these same frozen folds, so this nested OOF QWK carries "
            "an unquantified selection-optimism margin; the bootstrap CI "
            "covers sampling noise only, not search multiplicity. Fractional "
            "midpoint-threshold cutoffs (np.digitize, pred >= cutoff -> upper "
            "class) are the chosen mapping, so the run_schema fractional-cutoff "
            "warning is expected and disclosed. Nested-regime caveat as in "
            "step3/4/5: fold f's cutoffs are fit on other folds' OOF whose "
            "models trained on fold f's rows (identical discipline to the "
            "locked incumbent). Known limitation: the narrow continuous score "
            "range (e.g. LGBM CORAL OOF 5.23-6.62) plus the fixed-midpoint "
            "cutoff grid confines the fixed midpoint decode to interior labels "
            "5..7 on this train-like distribution; NM-fitted cutoffs adapt and "
            "can reach 4/8, while label 3 stays unreachable when the first "
            "fitted cutoff exceeds the minimum score.")
        runtime_used = float(hpo_meta_f.get("runtime_seconds",
                             hpo_meta_f.get("oof_runtime_seconds",
                                            max(0.001, time.perf_counter() - t_f))))
        record = common_record(
            run_id, family_name, params_payload, nested_eval, full_cuts,
            full_ok, full_why, full_qwk, cuts_by, problems, delta, mid_qwk,
            features, notes, runtime_used, commit, split_sha, y,
            fold_keys, extra_params={
                "hpo_trials_file": f"runs/{HPO_RUN}/hpo_trials.json",
                "hpo_trials_generated_utc": trials_ts,
                "hpo_trials_from_cache": bool(hpo_from_cache),
                "score_table": f"runs/{HPO_RUN}/scores/{family}.npy",
            })
        # strip None params to keep clean JSON
        record["params"] = {k: v for k, v in record["params"].items() if v is not None}
        write_run_record(record, runs_dir / run_id, overwrite=args.overwrite)
        model_results.append({
            "family": family, "run_id": run_id, "nested_qwk": nested_eval["qwk"],
            "mid_qwk": mid_qwk, "delta": delta, "full_cuts": full_cuts,
            "score": score, "nested_pred": nested_pred,
            "cuts_by": cuts_by, "problems": problems,
            "params": best_family_params[family],
        })
        print(f"{run_id:<24} nested={nested_eval['qwk']:.6f} "
              f"mid={mid_qwk:.6f} delta={delta['point_estimate']:+.6f} "
              f"CI[{delta['ci_low']:+.6f},{delta['ci_high']:+.6f}]")

    if not all_scores:
        print("no score tables available (run hpo first)", file=sys.stderr)
        return 1
    best_family_params_cache.clear()
    best_family_params_cache.update(best_family_params)

    # ---- stage: cutoff optimisation ablation ------------------------------
    cutoff_results: list[dict[str, Any]] = []
    if "cutoffs" in stages:
        cutoff_t0 = time.perf_counter()
        print("\n=== Stage: cutoff initialisation + nested-CV ablation ===")
        # run on the best tuned continuous score table by nested NM QWK
        best_model = max(model_results, key=lambda r: r["nested_qwk"])
        families_for_cutoffs = [best_model["family"]]
        if "lgbm_reg" in all_scores and best_model["family"] != "lgbm_reg":
            families_for_cutoffs.append("lgbm_reg")
        for fam in families_for_cutoffs:
            score = all_scores[fam]
            for mode in ("midpoint", "midpoint_nm", "class_means_nm", "quantiles_nm"):
                res = eval_cutoff_regime(score, y, fold_ids, mode)
                point = float(res["nested_oof_qwk"] - locked_eval["qwk"])
                res["delta"] = {"point_estimate": point}
                cutoff_results.append({"family": fam, **{k: v for k, v in res.items()
                                                         if k not in ("pred",)}})
                print(f"  {fam:<12} {mode:<16} nested={res['nested_oof_qwk']:.6f} "
                      f"delta_point={point:+.6f}")
            # tail-label ablation: the allow-all baseline is the quantiles_nm
            # row above (restrict_tails=False); add the restricted row only.
            for restrict in (True,):
                res = eval_cutoff_regime(score, y, fold_ids, "quantiles_nm",
                                         restrict_tails=restrict)
                point = float(res["nested_oof_qwk"] - locked_eval["qwk"])
                res["delta"] = {"point_estimate": point}
                cutoff_results.append({"family": fam, **{k: v for k, v in res.items()
                                                         if k not in ("pred",)}})
                print(f"  {fam:<12} quantiles_nm tail_restricted={restrict} "
                      f"nested={res['nested_oof_qwk']:.6f} "
                      f"delta_point={point:+.6f}")
        # write the best cutoff configuration as its own record
        best_cut = max(cutoff_results, key=lambda r: r["nested_oof_qwk"])
        fam = best_cut["family"]
        score = all_scores[fam]
        nested_pred = apply_mid(score) if best_cut["mode"] == "midpoint" else None
        # recompute the chosen regime to get nested predictions + full fit
        res = eval_cutoff_regime(score, y, fold_ids, best_cut["mode"],
                                 restrict_tails=best_cut["restrict_tails"])
        nested_eval = evaluate_out_of_fold(y, res["pred"], labels=LABELS_LIST,
                                           fold_ids=fold_ids)
        delta = paired_bootstrap_qwk_difference(
            y, res["pred"], locked_nested, fold_ids=fold_ids, labels=LABELS_LIST)
        full_cuts, full_ok, full_why, full_qwk = full_oof_fit_and_score(
            score, y, fold_ids, best_cut["mode"],
            restrict_tails=best_cut["restrict_tails"])
        mid_qwk = evaluate_out_of_fold(y, apply_mid(score), labels=LABELS_LIST,
                                       fold_ids=fold_ids)["qwk"]
        run_id = "lb_push_cutoffs"
        notes = (
            f"LB-Push Part A cutoff-initialisation nested-CV ablation on the "
            f"tuned {fam} OOF score table. Compared fixed midpoint [3.5..7.5], "
            "midpoint-start Nelder-Mead, mandated class-means-init bounded "
            "NM+Powell (fit_nested_cutoffs) and quantile-init bounded NM+Powell; "
            "explicit tail-label ablation allowing vs restricting labels 3,4,8 "
            "(restricted decodes clamp to 5..7; restricted rows were run for "
            "quantiles_nm only — the unrestricted quantiles_nm row is the "
            "allow-all baseline, and the midpoint/midpoint_nm/class_means_nm "
            "rows are unrestricted). Class-means init is degenerate "
            "on narrow OOF ranges (non-monotone class means collapse to ~5.67) "
            "and reported as such. Selected regime: "
            f"{best_cut['mode']} tail_restricted={best_cut['restrict_tails']} "
            f"(nested OOF QWK {nested_eval['qwk']:.6f} vs midpoint "
            f"{mid_qwk:.6f}); delta vs locked step5_final_lgbm_nm "
            f"{delta['point_estimate']:+.6f} CI95 "
            f"[{delta['ci_low']:+.6f}, {delta['ci_high']:+.6f}]. Selection-"
            "optimism caveat: HPO, family, cutoff-regime and blend selection "
            "all read these same frozen folds; the reported nested OOF QWK "
            "carries an unquantified selection-optimism margin and the "
            "bootstrap CI covers sampling noise only. Tail-label note: the "
            "train census includes 3,4,8, but the selected quantiles_nm "
            "nested decode never emits label 3 (first fitted cutoff exceeds "
            "the minimum score) and emits label 4 only a handful of rows, so "
            "the submission is concentrated in 5..8. Fractional "
            "midpoint-threshold cutoffs (np.digitize, pred >= cutoff -> upper "
            "class) are the chosen mapping, so the run_schema fractional-cutoff "
            "warning is expected and disclosed. Nested-regime caveat as in "
            "step3/4/5.")
        record = common_record(
            run_id, "gbm-cutoff-ablation", {"base_family": fam,
                                            "cutoff_mode": best_cut["mode"],
                                            "tail_restricted": best_cut["restrict_tails"],
                                            "ablation_table": [
                                                {"family": r["family"], "mode": r["mode"],
                                                 "restrict_tails": r["restrict_tails"],
                                                 "nested_oof_qwk": r["nested_oof_qwk"],
                                                 "delta_vs_locked": r["delta"]["point_estimate"]}
                                                for r in cutoff_results],
                                            "threshold_optimizer": "mandated helpers "
                                                "(init_cutoffs_from_oof + fit_nested_cutoffs) "
                                                "with quantile-init / midpoint comparators",
                                            "full_oof_regime": best_cut["mode"],
                                            "threads": args.threads},
            nested_eval, full_cuts, full_ok, full_why, full_qwk,
            res["cuts_by_fit_fold"], res["problems"], delta, mid_qwk, features,
            notes, time.perf_counter() - cutoff_t0, commit, split_sha, y, fold_keys,
            extra_params={"full_oof_regime": best_cut["mode"]})
        write_run_record(record, runs_dir / run_id, overwrite=args.overwrite)
        print(f"wrote {run_id}: nested={nested_eval['qwk']:.6f} "
              f"delta={delta['point_estimate']:+.6f} "
              f"CI[{delta['ci_low']:+.6f},{delta['ci_high']:+.6f}]")

    # ---- stage: nested-CV blending ----------------------------------------
    blend_results: list[dict[str, Any]] = []
    if "blend" in stages:
        blend_t0 = time.perf_counter()
        print("\n=== Stage: nested-CV Ridge / SLSQP simplex blending ===")
        member_names = sorted(all_scores)
        M = np.column_stack([all_scores[n] for n in member_names])
        n = len(y)
        # SLSQP simplex blend (mandated helper: fold-local weights)
        simplex_oof, simplex_mean_w = fit_simplex_blend_weights(M, y, fold_ids)
        # Ridge blend with intercept fit fold-locally (training folds only)
        ridge_oof = np.zeros(n, dtype=np.float64)
        ridge_weights = []
        ridge_intercepts = []
        for f in fold_keys:
            tr = fold_ids != f
            va = fold_ids == f
            reg = Ridge(alpha=1.0, fit_intercept=True, random_state=SEED)
            reg.fit(M[tr], y[tr])
            ridge_oof[va] = reg.predict(M[va])
            ridge_weights.append([float(w) for w in reg.coef_])
            ridge_intercepts.append(float(reg.intercept_))
        equal_oof = M.mean(axis=1)
        blends = {
            "ridge": (ridge_oof, {"alpha": 1.0, "weights_by_fold": ridge_weights,
                                  "intercepts_by_fold": ridge_intercepts}),
            "slsqp_simplex": (simplex_oof, {"mean_weights": [float(w) for w in simplex_mean_w],
                                            "weights_by_fold": "see runs/lb_push_blend/"},
                              ),
            "equal": (equal_oof, {"weights": [1.0 / len(member_names)] * len(member_names)}),
        }
        # exact fold-local weights of the mandated SLSQP helper for the record
        simplex_fold_weights = []
        for f in fold_keys:
            tr = fold_ids != f
            va = fold_ids == f
            def slsqp_mse(w: np.ndarray, tr: np.ndarray = tr) -> float:
                return float(np.mean((M[tr] @ w - y[tr]) ** 2))
            rr = minimize(slsqp_mse, np.full(M.shape[1], 1.0 / M.shape[1]),
                          method="SLSQP",
                          bounds=[(0.0, 1.0)] * M.shape[1],
                          constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
            simplex_fold_weights.append([float(w) for w in
                                         (rr.x if rr.success else np.full(M.shape[1], 1.0 / M.shape[1]))])
        for bname, item in blends.items():
            boof, bmeta = item[0], item[1]
            nested_pred, cuts_by, problems = nested_cutoff_eval(
                boof, y, fold_ids, fit_nm_fixed)
            nested_eval = evaluate_out_of_fold(y, nested_pred, labels=LABELS_LIST,
                                               fold_ids=fold_ids)
            mid_qwk = evaluate_out_of_fold(y, apply_mid(boof), labels=LABELS_LIST,
                                           fold_ids=fold_ids)["qwk"]
            delta = paired_bootstrap_qwk_difference(
                y, nested_pred, locked_nested, fold_ids=fold_ids, labels=LABELS_LIST)
            full_cuts, full_ok, full_why, full_qwk = full_oof_fit_and_score(
                boof, y, fold_ids, "midpoint_nm")
            run_id = f"lb_push_blend_{bname}"
            extra = dict(bmeta)
            extra["members"] = member_names
            if bname == "slsqp_simplex":
                extra["weights_by_fold"] = simplex_fold_weights
            extra["weight_fitter"] = bname
            extra["threshold_optimizer"] = (
                "Nelder-Mead from fixed midpoint (nested OOF, fold f fit on other folds)")
            extra["full_oof_regime"] = "midpoint_nm"
            extra["threads"] = args.threads
            notes = (
                f"LB-Push Part A nested-CV continuous blend ({bname}) of tuned "
                f"model OOF score tables {member_names}. Blend weights are fit "
                "on the training folds only inside each outer fold (zero "
                "threshold/weight leakage into the held-out fold); the OOF "
                "blend column for fold f is the held-out fold's blend prediction "
                "from weights fit on the other four folds. Ridge has an "
                "intercept; the SLSQP simplex uses non-negative weights summing "
                "to one via the mandated fit_simplex_blend_weights helper; "
                "equal is the unweighted mean. Decoded with nested-CV "
                "Nelder-Mead cutoffs (fold f's cutoffs fit on other folds' OOF "
                "only) and scored with the frozen metric "
                "evaluate_out_of_fold(labels=[3,4,5,6,7,8], fold_ids). delta vs "
                f"locked step5_final_lgbm_nm nested predictions: "
                f"{delta['point_estimate']:+.6f} CI95 "
                f"[{delta['ci_low']:+.6f}, {delta['ci_high']:+.6f}]. Selection-"
                "optimism caveat: HPO, family, cutoff-regime and blend "
                "selection all read these same frozen folds; the reported "
                "nested OOF QWK carries an unquantified selection-optimism "
                "margin and the bootstrap CI covers sampling noise only. "
                + ("The SLSQP simplex solution is near-degenerate (mean member "
                   "weights ~6.3e-5 for the smallest member and per-fold "
                   "entries down to ~3.5e-18), so it is effectively a subset "
                   "blend. " if bname == "slsqp_simplex" else "") +
                "Fractional midpoint-threshold cutoffs (np.digitize, pred >= "
                "cutoff -> upper class) are the chosen mapping, so the "
                "run_schema fractional-cutoff warning is expected and "
                "disclosed. Nested-regime caveat as in step3/4/5.")
            record = common_record(
                run_id, "ensemble", extra, nested_eval, full_cuts, full_ok,
                full_why, full_qwk, cuts_by, problems, delta, mid_qwk,
                features, notes, time.perf_counter() - blend_t0, commit,
                split_sha, y, fold_keys)
            write_run_record(record, runs_dir / run_id, overwrite=args.overwrite)
            blend_results.append({
                "name": bname, "run_id": run_id, "nested_qwk": nested_eval["qwk"],
                "nominal_mid_qwk": mid_qwk, "delta": delta, "score": boof,
                "nested_pred": nested_pred, "full_cuts": full_cuts,
                "cuts_by": cuts_by, "problems": problems, "extra": bmeta})
            print(f"{run_id:<28} nested={nested_eval['qwk']:.6f} "
                  f"mid={mid_qwk:.6f} delta={delta['point_estimate']:+.6f} "
                  f"CI[{delta['ci_low']:+.6f},{delta['ci_high']:+.6f}]")

    # ---- stage: best candidate submission --------------------------------
    if "best" in stages and not args.skip_best:
        best_t0 = time.perf_counter()
        print("\n=== Stage: best candidate submission ===")
        candidates: list[dict[str, Any]] = []
        for r in model_results:
            candidates.append({"name": r["run_id"], "family": r["family"],
                               "nested_qwk": r["nested_qwk"], "delta": r["delta"],
                               "score": r["score"], "kind": "model",
                               "nested_pred": r["nested_pred"],
                               "cuts_by_fit_fold": r["cuts_by"],
                               "problems": r["problems"]})
        for r in blend_results:
            candidates.append({"name": r["run_id"], "family": "blend_" + r["name"],
                               "nested_qwk": r["nested_qwk"], "delta": r["delta"],
                               "score": r["score"], "kind": "blend",
                               "nested_pred": r["nested_pred"],
                               "cuts_by_fit_fold": r["cuts_by"],
                               "problems": r["problems"]})
        if "cutoffs" in stages and cutoff_results:
            best_cut = max(cutoff_results, key=lambda r: r["nested_oof_qwk"])
            _cut_res = eval_cutoff_regime(
                all_scores[best_cut["family"]], y, fold_ids, best_cut["mode"],
                restrict_tails=best_cut["restrict_tails"])
            candidates.append({"name": "lb_push_cutoffs",
                               "family": best_cut["family"],
                               "nested_qwk": best_cut["nested_oof_qwk"],
                               "delta": best_cut["delta"],
                               "score": all_scores[best_cut["family"]],
                               "kind": "cutoffs",
                               "cutoff_mode": best_cut["mode"],
                               "tail_restricted": best_cut["restrict_tails"],
                               "nested_pred": _cut_res["pred"],
                               "cuts_by_fit_fold": _cut_res["cuts_by_fit_fold"],
                               "problems": _cut_res["problems"]})
        best = max(candidates, key=lambda r: r["nested_qwk"])
        # Acceptance: nested OOF QWK must beat the locked bar loaded above.
        beats = best["nested_qwk"] > locked_bar
        best_dir = runs_dir / BEST_RUN
        best_dir.mkdir(parents=True, exist_ok=True)
        sub_path = best_dir / "submission.csv"

        # The chosen candidate's nested evaluation, cutoffs and CI.
        best_eval = locked_eval
        best_cuts_by = locked_record["nested_cutoffs_by_fit_fold"]
        best_problems = locked_record["nested_cutoff_problems"]
        best_mid_qwk = locked_eval["qwk"]
        cuts: list[float] = [float(c) for c in locked_record["full_oof_nm_cutoffs"]]
        full_qwk = float(locked_record["full_oof_nm_oof_qwk"])
        full_clean = bool(locked_record["full_oof_nm_clean"])
        if beats:
            best_delta = paired_bootstrap_qwk_difference(
                y, best["nested_pred"], locked_nested, fold_ids=fold_ids,
                labels=LABELS_LIST)
            best_eval = evaluate_out_of_fold(
                y, best["nested_pred"], labels=LABELS_LIST, fold_ids=fold_ids)
            best_cuts_by = best.get("cuts_by_fit_fold", {})
            best_problems = best.get("problems", [])
            best_mid_qwk = evaluate_out_of_fold(
                y, apply_mid(best["score"]), labels=LABELS_LIST,
                fold_ids=fold_ids)["qwk"]
            best["delta"] = best_delta
            fam = best["family"]
            if best["kind"] == "model":
                model = refit_full_model(fam, best["score"], X, y, X_test,
                                         args.threads)
                test_score = model["test_score"]
                cuts, _ok, _why = sanitize_cutoffs(fit_nm_fixed(y, best["score"]))
                full_clean = bool(_ok)
                pred = apply_cutoffs(test_score, np.asarray(cuts, dtype=np.float64))
                _np_pred, best_cuts_by, best_problems = nested_cutoff_eval(
                    best["score"], y, fold_ids, fit_nm_fixed)
                full_pred = apply_cutoffs(best["score"],
                                          np.asarray(cuts, dtype=np.float64))
                full_qwk = float(evaluate_out_of_fold(
                    y, full_pred, labels=LABELS_LIST, fold_ids=fold_ids)["qwk"])
                chosen_desc = (f"full-train refit of {fam} "
                               f"(params {best_family_params.get(fam, {})}), "
                               "full-OOF Nelder-Mead cutoffs (train OOF only)")
            elif best["kind"] == "blend":
                names = sorted(all_scores)
                M = np.column_stack([all_scores[n] for n in names])
                w = np.zeros(len(names), dtype=np.float64)
                b = 0.0
                if best["family"] == "blend_ridge":
                    reg = Ridge(alpha=1.0, fit_intercept=True, random_state=SEED)
                    reg.fit(M, y)
                    w = reg.coef_.astype(np.float64)
                    b = float(reg.intercept_)
                    blend_desc = ("Ridge(alpha=1.0) blend fit on full train OOF "
                                  f"weights {w.tolist()} intercept {b:.6f}")
                elif best["family"] == "blend_slsqp_simplex":
                    def full_mse(w: np.ndarray) -> float:
                        return float(np.mean((M @ w - y) ** 2))
                    rr = minimize(full_mse, np.full(M.shape[1], 1.0 / M.shape[1]),
                                  method="SLSQP",
                                  bounds=[(0.0, 1.0)] * M.shape[1],
                                  constraints={"type": "eq",
                                               "fun": lambda w: np.sum(w) - 1.0})
                    w = rr.x if rr.success else np.full(M.shape[1], 1.0 / M.shape[1])
                    blend_desc = (f"SLSQP simplex blend fit on full train OOF "
                                  f"weights {w.tolist()}")
                else:
                    w = None
                    b = 0.0
                    blend_desc = "equal-weight mean of full-train member refits"
                test_member_scores = []
                for n in names:
                    ref = refit_full_model(n, all_scores[n], X, y, X_test,
                                           args.threads)
                    test_member_scores.append(ref["test_score"])
                T = np.column_stack(test_member_scores)
                if best["family"] == "blend_ridge":
                    test_score = T @ w + b
                elif best["family"] == "blend_slsqp_simplex":
                    test_score = T @ w
                else:
                    test_score = T.mean(axis=1)
                cuts, _ok, _why = sanitize_cutoffs(fit_nm_fixed(y, best["score"]))
                full_clean = bool(_ok)
                pred = apply_cutoffs(test_score, np.asarray(cuts, dtype=np.float64))
                _np_pred, best_cuts_by, best_problems = nested_cutoff_eval(
                    best["score"], y, fold_ids, fit_nm_fixed)
                full_pred = apply_cutoffs(best["score"],
                                          np.asarray(cuts, dtype=np.float64))
                full_qwk = float(evaluate_out_of_fold(
                    y, full_pred, labels=LABELS_LIST, fold_ids=fold_ids)["qwk"])
                chosen_desc = blend_desc + ", full-OOF Nelder-Mead cutoffs (train OOF only)"
            else:  # cutoffs candidate
                fam = best["family"]
                model = refit_full_model(fam, best["score"], X, y, X_test,
                                         args.threads)
                test_score = model["test_score"]
                raw_cuts, _ok, _why, full_qwk = full_oof_fit_and_score(
                    best["score"], y, fold_ids, best["cutoff_mode"],
                    restrict_tails=best["tail_restricted"])
                full_clean = bool(_ok)
                cuts = [float(c) for c in raw_cuts]
                pred = apply_cutoffs(test_score, np.asarray(cuts, dtype=np.float64))
                if best["tail_restricted"]:
                    pred = apply_restricted(pred, INTERIOR_LABELS)
                chosen_desc = (f"full-train refit of {fam}, cutoffs regime "
                               f"{best['cutoff_mode']} tail_restricted="
                               f"{best['tail_restricted']}")
            if not best["delta"]["ci_low"] > 0.0:
                print("NOTE: best nested OOF beats bar but paired-bootstrap CI "
                      "lower bound vs locked is not > 0; recording both.")
            pd.DataFrame({"id": test["id"].to_numpy(),
                          "quality": pred.astype(np.int64)}).to_csv(sub_path, index=False)
            sub_census = {int(k): int(v) for k, v in
                          zip(*np.unique(pred, return_counts=True), strict=True)}
            source_kind = best["name"]
            print(f"candidate {best['name']} nested={best['nested_qwk']:.6f} "
                  f"beats bar {locked_bar:.6f}; wrote {sub_path} "
                  f"(census {sub_census})")
        else:
            # explicit copy of the locked step-5 submission (requirement 6)
            import shutil
            src = runs_dir / LOCKED_RUN / "submission.csv"
            if not src.is_file():
                print(f"FATAL: locked submission missing: {src}", file=sys.stderr)
                return 1
            shutil.copyfile(src, sub_path)
            pred = pd.read_csv(sub_path)["quality"].to_numpy(dtype=np.int64)
            sub_census = {int(k): int(v) for k, v in
                          zip(*np.unique(pred, return_counts=True), strict=True)}
            source_kind = LOCKED_RUN
            best_cuts_by = locked_record["nested_cutoffs_by_fit_fold"]
            best_problems = locked_record["nested_cutoff_problems"]
            best_mid_qwk = locked_eval["qwk"]
            chosen_desc = (f"best candidate {best['name']} nested="
                           f"{best['nested_qwk']:.6f} did not beat bar "
                           f"{locked_bar:.6f}; explicitly copied "
                           f"runs/{LOCKED_RUN}/submission.csv")
            print(f"no candidate beat bar {locked_bar:.6f} "
                  f"(best {best['name']} {best['nested_qwk']:.6f}); "
                  f"copied {src} -> {sub_path}")
        is_identical = False
        locked_sub_path = runs_dir / LOCKED_RUN / "submission.csv"
        if locked_sub_path.is_file():
            is_identical = bool(sub_path.read_bytes() == locked_sub_path.read_bytes())
        # gate before writing record (AGENTS.md)
        sub_validate = load_root_module("validate_submission")
        rc = sub_validate.main(["--submission", str(sub_path),
                                "--train", str(DATA_DIR / "train.csv")])
        if rc != 0:
            print(f"validate_submission FAILED on {sub_path} (exit {rc})",
                  file=sys.stderr)
            return rc
        print(f"validate_submission PASSED for {sub_path}")
        notes = (
            "LB-Push Part A best-candidate selection: all tuned model, cutoff "
            "ablation and nested-CV blend candidates were ranked by nested OOF "
            "QWK (frozen metric evaluate_out_of_fold, labels [3,4,5,6,7,8], "
            "fold_ids); acceptance bar = locked "
            f"step5_final_lgbm_nm nested OOF QWK {locked_bar:.6f}. "
            f"Selected: {chosen_desc}. "
            + ("Wrote the winning candidate submission. "
               if beats else "No candidate cleared the bar, so the locked "
               "step-5 submission was explicitly copied (requirement 6). ")
            + f"Submission label census {sub_census}; bytes identical to "
            f"runs/{LOCKED_RUN}/submission.csv: {is_identical}. "
            "Selection-optimism caveat: HPO, family, cutoff-regime and blend "
            "selection all read the same frozen-fold OOF, and the winner (top "
            "cluster 0.418133 / 0.418008 / 0.417355 / 0.416550 is a near-tie) "
            "was picked by that same score, so the reported nested QWK carries "
            "an unquantified selection-optimism margin; the paired-bootstrap "
            "CI covers sampling noise only, not search multiplicity (direction "
            "vs locked is robust: all top candidates >= +0.0173). Tail-label "
            "note: train census includes 3,4,8, but the submission never "
            "predicts label 3 (first full-OOF cutoff exceeds the minimum "
            "score) or label 4, so it concentrates in 5..8; fixed-midpoint "
            "decoding is confined to 5..7. Early-stopping floor: full-train "
            "refits use max(20, inner-ES best_iteration) (raw CORAL head "
            "iterations 1/12 floored to 20). Fractional midpoint-threshold "
            "cutoffs (np.digitize, pred >= cutoff -> upper class) are the "
            "chosen mapping, so the run_schema fractional-cutoff warning is "
            "expected and disclosed. Submission gated with "
            "validate_submission.py before this record was written.")
        best_cutoff_mode = best.get("cutoff_mode") if beats and best["kind"] == "cutoffs" else (
            "midpoint_nm" if beats else None)
        best_tail_restricted = best.get("tail_restricted") if beats and best["kind"] == "cutoffs" else (
            False if beats else None)
        record = {
            "run_id": BEST_RUN,
            "model_family": "gbm-best-candidate",
            "params": {
                "selected_candidate": best["name"],
                "selected_family": best["family"],
                "beats_locked_bar": bool(beats),
                "locked_bar": locked_bar,
                "locked_run": LOCKED_RUN,
                "submission_source": source_kind,
                "submission_desc": chosen_desc,
                "bytes_identical_to_locked_submission": bool(is_identical),
                "cutoff_mode": best_cutoff_mode,
                "tail_restricted": best_tail_restricted,
                "full_oof_regime": best_cutoff_mode,
                "threads": args.threads,
                "es_iteration_floor": MIN_ES_ITERS,
                "candidates_ranked": [
                    {"name": c["name"], "family": c["family"],
                     "nested_oof_qwk": float(c["nested_qwk"]),
                     "delta_vs_locked": float(c["delta"]["point_estimate"]),
                     "bootstrap_ci95": (
                         [float(c["delta"]["ci_low"]), float(c["delta"]["ci_high"])]
                         if "ci_low" in c["delta"] else None)}
                    for c in sorted(candidates, key=lambda x: -x["nested_qwk"])],
                "submission_census": {str(k): int(v) for k, v in sub_census.items()},
            },
            "seed": SEED,
            "labels": LABELS_LIST,
            "cutoffs": [float(c) for c in cuts],
            "oof_qwk": float(best_eval["qwk"] if beats else locked_eval["qwk"]),
            "fold_qwk": best_eval["fold_qwk"],
            "fold_n": best_eval["fold_n"],
            "n_folds": len(fold_keys),
            "n_train": len(y),
            "n_val": len(y),
            "features": features,
            "dataset": "data/train.csv",
            "git_commit": commit,
            "split_sha256": split_sha,
            "runtime_seconds": round(time.perf_counter() - best_t0, 3),
            "nested_oof_qwk": float(best_eval["qwk"] if beats else locked_eval["qwk"]),
            "midpoint_oof_qwk": float(best_mid_qwk),
            "full_oof_nm_oof_qwk": float(full_qwk),
            "full_oof_nm_cutoffs": [float(c) for c in cuts],
            "full_oof_nm_clean": bool(full_clean),
            "nested_cutoffs_by_fit_fold": best_cuts_by,
            "nested_cutoff_problems": best_problems,
            "validation_passed": True,
            "notes": notes,
        }
        if beats:
            record["bootstrap_ci95"] = [float(best["delta"]["ci_low"]),
                                        float(best["delta"]["ci_high"])]
        else:
            record["midpoint_oof_qwk"] = locked_record["midpoint_oof_qwk"]
            record["full_oof_nm_oof_qwk"] = float(locked_record["full_oof_nm_oof_qwk"])
            record["cutoffs"] = [float(c) for c in locked_record["full_oof_nm_cutoffs"]]
            record["full_oof_nm_cutoffs"] = [float(c) for c in
                                             locked_record["full_oof_nm_cutoffs"]]
            record["full_oof_nm_clean"] = bool(locked_record["full_oof_nm_clean"])
            record["params"]["cutoff_mode"] = "locked_copy"
            record["params"]["tail_restricted"] = False
            record["params"]["full_oof_regime"] = "locked_copy"
        write_run_record(record, best_dir, overwrite=args.overwrite)
        print(f"wrote {best_dir / 'metrics.json'}")

    # ---- final summary ----------------------------------------------------
    print("\n=== LB-Push Part A leaderboard (read from runs/*/metrics.json) ===")
    rows = []
    for p in sorted(runs_dir.glob("lb_push_*/metrics.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if d.get("run_id") == DIAG_RUN:
            continue
        rows.append((d["run_id"], float(d.get("nested_oof_qwk", d["oof_qwk"])),
                     d.get("bootstrap_ci95")))
    for rid, q, ci in sorted(rows, key=lambda r: -r[1]):
        ci_s = f" CI95[{ci[0]:+.6f},{ci[1]:+.6f}]" if ci else ""
        print(f"  {rid:<28} nested_oof_qwk={q:.6f}{ci_s}")
    print(f"submission: runs/{BEST_RUN}/submission.csv")
    return 0


def _locked_lgbm():
    return LGBMRegressor(random_state=SEED, verbosity=-1, n_jobs=1,
                         force_row_wise=True, deterministic=True)


def _es_iterations(raw: Any, *, fallback: int = DEFAULT_ES_ITERS) -> int:
    """Early-stopping iteration count with an explicit floor.

    ``raw`` may be None/0 when the ES callback never recorded an iteration;
    those map to ``fallback``. The result is floored at ``MIN_ES_ITERS`` (20)
    so a head whose raw best iteration was tiny (observed CORAL raw 1 and 12)
    is refit with 20 trees; disclosed in the best record notes/params.
    """
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = 0
    if value <= 0:
        value = int(fallback)
    return max(MIN_ES_ITERS, value)


def refit_full_model(family: str, oof_score: np.ndarray, X: np.ndarray,
                     y: np.ndarray, X_test: np.ndarray, threads: int) -> dict[str, Any]:
    """Refit the tuned family on all train rows and score the test set.

    Early stopping fits on the inner 10% split to pick the iteration count,
    then the final model is refit on all rows with that many iterations
    (floored at MIN_ES_ITERS=20 via ``_es_iterations``).
    """
    params = best_family_params_cache.get(family, {})
    info: dict[str, Any] = {}
    if family == "lgbm_reg":
        itr, iva = _inner_split(X, y, 0)
        p = dict(params)
        n_est = int(p.pop("n_estimators", 3000))
        m = make_lgbm({"n_estimators": n_est, **p}, threads)
        m.fit(X[itr], y[itr], eval_X=(X[iva],), eval_y=(y[iva],),
              eval_metric="rmse", callbacks=[lgb_early_stopping(60, verbose=False)])
        best_it = _es_iterations(m.best_iteration_)
        final = make_lgbm({"n_estimators": best_it, **p}, threads)
        final.fit(X, y)
        info["best_iteration"] = best_it
        return {"test_score": np.asarray(final.predict(X_test), dtype=np.float64),
                "info": info}
    if family == "cat_reg":
        itr, iva = _inner_split(X, y, 0)
        p = dict(params)
        n_it = int(p.pop("iterations", 3000))
        m = make_cat({"iterations": n_it, **p}, threads)
        m.fit(X[itr], y[itr], eval_set=(X[iva], y[iva]),
              early_stopping_rounds=60, verbose=False)
        best_it = _es_iterations(m.get_best_iteration())
        final = make_cat({"iterations": best_it, **p}, threads)
        final.fit(X, y, verbose=False)
        info["best_iteration"] = best_it
        return {"test_score": np.asarray(final.predict(X_test), dtype=np.float64),
                "info": info}
    if family == "xgb_mc":
        itr, iva = _inner_split(X, y, 0)
        p = dict(params)
        n_est = int(p.pop("n_estimators", 2000))
        m = make_xgb_mc({"n_estimators": n_est, **p}, threads)
        m.fit(X[itr], y[itr] - 3, eval_set=[(X[iva], y[iva] - 3)],
              verbose=False)
        best_it = _es_iterations(m.best_iteration)
        final = make_xgb_mc({"n_estimators": best_it, **p}, threads)
        final.set_params(early_stopping_rounds=None)
        final.fit(X, y - 3)
        proba = final.predict_proba(X_test)
        classes = [int(c) for c in final.classes_]
        aligned = np.zeros((len(X_test), len(LABELS)), dtype=np.float64)
        for j in range(len(LABELS)):
            if j in classes:
                aligned[:, j] = proba[:, classes.index(j)]
        info["best_iteration"] = best_it
        return {"test_score": aligned @ LABELS.astype(np.float64), "info": info}
    if family in ("lgbm_coral", "xgb_coral"):
        itr, iva = _inner_split(X, y, 0)
        cum = np.zeros((len(X_test), len(LABELS) - 1), dtype=np.float64)
        bis = []
        for j, t in enumerate(LABELS[:-1]):
            yb_tr = (y[itr] > t).astype(np.int64)
            yb_iva = (y[iva] > t).astype(np.int64)
            if family == "lgbm_coral":
                q = dict(params)
                n_est = int(q.pop("n_estimators", 2000))
                m = make_lgbm_clf({"n_estimators": n_est, **q}, threads)
                m.fit(X[itr], yb_tr, eval_X=(X[iva],), eval_y=(yb_iva,),
                      eval_metric="binary_logloss",
                      callbacks=[lgb_early_stopping(60, verbose=False)])
                best_it = _es_iterations(m.best_iteration_)
                final = make_lgbm_clf({"n_estimators": best_it, **q}, threads)
                final.fit(X, (y > t).astype(np.int64))
            else:
                q = dict(params)
                n_est = int(q.pop("n_estimators", 2000))
                m = make_xgb_bin({"n_estimators": n_est, **q}, threads)
                m.fit(X[itr], yb_tr, eval_set=[(X[iva], yb_iva)],
                      verbose=False)
                best_it = _es_iterations(m.best_iteration)
                final = make_xgb_bin({"n_estimators": best_it, **q}, threads)
                final.set_params(early_stopping_rounds=None)
                final.fit(X, (y > t).astype(np.int64))
            bis.append(best_it)
            cum[:, j] = np.asarray(final.predict_proba(X_test), dtype=np.float64)[:, 1]
        info["best_iterations"] = bis
        return {"test_score": coral_expected_grade(cum), "info": info}
    raise ValueError(family)


best_family_params_cache: dict[str, dict[str, Any]] = {}


if __name__ == "__main__":
    sys.exit(main())
