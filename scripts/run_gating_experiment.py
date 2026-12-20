#!/usr/bin/env python3
"""Strictly gated experiment: does a low-tail gating network beat runs/lb_push_best?

Branch: gating-network. Hypothesis: a soft gate that routes predicted low-grade
rows (y <= 4, only 546/15000 train rows) through a dedicated 3-vs-4-vs-5+
specialist, combined with the winning lgbm_coral main score, improves honest
nested OOF QWK over the incumbent 0.418133 (runs/lb_push_best).

Leakage discipline (all components are out-of-fold on the frozen split):
  * s_main    : the persisted lgbm_coral OOF scores from runs/lb_push_hpo/scores
                (same frozen folds, same tuned params, inner-90/10 early stopping;
                the held-out fold never touched fitting or ES). The incumbent
                nested cutoff regime is REPRODUCED here and asserted equal to the
                recorded 0.41813268018636984 before anything else runs.
  * p_low     : OOF calibrated binary P(y <= 4) (LGBM is_unbalance wrapped in
                CalibratedClassifierCV(isotonic, cv=3) fit only on outer train
                folds; HistGradientBoostingClassifier(class_weight='balanced')
                logged as a diagnostic comparator, never selected).
  * s_low     : OOF 3-class specialist ({3,4,>=5}) with sqrt-inverse-frequency
                class weights so the 87/459 rare rows are not drowned out;
                s_low = 3*p3 + 4*p4 + 5*p5plus, low_probs = [p3,p4,p5+,0,0,0].
  * variants  : (A) hard_or_soft_gate_nm — mandated fit_gated_score_and_cutoffs
                (Nelder-Mead on alpha/beta, quantile-init cutoffs) fit per fold
                on the OTHER folds' OOF only; (B) bayes_qwk_gate — mandated
                gate_class_probs mixture + bayes_qwk_decode (all component probs
                are OOF, no fold-wise refitting needed); (C) tail_recall_diagnostic
                — 3/4/8 precision/recall/confusion counts, diagnostics only.
  * acceptance: winner must beat 0.418133 nested OOF QWK AND have a 95% paired
                bootstrap CI lower bound > 0 vs the reproduced lb_push_best
                nested predictions; otherwise REJECTED and main's
                runs/lb_push_best/submission.csv stays the Kaggle candidate.

Note on the mandated helper: ``fit_gated_score_and_cutoffs`` is used verbatim
except its return annotation, which reads ``tuple[float, np.ndarray]`` in the
mandate while the function returns three values; corrected to
``tuple[float, float, np.ndarray]`` for type checking. No logic change.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from lightgbm import early_stopping as lgb_early_stopping
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
TARGET = "quality"
SEED = 42
INCUMBENT_RUN = "lb_push_best"
INCUMBENT_BAR = 0.418133
INCUMBENT_BAR_EXACT = 0.41813268018636984  # runs/lb_push_best nested_oof_qwk
MID_CUTOFFS = np.array([3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)


# --- task-mandated helpers (verbatim from the gating mandate) --------------

LABELS = np.array([3, 4, 5, 6, 7, 8], dtype=np.int64)


def gate_class_probs(
    p_low: np.ndarray,
    main_probs: np.ndarray,
    low_probs: np.ndarray | None = None,
    gamma: float = 1.0,
) -> np.ndarray:
    p_low = np.clip(np.asarray(p_low, dtype=np.float64), 0.0, 1.0)[:, None]
    main_p = np.clip(np.asarray(main_probs, dtype=np.float64), 1e-12, 1.0)
    main_p /= main_p.sum(axis=1, keepdims=True)
    if low_probs is None:
        low_p = np.zeros_like(main_p)
        low_p[:, 0] = 0.25
        low_p[:, 1] = 0.75
    else:
        low_p = np.clip(np.asarray(low_probs, dtype=np.float64), 1e-12, 1.0)
        low_p /= low_p.sum(axis=1, keepdims=True)
    gate_w = np.power(p_low, gamma)
    blended = (1.0 - gate_w) * main_p + gate_w * low_p
    blended /= np.clip(blended.sum(axis=1, keepdims=True), 1e-12, None)
    return blended


def bayes_qwk_decode(class_probs: np.ndarray, labels: np.ndarray = LABELS) -> np.ndarray:
    # Minimizes expected squared error E[(y_hat - y)^2 | x] over discrete labels
    diff = labels[None, :] - labels[:, None]  # shape (K_hat, K_true)
    expected_sq_err = class_probs @ (diff.T ** 2)
    return labels[np.argmin(expected_sq_err, axis=1)].astype(np.int64)


def fit_gated_score_and_cutoffs(
    y_tr: np.ndarray,
    s_main_tr: np.ndarray,
    s_low_tr: np.ndarray,
    p_low_tr: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    def loss(params: np.ndarray) -> float:
        alpha, beta = float(params[0]), float(params[1])
        if not (0.0 <= alpha <= 1.0 and 0.0 <= beta <= 2.0):
            return 1e6
        score_tr = (1.0 - alpha) * s_main_tr + alpha * (s_low_tr - beta * p_low_tr)
        cuts = np.quantile(score_tr, [0.006, 0.036, 0.457, 0.861, 0.986])
        cuts = np.maximum.accumulate(cuts + np.arange(5) * 1e-4)
        pred_lbl = LABELS[np.digitize(score_tr, cuts)]
        qwk = cohen_kappa_score(y_tr, pred_lbl, labels=LABELS, weights="quadratic")
        return -float(qwk) if np.isfinite(qwk) else 1e6

    res = minimize(loss, np.array([0.15, 0.5]), method="Nelder-Mead", options={"maxiter": 250})
    alpha_hat, beta_hat = (float(res.x[0]), float(res.x[1])) if np.isfinite(res.fun) else (0.0, 0.0)
    alpha_hat = float(np.clip(alpha_hat, 0.0, 1.0))
    beta_hat = float(np.clip(beta_hat, 0.0, 2.0))
    score_tr = (1.0 - alpha_hat) * s_main_tr + alpha_hat * (s_low_tr - beta_hat * p_low_tr)
    cuts_hat = np.maximum.accumulate(np.quantile(score_tr, [0.006, 0.036, 0.457, 0.861, 0.986]) + np.arange(5) * 1e-4)
    return alpha_hat, beta_hat, cuts_hat


# --- repo plumbing (same loader pattern as scripts/run_lb_push_a.py) -------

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


metrics_qwk = load_src_module("metrics_qwk")
run_schema = load_src_module("run_schema")
freeze = load_sibling_module("freeze_folds")
lb = load_sibling_module("run_lb_push_a")
evaluate_out_of_fold = metrics_qwk.evaluate_out_of_fold
paired_bootstrap_qwk_difference = metrics_qwk.paired_bootstrap_qwk_difference
LABELS_LIST = [int(v) for v in LABELS]

GATE_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 1000, "learning_rate": 0.05, "num_leaves": 31,
    "min_child_samples": 40, "feature_fraction": 0.9, "bagging_fraction": 0.85,
    "bagging_freq": 1, "lambda_l1": 1.0, "lambda_l2": 5.0, "is_unbalance": True,
}
SPECIALIST_PARAMS: dict[str, Any] = {
    "n_estimators": 600, "learning_rate": 0.05, "num_leaves": 31,
    "min_child_samples": 30, "feature_fraction": 0.9, "bagging_fraction": 0.85,
    "bagging_freq": 1, "lambda_l1": 1.0, "lambda_l2": 5.0,
}


def coral_class_probs(cum: np.ndarray) -> np.ndarray:
    """Monotonised CORAL cumulative P(y>t) table -> full 6-class prob table."""
    p_ge = np.clip(cum, 0.0, 1.0)
    p_ge = np.maximum.accumulate(p_ge[:, ::-1], axis=1)[:, ::-1]
    p_cls = np.empty((len(p_ge), len(LABELS)), dtype=np.float64)
    p_cls[:, 0] = 1.0 - p_ge[:, 0]
    for j in range(1, len(LABELS) - 1):
        p_cls[:, j] = np.clip(p_ge[:, j - 1] - p_ge[:, j], 0.0, 1.0)
    p_cls[:, -1] = p_ge[:, -1]
    p_cls /= np.clip(p_cls.sum(axis=1, keepdims=True), 1e-12, None)
    return p_cls


def specialist_class_weights(y_tr: np.ndarray) -> dict[int, float]:
    """Sqrt-inverse-frequency weights for {3,4,>=5} so 87/459 rows are not drowned."""
    cls = np.where(y_tr <= 3, 0, np.where(y_tr == 4, 1, 2))
    counts = np.bincount(cls, minlength=3).astype(np.float64)
    total, k = float(cls.size), 3.0
    w = np.sqrt(total / (k * np.clip(counts, 1.0, None)))
    w = np.clip(w / w[2], 0.5, 12.0)  # normalize to the majority class
    return {0: float(w[0]), 1: float(w[1]), 2: float(w[2])}


def fit_specialist_oof(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
                       threads: int) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """OOF low-grade specialist: 3-class {3,4,>=5} LightGBM, weighted."""
    n = len(y)
    s_low = np.full(n, np.nan, dtype=np.float64)
    low_probs = np.zeros((n, len(LABELS)), dtype=np.float64)
    cw_full = specialist_class_weights(y)  # logged reference only
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        cw = specialist_class_weights(y[~ho])  # per fold: held-out prior never crosses
        yc = np.where(y[~ho] <= 3, 0, np.where(y[~ho] == 4, 1, 2))
        m = LGBMClassifier(random_state=SEED, verbosity=-1, n_jobs=threads,
                           force_row_wise=True, deterministic=True,
                           class_weight=cw, **SPECIALIST_PARAMS)
        m.fit(X[~ho], yc)
        proba = np.asarray(m.predict_proba(X[ho]), dtype=np.float64)
        aligned = np.zeros((int(ho.sum()), 3), dtype=np.float64)
        for j in range(3):
            if j in list(m.classes_):
                aligned[:, j] = proba[:, list(m.classes_).index(j)]
        aligned /= np.clip(aligned.sum(axis=1, keepdims=True), 1e-12, None)
        s_low[ho] = aligned @ np.array([3.0, 4.0, 5.0])
        low_probs[ho, :3] = aligned
    if not np.all(np.isfinite(s_low)):
        raise RuntimeError("specialist produced non-finite OOF scores")
    return s_low, low_probs, cw_full


def fit_gate_oof(X: np.ndarray, yb: np.ndarray, fold_ids: np.ndarray,
                 threads: int) -> tuple[np.ndarray, np.ndarray]:
    """OOF calibrated P(y<=4) (primary LGBM+isotonic; HGBC diagnostic comparator)."""
    n = len(yb)
    p_lgbm = np.full(n, np.nan, dtype=np.float64)
    p_hgbc = np.full(n, np.nan, dtype=np.float64)
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        base = lb.make_lgbm_clf(GATE_LGBM_PARAMS, threads)
        # ensemble=False is valid at runtime in sklearn 1.10 (verified against the
        # installed package) but its stubs type the kwarg as str; pass via kwargs.
        cal_kwargs: dict[str, Any] = {"method": "isotonic", "cv": 3, "ensemble": False}
        cal = CalibratedClassifierCV(estimator=base, **cal_kwargs)
        cal.fit(X[~ho], yb[~ho])
        p_lgbm[ho] = cal.predict_proba(X[ho])[:, 1]
        # early_stopping=True and class_weight are valid at runtime in sklearn
        # 1.10 (validated by its own parameter constraints) but the stubs type
        # early_stopping as str; pass the bool via a kwargs dict.
        h_kwargs: dict[str, Any] = {"class_weight": "balanced", "early_stopping": True}
        h = HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=400, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0,
            validation_fraction=0.1, n_iter_no_change=40,
            random_state=SEED, **h_kwargs)
        h.fit(X[~ho], yb[~ho])
        p_hgbc[ho] = h.predict_proba(X[ho])[:, 1]
    if not (np.all(np.isfinite(p_lgbm)) and np.all(np.isfinite(p_hgbc))):
        raise RuntimeError("gate produced non-finite OOF probabilities")
    return p_lgbm, p_hgbc


def coral_oof_probs(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray,
                    params: dict[str, Any], threads: int) -> np.ndarray:
    """Recompute the lgbm_coral OOF cumulative-probability table via the exact
    run_lb_push_a fit_predict_fold protocol (deterministic reproduction)."""
    cum = np.zeros((len(y), len(LABELS) - 1), dtype=np.float64)
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        _, info = lb.fit_predict_fold("lgbm_coral", params, threads, X[~ho], y[~ho],
                                      X[ho], fold)
        cum[ho] = info["cum_probs"]
    return cum


def tail_diagnostic(y: np.ndarray, pred: np.ndarray, labels: tuple[int, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for lab in labels:
        tp = int(np.sum((pred == lab) & (y == lab)))
        fp = int(np.sum((pred == lab) & (y != lab)))
        fn = int(np.sum((pred != lab) & (y == lab)))
        out[str(lab)] = {
            "true_count": int(np.sum(y == lab)),
            "pred_count": int(np.sum(pred == lab)),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": (tp / (tp + fp)) if (tp + fp) else None,
            "recall": (tp / (tp + fn)) if (tp + fn) else None,
        }
    return out


def nested_gated_nm(s_main: np.ndarray, s_low: np.ndarray, p_low: np.ndarray,
                    y: np.ndarray, fold_ids: np.ndarray) -> dict[str, Any]:
    """Variant A: per fold, (alpha,beta,cuts) fit on the OTHER folds' OOF only."""
    pred = np.full(len(y), -1, dtype=np.int64)
    by_fold: dict[str, dict[str, Any]] = {}
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        a, b, cuts = fit_gated_score_and_cutoffs(y[~ho], s_main[~ho], s_low[~ho], p_low[~ho])
        cuts = np.maximum.accumulate(np.asarray(cuts, dtype=np.float64))
        score = (1.0 - a) * s_main[ho] + a * (s_low[ho] - b * p_low[ho])
        pred[ho] = LABELS[np.digitize(score, cuts)]
        by_fold[str(fold)] = {"alpha": a, "beta": b, "cuts": [float(c) for c in cuts]}
    if not np.all(pred >= 0):
        raise RuntimeError("nested gated evaluation left unlabeled rows")
    return {"pred": pred, "by_fold": by_fold}


def nested_gated_nm_powell(s_main: np.ndarray, s_low: np.ndarray, p_low: np.ndarray,
                           y: np.ndarray, fold_ids: np.ndarray,
                           alpha: float, beta: float) -> dict[str, Any]:
    """Sensitivity only: mandated (alpha,beta) + NM/Powell-refined cutoffs per fold."""
    pred = np.full(len(y), -1, dtype=np.int64)
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        score_tr = (1.0 - alpha) * s_main[~ho] + alpha * (s_low[~ho] - beta * p_low[~ho])
        score_ho = (1.0 - alpha) * s_main[ho] + alpha * (s_low[ho] - beta * p_low[ho])
        cuts = lb.fit_nested_cutoffs(y[~ho], score_tr)
        pred[ho] = lb.apply_cutoffs(score_ho, np.asarray(cuts, dtype=np.float64))
    if not np.all(pred >= 0):
        raise RuntimeError("nested nm/powell gated evaluation left unlabeled rows")
    return {"pred": pred}


def full_refit_coral_probs(X: np.ndarray, y: np.ndarray, X_test: np.ndarray,
                           params: dict[str, Any], threads: int) -> tuple[np.ndarray, list[int]]:
    """Full-train CORAL refit (inner-10% ES iteration pick, floor 20) -> test cum probs."""
    itr, iva = lb._inner_split(X, y, 0)
    cum = np.zeros((len(X_test), len(LABELS) - 1), dtype=np.float64)
    bis: list[int] = []
    for j, t in enumerate(LABELS[:-1]):
        yb = (y > t).astype(np.int64)
        q = dict(params)
        n_est = int(q.pop("n_estimators", 2000))
        m = lb.make_lgbm_clf({"n_estimators": n_est, **q}, threads)
        m.fit(X[itr], yb[itr], eval_X=(X[iva],), eval_y=(yb[iva],),
              eval_metric="binary_logloss", callbacks=[lgb_early_stopping(60, verbose=False)])
        best_it = lb._es_iterations(m.best_iteration_)
        final = lb.make_lgbm_clf({"n_estimators": best_it, **q}, threads)
        final.fit(X, yb)
        cum[:, j] = np.asarray(final.predict_proba(X_test), dtype=np.float64)[:, 1]
        bis.append(best_it)
    return cum, bis


def base_record(run_id: str, family: str, params: dict[str, Any], notes: str,
                runtime: float, commit: str | None, split_sha: str,
                features: list[str], n_train: int) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model_family": family,
        "seed": SEED,
        "labels": LABELS_LIST,
        "params": params,
        "n_folds": 5,
        "n_train": n_train,
        "n_val": n_train,
        "features": features,
        "dataset": "data/train.csv",
        "git_commit": commit,
        "split_sha256": split_sha,
        "runtime_seconds": round(float(runtime), 3),
        "notes": notes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="low-tail gating-network gated experiment")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-submission", action="store_true",
                    help="never write runs/gating_exp_best/submission.csv (diagnostics only)")
    args = ap.parse_args(argv)
    runs_dir: Path = args.runs_dir

    t_start = time.perf_counter()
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
    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()
    features = [c for c in train.columns if c not in ("id", TARGET)]
    if len(features) != 11:
        print(f"expected 11 raw features, got {len(features)}", file=sys.stderr)
        return 1
    y = metrics_qwk.validate_integer_labels(train[TARGET].to_numpy(), name=TARGET)
    X = train[features].to_numpy(dtype=np.float64)
    X_test = test[features].to_numpy(dtype=np.float64)
    split_sha = freeze.sha256_of(freeze.FOLD_CSV)
    commit = lb.git_commit()
    fold_keys = sorted({int(f) for f in fold_ids})
    label_census = {str(int(k)): int(v) for k, v in zip(*np.unique(y, return_counts=True), strict=True)}
    print(f"label census: {label_census} | folds {fold_keys} | n={len(y)}")

    # ---- incumbent reproduction (hard precondition) -------------------------
    score_dir = runs_dir / "lb_push_hpo" / "scores"
    s_main = np.load(score_dir / "lgbm_coral.npy")
    hpo_params = json.loads((score_dir / "params.json").read_text(encoding="utf-8"))
    coral_params = hpo_params["lgbm_coral"]
    try:
        incumbent_record = run_schema.load_metrics(runs_dir / INCUMBENT_RUN)
    except (OSError, ValueError) as exc:
        print(f"FATAL: cannot load runs/{INCUMBENT_RUN}/metrics.json: {exc}",
              file=sys.stderr)
        return 1
    if "nested_oof_qwk" not in incumbent_record:
        print(f"FATAL: runs/{INCUMBENT_RUN}/metrics.json has no nested_oof_qwk key",
              file=sys.stderr)
        return 1
    incumbent_exact = float(incumbent_record["nested_oof_qwk"])
    if abs(incumbent_exact - INCUMBENT_BAR_EXACT) > 1e-9:
        print(f"FATAL: runs/{INCUMBENT_RUN}/metrics.json nested_oof_qwk "
              f"{incumbent_exact:.12f} drifted from expected {INCUMBENT_BAR_EXACT:.12f}",
              file=sys.stderr)
        return 1
    baseline_pred, base_cuts_by, base_problems = lb.nested_cutoff_eval(
        s_main, y, fold_ids, lb.fit_quantile_then_refine)
    base_eval = evaluate_out_of_fold(y, baseline_pred, labels=LABELS_LIST, fold_ids=fold_ids)
    if abs(base_eval["qwk"] - incumbent_exact) > 1e-9:
        print(f"FATAL: could not reproduce runs/{INCUMBENT_RUN}: got {base_eval['qwk']:.12f} "
              f"vs recorded {incumbent_exact:.12f}", file=sys.stderr)
        return 1
    print(f"incumbent reproduced exactly: nested={base_eval['qwk']:.6f} "
          f"(runs/{INCUMBENT_RUN}) [{time.perf_counter() - t_start:.1f}s]")

    # ---- OOF components -----------------------------------------------------
    t0 = time.perf_counter()
    yb = (y <= 4).astype(np.int64)
    p_low, p_low_hgbc = fit_gate_oof(X, yb, fold_ids, args.threads)
    gate_diag = {
        "lgbm_isotonic": {"auc": float(cast(float, roc_auc_score(yb, p_low))),
                          "logloss": float(log_loss(yb, p_low))},
        "hgbc_balanced_comparator": {"auc": float(cast(float, roc_auc_score(yb, p_low_hgbc))),
                                     "logloss": float(log_loss(yb, p_low_hgbc))},
        "selection": "a priori: LGBM(is_unbalance)+isotonic is the gate; HGBC logged only",
    }
    s_low, low_probs, specialist_cw = fit_specialist_oof(X, y, fold_ids, args.threads)
    cum_oof = coral_oof_probs(X, y, fold_ids, coral_params, args.threads)
    main_probs = coral_class_probs(cum_oof)
    s_main_recomputed = main_probs @ LABELS.astype(np.float64)
    coral_repro_maxdiff = float(np.max(np.abs(s_main_recomputed - s_main)))
    if coral_repro_maxdiff > 1e-6:
        print(f"WARNING: recomputed coral EV differs from persisted s_main "
              f"maxabs={coral_repro_maxdiff:.3e}", file=sys.stderr)
    gate_comp_note = (
        "component OOF diagnostics on the frozen split; gate = LGBM(is_unbalance) + "
        "CalibratedClassifierCV(isotonic, cv=3) fit per outer train fold only; "
        "specialist = 3-class {3,4,>=5} LGBM with sqrt-inverse-frequency class weights; "
        "main_probs from recomputed CORAL cum-probs (EV vs persisted s_main "
        f"maxabs diff {coral_repro_maxdiff:.3e}). oof_qwk/fold_qwk of this record are "
        "the s_main midpoint-regime QWK (incumbent score decoded at fixed midpoints; "
        "schema metric keys), NOT the acceptance metric. Cutoffs are the fixed "
        "half-integer midpoints (threshold-style mapping).")
    mid_gated_pred = lb.apply_mid(s_main)
    mid_eval = evaluate_out_of_fold(y, mid_gated_pred, labels=LABELS_LIST, fold_ids=fold_ids)
    oof_dir = runs_dir / "gating_exp_oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / "p_low.npy", p_low)
    np.save(oof_dir / "p_low_hgbc.npy", p_low_hgbc)
    np.save(oof_dir / "s_low.npy", s_low)
    np.save(oof_dir / "main_probs.npy", main_probs)
    np.save(oof_dir / "low_probs.npy", low_probs)
    np.save(oof_dir / "baseline_pred.npy", baseline_pred)
    comp_record = base_record(
        "gating_exp_oof", "gating-components", {
            "gate_params": GATE_LGBM_PARAMS,
            "specialist_params": SPECIALIST_PARAMS,
            "specialist_class_weights": {str(k): v for k, v in specialist_cw.items()},
            "coral_params_reused": coral_params,
            "gate_diagnostics": gate_diag,
            "coral_oof_reproduction_maxabs_diff_vs_persisted": coral_repro_maxdiff,
            "s_main_midpoint_regime_oof_qwk": float(mid_eval["qwk"]),
            "schema_fill": {"metric_keys_carry": "s_main midpoint-regime QWK + MID_CUTOFFS",
                            "reason": "run_schema requires oof_qwk/fold_qwk/cutoffs; "
                                      "this record is a diagnostic"},
            "specialist_class_weights_note": "fit weights are per-fold (train-part only); "
                                             "logged values are the full-train reference",
        },
        gate_comp_note, time.perf_counter() - t0, commit, split_sha, features, len(y))
    comp_record["fold_qwk"] = mid_eval["fold_qwk"]
    comp_record["fold_n"] = mid_eval["fold_n"]
    comp_record["oof_qwk"] = float(mid_eval["qwk"])
    comp_record["cutoffs"] = [float(c) for c in MID_CUTOFFS]
    run_schema.write_metrics(comp_record, run_dir=oof_dir, overwrite=args.overwrite)
    print(f"components fitted [{time.perf_counter() - t0:.1f}s]; "
          f"gate AUC lgbm={gate_diag['lgbm_isotonic']['auc']:.4f} "
          f"hgbc={gate_diag['hgbc_balanced_comparator']['auc']:.4f}")

    # ---- full-OOF gating parameters (test-time params; fitted on all OOF) ---
    alpha_full, beta_full, cuts_full_raw = fit_gated_score_and_cutoffs(y, s_main, s_low, p_low)
    cuts_full, cuts_ok, cuts_why = lb.sanitize_cutoffs(cuts_full_raw)

    # ---- variant A: hard_or_soft_gate_nm (nested) ---------------------------
    tA = time.perf_counter()
    A = nested_gated_nm(s_main, s_low, p_low, y, fold_ids)
    A_eval = evaluate_out_of_fold(y, A["pred"], labels=LABELS_LIST, fold_ids=fold_ids)
    A_boot = paired_bootstrap_qwk_difference(y, A["pred"], baseline_pred,
                                             fold_ids=fold_ids, labels=LABELS_LIST)
    pow = nested_gated_nm_powell(s_main, s_low, p_low, y, fold_ids, alpha_full, beta_full)
    pow_eval = evaluate_out_of_fold(y, pow["pred"], labels=LABELS_LIST, fold_ids=fold_ids)
    np.save(oof_dir / "pred_nm.npy", A["pred"])
    a_record = base_record(
        "gating_exp_nm", "gated-score-nm-nested", {
            "full_oof_gate_fit": {"alpha": alpha_full, "beta": beta_full,
                                  "cuts_raw": [float(c) for c in cuts_full_raw],
                                  "cuts_sanitized": cuts_full, "cuts_clean": cuts_ok,
                                  "cuts_why": cuts_why},
            "nested_params_by_fold": A["by_fold"],
            "nm_powell_full_alpha_beta_sensitivity": {
                "qwk_not_nested": float(pow_eval["qwk"]),
                "nested": False,
                "note": "global (alpha,beta) fitted on all OOF rows (incl. each fold's "
                        "own) + per-fold NM/Powell cutoff refit; diagnostic only, never "
                        "a nested metric"},
        },
        "variant A hard_or_soft_gate_nm: mandated fit_gated_score_and_cutoffs per fold "
        "on other folds' OOF only (fold's own rows never fit alpha/beta/cuts); "
        "cutoffs key = full-OOF fit sanitized. Cutoffs are fractional gated-score "
        "boundaries (threshold-style mapping).",
        time.perf_counter() - tA, commit, split_sha, features, len(y))
    a_record["fold_qwk"] = A_eval["fold_qwk"]
    a_record["fold_n"] = A_eval["fold_n"]
    a_record["oof_qwk"] = float(A_eval["qwk"])
    a_record["nested_oof_qwk"] = float(A_eval["qwk"])
    a_record["cutoffs"] = cuts_full
    a_record["bootstrap_ci95"] = [A_boot["ci_low"], A_boot["ci_high"]]
    run_schema.write_metrics(a_record, run_dir=runs_dir / "gating_exp_nm",
                             overwrite=args.overwrite)
    print(f"[A hard_or_soft_gate_nm] nested={A_eval['qwk']:.6f} "
          f"delta={A_boot['point_estimate']:+.6f} "
          f"CI95=({A_boot['ci_low']:+.6f},{A_boot['ci_high']:+.6f}) "
          f"(nm/powell sensitivity {pow_eval['qwk']:.6f})")

    # ---- variant B: bayes_qwk_gate (all components already OOF) -------------
    tB = time.perf_counter()
    GAMMA = 1.0
    mixed = gate_class_probs(p_low, main_probs, low_probs, gamma=GAMMA)
    pred_bayes = bayes_qwk_decode(mixed)
    B_eval = evaluate_out_of_fold(y, pred_bayes, labels=LABELS_LIST, fold_ids=fold_ids)
    B_boot = paired_bootstrap_qwk_difference(y, pred_bayes, baseline_pred,
                                             fold_ids=fold_ids, labels=LABELS_LIST)
    gamma_sens = {str(g): float(evaluate_out_of_fold(
        y, bayes_qwk_decode(gate_class_probs(p_low, main_probs, low_probs, gamma=g)),
        labels=LABELS_LIST, fold_ids=fold_ids)["qwk"]) for g in (0.5, 1.0, 2.0)}
    ev_mixed = mixed @ LABELS.astype(np.float64)
    cuts_bayes, cuts_bayes_ok, cuts_bayes_why = lb.sanitize_cutoffs(
        lb.init_cutoffs_from_oof(y, ev_mixed, mode="quantiles"))
    np.save(oof_dir / "pred_bayes.npy", pred_bayes)
    np.save(oof_dir / "mixed_probs.npy", mixed)
    b_record = base_record(
        "gating_exp_bayes", "gated-probs-bayes-decode", {
            "gamma": GAMMA,
            "gamma_sensitivity_nested_qwk": gamma_sens,
            "gate_w": "w = p_low^gamma applied to the class-probability mixture",
            "cutoffs_note": "quantile-init cutoffs on the mixture EV; the accepted "
                            "decode is bayes_qwk_decode, cutoffs recorded for schema "
                            "comparability",
            "cuts_clean": cuts_bayes_ok, "cuts_why": cuts_bayes_why,
        },
        "variant B bayes_qwk_gate: gate_class_probs mixture of OOF CORAL probs and "
        "OOF low-specialist probs, decoded by bayes_qwk_decode (expected squared "
        "error under QWK loss). No fold-wise refit: every probability is already "
        "out-of-fold, so the nested property holds by construction. Cutoffs are "
        "fractional gated-score boundaries (threshold-style mapping).",
        time.perf_counter() - tB, commit, split_sha, features, len(y))
    b_record["fold_qwk"] = B_eval["fold_qwk"]
    b_record["fold_n"] = B_eval["fold_n"]
    b_record["oof_qwk"] = float(B_eval["qwk"])
    b_record["nested_oof_qwk"] = float(B_eval["qwk"])
    b_record["cutoffs"] = cuts_bayes
    b_record["bootstrap_ci95"] = [B_boot["ci_low"], B_boot["ci_high"]]
    run_schema.write_metrics(b_record, run_dir=runs_dir / "gating_exp_bayes",
                             overwrite=args.overwrite)
    print(f"[B bayes_qwk_gate]      nested={B_eval['qwk']:.6f} "
          f"delta={B_boot['point_estimate']:+.6f} "
          f"CI95=({B_boot['ci_low']:+.6f},{B_boot['ci_high']:+.6f})")

    # ---- variant C: tail_recall_diagnostic (labels 3, 4, 8) -----------------
    tC = time.perf_counter()
    tail = {
        "lb_push_best_incumbent": tail_diagnostic(y, baseline_pred, (3, 4, 8)),
        "hard_or_soft_gate_nm": tail_diagnostic(y, A["pred"], (3, 4, 8)),
        "bayes_qwk_gate": tail_diagnostic(y, pred_bayes, (3, 4, 8)),
    }
    c_record = base_record(
        "gating_exp_diag", "gating-tail-recall-diagnostic", {
            "tail_diagnostic": tail,
            "label_census_train": label_census,
            "gate_diagnostics": gate_diag,
            "policy": "diagnostics only — recall on 3/4/8 is never chased at the "
                      "expense of nested QWK (acceptance gate is QWK + CI on variants A/B)",
            "schema_fill": {"metric_keys_carry": "s_main midpoint-regime QWK + MID_CUTOFFS",
                            "reason": "run_schema requires oof_qwk/fold_qwk/cutoffs; "
                                      "this record is a diagnostic"},
        },
        "tail diagnostics record. oof_qwk/fold_qwk/cutoffs keys carry the s_main "
        "midpoint-regime values solely to satisfy the schema metric keys; they are "
        "NOT a model score for this record. Cutoffs are the fixed half-integer "
        "midpoints (threshold-style mapping).",
        time.perf_counter() - tC, commit, split_sha, features, len(y))
    c_record["fold_qwk"] = mid_eval["fold_qwk"]
    c_record["fold_n"] = mid_eval["fold_n"]
    c_record["oof_qwk"] = float(mid_eval["qwk"])
    c_record["cutoffs"] = [float(c) for c in MID_CUTOFFS]
    run_schema.write_metrics(c_record, run_dir=runs_dir / "gating_exp_diag",
                             overwrite=args.overwrite)

    # ---- acceptance gate ----------------------------------------------------
    variants = [
        {"name": "hard_or_soft_gate_nm", "run": "gating_exp_nm", "qwk": float(A_eval["qwk"]),
         "boot": A_boot, "pred": A["pred"]},
        {"name": "bayes_qwk_gate", "run": "gating_exp_bayes", "qwk": float(B_eval["qwk"]),
         "boot": B_boot, "pred": pred_bayes},
    ]
    def _qualifies(v: dict[str, Any]) -> bool:
        return (v["qwk"] > INCUMBENT_BAR and v["qwk"] > float(base_eval["qwk"])
                and bool(v["boot"]["ci_low"] > 0.0))

    # mandate: a variant (any) beating bar AND CI lower bound > 0 triggers acceptance;
    # winner for recording = best QWK among qualifying, else best overall.
    qualifying = [v for v in variants if _qualifies(v)]
    winner = (max(qualifying, key=lambda v: v["qwk"]) if qualifying
              else max(variants, key=lambda v: v["qwk"]))
    beats_bar = bool(qualifying)
    accepted = beats_bar and not args.skip_submission

    validation_rc = 0
    best_dir = runs_dir / "gating_exp_best"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_eval = evaluate_out_of_fold(y, winner["pred"], labels=LABELS_LIST, fold_ids=fold_ids)
    best_record = base_record(
        "gating_exp_best", f"gating-winner-{winner['name']}", {
            "incumbent_bar": INCUMBENT_BAR,
            "incumbent_exact_reproduced": float(base_eval["qwk"]),
            "winner": winner["name"],
            "winner_nested_oof_qwk": winner["qwk"],
            "beats_bar": bool(beats_bar),
            "bootstrap_vs_incumbent": {
                "point_estimate": float(winner["boot"]["point_estimate"]),
                "ci_low": float(winner["boot"]["ci_low"]),
                "ci_high": float(winner["boot"]["ci_high"]),
                "n_resamples": int(winner["boot"]["n_resamples"]),
                "seed": int(winner["boot"]["seed"]),
            },
            "all_variants": [{"name": v["name"], "nested_oof_qwk": v["qwk"],
                              "delta_vs_incumbent": float(v["boot"]["point_estimate"]),
                              "ci_low": float(v["boot"]["ci_low"])} for v in variants],
            "gate_fit_full_oof": {"alpha": alpha_full, "beta": beta_full,
                                  "gamma": GAMMA, "cuts": cuts_full},
            "decision": "ACCEPTED" if accepted else "REJECTED",
            "rejection_reason": None if accepted else (
                "some variant beat the bar with CI lower bound > 0 but submission "
                "writing was skipped via --skip-submission (diagnostics run)"
                if qualifying and args.skip_submission else
                "no variant beat the incumbent nested OOF QWK "
                f"{incumbent_exact:.6f} with a 95% paired-bootstrap CI lower "
                "bound > 0; runs/lb_push_best/submission.csv stays the Kaggle candidate"),
        },
        "acceptance gate: at least one variant must beat the reproduced incumbent "
        "nested OOF QWK with a paired-bootstrap CI lower bound > 0. If REJECTED no "
        "submission.csv is written here and main's runs/lb_push_best/submission.csv "
        "remains the Kaggle candidate (a validate-failed candidate is kept only as "
        "submission.csv.invalid). Cutoffs are fractional gated-score boundaries "
        "(threshold-style mapping).",
        time.perf_counter() - t_start, commit, split_sha, features, len(y))
    best_record["fold_qwk"] = best_eval["fold_qwk"]
    best_record["fold_n"] = best_eval["fold_n"]
    best_record["oof_qwk"] = float(best_eval["qwk"])
    best_record["nested_oof_qwk"] = float(best_eval["qwk"])
    best_record["cutoffs"] = cuts_full if winner["name"] == "hard_or_soft_gate_nm" else cuts_bayes
    best_record["bootstrap_ci95"] = [float(winner["boot"]["ci_low"]),
                                     float(winner["boot"]["ci_high"])]

    if accepted:
        # full-train refits (inner-10% ES iteration pick), then test decode
        t_refit = time.perf_counter()
        cum_test, coral_bis = full_refit_coral_probs(X, y, X_test, coral_params, args.threads)
        main_probs_test = coral_class_probs(cum_test)
        s_main_test = main_probs_test @ LABELS.astype(np.float64)
        yc = np.where(y <= 3, 0, np.where(y == 4, 1, 2))
        m3 = LGBMClassifier(random_state=SEED, verbosity=-1, n_jobs=args.threads,
                            force_row_wise=True, deterministic=True,
                            class_weight=specialist_cw, **SPECIALIST_PARAMS)
        m3.fit(X, yc)
        proba3 = np.asarray(m3.predict_proba(X_test), dtype=np.float64)
        aligned3 = np.zeros((len(X_test), 3), dtype=np.float64)
        for j in range(3):
            if j in list(m3.classes_):
                aligned3[:, j] = proba3[:, list(m3.classes_).index(j)]
        aligned3 /= np.clip(aligned3.sum(axis=1, keepdims=True), 1e-12, None)
        s_low_test = aligned3 @ np.array([3.0, 4.0, 5.0])
        low_probs_test = np.zeros((len(X_test), len(LABELS)), dtype=np.float64)
        low_probs_test[:, :3] = aligned3
        gate_kwargs: dict[str, Any] = {"method": "isotonic", "cv": 3, "ensemble": False}
        gate_full = CalibratedClassifierCV(
            estimator=lb.make_lgbm_clf(GATE_LGBM_PARAMS, args.threads), **gate_kwargs)
        gate_full.fit(X, yb)
        p_low_test = gate_full.predict_proba(X_test)[:, 1]

        if winner["name"] == "hard_or_soft_gate_nm":
            score_test = (1.0 - alpha_full) * s_main_test + alpha_full * (s_low_test - beta_full * p_low_test)
            pred_test = lb.apply_cutoffs(score_test, np.asarray(cuts_full, dtype=np.float64))
        else:
            mixed_test = gate_class_probs(p_low_test, main_probs_test, low_probs_test, gamma=GAMMA)
            pred_test = bayes_qwk_decode(mixed_test)

        sub = pd.DataFrame({"id": test["id"].to_numpy(dtype=np.int64),
                            "quality": np.asarray(pred_test, dtype=np.int64)})
        cand_path = best_dir / "submission.csv.candidate"
        sub.to_csv(cand_path, index=False)
        sub_validate = load_root_module("validate_submission")
        rc = sub_validate.main(["--submission", str(cand_path),
                                "--train", str(DATA_DIR / "train.csv")])
        if rc == 0:
            cand_path.rename(best_dir / "submission.csv")
            best_record["params"]["submission_path"] = "runs/gating_exp_best/submission.csv"
        else:
            cand_path.rename(best_dir / "submission.csv.invalid")
            print(f"FATAL: validate_submission FAILED (exit {rc}); candidate kept only "
                  f"as runs/gating_exp_best/submission.csv.invalid; decision recorded "
                  f"REJECTED", file=sys.stderr)
            best_record["params"]["decision"] = "REJECTED"
            best_record["params"]["rejection_reason"] = (
                f"validate_submission exit {rc}; submission NOT promoted")
            best_record["params"]["submission_path"] = (
                "runs/gating_exp_best/submission.csv.invalid (NOT shippable)")
            accepted = False
            validation_rc = int(rc)
        best_record["params"]["submission_validated"] = bool(rc == 0)
        best_record["params"]["submission_census"] = {
            str(int(k)): int(v) for k, v in zip(*np.unique(pred_test, return_counts=True), strict=True)}
        best_record["params"]["refit_coral_iterations"] = coral_bis
        best_record["params"]["refit_runtime_seconds"] = round(time.perf_counter() - t_refit, 3)
        print(f"submission {'validated and promoted to submission.csv' if rc == 0 else "kept only as submission.csv.invalid"} "
              f"under runs/gating_exp_best/")

    run_schema.write_metrics(best_record, run_dir=best_dir, overwrite=args.overwrite)
    print(f"decision: {best_record['params']['decision']} "
          f"(winner={winner['name']} nested={winner['qwk']:.6f} "
          f"CI=({winner['boot']['ci_low']:+.6f},{winner['boot']['ci_high']:+.6f}))")
    print(f"total runtime {time.perf_counter() - t_start:.1f}s")
    return validation_rc


if __name__ == "__main__":
    sys.exit(main())
