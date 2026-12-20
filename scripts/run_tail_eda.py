#!/usr/bin/env python3
"""Read-only tail EDA: is y_low = (quality <= 4) a reproducible, separable signal?

Branch: gating-network. The gating experiment (runs/gating_exp_*, REJECTED)
showed a low-tail gate at AUC ~0.54 destroyed QWK. This script settles WHY with
pure diagnostics (no modeling cycles): does {3,4} vs {5..8} carry any
reproducible signal across the frozen 5 folds at all?

Outputs (read-only inputs: data/train.csv, data/test.csv, frozen fold CSV):
  runs/gating_tail_eda/summary.json   all numbers
  runs/gating_tail_eda/report.md      tables + hard-stop verdict
  runs/gating_tail_eda/fig*.png       figures

Hard-stop rule (mandate, recorded in report.md):
  STOP/close gating-network  if best OOF ROC-AUC < 0.62 (or PR-AUC < 2x base
      rate) AND 3-vs-4 disagree in sign on the key features (alcohol, volatile
      acidity, sulphates, density, total sulfur dioxide).
  CONTINUE (one final review loop) only if ROC-AUC >= 0.65 in ALL 5 folds with
      no severe train/test shift.
  Neither -> document as INCONCLUSIVE-STOP (no further modeling cycles).

Fold discipline: every baseline score is out-of-fold on the frozen split; the
alcohol-only baseline is a fixed monotone score (no fitting). Shift stats are
train-vs-test covariate comparisons only (no label use).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, cast

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "runs" / "gating_tail_eda"
TARGET = "quality"
SEED = 42
KEY_FEATURES = ["alcohol", "volatile acidity", "sulphates", "density",
                "total sulfur dioxide"]


def load_sibling_module(name: str):
    path = BASE_DIR / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


freeze = load_sibling_module("freeze_folds")


# --- task-mandated helpers --------------------------------------------------
# Logic verbatim from the tail-EDA mandate. Two type-checker-only adaptations,
# no behavior change (same precedent as run_gating_experiment.py):
#   * bare np.ndarray parameters annotated as npt.NDArray[...] so pyright can
#     resolve element types through boolean-mask indexing;
#   * the walrus in oof_tail_metrics's roc_auc entry written as a plain
#     assignment (the bound name was otherwise unused);
#   * cast(Any, ...) wrappers on scipy.stats / sklearn.metrics results whose
#     stubs in this pyright environment return opaque/union types (same stub
#     artifact class already disclosed for the frozen metrics_qwk.py and
#     validate_submission.py; runtime values are plain floats).

def feature_tail_table(X: npt.NDArray[np.float64], y: npt.NDArray[np.int64],
                       feature_names: list[str]) -> list[dict]:
    low_mask = y <= 4
    high_mask = y >= 5
    rows = []
    for j, name in enumerate(feature_names):
        x_low = X[low_mask, j]
        x_high = X[high_mask, j]
        pooled_std = np.sqrt(0.5 * (np.var(x_low, ddof=1) + np.var(x_high, ddof=1))) + 1e-12
        cohens_d = float((np.mean(x_low) - np.mean(x_high)) / pooled_std)
        ks_res = cast(Any, ks_2samp(x_low, x_high))
        mw_res = cast(Any, mannwhitneyu(x_low, x_high, alternative="two-sided"))
        rows.append({
            "feature": name,
            "mean_3_4": float(np.mean(x_low)),
            "mean_5_8": float(np.mean(x_high)),
            "cohens_d": cohens_d,
            "ks_stat": float(ks_res.statistic),
            "ks_p": float(ks_res.pvalue),
            "mw_p": float(mw_res.pvalue),
        })
    return sorted(rows, key=lambda r: abs(r["cohens_d"]), reverse=True)


def oof_tail_metrics(y_true: npt.NDArray[np.int64],
                     p_low_oof: npt.NDArray[np.float64]) -> dict:
    y_bin = (np.asarray(y_true) <= 4).astype(int)
    p = np.asarray(p_low_oof, dtype=np.float64)
    roc_auc_auc = cast(Any, roc_auc_score(y_bin, p))
    return {
        "base_rate": float(y_bin.mean()),
        "oof_roc_auc": float(roc_auc_auc),
        "oof_pr_auc": float(cast(Any, average_precision_score(y_bin, p))),
        "precision_at_top_546": float(y_bin[np.argsort(-p)[:546]].mean()),
    }


# --- supporting diagnostics -------------------------------------------------

def direction_table(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> list[dict]:
    """Do labels 3 and 4 pull the same way? Cohen's d of {3} and {4} vs {5..8}."""
    high = X[y >= 5]
    rows = []
    for j, name in enumerate(feature_names):
        x3, x4 = X[y == 3, j], X[y == 4, j]
        xh = high[:, j]
        pooled3 = np.sqrt(0.5 * (np.var(x3, ddof=1) + np.var(xh, ddof=1))) + 1e-12
        pooled4 = np.sqrt(0.5 * (np.var(x4, ddof=1) + np.var(xh, ddof=1))) + 1e-12
        d3 = float((x3.mean() - xh.mean()) / pooled3)
        d4 = float((x4.mean() - xh.mean()) / pooled4)
        pooled34 = np.sqrt(0.5 * (np.var(x3, ddof=1) + np.var(x4, ddof=1))) + 1e-12
        rows.append({
            "feature": name, "d_3_vs_5plus": d3, "d_4_vs_5plus": d4,
            "same_sign_3_4": bool(np.sign(d3) == np.sign(d4)),
            "d_3_vs_4": float((x3.mean() - x4.mean()) / pooled34),
        })
    return sorted(rows, key=lambda r: abs(r["d_3_vs_5plus"]), reverse=True)


def psi(train_vals: np.ndarray, test_vals: np.ndarray, n_bins: int = 10) -> float:
    """Population stability index with quantile bins from the train part."""
    edges = np.unique(np.quantile(train_vals, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:  # degenerate constant column: PSI undefined -> no shift
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(train_vals, bins=edges)[0] / len(train_vals)
    b = np.histogram(test_vals, bins=edges)[0] / len(test_vals)
    a, b = np.clip(a, 1e-6, None), np.clip(b, 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


def two_sample_shift(X_tr: np.ndarray, X_te: np.ndarray,
                     feature_names: list[str]) -> dict[str, Any]:
    """Classifier 2-sample AUC (train vs test covariates; 0.5 = no shift) + PSI/KS."""
    X = np.vstack([X_tr, X_te])
    z = np.concatenate([np.zeros(len(X_tr), dtype=int), np.ones(len(X_te), dtype=int)])
    scores = np.zeros(len(feature_names))
    psis, kss = [], []
    for j in range(len(feature_names)):
        col = X[:, j][:, None]
        m = cast(Any, make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=1000,
                                                       random_state=SEED)))
        # 5-fold OOF shift AUC (same discipline as everything else)
        fold_scores = []
        idx = np.arange(len(z))
        rng = np.random.RandomState(SEED)
        rng.shuffle(idx)
        for f in range(5):
            ho = np.zeros(len(z), dtype=bool)
            ho[idx[f::5]] = True
            m.fit(col[~ho], z[~ho])
            fold_scores.append(roc_auc_score(z[ho], m.predict_proba(col[ho])[:, 1]))
        scores[j] = float(np.mean(fold_scores))
        psis.append(psi(X_tr[:, j], X_te[:, j]))
        kss.append(float(cast(Any, ks_2samp(X_tr[:, j], X_te[:, j])).statistic))
    return {
        "per_feature": [
            {"feature": n, "oof_two_sample_auc": s, "psi": p, "ks_stat": k}
            for n, s, p, k in zip(feature_names, scores, psis, kss, strict=True)
        ],
        "severe_shift_auc_threshold": 0.60,
        "severe_shift_psi_threshold": 0.20,
    }


def fit_oof_scores(model: str, X: np.ndarray, y_bin: np.ndarray,
                   fold_ids: np.ndarray) -> np.ndarray:
    """Out-of-fold p_low on the frozen 5 folds for LR / HGBC baselines."""
    p = np.full(len(y_bin), np.nan)
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        if model == "logreg_l2":
            # LogisticRegression's default penalty is exactly "l2"; the explicit
            # penalty kwarg is omitted only because this environment's sklearn
            # stub rejects it (no behavior change).
            m = cast(Any, make_pipeline(StandardScaler(),
                                        LogisticRegression(max_iter=1000,
                                                           random_state=SEED)))
            m.fit(X[~ho], y_bin[~ho])
        elif model == "hgbc_shallow":
            m = HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=64,
                                               max_iter=120, random_state=SEED)
            m.fit(X[~ho], y_bin[~ho])
        else:
            raise ValueError(model)
        p[ho] = m.predict_proba(X[ho])[:, 1]
    if not np.all(np.isfinite(p)):
        raise RuntimeError(f"{model}: non-finite OOF scores")
    return p


def fold_auc_table(p_oof: np.ndarray, y_bin: np.ndarray,
                   fold_ids: np.ndarray) -> dict[str, float]:
    out = {}
    for fold in sorted({int(f) for f in fold_ids}):
        ho = fold_ids == fold
        out[f"fold_{fold}"] = float(cast(Any, roc_auc_score(y_bin[ho], p_oof[ho])))
    return out


# --- figures -----------------------------------------------------------------

def make_figures(univ: list[dict], direc: list[dict], oof_table: dict[str, dict],
                 shift: dict[str, Any], X_tr: np.ndarray, X_te: np.ndarray,
                 y_tr: np.ndarray, feature_names: list[str]) -> list[str]:
    figs = []

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(OUT_DIR / name, dpi=140)
        plt.close(fig)
        figs.append(name)

    feats = [r["feature"] for r in univ]
    d = [r["cohens_d"] for r in univ]
    fig, ax = plt.subplots(figsize=(8, 6))
    order = np.argsort(np.abs(d))
    ax.barh([feats[i] for i in order], [d[i] for i in order],
            color=["#b2182b" if d[i] < 0 else "#2166ac" for i in order])
    ax.axvline(0.0, color="k", lw=0.8)
    ax.axvline(0.2, ls=":", color="grey")
    ax.axvline(-0.2, ls=":", color="grey")
    ax.set_title("|Cohen's d| for y_low = quality<=4 vs quality>=5 (train)")
    ax.set_xlabel("Cohen's d (low minus high; |d|<0.2 = negligible)")
    save(fig, "fig1_cohens_d.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    drows = [r for r in direc if r["feature"] in KEY_FEATURES]
    names = [r["feature"] for r in drows]
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, [r["d_3_vs_5plus"] for r in drows], width=0.4, label="label 3 vs >=5")
    ax.bar(xs + 0.2, [r["d_4_vs_5plus"] for r in drows], width=0.4, label="label 4 vs >=5")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs, names)
    ax.legend()
    ax.set_title("Do 3 and 4 pull the same direction? (Cohen's d vs {5..8})")
    save(fig, "fig2_direction_3_vs_4.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    models = list(oof_table)
    folds = sorted(oof_table[models[0]]["per_fold"], key=lambda k: int(k.split("_")[1]))
    xs = np.arange(len(folds))
    for i, mname in enumerate(models):
        ax.bar(xs + 0.25 * (i - 1), [oof_table[mname]["per_fold"][f] for f in folds],
               width=0.24, label=mname)
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance 0.5")
    ax.axhline(0.62, color="#b2182b", ls=":", lw=1, label="stop rule 0.62")
    ax.axhline(0.65, color="#1a9850", ls=":", lw=1, label="continue rule 0.65")
    ax.set_xticks(xs, folds)
    ax.set_ylabel("per-fold ROC-AUC for y_low")
    ax.legend(fontsize=8)
    ax.set_title("Per-fold ROC-AUC for tail baselines (out-of-fold)")
    save(fig, "fig3_oof_roc_per_fold.png")

    top5 = [r["feature"] for r in
            sorted(shift["per_feature"], key=lambda r: -r["oof_two_sample_auc"])[:5]]
    idx5 = [feature_names.index(n) for n in top5]
    fig, axes = plt.subplots(1, len(idx5), figsize=(4 * len(idx5), 3.4))
    for ax, j, name in zip(np.atleast_1d(axes), idx5, top5, strict=True):
        lo, hi = np.nanpercentile(X_tr[:, j], [0.5, 99.5])
        bins = np.linspace(lo, hi, 30)
        ax.hist(X_tr[:, j][(X_tr[:, j] >= lo) & (X_tr[:, j] <= hi)], bins=bins,
                alpha=0.6, label="train", density=True)
        ax.hist(X_te[:, j][(X_te[:, j] >= lo) & (X_te[:, j] <= hi)], bins=bins,
                alpha=0.6, label="test", density=True)
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("train vs test covariate distributions (tail-signal top features)")
    save(fig, "fig4_train_test_shift.png")

    fig, axes = plt.subplots(1, len(KEY_FEATURES), figsize=(4 * len(KEY_FEATURES), 3.6),
                             sharey=False)
    for ax, name in zip(np.atleast_1d(axes), KEY_FEATURES, strict=True):
        j = feature_names.index(name)
        data = [X_tr[y_tr == k, j] for k in (3, 4, 5, 6, 7, 8)]
        bp = ax.boxplot(data, tick_labels=[str(k) for k in (3, 4, 5, 6, 7, 8)],
                        showfliers=False, patch_artist=True)
        for patch, k in zip(bp["boxes"], (3, 4, 5, 6, 7, 8), strict=True):
            patch.set_facecolor("#d6604d" if k <= 4 else "#4393c3")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("quality")
    fig.suptitle("key feature distributions by quality class (train)")
    save(fig, "fig5_class_distributions.png")
    return figs


# --- main ---------------------------------------------------------------------

def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    features = [c for c in train.columns if c not in ("id", TARGET)]
    X_tr = train[features].to_numpy(dtype=np.float64)
    X_te = test[features].to_numpy(dtype=np.float64)
    y = train[TARGET].to_numpy(dtype=np.int64)
    y_bin = (y <= 4).astype(int)
    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()

    univ = feature_tail_table(X_tr, y, features)
    direc = direction_table(X_tr, y, features)

    p_alcohol = -X_tr[:, features.index("alcohol")]  # fixed monotone score
    oof_table: dict[str, dict] = {}
    for name, p_oof in [
        ("logreg_l2", fit_oof_scores("logreg_l2", X_tr, y_bin, fold_ids)),
        ("hgbc_shallow", fit_oof_scores("hgbc_shallow", X_tr, y_bin, fold_ids)),
        ("alcohol_only", p_alcohol),
    ]:
        oof_table[name] = {
            **oof_tail_metrics(y, p_oof),
            "per_fold": fold_auc_table(p_oof, y_bin, fold_ids),
        }

    top_signal = [r["feature"] for r in univ[:5]]
    shift = two_sample_shift(X_tr, X_te, top_signal)

    # --- hard-stop rule (mandated) ---------------------------------------------
    best_model = max(oof_table, key=lambda m: oof_table[m]["oof_roc_auc"])
    best = oof_table[best_model]
    base_rate = best["base_rate"]
    key_dir = {r["feature"]: r for r in direc if r["feature"] in KEY_FEATURES}
    disagree = [n for n, r in key_dir.items() if not r["same_sign_3_4"]]
    stop_cond = ((best["oof_roc_auc"] < 0.62 or best["oof_pr_auc"] < 2.0 * base_rate)
                 and len(disagree) > 0)
    per_fold_min = min(best["per_fold"].values())
    severe_shift = any(r["oof_two_sample_auc"] >= shift["severe_shift_auc_threshold"]
                       or r["psi"] >= shift["severe_shift_psi_threshold"]
                       for r in shift["per_feature"])
    continue_cond = per_fold_min >= 0.65 and not severe_shift
    if continue_cond:
        verdict = "CONTINUE"
    elif stop_cond:
        verdict = "STOP"
    else:
        verdict = "INCONCLUSIVE-STOP"
    verdict_rule = {
        "CONTINUE": "ROC-AUC >= 0.65 in ALL 5 folds and no severe train/test shift",
        "STOP": "best OOF ROC-AUC < 0.62 (or PR-AUC < 2x base rate) AND 3-vs-4 "
                "sign disagreement on key features",
        "INCONCLUSIVE-STOP": "neither rule fires; treated as STOP for modeling "
                             "purposes (no further modeling cycles) and documented",
    }[verdict]

    figs = make_figures(univ, direc, oof_table, shift, X_tr, X_te, y, features)

    summary = {
        "run_id": "gating_tail_eda",
        "purpose": "read-only separability diagnostic for y_low=(quality<=4) on "
                   "frozen folds; settles the tail-gating hypothesis negatively",
        "n_train": int(len(y)), "n_low": int(y_bin.sum()),
        "n_test": int(len(test)), "folds": sorted({int(f) for f in fold_ids}),
        "base_rate": base_rate,
        "univariate_table": univ,
        "direction_3_vs_4": direc,
        "oof_baseline_metrics": oof_table,
        "train_test_shift": shift,
        "top5_abs_cohens_d": univ[:5],
        "hard_stop_rule": {
            "verdict": verdict,
            "rule": verdict_rule,
            "best_model": best_model,
            "best_oof_roc_auc": best["oof_roc_auc"],
            "best_oof_pr_auc": best["oof_pr_auc"],
            "pr_auc_over_base_rate": best["oof_pr_auc"] / base_rate,
            "per_fold_min_roc_auc": per_fold_min,
            "key_feature_3_4_sign_disagreements": disagree,
            "severe_train_test_shift": severe_shift,
        },
        "figures": figs,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2),
                                          encoding="utf-8")

    lines = ["# Tail EDA — is `quality <= 4` a separable signal?", "",
             f"n_train={len(y)} (low={y_bin.sum()}, base rate {base_rate:.4f}); "
             f"n_test={len(test)}; frozen folds {summary['folds']}. Read-only "
             "diagnostic; no models trained beyond mandated OOF baselines.", "",
             "## Univariate separability (sorted by |Cohen's d|)", "",
             "| feature | mean 3-4 | mean 5-8 | d | KS | KS p | MWU p |", "|---|---|---|---|---|---|---|"]
    for r in univ:
        lines.append(f"| {r['feature']} | {r['mean_3_4']:.3f} | {r['mean_5_8']:.3f} "
                     f"| {r['cohens_d']:+.3f} | {r['ks_stat']:.3f} "
                     f"| {r['ks_p']:.2e} | {r['mw_p']:.2e} |")
    lines += ["", "## Do labels 3 and 4 pull the same way? (Cohen's d vs >=5)", "",
              "| feature | d(3 vs 5+) | d(4 vs 5+) | same sign? | d(3 vs 4) |", "|---|---|---|---|---|"]
    for r in direc:
        lines.append(f"| {r['feature']} | {r['d_3_vs_5plus']:+.3f} "
                     f"| {r['d_4_vs_5plus']:+.3f} | {r['same_sign_3_4']} "
                     f"| {r['d_3_vs_4']:+.3f} |")
    lines += ["", "## OOF tail baselines on frozen folds", "",
              "| model | ROC-AUC (OOF) | per-fold min | PR-AUC | PR/base | precision@546 |",
              "|---|---|---|---|---|---|"]
    for m, r in oof_table.items():
        lines.append(f"| {m} | {r['oof_roc_auc']:.4f} "
                     f"| {min(r['per_fold'].values()):.4f} | {r['oof_pr_auc']:.4f} "
                     f"| {r['oof_pr_auc'] / base_rate:.2f}x "
                     f"| {r['precision_at_top_546']:.4f} |")
    lines += ["", "## train vs test shift on tail-signal top-5 features", "",
              "| feature | 2-sample OOF AUC | PSI | KS |", "|---|---|---|---|"]
    for r in shift["per_feature"]:
        lines.append(f"| {r['feature']} | {r['oof_two_sample_auc']:.4f} "
                     f"| {r['psi']:.4f} | {r['ks_stat']:.4f} |")
    lines += ["", "## Hard-stop verdict", "",
              f"**{verdict}** — {verdict_rule}", "",
              "> Report-citation note (AGENTS.md): this is a diagnostics-only run mandated to emit",
              "> summary.json; any table quoted in the final report cites this run's",
              "> runs/gating_tail_eda/summary.json as its direct source (no metrics.json by mandate).",
              f"- best model: {best_model} (ROC-AUC {best['oof_roc_auc']:.4f}, "
              f"PR-AUC {best['oof_pr_auc']:.4f} = "
              f"{best['oof_pr_auc'] / base_rate:.2f}x base rate)",
              f"- min per-fold ROC-AUC of best model: {per_fold_min:.4f}",
              f"- 3-vs-4 sign disagreements on key features: {disagree or 'none'}",
              f"- severe train/test shift: {severe_shift}",
              "", "Figures: " + ", ".join(figs), ""]
    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({"verdict": verdict,
                      "top5_abs_d": [(r["feature"], round(r["cohens_d"], 3)) for r in univ[:5]],
                      "oof": {m: (round(r["oof_roc_auc"], 4), round(r["oof_pr_auc"], 4))
                              for m, r in oof_table.items()},
                      "per_fold_min": round(per_fold_min, 4),
                      "disagree_3_4": disagree, "severe_shift": severe_shift,
                      "elapsed_sec": summary["elapsed_sec"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
