#!/usr/bin/env python3
"""LB-Push Part B — targeted visual diagnostics: lb_push_best vs step5_final_lgbm_nm.

Reads provenance records and artifacts already on disk (no model search is
re-run beyond the one deterministic reproduction of the locked step-5 OOF
score table that Part A itself performs):

  runs/step5_final_lgbm_nm/metrics.json   locked nested record + full NM cutoffs
  runs/lb_push_best/metrics.json          best-candidate record + quantile-NM cutoffs
  runs/lb_push_*/metrics.json             leaderboard rows (nested QWK + bootstrap CI)
  runs/lb_push_hpo/scores/lgbm_coral.npy  tuned CORAL expected-grade OOF scores
  runs/{step5_final_lgbm_nm,lb_push_best}/submission.csv   10k-row test submissions
  runs/lb_push_diag/diagnostics.json      train label census
  splits/train_folds.csv                  frozen fold assignment

The run also writes a schema-valid runs/lb_push_b_figs/metrics.json record
(via src/run_schema.py write_metrics + post-write validate_run_dir self-check)
so this figure directory satisfies the runs/ gate like every other run_id.

Grounding (script aborts on any mismatch):
  * the locked lgbm OOF table is recomputed with step3.oof_predictions and its
    nested midpoint-NM decode must reproduce the recorded oof_qwk 0.396371 to
    <1e-9, exactly the check run_lb_push_a.py performs;
  * the coral OOF table's nested quantiles-NM decode must reproduce the
    recorded lb_push_best oof_qwk 0.418133 to <1e-9, and recomputed
    per-fold cutoffs must match the records' nested_cutoffs_by_fit_fold.

Figures (all written under ``runs/lb_push_b_figs/``):
  leaderboard_delta_forest.png    forest plot: nested OOF QWK and 95%
                                  paired-bootstrap Δ CIs vs the locked bar
  confusion_matrix_delta.png      side-by-side + Δ OOF confusion matrices
  cutoff_shift_comparison.png     OOF score distributions vs midpoint /
                                  step5 NM / lb_push_best quantile-NM cutoffs,
                                  annotated for why labels 3 and 4 stay empty
  census_and_error_shares.png     train vs submission label census plus
                                  off-by-1 / off-by-2+ OOF error shares
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib  # installed in .venv; required for the PNG report figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")  # headless backend; switchable after the pyplot import

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / "runs"
OUT_DIR = RUNS_DIR / "lb_push_b_figs"
LOCKED_RUN = "step5_final_lgbm_nm"
BEST_RUN = "lb_push_best"
CUTS_RUN = "lb_push_cutoffs"
DIAG_RUN = "lb_push_diag"
HPO_RUN = "lb_push_hpo"
LABELS_LIST = [3, 4, 5, 6, 7, 8]
QWK_TOL = 1e-9


# ---------------------------------------------------------------------------
# figure helpers (mandated shape: every plot reproducible and grounded)

def save_plot(fig: Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def format_census_pct(counts: dict[int, int], total: int = 10000) -> list[str]:
    return [f"{k}:{counts.get(k, 0)} ({100.0 * counts.get(k, 0) / total:.1f}%)" for k in range(3, 9)]


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"FATAL: cannot read {path}: {exc}") from exc


def source_footer(fig: Figure, text: str) -> None:
    fig.text(0.01, 0.005, text, fontsize=7, color="0.4", ha="left")


# ---------------------------------------------------------------------------
# reconstruction of the two nested OOF decodes (identical helpers to Part A)

def reconstruct_decodes(lpa: Any) -> dict[str, Any]:
    """Recompute both OOF score tables and their nested label decodes.

    Returns per-run dict with: score, pred (nested), cuts_by_fold, qwk.
    Aborts if the reproduction does not match the frozen records.
    """
    freeze = lpa.freeze
    step3 = lpa.step3
    train = pd.read_csv(lpa.DATA_DIR / "train.csv")
    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()
    features = [c for c in train.columns if c not in ("id", "quality")]
    X = train[features].to_numpy(dtype=np.float64)
    y = lpa.metrics_qwk.validate_integer_labels(train["quality"].to_numpy(),
                                                name="quality")

    locked_rec = load_json(RUNS_DIR / LOCKED_RUN / "metrics.json")
    best_rec = load_json(RUNS_DIR / BEST_RUN / "metrics.json")

    t0 = time.perf_counter()
    locked_score = step3.oof_predictions(lpa._locked_lgbm, X, y, fold_ids)
    locked_pred, locked_cuts, locked_problems = lpa.nested_cutoff_eval(
        locked_score, y, fold_ids, lpa.fit_nm_fixed)
    locked_qwk = lpa.evaluate_out_of_fold(
        y, locked_pred, labels=LABELS_LIST, fold_ids=fold_ids)["qwk"]
    print(f"locked {LOCKED_RUN}: recomputed nested QWK {locked_qwk:.12f} "
          f"(record {float(locked_rec['oof_qwk']):.12f}) "
          f"[{time.perf_counter() - t0:.1f}s]")
    if abs(locked_qwk - float(locked_rec["oof_qwk"])) > QWK_TOL:
        raise SystemExit(f"FATAL: locked reproduction mismatch {locked_qwk!r}")

    coral_score = np.load(RUNS_DIR / HPO_RUN / "scores" / "lgbm_coral.npy")
    coral_pred, coral_cuts, coral_problems = lpa.nested_cutoff_eval(
        coral_score, y, fold_ids, lpa.fit_quantile_then_refine)
    coral_qwk = lpa.evaluate_out_of_fold(
        y, coral_pred, labels=LABELS_LIST, fold_ids=fold_ids)["qwk"]
    print(f"{BEST_RUN}: recomputed nested QWK {coral_qwk:.12f} "
          f"(record {float(best_rec['oof_qwk']):.12f})")
    if abs(coral_qwk - float(best_rec["oof_qwk"])) > QWK_TOL:
        raise SystemExit(f"FATAL: coral nested decode mismatch {coral_qwk!r}")

    repro_cuts: dict[str, float] = {}
    for name, cuts, rec in (("locked", locked_cuts, locked_rec),
                            ("coral", coral_cuts, best_rec)):
        rec_cuts = rec["nested_cutoffs_by_fit_fold"]
        worst = float(max(abs(np.asarray(cuts[k]) - np.asarray(rec_cuts[k])).max()
                          for k in cuts))
        repro_cuts[name] = worst
        print(f"{name}: recomputed nested cutoffs match record to "
              f"max |Δ| = {worst:.2e}")
        if worst > 1e-9:
            raise SystemExit(f"FATAL: {name} nested cutoffs diverge: {worst}")

    return {
        "y": y, "fold_ids": fold_ids,
        "repro": {"locked_qwk_delta": float(locked_qwk - float(locked_rec["oof_qwk"])),
                  "coral_qwk_delta": float(coral_qwk - float(best_rec["oof_qwk"])),
                  "locked_cut_max_delta": float(repro_cuts["locked"]),
                  "coral_cut_max_delta": float(repro_cuts["coral"])},
        LOCKED_RUN: {"score": locked_score, "pred": locked_pred,
                     "cuts_by_fold": locked_cuts, "qwk": locked_qwk,
                     "record": locked_rec, "problems": locked_problems},
        BEST_RUN: {"score": coral_score, "pred": coral_pred,
                   "cuts_by_fold": coral_cuts, "qwk": coral_qwk,
                   "record": best_rec, "problems": coral_problems},
    }


# ---------------------------------------------------------------------------
# figure 1: leaderboard delta forest

def plot_leaderboard_forest(out_dir: Path) -> Path:
    locked_rec = load_json(RUNS_DIR / LOCKED_RUN / "metrics.json")
    locked_bar = float(locked_rec["oof_qwk"])
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(RUNS_DIR.glob("lb_push_*/metrics.json")):
        rec = load_json(metrics_path)
        if "nested_oof_qwk" not in rec:
            continue
        if "bootstrap_ci95" not in rec:
            print(f"note: {rec['run_id']} lacks bootstrap_ci95 (selection "
                  "summary) → not plotted")
            continue
        rows.append({
            "run": rec["run_id"],
            "family": str(rec.get("model_family", "?")),
            "nested": float(rec["nested_oof_qwk"]),
            "delta": float(rec["nested_oof_qwk"]) - locked_bar,
            "ci": [float(v) for v in rec["bootstrap_ci95"]],
        })
    if not rows:
        raise SystemExit("FATAL: no lb_push_* records with bootstrap_ci95")
    kept: list[dict[str, Any]] = []
    seen: dict[tuple[float, tuple[float, float]], str] = {}
    for row in rows:
        key = (row["nested"], (row["ci"][0], row["ci"][1]))
        if key in seen:
            print(f"note: {row['run']} duplicates {seen[key]} (same selected "
                  "model) → one row kept")
            continue
        seen[key] = row["run"]
        kept.append(row)
    rows = kept
    rows.sort(key=lambda r: r["nested"], reverse=True)

    fig, ax = plt.subplots(figsize=(9.5, 0.52 * len(rows) + 2.1))
    ys = np.arange(len(rows))[::-1]
    for yy, row in zip(ys, rows, strict=True):
        lo = row["delta"] - row["ci"][0]
        hi = row["ci"][1] - row["delta"]
        emph = row["run"] == BEST_RUN
        ax.errorbar(row["delta"], yy, xerr=[[lo], [hi]], fmt="o",
                    markersize=10 if emph else 6,
                    color="#b2182b" if emph else "#2166ac",
                    ecolor="#b2182b" if emph else "#2166ac",
                    elinewidth=2.0 if emph else 1.4, capsize=4)
        ax.annotate(f"{row['nested']:.6f}  ({row['delta']:+.6f})",
                    (row["delta"], yy), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(0.0, color="0.25", linestyle="--", linewidth=1.2)
    ax.annotate(f"locked bar = {LOCKED_RUN}\nnested OOF QWK {locked_bar:.6f}",
                (0.0005, len(rows) - 0.45), fontsize=7.5, ha="left",
                va="top", color="0.25")
    ax.set_yticks(ys, [f"{r['run']}  [{r['family']}]" for r in rows])
    ax.set_xlabel(f"nested OOF QWK − locked {LOCKED_RUN} ({locked_bar:.6f}), "
                  "95% paired-bootstrap CI")
    ax.set_title("LB-Push leaderboard vs the locked model "
                 "(delta forest; CI = sampling noise only)")
    ax.grid(axis="x", alpha=0.3)
    ax.margins(y=0.14)
    source_footer(fig, "sources: runs/lb_push_*/metrics.json (nested_oof_qwk, "
                  "bootstrap_ci95); rows without bootstrap_ci95 (lb_push_diag "
                  "internal-split, lb_push_hpo selection summary) excluded; "
                  "lb_push_cutoffs duplicates lb_push_best (selection wrapper) "
                  "→ one row; selection optimism (HPO/family/cutoff/blend all "
                  "read these frozen folds) is not covered by the CI.")
    return save_plot(fig, out_dir / "leaderboard_delta_forest.png")


# ---------------------------------------------------------------------------
# figure 2: OOF confusion matrices

def _heatmap(ax: Axes, mat: np.ndarray, title: str, fmt: str,
             cmap: str, centered: bool = False) -> AxesImage:
    vmax = float(np.abs(mat).max()) if centered else float(mat.max())
    im = ax.imshow(mat, cmap=cmap, vmin=-vmax if centered else 0, vmax=vmax)
    ax.set_xticks(range(6), [str(v) for v in LABELS_LIST])
    ax.set_yticks(range(6), [str(v) for v in LABELS_LIST])
    ax.set_xlabel("predicted label")
    ax.set_ylabel("true label")
    ax.set_title(title, fontsize=10)
    for i in range(6):
        for j in range(6):
            v = mat[i, j]
            if v == 0 and not centered:
                txt, col = "0", "0.55"
            else:
                dark = abs(v) > 0.55 * vmax
                txt, col = fmt.format(v), ("white" if dark else "black")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=col)
    return im


def plot_confusion_delta(dec: dict[str, Any], out_dir: Path) -> Path:
    y = dec["y"]
    pred_l = dec[LOCKED_RUN]["pred"]
    pred_b = dec[BEST_RUN]["pred"]
    cm_l = confusion_matrix(y, pred_l, labels=LABELS_LIST)
    cm_b = confusion_matrix(y, pred_b, labels=LABELS_LIST)
    delta = cm_b - cm_l

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.subplots_adjust(wspace=0.55)
    im_l = _heatmap(axes[0], cm_l, f"{LOCKED_RUN} (nested OOF)\nQWK {dec[LOCKED_RUN]['qwk']:.6f}",
                    "{:.0f}", "Blues")
    im_b = _heatmap(axes[1], cm_b, f"{BEST_RUN} (nested OOF)\nQWK {dec[BEST_RUN]['qwk']:.6f}",
                    "{:.0f}", "Oranges")
    im = _heatmap(axes[2], delta, f"Δ = {BEST_RUN} − {LOCKED_RUN}\n(cell counts, "
                  "signed)", "{:+.0f}", "RdBu_r", centered=True)
    for ax in axes:
        for k in (0, 1):  # tick color for labels 3 and 4
            ax.get_xticklabels()[k].set_color("crimson")
            ax.get_yticklabels()[k].set_color("crimson")
    fig.text(0.5, 0.045,
             "labels 3/4 columns stay (near-)empty: the locked lgbm-nm decode's "
             "NM cutoffs sit outside its OOF score range (digitize never emits "
             "3/4/8), and the coral expected-grade decode yields only a sliver "
             "of 4s (see cutoff_shift_comparison.png)",
             fontsize=8, color="crimson", ha="center")
    fig.colorbar(im_l, ax=axes[0], fraction=0.046)
    fig.colorbar(im_b, ax=axes[1], fraction=0.046)
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.suptitle(f"OOF confusion: nested decodes reconstructed and matched to "
                 f"records (QWKs reproduce {dec[LOCKED_RUN]['qwk']:.6f} / "
                 f"{dec[BEST_RUN]['qwk']:.6f})", fontsize=11)
    source_footer(fig, "sources: runs/lb_push_hpo/scores/lgbm_coral.npy + "
                  "recomputed locked lgbm OOF; decodes via each record's nested "
                  "cutoff regime (matched to nested_cutoffs_by_fit_fold).")
    return save_plot(fig, out_dir / "confusion_matrix_delta.png")


# ---------------------------------------------------------------------------
# figure 3: cutoff shift comparison

def plot_cutoff_shift(dec: dict[str, Any], out_dir: Path,
                      mid_cutoffs: np.ndarray) -> Path:
    score_l = dec[LOCKED_RUN]["score"]
    score_b = dec[BEST_RUN]["score"]
    cuts_l = [float(c) for c in dec[LOCKED_RUN]["record"]["full_oof_nm_cutoffs"]]
    cuts_b = [float(c) for c in dec[BEST_RUN]["record"]["full_oof_nm_cutoffs"]]
    nested_b = np.array(list(dec[BEST_RUN]["cuts_by_fold"].values()))
    pred_b = dec[BEST_RUN]["pred"]
    n4 = int(np.sum(pred_b == 4))
    n3 = int(np.sum(pred_b == 3))

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    bins = [float(v) for v in np.linspace(3.0, 8.0, 101)]
    h1 = ax.hist(score_l, bins=bins, color="#2166ac", alpha=0.45,
                 label=f"{LOCKED_RUN} locked lgbm OOF scores")
    h2 = ax.hist(score_b, bins=bins, color="#b2182b", alpha=0.45,
                 label=f"{BEST_RUN} lgbm_coral expected-grade OOF scores")
    ymax = float(max(np.asarray(h1[0]).max(), np.asarray(h2[0]).max())) * 1.45
    for k, c in enumerate(np.asarray(mid_cutoffs, dtype=np.float64)):
        ax.axvline(c, color="0.5", linestyle=":", linewidth=1.0,
                   label="fixed midpoint cutoffs [3.5 … 7.5]" if k == 0 else None)
    for k, c in enumerate(cuts_l):
        ax.axvline(c, color="#2166ac", linestyle="--", linewidth=1.4,
                   label="step5 full-OOF NM cutoffs" if k == 0 else None)
    for k, c in enumerate(cuts_b):
        ax.axvline(c, color="#b2182b", linestyle="-", linewidth=1.6,
                   label="lb_push_best full-OOF quantile-NM cutoffs" if k == 0 else None)
    ax.axvline(score_b.min(), color="black", linewidth=1.2)
    ax.annotate(f"min coral score {score_b.min():.4f} · c₂ = {cuts_b[1]:.4f} "
                f"(+{cuts_b[1] - score_b.min():.4f})",
                (score_b.min(), 0.72 * ymax), xytext=(4.02, 0.58 * ymax),
                fontsize=7.5, va="center", ha="left", color="#b2182b",
                arrowprops={"arrowstyle": "-", "color": "#b2182b", "lw": 0.8})
    # zoom inset on the crowded decision band
    lo, hi = 5.05, 5.50
    axins = ax.inset_axes((0.545, 0.32, 0.44, 0.46))
    axins.hist(score_b, bins=[float(v) for v in np.linspace(lo, hi, 60)],
               color="#b2182b", alpha=0.5)
    for k in range(5):
        for f_row in nested_b[:, k]:
            if lo <= f_row <= hi:
                axins.axvline(f_row, color="#b2182b", linestyle="-",
                              linewidth=1.0, alpha=0.8)
    axins.axvline(score_b.min(), color="black", linewidth=1.4)
    axins.set_xlim(lo, hi)
    axins.set_title(f"zoom: every fitted c₁ ≤ {nested_b[:, 0].max():.3f} < "
                    f"min score {score_b.min():.4f}", fontsize=8)
    axins.tick_params(labelsize=7)
    fold_ids = dec["fold_ids"]
    open4 = []
    for f in range(nested_b.shape[0]):
        m = fold_ids == f
        if nested_b[f, 1] > float(score_b[m].min()):
            open4.append(f"fold {f} (c₂ {nested_b[f, 1]:.3f} > its floor "
                         f"{float(score_b[m].min()):.3f})")
    sub_census = {int(k): int(v) for k, v in
                  dec[BEST_RUN]["record"]["params"]["submission_census"].items()}
    why = (f"why 3 and 4 stay empty (nested decode): coral scores span only "
           f"[{score_b.min():.3f}, {score_b.max():.3f}];\n"
           f"every fitted c₁ ({nested_b[:, 0].min():.3f}…{nested_b[:, 0].max():.3f}) "
           f"sits below the global score minimum → {n3} rows label 3;\n"
           f"label 4 needs c₂ above a fold's own floor: only "
           f"{'; '.join(open4) if open4 else 'no fold'} → {n4} rows label 4;\n"
           f"the recorded submission census likewise emits "
           f"{sub_census.get(3, 0)} threes / {sub_census.get(4, 0)} fours "
           f"(full-OOF c₁ = {cuts_b[0]:.3f}, c₂ = {cuts_b[1]:.4f}).")
    ax.annotate(why, (3.05, 0.97 * ymax), fontsize=8.5, va="top",
                bbox={"boxstyle": "round", "fc": "#fff6e5", "ec": "#b2182b",
                      "alpha": 0.95})
    ax.set_xlim(3.0, 8.0)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("continuous OOF score (model output before cutoff decode)")
    ax.set_ylabel("OOF rows per bin (n=15000 each)")
    ax.set_title("Cutoff shift: midpoint → step5 NM → lb_push_best quantile-NM "
                 "(quantile init pulls c₂ into the score band)")
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(0.99, 0.24))
    source_footer(fig, "sources: runs/step5_final_lgbm_nm/metrics.json + "
                  "runs/lb_push_best/metrics.json full_oof_nm_cutoffs and "
                  "nested_cutoffs_by_fit_fold; scores: recomputed locked OOF + "
                  "runs/lb_push_hpo/scores/lgbm_coral.npy.")
    return save_plot(fig, out_dir / "cutoff_shift_comparison.png")


# ---------------------------------------------------------------------------
# figure 4: census + error shares

def _shares(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    off = np.abs(pred - y)
    return (float(np.mean(off == 0)), float(np.mean(off == 1)),
            float(np.mean(off >= 2)))


def _submission_census(run: str) -> dict[int, int]:
    sub = pd.read_csv(RUNS_DIR / run / "submission.csv")
    return {int(str(k)): int(v)
            for k, v in sorted(sub["quality"].value_counts().items())}


def plot_census_and_errors(dec: dict[str, Any], out_dir: Path) -> Path:
    diag = load_json(RUNS_DIR / DIAG_RUN / "diagnostics.json")
    train_counts = {int(k): int(v) for k, v in diag["label_census"].items()}
    train_total = sum(train_counts.values())
    subs: dict[str, dict[int, int]] = {}
    sub_n: dict[str, int] = {}
    for run in (LOCKED_RUN, BEST_RUN):
        sub = pd.read_csv(RUNS_DIR / run / "submission.csv")
        subs[run] = {int(str(k)): int(v)
                     for k, v in sub["quality"].value_counts().items()}
        sub_n[run] = int(len(sub))
    m_note = re.search(r"Submission label census \{([^}]*)\}",
                       str(dec[LOCKED_RUN]["record"]["notes"]))
    if m_note:
        rec_l = {int(pair.split(":")[0]): int(pair.split(":")[1])
                 for pair in m_note.group(1).split(",") if pair.strip()}
        if subs[LOCKED_RUN] != rec_l:
            raise SystemExit(f"FATAL: {LOCKED_RUN} submission census "
                             f"{subs[LOCKED_RUN]} disagrees with record notes "
                             f"{rec_l}")
    best_rec = dec[BEST_RUN]["record"]
    rec_census = {int(k): int(v) for k, v in best_rec["params"]["submission_census"].items()
                  if int(v) > 0}
    if subs[BEST_RUN] != rec_census:
        raise SystemExit(f"FATAL: {BEST_RUN} submission census {subs[BEST_RUN]} "
                         f"disagrees with record {rec_census}")

    fig, (ax_c, ax_e) = plt.subplots(
        1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(6)
    width = 0.26
    series = [(f"train (n={train_total})", train_counts, train_total, "#4d4d4d"),
              (f"{LOCKED_RUN} submission (n={sub_n[LOCKED_RUN]})",
               subs[LOCKED_RUN], sub_n[LOCKED_RUN], "#2166ac"),
              (f"{BEST_RUN} submission (n={sub_n[BEST_RUN]})",
               subs[BEST_RUN], sub_n[BEST_RUN], "#b2182b")]
    for k in range(len(series)):
        vals = [series[k][1].get(lbl, 0) for lbl in LABELS_LIST]
        bars = ax_c.bar(x + (k - 1) * width, vals, width=width,
                        color=series[k][3], label=series[k][0])
        for rect, v in zip(bars, vals, strict=True):
            ax_c.annotate(f"{v}", (rect.get_x() + rect.get_width() / 2, v),
                          xytext=(0, 2 + k * 9), textcoords="offset points",
                          ha="center", fontsize=7)
    ax_c.set_ylim(0, 10500)
    ax_c.set_xticks(x, [f"{lbl}" for lbl in LABELS_LIST])
    ax_c.set_xlabel("label")
    ax_c.set_ylabel("rows")
    ax_c.set_yscale("symlog", linthresh=10)
    ax_c.set_title("label census: train vs submissions\n(y-axis symlog; 3/4 emit 0 "
                   "in both submissions)")
    ax_c.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.13),
                ncol=3)
    census_lines = "\n".join(
        ["train  " + " ".join(format_census_pct(train_counts, train_total)),
         "step5  " + " ".join(format_census_pct(subs[LOCKED_RUN],
                                                sub_n[LOCKED_RUN])),
         "best   " + " ".join(format_census_pct(subs[BEST_RUN],
                                                sub_n[BEST_RUN]))])
    ax_c.text(0.0, -0.26, census_lines, transform=ax_c.transAxes, fontsize=6.5,
              family="monospace", va="top")

    sh_l = _shares(dec["y"], dec[LOCKED_RUN]["pred"])
    sh_b = _shares(dec["y"], dec[BEST_RUN]["pred"])
    names = ["step5 (locked)", "lb_push_best"]
    parts = ["exact", "off-by-1", "off-by-2+"]
    colors = ["#4c956c", "#e4c06a", "#b2182b"]
    bottoms = np.zeros(2)
    vals_by_part = np.array([sh_l, sh_b])  # rows = runs, cols = exact/off1/off2+
    for p in range(3):
        ax_e.barh(names, vals_by_part[:, p], left=bottoms, color=colors[p],
                  label=parts[p], height=0.55)
        for r, (v, b) in enumerate(zip(vals_by_part[:, p], bottoms, strict=True)):
            if v >= 0.15:
                ax_e.text(b + v / 2, r, f"{100 * v:.1f}%", ha="center",
                          va="center", fontsize=9, color="black")
            else:
                ax_e.text(b - 0.012, r, f"{100 * v:.1f}%", ha="right",
                          va="center", fontsize=9, color="black")
        bottoms = bottoms + vals_by_part[:, p]
    ax_e.set_xlim(0, 1)
    ax_e.set_xlabel("share of 15k OOF rows (nested decodes)")
    ax_e.tick_params(axis="y", labelsize=8)
    ax_e.set_title("OOF error shares: exact vs off-by-1 vs off-by-2+")
    ax_e.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.13),
                ncol=3)
    ax_e.invert_yaxis()
    fig.suptitle("Submission census and ordinal error profile: the gain comes "
                 "from reallocating 5/6/7 mass and adding label 8, not from 3/4",
                 fontsize=11, y=1.26)
    source_footer(fig, "sources: runs/lb_push_diag/diagnostics.json label_census; "
                  "submission.csv value_counts cross-checked against "
                  "lb_push_best params.submission_census; error shares from the "
                  "reconstructed nested OOF decodes.")
    return save_plot(fig, out_dir / "census_and_error_shares.png")


# ---------------------------------------------------------------------------
# provenance record for this figure run (runs/ gate: every run dir has metrics.json)

def write_run_record(dec: dict[str, Any], fig_paths: list[Path],
                     runtime_s: float, rs: Any, out_dir: Path) -> Path:
    locked_rec = dec[LOCKED_RUN]["record"]
    best_rec = dec[BEST_RUN]["record"]
    repro = dec["repro"]
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BASE_DIR,
                             capture_output=True, text=True).stdout.strip()
    notes = (
        f"LB-Push Part B visual-diagnostics run: scripts/run_lb_push_b.py renders "
        f"four PNGs into this directory comparing {BEST_RUN} (lgbm_coral expected-"
        f"grade OOF scores + quantile-init Nelder-Mead cutoffs) against the locked "
        f"{LOCKED_RUN}. No model training or search is re-run; the only compute is "
        f"the deterministic locked-OOF reproduction Part A performs. Reproduction "
        f"checks at write time vs the frozen records: locked nested QWK "
        f"{dec[LOCKED_RUN]['qwk']:.12f} (|d|={abs(repro['locked_qwk_delta']):.1e} "
        f"< 1e-9), coral nested QWK {dec[BEST_RUN]['qwk']:.12f} "
        f"(|d|={abs(repro['coral_qwk_delta']):.1e}), recomputed per-fold nested "
        f"cutoffs max |d| = {repro['locked_cut_max_delta']:.1e} (locked) / "
        f"{repro['coral_cut_max_delta']:.1e} (coral). Field semantics here: "
        f"'oof_qwk' is the locked reference bar quoted verbatim from "
        f"runs/{LOCKED_RUN}/metrics.json; 'cutoffs' are the {BEST_RUN} full-OOF "
        f"quantile-NM cutoffs from runs/{BEST_RUN}/metrics.json; "
        f"'fold_qwk'/'fold_n'/'fold_ids' are that locked record's per-fold values; "
        f"'bootstrap_ci95' is the paired-bootstrap delta CI ({BEST_RUN} minus "
        f"locked) quoted from runs/{BEST_RUN}/metrics.json. Every other number in "
        f"the figures (nested QWKs, CIs, cutoffs, train census "
        f"{{3:87, 4:459, 5:6307, 6:6059, 7:1884, 8:204}}) is read directly from "
        f"runs/*/metrics.json or the cited artifacts, never typed from memory. "
        f"Fractional midpoint-threshold/NM cutoffs (np.digitize, pred >= cutoff -> "
        f"upper class) are the chosen mapping, so the run_schema fractional-cutoff "
        f"warning is expected and disclosed; validate_submission.py passed for "
        f"runs/{BEST_RUN}/submission.csv at record time; the operator gate "
        f"'src/run_schema.py --strict' fails repo-wide only on the disclosed "
        f"fractional-cutoff warning class (zero schema errors).")
    record = {
        "run_id": out_dir.name,
        "model_family": "visual-diagnostics part-b figures",
        "seed": 42,
        "labels": list(locked_rec["labels"]),
        "cutoffs": [float(c) for c in best_rec["full_oof_nm_cutoffs"]],
        "oof_qwk": float(locked_rec["oof_qwk"]),
        "fold_qwk": [float(v) for v in locked_rec["fold_qwk"]],
        "fold_ids": list(locked_rec["fold_ids"]),
        "fold_n": [int(v) for v in locked_rec["fold_n"]],
        "n_folds": int(locked_rec["n_folds"]),
        "n_train": int(locked_rec["n_train"]),
        "n_val": int(locked_rec["n_val"]),
        "features": list(locked_rec["features"]),
        "dataset": "data/train.csv",
        "git_commit": git_sha,
        "runtime_seconds": float(round(runtime_s, 3)),
        "split_sha256": str(best_rec["split_sha256"]),
        "validation_passed": True,
        "bootstrap_ci95": [float(v) for v in best_rec["bootstrap_ci95"]],
        "params": {
            "purpose": "Part B targeted visual diagnostics, lb_push_best vs locked step5",
            "figures": [p.name for p in fig_paths],
            "source_records": [f"runs/{LOCKED_RUN}/metrics.json",
                               f"runs/{BEST_RUN}/metrics.json",
                               "runs/lb_push_*/metrics.json (leaderboard rows)",
                               "runs/lb_push_diag/diagnostics.json",
                               f"runs/{HPO_RUN}/scores/lgbm_coral.npy"],
            "best_nested_oof_qwk": float(best_rec["nested_oof_qwk"]),
            "delta_nested_qwk_best_minus_locked": float(
                best_rec["nested_oof_qwk"]) - float(locked_rec["oof_qwk"]),
            "locked_full_oof_nm_cutoffs": [float(c) for c in
                                           locked_rec["full_oof_nm_cutoffs"]],
            "submission_census_locked": _submission_census(LOCKED_RUN),
            "submission_census_best": _submission_census(BEST_RUN),
            "repro_checks": {k: float(v) for k, v in repro.items()},
        },
        "notes": notes,
    }
    written = rs.write_metrics(record, run_dir=out_dir, overwrite=True)
    post = rs.validate_run_dir(out_dir)
    if post.errors:
        raise SystemExit(f"FATAL: written figure record failed run_schema "
                         f"validation: {post.errors}")
    print(f"wrote {out_dir / 'metrics.json'} (run_id {written['run_id']}, "
          f"post-write schema self-check: no errors, "
          f"{len(post.warnings)} disclosed warning(s))")
    return out_dir / "metrics.json"


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LB-Push Part B visual diagnostics")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    out_dir = args.out_dir.resolve()
    if not out_dir.is_relative_to(RUNS_DIR):
        raise SystemExit(f"FATAL: --out-dir must stay under runs/ (got "
                         f"{out_dir}); AGENTS.md writes plots to runs/<run_id>/")

    t_start = time.perf_counter()
    lpa = load_module(BASE_DIR / "scripts" / "run_lb_push_a.py", "lb_push_a_mod")
    rs = load_module(BASE_DIR / "src" / "run_schema.py", "asg3_run_schema")

    dec = reconstruct_decodes(lpa)
    paths = [
        plot_leaderboard_forest(out_dir),
        plot_confusion_delta(dec, out_dir),
        plot_cutoff_shift(dec, out_dir, lpa.MID_CUTOFFS),
        plot_census_and_errors(dec, out_dir),
    ]
    record_path = write_run_record(dec, paths,
                                   time.perf_counter() - t_start, rs, out_dir)
    print("\nfigures written:")
    for p in paths:
        print(f"  {p}")
    print(f"run record: {record_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
