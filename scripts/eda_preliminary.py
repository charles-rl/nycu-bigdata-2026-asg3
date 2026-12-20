#!/usr/bin/env python3
"""Preliminary EDA for asg3 step 2: data/train.csv vs data/test.csv.

Inspects the two CSVs against EXPECTED_CSVS from scripts/verify_data.py and
writes runs/step2_eda/summary.json + runs/step2_eda/summary.md covering:

  * missing / duplicate / constant-value checks
  * per-column summary statistics
  * train-vs-test drift per feature (PSI on train quantile bins + KS test)
  * decimal-digit / rounding-pattern fingerprints per feature
  * quality class counts for labels 3..8

Charts: a dependency-free SVG trio (class distribution, feature histogram
grid, correlation heatmap) plus matplotlib PNG report figures
(quality_distribution, feature_correlations, oof_vs_thresholds) when
matplotlib is available in .venv; figure failures are recorded in
summary.json (figure_error) and never touch metrics.json.

The run directory also gets a metrics.json written through src/run_schema.py
(the strict gate errors on any runs/* directory without one). It records an
honest EDA sanity floor — a constant train-median prediction evaluated on the
frozen folds with the frozen metric — not a model result.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib  # installed in .venv; required for the PNG report figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

matplotlib.use("Agg")  # headless backend; switchable after the pyplot import

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUN_DIR = BASE_DIR / "runs" / "step2_eda"
TARGET = "quality"
QUALITY_LABELS = [3, 4, 5, 6, 7, 8]
MID_CUTOFFS = [3.5, 4.5, 5.5, 6.5, 7.5]

# PSI interpretation bands used by the credit-scoring convention:
# <0.1 stable, 0.1-0.25 noteworthy, >0.25 significant shift.
PSI_STABLE = 0.1
PSI_SIGNIFICANT = 0.25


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


# ---------------------------------------------------------------------------
# pandas access narrowing: pandas' inline types make df[col] a union, so all
# column math happens on a narrowed Series / ndarray.
# ---------------------------------------------------------------------------


def as_series(df: pd.DataFrame, col: str) -> pd.Series:
    values = df[col]
    if not isinstance(values, pd.Series):
        raise TypeError(f"column {col!r} is not a Series")
    return values


def as_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    sub = df[cols]
    if not isinstance(sub, pd.DataFrame):
        raise TypeError("multi-column select did not return a DataFrame")
    return sub


def as_float(value: object) -> float:
    """Coerce a scalar (numpy scalar, Python number) to float; reject arrays."""
    arr = np.asarray(value)
    if arr.shape != ():
        raise TypeError(f"expected a scalar, got shape {arr.shape}")
    return float(arr.item())


def numeric_series(df: pd.DataFrame, col: str, *, drop_na: bool = False) -> pd.Series:
    converted = pd.to_numeric(as_series(df, col), errors="coerce")
    if not isinstance(converted, pd.Series):
        raise TypeError(f"converted column {col!r} is not a Series")
    if drop_na:
        dropped = converted.dropna()
        if not isinstance(dropped, pd.Series):
            raise TypeError(f"dropped column {col!r} is not a Series")
        return dropped
    return converted


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model feature columns: no id, no target, numeric only."""
    return [
        c
        for c in df.columns
        if c not in ("id", TARGET) and as_series(df, c).dtype != object
    ]


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------


def header_check(df: pd.DataFrame, expected: list[str], name: str) -> dict[str, Any]:
    actual = list(df.columns)
    return {
        "columns": actual,
        "matches_expected": actual == expected,
        "missing_columns": [c for c in expected if c not in actual],
        "unexpected_columns": [c for c in actual if c not in expected],
        "source": f"EXPECTED_CSVS[{name!r}] from scripts/verify_data.py",
    }


def quality_checks(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, df in (("train", train), ("test", test)):
        missing = {c: int(as_series(df, c).isna().sum()) for c in df.columns}
        constant = [
            c for c in df.columns if int(as_series(df, c).nunique(dropna=False)) <= 1
        ]
        empty_strings = 0
        for c in df.columns:
            if as_series(df, c).dtype == object:
                empty_strings += int((as_series(df, c).astype(str).str.strip() == "").sum())
        out[name] = {
            "n_rows": int(len(df)),
            "missing_per_column": missing,
            "total_missing_cells": int(sum(missing.values())),
            "duplicate_rows_including_id": int(df.duplicated().sum()),
            "duplicate_rows_ignoring_id": int(df.drop(columns=["id"]).duplicated().sum()),
            "duplicate_ids": int(as_series(df, "id").duplicated().sum()),
            "empty_string_cells": empty_strings,
            "constant_columns": constant,
        }
    train_ids = set(as_series(train, "id").to_numpy().tolist())
    test_ids = set(as_series(test, "id").to_numpy().tolist())
    out["id_checks"] = {
        "train_ids_unique": len(train_ids) == len(train),
        "test_ids_unique": len(test_ids) == len(test),
        "train_test_id_overlap": len(train_ids & test_ids),
    }
    return out


def summary_stats(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        if as_series(df, col).dtype == object:
            continue
        s = numeric_series(df, col)
        arr = s.to_numpy(dtype=np.float64)
        out[col] = {
            "count": int(s.notna().sum()),
            "mean": float(np.nanmean(arr)),
            "std": float(np.nanstd(arr, ddof=1)),
            "min": float(np.nanmin(arr)),
            "q25": float(np.nanquantile(arr, 0.25)),
            "median": float(np.nanmedian(arr)),
            "q75": float(np.nanquantile(arr, 0.75)),
            "max": float(np.nanmax(arr)),
            "n_unique": int(s.nunique()),
            "zero_variance": int(s.nunique()) <= 1,
        }
    return out


def psi(train_values: np.ndarray, test_values: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index on train quantile bin edges."""
    edges = np.unique(np.quantile(train_values, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    a_counts = np.histogram(train_values, bins=edges)[0]
    b_counts = np.histogram(test_values, bins=edges)[0]
    a = np.clip(a_counts / a_counts.sum(), 1e-6, None)
    b = np.clip(b_counts / b_counts.sum(), 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


def drift_check(train: pd.DataFrame, test: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for col in feature_columns(train) + [TARGET]:
        a = numeric_series(train, col, drop_na=True).to_numpy(dtype=np.float64)
        if col == TARGET:
            b = a  # target absent from test; drift row is informational only
        else:
            b = numeric_series(test, col, drop_na=True).to_numpy(dtype=np.float64)
        ks_statistic, ks_pvalue = stats.ks_2samp(a, b)
        value = psi(a, b)
        verdict = (
            "stable"
            if not np.isfinite(value) or value < PSI_STABLE
            else ("noteworthy" if value < PSI_SIGNIFICANT else "significant-shift")
        )
        rows.append(
            {
                "feature": col,
                "psi": round(value, 6),
                "psi_verdict": verdict,
                "ks_stat": round(as_float(ks_statistic), 6),
                "ks_pvalue": as_float(ks_pvalue),
                "train_mean": round(float(a.mean()), 6),
                "test_mean": round(float(b.mean()), 6),
                "mean_shift_pct": round(
                    100.0 * (float(b.mean()) - float(a.mean())) / (abs(float(a.mean())) + 1e-12),
                    4,
                ),
                "train_std": round(float(a.std()), 6),
                "test_std": round(float(b.std()), 6),
            }
        )
    rows.sort(key=lambda r: -(r["psi"] if np.isfinite(r["psi"]) else -1.0))
    return rows


def decimal_grid(value: float) -> int | None:
    """Smallest k with round(v, k) == v, capped, for a scalar."""
    for k in range(7):
        if np.isclose(value, round(value, k), rtol=0.0, atol=10 ** -(k + 5)):
            return k
    return None


def digit_patterns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Decimal/rounding fingerprints: dominant grid step, integer share, last digit."""
    rows = []
    cols = feature_columns(df) + ([TARGET] if TARGET in df.columns else [])
    for col in cols:
        s = numeric_series(df, col, drop_na=True).to_numpy(dtype=np.float64)
        dps = [decimal_grid(float(v)) for v in s]
        observed_dp = [d for d in dps if d is not None]
        max_dp = max(observed_dp) if observed_dp else None
        grid_exact_frac = float(np.mean([d is not None for d in dps]))
        frac_integral = float(np.mean(np.isclose(s, np.rint(s))))
        last_digit_counts: dict[str, int] = {}
        if max_dp is not None and max_dp >= 1:
            scaled = np.rint(s * (10**max_dp)).astype(np.int64)
            digits, digit_counts = np.unique(np.abs(scaled) % 10, return_counts=True)
            for d, n in zip(digits.tolist(), digit_counts.tolist(), strict=True):
                last_digit_counts[str(int(d))] = int(n)
        uniq = np.unique(s)
        diffs = np.diff(uniq)
        diffs = diffs[diffs > 1e-12]
        step = float(np.min(diffs)) if diffs.size else float("nan")
        rows.append(
            {
                "feature": col,
                "max_decimals_observed": max_dp,
                "fraction_on_finite_decimal_grid": round(grid_exact_frac, 6),
                "fraction_integral_values": round(frac_integral, 6),
                "min_spacing_unique_values": round(step, 9) if np.isfinite(step) else None,
                "n_unique": int(uniq.size),
                "last_decimal_digit_counts": last_digit_counts,
            }
        )
    return rows


def class_counts(train: pd.DataFrame) -> dict[str, Any]:
    q = numeric_series(train, TARGET)
    counts = q.value_counts()
    count_pairs = zip(counts.index.tolist(), counts.to_numpy().tolist(), strict=True)
    counts_map = {int(value): int(n) for value, n in count_pairs}
    observed = sorted(counts_map)
    table = {str(label): counts_map.get(label, 0) for label in QUALITY_LABELS}
    return {
        "labels_expected": QUALITY_LABELS,
        "counts": table,
        "proportions": {
            str(k): round(v / int(q.size), 6) for k, v in table.items()
        },
        "observed_labels": observed,
        "expected_labels_missing": [lab for lab in QUALITY_LABELS if lab not in observed],
        "labels_outside_expected": [lab for lab in observed if lab not in QUALITY_LABELS],
        "all_integral": bool(
            np.all(np.isclose(q.to_numpy(dtype=np.float64), np.rint(q.to_numpy(dtype=np.float64))))
        ),
        "n": int(q.size),
    }


# ---------------------------------------------------------------------------
# SVG charts (matplotlib is not installed; dependency-free output)
# ---------------------------------------------------------------------------


def _svg_document(width: int, height: int, body: list[str], title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, Arial, sans-serif">'
        f"<title>{title}</title>"
        f'<rect width="100%" height="100%" fill="white"/>' + "".join(body) + "</svg>"
    )


def _scale(v: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
    if hi == lo:
        return out_lo
    return out_lo + (v - lo) * (out_hi - out_lo) / (hi - lo)


def write_class_distribution_svg(classes: dict[str, Any], path: Path) -> None:
    counts = classes["counts"]
    labels = list(counts)
    values = [counts[k] for k in labels]
    w, h = 640, 360
    pad_l, pad_b, pad_t = 60, 50, 40
    vmax = max(values)
    body = [
        f'<text x="{w / 2}" y="22" text-anchor="middle" font-size="15">'
        f"train {TARGET} class counts (n={classes['n']})</text>"
    ]
    bw = (w - pad_l - 30) / len(labels)
    for i, (k, v) in enumerate(zip(labels, values, strict=True)):
        x = pad_l + i * bw + bw * 0.12
        bh = _scale(v, 0, vmax, 0, h - pad_b - pad_t)
        y = h - pad_b - bh
        body.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw * 0.76:.1f}" height="{bh:.1f}" '
            f'fill="#3b6ea5" stroke="#234" />'
            f'<text x="{x + bw * 0.38:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
            f'font-size="12">{v}</text>'
            f'<text x="{x + bw * 0.38:.1f}" y="{h - pad_b + 18}" text-anchor="middle" '
            f'font-size="13">{k}</text>'
        )
    body.append(
        f'<text x="{pad_l - 8}" y="{h - pad_b}" text-anchor="end" font-size="11">0</text>'
        f'<text x="{pad_l - 8}" y="{pad_t + 4}" text-anchor="end" font-size="11">{vmax}</text>'
        f'<text x="{w / 2}" y="{h - 10}" text-anchor="middle" font-size="12">{TARGET}</text>'
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - 20}" y2="{h - pad_b}" stroke="#666"/>'
    )
    path.write_text(_svg_document(w, h, body, "class distribution"), encoding="utf-8")


def write_histograms_svg(train: pd.DataFrame, test: pd.DataFrame, path: Path,
                         n_bins: int = 30) -> None:
    features = feature_columns(train)
    cols, rows = 3, (len(features) + 2) // 3
    cw, chh = 300, 190
    w, h = cols * cw + 20, rows * chh + 40
    body = [
        '<text x="' + str(w / 2) + '" y="22" text-anchor="middle" font-size="15">'
        "feature distributions: train (blue) vs test (orange)</text>"
    ]
    for i, col in enumerate(features):
        r, c = divmod(i, cols)
        ox, oy = 10 + c * cw, 34 + r * chh
        a = numeric_series(train, col, drop_na=True).to_numpy(dtype=np.float64)
        b = numeric_series(test, col, drop_na=True).to_numpy(dtype=np.float64)
        lo = float(min(a.min(), b.min()))
        hi = float(max(a.max(), b.max()))
        edges = np.linspace(lo, hi, n_bins + 1)
        ha = np.histogram(a, bins=edges)[0] / max(a.size, 1)
        hb = np.histogram(b, bins=edges)[0] / max(b.size, 1)
        vmax = max(float(ha.max()), float(hb.max()))
        pw, ph = cw - 60, chh - 60
        body.append(
            f'<text x="{ox + 10}" y="{oy + 12}" font-size="12" '
            f'font-weight="bold">{col}</text>'
        )
        for j in range(n_bins):
            x0 = ox + 10 + _scale(float(edges[j]), lo, hi, 0, pw)
            x1 = ox + 10 + _scale(float(edges[j + 1]), lo, hi, 0, pw)
            for counts_, colr, off in ((ha, "#3b6ea5", 0.0), (hb, "#d9822b", 1.0)):
                bh = _scale(float(counts_[j]), 0, vmax, 0, ph)
                body.append(
                    f'<rect x="{x0 + 0.5:.1f}" y="{oy + 22 + ph - bh + off:.1f}" '
                    f'width="{max(x1 - x0 - 1, 0.5):.1f}" height="{bh:.1f}" '
                    f'fill="{colr}" fill-opacity="0.65" />'
                )
        body.append(
            f'<text x="{ox + 10}" y="{oy + 22 + ph + 14}" font-size="10">{lo:.2f}</text>'
            f'<text x="{ox + 10 + pw}" y="{oy + 22 + ph + 14}" font-size="10" '
            f'text-anchor="end">{hi:.2f}</text>'
            f'<line x1="{ox + 10}" y1="{oy + 22 + ph}" x2="{ox + 10 + pw}" '
            f'y2="{oy + 22 + ph}" stroke="#999" />'
        )
    body.append(
        f'<rect x="{w - 190}" y="14" width="12" height="12" fill="#3b6ea5" '
        f'fill-opacity="0.65"/><text x="{w - 172}" y="24" font-size="12">train</text>'
        f'<rect x="{w - 120}" y="14" width="12" height="12" fill="#d9822b" '
        f'fill-opacity="0.65"/><text x="{w - 102}" y="24" font-size="12">test</text>'
    )
    path.write_text(_svg_document(w, h, body, "feature histograms"), encoding="utf-8")


def _corr_color(v: float) -> str:
    if v >= 0:
        t = min(1.0, v)
        c = int(255 - t * 225)
        return f"rgb({c},{int(0.4 * c + 0.6 * 255)},255)"
    t = min(1.0, -v)
    c = int(255 - t * 225)
    return f"rgb(255,{int(0.4 * c + 0.6 * 255)},{c})"


def write_correlation_svg(train: pd.DataFrame, path: Path) -> None:
    features = feature_columns(train) + [TARGET]
    corr = as_frame(train, features).astype("float64").corr(method="pearson").to_numpy()
    n = len(features)
    cell = 58
    pad_l, pad_t = 170, 140
    w, h = pad_l + n * cell + 30, pad_t + n * cell + 30
    body = [
        f'<text x="{w / 2}" y="22" text-anchor="middle" font-size="15">'
        "train correlation heatmap (Pearson)</text>"
    ]
    for i in range(n):
        body.append(
            f'<text x="{pad_l - 8}" y="{pad_t + i * cell + cell / 2 + 4}" '
            f'text-anchor="end" font-size="11">{features[i]}</text>'
        )
        cx = pad_l + i * cell + cell / 2
        body.append(
            f'<text x="{cx}" y="{pad_t - 8}" text-anchor="middle" font-size="11" '
            f'transform="rotate(-45 {cx} {pad_t - 8})">{features[i]}</text>'
        )
        for j in range(n):
            v = float(corr[i, j])
            x, y = pad_l + j * cell, pad_t + i * cell
            body.append(
                f'<rect x="{x}" y="{y}" width="{cell - 1}" height="{cell - 1}" '
                f'fill="{_corr_color(v)}" stroke="#ddd"/>'
            )
            fg = "white" if abs(v) > 0.55 else "black"
            body.append(
                f'<text x="{x + cell / 2}" y="{y + cell / 2 + 4}" '
                f'text-anchor="middle" font-size="10" fill="{fg}">{v:.2f}</text>'
            )
    path.write_text(_svg_document(w, h, body, "correlation heatmap"), encoding="utf-8")


# ---------------------------------------------------------------------------
# matplotlib PNG report figures (never touch metrics.json; failures surface in
# summary.json as figure_error, they are never swallowed)
# ---------------------------------------------------------------------------

def save_fig(fig: Figure, out_base: Path) -> Path:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_base.with_suffix(".png")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return png_path


def hgb_oof_predictions(train: pd.DataFrame) -> np.ndarray:
    """Out-of-fold HGB predictions on the frozen folds — same model/seed as
    scripts/run_step2_baselines.py step2_hgb; used for plotting only."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    freeze = load_sibling_module("freeze_folds")
    metrics_qwk = load_src_module("metrics_qwk")
    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()
    features = feature_columns(train)
    X = train[features].to_numpy(dtype=np.float64)
    y = metrics_qwk.validate_integer_labels(train[TARGET].to_numpy(),
                                            name=TARGET)
    oof = np.full(len(y), np.nan)
    for fold in sorted({int(f) for f in fold_ids}):
        mask = fold_ids == fold
        model = HistGradientBoostingRegressor(random_state=42)
        model.fit(X[~mask], y[~mask])
        oof[mask] = model.predict(X[mask])
    if not bool(np.isfinite(oof).all()):
        raise RuntimeError("non-finite HGB OOF predictions")
    return oof


def write_quality_distribution_png(classes: dict[str, Any],
                                   out_base: Path) -> Path:
    labels = [str(k) for k in QUALITY_LABELS]
    counts = [int(classes["counts"][k]) for k in labels]
    props = [float(classes["proportions"][k]) for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, counts, color="#4c72b0")
    for bar, count, prop in zip(bars, counts, props, strict=True):
        ax.annotate(f"{count}\n{prop * 100:.2f}%",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("quality label")
    ax.set_ylabel("train rows")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_title(f"Train quality distribution (n={classes['n']})")
    return save_fig(fig, out_base)


def write_feature_correlations_png(train: pd.DataFrame, out_base: Path) -> Path:
    features = feature_columns(train)
    corr = as_frame(train, features).astype("float64").corr(method="pearson")
    values = corr.to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 8))
    ax.imshow(values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(features)), features, rotation=45, ha="right",
                  fontsize=9)
    ax.set_yticks(range(len(features)), features, fontsize=9)
    for i in range(len(features)):
        for j in range(len(features)):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                    fontsize=7,
                    color="white" if abs(values[i, j]) > 0.55 else "black")
    fig.colorbar(ax.images[0], fraction=0.046, pad=0.04)
    ax.set_title(f"Pearson correlation, {len(features)} physicochemical features")
    return save_fig(fig, out_base)


def write_oof_vs_thresholds_png(train: pd.DataFrame, runs_dir: Path,
                                out_base: Path) -> Path:
    oof = hgb_oof_predictions(train)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.hist(oof, bins=60, color="#55a868", edgecolor="white", linewidth=0.4,
            label="HGB out-of-fold prediction")
    for i, cutoff in enumerate(MID_CUTOFFS):
        ax.axvline(cutoff, color="#c44e52", linestyle="-", linewidth=1.4,
                   label="midpoint cutoffs [3.5, 4.5, 5.5, 6.5, 7.5]" if i == 0
                   else None)
    nm_path = runs_dir / "step2_hgb_nmthr" / "metrics.json"
    nm_cutoffs: list[float] | None = None
    if nm_path.exists():
        try:
            raw = json.loads(nm_path.read_text(encoding="utf-8")).get("cutoffs")
        except (OSError, ValueError) as exc:
            print(f"warning: cannot read NM cutoffs for the plot: {exc}",
                  file=sys.stderr)
            raw = None
        if (isinstance(raw, list) and len(raw) == 5
                and all(isinstance(c, (int, float)) for c in raw)):
            nm_cutoffs = [float(c) for c in raw]
    if nm_cutoffs is not None:
        for i, cutoff in enumerate(nm_cutoffs):
            ax.axvline(float(cutoff), color="#8172b3", linestyle="--",
                       linewidth=1.2,
                       label="Nelder-Mead cutoffs (OOF-fit, optimistic)"
                       if i == 0 else None)
    ax.set_xlabel("continuous HGB prediction")
    ax.set_ylabel("rows")
    ax.set_title("HGB OOF predictions vs score cutoffs")
    ax.legend(loc="upper right", fontsize=8)
    return save_fig(fig, out_base)


# ---------------------------------------------------------------------------
# metrics.json sanity floor (run_schema gate: every runs/* dir needs one)
# ---------------------------------------------------------------------------


def write_eda_metrics(train: pd.DataFrame, run_dir: Path,
                      *, overwrite: bool = False) -> dict[str, Any]:
    """Constant train-median floor evaluated with the frozen metric on frozen folds."""
    run_schema = load_src_module("run_schema")
    metrics_qwk = load_src_module("metrics_qwk")
    freeze = load_sibling_module("freeze_folds")

    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()
    y = numeric_series(train, TARGET).to_numpy(dtype=np.float64)
    median = float(np.median(y))
    preds = np.full_like(y, median, dtype=np.float64)
    evaluation = metrics_qwk.evaluate_out_of_fold(
        y, preds, fold_ids=fold_ids, labels=QUALITY_LABELS
    )
    record = {
        "run_id": "step2_eda",
        "model_family": "constant-median EDA sanity",
        "seed": 42,
        "oof_qwk": evaluation["qwk"],
        "fold_qwk": evaluation["fold_qwk"],
        "fold_n": evaluation["fold_n"],
        "n_folds": len(evaluation["fold_qwk"]),
        "labels": QUALITY_LABELS,
        "cutoffs": [3.5, 4.5, 5.5, 6.5, 7.5],
        "n_train": int(len(y)),
        "dataset": "data/train.csv",
        "split_sha256": freeze.sha256_of(freeze.FOLD_CSV),
        "git_commit": git_commit(),
        "notes": (
            "EDA sanity floor, not a model: constant train-median prediction scored "
            "by src/metrics_qwk.py on the frozen stratified folds. Cutoffs listed "
            "because run_schema requires them; this record predicts one constant "
            "label, so the fractional-cutoff and identical-fold (QWK 0.0) warnings "
            "are expected by construction under --strict. Scored mapping is "
            "pred >= cutoff -> upper class; the step-2 submission helper instead "
            "rounds with np.rint, so the two mappings can diverge at exact half "
            "values (4.5, 6.5) - moot for this constant record."
        ),
    }
    return run_schema.write_metrics(record, run_dir=run_dir, overwrite=overwrite)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    push = lines.append
    push("# Step 2 preliminary EDA — wine quality train vs test")
    push("")
    push(f"Generated: {summary['generated_utc']}  ")
    push(f"git commit: `{summary['git_commit']}`  ")
    pre = summary["preflight"]
    push(f"Preflight `scripts/verify_data.py verify`: "
         f"{'PASS' if pre['ok'] else 'FAIL'} ({pre['failures']} failures)")
    push("")
    push("## Class distribution (train)")
    cc = summary["class_counts"]
    push("")
    push("| quality | count | share |")
    push("|---:|---:|---:|")
    for k, v in cc["counts"].items():
        push(f"| {k} | {v} | {cc['proportions'][k] * 100:.2f}% |")
    push("")
    push(f"Labels outside 3..8: {cc['labels_outside_expected']}; "
         f"missing expected labels: {cc['expected_labels_missing']}; "
         f"all integral: {cc['all_integral']}")
    push("")
    push("## Missing / duplicate / constant")
    push("")
    push("| dataset | rows | missing cells | dup rows (ign id) | dup ids | constant cols |")
    push("|---|---:|---:|---:|---:|---|")
    for name in ("train", "test"):
        q = summary["quality_checks"][name]
        push(f"| {name} | {q['n_rows']} | {q['total_missing_cells']} | "
             f"{q['duplicate_rows_ignoring_id']} | {q['duplicate_ids']} | "
             f"{q['constant_columns'] or 'none'} |")
    push("")
    idc = summary["quality_checks"]["id_checks"]
    push(f"train/test id overlap: {idc['train_test_id_overlap']} ids; "
         f"ids unique in train: {idc['train_ids_unique']}, test: {idc['test_ids_unique']}")
    push("")
    push("## Summary statistics (train)")
    push("")
    push("| feature | mean | std | min | q25 | median | q75 | max | unique |")
    push("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for col, st in summary["summary_stats_train"].items():
        push(f"| {col} | {st['mean']:.4f} | {st['std']:.4f} | {st['min']:.3f} | "
             f"{st['q25']:.3f} | {st['median']:.3f} | {st['q75']:.3f} | "
             f"{st['max']:.3f} | {st['n_unique']} |")
    push("")
    push("## Train vs test drift (PSI on train decile bins + KS)")
    push("")
    push("| feature | PSI | verdict | KS | KS p | mean shift % |")
    push("|---|---:|---|---:|---:|---:|")
    for row in summary["drift"]:
        push(f"| {row['feature']} | {row['psi']:.4f} | {row['psi_verdict']} | "
             f"{row['ks_stat']:.4f} | {row['ks_pvalue']:.3g} | "
             f"{row['mean_shift_pct']:+.2f}% |")
    push("")
    push(f"PSI bands: <{PSI_STABLE} stable, {PSI_STABLE}-{PSI_SIGNIFICANT} noteworthy, "
         f">{PSI_SIGNIFICANT} significant shift. The `quality` row is self-vs-self "
         "(target absent from test) and shown for context only.")
    push("")
    push("## Decimal / rounding patterns")
    push("")
    push("| feature | max decimals | on-grid frac | integral frac | min spacing | unique |")
    push("|---|---:|---:|---:|---:|---:|")
    for row in summary["digit_patterns"]:
        push(f"| {row['feature']} | {row['max_decimals_observed']} | "
             f"{row['fraction_on_finite_decimal_grid']:.3f} | "
             f"{row['fraction_integral_values']:.3f} | "
             f"{row['min_spacing_unique_values']} | {row['n_unique']} |")
    push("")
    push("Trailing-digit counts per feature are in `summary.json` under "
         "`digit_patterns[].last_decimal_digit_counts`.")
    push("")
    push("## Charts")
    push("")
    for name in summary["charts"]:
        push(f"- `{name}`")
    push("")
    if any(c.endswith(".png") for c in summary["charts"]):
        push("matplotlib is installed in .venv, so the PNG report figures are "
             "rendered alongside the dependency-free SVG charts.")
    else:
        push("matplotlib is not installed in .venv, so charts are "
             "dependency-free SVG.")
    if "figure_error" in summary:
        push("")
        push(f"**PNG figure generation failed this run:** {summary['figure_error']}")
    push("")
    push("## metrics.json")
    push("")
    if "sanity_oof_qwk" in summary:
        push("`runs/step2_eda/metrics.json` records a constant train-median sanity "
             f"floor (OOF QWK {summary['sanity_oof_qwk']:.6f}) on the frozen folds "
             "so the run_schema strict gate (every runs/* directory needs "
             "metrics.json) is satisfied without inventing a model result. It is "
             "labeled as EDA sanity.")
    else:
        push("`runs/step2_eda/metrics.json` could NOT be written "
             f"({summary.get('sanity_metrics_error', 'unknown error')}); the "
             "run_schema strict gate requires metrics.json in every runs/* "
             "directory, so this EDA run is incomplete.")
    push("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preliminary EDA for step 2 (writes runs/step2_eda/)"
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing runs/step2_eda/metrics.json")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    verify_mod = load_sibling_module("verify_data")
    expected = verify_mod.EXPECTED_CSVS
    preflight = verify_mod.verify(data_dir=args.data_dir)

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")

    corr_frame = as_frame(train, feature_columns(train) + [TARGET]).astype("float64")
    corr = corr_frame.corr(method="pearson")
    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pairs.append({"pair": [a, b], "pearson": round(float(corr.loc[a, b]), 4)})
    pairs.sort(key=lambda p: -abs(p["pearson"]))

    summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "preflight": {
            "ok": preflight.ok,
            "failures": list(preflight.failures),
            "notes": list(preflight.notes),
            "manifest": str(verify_mod.DEFAULT_MANIFEST),
        },
        "header_checks": {
            "train": header_check(train, expected["train.csv"], "train.csv"),
            "test": header_check(test, expected["test.csv"], "test.csv"),
        },
        "quality_checks": quality_checks(train, test),
        "summary_stats_train": summary_stats(train),
        "summary_stats_test": summary_stats(test),
        "drift": drift_check(train, test),
        "digit_patterns": digit_patterns(train),
        "digit_patterns_test": digit_patterns(test),
        "class_counts": class_counts(train),
        "correlation_top_pairs": pairs[:10],
    }

    charts = []
    try:
        chart_paths = {
            "class_distribution": out_dir / "class_distribution.svg",
            "feature_histograms": out_dir / "feature_histograms.svg",
            "correlation_heatmap": out_dir / "correlation_heatmap.svg",
        }
        write_class_distribution_svg(summary["class_counts"],
                                     chart_paths["class_distribution"])
        write_histograms_svg(train, test, chart_paths["feature_histograms"])
        write_correlation_svg(train, chart_paths["correlation_heatmap"])
        charts = [p.relative_to(BASE_DIR).as_posix() for p in chart_paths.values()]
    except Exception as exc:  # charts are diagnostics; never fail the EDA on them
        summary["chart_error"] = f"{type(exc).__name__}: {exc}"

    try:
        figure_paths = [
            write_quality_distribution_png(summary["class_counts"],
                                           out_dir / "quality_distribution"),
            write_feature_correlations_png(train,
                                           out_dir / "feature_correlations"),
            write_oof_vs_thresholds_png(train, out_dir.parent,
                                        out_dir / "oof_vs_thresholds"),
        ]
        charts.extend(p.relative_to(BASE_DIR).as_posix() for p in figure_paths)
    except Exception as exc:  # recorded, never swallowed; metrics untouched below
        summary["figure_error"] = f"{type(exc).__name__}: {exc}"
    summary["charts"] = charts

    try:
        metrics_record = write_eda_metrics(train, out_dir, overwrite=args.overwrite)
        summary["sanity_oof_qwk"] = float(metrics_record["oof_qwk"])
    except Exception as exc:
        summary["sanity_metrics_error"] = f"{type(exc).__name__}: {exc}"

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=False), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")

    cc = summary["class_counts"]
    print(f"EDA class distribution (train, n={cc['n']}):")
    for k, v in cc["counts"].items():
        print(f"  quality {k}: {v:6d}  ({cc['proportions'][k] * 100:5.2f}%)")
    worst = summary["drift"][0]
    print(
        f"max PSI = {worst['psi']:.4f} on {worst['feature']} "
        f"({worst['psi_verdict']}); missing cells train/test: "
        f"{summary['quality_checks']['train']['total_missing_cells']}"
        f"/{summary['quality_checks']['test']['total_missing_cells']}"
    )
    print(f"summary.json / summary.md / {len(charts)} charts -> {out_dir}")
    return 0 if preflight.ok else 1


if __name__ == "__main__":
    sys.exit(main())
