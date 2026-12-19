# FROZEN -- READ-ONLY EVALUATION MODULE. DO NOT EDIT DURING MODEL TUNING.
# This file is the single frozen scoring contract for the assignment.
# Its SHA-256 is tracked in ~/.asg3_manifests/frozen_eval.sha256
# (repo-relative path: src/metrics_qwk.py). The file is chmod 0444
# after locking. Never edit it in place to make a model look better,
# to handle a new label range, or to "fix" a disappointing score.
# Any deliberate change requires an explicit unfreeze: chmod u+w,
# edit, re-run the full test suite, then re-lock and re-hash into
# ~/.asg3_manifests/frozen_eval.sha256 (and INDEX.sha256). Tuning
# code must import this module, never copy or modify it.

"""Frozen Quadratic Weighted Kappa (QWK) evaluation helpers.

Exact wrapper around ``sklearn.metrics.cohen_kappa_score(...,
weights="quadratic")``: no custom kappa formula, no rounding, no
clipping, and no label-range assumptions are layered on top of
scikit-learn. Labels may be any finite set of integers (for example
the subset actually present in ``train.csv``); nothing here hardcodes
``0-10``, ``3-8``, or any other range.

Public API:
    quadratic_weighted_kappa(y_true, y_pred, *, labels=None) -> float
    qwk(...)                      alias of the above
    evaluate_out_of_fold(y_true, y_pred, *, fold_ids=None, labels=None)
    evaluate_oof(...)             alias of the above
    paired_bootstrap_qwk_difference(...)
    validate_integer_labels(values, *, name="values") -> np.ndarray

Validation contract (explicit, applied before sklearn is called):
    * inputs must be 1-D, non-empty, and equal length;
    * values must be integers, or floats that are finite and exactly
      integer-valued (``train.csv`` stores quality as integer-valued
      floats, so they are accepted and converted to int64);
    * booleans, strings, NaN, infinities, and non-integer floats
      (e.g. ``5.5``) are rejected;
    * ``labels``, when given, must be >= 2 unique integers and every
      observed label must be contained in it. Passing the same global
      ``labels`` for every fold keeps per-fold QWK values comparable
      (sklearn otherwise infers the label set per call).

Degenerate case: if both inputs are a single constant identical label,
QWK is undefined and sklearn returns NaN. This wrapper preserves that
exact behaviour rather than inventing a replacement value; callers
that require a finite score (e.g. the dummy-baseline smoke test,
whose constant prediction is scored against varying truth) get 0.0.
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score

__all__ = [
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_N_RESAMPLES",
    "evaluate_oof",
    "evaluate_out_of_fold",
    "paired_bootstrap_qwk_difference",
    "qwk",
    "quadratic_weighted_kappa",
    "validate_integer_labels",
]

DEFAULT_BOOTSTRAP_SEED = 42
DEFAULT_N_RESAMPLES = 2000


def validate_integer_labels(values: Any, *, name: str = "values") -> np.ndarray:
    """Return ``values`` as a 1-D int64 array, rejecting non-integer labels.

    Accepts Python sequences, NumPy arrays, and array-like objects such
    as pandas Series (via ``np.asarray`` duck-typing; pandas is not
    imported here). Integer-valued floats are accepted; everything else
    non-integral, non-finite, boolean, or textual is rejected.
    """
    if values is None:
        raise TypeError(f"{name} must be a 1-D sequence of integer labels, got None")
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a 1-D sequence of integer labels, got a string")
    try:
        arr = np.asarray(values)
    except Exception as exc:  # ragged sequences etc.
        raise TypeError(f"{name} could not be read as an array: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if arr.dtype.kind == "b":
        raise TypeError(f"{name} must contain integer labels, not booleans")
    if arr.dtype == object:
        out: list[int] = []
        for v in arr.tolist():
            if isinstance(v, bool) or not isinstance(v, numbers.Integral):
                raise TypeError(
                    f"{name} must contain integer labels only, got element {v!r}"
                )
            out.append(int(v))
        return np.asarray(out, dtype=np.int64)
    if arr.dtype.kind in "iu":
        if arr.dtype.kind == "u" and arr.size and int(arr.max()) > np.iinfo(np.int64).max:
            raise ValueError(f"{name} contains values outside the int64 range")
        return arr.astype(np.int64, copy=False)
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite labels (no NaN or inf)")
        if not np.all(arr == np.round(arr)):
            bad = arr[arr != np.round(arr)][:5].tolist()
            raise ValueError(
                f"{name} must contain integer-valued labels only, "
                f"got non-integer values e.g. {bad}"
            )
        lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
        if float(arr.min()) < lo or float(arr.max()) > hi:
            raise ValueError(f"{name} contains values outside the int64 range")
        return arr.astype(np.int64)
    raise TypeError(
        f"{name} must contain integer labels, got dtype {arr.dtype} "
        f"(kind {arr.dtype.kind!r}); convert explicitly before scoring"
    )


def _validate_labels(labels: Any) -> np.ndarray:
    """Validate an explicit label set: >= 2 unique integers, sorted."""
    if labels is None:
        raise TypeError("labels must be a sequence of >= 2 unique integers, got None")
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        # np.ndarray is not a collections Sequence; accept it explicitly.
        if not isinstance(labels, np.ndarray):
            raise TypeError("labels must be a sequence of >= 2 unique integers")
    arr = validate_integer_labels(labels, name="labels")
    uniq = np.unique(arr)
    if uniq.size < 2:
        raise ValueError(f"labels must contain at least 2 unique values, got {uniq.tolist()}")
    if uniq.size != arr.size:
        raise ValueError(f"labels must be unique, got duplicates in {arr.tolist()}")
    return uniq


def _check_labels_cover(lab: np.ndarray, arrays: dict[str, np.ndarray]) -> None:
    allowed = set(int(v) for v in lab.tolist())
    for name, arr in arrays.items():
        extra = sorted(set(int(v) for v in np.unique(arr).tolist()) - allowed)
        if extra:
            raise ValueError(
                f"{name} contains labels {extra} not present in labels {sorted(allowed)}"
            )


def _sorted_fold_keys(keys: list[Any]) -> list[Any]:
    """Deterministic fold ordering: natural sort when possible, else by repr."""
    try:
        return sorted(set(keys))
    except TypeError:
        return sorted(set(keys), key=lambda v: (type(v).__name__, repr(v)))


def _validate_fold_ids(fold_ids: Any, n: int) -> list[Any]:
    if isinstance(fold_ids, (str, bytes)):
        raise TypeError("fold_ids must be a 1-D sequence, got a string")
    arr = np.asarray(fold_ids, dtype=object) if not isinstance(fold_ids, np.ndarray) else fold_ids
    if arr.ndim != 1:
        raise ValueError(f"fold_ids must be 1-D, got shape {arr.shape}")
    if arr.size != n:
        raise ValueError(f"fold_ids length {arr.size} does not match {n} labels")
    keys = arr.tolist()
    return keys


def _global_labels(
    arrays: list[np.ndarray], labels: Any
) -> np.ndarray:
    if labels is not None:
        lab = _validate_labels(labels)
        _check_labels_cover(lab, {f"y{i}": a for i, a in enumerate(arrays)})
        return lab
    return np.unique(np.concatenate(arrays)) if arrays else np.asarray([], dtype=np.int64)


def _kappa(yt: np.ndarray, yp: np.ndarray, lab: np.ndarray | None) -> float:
    with warnings.catch_warnings():
        # Degenerate resamples (both sides constant) make sklearn emit
        # UndefinedMetricWarning and return NaN; preserve the NaN.
        warnings.simplefilter("ignore")
        return float(cohen_kappa_score(yt, yp, weights="quadratic", labels=lab))


def quadratic_weighted_kappa(
    y_true: Any, y_pred: Any, *, labels: Any = None
) -> float:
    """Exact QWK: ``cohen_kappa_score(y_true, y_pred, weights="quadratic")``.

    ``labels`` is forwarded to sklearn when given (validated as >= 2
    unique integers covering both inputs); when omitted, sklearn infers
    the label set from the union of both inputs, exactly as upstream.
    """
    yt = validate_integer_labels(y_true, name="y_true")
    yp = validate_integer_labels(y_pred, name="y_pred")
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {yt.size} and {yp.size}"
        )
    lab = None if labels is None else _validate_labels(labels)
    if lab is not None:
        _check_labels_cover(lab, {"y_true": yt, "y_pred": yp})
    return _kappa(yt, yp, lab)


qwk = quadratic_weighted_kappa


def evaluate_out_of_fold(
    y_true: Any,
    y_pred: Any,
    *,
    fold_ids: Any = None,
    labels: Any = None,
) -> dict[str, Any]:
    """Deterministically score out-of-fold predictions.

    Returns a dict with overall ``qwk``, ``n``, the global ``labels``
    used, and (when ``fold_ids`` is given) ``fold_qwk`` / ``fold_n``
    dicts keyed by fold in deterministic sorted order. Every fold is
    scored with the same global label set so per-fold values are
    comparable; folds are never dropped, even if a fold score is NaN
    (both sides constant within that fold).
    """
    yt = validate_integer_labels(y_true, name="y_true")
    yp = validate_integer_labels(y_pred, name="y_pred")
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {yt.size} and {yp.size}"
        )
    lab = _global_labels([yt, yp], labels)
    # With a single global label overall QWK is undefined (NaN); _kappa
    # forwards labels=None-equivalent behaviour via sklearn directly.
    overall = _kappa(yt, yp, lab if lab.size >= 2 else None)
    result: dict[str, Any] = {
        "qwk": float(overall),
        "n": int(yt.size),
        "labels": [int(v) for v in lab.tolist()],
        "fold_qwk": {},
        "fold_n": {},
    }
    if fold_ids is not None:
        keys = _validate_fold_ids(fold_ids, yt.size)
        fold_qwk: dict[Any, float] = {}
        fold_n: dict[Any, int] = {}
        for key in _sorted_fold_keys(keys):
            mask = np.asarray([k == key for k in keys])
            fold_n[key] = int(mask.sum())
            fold_qwk[key] = float(_kappa(yt[mask], yp[mask], lab if lab.size >= 2 else None))
        result["fold_qwk"] = fold_qwk
        result["fold_n"] = fold_n
    return result


evaluate_oof = evaluate_out_of_fold


def paired_bootstrap_qwk_difference(
    y_true: Any,
    pred_a: Any,
    pred_b: Any,
    *,
    fold_ids: Any = None,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
    labels: Any = None,
) -> dict[str, Any]:
    """Paired bootstrap for ``QWK(pred_a) - QWK(pred_b)`` on the same rows.

    Each of ``n_resamples`` resamples draws row indices with replacement
    once and applies the *same* indices to both predictors (paired), then
    recomputes both QWK values with the same global label set. The RNG is
    ``numpy.random.default_rng(seed)`` with a fixed default seed (42), so
    results are fully deterministic for a given seed and input order.

    Returns a dict with ``point_estimate`` (full-data delta), ``qwk_a``,
    ``qwk_b``, ``ci_low`` / ``ci_high`` / ``ci`` (percentile interval at
    level ``1 - alpha``; 95% by default), ``bootstrap_deltas`` (the full
    resample-delta array), ``n_valid_resamples`` (finite deltas; normally
    equals ``n_resamples``), and -- when ``fold_ids`` is given --
    ``per_fold_deltas`` plus per-fold QWK for each predictor, all scored
    with the global label set.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, numbers.Integral):
        raise TypeError(f"n_resamples must be a positive int, got {n_resamples!r}")
    n_resamples = int(n_resamples)
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError(f"seed must be a non-negative int (fixed-seed contract), got {seed!r}")
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        raise TypeError(f"alpha must be a float in (0, 1), got {alpha!r}")
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    yt = validate_integer_labels(y_true, name="y_true")
    ya = validate_integer_labels(pred_a, name="pred_a")
    yb = validate_integer_labels(pred_b, name="pred_b")
    if not (yt.shape == ya.shape == yb.shape):
        raise ValueError(
            "y_true, pred_a and pred_b must have the same length, "
            f"got {yt.size}, {ya.size} and {yb.size}"
        )
    lab = _global_labels([yt, ya, yb], labels)
    lab_arg = lab if lab.size >= 2 else None

    qwk_a = _kappa(yt, ya, lab_arg)
    qwk_b = _kappa(yt, yb, lab_arg)
    point = float(qwk_a - qwk_b)

    rng = np.random.default_rng(seed)
    n = int(yt.size)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        deltas[i] = _kappa(yt[idx], ya[idx], lab_arg) - _kappa(yt[idx], yb[idx], lab_arg)

    valid = deltas[np.isfinite(deltas)]
    if valid.size:
        lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
        ci_low, ci_high = [float(v) for v in np.percentile(valid, [lo_q, hi_q])]
    else:
        ci_low = ci_high = float("nan")

    result: dict[str, Any] = {
        "point_estimate": point,
        "qwk_a": float(qwk_a),
        "qwk_b": float(qwk_b),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci": (float(ci_low), float(ci_high)),
        "alpha": float(alpha),
        "confidence_level": float(1.0 - alpha),
        "n": n,
        "n_resamples": int(n_resamples),
        "n_valid_resamples": int(valid.size),
        "seed": int(seed),
        "labels": [int(v) for v in lab.tolist()],
        "bootstrap_deltas": deltas,
        "per_fold_deltas": {},
        "per_fold_qwk_a": {},
        "per_fold_qwk_b": {},
    }
    if fold_ids is not None:
        keys = _validate_fold_ids(fold_ids, n)
        per_a: dict[Any, float] = {}
        per_b: dict[Any, float] = {}
        per_d: dict[Any, float] = {}
        for key in _sorted_fold_keys(keys):
            mask = np.asarray([k == key for k in keys])
            qa = _kappa(yt[mask], ya[mask], lab_arg)
            qb = _kappa(yt[mask], yb[mask], lab_arg)
            per_a[key] = float(qa)
            per_b[key] = float(qb)
            per_d[key] = float(qa - qb)
        result["per_fold_qwk_a"] = per_a
        result["per_fold_qwk_b"] = per_b
        result["per_fold_deltas"] = per_d
    return result
