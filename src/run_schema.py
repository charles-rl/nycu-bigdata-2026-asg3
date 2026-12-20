"""Schema, validator, and writer for ``runs/<run_id>/metrics.json``.

Every scored run must leave a machine-readable provenance record, because the
report may only quote numbers that are read back out of ``runs/*/metrics.json``
(AGENTS.md). This module is the single definition of that record: it knows the
required keys, what a sane value looks like, and how to write the file without
losing an earlier run.

Required keys (missing or badly typed -> invalid):

    run_id          str   non-empty, no path separators, must equal its directory name
    model_family    str   non-empty, e.g. "regression", "transformer", "ensemble"
    seed            int   non-negative; the run's RNG seed (Python or NumPy int)
    fold_qwk        list  1..MAX_FOLDS (20) finite floats in [-1, 1]; one per
                          validation fold. The frozen pipeline's dict form
                          (fold id -> QWK, as returned by
                          metrics_qwk.evaluate_out_of_fold) is also accepted and
                          is normalized to a list ordered by sorted fold key.
                          The fold count is NOT gated to the frozen split's 5
                          folds: any count from 1 to MAX_FOLDS is valid, so
                          ablation records (e.g. 10-fold CV) pass the same
                          gate. The optional ``split_sha256`` key is the
                          provenance hook for pairing a record with a specific
                          frozen split.
    oof_qwk         float finite float in [-1, 1]; QWK over all out-of-fold preds
    cutoffs         list  strictly increasing finite numbers (label boundaries or
                          midpoints), inside the label span. The span comes from
                          DEFAULT_LABELS = (3, 4, 5, 6, 7, 8) unless the payload
                          declares its own integer ``labels`` (dataset label
                          census: train.csv quality is an integer subset of
                          {3..8}).
    notes           str   human note; empty is allowed but warned about
    timestamp_utc   str   ISO-8601 with an explicit UTC offset

Optional keys (type-checked when present): ``labels``, ``n_folds``, ``fold_n``,
``n_train``, ``n_val``, ``features``, ``params``, ``dataset``, ``git_commit``,
``runtime_seconds``, ``bootstrap_ci95``, ``validation_passed``, ``split_sha256``,
``fold_ids``. Anything else is accepted with a warning, so a run can record
whatever it needs without breaking the gate. ``fold_ids`` is filled in
automatically by write_metrics when ``fold_qwk`` itself arrives in dict form
(never from a lone dict ``fold_n``, whose positional correspondence to a
caller-ordered list is unverifiable), so fold identity survives the JSON
round trip; validation cross-checks it against ``fold_qwk`` so a stale record
is refused.

Numeric acceptance is symmetric across Python and NumPy scalars: ints are
checked with ``numbers.Integral`` and reals with ``numbers.Real`` (finite,
bool excluded), so ``np.int64(42)`` validates like ``42`` without importing
numpy. ``write_metrics`` keeps the symmetry on the way out: NumPy scalars are
coerced to plain int/float on serialization, while values that are neither
real nor integral numbers (e.g. ``Decimal``) still refuse the write. Duplicate
JSON keys are rejected instead of silently last-wins.

Usage -- from a training script::

    from run_schema import write_metrics
    payload = write_metrics(
        {"run_id": "gbm_seed42", "model_family": "gbm", "seed": 42,
         "fold_qwk": [0.60, 0.62, 0.61, 0.59, 0.63], "n_folds": 5,
         "oof_qwk": 0.61, "cutoffs": [4, 5, 6, 7, 8],
         "notes": "HistGradientBoosting, 12 features"},
    )   # -> runs/gbm_seed42/metrics.json, validated before the write

The frozen pipeline's per-fold output is dict-shaped; write_metrics accepts
it directly and records the fold ids under the optional ``fold_ids`` key::

    import metrics_qwk
    scored = metrics_qwk.evaluate_out_of_fold(y_true, y_pred, fold_ids=fold_column)
    payload = write_metrics(
        {"run_id": "gbm_seed42", "model_family": "gbm", "seed": 42,
         "fold_qwk": scored["fold_qwk"], "fold_n": scored["fold_n"],
         "oof_qwk": scored["qwk"], "labels": scored["labels"],
         "n_folds": len(scored["fold_qwk"]),
         "cutoffs": [4, 5, 6, 7, 8],
         "notes": "HistGradientBoosting, 12 features"},
    )   # fold_qwk/fold_n normalized to sorted-order lists; "fold_ids" recorded

Usage -- from the command line::

    python src/run_schema.py                     # validate every runs/*/metrics.json
    python src/run_schema.py runs/gbm_seed42     # validate specific run dirs / files
    python src/run_schema.py --strict            # treat warnings as failures

Positional *paths* take precedence over ``--runs-dir``: when any path is given,
``--runs-dir`` is ignored. ``--strict`` promotes warnings to failures in every
invocation shape (bare, ``--runs-dir <root>``, positional runs root, positional
run dir, positional metrics.json file).

Exit codes: 0 all valid (and no warnings when --strict), 1 at least one
metrics.json invalid (or a warning present under --strict), 2 setup error (no
runs to validate / an explicitly given path is missing).
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TypeGuard

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"
METRICS_FILENAME = "metrics.json"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
MODEL_FAMILY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ +/,-]*$")

REQUIRED_KEYS: tuple[str, ...] = (
    "run_id",
    "model_family",
    "seed",
    "fold_qwk",
    "oof_qwk",
    "cutoffs",
    "notes",
    "timestamp_utc",
)

# Optional keys we know about, with the types we expect (used for type checks only).
OPTIONAL_KEYS: dict[str, tuple[type, ...]] = {
    "labels": (list, tuple),
    "n_folds": (int,),
    "fold_n": (list, Mapping),
    "n_train": (int,),
    "n_val": (int,),
    "features": (list,),
    "params": (dict,),
    "dataset": (str,),
    "git_commit": (str,),
    "runtime_seconds": (int, float),
    "bootstrap_ci95": (list,),
    "validation_passed": (bool,),
    "split_sha256": (str,),
    "fold_ids": (list,),
    # Diagnostics written by scripts/run_step3_winner_baseline.py (see its notes
    # field); registered so `--strict` validation stays usable.
    "midpoint_oof_qwk": (int, float),
    "nested_oof_qwk": (int, float),
    "full_oof_nm_oof_qwk": (int, float),
    "full_oof_nm_cutoffs": (list,),
    "full_oof_nm_clean": (bool,),
    "nested_cutoffs_by_fit_fold": (dict,),
    "nested_cutoff_problems": (list,),
    "assignment_baseline_qwk": (dict,),
}

# Optional integer keys checked via numbers.Integral (so np.int64 passes and
# bool is rejected); runtime_seconds is checked separately for finiteness.
_INT_OPTIONAL_KEYS = ("n_folds", "n_train", "n_val")

DEFAULT_LABELS: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
MAX_FOLDS = 20
MAX_NOTES_CHARS = 4000

__all__ = [
    "DEFAULT_LABELS",
    "MAX_FOLDS",
    "MAX_NOTES_CHARS",
    "METRICS_FILENAME",
    "MODEL_FAMILY_PATTERN",
    "OPTIONAL_KEYS",
    "REPO_ROOT",
    "REQUIRED_KEYS",
    "RUNS_DIR",
    "RUN_ID_PATTERN",
    "ValidationResult",
    "is_number",
    "load_metrics",
    "main",
    "metrics_path_for",
    "summarize_runs",
    "utc_now_iso",
    "validate_all",
    "validate_metrics",
    "validate_payload",
    "validate_run_dir",
    "write_metrics",
]


def utc_now_iso() -> str:
    """ISO-8601 UTC timestamp with an explicit +00:00 offset, second resolution."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_number(value: object) -> TypeGuard[float]:
    """True for a finite real number (Python or NumPy scalar), bool excluded."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    return math.isfinite(float(value))


def _is_int(value: object) -> bool:
    """True for integral values (Python int or NumPy integer), bool excluded."""
    return not isinstance(value, bool) and isinstance(value, numbers.Integral)


@dataclass
class ValidationResult:
    """Outcome of validating one metrics.json (or one run directory)."""

    path: Path
    run_id: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def merge(self, other: ValidationResult) -> None:
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)

    def describe(self) -> str:
        head = f"{'ok  ' if self.ok else 'FAIL'}  {self.path}"
        lines = [head]
        lines += [f"      ERROR    {e}" for e in self.errors]
        lines += [f"      warning  {w}" for w in self.warnings]
        return "\n".join(lines)


def _strict_fail(res: ValidationResult) -> None:
    """The single --strict rule: warnings fail an otherwise clean record."""
    if res.warnings and not res.errors:
        res.errors.append(f"{len(res.warnings)} warning(s) present and --strict is set")


def _sorted_fold_keys(keys: list[Any]) -> list[Any]:
    """Deterministic fold ordering, mirroring metrics_qwk._sorted_fold_keys:
    natural sort when possible, else by (type name, repr). Mirrored rather
    than imported so this module stays independent of the frozen metric."""
    try:
        return sorted(set(keys))
    except TypeError:
        return sorted(set(keys), key=lambda v: (type(v).__name__, repr(v)))


def _fold_mapping_items(mapping: Mapping[Any, Any]) -> tuple[list[Any], list[Any]]:
    """(fold keys in sorted order, values in the same order)."""
    keys = _sorted_fold_keys(list(mapping.keys()))
    return keys, [mapping[k] for k in keys]


def _fold_values(value: Any) -> list[Any]:
    """fold_qwk/fold_n as a list; dict form is ordered by sorted fold key."""
    if isinstance(value, Mapping):
        return [value[k] for k in _sorted_fold_keys(list(value.keys()))]
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def metrics_path_for(run_id: str, *, runs_dir: Path = RUNS_DIR) -> Path:
    """Canonical destination for a run's metrics: ``runs/<run_id>/metrics.json``."""
    if not RUN_ID_PATTERN.match(str(run_id)):
        raise ValueError(f"invalid run_id {run_id!r}: must match {RUN_ID_PATTERN.pattern}")
    return Path(runs_dir) / str(run_id) / METRICS_FILENAME


# --------------------------------------------------------------------------------------
# Field-level checks
# --------------------------------------------------------------------------------------

def _check_run_id(payload: Mapping[str, Any], errors: list[str], warnings: list[str],
                  *, expected_run_id: str | None, dir_name: str | None) -> None:
    if "run_id" not in payload:
        return
    run_id = payload["run_id"]
    if not isinstance(run_id, str) or not run_id.strip():
        errors.append("'run_id' must be a non-empty string")
        return
    if not RUN_ID_PATTERN.match(run_id):
        errors.append(f"'run_id' {run_id!r} must match {RUN_ID_PATTERN.pattern} "
                      "(no path separators, no leading punctuation)")
    if dir_name is not None and run_id != dir_name:
        errors.append(f"'run_id' {run_id!r} does not match its directory name {dir_name!r} "
                      "(provenance requires one run per runs/<run_id>/)")
    if expected_run_id is not None and run_id != expected_run_id:
        errors.append(f"'run_id' {run_id!r} does not match the requested run id "
                      f"{expected_run_id!r}")


def _check_seed(payload: Mapping[str, Any], errors: list[str], warnings: list[str]) -> None:
    if "seed" not in payload:
        return
    seed = payload["seed"]
    # numbers.Integral so np.int64(42) validates like 42; bool is not an integer.
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        errors.append(f"'seed' must be an integer, got {type(seed).__name__} {seed!r}")
        return
    seed_int = int(seed)  # normalize NumPy integers so the range checks below type-check
    if seed_int < 0:
        errors.append(f"'seed' must be >= 0, got {seed}")
    if seed_int > 2**31 - 1:
        warnings.append(f"'seed' {seed} exceeds 2**31-1; numpy/Python RNGs may reject it")


def _check_qwk_list(payload: Mapping[str, Any], errors: list[str], warnings: list[str],
                    *, labels: Sequence[int]) -> None:
    """Per-fold QWK checks.

    ``fold_qwk``/``fold_n`` accept the frozen pipeline's dict form (fold id ->
    value, as returned by metrics_qwk.evaluate_out_of_fold) as well as lists; a
    mapping is ordered by the sorted-fold-key convention mirrored from
    metrics_qwk._sorted_fold_keys, and failures name the offending fold key.
    The fold count is not gated to the frozen split: the frozen split has 5
    folds, but any count from 1 to MAX_FOLDS is valid here (ablation records
    run more), with structure gated by MAX_FOLDS and the n_folds-vs-entries
    consistency check; the optional split_sha256 key is the provenance hook
    for pairing a record with a specific frozen split.
    The 0.15 pooled-OOF-vs-mean-fold gap threshold below is a heuristic, not a
    derived bound.
    """
    if "fold_qwk" not in payload:
        return
    raw = payload["fold_qwk"]
    if isinstance(raw, Mapping):
        if not raw:
            errors.append("'fold_qwk' must be a non-empty list or mapping of per-fold "
                          f"QWK values, got {raw!r}")
            return
        keys, values = _fold_mapping_items(raw)
    elif isinstance(raw, (list, tuple)) and raw:
        keys, values = list(range(len(raw))), list(raw)
    else:
        errors.append("'fold_qwk' must be a non-empty list or mapping of per-fold "
                      f"QWK values, got {raw!r}")
        return
    if len(values) > MAX_FOLDS:
        errors.append(f"'fold_qwk' has {len(values)} entries; expected at most {MAX_FOLDS}")
    for key, value in zip(keys, values, strict=True):
        if not is_number(value):
            errors.append(f"fold_qwk[{key!r}] must be a finite number, got {value!r}")
        elif not -1.0 <= float(value) <= 1.0:
            errors.append(f"fold_qwk[{key!r}] = {value!r} is outside QWK's range [-1, 1]")
    good = [v for v in values if is_number(v) and -1.0 <= float(v) <= 1.0]
    if len(good) == len(values) and len(set(good)) == 1 and len(good) > 1:
        warnings.append(f"fold_qwk is identical in every fold ({good[0]!r}); "
                        "suspicious for real cross-validation")

    n_folds = payload.get("n_folds")
    if "n_folds" not in payload:
        warnings.append("'n_folds' missing; record the fold count alongside fold_qwk")
    elif _is_int(n_folds) and n_folds != len(values):
        # Type errors for n_folds itself are reported once, by _check_optional.
        errors.append(f"n_folds = {n_folds} but 'fold_qwk' has {len(values)} entries")

    fold_n = payload.get("fold_n")
    if isinstance(fold_n, Mapping):
        if not fold_n:
            errors.append(f"'fold_n' must be a non-empty list or mapping of ints, "
                          f"got {fold_n!r}")
        else:
            n_keys, n_values = _fold_mapping_items(fold_n)
            if isinstance(raw, Mapping) and n_keys != keys:
                errors.append(f"'fold_n' fold keys {n_keys} do not match 'fold_qwk' "
                              f"fold keys {keys}")
            for key, value in zip(n_keys, n_values, strict=True):
                if not _is_int(value) or value <= 0:
                    errors.append(f"fold_n[{key!r}] must be a positive int, got {value!r}")
    elif fold_n is not None:
        if isinstance(fold_n, (list, tuple)):
            if len(fold_n) != len(values):
                errors.append(f"'fold_n' has {len(fold_n)} entries but 'fold_qwk' has "
                              f"{len(values)}")
            for i, value in enumerate(fold_n):
                if not _is_int(value) or value <= 0:
                    errors.append(f"fold_n[{i}] must be a positive int, got {value!r}")
        else:
            errors.append(f"'fold_n' must be a list or mapping of ints, got {fold_n!r}")

    if ((isinstance(fold_n, Mapping) and fold_n)
            or (isinstance(fold_n, (list, tuple)) and fold_n)) \
            and isinstance(raw, Mapping) != isinstance(fold_n, Mapping):
        # Exactly one of the two is dict-shaped: a positional list next to a
        # keyed mapping leaves the fold correspondence an unestablished guess.
        warnings.append("'fold_qwk' and 'fold_n' arrive in different shapes (one a "
                        "fold-id-keyed mapping, the other a positional list); the "
                        "correspondence between a positional list and a keyed "
                        "mapping is unverifiable (record both in the same shape)")

    if labels and len(good) == len(values):
        mean = sum(float(v) for v in good) / len(good)
        oof = payload.get("oof_qwk")
        if is_number(oof) and abs(float(oof) - mean) > 0.15:
            warnings.append(f"oof_qwk {float(oof):.4f} differs from the mean fold QWK "
                            f"{mean:.4f} by more than 0.15; pooled OOF and per-fold means "
                            "disagree (0.15 is a heuristic threshold, not a derived bound)")


def _check_oof(payload: Mapping[str, Any], errors: list[str]) -> None:
    if "oof_qwk" not in payload:
        return
    oof = payload["oof_qwk"]
    if not is_number(oof):
        errors.append(f"'oof_qwk' must be a finite number, got {oof!r}")
    elif not -1.0 <= float(oof) <= 1.0:
        errors.append(f"'oof_qwk' = {oof!r} is outside QWK's range [-1, 1]")


def _check_cutoffs(payload: Mapping[str, Any], errors: list[str], warnings: list[str],
                   *, labels: Sequence[int]) -> None:
    if "cutoffs" not in payload:
        return
    cutoffs = payload["cutoffs"]
    if not isinstance(cutoffs, (list, tuple)) or not cutoffs:
        errors.append(f"'cutoffs' must be a non-empty list of class decision boundaries, "
                      f"got {cutoffs!r}")
        return
    vals: list[float] = []
    fractional = False
    for i, value in enumerate(cutoffs):
        if not is_number(value):
            errors.append(f"cutoffs[{i}] must be a finite number, got {value!r}")
            continue
        if not float(value).is_integer():
            fractional = True
        vals.append(float(value))
    if len(vals) != len(cutoffs):
        return
    if any(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)):
        errors.append(f"'cutoffs' must be strictly increasing, got {cutoffs}")
    if labels:
        lo, hi = float(min(labels)), float(max(labels))
        outside = [c for c in cutoffs if not lo <= float(c) <= hi]
        if outside:
            errors.append(f"cutoffs {outside} fall outside the label span [{lo:g}, {hi:g}]")
        if len(cutoffs) != len(labels) - 1:
            warnings.append(f"'cutoffs' has {len(cutoffs)} boundaries; {len(labels) - 1} are "
                            f"needed to order the {len(labels)} labels {list(labels)}")
        if fractional:
            warnings.append("cutoffs are fractional (midpoint-threshold style); fine if that "
                            "is the chosen mapping, but state it in 'notes'")


def _check_notes(payload: Mapping[str, Any], errors: list[str], warnings: list[str]) -> None:
    if "notes" not in payload:
        return
    notes = payload["notes"]
    if not isinstance(notes, str):
        errors.append(f"'notes' must be a string, got {type(notes).__name__}")
        return
    if not notes.strip():
        warnings.append("'notes' is empty; say what this run changed, or the provenance "
                        "record cannot explain its own score")
    if len(notes) > MAX_NOTES_CHARS:
        warnings.append(f"'notes' is {len(notes)} chars; keep it under {MAX_NOTES_CHARS} "
                        "and put detail in the report")


def _check_timestamp(payload: Mapping[str, Any], errors: list[str],
                     warnings: list[str]) -> None:
    if "timestamp_utc" not in payload:
        return
    stamp = payload["timestamp_utc"]
    if not isinstance(stamp, str) or not stamp.strip():
        errors.append("'timestamp_utc' must be a non-empty ISO-8601 string")
        return
    text = stamp.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        errors.append(f"'timestamp_utc' {stamp!r} is not ISO-8601 "
                      f"(expected e.g. {utc_now_iso()!r})")
        return
    if parsed.tzinfo is None:
        errors.append(f"'timestamp_utc' {stamp!r} has no UTC offset; write an explicit "
                      "+00:00/Z timestamp")
    elif parsed.utcoffset() != timedelta(0):
        errors.append(f"'timestamp_utc' {stamp!r} is not UTC (offset "
                      f"{parsed.utcoffset()}); use Z or +00:00")
    if parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0) \
            and parsed > datetime.now(timezone.utc):
        warnings.append(f"'timestamp_utc' {stamp!r} is in the future")


def _check_optional(payload: Mapping[str, Any], errors: list[str],
                    warnings: list[str]) -> None:
    known = set(REQUIRED_KEYS) | set(OPTIONAL_KEYS)
    for key in payload:
        if key not in known:
            warnings.append(f"unknown key {key!r}; allowed optional keys: "
                            f"{', '.join(sorted(OPTIONAL_KEYS))}")
    for key, expected in OPTIONAL_KEYS.items():
        if key not in payload or payload[key] is None:
            continue
        value = payload[key]
        if key in _INT_OPTIONAL_KEYS:
            # numbers.Integral so np.int64(7) passes; bool is not an integer.
            if not _is_int(value):
                errors.append(f"'{key}' must be an integer, got "
                              f"{type(value).__name__} {value!r}")
        elif key == "runtime_seconds":
            # Finite real, bool excluded: NaN/inf is not a runtime.
            if not is_number(value):
                errors.append(f"'{key}' must be a finite number, got {value!r}")
        elif not isinstance(value, expected):
            errors.append(f"'{key}' must be {expected}, got {type(value).__name__}")
    ci = payload.get("bootstrap_ci95")
    if isinstance(ci, (list, tuple)):
        if len(ci) != 2 or not all(is_number(v) for v in ci):
            errors.append(f"'bootstrap_ci95' must be [lo, hi] finite numbers, got {ci!r}")
        elif float(ci[0]) > float(ci[1]):
            errors.append(f"'bootstrap_ci95' is inverted: {ci!r}")
    fold_ids = payload.get("fold_ids")
    raw_fold_qwk = payload.get("fold_qwk")
    if isinstance(fold_ids, (list, tuple)) \
            and isinstance(raw_fold_qwk, (list, tuple, Mapping)) and raw_fold_qwk:
        # Provenance cross-check: fold_ids must describe exactly this record's
        # folds, so a stale list left over from an earlier fold count fails
        # here instead of silently mislabeling the folds.
        if isinstance(raw_fold_qwk, Mapping):
            fold_keys = _sorted_fold_keys(list(raw_fold_qwk.keys()))
            try:
                matches = set(fold_ids) == set(fold_keys)
            except TypeError:  # unhashable fold_ids entries cannot match keys
                matches = False
            if not matches:
                errors.append(f"'fold_ids' {fold_ids} does not match 'fold_qwk' "
                              f"fold keys {fold_keys}")
        elif len(fold_ids) != len(raw_fold_qwk):
            errors.append(f"'fold_ids' has {len(fold_ids)} entries but 'fold_qwk' "
                          f"has {len(raw_fold_qwk)}; fold_ids must describe exactly "
                          "this record's folds")
    split_sha = payload.get("split_sha256")
    if isinstance(split_sha, str) and not re.fullmatch(r"[0-9a-f]{64}", split_sha):
        errors.append(f"'split_sha256' must be 64 lowercase hex chars, got {split_sha!r}")
    family = payload.get("model_family")
    if isinstance(family, str) and family.strip() and not MODEL_FAMILY_PATTERN.match(family):
        warnings.append(f"'model_family' {family!r} contains unusual characters")


# --------------------------------------------------------------------------------------
# JSON parsing helpers (one parse feeds validation and load_metrics)
# --------------------------------------------------------------------------------------

class _DuplicateKey(ValueError):
    """Raised by the JSON object_pairs_hook when a key appears twice."""

    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """object_pairs_hook: reject duplicate keys instead of silently last-wins."""
    seen: set[str] = set()
    for key, _value in pairs:
        if key in seen:
            raise _DuplicateKey(key)
        seen.add(key)
    return dict(pairs)


def _read_json_metrics(path: Path) -> tuple[Any, str | None]:
    """Parse metrics.json exactly once. Returns (payload, None) or (None, error)."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"{path} is not readable UTF-8 JSON: {exc}"
    try:
        return json.loads(text, object_pairs_hook=_no_duplicate_keys), None
    except _DuplicateKey as exc:
        return None, f"{path}: duplicate JSON key {exc.key!r} in metrics.json"
    except json.JSONDecodeError as exc:
        return None, f"{path} is not valid JSON: {exc}"


def _resolve_metrics_path(metrics_path: Path | str) -> Path:
    """Tolerate being pointed at a run directory instead of the file itself."""
    path = Path(metrics_path)
    if path.name != METRICS_FILENAME:
        candidate = path / METRICS_FILENAME
        if candidate.is_file():
            path = candidate
    return path


# --------------------------------------------------------------------------------------
# Payload / file validation
# --------------------------------------------------------------------------------------

def validate_payload(payload: object, *, run_id: str | None = None,
                     dir_name: str | None = None, path: Path | str | None = None,
                     labels: Sequence[int] = DEFAULT_LABELS) -> ValidationResult:
    """Validate a metrics dict. Returns errors (blocking) and warnings (advisory).

    The label span used by the cutoff checks comes from the payload's own
    ``labels`` when it declares a non-empty list of integers, and from *labels*
    (DEFAULT_LABELS by default) otherwise.
    """
    target = Path(path) if path is not None else Path("<in-memory payload>")
    if not isinstance(payload, dict):
        return ValidationResult(path=target, run_id=run_id,
                                errors=[f"metrics.json must be a JSON object, got "
                                        f"{type(payload).__name__}"])

    errors: list[str] = []
    warnings: list[str] = []
    for key in REQUIRED_KEYS:
        if key not in payload:
            errors.append(f"missing required key {key!r}")

    declared = payload.get("labels")
    if isinstance(declared, (list, tuple)) and declared and all(_is_int(v) for v in declared):
        labels = [int(v) for v in declared]

    _check_run_id(payload, errors, warnings, expected_run_id=run_id, dir_name=dir_name)
    if "model_family" in payload:
        family = payload["model_family"]
        if not isinstance(family, str) or not family.strip():
            errors.append("'model_family' must be a non-empty string")
    _check_seed(payload, errors, warnings)
    _check_qwk_list(payload, errors, warnings, labels=labels)
    _check_oof(payload, errors)
    _check_cutoffs(payload, errors, warnings, labels=labels)
    _check_notes(payload, errors, warnings)
    _check_timestamp(payload, errors, warnings)
    _check_optional(payload, errors, warnings)

    checked_id = payload.get("run_id")
    return ValidationResult(path=target,
                            run_id=checked_id if isinstance(checked_id, str) else run_id,
                            errors=errors, warnings=warnings)


def validate_metrics(metrics_path: Path | str, *,
                     labels: Sequence[int] = DEFAULT_LABELS) -> ValidationResult:
    """Read and validate one ``runs/<run_id>/metrics.json``."""
    path = _resolve_metrics_path(metrics_path)
    if not path.is_file():
        return ValidationResult(path=path, errors=[f"missing metrics file: {path}"])
    payload, err = _read_json_metrics(path)
    if err is not None:
        return ValidationResult(path=path, errors=[err])
    dir_name = path.parent.name
    return validate_payload(payload, dir_name=dir_name, path=path, labels=labels)


def validate_run_dir(run_dir: Path | str, *, labels: Sequence[int] = DEFAULT_LABELS,
                     strict: bool = False) -> ValidationResult:
    """Validate a run directory: its metrics.json plus the runs/<run_id>/ layout.

    A run directory without a metrics.json is one failing condition with exactly
    one error line: the report cannot quote any number from it (AGENTS.md).
    """
    run_path = Path(run_dir)
    metrics = run_path / METRICS_FILENAME
    if not run_path.is_dir():
        res = ValidationResult(path=metrics, errors=[f"not a directory: {run_path}"])
    else:
        if not metrics.is_file():
            res = ValidationResult(path=metrics, errors=[
                f"{run_path.name}/ has no {METRICS_FILENAME}; the report cannot quote "
                "any number from it (AGENTS.md)"])
        else:
            res = validate_metrics(metrics, labels=labels)
        for stray in sorted(run_path.glob("metrics*.json")):
            if stray.name != METRICS_FILENAME:
                res.warnings.append(f"unexpected extra file {stray}; keep exactly one "
                                    f"{METRICS_FILENAME} per run")
    if strict:
        _strict_fail(res)
    return res


def validate_all(runs_dir: Path | str = RUNS_DIR, *,
                 labels: Sequence[int] = DEFAULT_LABELS) -> list[ValidationResult]:
    """Validate every ``runs/*/metrics.json`` under *runs_dir*.

    A missing or non-directory root yields no results instead of raising; the
    CLI turns that into its setup-error exit code.
    """
    root = Path(runs_dir)
    results: list[ValidationResult] = []
    if not root.is_dir():
        return results
    for metrics in sorted(root.glob(f"*/{METRICS_FILENAME}")):
        results.append(validate_metrics(metrics, labels=labels))
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (run / METRICS_FILENAME).is_file():
            results.append(validate_run_dir(run, labels=labels))
    return results


def load_metrics(metrics_path: Path | str, *,
                 labels: Sequence[int] = DEFAULT_LABELS) -> dict:
    """Load metrics.json and raise ValueError listing every schema violation.

    The file is parsed exactly once: the returned payload is the validated one.
    """
    path = _resolve_metrics_path(metrics_path)
    if not path.is_file():
        raise ValueError(f"missing metrics file: {path}")
    payload, err = _read_json_metrics(path)
    if err is not None:
        raise ValueError(err)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a JSON object")
    res = validate_payload(payload, dir_name=path.parent.name, path=path, labels=labels)
    if not res.ok:
        raise ValueError("invalid metrics.json: " + "; ".join(res.errors))
    return payload


def _json_default(value: Any) -> Any:
    """json.dumps default=: coerce NumPy scalars (numbers.Integral -> int,
    numbers.Real -> float) so write and validate accept them symmetrically.
    bool is a real but must stay a JSON bool, and anything that is not a real
    number (e.g. Decimal) still raises TypeError for the caller to report."""
    if isinstance(value, bool):
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _first_non_serializable(value: Any, trail: str = "<payload>") -> str | None:
    """Key path of the first value json.dumps (with _json_default) cannot
    serialize, for error text: the same coercion rule write_metrics applies."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            found = _first_non_serializable(item, f"{trail}[{key!r}]")
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _first_non_serializable(item, f"{trail}[{index}]")
            if found is not None:
                return found
    else:
        try:
            json.dumps(value, default=_json_default)
        except TypeError:
            return trail
    return None


def write_metrics(metrics: Mapping[str, Any], *, run_dir: Path | str | None = None,
                  path: Path | str | None = None, fill_timestamp: bool = True,
                  overwrite: bool = False, indent: int = 2,
                  labels: Sequence[int] = DEFAULT_LABELS) -> dict:
    """Validate then write ``runs/<run_id>/metrics.json``. Raises on invalid input.

    Fills in ``timestamp_utc`` when absent; accepts the frozen pipeline's
    dict-shaped ``fold_qwk``/``fold_n`` by normalizing them to lists ordered by
    sorted fold key; refreshes ``fold_ids`` from the ``fold_qwk`` mapping's
    sorted keys when ``fold_qwk`` arrives dict-form (never auto-derived from a
    lone dict ``fold_n``, whose positional correspondence to a caller-ordered
    list is unverifiable), and keeps an explicit caller-supplied ``fold_ids``
    otherwise; coerces NumPy scalars to plain int/float on serialization
    (values JSON still cannot represent, e.g. ``Decimal``, refuse the write);
    and refuses to overwrite an existing metrics file unless *overwrite* is
    set: silently replacing a scored run's provenance is exactly what this file
    exists to prevent.
    """
    payload = dict(metrics)
    if fill_timestamp and not payload.get("timestamp_utc"):
        payload["timestamp_utc"] = utc_now_iso()

    # Dict-form fold data (metrics_qwk.evaluate_out_of_fold): normalize to
    # sorted-order lists. When the two mappings disagree on fold keys, leave
    # them untouched so validate_payload reports the mismatch instead of
    # masking it. Fold identity comes from the fold_qwk mapping's sorted keys
    # only -- never from a lone dict fold_n, which would assert a positional
    # correspondence with a caller-ordered fold_qwk list that nobody
    # established. The mapping keys are authoritative, so fold_ids is
    # refreshed even when a stale value is already present; a list-shaped
    # fold_qwk keeps the caller's explicit fold_ids (validation cross-checks
    # it against fold_qwk).
    fold_mappings = {key: payload[key] for key in ("fold_qwk", "fold_n")
                     if isinstance(payload.get(key), Mapping)}
    consistent = (len(fold_mappings) != 2
                  or _sorted_fold_keys(list(fold_mappings["fold_qwk"]))
                  == _sorted_fold_keys(list(fold_mappings["fold_n"])))
    if consistent:
        for key, mapping in fold_mappings.items():
            fold_keys, fold_values = _fold_mapping_items(mapping)
            payload[key] = fold_values
            if key == "fold_qwk":
                payload["fold_ids"] = fold_keys

    run_id = payload.get("run_id")
    if path is not None:
        dest = Path(path)
        if dest.name != METRICS_FILENAME:
            dest = dest / METRICS_FILENAME
    elif run_dir is not None:
        dest = Path(run_dir) / METRICS_FILENAME
    else:
        if not isinstance(run_id, str):
            raise ValueError("metrics['run_id'] must be a string to derive "
                             "runs/<run_id>/metrics.json")
        dest = metrics_path_for(run_id)

    dir_name = dest.parent.name if dest.parent.name != METRICS_FILENAME else None
    res = validate_payload(payload, dir_name=dir_name, path=dest, labels=labels)
    if not res.ok:
        raise ValueError(f"refusing to write {dest}: " + "; ".join(res.errors))
    if dest.exists() and not overwrite:
        raise ValueError(f"{dest} already exists; pass overwrite=True to replace a scored "
                         "run's provenance record deliberately")

    # Serialize before touching the filesystem so a non-serializable value
    # (e.g. Decimal) never leaves a half-written metrics file behind. NumPy
    # scalars are coerced by _json_default, mirroring the numeric acceptance
    # rules validate_payload applies.
    try:
        text = json.dumps(payload, indent=indent, ensure_ascii=False,
                          sort_keys=False, default=_json_default) + "\n"
    except TypeError as exc:
        bad = _first_non_serializable(payload)
        raise ValueError(
            f"refusing to write {dest}: metrics contain a value JSON cannot "
            f"serialize{f' at {bad}' if bad else ''} ({exc}); only int/float "
            "values (Python or NumPy scalars) can be written") from exc

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return payload


def summarize_runs(runs_dir: Path | str = RUNS_DIR) -> list[dict[str, Any]]:
    """Rows for the report table, read straight from runs/*/metrics.json.

    Invalid runs are skipped with one stderr line naming the run and its first
    error, so no run disappears silently from the comparison table. Each file
    is parsed exactly once and the row is built from that same payload.
    """
    root = Path(runs_dir)
    rows: list[dict[str, Any]] = []
    if not root.is_dir():
        return rows
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics = run / METRICS_FILENAME
        if not metrics.is_file():
            print(f"warning  skipping {run}: no {METRICS_FILENAME}; the report cannot "
                  "quote any number from it (AGENTS.md)", file=sys.stderr)
            continue
        payload, err = _read_json_metrics(metrics)
        if err is not None:
            print(f"warning  skipping {run}: {err}", file=sys.stderr)
            continue
        res = validate_payload(payload, dir_name=run.name, path=metrics)
        if not res.ok:
            print(f"warning  skipping {run}: {res.errors[0]}", file=sys.stderr)
            continue
        fold = _fold_values(payload.get("fold_qwk"))
        rows.append({
            "run_id": payload["run_id"],
            "model_family": payload["model_family"],
            "seed": payload["seed"],
            "oof_qwk": payload["oof_qwk"],
            "fold_qwk_mean": (sum(float(v) for v in fold) / len(fold)) if fold else None,
            "fold_qwk_min": min((float(v) for v in fold), default=None),
            "fold_qwk_max": max((float(v) for v in fold), default=None),
            "cutoffs": payload["cutoffs"],
            "timestamp_utc": payload["timestamp_utc"],
            "notes": payload["notes"],
        })
    return sorted(rows, key=lambda r: float(r["oof_qwk"]), reverse=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate runs/<run_id>/metrics.json against src/run_schema.py")
    parser.add_argument("paths", nargs="*",
                        help="run directories, runs/ roots, or metrics.json files "
                             "(default: all of runs/); positional paths take "
                             "precedence over --runs-dir")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR),
                        help="runs/ root to scan when no positional path is given")
    parser.add_argument("--strict", action="store_true",
                        help="treat warnings as failures (every invocation shape)")
    args = parser.parse_args(argv)

    results: list[ValidationResult] = []
    if args.paths:
        for raw in args.paths:
            path = Path(raw)
            if not path.exists():
                print(f"SETUP ERROR  path does not exist: {path}", file=sys.stderr)
                return 2
            if path.is_dir() and not (path / METRICS_FILENAME).is_file() \
                    and any(path.glob(f"*/{METRICS_FILENAME}")):
                # A runs/ root was passed rather than a single run directory.
                results.extend(validate_all(path))
            elif path.is_dir():
                results.append(validate_run_dir(path))
            else:
                results.append(validate_metrics(path))
    else:
        runs_dir = Path(args.runs_dir)
        if not runs_dir.is_dir():
            print(f"SETUP ERROR  runs directory missing: {runs_dir} "
                  "(create runs/<run_id>/ and write metrics.json there)", file=sys.stderr)
            return 2
        results = validate_all(runs_dir)
        if not results:
            print(f"SETUP ERROR  no */{METRICS_FILENAME} under {runs_dir} yet",
                  file=sys.stderr)
            return 2

    # The single strict-promotion step: warnings fail otherwise-clean records in
    # every invocation shape (bare, --runs-dir, positional root/dir/file).
    if args.strict:
        for res in results:
            _strict_fail(res)

    for res in results:
        print(res.describe())
    failed = [r for r in results if not r.ok]
    n_warn = sum(len(r.warnings) for r in results)
    print(f"\n{len(results) - len(failed)}/{len(results)} metrics.json valid, "
          f"{n_warn} warning(s)")
    if failed:
        print("FAIL: fix the schema violations above before writing report numbers",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
