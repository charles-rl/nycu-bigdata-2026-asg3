"""Schema, validator, and writer for ``runs/<run_id>/metrics.json``.

Every scored run must leave a machine-readable provenance record, because the
report may only quote numbers that are read back out of ``runs/*/metrics.json``
(AGENTS.md). This module is the single definition of that record: it knows the
required keys, what a sane value looks like, and how to write the file without
losing an earlier run.

Required keys (missing or badly typed -> invalid):

    run_id          str   non-empty, no path separators, must equal its directory name
    model_family    str   non-empty, e.g. "regression", "transformer", "ensemble"
    seed            int   non-negative; the run's RNG seed
    fold_qwk        list  1..10 finite floats in [-1, 1]; one per validation fold
    oof_qwk         float finite float in [-1, 1]; QWK over all out-of-fold preds
    cutoffs         list  strictly increasing finite numbers (label boundaries or
                          midpoints), inside the label span
    notes           str   human note; empty is allowed but warned about
    timestamp_utc   str   ISO-8601 with an explicit UTC offset

Optional keys (type-checked when present): ``labels``, ``n_folds``, ``fold_n``,
``n_train``, ``n_val``, ``features``, ``params``, ``dataset``, ``git_commit``,
``runtime_seconds``, ``bootstrap_ci95``, ``validation_passed``,
``split_sha256``. Anything else is accepted with a warning, so a run can record
whatever it needs without breaking the gate.

Usage -- from a training script::

    from run_schema import write_metrics
    payload = write_metrics(
        {"run_id": "gbm_seed42", "model_family": "gbm", "seed": 42,
         "fold_qwk": [...], "oof_qwk": 0.61, "cutoffs": [4, 5, 6, 7],
         "notes": "HistGradientBoosting, 12 features"},
    )   # -> runs/gbm_seed42/metrics.json, validated before the write

Usage -- from the command line::

    python src/run_schema.py                     # validate every runs/*/metrics.json
    python src/run_schema.py runs/gbm_seed42     # validate specific run dirs / files
    python src/run_schema.py --strict            # treat warnings as failures

Exit codes: 0 all valid, 1 at least one metrics.json invalid, 2 setup error
(no runs to validate / path missing).
"""

from __future__ import annotations

import argparse
import json
import math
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
    "labels": (list,),
    "n_folds": (int,),
    "fold_n": (list,),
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
}

DEFAULT_LABELS: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
MAX_FOLDS = 20
MAX_NOTES_CHARS = 4000


def utc_now_iso() -> str:
    """ISO-8601 UTC timestamp with an explicit +00:00 offset, second resolution."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_number(value: object) -> TypeGuard[float]:
    """True for a real (non-bool) int/float, NaN and inf excluded."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def is_integer(value: object) -> bool:
    """True for ints, and for floats that carry no fractional part."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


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
    if isinstance(seed, bool) or not isinstance(seed, int):
        errors.append(f"'seed' must be an integer, got {type(seed).__name__} {seed!r}")
        return
    if seed < 0:
        errors.append(f"'seed' must be >= 0, got {seed}")
    if seed > 2**31 - 1:
        warnings.append(f"'seed' {seed} exceeds 2**31-1; numpy/Python RNGs may reject it")


def _check_qwk_list(payload: Mapping[str, Any], errors: list[str], warnings: list[str],
                    *, labels: Sequence[int], n_folds_key: str = "n_folds") -> None:
    if "fold_qwk" not in payload:
        return
    fold_qwk = payload["fold_qwk"]
    if not isinstance(fold_qwk, (list, tuple)) or not fold_qwk:
        errors.append(f"'fold_qwk' must be a non-empty list of per-fold QWK values, "
                      f"got {fold_qwk!r}")
        return
    if len(fold_qwk) > MAX_FOLDS:
        errors.append(f"'fold_qwk' has {len(fold_qwk)} entries; expected at most {MAX_FOLDS}")
    for i, value in enumerate(fold_qwk):
        if not is_number(value):
            errors.append(f"fold_qwk[{i}] must be a finite number, got {value!r}")
        elif not -1.0 <= float(value) <= 1.0:
            errors.append(f"fold_qwk[{i}] = {value!r} is outside QWK's range [-1, 1]")
    bad = [v for v in fold_qwk if is_number(v) and -1.0 <= float(v) <= 1.0]
    if len(bad) == len(fold_qwk) and len(set(bad)) == 1 and len(bad) > 1:
        warnings.append(f"fold_qwk is identical in every fold ({bad[0]!r}); "
                        "suspicious for real cross-validation")

    n_folds = payload.get(n_folds_key)
    if n_folds_key not in payload:
        warnings.append(f"'{n_folds_key}' missing; record the fold count alongside fold_qwk")
    elif isinstance(n_folds, int) and not isinstance(n_folds, bool) and n_folds != len(fold_qwk):
        errors.append(f"{n_folds_key} = {n_folds} but 'fold_qwk' has {len(fold_qwk)} entries")
    if len(fold_qwk) != 5:
        warnings.append(f"'fold_qwk' has {len(fold_qwk)} entries; the frozen split has 5 folds "
                        "(StratifiedKFold(n_splits=5))")

    fold_n = payload.get("fold_n")
    if isinstance(fold_n, (list, tuple)):
        if len(fold_n) != len(fold_qwk):
            errors.append(f"'fold_n' has {len(fold_n)} entries but 'fold_qwk' has "
                          f"{len(fold_qwk)}")
        for i, value in enumerate(fold_n):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                errors.append(f"fold_n[{i}] must be a positive int, got {value!r}")
    elif fold_n is not None:
        errors.append(f"'fold_n' must be a list of ints, got {fold_n!r}")

    if labels and len(bad) == len(fold_qwk):
        mean = sum(float(v) for v in bad) / len(bad)
        oof = payload.get("oof_qwk")
        if is_number(oof) and abs(float(oof) - mean) > 0.15:
            warnings.append(f"oof_qwk {float(oof):.4f} differs from the mean fold QWK "
                            f"{mean:.4f} by more than 0.15; pooled OOF and per-fold means "
                            "differ, but not that much")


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
        if expected is not None and not isinstance(value, expected):
            errors.append(f"'{key}' must be {expected}, got {type(value).__name__}")
    ci = payload.get("bootstrap_ci95")
    if isinstance(ci, (list, tuple)):
        if len(ci) != 2 or not all(is_number(v) for v in ci):
            errors.append(f"'bootstrap_ci95' must be [lo, hi] finite numbers, got {ci!r}")
        elif float(ci[0]) > float(ci[1]):
            errors.append(f"'bootstrap_ci95' is inverted: {ci!r}")
    split_sha = payload.get("split_sha256")
    if isinstance(split_sha, str) and not re.fullmatch(r"[0-9a-f]{64}", split_sha):
        errors.append(f"'split_sha256' must be 64 lowercase hex chars, got {split_sha!r}")
    family = payload.get("model_family")
    if isinstance(family, str) and family.strip() and not MODEL_FAMILY_PATTERN.match(family):
        warnings.append(f"'model_family' {family!r} contains unusual characters")


# --------------------------------------------------------------------------------------
# Payload / file validation
# --------------------------------------------------------------------------------------

def validate_payload(payload: object, *, run_id: str | None = None,
                     dir_name: str | None = None, path: Path | str | None = None,
                     labels: Sequence[int] = DEFAULT_LABELS) -> ValidationResult:
    """Validate a metrics dict. Returns errors (blocking) and warnings (advisory)."""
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


def validate_metrics(metrics_path: Path | str, *, labels: Sequence[int] = DEFAULT_LABELS,
                     require_exists: bool = True) -> ValidationResult:
    """Read and validate one ``runs/<run_id>/metrics.json``."""
    path = Path(metrics_path)
    if path.name != METRICS_FILENAME:
        # Tolerate being pointed at a run directory instead of the file itself.
        candidate = path / METRICS_FILENAME
        if candidate.is_file():
            path = candidate
    if not path.is_file():
        res = ValidationResult(path=path, errors=[f"missing metrics file: {path}"])
        return res if require_exists else res
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return ValidationResult(path=path,
                                errors=[f"{path} is not valid JSON: {exc}"])
    dir_name = path.parent.name
    return validate_payload(payload, dir_name=dir_name, path=path, labels=labels)


def validate_run_dir(run_dir: Path | str, *, labels: Sequence[int] = DEFAULT_LABELS,
                     strict: bool = False) -> ValidationResult:
    """Validate a run directory: its metrics.json plus the runs/<run_id>/ layout."""
    run_path = Path(run_dir)
    res = validate_metrics(run_path / METRICS_FILENAME, labels=labels)
    if not run_path.is_dir():
        res.errors.append(f"not a directory: {run_path}")
        return res
    if not (run_path / METRICS_FILENAME).is_file():
        res.warnings.append(f"{run_path.name}/ has no {METRICS_FILENAME}; the report cannot "
                            "quote any number from it (AGENTS.md)")
    for stray in sorted(run_path.glob("metrics*.json")):
        if stray.name != METRICS_FILENAME:
            res.warnings.append(f"unexpected extra file {stray}; keep exactly one "
                                f"{METRICS_FILENAME} per run")
    if strict and res.warnings and not res.errors:
        res.errors.append(f"{len(res.warnings)} warning(s) present and --strict is set")
    return res


def validate_all(runs_dir: Path | str = RUNS_DIR, *,
                 labels: Sequence[int] = DEFAULT_LABELS) -> list[ValidationResult]:
    """Validate every ``runs/*/metrics.json`` under *runs_dir*."""
    root = Path(runs_dir)
    results: list[ValidationResult] = []
    for metrics in sorted(root.glob(f"*/{METRICS_FILENAME}")):
        results.append(validate_metrics(metrics, labels=labels))
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (run / METRICS_FILENAME).is_file():
            results.append(validate_run_dir(run, labels=labels))
    return results


def load_metrics(metrics_path: Path | str, *, labels: Sequence[int] = DEFAULT_LABELS) -> dict:
    """Load metrics.json and raise ValueError listing every schema violation."""
    res = validate_metrics(metrics_path, labels=labels)
    if not res.ok:
        raise ValueError("invalid metrics.json: " + "; ".join(res.errors))
    try:
        payload = json.loads(res.path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot re-read {res.path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{res.path} is not a JSON object")
    return payload


def write_metrics(metrics: Mapping[str, Any], *, run_dir: Path | str | None = None,
                  path: Path | str | None = None, fill_timestamp: bool = True,
                  overwrite: bool = False, indent: int = 2,
                  labels: Sequence[int] = DEFAULT_LABELS) -> dict:
    """Validate then write ``runs/<run_id>/metrics.json``. Raises on invalid input.

    Fills in ``timestamp_utc`` when absent, and refuses to overwrite an existing
    metrics file unless *overwrite* is set: silently replacing a scored run's
    provenance is exactly what this file exists to prevent.
    """
    payload = dict(metrics)
    if fill_timestamp and not payload.get("timestamp_utc"):
        payload["timestamp_utc"] = utc_now_iso()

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

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=indent, ensure_ascii=False,
                               sort_keys=False) + "\n", encoding="utf-8")
    return payload


def summarize_runs(runs_dir: Path | str = RUNS_DIR) -> list[dict[str, Any]]:
    """Rows for the report table, read straight from runs/*/metrics.json.

    Invalid runs are skipped, so a table built from this can only contain
    numbers that passed the schema gate.
    """
    rows: list[dict[str, Any]] = []
    for res in validate_all(runs_dir):
        if not res.ok:
            continue
        try:
            payload = json.loads(res.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning  skipping {res.path}: {exc}", file=sys.stderr)
            continue
        if not isinstance(payload, dict):
            print(f"warning  skipping {res.path}: not a JSON object", file=sys.stderr)
            continue
        fold = payload.get("fold_qwk") or []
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
                             "(default: all of runs/)")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--strict", action="store_true",
                        help="treat warnings as failures")
    args = parser.parse_args(argv)

    if args.paths:
        results = []
        for raw in args.paths:
            path = Path(raw)
            if path.is_dir() and not (path / METRICS_FILENAME).is_file() \
                    and any(path.glob(f"*/{METRICS_FILENAME}")):
                # A runs/ root was passed rather than a single run directory.
                results.extend(validate_all(path))
            elif path.is_dir():
                results.append(validate_run_dir(path, strict=args.strict))
            else:
                results.append(validate_metrics(path))
                if args.strict:
                    res = results[-1]
                    if res.warnings and not res.errors:
                        res.errors.append(f"{len(res.warnings)} warning(s) and --strict is set")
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
        for run in sorted(p for p in runs_dir.iterdir()
                          if p.is_dir() and not (p / METRICS_FILENAME).is_file()):
            print(f"warning  {run} has no {METRICS_FILENAME}")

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
