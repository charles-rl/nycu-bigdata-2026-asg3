#!/usr/bin/env python3
"""Submission gate: validate a candidate CSV before any Kaggle upload.

Reusable CLI gate that every future model/agent run must pass before
spending one of the limited daily Kaggle submissions. Read-only: this
script never writes to the submission, to ``./data``, anywhere else.

Usage (repo root, venv activated)::

    python validate_submission.py --submission <path> \
        --sample-sub ./data/sample_submission.csv --test ./data/test.csv

Checks (all failures are collected and printed; nothing is repaired):
    * submission/sample/test files exist and parse as CSV;
    * exact column names and order vs ``sample_submission.csv``;
    * non-empty rows and row-count agreement among all three files;
    * no all-NaN column and no NaN anywhere in the submission;
    * no duplicate ``id`` values;
    * exact ``id`` alignment (values and order) against both
      ``sample_submission.csv`` and ``test.csv``;
    * ``id`` and ``quality`` are finite integers in integer dtype
      (a float ``5.0`` quality fails: rewrite as int, matching
      ``sample_submission.csv`` dtypes);
    * optionally (``--allowed-labels`` / ``--train``), ``quality``
      values lie in the observed label set. Ranges are never
      hardcoded: ``--train`` reads the actual label set from the
      given train file at runtime.

Exit codes: 0 = PASS, 1 = validation FAIL, 2 = setup error
(missing/unreadable sample/test reference files or bad arguments).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent


@dataclass
class Result:
    ok: bool = True
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _log(res: Result, msg: str, *, failed: bool) -> None:
    if failed:
        res.failures.append(msg)
        res.ok = False
        print(f"FAIL  {msg}", file=sys.stderr)
    else:
        res.notes.append(msg)
        print(f"ok    {msg}")


def _read_csv(path: Path, res: Result, *, what: str) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path)
    except Exception as exc:
        _log(res, f"{what} is not a readable CSV: {path} ({exc})", failed=True)
        return None


def validate_submission(
    submission: Path,
    sample_sub: Path,
    test: Path,
    *,
    allowed_labels: set[int] | None = None,
) -> Result:
    """Validate ``submission`` against sample/test references. Read-only."""
    res = Result()
    submission, sample_sub, test = Path(submission), Path(sample_sub), Path(test)
    for path, what in ((sample_sub, "sample submission"), (test, "test")):
        if not path.is_file():
            print(f"SETUP ERROR  {what} not found: {path}", file=sys.stderr)
            res.ok = False
            res.failures.append(f"{what} not found: {path}")
            return res
    if not submission.is_file():
        _log(res, f"submission not found: {submission}", failed=True)
        return res

    sub = _read_csv(submission, res, what="submission")
    sample = _read_csv(sample_sub, res, what="sample submission")
    test_df = _read_csv(test, res, what="test")
    if sub is None or sample is None or test_df is None:
        return res

    # Exact columns vs sample_submission (the contract source of truth).
    if list(sub.columns) != list(sample.columns):
        _log(
            res,
            f"columns do not match sample_submission exactly\n"
            f"        expected {list(sample.columns)}\n"
            f"        actual   {list(sub.columns)}",
            failed=True,
        )
    else:
        _log(res, f"columns match sample_submission: {list(sub.columns)}", failed=False)

    for name, df in (("submission", sub), ("sample_submission", sample), ("test", test_df)):
        if len(df) == 0:
            _log(res, f"{name} has no rows", failed=True)
    if len(sub) == 0:
        _log(res, "submission is empty; remaining checks skipped", failed=True)
        return res
    _log(res, f"submission rows={len(sub)} sample rows={len(sample)} test rows={len(test_df)}",
         failed=False)
    if not (len(sub) == len(sample) == len(test_df)):
        _log(res, "row counts disagree among submission/sample_submission/test", failed=True)

    all_nan = [c for c in sub.columns if sub[c].isna().all()]
    if all_nan:
        _log(res, f"submission has all-NaN columns: {all_nan}", failed=True)
    else:
        _log(res, "no all-NaN columns in submission", failed=False)
    nan_cols = [c for c in sub.columns if sub[c].isna().any()]
    if nan_cols:
        _log(res, f"submission contains NaN values in columns: {nan_cols}", failed=True)

    for df_name, df in (("submission", sub), ("sample_submission", sample), ("test", test_df)):
        if "id" in df.columns and df["id"].duplicated().any():
            _log(res, f"{df_name} has duplicate id values", failed=True)

    if "id" in sub.columns and "id" in sample.columns and "id" in test_df.columns:
        for ref_name, ref in (("sample_submission", sample), ("test", test_df)):
            if sub["id"].tolist() == ref["id"].tolist():
                _log(res, f"id sequence exactly matches {ref_name} (values and order)",
                     failed=False)
            else:
                mismatch = next(
                    (i for i, (a, b) in enumerate(zip(sub["id"], ref["id"])) if a != b),
                    min(len(sub), len(ref)),
                )
                _log(
                    res,
                    f"id sequence does not exactly match {ref_name} "
                    f"(first mismatch at row {mismatch}); "
                    "submission ids must align with sample/test ids in order",
                    failed=True,
                )

    for col in ("id", "quality"):
        if col not in sub.columns:
            _log(res, f"submission is missing required column {col!r}", failed=True)
            continue
        series = sub[col]
        if series.dtype.kind not in "iu":
            _log(
                res,
                f"{col} must be integer dtype to match sample_submission "
                f"(got {series.dtype}); rewrite values as integers, not floats/strings",
                failed=True,
            )
            continue
        _log(res, f"{col} dtype {series.dtype} (integer, finite by construction)",
             failed=False)

    if "quality" in sub.columns and sub["quality"].dtype.kind in "iu":
        counts = sub["quality"].value_counts().sort_index().to_dict()
        _log(
            res,
            f"quality min={int(sub['quality'].min())} max={int(sub['quality'].max())} "
            f"value_counts={ {int(k): int(v) for k, v in counts.items()} }",
            failed=False,
        )
        if allowed_labels is not None:
            extra = sorted(set(int(v) for v in sub["quality"].unique().tolist()) - allowed_labels)
            if extra:
                _log(res, f"quality contains labels outside the allowed set: {extra}",
                     failed=True)
            else:
                _log(res, f"quality labels within allowed set {sorted(allowed_labels)}",
                     failed=False)
    return res


def _allowed_labels_from_train(train: Path, res: Result) -> set[int] | None:
    """Observed integer label set of a train file, read at runtime (no hardcoding)."""
    train_df = _read_csv(Path(train), res, what="train")
    if train_df is None or "quality" not in train_df.columns:
        _log(res, f"--train file has no quality column: {train}", failed=True)
        return None
    series = pd.to_numeric(train_df["quality"], errors="coerce")
    if series.isna().any() or not ((series == series.round()).all()):
        _log(res, f"--train quality is not finite integer-valued: {train}", failed=True)
        return None
    return {int(v) for v in series.unique().tolist()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a submission CSV before Kaggle upload.")
    ap.add_argument("--submission", type=Path, required=True, help="candidate submission CSV")
    ap.add_argument("--sample-sub", type=Path, default=REPO_ROOT / "data/sample_submission.csv",
                    help="sample submission CSV (default ./data/sample_submission.csv)")
    ap.add_argument("--test", type=Path, default=REPO_ROOT / "data/test.csv",
                    help="test CSV (default ./data/test.csv)")
    ap.add_argument("--allowed-labels", type=str, default=None,
                    help="optional comma-separated integer labels, e.g. '3,4,5,6,7,8'")
    ap.add_argument("--train", type=Path, default=None,
                    help="optional train CSV; allowed labels are read from its "
                         "quality column at runtime instead of being hardcoded")
    args = ap.parse_args(argv)

    print(f"submission gate: {args.submission}")
    print(f"sample: {args.sample_sub}   test: {args.test}\n")

    if args.allowed_labels is not None and args.train is not None:
        print("SETUP ERROR  pass only one of --allowed-labels / --train", file=sys.stderr)
        return 2
    allowed: set[int] | None = None
    res = Result()
    if args.train is not None:
        allowed = _allowed_labels_from_train(args.train, res)
        if allowed is None:
            return 2
    elif args.allowed_labels is not None:
        try:
            allowed = {int(tok) for tok in args.allowed_labels.split(",") if tok.strip()}
        except ValueError:
            print(f"SETUP ERROR  --allowed-labels must be comma-separated integers, "
                  f"got {args.allowed_labels!r}", file=sys.stderr)
            return 2
        if not allowed:
            print("SETUP ERROR  --allowed-labels is empty", file=sys.stderr)
            return 2

    result = validate_submission(args.submission, args.sample_sub, args.test,
                                 allowed_labels=allowed)
    # Preserve any --train setup failures already logged.
    result.failures = res.failures + result.failures
    result.ok = result.ok and res.ok

    print()
    if result.ok:
        print("PASS: submission satisfies the sample/test contract; safe to upload.")
        return 0
    print(f"FAIL: {len(result.failures)} problem(s). Do not upload; fix the submission.",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
