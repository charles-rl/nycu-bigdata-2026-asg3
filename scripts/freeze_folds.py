#!/usr/bin/env python3
"""Freeze the assignment CV split: generate ``splits/train_folds.csv`` ONCE.

The split is a fixed evaluation asset, not a tuning knob. It is produced by
exactly one recipe and, once frozen, is only ever *verified* — never
regenerated, reshuffled or resampled to make a model look better.

The recipe (single source of truth, in this file):

    StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y = train["quality"]   # integer labels, validated by the frozen
                               # metric module (metrics_qwk), never hand-rounded
        X = train["id"]        # X is never used to split; it only fixes row order

Output contract -- ``splits/train_folds.csv``, repo-root relative, row order
identical to ``data/train.csv`` so fold ids can never be joined positionally
against a different row order:

    id,quality,fold        # fold in {0..4}; every id appears exactly once

Freeze / tamper model (same layered pattern as ``scripts/verify_data.py``):

  * ``sha256(splits/train_folds.csv)`` is published to
    ``~/.asg3_manifests/frozen_split.sha256`` (``sha256sum -c`` format, so
    ``sha256sum -c ~/.asg3_manifests/frozen_split.sha256`` works from the repo
    root) plus ``frozen_split.geninfo`` provenance (n_splits / shuffle /
    random_state / library versions / fold sizes).
  * ``~/.asg3_manifests`` is ``0555`` with ``0444`` files, so the frozen hash
    cannot be edited in place to "approve" a changed split. Publishing therefore
    needs a deliberate unlock/rewrite/relock window, and only ever happens for a
    *first* freeze.
  * The new manifest entries are added to ``INDEX.sha256``, so the existing
    read-only preflight (``scripts/verify_data.py``) also detects tampering with
    the split manifest.
  * The split CSV itself is chmod ``0444``; the check fails if the write bit is
    re-added, and the hash check covers the same-UID directory-swap bypass.

Hard rules enforced here:

  * if the frozen manifest already exists and the on-disk split hashes
    differently, this script FAILS and rewrites nothing;
  * a split CSV that exists but was not produced by this exact recipe is refused
    (it is byte-compared against a freshly recomputed expected frame);
  * a missing split CSV next to an existing manifest is a failure (deleted
    asset), not a licence to silently regenerate a different one.

Exit codes: ``0`` pass, ``1`` integrity/contract failure, ``2`` setup error
(train CSV or manifest missing, manifest unreadable/malformed).

Usage (repo root, project venv activated)::

    python scripts/freeze_folds.py                 # freeze once, verify after
    python scripts/freeze_folds.py --check         # read-only verification only
    python scripts/freeze_folds.py --dry-run       # show what would be written
    sha256sum -c ~/.asg3_manifests/frozen_split.sha256

Import from a runner script (call before any CV loop)::

    sys.path.insert(0, "scripts")
    from freeze_folds import load_frozen_folds
    folds = load_frozen_folds()          # verifies hash + id alignment, then returns
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import platform
import stat
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent

TRAIN_CSV = REPO_ROOT / "data/train.csv"
SPLITS_DIR = REPO_ROOT / "splits"
FOLD_CSV = SPLITS_DIR / "train_folds.csv"
REL_FOLD_CSV = "splits/train_folds.csv"  # path as written in the manifest

MANIFEST_DIR = Path("~/.asg3_manifests").expanduser()
FROZEN_MANIFEST = MANIFEST_DIR / "frozen_split.sha256"
GENINFO = MANIFEST_DIR / "frozen_split.geninfo"
SIDECAR_INDEX = "INDEX.sha256"

# --- the frozen recipe: changing any of these changes the split -------------
N_SPLITS = 5
SHUFFLE = True
RANDOM_STATE = 42
FOLD_COLUMNS = ["id", "quality", "fold"]
CHUNK = 1 << 20  # 1 MiB streaming reads

__all__ = [
    "FOLD_COLUMNS",
    "FOLD_CSV",
    "FROZEN_MANIFEST",
    "N_SPLITS",
    "RANDOM_STATE",
    "SHUFFLE",
    "build_fold_frame",
    "load_frozen_folds",
    "sha256_of",
    "verify_frozen_split",
]


@dataclass
class Result:
    ok: bool = True
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    setup_error: bool = False


def _log(res: Result, msg: str, *, failed: bool) -> None:
    if failed:
        res.failures.append(msg)
        res.ok = False
        print(f"FAIL  {msg}", file=sys.stderr)
    else:
        res.notes.append(msg)
        print(f"ok    {msg}")


def _setup_fail(res: Result, msg: str) -> None:
    print(f"SETUP ERROR  {msg}", file=sys.stderr)
    res.setup_error = True
    res.ok = False
    res.failures.append(msg)


def sha256_of(path: Path) -> str:
    """Stream the file read-only ('rb'); never rewritten."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _load_sibling(name: str):
    """Import a module from ``src/`` or this script's directory, by path."""
    for directory in (SRC_DIR, SCRIPTS_DIR):
        path = directory / f"{name}.py"
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses in the module need this
        spec.loader.exec_module(module)
        return module
    raise ImportError(f"cannot locate {name}.py next to {__file__}")


def dataset_preflight(res: Result) -> bool:
    """Run the read-only ./data preflight before touching the dataset."""
    try:
        verify_data = _load_sibling("verify_data")
    except ImportError as exc:  # pragma: no cover - missing tooling
        _setup_fail(res, f"cannot import scripts/verify_data.py for preflight: {exc}")
        return False
    pre = verify_data.verify()
    if not pre.ok:
        _log(res, f"dataset preflight failed with {len(pre.failures)} problem(s); "
                  "refusing to read ./data or generate any split", failed=True)
        return False
    res.notes.extend(pre.notes)
    print("ok    dataset preflight passed (./data matches the locked manifest)")
    return True


def read_train(res: Result) -> pd.DataFrame | None:
    if not TRAIN_CSV.is_file():
        _setup_fail(res, f"train CSV not found: {TRAIN_CSV}")
        return None
    train = pd.read_csv(TRAIN_CSV)
    for col in ("id", "quality"):
        if col not in train.columns:
            _setup_fail(res, f"{TRAIN_CSV} is missing required column {col!r}")
            return None
    if train.empty:
        _setup_fail(res, f"{TRAIN_CSV} has no rows")
        return None
    if _any_true(train["id"].duplicated()):
        _log(res, f"{TRAIN_CSV} has duplicate id values; fold rows could not be "
                  "joined back unambiguously", failed=True)
        return None
    if _any_true(train["quality"].isna()):
        _log(res, f"{TRAIN_CSV} quality contains NaN; stratified splitting is "
                  "undefined", failed=True)
        return None
    return train


def _labels_of(train: pd.DataFrame) -> np.ndarray:
    """Integer label vector from train['quality'], via the frozen metric module."""
    metrics_qwk = _load_sibling("metrics_qwk")
    return metrics_qwk.validate_integer_labels(train["quality"], name="train['quality']")


def build_fold_frame(train: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen recipe and return ``id,quality,fold`` in train row order.

    Fold ids are written back to the *validation* row positions of each split, so
    every row gets exactly one fold and the row order stays that of ``train.csv``.
    """
    y = _labels_of(train)
    x = train["id"].to_numpy()
    fold = np.full(y.size, -1, dtype=np.int64)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=SHUFFLE, random_state=RANDOM_STATE)
    for k, (_, val_idx) in enumerate(skf.split(x, y)):
        if (fold[val_idx] != -1).any():
            raise RuntimeError(f"row assigned to more than one fold while building fold {k}")
        fold[val_idx] = k
    if (fold < 0).any():
        missing = int((fold < 0).sum())
        raise RuntimeError(f"{missing} row(s) never placed in a fold; split incomplete")

    quality = y.astype("int64")
    return pd.DataFrame({"id": train["id"].to_numpy(), "quality": quality, "fold": fold})


def _serialise(frame: pd.DataFrame) -> bytes:
    """Deterministic byte form of a frame (fixed column order, LF line endings)."""
    return frame[FOLD_COLUMNS].to_csv(index=False, lineterminator="\n").encode("utf-8")


def _check_frame(frame: pd.DataFrame, train: pd.DataFrame, res: Result) -> None:
    """Structural contract of the split frame against train.csv (id alignment)."""
    if list(frame.columns) != FOLD_COLUMNS:
        _log(res, f"fold CSV columns do not match the contract\n"
                  f"        expected {FOLD_COLUMNS}\n"
                  f"        actual   {list(frame.columns)}", failed=True)
        return
    if len(frame) != len(train):
        _log(res, f"fold CSV has {len(frame)} rows but train.csv has {len(train)}",
             failed=True)
        return
    if _any_true(frame[FOLD_COLUMNS].isna()):
        _log(res, "fold CSV contains NaN values", failed=True)
    if _any_true(frame["id"].duplicated()):
        _log(res, "fold CSV has duplicate id values", failed=True)

    # Exact id alignment (values AND order) against train.csv.
    if frame["id"].tolist() == train["id"].tolist():
        _log(res, f"id sequence exactly matches train.csv (values and order, "
                  f"{len(frame)} rows)", failed=False)
    else:
        first = next((i for i, (a, b) in enumerate(zip(frame["id"], train["id"],
                                                       strict=False))
                      if a != b), min(len(frame), len(train)))
        _log(res, f"id sequence does not match train.csv (first mismatch at row {first}); "
                  "fold rows must follow train.csv order exactly", failed=True)
        return

    if frame["quality"].tolist() != _labels_of(train).tolist():
        _log(res, "fold CSV quality column does not match train.csv quality "
                  "(stratification target changed)", failed=True)

    folds = sorted(_ints(frame["fold"].unique()))
    expected = list(range(N_SPLITS))
    if folds != expected:
        _log(res, f"fold ids must be exactly {expected}, got {folds}", failed=True)
        return
    sizes = frame["fold"].value_counts().sort_index()
    fold_ids, fold_sizes = _ints(sizes.index), _ints(sizes.to_numpy())
    if sum(fold_sizes) != len(frame):
        _log(res, "fold sizes do not sum to the row count", failed=True)
    _log(res, "fold sizes " + ", ".join(
        f"{k}={v}" for k, v in zip(fold_ids, fold_sizes, strict=True)), failed=False)

    counts = (frame.groupby("fold")["quality"].value_counts().unstack(fill_value=0)
              .sort_index(axis=0).sort_index(axis=1))
    class_ids = _ints(counts.columns)
    for fold_id, row in zip(fold_ids, counts.to_numpy().tolist(), strict=True):
        _log(res, f"fold {fold_id} class counts "
                  f"{dict(zip(class_ids, [int(v) for v in row], strict=True))}", failed=False)
    overall = frame["quality"].value_counts().sort_index()
    overall_ids, overall_vals = _ints(overall.index), _ints(overall.to_numpy())
    _log(res, "class counts " + ", ".join(
        f"{k}={v}" for k, v in zip(overall_ids, overall_vals, strict=True)), failed=False)


def build_expected_frame_resilient(train: pd.DataFrame, res: Result) -> pd.DataFrame | None:
    """Build the expected frame twice and require identical output (RNG stability)."""
    try:
        first = build_fold_frame(train)
        second = build_fold_frame(train)
    except Exception as exc:
        _log(res, f"split recipe failed: {exc}", failed=True)
        return None
    if not first.equals(second):
        _log(res, "the recipe produced different folds on a repeat run: the split is "
                  "not reproducible, so it cannot be frozen", failed=True)
        return None
    _log(res, "recipe reproduced identically on a second StratifiedKFold pass "
              f"(n_splits={N_SPLITS}, shuffle={SHUFFLE}, random_state={RANDOM_STATE})",
         failed=False)
    return first


def parse_frozen_manifest(manifest: Path, res: Result) -> dict[str, str]:
    """Parse ``sha256sum``-format lines: ``<hex>  <path>``."""
    try:
        raw = manifest.read_text(encoding="utf-8")
    except OSError as exc:
        _setup_fail(res, f"cannot read frozen split manifest {manifest}: {exc}")
        return {}
    entries: dict[str, str] = {}
    for lineno, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            _setup_fail(res, f"malformed line in {manifest}:{lineno}: {line!r}")
            return {}
        entries[parts[1].lstrip("*").removeprefix("./")] = parts[0]
    if not entries:
        _setup_fail(res, f"{manifest} lists no files")
    return entries


def check_split_lock(res: Result, *, allow_writable_split: bool,
                     split_path: Path = FOLD_CSV) -> None:
    mode = stat.filemode(split_path.stat().st_mode)
    writable = bool(split_path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    if not writable:
        _log(res, f"{split_path} mode {mode}: write bit cleared (frozen asset)", failed=False)
        return
    msg = (f"{split_path} is writable (mode {mode}): the frozen-asset lock has been "
           f"removed. Restore it with 'chmod a-w {split_path}'")
    if allow_writable_split:
        _log(res, msg + "  [--allow-writable-split given: treated as a warning]", failed=False)
    else:
        _log(res, msg, failed=True)


def check_splits_dir_contents(res: Result, *, splits_dir: Path = SPLITS_DIR,
                              frozen_file: Path = FOLD_CSV) -> None:
    """Anything in ``splits/`` other than the frozen file is an unregistered asset."""
    listed = {frozen_file.resolve()}
    on_disk = {p.resolve() for p in splits_dir.rglob("*")
               if p.is_file() or p.is_symlink()}
    for extra in sorted(on_disk - listed):
        _log(res, f"file in {splits_dir} not covered by the frozen split manifest: {extra}",
             failed=True)
    if not (on_disk - listed):
        _log(res, f"no unlisted files under {splits_dir}", failed=False)


def verify_frozen_split(
    *,
    split_path: Path = FOLD_CSV,
    manifest_path: Path = FROZEN_MANIFEST,
    train_path: Path = TRAIN_CSV,
    check_lock_state: bool = True,
    allow_writable_split: bool = False,
    run_preflight: bool = True,
) -> Result:
    """Read-only verification of the frozen split. Never writes anything.

    The core guard requested by the contract: the existing
    ``~/.asg3_manifests/frozen_split.sha256`` must match the split on disk, or the
    check FAILS. On failure nothing is regenerated or repaired.
    """
    res = Result()
    if run_preflight and not dataset_preflight(res):
        return res

    if not manifest_path.is_file():
        _setup_fail(res,
                    f"frozen split manifest not found: {manifest_path}\n"
                    f"        freeze the split first: python scripts/freeze_folds.py")
        return res
    if not train_path.is_file():
        _setup_fail(res, f"train CSV not found: {train_path}")
        return res

    entries = parse_frozen_manifest(manifest_path, res)
    if res.setup_error:
        return res

    if not split_path.exists():
        _log(res, f"frozen split file missing: {split_path} (the manifest freezes it, so a "
                  "deleted split is an integrity failure, not something to regenerate)",
             failed=True)
        return res
    if split_path.is_symlink():
        _log(res, f"{split_path} is a symlink; the split must be a real file", failed=True)
        return res
    if not split_path.is_file():
        _log(res, f"{split_path} is not a regular file", failed=True)
        return res

    expected = entries.get(REL_FOLD_CSV)
    actual = sha256_of(split_path)
    if expected is None:
        _log(res, f"{manifest_path} does not list {REL_FOLD_CSV}; entries "
                  f"{sorted(entries)}", failed=True)
    elif actual != expected:
        _log(res, f"SPLIT TAMPERED: {split_path} is {actual} but {manifest_path} "
                  f"expects {expected}.\n"
                  "        Never regenerate, reshuffle or hand-edit the split to make a "
                  "fold score look better; restore the frozen file.", failed=True)
    else:
        _log(res, f"{REL_FOLD_CSV}  {split_path.stat().st_size:,} bytes  {actual}",
             failed=False)

    if check_lock_state:
        check_split_lock(res, allow_writable_split=allow_writable_split,
                         split_path=split_path)
        check_splits_dir_contents(res)
        check_manifest_dir_lock(res, manifest_dir=manifest_path.parent)
        missing_index = index_status(manifest_path.parent)
        if missing_index:
            _log(res, f"{SIDECAR_INDEX} does not index {', '.join(missing_index)}: the "
                      "frozen split manifest has no tamper detection. Complete the "
                      "registration with 'python scripts/freeze_folds.py' (idempotent: it "
                      "registers the existing bytes and rewrites nothing else)", failed=True)
        else:
            _log(res, f"{manifest_path.parent / SIDECAR_INDEX} indexes the frozen split "
                      "manifest (tamper detection active)", failed=False)

    frame = pd.read_csv(split_path)
    train = read_train(res)
    if train is None:
        return res
    _check_frame(frame, train, res)
    return res


def load_frozen_folds(*, split_path: Path = FOLD_CSV,
                      manifest_path: Path = FROZEN_MANIFEST) -> pd.DataFrame:
    """Verify the frozen split, then return it. Raises RuntimeError if not clean."""
    res = verify_frozen_split(split_path=split_path, manifest_path=manifest_path)
    if res.setup_error:
        raise RuntimeError("frozen split setup error: " + "; ".join(res.failures))
    if not res.ok:
        raise RuntimeError("frozen split check failed: " + "; ".join(res.failures))
    return pd.read_csv(split_path)


def fold_column_aligned_to_train(folds: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    """Return the fold column index-aligned to ``train`` (explicit id join, no zip()).

    Joining on ``id`` rather than positionally means a reordered or partial split
    file fails loudly instead of silently scoring the wrong rows.
    """
    fold_by_id = dict(zip(_ints(folds["id"]), _ints(folds["fold"]), strict=True))
    train_ids = _ints(train["id"])
    missing = [i for i in train_ids if i not in fold_by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} train row(s) have no fold id "
                           f"(e.g. id {missing[0]}); the split is incomplete")
    if len(fold_by_id) != len(folds):
        raise RuntimeError("fold CSV has duplicate id values")
    return pd.Series([fold_by_id[i] for i in train_ids], dtype="int64", index=train.index)


# --- publishing the manifest (first freeze only) ---------------------------

def _index_lines(manifest_dir: Path) -> list[str]:
    path = manifest_dir / SIDECAR_INDEX
    if not path.is_file():
        return []
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _index_name(line: str) -> str:
    return line.split()[-1].lstrip("*").removeprefix("./")


@contextmanager
def manifest_write_window(manifest_dir: Path, touched: Sequence[Path] = ()) -> Iterator[None]:
    """Open a brief owner-only write window inside the 0555 manifest directory.

    Group/other write bits stay cleared the whole time, every pre-existing file in
    *touched* is unlocked only for the window, and all of them are re-locked to
    0444 plus the directory re-locked to its recorded mode on exit -- even on error.
    """
    manifest_dir = Path(manifest_dir)
    dir_mode = manifest_dir.stat().st_mode & 0o777
    os.chmod(manifest_dir, 0o700)
    try:
        for path in touched:
            if path.exists() and not (path.stat().st_mode & stat.S_IWUSR):
                os.chmod(path, 0o600)
        yield
    finally:
        for path in touched:
            if path.exists():
                os.chmod(path, 0o444)
        os.chmod(manifest_dir, dir_mode)


def index_status(manifest_dir: Path = MANIFEST_DIR) -> list[str]:
    """Frozen-split sidecars present on disk but missing from INDEX.sha256.

    An unindexed manifest has no tamper detection: verify_data.py only checks the
    files INDEX.sha256 lists.
    """
    manifest_dir = Path(manifest_dir)
    listed = {_index_name(ln) for ln in _index_lines(manifest_dir)}
    present = [n for n in (FROZEN_MANIFEST.name, GENINFO.name) if (manifest_dir / n).is_file()]
    return [n for n in present if n not in listed]


def ensure_index_entries(manifest_dir: Path = MANIFEST_DIR) -> None:
    """Register existing frozen_split sidecars in INDEX.sha256, bytes unchanged.

    Idempotent completion of an interrupted freeze: it never rewrites the
    sidecars, it only records the digests of what is already there.
    """
    manifest_dir = Path(manifest_dir)
    missing = index_status(manifest_dir)
    if not missing:
        return
    index_path = manifest_dir / SIDECAR_INDEX
    lines = _index_lines(manifest_dir) + [
        f"{sha256_of(manifest_dir / name)}  {name}" for name in missing]
    with manifest_write_window(manifest_dir, [index_path]):
        index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.chmod(index_path, 0o444)
    print(f"registered {', '.join(missing)} in {index_path} "
          "(existing file contents unchanged)")


def unlocked_manifest_files(manifest_dir: Path = MANIFEST_DIR) -> list[Path]:
    """Manifest sidecars that must be read-only (0444) but still carry a write bit."""
    manifest_dir = Path(manifest_dir)
    out: list[Path] = []
    for name in (FROZEN_MANIFEST.name, GENINFO.name, SIDECAR_INDEX):
        path = manifest_dir / name
        if path.is_file() and path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            out.append(path)
    return out


def heal_manifest_locks(manifest_dir: Path = MANIFEST_DIR) -> None:
    """Re-lock sidecars that lost their write-bit clearance and register missing ones.

    Idempotent completion of an interrupted freeze: it chmods and registers what is
    already there, and never rewrites the content of a manifest or the split.
    """
    manifest_dir = Path(manifest_dir)
    unlocked = unlocked_manifest_files(manifest_dir)
    for path in unlocked:
        os.chmod(path, 0o444)
    if unlocked:
        print("re-locked " + ", ".join(str(p) for p in unlocked) + " -> 0444")
    ensure_index_entries(manifest_dir)


def check_manifest_dir_lock(res: Result, *, manifest_dir: Path = MANIFEST_DIR) -> None:
    """The manifest directory must block directory writes; its sidecars must be 0444."""
    if not manifest_dir.is_dir():
        _log(res, f"missing manifest directory: {manifest_dir}", failed=True)
        return
    mode = manifest_dir.stat().st_mode
    if mode & (stat.S_IWGRP | stat.S_IWOTH):
        _log(res, f"{manifest_dir} mode {oct(mode & 0o777)}: group/other may create, "
                  "replace or delete manifests. Restore with "
                  "'chmod 555 ~/.asg3_manifests'", failed=True)
    else:
        _log(res, f"{manifest_dir} mode {oct(mode & 0o777)}: directory writes blocked", failed=False)
    for path in unlocked_manifest_files(manifest_dir):
        _log(res, f"{path} mode {oct(path.stat().st_mode & 0o777)}: write bit set on a "
                  "frozen manifest sidecar. Repair with 'python scripts/freeze_folds.py'",
             failed=True)


def publish_frozen_manifest(
    split_hash: str,
    geninfo_text: str,
    *,
    manifest_dir: Path = MANIFEST_DIR,
    dry_run: bool = False,
) -> None:
    """Write frozen_split.sha256 + provenance and index them in INDEX.sha256.

    ``~/.asg3_manifests`` is 0555 with 0444 files by design, so this opens a
    deliberate unlock/rewrite/relock window and always restores the lock, even on
    error. Existing INDEX entries are preserved verbatim.
    """
    manifest_dir = Path(manifest_dir)
    if not manifest_dir.is_dir():
        raise SystemExit(f"SETUP ERROR  manifest directory missing: {manifest_dir} "
                         "(see ~/.asg3_manifests/README.md)")
    manifest_path = manifest_dir / FROZEN_MANIFEST.name
    geninfo_path = manifest_dir / GENINFO.name
    index_path = manifest_dir / SIDECAR_INDEX

    new_index = [ln for ln in _index_lines(manifest_dir)
                 if _index_name(ln) not in (manifest_path.name, geninfo_path.name)]
    new_index += [f"{split_hash}  {manifest_path.name}",
                  f"{_digest_of_text(geninfo_text)}  {geninfo_path.name}"]
    manifest_text = f"{split_hash}  {REL_FOLD_CSV}\n"

    if dry_run:
        print("--- DRY RUN: would write (nothing written) ---")
        print(f"{manifest_path}:\n{manifest_text}-- {geninfo_path}:\n{geninfo_text}"
              f"-- {index_path}:\n" + "\n".join(new_index) + "\n")
        return

    with manifest_write_window(manifest_dir, [manifest_path, geninfo_path, index_path]):
        for path, text in ((manifest_path, manifest_text), (geninfo_path, geninfo_text),
                           (index_path, "\n".join(new_index) + "\n")):
            path.write_text(text, encoding="utf-8")
            os.chmod(path, 0o444)

    # Post-write integrity: the published hash must match the split on disk and the
    # index must cover the new manifests.
    if parse_frozen_manifest_quiet(manifest_path).get(REL_FOLD_CSV) != split_hash:
        raise SystemExit(f"POST-WRITE CHECK FAILED: {manifest_path} does not record "
                         f"{split_hash} for {REL_FOLD_CSV}")
    still_missing = index_status(manifest_dir)
    if still_missing:
        raise SystemExit(f"POST-WRITE CHECK FAILED: {SIDECAR_INDEX} still does not index "
                         f"{', '.join(still_missing)}")
    print(f"published {manifest_path} ({split_hash}  {REL_FOLD_CSV}) and indexed it in "
          f"{index_path}; directory mode restored to "
          f"{oct(manifest_dir.stat().st_mode & 0o777)}")


def parse_frozen_manifest_quiet(manifest: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split()[:2]
        entries[rel.lstrip("*").removeprefix("./")] = digest
    return entries


def _digest_of_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _any_true(values: object) -> bool:
    """Strict bool from a pandas reduction (Series.__bool__ raises on ambiguity)."""
    return bool(np.asarray(values).any())


def _ints(values: object) -> list[int]:
    """Values of an index/array/Series as plain Python ints."""
    return [int(v) for v in np.asarray(values).tolist()]


def utc_stamp() -> str:
    """Second-precision UTC stamp, e.g. 2026-12-19T09:40:00Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def geninfo_text_for(frame: pd.DataFrame, split_hash: str) -> str:
    sizes = frame["fold"].value_counts().sort_index()
    labels = sorted(int(v) for v in frame["quality"].unique().tolist())
    label_csv = ",".join(str(v) for v in labels)
    size_csv = ",".join(str(int(v)) for v in sizes.values)
    return (
        f"split_path={REL_FOLD_CSV}\n"
        f"sha256={split_hash}\n"
        f"recipe=StratifiedKFold(n_splits={N_SPLITS}, shuffle={SHUFFLE}, "
        f"random_state={RANDOM_STATE})\n"
        f"n_splits={N_SPLITS} shuffle={str(SHUFFLE).lower()} random_state={RANDOM_STATE}\n"
        f"stratify_on=train.quality labels={label_csv}\n"
        f"n_rows={len(frame)} fold_sizes={size_csv}\n"
        f"sklearn={sklearn.__version__} pandas={pd.__version__} numpy={np.__version__} "
        f"python={platform.python_version()}\n"
        f"frozen_utc={utc_stamp()}\n"
    )


# --- CLI -------------------------------------------------------------------

def freeze(*, dry_run: bool, publish: bool, allow_writable_split: bool) -> int:
    res = Result()
    if not dataset_preflight(res):
        return 2 if res.setup_error else 1

    train = read_train(res)
    if train is None or res.setup_error:
        return 2
    expected_frame = build_expected_frame_resilient(train, res)
    if expected_frame is None or not res.ok:
        return 1

    manifest_exists = FROZEN_MANIFEST.is_file()
    split_exists = FOLD_CSV.exists()
    print(f"\nfrozen manifest: {FROZEN_MANIFEST} ({'exists' if manifest_exists else 'absent'})")
    print(f"split file:      {FOLD_CSV} ({'exists' if split_exists else 'absent'})\n")

    if manifest_exists:
        # Already frozen: verify only. Never rewrite the split or its manifest. The one
        # allowed repair is completing an interrupted freeze's INDEX registration, and
        # only when the on-disk split already matches the recorded hash.
        if FOLD_CSV.is_file() and not FOLD_CSV.is_symlink():
            recorded = parse_frozen_manifest_quiet(FROZEN_MANIFEST).get(REL_FOLD_CSV)
            if recorded == sha256_of(FOLD_CSV):
                heal_manifest_locks(MANIFEST_DIR)
        res2 = verify_frozen_split(check_lock_state=True,
                                   allow_writable_split=allow_writable_split,
                                   run_preflight=False)
        print()
        return _report(res2, frozen=True)

    if split_exists:
        # Split present but not frozen: adopt only if it is byte-identical to what
        # the frozen recipe produces. Anything else is refused.
        on_disk = sha256_of(FOLD_CSV)
        expected_hash = _digest_of_text(_serialise(expected_frame).decode("utf-8"))
        if on_disk != expected_hash:
            _log(res, f"{FOLD_CSV} exists but is not the output of the frozen recipe\n"
                      f"        on disk    {on_disk}\n"
                      f"        expected   {expected_hash}\n"
                      "        Refusing to freeze or overwrite it. Delete the unregistered "
                      "file and re-run if it was a scratch artifact.", failed=True)
            return _report(res)
        _log(res, "existing split is byte-identical to the frozen recipe output; "
                  "freezing it as-is", failed=False)
    else:
        if dry_run:
            print("--- DRY RUN: would write splits/train_folds.csv "
                  f"({len(expected_frame)} rows, {N_SPLITS} folds) ---")
            expected_hash = _digest_of_text(_serialise(expected_frame).decode("utf-8"))
            publish_frozen_manifest(expected_hash,
                                    geninfo_text_for(expected_frame, expected_hash),
                                    dry_run=True)
            return 0
        SPLITS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = SPLITS_DIR / ".train_folds.csv.tmp"
        tmp.write_bytes(_serialise(expected_frame))
        os.replace(tmp, FOLD_CSV)  # atomic: no half-written split
        os.chmod(FOLD_CSV, 0o444)
        _log(res, f"wrote {FOLD_CSV} ({FOLD_CSV.stat().st_size:,} bytes, mode 0444)",
             failed=False)

    if not publish:
        _log(res, "--no-publish given: split written but the manifest was NOT frozen; "
                  "run without --no-publish to complete the freeze", failed=False)
        return _report(res)

    expected_hash = _digest_of_text(_serialise(expected_frame).decode("utf-8"))
    if FOLD_CSV.exists():
        expected_hash = sha256_of(FOLD_CSV)
    publish_frozen_manifest(expected_hash, geninfo_text_for(expected_frame, expected_hash),
                            dry_run=dry_run)

    print()
    final = verify_frozen_split(allow_writable_split=allow_writable_split,
                                run_preflight=False)
    print()
    return _report(final, frozen=True)


def _report(res: Result, *, frozen: bool = False) -> int:
    print()
    if res.ok:
        tag = "the split is frozen; verified against ~/.asg3_manifests/frozen_split.sha256" \
            if frozen else "no writes needed"
        print(f"PASS: {tag}")
        return 0
    if res.setup_error:
        print(f"SETUP ERROR: {len(res.failures)} problem(s).", file=sys.stderr)
        return 2
    print(f"FAIL: {len(res.failures)} problem(s). Stop here — do not regenerate, "
          "reshuffle, or edit the split or its manifest to make a check pass.",
          file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Freeze splits/train_folds.csv once, then verify it read-only.")
    ap.add_argument("--check", action="store_true",
                    help="read-only verification; never generates, writes, or publishes")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would be written; write nothing")
    ap.add_argument("--no-publish", action="store_true",
                    help="write the split but do not freeze/publish the manifest")
    ap.add_argument("--allow-writable-split", action="store_true",
                    help="downgrade the 'split write bit re-added' failure to a warning "
                         "(only during an approved re-lock window)")
    args = ap.parse_args(argv)

    if args.check:
        res = verify_frozen_split(allow_writable_split=args.allow_writable_split)
        print()
        return _report(res, frozen=True)
    return freeze(dry_run=args.dry_run, publish=not args.no_publish,
                  allow_writable_split=args.allow_writable_split)


if __name__ == "__main__":
    raise SystemExit(main())
