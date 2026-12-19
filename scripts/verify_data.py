#!/usr/bin/env python3
"""Read-only preflight check for the locked assignment dataset.

Verifies that ./data still matches the external SHA-256 manifest at
~/.asg3_manifests/data.sha256, that the expected CSVs exist, and that the
directory is still locked read-only.

This script performs NO writes, NO creates and NO downloads. On any mismatch it
prints the offending detail and exits non-zero. It never synthesizes, repairs or
falls back to generated data: if a check fails, the run must stop.

Checks, in order:
  1. manifest + sidecars match INDEX.sha256  (the manifest cannot be edited to
     'approve' a changed file)
  2. every file listed in the manifest exists, is a real file, and hashes equal
  3. no file exists under ./data that the manifest does not list (catches a
     synthesized/split/generated CSV)
  4. the expected CSVs exist, are non-empty, and carry the expected header
  5. the directory is still locked (no write bits anywhere)
  6. ./data is the same directory recorded at lock time (dev+inode), so a
     'mv data data.bak' + replacement-directory swap is caught

Exit codes:
  0  all checks passed
  1  integrity mismatch (hash, missing file, extra file, header, dir swap, lock removed)
  2  setup error (manifest absent/unreadable/malformed, data dir missing)

Usage from the repo root:
  python3 scripts/verify_data.py
  python3 scripts/verify_data.py --manifest ~/.asg3_manifests/data.sha256
  python3 scripts/verify_data.py --allow-writable-data  # only during an approved re-lock

Import from a runner script:
  from scripts.verify_data import verify
  if not verify().ok:
      raise SystemExit("dataset preflight failed; refusing to run")
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path("~/.asg3_manifests/data.sha256").expanduser()
SIDECAR_INDEX = "INDEX.sha256"  # hashes every sidecar (incl. the manifest) in its dir
CHUNK = 1 << 20  # 1 MiB streaming reads

# Expected dataset: name -> required leading columns (exact, in order).
EXPECTED_CSVS: dict[str, list[str]] = {
    "train.csv": [
        "id", "fixed acidity", "volatile acidity", "citric acid",
        "residual sugar", "chlorides", "free sulfur dioxide",
        "total sulfur dioxide", "density", "pH", "sulphates", "alcohol", "quality",
    ],
    "test.csv": [
        "id", "fixed acidity", "volatile acidity", "citric acid",
        "residual sugar", "chlorides", "free sulfur dioxide",
        "total sulfur dioxide", "density", "pH", "sulphates", "alcohol",
    ],
    "sample_submission.csv": ["id", "quality"],
}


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


def sha256_of(path: Path) -> str:
    """Stream the file; opened read-only ('rb'), never rewritten."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def parse_manifest(manifest: Path, res: Result) -> dict[str, str]:
    """Parse sha256sum-format lines: '<hex>  <path>'."""
    entries: dict[str, str] = {}
    try:
        raw = manifest.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"SETUP ERROR  cannot read manifest {manifest}: {exc}", file=sys.stderr)
        sys.exit(2)

    for lineno, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            print(f"SETUP ERROR  {manifest}:{lineno}: malformed manifest line: {line!r}",
                  file=sys.stderr)
            sys.exit(2)
        digest, rel = parts[0], parts[1].lstrip("*")  # '*' marks binary-mode lines
        # Manifest paths are relative to the repo root ('./data/train.csv').
        rel = rel.removeprefix("./")
        entries[rel] = digest

    if not entries:
        print(f"SETUP ERROR  manifest {manifest} lists no files", file=sys.stderr)
        sys.exit(2)
    return entries


def check_sidecar_hashes(manifest: Path, res: Result) -> None:
    """Verify the manifest and its sidecars against INDEX.sha256.

    Without this, editing the manifest would be a one-line way to 'approve' a
    changed dataset file.
    """
    index = manifest.parent / SIDECAR_INDEX
    if not index.is_file():
        _log(res, f"no {SIDECAR_INDEX} next to {manifest} "
                  "(manifest tamper detection unavailable)", failed=False)
        return
    for lineno, line in enumerate(index.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            print(f"SETUP ERROR  {index}:{lineno}: malformed line: {line!r}", file=sys.stderr)
            sys.exit(2)
        expected, name = parts[0], parts[1].lstrip("*").removeprefix("./")
        path = manifest.parent / name
        if not path.is_file():
            _log(res, f"{SIDECAR_INDEX} references missing file {path}", failed=True)
            continue
        actual = sha256_of(path)
        if actual != expected:
            _log(res, f"SIDECAR TAMPERED: {path.name} is {actual} but {SIDECAR_INDEX} "
                      f"expects {expected}. "
                      "Never edit the manifest or its sidecars to make a check pass.",
                 failed=True)
        else:
            _log(res, f"{path.name} matches {SIDECAR_INDEX}", failed=False)


def read_dirinfo(manifest: Path) -> dict[str, int] | None:
    """Parse '<name>.dirinfo' (key=value) recorded for the dataset directory."""
    info = manifest.parent / (manifest.name.split(".")[0] + ".dirinfo")
    if not info.is_file():
        return None
    parsed: dict[str, int] = {}
    for lineno, line in enumerate(info.read_text(encoding="utf-8").splitlines(), start=1):
        for token in line.split():
            if "=" not in token:
                print(f"SETUP ERROR  {info}:{lineno}: malformed entry {token!r}",
                      file=sys.stderr)
                sys.exit(2)
            key, val = token.split("=", 1)
            try:
                # 'mode' is octal (555); dev/inode are decimal.
                parsed[key] = int(val, 8) if key == "mode" else int(val)
            except ValueError:
                print(f"SETUP ERROR  {info}:{lineno}: bad value for {key}: {val!r}",
                      file=sys.stderr)
                sys.exit(2)
    return parsed or None


def check_dir_identity(data_dir: Path, manifest: Path, res: Result) -> None:
    """Detect the whole-directory swap that a 0555 mode cannot block.

    ./data sits in a writable repo root, so any same-UID process can
    'mv data data.bak' and create a new directory of the same name. The dev+inode
    recorded at lock time pins the identity of the locked directory.
    """
    recorded = read_dirinfo(manifest)
    if recorded is None:
        _log(res, "no <manifest>.dirinfo recorded (directory-swap detection unavailable)",
             failed=False)
        return
    st = data_dir.stat()
    mismatch = False
    for key, actual in (("dev", st.st_dev), ("inode", st.st_ino)):
        if key in recorded and recorded[key] != actual:
            mismatch = True
            _log(res, f"{data_dir} {key} is {actual} but the lock recorded "
                      f"{recorded[key]}: the dataset directory was replaced, not just "
                      "edited (e.g. 'mv data data.bak' + new 'data')", failed=True)
    # mode is pinned too: 555 is what keeps traversal working while blocking
    # create/unlink. A drift to 333/111 breaks reads; 755 reopens writes.
    if "mode" in recorded and recorded["mode"] != (st.st_mode & 0o777):
        mismatch = True
        _log(res, f"{data_dir} mode is {stat.filemode(st.st_mode)} but the lock recorded "
                  f"{oct(recorded['mode'])}", failed=True)
    if not mismatch and {"dev", "inode"} <= recorded.keys():
        _log(res, f"{data_dir} identity pinned (dev={st.st_dev} inode={st.st_ino} "
                  f"mode={oct(st.st_mode & 0o777)})", failed=False)


def _resolve(rel: str, data_dir: Path) -> Path:
    """Map a manifest path to disk.

    Manifest paths are repo-root relative ('data/train.csv'), so the part after
    the dataset directory name becomes the key inside *data_dir*. This lets
    --data-dir point at a copy without rewriting the manifest prefix.
    """
    parts = Path(rel).parts
    if data_dir.name in parts:
        i = parts.index(data_dir.name)
        return data_dir.joinpath(*parts[i + 1:])
    return data_dir / rel


def check_files(manifest: Path, data_dir: Path, res: Result) -> None:
    entries = parse_manifest(manifest, res)

    for rel, expected in sorted(entries.items()):
        path = _resolve(rel, data_dir)
        if not path.exists():
            _log(res, f"missing file listed in manifest: {rel}", failed=True)
            continue
        if path.is_symlink():
            _log(res, f"{rel} is a symlink; the dataset must be real files", failed=True)
            continue
        if not path.is_file():
            _log(res, f"{rel} is not a regular file", failed=True)
            continue
        actual = sha256_of(path)
        if actual != expected:
            _log(res, f"hash mismatch for {rel}\n        expected {expected}"
                      f"\n        actual   {actual}", failed=True)
        else:
            _log(res, f"{rel}  {path.stat().st_size:,} bytes  {actual[:16]}…", failed=False)

    # Anything present but unlisted is an unregistered file (e.g. a synthesized
    # CSV invented by a script) and must fail the preflight.
    listed = {_resolve(rel, data_dir).resolve() for rel in entries}
    on_disk = {p.resolve() for p in data_dir.rglob("*") if p.is_file()}
    for extra in sorted(on_disk - listed):
        _log(res, f"file in {data_dir} not in manifest (possible synthesized data): "
                  f"{extra}", failed=True)
    if not on_disk - listed:
        _log(res, f"no unlisted files under {data_dir}", failed=False)

    for name, cols in EXPECTED_CSVS.items():
        path = data_dir / name
        if not path.is_file():
            _log(res, f"expected dataset file absent: {path}", failed=True)
            continue
        size = path.stat().st_size
        if size == 0:
            _log(res, f"{path} is empty", failed=True)
            continue
        with path.open("rb") as fh:
            header = fh.readline().decode("utf-8", "replace").rstrip("\r\n")
        if header.split(",") != cols:
            _log(res, f"{path} header does not match the expected schema\n"
                      f"        expected {','.join(cols)}\n"
                      f"        actual   {header}", failed=True)
        else:
            _log(res, f"{path.name}: header OK, {size:,} bytes", failed=False)


def check_lock(data_dir: Path, res: Result, allow_writable: bool) -> None:
    st = data_dir.stat()
    writable_dir = bool(st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    if writable_dir:
        msg = (f"{data_dir} is writable (mode {stat.filemode(st.st_mode)}): the "
               "read-only lock has been removed. Restore it with "
               f"'chmod -R a-w {data_dir} && chmod 555 {data_dir}'")
        if allow_writable:
            _log(res, msg + "  [--allow-writable-data given: treated as a warning]",
                 failed=False)
        else:
            _log(res, msg, failed=True)
    else:
        _log(res, f"{data_dir} mode {stat.filemode(st.st_mode)}: directory writes blocked",
             failed=False)

    for path in sorted(p for p in data_dir.rglob("*") if p.is_file()):
        if path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            _log(res, f"file has a write bit: {path} "
                      f"(mode {stat.filemode(path.stat().st_mode)})", failed=True)
    if os.geteuid() == 0:
        _log(res, "running as root: permission bits are not enforced for this process "
                  "(root bypasses DAC). Integrity hash is the only real guard here.",
             failed=False)


def verify(manifest: Path = DEFAULT_MANIFEST,
           data_dir: Path | None = None,
           allow_writable_data: bool = False,
           check_lock_state: bool = True) -> Result:
    """Run every check read-only and return a Result. Never writes anything."""
    data_dir = REPO_ROOT / "data" if data_dir is None else data_dir
    res = Result()

    if not manifest.is_file():
        print(f"SETUP ERROR  manifest not found: {manifest}\n"
              "Generate it (see ~/.asg3_manifests/README.md) before running.",
              file=sys.stderr)
        sys.exit(2)
    if not data_dir.is_dir():
        print(f"SETUP ERROR  dataset directory not found: {data_dir}", file=sys.stderr)
        sys.exit(2)

    check_sidecar_hashes(manifest, res)
    check_files(manifest, data_dir, res)
    check_dir_identity(data_dir, manifest, res)
    if check_lock_state:
        check_lock(data_dir, res, allow_writable_data)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only dataset integrity preflight.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                    help=f"manifest path (default {DEFAULT_MANIFEST})")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="dataset dir (default <repo>/data)")
    ap.add_argument("--allow-writable-data", action="store_true",
                    help="downgrade the 'lock removed' failure to a warning "
                         "(only for an approved re-lock window)")
    ap.add_argument("--no-lock-check", action="store_true",
                    help="skip the permission-bit checks")
    args = ap.parse_args(argv)

    manifest = args.manifest.expanduser()
    data_dir = args.data_dir.expanduser() if args.data_dir else None
    print(f"dataset preflight: {REPO_ROOT}")
    print(f"manifest: {manifest}\n")

    res = verify(manifest, data_dir, args.allow_writable_data, not args.no_lock_check)

    print()
    if res.ok:
        print("PASS: dataset matches the locked manifest; no writes performed.")
        return 0
    print(f"FAIL: {len(res.failures)} problem(s). "
          "Stop here — do not regenerate, repair, or substitute data.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
