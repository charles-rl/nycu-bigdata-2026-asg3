"""Contract tests for src/run_schema.py -- the runs/<run_id>/metrics.json gate.

Write discipline (AGENTS.md): every byte written here goes to pytest's
``tmp_path``. Nothing touches ``./data``, ``./splits``, ``./runs``, or
``~/.asg3_manifests``. The real-data roundtrip reads ``data/train.csv`` and
``splits/train_folds.csv`` read-only and writes only under ``tmp_path``. CLI
checks run ``src/run_schema.py`` copied into a tmp "repo" so its
``REPO_ROOT/runs`` default resolves inside ``tmp_path`` instead of the real
repository.

Run from the repo root with the project venv activated::

    pytest -q
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import run_schema  # noqa: E402

SCRIPT = REPO_ROOT / "src" / "run_schema.py"

# A fixed past timestamp: the schema warns on future stamps, so a literal
# date would rot. One day ago is valid whenever these tests run.
_PAST_STAMP = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()


def _run_cli(args: list[str], *, script: Path, cwd: Path) -> subprocess.CompletedProcess:
    """One CLI invocation of run_schema.py, captured like validate_submission's."""
    return subprocess.run([sys.executable, str(script), *args],
                          cwd=str(cwd), capture_output=True, text=True,
                          timeout=120)


def _isolated_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Copy run_schema.py into tmp_path/repo/src so REPO_ROOT/runs is tmp-local.

    run_schema derives REPO_ROOT from __file__, so the copy's default runs
    directory lands in the tmp tree. Returns (script_path, runs_dir).
    """
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    script = repo / "src" / "run_schema.py"
    shutil.copyfile(SCRIPT, script)
    runs = repo / "runs"
    runs.mkdir()
    return script, runs


def _valid_payload(run_id: str, **overrides: object) -> dict:
    """A payload that validates with zero errors AND zero warnings."""
    payload: dict = {
        "run_id": run_id,
        "model_family": "gbm",
        "seed": 42,
        "fold_qwk": [0.60, 0.62, 0.61, 0.59, 0.63],
        "n_folds": 5,
        "oof_qwk": 0.61,
        "cutoffs": [4, 5, 6, 7, 8],
        "notes": "a note that says what changed",
        "timestamp_utc": _PAST_STAMP,
    }
    payload.update(overrides)
    return payload


def _write_run(runs_dir: Path, run_id: str, **overrides: object) -> Path:
    """Write one valid run's metrics.json into runs_dir/<run_id>/."""
    metrics = runs_dir / run_id / run_schema.METRICS_FILENAME
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(_valid_payload(run_id, **overrides), indent=2) + "\n",
                       encoding="utf-8")
    return metrics


# --------------------------------------------------------------------------------------
# The showcase payload and dict-shaped fold data
# --------------------------------------------------------------------------------------


def test_showcase_payload_is_warning_clean():
    """The header's showcase example validates with zero errors and zero warnings."""
    res = run_schema.validate_payload(
        _valid_payload("gbm_seed42", notes="HistGradientBoosting, 12 features"))
    assert res.ok
    assert res.warnings == []


def test_dict_fold_shape_validates_directly():
    """fold_qwk accepts the frozen pipeline's dict form, not just lists."""
    scored = {0: 0.60, 1: 0.62, 2: 0.61, 3: 0.59, 4: 0.63}
    res = run_schema.validate_payload(
        _valid_payload("dictshape", fold_qwk=scored, n_folds=5))
    assert res.ok
    assert res.warnings == []


def test_dict_fold_value_errors_name_the_fold_key():
    """A bad value in dict form is reported against its fold key, e.g. fold_qwk['fold 3']."""
    res = run_schema.validate_payload(
        _valid_payload("dictbad",
                       fold_qwk={"fold 3": float("nan"), 4: 0.60},
                       n_folds=2))
    assert not res.ok
    assert any("'fold 3'" in e and "must be a finite number" in e
               for e in res.errors)


def test_out_of_range_fold_value_is_rejected():
    res = run_schema.validate_payload(
        _valid_payload("oor", fold_qwk=[1.5], n_folds=1))
    assert not res.ok
    assert any("outside QWK's range" in e for e in res.errors)


# --------------------------------------------------------------------------------------
# Fold count: gated by MAX_FOLDS and the n_folds consistency check, not the frozen split
# --------------------------------------------------------------------------------------


def test_ten_fold_record_validates_clean_without_frozen_split_warning():
    """The fold count is not gated to the frozen split's 5 folds: a coherent
    10-fold ablation record is clean (no !=5 advisory, no other warning)."""
    values = [0.60, 0.62, 0.61, 0.59, 0.63, 0.60, 0.61, 0.62, 0.59, 0.63]
    res = run_schema.validate_payload(
        _valid_payload("tenfold", fold_qwk=values, n_folds=10, oof_qwk=0.61))
    assert res.ok
    assert res.warnings == []


def test_twenty_folds_accepted_twenty_one_rejected():
    """MAX_FOLDS still gates the count: 20 folds validate, 21 is an error."""
    values20 = [round(0.60 + 0.001 * i, 3) for i in range(20)]
    res = run_schema.validate_payload(
        _valid_payload("twenty", fold_qwk=values20, n_folds=20, oof_qwk=0.61))
    assert res.ok
    assert res.warnings == []
    res = run_schema.validate_payload(
        _valid_payload("twentyone", fold_qwk=values20 + [0.70], n_folds=21,
                       oof_qwk=0.61))
    assert not res.ok
    assert any("at most 20" in e for e in res.errors)


# --------------------------------------------------------------------------------------
# fold_ids provenance: cross-checked against fold_qwk, refreshed from dict form
# --------------------------------------------------------------------------------------


def test_stale_fold_ids_after_fold_count_rewrite_is_refused(tmp_path):
    """The closed repro: a 5-fold dict record rewritten to 10 folds cannot keep
    stale fold_ids -- the rewrite is refused and the original file survives."""
    dest = tmp_path / "stale"
    scored = {0: 0.60, 1: 0.62, 2: 0.61, 3: 0.59, 4: 0.63}
    payload = run_schema.write_metrics(
        {"run_id": "stale", "model_family": "gbm", "seed": 42,
         "fold_qwk": scored, "fold_n": dict.fromkeys(scored, 600),
         "oof_qwk": 0.61, "cutoffs": [4, 5, 6, 7, 8], "n_folds": 5,
         "notes": "five folds to start"},
        run_dir=dest)
    assert payload["fold_ids"] == [0, 1, 2, 3, 4]
    metrics = dest / run_schema.METRICS_FILENAME
    loaded = run_schema.load_metrics(metrics)
    # An ablation rewrite: coherent 10-fold lists, but fold_ids still says 5 folds.
    loaded["fold_qwk"] = [0.60, 0.62, 0.61, 0.59, 0.63,
                          0.60, 0.61, 0.62, 0.59, 0.63]
    loaded["fold_n"] = [600] * 10
    loaded["n_folds"] = 10
    with pytest.raises(ValueError,
                       match="'fold_ids' has 5 entries but 'fold_qwk' has 10"):
        run_schema.write_metrics(loaded, run_dir=dest, overwrite=True)
    # The refused rewrite left the original record intact on disk.
    assert run_schema.load_metrics(metrics)["fold_ids"] == [0, 1, 2, 3, 4]
    # And the stale combination itself fails validation, naming the mismatch.
    res = run_schema.validate_payload(loaded)
    assert not res.ok
    assert any("'fold_ids' has 5 entries but 'fold_qwk' has 10" in e
               for e in res.errors)


def test_wrong_length_fold_ids_is_refused():
    """An explicit fold_ids whose length disagrees with list-shaped fold_qwk fails."""
    res = run_schema.validate_payload(_valid_payload("badids", fold_ids=[0, 1]))
    assert not res.ok
    assert any("'fold_ids' has 2 entries but 'fold_qwk' has 5" in e
               for e in res.errors)


def test_dict_form_rewrite_refreshes_fold_ids_to_new_keys(tmp_path):
    """The fold_qwk mapping keys are authoritative: a dict-form rewrite refreshes
    fold_ids even when a stale value is already present."""
    dest = tmp_path / "refresh"
    first = run_schema.write_metrics(
        {**_valid_payload("refresh", fold_qwk={0: 0.60, 1: 0.62, 2: 0.61},
                          fold_n={0: 600, 1: 580, 2: 590}, n_folds=3)},
        run_dir=dest)
    assert first["fold_ids"] == [0, 1, 2]
    second = run_schema.write_metrics(
        {**first, "fold_qwk": {7: 0.60, 5: 0.62, 9: 0.61},
         "fold_n": {7: 600, 5: 580, 9: 590}, "n_folds": 3},
        run_dir=dest, overwrite=True)
    assert second["fold_ids"] == [5, 7, 9]
    on_disk = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
    assert on_disk["fold_ids"] == [5, 7, 9]
    assert run_schema.validate_metrics(dest / "metrics.json").ok


def test_list_form_record_with_explicit_fold_ids_kept_and_clean(tmp_path):
    """List-shaped fold_qwk keeps a correct caller-supplied fold_ids untouched."""
    payload_in = {**_valid_payload("keptids"), "fold_ids": [10, 11, 12, 13, 14]}
    res = run_schema.validate_payload(payload_in)
    assert res.ok
    assert res.warnings == []
    dest = tmp_path / "keptids"
    written = run_schema.write_metrics(payload_in, run_dir=dest)
    assert written["fold_ids"] == [10, 11, 12, 13, 14]
    on_disk = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
    assert on_disk["fold_ids"] == [10, 11, 12, 13, 14]


# --------------------------------------------------------------------------------------
# Mixed shapes: a positional list next to a keyed mapping is advisory only
# --------------------------------------------------------------------------------------


def test_mixed_fold_shapes_warn_and_are_not_auto_recorded(tmp_path):
    """fold_qwk list + fold_n dict: the unverifiable correspondence warns
    (advisory), and write_metrics must not invent fold_ids from the lone dict."""
    mixed = _valid_payload("mixed", fold_qwk=[0.60, 0.62],
                           fold_n={1: 580, 0: 600}, n_folds=2)
    res = run_schema.validate_payload(mixed)
    assert res.ok  # advisory, not an error
    assert any("unverifiable" in w for w in res.warnings)

    dest = tmp_path / "mixed"
    written = run_schema.write_metrics(mixed, run_dir=dest)
    assert "fold_ids" not in written
    on_disk = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
    assert "fold_ids" not in on_disk


def test_mixed_shapes_warn_in_both_directions(tmp_path):
    """The advisory fires whichever side is the keyed mapping. A dict-form
    fold_qwk still records fold_ids from its own (authoritative) keys."""
    reverse = _valid_payload("mixedrev", fold_qwk={0: 0.60, 1: 0.62},
                             fold_n=[600, 580], n_folds=2)
    res = run_schema.validate_payload(reverse)
    assert res.ok
    assert any("unverifiable" in w for w in res.warnings)
    dest = tmp_path / "mixedrev"
    written = run_schema.write_metrics(reverse, run_dir=dest)
    assert written["fold_ids"] == [0, 1]


# --------------------------------------------------------------------------------------
# Contract consistency: labels accepts the tuple form the span override accepts
# --------------------------------------------------------------------------------------


def test_tuple_labels_validate_like_lists():
    """OPTIONAL_KEYS['labels'] accepts tuples, matching the span-override check."""
    res = run_schema.validate_payload(
        _valid_payload("tuplelabels", labels=(3, 4, 5, 6, 7, 8)))
    assert res.ok
    assert res.warnings == []


# --------------------------------------------------------------------------------------
# Numeric acceptance: NumPy scalars behave like Python scalars; bool/NaN do not pass
# --------------------------------------------------------------------------------------


def test_numpy_int_scalars_validate_like_python_ints():
    base = _valid_payload("nprun")
    assert run_schema.validate_payload({**base, "seed": np.int64(42)}).ok
    scored = {**base,
              "fold_qwk": {0: 0.60, 1: 0.62, 2: 0.61, 3: 0.59, 4: 0.63},
              "fold_n": {0: np.int64(600), 1: np.int64(580), 2: np.int64(590),
                         3: np.int64(610), 4: np.int64(600)},
              "n_folds": np.int64(5)}
    assert run_schema.validate_payload(scored).ok


def test_bool_nan_and_floats_are_rejected_where_numbers_are_required():
    base = _valid_payload("boolrun")
    assert not run_schema.validate_payload({**base, "seed": True}).ok
    assert not run_schema.validate_payload({**base, "seed": np.bool_(True)}).ok
    assert not run_schema.validate_payload({**base, "seed": 42.0}).ok
    assert not run_schema.validate_payload({**base, "n_train": True}).ok
    assert not run_schema.validate_payload(
        {**base, "runtime_seconds": float("nan")}).ok
    assert not run_schema.validate_payload(
        {**base, "runtime_seconds": np.float64("inf")}).ok
    assert run_schema.validate_payload(
        {**base, "runtime_seconds": np.float64(12.5)}).ok
    res = run_schema.validate_payload({**base, "fold_qwk": [float("nan"), 0.60],
                                       "n_folds": 2})
    assert not res.ok
    assert any("must be a finite number" in e for e in res.errors)


# --------------------------------------------------------------------------------------
# write_metrics: dict normalization, fold_ids, refusals
# --------------------------------------------------------------------------------------


def test_write_metrics_normalizes_dict_fold_shape(tmp_path):
    """evaluate_out_of_fold's dict shape becomes sorted lists plus fold_ids."""
    dest = tmp_path / "dictshape"
    payload = run_schema.write_metrics(
        {"run_id": "dictshape",
         "model_family": "gbm",
         "seed": 42,
         "fold_qwk": {2: 0.61, 0: 0.60, 1: 0.62},
         "fold_n": {2: 590, 0: 600, 1: 580},
         "oof_qwk": 0.61,
         "cutoffs": [4, 5, 6],
         "notes": "dict shape normalized on write"},
        run_dir=dest)
    assert payload["fold_qwk"] == [0.60, 0.62, 0.61]
    assert payload["fold_n"] == [600, 580, 590]
    assert payload["fold_ids"] == [0, 1, 2]
    metrics = dest / "metrics.json"
    on_disk = json.loads(metrics.read_text(encoding="utf-8"))
    assert on_disk["fold_qwk"] == [0.60, 0.62, 0.61]
    assert on_disk["fold_ids"] == [0, 1, 2]
    assert run_schema.validate_metrics(metrics).ok
    assert run_schema.load_metrics(metrics)["fold_ids"] == [0, 1, 2]


def test_write_metrics_rejects_mismatched_fold_keys(tmp_path):
    """Dict fold_qwk/fold_n with different keys are refused, not silently merged."""
    with pytest.raises(ValueError, match="do not match"):
        run_schema.write_metrics(
            {"run_id": "mismatch",
             "model_family": "gbm",
             "seed": 42,
             "fold_qwk": {0: 0.60, 1: 0.62},
             "fold_n": {7: 600, 8: 580},
             "oof_qwk": 0.61,
             "cutoffs": [4, 5],
             "notes": "fold key mismatch"},
            run_dir=tmp_path / "mismatch")
    assert not (tmp_path / "mismatch" / "metrics.json").exists()


def test_write_metrics_coerces_numpy_scalars_to_python_natives(tmp_path):
    """Validation and write are symmetric: numpy scalars write and read back as
    Python natives (seed=np.int64, fold_n values=np.int64, params=np.float32)."""
    dest = tmp_path / "npwrite"
    run_schema.write_metrics(
        {**_valid_payload("npwrite", seed=np.int64(42),
                          fold_n={"0": np.int64(3000), "1": np.int64(2800),
                                  "2": np.int64(2900), "3": np.int64(3100),
                                  "4": np.int64(3000)})},
        run_dir=dest)
    loaded = run_schema.load_metrics(dest / "metrics.json")
    assert type(loaded["seed"]) is int
    assert all(type(v) is int for v in loaded["fold_n"])
    # np.float32 is numbers.Real too: coerced on write (validation always
    # accepted it), reading back as a plain float.
    dest32 = tmp_path / "npwrite32"
    run_schema.write_metrics(
        {**_valid_payload("npwrite32", params={"lr": np.float32(0.1)})},
        run_dir=dest32)
    loaded32 = run_schema.load_metrics(dest32 / "metrics.json")
    assert type(loaded32["params"]["lr"]) is float


def test_write_metrics_refuses_decimal_without_leaking_typeerror(tmp_path):
    """A raw TypeError from json.dumps becomes the module's ValueError, key named."""
    dest = tmp_path / "badvalue"
    with pytest.raises(ValueError) as excinfo:
        run_schema.write_metrics(
            {**_valid_payload("badvalue"), "params": {"d": Decimal("0.1")}},
            run_dir=dest)
    message = str(excinfo.value)
    assert "cannot serialize" in message
    assert "<payload>['params']['d']" in message
    assert "Decimal" in message
    # Serialize-before-write: no half-written metrics file, no created directory.
    assert not dest.exists()


# --------------------------------------------------------------------------------------
# Parse robustness: duplicate keys, corrupt files, missing roots
# --------------------------------------------------------------------------------------


def test_duplicate_json_keys_are_rejected(tmp_path):
    """Last-wins would hide {"seed": -1, "seed": 42}; duplicates are an error."""
    metrics = _write_run(tmp_path / "runs", "dup")
    text = metrics.read_text(encoding="utf-8")
    metrics.write_text(text.replace('"seed": 42', '"seed": -1, "seed": 42'),
                       encoding="utf-8")
    res = run_schema.validate_metrics(metrics)
    assert not res.ok
    assert any("duplicate JSON key 'seed'" in e for e in res.errors)
    with pytest.raises(ValueError, match="duplicate JSON key 'seed'"):
        run_schema.load_metrics(metrics)


def test_one_corrupt_file_does_not_kill_the_scan(tmp_path):
    """A non-UTF8 metrics.json yields an error result; healthy runs are still scanned."""
    tree = tmp_path / "tree"
    (tree / "bad").mkdir(parents=True)
    (tree / "bad" / "metrics.json").write_bytes(b'{"seed": \xff\xfe not utf-8')
    _write_run(tree, "good")
    (tree / "nom").mkdir()

    results = run_schema.validate_all(tree)
    by_run = {res.path.parent.name: res for res in results}
    assert set(by_run) == {"bad", "good", "nom"}
    assert not by_run["bad"].ok
    assert any("not readable UTF-8" in e for e in by_run["bad"].errors)
    assert by_run["good"].ok
    # A run dir without metrics.json is ONE failing condition: one error, no warning.
    assert len(by_run["nom"].errors) == 1
    assert "has no metrics.json" in by_run["nom"].errors[0]
    assert by_run["nom"].warnings == []

    script, _ = _isolated_repo(tmp_path)
    proc = _run_cli(["--runs-dir", str(tree)], script=script, cwd=tmp_path)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "not readable UTF-8" in proc.stdout
    assert "good" in proc.stdout
    assert "has no metrics.json" in proc.stdout


def test_missing_root_returns_empty_without_raising(tmp_path):
    """validate_all/summarize_runs tolerate a missing or non-directory root."""
    missing = tmp_path / "definitely-missing-root"
    assert run_schema.validate_all(missing) == []
    assert run_schema.summarize_runs(missing) == []
    # A file where a directory was expected behaves the same way.
    a_file = tmp_path / "a_file"
    a_file.write_text("not a directory", encoding="utf-8")
    assert run_schema.validate_all(a_file) == []
    assert run_schema.summarize_runs(a_file) == []


# --------------------------------------------------------------------------------------
# summarize_runs: no run disappears silently
# --------------------------------------------------------------------------------------


def test_summarize_runs_skips_bad_runs_with_one_line_each(tmp_path, capsys):
    runs = tmp_path / "runs"
    _write_run(runs, "good")
    (runs / "bad").mkdir(parents=True)
    (runs / "bad" / "metrics.json").write_bytes(b"\xff\xfe not utf-8")
    _write_run(runs, "broken", seed="not-a-number")
    (runs / "nom").mkdir()

    rows = run_schema.summarize_runs(runs)
    assert [row["run_id"] for row in rows] == ["good"]
    err = capsys.readouterr().err
    assert err.count("warning  skipping") == 3
    assert "bad" in err and "nom" in err and "broken" in err
    assert "Traceback" not in err
    row = rows[0]
    assert row["oof_qwk"] == 0.61
    assert row["fold_qwk_mean"] == pytest.approx(0.61)
    assert row["fold_qwk_min"] == pytest.approx(0.59)
    assert row["fold_qwk_max"] == pytest.approx(0.63)


# --------------------------------------------------------------------------------------
# CLI: --strict in every shape, setup errors exit 2
# --------------------------------------------------------------------------------------


def _strict_shapes(runs: Path, run_dir: Path) -> list[list[str]]:
    return [["--strict"],
            ["--strict", "--runs-dir", str(runs)],
            ["--strict", str(runs)],
            ["--strict", str(run_dir)],
            ["--strict", str(run_dir / "metrics.json")]]


def test_strict_fails_in_every_invocation_shape(tmp_path):
    script, runs = _isolated_repo(tmp_path)
    _write_run(runs, "warny", notes="")  # empty notes -> exactly one warning
    warny_dir = runs / "warny"
    for args in _strict_shapes(runs, warny_dir):
        proc = _run_cli(args, script=script, cwd=tmp_path)
        assert proc.returncode == 1, (args, proc.stdout, proc.stderr)
        assert "1 warning(s) present and --strict is set" in proc.stdout, args
    # The same tree without --strict: warnings stay advisory, exit 0.
    for args in _strict_shapes(runs, warny_dir):
        plain = [a for a in args if a != "--strict"]
        proc = _run_cli(plain, script=script, cwd=tmp_path)
        assert proc.returncode == 0, (args, proc.stdout, proc.stderr)


def test_strict_passes_a_clean_tree_in_every_shape(tmp_path):
    script, runs = _isolated_repo(tmp_path)
    _write_run(runs, "clean")
    clean_dir = runs / "clean"
    for args in _strict_shapes(runs, clean_dir):
        proc = _run_cli(args, script=script, cwd=tmp_path)
        assert proc.returncode == 0, (args, proc.stdout, proc.stderr)
        assert "0 warning(s)" in proc.stdout


def test_strict_passes_ten_fold_record_in_runs_dir_and_positional_shapes(tmp_path):
    """A coherent 10-fold ablation record passes --strict with exit 0 under both
    the --runs-dir and the positional-runs-root shapes (the removed !=5-fold
    advisory used to make --strict exit 1 for any record without 5 folds)."""
    script, runs = _isolated_repo(tmp_path)
    values = [0.60, 0.62, 0.61, 0.59, 0.63, 0.60, 0.61, 0.62, 0.59, 0.63]
    _write_run(runs, "tenfold", fold_qwk=values, n_folds=10, oof_qwk=0.61)
    for args in (["--strict", "--runs-dir", str(runs)], ["--strict", str(runs)]):
        proc = _run_cli(args, script=script, cwd=tmp_path)
        assert proc.returncode == 0, (args, proc.stdout, proc.stderr)
        assert "1/1 metrics.json valid" in proc.stdout


def test_missing_explicit_path_exits_2(tmp_path):
    """A positional path that does not exist is a setup error, not a validation failure."""
    script, _ = _isolated_repo(tmp_path)
    missing = tmp_path / "no_such_run"
    proc = _run_cli(["--strict", str(missing)], script=script, cwd=tmp_path)
    assert proc.returncode == 2
    assert "SETUP ERROR" in proc.stderr
    assert "path does not exist" in proc.stderr


def test_missing_runs_dir_exits_2(tmp_path):
    script, _ = _isolated_repo(tmp_path)
    proc = _run_cli(["--runs-dir", str(tmp_path / "nope")], script=script, cwd=tmp_path)
    assert proc.returncode == 2
    assert "SETUP ERROR" in proc.stderr
    assert "runs directory missing" in proc.stderr


# --------------------------------------------------------------------------------------
# Real-data roundtrip (read-only inputs, tmp_path output)
# --------------------------------------------------------------------------------------


def test_real_evaluate_out_of_fold_roundtrip(tmp_path):
    """The frozen pipeline's dict-shaped output survives write -> load -> validate."""
    import pandas as pd

    import metrics_qwk

    train = pd.read_csv(REPO_ROOT / "data" / "train.csv")
    folds = pd.read_csv(REPO_ROOT / "splits" / "train_folds.csv")
    merged = folds.merge(train[["id", "quality"]], on="id", how="left",
                         suffixes=("", "_train"))
    y_true = merged["quality_train"].to_numpy()
    assert not np.isnan(y_true).any()
    y_true = y_true.astype(np.int64)
    fold_ids = merged["fold"].to_numpy()
    lo, hi = int(y_true.min()), int(y_true.max())
    ids = merged["id"].to_numpy()
    # Deterministic synthetic predictions: every third row one step up, clipped
    # to the observed label span (derived at runtime, never hardcoded).
    y_pred = np.where(ids % 3 == 0, np.clip(y_true + 1, lo, hi), y_true)
    y_pred = y_pred.astype(np.int64)

    scored = metrics_qwk.evaluate_out_of_fold(y_true, y_pred, fold_ids=fold_ids)
    assert isinstance(scored["fold_qwk"], dict)
    assert isinstance(scored["fold_n"], dict)

    labels = sorted({int(v) for v in scored["labels"]})
    assert len(labels) >= 2
    payload = run_schema.write_metrics(
        {"run_id": "roundtrip",
         "model_family": "contract",
         "seed": 42,
         "fold_qwk": scored["fold_qwk"],
         "fold_n": scored["fold_n"],
         "oof_qwk": scored["qwk"],
         "labels": labels,
         "n_folds": len(scored["fold_qwk"]),
         "cutoffs": labels[1:],
         "notes": "roundtrip of real evaluate_out_of_fold output"},
        run_dir=tmp_path / "roundtrip")

    fold_keys = sorted(scored["fold_qwk"])
    assert payload["fold_qwk"] == [scored["fold_qwk"][k] for k in fold_keys]
    assert payload["fold_n"] == [scored["fold_n"][k] for k in fold_keys]
    assert payload["fold_ids"] == fold_keys

    metrics = tmp_path / "roundtrip" / "metrics.json"
    assert metrics.is_file()
    loaded = run_schema.load_metrics(metrics)
    assert loaded["fold_qwk"] == payload["fold_qwk"]
    assert loaded["fold_ids"] == fold_keys
    res = run_schema.validate_metrics(metrics)
    assert res.ok, res.errors
