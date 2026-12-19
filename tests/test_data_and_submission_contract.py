"""Smoke-test contract for ./data, the frozen QWK metric, and submissions.

Read-only contract:
  * A session fixture runs ``scripts/verify_data.py`` preflight FIRST
    (subprocess, read-only) and snapshots ``./data`` plus
    ``~/.asg3_manifests`` (size/mtime/SHA-256). Nothing in this file
    writes to either location; the dummy-baseline test writes only
    under pytest's ``tmp_path``.
  * Schemas are checked against the exact columns encoded in
    ``scripts/verify_data.py`` (single source of truth: EXPECTED_CSVS).
  * ``train["quality"]`` range/dtype/counts are inspected and logged
    from the actual file -- never hardcoded (the file today contains
    integer-valued floats subset of a wider ordinal scale; the tests
    derive min/max/labels at runtime so any actual range passes).

Run from the repo root with the project venv activated::

    pytest -q
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
MANIFEST_DIR = Path("~/.asg3_manifests").expanduser()
logger = logging.getLogger(__name__)

# --- import frozen metric + gate + verify_data constants -----------------
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))
import metrics_qwk  # noqa: E402
import validate_submission as gate  # noqa: E402


def _load_verify_data():
    spec = importlib.util.spec_from_file_location(
        "verify_data", REPO_ROOT / "scripts" / "verify_data.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses in verify_data need this
    spec.loader.exec_module(mod)
    return mod


EXPECTED_CSVS = _load_verify_data().EXPECTED_CSVS


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _snapshot(directory: Path) -> dict[str, tuple[int, int, str]]:
    snap: dict[str, tuple[int, int, str]] = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        st = path.stat()
        snap[str(path.relative_to(directory))] = (st.st_size, st.st_mtime_ns, _sha256(path))
    return snap


@pytest.fixture(scope="session", autouse=True)
def _preflight_first_and_snapshot():
    """Run verify_data.py preflight before any other test; snapshot inputs.

    The snapshot covers ./data and ~/.asg3_manifests only. Teardown
    re-checks it, so a write by any test in this session fails loudly.
    """
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_data.py")],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, (
        f"verify_data.py preflight failed first (rc={proc.returncode}):\n"
        f"{proc.stdout}\n{proc.stderr}"
    )
    assert "PASS" in proc.stdout
    before = {"data": _snapshot(DATA_DIR), "manifests": _snapshot(MANIFEST_DIR)}
    yield before
    after = {"data": _snapshot(DATA_DIR), "manifests": _snapshot(MANIFEST_DIR)}
    assert after == before, (
        "tests must never write to ./data or ~/.asg3_manifests; snapshot changed:\n"
        f"before={before}\nafter={after}"
    )


@pytest.fixture(scope="session")
def train() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "train.csv")


@pytest.fixture(scope="session")
def test() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "test.csv")


@pytest.fixture(scope="session")
def sample() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sample_submission.csv")


# --- preflight -----------------------------------------------------------

def test_verify_data_preflight_passes():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_data.py")],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout


# --- schemas on ./data ---------------------------------------------------

@pytest.mark.parametrize("name", ["train.csv", "test.csv", "sample_submission.csv"])
def test_exact_column_names(name):
    df = pd.read_csv(DATA_DIR / name)
    assert list(df.columns) == EXPECTED_CSVS[name], (
        f"{name} columns {list(df.columns)} != expected {EXPECTED_CSVS[name]}"
    )


@pytest.mark.parametrize("name", ["train.csv", "test.csv", "sample_submission.csv"])
def test_nonempty_rows_and_no_all_nan_columns(name):
    path = DATA_DIR / name
    assert path.stat().st_size > 0
    df = pd.read_csv(path)
    assert len(df) > 0, f"{name} has no rows"
    all_nan = [c for c in df.columns if df[c].isna().all()]
    assert all_nan == [], f"{name} has all-NaN columns: {all_nan}"


@pytest.mark.parametrize("name", ["train.csv", "test.csv", "sample_submission.csv"])
def test_no_duplicate_ids(name):
    df = pd.read_csv(DATA_DIR / name)
    assert "id" in df.columns
    assert not df["id"].duplicated().any(), f"{name} has duplicate id values"
    assert df["id"].notna().all()


def test_test_sample_id_alignment_exact(test, sample):
    assert list(test.columns[:1]) == ["id"] and list(sample.columns) == ["id", "quality"]
    # Exact alignment: same ids, same order, same length.
    assert test["id"].tolist() == sample["id"].tolist()
    assert len(test) == len(sample)


def test_finite_numeric_features(train, test):
    for name, df in (("train", train), ("test", test)):
        feature_cols = [c for c in df.columns if c != "id"]
        for col in feature_cols:
            series = pd.to_numeric(df[col], errors="raise")
            values = series.to_numpy(dtype=np.float64)
            assert np.isfinite(values).all(), f"{name}[{col!r}] has non-finite values"
    # id columns are finite integers as well.
    for name, df in (("train", train), ("test", test)):
        assert np.isfinite(df["id"].to_numpy(dtype=np.float64)).all(), name


def test_train_quality_inspection_logged(train, caplog):
    """Log actual train['quality'] min/max/dtype/value_counts (no hardcoding)."""
    q = train["quality"]
    assert q.notna().all(), "train quality contains NaN"
    numeric = pd.to_numeric(q, errors="raise")
    assert (numeric == numeric.round()).all(), "train quality is not integer-valued"
    counts = numeric.value_counts().sort_index()
    payload = {int(k): int(v) for k, v in counts.items()}
    logger.info(
        "train[quality] min=%s max=%s dtype=%s value_counts=%s",
        int(numeric.min()), int(numeric.max()), q.dtype, payload,
    )
    with caplog.at_level(logging.INFO, logger=__name__):
        # Re-log inside the capture context so the assertion is explicit.
        logger.info(
            "train[quality] min=%s max=%s dtype=%s value_counts=%s",
            int(numeric.min()), int(numeric.max()), q.dtype, payload,
        )
    text = caplog.text
    assert "train[quality]" in text
    assert f"min={int(numeric.min())}" in text
    assert f"max={int(numeric.max())}" in text
    assert str(q.dtype) in text
    for label, count in payload.items():
        assert f"{label}: {count}" in text or f"{label}={count}" in text or str(count) in text


# --- frozen metric: actual label range + validation ----------------------

def test_metrics_qwk_handles_actual_train_label_range(train):
    """Sanity: frozen QWK handles the file's real labels/dtype before locking.

    train.csv quality arrives as integer-valued floats; the wrapper must
    accept it, produce 1.0 for perfect predictions, and a finite score
    for a constant majority prediction -- for whatever range the file
    actually contains (derived here, never hardcoded).
    """
    y = train["quality"]  # pandas dtype straight from the locked file
    labels = sorted({int(v) for v in y.unique().tolist()})
    assert labels == sorted({int(v) for v in pd.to_numeric(y).unique().tolist()})
    assert metrics_qwk.quadratic_weighted_kappa(y, y) == pytest.approx(1.0)
    assert metrics_qwk.quadratic_weighted_kappa(y, y, labels=labels) == pytest.approx(1.0)
    majority = np.full(len(y), int(pd.to_numeric(y).mode().iloc[0]), dtype=np.int64)
    score = metrics_qwk.quadratic_weighted_kappa(y, majority, labels=labels)
    assert np.isfinite(score)
    logger.info("actual-label-range sanity: labels=%s majority QWK=%s", labels, score)


def test_metrics_qwk_is_range_agnostic():
    # Narrow subset and sparse extremes both score perfectly with explicit labels.
    for labels, y in (([3, 8], [3, 8, 3, 8]), ([0, 10], [0, 10, 10, 0])):
        assert metrics_qwk.qwk(y, y, labels=labels) == pytest.approx(1.0)
        assert metrics_qwk.qwk(y, y) == pytest.approx(1.0)


def test_metrics_qwk_rejects_invalid_labels():
    with pytest.raises(ValueError):
        metrics_qwk.qwk([1, 2, 3], [1, 2])  # length mismatch
    with pytest.raises(ValueError):
        metrics_qwk.qwk([1.5, 2.0], [1, 2])  # non-integer float
    with pytest.raises(ValueError):
        metrics_qwk.qwk([1, float("nan")], [1, 2])  # NaN
    with pytest.raises((TypeError, ValueError)):
        metrics_qwk.qwk(["1", "2"], [1, 2])  # strings are not silently coerced
    with pytest.raises(ValueError):
        metrics_qwk.evaluate_out_of_fold([], [])  # empty


def test_evaluate_out_of_fold_perfect_and_per_fold(train):
    y = train["quality"].to_numpy()
    folds = np.arange(len(y)) % 5
    out = metrics_qwk.evaluate_out_of_fold(y, y.copy(), fold_ids=folds)
    assert out["qwk"] == pytest.approx(1.0)
    assert out["n"] == len(y)
    assert set(out["fold_qwk"].keys()) == {0, 1, 2, 3, 4}
    assert all(v == pytest.approx(1.0) for v in out["fold_qwk"].values())
    assert sum(out["fold_n"].values()) == len(y)


def test_paired_bootstrap_deterministic(train):
    labels = sorted({int(v) for v in train["quality"].unique().tolist()})
    y_true = np.tile(np.asarray(labels, dtype=np.int64), 40)
    pred_a = y_true.copy()  # perfect
    pred_b = np.full_like(y_true, labels[len(labels) // 2])  # constant
    folds = np.tile(np.arange(4), len(y_true) // 4)
    kwargs = dict(fold_ids=folds, n_resamples=50, seed=42, labels=labels)
    r1 = metrics_qwk.paired_bootstrap_qwk_difference(y_true, pred_a, pred_b, **kwargs)
    r2 = metrics_qwk.paired_bootstrap_qwk_difference(y_true, pred_a, pred_b, **kwargs)
    assert r1["point_estimate"] == pytest.approx(r1["qwk_a"] - r1["qwk_b"])
    assert r1["point_estimate"] == pytest.approx(1.0 - r1["qwk_b"])
    assert r1["ci_low"] <= r1["point_estimate"] <= r1["ci_high"]
    assert (r1["ci_low"], r1["ci_high"]) == (r2["ci_low"], r2["ci_high"])
    assert np.array_equal(r1["bootstrap_deltas"], r2["bootstrap_deltas"])
    assert len(r1["bootstrap_deltas"]) == 50
    assert set(r1["per_fold_deltas"].keys()) == {0, 1, 2, 3}
    for fold in (0, 1, 2, 3):
        assert r1["per_fold_deltas"][fold] == pytest.approx(
            r1["per_fold_qwk_a"][fold] - r1["per_fold_qwk_b"][fold]
        )


# --- dummy baseline end-to-end (temp dir only) ---------------------------

def test_dummy_baseline_end_to_end(tmp_path, train, test, sample):
    before_data = _snapshot(DATA_DIR)
    before_manifests = _snapshot(MANIFEST_DIR)

    majority = int(pd.to_numeric(train["quality"]).mode().iloc[0])
    dummy = pd.DataFrame(
        {
            "id": test["id"].astype(sample["id"].dtype),
            "quality": pd.Series(majority, index=test.index).astype(sample["quality"].dtype),
        }
    )
    out_path = tmp_path / "dummy_submission.csv"
    dummy.to_csv(out_path, index=False)
    assert out_path.is_file()

    produced = pd.read_csv(out_path)
    assert produced.shape == sample.shape
    assert list(produced.columns) == list(sample.columns)
    assert produced["id"].tolist() == sample["id"].tolist() == test["id"].tolist()
    assert str(produced["id"].dtype) == str(sample["id"].dtype)
    assert str(produced["quality"].dtype) == str(sample["quality"].dtype)
    assert np.isfinite(produced["quality"].to_numpy(dtype=np.float64)).all()

    # Finite baseline QWK of the same majority predictor on train.
    baseline_pred = np.full(len(train), majority, dtype=np.int64)
    baseline_qwk = metrics_qwk.quadratic_weighted_kappa(train["quality"], baseline_pred)
    assert np.isfinite(baseline_qwk)
    logger.info("dummy majority=%s baseline train QWK=%s", majority, baseline_qwk)

    # The reusable gate (single root entry point) passes in a subprocess.
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "validate_submission.py"),
         "--submission", str(out_path),
         "--sample-sub", str(DATA_DIR / "sample_submission.csv"),
         "--test", str(DATA_DIR / "test.csv")],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "PASS" in proc.stdout

    # Gate logic imported directly agrees.
    result = gate.validate_submission(
        out_path, DATA_DIR / "sample_submission.csv", DATA_DIR / "test.csv"
    )
    assert result.ok, result.failures

    # Negative gate check: shuffled ids must fail (gate is not a rubber stamp).
    bad = dummy.sample(frac=1.0, random_state=0).reset_index(drop=True)
    bad_path = tmp_path / "bad_submission.csv"
    bad.to_csv(bad_path, index=False)
    bad_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "validate_submission.py"),
         "--submission", str(bad_path),
         "--sample-sub", str(DATA_DIR / "sample_submission.csv"),
         "--test", str(DATA_DIR / "test.csv")],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert bad_proc.returncode == 1, bad_proc.stdout + bad_proc.stderr

    assert _snapshot(DATA_DIR) == before_data
    assert _snapshot(MANIFEST_DIR) == before_manifests


def test_gate_rejects_float_quality(tmp_path, test, sample):
    floaty = pd.DataFrame(
        {"id": test["id"], "quality": np.full(len(test), 5.0)}
    )
    path = tmp_path / "float_quality.csv"
    floaty.to_csv(path, index=False)
    result = gate.validate_submission(
        path, DATA_DIR / "sample_submission.csv", DATA_DIR / "test.csv"
    )
    assert not result.ok
    assert any("integer dtype" in f for f in result.failures)
