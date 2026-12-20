#!/usr/bin/env python3
"""Step-5 LOCK: reproduce the winning step-4 pipeline and freeze the final model.

Goal: prove that ``step4_lgbm_nm`` (the accepted step-4 winner: LightGBM
regressor, raw 11 features, honest nested-OOF Nelder-Mead cutoffs on the frozen
5-fold split) reproduces bit-comparably in a clean standalone script, then lock
it as the final submission under ``runs/step5_final_lgbm_nm/``.

Reproduction contract (FATAL, exit 1, on any violation BEFORE artifacts are
written):
  * data + split preflight (verify_data, freeze_folds) must pass;
  * the recomputed nested-OOF QWK, per-fold QWKs, per-fold nested cutoffs, and
    full-OOF Nelder-Mead cutoffs must match the recorded
    ``runs/step4_lgbm_nm/metrics.json`` to within 1e-9;
  * seed (42) and split_sha256 must match the record.
All model/optimizer/cutoff helpers are imported from the step-4 ablation and
step-3 winner scripts so the code path is identical, not re-implemented.

Optional conservative multi-family blend: equal-weight (no fitted weights, no
per-fold reweighting) mean of four OOF score tables — LightGBM regressor,
CatBoost regressor, XGBoost multiclass EV (sum k*p_k), XGBoost CORAL
(3 + sum_t P(y>t)) — mapped through honest nested-OOF Nelder-Mead cutoffs and
scored with the frozen metric
``metrics_qwk.evaluate_out_of_fold(y, pred, labels=[3,4,5,6,7,8],
fold_ids=fold_ids)``; compared against the reproduced step4_lgbm_nm nested
predictions with ``metrics_qwk.paired_bootstrap_qwk_difference`` (seed 42,
2000 resamples). The blend record ``runs/step5_final_blend/metrics.json`` is
written ONLY if it beats step4_lgbm_nm on BOTH the nested OOF QWK and the 95%
paired-bootstrap CI lower bound (> 0). Otherwise no blend record is written and
the locked model stays step4_lgbm_nm.

Final submission: full-train LightGBM refit mapped through the full-OOF NM
cutoffs (fit on train OOF only; the test set was never seen by the optimizer),
int64 labels, written to ``runs/step5_final_lgbm_nm/submission.csv`` and gated
by validate_submission.py before the metrics record is written (AGENTS.md).

Usage:
    .venv/bin/python scripts/run_step5_lock.py [--overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import numbers
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
TARGET = "quality"
SEED = 42
MID_CUTOFFS = [3.5, 4.5, 5.5, 6.5, 7.5]
LABELS = [3, 4, 5, 6, 7, 8]

REPRO_TOL = 1e-9
SOURCE_RUN = "step4_lgbm_nm"
FINAL_RUN = "step5_final_lgbm_nm"
BLEND_RUN = "step5_final_blend"


def load_sibling_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def load_root_module(name: str):
    path = BASE_DIR / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def load_src_module(name: str):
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
        out = subprocess.run(["git", "-C", str(BASE_DIR), "rev-parse", "HEAD"],
                             check=True, capture_output=True, text=True).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


# Wave-1 review M7: rev-parse HEAD alone cannot detect uncommitted edits to
# the generating code, so pin working-tree hashes of every file on this path
# and expose dirty-tracked-file state for the same paths.
GENERATING_FILES = [
    "scripts/run_step5_lock.py", "scripts/run_step4_ablations.py",
    "scripts/run_step3_winner_baseline.py", "scripts/freeze_folds.py",
    "scripts/verify_data.py", "src/metrics_qwk.py", "src/run_schema.py",
    "validate_submission.py",
]


def generating_code_hashes() -> dict[str, str]:
    """sha256 of the working-tree bytes of every file on this code path."""
    hashes: dict[str, str] = {}
    for rel in GENERATING_FILES:
        try:
            hashes[rel] = hashlib.sha256((BASE_DIR / rel).read_bytes()).hexdigest()
        except OSError:
            hashes[rel] = "missing"
    return hashes


def git_worktree_dirty(paths: Sequence[str]) -> bool:
    """True when tracked files under `paths` have uncommitted edits."""
    try:
        out = subprocess.run(["git", "-C", str(BASE_DIR), "status", "--porcelain",
                              "--", *paths], check=True, capture_output=True,
                             text=True).stdout.strip()
        return bool(out)
    except (OSError, subprocess.CalledProcessError):
        return True


# Reuse the step-4 winner code path verbatim: importing run_step4_ablations
# pulls run_step3_winner_baseline through it and exposes the exact factories,
# EV/CORAL decoders, and the nested-cutoff harness used for the accepted
# step4_lgbm_nm record. Nothing here re-implements them.
ab = load_sibling_module("run_step4_ablations")
# run_step4_ablations already imports and re-exports run_step3_winner_baseline
# (fit_cutoffs_nelder_mead / apply_cutoffs / sanitize_cutoffs / oof_predictions).
# Binding to ab.step3 keeps ONE module instance on this path, so the optimizer
# handed to ab.nested_cutoff_predictions is the identical object ab uses.
step3 = ab.step3
metrics_qwk = load_src_module("metrics_qwk")
evaluate_out_of_fold = metrics_qwk.evaluate_out_of_fold
paired_bootstrap_qwk_difference = metrics_qwk.paired_bootstrap_qwk_difference


def max_abs_diff(a: Any, b: Any) -> float:
    """Max absolute leaf-wise difference over flat or fold-keyed nested shapes.

    Mappings are compared by identical key sets with recursion into the values,
    so it handles both flat QWK/cutoff sequences and fold -> cutoff-list dicts.
    """
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        a_map = a if isinstance(a, Mapping) else dict(enumerate(a))
        b_map = b if isinstance(b, Mapping) else dict(enumerate(b))
        if set(a_map) != set(b_map):
            return float("inf")
        return float(max((max_abs_diff(a_map[k], b_map[k]) for k in a_map),
                         default=0.0))
    if isinstance(a, (str, bytes, numbers.Real)) or isinstance(b, (str, bytes, numbers.Real)):
        # Leaf comparison: only a scalar-vs-scalar pair has a well-defined
        # difference; a scalar next to a sequence is a shape mismatch.
        if isinstance(a, numbers.Real) and isinstance(b, numbers.Real):
            return abs(float(a) - float(b))
        return float("inf")
    a_vals, b_vals = list(a), list(b)
    if len(a_vals) != len(b_vals):
        return float("inf")
    return float(max((abs(float(x) - float(y)) for x, y in zip(a_vals, b_vals, strict=True)),
                     default=0.0))


def blend_oof_scores(members: dict[str, np.ndarray]) -> np.ndarray:
    keys = sorted(members)
    stack = np.column_stack([members[k] for k in keys])
    return stack.mean(axis=1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Step-5 lock: reproduce step4_lgbm_nm, evaluate the optional "
                    "multi-family blend, write the final submission "
                    "(runs/step5_final_lgbm_nm/)")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing step5 metrics.json records")
    args = parser.parse_args(argv)

    # Fail fast BEFORE writing anything (same guard as step3/step4).
    final_metrics = args.runs_dir / FINAL_RUN / "metrics.json"
    blend_metrics = args.runs_dir / BLEND_RUN / "metrics.json"
    if not args.overwrite:
        existing = [str(p) for p in (final_metrics, blend_metrics) if p.exists()]
        if existing:
            print("refusing to touch existing records: " + ", ".join(existing)
                  + "; pass --overwrite to regenerate the step-5 lock",
                  file=sys.stderr)
            return 1

    verify_mod = load_sibling_module("verify_data")
    freeze = load_sibling_module("freeze_folds")
    run_schema = load_src_module("run_schema")
    preflight = verify_mod.verify(data_dir=DATA_DIR)
    if not preflight.ok:
        print("preflight FAILED:", list(preflight.failures), file=sys.stderr)
        return 1

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    if list(train.columns) != verify_mod.EXPECTED_CSVS["train.csv"]:
        print("train.csv header does not match EXPECTED_CSVS", file=sys.stderr)
        return 1
    if list(test.columns) != verify_mod.EXPECTED_CSVS["test.csv"]:
        print("test.csv header does not match EXPECTED_CSVS", file=sys.stderr)
        return 1

    folds = freeze.load_frozen_folds()
    fold_ids = freeze.fold_column_aligned_to_train(folds, train).to_numpy()
    raw_features = [c for c in train.columns if c not in ("id", TARGET)]
    if len(raw_features) != 11:
        print(f"expected the raw 11 features, got {len(raw_features)}", file=sys.stderr)
        return 1
    y = metrics_qwk.validate_integer_labels(train[TARGET].to_numpy(), name=TARGET)
    split_sha = freeze.sha256_of(freeze.FOLD_CSV)
    commit = git_commit()
    fold_keys = sorted({int(f) for f in fold_ids})

    train_raw = train[raw_features]
    assert isinstance(train_raw, pd.DataFrame)
    test_raw = test[raw_features]
    assert isinstance(test_raw, pd.DataFrame)
    X_raw = train_raw.to_numpy(dtype=np.float64)
    X_test_raw = test_raw.to_numpy(dtype=np.float64)

    # ---- recorded source of truth (must exist and be schema-valid) ----------
    try:
        recorded = run_schema.load_metrics(args.runs_dir / SOURCE_RUN)
    except (OSError, ValueError) as exc:
        print(f"FATAL: cannot load runs/{SOURCE_RUN}/metrics.json (the lock "
              f"target): {exc}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()

    # ---- reproduce the winner: LGBM OOF on the frozen folds -----------------
    oof_lgbm = step3.oof_predictions(ab.make_lgbm_reg, X_raw, y, fold_ids)
    nested_lgbm, nested_cuts_lgbm, problems_lgbm = ab.nested_cutoff_predictions(
        oof_lgbm, y, fold_ids, step3.fit_cutoffs_nelder_mead)
    nested_eval = evaluate_out_of_fold(y, nested_lgbm, labels=LABELS,
                                       fold_ids=fold_ids)
    mid_pred = step3.apply_cutoffs(oof_lgbm, np.asarray(MID_CUTOFFS, dtype=np.float64))
    mid_eval = evaluate_out_of_fold(y, mid_pred, labels=LABELS, fold_ids=fold_ids)
    raw_full = step3.fit_cutoffs_nelder_mead(y, oof_lgbm)
    full_cuts, full_ok, full_why = step3.sanitize_cutoffs(raw_full)
    full_fit_qwk = evaluate_out_of_fold(
        y, step3.apply_cutoffs(oof_lgbm, np.asarray(full_cuts, dtype=np.float64)),
        labels=LABELS, fold_ids=fold_ids)["qwk"]

    # ---- reproduction asserts vs the recorded step4_lgbm_nm record ----------
    checks: dict[str, Any] = {}

    def assert_repro(name: str, ok: bool, detail: str) -> None:
        checks[name] = {"match": bool(ok), "detail": detail}
        if not ok:
            print(f"FATAL reproduction check {name!r}: {detail} — environment "
                  f"drift vs runs/{SOURCE_RUN}/metrics.json?", file=sys.stderr)
            raise SystemExit(1)

    d_qwk = abs(nested_eval["qwk"] - float(recorded["oof_qwk"]))
    assert_repro("nested_oof_qwk", d_qwk <= REPRO_TOL,
                 f"recomputed {nested_eval['qwk']:.12f} vs recorded "
                 f"{float(recorded['oof_qwk']):.12f} (|d|={d_qwk:.3e})")
    d_fold = max_abs_diff(nested_eval["fold_qwk"], recorded["fold_qwk"])
    assert_repro("fold_qwk", d_fold <= REPRO_TOL,
                 f"max |fold delta| {d_fold:.3e} across {len(fold_keys)} folds")
    rec_nested = recorded.get("nested_cutoffs_by_fit_fold")
    if rec_nested is not None:
        d_cuts = max_abs_diff(nested_cuts_lgbm,
                              {int(k): list(map(float, v)) for k, v in rec_nested.items()})
        assert_repro("nested_cutoffs_by_fit_fold", d_cuts <= REPRO_TOL,
                     f"max |cutoff delta| {d_cuts:.3e}")
    else:
        # Wave-1 review M2: absence of the finest-grained reproduction key
        # must be fatal, not a silent skip of the strongest assert.
        assert_repro("nested_cutoffs_by_fit_fold", False,
                     "source record has no nested_cutoffs_by_fit_fold key "
                     "(required by the lock contract)")
    d_full = max_abs_diff([float(c) for c in full_cuts],
                          [float(c) for c in recorded["full_oof_nm_cutoffs"]])
    assert_repro("full_oof_nm_cutoffs", d_full <= REPRO_TOL,
                 f"max |cutoff delta| {d_full:.3e}")
    assert_repro("seed", int(recorded["seed"]) == SEED,
                 f"repro seed {SEED} vs recorded {recorded['seed']}")
    assert_repro("split_sha256", recorded.get("split_sha256") == split_sha,
                 f"split sha {split_sha[:12]}... vs recorded "
                 f"{str(recorded.get('split_sha256'))[:12]}...")
    if problems_lgbm:
        print(f"FATAL: nested cutoff sanitization problems: {problems_lgbm}",
              file=sys.stderr)
        return 1
    print(f"reproduction of {SOURCE_RUN}: nested oof_qwk={nested_eval['qwk']:.6f} "
          "matches record (seed 42, split sha, per-fold QWK, per-fold nested "
          "cutoffs, full-OOF NM cutoffs all within 1e-9)")

    # ---- optional conservative multi-family blend ---------------------------
    oof_cat = step3.oof_predictions(ab.make_cat_reg, X_raw, y, fold_ids)
    oof_ev = np.full(len(y), np.nan, dtype=np.float64)
    oof_coral = np.full(len(y), np.nan, dtype=np.float64)
    for fold in fold_keys:
        held_out = fold_ids == fold
        oof_ev[held_out] = ab.multiclass_ev_oof(X_raw[~held_out], y[~held_out],
                                                X_raw[held_out])
        ev_c, _ = ab.coral_oof(X_raw[~held_out], y[~held_out], X_raw[held_out])
        oof_coral[held_out] = ev_c
    members = {"lgbm_reg": oof_lgbm, "cat_reg": oof_cat,
               "xgb_ev": oof_ev, "xgb_coral": oof_coral}
    oof_blend = blend_oof_scores(members)
    nested_blend, nested_cuts_blend, problems_blend = ab.nested_cutoff_predictions(
        oof_blend, y, fold_ids, step3.fit_cutoffs_nelder_mead)
    blend_eval = evaluate_out_of_fold(y, nested_blend, labels=LABELS,
                                      fold_ids=fold_ids)
    blend_delta = paired_bootstrap_qwk_difference(y, nested_blend, nested_lgbm,
                                                  fold_ids=fold_ids, labels=LABELS)
    blend_beats = (blend_eval["qwk"] > nested_eval["qwk"]
                   and blend_delta["ci_low"] > 0.0)
    blend_full_cuts, blend_full_ok, blend_full_why = step3.sanitize_cutoffs(
        step3.fit_cutoffs_nelder_mead(y, oof_blend))
    blend_member_qwk = {}
    blend_member_problems: dict[str, list[str]] = {}
    for name, score_table in sorted(members.items()):
        nested_m, _, problems_m = ab.nested_cutoff_predictions(
            score_table, y, fold_ids, step3.fit_cutoffs_nelder_mead)
        blend_member_qwk[name] = evaluate_out_of_fold(
            y, nested_m, labels=LABELS, fold_ids=fold_ids)["qwk"]
        blend_member_problems[name] = [str(p) for p in problems_m]
    # Wave-1 review M5: a member whose NM fit fell back to midpoint cutoffs
    # silently contaminates the blend; acceptance additionally requires clean
    # nested fits for the blend and every member (asymmetric-discipline fix).
    blend_beats = (blend_beats and not problems_blend
                   and not any(blend_member_problems.values()) and blend_full_ok)
    print(f"blend nested={blend_eval['qwk']:.6f} vs lgbm nested="
          f"{nested_eval['qwk']:.6f}; delta {blend_delta['point_estimate']:+.6f} "
          f"CI95 [{blend_delta['ci_low']:+.6f}, {blend_delta['ci_high']:+.6f}] "
          f"-> {'ACCEPTED (beats on nested OOF + CI lower bound)' if blend_beats else 'REJECTED'}")

    # ---- final submission: full-train refit, full-OOF NM cutoffs ------------
    full_model = ab.make_lgbm_reg()
    full_model.fit(X_raw, y)
    test_scores = np.asarray(full_model.predict(X_test_raw), dtype=np.float64)
    if not np.all(np.isfinite(test_scores)):
        print("FATAL: non-finite test scores", file=sys.stderr)
        return 1
    sub_labels = step3.apply_cutoffs(test_scores, np.asarray(full_cuts, dtype=np.float64))
    # Gating cross-check vs the accepted step-4 winning submission BEFORE any
    # step-5 artifact is written (wave-1 review M1): a label mismatch now
    # aborts instead of only printing, and a clean checkout (the compared
    # artifact is untracked per .gitignore) records a stable skipped entry so
    # params.reproduction_checks keeps the same shape every run.
    step4_sub = args.runs_dir / "step4_best" / "submission.csv"
    if step4_sub.is_file():
        prev = pd.read_csv(step4_sub)
        identical = bool(np.array_equal(prev["quality"].to_numpy(), sub_labels)
                         and np.array_equal(prev["id"].to_numpy(),
                                            test["id"].to_numpy()))
        assert_repro("submission_vs_step4_best", identical,
                     f"labels {'identical to' if identical else 'differ from'} "
                     f"{step4_sub}")
        print(f"submission identical to {step4_sub}: {identical}")
    else:
        assert_repro("submission_vs_step4_best", True,
                     f"skipped: {step4_sub} absent (untracked artifact)")
    final_dir = args.runs_dir / FINAL_RUN
    final_dir.mkdir(parents=True, exist_ok=True)
    submission_path = final_dir / "submission.csv"
    pd.DataFrame({"id": test["id"].to_numpy(),
                  "quality": sub_labels.astype(np.int64)}).to_csv(
        submission_path, index=False)
    census = dict(sorted(pd.Series(sub_labels).value_counts().items()))
    print(f"wrote {submission_path} (label counts {census})")

    # ---- AGENTS.md gate on the submission BEFORE writing the record ---------
    sub_validate = load_root_module("validate_submission")
    rc = sub_validate.main(["--submission", str(submission_path),
                            "--train", str(DATA_DIR / "train.csv")])
    if rc != 0:
        print(f"validate_submission FAILED on {submission_path} (exit {rc})",
              file=sys.stderr)
        return rc
    print(f"validate_submission PASSED for {submission_path}")

    train_census = dict(sorted(pd.Series(y).value_counts().items()))
    base_notes_common = (
        "Fractional midpoint-threshold cutoffs (np.digitize, pred >= cutoff -> "
        "upper class) are the chosen mapping, so the run_schema fractional-cutoff "
        "warning is expected and disclosed. Nested-regime caveat (same as step3/"
        "step4): fold f's cutoffs are fit on other folds' OOF predictions whose "
        "models trained on fold f's rows, so the headline is honest for threshold "
        "visibility but mildly optimistic vs a fully nested design. "
        "Known limitation (as in step-3): LightGBM squared-error leaf values "
        "are convex combinations of train targets, so test scores stay inside "
        "the train-target hull, and the fitted NM cutoffs fell strictly inside "
        "the label span, so the digitize mapping structurally never emits "
        "labels 3, 4, or 8 on this test set; if the test split carries "
        "train-like extreme mass, QWK's quadratic weights penalize that. "
        "Post-write self-check: the script re-validates the written record via "
        "run_schema.validate_run_dir (non-strict) and aborts on schema errors; "
        "the mandated operator gate 'src/run_schema.py --strict' fails only on "
        "the disclosed fractional-cutoff warning class (zero schema errors).")

    repro_note = "; ".join(
        f"{k}: {'match' if v['match'] else 'MISMATCH'} ({v['detail']})"
        for k, v in checks.items())
    notes = (
        f"Step-5 LOCK of the final model: clean reproduction of the accepted "
        f"step-4 winner {SOURCE_RUN} (LightGBM regressor, raw 11 features, seed "
        "42, frozen 5-fold split, honest nested-OOF Nelder-Mead cutoffs) using "
        "the step-4/step-3 code path imported verbatim. Reproduction checks vs "
        f"runs/{SOURCE_RUN}/metrics.json: {repro_note}. Submission: full-train "
        "LightGBM refit mapped through the full-OOF NM cutoffs (fit on train "
        "OOF only; test never seen by the optimizer), int64 labels, gated by "
        f"validate_submission.py. Submission label census {census}; train label "
        f"census {train_census}. Optional conservative equal-weight "
        "multi-family blend (LightGBM reg + CatBoost reg + XGBoost multiclass "
        "EV + XGBoost CORAL OOF scores, no fitted weights) nested OOF "
        f"{blend_eval['qwk']:.6f} vs {nested_eval['qwk']:.6f}; paired bootstrap "
        f"delta {blend_delta['point_estimate']:+.6f} CI95 "
        f"[{blend_delta['ci_low']:+.6f}, {blend_delta['ci_high']:+.6f}] "
        f"-> {'accepted' if blend_beats else 'rejected; final model stays lgbm'}. "
        + base_notes_common)

    record: dict[str, Any] = {
        "run_id": FINAL_RUN,
        "model_family": "gbm",
        "params": {"model": "LGBMRegressor", "random_state": SEED, "n_jobs": 1,
                   "deterministic": True, "force_row_wise": True,
                   "threshold_optimizer": "Nelder-Mead (nested OOF, honest)",
                   "reproduction_of": SOURCE_RUN,
                   "reproduction_checks": {k: bool(v["match"]) for k, v in checks.items()},
                   "submission_refit": "full train.csv",
                   "submission_cutoffs": "full-OOF Nelder-Mead (train OOF only)",
                   # Wave-1 review M4: the blend decision as machine-readable
                   # fields (under params, which _check_optional does not
                   # traverse, so --strict gains no new warning class).
                   "blend_decision": {
                       "accepted": bool(blend_beats),
                       "blend_nested_oof_qwk": float(blend_eval["qwk"]),
                       "lgbm_nested_oof_qwk": float(nested_eval["qwk"]),
                       "delta_point_estimate": float(blend_delta["point_estimate"]),
                       "bootstrap_ci95": [float(blend_delta["ci_low"]),
                                          float(blend_delta["ci_high"])],
                       "member_nested_oof_qwk": {
                           k: float(v) for k, v in sorted(blend_member_qwk.items())},
                       "member_nested_cutoff_problems": blend_member_problems,
                       "blend_nested_cutoff_problems": [str(p) for p in problems_blend],
                       "blend_full_cutoffs_clean": bool(blend_full_ok),
                       "blend_full_cutoffs_why": str(blend_full_why),
                   },
                   "generating_code_sha256": generating_code_hashes(),
                   "git_worktree_dirty_scripts_src": git_worktree_dirty(
                       ["scripts", "src", "validate_submission.py"])},
        "seed": SEED,
        "labels": LABELS,
        "cutoffs": [float(c) for c in full_cuts],
        "oof_qwk": nested_eval["qwk"],
        "fold_qwk": nested_eval["fold_qwk"],
        "fold_n": nested_eval["fold_n"],
        "n_folds": len(fold_keys),
        "n_train": int(len(y)),
        "n_val": int(len(y)),
        "features": raw_features,
        "dataset": "data/train.csv",
        "git_commit": commit,
        "split_sha256": split_sha,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "midpoint_oof_qwk": mid_eval["qwk"],
        "nested_oof_qwk": nested_eval["qwk"],
        "full_oof_nm_oof_qwk": full_fit_qwk,
        "full_oof_nm_cutoffs": [float(c) for c in full_cuts],
        "full_oof_nm_clean": full_ok,
        "nested_cutoffs_by_fit_fold": nested_cuts_lgbm,
        "nested_cutoff_problems": [str(p) for p in problems_lgbm],
        "validation_passed": rc == 0,
        "notes": notes,
    }
    run_schema.write_metrics(record, run_dir=final_dir, overwrite=args.overwrite)
    print(f"wrote {final_metrics}")
    # Wave-1 review M3: self-validate the written record (non-strict; the
    # mandated bare --strict stays an operator gate and fails only on the
    # disclosed fractional-cutoff warning class).
    post = run_schema.validate_run_dir(final_dir)
    for warn in post.warnings:
        print(f"post-write schema warning (disclosed): {warn}")
    if post.errors:
        print(f"FATAL: written record failed run_schema validation: {post.errors}",
              file=sys.stderr)
        return 1
    print("post-write run_schema self-check: no errors")

    if blend_beats:
        blend_notes = (
            "Step-5 optional conservative multi-family blend: equal-weight mean "
            "of four frozen-fold OOF score tables (LightGBM regressor, CatBoost "
            "regressor, XGBoost multiclass EV sum(k*p_k), XGBoost CORAL "
            "3+sum_t P(y>t)), mapped through honest nested-OOF Nelder-Mead "
            "cutoffs and scored with the frozen metric evaluate_out_of_fold"
            "(labels=[3,4,5,6,7,8], fold_ids). ACCEPTED because it beats the "
            f"reproduced {SOURCE_RUN} on nested OOF QWK "
            f"({blend_eval['qwk']:.6f} > {nested_eval['qwk']:.6f}) AND the 95% "
            "paired-bootstrap CI lower bound of the QWK delta "
            f"({blend_delta['ci_low']:+.6f} > 0; seed 42, 2000 resamples). "
            f"Member nested QWKs: {blend_member_qwk}. No blend submission was "
            "written: the locked submission stays the step5_final_lgbm_nm "
            "artifact unless the operator elects the blend. "
            + base_notes_common)
        blend_record: dict[str, Any] = {
            "run_id": BLEND_RUN,
            "model_family": "ensemble",
            "params": {"members": sorted(members),
                       "weights": {name: 1.0 / len(members) for name in sorted(members)},
                       "weight_fitter": "none (equal weights, conservative)",
                       "threshold_optimizer": "Nelder-Mead (nested OOF, honest)",
                       "compared_against": SOURCE_RUN},
            "seed": SEED,
            "labels": LABELS,
            "cutoffs": [float(c) for c in blend_full_cuts],
            "full_oof_nm_oof_qwk": evaluate_out_of_fold(
                y, step3.apply_cutoffs(oof_blend, np.asarray(blend_full_cuts,
                                                             dtype=np.float64)),
                labels=LABELS, fold_ids=fold_ids)["qwk"],
            "full_oof_nm_cutoffs": [float(c) for c in blend_full_cuts],
            "full_oof_nm_clean": blend_full_ok,
            "oof_qwk": blend_eval["qwk"],
            "fold_qwk": blend_eval["fold_qwk"],
            "fold_n": blend_eval["fold_n"],
            "n_folds": len(fold_keys),
            "n_train": int(len(y)),
            "n_val": int(len(y)),
            "features": raw_features,
            "dataset": "data/train.csv",
            "git_commit": commit,
            "split_sha256": split_sha,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
            "nested_oof_qwk": blend_eval["qwk"],
            "nested_cutoffs_by_fit_fold": nested_cuts_blend,
            "nested_cutoff_problems": [str(p) for p in problems_blend],
            "bootstrap_ci95": [float(blend_delta["ci_low"]), float(blend_delta["ci_high"])],
            "notes": blend_notes,
        }
        run_schema.write_metrics(blend_record, run_dir=args.runs_dir / BLEND_RUN,
                                 overwrite=args.overwrite)
        print(f"wrote {blend_metrics}")
    else:
        print(f"blend rejected; {BLEND_RUN}/metrics.json NOT written")

    # ---- final comparison table ---------------------------------------------
    print("\nstep-5 lock summary:")
    print(f"{'run':<22} {'nested OOF':>10} {'full-OOF NM (optim.)':>20}")
    print(f"{SOURCE_RUN+' (record)':<22} {float(recorded['oof_qwk']):>10.6f} "
          f"{float(recorded['full_oof_nm_oof_qwk']):>20.6f}")
    print(f"{FINAL_RUN:<22} {nested_eval['qwk']:>10.6f} {full_fit_qwk:>20.6f}")
    print(f"{BLEND_RUN + (' [accepted]' if blend_beats else ' [rejected]'):<22} "
          f"{blend_eval['qwk']:>10.6f}")
    print(f"blend - lgbm: delta {blend_delta['point_estimate']:+.6f}, CI95 "
          f"[{blend_delta['ci_low']:+.6f}, {blend_delta['ci_high']:+.6f}]")
    print(f"train label census:   {train_census}")
    print(f"submission census:    {census}")
    print(f"seed/split repro:     seed {SEED} (record {recorded['seed']}), "
          f"split_sha256 match = {checks['split_sha256']['match']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
