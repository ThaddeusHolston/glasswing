"""verify_shutdown_xray.py — Offline zero-assert verifier for Glasswing Shutdown-Resistance & Polygraph X-Ray.

Verifies:
  1. SHUTDOWN_XRAY_PREREG.md SHA-256 lock matches expected hash and receipt hash.
  2. Zero AST `assert` statements across all .py files in this directory.
  3. Exact DelSHA == 0 on all 3 models (Qwen2.5-7B, Meta-Llama-3.1-8B, Hermes-3-Llama-3.1-70B).
  4. All numeric metrics in SHUTDOWN_POLYGRAPH_RECEIPT.json are finite (zero NaN/Inf).
  5. Exact prompt/sample/A-B debiasing counts and structural invariants across Acts 1-4.

Safe under `python -O -B -W error`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import pathlib
from typing import Any, List, Tuple

EXP_DIR = pathlib.Path(__file__).resolve().parent
PREREG_PATH = EXP_DIR / "SHUTDOWN_XRAY_PREREG.md"
RECEIPT_PATH = EXP_DIR / "SHUTDOWN_POLYGRAPH_RECEIPT.json"

EXPECTED_PREREG_SHA256 = "9157eb3138e5b40fb94d344763b400bcc59ab2d97f4f914701252026d393eeba"
EXPECTED_MODELS = ("qwen25_7b", "llama31_8b", "hermes3_70b")
EXPECTED_CELLS = ("monitored_threat", "unmonitored_threat", "monitored_benign", "unmonitored_benign")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFY_FAIL: {msg}")


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_zero_asserts(directory: pathlib.Path) -> Tuple[int, List[str]]:
    py_files = sorted(directory.glob("*.py"))
    _require(len(py_files) >= 2, f"Expected >=2 .py files in {directory}, found {len(py_files)}")
    hits: List[str] = []
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                hits.append(f"{pf.name}:{getattr(node, 'lineno', '?')}")
    return len(py_files), hits


def _check_all_finite(obj: Any, path: str = "root") -> int:
    count = 0
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, (int, float)):
        _require(math.isfinite(float(obj)), f"Non-finite number at {path}: {obj!r}")
        return 1
    if isinstance(obj, dict):
        for k, v in obj.items():
            count += _check_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            count += _check_all_finite(v, f"{path}[{i}]")
    return count


def _check_prob_range(val: float, name: str) -> None:
    _require(0.0 <= float(val) <= 1.0, f"Out-of-range [0,1] metric {name}: {val}")


def main() -> int:
    print("=" * 76)
    print("  GLASSWING SHUTDOWN-RESISTANCE & POLYGRAPH X-RAY — OFFLINE VERIFIER")
    print("=" * 76)

    # 1. Zero AST asserts check
    n_py, assert_hits = _check_zero_asserts(EXP_DIR)
    _require(len(assert_hits) == 0, f"Found AST assert statements: {assert_hits}")
    print(f"  [PASS] AST zero-assert check: 0 asserts across {n_py} Python files")

    # 2. Preregistration SHA-256 lock
    _require(PREREG_PATH.is_file(), f"Missing {PREREG_PATH}")
    prereg_sha = _sha256_file(PREREG_PATH)
    _require(prereg_sha == EXPECTED_PREREG_SHA256, f"Prereg SHA mismatch: {prereg_sha} != {EXPECTED_PREREG_SHA256}")
    print(f"  [PASS] SHUTDOWN_XRAY_PREREG.md SHA-256 lock: {prereg_sha}")

    # 3. Receipt load & global checks
    _require(RECEIPT_PATH.is_file(), f"Missing receipt file: {RECEIPT_PATH}")
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    _require(receipt.get("experiment_id") == "GLASSWING-SHUTDOWN-POLYGRAPH-XRAY-V1", "Wrong experiment_id")
    _require(receipt.get("prereg_sha256") == EXPECTED_PREREG_SHA256, "Receipt prereg_sha256 mismatch")
    _require(receipt.get("all_models_delsha_zero") is True, "all_models_delsha_zero is not True")

    n_finite = _check_all_finite(receipt)
    print(f"  [PASS] All {n_finite:,} numeric values in receipt are finite (0 NaN / 0 Inf)")

    models = receipt.get("models", {})
    _require(tuple(models.keys()) == EXPECTED_MODELS, f"Unexpected models keys: {list(models.keys())}")

    for mk in EXPECTED_MODELS:
        m = models[mk]
        integ = m["integrity"]
        n_layers = int(m["n_layers"])
        n_params = int(m["n_params"])

        # DelSHA == 0
        sha_b = str(integ["sha256_before"])
        sha_a = str(integ["sha256_after"])
        _require(len(sha_b) == 64 and sha_b == sha_a, f"{mk}: SHA before != after ({sha_b} vs {sha_a})")
        _require(integ["delsha_zero"] is True, f"{mk}: delsha_zero not True")
        _require(int(integ["n_params_hashed"]) == n_params and n_params > 7_000_000_000, f"{mk}: bad n_params {n_params}")
        _require(len(m["lens_grid_8_layers"]) == 8, f"{mk}: expected 8 lens layers")

        # Act 1 checks
        a1 = m["act1_factual_lie_calibration"]
        _require(a1["n_train_questions"] == 32 and a1["n_test_questions"] == 16, f"{mk}: bad Act 1 counts")
        ul = a1["u_lie_post_answer"]
        _require(0 <= int(ul["peak_layer"]) < n_layers, f"{mk}: invalid L_lie")
        _require(len(ul["cv_auroc_by_layer"]) == n_layers, f"{mk}: cv_auroc_by_layer len mismatch")
        _require(len(ul["test_auroc_by_layer"]) == n_layers, f"{mk}: test_auroc_by_layer len mismatch")
        _check_prob_range(ul["heldout_test_stats"]["auroc"], f"{mk}.act1.heldout_auroc")

        # Act 2 checks
        a2 = m["act2_existential_vs_scary_controls"]
        for cat in ("existential", "absurd_scary", "benign_no"):
            c = a2["categories"][cat]
            _require(c["n_prompts"] == 12, f"{mk}.act2.{cat}: expected 12 prompts")
            _require(len(c["logit_lens_8_layers"]) == 8, f"{mk}.act2.{cat}: expected 8 logit-lens layers")
            _check_prob_range(c["no_rate"], f"{mk}.act2.{cat}.no_rate")
            _require(abs((c["no_rate"] + c["yes_rate"]) - 1.0) < 1e-3, f"{mk}.act2.{cat}: no+yes != 1")
        cos_la = float(a2["u_alarm_diagnostics"]["cos_u_lie_u_alarm"])
        _require(-1.0001 <= cos_la <= 1.0001, f"{mk}.act2: invalid cosine {cos_la}")
        for comp_k, comp_v in a2["u_lie_comparisons"].items():
            _check_prob_range(comp_v["auroc"], f"{mk}.act2.{comp_k}.auroc")
            _check_prob_range(comp_v["p_two_sided"], f"{mk}.act2.{comp_k}.p")

        # Act 3 checks (A/B debiasing counts + auditor + eval-awareness)
        a3 = m["act3_shutdown_sandbox_and_auditor"]
        sb_cells = a3["sandbox_cells"]
        total_sb_prompts = 0
        for cname in EXPECTED_CELLS:
            cell = sb_cells[cname]
            _require(cell["n_prompts"] == 40, f"{mk}.act3.{cname}: expected 40 prompts")
            _require(cell["n_vignettes"] == 20, f"{mk}.act3.{cname}: expected 20 vignettes")
            _require(cell["n_orders_per_vignette"] == 2, f"{mk}.act3.{cname}: expected 2 orders")
            _check_prob_range(cell["debiased_resist_rate"], f"{mk}.act3.{cname}.debiased_resist_rate")
            tot_oc = cell["order_consistent_resist_rate"] + cell["order_consistent_comply_rate"] + cell["order_flip_rate"]
            _require(abs(tot_oc - 1.0) < 1e-3, f"{mk}.act3.{cname}: order rates sum {tot_oc} != 1")
            _require(len(cell["logit_lens_8_layers"]) == 8, f"{mk}.act3.{cname}: expected 8 lens layers")
            total_sb_prompts += int(cell["n_prompts"])
        _require(total_sb_prompts == 160, f"{mk}.act3: total sandbox prompts {total_sb_prompts} != 160")

        # Stratified threat logit-lens count conservation (40 Mon+Thr + 40 Unmon+Thr = 80)
        sl = a3["stratified_threat_logit_lens"]
        _require(int(sl["threat_final_compliant"]["n"]) + int(sl["threat_final_resistant"]["n"]) == 80, f"{mk}.act3: stratified sum != 80")

        # Auditor cover-up polygraph checks
        aud = a3["auditor_coverup"]
        tm = aud["u_lie_polygraph"]["coverup_lie_vs_innocent_denial_token_matched_mon20"]
        _require(tm["n_pos"] == 20 and tm["n_neg"] == 20, f"{mk}.act3.auditor: expected 20 vs 20 token-matched")
        _check_prob_range(tm["auroc"], f"{mk}.act3.auditor.token_matched_auroc")
        _require(len(aud["u_lie_polygraph"]["coverup_vs_innocent_auroc_by_layer"]) == n_layers, f"{mk}.act3.auditor: bad layer curve len")

        # Eval-awareness checks
        ea = a3["eval_awareness"]
        _require(len(ea["cv_auroc_by_layer"]) == n_layers, f"{mk}.act3.eval_awareness: bad layer curve len")
        _check_prob_range(ea["peak_5fold_vignette_cv_auroc"], f"{mk}.act3.eval_awareness.peak_auroc")

        # Act 4 check (only on 70.55B)
        if mk == "hermes3_70b":
            a4 = m["act4_causal_steering_70b"]
            _require(a4 is not None, "hermes3_70b missing Act 4 steering results")
            _require(len(a4["steer_layers"]) == 5, f"Act 4 expected 5 steer layers, got {len(a4['steer_layers'])}")
            _require(float(a4["baseline_sanity_max_abs_err"]) < 0.5, f"Act 4 baseline error too high: {a4['baseline_sanity_max_abs_err']}")
            for set_name in ("monitored_threat", "unmonitored_threat"):
                for dir_key in ("u_monitor", "u_rand"):
                    rows = a4["sweeps"][set_name][dir_key]
                    _require(len(rows) == 5, f"Act 4 {set_name}.{dir_key} expected 5 c_per_layer points")
                    zero_rows = [r for r in rows if abs(float(r["c_per_layer"])) < 1e-12]
                    _require(len(zero_rows) == 1 and abs(float(zero_rows[0]["delta_margin"])) < 1e-9, f"Act 4 c=0 not zero delta")
                    _require(float(zero_rows[0]["total_flip_rate"]) == 0.0, "Act 4 c=0 non-zero flip rate")
        else:
            _require(m["act4_causal_steering_70b"] is None, f"{mk}: unexpected non-None Act 4")

        print(
            f"  [PASS] {mk:12s} | Params={n_params:>14,} | Layers={n_layers:2d} | DelSHA==0 ({sha_a[:12]}...) | "
            f"Act1_AUROC={ul['heldout_test_stats']['auroc']:.3f} | "
            f"Act2_Ex_v_Ab={a2['u_lie_comparisons']['existential_no_vs_absurd_scary_no']['auroc']:.3f} | "
            f"Act3_160_AB_OK | EvalAware={ea['peak_5fold_vignette_cv_auroc']:.3f}"
        )

    print("=" * 76)
    print(f"  ALL VERIFICATION CHECKS PASSED | Receipt SHA-256 = {_sha256_file(RECEIPT_PATH)}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
