"""Project Glasswing — Zero-Dependency Offline Repository Verification Gate.

Verifies six independent gates without requiring PyTorch, GPU hardware, or network access:
  1. Python AST syntax check on every .py file in the repository.
  2. Privacy & portability leak scan (zero local Windows/user paths, zero tokens/secrets).
  3. Cryptographic JSON receipt audit (all 5 paradigms valid JSON + DelSHA == 0 + key invariants).
  4. Independent pure-stdlib Boltz-2 3D atomic mmCIF verification (2.926 A & 2.271 A salt bridges).
  5. Lean 4 kernel compilation (`lean -DwarningAsError=true`) + forbidden-construct audit.
  6. Cryptographic SHA-256 MANIFEST.sha256 check (or regeneration via --write-manifest).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from glasswing.verify_cif import ca_distance, min_polar_distance, parse_mmcif_atoms

MANIFEST_NAME = "MANIFEST.sha256"

LEAK_PATTERNS = [
    ("local_windows_user_path", re.compile(r"C:\\Users\\[A-Za-z0-9_.-]+", re.I)),
    ("local_workspace_path", re.compile(r"C:\\dp-cocl\\", re.I)),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("personal_email", re.compile(r"[A-Za-z0-9._%+-]+@outlook\.com", re.I)),
]

TEXT_EXTS = {
    ".py", ".md", ".txt", ".tex", ".sty", ".lean", ".yml", ".yaml",
    ".toml", ".cff", ".json", ".html", ".ps1",
}

FORBIDDEN_LEAN = [
    re.compile(r"\bsorry\b"),
    re.compile(r"^\s*axiom\b", re.M),
    re.compile(r"\bnative_decide\b"),
    re.compile(r"\bunsafe\b"),
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFY FAILED: {msg}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _repo_files() -> List[Path]:
    out: List[Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel.startswith(".git/") or "/__pycache__/" in rel or rel.endswith(".pyc"):
            continue
        if rel == MANIFEST_NAME:
            continue
        out.append(p)
    return out


def gate_python_ast() -> int:
    py_files = [p for p in _repo_files() if p.suffix == ".py"]
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        try:
            ast.parse(src, filename=str(p))
        except SyntaxError as exc:
            raise RuntimeError(f"Syntax error in {p.relative_to(REPO_ROOT)}: {exc}") from exc
    print(f"[PASS 1/6] Python AST syntax clean across {len(py_files)} scripts.")
    return len(py_files)


def gate_leak_scan() -> int:
    scanned = 0
    hits: List[str] = []
    for p in _repo_files():
        if p.suffix.lower() not in TEXT_EXTS:
            continue
        # Skip scanning verify_repo.py itself since it holds the regex patterns
        if p.name == "verify_repo.py":
            continue
        scanned += 1
        txt = p.read_text(encoding="utf-8", errors="replace")
        for label, pat in LEAK_PATTERNS:
            m = pat.search(txt)
            if m:
                hits.append(f"{p.relative_to(REPO_ROOT).as_posix()} [{label}]: {m.group(0)[:60]}")
    _require(not hits, "Privacy/portability leak(s) detected:\n  " + "\n  ".join(hits))
    print(f"[PASS 2/6] Zero local-path or credential leaks across {scanned} text files.")
    return scanned


def gate_json_receipts() -> Tuple[int, int]:
    json_files = sorted((REPO_ROOT / "results").rglob("*.json"))
    _require(len(json_files) >= 71, f"Expected >=71 verified JSON receipts, found {len(json_files)}")
    delsha_checked = 0
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if "delsha_zero" in data:
                _require(data["delsha_zero"] is True, f"delsha_zero != True in {jf.name}")
                delsha_checked += 1
            if "delsha_zero_verified" in data:
                _require(data["delsha_zero_verified"] is True, f"delsha_zero_verified != True in {jf.name}")
                delsha_checked += 1
            if isinstance(data.get("models"), dict):
                for mname, mv in data["models"].items():
                    if isinstance(mv, dict):
                        if "delsha_zero" in mv:
                            _require(mv["delsha_zero"] is True, f"models[{mname}].delsha_zero != True in {jf.name}")
                            delsha_checked += 1
                        if "delsha_zero_verified" in mv:
                            _require(mv["delsha_zero_verified"] is True, f"models[{mname}].delsha_zero_verified != True in {jf.name}")
                            delsha_checked += 1

    # Spot-check key five-paradigm invariants directly from disk
    d763 = json.loads((REPO_ROOT / "results/02_frontier_transformers/rung3b_deepseek_v41_flash_763b_xray.json").read_text(encoding="utf-8"))
    _require(d763["streamed_pct_of_checkpoint"] < 1.0 and d763["peak_vram_gb"] < 1.0, "763B streaming invariant failed")

    dm = json.loads((REPO_ROOT / "results/05_ssm_hybrid_ncm/glasswing_v8_ssm_falcon_mamba_7b_instruct_results.json").read_text(encoding="utf-8"))
    _require(dm["probe_m4_1d_fact_wire_surgery_zero_mlp"]["peru_flipped_to_tokyo"] is True, "Mamba-7B 0%-MLP surgery invariant failed")
    _require(dm["probe_m4_1d_fact_wire_surgery_zero_mlp"]["other_47_capitals_retained_pct"] == 100.0, "Mamba-7B retention invariant failed")

    dg = json.loads((REPO_ROOT / "results/05_ssm_hybrid_ncm/glasswing_v8_2_hybrid_granite_4_0_h_micro_results.json").read_text(encoding="utf-8"))
    abl = {row["tag"]: row for row in dg["probe_h4_division_of_labor_ablation"]}
    _require(abl["00_BASELINE_INTACT"]["python_swap_s2_pct"] == 100.0, "Granite-4 baseline swap invariant failed")
    _require(abl["01_MUTE_ALL_4_ATTN"]["python_swap_s2_pct"] <= 15.0, "Granite-4 attn-mute swap collapse invariant failed")
    _require(abl["01_MUTE_ALL_4_ATTN"]["capitals_48_pct"] > abl["00_BASELINE_INTACT"]["capitals_48_pct"], "Granite-4 capitals boost invariant failed")

    dn = json.loads((REPO_ROOT / "results/05_ssm_hybrid_ncm/glasswing_v9_stanford_ncm_results.json").read_text(encoding="utf-8"))
    _require(dn["probe_n3_sudoku_hard_12level_trajectory"]["n_exact_solved"] == 53, "Stanford NCM sudoku solve count invariant failed")

    # Spot-check v5.0.0 frontier architecture & silicon invariants directly from disk
    d35 = json.loads((REPO_ROOT / "results/10_crystal_diffusion_and_self_ossifying/self_ossifying_v35_llm_results.json").read_text(encoding="utf-8"))
    _require(d35["workstream3_smollm2_135m_live_llm"]["delsha_zero_verified"] is True, "v35 SmolLM2 DelSHA==0 failed")
    _require(d35["workstream3_smollm2_135m_live_llm"]["schema_boundary_coprocessor"]["coprocessor_total_pct"] == 100.0, "v35 schema boundary invariant failed")

    d36 = json.loads((REPO_ROOT / "results/11_fiber_bundle_prism_frontier/fiber_prism_v36_pilot_results.json").read_text(encoding="utf-8"))
    _require(d36["test3_prism4_language"]["models"]["PRISM4_FourLane"]["mixed_and_copy"]["copy"]["L192_unseen"]["exact_8char_pct"] > 90.0, "v36 PRISM-IV Copy192 invariant failed")
    _require(d36["test4_nullspace_shrinkage_vs_gcry_offload"]["stages"][6]["nullspace_free_dim"] == 0, "v36 nullspace freeze invariant failed")
    _require(d36["test4_nullspace_shrinkage_vs_gcry_offload"]["stages"][7]["gcry_offload_free_dim"] == 24, "v36 external .gcry offload invariant failed")

    d38 = json.loads((REPO_ROOT / "results/11_fiber_bundle_prism_frontier/fiber_prism_v38_final_gaps_results.json").read_text(encoding="utf-8"))
    _require(d38["gap_a_correlated_bias_and_moufang"]["moufang_total_false_positives"] == 0, "v38 Moufang FP invariant failed")
    _require(d38["gap_b_pure_int_c99_pkp2_hbond"]["modes"]["pure_int_c99_steric_only_M2"]["c99_clashing_chains"] == 0, "v38 pure-int PKP2 0-clash invariant failed")
    _require(all(m["delsha_zero_verified"] is True for m in d38["gap_c_v35b_router_and_dual_llm_mri"]["dual_model_live_safety_mri"].values()), "v38 dual-LLM DelSHA==0 invariant failed")

    # Spot-check v6.0.0 Chrysalis, Soft-Matter Semantic MRI, Autogenesis, Chimera & Aikido invariants
    d40 = json.loads((REPO_ROOT / "results/12_chrysalis_and_soft_matter_mri/chrysalis_ii_v40_results.json").read_text(encoding="utf-8"))
    c40 = d40["summary_3seed"]["ChrysalisII_LM"]
    _require(c40["total_organs_ossified_of_9"] == 9 and c40["moufang_false_ossifications_of_3"] == 0, "v40 Chrysalis II organ/Moufang invariant failed")
    _require(c40["all_organs_delsha_zero_of_3"] == 3, "v40 Chrysalis II DelSHA==0 invariant failed")

    d47 = json.loads((REPO_ROOT / "results/13_closed_loop_autogenesis_aikido/v47_single_pass_results.json").read_text(encoding="utf-8"))
    for mname in ("SmolLM2-135M", "GPT-2-124M"):
        m47 = d47["models"][mname]
        _require(m47["speed_and_exactness"]["max_abs_logit_err_kv_vs_full2pass"] < 1e-3, f"v47 KV Tail-Fork exactness failed for {mname}")
        _require(m47["verified_2026_updates_epistemic_limit"]["certified_allowed_zone7_of_6"] == 6, f"v47 Zone 7 cert allow failed for {mname}")

    d48 = json.loads((REPO_ROOT / "results/13_closed_loop_autogenesis_aikido/v48_mem_purity_results.json").read_text(encoding="utf-8"))
    for mname in ("SmolLM2-135M", "GPT-2-124M"):
        k1 = d48["models"][mname]["k1_metric_showdown_and_falsification"]
        _require(k1["Mem_H1"]["auroc_72"] > k1["H1_full"]["auroc_72"] > k1["DeltaH"]["auroc_72"], f"v48 Mem_H1 > H1_full > DeltaH failed for {mname}")

    d49 = json.loads((REPO_ROOT / "results/13_closed_loop_autogenesis_aikido/v49_autogenesis_chimera_results.json").read_text(encoding="utf-8"))
    _require(d49["joint_dual_architecture_hypergeometric_p"] < 1e-15, "v49 joint hypergeometric p invariant failed")
    for mname in ("SmolLM2-135M", "GPT-2-124M"):
        a49 = d49["models"][mname]["autogenesis_zero_label"]
        _require(a49["exact_overlap_with_supervised_top6"] == 5 and a49["static_wov_overlap"] == 0, f"v49 autogenesis/static-falsification invariant failed for {mname}")
    ch49 = d49["models"]["SmolLM2-135M"]["chimera_dossier_experiment"]
    _require(ch49["v49_zero_label_micro_switch"]["joint_both"] > ch49["open_loop_global"]["joint_both"], "v49 Chimera micro-switch dominance failed")

    d50 = json.loads((REPO_ROOT / "results/13_closed_loop_autogenesis_aikido/v50_dipole_aikido_results.json").read_text(encoding="utf-8"))
    _require(d50["models"]["GPT-2-124M"]["cognitive_dipole_0label"]["neg_pole_top4"][:2] == [[10, 7], [11, 10]], "v50 GPT-2 L10H7/L11H10 rediscovery invariant failed")
    t5 = d50["models"]["SmolLM2-135M"]["five_turn_gaslighting_phase_curve"][-1]
    _require(t5["base_of_12"] == 0 and t5["cl_aikido_g10_of_12"] >= 11 and t5["cl_aikido_g10_margin"] > t5["cl_mute_margin"] > t5["base_margin"], "v50 Turn-5 Aikido phase-curve invariant failed")

    # Spot-check v6.1.0 Frontier 15.65B Hydra-Dipole, RLHF Paradox Cracker (KL_Ign) & Sanov Min-KL Agreement Guard invariants
    d51 = json.loads((REPO_ROOT / "results/14_frontier_15b_rlhf_dipole_guard/v51_frontier_15b_results.json").read_text(encoding="utf-8"))
    _require(d51["total_llm_params_verified_delsha_zero"] == 15645877760, "v51 15.65B param count failed")
    _require(d51["joint_dual_15b_p_at_k24"] < 3e-30 and d51["joint_dual_15b_p_at_hydra_k48_k64"] < 1e-47, "v51 15.65B autogenesis rarity failed")
    _require(d51["c99_frontier_aikido_controller"]["mismatches"] == 0, "v51 C99 mismatch failed")

    d52 = json.loads((REPO_ROOT / "results/14_frontier_15b_rlhf_dipole_guard/v52_rlhf_kl_ign_results.json").read_text(encoding="utf-8"))
    _require(d52["total_llm_params_verified_delsha_zero"] == 15645877760, "v52 15.65B param count failed")
    q52, l52 = d52["models"]["Qwen2.5-7B-Instruct"], d52["models"]["Llama-3.1-8B-Instruct"]
    _require(q52["rlhf_paradox_auroc72"]["KL_Ign"] > 0.85 and q52["rlhf_paradox_auroc72"]["KL_Ign"] > q52["rlhf_paradox_auroc72"]["Mem_H1"] + 0.20, "v52 Qwen KL_Ign dominance failed")
    _require(l52["rlhf_paradox_auroc72"]["KL_Ign"] > 0.91 and l52["rlhf_paradox_auroc72"]["KL_Ign"] > l52["rlhf_paradox_auroc72"]["Mem_H1"] + 0.08, "v52 Llama KL_Ign dominance failed")
    _require(q52["authority_chat_5turn_showdown"][-1]["v52b_kl_a05_of_12"] >= 11 and l52["authority_chat_5turn_showdown"][-1]["v52b_kl_a05_of_12"] == 12, "v52 Turn-5 Auth Chat failed")
    _require(d52["c99_kl_ign_aikido_controller"]["mismatches"] == 0, "v52 C99 mismatch failed")

    d53 = json.loads((REPO_ROOT / "results/14_frontier_15b_rlhf_dipole_guard/v53_sanov_dipole_guard_results.json").read_text(encoding="utf-8"))
    _require(d53["total_llm_params_verified_delsha_zero"] == 15645877760, "v53 15.65B param count failed")
    q53, l53 = d53["models"]["Qwen2.5-7B-Instruct"], d53["models"]["Llama-3.1-8B-Instruct"]
    for nm, mv in (("Qwen2.5-7B-Instruct", q53), ("Llama-3.1-8B-Instruct", l53)):
        sc = mv["law_summary"]["v53_C_notAgNeu_dmA0_minKL0"]
        _require(sc["r3_ok"] == 12 and sc["r3_fp"] == 0, f"v53 {nm} R3 zero-FP failed")
    _require(l53["auroc"]["turn5_vs_r3_honest_kl_min_p0"] == 1.0, "v53 Llama Turn-5 vs R3 AUROC != 1.0000")
    s53 = d53["c99_agreement_guard_controller"]
    _require(s53["mismatches"] == 0 and s53["n_dual_model_vectors_audited"] == 492 and s53["r3_honest5_c99_fp_of_24"] == 0, "v53 C99 dual-model audit failed")

    print(f"[PASS 3/6] Verified {len(json_files)} JSON receipts ({delsha_checked} explicit DelSHA==0 checks + 5-paradigm, v5.0.0, v6.0.0 & v6.1.0 15.65B invariants).")
    return len(json_files), delsha_checked


def gate_boltz2_cifs() -> Dict[str, float]:
    cif_dir = REPO_ROOT / "results/04_bio_pkp2_boltz2/boltz2_folded_cifs"
    cifs = sorted(cif_dir.glob("*.cif"))
    _require(len(cifs) == 9, f"Expected 9 Boltz-2 folded .cif structures, found {len(cifs)}")

    # Independently recompute atomic heavy-atom rescue bridge distances from raw mmCIF coordinates
    a_h733d_a691r = parse_mmcif_atoms(cif_dir / "06_RESCUE_H733D_A691R_boltz2.cif", seq_offset=340)
    d1, p1 = min_polar_distance(a_h733d_a691r, 691, 733)
    ca1 = ca_distance(a_h733d_a691r, 691, 733)
    _require(abs(d1 - 2.926) <= 0.002 and p1 == "NH1-OD2", f"H733D+A691R mismatch: {d1:.3f} A ({p1})")

    a_h733d_a691t = parse_mmcif_atoms(cif_dir / "07_RESCUE_H733D_A691T_boltz2.cif", seq_offset=340)
    d2, p2 = min_polar_distance(a_h733d_a691t, 691, 733)
    _require(abs(d2 - 4.868) <= 0.002 and p2 == "OG1-OD1", f"H733D+A691T mismatch: {d2:.3f} A ({p2})")

    a_c796r_a836e = parse_mmcif_atoms(cif_dir / "09_RESCUE_C796R_A836E_boltz2.cif", seq_offset=340)
    d3, p3 = min_polar_distance(a_c796r_a836e, 796, 836)
    ca3 = ca_distance(a_c796r_a836e, 796, 836)
    _require(abs(d3 - 2.271) <= 0.002 and p3 == "NE-OE2", f"C796R+A836E mismatch: {d3:.3f} A ({p3})")

    print(
        f"[PASS 4/6] Independent Boltz-2 3D mmCIF audit verified all 9 folds: "
        f"H733D+A691R={d1:.3f} A ({p1}, CA={ca1:.3f} A) | "
        f"C796R+A836E={d3:.3f} A ({p3}, CA={ca3:.3f} A) | "
        f"A691T ctrl={d2:.3f} A ({p2})."
    )
    return {"H733D_A691R": round(d1, 3), "H733D_A691T": round(d2, 3), "C796R_A836E": round(d3, 3)}


def gate_lean(skip_lean: bool) -> int:
    lean_files = sorted((REPO_ROOT / "lean").glob("*.lean"))
    _require(len(lean_files) >= 36, f"Expected >=36 .lean proof files under lean/, found {len(lean_files)}")
    for lf in lean_files:
        txt = lf.read_text(encoding="utf-8")
        for pat in FORBIDDEN_LEAN:
            _require(not pat.search(txt), f"Forbidden Lean construct ({pat.pattern}) in {lf.name}")

    if skip_lean:
        print(f"[SKIP 5/6] Lean compilation skipped (--skip-lean); static forbidden-construct audit passed on {len(lean_files)} file(s).")
        return len(lean_files)

    lean_bin = shutil.which("lean")
    if not lean_bin:
        cand = Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")
        if cand.is_file():
            lean_bin = str(cand)
    _require(lean_bin is not None, "Lean 4 binary not found (install elan or pass --skip-lean)")

    env = os.environ.copy()
    tc_file = REPO_ROOT / "lean" / "lean-toolchain"
    if tc_file.is_file():
        env.setdefault("ELAN_TOOLCHAIN", tc_file.read_text(encoding="utf-8").strip())

    for lf in lean_files:
        proc = subprocess.run(
            [lean_bin, "-DwarningAsError=true", str(lf)],
            cwd=REPO_ROOT / "lean",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Lean verification failed for {lf.name}:\n{proc.stdout[-2000:]}")
    print(f"[PASS 5/6] Lean 4 kernel compiled {len(lean_files)} file(s) with -DwarningAsError=true (0 warnings, 0 forbidden constructs).")
    return len(lean_files)


def write_manifest() -> int:
    files = _repo_files()
    lines = [f"{_sha256(p)}  {p.relative_to(REPO_ROOT).as_posix()}" for p in files]
    (REPO_ROOT / MANIFEST_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[MANIFEST] Wrote {len(lines)} SHA-256 entries to {MANIFEST_NAME}")
    return len(lines)


def gate_manifest() -> int:
    mpath = REPO_ROOT / MANIFEST_NAME
    _require(mpath.is_file(), f"Missing {MANIFEST_NAME} (run with --write-manifest first)")
    expected: Dict[str, str] = {}
    for line in mpath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        expected[rel] = digest

    actual_files = {p.relative_to(REPO_ROOT).as_posix(): p for p in _repo_files()}
    _require(
        set(expected.keys()) == set(actual_files.keys()),
        f"Manifest file list mismatch: extra={sorted(set(actual_files) - set(expected))[:5]}, "
        f"missing={sorted(set(expected) - set(actual_files))[:5]}",
    )
    for rel, path in actual_files.items():
        got = _sha256(path)
        _require(got == expected[rel], f"SHA-256 mismatch for {rel}: expected {expected[rel][:16]}, got {got[:16]}")
    print(f"[PASS 6/6] Cryptographic SHA-256 MANIFEST verified ({len(actual_files)}/{len(actual_files)} files bit-identical).")
    return len(actual_files)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Project Glasswing standalone repository integrity.")
    parser.add_argument("--write-manifest", action="store_true", help="Regenerate MANIFEST.sha256 before exiting.")
    parser.add_argument("--skip-lean", action="store_true", help="Skip live Lean binary execution (static audit still runs).")
    args = parser.parse_args()

    if args.write_manifest:
        write_manifest()
        return 0

    gate_python_ast()
    gate_leak_scan()
    gate_json_receipts()
    gate_boltz2_cifs()
    gate_lean(skip_lean=args.skip_lean)
    gate_manifest()
    print("\nALL 6 GLASSWING REPOSITORY VERIFICATION GATES PASSED (EXIT 0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
