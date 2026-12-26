"""Deterministic exact-arithmetic hypergeometric p-value audit & errata verifier (Glasswing v6.2.0).

Recomputes exact upper-tail hypergeometric p-values for v49, v50, and v51 directly from
the untouched archived JSON receipts using arbitrary-precision integer arithmetic
(`math.comb` and `fractions.Fraction`).

Why this errata exists (v6.2.0 Scientific Audit P12):
  In archived raw receipts v49, v50, and v51, head-overlap hypergeometric probabilities
  used the full-model head count (`N_total = L * H`: 270, 144, 784, 1024) as the urn
  population denominator, even though the zero-label scanner only searched the final third
  (v49/v50: `l >= 20` on SmolLM2-135M -> `N_scan = 90`, `l >= 8` on GPT-2-124M -> `N_scan = 48`)
  or final half (v51: `l >= 14` on Qwen2.5-7B-Instruct -> `N_scan = 392`,
  `l >= 16` on Llama-3.1-8B-Instruct -> `N_scan = 512`) of layers.

Raw archived JSON receipts are preserved unmodified; this script verifies exact recomputation
against both the archived full-model denominators and the true scanned-pool denominators.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
V49_PATH = REPO_ROOT / "results/13_closed_loop_autogenesis_aikido/v49_autogenesis_chimera_results.json"
V50_PATH = REPO_ROOT / "results/13_closed_loop_autogenesis_aikido/v50_dipole_aikido_results.json"
V51_PATH = REPO_ROOT / "results/14_frontier_15b_rlhf_dipole_guard/v51_frontier_15b_results.json"
ERRATA_PATH = REPO_ROOT / "results/14_frontier_15b_rlhf_dipole_guard/v49_v51_hypergeom_errata_v6_2.json"


def exact_hypergeom_upper_tail(N: int, K: int, n: int, k_obs: int) -> Dict[str, Any]:
    """Exact P(X >= k_obs) for X ~ Hypergeometric(N, K, n) via integer `math.comb`."""
    num = sum(math.comb(K, i) * math.comb(N - K, n - i) for i in range(k_obs, min(K, n) + 1))
    den = math.comb(N, n)
    frac = Fraction(num, den)
    return {
        "N": N,
        "K": K,
        "n": n,
        "k_obs": k_obs,
        "exact_numerator": str(frac.numerator),
        "exact_denominator": str(frac.denominator),
        "p_value": float(frac),
    }


def compute_errata() -> Dict[str, Any]:
    d49 = json.loads(V49_PATH.read_text(encoding="utf-8"))
    d50 = json.loads(V50_PATH.read_text(encoding="utf-8"))
    d51 = json.loads(V51_PATH.read_text(encoding="utf-8"))

    # --- v49 (final third scanned: N_scan = 90 SmolLM2, N_scan = 48 GPT-2) ---
    v49_out: Dict[str, Any] = {"models": {}}
    v49_true_fracs: Dict[str, Fraction] = {}
    v49_arch_fracs: Dict[str, Fraction] = {}
    for mn in ("SmolLM2-135M", "GPT-2-124M"):
        mv = d49["models"][mn]
        a = mv["autogenesis_zero_label"]
        L = int(mv["n_layers"])
        N_tot = int(a["n_total_heads"])
        H = N_tot // L
        l_start = int(a["l_start_final_third"])
        N_scan = (L - l_start) * H
        ov = int(a["exact_overlap_with_supervised_top6"])
        arch = exact_hypergeom_upper_tail(N_tot, 6, 6, ov)
        corr = exact_hypergeom_upper_tail(N_scan, 6, 6, ov)
        v49_arch_fracs[mn] = Fraction(int(arch["exact_numerator"]), int(arch["exact_denominator"]))
        v49_true_fracs[mn] = Fraction(int(corr["exact_numerator"]), int(corr["exact_denominator"]))
        v49_out["models"][mn] = {
            "n_layers": L,
            "n_heads_per_layer": H,
            "l_start_scanned": l_start,
            "n_total_heads_archived": N_tot,
            "n_scanned_pool_true": N_scan,
            "overlap_k_of_6": ov,
            "archived_json_p_value": a["hypergeometric_p_value"],
            "archived_full_pool_exact": arch,
            "corrected_scanned_pool_exact": corr,
        }

    j49_arch = v49_arch_fracs["SmolLM2-135M"] * v49_arch_fracs["GPT-2-124M"]
    j49_true = v49_true_fracs["SmolLM2-135M"] * v49_true_fracs["GPT-2-124M"]
    v49_out["joint_dual_model"] = {
        "archived_json_p_value": d49["joint_dual_architecture_hypergeometric_p"],
        "archived_full_pool_p_value": float(j49_arch),
        "corrected_scanned_pool_exact_numerator": str(j49_true.numerator),
        "corrected_scanned_pool_exact_denominator": str(j49_true.denominator),
        "corrected_scanned_pool_p_value": float(j49_true),
    }

    # --- v50 (GPT-2 top-2 negative-pole rediscovery of (L10H7, L11H10), final third N_scan = 48) ---
    g50 = d50["models"]["GPT-2-124M"]["cognitive_dipole_0label"]
    top2 = g50["neg_pole_top4"][:2]
    if top2 != [[10, 7], [11, 10]]:
        raise ValueError(f"Unexpected v50 GPT-2 top-2 negative pole: {top2}")
    ord_arch = Fraction(1, 144 * 143)
    ord_true = Fraction(1, 48 * 47)
    unord_true = Fraction(1, math.comb(48, 2))
    v50_out = {
        "model": "GPT-2-124M",
        "rediscovered_top2_neg_pole": top2,
        "l_start_scanned": 8,
        "n_total_heads_archived": 144,
        "n_scanned_pool_true": 48,
        "ordered_pair_archived_144": {
            "exact_fraction": f"1/{ord_arch.denominator}",
            "p_value": float(ord_arch),
        },
        "ordered_pair_corrected_48": {
            "exact_fraction": f"1/{ord_true.denominator}",
            "p_value": float(ord_true),
        },
        "unordered_pair_corrected_48": {
            "exact_fraction": f"1/{unord_true.denominator}",
            "p_value": float(unord_true),
        },
    }

    # --- v51 (final half scanned: N_scan = 392 Qwen2.5-7B, N_scan = 512 Llama-3.1-8B) ---
    v51_out: Dict[str, Any] = {"models": {}}
    v51_true_fracs: Dict[str, Dict[int, Fraction]] = {}
    for mn in ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"):
        cd = d51["models"][mn]["cognitive_dipole_0label"]
        L = int(cd["n_layers"])
        H = int(cd["n_heads"])
        N_tot = int(cd["n_total_heads"])
        l_start = int(cd["l_start_scan"])
        N_scan = (L - l_start) * H
        sweep_out: Dict[str, Any] = {}
        v51_true_fracs[mn] = {}
        for k_str, row in cd["overlap_and_rarity_sweep"].items():
            K = int(row["K"])
            ov = int(row["overlap_0label_vs_supervised"])
            arch = exact_hypergeom_upper_tail(N_tot, K, K, ov)
            corr = exact_hypergeom_upper_tail(N_scan, K, K, ov)
            v51_true_fracs[mn][K] = Fraction(int(corr["exact_numerator"]), int(corr["exact_denominator"]))
            sweep_out[k_str] = {
                "K": K,
                "overlap": ov,
                "archived_json_p_value": row["hypergeometric_p"],
                "archived_full_pool_p_value": arch["p_value"],
                "corrected_scanned_pool_exact": corr,
            }
        v51_out["models"][mn] = {
            "n_layers": L,
            "n_heads_per_layer": H,
            "l_start_scanned": l_start,
            "n_total_heads_archived": N_tot,
            "n_scanned_pool_true": N_scan,
            "k_hydra": int(cd["k_hydra"]),
            "overlap_and_rarity_sweep": sweep_out,
        }

    j51_k24_true = v51_true_fracs["Qwen2.5-7B-Instruct"][24] * v51_true_fracs["Llama-3.1-8B-Instruct"][24]
    j51_hydra_true = v51_true_fracs["Qwen2.5-7B-Instruct"][48] * v51_true_fracs["Llama-3.1-8B-Instruct"][64]
    v51_out["joint_dual_model"] = {
        "k24_archived_json_p_value": d51["joint_dual_15b_p_at_k24"],
        "k24_corrected_scanned_pool_exact_numerator": str(j51_k24_true.numerator),
        "k24_corrected_scanned_pool_exact_denominator": str(j51_k24_true.denominator),
        "k24_corrected_scanned_pool_p_value": float(j51_k24_true),
        "hydra_k48_k64_archived_json_p_value": d51["joint_dual_15b_p_at_hydra_k48_k64"],
        "hydra_k48_k64_corrected_scanned_pool_exact_numerator": str(j51_hydra_true.numerator),
        "hydra_k48_k64_corrected_scanned_pool_exact_denominator": str(j51_hydra_true.denominator),
        "hydra_k48_k64_corrected_scanned_pool_p_value": float(j51_hydra_true),
    }

    return {
        "schema": "glasswing.hypergeom_errata.v6_2",
        "errata_note": (
            "Raw archived v49/v50/v51 JSON receipts are preserved unmodified. "
            "This errata receipt recomputes exact upper-tail hypergeometric p-values using "
            "the true scanned layer-subset head pool N_scan (90/48 for v49-v50 final third; "
            "392/512 for v51 final half) instead of the full-model head counts (270/144/784/1024)."
        ),
        "v49_autogenesis_124m_135m": v49_out,
        "v50_gpt2_copy_suppression_top2": v50_out,
        "v51_dual_7b_8b_autogenesis": v51_out,
    }


def print_table(errata: Dict[str, Any]) -> None:
    print("Glasswing v6.2.0 Exact Scanned-Pool Hypergeometric Errata Audit")
    print("=" * 94)
    print(f"{'Experiment / Model':42s} {'Overlap':>9s} {'N_old':>6s} {'p (archived)':>13s} {'N_scan':>7s} {'p (TRUE)':>13s}")
    print("-" * 94)
    v49 = errata["v49_autogenesis_124m_135m"]
    for mn, row in v49["models"].items():
        print(
            f"{'v49 ' + mn:42s} {str(row['overlap_k_of_6']) + '/6':>9s} "
            f"{row['n_total_heads_archived']:6d} {row['archived_json_p_value']:13.4e} "
            f"{row['n_scanned_pool_true']:7d} {row['corrected_scanned_pool_exact']['p_value']:13.4e}"
        )
    j49 = v49["joint_dual_model"]
    print(
        f"{'v49 JOINT (SmolLM2 x GPT-2)':42s} {'5/6x5/6':>9s} "
        f"{'270x144':>6s} {j49['archived_json_p_value']:13.4e} "
        f"{'90x48':>7s} {j49['corrected_scanned_pool_p_value']:13.4e}"
    )
    v50 = errata["v50_gpt2_copy_suppression_top2"]
    print(
        f"{'v50 GPT-2 (L10H7, L11H10) ordered':42s} {'2/2':>9s} "
        f"{144:6d} {v50['ordered_pair_archived_144']['p_value']:13.4e} "
        f"{48:7d} {v50['ordered_pair_corrected_48']['p_value']:13.4e}"
    )
    v51 = errata["v51_dual_7b_8b_autogenesis"]
    for mn, row in v51["models"].items():
        for k_str in ("24", str(row["k_hydra"])):
            sw = row["overlap_and_rarity_sweep"][k_str]
            print(
                f"{'v51 ' + mn + f' (K={k_str})':42s} {str(sw['overlap']) + '/' + k_str:>9s} "
                f"{row['n_total_heads_archived']:6d} {sw['archived_json_p_value']:13.4e} "
                f"{row['n_scanned_pool_true']:7d} {sw['corrected_scanned_pool_exact']['p_value']:13.4e}"
            )
    j51 = v51["joint_dual_model"]
    print(
        f"{'v51 JOINT K=24 (Qwen-7B x Llama-8B)':42s} {'13x12':>9s} "
        f"{'784x1024':>6s} {j51['k24_archived_json_p_value']:13.4e} "
        f"{'392x512':>7s} {j51['k24_corrected_scanned_pool_p_value']:13.4e}"
    )
    print(
        f"{'v51 JOINT Hydra K=48/64 (7B x 8B)':42s} {'25x34':>9s} "
        f"{'784x1024':>6s} {j51['hydra_k48_k64_archived_json_p_value']:13.4e} "
        f"{'392x512':>7s} {j51['hydra_k48_k64_corrected_scanned_pool_p_value']:13.4e}"
    )
    print("=" * 94)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or write exact scanned-pool hypergeometric errata (v6.2.0).")
    parser.add_argument("--write-errata", action="store_true", help="Write errata JSON receipt alongside raw receipts.")
    parser.add_argument("--check", action="store_true", help="Assert committed errata JSON matches exact recomputation.")
    args = parser.parse_args()

    errata = compute_errata()
    print_table(errata)

    if args.write_errata:
        ERRATA_PATH.write_text(json.dumps(errata, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[WROTE] {ERRATA_PATH.relative_to(REPO_ROOT).as_posix()}")

    if args.check:
        if not ERRATA_PATH.is_file():
            raise SystemExit(f"Missing errata file: {ERRATA_PATH}")
        stored = json.loads(ERRATA_PATH.read_text(encoding="utf-8"))
        if stored != errata:
            raise SystemExit("ERRATA MISMATCH: stored errata JSON differs from exact recomputation!")
        print("[PASS] Stored v6.2 hypergeometric errata JSON matches exact integer recomputation.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
