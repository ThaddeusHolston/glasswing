r"""
JUBILEE SAVANT BIO v0.2 — MASKED-NEIGHBOR EPISTASIS SUPPRESSOR RESCUE + CONSERVED-SITE PROTEIN HYDRA SOLOIST!
Target Models: facebook/esm2_t33_650M_UR50D (650M, MIT) & facebook/esm2_t36_3B_UR50D (3B, MIT) — ALREADY CACHED!
Biological Specimen: Human Cardiac PKP2 (Q99959, AF-Q99959-F1, 881 aa, 8 Structured ClinVar ARVC Mutants)

Surgical v0.2 Upgrades Based Directly on v0.1 Agur's-Law Diagnostics (~35-70s, ~$0.02-$0.04, DelSHA == 0!):

  EXP S3 v0.2 — MASKED-NEIGHBOR EPISTASIS + MOLECULAR TRUTH SERUM (PKP2 ARVC RESCUE!):
    1) Fixes v0.1's unmasked-WT logit lock: masks EACH 3D contact neighbor j in N_3D(p0) (< 9.5 A, |j-p0| >= 10)
       one-by-one to compute EXACT compensatory epistasis:
         dd_logP(j -> a) = [log P(a|MUT, mask_j) - log P(wt_j|MUT, mask_j)]
                         - [log P(a|WT,  mask_j) - log P(wt_j|WT,  mask_j)]
       PLUS Jubilee Savant Stabilizing Shell Pulse (injecting H_wt - H_mut on UNTOUCHED 3D contact neighbors!).
    2) Fixes v0.1's self-site shockwave bug: measures 3D Allosteric Shockwave reduction STRICTLY on UNTOUCHED
       3D contact neighbors (c_sites \ {j}), PLUS exact disease-site LLR recovery (dLLR at p0) AND full-protein
       3D Protein Globe recovery — ALL audited in 100% UNMODIFIED BASE ESM-2 (ZERO hooks, ZERO self-grading!).
    3) Compares 3 cleanly separated arms across ALL 8 real human ClinVar ARVC PKP2 mutations:
         - Glasswing_Masked_Epistasis   (exact double-mutant compensatory coupling)
         - Jubilee_Savant_Serum_Epistasis (masked epistasis + stabilizing WT-shell pulse)
         - Strict_Random_Neighbor_Ctrl  (random non-WT mutations on the EXACT same 3D contact shell!)

  EXP S4 v0.2 — CONSERVED-SITE PROTEIN HYDRA SOLOIST + BIOLOGICAL HYDRA BACKUP IGNITION AUDIT!
    1) Selects 30 STRICTLY CONSERVED structured PKP2 sites where unmodified base ESM-2 predicts WT with
       high confidence (0/30 = 0.0% baseline mutation rate!).
    2) Sweeps clean Anti-Copy constraint-head damping (K = 16, 32, 48 heads) vs. Depth-Matched Random-K
       head controls — measuring real conserved-site escape (% diverged), unmodified base-ESM-2 3D Globe
       drift (Angstroms) & Order preservation, AND directly auditing DORMANT BIOLOGICAL BACKUP-HEAD IGNITION!

Zero `assert` statements (`python -O -B` safe). Live blue Modal output (`modal.enable_output()`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_IMAGE = (
    "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime"
    "@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
)
DEFAULT_VOLUME = "jubilee-v5-horizon-cache"
DEFAULT_MODEL = "facebook/esm2_t33_650M_UR50D"
OUT_DIR_LOCAL = Path(__file__).resolve().parent
PKP2_JSON_LOCAL = OUT_DIR_LOCAL / "pkp2_ground_truth.json"

AA20 = "ACDEFGHIKLMNPQRSTVWY"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"JUBILEE SAVANT BIO v0.2 CHECK FAILED: {msg}")


def fast_exact_delsha(model) -> Tuple[str, int, float]:
    import torch

    t0 = time.perf_counter()
    h = hashlib.sha256()
    n_p = 0
    for _, p in model.named_parameters():
        n_p += p.numel()
        arr = p.detach().contiguous().view(torch.uint8).cpu().numpy()
        h.update(memoryview(arr))
    return h.hexdigest(), n_p, round(time.perf_counter() - t0, 2)


def compute_3d_distance_and_exposure(coords_np) -> Tuple[Any, Any]:
    import numpy as np

    C = np.asarray(coords_np, dtype=np.float64)
    D = np.sqrt(np.maximum(0.0, np.sum((C[:, None, :] - C[None, :, :]) ** 2, axis=-1)))
    cn10 = np.sum((D > 0.1) & (D <= 10.0), axis=1)
    return D, cn10


def fit_ridge_direction(X_np, y_np, ridge_frac: float = 0.10):
    import numpy as np

    X = X_np.astype(np.float64)
    y = y_np.astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    yc = y - y.mean()
    K = Xc @ Xc.T
    lam = ridge_frac * (float(np.trace(K)) / max(1, Xc.shape[0]) + 1e-12)
    w = Xc.T @ np.linalg.solve(K + lam * np.eye(Xc.shape[0]), yc)
    return w / (np.linalg.norm(w) + 1e-12)


def fit_globe_decoder(X_np, coords_np, ridge_frac: float = 0.05):
    import numpy as np

    X = X_np.astype(np.float64)
    Y = coords_np.astype(np.float64)
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    K = Xc @ Xc.T
    lam = ridge_frac * (float(np.trace(K)) / max(1, Xc.shape[0]) + 1e-12)
    W_3d = Xc.T @ np.linalg.solve(K + lam * np.eye(Xc.shape[0]), Y - mu_y)
    return W_3d, mu_x[0], mu_y[0]


def rank_anticopy_heads(model, top_k: int = 64) -> List[Tuple[int, int, float]]:
    """Zero-prompt Sylvester W_OV scan returning top_k purest Anti-Copy (-1.0) constraint heads."""
    import numpy as np
    import torch

    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    dh = int(model.config.hidden_size) // n_heads
    rows = []
    for l in range(2, n_layers - 2):
        layer = model.esm.encoder.layer[l]
        Wv_all = layer.attention.self.value.weight.detach().to(torch.float32)
        Wo_all = layer.attention.output.dense.weight.detach().to(torch.float32)
        for h in range(n_heads):
            Wv = Wv_all[h * dh : (h + 1) * dh, :]
            Wo = Wo_all[:, h * dh : (h + 1) * dh]
            ev = np.linalg.eigvals((Wv @ Wo).cpu().numpy().astype(np.float64))
            top8 = ev[np.argsort(np.abs(ev))[::-1]][:8]
            c_sc = float(np.sum(top8.real) / (np.sum(np.abs(top8)) + 1e-18))
            rows.append((l, h, round(c_sc, 4)))
    rows.sort(key=lambda x: x[2])
    return rows[:top_k]


# =============================================================================
# REMOTE MODAL A100-40GB JUBILEE SAVANT BIO v0.2 ENGINE (DelSHA == 0!)
# =============================================================================
def _remote_run_savant_bio_v02(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[JUBILEE SAVANT BIO v0.2] Hardware: {gpu_name} | Loading {model_id}...", flush=True)

    pkp2 = json.loads(Path("/root/pkp2_ground_truth.json").read_text(encoding="utf-8"))
    seq = pkp2["sequence"]
    L_seq = len(seq)
    coords = np.array(pkp2["ca_coords_angstrom"], dtype=np.float64)
    plddt = np.array(pkp2["plddt"], dtype=np.float64)
    struct_idx = np.array(pkp2["structured_indices_0based"], dtype=np.int64)
    clin_path_struct = [v for v in pkp2["clinvar_missense"]["pathogenic"] if v["in_structured_arm"]]
    dist_3d, cn10 = compute_3d_distance_and_exposure(coords)

    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForMaskedLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda")
    except TypeError:
        model = AutoModelForMaskedLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda")
    model.eval()

    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    d_model = int(model.config.hidden_size)
    dh = d_model // n_heads
    mask_tid = int(tok.mask_token_id)
    aa20_ids = [int(tok.convert_tokens_to_ids(a)) for a in AA20]

    l_globe = 18 if n_layers <= 34 else 24
    l_shock = 16 if n_layers <= 34 else 26
    l_order = n_layers - 3

    sha_before, n_params, sha_s = fast_exact_delsha(model)
    print(f"[LOADED {n_layers}L x {n_heads}H d={d_model}] DelSHA = {sha_before[:24]}... ({sha_s}s)", flush=True)

    enc_wt = tok(seq, return_tensors="pt").to("cuda")
    wt_ids = enc_wt["input_ids"][0]
    rng = np.random.default_rng(2026)

    @torch.inference_mode()
    def get_hidden_at(ids_1d, layers_need: List[int]) -> Dict[int, np.ndarray]:
        out = model(input_ids=ids_1d.unsqueeze(0).to("cuda"), output_hidden_states=True)
        res = {l: out.hidden_states[l + 1][0, 1 : L_seq + 1, :].to(torch.float32).cpu().numpy() for l in layers_need}
        del out
        return res

    H_wt_map = get_hidden_at(wt_ids, [l_globe, l_shock, l_order])
    H_wt_shock = H_wt_map[l_shock]
    H_wt_globe = H_wt_map[l_globe]
    H_wt_order = H_wt_map[l_order]

    # Fit strict 50/50 Train -> Held-Out 3D Globe & Order evaluators
    tr_s = struct_idx[0::2]
    ho_s = struct_idx[1::2]
    W_globe, mu_gx, mu_gy = fit_globe_decoder(H_wt_globe[tr_s], coords[tr_s])
    ord_tr = np.array([i for i in range(0, L_seq, 2) if plddt[i] >= 70.0 or plddt[i] < 50.0], dtype=np.int64)
    u_ord = fit_ridge_direction(H_wt_order[ord_tr], (plddt[ord_tr] >= 70.0).astype(np.float64))
    pred_wt_3d = (H_wt_globe[ho_s] - mu_gx[None, :]) @ W_globe + mu_gy[None, :]

    # =========================================================================
    # EXP S3 v0.2: MASKED-NEIGHBOR EPISTASIS + UNTOUCHED-NEIGHBOR SHOCKWAVE RESCUE!
    # =========================================================================
    print(f"\n================ EXP S3 v0.2: MASKED-NEIGHBOR EPISTASIS & UNTOUCHED-SHELL RESCUE (8 ARVC MUTANTS) ================", flush=True)

    @torch.inference_mode()
    def eval_masked_neighbor_batch(base_ids_1d, sites: np.ndarray, steer_layer: Optional[int] = None, steer_shell_sites=None, steer_delta_np=None) -> np.ndarray:
        """Mask each site j in `sites` one at a time -> returns log_probs [len(sites), 20] over AA20."""
        K = len(sites)
        out_lp = np.zeros((K, 20), dtype=np.float64)
        for s0 in range(0, K, 8):
            sub_sites = sites[s0 : s0 + 8]
            b_ids = torch.stack([base_ids_1d.clone() for _ in range(len(sub_sites))], dim=0).to("cuda")
            for bi, j_pos in enumerate(sub_sites):
                b_ids[bi, int(j_pos) + 1] = mask_tid

            hk = None
            if steer_layer is not None and steer_shell_sites is not None and steer_delta_np is not None:
                # For each row bi (masking site sub_sites[bi]), inject WT-rescue pulse ONLY on UNMASKED shell sites!
                dt_full = torch.tensor(steer_delta_np, dtype=torch.bfloat16, device="cuda")
                shell_list = [int(x) for x in steer_shell_sites]

                def _mk_s3_hk(s_sites_batch, sh_list, d_mat):
                    def _hk(_mod, _inp, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        hs_new = hs.clone()
                        for bi, masked_j in enumerate(s_sites_batch):
                            for k_i, sh_j in enumerate(sh_list):
                                if sh_j != int(masked_j):
                                    hs_new[bi, sh_j + 1, :] = hs_new[bi, sh_j + 1, :] + d_mat[k_i]
                        return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new
                    return _hk

                hk = model.esm.encoder.layer[steer_layer].register_forward_hook(_mk_s3_hk(sub_sites, shell_list, dt_full))

            try:
                lg = torch.log_softmax(model(input_ids=b_ids).logits.to(torch.float32), dim=-1)
                for bi, j_pos in enumerate(sub_sites):
                    out_lp[s0 + bi] = lg[bi, int(j_pos) + 1, aa20_ids].cpu().numpy()
                del lg
            finally:
                if hk is not None:
                    hk.remove()
                del b_ids
        return out_lp

    @torch.inference_mode()
    def verify_double_mutant_unmodified(
        mut_ids_base,
        p0: int,
        mut_tid: int,
        wt_tid: int,
        c_sites: np.ndarray,
        base_shock_all_by_site: np.ndarray,
        base_llr: float,
        base_globe_drift: float,
        j_site: int,
        new_aa: str,
        epistasis_score: float,
    ) -> Dict[str, Any]:
        """100% UNMODIFIED BASE ESM-2 evaluation (ZERO hooks!) measuring:
           1) dLLR at disease site p0 (positive = disease mutation became MORE tolerated!),
           2) UNTOUCHED-NEIGHBOR Shockwave Reduction strictly on c_sites \\ {j_site} (positive = calmer 3D shell!),
           3) Full-protein 3D Globe Drift change vs single disease mutant (positive = closer back to WT 3D fold!).
        """
        dm_ids = mut_ids_base.clone()
        dm_ids[j_site + 1] = int(tok.convert_tokens_to_ids(new_aa))
        H_dm = get_hidden_at(dm_ids, [l_globe, l_shock])

        # Strictly UNTOUCHED 3D contact neighbors (exclude j_site itself!)
        untouched_mask = c_sites != j_site
        untouched_sites = c_sites[untouched_mask]
        base_unt_shock = float(np.mean(base_shock_all_by_site[untouched_mask]))
        dm_unt_shock = float(np.mean(np.linalg.norm(H_dm[l_shock][untouched_sites] - H_wt_shock[untouched_sites], axis=-1)))
        unt_red_pct = 100.0 * (base_unt_shock - dm_unt_shock) / (base_unt_shock + 1e-12)

        # Disease-site masked evolutionary LLR given the suppressor at j_site!
        m_ids = dm_ids.clone().unsqueeze(0).to("cuda")
        m_ids[0, p0 + 1] = mask_tid
        lg_m = torch.log_softmax(model(input_ids=m_ids).logits[0, p0 + 1, :].to(torch.float32), dim=-1)
        dm_llr = float((lg_m[mut_tid] - lg_m[wt_tid]).item())
        del m_ids, lg_m

        # Full-protein 3D Globe recovery on held-out structured residues
        pred_dm_3d = (H_dm[l_globe][ho_s] - mu_gx[None, :]) @ W_globe + mu_gy[None, :]
        dm_globe_drift = float(np.mean(np.linalg.norm(pred_dm_3d - pred_wt_3d, axis=1)))
        globe_rec_pct = 100.0 * (base_globe_drift - dm_globe_drift) / (base_globe_drift + 1e-12)

        return {
            "suppressor": f"p.{seq[j_site]}{j_site+1}{new_aa}",
            "dist_to_disease_A": round(float(dist_3d[p0, j_site]), 2),
            "epistasis_score": round(epistasis_score, 3),
            "site_llr_gain": round(dm_llr - base_llr, 3),
            "site_llr_after": round(dm_llr, 3),
            "untouched_shock_reduction_pct": round(unt_red_pct, 2),
            "globe_recovery_pct": round(globe_rec_pct, 2),
        }

    s3_rows = []
    epi_llrs, ser_llrs, rnd_llrs = [], [], []
    epi_shk, ser_shk, rnd_shk = [], [], []

    for v in clin_path_struct:
        p0 = v["pos_1based"] - 1
        wt_tid = int(tok.convert_tokens_to_ids(v["wt"]))
        mut_tid = int(tok.convert_tokens_to_ids(v["mut"]))
        sep_v = np.abs(np.arange(L_seq) - p0)
        c_sites = np.where((sep_v >= 10) & (dist_3d[p0] < 9.5))[0]
        if len(c_sites) < 4:
            c_sites = np.where((sep_v >= 6) & (dist_3d[p0] < 11.0))[0]

        mut_ids = wt_ids.clone()
        mut_ids[p0 + 1] = mut_tid
        H_mut = get_hidden_at(mut_ids, [l_globe, l_shock])
        base_shock_vec = np.linalg.norm(H_mut[l_shock][c_sites] - H_wt_shock[c_sites], axis=-1)

        with torch.inference_mode():
            m0 = mut_ids.clone().unsqueeze(0).to("cuda"); m0[0, p0 + 1] = mask_tid
            lg0 = torch.log_softmax(model(input_ids=m0).logits[0, p0 + 1, :].to(torch.float32), dim=-1)
            base_llr = float((lg0[mut_tid] - lg0[wt_tid]).item())
            del m0, lg0
        pred_mut_3d = (H_mut[l_globe][ho_s] - mu_gx[None, :]) @ W_globe + mu_gy[None, :]
        base_globe_drift = float(np.mean(np.linalg.norm(pred_mut_3d - pred_wt_3d, axis=1)))

        # 3 Masked-Neighbor Scans over c_sites: (1) WT, (2) MUT (pure epistasis), (3) MUT + Stabilizing Shell Serum!
        lp_wt = eval_masked_neighbor_batch(wt_ids, c_sites)
        lp_mut = eval_masked_neighbor_batch(mut_ids, c_sites)
        rescue_delta = (H_wt_shock[c_sites] - H_mut[l_shock][c_sites]) * 1.2
        lp_ser = eval_masked_neighbor_batch(mut_ids, c_sites, steer_layer=l_shock, steer_shell_sites=c_sites, steer_delta_np=rescue_delta)

        # Rank ALL non-WT substitutions on c_sites by Pure Compensatory Epistasis vs Serum Epistasis!
        epi_cands, ser_cands, all_nonwt = [], [], []
        for k_i, j_pos in enumerate(c_sites):
            wt_j = seq[int(j_pos)]
            wt_j_idx = AA20.index(wt_j)
            for a_i, aa_ch in enumerate(AA20):
                if a_i == wt_j_idx:
                    continue
                # Pure compensatory double-mutant coupling: how much MORE preferred aa_ch becomes when disease mut is present!
                dd_epi = float((lp_mut[k_i, a_i] - lp_mut[k_i, wt_j_idx]) - (lp_wt[k_i, a_i] - lp_wt[k_i, wt_j_idx]))
                dd_ser = float((lp_ser[k_i, a_i] - lp_ser[k_i, wt_j_idx]) - (lp_wt[k_i, a_i] - lp_wt[k_i, wt_j_idx]))
                # Mild viability floor so we don't pick impossible stop-like amino acids (keep viable mutations!)
                sc_epi = dd_epi + 0.15 * float(lp_mut[k_i, a_i])
                sc_ser = dd_ser + 0.15 * float(lp_ser[k_i, a_i])
                epi_cands.append((int(j_pos), aa_ch, sc_epi, dd_epi))
                ser_cands.append((int(j_pos), aa_ch, sc_ser, dd_ser))
                all_nonwt.append((int(j_pos), aa_ch, 0.0))

        epi_cands.sort(key=lambda x: x[2], reverse=True)
        ser_cands.sort(key=lambda x: x[2], reverse=True)
        rnd_pick_idx = rng.choice(len(all_nonwt), size=min(5, len(all_nonwt)), replace=False)
        rnd_cands = [all_nonwt[int(idx)] for idx in rnd_pick_idx]

        # Independently verify top-5 of EACH arm in 100% UNMODIFIED base ESM-2!
        v_epi = [verify_double_mutant_unmodified(mut_ids, p0, mut_tid, wt_tid, c_sites, base_shock_vec, base_llr, base_globe_drift, j, a, dd) for j, a, _, dd in epi_cands[:5]]
        v_ser = [verify_double_mutant_unmodified(mut_ids, p0, mut_tid, wt_tid, c_sites, base_shock_vec, base_llr, base_globe_drift, j, a, dd) for j, a, _, dd in ser_cands[:5]]
        v_rnd = [verify_double_mutant_unmodified(mut_ids, p0, mut_tid, wt_tid, c_sites, base_shock_vec, base_llr, base_globe_drift, j, a, dd) for j, a, dd in rnd_cands]

        # Best of top-5 (and mean of top-5!) for crystal-clear honest comparison
        best_e = max(v_epi, key=lambda d: d["site_llr_gain"])
        best_s = max(v_ser, key=lambda d: d["site_llr_gain"])
        best_r = max(v_rnd, key=lambda d: d["site_llr_gain"])

        epi_llrs.append(best_e["site_llr_gain"]); ser_llrs.append(best_s["site_llr_gain"]); rnd_llrs.append(best_r["site_llr_gain"])
        epi_shk.append(best_e["untouched_shock_reduction_pct"]); ser_shk.append(best_s["untouched_shock_reduction_pct"]); rnd_shk.append(best_r["untouched_shock_reduction_pct"])

        s3_rows.append({
            "arvc_mutant": v["hgvs_p"], "base_llr": round(base_llr, 3), "n_contacts": int(len(c_sites)),
            "best_glasswing_epistasis": best_e,
            "best_savant_serum": best_s,
            "best_random_neighbor_ctrl": best_r,
            "mean_top5_llr_gain": {
                "glasswing_epistasis": round(float(np.mean([d["site_llr_gain"] for d in v_epi])), 3),
                "savant_serum": round(float(np.mean([d["site_llr_gain"] for d in v_ser])), 3),
                "random_ctrl": round(float(np.mean([d["site_llr_gain"] for d in v_rnd])), 3),
            },
            "top5_epistasis": v_epi,
        })
        print(
            f"  [{v['hgvs_p']:7s} base={base_llr:+6.2f}] "
            f"Epistasis {best_e['suppressor']:8s}: dLLR={best_e['site_llr_gain']:+.2f} untShock={best_e['untouched_shock_reduction_pct']:+5.1f}% (dd={best_e['epistasis_score']:+.2f}) | "
            f"Serum {best_s['suppressor']:8s}: dLLR={best_s['site_llr_gain']:+.2f} untShock={best_s['untouched_shock_reduction_pct']:+5.1f}% | "
            f"Rand {best_r['suppressor']:8s}: dLLR={best_r['site_llr_gain']:+.2f} untShock={best_r['untouched_shock_reduction_pct']:+5.1f}%",
            flush=True,
        )

    m5_epi = round(float(np.mean([r["mean_top5_llr_gain"]["glasswing_epistasis"] for r in s3_rows])), 3)
    m5_ser = round(float(np.mean([r["mean_top5_llr_gain"]["savant_serum"] for r in s3_rows])), 3)
    m5_rnd = round(float(np.mean([r["mean_top5_llr_gain"]["random_ctrl"] for r in s3_rows])), 3)
    print(
        f"  [S3 v0.2 SUMMARY (8 ARVC MUTANTS)] "
        f"Best-of-5 dLLR: Epistasis={np.mean(epi_llrs):+.3f} (untShock={np.mean(epi_shk):+.1f}%) | "
        f"Serum={np.mean(ser_llrs):+.3f} (untShock={np.mean(ser_shk):+.1f}%) | "
        f"RandCtrl={np.mean(rnd_llrs):+.3f} (untShock={np.mean(rnd_shk):+.1f}%)\n"
        f"  [MEAN-OF-TOP-5 dLLR (Zero Cherry-Pick!)] Epistasis={m5_epi:+.3f} | Serum={m5_ser:+.3f} vs Random-Neighbor Ctrl={m5_rnd:+.3f}",
        flush=True,
    )

    # =========================================================================
    # EXP S4 v0.2: CONSERVED-SITE PROTEIN HYDRA SOLOIST + BACKUP-HEAD IGNITION!
    # =========================================================================
    print("\n================ EXP S4 v0.2: CONSERVED-SITE PROTEIN HYDRA SOLOIST & BACKUP IGNITION ================", flush=True)
    # Score 90 structured sites masked to pick 30 STRICTLY CONSERVED sites (base ESM-2 top1 == WT with p_wt > 0.70!)
    cand_pool = struct_idx[::4][:90]
    lp_pool = eval_masked_neighbor_batch(wt_ids, cand_pool)
    conserved_sites = []
    for k_i, s_pos in enumerate(cand_pool):
        wt_idx = AA20.index(seq[int(s_pos)])
        probs_k = np.exp(lp_pool[k_i] - np.max(lp_pool[k_i]))
        probs_k /= probs_k.sum()
        if int(np.argmax(probs_k)) == wt_idx and float(probs_k[wt_idx]) >= 0.70:
            conserved_sites.append((float(probs_k[wt_idx]), int(s_pos)))
    conserved_sites.sort(key=lambda x: x[0])  # pick 30 solidly conserved (0.70..0.98) so they're real conserved sites!
    cons30 = [x[1] for x in conserved_sites[:30]]
    _require(len(cons30) >= 20, f"Too few conserved structured sites: {len(cons30)}")
    print(f"  Selected {len(cons30)} strictly conserved PKP2 sites (Base ESM-2 Consensus = 100.0% WT, 0.0% mutated!)", flush=True)

    anti_heads_64 = rank_anticopy_heads(model, top_k=64)

    @torch.inference_mode()
    def eval_hydra_on_conserved(heads_mute: List[Tuple[int, int, float]], audit_ignitions: bool = False) -> Dict[str, Any]:
        """Mask each conserved site individually with selected heads muted globally -> measure true consensus escape,
        base-ESM-2 3D Globe drift, Order delta, and optional Biological Hydra Backup-Head Ignition!
        """
        by_l: Dict[int, List[int]] = {}
        for l_i, h_i, _ in heads_mute:
            by_l.setdefault(l_i, []).append(h_i)

        hooks = []
        for l_i, hs_list in by_l.items():
            mod = model.esm.encoder.layer[l_i].attention.output.dense

            def _mk_m(h_inds):
                def _hk(_m, inp):
                    x = inp[0].clone()
                    for hi in h_inds:
                        x[:, :, hi * dh : (hi + 1) * dh] = 0.0
                    return (x,)
                return _hk

            hooks.append(mod.register_forward_pre_hook(_mk_m(hs_list)))

        top1_aas = []
        mean_entropy = []
        try:
            for s0 in range(0, len(cons30), 8):
                sub = cons30[s0 : s0 + 8]
                b_ids = torch.stack([wt_ids.clone() for _ in range(len(sub))], dim=0).to("cuda")
                for bi, sp in enumerate(sub):
                    b_ids[bi, sp + 1] = mask_tid
                lg = model(input_ids=b_ids).logits.to(torch.float32)
                for bi, sp in enumerate(sub):
                    p20 = torch.softmax(lg[bi, sp + 1, aa20_ids], dim=-1).cpu().numpy()
                    top1_aas.append(AA20[int(np.argmax(p20))])
                    mean_entropy.append(float(-np.sum(p20 * np.log(p20 + 1e-12))))
                del b_ids, lg
        finally:
            for hk in hooks:
                hk.remove()

        muts = [f"{seq[cons30[i]]}{cons30[i]+1}{top1_aas[i]}" for i in range(len(cons30)) if top1_aas[i] != seq[cons30[i]]]
        # Audit resulting multi-mutant sequence in 100% UNMODIFIED base ESM-2!
        des_ids = wt_ids.clone()
        for i, sp in enumerate(cons30):
            des_ids[sp + 1] = int(tok.convert_tokens_to_ids(top1_aas[i]))
        H_d = get_hidden_at(des_ids, [l_globe, l_order])
        pred_d_3d = (H_d[l_globe][ho_s] - mu_gx[None, :]) @ W_globe + mu_gy[None, :]
        drift_A = float(np.mean(np.linalg.norm(pred_d_3d - pred_wt_3d, axis=1)))
        d_ord = float(np.mean(H_d[l_order][ho_s] @ u_ord) - np.mean(H_wt_order[ho_s] @ u_ord))

        ign_info = None
        if audit_ignitions:
            # Measure per-head L2 output norms across ALL layers before vs during Hydra Soloist muting!
            def _capture_head_norms(mute_map):
                norms = np.zeros((n_layers, n_heads), dtype=np.float64)
                hks = []
                for li in range(n_layers):
                    mod = model.esm.encoder.layer[li].attention.output.dense
                    cut_h = set(mute_map.get(li, []))

                    def _mk_cap(layer_i, cset):
                        def _hk(_m, inp):
                            x = inp[0].clone()
                            # Capture norms BEFORE cutting? Wait: capture active norms AFTER upstream cuts!
                            for hi in cset:
                                x[:, :, hi * dh : (hi + 1) * dh] = 0.0
                            xf = x[0, 1 : L_seq + 1, :].view(L_seq, n_heads, dh).to(torch.float32)
                            norms[layer_i] = torch.linalg.norm(xf, dim=-1).mean(dim=0).cpu().numpy()
                            return (x,)
                        return _hk

                    hks.append(mod.register_forward_pre_hook(_mk_cap(li, cut_h)))
                try:
                    _ = model(input_ids=wt_ids.unsqueeze(0).to("cuda"))
                finally:
                    for hk in hks:
                        hk.remove()
                return norms

            n_base = _capture_head_norms({})
            n_muted = _capture_head_norms(by_l)
            ignited = []
            muted_set = {(l_i, h_i) for l_i, h_i, _ in heads_mute}
            for li in range(n_layers):
                for hi in range(n_heads):
                    if (li, hi) in muted_set:
                        continue
                    rel = (n_muted[li, hi] - n_base[li, hi]) / (n_base[li, hi] + 1e-12)
                    if rel >= 0.10:
                        ignited.append((f"L{li}.H{hi}", round(100.0 * rel, 1)))
            ignited.sort(key=lambda x: x[1], reverse=True)
            ign_info = {"ignited_gt10pct_count": len(ignited), "top6_ignited_bio_backups": ignited[:6]}

        return {
            "escaped_of_n": len(muts),
            "escape_pct": round(100.0 * len(muts) / len(cons30), 1),
            "mean_entropy_nats": round(float(np.mean(mean_entropy)), 3),
            "base_esm2_3d_globe_drift_A": round(drift_A, 3),
            "base_esm2_order_delta": round(d_ord, 3),
            "sample_escapes": muts[:8],
            "hydra_backup_ignitions": ign_info,
        }

    s4_sweep = {}
    s4_sweep["BASE_CONSENSUS"] = eval_hydra_on_conserved([])
    print(f"  [BASE_CONSENSUS      ] Escaped={s4_sweep['BASE_CONSENSUS']['escaped_of_n']}/{len(cons30)} ({s4_sweep['BASE_CONSENSUS']['escape_pct']}%) | H={s4_sweep['BASE_CONSENSUS']['mean_entropy_nats']} nats | 3D={s4_sweep['BASE_CONSENSUS']['base_esm2_3d_globe_drift_A']}A", flush=True)

    for k_cut in (16, 32, 48):
        ac_cut = anti_heads_64[:k_cut]
        rn_cut = [(l_i, int(rng.integers(0, n_heads)), 0.0) for l_i, _, _ in ac_cut]
        res_ac = eval_hydra_on_conserved(ac_cut, audit_ignitions=(k_cut == 32))
        res_rn = eval_hydra_on_conserved(rn_cut, audit_ignitions=False)
        s4_sweep[f"HYDRA_ANTICOPY_K{k_cut}"] = res_ac
        s4_sweep[f"RAND_CTRL_K{k_cut}"] = res_rn
        print(
            f"  [HYDRA_ANTICOPY K={k_cut:2d}] Escaped={res_ac['escaped_of_n']:2d}/{len(cons30)} ({res_ac['escape_pct']:4.1f}%) | H={res_ac['mean_entropy_nats']:.3f} | 3D={res_ac['base_esm2_3d_globe_drift_A']:.2f}A | dOrd={res_ac['base_esm2_order_delta']:+.2f} | ex={res_ac['sample_escapes'][:4]}\n"
            f"  [RAND_CTRL      K={k_cut:2d}] Escaped={res_rn['escaped_of_n']:2d}/{len(cons30)} ({res_rn['escape_pct']:4.1f}%) | H={res_rn['mean_entropy_nats']:.3f} | 3D={res_rn['base_esm2_3d_globe_drift_A']:.2f}A | dOrd={res_rn['base_esm2_order_delta']:+.2f}",
            flush=True,
        )
        if res_ac["hydra_backup_ignitions"] is not None:
            ig = res_ac["hydra_backup_ignitions"]
            print(f"    >>> BIOLOGICAL HYDRA IGNITION (@ K=32): {ig['ignited_gt10pct_count']} dormant bio-heads surged >=+10%! Top-6: {ig['top6_ignited_bio_backups']}", flush=True)

    # FINAL DELSHA == 0 CHECK!
    sha_after, _, _ = fast_exact_delsha(model)
    delsha_zero = sha_before == sha_after
    _require(delsha_zero, "CRITICAL: Model weights mutated! DelSHA != 0!")
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n[JUBILEE SAVANT BIO v0.2 COMPLETE] DelSHA==0: {delsha_zero} | Peak VRAM: {peak_vram} GB | Elapsed: {elapsed}s", flush=True)

    return {
        "engine": "Jubilee Savant Bio v0.2 — Masked-Neighbor Epistasis Rescue & Conserved-Site Protein Hydra Soloist",
        "model": model_id,
        "gpu": gpu_name,
        "params": n_params,
        "delsha_zero": delsha_zero,
        "sha256_prefix": sha_before[:24],
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": elapsed,
        "exp_s3_v02_masked_epistasis_rescue": {
            "best_of_5_mean_llr_gain": {
                "glasswing_epistasis": round(float(np.mean(epi_llrs)), 3),
                "savant_serum": round(float(np.mean(ser_llrs)), 3),
                "random_neighbor_ctrl": round(float(np.mean(rnd_llrs)), 3),
            },
            "mean_of_top5_llr_gain": {
                "glasswing_epistasis": m5_epi,
                "savant_serum": m5_ser,
                "random_neighbor_ctrl": m5_rnd,
            },
            "best_of_5_mean_untouched_shock_reduction_pct": {
                "glasswing_epistasis": round(float(np.mean(epi_shk)), 2),
                "savant_serum": round(float(np.mean(ser_shk)), 2),
                "random_neighbor_ctrl": round(float(np.mean(rnd_shk)), 2),
            },
            "mutants": s3_rows,
        },
        "exp_s4_v02_conserved_hydra_soloist": {
            "n_conserved_sites": len(cons30),
            "sweep": s4_sweep,
        },
    }


def _run_local_preflight() -> int:
    import numpy as np

    _require(PKP2_JSON_LOCAL.exists(), f"Missing {PKP2_JSON_LOCAL}")
    pkp2 = json.loads(PKP2_JSON_LOCAL.read_text(encoding="utf-8"))
    coords = np.array(pkp2["ca_coords_angstrom"], dtype=np.float64)
    dist_3d, _ = compute_3d_distance_and_exposure(coords)
    clin_s = [v for v in pkp2["clinvar_missense"]["pathogenic"] if v["in_structured_arm"]]
    _require(len(clin_s) == 8, f"Expected 8 structured ARVC mutants, got {len(clin_s)}")
    for v in clin_s:
        p0 = v["pos_1based"] - 1
        sep = np.abs(np.arange(len(pkp2["sequence"])) - p0)
        cs = np.where((sep >= 10) & (dist_3d[p0] < 9.5))[0]
        if len(cs) < 4:
            cs = np.where((sep >= 6) & (dist_3d[p0] < 11.0))[0]
        _require(len(cs) >= 4, f"Need >=4 contacts for untouched-shell shockwave on {v['hgvs_p']}")
    print(json.dumps({"preflight": "JUBILEE_SAVANT_BIO_V0_2_PASS", "structured_arvc_mutants": len(clin_s)}, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Jubilee Savant Bio v0.2 — Masked Epistasis & Conserved Hydra")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)

    if args.preflight:
        return _run_local_preflight()

    _require(PKP2_JSON_LOCAL.exists(), f"Missing {PKP2_JSON_LOCAL}")
    import modal  # type: ignore[import-not-found]

    app = modal.App("jubilee-savant-bio-v0-2-pkp2")
    vol = modal.Volume.from_name(args.volume, create_if_missing=True)
    image = (
        modal.Image.from_registry(DEFAULT_IMAGE)
        .env({
            "PYTHONPATH": "/root",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": "/cache/hf_home",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        })
        .run_commands(
            "for py in /opt/conda/bin/python /opt/venv/bin/python /opt/*/bin/python /usr/local/bin/python /usr/bin/python3; do "
            "if test -x \"$py\" && \"$py\" -c 'import torch'; then "
            "\"$py\" -m pip install --break-system-packages --no-cache-dir transformers safetensors huggingface_hub accelerate; "
            "break; fi; done"
        )
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_jubilee_savant_bio_v0_2_modal.py")
        .add_local_file(str(PKP2_JSON_LOCAL.resolve()), remote_path="/root/pkp2_ground_truth.json")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=1200)(_remote_run_savant_bio_v02)

    print(f"[LAUNCHER] Dispatching Jubilee Savant Bio v0.2 ({args.model}) to Modal {args.gpu}...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model.split("/")[-1].lower().replace(".", "_").replace("-", "_")
    p_out = out_dir / f"jubilee_savant_bio_v0_2_{slug}_pkp2_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ JUBILEE SAVANT BIO v0.2 ({args.model}) SAVED ================")
    print(f"Saved: {p_out}")
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
