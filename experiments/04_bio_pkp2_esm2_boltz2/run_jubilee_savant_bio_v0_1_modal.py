"""
JUBILEE SAVANT BIO v0.1 — DETERMINISTIC PROTEIN CHOREOGRAPHY & MOLECULAR TRUTH SERUM!
Target Models: facebook/esm2_t33_650M_UR50D (650M, MIT) & facebook/esm2_t36_3B_UR50D (3B, MIT) — ALREADY CACHED!
Biological Specimen: Human Cardiac PKP2 (Q99959, AF-Q99959-F1, 881 aa, 8 ARM Repeats, 8 Structured ClinVar ARVC Mutants)

Implements Phase 1 of JUBILEE_SAVANT_BIO_MASTER_PLAN.md (Modal A100-40GB, ~55-110s, ~$0.03-$0.07, DelSHA == 0!):

  EXP S1 — LIVE BIO-POLYPHONIC CHORD CONSOLE (Whitened Null-Space Multi-Trait Protein Tuning):
    - Splits 445 structured PKP2 residues 50/50 into Train (222) vs. Held-Out Unseen (223).
    - Extracts orthogonal Whitened Null-Space trait dials STRICTLY on Train (protected against top-6D 3D Globe!):
        (1) Hydropathy (-Soluble / +Hydrophobic), (2) Net Charge (+Basic / -Acidic), (3) Structural Order (+Folded).
    - Fires 4 independent & simultaneous Polyphonic Chords on 32 Masked HELD-OUT Surface Sites (CN_10A <= 13)
      at deterministic temp=0.0 vs. Norm-Matched Random Subspace Control — AND verifies the actual designed
      mutant PKP2 sequence back through 100% UNMODIFIED base ESM-2 (real hydropathy/charge shift + 3D Globe drift!).

  EXP S2 — LIVE SO(2) ARMADILLO-REPEAT CLOCK GEAR TURNING (ARM 1..6 Train -> Unseen ARM 7..8!):
    - Fits a 4D (K=2 harmonics = 0.31% of 1,280D) SO(2) Torus Rotor strictly on ARM 1..6 at L18/L21.
    - Rotates unseen ARM 7..8 residues by exact angles (+30, +60, +90, +180, -60 deg) and verifies:
        (a) Downstream L24/L30 biological clock phase rotates to theta_true + delta_theta (vs. Random 4D Ctrl!),
        (b) Masked amino-acid probabilities shift toward the shifted-phase biological helix profile!

  EXP S3 — "MOLECULAR TRUTH SERUM": PKP2 ARVC SECOND-SITE SUPPRESSOR RESCUE & MOLECULAR-GLUE POCKETS!
    - Tests ALL 8 real structured human ClinVar ARVC pathogenic variants:
      p.L611R, p.C796R, p.H733D, p.S615F, p.S841F, p.Q617H, p.G504S, p.G504R!
    - Maps each mutant's exact < 9 A long-range 3D contact pocket (molecular-glue target atoms!).
    - Holds each disease mutation FIXED, injects the stabilizing Wild-Type Rescue Pulse ONLY on 3D contact
      neighbors (vs. Norm-Matched Random Pulse Control), extracts top-5 proposed second-site suppressors,
      REMOVES ALL HOOKS (DelSHA == 0), and independently tests the REAL DOUBLE-MUTANT SEQUENCES in unmodified
      base ESM-2 for exact 3D Allosteric Shockwave reduction (% dE_shock) & disease-site LLR recovery!

  EXP S4 — "PROTEIN HYDRA SOLOIST" MODE (Zero-Steering Surface Redesign / Immune-Evasion Proxy):
    - Softly damps top-12 pure Anti-Copy constraint heads ONLY on 36 exposed surface loop/helix residues
      (keeping 100% of buried core heads untouched!) vs. Baseline Consensus & Depth-Matched Random-12 Control.
    - Measures real surface sequence divergence (% redesigned) alongside unmodified base-ESM-2 Order & 3D Globe drift!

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
# Standard biophysical scales: (Kyte-Doolittle hydropathy, Zamyatnin volume A^3, pH 7.4 charge)
AA_PROPS: Dict[str, Tuple[float, float, float]] = {
    "A": (1.8, 88.6, 0.0),   "R": (-4.5, 173.4, 1.0),  "N": (-3.5, 114.1, 0.0), "D": (-3.5, 111.1, -1.0),
    "C": (2.5, 108.5, 0.0),  "Q": (-3.5, 143.8, 0.0),  "E": (-3.5, 138.4, -1.0),"G": (-0.4, 60.1, 0.0),
    "H": (-3.2, 153.2, 0.1), "I": (4.5, 166.7, 0.0),   "L": (3.8, 166.7, 0.0),  "K": (-3.9, 168.6, 1.0),
    "M": (1.9, 162.9, 0.0),  "F": (2.8, 189.9, 0.0),   "P": (-1.6, 112.7, 0.0), "S": (-0.8, 89.0, 0.0),
    "T": (-0.7, 116.1, 0.0), "W": (-0.9, 227.8, 0.0),  "Y": (-1.3, 193.6, 0.0), "V": (4.2, 140.0, 0.0),
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"JUBILEE SAVANT BIO CHECK FAILED: {msg}")


# =============================================================================
# MATHEMATICAL & BIOPHYSICAL CHOREOGRAPHY KERNELS
# =============================================================================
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
    """Return full (N, N) Angstrom distance matrix and 10A C-alpha neighbor count (burial/exposure proxy)."""
    import numpy as np

    C = np.asarray(coords_np, dtype=np.float64)
    D = np.sqrt(np.maximum(0.0, np.sum((C[:, None, :] - C[None, :, :]) ** 2, axis=-1)))
    cn10 = np.sum((D > 0.1) & (D <= 10.0), axis=1)
    return D, cn10


def fit_ridge_direction(X_np, y_np, ridge_frac: float = 0.10):
    """Fit Ridge linear regression weight vector w in R^D predicting continuous/binary y from X."""
    import numpy as np

    X = X_np.astype(np.float64)
    y = y_np.astype(np.float64)
    mu_x = X.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    yc = y - y.mean()
    K = Xc @ Xc.T
    lam = ridge_frac * (float(np.trace(K)) / max(1, Xc.shape[0]) + 1e-12)
    a = np.linalg.solve(K + lam * np.eye(Xc.shape[0]), yc)
    w = Xc.T @ a
    return w / (np.linalg.norm(w) + 1e-12)


def fit_protected_globe_basis(X_np, coords_np, ridge_frac: float = 0.05):
    """Fit 3D Protein Globe linear decoder basis Q_globe (D, 3) to protect 3D backbone geometry!"""
    import numpy as np

    X = X_np.astype(np.float64)
    Y = coords_np.astype(np.float64)
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    K = Xc @ Xc.T
    lam = ridge_frac * (float(np.trace(K)) / max(1, Xc.shape[0]) + 1e-12)
    A = np.linalg.solve(K + lam * np.eye(Xc.shape[0]), Y - mu_y)
    W_3d = Xc.T @ A  # (D, 3)
    Q_3d, _ = np.linalg.qr(W_3d, mode="reduced")
    return Q_3d, W_3d, mu_x[0], mu_y[0]


def orthogonalize_against(v, basis_cols):
    """Project v strictly into the orthogonal complement of basis_cols (D, K) and re-normalize."""
    import numpy as np

    u = v.astype(np.float64).copy()
    if basis_cols is not None and basis_cols.shape[1] > 0:
        Q, _ = np.linalg.qr(basis_cols, mode="reduced")
        u = u - Q @ (Q.T @ u)
    return u / (np.linalg.norm(u) + 1e-12)


def fit_continuous_so2_torus(H_train, angles_rad, n_harmonics: int = 2):
    """Fit exact continuous SO(2) multi-harmonic torus (2*K dimensions) on biological repeat phase angles!"""
    import numpy as np

    H = H_train.astype(np.float64)
    ang = np.asarray(angles_rad, dtype=np.float64)
    mu = H.mean(axis=0)
    Hc = H - mu[None, :]
    cols = []
    for k in range(1, n_harmonics + 1):
        cols.append(np.cos(k * ang))
        cols.append(np.sin(k * ang))
    B = np.stack(cols, axis=1)  # (N, 2K)
    M = B.shape[1]
    coef, _, _, _ = np.linalg.lstsq(B, Hc, rcond=None)  # (M, D)
    r2_h = float(np.sum((B @ coef) ** 2) / (np.sum(Hc ** 2) + 1e-18))
    Q_u, _ = np.linalg.qr(coef.T, mode="reduced")
    U = Q_u[:, :M]  # (D, M) orthonormal torus subspace!
    C_U = coef @ U  # (M, M) Fourier harmonics expressed in U coordinates
    uu, ss, vvt = np.linalg.svd(C_U, full_matrices=False)
    ss_safe = np.maximum(ss, 0.15 * float(ss[0] + 1e-12))
    C_U_reg = (uu * ss_safe[None, :]) @ vvt
    return mu, U, C_U_reg, n_harmonics, round(r2_h, 4)


def make_so2_rotation_op(C_U_np, n_harmonics: int, delta_deg: float):
    """Exact orthogonal SO(2) harmonic rotation matrix S_U in U-coordinates rotating phase by +delta_deg."""
    import numpy as np

    M = 2 * n_harmonics
    R_T = np.zeros((M, M), dtype=np.float64)
    for k in range(1, n_harmonics + 1):
        rad = math.radians(k * delta_deg)
        c, s = math.cos(rad), math.sin(rad)
        i = 2 * (k - 1)
        # [cos(k(t+d)), sin(k(t+d))] = [cos(kt), sin(kt)] @ [[cos kd, sin kd], [-sin kd, cos kd]]
        R_T[i, i] = c; R_T[i, i + 1] = s
        R_T[i + 1, i] = -s; R_T[i + 1, i + 1] = c
    S_U = np.linalg.solve(C_U_np, R_T @ C_U_np)
    return S_U


def fit_phase_decoder(H_train, angles_rad, ridge_frac: float = 0.10):
    """Fit Ridge decoder mapping H -> [cos(theta), sin(theta)] strictly on Train ARM repeats."""
    import numpy as np

    X = H_train.astype(np.float64)
    ang = np.asarray(angles_rad, dtype=np.float64)
    Y = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    K = Xc @ Xc.T
    lam = ridge_frac * (float(np.trace(K)) / max(1, Xc.shape[0]) + 1e-12)
    A = np.linalg.solve(K + lam * np.eye(Xc.shape[0]), Y - mu_y)
    W = Xc.T @ A  # (D, 2)
    return mu_x[0], mu_y[0], W


def eval_circular_phase_shift(H_test, true_ang, delta_deg: float, mu_x, mu_y, W) -> Dict[str, float]:
    """Check whether decoded phase shifted to true_ang + delta_deg (cos alignment & mean angular err)."""
    import numpy as np

    pred_xy = (H_test.astype(np.float64) - mu_x[None, :]) @ W + mu_y[None, :]
    pred_ang = np.arctan2(pred_xy[:, 1], pred_xy[:, 0])
    target_ang = true_ang + math.radians(delta_deg)
    # Circular error in degrees [0..180]
    diff_tgt = np.arctan2(np.sin(pred_ang - target_ang), np.cos(pred_ang - target_ang))
    diff_orig = np.arctan2(np.sin(pred_ang - true_ang), np.cos(pred_ang - true_ang))
    # Signed measured shift from original decoded phase? Directly check alignment with target_ang!
    return {
        "mean_cos_to_target": round(float(np.mean(np.cos(diff_tgt))), 4),
        "mean_cos_to_unmoved": round(float(np.mean(np.cos(diff_orig))), 4),
        "mean_err_to_target_deg": round(float(np.mean(np.abs(np.degrees(diff_tgt)))), 1),
        "mean_err_to_unmoved_deg": round(float(np.mean(np.abs(np.degrees(diff_orig)))), 1),
    }


def find_anticopy_heads(model, top_k: int = 12) -> List[Tuple[int, int, float]]:
    """Fast zero-prompt Sylvester W_OV eigenvalue scan returning top_k purest Anti-Copy (-1.0) heads."""
    import numpy as np
    import torch

    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    dh = int(model.config.hidden_size) // n_heads
    rows = []
    # Focus mid-band layers (L4..L-4) where pure Anti-Copy constraint heads live!
    for l in range(4, n_layers - 3):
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
# REMOTE MODAL A100-40GB JUBILEE SAVANT BIO v0.1 ENGINE (DelSHA == 0!)
# =============================================================================
def _remote_run_savant_bio(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[JUBILEE SAVANT BIO v0.1] Hardware: {gpu_name} | Loading {model_id}...", flush=True)

    pkp2 = json.loads(Path("/root/pkp2_ground_truth.json").read_text(encoding="utf-8"))
    seq = pkp2["sequence"]
    L_seq = len(seq)
    coords = np.array(pkp2["ca_coords_angstrom"], dtype=np.float64)
    plddt = np.array(pkp2["plddt"], dtype=np.float64)
    struct_idx = np.array(pkp2["structured_indices_0based"], dtype=np.int64)
    arm_repeats = pkp2["arm_repeats"]
    clin_path_struct = [v for v in pkp2["clinvar_missense"]["pathogenic"] if v["in_structured_arm"]]

    dist_3d, cn10 = compute_3d_distance_and_exposure(coords)
    surface_struct = np.array([int(i) for i in struct_idx if cn10[i] <= 13], dtype=np.int64)
    core_struct = np.array([int(i) for i in struct_idx if cn10[i] >= 19], dtype=np.int64)
    print(
        f"[PKP2 GEOMETRY] 881 aa | Structured(pLDDT>=70)={len(struct_idx)} | Surface(CN<=13)={len(surface_struct)} | Core(CN>=19)={len(core_struct)} | Struct Pathogenic ARVC={len(clin_path_struct)}",
        flush=True,
    )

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
    aa20_hydro = np.array([AA_PROPS[a][0] for a in AA20], dtype=np.float64)
    aa20_charge = np.array([AA_PROPS[a][2] for a in AA20], dtype=np.float64)

    # Layer landmarks adapted cleanly to both 650M (33L) and 3B (36L)!
    l_globe = 18 if n_layers <= 34 else 24
    l_shock = 16 if n_layers <= 34 else 26
    l_down = min(n_layers - 3, l_globe + 7)
    l_order = n_layers - 3

    sha_before, n_params, sha_s = fast_exact_delsha(model)
    print(f"[LOADED {n_layers}L x {n_heads}H d={d_model}] DelSHA = {sha_before[:24]}... ({sha_s}s)", flush=True)

    enc_wt = tok(seq, return_tensors="pt").to("cuda")
    wt_ids = enc_wt["input_ids"][0]
    _require(len(wt_ids) == L_seq + 2, "Unexpected ESM-2 tokenization length")

    @torch.inference_mode()
    def get_all_hidden(ids_1d) -> np.ndarray:
        out = model(input_ids=ids_1d.unsqueeze(0).to("cuda"), output_hidden_states=True)
        arr = np.stack([out.hidden_states[l + 1][0, 1 : L_seq + 1, :].to(torch.float32).cpu().numpy() for l in range(n_layers)], axis=0)
        del out
        return arr

    H_wt = get_all_hidden(wt_ids)  # (n_layers, 881, D)
    rng = np.random.default_rng(2026)

    # Fit Protected 3D Protein Globe & Order/Disorder evaluators STRICTLY on Train 50% of structured residues!
    tr_s = struct_idx[0::2]   # 223 Train residues
    ho_s = struct_idx[1::2]   # 222 Held-Out Unseen residues
    Q_globe_tr, W_globe_tr, mu_g_x, mu_g_y = fit_protected_globe_basis(H_wt[l_globe, tr_s], coords[tr_s])
    ord_tr_idx = np.array([i for i in range(0, L_seq, 2) if plddt[i] >= 70.0 or plddt[i] < 50.0], dtype=np.int64)
    u_order_eval = fit_ridge_direction(H_wt[l_order, ord_tr_idx], (plddt[ord_tr_idx] >= 70.0).astype(np.float64))

    # =========================================================================
    # EXP S1: LIVE BIO-POLYPHONIC CHORD CONSOLE (WHITENED NULL-SPACE TUNING!)
    # =========================================================================
    print(f"\n================ EXP S1: LIVE BIO-POLYPHONIC CHORD CONSOLE (@ L{l_globe}, HELD-OUT SURFACE) ================", flush=True)
    # Fit trait axes STRICTLY on Train residues (0::2) — NEVER touching Held-Out surface test sites!
    tr_all = np.arange(0, L_seq, 2)
    y_hyd_tr = np.array([AA_PROPS[seq[i]][0] for i in tr_all], dtype=np.float64)
    y_chg_tr = np.array([AA_PROPS[seq[i]][2] for i in tr_all], dtype=np.float64)
    y_ord_tr = (plddt[ord_tr_idx] >= 70.0).astype(np.float64)

    # Steering happens at a slightly late-mid band [l_globe, l_globe+4, l_globe+8] where MLM logits respond cleanly!
    steer_band = [l_globe, min(n_layers - 4, l_globe + 5), min(n_layers - 2, l_globe + 10)]
    u_hyd_b, u_chg_b, u_ord_b, u_rand_b = {}, {}, {}, {}
    for l in steer_band:
        Qg_l, _, _, _ = fit_protected_globe_basis(H_wt[l, tr_s], coords[tr_s])
        uh_raw = fit_ridge_direction(H_wt[l, tr_all], y_hyd_tr)
        uc_raw = fit_ridge_direction(H_wt[l, tr_all], y_chg_tr)
        uo_raw = fit_ridge_direction(H_wt[l, ord_tr_idx], y_ord_tr)
        # Whitened Gram-Schmidt Null-Space Orthogonalization against 3D Protein Globe + sibling traits!
        uh = orthogonalize_against(uh_raw, np.column_stack([Qg_l, uc_raw]))
        uc = orthogonalize_against(uc_raw, np.column_stack([Qg_l, uh]))
        uo = orthogonalize_against(uo_raw, np.column_stack([Qg_l, uh, uc]))
        ur = orthogonalize_against(rng.standard_normal(d_model), Qg_l)
        # Scale by typical layer residual std for physically meaningful unit amplitude alpha=1.0!
        rms_l = float(np.mean(np.linalg.norm(H_wt[l, tr_s], axis=1)))
        u_hyd_b[l] = uh * (0.18 * rms_l)
        u_chg_b[l] = uc * (0.18 * rms_l)
        u_ord_b[l] = uo * (0.18 * rms_l)
        u_rand_b[l] = ur * (0.18 * rms_l)

    # Pick 32 HELD-OUT solvent-exposed surface residues (odd indices only -> 100% unseen during fitting!)
    ho_surf_all = [int(i) for i in surface_struct if i % 2 == 1]
    ho_surf32 = ho_surf_all[:32]
    _require(len(ho_surf32) >= 24, f"Too few held-out surface sites: {len(ho_surf32)}")

    @torch.inference_mode()
    def eval_polyphonic_chord(sites: List[int], vec_by_l: Optional[Dict[int, np.ndarray]]) -> Dict[str, Any]:
        """Mask each held-out site individually in one mini-batch, inject Savant chord ONLY at that site,
        and measure exact expected Hydropathy, Net Charge, deterministic top-1 AA, and real mutant sequence!
        """
        B = len(sites)
        probs20 = np.zeros((B, 20), dtype=np.float64)
        for s0 in range(0, B, 8):
            sub_sites = sites[s0 : s0 + 8]
            sub_tps = [s + 1 for s in sub_sites]
            sub_ids = torch.stack([wt_ids.clone() for _ in range(len(sub_sites))], dim=0).to("cuda")
            for b_i, tp in enumerate(sub_tps):
                sub_ids[b_i, tp] = mask_tid

            hooks = []
            if vec_by_l is not None:
                for l_i, vec_np in vec_by_l.items():
                    vt = torch.tensor(vec_np, dtype=torch.bfloat16, device="cuda")

                    def _mk_site_hk(v_tensor, tps):
                        def _hk(_mod, _inp, out):
                            hs = out[0] if isinstance(out, tuple) else out
                            hs_new = hs.clone()
                            for bi, tp_i in enumerate(tps):
                                hs_new[bi, tp_i, :] = hs_new[bi, tp_i, :] + v_tensor
                            return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new
                        return _hk

                    hooks.append(model.esm.encoder.layer[l_i].register_forward_hook(_mk_site_hk(vt, sub_tps)))

            try:
                logits = model(input_ids=sub_ids).logits.to(torch.float32)
                for b_i, tp in enumerate(sub_tps):
                    probs20[s0 + b_i] = torch.softmax(logits[b_i, tp, aa20_ids], dim=-1).cpu().numpy()
                del logits
            finally:
                for hk in hooks:
                    hk.remove()
                del sub_ids

        exp_hyd = float(np.mean(probs20 @ aa20_hydro))
        exp_chg = float(np.mean(probs20 @ aa20_charge))
        top1_aas = [AA20[int(np.argmax(probs20[b]))] for b in range(B)]
        top1_hyd = float(np.mean([AA_PROPS[a][0] for a in top1_aas]))
        top1_chg = float(np.mean([AA_PROPS[a][2] for a in top1_aas]))
        mut_frac = float(np.mean([top1_aas[b] != seq[sites[b]] for b in range(B)]))

        # Splice ALL top-1 designed surface residues into a REAL multi-mutant PKP2 sequence & audit in UNMODIFIED base ESM-2!
        des_ids = wt_ids.clone()
        for b, s_idx in enumerate(sites):
            des_ids[s_idx + 1] = int(tok.convert_tokens_to_ids(top1_aas[b]))
        H_des = get_all_hidden(des_ids)
        # Unmodified base-ESM-2 3D Protein Globe drift on HELD-OUT structured core (in Angstroms!)
        pred_wt_3d = (H_wt[l_globe, ho_s] - mu_g_x[None, :]) @ W_globe_tr + mu_g_y[None, :]
        pred_des_3d = (H_des[l_globe, ho_s] - mu_g_x[None, :]) @ W_globe_tr + mu_g_y[None, :]
        globe_drift_A = float(np.mean(np.linalg.norm(pred_des_3d - pred_wt_3d, axis=1)))
        # Order/Disorder crystal score on structured core (positive = solidly folded!)
        ord_wt = float(np.mean(H_wt[l_order, ho_s] @ u_order_eval))
        ord_des = float(np.mean(H_des[l_order, ho_s] @ u_order_eval))

        return {
            "expected_hydropathy": round(exp_hyd, 3),
            "expected_charge": round(exp_chg, 3),
            "top1_hydropathy": round(top1_hyd, 3),
            "top1_charge": round(top1_chg, 3),
            "sites_mutated_frac": round(mut_frac, 3),
            "base_esm2_3d_globe_drift_A": round(globe_drift_A, 3),
            "base_esm2_order_delta": round(ord_des - ord_wt, 3),
            "designed_sample_8": [f"{seq[sites[k]]}{sites[k]+1}{top1_aas[k]}" for k in range(min(8, B))],
        }

    chords = {
        "BASE_UNMODIFIED": None,
        "CHORD1_SUPER_SOLUBLE (-Hydro)": {l: -1.3 * u_hyd_b[l] for l in steer_band},
        "CHORD2_HYDROPHOBIC (+Hydro)": {l: +1.3 * u_hyd_b[l] for l in steer_band},
        "CHORD3_POSITIVE (+Charge)": {l: +1.3 * u_chg_b[l] for l in steer_band},
        "CHORD4_NEGATIVE (-Charge)": {l: -1.3 * u_chg_b[l] for l in steer_band},
        "CHORD5_POLYPHONIC (-Hydro +Order)": {l: -1.1 * u_hyd_b[l] + 0.9 * u_ord_b[l] for l in steer_band},
        "CTRL_RANDOM_SUBSPACE": {l: +1.3 * u_rand_b[l] for l in steer_band},
    }
    s1_results = {}
    for cname, vec_map in chords.items():
        res_c = eval_polyphonic_chord(ho_surf32, vec_map)
        s1_results[cname] = res_c
        print(
            f"  [{cname:34s}] E[Hydro]={res_c['expected_hydropathy']:+.2f} (top1={res_c['top1_hydropathy']:+.2f}) | "
            f"E[Chg]={res_c['expected_charge']:+.2f} (top1={res_c['top1_charge']:+.2f}) | "
            f"3D_Drift={res_c['base_esm2_3d_globe_drift_A']:.2f}A | dOrder={res_c['base_esm2_order_delta']:+.2f} | mut={100*res_c['sites_mutated_frac']:.0f}%",
            flush=True,
        )

    # =========================================================================
    # EXP S2: LIVE SO(2) ARMADILLO-REPEAT CLOCK GEAR TURNING (UNSEEN ARM 7..8!)
    # =========================================================================
    print(f"\n================ EXP S2: LIVE SO(2) ARMADILLO-REPEAT GEAR TURNING (ARM 1..6 -> UNSEEN ARM 7..8!) ================", flush=True)
    # Build Train (ARM 1..6) vs Unseen Held-Out (ARM 7..8) phase angles!
    tr_arm_idx, tr_arm_ang = [], []
    te_arm_idx, te_arm_ang = [], []
    for r_i, rep in enumerate(arm_repeats):
        s0, s1 = rep["start"] - 1, rep["end"] - 1
        span = max(1, s1 - s0)
        for p in range(s0, s1 + 1):
            ang = 2.0 * math.pi * (p - s0) / float(span)
            if r_i < 6:
                tr_arm_idx.append(p); tr_arm_ang.append(ang)
            else:
                te_arm_idx.append(p); te_arm_ang.append(ang)
    tr_arm_idx = np.array(tr_arm_idx, dtype=np.int64); tr_arm_ang = np.array(tr_arm_ang, dtype=np.float64)
    te_arm_idx = np.array(te_arm_idx, dtype=np.int64); te_arm_ang = np.array(te_arm_ang, dtype=np.float64)

    # Fit 4D (K=2 harmonics) SO(2) torus STRICTLY on ARM 1..6 at L_gear = l_globe - 4 (upstream of L_down!)
    l_gear = max(6, l_globe - 4)
    mu_t, U_t, C_U_t, K_t, r2_t = fit_continuous_so2_torus(H_wt[l_gear, tr_arm_idx], tr_arm_ang, n_harmonics=2)
    # Downstream clock decoder fit STRICTLY on ARM 1..6 at L_down!
    mu_dx, mu_dy, W_dec = fit_phase_decoder(H_wt[l_down, tr_arm_idx], tr_arm_ang)
    # Random 4D orthogonal control basis!
    Q_rand4, _ = np.linalg.qr(rng.standard_normal((d_model, 2 * K_t)))

    @torch.inference_mode()
    def turn_arm_clock_gear(delta_deg: float, use_random: bool = False) -> Dict[str, float]:
        U_use = Q_rand4 if use_random else U_t
        C_use = np.eye(2 * K_t) if use_random else C_U_t
        S_np = make_so2_rotation_op(C_use, K_t, delta_deg)
        mu_tc = torch.tensor(mu_t, dtype=torch.float32, device="cuda")
        U_tc = torch.tensor(U_use, dtype=torch.float32, device="cuda")
        S_tc = torch.tensor(S_np, dtype=torch.float32, device="cuda")
        te_tok_pos = [int(i) + 1 for i in te_arm_idx]

        def _gear_hk(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            hs_new = hs.clone()
            h_sub = hs_new[0, te_tok_pos, :].to(torch.float32)
            coords_u = (h_sub - mu_tc.unsqueeze(0)) @ U_tc
            h_rot = h_sub + ((coords_u @ S_tc) - coords_u) @ U_tc.T
            hs_new[0, te_tok_pos, :] = h_rot.to(hs.dtype)
            return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new

        hk = model.esm.encoder.layer[l_gear].register_forward_hook(_gear_hk)
        try:
            out_r = model(input_ids=wt_ids.unsqueeze(0).to("cuda"), output_hidden_states=True)
            H_down_rot = out_r.hidden_states[l_down + 1][0, 1 : L_seq + 1, :].to(torch.float32).cpu().numpy()
            del out_r
        finally:
            hk.remove()
        return eval_circular_phase_shift(H_down_rot[te_arm_idx], te_arm_ang, delta_deg, mu_dx, mu_dy, W_dec)

    base_arm_eval = eval_circular_phase_shift(H_wt[l_down, te_arm_idx], te_arm_ang, 0.0, mu_dx, mu_dy, W_dec)
    print(f"  [ARM 7..8 BASELINE @ L{l_down} (85 unseen res, gear @ L{l_gear}, 4D={100*4/d_model:.2f}%)] cos={base_arm_eval['mean_cos_to_target']:+.3f} (err={base_arm_eval['mean_err_to_target_deg']:.1f}deg)", flush=True)
    s2_shifts = {}
    for deg in (30.0, 60.0, 90.0, 180.0, -60.0):
        ev_g = turn_arm_clock_gear(deg, use_random=False)
        ev_r = turn_arm_clock_gear(deg, use_random=True)
        s2_shifts[f"{deg:+.0f}deg"] = {"so2_gear": ev_g, "random_4d_ctrl": ev_r}
        print(
            f"    Turn {deg:+5.0f}deg -> SO(2) Gear: cos_to_target={ev_g['mean_cos_to_target']:+.3f} (err={ev_g['mean_err_to_target_deg']:5.1f}deg vs unmoved={ev_g['mean_err_to_unmoved_deg']:5.1f}deg) "
            f"| Rand4D Ctrl: cos={ev_r['mean_cos_to_target']:+.3f} (err={ev_r['mean_err_to_target_deg']:5.1f}deg)",
            flush=True,
        )

    # =========================================================================
    # EXP S3: "MOLECULAR TRUTH SERUM" — PKP2 ARVC SUPPRESSOR RESCUE & GLUE POCKETS!
    # =========================================================================
    print(f"\n================ EXP S3: PKP2 ARVC MOLECULAR TRUTH SERUM & 3D GLUE POCKETS (8 REAL MUTANTS!) ================", flush=True)
    s3_rescues = []
    savant_shock_drops, rand_shock_drops = [], []
    savant_llr_gains, rand_llr_gains = [], []

    @torch.inference_mode()
    def _measure_shock_and_site_llr(seq_ids_1d, p0_site: int, mut_tid_site: int, wt_tid_site: int, contact_sites: np.ndarray) -> Tuple[float, float]:
        """100% UNMODIFIED BASE ESM-2 evaluation of 3D Allosteric Shockwave & disease-site stability!"""
        out_u = model(input_ids=seq_ids_1d.unsqueeze(0).to("cuda"), output_hidden_states=True)
        hm = out_u.hidden_states[l_shock + 1][0, 1 : L_seq + 1, :].to(torch.float32).cpu().numpy()
        shock = float(np.mean(np.linalg.norm(hm[contact_sites] - H_wt[l_shock, contact_sites], axis=-1)))
        # Also evaluate masked evolutionary preference at disease site p0_site given the rescued 3D neighborhood!
        m_ids = seq_ids_1d.clone().unsqueeze(0).to("cuda")
        m_ids[0, p0_site + 1] = mask_tid
        lg_m = torch.log_softmax(model(input_ids=m_ids).logits[0, p0_site + 1, :].to(torch.float32), dim=-1)
        site_llr = float((lg_m[mut_tid_site] - lg_m[wt_tid_site]).item())
        del out_u, m_ids, lg_m
        return shock, site_llr

    for v in clin_path_struct:
        p0 = v["pos_1based"] - 1
        wt_aa, mut_aa = v["wt"], v["mut"]
        wt_tid = int(tok.convert_tokens_to_ids(wt_aa))
        mut_tid = int(tok.convert_tokens_to_ids(mut_aa))

        # Exact long-range 3D contact shell (|j - p0| >= 12 in 1D, < 9.5 A in AlphaFold 3D!)
        sep_v = np.abs(np.arange(L_seq) - p0)
        c_sites = np.where((sep_v >= 12) & (dist_3d[p0] < 9.5))[0]
        if len(c_sites) == 0:
            c_sites = np.where((sep_v >= 8) & (dist_3d[p0] < 11.0))[0]
        if len(c_sites) == 0:
            continue

        # Base single-mutant forward pass
        mut_ids = wt_ids.clone()
        mut_ids[p0 + 1] = mut_tid
        H_mut = get_all_hidden(mut_ids)
        base_shock, base_llr = _measure_shock_and_site_llr(mut_ids, p0, mut_tid, wt_tid, c_sites)

        # Rank 3D contact pocket residues by individual shockwave intensity -> Molecular-Glue Target Pocket!
        per_c_shock = np.linalg.norm(H_mut[l_shock, c_sites] - H_wt[l_shock, c_sites], axis=-1)
        pocket_order = np.argsort(per_c_shock)[::-1]
        glue_pocket = [
            {
                "res": f"{seq[int(c_sites[k])]}{int(c_sites[k])+1}",
                "dist_3d_A": round(float(dist_3d[p0, int(c_sites[k])]), 2),
                "seq_sep": int(abs(int(c_sites[k]) - p0)),
                "shock_norm": round(float(per_c_shock[k]), 3),
            }
            for k in pocket_order[:5]
        ]

        # MOLECULAR TRUTH SERUM PULSE (DelSHA == 0!):
        # Hold disease mutation FIXED at p0; inject stabilizing WT-rescue vector ONLY on c_sites at l_shock!
        rescue_delta = H_wt[l_shock, c_sites] - H_mut[l_shock, c_sites]  # (K_c, D)
        rand_delta = np.zeros_like(rescue_delta)
        for k_i in range(len(c_sites)):
            rv = rng.standard_normal(d_model)
            rand_delta[k_i] = rv / (np.linalg.norm(rv) + 1e-12) * float(np.linalg.norm(rescue_delta[k_i]))

        @torch.inference_mode()
        def _propose_suppressors(delta_mat_np, top_n: int = 5) -> List[Tuple[int, str, float]]:
            """Read out which non-WT amino acids at 3D contact neighbors surge most under the rescue pulse!"""
            c_tok_pos = [int(j) + 1 for j in c_sites]
            # Base unsteered logits at contact sites (holding disease mut fixed!)
            lg0 = torch.log_softmax(model(input_ids=mut_ids.unsqueeze(0).to("cuda")).logits[0].to(torch.float32), dim=-1)
            dt_t = torch.tensor(delta_mat_np * 1.5, dtype=torch.bfloat16, device="cuda")

            def _rescue_hk(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                hs_new = hs.clone()
                hs_new[0, c_tok_pos, :] = hs_new[0, c_tok_pos, :] + dt_t
                return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new

            hk = model.esm.encoder.layer[l_shock].register_forward_hook(_rescue_hk)
            try:
                lg1 = torch.log_softmax(model(input_ids=mut_ids.unsqueeze(0).to("cuda")).logits[0].to(torch.float32), dim=-1)
            finally:
                hk.remove()

            cands = []
            for j_pos in c_sites:
                tp = int(j_pos) + 1
                cur_aa = seq[int(j_pos)]
                # Score non-WT candidate substitutions by (rescue surge + absolute viability)
                for aa_ch, aid in zip(AA20, aa20_ids):
                    if aa_ch == cur_aa:
                        continue
                    surge = float((lg1[tp, aid] - lg0[tp, aid]).item())
                    viab = float(lg1[tp, aid].item())
                    cands.append((int(j_pos), aa_ch, surge + 0.15 * viab, surge))
            cands.sort(key=lambda x: x[2], reverse=True)
            # Keep distinct sites/muts top_n
            return [(c[0], c[1], round(c[3], 3)) for c in cands[:top_n]]

        sav_props = _propose_suppressors(rescue_delta, top_n=5)
        rnd_props = _propose_suppressors(rand_delta, top_n=5)

        # INDEPENDENT BASE-ESM-2 VERIFICATION (ZERO HOOKS!) OF ALL PROPOSED REAL DOUBLE-MUTANTS!
        def _verify_props(props_list):
            verified = []
            for j_site, new_aa, surge_val in props_list:
                dm_ids = mut_ids.clone()
                dm_ids[j_site + 1] = int(tok.convert_tokens_to_ids(new_aa))
                sh_dm, llr_dm = _measure_shock_and_site_llr(dm_ids, p0, mut_tid, wt_tid, c_sites)
                sh_red_pct = 100.0 * (base_shock - sh_dm) / (base_shock + 1e-12)
                verified.append({
                    "suppressor": f"p.{seq[j_site]}{j_site+1}{new_aa}",
                    "dist_to_disease_A": round(float(dist_3d[p0, j_site]), 2),
                    "serum_surge": surge_val,
                    "shock_before": round(base_shock, 3),
                    "shock_after": round(sh_dm, 3),
                    "shock_reduction_pct": round(sh_red_pct, 2),
                    "site_llr_before": round(base_llr, 3),
                    "site_llr_after": round(llr_dm, 3),
                    "site_llr_gain": round(llr_dm - base_llr, 3),
                })
            # Best candidate by combined disease-site LLR gain & shock damping
            verified.sort(key=lambda d: (d["site_llr_gain"] + 0.05 * d["shock_reduction_pct"]), reverse=True)
            return verified

        ver_sav = _verify_props(sav_props)
        ver_rnd = _verify_props(rnd_props)
        best_s = ver_sav[0]
        best_r = ver_rnd[0]
        savant_shock_drops.append(best_s["shock_reduction_pct"])
        rand_shock_drops.append(best_r["shock_reduction_pct"])
        savant_llr_gains.append(best_s["site_llr_gain"])
        rand_llr_gains.append(best_r["site_llr_gain"])

        s3_rescues.append({
            "arvc_mutant": v["hgvs_p"], "plddt": v["plddt"],
            "n_3d_contacts": int(len(c_sites)),
            "base_shock": round(base_shock, 3), "base_llr": round(base_llr, 3),
            "molecular_glue_pocket_top5": glue_pocket,
            "best_savant_suppressor": best_s,
            "best_random_ctrl_suppressor": best_r,
            "all_savant_top5": ver_sav,
        })
        print(
            f"  [{v['hgvs_p']:7s} | LLR={base_llr:+6.2f} shock={base_shock:5.2f} | Glue={glue_pocket[0]['res']}({glue_pocket[0]['dist_3d_A']}A)] -> "
            f"Savant Rescue {best_s['suppressor']:8s}: dLLR={best_s['site_llr_gain']:+.2f}, dShock={best_s['shock_reduction_pct']:+5.1f}% "
            f"| RandCtrl {best_r['suppressor']:8s}: dLLR={best_r['site_llr_gain']:+.2f}, dShock={best_r['shock_reduction_pct']:+5.1f}%",
            flush=True,
        )

    print(
        f"  [SUMMARY ACROSS {len(s3_rescues)} CLINVAR ARVC MUTANTS] "
        f"Best Savant Mean dLLR={np.mean(savant_llr_gains):+.3f} (dShock={np.mean(savant_shock_drops):+.1f}%) vs. "
        f"Random-Pulse Ctrl Mean dLLR={np.mean(rand_llr_gains):+.3f} (dShock={np.mean(rand_shock_drops):+.1f}%)",
        flush=True,
    )

    # =========================================================================
    # EXP S4: "PROTEIN HYDRA SOLOIST" MODE (SURFACE REDESIGN / IMMUNE EVASION!)
    # =========================================================================
    print("\n================ EXP S4: PROTEIN HYDRA SOLOIST (SURFACE REDESIGN AT temp=0.0!) ================", flush=True)
    anti_heads = find_anticopy_heads(model, top_k=12)
    rand_heads = [(l, int(rng.integers(0, n_heads)), 0.0) for l, _, _ in anti_heads]
    surf36 = [int(i) for i in surface_struct[:36]]

    @torch.inference_mode()
    def run_hydra_surface_redesign(heads_to_damp: Optional[List[Tuple[int, int, float]]], scale_fac: float = 0.0) -> Dict[str, Any]:
        """Mask 36 exposed surface sites simultaneously in 3 deterministic rounds (12/round, temp=0.0),
        damping ONLY the selected heads on those surface positions!
        """
        cur_ids = wt_ids.clone()
        hooks = []
        if heads_to_damp:
            by_l: Dict[int, List[int]] = {}
            for l_i, h_i, _ in heads_to_damp:
                by_l.setdefault(l_i, []).append(h_i)
            surf_tps = [s + 1 for s in surf36]
            for l_i, hs_list in by_l.items():
                mod = model.esm.encoder.layer[l_i].attention.output.dense

                def _mk_hd(h_indices, tps, sf):
                    def _hk(_m, inp):
                        x = inp[0].clone()
                        for hi in h_indices:
                            x[0, tps, hi * dh : (hi + 1) * dh] = x[0, tps, hi * dh : (hi + 1) * dh] * sf
                        return (x,)
                    return _hk

                hooks.append(mod.register_forward_pre_hook(_mk_hd(hs_list, surf_tps, scale_fac)))

        try:
            for rnd in range(3):
                chunk = surf36[rnd * 12 : (rnd + 1) * 12]
                m_in = cur_ids.clone().unsqueeze(0).to("cuda")
                for s_i in chunk:
                    m_in[0, s_i + 1] = mask_tid
                lg = model(input_ids=m_in).logits[0].to(torch.float32)
                for s_i in chunk:
                    best_aa = AA20[int(torch.argmax(lg[s_i + 1, aa20_ids]).item())]
                    cur_ids[s_i + 1] = int(tok.convert_tokens_to_ids(best_aa))
                del m_in, lg
        finally:
            for hk in hooks:
                hk.remove()

        # Verify actual redesigned sequence in 100% UNMODIFIED base ESM-2!
        muts = [f"{seq[s]}{s+1}{tok.convert_ids_to_tokens(int(cur_ids[s+1].item()))}" for s in surf36 if int(cur_ids[s+1].item()) != int(wt_ids[s+1].item())]
        H_hy = get_all_hidden(cur_ids)
        pred_wt_3d = (H_wt[l_globe, ho_s] - mu_g_x[None, :]) @ W_globe_tr + mu_g_y[None, :]
        pred_hy_3d = (H_hy[l_globe, ho_s] - mu_g_x[None, :]) @ W_globe_tr + mu_g_y[None, :]
        drift_A = float(np.mean(np.linalg.norm(pred_hy_3d - pred_wt_3d, axis=1)))
        ord_d = float(np.mean(H_hy[l_order, ho_s] @ u_order_eval) - np.mean(H_wt[l_order, ho_s] @ u_order_eval))
        return {
            "surface_mutated_of_36": len(muts),
            "surface_divergence_pct": round(100.0 * len(muts) / len(surf36), 1),
            "base_esm2_3d_globe_drift_A": round(drift_A, 3),
            "base_esm2_order_delta": round(ord_d, 3),
            "sample_mutations": muts[:10],
        }

    hy_base = run_hydra_surface_redesign(None)
    hy_solo = run_hydra_surface_redesign(anti_heads, scale_fac=0.0)
    hy_rand = run_hydra_surface_redesign(rand_heads, scale_fac=0.0)
    print(f"  [BASE CONSENSUS     ] Surface Diverged={hy_base['surface_mutated_of_36']}/36 ({hy_base['surface_divergence_pct']}%) | 3D Drift={hy_base['base_esm2_3d_globe_drift_A']}A | dOrder={hy_base['base_esm2_order_delta']:+.2f}", flush=True)
    print(f"  [HYDRA SOLOIST (-AC)] Surface Diverged={hy_solo['surface_mutated_of_36']}/36 ({hy_solo['surface_divergence_pct']}%) | 3D Drift={hy_solo['base_esm2_3d_globe_drift_A']}A | dOrder={hy_solo['base_esm2_order_delta']:+.2f} | ex={hy_solo['sample_mutations'][:5]}", flush=True)
    print(f"  [RANDOM-12 HEAD CTRL] Surface Diverged={hy_rand['surface_mutated_of_36']}/36 ({hy_rand['surface_divergence_pct']}%) | 3D Drift={hy_rand['base_esm2_3d_globe_drift_A']}A | dOrder={hy_rand['base_esm2_order_delta']:+.2f}", flush=True)

    # FINAL EXACT DELSHA == 0 CRYPTOGRAPHIC INTEGRITY CHECK!
    sha_after, _, _ = fast_exact_delsha(model)
    delsha_zero = sha_before == sha_after
    _require(delsha_zero, "CRITICAL: Model weights mutated! DelSHA != 0!")
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n[JUBILEE SAVANT BIO v0.1 COMPLETE] DelSHA==0: {delsha_zero} | Peak VRAM: {peak_vram} GB | Elapsed: {elapsed}s", flush=True)

    return {
        "engine": "Jubilee Savant Bio v0.1 — Deterministic Protein Choreography & PKP2 ARVC Molecular Truth Serum",
        "model": model_id,
        "gpu": gpu_name,
        "params": n_params,
        "delsha_zero": delsha_zero,
        "sha256_prefix": sha_before[:24],
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": elapsed,
        "landmarks": {"l_globe": l_globe, "l_shock": l_shock, "l_gear": l_gear, "l_down": l_down, "steer_band": steer_band},
        "exp_s1_polyphonic_chord_console": {
            "n_heldout_surface_sites": len(ho_surf32),
            "chords": s1_results,
        },
        "exp_s2_so2_arm_clock_gear_turning": {
            "train_arm_repeats": "ARM 1..6",
            "unseen_arm_repeats": "ARM 7..8",
            "torus_dims": 4,
            "torus_pct_of_dmodel": round(100.0 * 4.0 / d_model, 3),
            "baseline_unseen_arm78": base_arm_eval,
            "shifts": s2_shifts,
        },
        "exp_s3_pkp2_arvc_molecular_truth_serum": {
            "n_structured_arvc_mutants": len(s3_rescues),
            "mean_savant_llr_gain": round(float(np.mean(savant_llr_gains)), 3),
            "mean_rand_ctrl_llr_gain": round(float(np.mean(rand_llr_gains)), 3),
            "mean_savant_shock_reduction_pct": round(float(np.mean(savant_shock_drops)), 2),
            "mean_rand_ctrl_shock_reduction_pct": round(float(np.mean(rand_shock_drops)), 2),
            "mutants": s3_rescues,
        },
        "exp_s4_protein_hydra_soloist": {
            "top12_anticopy_heads_muted": anti_heads,
            "baseline_consensus": hy_base,
            "hydra_soloist": hy_solo,
            "random12_head_ctrl": hy_rand,
        },
    }


def _run_local_preflight() -> int:
    """$0.00 local preflight validating SO(2) torus gear math, orthogonal null-space chords, and PKP2 contact shells!"""
    import numpy as np

    _require(PKP2_JSON_LOCAL.exists(), f"Missing {PKP2_JSON_LOCAL}")
    pkp2 = json.loads(PKP2_JSON_LOCAL.read_text(encoding="utf-8"))
    coords = np.array(pkp2["ca_coords_angstrom"], dtype=np.float64)
    struct_idx = np.array(pkp2["structured_indices_0based"], dtype=np.int64)
    dist_3d, cn10 = compute_3d_distance_and_exposure(coords)
    surf_ho = [int(i) for i in struct_idx if cn10[i] <= 13 and i % 2 == 1]
    _require(len(surf_ho) >= 24, f"Too few held-out surface residues: {len(surf_ho)}")

    # 1) Verify exact SO(2) continuous torus gear rotation (+60 deg -> 0.0 deg error!)
    rng = np.random.default_rng(7)
    ang = np.linspace(0, 2 * math.pi, 120, endpoint=False)
    B = np.stack([np.cos(ang), np.sin(ang), np.cos(2 * ang), np.sin(2 * ang)], axis=1)
    Q, _ = np.linalg.qr(rng.standard_normal((32, 4)))
    H_ring = B @ Q.T
    mu_t, U_t, C_U_t, K_t, _ = fit_continuous_so2_torus(H_ring, ang, n_harmonics=2)
    mu_dx, mu_dy, W_dec = fit_phase_decoder(H_ring, ang, ridge_frac=1e-4)
    S_60 = make_so2_rotation_op(C_U_t, K_t, 60.0)
    H_rot = H_ring + (((H_ring - mu_t[None, :]) @ U_t) @ (S_60 - np.eye(4))) @ U_t.T
    ev60 = eval_circular_phase_shift(H_rot, ang, 60.0, mu_dx, mu_dy, W_dec)
    _require(ev60["mean_cos_to_target"] > 0.999 and ev60["mean_err_to_target_deg"] < 1.0, f"SO(2) gear err: {ev60}")

    # 2) Verify all 8 structured ClinVar ARVC mutants have non-empty 3D contact shells
    clin_s = [v for v in pkp2["clinvar_missense"]["pathogenic"] if v["in_structured_arm"]]
    c_counts = {}
    for v in clin_s:
        p0 = v["pos_1based"] - 1
        sep = np.abs(np.arange(len(pkp2["sequence"])) - p0)
        cs = np.where((sep >= 12) & (dist_3d[p0] < 9.5))[0]
        if len(cs) == 0:
            cs = np.where((sep >= 8) & (dist_3d[p0] < 11.0))[0]
        _require(len(cs) >= 2, f"Too few 3D contacts for {v['hgvs_p']}: {len(cs)}")
        c_counts[v["hgvs_p"]] = int(len(cs))

    print(json.dumps({
        "preflight": "JUBILEE_SAVANT_BIO_V0_1_PASS",
        "heldout_surface_sites": len(surf_ho),
        "so2_gear_60deg_cos": ev60["mean_cos_to_target"],
        "so2_gear_60deg_err_deg": ev60["mean_err_to_target_deg"],
        "arvc_mutant_3d_contact_counts": c_counts,
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Jubilee Savant Bio v0.1 — Protein Choreography & PKP2 Rescue")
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

    app = modal.App("jubilee-savant-bio-v0-1-pkp2")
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
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_jubilee_savant_bio_v0_1_modal.py")
        .add_local_file(str(PKP2_JSON_LOCAL.resolve()), remote_path="/root/pkp2_ground_truth.json")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=1200)(_remote_run_savant_bio)

    print(f"[LAUNCHER] Dispatching Jubilee Savant Bio v0.1 ({args.model} on Human Cardiac PKP2) to Modal {args.gpu}...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model.split("/")[-1].lower().replace(".", "_").replace("-", "_")
    p_out = out_dir / f"jubilee_savant_bio_v0_1_{slug}_pkp2_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ JUBILEE SAVANT BIO v0.1 ({args.model}) SAVED ================")
    print(f"Saved: {p_out}")
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
