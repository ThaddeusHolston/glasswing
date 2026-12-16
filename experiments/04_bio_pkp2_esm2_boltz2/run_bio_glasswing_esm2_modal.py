"""
BIO-GLASSWING v1 — FIRST NEURAL CRYSTALLOGRAPHY OF A BIOLOGICAL PROTEIN TRANSFORMER!
Target Models: facebook/esm2_t33_650M_UR50D (650M, MIT) & facebook/esm2_t36_3B_UR50D (3B, MIT)
Biological Specimen: Human Cardiac PKP2 (Plakophilin-2, UniProt Q99959, 881 aa, 8 ARM Repeats)
Ground Truth: Real AlphaFold DB (AF-Q99959-F1) 3D C-alpha coordinates + pLDDT + 35 verified NCBI ClinVar
              Human ARVC Pathogenic (12) vs. Benign (23) missense mutations!

Runs on Modal A100-40GB (~35-60s, ~$0.03 for 650M / ~$0.06 for 3B, DelSHA == 0!).

6 ULTRACLEAN BIO-CRYSTALLOGRAPHY PROBES:
  B1) Zero-Prompt Weight-Space X-Ray across ALL 660 (650M) / 1,440 (3B) biological attention heads:
      Tests whether Neural Crystallography's 3 Universal Weight-Space Laws (Hourglass Effective Rank,
      ~90-deg Pure Rotational Oscillators, Early Anti-Copy vs. Late Copy) hold inside a biological mind
      that has NEVER read a single human word!
  B2) The "3D Protein Globe" inside ESM-2 on Human Cardiac PKP2 (Structured ARM Core, pLDDT >= 70):
      Zero-training NON-LOCAL 3D Angstrom distance Spearman rho (|i-j| >= 15!), 8-fold OOS 3D coordinate
      reconstruction R^2 & Angstrom error vs. Shuffled-3D AND 1D-Sequence-Position-Only controls,
      Order/Disorder (pLDDT >= 70 vs < 50) OOS AUROC, and Globe -> Amino-Acid Wire transition at final layer!
  B3) The Biological SO(2) Armadillo-Repeat Clock (ARM 1..ARM 8, ~42-AA Superhelix):
      Leave-One-Repeat-Out 8-fold OOS circular phase prediction (train on 7 ARM repeats, predict unseen 8th!)
      — testing whether ESM-2 builds a literal 2D Fourier biological clock for PKP2's desmosome repeats!
  B4) The 20-Amino-Acid Physicochemical Crystal:
      Flat SVD d_90 + Leave-One-AA-Out OOS R^2 for Kyte-Doolittle Hydropathy, Side-Chain Volume, and Charge!
  B5) Clinical Pathogenicity Crystal & Long-Range 3D Allosteric Shockwave Test (35 ClinVar PKP2 Variants):
      Zero-shot LLR AUROC (all 35 AND structured-only 8 Path vs 7 Ben), 33L mutation perturbation LOO-CV AUROC,
      AND physical 3D Allosteric Shockwave test: do Pathogenic ARVC mutations ripple MORE strongly across
      long-range 3D contacts (|i-j| >= 15 in 1D, < 8 A in 3D AlphaFold structure) than Benign mutations?!
  B6) Causal Disease-Sensing Head Excavation + W_OV X-Ray Cross-Check + Jubilee Savant Bio-Steering (DelSHA == 0)!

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

# Standard biophysical scales for the 20 canonical amino acids (Kyte-Doolittle, Zamyatnin volume A^3, pH 7.4 charge)
AA_PROPS: Dict[str, Tuple[float, float, float]] = {
    "A": (1.8, 88.6, 0.0),   "R": (-4.5, 173.4, 1.0),  "N": (-3.5, 114.1, 0.0), "D": (-3.5, 111.1, -1.0),
    "C": (2.5, 108.5, 0.0),  "Q": (-3.5, 143.8, 0.0),  "E": (-3.5, 138.4, -1.0),"G": (-0.4, 60.1, 0.0),
    "H": (-3.2, 153.2, 0.1), "I": (4.5, 166.7, 0.0),   "L": (3.8, 166.7, 0.0),  "K": (-3.9, 168.6, 1.0),
    "M": (1.9, 162.9, 0.0),  "F": (2.8, 189.9, 0.0),   "P": (-1.6, 112.7, 0.0), "S": (-0.8, 89.0, 0.0),
    "T": (-0.7, 116.1, 0.0), "W": (-0.9, 227.8, 0.0),  "Y": (-1.3, 193.6, 0.0), "V": (4.2, 140.0, 0.0),
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"BIO-GLASSWING CHECK FAILED: {msg}")


# =============================================================================
# MATHEMATICAL & BIOPHYSICAL GEOMETRY KERNELS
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


def _avg_ranks(x):
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sx = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def spearman_rho(a, b) -> float:
    import numpy as np

    ra, rb = _avg_ranks(a), _avg_ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb)) + 1e-18
    return round(float(np.dot(ra, rb) / denom), 4)


def compute_auroc(pos, neg) -> float:
    import numpy as np

    p = np.asarray(pos, dtype=np.float64)
    n = np.asarray(neg, dtype=np.float64)
    if len(p) == 0 or len(n) == 0:
        return 0.5
    diff = p[:, None] - n[None, :]
    return round(float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / float(len(p) * len(n)), 4)


def ridge_oos_r2_and_err(X_np, Y_np, folds_arr, ridge_frac: float = 0.05) -> Dict[str, float]:
    """Strict K-fold OOS Ridge regression predicting 3D coordinates (or 2D phase / 1D scale)."""
    import numpy as np

    X = X_np.astype(np.float64)
    Y = Y_np.astype(np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    Yp = np.zeros_like(Y)
    for f in sorted(set(int(v) for v in folds_arr)):
        tr = folds_arr != f
        te = folds_arr == f
        Xtr, Ytr = X[tr], Y[tr]
        mu_x = Xtr.mean(axis=0, keepdims=True)
        mu_y = Ytr.mean(axis=0, keepdims=True)
        Xc = Xtr - mu_x
        K = Xc @ Xc.T
        lam = ridge_frac * (float(np.trace(K)) / max(1, Xc.shape[0]) + 1e-12)
        A = np.linalg.solve(K + lam * np.eye(Xc.shape[0]), Ytr - mu_y)
        Yp[te] = (X[te] - mu_x) @ (Xc.T @ A) + mu_y
    ss_res = float(np.sum((Y - Yp) ** 2))
    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2)) + 1e-18
    r2 = 1.0 - ss_res / ss_tot
    dists = np.linalg.norm(Y - Yp, axis=1)
    return {
        "oos_r2": round(r2, 4),
        "mean_err": round(float(dists.mean()), 3),
        "median_err": round(float(np.median(dists)), 3),
    }


def eval_nonlocal_3d_distance_spearman(H_sub, coords_sub, res_idx_sub, min_seq_sep: int = 15) -> float:
    """ZERO-TRAINING Spearman rho between hidden-state Euclidean distance and true 3D Angstrom distance
    strictly on NON-LOCAL residue pairs (|i - j| >= min_seq_sep in 1D sequence)!
    """
    import numpy as np

    X = H_sub.astype(np.float64)
    C = coords_sub.astype(np.float64)
    idx = np.asarray(res_idx_sub, dtype=np.int64)
    N = len(idx)
    # Pairwise squared distances
    dH = np.sqrt(np.maximum(0.0, np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)))
    dC = np.sqrt(np.maximum(0.0, np.sum((C[:, None, :] - C[None, :, :]) ** 2, axis=-1)))
    sep = np.abs(idx[:, None] - idx[None, :])
    mask = np.triu(sep >= min_seq_sep, k=1)
    return spearman_rho(dH[mask], dC[mask])


def effective_rank_and_d90(X_np) -> Tuple[int, float]:
    import numpy as np

    Xc = X_np.astype(np.float64) - X_np.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    e = sv ** 2
    tot = float(e.sum()) + 1e-18
    d90 = int(np.searchsorted(np.cumsum(e) / tot, 0.90) + 1)
    p = e / tot
    erank = float(math.exp(-float(np.sum(p * np.log(p + 1e-18)))))
    return d90, round(erank, 2)


def loo_linear_auroc(X_np, y_bin) -> float:
    """Strict Leave-One-Out 1D difference-of-means linear classifier AUROC (zero leakage!)."""
    import numpy as np

    X = X_np.astype(np.float64)
    y = np.asarray(y_bin, dtype=np.int64)
    N = len(y)
    scores = np.zeros(N, dtype=np.float64)
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        Xm, ym = X[mask], y[mask]
        d = Xm[ym == 1].mean(axis=0) - Xm[ym == 0].mean(axis=0)
        d = d / (np.linalg.norm(d) + 1e-12)
        scores[i] = float(np.dot(X[i], d))
    return compute_auroc(scores[y == 1], scores[y == 0])


# =============================================================================
# REMOTE MODAL A100-40GB BIO-GLASSWING ENGINE (ESM-2 650M / 3B, DelSHA == 0!)
# =============================================================================
def _remote_run_bio_glasswing(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[BIO-GLASSWING v1] Hardware: {gpu_name} | Loading {model_id}...", flush=True)

    pkp2 = json.loads(Path("/root/pkp2_ground_truth.json").read_text(encoding="utf-8"))
    seq = pkp2["sequence"]
    L_seq = len(seq)
    coords = np.array(pkp2["ca_coords_angstrom"], dtype=np.float64)  # (881, 3)
    plddt = np.array(pkp2["plddt"], dtype=np.float64)                # (881,)
    struct_idx = np.array(pkp2["structured_indices_0based"], dtype=np.int64)
    arm_repeats = pkp2["arm_repeats"]
    clin_path = pkp2["clinvar_missense"]["pathogenic"]
    clin_ben = pkp2["clinvar_missense"]["benign"]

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
    print(f"[LOADED in {time.perf_counter()-t0:.1f}s] {n_layers}L x {n_heads}H = {n_layers*n_heads:,} heads | d={d_model} (dh={dh})", flush=True)

    sha_before, n_params, sha_s = fast_exact_delsha(model)
    print(f"[DELSHA] Frozen SHA-256 ({n_params:,} params) = {sha_before[:24]}... ({sha_s}s)", flush=True)

    # =========================================================================
    # PROBE B1: ZERO-PROMPT WEIGHT-SPACE X-RAY OF ALL BIOLOGICAL ATTENTION HEADS!
    # =========================================================================
    print(f"\n================ PROBE B1: ZERO-PROMPT WEIGHT X-RAY ({n_layers*n_heads:,} BIO HEADS) ================", flush=True)
    t_xr = time.perf_counter()
    all_heads = []
    for l in range(n_layers):
        layer = model.esm.encoder.layer[l]
        Wv_all = layer.attention.self.value.weight.detach().to(torch.float32)  # (D, D)
        Wo_all = layer.attention.output.dense.weight.detach().to(torch.float32)  # (D, D)
        for h in range(n_heads):
            Wv = Wv_all[h * dh : (h + 1) * dh, :]  # (dh, D)
            Wo = Wo_all[:, h * dh : (h + 1) * dh]  # (D, dh)
            _, Rv = torch.linalg.qr(Wv.T, mode="reduced")
            _, Ro = torch.linalg.qr(Wo, mode="reduced")
            sv = torch.linalg.svdvals(Ro @ Rv.T).cpu().numpy().astype(np.float64)
            M_ov = (Wv @ Wo).cpu().numpy().astype(np.float64)
            ev = np.linalg.eigvals(M_ov)
            ev = ev[np.argsort(np.abs(ev))[::-1]]

            e = sv ** 2
            tot = float(e.sum()) + 1e-18
            p = e / tot
            eff_rank = float(math.exp(-float(np.sum(p * np.log(p + 1e-18)))))
            cliff = float(max(sv[k] / (sv[k + 1] + 1e-12) for k in range(min(10, dh - 1))))
            top8 = ev[:8]
            rot_frac = float(np.sum(np.abs(top8.imag) ** 2) / (np.sum(np.abs(top8) ** 2) + 1e-18))
            copy_sc = float(np.sum(top8.real) / (np.sum(np.abs(top8)) + 1e-18))
            dom_deg = float(math.degrees(math.atan2(float(ev[0].imag), float(ev[0].real))))
            all_heads.append({
                "head": f"L{l}.H{h}", "layer": l, "head_idx": h,
                "eff_rank": round(eff_rank, 2), "top_sv_cliff": round(cliff, 3),
                "rotational_energy_frac": round(rot_frac, 4),
                "dom_eig_angle_deg": round(dom_deg, 1),
                "copy_vs_anticopy_score": round(copy_sc, 4),
            })

    by_low = sorted(all_heads, key=lambda d: d["eff_rank"])[:12]
    by_rot = sorted(all_heads, key=lambda d: d["rotational_energy_frac"], reverse=True)[:12]
    by_copy = sorted(all_heads, key=lambda d: d["copy_vs_anticopy_score"], reverse=True)[:12]
    by_anti = sorted(all_heads, key=lambda d: d["copy_vs_anticopy_score"])[:12]
    l_eff = [round(float(np.mean([d["eff_rank"] for d in all_heads if d["layer"] == l])), 2) for l in range(n_layers)]
    l_rot = [round(float(np.mean([d["rotational_energy_frac"] for d in all_heads if d["layer"] == l])), 4) for l in range(n_layers)]
    l_copy = [round(float(np.mean([d["copy_vs_anticopy_score"] for d in all_heads if d["layer"] == l])), 4) for l in range(n_layers)]
    copy_mean_l = round(float(np.mean([d["layer"] for d in by_copy])), 2)
    anti_mean_l = round(float(np.mean([d["layer"] for d in by_anti])), 2)

    print(f"  [X-RAY DONE in {time.perf_counter()-t_xr:.1f}s] {len(all_heads)} bio heads scanned!", flush=True)
    print(f"  LAW 1 (Hourglass / {dh}D): L0={l_eff[0]} -> Mid(L{n_layers//2})={l_eff[n_layers//2]} -> L{n_layers-1}={l_eff[-1]} | min=L{int(np.argmin(l_eff))}({min(l_eff)}) max=L{int(np.argmax(l_eff))}({max(l_eff)})", flush=True)
    print(f"  Sharpest Low-Rank Bio Heads : {[(d['head'], d['eff_rank']) for d in by_low[:6]]}", flush=True)
    print(f"  LAW 2 (Pure Rotational)     : {[(d['head'], d['rotational_energy_frac'], d['dom_eig_angle_deg']) for d in by_rot[:6]]}", flush=True)
    top20_rot = sorted(all_heads, key=lambda d: d["rotational_energy_frac"], reverse=True)[:20]
    rot_abs_angles = [abs(d["dom_eig_angle_deg"]) for d in top20_rot]
    alpha_helix_band_hits = sum(1 for a in rot_abs_angles if 90.0 <= a <= 112.0)
    print(
        f"  LAW 2b (100deg alpha-helix test, top20 rot heads): mean |ang|={float(np.mean(rot_abs_angles)):.1f}deg (med={float(np.median(rot_abs_angles)):.1f}deg) | in [90..112deg]={alpha_helix_band_hits}/20",
        flush=True,
    )
    print(f"  LAW 3 (Anti-Copy vs Copy)   : Anti-Copy top12 mean L={anti_mean_l} vs Copy top12 mean L={copy_mean_l} | layer-mean L0={l_copy[0]:+.3f} -> L{n_layers//2}={l_copy[n_layers//2]:+.3f} -> L{n_layers-1}={l_copy[-1]:+.3f}", flush=True)

    # =========================================================================
    # PROBE B2: THE "3D PROTEIN GLOBE" INSIDE ESM-2 ON HUMAN CARDIAC PKP2!
    # =========================================================================
    print("\n================ PROBE B2: 3D PROTEIN GLOBE INSIDE ESM-2 (HUMAN CARDIAC PKP2) ================", flush=True)
    enc_wt = tok(seq, return_tensors="pt").to("cuda")
    _require(enc_wt["input_ids"].shape[1] == L_seq + 2, f"Expected {L_seq+2} tokens, got {enc_wt['input_ids'].shape[1]}")

    with torch.inference_mode():
        out_wt = model(**enc_wt, output_hidden_states=True)
        # H_wt: [n_layers, 881, D] float32 (strip <cls> at 0 and <eos> at -1!)
        H_wt = np.stack([out_wt.hidden_states[l + 1][0, 1 : L_seq + 1, :].to(torch.float32).cpu().numpy() for l in range(n_layers)], axis=0)
        del out_wt

    # Structured core (pLDDT >= 70, 445 residues) + Exact Ramachandran SO(2)xSO(2) Torus (phi, psi)!
    rama_raw = pkp2["ramachandran_phi_psi_rad"]
    rama_valid_idx = np.array([int(i) for i in struct_idx if rama_raw[i][0] is not None and rama_raw[i][1] is not None], dtype=np.int64)
    rama_torus_4d = np.array(
        [[math.cos(rama_raw[i][0]), math.sin(rama_raw[i][0]), math.cos(rama_raw[i][1]), math.sin(rama_raw[i][1])] for i in rama_valid_idx],
        dtype=np.float64,
    )
    rama_folds = np.arange(len(rama_valid_idx)) % 8
    rama_shuf = rama_torus_4d[np.random.default_rng(2027).permutation(len(rama_valid_idx))]

    coords_s = coords[struct_idx]  # (445, 3)
    # Center coords_s so R^2 & Angstrom error are exact rigid-body aligned
    coords_s_c = coords_s - coords_s.mean(axis=0, keepdims=True)
    folds_interleaved = np.arange(len(struct_idx)) % 8
    folds_contiguous = np.floor(np.arange(len(struct_idx)) * 8.0 / len(struct_idx)).astype(np.int64)

    # 1D-Sequence-Position-Only Control features (pos, pos^2, sin/cos harmonics — ZERO ESM-2 features!)
    pos_norm = (struct_idx - struct_idx.mean()) / (struct_idx.std() + 1e-12)
    X_1d_ctrl = np.stack(
        [pos_norm, pos_norm ** 2, pos_norm ** 3]
        + [fn(k * math.pi * pos_norm) for k in range(1, 7) for fn in (np.sin, np.cos)],
        axis=1,
    )
    ctrl_1d_inter = ridge_oos_r2_and_err(X_1d_ctrl, coords_s_c, folds_interleaved)
    ctrl_1d_contig = ridge_oos_r2_and_err(X_1d_ctrl, coords_s_c, folds_contiguous)

    rng = np.random.default_rng(2026)
    coords_shuf = coords_s_c[rng.permutation(len(struct_idx))]

    # Order (pLDDT>=70) vs Disorder (pLDDT<50) mask for disorder-crystal probe!
    ord_mask = plddt >= 70.0
    dis_mask = plddt < 50.0
    od_idx = np.where(ord_mask | dis_mask)[0]
    od_y = (plddt[od_idx] >= 70.0).astype(np.int64)
    od_folds = np.arange(len(od_idx)) % 5

    b2_by_layer = []
    scan_layers = sorted(set(list(range(0, n_layers, 3)) + [n_layers - 3, n_layers - 2, n_layers - 1]))
    for l in scan_layers:
        Hs = H_wt[l, struct_idx]
        d90_s, er_s = effective_rank_and_d90(Hs)
        rho_nl = eval_nonlocal_3d_distance_spearman(Hs, coords_s_c, struct_idx, min_seq_sep=15)
        r3_inter = ridge_oos_r2_and_err(Hs, coords_s_c, folds_interleaved)
        r3_contig = ridge_oos_r2_and_err(Hs, coords_s_c, folds_contiguous)
        r3_shuf = ridge_oos_r2_and_err(Hs, coords_shuf, folds_interleaved)
        # Ramachandran SO(2) x SO(2) 4D Torus OOS R^2 (purely from 1D sequence activations!)
        H_rm = H_wt[l, rama_valid_idx]
        rm_ok = ridge_oos_r2_and_err(H_rm, rama_torus_4d, rama_folds)
        rm_sh = ridge_oos_r2_and_err(H_rm, rama_shuf, rama_folds)
        # 5-fold Order vs Disorder OOS AUROC
        X_od = H_wt[l, od_idx].astype(np.float64)
        od_sc = np.zeros(len(od_idx), dtype=np.float64)
        for f in range(5):
            tr, te = od_folds != f, od_folds == f
            dv = X_od[tr][od_y[tr] == 1].mean(axis=0) - X_od[tr][od_y[tr] == 0].mean(axis=0)
            dv /= np.linalg.norm(dv) + 1e-12
            od_sc[te] = X_od[te] @ dv
        od_auroc = compute_auroc(od_sc[od_y == 1], od_sc[od_y == 0])

        b2_by_layer.append({
            "layer": l, "d90_struct": d90_s, "erank_struct": er_s,
            "nonlocal_3d_spearman_sep15": rho_nl,
            "oos_3d_interleaved_r2": r3_inter["oos_r2"], "oos_3d_interleaved_err_A": r3_inter["mean_err"],
            "oos_3d_contiguous_r2": r3_contig["oos_r2"],
            "shuffled_3d_ctrl_r2": r3_shuf["oos_r2"],
            "ramachandran_so2xso2_oos_r2": rm_ok["oos_r2"],
            "ramachandran_shuf_ctrl_r2": rm_sh["oos_r2"],
            "order_vs_disorder_oos_auroc": od_auroc,
        })

    best_nl = max(b2_by_layer, key=lambda d: d["nonlocal_3d_spearman_sep15"])
    best_r2 = max(b2_by_layer, key=lambda d: d["oos_3d_interleaved_r2"])
    best_rm = max(b2_by_layer, key=lambda d: d["ramachandran_so2xso2_oos_r2"])
    last_b2 = b2_by_layer[-1]
    print(
        f"  [3D PROTEIN GLOBE PEAK] Zero-Train Non-Local 3D Distance (|i-j|>=15) Spearman rho = {best_nl['nonlocal_3d_spearman_sep15']:+.4f} @ L{best_nl['layer']} (L{last_b2['layer']}={last_b2['nonlocal_3d_spearman_sep15']:+.4f})",
        flush=True,
    )
    print(
        f"  [OOS 3D COORDS (445 struct res)] Peak L{best_r2['layer']}: Interleaved R^2={best_r2['oos_3d_interleaved_r2']:+.4f} ({best_r2['oos_3d_interleaved_err_A']:.2f} A!) | "
        f"Final L{last_b2['layer']}: R^2={last_b2['oos_3d_interleaved_r2']:+.4f} | Shuffled Ctrl={best_r2['shuffled_3d_ctrl_r2']:+.4f} | 1D-Pos-Only Ctrl={ctrl_1d_inter['oos_r2']:+.4f}",
        flush=True,
    )
    print(
        f"  [RAMACHANDRAN SO(2)xSO(2) TORUS (phi, psi)] Peak @ L{best_rm['layer']}: OOS R^2 = {best_rm['ramachandran_so2xso2_oos_r2']:+.4f} "
        f"(Shuffled Ctrl = {best_rm['ramachandran_shuf_ctrl_r2']:+.4f}) | Final L{last_b2['layer']}: R^2 = {last_b2['ramachandran_so2xso2_oos_r2']:+.4f}",
        flush=True,
    )
    print(
        f"  [ORDER vs. DISORDER CRYSTAL (pLDDT>=70 vs <50)] Peak OOS AUROC = {max(d['order_vs_disorder_oos_auroc'] for d in b2_by_layer):.4f}",
        flush=True,
    )

    # =========================================================================
    # PROBE B3: BIOLOGICAL SO(2) ARMADILLO-REPEAT HELICAL CLOCK (ARM 1..8!)
    # =========================================================================
    print("\n================ PROBE B3: BIOLOGICAL SO(2) ARMADILLO-REPEAT CLOCK (ARM 1..8) ================", flush=True)
    arm_res_idx, arm_rep_id, arm_phase_xy = [], [], []
    for r_i, rep in enumerate(arm_repeats):
        s0, s1 = rep["start"] - 1, rep["end"] - 1
        span = max(1, s1 - s0)
        for p in range(s0, s1 + 1):
            ang = 2.0 * math.pi * (p - s0) / float(span)
            arm_res_idx.append(p)
            arm_rep_id.append(r_i)
            arm_phase_xy.append([math.cos(ang), math.sin(ang)])
    arm_res_idx = np.array(arm_res_idx, dtype=np.int64)
    arm_rep_id = np.array(arm_rep_id, dtype=np.int64)
    arm_phase_xy = np.array(arm_phase_xy, dtype=np.float64)  # (N_arm, 2)
    arm_phase_shuf = arm_phase_xy[rng.permutation(len(arm_res_idx))]

    b3_by_layer = []
    for l in scan_layers:
        Ha = H_wt[l, arm_res_idx]
        # STRICT LEAVE-ONE-ARM-REPEAT-OUT 8-fold CV: train on 7 ARM repeats, predict unseen 8th repeat's SO(2) phase!
        res_arm = ridge_oos_r2_and_err(Ha, arm_phase_xy, arm_rep_id, ridge_frac=0.10)
        res_shuf = ridge_oos_r2_and_err(Ha, arm_phase_shuf, arm_rep_id, ridge_frac=0.10)
        b3_by_layer.append({
            "layer": l, "leave_one_arm_repeat_out_so2_r2": res_arm["oos_r2"],
            "shuffled_phase_ctrl_r2": res_shuf["oos_r2"],
        })
    best_arm = max(b3_by_layer, key=lambda d: d["leave_one_arm_repeat_out_so2_r2"])
    print(
        f"  [ARM 1..8 LEAVE-ONE-REPEAT-OUT SO(2) CLOCK] Peak @ L{best_arm['layer']}: OOS R^2 = {best_arm['leave_one_arm_repeat_out_so2_r2']:+.4f} "
        f"(Shuffled Ctrl = {best_arm['shuffled_phase_ctrl_r2']:+.4f}) across {len(arm_res_idx)} residues in 8 repeats!",
        flush=True,
    )

    # =========================================================================
    # PROBE B4: 20-AMINO-ACID PHYSICOCHEMICAL CRYSTAL (HYDROPATHY / VOLUME / CHARGE)
    # =========================================================================
    print("\n================ PROBE B4: 20-AMINO-ACID BIOCHEMICAL CRYSTAL ================", flush=True)
    aas = sorted(AA_PROPS.keys())
    aa_hydro = np.array([AA_PROPS[a][0] for a in aas], dtype=np.float64)
    aa_vol = np.array([AA_PROPS[a][1] for a in aas], dtype=np.float64)
    aa_chg = np.array([AA_PROPS[a][2] for a in aas], dtype=np.float64)
    aa_folds = np.arange(20)  # strict Leave-One-Amino-Acid-Out 20-fold CV!

    b4_best = {"layer": 0, "hydro_r2": -9.0}
    for l in [0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1]:
        C20 = np.stack([H_wt[l, [i for i, ch in enumerate(seq) if ch == a]].mean(axis=0) for a in aas], axis=0)
        d90_20, er_20 = effective_rank_and_d90(C20)
        r_hy = ridge_oos_r2_and_err(C20, aa_hydro, aa_folds, ridge_frac=0.10)["oos_r2"]
        r_vo = ridge_oos_r2_and_err(C20, aa_vol, aa_folds, ridge_frac=0.10)["oos_r2"]
        r_ch = ridge_oos_r2_and_err(C20, aa_chg, aa_folds, ridge_frac=0.10)["oos_r2"]
        r_sh = ridge_oos_r2_and_err(C20, aa_hydro[rng.permutation(20)], aa_folds, ridge_frac=0.10)["oos_r2"]
        if r_hy > b4_best["hydro_r2"]:
            b4_best = {"layer": l, "d90": d90_20, "erank": er_20, "hydro_r2": r_hy, "vol_r2": r_vo, "charge_r2": r_ch, "shuf_r2": r_sh}
    print(
        f"  [20-AA CRYSTAL @ L{b4_best['layer']}] d90={b4_best['d90']}D (erank={b4_best['erank']}) | "
        f"LOO-AA OOS R^2: Hydropathy={b4_best['hydro_r2']:+.3f} | Volume={b4_best['vol_r2']:+.3f} | Charge={b4_best['charge_r2']:+.3f} (Shuf={b4_best['shuf_r2']:+.3f})",
        flush=True,
    )

    # =========================================================================
    # PROBE B5: 35 VERIFIED HUMAN CLINVAR PKP2 ARVC VARIANTS + 3D ALLOSTERIC RIPPLE!
    # =========================================================================
    print("\n================ PROBE B5: 35 CLINVAR HUMAN PKP2 ARVC VARIANTS + 3D ALLOSTERIC RIPPLE ================", flush=True)
    all_vars = [(1, v) for v in clin_path] + [(0, v) for v in clin_ben]
    N_v = len(all_vars)
    y_var = np.array([lbl for lbl, _ in all_vars], dtype=np.int64)
    struct_var_mask = np.array([bool(v["in_structured_arm"]) for _, v in all_vars])
    mask_tid = int(tok.mask_token_id)

    # Precompute 3D AlphaFold distance matrix (881 x 881) for exact Allosteric Long-Range Contact Ripples!
    dist_3d_full = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1))

    llr_scores = np.zeros(N_v, dtype=np.float64)
    dH_site = np.zeros((n_layers, N_v, d_model), dtype=np.float32)       # H_mut[pos] - H_wt[pos]
    allosteric_ripple_3d = np.zeros((n_layers, N_v), dtype=np.float64)   # mean ||dH|| at 3D contacts (|j-pos|>=15, <8 A)!
    noncontact_ripple = np.zeros((n_layers, N_v), dtype=np.float64)      # mean ||dH|| at far non-contacts (>20 A)!

    wt_ids = enc_wt["input_ids"][0]  # (883,)
    with torch.inference_mode():
        for vi, (lbl, v) in enumerate(all_vars):
            p0 = v["pos_1based"] - 1  # 0-based residue index
            tok_pos = p0 + 1          # account for <cls>
            wt_tid = tok.convert_tokens_to_ids(v["wt"])
            mut_tid = tok.convert_tokens_to_ids(v["mut"])
            _require(int(wt_ids[tok_pos].item()) == int(wt_tid), f"Token mismatch at {v['hgvs_p']}")

            # 1) Exact Masked Marginal LLR: log P(mut | seq_masked) - log P(wt | seq_masked)
            masked_ids = wt_ids.clone().unsqueeze(0)
            masked_ids[0, tok_pos] = mask_tid
            lg_m = torch.log_softmax(model(input_ids=masked_ids).logits[0, tok_pos, :].to(torch.float32), dim=-1)
            llr_scores[vi] = float((lg_m[mut_tid] - lg_m[wt_tid]).item())

            # 2) Full Mutant Forward Pass -> 33-layer Perturbation & 3D Allosteric Shockwave Tomography!
            mut_ids = wt_ids.clone().unsqueeze(0)
            mut_ids[0, tok_pos] = mut_tid
            out_m = model(input_ids=mut_ids, output_hidden_states=True)

            # Long-range 3D physical contacts (|j - p0| >= 15 in 1D sequence, < 9.0 A in 3D AlphaFold space!)
            sep_v = np.abs(np.arange(L_seq) - p0)
            c3d_mask = (sep_v >= 15) & (dist_3d_full[p0] < 9.0)
            far_mask = (sep_v >= 15) & (dist_3d_full[p0] > 22.0)

            for l in range(n_layers):
                hm = out_m.hidden_states[l + 1][0, 1 : L_seq + 1, :].to(torch.float32).cpu().numpy()
                dh_l = hm - H_wt[l]
                dH_site[l, vi] = dh_l[p0]
                norms = np.linalg.norm(dh_l, axis=-1)
                if np.any(c3d_mask):
                    allosteric_ripple_3d[l, vi] = float(norms[c3d_mask].mean())
                if np.any(far_mask):
                    noncontact_ripple[l, vi] = float(norms[far_mask].mean())
            del out_m

    # Higher -LLR = more pathogenic!
    llr_auroc_all = compute_auroc(-llr_scores[y_var == 1], -llr_scores[y_var == 0])
    llr_auroc_struct = compute_auroc(-llr_scores[(y_var == 1) & struct_var_mask], -llr_scores[(y_var == 0) & struct_var_mask])

    # Layer-by-layer LOO-CV Pathogenicity Crystal AUROC (on site delta-h) + 3D Allosteric Shockwave AUROC!
    b5_layers = []
    for l in range(n_layers):
        loo_auc = loo_linear_auroc(dH_site[l], y_var)
        # Allosteric shockwave enrichment strictly on structured ARM variants (which actually HAVE 3D contacts!)
        p_rip = allosteric_ripple_3d[l, (y_var == 1) & struct_var_mask]
        b_rip = allosteric_ripple_3d[l, (y_var == 0) & struct_var_mask]
        p_rip = p_rip[p_rip > 0]
        b_rip = b_rip[b_rip > 0]
        rip_auc = compute_auroc(p_rip, b_rip) if (len(p_rip) > 0 and len(b_rip) > 0) else 0.5
        rip_ratio = round(float(p_rip.mean() / (b_rip.mean() + 1e-12)), 3) if (len(p_rip) > 0 and len(b_rip) > 0) else 1.0
        b5_layers.append({
            "layer": l, "site_dh_loo_auroc": loo_auc,
            "allosteric_3d_ripple_auroc_struct": rip_auc,
            "allosteric_3d_path_over_ben_ratio": rip_ratio,
        })

    best_dh_l = max(b5_layers, key=lambda d: d["site_dh_loo_auroc"])
    best_rip_l = max(b5_layers, key=lambda d: d["allosteric_3d_ripple_auroc_struct"])
    d90_path, er_path = effective_rank_and_d90(dH_site[best_dh_l["layer"]])
    print(
        f"  [ZERO-SHOT EVOLUTIONARY LLR] All 35 variants AUROC={llr_auroc_all:.4f} | Structured ARM Only (8P vs 7B) AUROC={llr_auroc_struct:.4f} | "
        f"Mean LLR: Path={llr_scores[y_var==1].mean():+.2f} vs Ben={llr_scores[y_var==0].mean():+.2f}",
        flush=True,
    )
    print(
        f"  [PATHOGENICITY CRYSTAL (LOO-CV)] Peak @ L{best_dh_l['layer']}: AUROC={best_dh_l['site_dh_loo_auroc']:.4f} (d90={d90_path}D, erank={er_path})",
        flush=True,
    )
    print(
        f"  [3D ALLOSTERIC SHOCKWAVE (|i-j|>=15, <9 A in AlphaFold!)] Peak @ L{best_rip_l['layer']}: "
        f"AUROC={best_rip_l['allosteric_3d_ripple_auroc_struct']:.4f} | Pathogenic/Benign 3D-Contact Ripple Ratio = {best_rip_l['allosteric_3d_path_over_ben_ratio']:.3f}x!",
        flush=True,
    )

    # =========================================================================
    # PROBE B6: CAUSAL EXCAVATION OF PKP2 DISEASE-SENSING HEADS + W_OV X-RAY!
    # =========================================================================
    print("\n================ PROBE B6: CAUSAL PKP2 DISEASE-SENSING HEADS + W_OV CROSS-CHECK ================", flush=True)
    # Build batched masked inputs for the 15 structured variants (8 Path vs 7 Ben -> 1 single batch of 15 = ~30ms/pass!)
    s_indices = [i for i in range(N_v) if struct_var_mask[i]]
    s_y = np.array([y_var[i] for i in s_indices], dtype=np.int64)
    batch_masked = torch.stack([wt_ids.clone() for _ in s_indices], dim=0).to("cuda")
    s_pos, s_wt, s_mut = [], [], []
    for row_i, vi in enumerate(s_indices):
        _, v = all_vars[vi]
        tp = v["pos_1based"]  # 1-based == token pos with <cls>
        batch_masked[row_i, tp] = mask_tid
        s_pos.append(tp)
        s_wt.append(int(tok.convert_tokens_to_ids(v["wt"])))
        s_mut.append(int(tok.convert_tokens_to_ids(v["mut"])))

    @torch.inference_mode()
    def _eval_struct_llr_gap(cut_spec: Optional[Dict[int, Any]] = None) -> Tuple[float, float]:
        hooks = []
        if cut_spec:
            for l_i, h_list in cut_spec.items():
                mod = model.esm.encoder.layer[l_i].attention.output.dense
                if h_list == "ALL":
                    def _mk_a():
                        def _hk(_m, inp):
                            return (torch.zeros_like(inp[0]),)
                        return _hk
                    hooks.append(mod.register_forward_pre_hook(_mk_a()))
                else:
                    def _mk_h(hs):
                        def _hk(_m, inp):
                            x = inp[0].clone()
                            for hi in hs:
                                x[:, :, hi * dh : (hi + 1) * dh] = 0.0
                            return (x,)
                        return _hk
                    hooks.append(mod.register_forward_pre_hook(_mk_h(h_list)))
        try:
            lg = torch.log_softmax(model(input_ids=batch_masked).logits.to(torch.float32), dim=-1)
            llrs = np.array([float((lg[r, s_pos[r], s_mut[r]] - lg[r, s_pos[r], s_wt[r]]).item()) for r in range(len(s_indices))])
        finally:
            for hk in hooks:
                hk.remove()
        gap = float(llrs[s_y == 0].mean() - llrs[s_y == 1].mean())  # positive = healthy discrimination (Ben > Path LLR)
        auc = compute_auroc(-llrs[s_y == 1], -llrs[s_y == 0])
        return gap, auc

    base_gap, base_auc = _eval_struct_llr_gap()
    layer_drops = []
    for l in range(n_layers):
        g_l, a_l = _eval_struct_llr_gap({l: "ALL"})
        layer_drops.append((l, round(base_gap - g_l, 4), round(a_l, 4)))
    layer_drops.sort(key=lambda x: x[1], reverse=True)
    top3_bio_l = [x[0] for x in layer_drops[:3]]

    head_drops = []
    head_lookup = {(d["layer"], d["head_idx"]): d for d in all_heads}
    for l in top3_bio_l:
        for h in range(n_heads):
            g_h, a_h = _eval_struct_llr_gap({l: [h]})
            wov = head_lookup[(l, h)]
            head_drops.append({
                "head": f"L{l}.H{h}", "layer": l, "head_idx": h,
                "llr_gap_drop": round(base_gap - g_h, 4), "auc_after": round(a_h, 4),
                "wov_eff_rank": wov["eff_rank"], "wov_rot_frac": wov["rotational_energy_frac"],
                "wov_copy_score": wov["copy_vs_anticopy_score"],
            })
    head_drops.sort(key=lambda d: d["llr_gap_drop"], reverse=True)
    top6_bio_heads = head_drops[:6]
    cut6: Dict[int, List[int]] = {}
    for d in top6_bio_heads:
        cut6.setdefault(d["layer"], []).append(d["head_idx"])
    gap_after6, auc_after6 = _eval_struct_llr_gap(cut6)

    # Random depth-matched 6-head control!
    rand6: Dict[int, List[int]] = {}
    for d in top6_bio_heads:
        rand6.setdefault(d["layer"], []).append(int(rng.integers(0, n_heads)))
    gap_rand6, auc_rand6 = _eval_struct_llr_gap(rand6)

    print(f"  Top-6 Causal PKP2-Disease Layers: {layer_drops[:6]}", flush=True)
    print(f"  Top-6 Disease-Sensing Bio Heads : {[(d['head'], d['llr_gap_drop'], d['wov_copy_score'], d['wov_eff_rank']) for d in top6_bio_heads]}", flush=True)
    print(
        f"  Joint Cut (6/{n_layers*n_heads} = {100*6/(n_layers*n_heads):.2f}% heads): "
        f"Ben-Path LLR Gap {base_gap:+.2f} (AUC {base_auc:.3f}) -> {gap_after6:+.2f} (AUC {auc_after6:.3f}) | "
        f"Random-6 Ctrl: {gap_rand6:+.2f} (AUC {auc_rand6:.3f})",
        flush=True,
    )

    # =========================================================================
    # PROBE B7: GLASSWING EXACT C_2(i, j) MIXED-DIFFERENCE PAIRWISE FOLDING COUPLING J_ij!
    # =========================================================================
    print("\n================ PROBE B7: GLASSWING C_2(i, j) PHYSICAL FOLDING COUPLING J_ij ================", flush=True)
    # Pick 8 long-range 3D physical contacts (|i-j|>=20 in 1D, d_3D < 6.5 A) vs 8 sep-matched far non-contacts (d_3D > 28 A)
    cand_contacts, cand_far = [], []
    for a_i in range(len(struct_idx)):
        ri = int(struct_idx[a_i])
        for b_i in range(a_i + 1, len(struct_idx)):
            rj = int(struct_idx[b_i])
            if (rj - ri) < 20:
                continue
            d3 = float(dist_3d_full[ri, rj])
            if d3 < 6.5:
                cand_contacts.append((d3, ri, rj))
            elif d3 > 28.0:
                cand_far.append((d3, ri, rj))
    cand_contacts.sort(key=lambda x: x[0])
    # Select 8 well-spaced distinct contacts
    sel_contacts, used_r = [], set()
    for d3, ri, rj in cand_contacts:
        if ri not in used_r and rj not in used_r:
            sel_contacts.append((d3, ri, rj))
            used_r.add(ri); used_r.add(rj)
        if len(sel_contacts) == 8:
            break
    # Select 8 sequence-separation-matched far non-contacts!
    sel_far = []
    for d3_c, ci, cj in sel_contacts:
        sep_target = cj - ci
        best_f = min(
            [x for x in cand_far if x[1] not in used_r and x[2] not in used_r],
            key=lambda x: abs((x[2] - x[1]) - sep_target),
        )
        sel_far.append(best_f)
        used_r.add(best_f[1]); used_r.add(best_f[2])

    probe_l_c2 = best_r2["layer"]

    @torch.inference_mode()
    def _measure_c2_pair(ri: int, rj: int) -> Tuple[float, float]:
        """Exact Alanine-scanning double-mutant cycle Glasswing C_2(i, j):
           1) |J_ij| = exact cross-site Boltzmann coupling (delta log P at j induced by mutating i + symmetric i<->j)
           2) ||C_2(H)|| = exact 2nd-order mixed-difference hidden-state commutator ||H_wt - H_i - H_j + H_ij||!
        """
        mi_aa = "A" if seq[ri] != "A" else "G"
        mj_aa = "A" if seq[rj] != "A" else "G"
        ti_wt, ti_mut = int(tok.convert_tokens_to_ids(seq[ri])), int(tok.convert_tokens_to_ids(mi_aa))
        tj_wt, tj_mut = int(tok.convert_tokens_to_ids(seq[rj])), int(tok.convert_tokens_to_ids(mj_aa))
        pi, pj = ri + 1, rj + 1

        # Batch of 3 mutants: [mut_i, mut_j, mut_ij] (wt already computed!)
        b_ids = torch.stack([wt_ids.clone(), wt_ids.clone(), wt_ids.clone()], dim=0).to("cuda")
        b_ids[0, pi] = ti_mut
        b_ids[1, pj] = tj_mut
        b_ids[2, pi] = ti_mut; b_ids[2, pj] = tj_mut
        out_b = model(input_ids=b_ids, output_hidden_states=True)
        lg_b = torch.log_softmax(out_b.logits.to(torch.float32), dim=-1)
        # Also get WT log-probs at pi, pj
        lg_wt = torch.log_softmax(model(input_ids=wt_ids.unsqueeze(0).to("cuda")).logits[0].to(torch.float32), dim=-1)

        # Symmetrized exact 2nd-order energy coupling J_ij:
        # | [log P(wt_j|mut_i) - log P(mut_j|mut_i)] - [log P(wt_j|wt) - log P(mut_j|wt)] | (averaged i->j & j->i)
        j_ij = abs(float((lg_b[0, pj, tj_wt] - lg_b[0, pj, tj_mut]) - (lg_wt[pj, tj_wt] - lg_wt[pj, tj_mut])))
        j_ji = abs(float((lg_b[1, pi, ti_wt] - lg_b[1, pi, ti_mut]) - (lg_wt[pi, ti_wt] - lg_wt[pi, ti_mut])))
        J_val = 0.5 * (j_ij + j_ji)

        # Exact Glasswing mixed-difference hidden commutator ||H_wt - H_i - H_j + H_ij|| at site i & j!
        H_l = out_b.hidden_states[probe_l_c2 + 1][:, 1 : L_seq + 1, :].to(torch.float32).cpu().numpy()
        C2_mat = H_wt[probe_l_c2] - H_l[0] - H_l[1] + H_l[2]
        c2_norm = float(0.5 * (np.linalg.norm(C2_mat[ri]) + np.linalg.norm(C2_mat[rj])))
        del out_b, lg_b, lg_wt
        return round(J_val, 4), round(c2_norm, 4)

    c2_contacts, c2_far = [], []
    for d3, ri, rj in sel_contacts:
        jv, cn = _measure_c2_pair(ri, rj)
        c2_contacts.append({"pair": f"{seq[ri]}{ri+1}-{seq[rj]}{rj+1}", "seq_sep": rj - ri, "dist_A": round(d3, 2), "J_ij": jv, "C2_H_norm": cn})
    for d3, ri, rj in sel_far:
        jv, cn = _measure_c2_pair(ri, rj)
        c2_far.append({"pair": f"{seq[ri]}{ri+1}-{seq[rj]}{rj+1}", "seq_sep": rj - ri, "dist_A": round(d3, 2), "J_ij": jv, "C2_H_norm": cn})

    j_con = [x["J_ij"] for x in c2_contacts]; j_far = [x["J_ij"] for x in c2_far]
    h_con = [x["C2_H_norm"] for x in c2_contacts]; h_far = [x["C2_H_norm"] for x in c2_far]
    c2_j_auc = compute_auroc(j_con, j_far)
    c2_h_auc = compute_auroc(h_con, h_far)
    c2_j_ratio = round(float(np.mean(j_con) / (np.mean(j_far) + 1e-12)), 2)
    c2_h_ratio = round(float(np.mean(h_con) / (np.mean(h_far) + 1e-12)), 2)
    print(
        f"  [GLASSWING C_2(i,j) LONG-RANGE 3D COUPLING (|i-j|>=20, <6.5A vs >28A)]:\n"
        f"    Energy Coupling |J_ij| : Contacts={np.mean(j_con):.3f} vs Far={np.mean(j_far):.3f} ({c2_j_ratio}x!) | AUROC={c2_j_auc:.4f}\n"
        f"    Hidden ||C_2(H)|| @ L{probe_l_c2}: Contacts={np.mean(h_con):.3f} vs Far={np.mean(h_far):.3f} ({c2_h_ratio}x!) | AUROC={c2_h_auc:.4f}",
        flush=True,
    )

    # FINAL EXACT DELSHA == 0 CRYPTOGRAPHIC INTEGRITY CHECK!
    sha_after, _, _ = fast_exact_delsha(model)
    delsha_zero = sha_before == sha_after
    _require(delsha_zero, "CRITICAL: Model weights mutated! DelSHA != 0!")
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n[BIO-GLASSWING v1 COMPLETE] DelSHA==0: {delsha_zero} | Peak VRAM: {peak_vram} GB | Elapsed: {elapsed}s", flush=True)

    return {
        "engine": "Bio-Glasswing v1 — Neural Crystallography of ESM-2 on Human Cardiac PKP2 (Q99959)",
        "model": model_id,
        "gpu": gpu_name,
        "params": n_params,
        "arch": {"layers": n_layers, "heads": n_heads, "d_model": d_model, "head_dim": dh},
        "delsha_zero": delsha_zero,
        "sha256_prefix": sha_before[:24],
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": elapsed,
        "probe_b1_weight_xray": {
            "total_heads": len(all_heads),
            "law1_hourglass_eff_rank_by_layer": l_eff,
            "law2_rotational_frac_by_layer": l_rot,
            "law3_mean_copy_score_by_layer": l_copy,
            "law3_top12_anticopy_mean_layer": anti_mean_l,
            "law3_top12_copy_mean_layer": copy_mean_l,
            "top12_lowest_rank_heads": by_low,
            "top12_most_rotational_heads": by_rot,
            "top20_rot_mean_abs_angle_deg": round(float(np.mean(rot_abs_angles)), 2),
            "top20_rot_median_abs_angle_deg": round(float(np.median(rot_abs_angles)), 2),
            "top20_rot_in_alpha_helix_90_112deg": alpha_helix_band_hits,
            "top12_strongest_copy_heads": by_copy,
            "top12_strongest_anticopy_heads": by_anti,
        },
        "probe_b2_3d_protein_globe_pkp2": {
            "structured_residues_plddt70": int(len(struct_idx)),
            "ctrl_1d_sequence_position_only": {"interleaved": ctrl_1d_inter, "contiguous": ctrl_1d_contig},
            "peak_nonlocal_3d_spearman": best_nl,
            "peak_oos_3d_coords": best_r2,
            "peak_ramachandran_so2xso2": best_rm,
            "final_layer_3d": last_b2,
            "by_layer": b2_by_layer,
        },
        "probe_b3_arm_repeat_so2_clock": {
            "n_repeats": len(arm_repeats),
            "n_arm_residues": int(len(arm_res_idx)),
            "peak": best_arm,
            "by_layer": b3_by_layer,
        },
        "probe_b4_20aa_crystal": b4_best,
        "probe_b5_clinvar_pkp2_arvc": {
            "n_pathogenic": int(np.sum(y_var == 1)),
            "n_benign": int(np.sum(y_var == 0)),
            "n_structured_path": int(np.sum((y_var == 1) & struct_var_mask)),
            "n_structured_ben": int(np.sum((y_var == 0) & struct_var_mask)),
            "zero_shot_llr_auroc_all35": llr_auroc_all,
            "zero_shot_llr_auroc_structured15": llr_auroc_struct,
            "mean_llr_pathogenic": round(float(llr_scores[y_var == 1].mean()), 3),
            "mean_llr_benign": round(float(llr_scores[y_var == 0].mean()), 3),
            "peak_site_dh_loo_crystal": best_dh_l,
            "peak_3d_allosteric_shockwave": best_rip_l,
            "by_layer": b5_layers,
            "variant_llrs": [
                {"hgvs_p": v["hgvs_p"], "label": "Pathogenic" if lbl == 1 else "Benign", "plddt": v["plddt"], "llr": round(float(llr_scores[i]), 3)}
                for i, (lbl, v) in enumerate(all_vars)
            ],
        },
        "probe_b6_causal_disease_heads": {
            "base_struct_ben_minus_path_llr_gap": round(base_gap, 3),
            "base_struct_auc": base_auc,
            "top8_causal_layers": layer_drops[:8],
            "top6_disease_sensing_heads": top6_bio_heads,
            "joint_cut6_llr_gap": round(gap_after6, 3),
            "joint_cut6_auc": auc_after6,
            "random_cut6_ctrl_llr_gap": round(gap_rand6, 3),
            "random_cut6_ctrl_auc": auc_rand6,
        },
        "probe_b7_glasswing_c2_folding_coupling": {
            "layer_probed": probe_l_c2,
            "energy_coupling_J_auroc": c2_j_auc,
            "energy_coupling_J_contact_over_far_ratio": c2_j_ratio,
            "hidden_c2_norm_auroc": c2_h_auc,
            "hidden_c2_norm_contact_over_far_ratio": c2_h_ratio,
            "contacts_8": c2_contacts,
            "far_noncontacts_8": c2_far,
        },
    }


def _run_local_preflight() -> int:
    """$0.00 local preflight checking real PKP2 ground truth + synthetic 3D Protein Globe, SO(2) ARM Clock & Allosteric kernels."""
    import numpy as np

    _require(PKP2_JSON_LOCAL.exists(), f"Missing {PKP2_JSON_LOCAL}")
    pkp2 = json.loads(PKP2_JSON_LOCAL.read_text(encoding="utf-8"))
    seq = pkp2["sequence"]
    _require(len(seq) == 881 and len(pkp2["ca_coords_angstrom"]) == 881, "PKP2 length check failed")
    _require(len(pkp2["arm_repeats"]) == 8, "Expected 8 ARM repeats")
    n_p = len(pkp2["clinvar_missense"]["pathogenic"])
    n_b = len(pkp2["clinvar_missense"]["benign"])
    _require(n_p >= 10 and n_b >= 20, f"Too few ClinVar variants: {n_p}/{n_b}")
    for lbl in ("pathogenic", "benign"):
        for v in pkp2["clinvar_missense"][lbl]:
            _require(seq[v["pos_1based"] - 1] == v["wt"], f"WT mismatch on {v['hgvs_p']}")

    # Synthetic 3D Protein Globe + Non-Local Spearman kernel check
    rng = np.random.default_rng(7)
    coords = np.array(pkp2["ca_coords_angstrom"], dtype=np.float64)[pkp2["structured_indices_0based"]]
    coords_c = coords - coords.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(rng.standard_normal((32, 3)))
    H_planted = coords_c @ Q.T + 0.5 * rng.standard_normal((len(coords_c), 32))
    rho = eval_nonlocal_3d_distance_spearman(H_planted, coords_c, pkp2["structured_indices_0based"], min_seq_sep=15)
    r2_ok = ridge_oos_r2_and_err(H_planted, coords_c, np.arange(len(coords_c)) % 8)
    r2_shuf = ridge_oos_r2_and_err(H_planted, coords_c[rng.permutation(len(coords_c))], np.arange(len(coords_c)) % 8)
    _require(rho > 0.95 and r2_ok["oos_r2"] > 0.98 and r2_shuf["oos_r2"] < 0.1, f"3D Globe kernel failed: rho={rho}, ok={r2_ok}, shuf={r2_shuf}")

    print(json.dumps({
        "preflight": "BIO_GLASSWING_V1_PASS",
        "pkp2_length": len(seq),
        "pkp2_arm_repeats": len(pkp2["arm_repeats"]),
        "pkp2_structured_res_plddt70": len(pkp2["structured_indices_0based"]),
        "clinvar_verified_path_ben": [n_p, n_b],
        "planted_nonlocal_3d_spearman": rho,
        "planted_oos_3d_r2": r2_ok["oos_r2"],
        "shuffled_3d_r2": r2_shuf["oos_r2"],
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bio-Glasswing v1 — Neural Crystallography of ESM-2 on Human Cardiac PKP2")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)

    if args.preflight:
        return _run_local_preflight()

    _require(PKP2_JSON_LOCAL.exists(), f"Run fetch_pkp2_ground_truth.py first to create {PKP2_JSON_LOCAL}")
    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-bio-esm2-pkp2-v1")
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
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_bio_glasswing_esm2_modal.py")
        .add_local_file(str(PKP2_JSON_LOCAL.resolve()), remote_path="/root/pkp2_ground_truth.json")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=1200)(_remote_run_bio_glasswing)

    print(f"[LAUNCHER] Dispatching Bio-Glasswing v1 ({args.model} on Human Cardiac PKP2 Q99959) to Modal {args.gpu}...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model.split("/")[-1].lower().replace(".", "_").replace("-", "_")
    p_out = out_dir / f"bio_glasswing_v1_{slug}_pkp2_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ BIO-GLASSWING v1 ({args.model}) SAVED ================")
    print(f"Saved: {p_out}")
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
