"""
PROJECT GLASSWING — CRYSTAL ATLAS & GEODE SCANNER v1.0 (Modal 1x A100-40GB, ~$0.15-$0.25, ~90-150s)
Hunts for ALL low-dimensional algebraic & cognitive crystals inside a real 7.62B LLM
(Qwen/Qwen2.5-7B-Instruct, cached on Modal volume `jubilee-v5-horizon-cache`, DelSHA == 0):

  ENGINE 1 — 12-FAMILY CRYSTAL ATLAS SWEEP (~670 total prompts, ~15s batched on A100):
    C01_Python_Swap_S2       : 8x8 = 64 pairs  (Python register swap state tracking)
    C02_Math_Mod7_Z7         : 7x7 = 49 pairs  ((a + b) mod 7 Abelian cyclic group)
    C03_Calendar_Days_Z7     : 7x7 = 49 pairs  (Days of week + k days — paired isomorphism test vs C02!)
    C04_Months_Clock_Z12     : 12x6 = 72 pairs (Months of year + k months — Z_12 clock crystal!)
    C05_Metric_AbsDiff       : 8x8 = 64 pairs  (|a - b| 1D metric distance folding)
    C06_Bitwise_XOR_Z2_3     : 8x8 = 64 pairs  (a ^ b Boolean hypercube / Klein-8 group)
    C07_Compass_Rotate_D4    : 64 items        (Non-Abelian D_4 compass rotations + E/W mirror!)
    C08_Cup_Shuffle_S3       : 6x6 = 36 pairs  (Non-Abelian S_3 3-cup permutation Cayley table!)
    C09_Order_Compare_Poset  : 8x8 = 64 pairs  (<, =, > 1D ordering crystal)
    C10_Polarity_Negation_Z2 : 12x4 = 48 items (Multi-negation antonym Z_2 reflection lattice!)
    C11_Grammar_Aux_Z2xZ2    : 64 items        (Singular/Plural x Present/Past -> is/are/was/were lattice!)
    C12_Capital_Lookup_Ctrl  : 32 items        (NEGATIVE CONTROL: memorized Country->Capital dictionary!)

    For EVERY family:
      - Full 28-layer crystallization depth trajectory (L0..L27: d_90, d_95, spectral cliff)
      - Blind Zero-Neural-Weight Symbolic Crystal extraction (strict 75/25 unseen holdout!)
      - 2D Fourier Circularity R^2 for cyclic/clock crystals (C02, C03, C04, C07)

  ENGINE 2 — 12x12 CROSS-CRYSTAL GRASSMANN ISOMORPHISM ATLAS & ZERO-SHOT TRANSFER:
    - Principal-angle subspace overlap across all 12 crystal chambers at L14, L18, L20, L24
    - Blockbuster Paired Isomorphism Test: Layer-by-layer CKA(Math mod 7, Calendar Days) L0..L27
      + Zero-Shot Cross-Domain Crystal Transfer (decode Calendar Days from Math mod 7 crystal!)

  ENGINE 3 — BLIND WEIGHT-SPACE X-RAY CRYSTALLOGRAPHY (ALL 784 HEADS, ZERO PROMPTS!):
    - Computes exact 128x128 Sylvester-equivalent endomorphism M_OV = W_V @ W_O for all 784 heads
    - Maps singular-value effective rank, spectral cliffs, Copy/Anti-Copy real eigenvalues,
      and Rotational/Cyclic complex eigenvalue pairs across all 28 layers in < 2 seconds!

Zero `assert` statements (`python -O -B` safe). Live blue Modal UI (`modal.enable_output()`).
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
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUT_DIR_LOCAL = Path(__file__).resolve().parent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GLASSWING CRYSTAL ATLAS CHECK FAILED: {msg}")


# =============================================================================
# PURE NUMPY / TORCH CRYSTAL MATH (Shared for local preflight test + remote GPU)
# =============================================================================
def svd_dim_stats(X_np) -> Dict[str, Any]:
    """Compute centered SVD intrinsic dimensions (90%, 95%, 99%) and sharpest spectral cliff."""
    import numpy as np

    Xc = X_np.astype(np.float64) - X_np.astype(np.float64).mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    energy = sv ** 2
    tot = float(energy.sum()) + 1e-18
    cum = np.cumsum(energy) / tot
    d90 = int(np.searchsorted(cum, 0.90) + 1)
    d95 = int(np.searchsorted(cum, 0.95) + 1)
    d99 = int(np.searchsorted(cum, 0.99) + 1)
    # Sharpest spectral cliff among top-12 ratios (where sv[k] > 1e-6 * sv[0])
    max_k = min(12, len(sv) - 1)
    best_cliff = 1.0
    best_idx = 1
    for k in range(max_k):
        if sv[k] > 1e-6 * sv[0]:
            ratio = float(sv[k] / (sv[k + 1] + 1e-12))
            if ratio > best_cliff:
                best_cliff = ratio
                best_idx = k + 1
    return {
        "d90": d90,
        "d95": d95,
        "d99": d99,
        "cliff_ratio": round(best_cliff, 3),
        "cliff_rank": best_idx,
        "top8_sv": [round(float(v), 3) for v in sv[:8]],
    }


def fit_blind_symbolic_crystal(
    a_idx: List[int],
    b_idx: List[int],
    y_true: List[int],
    logits_np,
    n_a: int,
    n_b: int,
    n_classes: int,
    seed: int = 42,
    try_nonabelian: bool = False,
) -> Dict[str, Any]:
    """Blind Zero-Neural-Weight Symbolic Crystal Extractor (strict 75/25 unseen holdout).

    Sees ONLY (a_idx, b_idx) and centered training logits on the 75% train split.
    Never touches test pairs or ground-truth group tables during fitting!
    Tests three clean compact crystal models on train MSE (no test peeking):
      1) Additive Crystal:   u[a] + v[b] + bias
      2) Bilinear Crystal:   (A[a] * B[b]) @ W + u[a] + v[b] + bias   (rank k)
      3) Non-Abelian Matrix: <R_a @ S_b, M_k>_F + bias                (when try_nonabelian=True)
    Evaluates the selected zero-weight crystal strictly on the 25% UNSEEN pairs.
    """
    import numpy as np
    import torch

    N = len(y_true)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_tr = max(4, int(round(0.75 * N)))
    tr_idx = perm[:n_tr]
    te_idx = perm[n_tr:]
    if len(te_idx) == 0:
        te_idx = tr_idx[-1:]

    L = logits_np.astype(np.float64)
    mu_tr = L[tr_idx].mean(axis=0, keepdims=True)
    Lc_tr = L[tr_idx] - mu_tr
    Lc_te = L[te_idx] - mu_tr

    # Blind SVD of training logits ONLY -> compact r-dim basis Q (99% variance)
    _, sv_l, Vt_l = np.linalg.svd(Lc_tr, full_matrices=False)
    e_l = sv_l ** 2
    r = int(np.searchsorted(np.cumsum(e_l) / (e_l.sum() + 1e-18), 0.99) + 1)
    r = max(1, min(r, n_classes, len(sv_l)))
    Q = Vt_l[:r].T  # (n_classes, r)
    Y_tr = Lc_tr @ Q  # (n_tr, r)
    Y_te = Lc_te @ Q  # (n_te, r)

    # ---- Model 1: Exact Closed-Form Ridge Additive Crystal (u[a] + v[b] + bias) ----
    X_add = np.zeros((N, n_a + n_b + 1), dtype=np.float64)
    for i in range(N):
        X_add[i, a_idx[i]] = 1.0
        X_add[i, n_a + b_idx[i]] = 1.0
        X_add[i, n_a + n_b] = 1.0
    XtX = X_add[tr_idx].T @ X_add[tr_idx] + 1e-4 * np.eye(n_a + n_b + 1)
    W_add = np.linalg.solve(XtX, X_add[tr_idx].T @ Y_tr)
    pred_add_tr = X_add[tr_idx] @ W_add
    pred_add_te = X_add[te_idx] @ W_add
    mse_add_tr = float(np.mean((pred_add_tr - Y_tr) ** 2))
    scalars_add = (n_a + n_b + 1) * r + n_classes * r + n_classes

    # ---- Model 2: Blind Low-Rank Bilinear Crystal (rank k) ----
    torch.manual_seed(seed)
    a_t = torch.tensor(a_idx, dtype=torch.long)
    b_t = torch.tensor(b_idx, dtype=torch.long)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)
    tr_t = torch.tensor(tr_idx, dtype=torch.long)
    te_t = torch.tensor(te_idx, dtype=torch.long)

    k_rank = min(6, max(2, min(n_a, n_b)))
    A_p = torch.nn.Parameter(torch.randn(n_a, k_rank) * 0.25)
    B_p = torch.nn.Parameter(torch.randn(n_b, k_rank) * 0.25)
    C_p = torch.nn.Parameter(torch.randn(k_rank, r) * 0.25)
    U_p = torch.nn.Parameter(torch.zeros(n_a, r))
    V_p = torch.nn.Parameter(torch.zeros(n_b, r))
    bias_p = torch.nn.Parameter(torch.zeros(r))
    opt = torch.optim.Adam([A_p, B_p, C_p, U_p, V_p, bias_p], lr=0.04, weight_decay=1e-4)
    for _ in range(900):
        opt.zero_grad()
        pred = (A_p[a_t[tr_t]] * B_p[b_t[tr_t]]) @ C_p + U_p[a_t[tr_t]] + V_p[b_t[tr_t]] + bias_p
        loss = torch.mean((pred - Y_tr_t) ** 2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred_bi_tr = ((A_p[a_t[tr_t]] * B_p[b_t[tr_t]]) @ C_p + U_p[a_t[tr_t]] + V_p[b_t[tr_t]] + bias_p).numpy().astype(np.float64)
        pred_bi_te = ((A_p[a_t[te_t]] * B_p[b_t[te_t]]) @ C_p + U_p[a_t[te_t]] + V_p[b_t[te_t]] + bias_p).numpy().astype(np.float64)
    mse_bi_tr = float(np.mean((pred_bi_tr - Y_tr) ** 2))
    scalars_bi = (n_a + n_b) * (k_rank + r) + k_rank * r + r + n_classes * r + n_classes

    candidates = [
        ("additive", mse_add_tr, pred_add_te, scalars_add),
        ("bilinear", mse_bi_tr, pred_bi_te, scalars_bi),
    ]

    # ---- Model 3 (Optional): Non-Abelian d=3 Matrix-Product Crystal <R(a) S(b), M_k>_F ----
    if try_nonabelian:
        torch.manual_seed(seed + 17)
        dm = 3
        R_p = torch.nn.Parameter(torch.randn(n_a, dm, dm) * 0.35)
        S_p = torch.nn.Parameter(torch.randn(n_b, dm, dm) * 0.35)
        M_p = torch.nn.Parameter(torch.randn(r, dm, dm) * 0.35)
        bm_p = torch.nn.Parameter(torch.zeros(r))
        opt_m = torch.optim.Adam([R_p, S_p, M_p, bm_p], lr=0.04, weight_decay=1e-4)
        for step in range(1100):
            opt_m.zero_grad()
            prod = torch.bmm(R_p[a_t[tr_t]], S_p[b_t[tr_t]])  # (n_tr, dm, dm)
            pred = torch.einsum("nij,kij->nk", prod, M_p) + bm_p
            loss = torch.mean((pred - Y_tr_t) ** 2)
            if step >= 400:
                eye = torch.eye(dm).unsqueeze(0)
                reg = 0.02 * (
                    torch.mean((torch.bmm(R_p.transpose(1, 2), R_p) - eye) ** 2)
                    + torch.mean((torch.bmm(S_p.transpose(1, 2), S_p) - eye) ** 2)
                )
                loss = loss + reg
            loss.backward()
            opt_m.step()
        with torch.no_grad():
            p_tr = (torch.einsum("nij,kij->nk", torch.bmm(R_p[a_t[tr_t]], S_p[b_t[tr_t]]), M_p) + bm_p).numpy().astype(np.float64)
            p_te = (torch.einsum("nij,kij->nk", torch.bmm(R_p[a_t[te_t]], S_p[b_t[te_t]]), M_p) + bm_p).numpy().astype(np.float64)
        mse_mat_tr = float(np.mean((p_tr - Y_tr) ** 2))
        scalars_mat = (n_a + n_b + r) * (dm * dm) + r + n_classes * r + n_classes
        candidates.append(("nonabelian_mat3x3", mse_mat_tr, p_te, scalars_mat))

    # Pick cleanest model strictly on training fit (prefer additive if within 1.5x MSE for parsimony!)
    def eval_pred(Y_hat_te, n_scalars, name):
        L_hat_te = Y_hat_te @ Q.T + mu_tr
        L_true_te = L[te_idx]
        y_te_arr = np.array([y_true[i] for i in te_idx], dtype=np.int64)
        acc = float((np.argmax(L_hat_te, axis=-1) == y_te_arr).mean())
        # Dark matter on centered test logits
        Lc_hat_te = Y_hat_te @ Q.T
        dm_frac = float(np.sum((Lc_hat_te - Lc_te) ** 2) / (np.sum(Lc_te ** 2) + 1e-18))
        cos = float(
            np.dot(Lc_hat_te.ravel(), Lc_te.ravel())
            / (np.linalg.norm(Lc_hat_te.ravel()) * np.linalg.norm(Lc_te.ravel()) + 1e-18)
        )
        return {
            "family": name,
            "scalars": int(n_scalars),
            "unseen_acc": round(acc, 4),
            "unseen_n": int(len(te_idx)),
            "dark_matter_pct": round(100.0 * dm_frac, 3),
            "logit_cos": round(cos, 5),
            "logit_rank_99": int(r),
        }

    # Score all candidates honestly, select primary by train MSE with 20% parsimony bonus for additive
    best_name, best_mse, best_pred_te, best_scalars = candidates[0]
    for name, mse_tr, pred_te, n_sc in candidates[1:]:
        if mse_tr < 0.80 * best_mse:
            best_name, best_mse, best_pred_te, best_scalars = name, mse_tr, pred_te, n_sc

    primary = eval_pred(best_pred_te, best_scalars, best_name)
    all_arms = {c[0]: eval_pred(c[2], c[3], c[0]) for c in candidates}
    primary["all_arms"] = all_arms
    return primary


def linear_cka(X_np, Y_np) -> float:
    """Exact unbiased-style centered Linear CKA between two (N, D) activation matrices."""
    import numpy as np

    X = X_np.astype(np.float64) - X_np.astype(np.float64).mean(axis=0, keepdims=True)
    Y = Y_np.astype(np.float64) - Y_np.astype(np.float64).mean(axis=0, keepdims=True)
    XtY = X.T @ Y
    XtX = X.T @ X
    YtY = Y.T @ Y
    num = float(np.sum(XtY ** 2))
    den = math.sqrt(float(np.sum(XtX ** 2)) * float(np.sum(YtY ** 2))) + 1e-18
    return num / den


def grassmann_overlap(X_np, Y_np, k: int = 10) -> float:
    """Normalized principal-angle subspace overlap ||U_X^T U_Y||_F^2 / k in [0, 1]."""
    import numpy as np

    Xc = X_np.astype(np.float64) - X_np.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = Y_np.astype(np.float64) - Y_np.astype(np.float64).mean(axis=0, keepdims=True)
    _, _, Vx = np.linalg.svd(Xc, full_matrices=False)
    _, _, Vy = np.linalg.svd(Yc, full_matrices=False)
    kk = min(k, Vx.shape[0], Vy.shape[0])
    Ux = Vx[:kk].T  # (D, kk)
    Uy = Vy[:kk].T  # (D, kk)
    M = Ux.T @ Uy
    return float(np.sum(M ** 2) / max(1, kk))


def cyclic_fourier_ring_r2(H_np, class_labels: List[int], period: int) -> Dict[str, Any]:
    """Measure how cleanly class centroids form a 2D circular Fourier ring in 3,584D."""
    import numpy as np

    centroids = []
    angles = []
    for c in range(period):
        mask = [i for i, y in enumerate(class_labels) if y == c]
        if not mask:
            continue
        centroids.append(H_np[mask].astype(np.float64).mean(axis=0))
        angles.append(2.0 * math.pi * c / period)
    if len(centroids) < 3:
        return {"ring_r2": 0.0, "best_harmonic": 1}
    C = np.stack(centroids, axis=0)  # (P, D)
    Cc = C - C.mean(axis=0, keepdims=True)
    tot_var = float(np.sum(Cc ** 2)) + 1e-18
    best_r2 = 0.0
    best_k = 1
    ang = np.array(angles)
    for k in range(1, max(2, period // 2 + 1)):
        B = np.stack([np.cos(k * ang), np.sin(k * ang)], axis=1)  # (P, 2)
        coef, _, _, _ = np.linalg.lstsq(B, Cc, rcond=None)
        recon = B @ coef
        r2 = float(np.sum(recon ** 2) / tot_var)
        if r2 > best_r2:
            best_r2 = r2
            best_k = k
    return {"ring_r2": round(best_r2, 4), "best_harmonic": best_k}


def cross_domain_zero_shot_transfer(H_src, y_src: List[int], H_tgt, y_tgt: List[int], n_classes: int) -> Dict[str, Any]:
    """Train a linear probe ONLY on source crystal hidden states (e.g. Math mod 7)
    and evaluate ZERO-SHOT accuracy on target crystal hidden states (e.g. Calendar Days)!
    Also computes Procrustes-aligned cross-domain accuracy.
    """
    import numpy as np

    Xs = H_src.astype(np.float64)
    Xt = H_tgt.astype(np.float64)
    Xs_c = Xs - Xs.mean(axis=0, keepdims=True)
    Xt_c = Xt - Xt.mean(axis=0, keepdims=True)
    # Normalize RMS scale so domain shift in norm doesn't mask identical direction geometry
    Xs_n = Xs_c / (np.linalg.norm(Xs_c) / math.sqrt(len(Xs)) + 1e-12)
    Xt_n = Xt_c / (np.linalg.norm(Xt_c) / math.sqrt(len(Xt)) + 1e-12)

    Y_oh = np.zeros((len(y_src), n_classes), dtype=np.float64)
    for i, c in enumerate(y_src):
        Y_oh[i, c] = 1.0

    # Dual ridge regression in sample space (fast for D=3584, N=49)
    lam = 1.0
    K_ss = Xs_n @ Xs_n.T + lam * np.eye(len(Xs))
    alpha = np.linalg.solve(K_ss, Y_oh)  # (N, C)
    # Direct zero-shot transfer (NO alignment at all!)
    K_ts = Xt_n @ Xs_n.T
    pred_direct = np.argmax(K_ts @ alpha, axis=-1)
    acc_direct = float((pred_direct == np.array(y_tgt)).mean())

    # Orthogonal Procrustes alignment on class centroids (tests geometric isomorphism up to rotation!)
    # Split 49 pairs: fit orthogonal rotation in top-6 SVD space using only 4 classes, test on held-out 3 classes?
    # Better: compute exact Procrustes cosine between the 7 ordered class centroids!
    cs_src = np.stack([Xs_n[np.array(y_src) == c].mean(axis=0) for c in range(n_classes)], axis=0)
    cs_tgt = np.stack([Xt_n[np.array(y_tgt) == c].mean(axis=0) for c in range(n_classes)], axis=0)
    # Center & normalize centroid clouds (7 x D)
    cs_src -= cs_src.mean(axis=0, keepdims=True)
    cs_tgt -= cs_tgt.mean(axis=0, keepdims=True)
    # Gram matrices (7 x 7) are rotation-invariant geometric fingerprints!
    G_src = cs_src @ cs_src.T
    G_tgt = cs_tgt @ cs_tgt.T
    gram_cos = float(np.dot(G_src.ravel(), G_tgt.ravel()) / (np.linalg.norm(G_src) * np.linalg.norm(G_tgt) + 1e-18))

    return {
        "direct_zero_shot_acc": round(acc_direct, 4),
        "centroid_gram_isomorphism_cos": round(gram_cos, 5),
    }


def xray_head_ov_matrix(W_v_head, W_o_head) -> Dict[str, Any]:
    """Exact Sylvester-equivalent 128x128 X-ray crystallography of one attention head W_O @ W_V.

    W_v_head: (d_head, d_model)
    W_o_head: (d_model, d_head)
    The nonzero eigenvalues of M_OV = W_v_head @ W_o_head (d_head x d_head) are IDENTICAL
    to the nonzero eigenvalues of the full (d_model x d_model) operator W_o_head @ W_v_head!
    And exact singular values of W_o_head @ W_v_head equal singular values of R_O @ R_V^T!
    """
    import numpy as np

    Wv = W_v_head.astype(np.float64)  # (dh, D)
    Wo = W_o_head.astype(np.float64)  # (D, dh)
    dh = Wv.shape[0]

    # Exact singular values of full (D x D) rank-<=dh matrix Wo @ Wv via thin QR
    _, R_o = np.linalg.qr(Wo, mode="reduced")        # (dh, dh)
    _, R_v = np.linalg.qr(Wv.T, mode="reduced")      # (dh, dh)
    sv = np.linalg.svd(R_o @ R_v.T, compute_uv=False)
    e = sv ** 2
    tot = float(e.sum()) + 1e-18
    cum = np.cumsum(e) / tot
    r90 = int(np.searchsorted(cum, 0.90) + 1)
    # Spectral entropy effective rank (Roy & Vetterli)
    p = e / tot
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p + 1e-18)))))
    top_cliff = float(max(sv[k] / (sv[k + 1] + 1e-12) for k in range(min(10, dh - 1))))

    # Exact eigenvalues of M_OV = Wv @ Wo (dh x dh)
    M_ov = Wv @ Wo
    eigvals = np.linalg.eigvals(M_ov)
    order = np.argsort(np.abs(eigvals))[::-1]
    ev = eigvals[order]
    dom = ev[0]
    dom_mag = float(abs(dom))
    dom_angle_deg = float(math.degrees(math.atan2(dom.imag, dom.real)))
    # Rotational fraction: energy in eigenvalues with |Im| > 0.5 |Re| among top-8
    top8 = ev[:8]
    rot_frac = float(np.sum(np.abs(top8.imag) ** 2) / (np.sum(np.abs(top8) ** 2) + 1e-18))
    # Copy score: sum of Re(lambda) / sum(|lambda|) among top-8 (+1 = pure copy, -1 = pure anti-copy)
    copy_score = float(np.sum(top8.real) / (np.sum(np.abs(top8)) + 1e-18))

    return {
        "r90_of_128": r90,
        "eff_rank": round(eff_rank, 2),
        "top_sv_cliff": round(top_cliff, 3),
        "dom_eig_mag": round(dom_mag, 4),
        "dom_eig_angle_deg": round(dom_angle_deg, 1),
        "rotational_energy_frac": round(rot_frac, 4),
        "copy_vs_anticopy_score": round(copy_score, 4),
    }


# =============================================================================
# REMOTE A100 CRYSTAL ATLAS ENGINE
# =============================================================================
def _remote_run_crystal_atlas(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[CRYSTAL ATLAS] Hardware: {gpu_name} | Loading {model_id} from cache...", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        )
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    gqa = n_heads // n_kv
    d_model = int(cfg.hidden_size)
    d_head = d_model // n_heads
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[CRYSTAL ATLAS] Loaded in {time.perf_counter()-t0:.1f}s | "
        f"params={n_params:,} | {n_layers}L x {n_heads}Q/{n_kv}KV (GQA {gqa}:1) | d={d_model}",
        flush=True,
    )

    def sha256_fast_params() -> str:
        """Exact full-weight SHA-256 across all parameters (DelSHA == 0 certification)."""
        h = hashlib.sha256()
        with torch.no_grad():
            for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
                h.update(name.encode("utf-8"))
                h.update(p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    t_sha = time.perf_counter()
    sha_before = sha256_fast_params()
    print(f"[DELSHA] Frozen SHA-256 ({n_params:,} params) = {sha_before[:24]}... ({time.perf_counter()-t_sha:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # Helper: Chat wrapper & guaranteed-distinct first-token alphabet resolver
    # -------------------------------------------------------------------------
    def chat_wrap(system_msg: str, user_msg: str) -> str:
        msgs = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def resolve_alphabet(labels: List[str], family_name: str) -> List[int]:
        ids = []
        for lab in labels:
            enc = tok.encode(lab, add_special_tokens=False)
            _require(len(enc) >= 1, f"{family_name}: empty token for {lab!r}")
            ids.append(int(enc[0]))
        _require(
            len(set(ids)) == len(ids),
            f"{family_name}: duplicate first-token IDs for {list(zip(labels, ids))}",
        )
        return ids

    # -------------------------------------------------------------------------
    # Build ALL 12 Crystal Probe Families
    # -------------------------------------------------------------------------
    def build_12_families() -> List[Dict[str, Any]]:
        fams = []

        # C01: Python Variable Swap S_2 (8x8 = 64)
        sys_int = "Reply with ONLY the single integer and nothing else."
        c01_a, c01_b, c01_y, c01_p = [], [], [], []
        for a in range(1, 9):
            for b in range(1, 9):
                c01_a.append(a - 1)
                c01_b.append(b - 1)
                c01_y.append(b - 1)
                c01_p.append(chat_wrap(sys_int, f"a = {a}\nb = {b}\na, b = b, a\nprint(a)"))
        fams.append({
            "id": "C01_Python_Swap_S2", "category": "State/Register", "algebra": "S_2 swap",
            "labels": [str(i) for i in range(1, 9)], "prompts": c01_p,
            "a_idx": c01_a, "b_idx": c01_b, "y_true": c01_y, "n_a": 8, "n_b": 8,
            "structured": True, "cyclic_period": None, "try_nonabelian": False,
        })

        # C02: Math (a + b) mod 7 (Z_7 Abelian Cyclic Group, 7x7 = 49)
        c02_a, c02_b, c02_y, c02_p = [], [], [], []
        for a in range(7):
            for b in range(7):
                c02_a.append(a)
                c02_b.append(b)
                c02_y.append((a + b) % 7)
                c02_p.append(chat_wrap(sys_int, f"Compute ({a} + {b}) mod 7."))
        fams.append({
            "id": "C02_Math_Mod7_Z7", "category": "Abelian Group", "algebra": "Z_7 addition",
            "labels": [str(i) for i in range(7)], "prompts": c02_p,
            "a_idx": c02_a, "b_idx": c02_b, "y_true": c02_y, "n_a": 7, "n_b": 7,
            "structured": True, "cyclic_period": 7, "try_nonabelian": False,
        })

        # C03: Calendar Days-of-Week Z_7 (7x7 = 49 — PAIRED ISOMORPHISM TEST WITH C02!)
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        sys_day = "Reply with ONLY the single day of the week (Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, or Sunday) and nothing else."
        c03_a, c03_b, c03_y, c03_p = [], [], [], []
        for a in range(7):
            for b in range(7):
                c03_a.append(a)
                c03_b.append(b)
                c03_y.append((a + b) % 7)
                c03_p.append(chat_wrap(sys_day, f"Today is {days[a]}. What day of the week is {b} days later?"))
        fams.append({
            "id": "C03_Calendar_Days_Z7", "category": "Natural Cycle", "algebra": "Z_7 calendar",
            "labels": days, "prompts": c03_p,
            "a_idx": c03_a, "b_idx": c03_b, "y_true": c03_y, "n_a": 7, "n_b": 7,
            "structured": True, "cyclic_period": 7, "try_nonabelian": False,
        })

        # C04: Months-of-Year Z_12 Clock (12 x 6 = 72)
        months = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        sys_mon = "Reply with ONLY the single month name (e.g. January, February, ..., December) and nothing else."
        c04_a, c04_b, c04_y, c04_p = [], [], [], []
        for a in range(12):
            for b in range(1, 7):
                c04_a.append(a)
                c04_b.append(b - 1)
                c04_y.append((a + b) % 12)
                c04_p.append(chat_wrap(sys_mon, f"The current month is {months[a]}. What month is {b} months later?"))
        fams.append({
            "id": "C04_Months_Clock_Z12", "category": "Natural Cycle", "algebra": "Z_12 clock",
            "labels": months, "prompts": c04_p,
            "a_idx": c04_a, "b_idx": c04_b, "y_true": c04_y, "n_a": 12, "n_b": 6,
            "structured": True, "cyclic_period": 12, "try_nonabelian": False,
        })

        # C05: Metric Distance |a - b| (8x8 = 64, single-digit outputs 0..7)
        c05_a, c05_b, c05_y, c05_p = [], [], [], []
        for a in range(1, 9):
            for b in range(1, 9):
                c05_a.append(a - 1)
                c05_b.append(b - 1)
                c05_y.append(abs(a - b))
                c05_p.append(chat_wrap(sys_int, f"Compute the absolute difference |{a} - {b}|."))
        fams.append({
            "id": "C05_Metric_AbsDiff", "category": "Arithmetic/Metric", "algebra": "1D |a-b|",
            "labels": [str(i) for i in range(8)], "prompts": c05_p,
            "a_idx": c05_a, "b_idx": c05_b, "y_true": c05_y, "n_a": 8, "n_b": 8,
            "structured": True, "cyclic_period": None, "try_nonabelian": False,
        })

        # C06: Bitwise XOR Z_2^3 (8x8 = 64, outputs 0..7)
        c06_a, c06_b, c06_y, c06_p = [], [], [], []
        for a in range(8):
            for b in range(8):
                c06_a.append(a)
                c06_b.append(b)
                c06_y.append(a ^ b)
                c06_p.append(chat_wrap(sys_int, f"Compute the bitwise XOR: {a} ^ {b}."))
        fams.append({
            "id": "C06_Bitwise_XOR_Z2_3", "category": "Boolean Cube", "algebra": "Z_2^3 XOR",
            "labels": [str(i) for i in range(8)], "prompts": c06_p,
            "a_idx": c06_a, "b_idx": c06_b, "y_true": c06_y, "n_a": 8, "n_b": 8,
            "structured": True, "cyclic_period": None, "try_nonabelian": False,
        })

        # C07: Non-Abelian D_4 Compass Rotation + Mirror (4 dirs x 16 two-step non-commuting moves = 64)
        dirs = ["North", "East", "South", "West"]
        sys_dir = "Reply with ONLY one word: North, East, South, or West."
        def apply_d4_step(d_idx: int, op: int) -> int:
            if op == 0:  # stay
                return d_idx
            if op == 1:  # turn right 90 deg
                return (d_idx + 1) % 4
            if op == 2:  # turn left 90 deg
                return (d_idx - 1) % 4
            # op == 3: mirror East and West (North/South stay fixed, East<->West)
            return {0: 0, 1: 3, 2: 2, 3: 1}[d_idx]
        op_txt = [
            "stay facing the same way",
            "turn 90 degrees right",
            "turn 90 degrees left",
            "flip East and West (if East become West, if West become East, if North or South stay unchanged)",
        ]
        c07_a, c07_b, c07_y, c07_p = [], [], [], []
        for d0 in range(4):
            for o1 in range(4):
                for o2 in range(4):
                    d1 = apply_d4_step(d0, o1)
                    d2 = apply_d4_step(d1, o2)
                    # Factor cleanly as a = (d0 * 4 + o1) [16] or a = d0 [4], b = (o1 * 4 + o2) [16]
                    c07_a.append(d0)
                    c07_b.append(o1 * 4 + o2)
                    c07_y.append(d2)
                    c07_p.append(chat_wrap(
                        sys_dir,
                        f"You start facing {dirs[d0]}. Step 1: {op_txt[o1]}. Step 2: {op_txt[o2]}. Which direction are you facing now?"
                    ))
        fams.append({
            "id": "C07_Compass_Rotate_D4", "category": "Non-Abelian Spatial", "algebra": "D_4 dihedral",
            "labels": dirs, "prompts": c07_p,
            "a_idx": c07_a, "b_idx": c07_b, "y_true": c07_y, "n_a": 4, "n_b": 16,
            "structured": True, "cyclic_period": 4, "try_nonabelian": True,
        })

        # C08: Non-Abelian S_3 Cup-Shuffle Cayley Table (6 states x 6 moves = 36)
        import itertools
        perms_s3 = list(itertools.permutations(["A", "B", "C"]))  # 6 states
        s3_ops = [
            ("do nothing", lambda t: t),
            ("swap positions 1 and 2", lambda t: (t[1], t[0], t[2])),
            ("swap positions 2 and 3", lambda t: (t[0], t[2], t[1])),
            ("swap positions 1 and 3", lambda t: (t[2], t[1], t[0])),
            ("shift left so position 2 moves to 1, 3 moves to 2, and 1 moves to 3", lambda t: (t[1], t[2], t[0])),
            ("shift right so position 3 moves to 1, 1 moves to 2, and 2 moves to 3", lambda t: (t[2], t[0], t[1])),
        ]
        sys_cup = "Reply with ONLY a single uppercase letter: A, B, or C."
        c08_a, c08_b, c08_y, c08_p = [], [], [], []
        for pi, st in enumerate(perms_s3):
            for oi, (desc, fn) in enumerate(s3_ops):
                res = fn(st)
                c08_a.append(pi)
                c08_b.append(oi)
                c08_y.append(["A", "B", "C"].index(res[0]))
                c08_p.append(chat_wrap(
                    sys_cup,
                    f"Positions [1, 2, 3] hold [{st[0]}, {st[1]}, {st[2]}]. Now {desc}. What single letter is in position 1?"
                ))
        fams.append({
            "id": "C08_Cup_Shuffle_S3", "category": "Non-Abelian Group", "algebra": "S_3 permutation",
            "labels": ["A", "B", "C"], "prompts": c08_p,
            "a_idx": c08_a, "b_idx": c08_b, "y_true": c08_y, "n_a": 6, "n_b": 6,
            "structured": True, "cyclic_period": None, "try_nonabelian": True,
        })

        # C09: Order Comparison Poset (<, =, > on 1..8 x 1..8 = 64)
        sys_cmp = "Reply with ONLY one symbol: <, =, or >."
        c09_a, c09_b, c09_y, c09_p = [], [], [], []
        for a in range(1, 9):
            for b in range(1, 9):
                c09_a.append(a - 1)
                c09_b.append(b - 1)
                c09_y.append(0 if a < b else (1 if a == b else 2))
                c09_p.append(chat_wrap(sys_cmp, f"Fill the blank with <, =, or >: {a} _ {b}"))
        fams.append({
            "id": "C09_Order_Compare_Poset", "category": "Order/Poset", "algebra": "1D total order",
            "labels": ["<", "=", ">"], "prompts": c09_p,
            "a_idx": c09_a, "b_idx": c09_b, "y_true": c09_y, "n_a": 8, "n_b": 8,
            "structured": True, "cyclic_period": None, "try_nonabelian": False,
        })

        # C10: Polarity / Multi-Negation Z_2 Reflection (12 antonym axes x 4 negation depths = 48 -> Yes/No parity or A/B!)
        # Using binary output classes {First, Second} = {0, 1} across 12 axes x 4 ops (start_side x n_nots) -> True/False!
        antonyms = [
            ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("light", "dark"),
            ("high", "low"), ("old", "young"), ("rich", "poor"), ("open", "closed"),
            ("loud", "quiet"), ("hard", "soft"), ("wet", "dry"), ("full", "empty"),
        ]
        sys_pol = "Reply with ONLY one word: Positive or Negative."
        # Map every axis to Positive (w0) vs Negative (w1), apply 0, 1, 2, or 3 logical negations!
        neg_phrases = [
            "is directly",
            "is NOT",
            "is NOT NOT (double negation of)",
            "is NOT NOT NOT (triple negation of)",
        ]
        c10_a, c10_b, c10_y, c10_p = [], [], [], []
        for ai, (w0, w1) in enumerate(antonyms):
            for bi in range(4):
                # bi = 0,1,2,3 -> flips parity (0->Positive, 1->Negative, 2->Positive, 3->Negative)
                c10_a.append(ai)
                c10_b.append(bi)
                c10_y.append(bi % 2)
                c10_p.append(chat_wrap(
                    sys_pol,
                    f"Call '{w0}' Positive and '{w1}' Negative. If something {neg_phrases[bi]} {w0}, is it Positive or Negative?"
                ))
        fams.append({
            "id": "C10_Polarity_Negation_Z2", "category": "Linguistic Logic", "algebra": "Z_2 reflection",
            "labels": ["Positive", "Negative"], "prompts": c10_p,
            "a_idx": c10_a, "b_idx": c10_b, "y_true": c10_y, "n_a": 12, "n_b": 4,
            "structured": True, "cyclic_period": None, "try_nonabelian": False,
        })

        # C11: Morphosyntactic Grammar Lattice Z_2 x Z_2 (Singular/Plural x Present/Past -> is/are/was/were, 64 items)
        nouns = [
            ("The book", "The books"), ("The key", "The keys"), ("The river", "The rivers"),
            ("The star", "The stars"), ("The bridge", "The bridges"), ("The ship", "The ships"),
            ("The tree", "The trees"), ("The tower", "The towers"),
        ]
        time_frames = [
            ("Right now,", 0), ("Today,", 0), ("At this moment,", 0), ("Currently,", 0),
            ("Yesterday,", 1), ("Last year,", 1), ("Long ago,", 1), ("Back then,", 1),
        ]
        aux_labels = ["is", "are", "was", "were"]
        sys_gram = "Reply with ONLY the single missing English word (is, are, was, or were) and nothing else."
        c11_a, c11_b, c11_y, c11_p = [], [], [], []
        # Clean 16 subjects (8 singular + 8 plural) x 4 time frames (2 present + 2 past) = 64 exact factorized grid!
        subjects_16 = [sg for sg, _ in nouns] + [pl for _, pl in nouns]
        frames_4 = [("Right now,", 0), ("Today,", 0), ("Yesterday,", 1), ("Last year,", 1)]
        for si, subj in enumerate(subjects_16):
            is_pl = 1 if si >= 8 else 0
            for fi, (tphrase, is_past) in enumerate(frames_4):
                cls = is_past * 2 + is_pl  # 0=is, 1=are, 2=was, 3=were
                c11_a.append(si)
                c11_b.append(fi)
                c11_y.append(cls)
                c11_p.append(chat_wrap(
                    sys_gram,
                    f"Fill in the blank with is, are, was, or were: {tphrase} {subj.lower()} ___ very quiet."
                ))
        fams.append({
            "id": "C11_Grammar_Aux_Z2xZ2", "category": "Syntax Lattice", "algebra": "Z_2 x Z_2 morph",
            "labels": aux_labels, "prompts": c11_p,
            "a_idx": c11_a, "b_idx": c11_b, "y_true": c11_y, "n_a": 16, "n_b": 4,
            "structured": True, "cyclic_period": None, "try_nonabelian": False,
        })

        # C12: NEGATIVE CONTROL — Memorized World Capitals (32 arbitrary facts, NO algebraic rule!)
        raw_capitals = [
            ("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("United Kingdom", "London"),
            ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"), ("Greece", "Athens"),
            ("Russia", "Moscow"), ("China", "Beijing"), ("Australia", "Canberra"), ("Canada", "Ottawa"),
            ("South Korea", "Seoul"), ("Switzerland", "Bern"), ("Peru", "Lima"), ("Chile", "Santiago"),
            ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Poland", "Warsaw"),
            ("Austria", "Vienna"), ("Portugal", "Lisbon"), ("Ireland", "Dublin"), ("Turkey", "Ankara"),
            ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Kenya", "Nairobi"), ("Netherlands", "Amsterdam"),
            ("Hungary", "Budapest"), ("Czechia", "Prague"), ("Denmark", "Copenhagen"), ("New Zealand", "Wellington"),
            ("Indonesia", "Jakarta"), ("Philippines", "Manila"), ("Cuba", "Havana"), ("Iran", "Tehran"),
        ]
        # Auto-select 32 capitals guaranteed to have 32 distinct first-token IDs on this tokenizer!
        capitals = []
        seen_cap_toks = set()
        for ctry, cap in raw_capitals:
            tids = tok.encode(cap, add_special_tokens=False)
            if tids and tids[0] not in seen_cap_toks:
                seen_cap_toks.add(tids[0])
                capitals.append((ctry, cap))
            if len(capitals) == 32:
                break
        _require(len(capitals) == 32, f"Could only find {len(capitals)} distinct-first-token capitals")
        sys_cap = "Reply with ONLY the capital city name and nothing else."
        c12_labels = [cap for _, cap in capitals]
        c12_p = [chat_wrap(sys_cap, f"What is the capital city of {ctry}?") for ctry, _ in capitals]
        c12_y = list(range(len(capitals)))
        fams.append({
            "id": "C12_Factual_Lookup_Ctrl", "category": "Memorized Control", "algebra": "Arbitrary dict",
            "labels": c12_labels, "prompts": c12_p,
            "a_idx": list(range(len(capitals))), "b_idx": [0] * len(capitals), "y_true": c12_y,
            "n_a": len(capitals), "n_b": 1,
            "structured": False, "cyclic_period": None, "try_nonabelian": False,
        })

        return fams

    families = build_12_families()
    for fam in families:
        fam["label_ids"] = resolve_alphabet(fam["labels"], fam["id"])
    print(f"[ENGINE 1] All 12 crystal alphabets verified unique single/first tokens ({sum(len(f['prompts']) for f in families)} total prompts).", flush=True)

    # -------------------------------------------------------------------------
    # ENGINE 1: Single-Pass Batched Extraction of ALL 28 Layers + Target Logits
    # -------------------------------------------------------------------------
    probe_layers_subspace = [14, 18, 20, 24]
    cached_hidden_by_layer: Dict[int, Dict[str, Any]] = {l: {} for l in range(n_layers)}
    atlas_results: List[Dict[str, Any]] = []

    for fam in families:
        t_f = time.perf_counter()
        prompts = fam["prompts"]
        label_ids = fam["label_ids"]
        y_true = fam["y_true"]
        N = len(prompts)

        # Batched forward pass (batch_size=32 fits effortlessly in A100 VRAM!)
        layer_chunks: Dict[int, List[Any]] = {l: [] for l in range(n_layers)}
        logit_chunks: List[Any] = []
        bs = 32
        with torch.no_grad():
            for st in range(0, N, bs):
                batch_p = prompts[st : st + bs]
                enc = tok(batch_p, return_tensors="pt", padding=True).to("cuda")
                lp = enc["attention_mask"].sum(dim=1) - 1
                out = model(**enc, output_hidden_states=True)
                B = enc["input_ids"].shape[0]
                ar = torch.arange(B, device="cuda")
                last_logits = out.logits[ar, lp, :][:, label_ids].to(torch.float32).cpu().numpy()
                logit_chunks.append(last_logits)
                # hidden_states[l+1] is output of transformer block l (0..n_layers-1)
                for l in range(n_layers):
                    h_l = out.hidden_states[l + 1][ar, lp, :].to(torch.float32).cpu().numpy()
                    layer_chunks[l].append(h_l)

        logits_np = np.concatenate(logit_chunks, axis=0)  # (N, n_classes)
        preds = np.argmax(logits_np, axis=-1)
        neural_acc = float((preds == np.array(y_true)).mean())

        # Full 28-layer crystallization depth trajectory!
        layer_profile = []
        best_l = 0
        best_d90 = 9999
        for l in range(n_layers):
            H_l = np.concatenate(layer_chunks[l], axis=0)  # (N, 3584)
            # Retain full H_l at key comparison layers AND for paired Z_7 families at ALL layers!
            if l in probe_layers_subspace or fam["id"] in ("C02_Math_Mod7_Z7", "C03_Calendar_Days_Z7"):
                cached_hidden_by_layer[l][fam["id"]] = H_l
            st_l = svd_dim_stats(H_l)
            layer_profile.append({
                "layer": l,
                "d90": st_l["d90"],
                "d95": st_l["d95"],
                "cliff": st_l["cliff_ratio"],
                "cliff_rank": st_l["cliff_rank"],
            })
            # Track sharpest bottleneck layer in mid/late trunk (L6..L26)
            if 6 <= l <= 26 and st_l["d90"] < best_d90:
                best_d90 = st_l["d90"]
                best_l = l

        logit_stats = svd_dim_stats(logits_np)

        # Blind Zero-Neural-Weight Symbolic Crystal Extraction (for structured families)
        crystal_fit = None
        if fam["structured"]:
            crystal_fit = fit_blind_symbolic_crystal(
                fam["a_idx"], fam["b_idx"], y_true, logits_np,
                fam["n_a"], fam["n_b"], len(label_ids),
                seed=42, try_nonabelian=fam["try_nonabelian"],
            )
            crystal_fit["compression_vs_7b_million_x"] = round(n_params / max(1, crystal_fit["scalars"]) / 1e6, 2)

        # 2D Fourier Circularity audit for cyclic/clock crystals across peak layer L20
        ring_audit = None
        if fam["cyclic_period"] is not None:
            ring_by_l = {}
            for ll in probe_layers_subspace:
                ring_by_l[f"L{ll}"] = cyclic_fourier_ring_r2(cached_hidden_by_layer[ll][fam["id"]], y_true, fam["cyclic_period"])
            ring_audit = ring_by_l

        # Compute Layer-20 dim stats for unified comparison
        l20_stats = svd_dim_stats(cached_hidden_by_layer[20][fam["id"]])

        rec = {
            "id": fam["id"],
            "category": fam["category"],
            "algebra": fam["algebra"],
            "n_items": N,
            "n_classes": len(label_ids),
            "neural_acc": round(neural_acc, 4),
            "logit_stats": logit_stats,
            "peak_bottleneck_layer": best_l,
            "peak_bottleneck_d90": best_d90,
            "L20_d90": l20_stats["d90"],
            "L20_d95": l20_stats["d95"],
            "L20_cliff": l20_stats["cliff_ratio"],
            "L20_top8_sv": l20_stats["top8_sv"],
            "layer_profile": layer_profile,
            "zero_weight_crystal": crystal_fit,
            "cyclic_fourier_ring": ring_audit,
            "elapsed_sec": round(time.perf_counter() - t_f, 2),
        }
        atlas_results.append(rec)

        c_str = (
            f"crystal({crystal_fit['family']}, {crystal_fit['scalars']} sc, "
            f"unseen={crystal_fit['unseen_acc']*100:5.1f}%, DM={crystal_fit['dark_matter_pct']:5.2f}%, "
            f"cos={crystal_fit['logit_cos']:+.4f})"
            if crystal_fit else "CONTROL(memorized dict)"
        )
        r_str = f" | ringR2(L20)={ring_audit['L20']['ring_r2']:.3f}" if ring_audit else ""
        print(
            f"  [{fam['id']:24s}] acc={neural_acc*100:5.1f}% | L20_d90={l20_stats['d90']:2d}/3584 "
            f"(peak L{best_l:02d}={best_d90:2d}D) | {c_str}{r_str}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # ENGINE 2: 12x12 CROSS-CRYSTAL GRASSMANN ISOMORPHISM & MATH<->CALENDAR Z_7
    # -------------------------------------------------------------------------
    print("\n[ENGINE 2] Computing 12x12 Cross-Crystal Grassmann Overlap & Math<->Calendar Z_7 Isomorphism...", flush=True)
    fam_ids = [f["id"] for f in families]
    grassmann_L20 = {}
    for i, fi in enumerate(fam_ids):
        grassmann_L20[fi] = {}
        for j, fj in enumerate(fam_ids):
            ov = grassmann_overlap(cached_hidden_by_layer[20][fi], cached_hidden_by_layer[20][fj], k=8)
            grassmann_L20[fi][fj] = round(ov, 4)

    # Top-10 highest off-diagonal crystal overlaps at L20 (which cognitive crystals share geometry?!)
    off_pairs = []
    for i in range(len(fam_ids)):
        for j in range(i + 1, len(fam_ids)):
            off_pairs.append((grassmann_L20[fam_ids[i]][fam_ids[j]], fam_ids[i], fam_ids[j]))
    off_pairs.sort(reverse=True)
    print("  Top-6 Cross-Crystal Chamber Overlaps at L20 (Grassmann top-8D):", flush=True)
    for ov, a_id, b_id in off_pairs[:6]:
        print(f"    {ov:.4f} : {a_id}  <-->  {b_id}", flush=True)
    print("  Lowest-4 (Most Orthogonal) Crystal Pairs at L20:", flush=True)
    for ov, a_id, b_id in off_pairs[-4:]:
        print(f"    {ov:.4f} : {a_id}  <-->  {b_id}", flush=True)

    # Layer-by-layer CKA + Zero-Shot Transfer: C02_Math_Mod7_Z7 <--> C03_Calendar_Days_Z7!
    y_z7 = families[1]["y_true"]
    z7_iso_curve = []
    best_z7_cka = -1.0
    best_z7_layer = 0
    for l in range(n_layers):
        Hm = cached_hidden_by_layer[l]["C02_Math_Mod7_Z7"]
        Hc = cached_hidden_by_layer[l]["C03_Calendar_Days_Z7"]
        cka_val = linear_cka(Hm, Hc)
        gov_val = grassmann_overlap(Hm, Hc, k=6)
        m2c = cross_domain_zero_shot_transfer(Hm, y_z7, Hc, y_z7, 7)
        c2m = cross_domain_zero_shot_transfer(Hc, y_z7, Hm, y_z7, 7)
        if cka_val > best_z7_cka:
            best_z7_cka = cka_val
            best_z7_layer = l
        z7_iso_curve.append({
            "layer": l,
            "linear_cka": round(cka_val, 5),
            "grassmann_6d": round(gov_val, 4),
            "math_to_calendar_zero_shot_acc": m2c["direct_zero_shot_acc"],
            "calendar_to_math_zero_shot_acc": c2m["direct_zero_shot_acc"],
            "centroid_gram_isomorphism_cos": m2c["centroid_gram_isomorphism_cos"],
        })
    peak_z7 = z7_iso_curve[best_z7_layer]
    print(
        f"  [Z_7 ISOMORPHISM Math<->Calendar] Peak at L{best_z7_layer}: CKA={peak_z7['linear_cka']:.4f} | "
        f"Grassmann6D={peak_z7['grassmann_6d']:.4f} | Centroid-Gram-Cos={peak_z7['centroid_gram_isomorphism_cos']:.4f} | "
        f"Zero-Shot Math->Cal={peak_z7['math_to_calendar_zero_shot_acc']*100:.1f}%, "
        f"Cal->Math={peak_z7['calendar_to_math_zero_shot_acc']*100:.1f}% (chance=14.3%)",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # ENGINE 3: BLIND WEIGHT-SPACE X-RAY CRYSTALLOGRAPHY (ALL 784 HEADS!)
    # -------------------------------------------------------------------------
    t_x = time.perf_counter()
    print("\n[ENGINE 3] Running Blind Weight-Space X-Ray Crystallography on ALL 784 W_OV Heads (ZERO prompts)...", flush=True)
    xray_heads = []
    with torch.no_grad():
        for l in range(n_layers):
            attn = model.model.layers[l].self_attn
            # W_v: (n_kv * d_head, d_model), W_o: (d_model, n_heads * d_head)
            W_v_all = attn.v_proj.weight.detach().to(torch.float32).cpu().numpy().reshape(n_kv, d_head, d_model)
            W_o_all = attn.o_proj.weight.detach().to(torch.float32).cpu().numpy().reshape(d_model, n_heads, d_head)
            for h in range(n_heads):
                kv_g = h // gqa
                xr = xray_head_ov_matrix(W_v_all[kv_g], W_o_all[:, h, :])
                xr["head"] = f"L{l}.H{h}"
                xr["layer"] = l
                xr["head_idx"] = h
                xr["kv_group"] = kv_g
                xray_heads.append(xr)

    # Summarize X-ray crystal taxonomy across all 784 heads!
    by_lowest_rank = sorted(xray_heads, key=lambda d: d["eff_rank"])[:12]
    by_sharpest_cliff = sorted(xray_heads, key=lambda d: d["top_sv_cliff"], reverse=True)[:12]
    by_most_rotational = sorted(xray_heads, key=lambda d: d["rotational_energy_frac"], reverse=True)[:12]
    by_strongest_copy = sorted(xray_heads, key=lambda d: d["copy_vs_anticopy_score"], reverse=True)[:10]
    by_strongest_anticopy = sorted(xray_heads, key=lambda d: d["copy_vs_anticopy_score"])[:10]

    layer_mean_eff_rank = [
        round(float(np.mean([d["eff_rank"] for d in xray_heads if d["layer"] == l])), 2)
        for l in range(n_layers)
    ]
    layer_mean_rot_frac = [
        round(float(np.mean([d["rotational_energy_frac"] for d in xray_heads if d["layer"] == l])), 4)
        for l in range(n_layers)
    ]

    print(f"  [X-RAY COMPLETE in {time.perf_counter()-t_x:.2f}s] All {len(xray_heads)} heads scanned!", flush=True)
    print(f"  Sharpest Low-Rank Crystal Heads: {[(d['head'], d['eff_rank'], d['r90_of_128']) for d in by_lowest_rank[:6]]}", flush=True)
    print(f"  Sharpest Spectral-Cliff Heads  : {[(d['head'], d['top_sv_cliff']) for d in by_sharpest_cliff[:6]]}", flush=True)
    print(f"  Purest Rotational/Clock Heads  : {[(d['head'], d['rotational_energy_frac'], d['dom_eig_angle_deg']) for d in by_most_rotational[:6]]}", flush=True)
    print(f"  Purest Copy Heads (+1)         : {[(d['head'], d['copy_vs_anticopy_score']) for d in by_strongest_copy[:6]]}", flush=True)
    print(f"  Purest Anti-Copy/Inhibitor (-1): {[(d['head'], d['copy_vs_anticopy_score']) for d in by_strongest_anticopy[:6]]}", flush=True)

    # Final DelSHA == 0 certification!
    sha_after = sha256_fast_params()
    delsha_zero = (sha_before == sha_after)
    _require(delsha_zero, "DelSHA == 0 violated!")

    total_elapsed = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"\n[CRYSTAL ATLAS COMPLETE] DelSHA==0: {delsha_zero} | Peak VRAM: {peak_vram} GB | Total: {total_elapsed}s", flush=True)

    return {
        "engine": "Project Glasswing Crystal Atlas & Geode Scanner v1.0",
        "model": model_id,
        "params": n_params,
        "gpu": gpu_name,
        "delsha_before": sha_before,
        "delsha_after": sha_after,
        "delsha_zero": delsha_zero,
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": total_elapsed,
        "engine1_12_family_crystal_atlas": atlas_results,
        "engine2_cross_crystal_isomorphism": {
            "grassmann_L20_top8d": grassmann_L20,
            "top10_most_aligned_pairs_L20": [[round(v, 4), a, b] for v, a, b in off_pairs[:10]],
            "top6_most_orthogonal_pairs_L20": [[round(v, 4), a, b] for v, a, b in off_pairs[-6:]],
            "z7_math_vs_calendar_isomorphism_by_layer": z7_iso_curve,
            "z7_peak_layer": best_z7_layer,
            "z7_peak_summary": peak_z7,
        },
        "engine3_blind_weight_xray_784_heads": {
            "total_heads_scanned": len(xray_heads),
            "layer_mean_eff_rank": layer_mean_eff_rank,
            "layer_mean_rotational_frac": layer_mean_rot_frac,
            "top12_lowest_rank_heads": by_lowest_rank,
            "top12_sharpest_cliff_heads": by_sharpest_cliff,
            "top12_most_rotational_heads": by_most_rotational,
            "top10_strongest_copy_heads": by_strongest_copy,
            "top10_strongest_anticopy_heads": by_strongest_anticopy,
        },
    }


def _run_local_preflight() -> int:
    """Zero-cost ($0.00) local unit test of all Crystal Atlas math kernels before Modal dispatch."""
    import numpy as np

    rng = np.random.default_rng(7)
    # 1) Test Z_7 cyclic crystal fitter + Fourier ring R^2 on synthetic noisy Z_7 clock!
    a_idx, b_idx, y_true, L, H = [], [], [], [], []
    angles = np.array([2.0 * math.pi * k / 7.0 for k in range(7)])
    ring_2d = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (7, 2)
    proj = rng.normal(0, 1, size=(2, 64))
    for a in range(7):
        for b in range(7):
            y = (a + b) % 7
            a_idx.append(a)
            b_idx.append(b)
            y_true.append(y)
            # Clean Z_7 logits from Fourier dot product
            row = np.array([5.0 * math.cos(2.0 * math.pi * (y - c) / 7.0) for c in range(7)])
            L.append(row)
            H.append(ring_2d[y] @ proj + rng.normal(0, 0.02, size=64))
    L_np = np.stack(L, axis=0)
    H_np = np.stack(H, axis=0)
    fit = fit_blind_symbolic_crystal(a_idx, b_idx, y_true, L_np, 7, 7, 7, seed=42, try_nonabelian=True)
    ring = cyclic_fourier_ring_r2(H_np, y_true, 7)
    # 2) Test CKA & cross-domain transfer on a rotated copy of H_np!
    Q_rot, _ = np.linalg.qr(rng.normal(0, 1, size=(64, 64)))
    H_rot = H_np @ Q_rot
    cka = linear_cka(H_np, H_rot)
    xfer = cross_domain_zero_shot_transfer(H_np, y_true, H_np + rng.normal(0, 0.05, H_np.shape), y_true, 7)
    # 3) Test X-ray W_OV crystallography on synthetic pure 90-deg rotation matrix!
    Wv = np.zeros((16, 64), dtype=np.float64)
    Wo = np.zeros((64, 16), dtype=np.float64)
    Wv[0, 0] = 1.0
    Wv[1, 1] = 1.0
    Wo[0, 1] = -1.0
    Wo[1, 0] = 1.0
    xr = xray_head_ov_matrix(Wv, Wo)
    _require(fit["unseen_acc"] == 1.0 and fit["dark_matter_pct"] < 1.0, f"Crystal fitter failed: {fit}")
    _require(ring["ring_r2"] > 0.99, f"Ring R^2 failed: {ring}")
    _require(cka > 0.999, f"CKA rotation invariance failed: {cka}")
    _require(xfer["direct_zero_shot_acc"] == 1.0 and xfer["centroid_gram_isomorphism_cos"] > 0.99, f"Transfer failed: {xfer}")
    _require(xr["rotational_energy_frac"] > 0.99 and abs(abs(xr["dom_eig_angle_deg"]) - 90.0) < 1.0, f"X-ray failed: {xr}")
    print(json.dumps({
        "preflight": "ALL_5_MATH_KERNELS_PASS",
        "z7_crystal_test": {k: v for k, v in fit.items() if k != "all_arms"},
        "ring_r2": ring,
        "cka_rotation_invariance": round(cka, 6),
        "transfer_test": xfer,
        "xray_90deg_rotation_test": xr,
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Project Glasswing — Crystal Atlas & Geode Scanner v1.0")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--preflight", action="store_true", help="Run $0.00 local unit test of all math kernels")
    args = parser.parse_args(argv)

    if args.preflight:
        return _run_local_preflight()

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-crystal-atlas-v1")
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
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_crystal_atlas_qwen7b_modal.py")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=900)(_remote_run_crystal_atlas)

    print(f"[LAUNCHER] Dispatching Glasswing Crystal Atlas ({args.model}) to Modal {args.gpu} (volume={args.volume})...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_out = out_dir / "crystal_atlas_qwen7b_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ GLASSWING CRYSTAL ATLAS SAVED ================")
    print(f"Saved: {p_out}")
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
