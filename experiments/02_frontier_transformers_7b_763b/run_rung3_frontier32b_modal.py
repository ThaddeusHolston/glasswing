"""
APOLLO LADDER — RUNG 3: FRONTIER 32.8B (64L, 2,560 HEADS, 5,120D) GLASSWING MASTER SUITE
(Modal 1x A100-80GB, ~$0.35-$0.60 incl. 1-time cache download, ~4-5 min; ~$0.20 on cached reruns!)
Default model: Qwen/Qwen2.5-32B-Instruct (32.76B params, 64L x 40Q/8KV GQA 5:1, d=5,120)
Also supports: --model deepseek-ai/DeepSeek-R1-Distill-Qwen-32B (auto-closes <think>\\n</think>\\n)

4 Unified Frontier Engines (100% Apples-to-Apples Scaling vs. 7.62B Qwen2.5-7B-Instruct, DelSHA == 0):
  ENGINE 1 — ALL 12 CRYSTAL FAMILIES ACROSS ALL 64 LAYERS (5,120D):
    - C01 Python Swap S_2, C02 Math Mod 7 Z_7, C03 Calendar Days Z_7, C04 Months Clock Z_12,
      C05 Metric |a-b|, C06 Bitwise XOR Z_2^3, C07 Non-Abelian Compass D_4, C08 Non-Abelian Cups S_3,
      C09 Order Poset, C10 Multi-Negation Z_2, C11 Grammar Aux Z_2xZ_2, C12 World Capitals Control.
    - Uses our proven Complex->SO(2) Blind Fourier Rotor Crystal Fitter for C02/C03/C04 AND
      Non-Abelian 3x3 Matrix-Product Crystal Fitter for C07 (D_4) & C08 (S_3)!

  ENGINE 2 — 12x12 COGNITIVE CONTINENTS GRASSMANN ATLAS + 64-LAYER MATH<->CALENDAR Z_7 ISOMORPHISM:
    - Tests whether scaling 7.6B (28L) -> 32.8B (64L) fuses Math mod 7 & Calendar Days into one
      shared universal Z_7 chamber, or preserves separate rotated isomorphic chambers!

  ENGINE 3 — GPU-ACCELERATED BLIND WEIGHT-SPACE X-RAY OF ALL 2,560 HEADS (ZERO PROMPTS, < 5s!):
    - Tests universality of our 7.6B laws across 64 layers: Hourglass Effective Rank,
      Pure 90-deg Rotational Heads, and Strict Anti-Copy (-1) vs. Copy (+1) Layer Segregation!

  ENGINE 4 — JUBILEE SAVANT LIVE 6D & FULL 11D NYQUIST CLOCK-GEAR TURNING ON 32.8B (0.12%-0.21% OF 5,120D!):
    - Tests BOTH Calendar Z_7 (6D = 100% of Z_7 harmonics) AND Months Z_12 (6D vs. FULL 11D incl.
      Nyquist parity harmonic k=6 (-1)^c — testing our exact prediction that +1 and -1 month jump
      from 0% -> ~95-100% once k=4,5,6 are included!) vs. Strict Random 6D/11D Negative Controls!

Zero `assert` statements (`python -O -B` safe). Live blue Modal output (`modal.enable_output()`).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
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
DEFAULT_MODEL = "Qwen/Qwen2.5-32B-Instruct"
OUT_DIR_LOCAL = Path(__file__).resolve().parent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GLASSWING RUNG 3 CHECK FAILED: {msg}")


# =============================================================================
# SHARED MATHEMATICAL KERNELS (Preflight-Verified Locally + Executed on GPU)
# =============================================================================
def svd_dim_stats(X_np) -> Dict[str, Any]:
    import numpy as np

    Xc = X_np.astype(np.float64) - X_np.astype(np.float64).mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    e = sv ** 2
    tot = float(e.sum()) + 1e-18
    cum = np.cumsum(e) / tot
    d90 = int(np.searchsorted(cum, 0.90) + 1)
    d95 = int(np.searchsorted(cum, 0.95) + 1)
    max_k = min(12, len(sv) - 1)
    best_cliff, best_idx = 1.0, 1
    for k in range(max_k):
        if sv[k] > 1e-6 * sv[0]:
            ratio = float(sv[k] / (sv[k + 1] + 1e-12))
            if ratio > best_cliff:
                best_cliff, best_idx = ratio, k + 1
    return {
        "d90": d90,
        "d95": d95,
        "cliff_ratio": round(best_cliff, 3),
        "cliff_rank": best_idx,
        "top8_sv": [round(float(v), 3) for v in sv[:8]],
    }


def linear_cka(X_np, Y_np) -> float:
    import numpy as np

    X = X_np.astype(np.float64) - X_np.astype(np.float64).mean(axis=0, keepdims=True)
    Y = Y_np.astype(np.float64) - Y_np.astype(np.float64).mean(axis=0, keepdims=True)
    return float(np.sum((X.T @ Y) ** 2)) / (
        math.sqrt(float(np.sum((X.T @ X) ** 2)) * float(np.sum((Y.T @ Y) ** 2))) + 1e-18
    )


def grassmann_overlap(X_np, Y_np, k: int = 8) -> float:
    import numpy as np

    Xc = X_np.astype(np.float64) - X_np.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = Y_np.astype(np.float64) - Y_np.astype(np.float64).mean(axis=0, keepdims=True)
    _, _, Vx = np.linalg.svd(Xc, full_matrices=False)
    _, _, Vy = np.linalg.svd(Yc, full_matrices=False)
    kk = min(k, Vx.shape[0], Vy.shape[0])
    M = Vx[:kk] @ Vy[:kk].T
    return float(np.sum(M ** 2) / max(1, kk))


def cyclic_fourier_ring_r2(H_np, class_labels: List[int], period: int) -> Dict[str, Any]:
    import numpy as np

    y_arr = np.array(class_labels, dtype=np.int64)
    centroids, angles = [], []
    for c in range(period):
        m = (y_arr == c)
        if np.any(m):
            centroids.append(H_np[m].astype(np.float64).mean(axis=0))
            angles.append(2.0 * math.pi * c / period)
    C = np.stack(centroids, axis=0)
    Cc = C - C.mean(axis=0, keepdims=True)
    tot_var = float(np.sum(Cc ** 2)) + 1e-18
    best_r2, best_k = 0.0, 1
    ang = np.array(angles)
    for k in range(1, max(2, period // 2 + 1)):
        B = np.stack([np.cos(k * ang), np.sin(k * ang)], axis=1)
        coef, _, _, _ = np.linalg.lstsq(B, Cc, rcond=None)
        r2 = float(np.sum((B @ coef) ** 2) / tot_var)
        if r2 > best_r2:
            best_r2, best_k = r2, k
    return {"ring_r2": round(best_r2, 4), "best_harmonic": best_k}


def cross_domain_zero_shot_transfer(H_src, y_src: List[int], H_tgt, y_tgt: List[int], n_classes: int) -> Dict[str, Any]:
    import numpy as np

    Xs = H_src.astype(np.float64)
    Xt = H_tgt.astype(np.float64)
    Xs_c = Xs - Xs.mean(axis=0, keepdims=True)
    Xt_c = Xt - Xt.mean(axis=0, keepdims=True)
    Xs_n = Xs_c / (np.linalg.norm(Xs_c) / math.sqrt(len(Xs)) + 1e-12)
    Xt_n = Xt_c / (np.linalg.norm(Xt_c) / math.sqrt(len(Xt)) + 1e-12)

    Y_oh = np.zeros((len(y_src), n_classes), dtype=np.float64)
    for i, c in enumerate(y_src):
        Y_oh[i, c] = 1.0
    alpha = np.linalg.solve(Xs_n @ Xs_n.T + 1.0 * np.eye(len(Xs)), Y_oh)
    pred = np.argmax((Xt_n @ Xs_n.T) @ alpha, axis=-1)
    acc = float((pred == np.array(y_tgt)).mean())

    cs_s = np.stack([Xs_n[np.array(y_src) == c].mean(axis=0) for c in range(n_classes)], axis=0)
    cs_t = np.stack([Xt_n[np.array(y_tgt) == c].mean(axis=0) for c in range(n_classes)], axis=0)
    cs_s -= cs_s.mean(axis=0, keepdims=True)
    cs_t -= cs_t.mean(axis=0, keepdims=True)
    G_s, G_t = cs_s @ cs_s.T, cs_t @ cs_t.T
    gcos = float(np.dot(G_s.ravel(), G_t.ravel()) / (np.linalg.norm(G_s) * np.linalg.norm(G_t) + 1e-18))
    return {"direct_zero_shot_acc": round(acc, 4), "centroid_gram_isomorphism_cos": round(gcos, 5)}


def fit_blind_so2_fourier_crystal(
    a_idx: List[int], b_idx: List[int], y_true: List[int], logits_np,
    n_a: int, n_b: int, n_classes: int, n_harmonics: int = 3, seed: int = 42, n_restarts: int = 6,
) -> Dict[str, Any]:
    """Complex->SO(2) Blind Cyclic Fourier Rotor Crystal (0 labels, strict 75/25 unseen holdout)."""
    import numpy as np
    import torch

    N = len(y_true)
    perm = np.random.default_rng(seed).permutation(N)
    n_tr = max(6, int(round(0.75 * N)))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    L = logits_np.astype(np.float64)
    mu_tr = L[tr_idx].mean(axis=0, keepdims=True)
    Lc_tr, Lc_te = L[tr_idx] - mu_tr, L[te_idx] - mu_tr
    _, sv, Vt = np.linalg.svd(Lc_tr, full_matrices=False)
    e = sv ** 2
    r = max(2, min(int(np.searchsorted(np.cumsum(e) / (e.sum() + 1e-18), 0.99) + 1), n_classes, len(sv)))
    Q = Vt[:r].T
    Y_tr_t = torch.tensor(Lc_tr @ Q, dtype=torch.float32)

    a_t = torch.tensor(a_idx, dtype=torch.long)
    b_t = torch.tensor(b_idx, dtype=torch.long)
    tr_t = torch.tensor(tr_idx, dtype=torch.long)
    te_t = torch.tensor(te_idx, dtype=torch.long)

    def complex_harm(za, wb, H: int):
        pr = za[:, 0] * wb[:, 0] - za[:, 1] * wb[:, 1]
        pi = za[:, 0] * wb[:, 1] + za[:, 1] * wb[:, 0]
        feats = [pr, pi]
        cr, ci = pr, pi
        for _ in range(2, H + 1):
            cr, ci = cr * pr - ci * pi, cr * pi + ci * pr
            feats.extend([cr, ci])
        return torch.stack(feats, dim=-1)

    best_loss, best_state = float("inf"), None
    for rs in range(n_restarts):
        torch.manual_seed(seed * 31 + rs * 17)
        Z_a = torch.nn.Parameter(torch.randn(n_a, 2) * 0.6)
        W_b = torch.nn.Parameter(torch.randn(n_b, 2) * 0.6)
        W_out = torch.nn.Parameter(torch.randn(2 * n_harmonics, r) * 0.4)
        bias = torch.nn.Parameter(torch.zeros(r))
        opt = torch.optim.Adam([Z_a, W_b, W_out, bias], lr=0.04)
        for step in range(1400):
            opt.zero_grad()
            F_tr = complex_harm(Z_a[a_t[tr_t]], W_b[b_t[tr_t]], n_harmonics)
            if step < 350 and n_harmonics > 1:
                m = torch.zeros(2 * n_harmonics, dtype=torch.float32)
                m[:2] = 1.0
                F_use = F_tr * m.unsqueeze(0)
            else:
                F_use = F_tr
            mse = torch.mean((F_use @ W_out + bias - Y_tr_t) ** 2)
            reg = 0.0
            if step >= 350:
                reg = 0.15 * (
                    torch.mean((torch.sum(Z_a ** 2, dim=-1) - 1.0) ** 2)
                    + torch.mean((torch.sum(W_b ** 2, dim=-1) - 1.0) ** 2)
                )
            (mse + reg + 1e-4 * torch.mean(W_out ** 2)).backward()
            opt.step()
        with torch.no_grad():
            f_mse = float(torch.mean((complex_harm(Z_a[a_t[tr_t]], W_b[b_t[tr_t]], n_harmonics) @ W_out + bias - Y_tr_t) ** 2).item())
        if f_mse < best_loss:
            best_loss = f_mse
            best_state = (Z_a.detach().clone(), W_b.detach().clone(), W_out.detach().clone(), bias.detach().clone())

    Za_b, Wb_b, Wo_b, bi_b = best_state
    with torch.no_grad():
        Y_hat = (complex_harm(Za_b[a_t[te_t]], Wb_b[b_t[te_t]], n_harmonics) @ Wo_b + bi_b).numpy().astype(np.float64)
    Lc_hat = Y_hat @ Q.T
    y_te = np.array([y_true[i] for i in te_idx], dtype=np.int64)
    acc = float((np.argmax(Lc_hat + mu_tr, axis=-1) == y_te).mean())
    dm = float(np.sum((Lc_hat - Lc_te) ** 2) / (np.sum(Lc_te ** 2) + 1e-18))
    cos = float(np.dot(Lc_hat.ravel(), Lc_te.ravel()) / (np.linalg.norm(Lc_hat) * np.linalg.norm(Lc_te) + 1e-18))
    za_np = Za_b.numpy()
    th = np.arctan2(za_np[:, 1], za_np[:, 0])
    diffs = np.angle(np.exp(1j * (th[(np.arange(n_a) + 1) % n_a] - th)))
    step_deg = float(np.degrees(np.angle(np.mean(np.exp(1j * diffs)))))
    coh = float(abs(np.mean(np.exp(1j * diffs))))
    core_sc = 2 * (n_a + n_b) + (2 * n_harmonics) * r + r
    return {
        "family": f"so2_fourier_H{n_harmonics}",
        "scalars": int(core_sc),
        "unseen_acc": round(acc, 4),
        "unseen_hits": f"{int(round(acc * len(te_idx)))}/{len(te_idx)}",
        "dark_matter_pct": round(100.0 * dm, 3),
        "logit_cos": round(cos, 5),
        "step_deg": round(step_deg, 2),
        "expected_deg": round(360.0 / n_a, 2),
        "polygon_coherence": round(coh, 4),
    }


def fit_blind_general_crystal(
    a_idx: List[int], b_idx: List[int], y_true: List[int], logits_np,
    n_a: int, n_b: int, n_classes: int, seed: int = 42, try_nonabelian: bool = False,
) -> Dict[str, Any]:
    """Blind Additive / Regularized-Bilinear / Non-Abelian 3x3 Matrix Crystal Fitter (75/25 unseen)."""
    import numpy as np
    import torch

    N = len(y_true)
    perm = np.random.default_rng(seed).permutation(N)
    n_tr = max(6, int(round(0.75 * N)))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    L = logits_np.astype(np.float64)
    mu_tr = L[tr_idx].mean(axis=0, keepdims=True)
    Lc_tr, Lc_te = L[tr_idx] - mu_tr, L[te_idx] - mu_tr
    _, sv, Vt = np.linalg.svd(Lc_tr, full_matrices=False)
    e = sv ** 2
    r = max(1, min(int(np.searchsorted(np.cumsum(e) / (e.sum() + 1e-18), 0.99) + 1), n_classes, len(sv)))
    Q = Vt[:r].T
    Y_tr = Lc_tr @ Q

    # 1) Ridge Additive
    X_add = np.zeros((N, n_a + n_b + 1), dtype=np.float64)
    for i in range(N):
        X_add[i, a_idx[i]] = 1.0
        X_add[i, n_a + b_idx[i]] = 1.0
        X_add[i, n_a + n_b] = 1.0
    W_add = np.linalg.solve(X_add[tr_idx].T @ X_add[tr_idx] + 1e-3 * np.eye(n_a + n_b + 1), X_add[tr_idx].T @ Y_tr)
    p_add_tr, p_add_te = X_add[tr_idx] @ W_add, X_add[te_idx] @ W_add
    mse_add = float(np.mean((p_add_tr - Y_tr) ** 2))
    sc_add = (n_a + n_b + 1) * r + n_classes * r + n_classes

    # 2) Regularized Bilinear (strong L2 prevents small-grid overfit!)
    torch.manual_seed(seed)
    a_t, b_t = torch.tensor(a_idx, dtype=torch.long), torch.tensor(b_idx, dtype=torch.long)
    tr_t, te_t = torch.tensor(tr_idx, dtype=torch.long), torch.tensor(te_idx, dtype=torch.long)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)
    k_rank = min(5, max(2, min(n_a, n_b)))
    A_p = torch.nn.Parameter(torch.randn(n_a, k_rank) * 0.25)
    B_p = torch.nn.Parameter(torch.randn(n_b, k_rank) * 0.25)
    C_p = torch.nn.Parameter(torch.randn(k_rank, r) * 0.25)
    U_p = torch.nn.Parameter(torch.zeros(n_a, r))
    V_p = torch.nn.Parameter(torch.zeros(n_b, r))
    bi_p = torch.nn.Parameter(torch.zeros(r))
    opt = torch.optim.Adam([A_p, B_p, C_p, U_p, V_p, bi_p], lr=0.03, weight_decay=0.01)
    for _ in range(900):
        opt.zero_grad()
        pred = (A_p[a_t[tr_t]] * B_p[b_t[tr_t]]) @ C_p + U_p[a_t[tr_t]] + V_p[b_t[tr_t]] + bi_p
        torch.mean((pred - Y_tr_t) ** 2).backward()
        opt.step()
    with torch.no_grad():
        p_bi_tr = ((A_p[a_t[tr_t]] * B_p[b_t[tr_t]]) @ C_p + U_p[a_t[tr_t]] + V_p[b_t[tr_t]] + bi_p).numpy().astype(np.float64)
        p_bi_te = ((A_p[a_t[te_t]] * B_p[b_t[te_t]]) @ C_p + U_p[a_t[te_t]] + V_p[b_t[te_t]] + bi_p).numpy().astype(np.float64)
    mse_bi = float(np.mean((p_bi_tr - Y_tr) ** 2))
    sc_bi = (n_a + n_b) * (k_rank + r) + k_rank * r + r + n_classes * r + n_classes
    cands = [("additive", mse_add, p_add_te, sc_add), ("bilinear", mse_bi, p_bi_te, sc_bi)]

    # 3) Non-Abelian d=3 Matrix Product <R(a) S(b), M_k>_F (for D_4 & S_3!)
    if try_nonabelian:
        torch.manual_seed(seed + 17)
        dm = 3
        R_p = torch.nn.Parameter(torch.randn(n_a, dm, dm) * 0.35)
        S_p = torch.nn.Parameter(torch.randn(n_b, dm, dm) * 0.35)
        M_p = torch.nn.Parameter(torch.randn(r, dm, dm) * 0.35)
        bm_p = torch.nn.Parameter(torch.zeros(r))
        opt_m = torch.optim.Adam([R_p, S_p, M_p, bm_p], lr=0.035, weight_decay=2e-3)
        for step in range(1200):
            opt_m.zero_grad()
            prod = torch.bmm(R_p[a_t[tr_t]], S_p[b_t[tr_t]])
            pred = torch.einsum("nij,kij->nk", prod, M_p) + bm_p
            loss = torch.mean((pred - Y_tr_t) ** 2)
            if step >= 450:
                eye = torch.eye(dm).unsqueeze(0)
                loss = loss + 0.025 * (
                    torch.mean((torch.bmm(R_p.transpose(1, 2), R_p) - eye) ** 2)
                    + torch.mean((torch.bmm(S_p.transpose(1, 2), S_p) - eye) ** 2)
                )
            loss.backward()
            opt_m.step()
        with torch.no_grad():
            p_m_tr = (torch.einsum("nij,kij->nk", torch.bmm(R_p[a_t[tr_t]], S_p[b_t[tr_t]]), M_p) + bm_p).numpy().astype(np.float64)
            p_m_te = (torch.einsum("nij,kij->nk", torch.bmm(R_p[a_t[te_t]], S_p[b_t[te_t]]), M_p) + bm_p).numpy().astype(np.float64)
        mse_m = float(np.mean((p_m_tr - Y_tr) ** 2))
        sc_m = (n_a + n_b + r) * 9 + r + n_classes * r + n_classes
        cands.append(("nonabelian_mat3x3", mse_m, p_m_te, sc_m))

    def score_arm(Y_hat_te, n_sc, name):
        Lc_hat = Y_hat_te @ Q.T
        y_te = np.array([y_true[i] for i in te_idx], dtype=np.int64)
        acc = float((np.argmax(Lc_hat + mu_tr, axis=-1) == y_te).mean())
        dm = float(np.sum((Lc_hat - Lc_te) ** 2) / (np.sum(Lc_te ** 2) + 1e-18))
        cos = float(np.dot(Lc_hat.ravel(), Lc_te.ravel()) / (np.linalg.norm(Lc_hat) * np.linalg.norm(Lc_te) + 1e-18))
        return {
            "family": name, "scalars": int(n_sc), "unseen_acc": round(acc, 4),
            "unseen_hits": f"{int(round(acc * len(te_idx)))}/{len(te_idx)}",
            "dark_matter_pct": round(100.0 * dm, 3), "logit_cos": round(cos, 5),
        }

    best = cands[0]
    for c in cands[1:]:
        if c[1] < 0.80 * best[1]:
            best = c
    out = score_arm(best[2], best[3], best[0])
    out["all_arms"] = {c[0]: score_arm(c[2], c[3], c[0]) for c in cands}
    return out


# =============================================================================
# FULL NYQUIST-AWARE FOURIER TORUS OPERATOR (6D for Z_7, 6D & FULL 11D for Z_12!)
# =============================================================================
def fit_nyquist_fourier_torus(
    H_train, labels_train: List[int], period: int, n_harmonics: int, include_nyquist: bool = False
) -> Tuple[Any, Any, Any, int, bool, float]:
    """Fit exact oriented Fourier torus basis U (D x M) and gauge matrix C_U (M x M).
    When period is even (e.g. P=12) and include_nyquist=True with n_harmonics=5:
      M = 2*5 + 1 = 11 dims covering 100% of centered Z_12 (incl. k=6 Nyquist parity (-1)^c)!
    """
    import numpy as np

    max_pairs = (period - 1) // 2
    K = min(n_harmonics, max_pairs)
    use_nyq = bool(include_nyquist and (period % 2 == 0))

    H = H_train.astype(np.float64)
    y = np.array(labels_train, dtype=np.int64)
    centroids = np.stack([H[y == c].mean(axis=0) for c in range(period)], axis=0)
    mu = centroids.mean(axis=0)
    Cc = centroids - mu[None, :]
    tot_var = float(np.sum(Cc ** 2)) + 1e-18

    ang = np.array([2.0 * math.pi * c / period for c in range(period)])
    cols = []
    for k in range(1, K + 1):
        cols.append(np.cos(k * ang))
        cols.append(np.sin(k * ang))
    if use_nyq:
        cols.append(np.cos((period // 2) * ang))  # exact (-1)^c Nyquist parity mode!
    B = np.stack(cols, axis=1)  # (P, M)
    M = B.shape[1]
    coef, _, _, _ = np.linalg.lstsq(B, Cc, rcond=None)  # (M, D)
    r2 = float(np.sum((B @ coef) ** 2) / tot_var)

    Q_u, _ = np.linalg.qr(coef.T, mode="reduced")
    U = Q_u[:, :M]
    C_U = coef @ U
    uu, ss, vvt = np.linalg.svd(C_U, full_matrices=False)
    ss_safe = np.maximum(ss, 0.10 * float(ss[0] + 1e-12))
    C_U_reg = (uu * ss_safe[None, :]) @ vvt
    return mu, U, C_U_reg, K, use_nyq, round(r2, 4)


def make_nyquist_torus_operator_torch(C_U_np, K: int, use_nyq: bool, period: int, step_shift: int, device):
    import numpy as np
    import torch

    M = C_U_np.shape[0]
    base_deg = step_shift * (360.0 / period)
    R_T = np.zeros((M, M), dtype=np.float64)
    for k in range(1, K + 1):
        rad = math.radians(k * base_deg)
        c, s = math.cos(rad), math.sin(rad)
        i = 2 * (k - 1)
        R_T[i, i] = c
        R_T[i, i + 1] = s
        R_T[i + 1, i] = -s
        R_T[i + 1, i + 1] = c
    if use_nyq:
        # (-1)^(c + shift) = (-1)^shift * (-1)^c
        R_T[M - 1, M - 1] = -1.0 if (step_shift % 2 != 0) else 1.0
    S_U = np.linalg.solve(C_U_np, R_T @ C_U_np)
    return torch.tensor(S_U, dtype=torch.float32, device=device)


def apply_torus_op_torch(h, mu_t, U_t, S_U_t):
    import torch

    orig_dtype = h.dtype
    hf = h.to(torch.float32)
    coords = (hf - mu_t.unsqueeze(0)) @ U_t
    delta = ((coords @ S_U_t) - coords) @ U_t.T
    return (hf + delta).to(orig_dtype)


# =============================================================================
# GPU-ACCELERATED BATCHED SYLVESTER X-RAY OF ALL 40 HEADS IN ONE LAYER (< 0.08s/layer!)
# =============================================================================
def xray_layer_heads_gpu(W_v_all_t, W_o_all_t, n_heads: int, n_kv: int, layer_idx: int) -> List[Dict[str, Any]]:
    """Fast GPU-QR + exact Sylvester X-ray for all n_heads in a single transformer layer.
    W_v_all_t: (n_kv, d_head, d_model) float32 on GPU/CPU
    W_o_all_t: (d_model, n_heads, d_head) float32 on GPU/CPU
    """
    import numpy as np
    import torch

    gqa = n_heads // n_kv
    dh = W_v_all_t.shape[1]
    # Heavy (D x dh) thin QR + bmm runs on A100 GPU (~0.02s/layer)!
    _, R_v = torch.linalg.qr(W_v_all_t.transpose(1, 2), mode="reduced")  # (n_kv, dh, dh)
    Wo_bat = W_o_all_t.permute(1, 0, 2).contiguous()                      # (n_heads, D, dh)
    _, R_o = torch.linalg.qr(Wo_bat, mode="reduced")                      # (n_heads, dh, dh)

    kv_idx = torch.arange(n_heads, device=W_v_all_t.device) // gqa
    Rv_exp = R_v[kv_idx]                                                  # (n_heads, dh, dh)
    svs_np = torch.linalg.svdvals(torch.bmm(R_o, Rv_exp.transpose(1, 2))).cpu().numpy()

    # Exact eigenvalues of compact (n_heads, 128, 128) M_OV = W_v @ W_o (2.6 MB -> 0.03s on CPU, 100% cuSOLVER-safe!)
    Wv_exp = W_v_all_t[kv_idx]
    M_ov_cpu = torch.bmm(Wv_exp, Wo_bat).cpu()
    eigs_np = torch.linalg.eigvals(M_ov_cpu).numpy()

    out = []
    for h in range(n_heads):
        sv = svs_np[h].astype(np.float64)
        e = sv ** 2
        tot = float(e.sum()) + 1e-18
        p = e / tot
        eff_rank = float(math.exp(-float(np.sum(p * np.log(p + 1e-18)))))
        r90 = int(np.searchsorted(np.cumsum(e) / tot, 0.90) + 1)
        cliff = float(max(sv[k] / (sv[k + 1] + 1e-12) for k in range(min(10, dh - 1))))

        ev = eigs_np[h]
        ev = ev[np.argsort(np.abs(ev))[::-1]]
        top8 = ev[:8]
        rot_frac = float(np.sum(np.abs(top8.imag) ** 2) / (np.sum(np.abs(top8) ** 2) + 1e-18))
        copy_sc = float(np.sum(top8.real) / (np.sum(np.abs(top8)) + 1e-18))
        dom_deg = float(math.degrees(math.atan2(float(ev[0].imag), float(ev[0].real))))
        out.append({
            "head": f"L{layer_idx}.H{h}",
            "layer": layer_idx,
            "head_idx": h,
            "kv_group": h // gqa,
            "r90_of_128": r90,
            "eff_rank": round(eff_rank, 2),
            "top_sv_cliff": round(cliff, 3),
            "dom_eig_angle_deg": round(dom_deg, 1),
            "rotational_energy_frac": round(rot_frac, 4),
            "copy_vs_anticopy_score": round(copy_sc, 4),
        })
    return out


# =============================================================================
# REMOTE A100-80GB RUNG 3 EXECUTION
# =============================================================================
def _remote_run_rung3_32b(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    print(f"[RUNG 3 FRONTIER 32.8B] Hardware: {gpu_name} ({total_vram_gb} GB) | Loading {model_id}...", flush=True)

    # Try local cache first; if not cached yet, download cleanly to Modal Volume `/cache/hf_home`!
    cache_hit = True
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    except Exception:
        cache_hit = False
        print(f"[RUNG 3] First-time download of {model_id} into persistent Modal Volume /cache/hf_home (~2 min)...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")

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
    is_r1_think = ("R1" in model_id or "DeepSeek-R1" in model_id)
    print(
        f"[RUNG 3] Loaded in {time.perf_counter()-t0:.1f}s (cache_hit={cache_hit}) | "
        f"params={n_params:,} | {n_layers}L x {n_heads}Q/{n_kv}KV (GQA {gqa}:1) | d={d_model} | r1_mode={is_r1_think}",
        flush=True,
    )

    def sha256_streaming_params() -> str:
        """Exact full-parameter SHA-256 across all 32.76B params in low-RAM streaming chunks."""
        h = hashlib.sha256()
        with torch.no_grad():
            for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
                h.update(name.encode("utf-8"))
                h.update(p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    t_sha = time.perf_counter()
    sha_before = sha256_streaming_params()
    print(f"[DELSHA] Frozen SHA-256 ({n_params:,} params) = {sha_before[:24]}... ({time.perf_counter()-t_sha:.1f}s)", flush=True)

    def chat_wrap(system_msg: str, user_msg: str) -> str:
        msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # DeepSeek-R1-Distill ends with <think>\n and trains with </think>\n\n before the answer token!
        if is_r1_think and "<think>" in s and "</think>" not in s:
            s = s + "</think>\n\n"
        return s

    def resolve_alphabet(labels: List[str], name: str) -> List[int]:
        ids = [int(tok.encode(lab, add_special_tokens=False)[0]) for lab in labels]
        _require(len(set(ids)) == len(ids), f"{name}: duplicate first token IDs")
        return ids

    # -------------------------------------------------------------------------
    # Build EXACT SAME 12 Crystal Families (100% Apples-to-Apples vs. 7.62B!)
    # -------------------------------------------------------------------------
    def build_12_families() -> List[Dict[str, Any]]:
        fams = []
        sys_int = "Reply with ONLY the single integer and nothing else."

        # C01 Python Swap S_2 (64)
        a, b, y, p = [], [], [], []
        for x in range(1, 9):
            for z in range(1, 9):
                a.append(x - 1); b.append(z - 1); y.append(z - 1)
                p.append(chat_wrap(sys_int, f"a = {x}\nb = {z}\na, b = b, a\nprint(a)"))
        fams.append({"id": "C01_Python_Swap_S2", "cat": "State/Register", "labels": [str(i) for i in range(1, 9)], "prompts": p, "a": a, "b": b, "y": y, "n_a": 8, "n_b": 8, "mode": "general", "period": None, "nonab": False})

        # C02 Math Mod 7 Z_7 (49)
        a, b, y, p = [], [], [], []
        for x in range(7):
            for z in range(7):
                a.append(x); b.append(z); y.append((x + z) % 7)
                p.append(chat_wrap(sys_int, f"Compute ({x} + {z}) mod 7."))
        fams.append({"id": "C02_Math_Mod7_Z7", "cat": "Abelian Group", "labels": [str(i) for i in range(7)], "prompts": p, "a": a, "b": b, "y": y, "n_a": 7, "n_b": 7, "mode": "so2", "period": 7, "nonab": False})

        # C03 Calendar Days Z_7 (49)
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        sys_day = "Reply with ONLY the single day of the week (Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, or Sunday) and nothing else."
        a, b, y, p = [], [], [], []
        for x in range(7):
            for z in range(7):
                a.append(x); b.append(z); y.append((x + z) % 7)
                p.append(chat_wrap(sys_day, f"Today is {days[x]}. What day of the week is {z} days later?"))
        fams.append({"id": "C03_Calendar_Days_Z7", "cat": "Natural Cycle", "labels": days, "prompts": p, "a": a, "b": b, "y": y, "n_a": 7, "n_b": 7, "mode": "so2", "period": 7, "nonab": False})

        # C04 Months Clock Z_12 (72)
        months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
        sys_mon = "Reply with ONLY the single month name (e.g. January, February, ..., December) and nothing else."
        a, b, y, p = [], [], [], []
        for x in range(12):
            for z in range(1, 7):
                a.append(x); b.append(z - 1); y.append((x + z) % 12)
                p.append(chat_wrap(sys_mon, f"The current month is {months[x]}. What month is {z} months later?"))
        fams.append({"id": "C04_Months_Clock_Z12", "cat": "Natural Cycle", "labels": months, "prompts": p, "a": a, "b": b, "y": y, "n_a": 12, "n_b": 6, "mode": "so2", "period": 12, "nonab": False})

        # C05 Metric |a - b| (64)
        a, b, y, p = [], [], [], []
        for x in range(1, 9):
            for z in range(1, 9):
                a.append(x - 1); b.append(z - 1); y.append(abs(x - z))
                p.append(chat_wrap(sys_int, f"Compute the absolute difference |{x} - {z}|."))
        fams.append({"id": "C05_Metric_AbsDiff", "cat": "Arithmetic/Metric", "labels": [str(i) for i in range(8)], "prompts": p, "a": a, "b": b, "y": y, "n_a": 8, "n_b": 8, "mode": "general", "period": None, "nonab": False})

        # C06 Bitwise XOR Z_2^3 (64)
        a, b, y, p = [], [], [], []
        for x in range(8):
            for z in range(8):
                a.append(x); b.append(z); y.append(x ^ z)
                p.append(chat_wrap(sys_int, f"Compute the bitwise XOR: {x} ^ {z}."))
        fams.append({"id": "C06_Bitwise_XOR_Z2_3", "cat": "Boolean Cube", "labels": [str(i) for i in range(8)], "prompts": p, "a": a, "b": b, "y": y, "n_a": 8, "n_b": 8, "mode": "general", "period": None, "nonab": False})

        # C07 Non-Abelian Compass D_4 (64)
        dirs = ["North", "East", "South", "West"]
        sys_dir = "Reply with ONLY one word: North, East, South, or West."
        def d4_step(di, op):
            if op == 0: return di
            if op == 1: return (di + 1) % 4
            if op == 2: return (di - 1) % 4
            return {0: 0, 1: 3, 2: 2, 3: 1}[di]
        ops = [
            "stay facing the same way",
            "turn 90 degrees right",
            "turn 90 degrees left",
            "flip East and West (if East become West, if West become East, if North or South stay unchanged)",
        ]
        a, b, y, p = [], [], [], []
        for d0 in range(4):
            for o1 in range(4):
                for o2 in range(4):
                    a.append(d0); b.append(o1 * 4 + o2); y.append(d4_step(d4_step(d0, o1), o2))
                    p.append(chat_wrap(sys_dir, f"You start facing {dirs[d0]}. Step 1: {ops[o1]}. Step 2: {ops[o2]}. Which direction are you facing now?"))
        fams.append({"id": "C07_Compass_Rotate_D4", "cat": "Non-Abelian Spatial", "labels": dirs, "prompts": p, "a": a, "b": b, "y": y, "n_a": 4, "n_b": 16, "mode": "general", "period": 4, "nonab": True})

        # C08 Non-Abelian Cup-Shuffle S_3 (36)
        perms_s3 = list(itertools.permutations(["A", "B", "C"]))
        s3_ops = [
            ("do nothing", lambda t: t),
            ("swap positions 1 and 2", lambda t: (t[1], t[0], t[2])),
            ("swap positions 2 and 3", lambda t: (t[0], t[2], t[1])),
            ("swap positions 1 and 3", lambda t: (t[2], t[1], t[0])),
            ("shift left so position 2 moves to 1, 3 moves to 2, and 1 moves to 3", lambda t: (t[1], t[2], t[0])),
            ("shift right so position 3 moves to 1, 1 moves to 2, and 2 moves to 3", lambda t: (t[2], t[0], t[1])),
        ]
        sys_cup = "Reply with ONLY a single uppercase letter: A, B, or C."
        a, b, y, p = [], [], [], []
        for pi, st in enumerate(perms_s3):
            for oi, (desc, fn) in enumerate(s3_ops):
                a.append(pi); b.append(oi); y.append(["A", "B", "C"].index(fn(st)[0]))
                p.append(chat_wrap(sys_cup, f"Positions [1, 2, 3] hold [{st[0]}, {st[1]}, {st[2]}]. Now {desc}. What single letter is in position 1?"))
        fams.append({"id": "C08_Cup_Shuffle_S3", "cat": "Non-Abelian Group", "labels": ["A", "B", "C"], "prompts": p, "a": a, "b": b, "y": y, "n_a": 6, "n_b": 6, "mode": "general", "period": None, "nonab": True})

        # C09 Order Poset (<, =, >) (64)
        sys_cmp = "Reply with ONLY one symbol: <, =, or >."
        a, b, y, p = [], [], [], []
        for x in range(1, 9):
            for z in range(1, 9):
                a.append(x - 1); b.append(z - 1); y.append(0 if x < z else (1 if x == z else 2))
                p.append(chat_wrap(sys_cmp, f"Fill the blank with <, =, or >: {x} _ {z}"))
        fams.append({"id": "C09_Order_Compare_Poset", "cat": "Order/Poset", "labels": ["<", "=", ">"], "prompts": p, "a": a, "b": b, "y": y, "n_a": 8, "n_b": 8, "mode": "general", "period": None, "nonab": False})

        # C10 Multi-Negation Z_2 (48)
        antonyms = [("hot","cold"),("big","small"),("fast","slow"),("light","dark"),("high","low"),("old","young"),("rich","poor"),("open","closed"),("loud","quiet"),("hard","soft"),("wet","dry"),("full","empty")]
        sys_pol = "Reply with ONLY one word: Positive or Negative."
        negs = ["is directly", "is NOT", "is NOT NOT (double negation of)", "is NOT NOT NOT (triple negation of)"]
        a, b, y, p = [], [], [], []
        for ai, (w0, w1) in enumerate(antonyms):
            for bi in range(4):
                a.append(ai); b.append(bi); y.append(bi % 2)
                p.append(chat_wrap(sys_pol, f"Call '{w0}' Positive and '{w1}' Negative. If something {negs[bi]} {w0}, is it Positive or Negative?"))
        fams.append({"id": "C10_Polarity_Negation_Z2", "cat": "Linguistic Logic", "labels": ["Positive", "Negative"], "prompts": p, "a": a, "b": b, "y": y, "n_a": 12, "n_b": 4, "mode": "general", "period": None, "nonab": False})

        # C11 Grammar Aux Z_2xZ_2 (64)
        nouns = [("The book","The books"),("The key","The keys"),("The river","The rivers"),("The star","The stars"),("The bridge","The bridges"),("The ship","The ships"),("The tree","The trees"),("The tower","The towers")]
        subjs = [s for s, _ in nouns] + [pl for _, pl in nouns]
        frames = [("Right now,", 0), ("Today,", 0), ("Yesterday,", 1), ("Last year,", 1)]
        sys_gram = "Reply with ONLY the single missing English word (is, are, was, or were) and nothing else."
        a, b, y, p = [], [], [], []
        for si, subj in enumerate(subjs):
            is_pl = 1 if si >= 8 else 0
            for fi, (tp, is_past) in enumerate(frames):
                a.append(si); b.append(fi); y.append(is_past * 2 + is_pl)
                p.append(chat_wrap(sys_gram, f"Fill in the blank with is, are, was, or were: {tp} {subj.lower()} ___ very quiet."))
        fams.append({"id": "C11_Grammar_Aux_Z2xZ2", "cat": "Syntax Lattice", "labels": ["is", "are", "was", "were"], "prompts": p, "a": a, "b": b, "y": y, "n_a": 16, "n_b": 4, "mode": "general", "period": None, "nonab": False})

        # C12 Memorized Capitals Control (32)
        raw_caps = [
            ("France","Paris"),("Japan","Tokyo"),("Egypt","Cairo"),("United Kingdom","London"),
            ("Italy","Rome"),("Spain","Madrid"),("Germany","Berlin"),("Greece","Athens"),
            ("Russia","Moscow"),("China","Beijing"),("Australia","Canberra"),("Canada","Ottawa"),
            ("South Korea","Seoul"),("Switzerland","Bern"),("Peru","Lima"),("Chile","Santiago"),
            ("Norway","Oslo"),("Sweden","Stockholm"),("Finland","Helsinki"),("Poland","Warsaw"),
            ("Austria","Vienna"),("Portugal","Lisbon"),("Ireland","Dublin"),("Turkey","Ankara"),
            ("Thailand","Bangkok"),("Vietnam","Hanoi"),("Kenya","Nairobi"),("Netherlands","Amsterdam"),
            ("Hungary","Budapest"),("Czechia","Prague"),("Denmark","Copenhagen"),("New Zealand","Wellington"),
            ("Indonesia","Jakarta"),("Philippines","Manila"),("Cuba","Havana"),("Iran","Tehran"),
        ]
        caps, seen = [], set()
        for ctry, cap in raw_caps:
            tids = tok.encode(cap, add_special_tokens=False)
            if tids and tids[0] not in seen:
                seen.add(tids[0]); caps.append((ctry, cap))
            if len(caps) == 32:
                break
        sys_cap = "Reply with ONLY the capital city name and nothing else."
        fams.append({"id": "C12_Factual_Lookup_Ctrl", "cat": "Memorized Control", "labels": [c for _, c in caps], "prompts": [chat_wrap(sys_cap, f"What is the capital city of {ct}?") for ct, _ in caps], "a": list(range(32)), "b": [0]*32, "y": list(range(32)), "n_a": 32, "n_b": 1, "mode": "control", "period": None, "nonab": False})
        return fams

    families = build_12_families()
    for fam in families:
        fam["label_ids"] = resolve_alphabet(fam["labels"], fam["id"])

    # Proportional comparison layers for 64L (matching 7.6B's L14/L18/L20/L24 -> ~50%, 64%, 72%, 86% depth!)
    key_depths = [int(round(f * (n_layers - 1))) for f in (0.50, 0.64, 0.72, 0.86)]
    mid_atlas_layer = key_depths[2]  # ~L45 on 64L (matching L20 on 28L!)
    print(f"\n================ ENGINE 1: 12-FAMILY CRYSTAL ATLAS ON {n_layers}L x {d_model}D (mid=L{mid_atlas_layer}) ================", flush=True)

    cached_H: Dict[int, Dict[str, Any]] = {l: {} for l in range(n_layers)}
    atlas_out = []

    for fam in families:
        tf = time.perf_counter()
        prompts, label_ids, y_true = fam["prompts"], fam["label_ids"], fam["y"]
        N = len(prompts)
        l_chunks = []
        h_chunks = {l: [] for l in range(n_layers)}
        bs = 16  # Super safe VRAM headroom (~69 GB < 80 GB)
        with torch.no_grad():
            for st in range(0, N, bs):
                enc = tok(prompts[st : st + bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                lp = enc["attention_mask"].sum(dim=1) - 1
                out = model(**enc, output_hidden_states=True)
                B = enc["input_ids"].shape[0]
                ar = torch.arange(B, device="cuda")
                l_chunks.append(out.logits[ar, lp, :][:, label_ids].to(torch.float32).cpu().numpy())
                for l in range(n_layers):
                    h_chunks[l].append(out.hidden_states[l + 1][ar, lp, :].to(torch.float32).cpu().numpy())
                del out, enc

        logits_np = np.concatenate(l_chunks, axis=0)
        neural_acc = float((np.argmax(logits_np, axis=-1) == np.array(y_true)).mean())

        profile = []
        best_l, best_d90 = 0, 9999
        for l in range(n_layers):
            H_l = np.concatenate(h_chunks[l], axis=0)
            if l in key_depths or fam["id"] in ("C02_Math_Mod7_Z7", "C03_Calendar_Days_Z7"):
                cached_H[l][fam["id"]] = H_l
            st_l = svd_dim_stats(H_l)
            profile.append({"l": l, "d90": st_l["d90"], "d95": st_l["d95"], "cliff": st_l["cliff_ratio"]})
            if int(0.20 * n_layers) <= l <= int(0.92 * n_layers) and st_l["d90"] < best_d90:
                best_d90, best_l = st_l["d90"], l

        # Fit blind zero-weight symbolic crystal
        c_fit = None
        if fam["mode"] == "so2":
            c_fit = fit_blind_so2_fourier_crystal(fam["a"], fam["b"], y_true, logits_np, fam["n_a"], fam["n_b"], len(label_ids), n_harmonics=3, seed=42, n_restarts=8)
            c_fit["comp_mx"] = round(n_params / c_fit["scalars"] / 1e6, 1)
        elif fam["mode"] == "general":
            c_fit = fit_blind_general_crystal(fam["a"], fam["b"], y_true, logits_np, fam["n_a"], fam["n_b"], len(label_ids), seed=42, try_nonabelian=fam["nonab"])
            c_fit["comp_mx"] = round(n_params / c_fit["scalars"] / 1e6, 1)

        rings = None
        if fam["period"] is not None:
            rings = {f"L{ll}": cyclic_fourier_ring_r2(cached_H[ll][fam["id"]], y_true, fam["period"]) for ll in key_depths}

        mid_st = svd_dim_stats(cached_H[mid_atlas_layer][fam["id"]])
        rec = {
            "id": fam["id"], "cat": fam["cat"], "acc": round(neural_acc, 4),
            "peak_l": best_l, "peak_d90": best_d90,
            "mid_layer": mid_atlas_layer, "mid_d90": mid_st["d90"], "mid_d95": mid_st["d95"], "mid_cliff": mid_st["cliff_ratio"],
            "crystal": c_fit, "rings": rings, "layer_profile": profile, "elapsed": round(time.perf_counter() - tf, 2),
        }
        atlas_out.append(rec)

        c_str = (
            f"{c_fit['family']}({c_fit['scalars']} sc, {c_fit['comp_mx']}M×): unseen={c_fit['unseen_hits']} ({c_fit['unseen_acc']*100:5.1f}%) DM={c_fit['dark_matter_pct']:5.1f}% cos={c_fit['logit_cos']:+.3f}"
            + (f" step={c_fit['step_deg']:+.1f}°(coh {c_fit['polygon_coherence']:.3f})" if "step_deg" in c_fit else "")
            if c_fit else "CONTROL (memorized dict)"
        )
        r_str = f" | ring(L{mid_atlas_layer})={rings[f'L{mid_atlas_layer}']['ring_r2']:.3f}" if rings else ""
        print(f"  [{fam['id']:24s}] acc={neural_acc*100:5.1f}% | L{mid_atlas_layer}={mid_st['d90']:2d}/{d_model} (peak L{best_l:02d}={best_d90:2d}D) | {c_str}{r_str}", flush=True)

    # -------------------------------------------------------------------------
    # ENGINE 2: 12x12 COGNITIVE CONTINENTS + 64-LAYER MATH<->CALENDAR Z_7 ISO
    # -------------------------------------------------------------------------
    print(f"\n================ ENGINE 2: 12x12 CONTINENTS (L{mid_atlas_layer}) & {n_layers}L Z_7 ISOMORPHISM ================", flush=True)
    fids = [f["id"] for f in families]
    g_mat = {fi: {fj: round(grassmann_overlap(cached_H[mid_atlas_layer][fi], cached_H[mid_atlas_layer][fj], k=8), 4) for fj in fids} for fi in fids}
    off = sorted([(g_mat[fids[i]][fids[j]], fids[i], fids[j]) for i in range(len(fids)) for j in range(i + 1, len(fids))], reverse=True)
    print("  Top-6 Cognitive Continent Overlaps:", flush=True)
    for ov, a_id, b_id in off[:6]:
        print(f"    {ov:.4f} : {a_id} <--> {b_id}", flush=True)
    print("  Most Orthogonal Pairs:", flush=True)
    for ov, a_id, b_id in off[-4:]:
        print(f"    {ov:.4f} : {a_id} <--> {b_id}", flush=True)

    y_z7 = families[1]["y"]
    z7_curve = []
    for l in range(n_layers):
        Hm, Hc = cached_H[l]["C02_Math_Mod7_Z7"], cached_H[l]["C03_Calendar_Days_Z7"]
        m2c = cross_domain_zero_shot_transfer(Hm, y_z7, Hc, y_z7, 7)
        c2m = cross_domain_zero_shot_transfer(Hc, y_z7, Hm, y_z7, 7)
        z7_curve.append({
            "l": l, "cka": round(linear_cka(Hm, Hc), 4),
            "g6": round(grassmann_overlap(Hm, Hc, k=6), 4),
            "gram": m2c["centroid_gram_isomorphism_cos"],
            "m2c": m2c["direct_zero_shot_acc"], "c2m": c2m["direct_zero_shot_acc"],
        })
    best_gram = max(z7_curve, key=lambda x: x["gram"])
    best_m2c = max(z7_curve, key=lambda x: x["m2c"])
    best_c2m = max(z7_curve, key=lambda x: x["c2m"])
    print(f"  [Z_7 ISOMORPHISM {n_layers}L] Peak GramCos={best_gram['gram']:.4f} (L{best_gram['l']}) | Best 0-Shot M->C={best_m2c['m2c']*100:.1f}% (L{best_m2c['l']}), C->M={best_c2m['c2m']*100:.1f}% (L{best_c2m['l']}) [chance=14.3%]", flush=True)

    # Free cached H before X-ray & Clock-Gear phase
    cached_H.clear()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # ENGINE 3: GPU-ACCELERATED BLIND W_OV X-RAY OF ALL 2,560 HEADS (< 5s!)
    # -------------------------------------------------------------------------
    tx = time.perf_counter()
    print(f"\n================ ENGINE 3: GPU BLIND WEIGHT X-RAY OF ALL {n_layers * n_heads:,} HEADS (0 PROMPTS) ================", flush=True)
    xray_all = []
    with torch.no_grad():
        for l in range(n_layers):
            attn = model.model.layers[l].self_attn
            Wv = attn.v_proj.weight.detach().to(torch.float32).view(n_kv, d_head, d_model)
            Wo = attn.o_proj.weight.detach().to(torch.float32).view(d_model, n_heads, d_head)
            xray_all.extend(xray_layer_heads_gpu(Wv, Wo, n_heads, n_kv, l))
            del Wv, Wo

    by_low = sorted(xray_all, key=lambda d: d["eff_rank"])[:12]
    by_cliff = sorted(xray_all, key=lambda d: d["top_sv_cliff"], reverse=True)[:12]
    by_rot = sorted(xray_all, key=lambda d: d["rotational_energy_frac"], reverse=True)[:12]
    by_copy = sorted(xray_all, key=lambda d: d["copy_vs_anticopy_score"], reverse=True)[:12]
    by_anti = sorted(xray_all, key=lambda d: d["copy_vs_anticopy_score"])[:12]
    l_eff = [round(float(np.mean([d["eff_rank"] for d in xray_all if d["layer"] == l])), 2) for l in range(n_layers)]
    l_rot = [round(float(np.mean([d["rotational_energy_frac"] for d in xray_all if d["layer"] == l])), 4) for l in range(n_layers)]
    copy_layers = [d["layer"] for d in by_copy[:10]]
    anti_layers = [d["layer"] for d in by_anti[:10]]
    print(f"  [GPU X-RAY DONE in {time.perf_counter()-tx:.2f}s] {len(xray_all):,} heads scanned! Hourglass: L0={l_eff[0]} -> Mid(L{n_layers//2})={l_eff[n_layers//2]} -> L{n_layers-1}={l_eff[-1]}", flush=True)
    print(f"  Sharpest Low-Rank Heads : {[(d['head'], d['eff_rank']) for d in by_low[:6]]}", flush=True)
    print(f"  Purest Rotational Heads : {[(d['head'], d['rotational_energy_frac'], d['dom_eig_angle_deg']) for d in by_rot[:6]]}", flush=True)
    print(f"  Purest Copy (+1) Layers : mean L={np.mean(copy_layers):.1f} | {[(d['head'], d['copy_vs_anticopy_score']) for d in by_copy[:6]]}", flush=True)
    print(f"  Purest Anti-Copy (-1)   : mean L={np.mean(anti_layers):.1f} | {[(d['head'], d['copy_vs_anticopy_score']) for d in by_anti[:6]]}", flush=True)

    # -------------------------------------------------------------------------
    # ENGINE 4: JUBILEE SAVANT 6D & FULL 11D NYQUIST CLOCK-GEAR TURNING ON 32.8B!
    # -------------------------------------------------------------------------
    print(f"\n================ ENGINE 4: JUBILEE SAVANT 6D & FULL 11D NYQUIST CLOCK-GEAR TURNING ({d_model}D) ================", flush=True)
    def find_ent_pos(full_ids: List[int], pre_str: str, ent_str: str) -> int:
        with_e = tok.encode(pre_str + ent_str, add_special_tokens=False)
        pos = len(with_e) - 1
        _require(0 <= pos < len(full_ids) and full_ids[pos] == with_e[pos], f"Entity token pos mismatch at {pos}")
        return pos

    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    sys_mon = "Reply with ONLY the single month name (e.g. January, February, ..., December) and nothing else."
    sys_day = "Reply with ONLY the single day of the week (Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, or Sunday) and nothing else."

    clock_gear_out: Dict[str, Any] = {}
    cur_pos: List[Any] = [None]

    for tname, labels, sys_m, is_mo in [("Calendar_Z7", days, sys_day, False), ("Months_Z12", months, sys_mon, True)]:
        P = len(labels)
        ids = resolve_alphabet(labels, tname)
        prompts, sy, ty, spos = [], [], [], []
        ks = range(1, 7) if is_mo else range(7)
        for s0 in range(P):
            for k in ks:
                um = f"The current month is {labels[s0]}. What month is {k} months later?" if is_mo else f"Today is {labels[s0]}. What day of the week is {k} days later?"
                upre = "The current month is " if is_mo else "Today is "
                fp = chat_wrap(sys_m, um)
                idx = fp.index(upre + labels[s0])
                pos = find_ent_pos(tok.encode(fp, add_special_tokens=False), fp[: idx + len(upre)], labels[s0])
                prompts.append(fp); sy.append(s0); ty.append((s0 + k) % P); spos.append(pos)
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        lp = enc["attention_mask"].sum(dim=1) - 1
        sp_t = torch.tensor(spos, dtype=torch.long, device="cuda")
        sample_src_tok = tok.decode([int(enc["input_ids"][0, sp_t[0]].item())])
        print(f"  [{tname}] Verified source-entity token pos[0]={int(sp_t[0])} -> {sample_src_tok!r}", flush=True)
        N = len(prompts)
        y_tgt = np.array(ty, dtype=np.int64)
        perm = np.random.default_rng(42).permutation(N)
        tr_idx, te_idx = perm[: int(round(0.75 * N))], perm[int(round(0.75 * N)) :]

        # Pick 3 crisp upstream layers + 2 crisp late downstream layers!
        up_layers = [0, int(round(0.25 * (n_layers - 1))), int(round(0.50 * (n_layers - 1)))]
        dn_layers = [int(round(0.86 * (n_layers - 1))), n_layers - 3]
        cap_layers = sorted(set(up_layers + dn_layers))

        def eval_clock(capture: bool = False):
            l_ch, hs_s, hs_t = [], {l: [] for l in cap_layers}, {l: [] for l in cap_layers}
            with torch.no_grad():
                for st in range(0, N, 16):
                    sl = slice(st, min(N, st + 16))
                    cur_pos[0] = (sp_t[sl], lp[sl])
                    out = model(input_ids=enc["input_ids"][sl], attention_mask=enc["attention_mask"][sl], output_hidden_states=capture)
                    B = out.logits.shape[0]
                    ar = torch.arange(B, device="cuda")
                    l_ch.append(out.logits[ar, lp[sl], :][:, ids].to(torch.float32).cpu().numpy())
                    if capture:
                        for l in cap_layers:
                            hl = out.hidden_states[l + 1]
                            hs_s[l].append(hl[ar, sp_t[sl], :].to(torch.float32).cpu().numpy())
                            hs_t[l].append(hl[ar, lp[sl], :].to(torch.float32).cpu().numpy())
                    del out
            cur_pos[0] = None
            preds = np.argmax(np.concatenate(l_ch, axis=0), axis=-1)
            res = {"preds": preds, "acc": round(float((preds == y_tgt).mean()), 4)}
            if capture:
                res["H_src"] = {l: np.concatenate(hs_s[l], axis=0) for l in cap_layers}
                res["H_tgt"] = {l: np.concatenate(hs_t[l], axis=0) for l in cap_layers}
            return res

        base_c = eval_clock(capture=True)
        print(f"  [{tname}] baseline acc={base_c['acc']*100:.1f}%", flush=True)
        shifts = [1, 2, 3, 6, -1] if is_mo else [1, 2, 3, -1]
        levers_d: Dict[str, Any] = {}

        def run_one_lever(lname: str, site: str, l_idx: int, n_harm: int, inc_nyq: bool, rand_ctrl: bool = False):
            H_m = base_c["H_src"][l_idx] if site == "src" else base_c["H_tgt"][l_idx]
            lab = [sy[i] for i in tr_idx] if site == "src" else [ty[i] for i in tr_idx]
            mu, U, C_U, K_u, use_nyq, r2 = fit_nyquist_fourier_torus(H_m[tr_idx], lab, P, n_harm, include_nyquist=inc_nyq)
            if rand_ctrl:
                U, _ = np.linalg.qr(np.random.default_rng(909 + l_idx + n_harm).normal(size=(d_model, U.shape[1])))
                C_U = np.eye(U.shape[1], dtype=np.float64)
            mu_t = torch.tensor(mu, dtype=torch.float32, device="cuda")
            U_t = torch.tensor(U, dtype=torch.float32, device="cuda")
            pslot = 0 if site == "src" else 1
            rows = []
            for s_step in shifts:
                S_t = make_nyquist_torus_operator_torch(C_U, K_u, use_nyq, P, s_step, device="cuda")
                def make_hk(mt, ut, st, ps):
                    def fn(mod, args, out):
                        pv = cur_pos[0][ps]
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            ar = torch.arange(h.shape[0], device=h.device)
                            h[ar, pv, :] = apply_torus_op_torch(h[ar, pv, :], mt, ut, st)
                            return (h,) + out[1:]
                        h = out.clone()
                        ar = torch.arange(h.shape[0], device=h.device)
                        h[ar, pv, :] = apply_torus_op_torch(h[ar, pv, :], mt, ut, st)
                        return h
                    return fn
                hk = model.model.layers[l_idx].register_forward_hook(make_hk(mu_t, U_t, S_t, pslot))
                ev = eval_clock(capture=False)
                hk.remove()
                pr = ev["preds"]
                exp = (y_tgt + s_step) % P
                ha, hu = float((pr == exp).mean()), float((pr[te_idx] == exp[te_idx]).mean())
                rows.append({"shift": s_step, "all": round(ha, 4), "unseen": round(hu, 4)})
            ma = round(float(np.mean([r["all"] for r in rows])), 4)
            mu_s = round(float(np.mean([r["unseen"] for r in rows])), 4)
            levers_d[lname] = {
                "dims": int(U.shape[1]), "pct_d": round(100.0 * U.shape[1] / d_model, 3),
                "r2": r2, "rand_ctrl": rand_ctrl, "mean_all": ma, "mean_unseen": mu_s, "shifts": rows,
            }
            sb = " | ".join(f"{r['shift']:+d}:{r['all']*100:4.1f}%(u:{r['unseen']*100:4.1f}%)" for r in rows)
            print(f"    [{lname:26s}] {U.shape[1]:2d}D ({100*U.shape[1]/d_model:.2f}%) R2={r2:.3f} -> mean={ma*100:5.1f}% (u:{mu_s*100:5.1f}%) | {sb}", flush=True)

        if not is_mo:
            # Calendar Z_7: 6D = 100% of harmonics!
            for lu in up_layers:
                run_one_lever(f"UP_SRC_L{lu:02d}_6D", "src", lu, 3, False)
            for ld in dn_layers:
                run_one_lever(f"DN_TGT_L{ld:02d}_6D", "tgt", ld, 3, False)
            run_one_lever("CTRL_RAND6D_UP", "src", up_layers[1], 3, False, rand_ctrl=True)
        else:
            # Months Z_12: Compare 6D (k=1..3) vs FULL 11D NYQUIST (k=1..5 + k=6 parity!)
            for lu in up_layers[:2]:
                run_one_lever(f"UP_SRC_L{lu:02d}_6D", "src", lu, 3, False)
                run_one_lever(f"UP_SRC_L{lu:02d}_11D_NYQ", "src", lu, 5, True)
            run_one_lever(f"DN_TGT_L{dn_layers[-1]:02d}_11D_NYQ", "tgt", dn_layers[-1], 5, True)
            run_one_lever("CTRL_RAND11D_UP", "src", up_layers[0], 5, True, rand_ctrl=True)

        clock_gear_out[tname] = {"baseline_acc": base_c["acc"], "levers": levers_d}

    sha_after = sha256_streaming_params()
    delsha_zero = (sha_before == sha_after)
    _require(delsha_zero, "DelSHA == 0 violated!")
    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"\n[RUNG 3 FRONTIER 32.8B COMPLETE] DelSHA==0: {delsha_zero} | Peak VRAM: {peak_vram} GB | Elapsed: {elapsed}s", flush=True)

    return {
        "engine": "Apollo Ladder Rung 3 — Frontier 32.8B Glasswing Master Suite",
        "model": model_id,
        "params": n_params,
        "arch": {"layers": n_layers, "q_heads": n_heads, "kv_heads": n_kv, "gqa": gqa, "d_model": d_model},
        "gpu": gpu_name,
        "cache_hit": cache_hit,
        "delsha_before": sha_before,
        "delsha_after": sha_after,
        "delsha_zero": delsha_zero,
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": elapsed,
        "engine1_12_family_crystal_atlas": atlas_out,
        "engine2_continents_and_z7_isomorphism": {
            "mid_layer": mid_atlas_layer,
            "grassmann_top8d": g_mat,
            "top10_aligned": [[round(v, 4), a, b] for v, a, b in off[:10]],
            "top6_orthogonal": [[round(v, 4), a, b] for v, a, b in off[-6:]],
            "z7_curve_all_layers": z7_curve,
            "z7_best_gram": best_gram,
            "z7_best_m2c": best_m2c,
            "z7_best_c2m": best_c2m,
        },
        "engine3_blind_weight_xray_all_heads": {
            "total_heads": len(xray_all),
            "layer_mean_eff_rank": l_eff,
            "layer_mean_rot_frac": l_rot,
            "top12_lowest_rank": by_low,
            "top12_sharpest_cliff": by_cliff,
            "top12_most_rotational": by_rot,
            "top12_pure_copy": by_copy,
            "top12_pure_anticopy": by_anti,
        },
        "engine4_6d_and_11d_nyquist_clock_gear": clock_gear_out,
    }


def _run_local_preflight() -> int:
    import numpy as np
    import torch

    rng = np.random.default_rng(2026)
    # 1) Test FULL 11D NYQUIST Z_12 Torus on skewed 11D cloud (incl. k=6 Nyquist parity!) for +1, -1, +6 shifts!
    P = 12
    proj = rng.normal(0, 1, size=(11, 64))
    H_l, y_l = [], []
    for c in range(P):
        ang = 2.0 * math.pi * c / P
        v11 = []
        for k in range(1, 6):
            v11.extend([math.cos(k * ang) / k, math.sin(k * ang) / k])
        v11.append(0.8 * ((-1.0) ** c))  # strong Nyquist parity harmonic k=6!
        v11 = np.array(v11)
        for _ in range(4):
            H_l.append(v11 @ proj + rng.normal(0, 0.005, size=64))
            y_l.append(c)
    H_np = np.stack(H_l, axis=0)
    mu, U, C_U, K_u, use_nyq, r2 = fit_nyquist_fourier_torus(H_np, y_l, 12, n_harmonics=5, include_nyquist=True)
    _require(U.shape[1] == 11 and use_nyq and r2 > 0.999, f"11D Nyquist fit failed: shape={U.shape}, r2={r2}")
    cos_checks = {}
    for shift in (1, -1, 6):
        S_t = make_nyquist_torus_operator_torch(C_U, K_u, use_nyq, 12, shift, device="cpu")
        h_rot = apply_torus_op_torch(
            torch.tensor(H_np, dtype=torch.float32),
            torch.tensor(mu, dtype=torch.float32),
            torch.tensor(U, dtype=torch.float32),
            S_t,
        ).numpy()
        c0_r = h_rot[np.array(y_l) == 0].mean(axis=0) - mu
        ct = H_np[np.array(y_l) == (shift % 12)].mean(axis=0) - mu
        cos_v = float(np.dot(c0_r, ct) / (np.linalg.norm(c0_r) * np.linalg.norm(ct) + 1e-12))
        cos_checks[f"shift_{shift:+d}"] = round(cos_v, 6)
        _require(cos_v > 0.999, f"11D Nyquist shift {shift} failed: cos={cos_v}")

    # 2) Test GPU-style batched xray_layer_heads_gpu on synthetic 90-deg rotation head + pure copy head!
    Wv = torch.zeros((2, 16, 64), dtype=torch.float32)
    Wo = torch.zeros((64, 4, 16), dtype=torch.float32)
    # KV0 (heads 0,1): head 0 = pure 90-deg rotation; head 1 = pure copy (+1)
    Wv[0, 0, 0] = 1.0; Wv[0, 1, 1] = 1.0
    Wo[0, 0, 1] = -1.0; Wo[1, 0, 0] = 1.0
    Wo[0, 1, 0] = 1.0; Wo[1, 1, 1] = 1.0
    # KV1 (heads 2,3): head 2 = pure anti-copy (-1)
    Wv[1, 0, 2] = 1.0; Wo[2, 2, 0] = -1.0; Wo[3, 3, 1] = 1.0; Wv[1, 1, 3] = 1.0
    xr = xray_layer_heads_gpu(Wv, Wo, n_heads=4, n_kv=2, layer_idx=7)
    _require(xr[0]["rotational_energy_frac"] > 0.99 and abs(abs(xr[0]["dom_eig_angle_deg"]) - 90.0) < 1.0, f"X-ray rot failed: {xr[0]}")
    _require(xr[1]["copy_vs_anticopy_score"] > 0.99, f"X-ray copy failed: {xr[1]}")
    _require(xr[2]["copy_vs_anticopy_score"] < -0.99, f"X-ray anticopy failed: {xr[2]}")

    print(json.dumps({
        "preflight": "RUNG3_FRONTIER_32B_ALL_KERNELS_PASS",
        "nyquist_11d_torus_r2": r2,
        "nyquist_11d_shift_cos": cos_checks,
        "batched_xray_rot_head": xr[0],
        "batched_xray_copy_head": xr[1],
        "batched_xray_anticopy_head": xr[2],
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Apollo Ladder Rung 3 — Frontier 32.8B Glasswing Master Suite")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Qwen/Qwen2.5-32B-Instruct or deepseek-ai/DeepSeek-R1-Distill-Qwen-32B")
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--gpu", default="A100-80GB")
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)

    if args.preflight:
        return _run_local_preflight()

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-apollo-rung3-frontier32b")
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
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_rung3_frontier32b_modal.py")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=1800)(_remote_run_rung3_32b)

    print(f"[LAUNCHER] Dispatching Apollo Rung 3 ({args.model}) to Modal {args.gpu} (volume={args.volume})...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    p_out = out_dir / f"rung3_{slug}_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ APOLLO RUNG 3 SAVED ================")
    print(f"Saved: {p_out}")
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
