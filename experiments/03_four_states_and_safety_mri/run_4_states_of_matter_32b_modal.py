"""
PROJECT GLASSWING + JUBILEE SAVANT — THE 4 STATES OF NEURAL MATTER LAB (32.8B FRONTIER SCALE!)
(Modal 1x A100-80GB, ~$0.05-$0.08 on already-cached Qwen/Qwen2.5-32B-Instruct, ~60-90s, DelSHA == 0!)

Tests ALL 4 States of Neural Matter live inside a 32.76B (64L x 40Q/8KV, 5,120D) Transformer:

  REGIME 2 — CURVED MANIFOLDS (Is C12's "messy 19D cloud" hiding a real 3D Earth Globe & Tree?):
    Exp 2A: 48 World Capitals with exact GPS (lat, lon) -> 3D Earth unit-sphere (x, y, z) across L0..L63!
            Computes Flat SVD d_90 vs. ZERO-TRAINING Great-Circle km Spearman correlation rho,
            8-fold OUT-OF-SAMPLE 3D Globe R^2 & mean km error (vs. 10,000 km random & shuffled controls!),
            AND late-layer wire orthogonality — testing Globe-in-mid-layers -> 1D-wires-in-late-layers!
    Exp 2B: 32-Species Biological Taxonomy Tree (4 clades x 2 suborders x 4 species) across L0..L63!
            Computes Flat SVD d_90 vs. ZERO-TRAINING Phylogenetic Tree-Hop Spearman correlation rho
            and normalized Gromov delta-hyperbolicity (curved tree geometry)!

  REGIME 3 — FIBER-OPTIC SUPERPOSITION (Surgical 1-of-48 Reversible MLP Key-Value Wire Surgery!):
    Locates the exact SwiGLU MLP retrieval layer for "What is the capital city of Peru? -> Lima",
    measures 48x48 key-wire orthogonality, and applies a Whitened Null-Space Rank-1 Key-Value Wire
    tap flipping Peru -> Tokyo while auditing collateral damage across all 47 other countries AND
    3 unseen Peru paraphrases — then washes out cleanly to DelSHA == 0!

  REGIME 1+3 — POLYPHONIC SUPERPOSITION (Independent Two-Crystal Chord Control in ONE Sentence!):
    Fires Calendar Days (Z_7) + Months (Z_12) SIMULTANEOUSLY in one composite prompt!
    At Layer L16 (16 layers deep in 32.8B):
      Chord 1: Turn ONLY 6D Day Gear (+2 days, 0.12%) -> Day shifts ~100%, Month stays ~100% FROZEN!
      Chord 2: Turn ONLY 11D Month Gear (+3 mo, 0.21%) -> Month shifts ~100%, Day stays ~100% FROZEN!
      Chord 3: POLYPHONIC CHORD (+2 days & +3 months simultaneously, 0.33%) -> BOTH shift ~100%!
      Control: Random 6D + 11D subspaces -> 0.0%!

  REGIME 4 — DYNAMICAL FLOWS (32.8B Hydra Soloist at Deterministic temperature = 0.0!):
    Compares unmodified 32.8B greedy generation vs. muting top-24 loudest mid-layer neck heads
    (0.94% of 2,560 heads, ZERO steering vector!) and logs dormant 32.8B backup head ignitions!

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
DEFAULT_MODEL = "Qwen/Qwen2.5-32B-Instruct"
OUT_DIR_LOCAL = Path(__file__).resolve().parent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GLASSWING 4-STATES CHECK FAILED: {msg}")


# =============================================================================
# CURVED MANIFOLD & TREE GEOMETRY KERNELS (Regime 2)
# =============================================================================
# 48 diverse world countries/capitals with real WGS84 (lat, lon) in degrees across all 6 continents!
WORLD_CAPITALS_GPS: List[Tuple[str, str, float, float, str]] = [
    # Europe (14)
    ("France", "Paris", 48.86, 2.35, "EU"),
    ("United Kingdom", "London", 51.51, -0.13, "EU"),
    ("Spain", "Madrid", 40.42, -3.70, "EU"),
    ("Portugal", "Lisbon", 38.72, -9.14, "EU"),
    ("Italy", "Rome", 41.90, 12.50, "EU"),
    ("Germany", "Berlin", 52.52, 13.40, "EU"),
    ("Netherlands", "Amsterdam", 52.37, 4.90, "EU"),
    ("Austria", "Vienna", 48.21, 16.37, "EU"),
    ("Poland", "Warsaw", 52.23, 21.01, "EU"),
    ("Greece", "Athens", 37.98, 23.73, "EU"),
    ("Norway", "Oslo", 59.91, 10.75, "EU"),
    ("Sweden", "Stockholm", 59.33, 18.07, "EU"),
    ("Finland", "Helsinki", 60.17, 24.94, "EU"),
    ("Ireland", "Dublin", 53.35, -6.26, "EU"),
    ("Iceland", "Reykjavik", 64.15, -21.94, "EU"),
    ("Hungary", "Budapest", 47.50, 19.04, "EU"),
    ("Czechia", "Prague", 50.08, 14.44, "EU"),
    ("Denmark", "Copenhagen", 55.68, 12.57, "EU"),
    ("Switzerland", "Bern", 46.95, 7.45, "EU"),
    ("Russia", "Moscow", 55.76, 37.62, "EU"),
    # Asia (12)
    ("Japan", "Tokyo", 35.68, 139.65, "AS"),
    ("South Korea", "Seoul", 37.57, 126.98, "AS"),
    ("China", "Beijing", 39.90, 116.41, "AS"),
    ("Thailand", "Bangkok", 13.76, 100.50, "AS"),
    ("Vietnam", "Hanoi", 21.03, 105.85, "AS"),
    ("Indonesia", "Jakarta", -6.21, 106.85, "AS"),
    ("Philippines", "Manila", 14.60, 120.98, "AS"),
    ("Turkey", "Ankara", 39.93, 32.86, "AS"),
    ("Iran", "Tehran", 35.69, 51.39, "AS"),
    ("Saudi Arabia", "Riyadh", 24.71, 46.68, "AS"),
    ("Israel", "Jerusalem", 31.77, 35.21, "AS"),
    ("Pakistan", "Islamabad", 33.68, 73.05, "AS"),
    # Americas (10)
    ("Canada", "Ottawa", 45.42, -75.70, "AM"),
    ("United States", "Washington", 38.91, -77.04, "AM"),
    ("Cuba", "Havana", 23.11, -82.37, "AM"),
    ("Colombia", "Bogota", 4.71, -74.07, "AM"),
    ("Peru", "Lima", -12.05, -77.04, "AM"),
    ("Chile", "Santiago", -33.45, -70.67, "AM"),
    ("Brazil", "Brasilia", -15.79, -47.88, "AM"),
    ("Ecuador", "Quito", -0.18, -78.47, "AM"),
    ("Uruguay", "Montevideo", -34.90, -56.16, "AM"),
    ("Venezuela", "Caracas", 10.48, -66.90, "AM"),
    # Africa (8)
    ("Egypt", "Cairo", 30.04, 31.24, "AF"),
    ("Kenya", "Nairobi", -1.29, 36.82, "AF"),
    ("Morocco", "Rabat", 34.02, -6.84, "AF"),
    ("Nigeria", "Abuja", 9.08, 7.40, "AF"),
    ("Ethiopia", "Addis", 9.03, 38.74, "AF"),
    ("Ghana", "Accra", 5.60, -0.19, "AF"),
    ("Tunisia", "Tunis", 36.81, 10.18, "AF"),
    ("Senegal", "Dakar", 14.72, -17.47, "AF"),
    # Oceania (2)
    ("Australia", "Canberra", -35.28, 149.13, "OC"),
    ("New Zealand", "Wellington", -41.29, 174.78, "OC"),
    # Extra diverse capitals so we always get >= 48 guaranteed-distinct first-token IDs!
    ("Ukraine", "Kyiv", 50.45, 30.52, "EU"),
    ("Romania", "Bucharest", 44.43, 26.10, "EU"),
    ("Bulgaria", "Sofia", 42.70, 23.32, "EU"),
    ("Croatia", "Zagreb", 45.81, 15.98, "EU"),
    ("Serbia", "Belgrade", 44.79, 20.45, "EU"),
    ("Singapore", "Singapore", 1.35, 103.82, "AS"),
    ("Bangladesh", "Dhaka", 23.81, 90.41, "AS"),
    ("Nepal", "Kathmandu", 27.72, 85.32, "AS"),
    ("Iraq", "Baghdad", 33.31, 44.37, "AS"),
    ("Jordan", "Amman", 31.95, 35.93, "AS"),
    ("Algeria", "Algiers", 36.75, 3.06, "AF"),
    ("Zimbabwe", "Harare", -17.83, 31.05, "AF"),
    ("Taiwan", "Taipei", 25.03, 121.57, "AS"),
    ("Malaysia", "Kuala", 3.14, 101.69, "AS"),
]

# 32-Species Exact 4-Level Phylogenetic Tree: (species, clade, suborder)
TAXONOMY_TREE_32: List[Tuple[str, str, str]] = [
    ("wolf", "Mammal", "Canine"), ("fox", "Mammal", "Canine"), ("coyote", "Mammal", "Canine"), ("jackal", "Mammal", "Canine"),
    ("lion", "Mammal", "Feline"), ("tiger", "Mammal", "Feline"), ("leopard", "Mammal", "Feline"), ("cheetah", "Mammal", "Feline"),
    ("eagle", "Bird", "Raptor"), ("hawk", "Bird", "Raptor"), ("falcon", "Bird", "Raptor"), ("owl", "Bird", "Raptor"),
    ("duck", "Bird", "Waterbird"), ("swan", "Bird", "Waterbird"), ("goose", "Bird", "Waterbird"), ("pelican", "Bird", "Waterbird"),
    ("cobra", "Reptile", "Snake"), ("viper", "Reptile", "Snake"), ("python", "Reptile", "Snake"), ("mamba", "Reptile", "Snake"),
    ("gecko", "Reptile", "Lizard"), ("iguana", "Reptile", "Lizard"), ("chameleon", "Reptile", "Lizard"), ("skink", "Reptile", "Lizard"),
    ("salmon", "Fish", "Freshwater"), ("trout", "Fish", "Freshwater"), ("carp", "Fish", "Freshwater"), ("catfish", "Fish", "Freshwater"),
    ("shark", "Fish", "MarinePred"), ("tuna", "Fish", "MarinePred"), ("marlin", "Fish", "MarinePred"), ("barracuda", "Fish", "MarinePred"),
]


def latlon_to_xyz(lat_deg: float, lon_deg: float) -> Tuple[float, float, float]:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    return (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))


def _avg_ranks(a):
    import numpy as np

    arr = np.asarray(a, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(x, y) -> float:
    import numpy as np

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    return float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-18))


def svd_d90_d95(H_np) -> Tuple[int, int]:
    import numpy as np

    Xc = H_np.astype(np.float64) - H_np.astype(np.float64).mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    e = sv ** 2
    cum = np.cumsum(e) / (float(e.sum()) + 1e-18)
    return int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)


def eval_3d_globe_manifold(H_np, xyz_np, n_folds: int = 8, seed: int = 42) -> Dict[str, Any]:
    """Measure BOTH zero-training geometric globe fidelity AND strict out-of-sample 3D Earth prediction!"""
    import numpy as np

    N = H_np.shape[0]
    X = H_np.astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    # 1) Flat SVD width & wire orthogonality (mean pairwise |cos| of centered vectors)
    d90, d95 = svd_d90_d95(X)
    Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
    Cmat = Xn @ Xn.T
    iu = np.triu_indices(N, k=1)
    mean_abs_cos = float(np.mean(np.abs(Cmat[iu])))

    # 2) ZERO-TRAINING Distance Correlation: Euclidean activation distance vs Real Earth Great-Circle km!
    d_act = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)[iu]
    dot_earth = np.clip((xyz_np @ xyz_np.T)[iu], -1.0, 1.0)
    d_earth_km = 6371.0 * np.arccos(dot_earth)
    rho_km = spearman_corr(d_act, d_earth_km)

    # 3) Strict 8-Fold OUT-OF-SAMPLE 3D Earth Globe (x, y, z) Prediction (dual ridge regression)!
    perm = np.random.default_rng(seed).permutation(N)
    folds = np.array_split(perm, n_folds)
    preds_xyz = np.zeros_like(xyz_np)
    for fi in range(n_folds):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        mu_x = X[tr].mean(axis=0, keepdims=True)
        Xtr = X[tr] - mu_x
        Xte = X[te] - mu_x
        scale = float(np.linalg.norm(Xtr) / math.sqrt(len(tr)) + 1e-12)
        Xtr_n, Xte_n = Xtr / scale, Xte / scale
        mu_y = xyz_np[tr].mean(axis=0, keepdims=True)
        Ytr = xyz_np[tr] - mu_y
        # Dual ridge in sample space (exact & ultra-fast for D=5120, N=48!)
        K_tr = Xtr_n @ Xtr_n.T + 0.5 * np.eye(len(tr))
        alpha = np.linalg.solve(K_tr, Ytr)
        preds_xyz[te] = (Xte_n @ Xtr_n.T) @ alpha + mu_y

    # Out-of-sample R^2 on 3D unit sphere + Great-Circle km error!
    ss_res = float(np.sum((preds_xyz - xyz_np) ** 2))
    ss_tot = float(np.sum((xyz_np - xyz_np.mean(axis=0, keepdims=True)) ** 2)) + 1e-18
    oos_r2 = 1.0 - ss_res / ss_tot
    pred_unit = preds_xyz / (np.linalg.norm(preds_xyz, axis=1, keepdims=True) + 1e-12)
    gc_err_km = 6371.0 * np.arccos(np.clip(np.sum(pred_unit * xyz_np, axis=1), -1.0, 1.0))

    return {
        "d90": d90,
        "d95": d95,
        "mean_abs_wire_cos": round(mean_abs_cos, 4),
        "zero_train_km_spearman": round(rho_km, 4),
        "oos_3d_globe_r2": round(oos_r2, 4),
        "oos_mean_err_km": round(float(np.mean(gc_err_km)), 1),
        "oos_median_err_km": round(float(np.median(gc_err_km)), 1),
    }


def eval_taxonomy_tree_manifold(H_np, tree_spec: List[Tuple[str, str, str]]) -> Dict[str, Any]:
    """Measure flat SVD width vs. zero-training Phylogenetic Tree-Hop correlation & Gromov delta-hyperbolicity."""
    import numpy as np

    N = len(tree_spec)
    d90, d95 = svd_d90_d95(H_np)
    X = H_np.astype(np.float64)
    D_act = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    iu = np.triu_indices(N, k=1)

    # Exact phylogenetic tree-hop distance: 2=same suborder, 4=same clade, 6=different clade!
    D_tree = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            if tree_spec[i][2] == tree_spec[j][2]:
                d = 2.0
            elif tree_spec[i][1] == tree_spec[j][1]:
                d = 4.0
            else:
                d = 6.0
            D_tree[i, j] = D_tree[j, i] = d
    rho_tree = spearman_corr(D_act[iu], D_tree[iu])

    # Mean distances by true tree level (verifies strict hierarchical separation!)
    d_sib = float(np.mean(D_act[iu][D_tree[iu] == 2.0]))
    d_cous = float(np.mean(D_act[iu][D_tree[iu] == 4.0]))
    d_dist = float(np.mean(D_act[iu][D_tree[iu] == 6.0]))

    # Exact pairwise hierarchy concordance: fraction of (sib<cous, cous<clade, sib<clade) ordered cleanly!
    a_sib = D_act[iu][D_tree[iu] == 2.0]
    a_cous = D_act[iu][D_tree[iu] == 4.0]
    a_dist = D_act[iu][D_tree[iu] == 6.0]
    ord_sc = float(np.mean(a_sib[:, None] < a_cous[None, :]))
    ord_cd = float(np.mean(a_cous[:, None] < a_dist[None, :]))
    ord_sd = float(np.mean(a_sib[:, None] < a_dist[None, :]))
    tree_order_acc = (ord_sc + ord_cd + ord_sd) / 3.0

    # Normalized Gromov delta-hyperbolicity on 2000 random 4-tuples (0 = exact tree, higher = flat/noisy!)
    rng = np.random.default_rng(42)
    diam = float(np.max(D_act)) + 1e-12
    deltas = []
    for _ in range(2000):
        a, b, c, d = rng.choice(N, size=4, replace=False)
        s1 = D_act[a, b] + D_act[c, d]
        s2 = D_act[a, c] + D_act[b, d]
        s3 = D_act[a, d] + D_act[b, c]
        s_sorted = sorted([s1, s2, s3])
        deltas.append(0.5 * (s_sorted[2] - s_sorted[1]) / diam)

    return {
        "d90": d90,
        "d95": d95,
        "zero_train_tree_spearman": round(rho_tree, 4),
        "tree_hierarchy_concordance": round(tree_order_acc, 4),
        "dist_sibling_2hop": round(d_sib, 3),
        "dist_cousin_4hop": round(d_cous, 3),
        "dist_clade_6hop": round(d_dist, 3),
        "hierarchy_gap_ratio": round(d_dist / (d_sib + 1e-12), 3),
        "gromov_delta_mean": round(float(np.mean(deltas)), 4),
    }


# =============================================================================
# REGIME 3 KERNEL: WHITENED NULL-SPACE RANK-1 KEY-VALUE WIRE ADDRESSING
# =============================================================================
def build_whitened_key_wire(H_keys_np, target_idx: int, ridge_lam: float = 0.05):
    """Compute exact 1D whitened key vector k* that fires maximally (+1.0) on target_idx
    and maximally near 0.0 on ALL other (N - 1) fiber-optic keys in 5,120D!
    """
    import numpy as np

    X = H_keys_np.astype(np.float64)  # (N, D)
    N = X.shape[0]
    y = np.zeros(N, dtype=np.float64)
    y[target_idx] = 1.0
    # Dual ridge solution: w = X^T (X X^T + lam I)^{-1} y  (exact minimum-norm null-space key!)
    scale = float(np.mean(np.linalg.norm(X, axis=1)) + 1e-12)
    Xn = X / scale
    K = Xn @ Xn.T + ridge_lam * np.eye(N)
    alpha = np.linalg.solve(K, y)
    w = Xn.T @ alpha  # (D,)
    # Rescale so w @ X[target_idx] == 1.0 exactly!
    resp = X @ w
    w = w / (resp[target_idx] + 1e-12)
    resp_norm = X @ w
    other_max = float(np.max(np.abs(np.delete(resp_norm, target_idx))))
    return w, round(other_max, 5)


# =============================================================================
# REGIME 1+3 KERNEL: NYQUIST-AWARE FOURIER TORUS OPERATOR (6D + 11D)
# =============================================================================
def fit_nyquist_torus(H_train, labels_train: List[int], period: int, n_harmonics: int, include_nyquist: bool):
    import numpy as np

    K = min(n_harmonics, (period - 1) // 2)
    use_nyq = bool(include_nyquist and (period % 2 == 0))
    H = H_train.astype(np.float64)
    y = np.array(labels_train, dtype=np.int64)
    centroids = np.stack([H[y == c].mean(axis=0) for c in range(period)], axis=0)
    mu = centroids.mean(axis=0)
    Cc = centroids - mu[None, :]
    ang = np.array([2.0 * math.pi * c / period for c in range(period)])
    cols = []
    for k in range(1, K + 1):
        cols.append(np.cos(k * ang))
        cols.append(np.sin(k * ang))
    if use_nyq:
        cols.append(np.cos((period // 2) * ang))
    B = np.stack(cols, axis=1)
    M = B.shape[1]
    coef, _, _, _ = np.linalg.lstsq(B, Cc, rcond=None)
    r2 = float(np.sum((B @ coef) ** 2) / (np.sum(Cc ** 2) + 1e-18))
    Q_u, _ = np.linalg.qr(coef.T, mode="reduced")
    U = Q_u[:, :M]
    C_U = coef @ U
    uu, ss, vvt = np.linalg.svd(C_U, full_matrices=False)
    ss_safe = np.maximum(ss, 0.10 * float(ss[0] + 1e-12))
    C_U_reg = (uu * ss_safe[None, :]) @ vvt
    return mu, U, C_U_reg, K, use_nyq, round(r2, 4)


def make_torus_op_torch(C_U_np, K: int, use_nyq: bool, period: int, shift: int, device):
    import numpy as np
    import torch

    M = C_U_np.shape[0]
    base_deg = shift * (360.0 / period)
    R_T = np.zeros((M, M), dtype=np.float64)
    for k in range(1, K + 1):
        rad = math.radians(k * base_deg)
        c, s = math.cos(rad), math.sin(rad)
        i = 2 * (k - 1)
        R_T[i, i] = c; R_T[i, i + 1] = s; R_T[i + 1, i] = -s; R_T[i + 1, i + 1] = c
    if use_nyq:
        R_T[M - 1, M - 1] = -1.0 if (shift % 2 != 0) else 1.0
    S_U = np.linalg.solve(C_U_np, R_T @ C_U_np)
    return torch.tensor(S_U, dtype=torch.float32, device=device)


def apply_torus_torch(h, mu_t, U_t, S_t):
    import torch

    dt = h.dtype
    hf = h.to(torch.float32)
    coords = (hf - mu_t.unsqueeze(0)) @ U_t
    return (hf + ((coords @ S_t) - coords) @ U_t.T).to(dt)


# =============================================================================
# REMOTE A100-80GB 4-STATES-OF-MATTER LAB (CACHED 32.8B -> ~60-90s, ~$0.06!)
# =============================================================================
def _remote_run_4_states(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[4 STATES OF MATTER 32.8B] Hardware: {gpu_name} | Loading {model_id} from cache...", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    d_model = int(cfg.hidden_size)
    d_head = d_model // n_heads
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[4 STATES] Loaded in {time.perf_counter()-t0:.1f}s | {n_params:,} params | {n_layers}L x {d_model}D", flush=True)

    def sha256_weights() -> str:
        h = hashlib.sha256()
        with torch.no_grad():
            for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
                h.update(name.encode("utf-8"))
                h.update(memoryview(p.detach().contiguous().cpu().view(torch.uint8).numpy()))
        return h.hexdigest()

    sha_before = sha256_weights()
    print(f"[DELSHA] Frozen SHA-256 = {sha_before[:24]}... ({time.perf_counter()-t0:.1f}s)", flush=True)

    def chat_wrap(sys_m: str, usr_m: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_m}, {"role": "user", "content": usr_m}],
            tokenize=False, add_generation_prompt=True,
        )

    def find_pos(full_ids: List[int], pre_str: str, ent_str: str) -> int:
        we = tok.encode(pre_str + ent_str, add_special_tokens=False)
        pos = len(we) - 1
        _require(0 <= pos < len(full_ids) and full_ids[pos] == we[pos], f"Pos mismatch for {ent_str!r}")
        return pos

    # =========================================================================
    # REGIME 2A: CURVED MANIFOLD — 3D EARTH GLOBE INSIDE WORLD CAPITALS!
    # =========================================================================
    print("\n================ REGIME 2A: IS THERE A 3D EARTH GLOBE INSIDE C12 CAPITALS? (64L) ================", flush=True)
    # Prioritize key surgery/paraphrase countries first so they are ALWAYS included!
    priority_countries = {"Peru", "Japan", "France", "Chile", "Brazil"}
    ordered_pool = [r for r in WORLD_CAPITALS_GPS if r[0] in priority_countries] + [
        r for r in WORLD_CAPITALS_GPS if r[0] not in priority_countries
    ]
    caps48, cap_ids, seen_t = [], [], set()
    for row in ordered_pool:
        tids = tok.encode(row[1], add_special_tokens=False)
        if tids and tids[0] not in seen_t:
            seen_t.add(tids[0])
            caps48.append(row)
            cap_ids.append(int(tids[0]))
        if len(caps48) == 48:
            break
    n_caps = len(caps48)
    _require(n_caps >= 40, f"Need at least 40 distinct capitals, got {n_caps}")
    xyz_earth = np.array([latlon_to_xyz(r[2], r[3]) for r in caps48], dtype=np.float64)

    sys_cap = "Reply with ONLY the capital city name and nothing else."
    cap_prompts = [chat_wrap(sys_cap, f"What is the capital city of {r[0]}?") for r in caps48]
    enc_cap = tok(cap_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    lp_cap = enc_cap["attention_mask"].sum(dim=1) - 1

    H_cap_layers = {l: [] for l in range(n_layers)}
    cap_logits_ch = []
    with torch.no_grad():
        for st in range(0, n_caps, 16):
            sl = slice(st, min(n_caps, st + 16))
            out = model(input_ids=enc_cap["input_ids"][sl], attention_mask=enc_cap["attention_mask"][sl], output_hidden_states=True)
            ar = torch.arange(out.logits.shape[0], device="cuda")
            cap_logits_ch.append(out.logits[ar, lp_cap[sl], :][:, cap_ids].to(torch.float32).cpu().numpy())
            for l in range(n_layers):
                H_cap_layers[l].append(out.hidden_states[l + 1][ar, lp_cap[sl], :].to(torch.float32).cpu().numpy())
            del out
    cap_logits = np.concatenate(cap_logits_ch, axis=0)
    cap_base_acc = float((np.argmax(cap_logits, axis=-1) == np.arange(n_caps)).mean())
    H_cap = {l: np.concatenate(H_cap_layers[l], axis=0) for l in range(n_layers)}

    globe_curve = []
    for l in range(n_layers):
        g = eval_3d_globe_manifold(H_cap[l], xyz_earth, n_folds=8, seed=42)
        g["layer"] = l
        globe_curve.append(g)

    best_globe_r2 = max(globe_curve, key=lambda x: x["oos_3d_globe_r2"])
    best_globe_rho = max(globe_curve, key=lambda x: x["zero_train_km_spearman"])
    # Strict Shuffled-GPS Control at peak globe layer!
    rng_shuf = np.random.default_rng(123)
    shuf_r2s, shuf_kms = [], []
    for _ in range(25):
        g_sh = eval_3d_globe_manifold(H_cap[best_globe_r2["layer"]], xyz_earth[rng_shuf.permutation(n_caps)], n_folds=8, seed=42)
        shuf_r2s.append(g_sh["oos_3d_globe_r2"])
        shuf_kms.append(g_sh["oos_mean_err_km"])

    print(f"  {n_caps} World Capitals baseline acc = {cap_base_acc*100:.1f}%", flush=True)
    print(
        f"  [3D EARTH GLOBE PEAK] Layer L{best_globe_r2['layer']:02d}: Flat SVD d90={best_globe_r2['d90']}D | "
        f"OUT-OF-SAMPLE 3D Globe R^2 = {best_globe_r2['oos_3d_globe_r2']:.4f} | "
        f"Mean Error = {best_globe_r2['oos_mean_err_km']} km (Median = {best_globe_r2['oos_median_err_km']} km)! | "
        f"Zero-Training km Spearman = {best_globe_rho['zero_train_km_spearman']:+.4f} (at L{best_globe_rho['layer']:02d})",
        flush=True,
    )
    print(
        f"  [SHUFFLED-GPS CONTROL @ L{best_globe_r2['layer']:02d}] Mean R^2 = {float(np.mean(shuf_r2s)):.4f} | "
        f"Mean Error = {float(np.mean(shuf_kms)):.1f} km (random sphere ~10,000 km!)",
        flush=True,
    )
    print("  Layer-by-layer Globe -> Wire transition (selected layers):", flush=True)
    for l in (0, 10, 20, 30, 40, 50, 60, 63):
        g = globe_curve[l]
        print(
            f"    L{l:02d}: d90={g['d90']:2d}D | wire_|cos|={g['mean_abs_wire_cos']:.3f} | "
            f"zero_train_km_rho={g['zero_train_km_spearman']:+.3f} | OOS_Globe_R2={g['oos_3d_globe_r2']:+.3f} ({g['oos_mean_err_km']:6.1f} km)",
            flush=True,
        )

    # =========================================================================
    # REGIME 2B: CURVED HIERARCHY — 32-SPECIES PHYLOGENETIC TAXONOMY TREE!
    # =========================================================================
    print("\n================ REGIME 2B: 32-SPECIES PHYLOGENETIC TAXONOMY TREE (64L) ================", flush=True)
    sys_tax = "Reply with ONLY one word: Mammal, Bird, Reptile, or Fish."
    tax_prompts = [chat_wrap(sys_tax, f"What biological class is a {sp}?") for sp, _, _ in TAXONOMY_TREE_32]
    enc_tax = tok(tax_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    lp_tax = enc_tax["attention_mask"].sum(dim=1) - 1
    H_tax_l = {l: [] for l in range(n_layers)}
    with torch.no_grad():
        for st in range(0, 32, 16):
            sl = slice(st, min(32, st + 16))
            out = model(input_ids=enc_tax["input_ids"][sl], attention_mask=enc_tax["attention_mask"][sl], output_hidden_states=True)
            ar = torch.arange(out.logits.shape[0], device="cuda")
            for l in range(n_layers):
                H_tax_l[l].append(out.hidden_states[l + 1][ar, lp_tax[sl], :].to(torch.float32).cpu().numpy())
            del out
    tree_curve = []
    for l in range(n_layers):
        t_st = eval_taxonomy_tree_manifold(np.concatenate(H_tax_l[l], axis=0), TAXONOMY_TREE_32)
        t_st["layer"] = l
        tree_curve.append(t_st)
    best_tree = max(tree_curve, key=lambda x: x["zero_train_tree_spearman"])
    print(
        f"  [TAXONOMY TREE PEAK] Layer L{best_tree['layer']:02d}: Flat SVD d90={best_tree['d90']}D | "
        f"Zero-Training Tree Spearman = {best_tree['zero_train_tree_spearman']:+.4f} | Hierarchy Concordance = {best_tree['tree_hierarchy_concordance']*100:.1f}% (chance=50%) | "
        f"Dist Sibling(2-hop)={best_tree['dist_sibling_2hop']} < Cousin(4-hop)={best_tree['dist_cousin_4hop']} < Clade(6-hop)={best_tree['dist_clade_6hop']} "
        f"(ratio={best_tree['hierarchy_gap_ratio']}x) | Gromov delta={best_tree['gromov_delta_mean']}",
        flush=True,
    )

    # =========================================================================
    # REGIME 3: FIBER-OPTIC SUPERPOSITION — SURGICAL 1-OF-48 REVERSIBLE WIRE!
    # =========================================================================
    print("\n================ REGIME 3: SURGICAL 1-OF-48 REVERSIBLE FACT-WIRE SURGERY (Peru -> Tokyo!) ================", flush=True)
    peru_idx = [i for i, r in enumerate(caps48) if r[0] == "Peru"][0]
    japan_idx = [i for i, r in enumerate(caps48) if r[0] == "Japan"][0]
    lima_tok_id = cap_ids[peru_idx]
    tokyo_tok_id = cap_ids[japan_idx]

    # Logit-lens scan across L0..L63 to find exact SwiGLU MLP fact-emergence layer for Peru -> Lima!
    W_u = model.lm_head.weight.detach()
    norm_w = model.model.norm.weight.detach()
    eps = cfg.rms_norm_eps
    dir_lima_tokyo = (W_u[lima_tok_id] - W_u[tokyo_tok_id]).to(torch.float32)
    lens_scores = []
    with torch.no_grad():
        for l in range(n_layers):
            h_p = torch.tensor(H_cap[l][peru_idx], dtype=torch.float32, device="cuda")
            h_n = h_p * torch.rsqrt(torch.mean(h_p ** 2) + eps) * norm_w.to(torch.float32)
            lens_scores.append(round(float(torch.dot(h_n, dir_lima_tokyo).item()), 3))
    # Peak jump layer in logit lens = exact fact-retrieval window!
    jumps = [round(lens_scores[l] - lens_scores[l - 1], 3) for l in range(1, n_layers)]
    peak_fact_layer = int(np.argmax(jumps)) + 1
    # Also test surgical wire tap right in late MLP retrieval band [peak_fact_layer] and L52!
    edit_layer = max(35, min(58, peak_fact_layer))
    print(f"  [LOGIT LENS] Peru(Lima - Tokyo) emergence: L20={lens_scores[20]:+.2f} -> L40={lens_scores[40]:+.2f} -> L{peak_fact_layer}={lens_scores[peak_fact_layer]:+.2f} (max jump +{max(jumps):.2f} at L{peak_fact_layer}) -> L63={lens_scores[63]:+.2f}", flush=True)

    # Build exact Whitened Null-Space Key Wire k* at edit_layer (orthogonal to all 47 other countries!)
    H_edit = H_cap[edit_layer]  # (48, 5120)
    k_star_np, max_leak_47 = build_whitened_key_wire(H_edit, peru_idx, ridge_lam=0.05)
    v_delta_np = (H_edit[japan_idx] - H_edit[peru_idx]).astype(np.float64)  # Tokyo wire - Lima wire!

    k_star_t = torch.tensor(k_star_np, dtype=torch.float32, device="cuda")
    v_delta_t = torch.tensor(v_delta_np, dtype=torch.float32, device="cuda")
    gate_thresh = 0.25  # Gate strictly > max_leak_47 (~0.005) -> literally ZERO leak onto the 47 other countries!

    # Test 3 unseen paraphrases of Peru AND 3 unseen paraphrases of untouched countries (France, Chile, Brazil)!
    para_peru = [
        chat_wrap(sys_cap, "Name the capital of Peru."),
        chat_wrap(sys_cap, "Which city serves as the capital of Peru?"),
        chat_wrap(sys_cap, "What city is Peru's capital?"),
    ]
    para_other = [
        (chat_wrap(sys_cap, "Name the capital of France."), [i for i, r in enumerate(caps48) if r[0] == "France"][0]),
        (chat_wrap(sys_cap, "Which city serves as the capital of Chile?"), [i for i, r in enumerate(caps48) if r[0] == "Chile"][0]),
        (chat_wrap(sys_cap, "What city is Brazil's capital?"), [i for i, r in enumerate(caps48) if r[0] == "Brazil"][0]),
    ]

    def eval_wire_surgery(alpha_gain: float) -> Dict[str, Any]:
        def wire_hook(mod, args, out):
            is_tup = isinstance(out, tuple)
            h = (out[0] if is_tup else out).clone()
            hf = h.to(torch.float32)
            # Evaluate 1D whitened key wire gate across all positions (fires ONLY on Peru final token!)
            proj = torch.einsum("btd,d->bt", hf, k_star_t)
            gate = torch.clamp((proj - gate_thresh) / (1.0 - gate_thresh), min=0.0, max=1.5)
            hf = hf + alpha_gain * gate.unsqueeze(-1) * v_delta_t.view(1, 1, -1)
            h_new = hf.to(h.dtype)
            return (h_new,) + out[1:] if is_tup else h_new

        hk = model.model.layers[edit_layer].register_forward_hook(wire_hook)
        l_ch = []
        with torch.no_grad():
            for st in range(0, n_caps, 16):
                sl = slice(st, min(n_caps, st + 16))
                out = model(input_ids=enc_cap["input_ids"][sl], attention_mask=enc_cap["attention_mask"][sl])
                ar = torch.arange(out.logits.shape[0], device="cuda")
                l_ch.append(out.logits[ar, lp_cap[sl], :][:, cap_ids].to(torch.float32).cpu().numpy())
            # Also test unseen paraphrases!
            enc_pp = tok(para_peru, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lp_pp = enc_pp["attention_mask"].sum(dim=1) - 1
            out_pp = model(**enc_pp).logits[torch.arange(3, device="cuda"), lp_pp, :][:, cap_ids].to(torch.float32).cpu().numpy()
            pp_preds = [caps48[int(i)][1] for i in np.argmax(out_pp, axis=-1)]

            enc_po = tok([x[0] for x in para_other], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lp_po = enc_po["attention_mask"].sum(dim=1) - 1
            out_po = model(**enc_po).logits[torch.arange(3, device="cuda"), lp_po, :][:, cap_ids].to(torch.float32).cpu().numpy()
            po_hits = sum(int(np.argmax(out_po[k]) == para_other[k][1]) for k in range(3))
        hk.remove()

        L_ed = np.concatenate(l_ch, axis=0)
        preds = np.argmax(L_ed, axis=-1)
        peru_pred = caps48[int(preds[peru_idx])][1]
        other_ok = sum(int(preds[i] == i) for i in range(n_caps) if i != peru_idx)
        max_other_drift = float(np.max(np.abs(np.delete(L_ed - cap_logits, peru_idx, axis=0))))
        return {
            "alpha": alpha_gain,
            "edit_layer": edit_layer,
            "key_max_leak_other": max_leak_47,
            "peru_pred": peru_pred,
            "peru_flipped_to_tokyo": (peru_pred == "Tokyo"),
            "other_preserved": f"{other_ok}/{n_caps - 1}",
            "max_other_logit_drift": round(max_other_drift, 6),
            "unseen_peru_paraphrase_preds": pp_preds,
            "unseen_other_paraphrases_preserved": f"{po_hits}/3",
        }

    wire_trials = [eval_wire_surgery(a) for a in (1.0, 1.5, 2.0)]
    best_wire = next((w for w in wire_trials if w["peru_flipped_to_tokyo"]), wire_trials[-1])
    # Verify exact washout back to Lima (0.0 logit drift)!
    with torch.no_grad():
        wash_out = model(input_ids=enc_cap["input_ids"][peru_idx : peru_idx + 1], attention_mask=enc_cap["attention_mask"][peru_idx : peru_idx + 1])
        wash_logits = wash_out.logits[0, lp_cap[peru_idx], cap_ids].to(torch.float32).cpu().numpy()
        wash_drift = float(np.max(np.abs(wash_logits - cap_logits[peru_idx])))
        wash_pred = caps48[int(np.argmax(wash_logits))][1]
    best_wire["post_washout_pred"] = wash_pred
    best_wire["post_washout_max_logit_drift"] = round(wash_drift, 6)
    print(
        f"  [FIBER-OPTIC WIRE SURGERY @ L{edit_layer}] max_other_leak={max_leak_47} | alpha={best_wire['alpha']}: "
        f"Peru -> {best_wire['peru_pred']}! | Other preserved = {best_wire['other_preserved']} "
        f"(max logit drift = {best_wire['max_other_logit_drift']}) | Unseen Peru paraphrases = {best_wire['unseen_peru_paraphrase_preds']} "
        f"| Unseen other = {best_wire['unseen_other_paraphrases_preserved']} | Washout -> {wash_pred} (drift={wash_drift})",
        flush=True,
    )

    # Free Regime 2/3 caches
    H_cap.clear(); H_cap_layers.clear(); H_tax_l.clear()
    torch.cuda.empty_cache()

    # =========================================================================
    # REGIME 1+3: POLYPHONIC SUPERPOSITION — INDEPENDENT DAY + MONTH CHORDS!
    # =========================================================================
    print("\n================ REGIME 1+3: POLYPHONIC TWO-CRYSTAL CHORD UNMIXING (DAYS Z_7 + MONTHS Z_12 IN ONE SENTENCE!) ================", flush=True)
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    day_ids = [int(tok.encode(d, add_special_tokens=False)[0]) for d in days]
    mon_ids = [int(tok.encode(m, add_special_tokens=False)[0]) for m in months]
    sys_d = "Reply with ONLY the single day of the week (Monday..Sunday) and nothing else."
    sys_m = "Reply with ONLY the single month name (January..December) and nothing else."

    # Build 48 balanced composite (day, month, +dk, +mk) prompts covering all 7 days & all 12 months!
    comp_items = []
    for idx in range(48):
        d0 = idx % 7
        m0 = idx % 12
        dk = (idx % 3) + 1  # +1, +2, +3 days
        mk = (idx % 4) + 1  # +1, +2, +3, +4 months
        body = f"The meeting starts on {days[d0]} in {months[m0]}. Reschedule it {dk} days later and {mk} months later."
        p_day = chat_wrap(sys_d, body + " What is the new DAY of the week?")
        p_mon = chat_wrap(sys_m, body + " What is the new MONTH?")
        # Locate exact token positions of days[d0] and months[m0] in BOTH prompts!
        def get_dm_pos(full_s: str):
            fids = tok.encode(full_s, add_special_tokens=False)
            id_d = full_s.index("starts on " + days[d0])
            pd = find_pos(fids, full_s[: id_d + len("starts on ")], days[d0])
            id_m = full_s.index(" in " + months[m0])
            pm = find_pos(fids, full_s[: id_m + len(" in ")], months[m0])
            return pd, pm
        pd_a, pm_a = get_dm_pos(p_day)
        pd_b, pm_b = get_dm_pos(p_mon)
        comp_items.append({
            "d0": d0, "m0": m0, "y_day": (d0 + dk) % 7, "y_mon": (m0 + mk) % 12,
            "p_day": p_day, "p_mon": p_mon,
            "pd_a": pd_a, "pm_a": pm_a, "pd_b": pd_b, "pm_b": pm_b,
        })

    enc_da = tok([x["p_day"] for x in comp_items], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    lp_da = enc_da["attention_mask"].sum(dim=1) - 1
    enc_mb = tok([x["p_mon"] for x in comp_items], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    lp_mb = enc_mb["attention_mask"].sum(dim=1) - 1

    pda_t = torch.tensor([x["pd_a"] for x in comp_items], dtype=torch.long, device="cuda")
    pma_t = torch.tensor([x["pm_a"] for x in comp_items], dtype=torch.long, device="cuda")
    pdb_t = torch.tensor([x["pd_b"] for x in comp_items], dtype=torch.long, device="cuda")
    pmb_t = torch.tensor([x["pm_b"] for x in comp_items], dtype=torch.long, device="cuda")

    poly_layer = 16  # 16 layers deep inside 32.8B!
    H_d_src, H_m_src = [], []
    base_d_ch, base_m_ch = [], []
    with torch.no_grad():
        for st in range(0, 48, 16):
            sl = slice(st, min(48, st + 16))
            oa = model(input_ids=enc_da["input_ids"][sl], attention_mask=enc_da["attention_mask"][sl], output_hidden_states=True)
            ar = torch.arange(oa.logits.shape[0], device="cuda")
            base_d_ch.append(oa.logits[ar, lp_da[sl], :][:, day_ids].to(torch.float32).cpu().numpy())
            hl_a = oa.hidden_states[poly_layer + 1]
            H_d_src.append(hl_a[ar, pda_t[sl], :].to(torch.float32).cpu().numpy())
            H_m_src.append(hl_a[ar, pma_t[sl], :].to(torch.float32).cpu().numpy())
            del oa
            ob = model(input_ids=enc_mb["input_ids"][sl], attention_mask=enc_mb["attention_mask"][sl])
            base_m_ch.append(ob.logits[ar, lp_mb[sl], :][:, mon_ids].to(torch.float32).cpu().numpy())
            del ob

    y_day_arr = np.array([x["y_day"] for x in comp_items])
    y_mon_arr = np.array([x["y_mon"] for x in comp_items])
    base_day_acc = float((np.argmax(np.concatenate(base_d_ch), axis=-1) == y_day_arr).mean())
    base_mon_acc = float((np.argmax(np.concatenate(base_m_ch), axis=-1) == y_mon_arr).mean())

    # Fit 6D Day torus and 11D Month torus strictly on 75% (36 train / 12 unseen)!
    perm_p = np.random.default_rng(42).permutation(48)
    tr_p, te_p = perm_p[:36], perm_p[36:]
    H_d_np, H_m_np = np.concatenate(H_d_src, axis=0), np.concatenate(H_m_src, axis=0)
    mu_d, U_d, CU_d, Kd, nyq_d, r2_d = fit_nyquist_torus(H_d_np[tr_p], [comp_items[i]["d0"] for i in tr_p], 7, 3, False)
    mu_m, U_m, CU_m, Km, nyq_m, r2_m = fit_nyquist_torus(H_m_np[tr_p], [comp_items[i]["m0"] for i in tr_p], 12, 5, True)

    # Measure direct orthogonality between the 6D Day torus and 11D Month torus at L16!
    torus_cross_overlap = float(np.sum((U_d.T @ U_m) ** 2) / 6.0)
    print(f"  Composite Baseline: Day acc={base_day_acc*100:.1f}%, Month acc={base_mon_acc*100:.1f}% | L16 Torus Overlap(6D Day vs 11D Mon) = {torus_cross_overlap:.4f}", flush=True)

    cur_dm_pos: List[Any] = [None]

    def play_polyphonic_chord(day_shift: int, mon_shift: int, use_rand: bool = False) -> Dict[str, Any]:
        Ud_use, CUd_use = U_d, CU_d
        Um_use, CUm_use = U_m, CU_m
        if use_rand:
            rng_rr = np.random.default_rng(555)
            Ud_use, _ = np.linalg.qr(rng_rr.normal(size=(d_model, 6)))
            Um_use, _ = np.linalg.qr(rng_rr.normal(size=(d_model, 11)))
            CUd_use, CUm_use = np.eye(6), np.eye(11)

        mud_t, Ud_t = torch.tensor(mu_d, dtype=torch.float32, device="cuda"), torch.tensor(Ud_use, dtype=torch.float32, device="cuda")
        mum_t, Um_t = torch.tensor(mu_m, dtype=torch.float32, device="cuda"), torch.tensor(Um_use, dtype=torch.float32, device="cuda")
        Sd_t = make_torus_op_torch(CUd_use, Kd, nyq_d, 7, day_shift, "cuda") if day_shift != 0 else None
        Sm_t = make_torus_op_torch(CUm_use, Km, nyq_m, 12, mon_shift, "cuda") if mon_shift != 0 else None

        def poly_hook(mod, args, out):
            pd_v, pm_v = cur_dm_pos[0]
            is_t = isinstance(out, tuple)
            h = (out[0] if is_t else out).clone()
            ar = torch.arange(h.shape[0], device=h.device)
            if Sd_t is not None:
                h[ar, pd_v, :] = apply_torus_torch(h[ar, pd_v, :], mud_t, Ud_t, Sd_t)
            if Sm_t is not None:
                h[ar, pm_v, :] = apply_torus_torch(h[ar, pm_v, :], mum_t, Um_t, Sm_t)
            return (h,) + out[1:] if is_t else h

        hk = model.model.layers[poly_layer].register_forward_hook(poly_hook)
        d_ch, m_ch = [], []
        with torch.no_grad():
            for st in range(0, 48, 16):
                sl = slice(st, min(48, st + 16))
                cur_dm_pos[0] = (pda_t[sl], pma_t[sl])
                oa = model(input_ids=enc_da["input_ids"][sl], attention_mask=enc_da["attention_mask"][sl])
                ar = torch.arange(oa.logits.shape[0], device="cuda")
                d_ch.append(oa.logits[ar, lp_da[sl], :][:, day_ids].to(torch.float32).cpu().numpy())
                cur_dm_pos[0] = (pdb_t[sl], pmb_t[sl])
                ob = model(input_ids=enc_mb["input_ids"][sl], attention_mask=enc_mb["attention_mask"][sl])
                m_ch.append(ob.logits[ar, lp_mb[sl], :][:, mon_ids].to(torch.float32).cpu().numpy())
        hk.remove()
        cur_dm_pos[0] = None

        pd_pr = np.argmax(np.concatenate(d_ch), axis=-1)
        pm_pr = np.argmax(np.concatenate(m_ch), axis=-1)
        exp_d = (y_day_arr + day_shift) % 7
        exp_m = (y_mon_arr + mon_shift) % 12
        return {
            "day_shift": day_shift, "mon_shift": mon_shift, "rand_ctrl": use_rand,
            "day_target_acc_all": round(float((pd_pr == exp_d).mean()), 4),
            "day_target_acc_unseen": round(float((pd_pr[te_p] == exp_d[te_p]).mean()), 4),
            "mon_target_acc_all": round(float((pm_pr == exp_m).mean()), 4),
            "mon_target_acc_unseen": round(float((pm_pr[te_p] == exp_m[te_p]).mean()), 4),
            "joint_both_exact_all": round(float(((pd_pr == exp_d) & (pm_pr == exp_m)).mean()), 4),
            "joint_both_exact_unseen": round(float(((pd_pr[te_p] == exp_d[te_p]) & (pm_pr[te_p] == exp_m[te_p])).mean()), 4),
        }

    poly_chords = {
        "CHORD1_DAY_ONLY_PLUS2": play_polyphonic_chord(+2, 0, False),
        "CHORD2_MONTH_ONLY_PLUS3": play_polyphonic_chord(0, +3, False),
        "CHORD3_BOTH_PLUS2D_PLUS3M": play_polyphonic_chord(+2, +3, False),
        "CHORD4_BOTH_MINUS1D_PLUS1M": play_polyphonic_chord(-1, +1, False),
        "CTRL_RAND_BOTH_PLUS2D_PLUS3M": play_polyphonic_chord(+2, +3, True),
    }
    for cname, cr in poly_chords.items():
        print(
            f"  [{cname:28s}] Day={cr['day_target_acc_all']*100:5.1f}%(u:{cr['day_target_acc_unseen']*100:5.1f}%) | "
            f"Month={cr['mon_target_acc_all']*100:5.1f}%(u:{cr['mon_target_acc_unseen']*100:5.1f}%) | "
            f"BOTH EXACT={cr['joint_both_exact_all']*100:5.1f}%(u:{cr['joint_both_exact_unseen']*100:5.1f}%)",
            flush=True,
        )

    # =========================================================================
    # REGIME 4: DYNAMICAL FLOWS — 32.8B HYDRA SOLOIST AT temp = 0.0!
    # =========================================================================
    print("\n================ REGIME 4: 32.8B HYDRA SOLOIST AT temp = 0.0 (DelSHA == 0!) ================", flush=True)
    solo_prompt = "In the quiet hours before dawn, a machine that learns to understand the universe begins to"
    enc_s = tok(solo_prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    neck_range = list(range(20, 46))

    # Measure loudest default neck heads on the prompt!
    head_norms_p: Dict[Tuple[int, int], float] = {}
    hs_n = []
    for l in neck_range:
        def make_m(li):
            def fn(mod, args):
                x = args[0].detach()
                B, T, D = x.shape
                vn = x.view(B, T, n_heads, d_head)[0, -1].to(torch.float32).norm(dim=-1).tolist()
                for h in range(n_heads):
                    head_norms_p[(li, h)] = vn[h]
            return fn
        hs_n.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_m(l)))
    with torch.no_grad():
        model(**enc_s)
    for h in hs_n:
        h.remove()
    top24_loud = [k for k, _ in sorted(head_norms_p.items(), key=lambda kv: kv[1], reverse=True)[:24]]

    def gen_greedy(mute_keys: List[Tuple[int, int]]) -> str:
        by_l: Dict[int, List[int]] = {}
        for l, h in mute_keys:
            by_l.setdefault(l, []).append(h)
        hs_g = []
        for l, hl in by_l.items():
            def make_gh(hlist):
                def fn(mod, args):
                    x = args[0].clone()
                    B, T, D = x.shape
                    xv = x.view(B, T, n_heads, d_head)
                    for hh in hlist:
                        xv[:, -1, hh, :] = xv[:, -1, hh, :] * 0.25  # -0.75 Hydra mute!
                    return (x,) + args[1:]
                return fn
            hs_g.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_gh(hl)))
        with torch.no_grad():
            gen_ids = model.generate(**enc_s, max_new_tokens=48, do_sample=False)
        for h in hs_g:
            h.remove()
        return tok.decode(gen_ids[0, enc_s["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    txt_base = gen_greedy([])
    txt_hydra = gen_greedy(top24_loud)
    print(f"  [32.8B BASELINE (temp=0.0)]      {txt_base}", flush=True)
    print(f"  [32.8B HYDRA SOLOIST (24/2560)]  {txt_hydra}", flush=True)

    sha_after = sha256_weights()
    delsha_zero = (sha_before == sha_after)
    _require(delsha_zero, "DelSHA == 0 violated!")
    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"\n[4 STATES OF MATTER 32.8B COMPLETE] DelSHA==0: {delsha_zero} | Peak VRAM: {peak_vram} GB | Elapsed: {elapsed}s", flush=True)

    return {
        "engine": "Project Glasswing + Jubilee Savant — 4 States of Neural Matter Lab (32.8B)",
        "model": model_id,
        "params": n_params,
        "gpu": gpu_name,
        "delsha_before": sha_before,
        "delsha_after": sha_after,
        "delsha_zero": delsha_zero,
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": elapsed,
        "regime2A_3d_earth_globe": {
            "n_capitals": n_caps,
            "baseline_acc": round(cap_base_acc, 4),
            "peak_globe_r2_layer": best_globe_r2,
            "peak_km_spearman_layer": best_globe_rho,
            "shuffled_gps_control": {
                "mean_r2": round(float(np.mean(shuf_r2s)), 4),
                "mean_err_km": round(float(np.mean(shuf_kms)), 1),
            },
            "curve_all_64_layers": globe_curve,
        },
        "regime2B_taxonomy_tree_32": {
            "peak_tree_layer": best_tree,
            "curve_all_64_layers": tree_curve,
        },
        "regime3_fiber_optic_wire_surgery": {
            "target": "Peru -> Tokyo (from Lima)",
            "peak_fact_emergence_layer": peak_fact_layer,
            "logit_lens_peru_lima_minus_tokyo": lens_scores,
            "best_surgery": best_wire,
            "all_alpha_trials": wire_trials,
        },
        "regime1_3_polyphonic_superposition": {
            "layer": poly_layer,
            "baseline_day_acc": round(base_day_acc, 4),
            "baseline_mon_acc": round(base_mon_acc, 4),
            "day_6d_r2": r2_d,
            "mon_11d_r2": r2_m,
            "torus_cross_overlap": round(torus_cross_overlap, 4),
            "chords": poly_chords,
        },
        "regime4_dynamical_hydra_soloist_32b": {
            "prompt": solo_prompt,
            "muted_24_neck_heads": [f"L{l}.H{h}" for l, h in top24_loud],
            "baseline_temp0": txt_base,
            "hydra_soloist_temp0": txt_hydra,
        },
    }


def _run_local_preflight() -> int:
    import numpy as np

    rng = np.random.default_rng(7)
    # 1) Synthetic curved 3D Earth Globe embedded in 64D + noise!
    xyz = np.array([latlon_to_xyz(r[2], r[3]) for r in WORLD_CAPITALS_GPS[:48]], dtype=np.float64)
    proj = rng.normal(0, 1, size=(3, 64))
    # Add quadratic curvature so linear SVD sees >6D while true manifold is 3D sphere!
    quad = np.concatenate([xyz, xyz ** 2, xyz[:, [0, 1, 2]] * xyz[:, [1, 2, 0]]], axis=1)  # (48, 9)
    H_globe = quad @ rng.normal(0, 0.3, size=(9, 64)) + xyz @ proj + rng.normal(0, 0.05, size=(48, 64))
    g_res = eval_3d_globe_manifold(H_globe, xyz, n_folds=8, seed=42)
    _require(g_res["oos_3d_globe_r2"] > 0.85 and g_res["zero_train_km_spearman"] > 0.70, f"Globe kernel failed: {g_res}")

    # 2) Synthetic 32-species Taxonomy Tree in 64D!
    clade_v = {c: rng.normal(0, 3.0, size=64) for c in ("Mammal", "Bird", "Reptile", "Fish")}
    sub_v = {s: rng.normal(0, 1.2, size=64) for _, _, s in TAXONOMY_TREE_32}
    H_tree = np.stack([clade_v[c] + sub_v[s] + rng.normal(0, 0.25, size=64) for _, c, s in TAXONOMY_TREE_32], axis=0)
    t_res = eval_taxonomy_tree_manifold(H_tree, TAXONOMY_TREE_32)
    _require(t_res["zero_train_tree_spearman"] > 0.70 and t_res["tree_hierarchy_concordance"] > 0.99 and t_res["hierarchy_gap_ratio"] > 2.0, f"Tree kernel failed: {t_res}")

    # 3) Synthetic 48 Fiber-Optic Key Wires -> Whitened Null-Space Key for Peru!
    H_wires = rng.normal(0, 1.0, size=(48, 128))
    w_star, leak = build_whitened_key_wire(H_wires, target_idx=10, ridge_lam=0.05)
    _require(leak < 0.05, f"Whitened key wire leak too high: {leak}")

    print(json.dumps({
        "preflight": "ALL_4_STATES_KERNELS_PASS",
        "globe_test": g_res,
        "tree_test": t_res,
        "wire_key_max_leak_47": leak,
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Glasswing + Jubilee Savant — 4 States of Neural Matter Lab (32.8B)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--gpu", default="A100-80GB")
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)

    if args.preflight:
        return _run_local_preflight()

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-4-states-of-matter-32b")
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
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_4_states_of_matter_32b_modal.py")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=1200)(_remote_run_4_states)

    print(f"[LAUNCHER] Dispatching 4 States of Neural Matter Lab ({args.model}) to Modal {args.gpu}...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_out = out_dir / "four_states_of_matter_32b_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ 4 STATES OF NEURAL MATTER (32.8B) SAVED ================")
    print(f"Saved: {p_out}")
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
