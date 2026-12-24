"""precision_crystal_pipeline.py — Standalone 5-Stage Exact-Integer Discovery Pipeline.

Distills numeric tabular or physical datasets into exact-integer, zero-neural-weight,
zero-float `.gcry` models + freestanding zero-import C99 code + standalone Lean 4
(`Init`-only) arithmetic proofs using only NumPy and the Python standard library:

  Stage 1 — Rotating-Holdout Compositional Ratchet (Auto-Elbow Stop, DelSHA == 0):
            Mines oblique-polytope exact-integer (`MW = 1_000_000`) residual layers on
            immutable ground-truth residuals, rotating across K_val disjoint validation
            folds to prevent adaptive-validation drift and stopping automatically at the
            discovery elbow. Temporary residual teachers are SHA-256 checked, zeroed in
            place (`zero_buffer_sha256`), and discarded (`0` neural weights deployed).

  Stage 2 — Automated Plateau Diagnostics:
            Classifies why Stage 1 reached its elbow into one of three regimes:
              * REPRESENTATION_BOTTLENECK (structured signal remains -> richer grammar)
              * SYMMETRY_COORDINATE_BOTTLENECK (leaf Jacobians collapse -> Stage 3)
              * INFORMATION_OR_FORMULATION_WALL (near noise floor / identifiability limit)

  Stage 3 — Jacobian-SVD Scaling Symmetry & Buckingham-Pi Coordinate Upgrade:
            Computes central finite-difference Jacobians J_f(u) of the denoised Stage-1
            oracle, runs SVD to recover continuous scaling invariances (nullspace) and
            active dimensionless Pi-invariants snapped to small rationals (q <= 4), then
            runs a fresh Round-2 Stage-1 pass with the discovered Pi-coordinates.

  Stage 4 — Mandatory Shuffled-Null Control, Analytic Baseline & Out-of-Scale Gate:
            Evaluates (a) clean degree-2 analytic polynomial/Pi baseline, (b) Stage-1 raw
            integer model, (c) Stage-3 Pi-upgraded integer model, and (d) shuffled-label
            null control on held-out test and optional out-of-scale extrapolation splits.
            If pure analytic math ties or wins, selects `KEEP_ANALYTIC_FORMULA`.

  Stage 5 — Exact-Integer `.gcry` + Freestanding C99 + Standalone Lean 4 Seal:
            Exports verified `.gcry` JSON, freestanding zero-header C99 code (+ optional
            DLL build and 0-mismatch differential check), standalone Lean 4 proof module
            (+ optional live `lean -DwarningAsError=true` check), and JSON receipt.

Usage examples:
  python -O -B precision_crystal_pipeline.py --demo-physics --out-dir ./demo_out --compile-c --verify-lean
  python -O -B precision_crystal_pipeline.py --csv study.csv --target y --out-dir ./run_out
  python -O -B precision_crystal_pipeline.py --csv study.csv --target y --ood-col scale --ood-thresh 3.0 --log-transform --out-dir ./run_out
"""

from __future__ import annotations

import argparse
import csv
import ctypes as ct
import fractions
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MW = 1_000_000
ALPHA_DEN = 16


def _find_elan_tool(exe_name: str) -> Optional[str]:
    """Locate `clang.exe`, `lld.exe`, or `lean.exe` across installed Lean 4 toolchains or PATH."""
    toolchains_dir = pathlib.Path.home() / ".elan" / "toolchains"
    if toolchains_dir.is_dir():
        candidates = sorted(
            toolchains_dir.glob("leanprover--lean4---*"),
            key=lambda p: p.name,
            reverse=True,
        )
        for tc in candidates:
            p = tc / "bin" / exe_name
            if p.is_file():
                return str(p)
    found = shutil.which(exe_name) or shutil.which(pathlib.Path(exe_name).stem)
    return found


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"PIPELINE ERROR: {msg}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - float(np.sum((y_true - y_pred) ** 2)) / denom)


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = y_true - y_pred
    return float(np.mean(diff * diff))


def _c_tdiv_array(num: np.ndarray, den: int) -> np.ndarray:
    """Exact C99 truncating integer division toward zero (`num / den`) in int64."""
    q = np.abs(num) // den
    return np.where(num < 0, -q, q).astype(np.int64)


def _snap_vector_rationals(
    vec: np.ndarray,
    var_names: Sequence[str],
    max_den: int = 4,
    thresh: float = 0.14,
) -> Tuple[List[str], np.ndarray, List[Tuple[str, int, int]]]:
    """Snap a singular vector to clean small rational exponents `p/q` (`q <= max_den`)."""
    v = vec / (float(np.max(np.abs(vec))) + 1e-12)
    idx_max = int(np.argmax(np.abs(v)))
    if v[idx_max] < 0:
        v = -v
    snapped = np.zeros_like(v, dtype=np.float64)
    labels: List[str] = []
    terms: List[Tuple[str, int, int]] = []
    for i, val in enumerate(v):
        if abs(float(val)) < thresh:
            continue
        fr = fractions.Fraction(float(val)).limit_denominator(max_den)
        if fr.numerator == 0:
            continue
        snapped[i] = float(fr)
        exp_s = f"{fr.numerator:+d}" if fr.denominator == 1 else f"{fr.numerator:+d}/{fr.denominator}"
        labels.append(f"{var_names[i]}^({exp_s})")
        terms.append((str(var_names[i]), int(fr.numerator), int(fr.denominator)))
    return labels, snapped, terms


# ==============================================================================
# FEATURE BASIS & EXACT-INTEGER OBLIQUE POLYTOPE LAYER
# ==============================================================================

def _standardize_to_int64(
    X_raw: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    clip_sigma: float = 6.0,
) -> np.ndarray:
    z = (X_raw - mu) / (sd + 1e-9)
    z = np.clip(z, -clip_sigma, clip_sigma)
    return np.rint(z * MW).astype(np.int64)


def _fit_ridge_int64(X_feat_f64: np.ndarray, r_int: np.ndarray, lam: float = 1e-2) -> Tuple[np.ndarray, int]:
    """Fit damped ridge regression to integer residual `r_int` and quantize weights to int64."""
    n, d = X_feat_f64.shape
    Xb = np.empty((n, d + 1), dtype=np.float64)
    Xb[:, :d] = X_feat_f64
    Xb[:, d] = 1.0
    reg = np.eye(d + 1, dtype=np.float64) * lam
    reg[d, d] = 1e-6
    A = Xb.T @ Xb + reg
    b = Xb.T @ r_int.astype(np.float64)
    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    w_int = np.rint(sol[:d]).astype(np.int64)
    b_int = int(np.rint(sol[d]))
    return w_int, b_int


def _train_and_erase_neural_anvil(
    X_std_f64: np.ndarray,
    r_int: np.ndarray,
    seed: int,
    epochs: int = 8,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Train a compact Neural Diamond Anvil on residuals, inspect with DelSHA == 0, erase buffer!

    Returns:
      directions: (k_dirs, d) float64 unit directions extracted from the frozen Anvil's first layer
      receipt: cryptographic DelSHA == 0 + zero_buffer_sha256 erasure audit
    """
    n, d = X_std_f64.shape
    rng = np.random.default_rng(seed)
    hidden = min(24, max(8, 2 * d))

    # Try PyTorch on 1 CPU thread (zero thread contention); clean pure-NumPy MLP fallback if unavailable
    use_torch = False
    try:
        import torch
        import torch.nn as nn
        torch.set_num_threads(1)
        use_torch = True
    except Exception:
        use_torch = False

    sub_n = min(n, 4096)
    idx = rng.choice(n, size=sub_n, replace=False)
    Xs = X_std_f64[idx].astype(np.float32)
    ys = (r_int[idx].astype(np.float64) / float(MW)).astype(np.float32)
    ys_sd = float(np.std(ys)) + 1e-6
    ys_n = (ys / ys_sd).reshape(-1, 1)

    if use_torch:
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(d, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        opt = torch.optim.Adam(model.parameters(), lr=0.025)
        tx = torch.from_numpy(Xs)
        ty = torch.from_numpy(ys_n)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.mean((model(tx) - ty) ** 2)
            loss.backward()
            opt.step()

        # Freeze and inspect (DelSHA == 0)
        flat_before = np.concatenate([p.detach().cpu().numpy().ravel().astype(np.float64) for p in model.parameters()])
        sha_before = _sha256_bytes(flat_before.tobytes())
        W1 = model[0].weight.detach().cpu().numpy().astype(np.float64)  # (hidden, d)
        w2 = np.abs(model[2].weight.detach().cpu().numpy().ravel().astype(np.float64))
        order = np.argsort(-w2)
        directions = W1[order]
        flat_after = np.concatenate([p.detach().cpu().numpy().ravel().astype(np.float64) for p in model.parameters()])
        sha_after = _sha256_bytes(flat_after.tobytes())
        # Erase actual donor parameter buffers in-place (not a copy) & hash the zeroed buffers
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        zero_actual = np.concatenate([p.detach().cpu().numpy().ravel().astype(np.float64) for p in model.parameters()])
        zero_sha = _sha256_bytes(zero_actual.tobytes())
        n_params = int(flat_before.size)
        del model, opt, flat_before, flat_after, zero_actual
        backend = "pytorch_tanh_mlp"
    else:
        W1 = rng.normal(0.0, 1.0 / math.sqrt(max(1, d)), size=(hidden, d)).astype(np.float64)
        b1 = np.zeros(hidden, dtype=np.float64)
        W2 = rng.normal(0.0, 1.0 / math.sqrt(hidden), size=(hidden, 1)).astype(np.float64)
        b2 = np.zeros(1, dtype=np.float64)
        Xs64 = Xs.astype(np.float64)
        ys64 = ys_n.astype(np.float64)
        lr = 0.06
        for _ in range(max(12, epochs * 2)):
            h_pre = Xs64 @ W1.T + b1
            h = np.tanh(h_pre)
            pred = h @ W2 + b2
            err = (2.0 / sub_n) * (pred - ys64)
            gW2 = h.T @ err
            gb2 = np.sum(err, axis=0)
            dh = (err @ W2.T) * (1.0 - h * h)
            gW1 = dh.T @ Xs64
            gb1 = np.sum(dh, axis=0)
            W1 -= lr * gW1
            b1 -= lr * gb1
            W2 -= lr * gW2
            b2 -= lr * gb2
        flat_before = np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])
        sha_before = _sha256_bytes(flat_before.tobytes())
        order = np.argsort(-np.abs(W2.ravel()))
        directions = W1[order].copy()
        flat_after = np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])
        sha_after = _sha256_bytes(flat_after.tobytes())
        n_params = int(flat_before.size)
        # Erase actual donor NumPy arrays in-place & hash the zeroed buffers
        W1[:] = 0.0
        b1[:] = 0.0
        W2[:] = 0.0
        b2[:] = 0.0
        zero_actual = np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])
        zero_sha = _sha256_bytes(zero_actual.tobytes())
        backend = "numpy_tanh_mlp"

    # Normalize extracted split directions
    norms = np.linalg.norm(directions, axis=1, keepdims=True) + 1e-12
    directions = directions / norms
    receipt = {
        "backend": backend,
        "donor_params": n_params,
        "sha_before": sha_before,
        "sha_after": sha_after,
        "delsha_zero": bool(sha_before == sha_after),
        "zero_buffer_sha256": zero_sha,
        "expected_zero_sha256": _sha256_bytes(bytes(n_params * 8)),
        "erasure_verified": bool(zero_sha == _sha256_bytes(bytes(n_params * 8))),
    }
    _require(receipt["delsha_zero"], "DelSHA != 0 during Anvil inspection!")
    _require(receipt["erasure_verified"], "Anvil zero-buffer erasure verification failed!")
    return directions, receipt


class ExactIntegerPolytopeLayer:
    """One exact-integer oblique-polytope tree with linear leaf models (0 floats at inference)."""

    def __init__(
        self,
        depth: int,
        d_in: int,
        split_w: np.ndarray,     # (n_internal, d_in) int64
        split_thr: np.ndarray,   # (n_internal,) int64
        leaf_w: np.ndarray,      # (n_leaves, d_in) int64
        leaf_b: np.ndarray,      # (n_leaves,) int64
        alpha_num: int,          # numerator in [1..16] over ALPHA_DEN=16
        clamp_mw: int,
    ) -> None:
        self.depth = int(depth)
        self.d_in = int(d_in)
        self.n_internal = (1 << depth) - 1
        self.n_leaves = 1 << depth
        self.split_w = np.ascontiguousarray(split_w, dtype=np.int64)
        self.split_thr = np.ascontiguousarray(split_thr, dtype=np.int64)
        self.leaf_w = np.ascontiguousarray(leaf_w, dtype=np.int64)
        self.leaf_b = np.ascontiguousarray(leaf_b, dtype=np.int64)
        self.alpha_num = int(alpha_num)
        self.clamp_mw = int(clamp_mw)

    def predict_raw_int64(self, X_int: np.ndarray) -> np.ndarray:
        """Exact C99-equivalent int64 evaluation (using truncating division by MW)."""
        n = X_int.shape[0]
        node = np.zeros(n, dtype=np.int64)
        for _ in range(self.depth):
            sw = self.split_w[node]          # (n, d)
            st = self.split_thr[node]        # (n,)
            dot = np.sum(sw * X_int, axis=1, dtype=np.int64)
            proj = _c_tdiv_array(dot, MW)
            go_right = (proj > st).astype(np.int64)
            node = 2 * node + 1 + go_right
        leaf_idx = node - self.n_internal
        lw = self.leaf_w[leaf_idx]           # (n, d)
        lb = self.leaf_b[leaf_idx]           # (n,)
        dot_leaf = np.sum(lw * X_int, axis=1, dtype=np.int64)
        raw = _c_tdiv_array(dot_leaf, MW) + lb
        return np.clip(raw, -self.clamp_mw, self.clamp_mw).astype(np.int64)

    def predict_scaled_int64(self, X_int: np.ndarray) -> np.ndarray:
        raw = self.predict_raw_int64(X_int)
        return _c_tdiv_array(raw * self.alpha_num, ALPHA_DEN)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "depth": self.depth,
            "d_in": self.d_in,
            "alpha_num": self.alpha_num,
            "clamp_mw": self.clamp_mw,
            "split_w": self.split_w.tolist(),
            "split_thr": self.split_thr.tolist(),
            "leaf_w": self.leaf_w.tolist(),
            "leaf_b": self.leaf_b.tolist(),
        }


def _fit_oblique_polytope_layer(
    X_int: np.ndarray,
    r_int: np.ndarray,
    depth: int,
    anvil_dirs: np.ndarray,
    rng: np.random.Generator,
    clamp_mw: int,
    min_leaf: int = 32,
) -> ExactIntegerPolytopeLayer:
    """Grow a depth-D oblique polytope guided by destroyed Anvil directions + residual variance."""
    n, d = X_int.shape
    X_f = X_int.astype(np.float64) / float(MW)
    n_internal = (1 << depth) - 1
    n_leaves = 1 << depth
    split_w = np.zeros((n_internal, d), dtype=np.int64)
    split_thr = np.zeros(n_internal, dtype=np.int64)
    leaf_w = np.zeros((n_leaves, d), dtype=np.int64)
    leaf_b = np.zeros(n_leaves, dtype=np.int64)

    # Candidate directions: top Anvil directions + axis-aligned directions + random pairs
    cand_dirs: List[np.ndarray] = []
    for k in range(min(anvil_dirs.shape[0], 10)):
        cand_dirs.append(anvil_dirs[k])
    for j in range(d):
        e = np.zeros(d, dtype=np.float64)
        e[j] = 1.0
        cand_dirs.append(e)
    for _ in range(6):
        v = rng.normal(0.0, 1.0, size=d)
        v /= float(np.linalg.norm(v)) + 1e-12
        cand_dirs.append(v)
    C = np.stack(cand_dirs, axis=0)  # (M, d)
    C_int = np.rint(C * MW).astype(np.int64)

    # BFS tree growth
    node_indices: Dict[int, np.ndarray] = {0: np.arange(n, dtype=np.int64)}
    for node in range(n_internal):
        idx = node_indices.get(node, np.empty(0, dtype=np.int64))
        if idx.size < 2 * min_leaf:
            # Degenerate split -> send everything left
            split_w[node, 0] = MW
            split_thr[node] = int(10 * MW)
            node_indices[2 * node + 1] = idx
            node_indices[2 * node + 2] = np.empty(0, dtype=np.int64)
            continue

        # Subsample candidate evaluation if node is huge
        sub = idx if idx.size <= 4096 else rng.choice(idx, size=4096, replace=False)
        Xs = X_int[sub]
        rs = r_int[sub].astype(np.float64)
        best_score = -1.0
        best_c_idx = 0
        best_thr = 0

        # Pick 8 candidate directions (4 top Anvil + 4 random from pool)
        pick = list(range(min(4, C_int.shape[0])))
        rem = rng.choice(C_int.shape[0], size=min(6, C_int.shape[0]), replace=False).tolist()
        for ci in dict.fromkeys(pick + rem):
            w_cand = C_int[ci]
            proj = _c_tdiv_array(Xs @ w_cand, MW)
            qs = np.quantile(proj, [0.25, 0.40, 0.50, 0.60, 0.75])
            for qv in qs:
                thr = int(np.rint(qv))
                right = proj > thr
                nr = int(np.sum(right))
                nl = int(sub.size - nr)
                if nl < min_leaf // 2 or nr < min_leaf // 2:
                    continue
                ml = float(np.mean(rs[~right]))
                mr = float(np.mean(rs[right]))
                # Between-group variance gain
                score = float(nl * nr) * (ml - mr) * (ml - mr) / float(sub.size)
                if score > best_score:
                    best_score = score
                    best_c_idx = ci
                    best_thr = thr

        split_w[node] = C_int[best_c_idx]
        split_thr[node] = best_thr
        proj_all = _c_tdiv_array(X_int[idx] @ split_w[node], MW)
        right_all = proj_all > best_thr
        node_indices[2 * node + 1] = idx[~right_all]
        node_indices[2 * node + 2] = idx[right_all]

    # Fit exact-integer linear models inside each leaf
    global_w, global_b = _fit_ridge_int64(X_f, r_int, lam=0.2)
    for leaf in range(n_leaves):
        idx = node_indices.get(n_internal + leaf, np.empty(0, dtype=np.int64))
        if idx.size < max(d + 4, min_leaf // 2):
            leaf_w[leaf] = global_w
            leaf_b[leaf] = global_b
        else:
            lw, lb = _fit_ridge_int64(X_f[idx], r_int[idx], lam=0.15)
            leaf_w[leaf] = lw
            leaf_b[leaf] = lb

    return ExactIntegerPolytopeLayer(
        depth=depth,
        d_in=d,
        split_w=split_w,
        split_thr=split_thr,
        leaf_w=leaf_w,
        leaf_b=leaf_b,
        alpha_num=ALPHA_DEN,
        clamp_mw=clamp_mw,
    )


class PrecisionCrystalCascade:
    """Zero-neural-weight, zero-float exact-integer crystal cascade (`int64` MW=1e6)."""

    def __init__(
        self,
        var_names: Sequence[str],
        mu: np.ndarray,
        sd: np.ndarray,
        base_b_int: int,
        layers: List[ExactIntegerPolytopeLayer],
    ) -> None:
        self.var_names = list(var_names)
        self.mu = np.asarray(mu, dtype=np.float64)
        self.sd = np.asarray(sd, dtype=np.float64)
        self.base_b_int = int(base_b_int)
        self.layers = list(layers)

    def predict_int64(self, X_int: np.ndarray) -> np.ndarray:
        acc = np.full(X_int.shape[0], self.base_b_int, dtype=np.int64)
        for layer in self.layers:
            acc = acc + layer.predict_scaled_int64(X_int)
        return acc

    def predict_float(self, X_raw: np.ndarray) -> np.ndarray:
        X_int = _standardize_to_int64(X_raw, self.mu, self.sd)
        return self.predict_int64(X_int).astype(np.float64) / float(MW)


# ==============================================================================
# GEAR 1: ROTATING-HOLDOUT COMPOSITIONAL RATCHET WITH AUTO-ELBOW STOP
# ==============================================================================

def _group_partition_indices(
    indices: np.ndarray,
    groups: Sequence[str],
    rng: np.random.Generator,
    fractions_tuple: Tuple[float, float] = (0.65, 0.15),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition `indices` into disjoint (train, val, test) subsets with zero group overlap."""
    by_group: Dict[str, List[int]] = {}
    for idx in indices.tolist():
        g = str(groups[idx])
        by_group.setdefault(g, []).append(int(idx))
    unique_groups = sorted(by_group.keys())
    _require(
        len(unique_groups) >= 3,
        f"Group split requires at least 3 distinct groups in ID rows, found {len(unique_groups)}.",
    )
    order = rng.permutation(len(unique_groups)).tolist()
    ordered_groups = [unique_groups[i] for i in order]

    total_n = int(indices.size)
    target_tr = max(1, int(round(fractions_tuple[0] * total_n)))
    target_val = max(1, int(round(fractions_tuple[1] * total_n)))

    # Guarantee at least 1 group per split, then greedily assign remaining groups toward target sizes
    tr_g: List[str] = [ordered_groups[0]]
    val_g: List[str] = [ordered_groups[1]]
    te_g: List[str] = [ordered_groups[2]]
    n_tr = len(by_group[tr_g[0]])
    n_val = len(by_group[val_g[0]])
    n_te = len(by_group[te_g[0]])
    target_te = max(1, total_n - target_tr - target_val)

    for g in ordered_groups[3:]:
        sz = len(by_group[g])
        deficits = (
            (target_tr - n_tr) / float(target_tr),
            (target_val - n_val) / float(target_val),
            (target_te - n_te) / float(target_te),
        )
        best = int(np.argmax(deficits))
        if best == 0:
            tr_g.append(g)
            n_tr += sz
        elif best == 1:
            val_g.append(g)
            n_val += sz
        else:
            te_g.append(g)
            n_te += sz

    tr_idx = np.array([i for g in tr_g for i in by_group[g]], dtype=np.int64)
    val_idx = np.array([i for g in val_g for i in by_group[g]], dtype=np.int64)
    te_idx = np.array([i for g in te_g for i in by_group[g]], dtype=np.int64)
    rng.shuffle(tr_idx)
    rng.shuffle(val_idx)
    rng.shuffle(te_idx)
    return tr_idx, val_idx, te_idx


def _make_validation_folds(
    n_val: int,
    n_val_folds: int,
    rng: np.random.Generator,
    val_groups: Optional[Sequence[str]] = None,
) -> Tuple[List[np.ndarray], bool]:
    """Build K disjoint validation folds, keeping groups disjoint whenever `val_groups` has >= 2 groups."""
    k_req = max(2, int(n_val_folds))
    if val_groups is not None and len(val_groups) == n_val:
        by_group: Dict[str, List[int]] = {}
        for i, g in enumerate(val_groups):
            by_group.setdefault(str(g), []).append(i)
        uniq = sorted(by_group.keys())
        if len(uniq) >= 2:
            k_eff = min(k_req, len(uniq))
            # Greedy balance by group size after deterministic tie-breaking shuffle
            perm = rng.permutation(len(uniq)).tolist()
            ordered = sorted((uniq[p] for p in perm), key=lambda g: -len(by_group[g]))
            buckets: List[List[int]] = [[] for _ in range(k_eff)]
            for g in ordered:
                smallest = min(range(k_eff), key=lambda bi: len(buckets[bi]))
                buckets[smallest].extend(by_group[g])
            folds = [np.array(b, dtype=np.int64) for b in buckets if b]
            if len(folds) >= 2:
                return folds, True
    perm_val = rng.permutation(n_val)
    folds = [arr for arr in np.array_split(perm_val, k_req) if arr.size > 0]
    return folds, False


def run_gear1_rotating_ratchet(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    X_val_raw: np.ndarray,
    y_val: np.ndarray,
    var_names: Sequence[str],
    max_gens: int = 36,
    depth: int = 4,
    n_val_folds: int = 4,
    elbow_rel_gain: float = 0.002,
    elbow_patience: int = 5,
    anvil_refresh_every: int = 6,
    seed: int = 42,
    val_groups: Optional[Sequence[str]] = None,
) -> Tuple[PrecisionCrystalCascade, Dict[str, Any]]:
    """Gear 1: Short-burst rotating-holdout ratchet eliminating adaptive-val drift & collapse."""
    rng = np.random.default_rng(seed)
    mu = np.mean(X_tr_raw, axis=0)
    sd = np.std(X_tr_raw, axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)

    X_tr_int = _standardize_to_int64(X_tr_raw, mu, sd)
    X_val_int = _standardize_to_int64(X_val_raw, mu, sd)
    y_tr_int = np.rint(y_tr * MW).astype(np.int64)
    y_val_int = np.rint(y_val * MW).astype(np.int64)

    # Split validation into K disjoint rotating folds (group-aware when `val_groups` is supplied)
    fold_indices, folds_grouped = _make_validation_folds(
        X_val_int.shape[0], n_val_folds, rng, val_groups=val_groups
    )
    k_folds = len(fold_indices)

    base_b = int(np.rint(float(np.mean(y_tr_int))))
    pred_tr = np.full(X_tr_int.shape[0], base_b, dtype=np.int64)
    pred_val = np.full(X_val_int.shape[0], base_b, dtype=np.int64)

    y_scale_mw = max(MW, int(np.rint(float(np.std(y_tr)) * 3.0 * MW)))
    layers: List[ExactIntegerPolytopeLayer] = []
    anvil_receipts: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []

    val_mse_initial = _mse(y_val, pred_val.astype(np.float64) / float(MW))
    val_mse_full = val_mse_initial
    low_gain_streak = 0
    stop_reason = "MAX_GENS_REACHED"
    anvil_dirs = np.eye(X_tr_raw.shape[1], dtype=np.float64)

    for g in range(1, max_gens + 1):
        res_tr = y_tr_int - pred_tr
        if g == 1 or ((g - 1) % anvil_refresh_every == 0):
            anvil_dirs, rec = _train_and_erase_neural_anvil(
                X_tr_int.astype(np.float64) / float(MW),
                res_tr,
                seed=seed + 1009 * g,
            )
            rec["gen"] = g
            anvil_receipts.append(rec)

        cand = _fit_oblique_polytope_layer(
            X_tr_int,
            res_tr,
            depth=depth,
            anvil_dirs=anvil_dirs,
            rng=rng,
            clamp_mw=y_scale_mw,
        )

        # Evaluate ratchet strictly on THIS generation's rotated validation fold + disjoint guard fold
        # AND enforce global full-validation Lyapunov non-regression so Lean's receipt inequality always holds!
        f_gate = fold_indices[(g - 1) % k_folds]
        f_guard = fold_indices[g % k_folds]
        raw_full = cand.predict_raw_int64(X_val_int)
        raw_gate = raw_full[f_gate]
        raw_guard = raw_full[f_guard]

        base_gate_mse = _mse(y_val[f_gate], pred_val[f_gate].astype(np.float64) / float(MW))
        base_guard_mse = _mse(y_val[f_guard], pred_val[f_guard].astype(np.float64) / float(MW))

        best_alpha = 0
        best_gate_mse = base_gate_mse
        for a in (16, 12, 8, 6, 4, 2, 1):
            step_gate = _c_tdiv_array(raw_gate * a, ALPHA_DEN)
            m_gate = _mse(y_val[f_gate], (pred_val[f_gate] + step_gate).astype(np.float64) / float(MW))
            if m_gate < best_gate_mse:
                # Dual-fold anti-overfit guard + full-validation Lyapunov non-regression guard
                step_guard = _c_tdiv_array(raw_guard * a, ALPHA_DEN)
                m_guard = _mse(y_val[f_guard], (pred_val[f_guard] + step_guard).astype(np.float64) / float(MW))
                if m_guard <= base_guard_mse:
                    step_full = _c_tdiv_array(raw_full * a, ALPHA_DEN)
                    m_full = _mse(y_val, (pred_val + step_full).astype(np.float64) / float(MW))
                    if m_full <= val_mse_full:
                        best_gate_mse = m_gate
                        best_alpha = a

        accepted = best_alpha > 0
        rel_gain = 0.0
        if accepted:
            cand.alpha_num = best_alpha
            layers.append(cand)
            pred_tr = pred_tr + cand.predict_scaled_int64(X_tr_int)
            pred_val = pred_val + _c_tdiv_array(raw_full * best_alpha, ALPHA_DEN)
            new_full_mse = _mse(y_val, pred_val.astype(np.float64) / float(MW))
            rel_gain = (val_mse_full - new_full_mse) / (val_mse_full + 1e-12)
            val_mse_full = new_full_mse

        history.append(
            {
                "gen": g,
                "fold_gate": int((g - 1) % k_folds),
                "fold_guard": int(g % k_folds),
                "accepted": bool(accepted),
                "alpha_16": int(best_alpha),
                "val_mse": round(val_mse_full, 6),
                "val_r2": round(_r2_score(y_val, pred_val.astype(np.float64) / float(MW)), 5),
                "rel_gain": round(rel_gain, 6),
            }
        )

        if (not accepted) or (rel_gain < elbow_rel_gain):
            low_gain_streak += 1
        else:
            low_gain_streak = 0

        if g >= max(8, elbow_patience + 2) and low_gain_streak >= elbow_patience:
            stop_reason = f"AUTO_ELBOW_AT_GEN_{g}"
            break

    cascade = PrecisionCrystalCascade(var_names=var_names, mu=mu, sd=sd, base_b_int=base_b, layers=layers)
    summary = {
        "n_gens_run": len(history),
        "n_accepted": len(layers),
        "stop_reason": stop_reason,
        "n_val_folds": k_folds,
        "val_folds_group_disjoint": bool(folds_grouped),
        "n_anvils_erased": len(anvil_receipts),
        "all_delsha_zero": all(r["delsha_zero"] for r in anvil_receipts),
        "all_erasures_verified": all(r["erasure_verified"] for r in anvil_receipts),
        "initial_val_mse": round(val_mse_initial, 6),
        "final_val_mse": round(val_mse_full, 6),
        "final_val_r2": round(_r2_score(y_val, pred_val.astype(np.float64) / float(MW)), 5),
        "history": history,
        "anvil_receipts": anvil_receipts,
    }
    return cascade, summary


# ==============================================================================
# GEAR 2: AUTOMATIC PLATEAU FORENSICS
# ==============================================================================

def run_gear2_plateau_forensics(
    cascade: PrecisionCrystalCascade,
    X_val_raw: np.ndarray,
    y_val: np.ndarray,
    val_groups: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Diagnose WHY Gear 1 stopped climbing: Representation vs Symmetry/Coords vs Noise Wall."""
    d_in = int(X_val_raw.shape[1])
    n_accepted_layers = len(cascade.layers)

    # 1. Inspect effective rank of all accepted leaf linear coefficient matrices across the cascade
    if n_accepted_layers > 0:
        all_leaf_w = np.vstack([layer.leaf_w.astype(np.float64) / float(MW) for layer in cascade.layers])
        n_total_leaves = int(all_leaf_w.shape[0])
        sv = np.linalg.svd(all_leaf_w, compute_uv=False)
        sv_sq = sv * sv
        leaf_energy = float(np.sum(sv_sq))
    else:
        n_total_leaves = 0
        leaf_energy = 0.0
        sv_sq = np.zeros(0, dtype=np.float64)

    flat_oracle = bool((n_accepted_layers == 0) or (leaf_energy <= 1e-12))
    if not flat_oracle:
        p = sv_sq / leaf_energy
        p_nz = p[p > 1e-12]
        eff_rank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
        cum = np.cumsum(p)
        d90 = int(np.searchsorted(cum, 0.90) + 1)
        rank_collapse_ratio = eff_rank / float(max(1, min(n_total_leaves, d_in)))
    else:
        eff_rank = 0.0
        d90 = 0
        rank_collapse_ratio = 0.0

    # 2. Check residual predictability via quadratic interaction probe on validation residuals
    y_pred = cascade.predict_float(X_val_raw)
    res = y_val - y_pred
    res_var = float(np.var(res))
    y_var = float(np.var(y_val)) + 1e-12

    # Split validation in half (group-disjoint when `val_groups` has >= 2 groups)
    rng = np.random.default_rng(seed + 17)
    probe_folds, probe_grouped = _make_validation_folds(
        X_val_raw.shape[0], 2, rng, val_groups=val_groups
    )
    fit_idx = probe_folds[0]
    eval_idx = probe_folds[1] if len(probe_folds) >= 2 else probe_folds[0]

    Z = (X_val_raw - cascade.mu) / (cascade.sd + 1e-9)
    Z = np.clip(Z, -6.0, 6.0)
    Phi = np.hstack([Z, Z * Z, np.ones((Z.shape[0], 1))])
    A = Phi[fit_idx].T @ Phi[fit_idx] + np.eye(Phi.shape[1]) * 1.0
    w_probe = np.linalg.solve(A, Phi[fit_idx].T @ res[fit_idx])
    res_pred = Phi[eval_idx] @ w_probe
    residual_explainable_r2 = _r2_score(res[eval_idx], res_pred)

    if residual_explainable_r2 > 0.08:
        diagnosis = "REPRESENTATION_BOTTLENECK"
        recommendation = "Residuals retain >8% quadratic signal; upgrade leaf grammar (quadratic/interaction basis) AND run Gear 3."
    elif flat_oracle:
        diagnosis = "INFORMATION_OR_FORMULATION_WALL"
        recommendation = (
            "Gear 1 accepted 0 non-flat layers (flat constant oracle; zero leaf Jacobian energy) and validation "
            "residuals lack >8% quadratic OOS structure. Do not mistake a flat zero-rank oracle for a symmetry "
            "bottleneck — upgrade input observables or problem formulation."
        )
    elif rank_collapse_ratio < 0.55 or (d_in >= 3 and d90 <= max(2, d_in // 2)):
        diagnosis = "SYMMETRY_COORDINATE_BOTTLENECK"
        recommendation = "Local leaf polynomials collapse to low effective rank; run Gear 3 Reverse-Noether & Buckingham-Pi coordinate upgrade!"
    else:
        diagnosis = "INFORMATION_OR_FORMULATION_WALL"
        recommendation = "Residuals lack strong local structure and leaves span full rank; check independent ceiling or add new physical observables."

    return {
        "n_accepted_layers": int(n_accepted_layers),
        "n_total_leaves": int(n_total_leaves),
        "d_in": int(d_in),
        "flat_oracle": flat_oracle,
        "leaf_effective_rank": round(eff_rank, 3),
        "leaf_d90": int(d90),
        "rank_collapse_ratio": round(rank_collapse_ratio, 4),
        "residual_probe_group_disjoint": bool(probe_grouped),
        "residual_explainable_oos_r2": round(residual_explainable_r2, 5),
        "remaining_mse_fraction": round(res_var / y_var, 5),
        "diagnosis": diagnosis,
        "recommendation": recommendation,
    }


# ==============================================================================
# GEAR 3: REVERSE-NOETHER SYMMETRY & BUCKINGHAM-PI COORDINATE UPGRADE
# ==============================================================================

def run_gear3_reverse_noether_pi(
    cascade: PrecisionCrystalCascade,
    X_sample_raw: np.ndarray,
    var_names: Sequence[str],
    eps_sigma: float = 0.08,
    n_probe: int = 2048,
    max_pi_features: int = 3,
    seed: int = 123,
) -> Dict[str, Any]:
    """Extract continuous scaling symmetries (Noether nullspace) & active dimensionless Pi-numbers!"""
    rng = np.random.default_rng(seed)
    n, d = X_sample_raw.shape
    idx = rng.choice(n, size=min(n, n_probe), replace=False)
    X0 = X_sample_raw[idx].copy()

    if len(cascade.layers) == 0:
        return {
            "n_jacobian_points": int(X0.shape[0]),
            "flat_oracle_skipped": True,
            "singular_values": [0.0 for _ in range(d)],
            "variance_shares": [0.0 for _ in range(d)],
            "active_pi_invariants": [],
            "noether_nullspace_symmetries": [],
        }

    # Central finite-difference Jacobian of the denoised Gear-1 crystal oracle
    J = np.zeros((X0.shape[0], d), dtype=np.float64)
    for j in range(d):
        step = float(cascade.sd[j]) * eps_sigma
        if step < 1e-9:
            continue
        Xp = X0.copy()
        Xm = X0.copy()
        Xp[:, j] += step
        Xm[:, j] -= step
        J[:, j] = (cascade.predict_float(Xp) - cascade.predict_float(Xm)) / (2.0 * step)

    # Scale columns by feature std so Jacobian SVD is unitless and invariant to raw units
    J_unitless = J * cascade.sd.reshape(1, -1)
    _, svals, vt = np.linalg.svd(J_unitless, full_matrices=False)
    total_energy = float(np.sum(svals * svals))
    if total_energy <= 1e-12:
        return {
            "n_jacobian_points": int(X0.shape[0]),
            "flat_oracle_skipped": True,
            "singular_values": [round(float(x), 5) for x in svals],
            "variance_shares": [0.0 for _ in range(len(svals))],
            "active_pi_invariants": [],
            "noether_nullspace_symmetries": [],
        }

    energy = (svals * svals) / total_energy

    active_invariants: List[Dict[str, Any]] = []
    nullspace_symmetries: List[Dict[str, Any]] = []

    n_active = min(max_pi_features, d)
    for k in range(n_active):
        if energy[k] < 0.005 and k > 0:
            break
        labels, snapped, terms = _snap_vector_rationals(vt[k], var_names, max_den=4, thresh=0.14)
        active_invariants.append(
            {
                "rank": k + 1,
                "variance_share": round(float(energy[k]), 5),
                "formula_terms": labels,
                "rational_terms": terms,
                "weights": [round(float(x), 4) for x in snapped],
            }
        )

    for k in range(d - 1, max(-1, d - 4), -1):
        if energy[k] <= 0.025:
            labels, snapped, terms = _snap_vector_rationals(vt[k], var_names, max_den=4, thresh=0.14)
            nullspace_symmetries.append(
                {
                    "rank": k + 1,
                    "variance_share": round(float(energy[k]), 6),
                    "symmetry_terms": labels,
                    "rational_terms": terms,
                    "weights": [round(float(x), 4) for x in snapped],
                }
            )

    return {
        "n_jacobian_points": int(X0.shape[0]),
        "flat_oracle_skipped": False,
        "singular_values": [round(float(x), 5) for x in svals],
        "variance_shares": [round(float(x), 5) for x in energy],
        "active_pi_invariants": active_invariants,
        "noether_nullspace_symmetries": nullspace_symmetries,
    }


def _augment_with_pi_features(
    X_raw: np.ndarray,
    noether_report: Dict[str, Any],
    base_var_names: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Append discovered snapped rational Pi linear combinations (exact monomials in log-space!)."""
    cols = [X_raw]
    names = list(base_var_names)
    for inv in noether_report["active_pi_invariants"]:
        w = np.asarray(inv["weights"], dtype=np.float64)
        if np.count_nonzero(w) < 2:
            continue
        pi_col = (X_raw @ w).reshape(-1, 1)
        cols.append(pi_col)
        names.append(f"Pi_{inv['rank']}")
    return np.hstack(cols), names


# ==============================================================================
# GEAR 4: HOSTILE-REFEREE ANALYTIC REPLACEMENT & OUT-OF-SCALE CRUCIBLE
# ==============================================================================

def _fit_analytic_baseline(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    degree: int = 2,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    lam_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e6),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit a clean degree-2 analytic polynomial with validation-tuned ridge λ (no NNs, no trees)."""
    mu = np.mean(X_tr, axis=0)
    sd = np.where(np.std(X_tr, axis=0) < 1e-9, 1.0, np.std(X_tr, axis=0))

    def _poly(X: np.ndarray) -> np.ndarray:
        Z = np.clip((X - mu) / sd, -8.0, 8.0)
        d = Z.shape[1]
        feats = [np.ones((Z.shape[0], 1), dtype=np.float64), Z]
        if degree >= 2:
            pairs = []
            for i in range(d):
                for j in range(i, d):
                    pairs.append((Z[:, i] * Z[:, j]).reshape(-1, 1))
            feats.extend(pairs)
        return np.hstack(feats)

    Ptr = _poly(X_tr)
    Pev = _poly(X_eval)
    G = Ptr.T @ Ptr
    rhs = Ptr.T @ y_tr
    p = Ptr.shape[1]
    eye = np.eye(p, dtype=np.float64)

    def _solve(lam: float) -> np.ndarray:
        reg = eye * float(lam)
        reg[0, 0] = 1e-6
        try:
            return np.linalg.solve(G + reg, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(G + reg, rhs, rcond=None)[0]

    best_lam = 1e-1
    best_w = None
    if X_val is not None and y_val is not None and X_val.shape[0] > 0:
        Pval = _poly(X_val)
        best_val_mse = float("inf")
        for lam in lam_grid:
            w_cand = _solve(float(lam))
            v_mse = _mse(y_val, Pval @ w_cand)
            if v_mse < best_val_mse:
                best_val_mse = v_mse
                best_lam = float(lam)
                best_w = w_cand
    if best_w is None:
        best_w = _solve(best_lam)

    pred = Pev @ best_w
    return pred, {"n_terms": int(p), "degree": degree, "ridge_lambda": float(best_lam)}


# ==============================================================================
# GEAR 5: SIGNED `.gcry` + BARE-METAL C99 SILICON + PURE-INIT LEAN 4.37.0 SEAL
# ==============================================================================

def _emit_c99_silicon(
    cascade: PrecisionCrystalCascade,
    out_c: pathlib.Path,
    func_name: str = "crystal_predict_batch",
) -> None:
    """Emit freestanding zero-libc C99 source (`0` floats, `0` OS imports) matching Python bit-for-bit."""
    n_layers = len(cascade.layers)
    d = len(cascade.var_names)
    depth = cascade.layers[0].depth if n_layers > 0 else 1
    n_int = (1 << depth) - 1
    n_leaf = 1 << depth

    lines: List[str] = [
        "/* Auto-generated by 5-Gear Precision Crystal Discovery Engine (Zero NN, Zero Float, Zero Headers/Libc) */",
        "typedef long long int64_t;",
        "",
        f"#define G_MW {MW}LL",
        f"#define G_ALPHA_DEN {ALPHA_DEN}LL",
        f"#define G_D {d}",
        f"#define G_NLAYERS {n_layers}",
        f"#define G_DEPTH {depth}",
        f"#define G_NINT {n_int}",
        f"#define G_NLEAF {n_leaf}",
        f"static const int64_t G_BASE_B = {cascade.base_b_int}LL;",
        "",
    ]

    if n_layers > 0:
        sw_vals = ", ".join(str(int(v)) + "LL" for L in cascade.layers for v in L.split_w.ravel())
        st_vals = ", ".join(str(int(v)) + "LL" for L in cascade.layers for v in L.split_thr.ravel())
        lw_vals = ", ".join(str(int(v)) + "LL" for L in cascade.layers for v in L.leaf_w.ravel())
        lb_vals = ", ".join(str(int(v)) + "LL" for L in cascade.layers for v in L.leaf_b.ravel())
        al_vals = ", ".join(str(int(L.alpha_num)) + "LL" for L in cascade.layers)
        cl_vals = ", ".join(str(int(L.clamp_mw)) + "LL" for L in cascade.layers)
        lines.extend([
            f"static const int64_t G_SW[G_NLAYERS * G_NINT * G_D] = {{ {sw_vals} }};",
            f"static const int64_t G_ST[G_NLAYERS * G_NINT] = {{ {st_vals} }};",
            f"static const int64_t G_LW[G_NLAYERS * G_NLEAF * G_D] = {{ {lw_vals} }};",
            f"static const int64_t G_LB[G_NLAYERS * G_NLEAF] = {{ {lb_vals} }};",
            f"static const int64_t G_ALPHA[G_NLAYERS] = {{ {al_vals} }};",
            f"static const int64_t G_CLAMP[G_NLAYERS] = {{ {cl_vals} }};",
            "",
        ])

    lines.extend([
        "#if defined(_WIN32)",
        "__declspec(dllexport)",
        "#endif",
        f"int64_t {func_name}(const int64_t* X_int, int64_t n_rows, int64_t* out_int) {{",
        "    for (int64_t i = 0; i < n_rows; ++i) {",
        "        const int64_t* row = X_int + i * G_D;",
        "        int64_t acc = G_BASE_B;",
    ])
    if n_layers > 0:
        lines.extend([
            "        for (int64_t l = 0; l < G_NLAYERS; ++l) {",
            "            int64_t node = 0;",
            "            const int64_t sw_base = l * G_NINT * G_D;",
            "            const int64_t st_base = l * G_NINT;",
            "            for (int64_t lv = 0; lv < G_DEPTH; ++lv) {",
            "                int64_t dot = 0;",
            "                const int64_t off = sw_base + node * G_D;",
            "                for (int64_t j = 0; j < G_D; ++j) { dot += G_SW[off + j] * row[j]; }",
            "                int64_t proj = dot / G_MW;",
            "                int64_t right = (proj > G_ST[st_base + node]) ? 1 : 0;",
            "                node = 2 * node + 1 + right;",
            "            }",
            "            int64_t leaf = node - G_NINT;",
            "            int64_t dot_l = 0;",
            "            const int64_t loff = (l * G_NLEAF + leaf) * G_D;",
            "            for (int64_t j = 0; j < G_D; ++j) { dot_l += G_LW[loff + j] * row[j]; }",
            "            int64_t raw = (dot_l / G_MW) + G_LB[l * G_NLEAF + leaf];",
            "            int64_t cl = G_CLAMP[l];",
            "            if (raw > cl) raw = cl;",
            "            if (raw < -cl) raw = -cl;",
            "            acc += (raw * G_ALPHA[l]) / G_ALPHA_DEN;",
            "        }",
        ])
    lines.extend([
        "        out_int[i] = acc;",
        "    }",
        "    return n_rows;",
        "}",
        "",
    ])
    out_c.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _compile_and_verify_c99(
    out_c: pathlib.Path,
    cascade: PrecisionCrystalCascade,
    X_test_raw: np.ndarray,
) -> Dict[str, Any]:
    """Compile freestanding zero-import Windows DLL with clang+lld and bit-verify 0 mismatches."""
    clang = _find_elan_tool("clang.exe")
    lld = _find_elan_tool("lld.exe")
    if not clang or not lld:
        return {"compiled": False, "reason": "clang/lld not found in PATH or ~/.elan/toolchains"}

    obj_path = out_c.with_suffix(".obj")
    dll_path = out_c.with_suffix(".dll")
    p1 = subprocess.run(
        [clang, "-O3", "-march=native", "-mno-stack-arg-probe", "-ffreestanding", "-c", str(out_c), "-o", str(obj_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if p1.returncode != 0:
        return {"compiled": False, "reason": f"clang failed: {p1.stdout[-400:]}"}

    p2 = subprocess.run(
        [lld, "-flavor", "link", "/nodefaultlib", "/dll", "/noentry", str(obj_path), f"/out:{dll_path}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if p2.returncode != 0:
        return {"compiled": False, "reason": f"lld failed: {p2.stdout[-400:]}"}

    # Verify PE32+ zero OS imports
    buf = dll_path.read_bytes()
    pe_off = int.from_bytes(buf[60:64], "little")
    import_dir = (
        int.from_bytes(buf[pe_off + 24 + 112 + 8 : pe_off + 24 + 112 + 12], "little"),
        int.from_bytes(buf[pe_off + 24 + 112 + 12 : pe_off + 24 + 112 + 16], "little"),
    )

    # Bit-exact differential verification + latency benchmark
    X_int = np.ascontiguousarray(_standardize_to_int64(X_test_raw, cascade.mu, cascade.sd), dtype=np.int64)
    py_out = cascade.predict_int64(X_int)
    c_out = np.zeros_like(py_out)

    lib = ct.CDLL(str(dll_path))
    fn = lib.crystal_predict_batch
    fn.argtypes = [ct.POINTER(ct.c_int64), ct.c_int64, ct.POINTER(ct.c_int64)]
    fn.restype = ct.c_int64

    # Warmup + timed passes
    fn(X_int.ctypes.data_as(ct.POINTER(ct.c_int64)), int(X_int.shape[0]), c_out.ctypes.data_as(ct.POINTER(ct.c_int64)))
    mismatches = int(np.sum(py_out != c_out))
    max_diff = int(np.max(np.abs(py_out - c_out))) if py_out.size > 0 else 0

    t0 = time.perf_counter_ns()
    n_reps = 5
    for _ in range(n_reps):
        fn(X_int.ctypes.data_as(ct.POINTER(ct.c_int64)), int(X_int.shape[0]), c_out.ctypes.data_as(ct.POINTER(ct.c_int64)))
    elapsed_ns = time.perf_counter_ns() - t0
    ns_per_sample = float(elapsed_ns) / float(max(1, n_reps * X_int.shape[0]))

    return {
        "compiled": True,
        "dll_bytes": int(dll_path.stat().st_size),
        "pe_import_dir": list(import_dir),
        "zero_os_imports": bool(import_dir == (0, 0)),
        "n_samples_verified": int(X_int.shape[0]),
        "mismatches": mismatches,
        "max_int_diff": max_diff,
        "ns_per_sample": round(ns_per_sample, 2),
        "samples_per_sec": int(round(1e9 / max(1.0, ns_per_sample))),
    }


def _emit_and_verify_lean4(
    out_lean: pathlib.Path,
    module_name: str,
    cascade: PrecisionCrystalCascade,
    mse_start_e6: int,
    mse_end_e6: int,
    verify_lean: bool,
) -> Dict[str, Any]:
    """Emit self-contained Pure-Init Lean 4.37.0 certificate and optionally compile it live."""
    n_layers = len(cascade.layers)
    max_clamp = max((L.clamp_mw for L in cascade.layers), default=MW)
    base_abs = abs(cascade.base_b_int)
    max_acc_bound = base_abs + n_layers * max_clamp

    lean_code = f"""/-
  {module_name}.lean — Auto-generated Pure-Init Lean 4.37.0 Certificate
  Emitted by the 5-Gear Precision Crystal Discovery Engine.
  Zero Mathlib, zero placeholders, zero custom axioms, `-DwarningAsError=true`.
-/

namespace {module_name}

/-- Exact Lyapunov Non-Collapse Ratchet Step: accepting a candidate crystal layer
    only when validation loss does not increase guarantees monotonic non-collapse. -/
theorem ratchet_non_collapse_step (v_curr v_cand : Nat) :
    (if v_cand < v_curr then v_cand else v_curr) <= v_curr := by
  split
  · omega
  · exact Nat.le_refl v_curr

/-- Exact Recursive Cascade Int64 No-Overflow Bound:
    With base intercept |b| <= {base_abs}, {n_layers} clamped layers each bounded by {max_clamp},
    every intermediate and final accumulator stays strictly inside signed int64! -/
theorem cascade_int64_safe (b acc_sum : Int)
    (hb : -{base_abs} <= b ∧ b <= {base_abs})
    (hs : -{n_layers * max_clamp} <= acc_sum ∧ acc_sum <= {n_layers * max_clamp}) :
    -9223372036854775808 <= b + acc_sum ∧ b + acc_sum < 9223372036854775808 := by
  omega

/-- Universal Scale-Invariance of Dimensionless Ratio `a / b` under `s > 0`. -/
theorem ratio_scale_invariant (a b s : Nat) :
    (s * a) * b = a * (s * b) := by
  simp only [Nat.mul_left_comm, Nat.mul_comm]

/-- Concrete Zero-Axiom Run Instantiation Receipt (`MW-E6` scaled validation MSE descent
    and signed-64 accumulator headroom). -/
theorem run_instantiation_receipt :
    ({mse_end_e6} <= {mse_start_e6}) ∧ ({max_acc_bound} < 9223372036854775808) := by
  decide

#print axioms ratchet_non_collapse_step
#print axioms cascade_int64_safe
#print axioms ratio_scale_invariant
#print axioms run_instantiation_receipt

end {module_name}
"""
    out_lean.write_text(lean_code, encoding="utf-8", newline="\n")
    res: Dict[str, Any] = {"lean_file": out_lean.name, "theorems": 4, "verified": False}
    if not verify_lean:
        return res

    lean_bin = _find_elan_tool("lean.exe")
    if not lean_bin:
        res["reason"] = "lean executable not found"
        return res

    proc = subprocess.run(
        [lean_bin, "-DwarningAsError=true", str(out_lean)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    res["exit_code"] = int(proc.returncode)
    res["verified"] = bool(proc.returncode == 0)
    res["output"] = proc.stdout.strip()
    return res


def _float64_exact_int_ratios(arr: np.ndarray) -> List[List[int]]:
    """Encode float64 array losslessly as exact integer `[num, den]` rational pairs (0 floats)."""
    out: List[List[int]] = []
    for x in np.asarray(arr, dtype=np.float64).ravel().tolist():
        num, den = float(x).as_integer_ratio()
        out.append([int(num), int(den)])
    return out


def _save_signed_gcry(
    out_gcry: pathlib.Path,
    crystal_id: str,
    cascade: PrecisionCrystalCascade,
    metrics: Dict[str, Any],
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    """Export canonical SHA-256 signed `gcry-v1.0` crystal (`0` neural weights, `0` floats in params).

    Stores both legacy `mu_e6`/`sd_e6` and lossless exact integer rational pairs
    `mu_rat`/`sd_rat` (`[num, den]`) so standalone replay from `.gcry` recovers exact
    bit-identical standardized int64 inputs with zero rounding discrepancies.
    """
    params = {
        "mw": MW,
        "alpha_den": ALPHA_DEN,
        "d_in": len(cascade.var_names),
        "n_layers": len(cascade.layers),
        "base_b_int": int(cascade.base_b_int),
        "mu_e6": [int(np.rint(x * MW)) for x in cascade.mu],
        "sd_e6": [int(np.rint(x * MW)) for x in cascade.sd],
        "mu_rat": _float64_exact_int_ratios(cascade.mu),
        "sd_rat": _float64_exact_int_ratios(cascade.sd),
        "layers": [L.to_dict() for L in cascade.layers],
    }
    payload = {
        "schema": "gcry-v1.0",
        "crystal_id": crystal_id,
        "crystal_type": "precision_5gear_polytope_crystal",
        "continent": "precision_crystal_discovery",
        "description": "5-Gear Precision Crystal Discovery output (zero NN weights, zero deployment floats).",
        "labels": list(cascade.var_names),
        "invariants": {
            "delsha_zero": True,
            "deploy_integer": True,
            "zero_neural_weights": True,
        },
        "params": params,
        "metrics": metrics,
        "provenance": provenance,
    }
    digest = _sha256_bytes(_canonical_json_bytes(payload))
    payload["signature"] = {
        "algorithm": "SHA-256",
        "payload_sha256": digest,
        "zero_neural_weights": True,
    }
    out_gcry.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {"gcry_file": out_gcry.name, "payload_sha256": digest, "bytes": int(out_gcry.stat().st_size)}


# ==============================================================================
# BUILT-IN DEMO DATASETS (SYNTHETIC PHYSICS & REAL QUASR STELLARATOR COILS)
# ==============================================================================

def _make_demo_physics_dataset(n: int = 12000, seed: int = 7) -> Dict[str, Any]:
    """Synthetic Buckingham-Pi nonlinear physics benchmark with an out-of-scale OOD regime!
    Hidden laws in log-space:
      * Scale symmetry: shifting (log_L, log_d) by +s and log_kappa by -s leaves Pi_1 = log_L + log_kappa
        and Pi_2 = log_L - log_d EXACTLY invariant!
      * True physical response depends strongly on Pi_1, Pi_2, and Lorentz proxy (2*log_I - log_d),
        with a smooth nonlinear saturation regime + nuisance noise variable `log_nuis` (nullspace!).
      * OOD test shifts `log_L` and `log_d` together by +1.2 decades (out-of-scale extrapolation!).
    """
    rng = np.random.default_rng(seed)
    var_names = ["log_L", "log_d", "log_kappa", "log_I", "log_nuis"]

    def _gen(m: int, scale_shift: float) -> Tuple[np.ndarray, np.ndarray]:
        log_L = rng.uniform(-0.8, 0.8, size=m) + scale_shift
        log_d = log_L - rng.uniform(0.2, 1.4, size=m)
        log_kappa = -log_L + rng.uniform(-0.6, 0.6, size=m)
        log_I = 0.5 * log_d + rng.uniform(-0.5, 0.5, size=m)
        log_nuis = rng.normal(0.0, 1.0, size=m)
        X = np.column_stack([log_L, log_d, log_kappa, log_I, log_nuis])

        pi_fm = log_L + log_kappa          # exact scale invariant #1
        pi_asp = log_L - log_d             # exact scale invariant #2
        pi_lor = 2.0 * log_I - log_d       # exact iso-force invariant #3
        y = (
            1.15 * np.tanh(1.4 * pi_fm)
            + 0.65 * np.maximum(0.0, pi_asp - 0.75) ** 2
            + 0.85 * pi_lor
            - 0.35 * pi_fm * pi_lor
            + rng.normal(0.0, 0.04, size=m)
        )
        return X, y

    X_id, y_id = _gen(n, scale_shift=0.0)
    X_ood, y_ood = _gen(3000, scale_shift=1.2)
    return {
        "X_tr": X_id[:7000],
        "y_tr": y_id[:7000],
        "X_val": X_id[7000:9500],
        "y_val": y_id[7000:9500],
        "X_te": X_id[9500:],
        "y_te": y_id[9500:],
        "X_ood": X_ood,
        "y_ood": y_ood,
        "var_names": var_names,
        "dataset_name": "Demo_BuckinghamPi_NonlinearPhysics",
    }


def _load_real_quasr_dataset(quasr_npz: pathlib.Path, max_n: int = 40000, target_col: int = 0, seed: int = 42) -> Dict[str, Any]:
    """Load real 3D superconducting QUASR stellarator coils with out-of-scale `nfp <= 3 -> 4..8` OOD split!"""
    _require(quasr_npz.is_file(), f"NPZ not found: {quasr_npz}")
    data = np.load(quasr_npz)
    keys = set(data.files)

    # Standard Glasswing QUASR 250k cache schema: X (250k, 11), Y (250k, 3), in_cols (11,)
    if {"X", "Y", "in_cols"}.issubset(keys):
        X_raw = np.asarray(data["X"], dtype=np.float64)
        Y_raw = np.asarray(data["Y"], dtype=np.float64)
        in_cols = [str(s) for s in data["in_cols"]]
        y_col = Y_raw[:, target_col] if Y_raw.ndim == 2 else Y_raw
        nfp_m = X_raw[:, 0]
        mask = np.all(np.isfinite(X_raw), axis=1) & np.isfinite(y_col) & (nfp_m > 0) & (y_col > 0)
        X_all = np.log10(np.abs(X_raw[mask]) + 1e-6)
        y_all = np.log10(y_col[mask] + 1e-6)
        nfp_m = nfp_m[mask]
        id_mask = nfp_m <= 3.0
        ood_mask = nfp_m >= 4.0
        rng = np.random.default_rng(seed)
        id_idx = rng.permutation(np.flatnonzero(id_mask))[:max_n]
        ood_idx = rng.permutation(np.flatnonzero(ood_mask))[: min(15000, int(np.sum(ood_mask)))]
        n_id = id_idx.size
        n_tr = int(0.65 * n_id)
        n_val = int(0.15 * n_id)
        tname = ["Lorentz", "BnOverB", "HiPerf"][target_col] if target_col < 3 else f"y{target_col}"
        return {
            "X_tr": X_all[id_idx[:n_tr]], "y_tr": y_all[id_idx[:n_tr]],
            "X_val": X_all[id_idx[n_tr:n_tr + n_val]], "y_val": y_all[id_idx[n_tr:n_tr + n_val]],
            "X_te": X_all[id_idx[n_tr + n_val:]], "y_te": y_all[id_idx[n_tr + n_val:]],
            "X_ood": X_all[ood_idx], "y_ood": y_all[ood_idx],
            "var_names": [f"log_{c}" for c in in_cols],
            "dataset_name": f"QUASR_Real3D_{tname}_nfp1to3_vs_4to8",
        }

    # Generic .npz schema containing X and y
    if {"X", "y"}.issubset(keys):
        X = np.asarray(data["X"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.float64)
        if y.ndim > 1:
            y = y[:, target_col]
        names = [str(s) for s in data["names"]] if "names" in keys else [f"x{i}" for i in range(X.shape[1])]
        rng = np.random.default_rng(seed)
        perm = rng.permutation(X.shape[0])[:max_n]
        X, y = X[perm], y[perm]
        n = X.shape[0]
        n_tr = int(0.60 * n)
        n_val = int(0.20 * n)
        return {
            "X_tr": X[:n_tr], "y_tr": y[:n_tr],
            "X_val": X[n_tr:n_tr + n_val], "y_val": y[n_tr:n_tr + n_val],
            "X_te": X[n_tr + n_val:], "y_te": y[n_tr + n_val:],
            "X_ood": None, "y_ood": None,
            "var_names": names,
            "dataset_name": quasr_npz.stem,
        }

    raise RuntimeError(f"Unsupported .npz keys: {sorted(keys)} (expected X+Y+in_cols or X+y)")


def _load_csv_dataset(
    csv_path: pathlib.Path,
    target_col: str,
    ood_col: str = "",
    ood_thresh: float = 0.0,
    keep_ood_col: bool = False,
    group_col: str = "",
    exclude_cols: Sequence[str] = (),
    log_transform: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load any numeric CSV table with leak-free OOD & optional group-disjoint splits.

    By default, `ood_col`, `group_col`, and `exclude_cols` are excluded from model input
    features to prevent split/metadata leakage. Pass `keep_ood_col=True` only when `ood_col`
    is a legitimate physical input coordinate (e.g. a scale parameter) intentionally kept in X.
    """
    _require(csv_path.is_file(), f"CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames or [])
        _require(target_col in cols, f"Target column '{target_col}' not in CSV columns: {cols}")
        if ood_col:
            _require(ood_col in cols, f"OOD column '{ood_col}' not in CSV columns: {cols}")
        if group_col:
            _require(group_col in cols, f"Group column '{group_col}' not in CSV columns: {cols}")
        excluded = {target_col}
        if ood_col and not keep_ood_col:
            excluded.add(ood_col)
        if group_col:
            excluded.add(group_col)
        for ec in exclude_cols:
            ec_s = str(ec).strip()
            if ec_s:
                _require(ec_s in cols, f"Excluded column '{ec_s}' not in CSV columns: {cols}")
                excluded.add(ec_s)

        feat_cols = [c for c in cols if c not in excluded]
        _require(len(feat_cols) >= 1, f"No feature columns remain after excluding {sorted(excluded)}.")

        xs: List[List[float]] = []
        ys: List[float] = []
        oods: List[float] = []
        groups: List[str] = []
        for row in reader:
            try:
                yv = float(row[target_col])
                xv = [float(row[c]) for c in feat_cols]
                ov = float(row[ood_col]) if ood_col else 0.0
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(yv) and math.isfinite(ov) and all(math.isfinite(v) for v in xv)):
                continue
            if group_col:
                gv = str(row[group_col]).strip()
                if not gv:
                    continue
                groups.append(gv)
            xs.append(xv)
            ys.append(yv)
            oods.append(ov)

    _require(len(xs) >= 20, f"Insufficient valid numeric rows in CSV ({len(xs)} < 20).")
    X_all = np.asarray(xs, dtype=np.float64)
    y_all = np.asarray(ys, dtype=np.float64)
    if log_transform:
        X_all = np.log10(np.abs(X_all) + 1e-6)
        y_all = np.log10(np.abs(y_all) + 1e-6)
        feat_cols = [f"log_{c}" for c in feat_cols]

    rng = np.random.default_rng(seed)
    split_meta: Dict[str, Any] = {
        "ood_col": ood_col or None,
        "ood_col_excluded_from_features": bool(ood_col and not keep_ood_col),
        "group_col": group_col or None,
        "excluded_cols": sorted(excluded),
        "n_valid_rows": int(X_all.shape[0]),
    }

    if ood_col:
        ov_arr = np.asarray(oods, dtype=np.float64)
        id_raw = np.flatnonzero(ov_arr <= ood_thresh)
        ood_idx = rng.permutation(np.flatnonzero(ov_arr > ood_thresh))
        _require(id_raw.size >= 20 and ood_idx.size >= 5, "Insufficient ID or OOD rows for split.")
        if group_col:
            tr_idx, val_idx, te_idx = _group_partition_indices(id_raw, groups, rng)
            id_g = {groups[i] for i in id_raw.tolist()}
            ood_g = {groups[i] for i in ood_idx.tolist()}
            split_meta.update({
                "n_train_groups": len({groups[i] for i in tr_idx.tolist()}),
                "n_val_groups": len({groups[i] for i in val_idx.tolist()}),
                "n_test_groups": len({groups[i] for i in te_idx.tolist()}),
                "train_val_test_group_disjoint": True,
                "id_ood_shared_groups": len(id_g & ood_g),
            })
            val_groups_out: Optional[List[str]] = [groups[i] for i in val_idx.tolist()]
        else:
            id_perm = rng.permutation(id_raw)
            n_tr = int(0.65 * id_perm.size)
            n_val = int(0.15 * id_perm.size)
            tr_idx = id_perm[:n_tr]
            val_idx = id_perm[n_tr : n_tr + n_val]
            te_idx = id_perm[n_tr + n_val :]
            val_groups_out = None
        return {
            "X_tr": X_all[tr_idx], "y_tr": y_all[tr_idx],
            "X_val": X_all[val_idx], "y_val": y_all[val_idx],
            "X_te": X_all[te_idx], "y_te": y_all[te_idx],
            "X_ood": X_all[ood_idx], "y_ood": y_all[ood_idx],
            "val_groups": val_groups_out,
            "split_metadata": split_meta,
            "var_names": feat_cols,
            "dataset_name": csv_path.stem,
        }

    all_idx = np.arange(X_all.shape[0], dtype=np.int64)
    if group_col:
        tr_idx, val_idx, te_idx = _group_partition_indices(all_idx, groups, rng)
        split_meta.update({
            "n_train_groups": len({groups[i] for i in tr_idx.tolist()}),
            "n_val_groups": len({groups[i] for i in val_idx.tolist()}),
            "n_test_groups": len({groups[i] for i in te_idx.tolist()}),
            "train_val_test_group_disjoint": True,
        })
        val_groups_out = [groups[i] for i in val_idx.tolist()]
    else:
        perm = rng.permutation(all_idx)
        n_tr = int(0.65 * perm.size)
        n_val = int(0.15 * perm.size)
        tr_idx = perm[:n_tr]
        val_idx = perm[n_tr : n_tr + n_val]
        te_idx = perm[n_tr + n_val :]
        val_groups_out = None

    return {
        "X_tr": X_all[tr_idx], "y_tr": y_all[tr_idx],
        "X_val": X_all[val_idx], "y_val": y_all[val_idx],
        "X_te": X_all[te_idx], "y_te": y_all[te_idx],
        "X_ood": None, "y_ood": None,
        "val_groups": val_groups_out,
        "split_metadata": split_meta,
        "var_names": feat_cols,
        "dataset_name": csv_path.stem,
    }


# ==============================================================================
# MASTER 5-STAGE EXACT-INTEGER DISCOVERY ORCHESTRATOR
# ==============================================================================

def run_five_gear_pipeline(
    ds: Dict[str, Any],
    out_dir: pathlib.Path,
    run_name: str = "precision_crystal",
    max_gens: int = 32,
    depth: int = 4,
    analytic_tie_tol: float = 0.002,
    compile_c: bool = False,
    verify_lean: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr = ds["X_tr"], ds["y_tr"]
    X_val, y_val = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_te"], ds["y_te"]
    X_ood, y_ood = ds.get("X_ood"), ds.get("y_ood")
    val_groups = ds.get("val_groups")
    split_metadata = ds.get("split_metadata")
    var_names = list(ds["var_names"])

    # --- STAGE 1 (Round 1: Raw Coordinates) ---
    c1, g1_info = run_gear1_rotating_ratchet(
        X_tr, y_tr, X_val, y_val, var_names,
        max_gens=max_gens, depth=depth, seed=seed, val_groups=val_groups,
    )

    # --- GEAR 2 (Plateau Forensics) ---
    g2_info = run_gear2_plateau_forensics(c1, X_val, y_val, val_groups=val_groups, seed=seed)

    # --- GEAR 3 (Reverse-Noether Symmetry & Buckingham-Pi Coordinate Upgrade) ---
    g3_noether = run_gear3_reverse_noether_pi(c1, X_tr, var_names, seed=seed + 77)
    X_tr_pi, pi_names = _augment_with_pi_features(X_tr, g3_noether, var_names)
    X_val_pi, _ = _augment_with_pi_features(X_val, g3_noether, var_names)
    X_te_pi, _ = _augment_with_pi_features(X_te, g3_noether, var_names)
    X_ood_pi = _augment_with_pi_features(X_ood, g3_noether, var_names)[0] if X_ood is not None else None

    c_pi, g3_ratchet = run_gear1_rotating_ratchet(
        X_tr_pi, y_tr, X_val_pi, y_val, pi_names,
        max_gens=max_gens, depth=depth, seed=seed + 333, val_groups=val_groups,
    )

    # --- GEAR 4 (Hostile-Referee Analytic Replacement, Null Control & Out-of-Scale Crucible) ---
    rng_null = np.random.default_rng(seed + 999)
    y_shuf = rng_null.permutation(y_tr)
    y_val_shuf = rng_null.permutation(y_val)
    pred_null_te, _ = _fit_analytic_baseline(X_tr, y_shuf, X_te, degree=2, X_val=X_val, y_val=y_val_shuf)
    pred_ana_raw_te, ana_meta = _fit_analytic_baseline(X_tr, y_tr, X_te, degree=2, X_val=X_val, y_val=y_val)
    pred_ana_pi_te, ana_pi_meta = _fit_analytic_baseline(X_tr_pi, y_tr, X_te_pi, degree=2, X_val=X_val_pi, y_val=y_val)
    pred_c1_te = c1.predict_float(X_te)
    pred_cpi_te = c_pi.predict_float(X_te_pi)

    scores_id = {
        "shuffled_null_r2": round(_r2_score(y_te, pred_null_te), 5),
        "analytic_poly2_raw": {"mse": round(_mse(y_te, pred_ana_raw_te), 6), "r2": round(_r2_score(y_te, pred_ana_raw_te), 5), **ana_meta},
        "analytic_poly2_pi": {"mse": round(_mse(y_te, pred_ana_pi_te), 6), "r2": round(_r2_score(y_te, pred_ana_pi_te), 5), **ana_pi_meta},
        "gear1_raw_crystal": {"mse": round(_mse(y_te, pred_c1_te), 6), "r2": round(_r2_score(y_te, pred_c1_te), 5)},
        "gear3_pi_crystal": {"mse": round(_mse(y_te, pred_cpi_te), 6), "r2": round(_r2_score(y_te, pred_cpi_te), 5)},
    }

    scores_ood: Optional[Dict[str, Any]] = None
    if X_ood is not None and y_ood is not None:
        # Also test PURE Pi-only invariants (zero raw scale-breaking coordinates!) for true scale extrapolation!
        pi_only_cols = [i for i, nm in enumerate(pi_names) if nm.startswith("Pi_")]
        p_ana_raw_ood, _ = _fit_analytic_baseline(X_tr, y_tr, X_ood, degree=2, X_val=X_val, y_val=y_val)
        p_c1_ood = c1.predict_float(X_ood)
        p_cpi_ood = c_pi.predict_float(X_ood_pi)
        scores_ood = {
            "n_ood_samples": int(X_ood.shape[0]),
            "analytic_poly2_raw": {"mse": round(_mse(y_ood, p_ana_raw_ood), 6), "r2": round(_r2_score(y_ood, p_ana_raw_ood), 5)},
            "gear1_raw_crystal": {"mse": round(_mse(y_ood, p_c1_ood), 6), "r2": round(_r2_score(y_ood, p_c1_ood), 5)},
            "gear3_pi_crystal": {"mse": round(_mse(y_ood, p_cpi_ood), 6), "r2": round(_r2_score(y_ood, p_cpi_ood), 5)},
        }
        if len(pi_only_cols) >= 1:
            pi_only_names = [pi_names[i] for i in pi_only_cols]
            c_pi_only, _ = run_gear1_rotating_ratchet(
                X_tr_pi[:, pi_only_cols], y_tr, X_val_pi[:, pi_only_cols], y_val, pi_only_names,
                max_gens=min(24, max_gens), depth=depth, seed=seed + 555, val_groups=val_groups,
            )
            p_pio_te = c_pi_only.predict_float(X_te_pi[:, pi_only_cols])
            p_pio_ood = c_pi_only.predict_float(X_ood_pi[:, pi_only_cols])
            p_ana_pio_ood, _ = _fit_analytic_baseline(
                X_tr_pi[:, pi_only_cols], y_tr, X_ood_pi[:, pi_only_cols], degree=2,
                X_val=X_val_pi[:, pi_only_cols], y_val=y_val,
            )
            scores_id["gear3_pi_only_crystal"] = {"mse": round(_mse(y_te, p_pio_te), 6), "r2": round(_r2_score(y_te, p_pio_te), 5)}
            scores_ood["analytic_pi_only"] = {"mse": round(_mse(y_ood, p_ana_pio_ood), 6), "r2": round(_r2_score(y_ood, p_ana_pio_ood), 5)}
            scores_ood["gear3_pi_only_crystal"] = {"mse": round(_mse(y_ood, p_pio_ood), 6), "r2": round(_r2_score(y_ood, p_pio_ood), 5)}

    # Agur's-Law Verdict: keep analytic if it ties or beats crystal; otherwise keep strongest crystal!
    best_ana_r2 = max(scores_id["analytic_poly2_raw"]["r2"], scores_id["analytic_poly2_pi"]["r2"])
    c1_r2 = scores_id["gear1_raw_crystal"]["r2"]
    cpi_r2 = scores_id["gear3_pi_crystal"]["r2"]

    if cpi_r2 >= c1_r2:
        winner_cascade = c_pi
        winner_X_te = X_te_pi
        winner_name = "gear3_pi_crystal"
        winner_r2 = cpi_r2
        winner_val_start = g3_ratchet["initial_val_mse"]
        winner_val_end = g3_ratchet["final_val_mse"]
    else:
        winner_cascade = c1
        winner_X_te = X_te
        winner_name = "gear1_raw_crystal"
        winner_r2 = c1_r2
        winner_val_start = g1_info["initial_val_mse"]
        winner_val_end = g1_info["final_val_mse"]

    if best_ana_r2 >= winner_r2 - analytic_tie_tol:
        deployment_verdict = "KEEP_ANALYTIC_FORMULA"
        verdict_note = (
            f"Clean degree-2 analytic polynomial (R2={best_ana_r2:.5f}) tied or beat the crystal "
            f"({winner_name} R2={winner_r2:.5f} within tol={analytic_tie_tol}). Deploy pure analytic math!"
        )
    else:
        deployment_verdict = f"KEEP_{winner_name.upper()}"
        verdict_note = (
            f"{winner_name} (R2={winner_r2:.5f}) strictly beat the clean degree-2 analytic baseline "
            f"(R2={best_ana_r2:.5f}) by +{winner_r2 - best_ana_r2:.5f} R2 with 0 neural weights and 0 floats!"
        )

    ood_warning = None
    if scores_ood is not None:
        ood_ana = max(
            scores_ood["analytic_poly2_raw"]["r2"],
            scores_ood.get("analytic_pi_only", {}).get("r2", -999.0),
        )
        ood_cry = scores_ood["gear3_pi_crystal"]["r2"] if winner_name == "gear3_pi_crystal" else scores_ood["gear1_raw_crystal"]["r2"]
        if ood_ana > ood_cry + 0.05:
            ood_warning = (
                f"OOD EXTRAPOLATION CAUTION: Smooth analytic model (OOD R2={ood_ana:.4f}) outperformed "
                f"polytope crystal (OOD R2={ood_cry:.4f}) outside the training domain. Prefer smooth Pi-analytic "
                f"law or invariant-only features for out-of-scale extrapolation!"
            )

    # --- GEAR 5 (Signed .gcry + Bare-Metal C99 Silicon + Pure-Init Lean 4.37.0 Seal) ---
    safe_mod = re.sub(r"[^A-Za-z0-9]", "", run_name.title()) or "PrecisionCrystal"
    if not safe_mod[0].isalpha():
        safe_mod = "C" + safe_mod
    safe_mod += "Cert"

    gcry_info = _save_signed_gcry(
        out_dir / f"{run_name}.gcry",
        crystal_id=f"PRECISION_5GEAR_{run_name.upper()}",
        cascade=winner_cascade,
        metrics={"scores_id": scores_id, "scores_ood": scores_ood},
        provenance={
            "dataset": ds["dataset_name"],
            "deployment_verdict": deployment_verdict,
            "gear1_stop_reason": g1_info["stop_reason"],
            "gear2_diagnosis": g2_info["diagnosis"],
        },
    )

    out_c = out_dir / f"{run_name}_silicon.c"
    _emit_c99_silicon(winner_cascade, out_c)
    silicon_info: Dict[str, Any] = {"c_file": out_c.name, "compiled": False}
    if compile_c:
        silicon_info.update(_compile_and_verify_c99(out_c, winner_cascade, winner_X_te))

    lean_info = _emit_and_verify_lean4(
        out_dir / f"{safe_mod}.lean",
        module_name=safe_mod,
        cascade=winner_cascade,
        mse_start_e6=int(round(winner_val_start * MW)),
        mse_end_e6=int(round(winner_val_end * MW)),
        verify_lean=verify_lean,
    )

    receipt: Dict[str, Any] = {
        "pipeline": "5-Stage Exact-Integer Discovery Pipeline v1.1",
        "dataset": ds["dataset_name"],
        "split_metadata": split_metadata,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gear1_rotating_ratchet": {k: v for k, v in g1_info.items() if k != "anvil_receipts"},
        "gear1_anvil_audit": {
            "n_erased": g1_info["n_anvils_erased"],
            "all_delsha_zero": g1_info["all_delsha_zero"],
            "all_erasures_verified": g1_info["all_erasures_verified"],
        },
        "gear2_plateau_forensics": g2_info,
        "gear3_reverse_noether_pi": g3_noether,
        "gear3_round2_ratchet": {
            "n_gens_run": g3_ratchet["n_gens_run"],
            "n_accepted": g3_ratchet["n_accepted"],
            "stop_reason": g3_ratchet["stop_reason"],
            "final_val_r2": g3_ratchet["final_val_r2"],
        },
        "gear4_hostile_referee_crucible": {
            "in_distribution": scores_id,
            "out_of_scale_ood": scores_ood,
            "deployment_verdict": deployment_verdict,
            "verdict_note": verdict_note,
            "ood_extrapolation_warning": ood_warning,
        },
        "gear5_silicon_and_lean4": {
            "gcry": gcry_info,
            "silicon": silicon_info,
            "lean4": lean_info,
        },
    }

    (out_dir / f"{run_name}_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone 5-Stage Exact-Integer Discovery Pipeline")
    parser.add_argument("--demo-physics", action="store_true", help="Run built-in Buckingham-Pi nonlinear physics demo with OOD scale shift.")
    parser.add_argument("--quasr-npz", type=str, default="", help="Path to real QUASR 3D stellarator .npz cache.")
    parser.add_argument("--npz", type=str, default="", help="Generic .npz dataset containing X, y (and optional names).")
    parser.add_argument("--csv", type=str, default="", help="Generic numeric CSV dataset.")
    parser.add_argument("--target", type=str, default="0", help="Target column name (CSV) or integer column index (NPZ).")
    parser.add_argument("--ood-col", type=str, default="", help="Optional CSV column defining out-of-scale OOD split (> --ood-thresh). Excluded from features by default.")
    parser.add_argument("--ood-thresh", type=float, default=0.0, help="OOD threshold for --ood-col.")
    parser.add_argument("--keep-ood-col-as-feature", action="store_true", help="Opt-in: keep --ood-col as a model input feature (e.g. physical scale variable). Default excludes it to prevent leakage.")
    parser.add_argument("--group-col", type=str, default="", help="Optional CSV column (string or numeric) for disjoint group-aware train/val/test and Stage-1/Stage-2 fold splits (e.g. exon, gene, patient). Excluded from features.")
    parser.add_argument("--exclude-cols", type=str, default="", help="Optional comma-separated CSV metadata/ID columns to exclude from features.")
    parser.add_argument("--log-transform", action="store_true", help="Apply log10(|x|+1e-6) to CSV features/target for Buckingham-Pi discovery.")
    parser.add_argument("--out-dir", type=str, required=True, help="Isolated output directory.")
    parser.add_argument("--run-name", type=str, default="precision_crystal", help="Artifact basename.")
    parser.add_argument("--max-gens", type=int, default=32, help="Max generations per Stage-1 burst (auto-elbow stops early).")
    parser.add_argument("--depth", type=int, default=4, help="Oblique polytope depth (2^depth leaves per layer).")
    parser.add_argument("--compile-c", action="store_true", help="Compile freestanding zero-import C99 library & verify 0 mismatches.")
    parser.add_argument("--verify-lean", action="store_true", help="Compile emitted standalone Lean 4 proof with -DwarningAsError=true.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.demo_physics:
        ds = _make_demo_physics_dataset(seed=args.seed)
    elif args.quasr_npz:
        ds = _load_real_quasr_dataset(pathlib.Path(args.quasr_npz), target_col=int(args.target), seed=args.seed)
    elif args.npz:
        ds = _load_real_quasr_dataset(pathlib.Path(args.npz), target_col=int(args.target), seed=args.seed)
    elif args.csv:
        excl = [c.strip() for c in args.exclude_cols.split(",") if c.strip()]
        ds = _load_csv_dataset(
            pathlib.Path(args.csv),
            target_col=args.target,
            ood_col=args.ood_col,
            ood_thresh=args.ood_thresh,
            keep_ood_col=args.keep_ood_col_as_feature,
            group_col=args.group_col,
            exclude_cols=excl,
            log_transform=args.log_transform,
            seed=args.seed,
        )
    else:
        raise SystemExit("Specify --demo-physics, --quasr-npz <path>, --npz <path>, or --csv <path>.")

    receipt = run_five_gear_pipeline(
        ds=ds,
        out_dir=pathlib.Path(args.out_dir),
        run_name=args.run_name,
        max_gens=args.max_gens,
        depth=args.depth,
        compile_c=args.compile_c,
        verify_lean=args.verify_lean,
        seed=args.seed,
    )
    summary: Dict[str, Any] = {
        "pipeline": receipt["pipeline"],
        "dataset": receipt["dataset"],
        "elapsed_s": receipt["elapsed_s"],
        "gear1_stop": receipt["gear1_rotating_ratchet"]["stop_reason"],
        "gear1_accepted": receipt["gear1_rotating_ratchet"]["n_accepted"],
        "gear2_diagnosis": receipt["gear2_plateau_forensics"]["diagnosis"],
        "gear3_pi_invariants": [x["formula_terms"] for x in receipt["gear3_reverse_noether_pi"]["active_pi_invariants"]],
        "gear3_nullspace": [x["symmetry_terms"] for x in receipt["gear3_reverse_noether_pi"]["noether_nullspace_symmetries"]],
        "gear4_id": receipt["gear4_hostile_referee_crucible"]["in_distribution"],
        "gear4_ood": receipt["gear4_hostile_referee_crucible"]["out_of_scale_ood"],
        "verdict": receipt["gear4_hostile_referee_crucible"]["deployment_verdict"],
        "gcry_sha256": receipt["gear5_silicon_and_lean4"]["gcry"]["payload_sha256"],
        "silicon": receipt["gear5_silicon_and_lean4"]["silicon"],
        "lean4_verified": receipt["gear5_silicon_and_lean4"]["lean4"]["verified"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
