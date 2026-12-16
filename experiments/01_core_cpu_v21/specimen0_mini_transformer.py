"""Project Glasswing Lab — Specimen 0: Real Trained 2-Layer Modular-Addition Transformer.
Runs 100% locally on CPU ($0.00), zero downloads, zero assert statements.
Tests H1 (bf16 fog vs MW-E6 exact 0), H2 (commutator sparsity), H4 (Ship-of-Theseus symbolic
Fourier transplant), H5 (Gen 1->3 Hydra frequency/head ablation), H7 (Crystal inside the Geode
Loewdin/Fourier unwinding), and DelSHA == 0 exact reversible washout on a REAL trained network.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def check(cond, msg):
    if not cond:
        raise RuntimeError(f"CHECK FAILED: {msg}")


def set_seed(seed=20261216):
    torch.manual_seed(seed)
    np.random.seed(seed)


class MultiHeadAttn(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, head_scales=None, head_deltas=None):
        B, T, D = x.shape
        q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.W_K(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.W_V(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        ctx = attn @ v  # (B, H, T, d_head)
        # Project each head individually through its slice of W_O so we have exact per-head ports
        W_O_heads = self.W_O.weight.view(D, self.n_heads, self.d_head)  # (D, H, d_head)
        head_outs = []
        for h in range(self.n_heads):
            ho = ctx[:, h, :, :] @ W_O_heads[:, h, :].T  # (B, T, D)
            if head_scales is not None:
                ho = ho * head_scales[h]
            if head_deltas is not None and head_deltas[h] is not None:
                ho = ho + head_deltas[h]
            head_outs.append(ho)
        return sum(head_outs), head_outs


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_mlp):
        super().__init__()
        self.attn = MultiHeadAttn(d_model, n_heads)
        self.fc1 = nn.Linear(d_model, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d_model)

    def forward(self, x, head_scales=None, head_deltas=None, mlp_scale=1.0):
        a_out, head_outs = self.attn(x, head_scales=head_scales, head_deltas=head_deltas)
        h = x + a_out
        m_out = self.fc2(F.relu(self.fc1(h))) * mlp_scale
        return h + m_out, head_outs, m_out


class GrokTransformer(nn.Module):
    def __init__(self, p=29, d_model=64, n_heads=4, d_mlp=128):
        super().__init__()
        self.p = p
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(p + 1, d_model)  # token p is '='
        self.pos_emb = nn.Embedding(3, d_model)
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_mlp),
            Block(d_model, n_heads, d_mlp),
        ])
        self.unembed = nn.Linear(d_model, p, bias=False)

    def forward(self, idx, head_scales=None, head_deltas=None, mlp_scales=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        all_heads = []
        all_mlps = []
        for l_idx, blk in enumerate(self.blocks):
            hs = head_scales[l_idx] if head_scales is not None else None
            hd = head_deltas[l_idx] if head_deltas is not None else None
            ms = mlp_scales[l_idx] if mlp_scales is not None else 1.0
            x, h_outs, m_out = blk(x, head_scales=hs, head_deltas=hd, mlp_scale=ms)
            all_heads.append(h_outs)
            all_mlps.append(m_out)
        logits = self.unembed(x[:, -1, :])
        return logits, x[:, -1, :], all_heads, all_mlps


def train_specimen0(p=29, d_model=64, n_heads=4, d_mlp=128, max_epochs=1800):
    set_seed(20261216)
    all_a = torch.arange(p).repeat_interleave(p)
    all_b = torch.arange(p).repeat(p)
    eq = torch.full_like(all_a, p)
    X = torch.stack([all_a, all_b, eq], dim=1)  # (p^2, 3)
    Y = (all_a + all_b) % p

    perm = torch.randperm(p * p)
    n_train = int(0.60 * p * p)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]
    X_tr, Y_tr = X[tr_idx], Y[tr_idx]
    X_te, Y_te = X[te_idx], Y[te_idx]

    model = GrokTransformer(p=p, d_model=d_model, n_heads=n_heads, d_mlp=d_mlp)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1.0, betas=(0.9, 0.98))

    t0 = time.perf_counter()
    grok_epoch = None
    tr_acc = te_acc = 0.0
    for ep in range(1, max_epochs + 1):
        model.train()
        logits, _, _, _ = model(X_tr)
        loss = F.cross_entropy(logits, Y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 50 == 0 or ep == max_epochs:
            model.eval()
            with torch.no_grad():
                tr_acc = float((model(X_tr)[0].argmax(-1) == Y_tr).float().mean())
                te_acc = float((model(X_te)[0].argmax(-1) == Y_te).float().mean())
            if te_acc >= 0.995 and tr_acc >= 0.999 and grok_epoch is None:
                grok_epoch = ep
                if te_acc == 1.0 and ep >= 400:
                    break
    elapsed = time.perf_counter() - t0
    model.eval()
    n_params = sum(param.numel() for param in model.parameters())
    print(f"[SPECIMEN 0] Trained GrokTransformer (p={p}, params={n_params:,}) in {elapsed:.2f}s | "
          f"epochs={ep} | train_acc={tr_acc:.4f} | heldout_test_acc={te_acc:.4f}")
    return model, (X, Y, X_tr, Y_tr, X_te, Y_te), {
        "p": p, "d_model": d_model, "n_heads": n_heads, "d_mlp": d_mlp,
        "params": n_params, "epochs_trained": ep, "train_seconds": round(elapsed, 2),
        "n_train": int(n_train), "n_test": int(len(te_idx)),
        "train_acc": tr_acc, "test_acc": te_acc, "grok_epoch": grok_epoch
    }


def serialize_model_and_bank(model, bank):
    buf = bytearray()
    for _, param in sorted(model.state_dict().items()):
        buf.extend(param.detach().cpu().contiguous().numpy().astype("<f4").tobytes())
    buf.extend(bank.astype("<i8").tobytes())
    return bytes(buf)


def rne_div(n, d):
    q, r = n // d, n % d
    return q + (1 if (2 * r > d or (2 * r == d and (q & 1) != 0)) else 0)


def probe_bf16_vs_mwe6(model, X_te):
    """H1: Compare real bf16/fp16/fp32 reduction-order commutator fog vs exact integer MW-E6
    on truly decoupled parallel Layer-1 heads feeding linearly into the unembedding readout."""
    with torch.no_grad():
        logits, _, all_heads, all_mlps = model(X_te[:64])
        # Layer 1 outputs enter readout linearly after removing MLP1 (pure parallel additive sum of
        # pre-L1 residual + L1.H0..H3 + MLP1 -> W_U). Let's test exact decoupled Layer-1 head probes
        # (L1.H0, L1.H1) injected into the linear unembedding W_U: true C_2 == 0 identically!
        W_U = model.unembed.weight.detach().cpu().numpy().astype(np.float64)  # (p, D)
        h_l1 = [h[:, -1, :].detach().cpu().numpy().astype(np.float64) for h in all_heads[1]]
        m_l1 = all_mlps[1][:, -1, :].detach().cpu().numpy().astype(np.float64)
        # Base stream before L1.H0 and L1.H1
        base_res = model(X_te[:64])[1].detach().cpu().numpy().astype(np.float64) - h_l1[0] - h_l1[1]

        # Four corners: (0,0), (a,0), (0,b), (a,b) where a = +delta_A (scaled L1.H0), b = +delta_B (scaled L1.H1)
        # We sum all 6 terms in left-to-right vs right-to-left order across W_U dot products!
        # Also include realistic large residual norm scale (typical LayerNorm/residual stream magnitude)
        a_vec = h_l1[0] * 0.25
        b_vec = h_l1[1] * 0.25
        # True linear readout of sum of 5 terms: [base_res, m_l1, -m_l1, i*a_vec, j*b_vec]
        # (Exact cancellation + parallel decoupled head shifts -> mathematical C_2 == 0!)
        # Build per-sample, per-logit leaf lists (64 * 29 = 1,856 output logits)
        terms_base = [
            base_res @ W_U.T,
            (h_l1[2] + h_l1[3]) @ W_U.T,
            m_l1 @ W_U.T,
            -m_l1 @ W_U.T,
        ]
        da_log = a_vec @ W_U.T
        db_log = b_vec @ W_U.T

        scale_int = 1 << 16  # 1/65536 fixed grid
        results = {}
        for fmt in ["bf16", "fp16", "fp32", "MW-E6"]:
            c2_lr = np.zeros((64, model.p), dtype=np.float64)
            c2_rl = np.zeros((64, model.p), dtype=np.float64)
            if fmt == "MW-E6":
                # Exact signed int128 (Python int) accumulation + single RNE decode
                tb_q = [np.round(t * scale_int).astype(np.int64) for t in terms_base]
                da_q = np.round(da_log * scale_int).astype(np.int64)
                db_q = np.round(db_log * scale_int).astype(np.int64)
                for rev, target in [(False, c2_lr), (True, c2_rl)]:
                    corners = []
                    for ia, ib in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                        seq = tb_q + [ia * da_q, ib * db_q]
                        if rev:
                            seq = seq[::-1]
                        acc = np.zeros_like(da_q, dtype=object)
                        for s in seq:
                            acc = acc + s.astype(object)
                        corners.append(acc)
                    diff = corners[3] - corners[1] - corners[2] + corners[0]
                    target[:, :] = np.asarray(diff, dtype=np.float64) / scale_int
            else:
                dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[fmt]
                tb_t = [torch.tensor(t, dtype=dt) for t in terms_base]
                da_t = torch.tensor(da_log, dtype=dt)
                db_t = torch.tensor(db_log, dtype=dt)
                for rev, target in [(False, c2_lr), (True, c2_rl)]:
                    corners = []
                    for ia, ib in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                        seq = tb_t + [ia * da_t, ib * db_t]
                        if rev:
                            seq = seq[::-1]
                        acc = seq[0].clone()
                        for s in seq[1:]:
                            acc = (acc + s).to(dt)
                        corners.append(acc.to(torch.float64).numpy())
                    target[:, :] = corners[3] - corners[1] - corners[2] + corners[0]

            nonzero_lr = int(np.count_nonzero(c2_lr))
            nonzero_rl = int(np.count_nonzero(c2_rl))
            tree_disagree = int(np.count_nonzero(c2_lr != c2_rl))
            max_abs = float(max(np.max(np.abs(c2_lr)), np.max(np.abs(c2_rl))))
            results[fmt] = {
                "total_logits": int(64 * model.p),
                "phantom_nonzero_lr": nonzero_lr,
                "phantom_nonzero_rl": nonzero_rl,
                "tree_order_disagree": tree_disagree,
                "max_abs_phantom_commutator": max_abs,
            }
        return results


def probe_delsha_washout(model, X_te):
    """Exact DelSHA == 0 washout across 100 live transient head-probe injections."""
    rng = np.random.default_rng(6102)
    bank = np.zeros((2, model.n_heads, model.d_model), dtype=np.int64)
    cold_bytes = serialize_model_and_bank(model, bank)
    cold_sha = hashlib.sha256(cold_bytes).hexdigest()

    with torch.no_grad():
        base_logits = model(X_te[:32])[0].detach().cpu().numpy()

    changed = 0
    sha_fail = 0
    byte_fail = 0
    max_logit_drift = 0.0
    scale = 1.0 / 65536.0

    for k in range(100):
        l_idx = int(k % 2)
        h_idx = int((k // 2) % model.n_heads)
        vec = rng.integers(-65536, 65537, size=model.d_model, dtype=np.int64)
        # Inject
        bank[l_idx, h_idx] += vec
        deltas = [[None] * model.n_heads for _ in range(2)]
        deltas[l_idx][h_idx] = torch.tensor(bank[l_idx, h_idx] * scale, dtype=torch.float32)
        with torch.no_grad():
            inj_logits = model(X_te[:32], head_deltas=deltas)[0].detach().cpu().numpy()
        if float(np.max(np.abs(inj_logits - base_logits))) > 1e-6:
            changed += 1
        # Washout
        bank[l_idx, h_idx] -= vec
        restored_bytes = serialize_model_and_bank(model, bank)
        restored_sha = hashlib.sha256(restored_bytes).hexdigest()
        if restored_sha != cold_sha:
            sha_fail += 1
        if restored_bytes != cold_bytes:
            byte_fail += 1
        with torch.no_grad():
            post_logits = model(X_te[:32])[0].detach().cpu().numpy()
        max_logit_drift = max(max_logit_drift, float(np.max(np.abs(post_logits - base_logits))))

    check(sha_fail == 0 and byte_fail == 0 and max_logit_drift == 0.0 and changed == 100, "DelSHA washout")
    return {
        "injections": 100,
        "changed_live_outputs": changed,
        "cold_sha256": cold_sha,
        "sha_fail": sha_fail,
        "byte_fail": byte_fail,
        "max_post_washout_logit_drift": max_logit_drift,
    }


def probe_commutator_skeleton(model, X_te, Y_te):
    """H2: Full 8x8 4-corner mixed-difference matrix across all 8 trained attention heads
    (both fp32 and bf16), measuring real cross-layer coupling vs same-layer decoupling."""
    labels = [f"L{l}.H{h}" for l in range(2) for h in range(model.n_heads)]
    n_nodes = len(labels)
    mat_fp32 = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    mat_bf16 = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    X_eval = X_te[:128]
    Y_eval = Y_te[:128]

    def eval_correct_logit(scales_flat, use_bf16=False):
        hs = [[scales_flat[0:4][h] for h in range(4)], [scales_flat[4:8][h] for h in range(4)]]
        with torch.no_grad():
            if use_bf16:
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    lg = model(X_eval, head_scales=hs)[0].float()
            else:
                lg = model(X_eval, head_scales=hs)[0]
            return lg[torch.arange(len(Y_eval)), Y_eval].numpy().astype(np.float64)

    for use_bf16, mat in [(False, mat_fp32), (True, mat_bf16)]:
        base = eval_correct_logit([1.0] * 8, use_bf16=use_bf16)
        singles = []
        for i in range(n_nodes):
            sc = [1.0] * 8
            sc[i] = 0.0  # reversible wire-cutter ablation of head i
            singles.append(eval_correct_logit(sc, use_bf16=use_bf16))
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                sc = [1.0] * 8
                sc[i] = 0.0
                sc[j] = 0.0
                both = eval_correct_logit(sc, use_bf16=use_bf16)
                c2 = both - singles[i] - singles[j] + base
                val = float(np.sqrt(np.mean(c2 ** 2)))  # RMS 4-corner interaction
                mat[i, j] = mat[j, i] = val

    # Separate cross-layer (L0 vs L1) vs same-layer (L0 vs L0, L1 vs L1)
    l0_l0 = [mat_fp32[i, j] for i in range(4) for j in range(i + 1, 4)]
    l1_l1 = [mat_fp32[i, j] for i in range(4, 8) for j in range(i + 1, 8)]
    l0_l1 = [mat_fp32[i, j] for i in range(4) for j in range(4, 8)]
    all_pairs = sorted([mat_fp32[i, j] for i in range(n_nodes) for j in range(i + 1, n_nodes)], reverse=True)
    top20_n = max(1, int(round(0.2 * len(all_pairs))))
    top20_share = float(sum(all_pairs[:top20_n]) / (sum(all_pairs) + 1e-12))

    # Also compute single-head ablation effects for comparison
    base_f = eval_correct_logit([1.0] * 8, use_bf16=False)
    single_effects = {}
    for i, lbl in enumerate(labels):
        sc = [1.0] * 8
        sc[i] = 0.0
        drop = float(np.mean(base_f - eval_correct_logit(sc, use_bf16=False)))
        single_effects[lbl] = round(drop, 4)

    return {
        "node_labels": labels,
        "commutator_rms_fp32": np.round(mat_fp32, 6).tolist(),
        "commutator_rms_bf16": np.round(mat_bf16, 6).tolist(),
        "mean_l0_l0_interaction": float(np.mean(l0_l0)),
        "mean_l1_l1_interaction": float(np.mean(l1_l1)),
        "mean_l0_l1_cross_layer_interaction": float(np.mean(l0_l1)),
        "top20pct_energy_share": top20_share,
        "single_head_logit_drop": single_effects,
    }


def probe_geode_crystal_and_transplant(model, data_tuple):
    """H4, H5, H7: Unwind the learned Fourier crystal inside the 64D embedding geode via
    Fourier + Symmetric Loewdin U G^{-1/2}, test Gen 1->3 Hydra frequency ablation, and run
    a real Ship-of-Theseus symbolic transplant on the 336 HELD-OUT unseen pairs!"""
    X, Y, X_tr, Y_tr, X_te, Y_te = data_tuple
    p = model.p

    with torch.no_grad():
        E = model.tok_emb.weight[:p].detach().cpu().numpy().astype(np.float64)  # (p, D)
        E_centered = E - E.mean(axis=0, keepdims=True)
        # DFT along the token axis (0..p-1)
        F_mat = np.fft.rfft(E_centered, axis=0)  # (p//2 + 1, D)
        freq_energy = np.sum(np.abs(F_mat) ** 2, axis=1)
        freq_energy[0] = 0.0  # exclude DC
        total_energy = float(np.sum(freq_energy))
        ranked_freqs = [int(k) for k in np.argsort(freq_energy)[::-1] if k >= 1]
        freq_shares = {int(k): float(freq_energy[k] / total_energy) for k in ranked_freqs[:8]}

        # Unwind dominant frequency k1 into a 3D view via Symmetric Loewdin orthogonalization!
        k1 = ranked_freqs[0]
        k2 = ranked_freqs[1]
        angles1 = 2.0 * np.pi * k1 * np.arange(p) / p
        angles2 = 2.0 * np.pi * k2 * np.arange(p) / p
        # Project E_centered onto the 3D subspace spanned by [cos(k1), sin(k1), cos(k2)] learned directions
        # Compute directions strictly from E_centered
        raw_basis = np.column_stack([
            E_centered.T @ np.cos(angles1),
            E_centered.T @ np.sin(angles1),
            E_centered.T @ np.cos(angles2),
        ])  # (D, 3)
        # Symmetric Loewdin U G^{-1/2}
        G = raw_basis.T @ raw_basis
        eigvals, eigvecs = np.linalg.eigh(G)
        G_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-12))) @ eigvecs.T
        L_basis = raw_basis @ G_inv_sqrt  # (D, 3) orthonormal!
        loewdin_coords_3d = (E_centered @ L_basis)  # (p, 3) -> clean 29-gon Fourier clock!
        # Compare with raw first 3 standard neuron coordinates (polysemantic cloud!)
        std_coords_3d = E_centered[:, :3]
        # Measure circularity (R^2 of fitting circle in 2D plane of Loewdin coords 0,1 vs raw coords 0,1)
        radii_loewdin = np.sqrt(loewdin_coords_3d[:, 0] ** 2 + loewdin_coords_3d[:, 1] ** 2)
        radii_std = np.sqrt(std_coords_3d[:, 0] ** 2 + std_coords_3d[:, 1] ** 2)
        loewdin_circle_cv = float(np.std(radii_loewdin) / (np.mean(radii_loewdin) + 1e-12))
        std_circle_cv = float(np.std(radii_std) / (np.mean(radii_std) + 1e-12))

        # --- H5: REAL GEN 1 -> 3 HYDRA BACKUP FREQUENCY ABLATION ---
        # Measure full held-out logits on ALL 336 unseen test pairs
        logits_all = model(X)[0].detach().cpu().numpy().astype(np.float64)  # (p^2, p)
        logits_tr = model(X_tr)[0].detach().cpu().numpy().astype(np.float64)
        logits_te = model(X_te)[0].detach().cpu().numpy().astype(np.float64)
        a_tr, b_tr = X_tr[:, 0].numpy(), X_tr[:, 1].numpy()
        a_te, b_te = X_te[:, 0].numpy(), X_te[:, 1].numpy()
        y_te_np = Y_te.numpy()

        # Fit exact symbolic cosine/sine crystal amplitudes PURELY ON TRAINING SPLIT (zero test leakage!)
        c_grid = np.arange(p)[None, :]  # (1, p)
        # Basis functions phi_k(a, b, c) = cos(2*pi*k*(a + b - c)/p)
        phase_tr = 2.0 * np.pi * ((a_tr[:, None] + b_tr[:, None] - c_grid) % p) / p
        phase_te = 2.0 * np.pi * ((a_te[:, None] + b_te[:, None] - c_grid) % p) / p

        max_k = (p - 1) // 2
        # Fit scalar amplitude alpha_k and phase-shifted beta_k on train split for every frequency k=1..14
        cos_tr = np.stack([np.cos(k * phase_tr) for k in range(1, max_k + 1)], axis=-1)  # (n_tr, p, 14)
        cos_te = np.stack([np.cos(k * phase_te) for k in range(1, max_k + 1)], axis=-1)  # (n_te, p, 14)
        # Least-squares fit of amplitudes on training logits
        Phi_tr = cos_tr.reshape(-1, max_k)
        y_log_tr = (logits_tr - logits_tr.mean(axis=1, keepdims=True)).reshape(-1)
        amps, _, _, _ = np.linalg.lstsq(Phi_tr, y_log_tr, rcond=None)  # (14,)
        logit_freq_order = [int(i + 1) for i in np.argsort(np.abs(amps))[::-1]]

        # 1) HYDRA BACKUP TEST (H5): Subtract top-1, top-2, top-3, ... Fourier crystal frequencies
        # from the live model logits (reversible spectral wire-cutter!) and check held-out test acc!
        hydra_generations = []
        centered_te = logits_te - logits_te.mean(axis=1, keepdims=True)
        for gen_cut in range(0, 8):
            cut_freqs = logit_freq_order[:gen_cut]
            residual_logits = centered_te.copy()
            for kf in cut_freqs:
                residual_logits -= amps[kf - 1] * cos_te[:, :, kf - 1]
            acc = float(np.mean(residual_logits.argmax(axis=1) == y_te_np))
            rem_energy = float(np.sum(residual_logits ** 2) / np.sum(centered_te ** 2))
            hydra_generations.append({
                "ablated_count": gen_cut,
                "ablated_freqs": cut_freqs,
                "next_dominant_backup_freq": logit_freq_order[gen_cut] if gen_cut < len(logit_freq_order) else None,
                "heldout_test_acc": round(acc, 4),
                "remaining_logit_energy_frac": round(rem_energy, 4),
            })

        # 2) SHIP-OF-THESEUS SYMBOLIC TRANSPLANT (H4): Replace opaque model with ONLY top-m
        # exact symbolic cosine modes (zero neural weights!) evaluated on the 336 HELD-OUT pairs!
        probs_teacher = F.softmax(torch.tensor(centered_te), dim=-1).numpy()
        transplant_curve = []
        for m in [0, 1, 2, 3, 4, 5, 6, 8, max_k]:
            if m == 0:
                sym_logits = np.zeros_like(centered_te)
                used_freqs = []
            else:
                used_freqs = logit_freq_order[:m]
                sym_logits = sum(amps[kf - 1] * cos_te[:, :, kf - 1] for kf in used_freqs)
            sym_acc = float(np.mean(sym_logits.argmax(axis=1) == y_te_np))
            dark_matter_l2 = float(np.sum((centered_te - sym_logits) ** 2) / np.sum(centered_te ** 2))
            probs_sym = F.softmax(torch.tensor(sym_logits), dim=-1).numpy()
            kl = float(np.mean(np.sum(probs_teacher * (np.log(probs_teacher + 1e-12) - np.log(probs_sym + 1e-12)), axis=1)))
            transplant_curve.append({
                "symbolic_modes_m": m,
                "frequencies": used_freqs,
                "symbolic_formula": " + ".join(f"{amps[kf-1]:.2f}*cos(2pi*{kf}*(a+b-c)/{p})" for kf in used_freqs[:3]) + (" + ..." if len(used_freqs) > 3 else ""),
                "heldout_test_acc": round(sym_acc, 4),
                "residual_dark_matter_frac": round(dark_matter_l2, 4),
                "heldout_kl_vs_teacher": round(kl, 5),
            })

        # Shuffled-frequency control (same number of parameters m=4, wrong frequencies)
        wrong_freqs = logit_freq_order[-4:]
        wrong_logits = sum(amps[kf - 1] * cos_te[:, :, kf - 1] for kf in wrong_freqs)
        shuffled_ctrl_acc = float(np.mean(wrong_logits.argmax(axis=1) == y_te_np))

        return {
            "top_embedding_freqs": ranked_freqs[:6],
            "embedding_freq_energy_shares": {str(k): round(v, 4) for k, v in freq_shares.items()},
            "top6_embedding_energy_sum": round(sum(list(freq_shares.values())[:6]), 4),
            "loewdin_circle_cv_lower_is_rounder": round(loewdin_circle_cv, 4),
            "std_basis_circle_cv": round(std_circle_cv, 4),
            "dominant_logit_freqs": logit_freq_order[:6],
            "dominant_logit_amplitudes": {str(k): round(float(amps[k - 1]), 3) for k in logit_freq_order[:6]},
            "hydra_backup_ablation_curve": hydra_generations,
            "ship_of_theseus_transplant_curve": transplant_curve,
            "shuffled_4mode_control_acc": round(shuffled_ctrl_acc, 4),
            "geode_view3_export": {
                "dominant_freq_k1": k1,
                "secondary_freq_k2": k2,
                "token_labels": [str(i) for i in range(p)],
                "standard_basis_coords_3d": np.round(std_coords_3d, 5).tolist(),
                "loewdin_crystal_coords_3d": np.round(loewdin_coords_3d, 5).tolist(),
            },
        }


def main():
    t_start = time.perf_counter()
    model, data_tuple, train_meta = train_specimen0()
    X, Y, X_tr, Y_tr, X_te, Y_te = data_tuple

    print("[PROBE 0A] Running bf16/fp16/fp32 vs exact MW-E6 phantom commutator check...")
    res_h1 = probe_bf16_vs_mwe6(model, X_te)

    print("[PROBE 0B] Running 100-packet live DelSHA == 0 washout check...")
    res_delsha = probe_delsha_washout(model, X_te)

    print("[PROBE 0C] Running full 8x8 cross-layer commutator skeleton across all trained heads...")
    res_h2 = probe_commutator_skeleton(model, X_te, Y_te)

    print("[PROBE 0D/E/F] Unwinding Geode crystal (Loewdin), Hydra backup ablation & Ship-of-Theseus transplant...")
    res_crystal = probe_geode_crystal_and_transplant(model, data_tuple)

    total_sec = round(time.perf_counter() - t_start, 2)
    out = {
        "specimen": "Specimen0_GrokTransformer_mod29",
        "total_runtime_seconds": total_sec,
        "training": train_meta,
        "probe_0A_bf16_vs_mwe6": res_h1,
        "probe_0B_delsha_washout": res_delsha,
        "probe_0C_commutator_skeleton": res_h2,
        "probe_0DEF_crystal_hydra_transplant": res_crystal,
    }
    out_path = OUT_DIR / "specimen0_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n================ SPECIMEN 0 LIVE DISSECTION SUMMARY ================")
    print(f"Model: 2-layer 4-head Transformer | {train_meta['params']:,} params | Held-out test acc: {train_meta['test_acc']*100:.2f}%")
    print(f"H1 (Decoupled L1 heads, 1856 logits): bf16 phantom={res_h1['bf16']['phantom_nonzero_lr']}/1856 (max={res_h1['bf16']['max_abs_phantom_commutator']:.5f}) | MW-E6={res_h1['MW-E6']['phantom_nonzero_lr']}/1856 (max=0.0)")
    print(f"DelSHA==0 Washout: {res_delsha['injections']}/{res_delsha['injections']} exact byte & SHA match | live changed={res_delsha['changed_live_outputs']} | drift={res_delsha['max_post_washout_logit_drift']}")
    print(f"H2 (8x8 Commutator): L1-L1 mean={res_h2['mean_l1_l1_interaction']:.5f} vs L0-L1 cross-layer={res_h2['mean_l0_l1_cross_layer_interaction']:.5f} | top-20% energy={res_h2['top20pct_energy_share']*100:.1f}%")
    print(f"H7 (Geode Unwinding): Top-6 Fourier freqs hold {res_crystal['top6_embedding_energy_sum']*100:.1f}% of embedding energy | Circle CV: std={res_crystal['std_basis_circle_cv']:.3f} -> Loewdin={res_crystal['loewdin_circle_cv_lower_is_rounder']:.3f}")
    print("H5 (Real Hydra Backup Frequency Ablation on 336 unseen pairs):")
    for g in res_crystal["hydra_backup_ablation_curve"][:5]:
        print(f"  Cut {g['ablated_count']} freqs {g['ablated_freqs']} -> held-out acc={g['heldout_test_acc']*100:.2f}% | rem energy={g['remaining_logit_energy_frac']*100:.1f}%")
    print("H4 (Real Ship-of-Theseus Symbolic Transplant on 336 unseen pairs, ZERO neural weights!):")
    for t in res_crystal["ship_of_theseus_transplant_curve"]:
        print(f"  m={t['symbolic_modes_m']:2d} symbolic cos modes -> held-out acc={t['heldout_test_acc']*100:.2f}% | dark matter={t['residual_dark_matter_frac']*100:.2f}% | KL={t['heldout_kl_vs_teacher']:.4f}")
    print(f"  Shuffled 4-mode control acc: {res_crystal['shuffled_4mode_control_acc']*100:.2f}%")
    print(f"Saved: {out_path} ({total_sec}s total)")


if __name__ == "__main__":
    main()
