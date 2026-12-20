"""
Export the exact 380-scalar blindly-extracted S_4 4D-lensed SO(3) alien crystal
(24 canonical 3x3 SO(3) rotation matrices, raw matrices, 4 readout lenses M_k,
4D output basis Qc, 1D signs, 24 permutation labels, Cayley table, and held-out test mask)
for live 100%-real-data browser execution inside glasswing_neural_microscope.html v2.0.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"experiments/v2_apollo_rung1")
from insight3_blind_alien_s4 import build_s4, NonAbelianS4Transformer

OUT_DIR = Path(__file__).resolve().parent


def perm_to_cycle_str(p):
    """Format a permutation tuple of (0,1,2,3) in clean cycle notation e.g. 'e', '(12)', '(123)', '(12)(34)'."""
    seen = [False] * 4
    cycles = []
    for i in range(4):
        if not seen[i]:
            cur = i
            cyc = []
            while not seen[cur]:
                seen[cur] = True
                cyc.append(cur + 1)
                cur = p[cur]
            if len(cyc) > 1:
                cycles.append("(" + "".join(str(x) for x in cyc) + ")")
    return "".join(cycles) if cycles else "e"


def main():
    t0 = time.perf_counter()
    perms, table, _ = build_s4()
    n = 24
    g1 = np.repeat(np.arange(n), n)
    g2 = np.tile(np.arange(n), n)
    X = torch.tensor(np.stack([g1, g2], axis=1), dtype=torch.long)
    Y = torch.tensor(table[g1, g2], dtype=torch.long)

    torch.manual_seed(42)
    np.random.seed(42)
    perm = torch.randperm(n * n)
    n_tr = int(0.75 * n * n)
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
    X_tr, Y_tr = X[tr_idx], Y[tr_idx]
    X_te, Y_te = X[te_idx], Y[te_idx]
    tr_a, tr_b = X_tr[:, 0], X_tr[:, 1]
    te_a, te_b = X_te[:, 0], X_te[:, 1]

    model = NonAbelianS4Transformer(n_elem=n, d_model=128, n_heads=4, d_mlp=512)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2.0, betas=(0.9, 0.98))
    for ep in range(1, 5001):
        model.train()
        loss = F.cross_entropy(model(X_tr)[0], Y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 250 == 0:
            model.eval()
            with torch.no_grad():
                ta = float((model(X_tr)[0].argmax(-1) == Y_tr).float().mean())
                va = float((model(X_te)[0].argmax(-1) == Y_te).float().mean())
            if va >= 0.99 and ta >= 0.999:
                break

    model.eval()
    with torch.no_grad():
        L_tr = model(X_tr)[0].detach()
        L_te = model(X_te)[0].detach()
        L_tr_c = L_tr - L_tr.mean(dim=-1, keepdim=True)
        L_te_c = L_te - L_te.mean(dim=-1, keepdim=True)

    _, sv, Vt = torch.linalg.svd(L_tr_c.double(), full_matrices=False)
    r_c = 4
    Qc = Vt[:r_c, :].T.float()
    Y_tr_proj = L_tr_c @ Qc

    # Exact same seed & training loop as insight3_blind_alien_s4.py (d_mat = 3 -> seed = 126)
    d_mat = 3
    torch.manual_seed(123 + d_mat)
    s = nn.Parameter(torch.randn(n) * 0.5)
    w = nn.Parameter(torch.randn(r_c) * 0.5)
    R = nn.Parameter(torch.randn(n, d_mat, d_mat) * 0.5)
    M = nn.Parameter(torch.randn(r_c, d_mat, d_mat) * 0.5)
    b0 = nn.Parameter(torch.zeros(r_c))
    opt_c = torch.optim.Adam([s, w, R, M, b0], lr=0.05)
    eye_d = torch.eye(d_mat)
    for step in range(2800):
        RB = torch.matmul(R[tr_a], R[tr_b])
        pred_p = b0 + (s[tr_a] * s[tr_b])[:, None] * w[None, :] + torch.einsum("nij,kij->nk", RB, M)
        mse = F.mse_loss(pred_p, Y_tr_proj)
        if step >= 800:
            RtR = torch.matmul(R.transpose(-2, -1), R)
            loss = mse + 0.05 * F.mse_loss(RtR, eye_d.expand(n, d_mat, d_mat)) + 0.05 * F.mse_loss(s * s, torch.ones(n))
        else:
            loss = mse
        opt_c.zero_grad()
        loss.backward()
        opt_c.step()

    with torch.no_grad():
        pred_te = (b0 + (s[te_a] * s[te_b])[:, None] * w[None, :] +
                   torch.einsum("nij,kij->nk", torch.matmul(R[te_a], R[te_b]), M)) @ Qc.T
        acc_te = float((pred_te.argmax(-1) == Y_te).float().mean())
        dm_te = float(torch.sum((L_te_c - pred_te) ** 2) / torch.sum(L_te_c ** 2))
        cos_te = float(F.cosine_similarity(pred_te.reshape(-1), L_te_c.reshape(-1), dim=0).item())

    # Canonical SO(3) matrices via blind identity R(e)^{-1} + Weyl-Loewdin whitening!
    Rn = R.detach().double().numpy()
    Re_inv = np.linalg.pinv(Rn[0], rcond=1e-5)
    Rc = np.array([Rn[a] @ Re_inv for a in range(n)])
    G = np.mean([Rc[a].T @ Rc[a] for a in range(n)], axis=0)
    G = 0.5 * (G + G.T)
    eg, Vg = np.linalg.eigh(G)
    eg = np.maximum(eg, 1e-7)
    Gh = (Vg * np.sqrt(eg)) @ Vg.T
    Gih = (Vg / np.sqrt(eg)) @ Vg.T
    Ro = np.array([Gh @ Rc[a] @ Gih for a in range(n)])
    # Also project exact polar SO(3) nearest rotation for crisp cube display + report raw Ro deviation!
    Ro_polar = []
    for a in range(n):
        u, _, vh = np.linalg.svd(Ro[a])
        rot = u @ vh
        if np.linalg.det(rot) < 0:
            u[:, -1] *= -1
            rot = u @ vh
        Ro_polar.append(rot)
    Ro_polar = np.array(Ro_polar)

    # Check exact homomorphism on Ro and Ro_polar
    hom_ro = float(np.mean([
        np.sum((Ro[a] @ Ro[b]) * Ro[table[a, b]]) /
        (np.linalg.norm(Ro[a] @ Ro[b]) * np.linalg.norm(Ro[table[a, b]]) + 1e-12)
        for a in range(n) for b in range(n)
    ]))
    hom_polar = float(np.mean([
        np.sum((Ro_polar[a] @ Ro_polar[b]) * Ro_polar[table[a, b]]) / 3.0
        for a in range(n) for b in range(n)
    ]))

    unseen_mask = np.zeros((n, n), dtype=int)
    for i in range(len(te_a)):
        unseen_mask[int(te_a[i]), int(te_b[i])] = 1

    sn = s.detach().double().numpy()
    if sn[0] < 0:
        sn = -sn
        wn = -w.detach().double().numpy()
    else:
        wn = w.detach().double().numpy()

    def r4(arr):
        return np.round(arr, 4).tolist()

    export = {
        "verified_heldout_acc": round(acc_te, 4),
        "verified_heldout_dm": round(dm_te, 4),
        "verified_heldout_cos": round(cos_te, 5),
        "verified_hom_cos_raw_Ro": round(hom_ro, 5),
        "verified_hom_cos_polar_SO3": round(hom_polar, 5),
        "labels": [perm_to_cycle_str(p) for p in perms],
        "perms": [list(p) for p in perms],
        "table": table.tolist(),
        "unseen_mask": unseen_mask.tolist(),
        # Exact 380-scalar live crystal parameters for JS forward pass:
        "R_raw": r4(Rn),
        "M_lenses": r4(M.detach().double().numpy()),
        "Qc": r4(Qc.detach().double().numpy()),
        "s": r4(s.detach().double().numpy()),
        "w": r4(w.detach().double().numpy()),
        "b0": r4(b0.detach().double().numpy()),
        # Canonical 3x3 SO(3) matrices for 3D Cube Rendering:
        "Ro": r4(Ro),
        "Ro_polar": r4(Ro_polar),
        "dets": [round(float(np.linalg.det(Ro[a])), 3) for a in range(n)],
        "signs_1d": [1 if sn[a] >= 0 else -1 for a in range(n)],
    }
    p_out = OUT_DIR / "alien_crystal_3d_export.json"
    p_out.write_text(json.dumps(export), encoding="utf-8")
    print(f"[EXPORT OK] acc={acc_te*100:.2f}% | DM={dm_te*100:.2f}% | cos={cos_te:+.5f} | "
          f"hom(Ro)={hom_ro:+.5f} | hom(polar SO3)={hom_polar:+.5f} | "
          f"size={p_out.stat().st_size:,} bytes | {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
