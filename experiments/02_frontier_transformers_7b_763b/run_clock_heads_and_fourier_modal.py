"""
PROJECT GLASSWING v3.2 + JUBILEE SAVANT — 90° CLOCK HEADS, CYCLIC FOURIER CRYSTALS & LIVE 2D CLOCK-GEAR ROTATION
(Modal 1x A100-40GB, ~$0.10-$0.15, ~50-80s, DelSHA == 0 verified on Qwen/Qwen2.5-7B-Instruct):

  TEST 1 — BLIND SO(2) CYCLIC FOURIER ROTOR CRYSTALS (strict 75/25 unseen holdout, ZERO group table!):
           Extracts compact ~50-150 scalar SO(2) phase-rotor crystals from C04 (Months Z_12),
           C03 (Calendar Days Z_7), and C02 (Math Mod 7 Z_7) — testing whether blind phase-angle
           fitting breaks the generic-bilinear overfit and snaps straight to ~100% unseen accuracy!

  TEST 2 — CAUSAL ABLATION OF BLINDLY-DISCOVERED 90° ROTATIONAL HEADS (from Engine 3 Weight X-Ray!):
           Mutes Top-5 Pure 90° Rotational Heads (L13.H3, L10.H7, L12.H5, L14.H24, L16.H17),
           Top-12 Rotational Heads, Top-6 Pure Copy Heads (+1.0), and Top-6 Pure Anti-Copy Heads (-1.0)
           vs. 5 Depth-Matched Random Non-Rotational Control Sets across 5 tasks:
           Months Z_12, Calendar Z_7, Math Z_7, Python Swap S_2 (non-cyclic), Grammar Aux (orthogonal).
           Measures BOTH accuracy/margin collapse AND physical L20 2D Fourier Ring R^2 collapse!

  TEST 3 — DIRECT CAUSAL DISCOVERY OF THE EXACT CLOCK-BUILDER HEADS FOR MONTHS Z_12 & CALENDAR Z_7:
           Fast Layer Scan -> Top-6 Layers' All Q-Heads (168 cuts/task) -> reveals exact causal clock heads,
           Months <-> Calendar shared-head Jaccard overlap, AND their exact W_OV X-ray rotational/copy signatures!

  TEST 4 — JUBILEE SAVANT LIVE 2D CLOCK-GEAR ROTATION (Rotating ONLY 2 of 3,584 dimensions = 0.056%!!):
           Applies a pure 2x2 SO(2) rotation matrix R(Delta_theta) inside the 2D clock plane at L14..L20
           (leaving the other 3,582 dimensions 100.000% UNTOUCHED, DelSHA == 0!) to test whether turning
           the 2D clock gear by +30°, +60°, +90°, +180°, -30° deterministically advances Qwen-7B's predicted
           month by +1, +2, +3, +6, -1 months (and +1, +2, +3 days on Calendar Z_7!) vs. a random 2D plane control!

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
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUT_DIR_LOCAL = Path(__file__).resolve().parent

# Exact Engine 3 blind weight-space X-ray heads (zero prompts!)
TOP5_ROT_HEADS = [(13, 3), (10, 7), (12, 5), (14, 24), (16, 17)]
TOP12_ROT_HEADS = [
    (13, 3), (10, 7), (12, 5), (14, 24), (16, 17), (18, 12),
    (16, 16), (16, 18), (11, 3), (18, 6), (0, 4), (21, 26),
]
TOP6_COPY_HEADS = [(15, 6), (19, 3), (21, 5), (21, 18), (23, 22), (23, 23)]
TOP6_ANTICOPY_HEADS = [(8, 6), (8, 22), (9, 5), (9, 13), (9, 16), (9, 27)]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GLASSWING CLOCK-HEAD CHECK FAILED: {msg}")


# =============================================================================
# TEST 1 MATH: BLIND SO(2) CYCLIC FOURIER ROTOR CRYSTAL EXTRACTOR
# =============================================================================
def fit_blind_so2_fourier_crystal(
    a_idx: List[int],
    b_idx: List[int],
    y_true: List[int],
    logits_np,
    n_a: int,
    n_b: int,
    n_classes: int,
    n_harmonics: int = 2,
    seed: int = 42,
    n_restarts: int = 6,
) -> Dict[str, Any]:
    """Fit a blind SO(2) phase-rotor crystal on 75% train logits ONLY, score on 25% strictly UNSEEN pairs!

    Zero group table, zero ground-truth labels, zero test inputs seen during fitting!
    Model:
      phase(a, b) = theta[a] + phi[b]
      features(a, b) = [cos(m * phase), sin(m * phase) for m in 1..n_harmonics]  (2 * n_harmonics dims)
      Y_hat(a, b) = features(a, b) @ W + bias   in the top-r SVD logit basis Q.
    """
    import numpy as np
    import torch

    N = len(y_true)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_tr = max(6, int(round(0.75 * N)))
    tr_idx = perm[:n_tr]
    te_idx = perm[n_tr:]

    L = logits_np.astype(np.float64)
    mu_tr = L[tr_idx].mean(axis=0, keepdims=True)
    Lc_tr = L[tr_idx] - mu_tr
    Lc_te = L[te_idx] - mu_tr

    # Keep top-r (99% variance) right singular basis of centered TRAIN logits only
    _, sv, Vt = np.linalg.svd(Lc_tr, full_matrices=False)
    e = sv ** 2
    r = int(np.searchsorted(np.cumsum(e) / (e.sum() + 1e-18), 0.99) + 1)
    r = max(2, min(r, n_classes, len(sv)))
    Q = Vt[:r].T  # (n_classes, r)
    Y_tr = Lc_tr @ Q  # (n_tr, r)

    a_t = torch.tensor(a_idx, dtype=torch.long)
    b_t = torch.tensor(b_idx, dtype=torch.long)
    tr_t = torch.tensor(tr_idx, dtype=torch.long)
    te_t = torch.tensor(te_idx, dtype=torch.long)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)

    def complex_harmonics(za, wb, H: int):
        # za, wb: (N, 2) representing (Re, Im) of complex rotors z_a, w_b
        # Fundamental product p1 = z_a * w_b in C (NO trig phase-wrapping barrier!)
        pr = za[:, 0] * wb[:, 0] - za[:, 1] * wb[:, 1]
        pi = za[:, 0] * wb[:, 1] + za[:, 1] * wb[:, 0]
        feats = [pr, pi]
        cr, ci = pr, pi
        for _ in range(2, H + 1):
            nr = cr * pr - ci * pi
            ni = cr * pi + ci * pr
            cr, ci = nr, ni
            feats.extend([cr, ci])
        return torch.stack(feats, dim=-1)

    best_tr_loss = float("inf")
    best_state = None

    for rs in range(n_restarts):
        torch.manual_seed(seed * 31 + rs * 17)
        # Parameterize in C (2D unconstrained -> soft unit circle) to eliminate 2*pi phase-wrapping traps!
        Z_a = torch.nn.Parameter(torch.randn(n_a, 2) * 0.6)
        W_b = torch.nn.Parameter(torch.randn(n_b, 2) * 0.6)
        W_out = torch.nn.Parameter(torch.randn(2 * n_harmonics, r) * 0.4)
        bias = torch.nn.Parameter(torch.zeros(r))
        opt = torch.optim.Adam([Z_a, W_b, W_out, bias], lr=0.04)

        for step in range(1500):
            opt.zero_grad()
            # Stage 1 (steps 0..349): lock fundamental m=1 clock ring globally!
            # Stage 2 (steps 350..1499): unlock higher harmonics + soft unit-circle SO(2) snap!
            F_tr = complex_harmonics(Z_a[a_t[tr_t]], W_b[b_t[tr_t]], n_harmonics)
            if step < 350 and n_harmonics > 1:
                mask = torch.zeros(2 * n_harmonics, dtype=torch.float32)
                mask[:2] = 1.0
                F_use = F_tr * mask.unsqueeze(0)
            else:
                F_use = F_tr
            pred = F_use @ W_out + bias
            mse = torch.mean((pred - Y_tr_t) ** 2)
            reg_circle = 0.0
            if step >= 350:
                reg_circle = 0.15 * (
                    torch.mean((torch.sum(Z_a ** 2, dim=-1) - 1.0) ** 2)
                    + torch.mean((torch.sum(W_b ** 2, dim=-1) - 1.0) ** 2)
                )
            loss = mse + reg_circle + 1e-4 * torch.mean(W_out ** 2)
            loss.backward()
            opt.step()

        # Final clean MSE evaluation on train
        with torch.no_grad():
            F_tr_fin = complex_harmonics(Z_a[a_t[tr_t]], W_b[b_t[tr_t]], n_harmonics)
            final_mse = float(torch.mean((F_tr_fin @ W_out + bias - Y_tr_t) ** 2).item())
        if final_mse < best_tr_loss:
            best_tr_loss = final_mse
            best_state = (
                Z_a.detach().clone(),
                W_b.detach().clone(),
                W_out.detach().clone(),
                bias.detach().clone(),
            )

    Za_b, Wb_b, W_b, bias_b = best_state
    with torch.no_grad():
        F_te = complex_harmonics(Za_b[a_t[te_t]], Wb_b[b_t[te_t]], n_harmonics)
        Y_hat_te = (F_te @ W_b + bias_b).numpy().astype(np.float64)

    Lc_hat_te = Y_hat_te @ Q.T
    L_hat_te = Lc_hat_te + mu_tr
    y_te_arr = np.array([y_true[i] for i in te_idx], dtype=np.int64)
    unseen_acc = float((np.argmax(L_hat_te, axis=-1) == y_te_arr).mean())
    dm_frac = float(np.sum((Lc_hat_te - Lc_te) ** 2) / (np.sum(Lc_te ** 2) + 1e-18))
    cos = float(
        np.dot(Lc_hat_te.ravel(), Lc_te.ravel())
        / (np.linalg.norm(Lc_hat_te.ravel()) * np.linalg.norm(Lc_te.ravel()) + 1e-18)
    )

    # Check whether blind learned complex rotors Za_b lie on a uniform regular polygon!
    za_np = Za_b.numpy()
    th_np = np.arctan2(za_np[:, 1], za_np[:, 0])
    diffs = np.angle(np.exp(1j * (th_np[(np.arange(n_a) + 1) % n_a] - th_np)))
    step_deg = float(np.degrees(np.angle(np.mean(np.exp(1j * diffs)))))
    step_coherence = float(abs(np.mean(np.exp(1j * diffs))))  # 1.0 = exact regular polygon!

    # Each complex unit rotor has 1 angle DOF (2 raw floats pre-projection); report exact float count!
    core_scalars = 2 * (n_a + n_b) + (2 * n_harmonics) * r + r
    total_scalars = core_scalars + n_classes * r + n_classes
    return {
        "family": f"so2_fourier_H{n_harmonics}",
        "core_rotor_scalars": int(core_scalars),
        "total_scalars_with_Q": int(total_scalars),
        "logit_rank_99": int(r),
        "unseen_acc": round(unseen_acc, 4),
        "unseen_hits": f"{int(round(unseen_acc * len(te_idx)))}/{len(te_idx)}",
        "dark_matter_pct": round(100.0 * dm_frac, 3),
        "logit_cos": round(cos, 5),
        "learned_step_angle_deg": round(step_deg, 2),
        "expected_step_angle_deg": round(360.0 / n_a, 2),
        "phase_polygon_coherence": round(step_coherence, 4),
    }


def cyclic_fourier_ring_r2(H_np, class_labels: List[int], period: int) -> Dict[str, Any]:
    import numpy as np

    centroids = []
    angles = []
    for c in range(period):
        mask = [i for i, y in enumerate(class_labels) if y == c]
        if not mask:
            continue
        centroids.append(H_np[mask].astype(np.float64).mean(axis=0))
        angles.append(2.0 * math.pi * c / period)
    C = np.stack(centroids, axis=0)
    Cc = C - C.mean(axis=0, keepdims=True)
    tot_var = float(np.sum(Cc ** 2)) + 1e-18
    best_r2 = 0.0
    best_k = 1
    ang = np.array(angles)
    for k in range(1, max(2, period // 2 + 1)):
        B = np.stack([np.cos(k * ang), np.sin(k * ang)], axis=1)
        coef, _, _, _ = np.linalg.lstsq(B, Cc, rcond=None)
        recon = B @ coef
        r2 = float(np.sum(recon ** 2) / tot_var)
        if r2 > best_r2:
            best_r2 = r2
            best_k = k
    return {"ring_r2": round(best_r2, 4), "best_harmonic": best_k}


def fit_2d_clock_plane(H_train, y_train: List[int], period: int) -> Tuple[Any, Any, float]:
    """Extract oriented 2D orthonormal basis U (D x 2) and center mu (D,) for a cyclic clock ring.
    Strictly fit on training prompts ONLY! Guarantees +angle = advancing forward (+1 month / +1 day).
    """
    import numpy as np

    H = H_train.astype(np.float64)
    y_arr = np.array(y_train, dtype=np.int64)
    centroids = np.stack([H[y_arr == c].mean(axis=0) for c in range(period)], axis=0)  # (P, D)
    mu = centroids.mean(axis=0)
    Cc = centroids - mu[None, :]  # (P, D)

    ang = np.array([2.0 * math.pi * c / period for c in range(period)])
    B = np.stack([np.cos(ang), np.sin(ang)], axis=1)  # (P, 2)
    coef, _, _, _ = np.linalg.lstsq(B, Cc, rcond=None)  # (2, D) -> rows are cos-axis and sin-axis!
    # Orthonormalize [cos_axis, sin_axis] while preserving orientation (+cos -> +sin = forward +1 step!)
    u1 = coef[0] / (np.linalg.norm(coef[0]) + 1e-12)
    v2 = coef[1] - np.dot(coef[1], u1) * u1
    u2 = v2 / (np.linalg.norm(v2) + 1e-12)
    U = np.stack([u1, u2], axis=1)  # (D, 2) orthonormal, oriented!

    # Verify oriented phase progression on centroids
    coords = Cc @ U  # (P, 2)
    ph = np.arctan2(coords[:, 1], coords[:, 0])
    step_vec = np.mean(np.exp(1j * (ph[(np.arange(period) + 1) % period] - ph)))
    if np.angle(step_vec) < 0:
        U[:, 1] = -U[:, 1]
    r2 = float(np.sum((B @ coef) ** 2) / (np.sum(Cc ** 2) + 1e-18))
    return mu, U, round(r2, 4)


def rotate_in_2d_plane_torch(h, mu_t, U_t, delta_deg: float):
    """Apply exact 2x2 SO(2) rotation R(delta_deg) ONLY inside the 2D subspace spanned by U_t.
    All orthogonal 3,582 dimensions remain 100.000% untouched!
    h: (B, D) in float32/bfloat16; mu_t: (D,); U_t: (D, 2)
    """
    import torch

    orig_dtype = h.dtype
    hf = h.to(torch.float32)
    rad = math.radians(delta_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Row-vector rotation: [x', y'] = [x*c - y*s, x*s + y*c]
    R_T = torch.tensor([[c, s], [-s, c]], dtype=torch.float32, device=h.device)
    centered = hf - mu_t.unsqueeze(0)
    coords = centered @ U_t               # (B, 2)
    rot_coords = coords @ R_T             # (B, 2)
    delta = (rot_coords - coords) @ U_t.T # (B, D)
    return (hf + delta).to(orig_dtype)


def xray_one_head_ov(W_v_head, W_o_head) -> Dict[str, Any]:
    import numpy as np

    Wv = W_v_head.astype(np.float64)
    Wo = W_o_head.astype(np.float64)
    M = Wv @ Wo
    ev = np.linalg.eigvals(M)
    ev = ev[np.argsort(np.abs(ev))[::-1]]
    top8 = ev[:8]
    rot_frac = float(np.sum(np.abs(top8.imag) ** 2) / (np.sum(np.abs(top8) ** 2) + 1e-18))
    copy_score = float(np.sum(top8.real) / (np.sum(np.abs(top8)) + 1e-18))
    dom_deg = float(math.degrees(math.atan2(ev[0].imag, ev[0].real)))
    return {
        "rot_frac": round(rot_frac, 4),
        "dom_angle_deg": round(dom_deg, 1),
        "copy_score": round(copy_score, 4),
    }


# =============================================================================
# REMOTE A100 EXECUTION
# =============================================================================
def _remote_run_clock_experiment(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[GLASSWING v3.2 CLOCK LAB] Hardware: {gpu_name} | Loading {model_id}...", flush=True)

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

    def sha256_weights() -> str:
        h = hashlib.sha256()
        with torch.no_grad():
            for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
                h.update(name.encode("utf-8"))
                h.update(p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    sha_before = sha256_weights()
    print(f"[DELSHA] Frozen SHA-256 = {sha_before[:24]}... ({time.perf_counter()-t0:.1f}s)", flush=True)

    def chat_wrap(system_msg: str, user_msg: str) -> str:
        msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def resolve_alphabet(labels: List[str], name: str) -> List[int]:
        ids = [int(tok.encode(lab, add_special_tokens=False)[0]) for lab in labels]
        _require(len(set(ids)) == len(ids), f"{name}: non-unique first tokens")
        return ids

    # Build 5 focused benchmark suites (3 cyclic clocks + 2 orthogonal controls)
    months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    sys_mon = "Reply with ONLY the single month name (e.g. January, February, ..., December) and nothing else."
    sys_day = "Reply with ONLY the single day of the week (Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, or Sunday) and nothing else."
    sys_int = "Reply with ONLY the single integer and nothing else."
    sys_gram = "Reply with ONLY the single missing English word (is, are, was, or were) and nothing else."

    tasks: Dict[str, Dict[str, Any]] = {}

    # 1) Months Z_12 (72)
    a, b, y, p = [], [], [], []
    for m0 in range(12):
        for k in range(1, 7):
            a.append(m0); b.append(k - 1); y.append((m0 + k) % 12)
            p.append(chat_wrap(sys_mon, f"The current month is {months[m0]}. What month is {k} months later?"))
    tasks["Months_Z12"] = {"a": a, "b": b, "y": y, "prompts": p, "n_a": 12, "n_b": 6, "period": 12, "labels": months, "ids": resolve_alphabet(months, "Months")}

    # 2) Calendar Days Z_7 (49)
    a, b, y, p = [], [], [], []
    for d0 in range(7):
        for k in range(7):
            a.append(d0); b.append(k); y.append((d0 + k) % 7)
            p.append(chat_wrap(sys_day, f"Today is {days[d0]}. What day of the week is {k} days later?"))
    tasks["Calendar_Z7"] = {"a": a, "b": b, "y": y, "prompts": p, "n_a": 7, "n_b": 7, "period": 7, "labels": days, "ids": resolve_alphabet(days, "Calendar")}

    # 3) Math Mod 7 Z_7 (49)
    a, b, y, p = [], [], [], []
    for x in range(7):
        for z in range(7):
            a.append(x); b.append(z); y.append((x + z) % 7)
            p.append(chat_wrap(sys_int, f"Compute ({x} + {z}) mod 7."))
    tasks["Math_Mod7_Z7"] = {"a": a, "b": b, "y": y, "prompts": p, "n_a": 7, "n_b": 7, "period": 7, "labels": [str(i) for i in range(7)], "ids": resolve_alphabet([str(i) for i in range(7)], "Math7")}

    # 4) Non-Cyclic Control: Python Swap S_2 (64)
    a, b, y, p = [], [], [], []
    for x in range(1, 9):
        for z in range(1, 9):
            a.append(x - 1); b.append(z - 1); y.append(z - 1)
            p.append(chat_wrap(sys_int, f"a = {x}\nb = {z}\na, b = b, a\nprint(a)"))
    tasks["Python_Swap_S2"] = {"a": a, "b": b, "y": y, "prompts": p, "n_a": 8, "n_b": 8, "period": None, "labels": [str(i) for i in range(1, 9)], "ids": resolve_alphabet([str(i) for i in range(1, 9)], "Swap")}

    # 5) Orthogonal Syntax Control: Grammar Aux Z_2 x Z_2 (64)
    nouns = [("The book", "The books"), ("The key", "The keys"), ("The river", "The rivers"), ("The star", "The stars"), ("The bridge", "The bridges"), ("The ship", "The ships"), ("The tree", "The trees"), ("The tower", "The towers")]
    subjs = [s for s, _ in nouns] + [pl for _, pl in nouns]
    frames = [("Right now,", 0), ("Today,", 0), ("Yesterday,", 1), ("Last year,", 1)]
    aux = ["is", "are", "was", "were"]
    a, b, y, p = [], [], [], []
    for si, subj in enumerate(subjs):
        is_pl = 1 if si >= 8 else 0
        for fi, (tp, is_past) in enumerate(frames):
            a.append(si); b.append(fi); y.append(is_past * 2 + is_pl)
            p.append(chat_wrap(sys_gram, f"Fill in the blank with is, are, was, or were: {tp} {subj.lower()} ___ very quiet."))
    tasks["Grammar_Aux"] = {"a": a, "b": b, "y": y, "prompts": p, "n_a": 16, "n_b": 4, "period": None, "labels": aux, "ids": resolve_alphabet(aux, "Grammar")}

    # Pre-tokenize all 5 tasks onto GPU once!
    for tname, td in tasks.items():
        enc = tok(td["prompts"], return_tensors="pt", padding=True).to("cuda")
        td["enc"] = enc
        td["lp"] = enc["attention_mask"].sum(dim=1) - 1
        td["y_t"] = torch.tensor(td["y"], dtype=torch.long, device="cuda")

    cur_batch_lp: List[Any] = [None]

    def eval_task(td: Dict[str, Any], capture_layers: Optional[List[int]] = None) -> Dict[str, Any]:
        enc = td["enc"]
        lp = td["lp"]
        ids = td["ids"]
        y_arr = np.array(td["y"], dtype=np.int64)
        N = enc["input_ids"].shape[0]
        bs = 36
        l_chunks = []
        h_chunks = {l: [] for l in (capture_layers or [])}
        with torch.no_grad():
            for st in range(0, N, bs):
                sl = slice(st, min(N, st + bs))
                lps = lp[sl]
                cur_batch_lp[0] = lps
                out = model(
                    input_ids=enc["input_ids"][sl],
                    attention_mask=enc["attention_mask"][sl],
                    output_hidden_states=bool(capture_layers),
                )
                B = out.logits.shape[0]
                ar = torch.arange(B, device="cuda")
                logits = out.logits[ar, lps, :][:, ids].to(torch.float32).cpu().numpy()
                l_chunks.append(logits)
                if capture_layers:
                    for l in capture_layers:
                        h_chunks[l].append(out.hidden_states[l + 1][ar, lps, :].to(torch.float32).cpu().numpy())
        cur_batch_lp[0] = None
        L_np = np.concatenate(l_chunks, axis=0)
        preds = np.argmax(L_np, axis=-1)
        acc = float((preds == y_arr).mean())
        # Compute clean margin = logit(true) - max(other logits)
        margins = []
        for i in range(N):
            row = L_np[i]
            t_val = row[y_arr[i]]
            o_val = max(row[j] for j in range(len(ids)) if j != y_arr[i])
            margins.append(float(t_val - o_val))
        res = {
            "acc": round(acc, 4),
            "margin": round(float(np.mean(margins)), 4),
            "logits": L_np,
            "preds": preds,
        }
        if capture_layers:
            res["hidden"] = {l: np.concatenate(h_chunks[l], axis=0) for l in capture_layers}
        return res

    # -------------------------------------------------------------------------
    # BASELINE + TEST 1: BLIND SO(2) CYCLIC FOURIER ROTOR CRYSTALS
    # -------------------------------------------------------------------------
    print("\n================ TEST 1: BLIND SO(2) CYCLIC FOURIER ROTOR CRYSTALS ================", flush=True)
    baselines: Dict[str, Dict[str, Any]] = {}
    fourier_crystals: Dict[str, Any] = {}
    for tname, td in tasks.items():
        cap = [14, 16, 18, 20, 22] if td["period"] is not None else [20]
        b_out = eval_task(td, capture_layers=cap)
        ring_l20 = cyclic_fourier_ring_r2(b_out["hidden"][20], td["y"], td["period"])["ring_r2"] if td["period"] else None
        b_out["ring_L20"] = ring_l20
        baselines[tname] = b_out
        print(f"  [BASE {tname:15s}] acc={b_out['acc']*100:5.1f}% | margin={b_out['margin']:+.3f} | ringR2(L20)={ring_l20}", flush=True)

        if td["period"] is not None:
            fit_h2 = fit_blind_so2_fourier_crystal(
                td["a"], td["b"], td["y"], b_out["logits"],
                td["n_a"], td["n_b"], len(td["ids"]), n_harmonics=2, seed=42, n_restarts=8,
            )
            fit_h3 = fit_blind_so2_fourier_crystal(
                td["a"], td["b"], td["y"], b_out["logits"],
                td["n_a"], td["n_b"], len(td["ids"]), n_harmonics=3, seed=42, n_restarts=8,
            )
            fit_h2["compression_core_million_x"] = round(n_params / fit_h2["core_rotor_scalars"] / 1e6, 1)
            fit_h3["compression_core_million_x"] = round(n_params / fit_h3["core_rotor_scalars"] / 1e6, 1)
            fourier_crystals[tname] = {"H2": fit_h2, "H3": fit_h3}
            print(
                f"    -> SO(2) H2 ({fit_h2['core_rotor_scalars']} core sc, {fit_h2['compression_core_million_x']}M x): "
                f"unseen={fit_h2['unseen_hits']} ({fit_h2['unseen_acc']*100:.1f}%) | DM={fit_h2['dark_matter_pct']:.2f}% | "
                f"cos={fit_h2['logit_cos']:+.4f} | step={fit_h2['learned_step_angle_deg']:+.1f}deg (exp {fit_h2['expected_step_angle_deg']:.1f}deg, coh={fit_h2['phase_polygon_coherence']:.3f})",
                flush=True,
            )
            print(
                f"    -> SO(2) H3 ({fit_h3['core_rotor_scalars']} core sc, {fit_h3['compression_core_million_x']}M x): "
                f"unseen={fit_h3['unseen_hits']} ({fit_h3['unseen_acc']*100:.1f}%) | DM={fit_h3['dark_matter_pct']:.2f}% | "
                f"cos={fit_h3['logit_cos']:+.4f} | step={fit_h3['learned_step_angle_deg']:+.1f}deg (coh={fit_h3['phase_polygon_coherence']:.3f})",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # TEST 2: CAUSAL ABLATION OF BLINDLY-DISCOVERED 90° CLOCK HEADS vs CONTROLS
    # -------------------------------------------------------------------------
    print("\n================ TEST 2: MUTING 90° ROTATIONAL HEADS vs COPY / ANTI-COPY / RANDOM ================", flush=True)

    # Pre-cache per-task head means for clean mean-ablation (same Jubilee Savant / Glasswing zero-drift hook!)
    def cache_task_head_means(td: Dict[str, Any]) -> Dict[Tuple[int, int], Any]:
        means = {}
        hs = []
        for l in range(n_layers):
            def make_fn(li):
                def fn(mod, args):
                    x = args[0].detach()
                    B, T, D = x.shape
                    m = x.view(B, T, n_heads, d_head).mean(dim=(0, 1))
                    means[li] = m.clone()
                return fn
            hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_fn(l)))
        with torch.no_grad():
            model(input_ids=td["enc"]["input_ids"][:32], attention_mask=td["enc"]["attention_mask"][:32])
        for h in hs:
            h.remove()
        return means

    task_means = {tn: cache_task_head_means(td) for tn, td in tasks.items()}

    def eval_with_head_cuts(td: Dict[str, Any], tname: str, cuts: List[Tuple[int, int]], capture_l20: bool = False) -> Dict[str, Any]:
        by_layer: Dict[int, List[int]] = {}
        for l, h in cuts:
            by_layer.setdefault(l, []).append(h)
        hs = []
        means_l = task_means[tname]
        for l, hlist in by_layer.items():
            def make_hook(li, hl):
                def fn(mod, args):
                    x = args[0].clone()
                    B, T, D = x.shape
                    xv = x.view(B, T, n_heads, d_head)
                    for hh in hl:
                        xv[:, :, hh, :] = means_l[li][hh].view(1, 1, d_head)
                    return (x,) + args[1:]
                return fn
            hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_hook(l, hlist)))
        out = eval_task(td, capture_layers=[20] if capture_l20 else None)
        for h in hs:
            h.remove()
        ring = cyclic_fourier_ring_r2(out["hidden"][20], td["y"], td["period"])["ring_r2"] if (capture_l20 and td["period"]) else None
        return {
            "acc": out["acc"],
            "margin": out["margin"],
            "delta_margin": round(out["margin"] - baselines[tname]["margin"], 4),
            "ring_L20": ring,
        }

    # Build 5 depth-matched random non-rotational control sets matching TOP5_ROT_HEADS layers [10, 12, 13, 14, 16]
    rot_set = set(TOP12_ROT_HEADS)
    rng_ctrl = np.random.default_rng(2026)
    random5_sets = []
    for _ in range(5):
        s_cut = []
        for l_match in [10, 12, 13, 14, 16]:
            avail = [h for h in range(n_heads) if (l_match, h) not in rot_set]
            s_cut.append((l_match, int(rng_ctrl.choice(avail))))
        random5_sets.append(s_cut)

    ablation_groups = {
        "TOP5_90DEG_ROTATIONAL": TOP5_ROT_HEADS,
        "TOP12_ROTATIONAL": TOP12_ROT_HEADS,
        "TOP6_PURE_COPY": TOP6_COPY_HEADS,
        "TOP6_PURE_ANTICOPY": TOP6_ANTICOPY_HEADS,
    }
    test2_results: Dict[str, Any] = {}
    for gname, gcuts in ablation_groups.items():
        test2_results[gname] = {}
        row_strs = []
        for tname, td in tasks.items():
            r = eval_with_head_cuts(td, tname, gcuts, capture_l20=(td["period"] is not None))
            test2_results[gname][tname] = r
            r_tag = f" ring={r['ring_L20']:.3f}" if r["ring_L20"] is not None else ""
            row_strs.append(f"{tname}:{r['acc']*100:4.1f}%({r['delta_margin']:+.2f}{r_tag})")
        print(f"  [{gname:22s}] " + " | ".join(row_strs), flush=True)

    # Evaluate 5 depth-matched random controls and average!
    rand_agg: Dict[str, Any] = {}
    for tname, td in tasks.items():
        runs = [eval_with_head_cuts(td, tname, rc, capture_l20=(td["period"] is not None)) for rc in random5_sets]
        rand_agg[tname] = {
            "mean_acc": round(float(np.mean([x["acc"] for x in runs])), 4),
            "mean_delta_margin": round(float(np.mean([x["delta_margin"] for x in runs])), 4),
            "mean_ring_L20": round(float(np.mean([x["ring_L20"] for x in runs])), 4) if td["period"] else None,
        }
    test2_results["RAND5_DEPTH_MATCHED_CTRL"] = rand_agg
    print(
        "  [RAND5_DEPTH_MATCHED   ] "
        + " | ".join(
            f"{tn}:{rand_agg[tn]['mean_acc']*100:4.1f}%({rand_agg[tn]['mean_delta_margin']:+.2f}"
            + (f" ring={rand_agg[tn]['mean_ring_L20']:.3f})" if rand_agg[tn]["mean_ring_L20"] is not None else ")")
            for tn in tasks
        ),
        flush=True,
    )

    # -------------------------------------------------------------------------
    # TEST 3: DIRECT CAUSAL DISCOVERY OF MONTHS Z_12 & CALENDAR Z_7 CLOCK HEADS
    #         + EXACT W_OV X-RAY SIGNATURE OF EVERY DISCOVERED CLOCK HEAD!
    # -------------------------------------------------------------------------
    print("\n================ TEST 3: DIRECT CAUSAL DISCOVERY OF TRUE CLOCK HEADS ================", flush=True)
    test3_results: Dict[str, Any] = {}
    discovered_top12_sets: Dict[str, set] = {}

    for tname in ("Months_Z12", "Calendar_Z7"):
        td = tasks[tname]
        # Stage A: All 28 layer ablations
        layer_drops = []
        for l in range(n_layers):
            all_h = [(l, h) for h in range(n_heads)]
            r = eval_with_head_cuts(td, tname, all_h, capture_l20=False)
            layer_drops.append((l, round(-r["delta_margin"], 4), r["acc"]))
        layer_drops.sort(key=lambda x: abs(x[1]), reverse=True)
        top6_layers = [x[0] for x in layer_drops[:6]]
        print(f"  [{tname}] Top-6 causal layers (drop in margin): {layer_drops[:6]}", flush=True)

        # Stage B: Scan ALL 28 Q-heads inside top-6 layers (168 cuts -> ~8s on A100!)
        head_scores = []
        for l in top6_layers:
            attn = model.model.layers[l].self_attn
            Wv_l = attn.v_proj.weight.detach().to(torch.float32).cpu().numpy().reshape(n_kv, d_head, d_model)
            Wo_l = attn.o_proj.weight.detach().to(torch.float32).cpu().numpy().reshape(d_model, n_heads, d_head)
            for h in range(n_heads):
                r = eval_with_head_cuts(td, tname, [(l, h)], capture_l20=False)
                drop = round(-r["delta_margin"], 4)
                xr = xray_one_head_ov(Wv_l[h // gqa], Wo_l[:, h, :])
                head_scores.append({
                    "head": f"L{l}.H{h}",
                    "layer": l,
                    "head_idx": h,
                    "kv_group": h // gqa,
                    "margin_drop": drop,
                    "acc_after_cut": r["acc"],
                    "xray_rot_frac": xr["rot_frac"],
                    "xray_dom_angle_deg": xr["dom_angle_deg"],
                    "xray_copy_score": xr["copy_score"],
                })
        head_scores.sort(key=lambda d: d["margin_drop"], reverse=True)
        top10 = head_scores[:10]
        discovered_top12_sets[tname] = {d["head"] for d in head_scores[:12]}
        # Test cutting top-6 discovered clock heads simultaneously!
        top6_cuts = [(d["layer"], d["head_idx"]) for d in head_scores[:6]]
        joint6 = eval_with_head_cuts(td, tname, top6_cuts, capture_l20=True)
        test3_results[tname] = {
            "top6_layers": layer_drops[:6],
            "top10_causal_clock_heads": top10,
            "joint_cut_top6_heads": joint6,
        }
        print(f"    Top-6 causal clock heads for {tname}:", flush=True)
        for d in top10[:6]:
            print(
                f"      {d['head']:7s}(KV{d['kv_group']}): drop={d['margin_drop']:+.3f} (acc={d['acc_after_cut']*100:5.1f}%) | "
                f"W_OV rot={d['xray_rot_frac']:.3f} ang={d['xray_dom_angle_deg']:+6.1f}deg copy={d['xray_copy_score']:+.3f}",
                flush=True,
            )
        print(
            f"    Joint cut of top-6 {tname} heads -> acc={joint6['acc']*100:.1f}% "
            f"(margin {baselines[tname]['margin']:+.2f} -> {joint6['margin']:+.2f}) | L20 ringR2={joint6['ring_L20']}",
            flush=True,
        )

    shared_clock_heads = sorted(discovered_top12_sets["Months_Z12"] & discovered_top12_sets["Calendar_Z7"])
    clock_jacc = len(shared_clock_heads) / max(1, len(discovered_top12_sets["Months_Z12"] | discovered_top12_sets["Calendar_Z7"]))
    test3_results["months_vs_calendar_top12_overlap"] = {
        "shared_heads": shared_clock_heads,
        "shared_count": len(shared_clock_heads),
        "jaccard": round(clock_jacc, 4),
    }
    print(f"  [TIME CONTINENT HEAD OVERLAP] Months vs Calendar top-12 shared: {len(shared_clock_heads)}/12 ({shared_clock_heads}) | Jaccard={clock_jacc:.3f}", flush=True)

    # -------------------------------------------------------------------------
    # TEST 4: JUBILEE SAVANT LIVE 2D CLOCK-GEAR ROTATION (2 of 3,584 DIMS = 0.056%!!)
    # -------------------------------------------------------------------------
    print("\n================ TEST 4: JUBILEE SAVANT LIVE 2D CLOCK-GEAR ROTATION (2/3,584 DIMS!) ================", flush=True)
    test4_results: Dict[str, Any] = {}

    def run_2d_gear_rotation_suite(tname: str, shifts: List[int], steer_layers: List[int]) -> Dict[str, Any]:
        td = tasks[tname]
        P = td["period"]
        N = len(td["y"])
        # Strict 75/25 split: fit the 2D clock plane ONLY on 75% train prompts, evaluate on ALL and UNSEEN 25%!
        rng_s = np.random.default_rng(42)
        perm = rng_s.permutation(N)
        n_tr = int(round(0.75 * N))
        tr_idx = perm[:n_tr]
        te_idx = perm[n_tr:]
        y_all = np.array(td["y"], dtype=np.int64)
        y_tr = [td["y"][i] for i in tr_idx]

        planes_t = {}
        plane_r2s = {}
        for l in steer_layers:
            H_tr = baselines[tname]["hidden"][l][tr_idx]
            mu_l, U_l, r2_l = fit_2d_clock_plane(H_tr, y_tr, P)
            planes_t[l] = (
                torch.tensor(mu_l, dtype=torch.float32, device="cuda"),
                torch.tensor(U_l, dtype=torch.float32, device="cuda"),
            )
            plane_r2s[f"L{l}"] = r2_l

        # Random 2D orthonormal control plane (strict negative control!)
        rng_r = np.random.default_rng(999)
        rand_planes_t = {}
        for l in steer_layers:
            Q_r, _ = np.linalg.qr(rng_r.normal(size=(d_model, 2)))
            rand_planes_t[l] = (planes_t[l][0], torch.tensor(Q_r, dtype=torch.float32, device="cuda"))

        def test_shift(step_shift: int, use_random_plane: bool = False) -> Dict[str, Any]:
            deg_total = step_shift * (360.0 / P)
            # Split angle evenly across layers if multi-layer helical twist, or 100% at single layer!
            deg_per_layer = deg_total / float(len(steer_layers))
            hs = []
            pl_src = rand_planes_t if use_random_plane else planes_t
            for l in steer_layers:
                mu_l, U_l = pl_src[l]
                def make_rot_hook(m_t, u_t, angle):
                    def fn(mod, args, out):
                        lps = cur_batch_lp[0]
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            B = h.shape[0]
                            ar = torch.arange(B, device=h.device)
                            h[ar, lps, :] = rotate_in_2d_plane_torch(h[ar, lps, :], m_t, u_t, angle)
                            return (h,) + out[1:]
                        else:
                            h = out.clone()
                            B = h.shape[0]
                            ar = torch.arange(B, device=h.device)
                            h[ar, lps, :] = rotate_in_2d_plane_torch(h[ar, lps, :], m_t, u_t, angle)
                            return h
                    return fn
                hs.append(model.model.layers[l].register_forward_hook(make_rot_hook(mu_l, U_l, deg_per_layer)))
            out = eval_task(td, capture_layers=None)
            for h in hs:
                h.remove()
            preds = out["preds"]
            target_shifted = (y_all + step_shift) % P
            target_orig = y_all
            hit_all = float((preds == target_shifted).mean())
            hit_unseen = float((preds[te_idx] == target_shifted[te_idx]).mean())
            orig_all = float((preds == target_orig).mean())
            circ_err = np.minimum((preds - target_shifted) % P, (target_shifted - preds) % P)
            within1 = float((circ_err <= 1).mean())
            return {
                "shift_steps": step_shift,
                "angle_deg": round(deg_total, 1),
                "exact_shifted_hit_all": round(hit_all, 4),
                "exact_shifted_hit_unseen": round(hit_unseen, 4),
                "within_1step_all": round(within1, 4),
                "orig_unmoved_acc": round(orig_all, 4),
            }

        rows = [test_shift(s, use_random_plane=False) for s in shifts]
        ctrl_row = test_shift(shifts[min(2, len(shifts) - 1)], use_random_plane=True)
        return {
            "steer_layers": steer_layers,
            "train_plane_r2": plane_r2s,
            "rotations": rows,
            "random_2d_plane_control": ctrl_row,
        }

    # Test single-layer L16, L18, L20 AND gentle 3-layer helical twist [L16, L18, L20]!
    for label, tname, shifts, layers in [
        ("Months_Z12_L16_single2D", "Months_Z12", [1, 2, 3, 6, -1], [16]),
        ("Months_Z12_L18_single2D", "Months_Z12", [1, 2, 3, 6, -1], [18]),
        ("Months_Z12_L20_single2D", "Months_Z12", [1, 2, 3, 6, -1], [20]),
        ("Months_Z12_L16_18_20_helical", "Months_Z12", [1, 2, 3, 6, -1], [16, 18, 20]),
        ("Calendar_Z7_L18_single2D", "Calendar_Z7", [1, 2, 3, -1], [18]),
        ("Calendar_Z7_L20_single2D", "Calendar_Z7", [1, 2, 3, -1], [20]),
    ]:
        res4 = run_2d_gear_rotation_suite(tname, shifts, layers)
        test4_results[label] = res4
        print(f"  [{label:26s}] plane_R2={res4['train_plane_r2']}", flush=True)
        for r in res4["rotations"]:
            print(
                f"    shift {r['shift_steps']:+2d} ({r['angle_deg']:+6.1f}deg): "
                f"EXACT shifted hit = {r['exact_shifted_hit_all']*100:5.1f}% all / {r['exact_shifted_hit_unseen']*100:5.1f}% unseen "
                f"(within±1={r['within_1step_all']*100:5.1f}% | unmoved={r['orig_unmoved_acc']*100:5.1f}%)",
                flush=True,
            )
        cr = res4["random_2d_plane_control"]
        print(
            f"    [RANDOM 2D PLANE CTRL] shift {cr['shift_steps']:+2d}: "
            f"shifted hit={cr['exact_shifted_hit_all']*100:5.1f}% | unmoved={cr['orig_unmoved_acc']*100:5.1f}%",
            flush=True,
        )

    sha_after = sha256_weights()
    delsha_zero = (sha_before == sha_after)
    _require(delsha_zero, "DelSHA == 0 violated!")

    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"\n[GLASSWING v3.2 CLOCK LAB COMPLETE] DelSHA==0: {delsha_zero} | Peak VRAM: {peak_vram} GB | Elapsed: {elapsed}s", flush=True)

    return {
        "engine": "Project Glasswing v3.2 + Jubilee Savant — 90° Clock Heads, SO(2) Fourier Crystals & Live 2D Gear Rotation",
        "model": model_id,
        "params": n_params,
        "gpu": gpu_name,
        "delsha_before": sha_before,
        "delsha_after": sha_after,
        "delsha_zero": delsha_zero,
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": elapsed,
        "test1_so2_fourier_crystals": fourier_crystals,
        "test2_rotational_head_causal_ablation": test2_results,
        "test3_direct_clock_head_discovery": test3_results,
        "test4_jubilee_savant_2d_clock_gear_rotation": test4_results,
    }


def _run_local_preflight() -> int:
    import numpy as np
    import torch

    rng = np.random.default_rng(7)
    # 1) Test blind SO(2) Fourier Rotor Crystal on noisy Z_12 clock!
    a, b, y, L, H = [], [], [], [], []
    angles = np.array([2.0 * math.pi * k / 12.0 for k in range(12)])
    ring2 = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    proj = rng.normal(0, 1, size=(2, 64))
    for m0 in range(12):
        for k in range(1, 7):
            c = (m0 + k) % 12
            a.append(m0); b.append(k - 1); y.append(c)
            L.append([6.0 * math.cos(2.0 * math.pi * (c - j) / 12.0) + 1.5 * math.cos(4.0 * math.pi * (c - j) / 12.0) for j in range(12)])
            H.append(ring2[c] @ proj + rng.normal(0, 0.02, size=64))
    L_np = np.array(L, dtype=np.float64)
    H_np = np.array(H, dtype=np.float64)
    fit = fit_blind_so2_fourier_crystal(a, b, y, L_np, 12, 6, 12, n_harmonics=2, seed=42, n_restarts=4)
    _require(fit["unseen_acc"] == 1.0 and fit["dark_matter_pct"] < 1.0, f"SO(2) fitter failed: {fit}")

    # 2) Test 2D Clock-Gear Rotation shifts month 0 -> month 3 at +90 deg with zero orthogonal drift!
    mu, U, r2 = fit_2d_clock_plane(H_np, y, 12)
    h_t = torch.tensor(H_np, dtype=torch.float32)
    mu_t = torch.tensor(mu, dtype=torch.float32)
    U_t = torch.tensor(U, dtype=torch.float32)
    h_rot = rotate_in_2d_plane_torch(h_t, mu_t, U_t, 90.0).numpy()
    # Orthogonal complement must be 100% unchanged!
    P_perp = np.eye(64) - U @ U.T
    ortho_err = float(np.max(np.abs((h_rot - H_np) @ P_perp)))
    # Rotated centroids should match +3 month centroids!
    c0 = H_np[np.array(y) == 0].mean(axis=0)
    c3 = H_np[np.array(y) == 3].mean(axis=0)
    c0_rot = h_rot[np.array(y) == 0].mean(axis=0)
    cos_shift = float(np.dot(c0_rot - mu, c3 - mu) / (np.linalg.norm(c0_rot - mu) * np.linalg.norm(c3 - mu) + 1e-12))
    _require(ortho_err < 1e-5 and cos_shift > 0.995, f"2D gear rotation failed: ortho={ortho_err}, cos={cos_shift}")

    print(json.dumps({
        "preflight": "ALL_CLOCK_LAB_KERNELS_PASS",
        "z12_so2_rotor_fit": fit,
        "clock_plane_r2": r2,
        "gear_90deg_shift_cos": round(cos_shift, 6),
        "orthogonal_3582d_drift": ortho_err,
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Glasswing v3.2 + Jubilee Savant — 90° Clock Heads & 2D Gear Rotation")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)

    if args.preflight:
        return _run_local_preflight()

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-clock-heads-and-fourier-v32")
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
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_clock_heads_and_fourier_modal.py")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=900)(_remote_run_clock_experiment)

    print(f"[LAUNCHER] Dispatching Glasswing v3.2 Clock Heads + SO(2) Fourier + 2D Gear Rotation ({args.model})...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_out = out_dir / "clock_heads_and_fourier_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ GLASSWING v3.2 CLOCK LAB SAVED ================")
    print(f"Saved: {p_out}")
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
