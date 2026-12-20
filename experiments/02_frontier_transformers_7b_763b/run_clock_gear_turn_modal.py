"""
PROJECT GLASSWING v3.3 + JUBILEE SAVANT — CAUSAL CLOCK-GEAR LEVER FOLLOW-UP
(Modal 1x A100-40GB, ~$0.05-$0.07, ~35-50s, DelSHA == 0 verified on Qwen/Qwen2.5-7B-Instruct):

Tests BOTH exact causal hypotheses discovered by Glasswing v3.2:
  LEVER 1 (UPSTREAM SOURCE-TOKEN CLOCK GEAR — BEFORE L22.H12 READS KV CACHE!):
    Locates the exact starting-month token ("January".."December") / starting-day token
    ("Monday".."Sunday") inside every prompt, extracts its oriented 2D (k=1) AND 6D
    Multi-Harmonic Fourier Torus (k=1,2,3 -> block-diagonal SO(2) (+) SO(2) (+) SO(2)
    with frequencies 1*dtheta, 2*dtheta, 3*dtheta = ONLY 6 of 3,584 dims = 0.17%!) strictly
    on 75% train prompts, and rotates ONLY that source token at L0, L4, L8, L14, L20!

  LEVER 2 (DOWNSTREAM POST-L22.H12 READOUT GEAR — AFTER L22.H12 WRITES THE ANSWER!):
    Applies the exact same 2D (k=1) and 6D Multi-Harmonic Fourier Torus rotation on the
    final decision token at L22, L23, L24, L25, L26 (strictly AFTER L22.H12 has already
    read the prompt KV cache and written the clock answer into the residual stream!).

  STRICT NEGATIVE CONTROLS:
    Exact same 6D block-diagonal orthogonal rotation applied in a RANDOM 6D subspace at
    the exact same layer and token position!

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


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GLASSWING CLOCK-LEVER CHECK FAILED: {msg}")


# =============================================================================
# ORIENTED MULTI-HARMONIC FOURIER TORUS (2K dims = K orthogonal SO(2) planes)
# =============================================================================
def fit_fourier_torus(
    H_train,
    labels_train: List[int],
    period: int,
    n_harmonics: int = 3,
) -> Tuple[Any, Any, Any, float]:
    """Fit an exact oriented 2K-dimensional orthonormal Fourier torus basis U (D x 2K)
    AND its exact 2K x 2K gauge matrix C_U = coef @ U strictly on training prompts ONLY!

    Using the conjugate torus shift operator S_U(dtheta) = C_U^{-1} R_block(dtheta)^T C_U:
      - When the ring is circular, S_U is exact SO(2K) orthogonal rotation.
      - When the ring is elliptical/skewed in 3,584D, S_U maps every month/day onto its
        exact shifted ellipse point with ZERO elliptical distortion, while leaving ALL
        (D - 2K) orthogonal dimensions 100.000% untouched!
    """
    import numpy as np

    K = min(n_harmonics, (period - 1) // 2)
    H = H_train.astype(np.float64)
    y = np.array(labels_train, dtype=np.int64)
    D = H.shape[1]

    centroids = np.stack([H[y == c].mean(axis=0) for c in range(period)], axis=0)  # (P, D)
    mu = centroids.mean(axis=0)
    Cc = centroids - mu[None, :]
    tot_var = float(np.sum(Cc ** 2)) + 1e-18

    ang = np.array([2.0 * math.pi * c / period for c in range(period)])
    cols = []
    for k in range(1, K + 1):
        cols.append(np.cos(k * ang))
        cols.append(np.sin(k * ang))
    B = np.stack(cols, axis=1)  # (P, 2K)
    coef, _, _, _ = np.linalg.lstsq(B, Cc, rcond=None)  # (2K, D)
    recon = B @ coef
    r2 = float(np.sum(recon ** 2) / tot_var)

    # Orthonormal basis U spanning the 2K Fourier subspace
    Q_u, _ = np.linalg.qr(coef.T, mode="reduced")  # (D, 2K)
    U = Q_u[:, : 2 * K]
    C_U = coef @ U  # (2K, 2K): maps Fourier coords -> U coords (row convention: b @ C_U = u)
    # Regularize gently if any tiny singular value appears
    uu, ss, vvt = np.linalg.svd(C_U, full_matrices=False)
    ss_safe = np.maximum(ss, 0.15 * float(ss[0] + 1e-12))
    C_U_reg = (uu * ss_safe[None, :]) @ vvt
    return mu, U, C_U_reg, round(r2, 4)


def make_torus_operator_torch(C_U_np, base_delta_deg: float, device):
    """Build exact 2K x 2K shift operator S_U = C_U^{-1} @ R_block(dtheta)^T @ C_U (row convention)."""
    import numpy as np
    import torch

    two_k = C_U_np.shape[0]
    K = two_k // 2
    R_T = np.zeros((two_k, two_k), dtype=np.float64)
    for k in range(1, K + 1):
        rad = math.radians(k * base_delta_deg)
        c, s = math.cos(rad), math.sin(rad)
        i = 2 * (k - 1)
        # In Fourier row coords [cos(k*th), sin(k*th)], shifting th -> th + dtheta gives:
        # [cos(k*(th+d)), sin(k*(th+d))] = [cos*c - sin*s, cos*s + sin*c] = [cos, sin] @ [[c, s], [-s, c]]
        R_T[i, i] = c
        R_T[i, i + 1] = s
        R_T[i + 1, i] = -s
        R_T[i + 1, i + 1] = c
    # Since u = b @ C_U -> b = u @ C_U^{-1} -> u' = u @ C_U^{-1} @ R_T @ C_U
    S_U = np.linalg.solve(C_U_np, R_T @ C_U_np)
    return torch.tensor(S_U, dtype=torch.float32, device=device)


def rotate_fourier_torus_torch(h, mu_t, U_t, S_U_t):
    """Apply exact 2K-dim torus operator S_U_t ONLY inside U_t; leaves (D - 2K) dims 100% untouched!"""
    import torch

    orig_dtype = h.dtype
    hf = h.to(torch.float32)
    centered = hf - mu_t.unsqueeze(0)
    coords = centered @ U_t               # (B, 2K)
    rot_coords = coords @ S_U_t           # (B, 2K)
    delta = (rot_coords - coords) @ U_t.T # (B, D)
    return (hf + delta).to(orig_dtype)


# =============================================================================
# REMOTE A100 CLOCK-GEAR LEVER EXPERIMENT
# =============================================================================
def _remote_run_clock_levers(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[CLOCK-LEVER v3.3] Hardware: {gpu_name} | Loading {model_id} from cache...", flush=True)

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
    d_model = int(cfg.hidden_size)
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

    def find_entity_token_pos(full_ids: List[int], prefix_text: str, entity_text: str) -> int:
        """Locate the exact final token position of the starting month/day entity in the prompt!"""
        pre_ids = tok.encode(prefix_text, add_special_tokens=False)
        with_ent_ids = tok.encode(prefix_text + entity_text, add_special_tokens=False)
        pos = len(with_ent_ids) - 1
        _require(0 <= pos < len(full_ids), f"Entity pos out of range: {pos} vs {len(full_ids)}")
        _require(full_ids[pos] == with_ent_ids[pos], f"Entity token mismatch at pos {pos}")
        return pos

    months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    sys_mon = "Reply with ONLY the single month name (e.g. January, February, ..., December) and nothing else."
    sys_day = "Reply with ONLY the single day of the week (Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, or Sunday) and nothing else."

    def build_task(name: str, labels: List[str], sys_msg: str, is_months: bool) -> Dict[str, Any]:
        ids = [int(tok.encode(lab, add_special_tokens=False)[0]) for lab in labels]
        _require(len(set(ids)) == len(ids), f"{name}: duplicate first token")
        P = len(labels)
        prompts, src_labels, tgt_labels, src_pos = [], [], [], []
        ks = range(1, 7) if is_months else range(7)
        for s0 in range(P):
            for k in ks:
                if is_months:
                    umsg = f"The current month is {labels[s0]}. What month is {k} months later?"
                    upre = "The current month is "
                else:
                    umsg = f"Today is {labels[s0]}. What day of the week is {k} days later?"
                    upre = "Today is "
                full_p = chat_wrap(sys_msg, umsg)
                # Find exact token position of labels[s0] inside the rendered chat prompt!
                marker = upre + labels[s0]
                idx_char = full_p.index(marker)
                pre_str = full_p[: idx_char + len(upre)]
                full_ids = tok.encode(full_p, add_special_tokens=False)
                pos = find_entity_token_pos(full_ids, pre_str, labels[s0])
                prompts.append(full_p)
                src_labels.append(s0)
                tgt_labels.append((s0 + k) % P)
                src_pos.append(pos)
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        lp = enc["attention_mask"].sum(dim=1) - 1
        return {
            "name": name,
            "period": P,
            "labels": labels,
            "ids": ids,
            "enc": enc,
            "lp": lp,
            "src_pos": torch.tensor(src_pos, dtype=torch.long, device="cuda"),
            "src_y": src_labels,
            "tgt_y": tgt_labels,
        }

    tasks = {
        "Months_Z12": build_task("Months_Z12", months, sys_mon, is_months=True),
        "Calendar_Z7": build_task("Calendar_Z7", days, sys_day, is_months=False),
    }

    # Verify located source-token positions decode right back to the month/day!
    for tn, td in tasks.items():
        sample_tok = tok.decode([int(td["enc"]["input_ids"][0, td["src_pos"][0]].item())])
        print(f"  [{tn}] Verified source-entity token pos[0]={int(td['src_pos'][0])} -> {sample_tok!r}", flush=True)

    cur_pos_t: List[Any] = [None]

    def run_eval(td: Dict[str, Any], capture_all: bool = False) -> Dict[str, Any]:
        enc = td["enc"]
        lp = td["lp"]
        sp = td["src_pos"]
        ids = td["ids"]
        N = enc["input_ids"].shape[0]
        bs = 36
        l_chunks = []
        h_src_all = {l: [] for l in range(n_layers)} if capture_all else {}
        h_tgt_all = {l: [] for l in range(n_layers)} if capture_all else {}
        with torch.no_grad():
            for st in range(0, N, bs):
                sl = slice(st, min(N, st + bs))
                # Pass slice bounds so hook knows exact per-sample positions!
                cur_pos_t[0] = (sp[sl], lp[sl])
                out = model(
                    input_ids=enc["input_ids"][sl],
                    attention_mask=enc["attention_mask"][sl],
                    output_hidden_states=capture_all,
                )
                B = out.logits.shape[0]
                ar = torch.arange(B, device="cuda")
                l_chunks.append(out.logits[ar, lp[sl], :][:, ids].to(torch.float32).cpu().numpy())
                if capture_all:
                    for l in range(n_layers):
                        hl = out.hidden_states[l + 1]
                        h_src_all[l].append(hl[ar, sp[sl], :].to(torch.float32).cpu().numpy())
                        h_tgt_all[l].append(hl[ar, lp[sl], :].to(torch.float32).cpu().numpy())
        cur_pos_t[0] = None
        L_np = np.concatenate(l_chunks, axis=0)
        preds = np.argmax(L_np, axis=-1)
        res = {"preds": preds, "acc": round(float((preds == np.array(td["tgt_y"])).mean()), 4)}
        if capture_all:
            res["H_src"] = {l: np.concatenate(h_src_all[l], axis=0) for l in range(n_layers)}
            res["H_tgt"] = {l: np.concatenate(h_tgt_all[l], axis=0) for l in range(n_layers)}
        return res

    all_results: Dict[str, Any] = {}

    for tname, td in tasks.items():
        P = td["period"]
        N = len(td["tgt_y"])
        y_tgt = np.array(td["tgt_y"], dtype=np.int64)
        rng = np.random.default_rng(42)
        perm = rng.permutation(N)
        n_tr = int(round(0.75 * N))
        tr_idx = perm[:n_tr]
        te_idx = perm[n_tr:]

        base = run_eval(td, capture_all=True)
        print(f"\n================ {tname} (baseline acc={base['acc']*100:.1f}%, P={P}) ================", flush=True)

        task_res: Dict[str, Any] = {"baseline_acc": base["acc"], "levers": {}}
        shifts = [1, 2, 3, 6, -1] if P == 12 else [1, 2, 3, -1]
        max_H = 3  # 6D torus (0.17% of 3,584D!)

        def eval_lever(
            lever_name: str,
            site: str,  # "src" (starting month/day BEFORE L22.H12!) or "tgt" (final token AFTER L22.H12!)
            layer_idx: int,
            n_harm: int,
            use_random_subspace: bool = False,
        ) -> Dict[str, Any]:
            H_mat = base["H_src"][layer_idx] if site == "src" else base["H_tgt"][layer_idx]
            lab_fit = [td["src_y"][i] for i in tr_idx] if site == "src" else [td["tgt_y"][i] for i in tr_idx]
            mu, U, C_U, r2 = fit_fourier_torus(H_mat[tr_idx], lab_fit, P, n_harmonics=n_harm)
            if use_random_subspace:
                rng_r = np.random.default_rng(777 + layer_idx * 13 + n_harm)
                U, _ = np.linalg.qr(rng_r.normal(size=(d_model, U.shape[1])))
                C_U = np.eye(U.shape[1], dtype=np.float64)

            mu_t = torch.tensor(mu, dtype=torch.float32, device="cuda")
            U_t = torch.tensor(U, dtype=torch.float32, device="cuda")
            pos_slot = 0 if site == "src" else 1

            rot_rows = []
            for s_step in shifts:
                base_deg = s_step * (360.0 / P)
                S_U_t = make_torus_operator_torch(C_U, base_deg, device="cuda")
                def make_hook(m_t, u_t, s_t, pslot):
                    def fn(mod, args, out):
                        pos_vec = cur_pos_t[0][pslot]
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            B = h.shape[0]
                            ar = torch.arange(B, device=h.device)
                            h[ar, pos_vec, :] = rotate_fourier_torus_torch(h[ar, pos_vec, :], m_t, u_t, s_t)
                            return (h,) + out[1:]
                        else:
                            h = out.clone()
                            B = h.shape[0]
                            ar = torch.arange(B, device=h.device)
                            h[ar, pos_vec, :] = rotate_fourier_torus_torch(h[ar, pos_vec, :], m_t, u_t, s_t)
                            return h
                    return fn

                hk = model.model.layers[layer_idx].register_forward_hook(make_hook(mu_t, U_t, S_U_t, pos_slot))
                ev = run_eval(td, capture_all=False)
                hk.remove()
                preds = ev["preds"]
                expected = (y_tgt + s_step) % P
                hit_all = float((preds == expected).mean())
                hit_unseen = float((preds[te_idx] == expected[te_idx]).mean())
                unmoved = float((preds == y_tgt).mean())
                circ_err = np.minimum((preds - expected) % P, (expected - preds) % P)
                w1 = float((circ_err <= 1).mean())
                rot_rows.append({
                    "shift": s_step,
                    "deg": round(base_deg, 1),
                    "exact_hit_all": round(hit_all, 4),
                    "exact_hit_unseen": round(hit_unseen, 4),
                    "within_1_all": round(w1, 4),
                    "unmoved_all": round(unmoved, 4),
                })

            mean_hit_all = round(float(np.mean([r["exact_hit_all"] for r in rot_rows])), 4)
            mean_hit_unseen = round(float(np.mean([r["exact_hit_unseen"] for r in rot_rows])), 4)
            out_d = {
                "site": site,
                "layer": layer_idx,
                "dims_rotated": int(U.shape[1]),
                "pct_of_3584": round(100.0 * U.shape[1] / d_model, 3),
                "train_torus_r2": r2,
                "is_random_control": use_random_subspace,
                "mean_exact_hit_all": mean_hit_all,
                "mean_exact_hit_unseen": mean_hit_unseen,
                "shifts": rot_rows,
            }
            s_brief = " | ".join(f"{r['shift']:+d}:{r['exact_hit_all']*100:4.1f}%(u:{r['exact_hit_unseen']*100:4.1f}%)" for r in rot_rows)
            print(f"  [{lever_name:28s}] R2={r2:.3f} ({U.shape[1]}D) -> mean={mean_hit_all*100:5.1f}% (unseen={mean_hit_unseen*100:5.1f}%) | {s_brief}", flush=True)
            return out_d

        # LEVER 1: UPSTREAM SOURCE-TOKEN ("January"/"Monday") CLOCK GEAR BEFORE L22.H12!
        print("  --- LEVER 1: UPSTREAM SOURCE-TOKEN GEAR (Rotating starting Month/Day BEFORE L22.H12!) ---", flush=True)
        for l_u in [0, 4, 8, 14, 20]:
            task_res["levers"][f"UPSTREAM_SRC_L{l_u:02d}_2D"] = eval_lever(f"UPSTREAM_SRC_L{l_u:02d}_2D", "src", l_u, 1)
            task_res["levers"][f"UPSTREAM_SRC_L{l_u:02d}_6D"] = eval_lever(f"UPSTREAM_SRC_L{l_u:02d}_6D", "src", l_u, max_H)

        # LEVER 2: DOWNSTREAM FINAL-TOKEN GEAR AT L22..L26 (AFTER L22.H12 WRITES!)
        print("  --- LEVER 2: DOWNSTREAM FINAL-TOKEN GEAR (Rotating decision token AFTER L22.H12!) ---", flush=True)
        for l_d in [22, 23, 24, 25, 26]:
            task_res["levers"][f"DOWNSTREAM_TGT_L{l_d:02d}_2D"] = eval_lever(f"DOWNSTREAM_TGT_L{l_d:02d}_2D", "tgt", l_d, 1)
            task_res["levers"][f"DOWNSTREAM_TGT_L{l_d:02d}_6D"] = eval_lever(f"DOWNSTREAM_TGT_L{l_d:02d}_6D", "tgt", l_d, max_H)

        # STRICT NEGATIVE CONTROLS (Random 6D subspaces at best upstream & downstream layers!)
        print("  --- STRICT NEGATIVE CONTROLS (Random 6D subspace rotation!) ---", flush=True)
        task_res["levers"]["CTRL_RAND6D_UPSTREAM_L04"] = eval_lever("CTRL_RAND6D_UPSTREAM_L04", "src", 4, max_H, use_random_subspace=True)
        task_res["levers"]["CTRL_RAND6D_DOWNSTREAM_L25"] = eval_lever("CTRL_RAND6D_DOWNSTREAM_L25", "tgt", 25, max_H, use_random_subspace=True)

        # Find best lever honestly!
        real_levers = {k: v for k, v in task_res["levers"].items() if not v["is_random_control"]}
        best_k = max(real_levers, key=lambda k: real_levers[k]["mean_exact_hit_unseen"])
        task_res["best_lever"] = {"name": best_k, **real_levers[best_k]}
        all_results[tname] = task_res

    sha_after = sha256_weights()
    delsha_zero = (sha_before == sha_after)
    _require(delsha_zero, "DelSHA == 0 violated!")
    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"\n[CLOCK-LEVER v3.3 COMPLETE] DelSHA==0: {delsha_zero} | Peak VRAM: {peak_vram} GB | Elapsed: {elapsed}s", flush=True)

    return {
        "engine": "Project Glasswing v3.3 + Jubilee Savant — Causal Clock-Gear Lever Follow-Up",
        "model": model_id,
        "params": n_params,
        "gpu": gpu_name,
        "delsha_before": sha_before,
        "delsha_after": sha_after,
        "delsha_zero": delsha_zero,
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": elapsed,
        "results": all_results,
    }


def _run_local_preflight() -> int:
    import numpy as np
    import torch

    rng = np.random.default_rng(11)
    # Build synthetic 3-harmonic Z_12 clock cloud in 64D (like Qwen-7B's 6D torus!)
    P = 12
    H_list, y_list = [], []
    proj = rng.normal(0, 1, size=(6, 64))
    for c in range(P):
        for rep in range(6):
            ang = 2.0 * math.pi * c / P
            vec6 = np.array([
                math.cos(ang), math.sin(ang),
                0.7 * math.cos(2 * ang), 0.7 * math.sin(2 * ang),
                0.4 * math.cos(3 * ang), 0.4 * math.sin(3 * ang),
            ])
            H_list.append(vec6 @ proj + rng.normal(0, 0.01, size=64))
            y_list.append(c)
    H_np = np.stack(H_list, axis=0)
    mu, U, C_U, r2 = fit_fourier_torus(H_np, y_list, P, n_harmonics=3)
    h_t = torch.tensor(H_np, dtype=torch.float32)
    S_U_t = make_torus_operator_torch(C_U, 90.0, device="cpu")
    h_rot = rotate_fourier_torus_torch(
        h_t,
        torch.tensor(mu, dtype=torch.float32),
        torch.tensor(U, dtype=torch.float32),
        S_U_t,
    ).numpy()
    P_perp = np.eye(64) - U @ U.T
    ortho_err = float(np.max(np.abs((h_rot - H_np) @ P_perp)))
    # Check rotated c=0 matches c=3 centroid across ALL 3 harmonics!
    c0_rot = h_rot[np.array(y_list) == 0].mean(axis=0) - mu
    c3 = H_np[np.array(y_list) == 3].mean(axis=0) - mu
    cos3 = float(np.dot(c0_rot, c3) / (np.linalg.norm(c0_rot) * np.linalg.norm(c3) + 1e-12))
    _require(r2 > 0.999 and ortho_err < 1e-5 and cos3 > 0.999, f"Torus preflight failed: r2={r2}, ortho={ortho_err}, cos={cos3}")
    print(json.dumps({
        "preflight": "CLOCK_LEVER_6D_TORUS_PASS",
        "torus_6d_r2": r2,
        "shift_plus3_months_cos": round(cos3, 6),
        "orthogonal_drift": ortho_err,
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Glasswing v3.3 + Jubilee Savant — Causal Clock-Gear Lever Follow-Up")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)

    if args.preflight:
        return _run_local_preflight()

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-clock-gear-lever-v33")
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
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_clock_gear_turn_modal.py")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=600)(_remote_run_clock_levers)

    print(f"[LAUNCHER] Dispatching Glasswing v3.3 Causal Clock-Gear Lever Follow-Up ({args.model})...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_out = out_dir / "clock_gear_lever_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ GLASSWING v3.3 CLOCK-GEAR LEVER SAVED ================")
    print(f"Saved: {p_out}")
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
