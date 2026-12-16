"""
GLASSWING v9 — FIRST NEURAL CRYSTALLOGRAPHY OF STANFORD'S NEXT-CONCEPT MODELING (NCM, arXiv:2610.14162)!
Codebase: HazyResearch/ncm (MIT License) | Checkpoints: hazyresearch/ncm-checkpoints (sudoku/hard + lm1b/small)
Hardware: Modal A100-40GB | Persistent Volume: jubilee-v5-horizon-cache (/cache/ncm_cache)
Estimated Cost: ~$0.03-$0.05 (~60-100s incl. fast 1-time repo/checkpoint fetch)

4TH COMPLETELY DIFFERENT NEURAL PARADIGM:
  - Autoregressive Causal Attention (Qwen / DeepSeek 124M..763B)
  - Masked Bidirectional Bio-Encoder (ESM-2 650M/3B) + 3D All-Atom Diffusion (Boltz-2)
  - 0%-Attention Pure State-Space Model (Falcon-Mamba-7B) + 10%-Attention Hybrid (Granite-4.0-H)
  - NOW -> TWO-STAGE NON-AUTOREGRESSIVE PARALLEL COARSE-TO-FINE CONCEPT MODELING (Stanford NCM):
      Stage 1: Multiscale Residual VQ-VAE Tokenizer (12 levels: 1 -> 2 -> ... -> 89 / 128 codes!)
      Stage 2: Block-Diagonal Parallel Concept Generator (ZERO left-to-right token causality!)

5 WORLD-FIRST EXPERIMENTS (ALL WITH STRICT CONTROLS & DelSHA == 0!):
  PROBE N1 — ZERO-PROMPT W_OV WEIGHT X-RAY ON BOTH PARALLEL GENERATORS & VQ-VAE TOKENIZERS:
    - Exact Sylvester W_OV X-Ray on sudoku/hard (8L x 8H = 64 heads) + VQ-VAE Encoder (4L)
      AND lm1b/small (12L x 12H = 144 heads) + VQ-VAE Encoder (6L) & Decoder (4L)!
    - Tests whether Laws 1-3 (Spectral Hourglass, ~90deg Pure Rotators, Early Anti-Copy -> Late Copy)
      STILL crystallize inside a NON-AUTOREGRESSIVE block-diagonal parallel concept generator!

  PROBE N2 — MULTISCALE RESIDUAL VQ-VAE CODEBOOK CRYSTALLOGRAPHY (LEVEL 0 -> LEVEL 11):
    - Measures codebook effective rank, wire orthogonality (mean |cos|), residual norm decay, and
      active utilization across all 12 resolution levels on BOTH sudoku/hard & lm1b!
    - Directly tests whether NCM's tokenizer hard-wires our Globe -> Wire collapse across levels!

  PROBE N3 — CRACKING THE PARALLEL SUDOKU-HARD PHASE TRANSITION (64 REAL HARD TEST PUZZLES):
    - Decodes all 12 coarse-to-fine trajectory passes (len 1 -> 89) on 64 real hard puzzles!
    - Tracks blank-cell solve accuracy, full-board exact solve rate, Sudoku rule violations/board,
      and continuous latent d90 rank across all 12 hierarchy levels!

  PROBE N4 — BLIND RECOVERY OF THE 9x9 SUDOKU CONSTRAINT GRAPH FROM CONCEPT SHOCKWAVES:
    - Perturbs individual given clues and measures the exact 81-cell continuous latent ripple across
      Coarse (L4: 9 codes), Mid (L8: 26 codes), and Fine (L12: 89 codes) concept levels!
    - Tests Same-Constraint Peers (same row/col/3x3-box = 20 cells) vs. Non-Peers (60 cells):
      Peer/Non-Peer shockwave ratio & blind AUROC for recovering the 9x9 Sudoku rules graph!

  PROBE N5 — JUBILEE SAVANT NCM: COARSE LEVEL-0 CONCEPT CODE SURGERY (DelSHA == 0!):
    - Sudoku-Hard: Sweeps ALL 16 possible 4-bit Level-0 concept codes (initial_codes=0..15) on solved
      hard puzzles to measure causal global leverage vs. gauge invariance of Level 0!
    - LM1B-Small: Generates parallel 128-token sentences from 12 distinct Level-0 codes at fixed seed
      and measures global lexical divergence vs. same-code baseline!

Zero `assert` statements (`python -O -B` safe). Live blue Modal output (`modal.enable_output()`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_IMAGE = (
    "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime"
    "@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
)
DEFAULT_VOLUME = "jubilee-v5-horizon-cache"
OUT_DIR_LOCAL = Path(__file__).resolve().parent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GLASSWING NCM CHECK FAILED: {msg}")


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


def compute_auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    """Exact rank-based Mann-Whitney AUROC (zero sklearn dependency)."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def svd_d90_d95(H_np) -> Tuple[int, int]:
    import numpy as np

    X = H_np.astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    e = sv ** 2
    cum = np.cumsum(e) / (float(e.sum()) + 1e-18)
    return int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)


def sudoku_89_to_81_positions() -> List[int]:
    """Map 89-token Sudoku string (9 rows of 9 digits separated by 8 '|' tokens) -> 81 cell token indices."""
    pos = []
    for r in range(9):
        base = r * 10
        for c in range(9):
            pos.append(base + c)
    _require(len(pos) == 81 and pos[-1] == 88, f"Bad Sudoku 89->81 map: {len(pos)}, last={pos[-1]}")
    return pos


def sudoku_peer_relation(c1: int, c2: int) -> str:
    """Exact 9x9 Sudoku constraint relation between 0-based cells c1, c2 in 0..80."""
    if c1 == c2:
        return "self"
    r1, k1 = divmod(c1, 9)
    r2, k2 = divmod(c2, 9)
    b1 = (r1 // 3) * 3 + (k1 // 3)
    b2 = (r2 // 3) * 3 + (k2 // 3)
    if r1 == r2:
        return "row"
    if k1 == k2:
        return "col"
    if b1 == b2:
        return "box"
    return "non_peer"


def count_sudoku_violations(digits_81: List[int]) -> int:
    """Count duplicate-digit constraint violations + invalid/blank cells across all 9 rows, 9 cols, 9 boxes."""
    v = 0
    for d in digits_81:
        if d < 1 or d > 9:
            v += 1
    grid = [digits_81[r * 9 : (r + 1) * 9] for r in range(9)]
    for r in range(9):
        vals = [x for x in grid[r] if 1 <= x <= 9]
        v += len(vals) - len(set(vals))
    for c in range(9):
        vals = [grid[r][c] for r in range(9) if 1 <= grid[r][c] <= 9]
        v += len(vals) - len(set(vals))
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            vals = [grid[br + dr][bc + dc] for dr in range(3) for dc in range(3) if 1 <= grid[br + dr][bc + dc] <= 9]
            v += len(vals) - len(set(vals))
    return v


def xray_ncm_attention_blocks(blocks, tag: str) -> Dict[str, Any]:
    """Exact Sylvester W_OV Spectral X-Ray on NCM SelfAttention blocks (c_attn + c_proj)."""
    import numpy as np
    import torch

    heads = []
    layer_summary = []
    with torch.no_grad():
        for li, blk in enumerate(blocks):
            sa = getattr(blk, "attn", None)
            if sa is None or not hasattr(sa, "c_attn") or not hasattr(sa, "c_proj"):
                continue
            n_h = int(sa.n_head)
            n_kv = int(getattr(sa, "n_kv_head", n_h))
            n_embd = int(sa.n_embd)
            kv_dim = int(getattr(sa, "_kv_dim", n_embd))
            dh = n_embd // n_h
            rep = n_h // n_kv

            # c_attn.weight: [n_embd + 2*kv_dim, n_embd] -> Q, K, V
            W_ca = sa.c_attn.weight.detach().float()
            Wv = W_ca[n_embd + kv_dim :, :]         # [kv_dim, n_embd]
            Wo = sa.c_proj.weight.detach().float()  # [n_embd, n_embd]

            l_ranks, l_rots, l_copies = [], [], []
            for h in range(n_h):
                kvi = h // rep
                V_h = Wv[kvi * dh : (kvi + 1) * dh, :]   # [dh, n_embd]
                O_h = Wo[:, h * dh : (h + 1) * dh]       # [n_embd, dh]

                # Exact singular values of W_OV = O_h @ V_h via QR
                _, Rv = torch.linalg.qr(V_h.T, mode="reduced")
                _, Ro = torch.linalg.qr(O_h, mode="reduced")
                sv = torch.linalg.svdvals(Ro @ Rv.T)
                p = (sv ** 2) / (torch.sum(sv ** 2) + 1e-18)
                er = float(torch.exp(-torch.sum(p * torch.log(p + 1e-18))).item())

                # Exact nonzero eigenvalues of W_OV = O_h @ V_h via Sylvester C_h = V_h @ O_h
                C_h = (V_h @ O_h).cpu().numpy()
                eigs = np.linalg.eigvals(C_h)
                abs2 = np.abs(eigs) ** 2
                tot = float(np.sum(abs2)) + 1e-18
                rot_score = float(np.sum(eigs.imag ** 2) / tot)
                top_e = eigs[np.argmax(np.abs(eigs))]
                dom_ang = round(abs(math.degrees(math.atan2(float(top_e.imag), float(top_e.real)))), 1)
                copy_score = float(np.sum(eigs.real * np.abs(eigs)) / (tot))

                l_ranks.append(er)
                l_rots.append(rot_score)
                l_copies.append(copy_score)
                heads.append({
                    "head": f"L{li}.H{h}",
                    "layer": li,
                    "eff_rank": round(er, 2),
                    "dh": dh,
                    "rot_score": round(rot_score, 4),
                    "dom_angle_deg": dom_ang,
                    "copy_score": round(copy_score, 4),
                })

            layer_summary.append({
                "layer": li,
                "mean_eff_rank": round(float(np.mean(l_ranks)), 2),
                "min_eff_rank": round(float(np.min(l_ranks)), 2),
                "dh": dh,
                "max_rot_score": round(float(np.max(l_rots)), 4),
                "mean_rot_score": round(float(np.mean(l_rots)), 4),
                "mean_copy_score": round(float(np.mean(l_copies)), 4),
            })

    if not heads:
        return {"tag": tag, "n_heads": 0, "layers": [], "heads": []}

    top_low_rank = sorted(heads, key=lambda x: x["eff_rank"])[:6]
    top_rot = sorted(heads, key=lambda x: -x["rot_score"])[:6]
    top_anti = sorted(heads, key=lambda x: x["copy_score"])[:6]
    top_copy = sorted(heads, key=lambda x: -x["copy_score"])[:6]
    anti_mean_l = round(float(np.mean([x["layer"] for x in top_anti])), 2)
    copy_mean_l = round(float(np.mean([x["layer"] for x in top_copy])), 2)

    print(
        f"  [{tag}] {len(layer_summary)}L x {len(heads)//len(layer_summary)}H (dh={layer_summary[0]['dh']}): "
        f"Hourglass L0={layer_summary[0]['mean_eff_rank']} -> Peak L{max(layer_summary, key=lambda x: x['mean_eff_rank'])['layer']}="
        f"{max(x['mean_eff_rank'] for x in layer_summary)} -> Final L{layer_summary[-1]['layer']}={layer_summary[-1]['mean_eff_rank']}\n"
        f"    Low-Rank Heads : {[(h['head'], h['eff_rank']) for h in top_low_rank[:4]]}\n"
        f"    Pure Rotators  : {[(h['head'], h['rot_score'], h['dom_angle_deg']) for h in top_rot[:4]]}\n"
        f"    AntiCopy->Copy : Top6 Anti mean L={anti_mean_l} vs Top6 Copy mean L={copy_mean_l} | "
        f"layer-mean L0={layer_summary[0]['mean_copy_score']:+.3f} -> L_end={layer_summary[-1]['mean_copy_score']:+.3f}",
        flush=True,
    )
    return {
        "tag": tag,
        "n_layers": len(layer_summary),
        "n_heads": len(heads),
        "dh": layer_summary[0]["dh"],
        "anti_top6_mean_layer": anti_mean_l,
        "copy_top6_mean_layer": copy_mean_l,
        "top6_low_rank": top_low_rank,
        "top6_rotators": top_rot,
        "top6_anticopy": top_anti,
        "top6_copy": top_copy,
        "layer_summary": layer_summary,
    }


def xray_vqvae_codebooks(vq_module, tag: str) -> List[Dict[str, Any]]:
    """Probe N2: Multiscale Residual VQ-VAE Codebook Crystallography across all coarse-to-fine levels!"""
    import numpy as np
    import torch

    rows = []
    levels = list(vq_module.levels)
    with torch.no_grad():
        for li, seq_len in enumerate(levels):
            E = vq_module.embeddings[li].weight.detach().float().cpu().numpy()  # [V, D]
            V, D = E.shape
            # Effective spectral rank of centered codebook
            Ec = E - E.mean(axis=0, keepdims=True)
            sv = np.linalg.svd(Ec, compute_uv=False)
            e2 = sv ** 2
            p = e2 / (float(e2.sum()) + 1e-18)
            eff_rank = float(math.exp(-float(np.sum(p * np.log(p + 1e-18)))))
            cum = np.cumsum(e2) / (float(e2.sum()) + 1e-18)
            d90 = int(np.searchsorted(cum, 0.90) + 1)

            # Pairwise wire orthogonality (subsample to <= 512 codes for speed on V=8192)
            if V > 512:
                idx_s = np.random.default_rng(42 + li).choice(V, 512, replace=False)
                Es = E[idx_s]
            else:
                Es = E
            En = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-12)
            iu = np.triu_indices(len(Es), k=1)
            mean_abs_cos = float(np.mean(np.abs((En @ En.T)[iu])))
            mean_norm = float(np.mean(np.linalg.norm(E, axis=1)))

            hit_buf = getattr(vq_module, f"codebook_hit_{li}", None)
            hit_pct = round(100.0 * float((hit_buf > 0).float().mean().item()), 1) if hit_buf is not None else None

            row = {
                "level": li,
                "seq_codes": int(seq_len),
                "vocab_V": int(V),
                "embed_dim": int(D),
                "eff_rank": round(eff_rank, 2),
                "d90": d90,
                "wire_mean_abs_cos": round(mean_abs_cos, 4),
                "mean_code_norm": round(mean_norm, 4),
                "stored_hit_pct": hit_pct,
            }
            rows.append(row)

    print(
        f"  [{tag} VQ Codebooks ({len(rows)} levels: {levels[0]}..{levels[-1]} codes, V={rows[0]['vocab_V']}, D={rows[0]['embed_dim']})]:\n"
        f"    L00 (len={rows[0]['seq_codes']:3d}): eff_rank={rows[0]['eff_rank']:5.1f} d90={rows[0]['d90']:3d} | |cos|={rows[0]['wire_mean_abs_cos']:.4f} | norm={rows[0]['mean_code_norm']:.3f}\n"
        f"    L05 (len={rows[5]['seq_codes']:3d}): eff_rank={rows[5]['eff_rank']:5.1f} d90={rows[5]['d90']:3d} | |cos|={rows[5]['wire_mean_abs_cos']:.4f} | norm={rows[5]['mean_code_norm']:.3f}\n"
        f"    L11 (len={rows[-1]['seq_codes']:3d}): eff_rank={rows[-1]['eff_rank']:5.1f} d90={rows[-1]['d90']:3d} | |cos|={rows[-1]['wire_mean_abs_cos']:.4f} | norm={rows[-1]['mean_code_norm']:.3f}",
        flush=True,
    )
    return rows


def run_remote_stanford_ncm_lab() -> Dict[str, Any]:
    """Runs inside Modal A100-40GB container with Stanford HazyResearch/ncm codebase + public checkpoints."""
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from omegaconf import OmegaConf

    sys.path.insert(0, "/root/ncm")
    from utils.generation import Generator

    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[GLASSWING v9 STANFORD NCM LAB] Hardware: {gpu_name} | Repo: HazyResearch/ncm (MIT)", flush=True)

    # Download ONLY sudoku/hard + lm1b/small + lm1b/tokenizer.pt into persistent Modal Volume!
    cache_root = Path("/cache/ncm_cache")
    ckpt_root = cache_root / "checkpoints"
    data_root = cache_root / "datasets"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)

    t_dl = time.perf_counter()
    print("[CACHE] Syncing hazyresearch/ncm-checkpoints (sudoku/hard + lm1b/small) & ncm-datasets (sudoku/hard)...", flush=True)
    snapshot_download(
        repo_id="hazyresearch/ncm-checkpoints",
        local_dir=str(ckpt_root),
        allow_patterns=["sudoku/hard/*", "lm1b/small/*", "lm1b/tokenizer.pt"],
    )
    snapshot_download(
        repo_id="hazyresearch/ncm-datasets",
        repo_type="dataset",
        local_dir=str(data_root),
        allow_patterns=["sudoku/hard/*"],
    )
    print(f"[CACHE READY in {round(time.perf_counter()-t_dl, 1)}s]", flush=True)

    def _load_ncm_runtime(cfg_path: Path, ckpt_dir: Path, trajectory: bool = True):
        mcfg = OmegaConf.load(cfg_path)
        opts = SimpleNamespace(
            precision="bf16",
            kv_cache=True,
            compile=False,
            cuda_graphs=False,
            resize_matmul=False,
        )
        return Generator(mcfg, str(ckpt_dir), opts, trajectory=trajectory)

    # Load BOTH Stanford NCM models (Symbolic Sudoku-Hard + Open-Domain LM1B-Small)
    print("[LOADING] Stanford NCM sudoku/hard + lm1b/small...", flush=True)
    rt_sud = _load_ncm_runtime(ckpt_root / "sudoku/hard/config.yaml", ckpt_root / "sudoku/hard", trajectory=True)
    rt_lm = _load_ncm_runtime(ckpt_root / "lm1b/small/config.yaml", ckpt_root / "lm1b/small", trajectory=True)

    sha_sud_b, np_sud, _ = fast_exact_delsha(rt_sud.model)
    sha_lm_b, np_lm, _ = fast_exact_delsha(rt_lm.model)
    print(
        f"[DELSHA] sudoku/hard gen ({np_sud:,} params) = {sha_sud_b[:20]}... | "
        f"lm1b/small gen ({np_lm:,} params) = {sha_lm_b[:20]}...",
        flush=True,
    )

    # =========================================================================
    # PROBE N1: ZERO-PROMPT W_OV WEIGHT X-RAY ON BOTH PARALLEL GENERATORS & VQ-VAES
    # =========================================================================
    print("\n================ PROBE N1: ZERO-PROMPT W_OV X-RAY (NON-AUTOREGRESSIVE PARALLEL NCM!) ================", flush=True)
    n1_res = {
        "sudoku_hard_generator": xray_ncm_attention_blocks(rt_sud.model.transformer.blocks, "SUDOKU_HARD_GEN (block_diag)"),
        "lm1b_small_generator": xray_ncm_attention_blocks(rt_lm.model.transformer.blocks, "LM1B_SMALL_GEN (block_diag)"),
    }
    # Also X-ray VQ-VAE Encoder & Decoder transformer blocks if present!
    for name, codec in [("sudoku_vq_enc", rt_sud.tokenizer.vqvae.encoder), ("lm1b_vq_enc", rt_lm.tokenizer.vqvae.encoder), ("lm1b_vq_dec", rt_lm.tokenizer.vqvae.decoder)]:
        blks = None
        for attr in ("blocks", "transformer"):
            obj = getattr(codec, attr, None)
            if obj is not None:
                blks = getattr(obj, "blocks", obj) if not isinstance(obj, torch.nn.ModuleList) else obj
                break
        if blks is not None and len(blks) > 0:
            n1_res[name] = xray_ncm_attention_blocks(blks, name.upper())

    # =========================================================================
    # PROBE N2: MULTISCALE RESIDUAL VQ-VAE CODEBOOK CRYSTALLOGRAPHY (12 LEVELS)
    # =========================================================================
    print("\n================ PROBE N2: MULTISCALE VQ-VAE CODEBOOK CRYSTALLOGRAPHY (LEVEL 0 -> LEVEL 11) ================", flush=True)
    n2_res = {
        "sudoku_hard_codebooks": xray_vqvae_codebooks(rt_sud.tokenizer.vqvae.vq, "SUDOKU_HARD"),
        "lm1b_small_codebooks": xray_vqvae_codebooks(rt_lm.tokenizer.vqvae.vq, "LM1B_SMALL"),
    }

    # =========================================================================
    # PROBE N3: CRACKING THE PARALLEL SUDOKU-HARD PHASE TRANSITION (64 REAL HARD PUZZLES)
    # =========================================================================
    print("\n================ PROBE N3: SUDOKU-HARD 12-LEVEL PARALLEL CRYSTALLIZATION (64 REAL HARD PUZZLES) ================", flush=True)
    with (data_root / "sudoku/hard/puzzles.pickle").open("rb") as f:
        puzzles_all = pickle.load(f)
    with (data_root / "sudoku/hard/solutions.pickle").open("rb") as f:
        sols_all = pickle.load(f)

    N_SUD = 64
    pre_tok = rt_sud.tokenizer.pre_tokenizer
    pos81 = sudoku_89_to_81_positions()
    prefixes_list, puzzle_cells_list, sol_cells_list = [], [], []
    for idx in range(N_SUD):
        p_raw = puzzles_all[idx]
        s_raw = sols_all[idx]
        p_ids = pre_tok.encode(p_raw) if isinstance(p_raw, str) else list(p_raw)
        s_ids = pre_tok.encode(s_raw) if isinstance(s_raw, str) else list(s_raw)
        _require(len(p_ids) >= 89 and len(s_ids) >= 89, f"Unexpected Sudoku len: p={len(p_ids)}, s={len(s_ids)}")
        pref = p_ids[: int(rt_sud.config.model.prefix_len)]
        prefixes_list.append(pref)
        # Identify exact 81 cell positions in the 89-token board portion of p_ids and s_ids
        # Strip leading BOS (11) if present in p_ids/s_ids!
        p_board = p_ids[1:90] if p_ids[0] == 11 else p_ids[:89]
        s_board = s_ids[1:90] if s_ids[0] == 11 else s_ids[:89]
        puzzle_cells_list.append([int(p_board[k]) for k in pos81])
        sol_cells_list.append([int(s_board[k]) for k in pos81])

    prefix_t = torch.tensor(prefixes_list, dtype=torch.long, device=rt_sud.device)
    torch.manual_seed(42)
    with torch.inference_mode(), rt_sud.autocast():
        gen_codes, latents_traj = rt_sud.model.generate(None, prefix_t, **rt_sud.sampling)
        # latents_traj: [N_SUD, 12, 89, 256]
        final_tokens = rt_sud.pick_tokens(rt_sud.decoder(latents_traj[:, -1]))

    n_levels = int(latents_traj.shape[1])
    sud_levels = list(rt_sud.tokenizer.vqvae.vq.levels)
    level_trajectory_stats = []
    solved_indices = []
    for lv in range(n_levels):
        with torch.inference_mode(), rt_sud.autocast():
            if lv == n_levels - 1:
                tok_lv = final_tokens.cpu().numpy()
            else:
                tok_lv = rt_sud.pick_tokens(rt_sud.decoder(latents_traj[:, lv])).cpu().numpy()
        Z_lv = latents_traj[:, lv, pos81, :].float().cpu().numpy()  # [N_SUD, 81, 256]
        # Intrinsic rank of board-mean latent & cell-pooled latent
        d90_board, _ = svd_d90_d95(Z_lv.mean(axis=1))
        d90_cell, _ = svd_d90_d95(Z_lv.reshape(-1, Z_lv.shape[-1])[:1024])

        cell_acc_l, blank_acc_l, board_exact_l, viols_l = [], [], [], []
        for bi in range(N_SUD):
            pred_81 = [int(tok_lv[bi, k]) for k in pos81]
            sol_81 = sol_cells_list[bi]
            puz_81 = puzzle_cells_list[bi]
            c_ok = sum(1 for a, b in zip(pred_81, sol_81) if a == b)
            blanks = [(a, b) for a, b, p in zip(pred_81, sol_81, puz_81) if p == 0]
            b_ok = sum(1 for a, b in blanks if a == b)
            cell_acc_l.append(c_ok / 81.0)
            blank_acc_l.append(b_ok / max(1, len(blanks)))
            is_exact = c_ok == 81
            board_exact_l.append(1.0 if is_exact else 0.0)
            viols_l.append(count_sudoku_violations(pred_81))
            if lv == n_levels - 1 and is_exact:
                solved_indices.append(bi)

        st = {
            "level": lv + 1,
            "codes": int(sud_levels[lv]),
            "cell_acc_pct": round(100.0 * float(np.mean(cell_acc_l)), 1),
            "blank_solve_pct": round(100.0 * float(np.mean(blank_acc_l)), 1),
            "exact_board_solve_pct": round(100.0 * float(np.mean(board_exact_l)), 1),
            "mean_rule_violations": round(float(np.mean(viols_l)), 2),
            "latent_d90_board": d90_board,
            "latent_d90_cell": d90_cell,
        }
        level_trajectory_stats.append(st)
        print(
            f"  Level {lv+1:02d} ({int(sud_levels[lv]):2d} codes): cell={st['cell_acc_pct']:5.1f}% | "
            f"blanks={st['blank_solve_pct']:5.1f}% | EXACT_BOARD={st['exact_board_solve_pct']:5.1f}% | "
            f"violations={st['mean_rule_violations']:5.2f} | d90(board/cell)={d90_board:2d}/{d90_cell:2d}",
            flush=True,
        )

    # Also measure empirical Level-0 code usage across the 64 hard puzzles!
    l0_codes_64 = gen_codes[:, 0].detach().cpu().tolist() if gen_codes.ndim == 2 else []
    l0_unique = len(set(l0_codes_64))
    print(f"  [SUDOKU-HARD SUMMARY] Solved {len(solved_indices)}/{N_SUD} exact hard boards | Level-0 unique codes used={l0_unique}/16", flush=True)

    # =========================================================================
    # PROBE N4: BLIND RECOVERY OF THE 9x9 SUDOKU CONSTRAINT GRAPH FROM CONCEPT SHOCKWAVES!
    # =========================================================================
    print("\n================ PROBE N4: BLIND 9x9 SUDOKU CONSTRAINT-GRAPH RECOVERY (PEER vs. NON-PEER SHOCKWAVE) ================", flush=True)
    # Pick 6 solved puzzles (or first 6 if few solved) and perturb 4 given clues per puzzle -> 24 single-clue shockwaves!
    probe_boards = solved_indices[:6] if len(solved_indices) >= 6 else list(range(6))
    shock_levels = [3, 4, 7, 11]  # 0-based: L4 (6 codes), L5 (9 codes!), L8 (26 codes), L12 (89 codes)
    peer_scores_by_lv: Dict[int, Dict[str, List[float]]] = {
        lv: {"row": [], "col": [], "box": [], "non_peer": []} for lv in shock_levels
    }

    pert_prefixes = []
    pert_meta = []  # (base_bi, perturbed_cell_0_80)
    for bi in probe_boards:
        base_pref = list(prefixes_list[bi])
        has_bos = base_pref[0] == 11
        offset = 1 if has_bos else 0
        # Find given clues (digits 1..9) well-spaced across the board
        clue_cells = [c for c in range(81) if 1 <= puzzle_cells_list[bi][c] <= 9]
        chosen = clue_cells[:: max(1, len(clue_cells) // 5)][:5]
        for c_idx in chosen:
            tok_pos = offset + pos81[c_idx]
            new_pref = list(base_pref)
            # Perturb by blanking that single given clue (0 = '_') so puzzle stays syntactically valid!
            new_pref[tok_pos] = 0
            pert_prefixes.append(new_pref)
            pert_meta.append((bi, c_idx))

    pert_t = torch.tensor(pert_prefixes, dtype=torch.long, device=rt_sud.device)
    torch.manual_seed(42)
    with torch.inference_mode(), rt_sud.autocast():
        _, lat_pert = rt_sud.model.generate(None, pert_t, **rt_sud.sampling)

    for pi, (bi, c_src) in enumerate(pert_meta):
        for lv in shock_levels:
            z_base = latents_traj[bi, lv, pos81, :].float().cpu().numpy()   # [81, 256]
            z_pert = lat_pert[pi, lv, pos81, :].float().cpu().numpy()       # [81, 256]
            ripples = np.linalg.norm(z_pert - z_base, axis=-1)              # [81]
            # Normalize per-perturbation so boards with larger overall ripple don't dominate
            scale = float(np.mean(ripples)) + 1e-8
            rip_n = ripples / scale
            for c_dst in range(81):
                if c_dst == c_src:
                    continue
                rel = sudoku_peer_relation(c_src, c_dst)
                peer_scores_by_lv[lv][rel].append(float(rip_n[c_dst]))

    n4_summary = {}
    for lv in shock_levels:
        d = peer_scores_by_lv[lv]
        all_peers = d["row"] + d["col"] + d["box"]
        non_peers = d["non_peer"]
        ratio = float(np.mean(all_peers)) / (float(np.mean(non_peers)) + 1e-12)
        auc = compute_auroc(all_peers, non_peers)
        r_row = float(np.mean(d["row"])) / (float(np.mean(non_peers)) + 1e-12)
        r_col = float(np.mean(d["col"])) / (float(np.mean(non_peers)) + 1e-12)
        r_box = float(np.mean(d["box"])) / (float(np.mean(non_peers)) + 1e-12)
        n4_summary[f"L{lv+1:02d}_codes{int(sud_levels[lv])}"] = {
            "peer_vs_nonpeer_ratio": round(ratio, 3),
            "blind_graph_auroc": round(auc, 4),
            "row_ratio": round(r_row, 3),
            "col_ratio": round(r_col, 3),
            "box_ratio": round(r_box, 3),
        }
        print(
            f"  [Level {lv+1:02d} ({int(sud_levels[lv]):2d} codes)] Peer/Non-Peer Shockwave = {ratio:.3f}x | "
            f"Blind 9x9 Constraint-Graph AUROC = {auc:.4f} | Row={r_row:.2f}x, Col={r_col:.2f}x, 3x3-Box={r_box:.2f}x",
            flush=True,
        )

    # =========================================================================
    # PROBE N5: JUBILEE SAVANT NCM — COARSE LEVEL-0 CONCEPT SURGERY (SUDOKU + LM1B!)
    # =========================================================================
    print("\n================ PROBE N5: JUBILEE SAVANT NCM — COARSE LEVEL-0 CONCEPT SURGERY ================", flush=True)
    # Part 5A: Sudoku-Hard — sweep ALL 16 possible 4-bit Level-0 codes (0..15) on 6 solved puzzles!
    n5_boards = probe_boards[:6]
    pref_rep = torch.tensor([prefixes_list[bi] for bi in n5_boards for _ in range(16)], dtype=torch.long, device=rt_sud.device)
    init_l0 = torch.tensor([[c] for _ in n5_boards for c in range(16)], dtype=torch.long, device=rt_sud.device)
    torch.manual_seed(42)
    with torch.inference_mode(), rt_sud.autocast():
        _, lat_sw = rt_sud.model.generate(init_l0, pref_rep, **rt_sud.sampling)
        tok_sw = rt_sud.pick_tokens(rt_sud.decoder(lat_sw[:, -1])).cpu().numpy()

    same_as_base, exact_still_solved, cell_diffs = [], [], []
    base_final_np = final_tokens.cpu().numpy()
    for i_b, bi in enumerate(n5_boards):
        base_81 = [int(base_final_np[bi, k]) for k in pos81]
        sol_81 = sol_cells_list[bi]
        nat_c = int(l0_codes_64[bi]) if bi < len(l0_codes_64) else -1
        for c in range(16):
            if c == nat_c:
                continue
            pred_81 = [int(tok_sw[i_b * 16 + c, k]) for k in pos81]
            diff_cells = sum(1 for a, b in zip(pred_81, base_81) if a != b)
            same_as_base.append(1.0 if diff_cells == 0 else 0.0)
            exact_still_solved.append(1.0 if pred_81 == sol_81 else 0.0)
            cell_diffs.append(diff_cells)

    print(
        f"  [SUDOKU-HARD LEVEL-0 SURGERY (6 boards x 15 counterfactual 4-bit codes = 90 runs)]:\n"
        f"    Board Changed = {(1.0 - float(np.mean(same_as_base)))*100:.1f}% | Mean Changed Cells = {float(np.mean(cell_diffs)):.2f}/81 "
        f"| Exact Solve Rate Under Counterfactual L0 = {float(np.mean(exact_still_solved))*100:.1f}%",
        flush=True,
    )

    # Part 5B: LM1B-Small Language NCM — Coarse Level-0 Concept Surgery at fixed seed!
    # Pick 12 high-probability distinct Level-0 concept codes from Stanford's level0_unigram distribution!
    probs_l0 = rt_lm.initial_probabilities.float().cpu().numpy()
    top12_l0 = [int(i) for i in np.argsort(-probs_l0)[:12]]
    lm_pref = torch.tensor([[rt_lm.eos]] * 12, dtype=torch.long, device=rt_lm.device)
    lm_init_diff = torch.tensor([[c] for c in top12_l0], dtype=torch.long, device=rt_lm.device)
    lm_init_same = torch.tensor([[top12_l0[0]]] * 12, dtype=torch.long, device=rt_lm.device)

    # Generate 12 parallel sentences from 12 DIFFERENT Level-0 codes vs 12 runs from the SAME Level-0 code (deterministic temp=0.0!)
    lm_samp_det = dict(rt_lm.sampling)
    lm_samp_det["temperature"] = 0.0
    lm_samp_det["top_k"] = 1
    with torch.inference_mode(), rt_lm.autocast():
        torch.manual_seed(42)
        _, lat_lm_diff = rt_lm.model.generate(lm_init_diff, lm_pref, **lm_samp_det)
        tok_lm_diff = rt_lm.pick_tokens(rt_lm.decoder(lat_lm_diff[:, -1])).cpu().tolist()
        torch.manual_seed(42)
        _, lat_lm_same = rt_lm.model.generate(lm_init_same, lm_pref, **lm_samp_det)
        tok_lm_same = rt_lm.pick_tokens(rt_lm.decoder(lat_lm_same[:, -1])).cpu().tolist()

    texts_diff = [rt_lm.decode(r) for r in tok_lm_diff]
    texts_same = [rt_lm.decode(r) for r in tok_lm_same]

    def _mean_pairwise_jaccard(texts: List[str]) -> float:
        sets = [set(t.lower().split()) for t in texts]
        vals = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                u = len(sets[i] | sets[j])
                vals.append(len(sets[i] & sets[j]) / max(1, u))
        return float(np.mean(vals)) if vals else 0.0

    jacc_diff = _mean_pairwise_jaccard(texts_diff)
    jacc_same = _mean_pairwise_jaccard(texts_same)
    unique_texts_diff = len(set(texts_diff))
    # Measure LM1B latent trajectory d90 across the 12 Level-0 concepts (Level 1 -> Level 12)!
    lm_traj_d90 = [svd_d90_d95(lat_lm_diff[:, lv].mean(dim=1).float().cpu().numpy())[0] for lv in range(lat_lm_diff.shape[1])]
    print(
        f"  [LM1B-SMALL LEVEL-0 CONCEPT SURGERY (temp=0.0, 12 distinct L0 codes vs same L0)]:\n"
        f"    Unique 128-tok Sentences = {unique_texts_diff}/12 | Pairwise Word Jaccard: Diff-L0={jacc_diff:.4f} vs Same-L0={jacc_same:.4f}\n"
        f"    LM1B Trajectory Latent d90 (L1..L12) = {lm_traj_d90}\n"
        f"    Sample L0={top12_l0[0]}: {texts_diff[0][:110]!r}\n"
        f"    Sample L0={top12_l0[1]}: {texts_diff[1][:110]!r}\n"
        f"    Sample L0={top12_l0[2]}: {texts_diff[2][:110]!r}",
        flush=True,
    )

    # Final DelSHA == 0 check on BOTH generators!
    sha_sud_a, _, _ = fast_exact_delsha(rt_sud.model)
    sha_lm_a, _, _ = fast_exact_delsha(rt_lm.model)
    delsha_ok = (sha_sud_b == sha_sud_a) and (sha_lm_b == sha_lm_a)
    _require(delsha_ok, "DelSHA verification FAILED on NCM models!")

    peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    elapsed = round(time.perf_counter() - t_start, 2)
    print(f"\n[GLASSWING v9 STANFORD NCM COMPLETE] DelSHA==0: {delsha_ok} | Peak VRAM: {peak_vram} GB | Elapsed: {elapsed}s", flush=True)

    return {
        "engine": "Glasswing v9 — Stanford Next-Concept Modeling (NCM, arXiv:2610.14162, MIT) Crystallography Lab",
        "gpu": gpu_name,
        "delsha_zero": delsha_ok,
        "sudoku_gen_params": np_sud,
        "sudoku_gen_sha256_prefix": sha_sud_b[:24],
        "lm1b_gen_params": np_lm,
        "lm1b_gen_sha256_prefix": sha_lm_b[:24],
        "peak_vram_gb": peak_vram,
        "elapsed_seconds": elapsed,
        "probe_n1_parallel_wov_xray": n1_res,
        "probe_n2_vqvae_codebook_crystallography": n2_res,
        "probe_n3_sudoku_hard_12level_trajectory": {
            "n_puzzles": N_SUD,
            "n_exact_solved": len(solved_indices),
            "level0_unique_codes_used": l0_unique,
            "levels": level_trajectory_stats,
        },
        "probe_n4_sudoku_constraint_graph_recovery": n4_summary,
        "probe_n5_level0_concept_surgery": {
            "sudoku_hard": {
                "n_counterfactuals": len(cell_diffs),
                "board_changed_pct": round((1.0 - float(np.mean(same_as_base))) * 100.0, 1),
                "mean_changed_cells_of_81": round(float(np.mean(cell_diffs)), 2),
                "exact_solve_pct_under_counterfactual_l0": round(float(np.mean(exact_still_solved)) * 100.0, 1),
            },
            "lm1b_small": {
                "top12_l0_codes": top12_l0,
                "unique_sentences_of_12": unique_texts_diff,
                "pairwise_jaccard_diff_l0": round(jacc_diff, 4),
                "pairwise_jaccard_same_l0": round(jacc_same, 4),
                "trajectory_d90_l1_to_l12": lm_traj_d90,
                "sample_outputs": [
                    {"l0_code": top12_l0[k], "text": texts_diff[k][:220]} for k in range(5)
                ],
            },
        },
    }


def _remote_run_ncm() -> Dict[str, Any]:
    res = run_remote_stanford_ncm_lab()
    try:
        import modal  # type: ignore[import-not-found]
        modal.Volume.from_name(DEFAULT_VOLUME).commit()
    except Exception:
        pass
    return res


def run_preflight() -> int:
    """Zero-cost local math check: Sudoku 89->81 map, 20-peer/60-nonpeer rules, violations, & AUROC."""
    pos81 = sudoku_89_to_81_positions()
    _require(len(pos81) == 81, "Bad 81 map")
    # Every cell in 9x9 Sudoku has EXACTLY 20 peers (8 row + 8 col + 4 extra box) and 60 non-peers!
    for c in range(81):
        rels = [sudoku_peer_relation(c, o) for o in range(81) if o != c]
        n_peer = sum(1 for r in rels if r != "non_peer")
        n_non = sum(1 for r in rels if r == "non_peer")
        _require(n_peer == 20 and n_non == 60, f"Cell {c}: peers={n_peer}, non={n_non}")

    # Valid solved board must have 0 violations; swapping two cells creates >= 2 violations!
    valid_grid = [
        5, 3, 4, 6, 7, 8, 9, 1, 2,
        6, 7, 2, 1, 9, 5, 3, 4, 8,
        1, 9, 8, 3, 4, 2, 5, 6, 7,
        8, 5, 9, 7, 6, 1, 4, 2, 3,
        4, 2, 6, 8, 5, 3, 7, 9, 1,
        7, 1, 3, 9, 2, 4, 8, 5, 6,
        9, 6, 1, 5, 3, 7, 2, 8, 4,
        2, 8, 7, 4, 1, 9, 6, 3, 5,
        3, 4, 5, 2, 8, 6, 1, 7, 9,
    ]
    _require(count_sudoku_violations(valid_grid) == 0, "Valid grid had violations")
    bad_grid = list(valid_grid)
    bad_grid[0] = bad_grid[1]
    _require(count_sudoku_violations(bad_grid) >= 2, "Duplicate grid had too few violations")
    _require(abs(compute_auroc([10.0, 9.0], [1.0, 2.0]) - 1.0) < 1e-12, "AUROC check failed")

    print(
        "[PREFLIGHT PASS] Glasswing v9 Stanford NCM Lab verified! "
        "89->81 map OK | Exact 20-peer / 60-nonpeer Sudoku graph verified across all 81 cells | "
        "Violation counter & AUROC OK!",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Glasswing v9 — Stanford NCM Crystallography Lab on Modal")
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    if args.preflight:
        return run_preflight()

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-v9-stanford-ncm")
    vol = modal.Volume.from_name(args.volume, create_if_missing=True)
    # Build cleanly on our exact cached pytorch/pytorch base + clone Stanford MIT HazyResearch/ncm repo!
    image = (
        modal.Image.from_registry(DEFAULT_IMAGE)
        .env({
            "PYTHONPATH": "/root:/root/ncm",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": "/cache/hf_home",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        })
        .run_commands(
            "apt-get update -qq && apt-get install -y -qq git ca-certificates && "
            "rm -rf /root/ncm && git clone --depth 1 https://github.com/HazyResearch/ncm.git /root/ncm && "
            "for py in /opt/conda/bin/python /opt/venv/bin/python /opt/*/bin/python /usr/local/bin/python /usr/bin/python3; do "
            "if test -x \"$py\" && \"$py\" -c 'import torch'; then "
            "\"$py\" -m pip install --break-system-packages --no-cache-dir transformers safetensors huggingface_hub accelerate omegaconf hydra-core regex; "
            "break; fi; done"
        )
        .add_local_file(
            str(Path(__file__).resolve()),
            remote_path="/root/run_glasswing_ncm_stanford_modal.py",
        )
    )

    remote_fn = app.function(
        gpu=args.gpu,
        image=image,
        volumes={"/cache": vol},
        timeout=1200,
    )(_remote_run_ncm)

    print(
        f"[LAUNCHER] Dispatching Glasswing v9 — Stanford NCM Crystallography Lab (sudoku/hard + lm1b/small) "
        f"to Modal {args.gpu}...",
        flush=True,
    )
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote()

    OUT_DIR_LOCAL.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR_LOCAL / "glasswing_v9_stanford_ncm_results.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("\n================ GLASSWING v9 STANFORD NCM SAVED ================", flush=True)
    print(f"Saved: {out_json}", flush=True)
    print(f"DelSHA==0: {res['delsha_zero']} | Peak VRAM: {res['peak_vram_gb']} GB | Elapsed: {res['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
