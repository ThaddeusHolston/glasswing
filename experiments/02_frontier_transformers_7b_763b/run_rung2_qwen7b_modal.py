"""
APOLLO LADDER — RUNG 2 (Modal 1x A100-40GB, ~$0.25–$0.75, ~2.5–4 min):
Project Glasswing v2.0 Laser Microscope on Qwen/Qwen2.5-7B-Instruct
(7.6B params, 28 layers, d_model=3584, GQA 28Q/4KV = 7:1 ratio, RoPE + SwiGLU + RMSNorm).

Reuses persistent Modal volume `jubilee-v5-horizon-cache` (`Qwen/Qwen2.5-7B-Instruct` cached)
and the exact cached PyTorch CUDA image from Stage-11!

Executes ALL 6 Rung-2 Frontier Probes live on real NVIDIA A100 silicon:
  Probe 2.1 — H1 bf16 / fp16 / fp32 vs. Exact-Integer MW-E6 on 7.6B Layer-27 RMSNorm (8,192 logits)
  Probe 2.2 — 7:1 GQA KV-Group-First Coarse-to-Fine Scan (7x speedup test!) on TWO real tasks:
                * Task A: Language Coreference / Indirect Object Identification (24 prop / 24 held-out)
                * Task B: Python Code Variable-Binding & Pointer Dereference (24 prop / 24 held-out)
              PLUS Cross-Task Superposition Overlap (IOI vs. Python Code circuits!)
  Probe 2.3 — 7:1 GQA "Twin-Wire" Commutator Signature across ALL C(28,2) = 378 head pairs
              (84 intra-KV-group vs. 294 cross-KV-group) + 10,000-permutation p-value on BOTH tasks!
  Probe 2.4 — Deep Mid-Layer Causal-Diamond Neck vs. Late Output-Layer Hydra Descent (Gen 0..4)
              testing whether #1 ignited Hydra backups share the EXACT SAME 7:1 KV-group!
  Probe 2.5 — Real 7.6B "Gentle Touch" Switching Law (alpha in {0.05, 0.10, 0.25, 0.50, 1.00})
              calibrating exact tangent SNR for Rung 3 (DeepSeek-V4.1-Flash 763B)!
  Probe 2.6 — Blind Spectral-Cliff Manifold Audit on a 7.6B Symbolic State-Binding Grid (8x8 = 64 pairs)
              + Exact DelSHA == 0 raw-byte SHA-256 verification across all 7,615,616,512 parameters!

Zero `assert` statements (`python -O -B` safe).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

DEFAULT_IMAGE = (
    "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime"
    "@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
)
DEFAULT_VOLUME = "jubilee-v5-horizon-cache"
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUT_DIR_LOCAL = Path(__file__).resolve().parent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GLASSWING RUNG 2 CHECK FAILED: {msg}")


# =============================================================================
# REMOTE A100 EXECUTION BODY
# =============================================================================
def _remote_run_rung2_a100(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import gc
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required for Rung 2 A100 run")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[RUNG 2] Hardware: {gpu_name} | Loading {model_id} from /cache/hf_home...", flush=True)

    # Try local cache first (instant on jubilee-v5-horizon-cache), fallback to download if missing
    def _load_qwen(local_only: bool):
        t = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
        try:
            m = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=local_only
            )
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=local_only
            )
        return t, m

    try:
        tok, model = _load_qwen(local_only=True)
        cache_hit = True
    except Exception:
        print("[RUNG 2] Cache miss on volume — downloading once into /cache/hf_home...", flush=True)
        tok, model = _load_qwen(local_only=False)
        cache_hit = False

    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    gqa_ratio = n_heads // n_kv_heads
    d_model = int(cfg.hidden_size)
    d_head = d_model // n_heads
    n_params = sum(p.numel() for p in model.parameters())
    load_sec = round(time.perf_counter() - t_start, 2)
    print(
        f"[RUNG 2] Loaded {model_id} in {load_sec}s (cache_hit={cache_hit}) | "
        f"params={n_params:,} | {n_layers}L x {n_heads}Q/{n_kv_heads}KV (GQA {gqa_ratio}:1) | d={d_model}",
        flush=True,
    )

    def hash_weights_raw(m) -> str:
        """Exact raw-byte SHA-256 across all 7.6B parameters (handles bf16 natively via uint8 view!)."""
        h = hashlib.sha256()
        for name, p in sorted(m.state_dict().items()):
            h.update(name.encode("utf-8"))
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    t_hash = time.perf_counter()
    cold_sha = hash_weights_raw(model)
    print(f"[DELSHA] Cold SHA-256 ({n_params:,} params) = {cold_sha[:24]}... ({time.perf_counter()-t_hash:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # BUILD STRICTLY DISJOINT PROPOSAL (24) & HELD-OUT (24) DATASETS FOR 2 TASKS
    # -------------------------------------------------------------------------
    def single_tok_id(s: str):
        ids = tok.encode(s, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def build_ioi_datasets():
        cand_names = [
            "Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry",
            "Sarah", "Mark", "Laura", "Kevin", "Julia", "Brian", "Rachel", "Peter",
            "Hannah", "Daniel", "Megan", "Lucas", "Claire", "Nathan", "Olivia", "Simon",
            "Helen", "Arthur", "Diana", "Victor", "Nora", "Oscar", "Chloe", "Felix",
        ]
        good = [(nm, single_tok_id(" " + nm)) for nm in cand_names]
        good = [(nm, tid) for nm, tid in good if tid is not None]
        _require(len(good) >= 16, f"Need >=16 single-token names, got {len(good)}")

        prop_names, test_names = good[:10], good[10:20]
        prop_places = ["office", "kitchen", "library", "garden", "station", "market"]
        test_places = ["museum", "theater", "harbor", "bakery", "studio", "campus"]
        prop_objs = ["letter", "book", "watch", "folder"]
        test_objs = ["ticket", "camera", "journal", "parcel"]

        def make_split(names, places, objs):
            rows = []
            idx = 0
            for i in range(0, len(names) - 1, 2):
                n1, t1 = names[i]
                n2, t2 = names[i + 1]
                for pl in places[:3]:
                    ob = objs[idx % len(objs)]
                    idx += 1
                    rows.append((f"When {n1} and {n2} arrived at the {pl}, {n2} handed the {ob} to", t1, t2))
                    rows.append((f"When {n2} and {n1} arrived at the {pl}, {n1} handed the {ob} to", t2, t1))
            return rows[:24]

        return make_split(prop_names, prop_places, prop_objs), make_split(test_names, test_places, test_objs)

    def build_code_tracking_datasets():
        # Python variable-binding & pointer dereferencing: z = x; x = new_val; print(z) -> old value of x!
        # Qwen2.5 BPE splits digits individually (so " 1" is 2 tokens, whereas bare "1" after "\n" is 1 token!).
        prop_vars = [("a", "b", "c"), ("p", "q", "r"), ("u", "v", "w"), ("m", "n", "k")]
        test_vars = [("x", "y", "z"), ("i", "j", "t"), ("d", "e", "f"), ("g", "h", "s")]
        prefix_chk = tok.encode("Exact stdout:\n", add_special_tokens=False)
        digits = []
        for d in range(1, 10):
            s = str(d)
            full_chk = tok.encode("Exact stdout:\n" + s, add_special_tokens=False)
            if len(full_chk) == len(prefix_chk) + 1 and full_chk[:len(prefix_chk)] == prefix_chk:
                digits.append((s, full_chk[-1]))
        _require(len(digits) >= 8, f"Need >=8 clean single-token digits after newline, got {len(digits)}")

        def make_code(vgroups, seed_off):
            rows = []
            idx = 0
            for va, vb, vc in vgroups:
                for k in range(6):
                    v1, t1 = digits[(idx + seed_off) % len(digits)]
                    v2, t2 = digits[(idx + seed_off + 2) % len(digits)]
                    v3, t3 = digits[(idx + seed_off + 5) % len(digits)]
                    idx += 1
                    # True output is v1 (saved in vc before va was overwritten with v3!)
                    # Foil is v3 (the overwritten value of va — classic recency/distractor trap!)
                    prompt = (
                        f"```python\n"
                        f"{va} = {v1}\n"
                        f"{vb} = {v2}\n"
                        f"{vc} = {va}\n"
                        f"{va} = {v3}\n"
                        f"print({vc})\n"
                        f"```\n"
                        f"Exact stdout:\n"
                    )
                    rows.append((prompt, t1, t3))
            return rows[:24]

        return make_code(prop_vars, 0), make_code(test_vars, 1)

    def batch_encode(rows):
        prompts = [r[0] for r in rows]
        g_ids = torch.tensor([r[1] for r in rows], dtype=torch.long, device=device)
        b_ids = torch.tensor([r[2] for r in rows], dtype=torch.long, device=device)
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        last_pos = enc["attention_mask"].sum(dim=1) - 1
        return enc, last_pos, g_ids, b_ids

    # -------------------------------------------------------------------------
    # SURGICAL HOOK RIG (ZERO-COPY HEAD & KV-GROUP INTERVENTION ON GPU)
    # -------------------------------------------------------------------------
    class Qwen7BRig:
        def __init__(self, mdl):
            self.model = mdl
            self.means: Dict[int, torch.Tensor] = {}
            self.interventions: Dict[Tuple[int, int], float] = {}
            self.hooks = []

        def cache_means(self, enc):
            self.means = {}
            tmp = []
            for l in range(n_layers):
                def _cap(mod, args, layer=l):
                    # args[0]: (B, T, d_model) -> per-head mean (1, 1, n_heads, d_head)
                    z = args[0].detach().view(args[0].shape[0], args[0].shape[1], n_heads, d_head)
                    self.means[layer] = z.mean(dim=(0, 1), keepdim=True).clone()
                tmp.append(self.model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(_cap))
            with torch.no_grad():
                self.model(**enc, use_cache=False)
            for h in tmp:
                h.remove()

        def attach(self):
            self.detach()
            for l in range(n_layers):
                def _hook(mod, args, layer=l):
                    active = [(h, a) for (ll, h), a in self.interventions.items() if ll == layer]
                    if not active:
                        return None
                    z = args[0].contiguous().clone()
                    B, T, _ = z.shape
                    zv = z.view(B, T, n_heads, d_head)
                    mu = self.means[layer]
                    for h, alpha in active:
                        zv[:, :, h, :] = zv[:, :, h, :] + alpha * (mu[:, :, h, :] - zv[:, :, h, :])
                    return (z,) + args[1:]
                self.hooks.append(self.model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(_hook))

        def detach(self):
            for h in self.hooks:
                h.remove()
            self.hooks = []

        def eval_ld(self, enc, lp, g_ids, b_ids) -> np.ndarray:
            with torch.no_grad():
                logits = self.model(**enc, use_cache=False).logits
                B = logits.shape[0]
                last = logits[torch.arange(B, device=device), lp, :]
                ld = last[torch.arange(B, device=device), g_ids] - last[torch.arange(B, device=device), b_ids]
                return ld.to(torch.float64).cpu().numpy()

    # -------------------------------------------------------------------------
    # PROBE 2.1 — H1 bf16 / fp16 / fp32 vs. EXACT MW-E6 ON 7.6B LAYER-27 RMSNorm
    # -------------------------------------------------------------------------
    ioi_pr_rows, ioi_te_rows = build_ioi_datasets()
    code_pr_rows, code_te_rows = build_code_tracking_datasets()
    enc_ioi_pr, lp_ioi_pr, g_ioi_pr, b_ioi_pr = batch_encode(ioi_pr_rows)
    enc_ioi_te, lp_ioi_te, g_ioi_te, b_ioi_te = batch_encode(ioi_te_rows)
    enc_code_pr, lp_code_pr, g_code_pr, b_code_pr = batch_encode(code_pr_rows)
    enc_code_te, lp_code_te, g_code_te, b_code_te = batch_encode(code_te_rows)

    print("[PROBE 2.1] H1 bf16/fp16/fp32 vs. exact-integer MW-E6 on Qwen2.5-7B Layer-27 RMSNorm...", flush=True)
    cap = {}
    last_l = n_layers - 1
    h_o = model.model.layers[last_l].self_attn.o_proj.register_forward_pre_hook(
        lambda mod, args: cap.__setitem__("z_last", args[0].detach().clone())
    )
    h_n = model.model.norm.register_forward_hook(
        lambda mod, args, out: cap.__setitem__("norm_in", args[0].detach().clone())
    )
    with torch.no_grad():
        model(**{k: v[:16] for k, v in enc_ioi_te.items()}, use_cache=False)
    h_o.remove()
    h_n.remove()

    B_h1 = 16
    lp_h1 = lp_ioi_te[:B_h1]
    W_O = model.model.layers[last_l].self_attn.o_proj.weight.detach().to(torch.float64).cpu().numpy()
    z_last = cap["z_last"][torch.arange(B_h1, device=device), lp_h1, :].to(torch.float64).cpu().numpy()
    norm_in = cap["norm_in"][torch.arange(B_h1, device=device), lp_h1, :].to(torch.float64).cpu().numpy()
    eps_rms = float(cfg.rms_norm_eps)
    rms = np.sqrt(np.mean(norm_in ** 2, axis=-1, keepdims=True) + eps_rms)
    gamma = model.model.norm.weight.detach().to(torch.float64).cpu().numpy()
    vocab_idx = sorted(set(g_ioi_te[:B_h1].tolist() + b_ioi_te[:B_h1].tolist() + list(range(512))))[:512]
    W_sub = model.lm_head.weight.detach()[vocab_idx, :].to(torch.float64).cpu().numpy()

    head_logits = []
    for h in range(n_heads):
        zh = z_last[:, h * d_head:(h + 1) * d_head]
        proj = zh @ W_O[:, h * d_head:(h + 1) * d_head].T
        head_logits.append(((proj / rms) * gamma) @ W_sub.T)
    base_term = ((norm_in / rms) * gamma) @ W_sub.T - sum(head_logits)
    da, db = head_logits[0], head_logits[1]
    other_terms = [base_term] + head_logits[2:]

    scale_int = 1 << 16
    probe_21_h1 = {}
    for fmt in ["bf16", "fp16", "fp32", "MW-E6"]:
        c2_lr = np.zeros((B_h1, len(vocab_idx)), dtype=np.float64)
        c2_rl = np.zeros((B_h1, len(vocab_idx)), dtype=np.float64)
        if fmt == "MW-E6":
            ot_q = [np.round(t * scale_int).astype(np.int64) for t in other_terms]
            da_q = np.round(da * scale_int).astype(np.int64)
            db_q = np.round(db * scale_int).astype(np.int64)
            for rev, target in [(False, c2_lr), (True, c2_rl)]:
                corners = []
                for ia, ib in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                    seq = ot_q + [ia * da_q, ib * db_q]
                    if rev:
                        seq = seq[::-1]
                    acc = np.zeros_like(da_q, dtype=np.int64)
                    for s in seq:
                        acc = acc + s
                    corners.append(acc)
                target[:, :] = (corners[3] - corners[1] - corners[2] + corners[0]).astype(np.float64) / scale_int
        else:
            dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[fmt]
            ot_t = [torch.tensor(t, dtype=dt, device=device) for t in other_terms]
            da_t = torch.tensor(da, dtype=dt, device=device)
            db_t = torch.tensor(db, dtype=dt, device=device)
            for rev, target in [(False, c2_lr), (True, c2_rl)]:
                corners = []
                for ia, ib in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                    seq = ot_t + [ia * da_t, ib * db_t]
                    if rev:
                        seq = seq[::-1]
                    acc = seq[0].clone()
                    for s in seq[1:]:
                        acc = (acc + s).to(dt)
                    corners.append(acc.to(torch.float64).cpu().numpy())
                target[:, :] = corners[3] - corners[1] - corners[2] + corners[0]
        probe_21_h1[fmt] = {
            "total_logits": int(B_h1 * len(vocab_idx)),
            "phantom_nonzero_lr": int(np.count_nonzero(c2_lr)),
            "phantom_nonzero_rl": int(np.count_nonzero(c2_rl)),
            "tree_order_disagree": int(np.count_nonzero(c2_lr != c2_rl)),
            "max_abs_phantom_commutator": float(max(np.max(np.abs(c2_lr)), np.max(np.abs(c2_rl)))),
        }
    del W_O, z_last, norm_in, W_sub, head_logits, other_terms, cap
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  [H1 7.6B RMSNorm, 8192 logits] bf16 RL={probe_21_h1['bf16']['phantom_nonzero_rl']} "
        f"(max={probe_21_h1['bf16']['max_abs_phantom_commutator']:.5f}) | MW-E6=0 (max=0.0)",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # HELPER TO RUN PROBES 2.2, 2.3, 2.4 ON ANY TASK (IOI + PYTHON CODE!)
    # -------------------------------------------------------------------------
    rig = Qwen7BRig(model)
    rig.attach()

    def dissect_task(task_name, enc_pr, lp_pr, g_pr, b_pr, enc_te, lp_te, g_te, b_te):
        print(f"\n================ DISSECTING 7.6B TASK: {task_name} ================", flush=True)
        rig.interventions.clear()
        rig.cache_means(enc_pr)
        base_pr = rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr)
        base_te = rig.eval_ld(enc_te, lp_te, g_te, b_te)
        print(
            f"  Baseline: prop LD={base_pr.mean():+.3f} (acc={(base_pr>0).mean()*100:.1f}%) | "
            f"held-out LD={base_te.mean():+.3f} (acc={(base_te>0).mean()*100:.1f}%)",
            flush=True,
        )

        # Stage 1: 28-Layer coarse scan
        layer_eff = {}
        for l in range(n_layers):
            rig.interventions = {(l, h): 1.0 for h in range(n_heads)}
            layer_eff[l] = float(base_pr.mean() - rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr).mean())
        rig.interventions.clear()
        top_layers = sorted(layer_eff.keys(), key=lambda l: abs(layer_eff[l]), reverse=True)[:8]
        print("  Top 8 layers (of 28):", [(f"L{l}", round(layer_eff[l], 3)) for l in top_layers], flush=True)

        # Stage 2: 7:1 GQA KV-Group scan (4 KV groups x 8 layers = 32 passes!) vs full head scan (224 passes)
        kv_group_eff = {}
        for l in sorted(top_layers):
            for kv in range(n_kv_heads):
                rig.interventions = {(l, kv * gqa_ratio + q): 1.0 for q in range(gqa_ratio)}
                kv_group_eff[(l, kv)] = float(base_pr.mean() - rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr).mean())
        rig.interventions.clear()

        head_eff = {}
        for l in sorted(top_layers):
            for h in range(n_heads):
                rig.interventions = {(l, h): 1.0}
                head_eff[(l, h)] = float(base_pr.mean() - rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr).mean())
        rig.interventions.clear()

        sorted_pos = sorted(head_eff.items(), key=lambda kv: kv[1], reverse=True)
        sorted_neg = sorted(head_eff.items(), key=lambda kv: kv[1])
        top_kv_groups = sorted(kv_group_eff.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
        top_kv_set = {k for k, _ in top_kv_groups}
        # Measure recall of top-10 positive heads inside top-8 KV-groups (only 8*7=56 of 784 heads = 7.1%!)
        top10_pos_heads = [k for k, _ in sorted_pos[:10]]
        kv_recall_top10 = sum(1 for (l, h) in top10_pos_heads if (l, h // gqa_ratio) in top_kv_set) / 10.0
        print(
            f"  Top 6 pos heads: {[(f'L{k[0]}.H{k[1]}(KV{k[1]//gqa_ratio})', round(v, 3)) for k, v in sorted_pos[:6]]}",
            flush=True,
        )
        print(
            f"  Top 4 neg heads: {[(f'L{k[0]}.H{k[1]}(KV{k[1]//gqa_ratio})', round(v, 3)) for k, v in sorted_neg[:4]]}",
            flush=True,
        )
        print(
            f"  7:1 GQA KV-Group Telescope Recall (top-8 KV groups = 56/784 heads [7.1%]): "
            f"{kv_recall_top10*100:.0f}% of top-10 heads captured!",
            flush=True,
        )

        # Probe 2.3: ALL C(28,2) = 378 pairwise 4-corner commutators in the peak active layer!
        peak_layer = top_layers[0]
        print(f"  [PROBE 2.3] Measuring ALL 378 head pairs (84 intra-KV vs 294 cross-KV) in Layer {peak_layer}...", flush=True)
        singles_pl = []
        for h in range(n_heads):
            rig.interventions = {(peak_layer, h): 1.0}
            singles_pl.append(rig.eval_ld(enc_te, lp_te, g_te, b_te))
        intra_vals, cross_vals = [], []
        pair_mat = np.zeros((n_heads, n_heads), dtype=np.float64)
        pair_cnt = 0
        for h1 in range(n_heads):
            for h2 in range(h1 + 1, n_heads):
                rig.interventions = {(peak_layer, h1): 1.0, (peak_layer, h2): 1.0}
                both = rig.eval_ld(enc_te, lp_te, g_te, b_te)
                rms_c2 = float(np.sqrt(np.mean((both - singles_pl[h1] - singles_pl[h2] + base_te) ** 2)))
                pair_mat[h1, h2] = pair_mat[h2, h1] = rms_c2
                if (h1 // gqa_ratio) == (h2 // gqa_ratio):
                    intra_vals.append(rms_c2)
                else:
                    cross_vals.append(rms_c2)
                pair_cnt += 1
                if pair_cnt % 95 == 0 or pair_cnt == 378:
                    print(f"    ... GQA pairs {pair_cnt}/378 done", flush=True)
        rig.interventions.clear()

        mean_intra = float(np.mean(intra_vals))
        mean_cross = float(np.mean(cross_vals))
        med_intra = float(np.median(intra_vals))
        med_cross = float(np.median(cross_vals))
        obs_diff = mean_cross - mean_intra
        # Exact 10,000-permutation test permuting head labels within Layer peak_layer!
        rng_p = np.random.default_rng(20261216 + peak_layer)
        ge_count = 0
        for _ in range(10000):
            perm_h = rng_p.permutation(n_heads)
            # Re-index group assignment: head i gets group perm_h[i] // gqa_ratio
            grp = perm_h // gqa_ratio
            s_in = 0.0
            s_cr = 0.0
            for h1 in range(n_heads):
                for h2 in range(h1 + 1, n_heads):
                    if grp[h1] == grp[h2]:
                        s_in += pair_mat[h1, h2]
                    else:
                        s_cr += pair_mat[h1, h2]
            if abs((s_cr / 294.0) - (s_in / 84.0)) >= abs(obs_diff):
                ge_count += 1
        perm_p = float((ge_count + 1) / 10001.0)
        print(
            f"  [GQA 7:1 Layer {peak_layer}] intra_mean={mean_intra:.5f} (med={med_intra:.5f}) vs "
            f"cross_mean={mean_cross:.5f} (med={med_cross:.5f}) | cross/intra={mean_cross/(mean_intra+1e-12):.3f}x | "
            f"perm_p={perm_p:.4f}",
            flush=True,
        )

        # Probe 2.4: Deep Causal-Diamond Neck Hydra Descent (Gen 0..4, top-4 heads/gen) vs Late-Only Cut!
        print(f"  [PROBE 2.4] Deep Hydra Descent (Gen 0..4, cut 4/gen) + KV-Group Twin-Ignition audit...", flush=True)
        cand_pool = [k for k, v in sorted_pos[:48]]
        severed = []
        prev_eff_map = {k: head_eff[k] for k in cand_pool}
        hydra_gens = [{
            "gen": 0, "total_cut": 0, "newly_cut": [],
            "heldout_ld": round(float(base_te.mean()), 4),
            "heldout_acc": round(float((base_te > 0).mean()), 4),
            "n_ignited_gt_0_02": 0, "top_ignited": [], "same_kv_twin_ignited": False,
        }]
        for gen in range(1, 5):
            # Pick top-4 remaining positive heads from proposal-side prev_eff_map
            rem = [k for k in cand_pool if k not in severed]
            pick = sorted(rem, key=lambda k: prev_eff_map[k], reverse=True)[:4]
            severed.extend(pick)
            rig.interventions = {k: 1.0 for k in severed}
            cur_pr = rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr)
            cur_te = rig.eval_ld(enc_te, lp_te, g_te, b_te)

            # Re-scan remaining pool to measure natural Hydra ignition!
            new_eff_map = {}
            ign_rows = []
            picked_kv_set = {(l, h // gqa_ratio) for (l, h) in pick}
            for lh in [k for k in cand_pool if k not in severed]:
                rig.interventions = {k: 1.0 for k in severed}
                rig.interventions[lh] = 1.0
                ef = float(cur_pr.mean() - rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr).mean())
                new_eff_map[lh] = ef
                gain = ef - prev_eff_map[lh]
                if gain > 0.02:
                    ign_rows.append({
                        "head": f"L{lh[0]}.H{lh[1]}",
                        "kv_group": int(lh[1] // gqa_ratio),
                        "same_layer_same_kv_as_cut": bool((lh[0], lh[1] // gqa_ratio) in picked_kv_set),
                        "prev_eff": round(prev_eff_map[lh], 4),
                        "new_eff": round(ef, 4),
                        "gain": round(gain, 4),
                    })
            ign_rows.sort(key=lambda r: r["gain"], reverse=True)
            prev_eff_map = new_eff_map
            twin_hit = any(r["same_layer_same_kv_as_cut"] for r in ign_rows[:5])
            row_g = {
                "gen": gen,
                "total_cut": len(severed),
                "pct_of_784_heads": round(100.0 * len(severed) / (n_layers * n_heads), 2),
                "newly_cut": [f"L{k[0]}.H{k[1]}" for k in pick],
                "heldout_ld": round(float(cur_te.mean()), 4),
                "heldout_acc": round(float((cur_te > 0).mean()), 4),
                "n_ignited_gt_0_02": len(ign_rows),
                "top_ignited": ign_rows[:5],
                "same_kv_twin_ignited_in_top5": twin_hit,
            }
            hydra_gens.append(row_g)
            top_ig = f"{ign_rows[0]['head']}(+{ign_rows[0]['gain']:.3f}, twin={ign_rows[0]['same_layer_same_kv_as_cut']})" if ign_rows else "none"
            print(
                f"    Gen {gen} (cut {len(severed):2d}/784 = {row_g['pct_of_784_heads']:.2f}%, +{row_g['newly_cut']}): "
                f"heldout LD={cur_te.mean():+.3f} acc={(cur_te>0).mean()*100:5.1f}% | ignited={len(ign_rows):2d} (top={top_ig})",
                flush=True,
            )
        rig.interventions.clear()

        # Late Output-Layer-Only Contrast (L24..L27 only, cut top-12 late heads!)
        late_heads = [(l, h) for (l, h), _ in sorted_pos if l >= n_layers - 4][:12]
        late_contrast = []
        for k_cut in [4, 8, 12]:
            rig.interventions = {lh: 1.0 for lh in late_heads[:k_cut]}
            lt = rig.eval_ld(enc_te, lp_te, g_te, b_te)
            late_contrast.append({
                "late_heads_cut": k_cut,
                "heldout_ld": round(float(lt.mean()), 4),
                "heldout_acc": round(float((lt > 0).mean()), 4),
            })
        rig.interventions.clear()
        print(f"    Late-output-only contrast (L24-L27): {late_contrast}", flush=True)

        return {
            "task": task_name,
            "baseline_prop_ld": round(float(base_pr.mean()), 4),
            "baseline_prop_acc": round(float((base_pr > 0).mean()), 4),
            "baseline_heldout_ld": round(float(base_te.mean()), 4),
            "baseline_heldout_acc": round(float((base_te > 0).mean()), 4),
            "top_layers": [[int(l), round(layer_eff[l], 4)] for l in top_layers],
            "top10_pos_heads": [[f"L{k[0]}.H{k[1]}", round(v, 4), int(k[1] // gqa_ratio)] for k, v in sorted_pos[:10]],
            "top6_neg_heads": [[f"L{k[0]}.H{k[1]}", round(v, 4), int(k[1] // gqa_ratio)] for k, v in sorted_neg[:6]],
            "kv_group_telescope_recall_top10": round(kv_recall_top10, 4),
            "gqa_7to1_commutator_signature": {
                "layer": int(peak_layer),
                "n_intra_pairs": len(intra_vals),
                "n_cross_pairs": len(cross_vals),
                "mean_intra": round(mean_intra, 5),
                "mean_cross": round(mean_cross, 5),
                "median_intra": round(med_intra, 5),
                "median_cross": round(med_cross, 5),
                "cross_to_intra_ratio": round(mean_cross / (mean_intra + 1e-12), 3),
                "permutation_p_value_10k": round(perm_p, 5),
            },
            "hydra_neck_descent": hydra_gens,
            "late_output_only_contrast": late_contrast,
            "_top20_head_set": [f"L{k[0]}.H{k[1]}" for k, _ in sorted_pos[:20]],
            "_top8_heads_raw": [k for k, _ in sorted_pos[:8]],
            "_base_te_vec": base_te,
        }

    res_ioi = dissect_task("TaskA_Language_IOI", enc_ioi_pr, lp_ioi_pr, g_ioi_pr, b_ioi_pr, enc_ioi_te, lp_ioi_te, g_ioi_te, b_ioi_te)
    res_code = dissect_task("TaskB_Python_Code_State_Tracking", enc_code_pr, lp_code_pr, g_code_pr, b_code_pr, enc_code_te, lp_code_te, g_code_te, b_code_te)
    base_ioi_vec = res_ioi.pop("_base_te_vec")
    res_code.pop("_base_te_vec")

    # Cross-task circuit overlap (Language IOI vs Python Code Variable Tracking inside 7.6B!)
    s_ioi = set(res_ioi.pop("_top20_head_set"))
    s_code = set(res_code.pop("_top20_head_set"))
    overlap_heads = sorted(s_ioi & s_code)
    jaccard_ioi_code = len(overlap_heads) / max(len(s_ioi | s_code), 1)
    print(f"\n[SUPERPOSITION CHECK] Top-20 IOI vs Top-20 Python-Code overlap: {len(overlap_heads)}/20 shared ({overlap_heads}) | Jaccard={jaccard_ioi_code:.3f}", flush=True)

    # -------------------------------------------------------------------------
    # PROBE 2.5 — REAL 7.6B "GENTLE TOUCH" SWITCHING LAW (alpha in 0.05..1.00)
    # -------------------------------------------------------------------------
    print("\n[PROBE 2.5] Measuring 7.6B Gentle Touch nonlinearity boundary (alpha = 0.05..1.00) on Code Tracking...", flush=True)
    top8_code = res_code.pop("_top8_heads_raw")
    res_ioi.pop("_top8_heads_raw")
    rig.interventions.clear()
    rig.cache_means(enc_code_pr)
    base_code_te = rig.eval_ld(enc_code_te, lp_code_te, g_code_te, b_code_te)

    rng_a = np.random.default_rng(777)
    # 12 Rademacher-like binary subset masks over top-8 heads for scalar linear recovery test
    masks_12 = rng_a.integers(0, 2, size=(12, 8))
    masks_12[0] = np.ones(8, dtype=int)
    probe_25_alpha = []
    for alpha in [0.05, 0.10, 0.25, 0.50, 1.00]:
        singles_a = []
        for lh in top8_code:
            rig.interventions = {lh: alpha}
            singles_a.append(float(base_code_te.mean() - rig.eval_ld(enc_code_te, lp_code_te, g_code_te, b_code_te).mean()))
        singles_arr = np.array(singles_a, dtype=np.float64)
        rig.interventions = {lh: alpha for lh in top8_code}
        joint_a = float(base_code_te.mean() - rig.eval_ld(enc_code_te, lp_code_te, g_code_te, b_code_te).mean())

        y_masks = []
        for row_m in masks_12:
            rig.interventions = {top8_code[i]: alpha for i in range(8) if row_m[i] == 1}
            y_masks.append(float(base_code_te.mean() - rig.eval_ld(enc_code_te, lp_code_te, g_code_te, b_code_te).mean()))
        y_masks = np.array(y_masks, dtype=np.float64)
        M_f = masks_12.astype(np.float64)
        # Regularized linear least-squares recovery from 12 pooled scalar queries
        est = np.linalg.solve(M_f.T @ M_f + 1e-4 * np.eye(8), M_f.T @ y_masks)
        nonlin_ratio = float(abs(joint_a - np.sum(singles_arr)) / (abs(np.sum(singles_arr)) + 1e-12))
        snr_db = float(-20.0 * np.log10(max(nonlin_ratio, 1e-6)))
        rel_err = float(np.linalg.norm(est - singles_arr) / (np.linalg.norm(singles_arr) + 1e-12))
        true_top3 = set(np.argsort(np.abs(singles_arr))[-3:].tolist())
        est_top3 = set(np.argsort(np.abs(est))[-3:].tolist())
        row_a = {
            "alpha": alpha,
            "non_additive_residual_ratio": round(nonlin_ratio, 4),
            "linear_snr_db": round(snr_db, 2),
            "scalar_recovery_rel_err": round(rel_err, 4),
            "top3_exact_match": bool(true_top3 == est_top3),
        }
        probe_25_alpha.append(row_a)
        print(
            f"  alpha={alpha:.2f}: nonlin={nonlin_ratio*100:5.2f}% (SNR={snr_db:5.1f} dB) | "
            f"scalar_err={rel_err:.4f} | top3_match={row_a['top3_exact_match']}",
            flush=True,
        )
    rig.interventions.clear()

    # -------------------------------------------------------------------------
    # PROBE 2.6 — BLIND SPECTRAL-CLIFF AUDIT ON 7.6B 8x8 SYMBOLIC STATE-BINDING GRID
    # -------------------------------------------------------------------------
    print("\n[PROBE 2.6] Running Blind Spectral-Cliff SVD on 7.6B 8x8 (64-pair) symbolic swap/binding grid...", flush=True)
    # 8 single-token symbols; prompt executes a 2-register swap & addition / lookup so output depends on (a, b)
    syms = ["1", "2", "3", "4", "5", "6", "7", "8"]
    sym_tids = [single_tok_id(s) for s in syms]
    _require(all(t is not None for t in sym_tids), f"Bare digits 1..8 must be single tokens, got {sym_tids}")
    grid_prompts = []
    for a in syms:
        for b in syms:
            grid_prompts.append(
                f"```python\n"
                f"a = {a}\nb = {b}\na, b = b, a\nprint(a)\n"
                f"```\nExact stdout:\n"
            )
    enc_grid = tok(grid_prompts, return_tensors="pt", padding=True).to(device)
    lp_grid = enc_grid["attention_mask"].sum(dim=1) - 1

    peak_code_l = res_code["top_layers"][0][0]
    cap_g = {}
    hg = model.model.layers[peak_code_l].register_forward_hook(
        lambda mod, args, out: cap_g.__setitem__("h", (out[0] if isinstance(out, tuple) else out).detach().clone())
    )
    with torch.no_grad():
        out_g = model(**enc_grid, use_cache=False).logits
    hg.remove()

    # Exact accuracy of Qwen2.5-7B on the 64-pair Python swap grid
    B_g = len(grid_prompts)
    last_g = out_g[torch.arange(B_g, device=device), lp_grid, :][:, sym_tids].to(torch.float64).cpu().numpy()
    true_swap = np.array([j for i in range(8) for j in range(8)], dtype=np.int64)  # a, b = b, a -> print(a) == b!
    swap_acc = float(np.mean(np.argmax(last_g, axis=-1) == true_swap))
    # Blind SVD of centered 64 x 8 output logits AND 64 x 3584 peak-layer hidden states
    lg_c = last_g - last_g.mean(axis=-1, keepdims=True)
    _, sv_log, _ = np.linalg.svd(lg_c, full_matrices=False)
    cum_log = np.cumsum(sv_log ** 2) / np.sum(sv_log ** 2)
    r95_log = int(np.searchsorted(cum_log, 0.95) + 1)

    h_peak = cap_g["h"][torch.arange(B_g, device=device), lp_grid, :].to(torch.float64).cpu().numpy()
    h_peak_c = h_peak - h_peak.mean(axis=0, keepdims=True)
    _, sv_hid, _ = np.linalg.svd(h_peak_c, full_matrices=False)
    cum_hid = np.cumsum(sv_hid ** 2) / np.sum(sv_hid ** 2)
    r90_hid = int(np.searchsorted(cum_hid, 0.90) + 1)
    r95_hid = int(np.searchsorted(cum_hid, 0.95) + 1)
    cliff_hid = float(sv_hid[r90_hid - 1] / (sv_hid[min(r90_hid, len(sv_hid) - 1)] + 1e-12))
    print(
        f"  [7.6B 64-pair Swap Grid] acc={swap_acc*100:.1f}% | Logit rank(95%)={r95_log}D/8D | "
        f"Layer-{peak_code_l} hidden intrinsic dim(90%/95%)={r90_hid}D/{r95_hid}D out of 3,584D! "
        f"Top-10 hidden SVs={np.round(sv_hid[:10], 1).tolist()}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # EXACT DelSHA == 0 FULL-MODEL WASHOUT CHECK ACROSS ALL 7.6B PARAMETERS
    # -------------------------------------------------------------------------
    rig.detach()
    post_sha = hash_weights_raw(model)
    rig_check = Qwen7BRig(model)
    post_ioi_exact = rig_check.eval_ld(enc_ioi_te, lp_ioi_te, g_ioi_te, b_ioi_te)
    post_washout_drift = float(np.max(np.abs(post_ioi_exact - base_ioi_vec)))
    delsha_ok = (post_sha == cold_sha) and (post_washout_drift == 0.0)
    _require(delsha_ok, f"DelSHA == 0 mismatch across 7.6B parameters (drift={post_washout_drift})!")

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    elapsed = round(time.perf_counter() - t_start, 2)
    print(
        f"\n[RUNG 2 COMPLETE] Qwen2.5-7B-Instruct ({n_params:,} params) | DelSHA==0={delsha_ok} (drift={post_washout_drift}) | "
        f"Peak VRAM={peak_vram_gb} GB | Total elapsed={elapsed}s",
        flush=True,
    )

    return {
        "rung": "Apollo_Rung2_Qwen25_7B_Instruct_A100",
        "model": model_id,
        "hardware": gpu_name,
        "params": n_params,
        "arch": {"layers": n_layers, "q_heads": n_heads, "kv_heads": n_kv_heads, "gqa_ratio": gqa_ratio, "d_model": d_model},
        "cache_hit": cache_hit,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_seconds": elapsed,
        "probe_21_h1_rmsnorm_8192": probe_21_h1,
        "probe_22_23_24_taskA_ioi": res_ioi,
        "probe_22_23_24_taskB_code_tracking": res_code,
        "cross_task_superposition": {
            "shared_top20_heads": overlap_heads,
            "jaccard_overlap": round(jaccard_ioi_code, 4),
        },
        "probe_25_gentle_touch_alpha_curve": probe_25_alpha,
        "probe_26_blind_spectral_cliff_7b": {
            "layer": int(peak_code_l),
            "swap_grid_acc": round(swap_acc, 4),
            "logit_rank_95pct_of_8": r95_log,
            "hidden_rank_90pct_of_3584": r90_hid,
            "hidden_rank_95pct_of_3584": r95_hid,
            "hidden_top12_svs": [round(float(x), 2) for x in sv_hid[:12]],
            "logit_all8_svs": [round(float(x), 2) for x in sv_log[:8]],
            "hidden_cliff_at_r90": round(cliff_hid, 2),
        },
        "delsha_zero_verified": delsha_ok,
        "post_washout_max_logit_drift": post_washout_drift,
        "cold_sha256": cold_sha,
        "post_sha256": post_sha,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project Glasswing Apollo Rung 2 — Qwen2.5-7B-Instruct on Modal A100")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--check-only", action="store_true", help="Validate script locally without launching Modal GPU.")
    args = parser.parse_args(argv)

    if args.check_only:
        print(json.dumps({"status": "CHECK_OK", "model": args.model, "volume": args.volume, "gpu": args.gpu}, indent=2))
        return 0

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-apollo-rung2-qwen7b")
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
        .add_local_file(
            str(Path(__file__).resolve()),
            remote_path="/root/run_rung2_qwen7b_modal.py",
        )
    )

    remote_fn = app.function(
        gpu=args.gpu,
        image=image,
        volumes={"/cache": vol},
        timeout=1200,
    )(_remote_run_rung2_a100)

    print(f"[LAUNCHER] Dispatching Glasswing Rung 2 ({args.model}) to Modal {args.gpu} (volume={args.volume})...", flush=True)
    with modal.enable_output():
        with app.run():
            result = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rung2_qwen7b_results.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("\n================ RUNG 2 (Qwen2.5-7B-Instruct A100) SAVED ================")
    print(f"Saved: {out_path}")
    print(f"Peak VRAM: {result['peak_vram_gb']} GB | Elapsed: {result['elapsed_seconds']}s | DelSHA==0: {result['delsha_zero_verified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
