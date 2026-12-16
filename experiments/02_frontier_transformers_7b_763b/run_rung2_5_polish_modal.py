"""
APOLLO LADDER — RUNG 2.5 QUICK POLISH (Modal 1x A100-40GB, ~$0.10, ~70-90s):
Targeted 4-Test Verification on Qwen/Qwen2.5-7B-Instruct resolving every Rung-2 surprise:

  Test 2.5A — Native Chat Template (<|im_start|>user...assistant) on Python Code Tracking
              & 8x8 (64-pair) Python Swap Grid + Blind Spectral-Cliff & Zero-Neural-Weight
              Low-Rank Symbolic Readout Test on 16 strictly unseen (a, b) swap pairs!
  Test 2.5B — Unsigned vs. 4-Draw Rademacher-Signed 7:1 GQA KV-Group Telescope Recall
              (testing whether signed +-1 KV-group probing rescues Rung 2's 30% Code recall
              caused by opposing-sign siblings inside the same 7:1 KV group!).
  Test 2.5C — Layer-Depth Hypothesis for GQA Cross-vs-Intra Commutators:
              Measure ALL 378 pairs (84 intra vs 294 cross) in LATE Layers L26 & L27
              (with 10,000-permutation p-values) to test whether cross > intra emerges
              specifically near readout (1-2 layers before lm_head) vs early/mid L0 & L11!
  Test 2.5D — Dual-Task U-Shaped Goldilocks alpha* Curve (alpha in {0.05, 0.10, 0.25, 0.50, 1.00})
              on BOTH 100%-acc Language IOI and Chat-Template Python Code Tracking in native bf16!

Reuses cached `jubilee-v5-horizon-cache` volume + cached image + live blue Modal output.
Zero `assert` statements (`python -O -B` safe).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
        raise RuntimeError(f"GLASSWING RUNG 2.5 CHECK FAILED: {msg}")


def _remote_run_rung2_5(model_id: str = DEFAULT_MODEL) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA required")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[RUNG 2.5] Hardware: {gpu_name} | Loading {model_id} from cache...", flush=True)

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
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    gqa_ratio = n_heads // n_kv_heads
    d_model = int(cfg.hidden_size)
    d_head = d_model // n_heads
    print(f"[RUNG 2.5] Loaded in {time.perf_counter()-t0:.1f}s | {n_layers}L x {n_heads}Q/{n_kv_heads}KV (GQA {gqa_ratio}:1)", flush=True)

    def single_tok_id(s: str):
        ids = tok.encode(s, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def chat_wrap(user_msg: str) -> str:
        msgs = [
            {"role": "system", "content": "Reply with ONLY the single integer output and nothing else."},
            {"role": "user", "content": user_msg},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # Verify bare digits 1..9 directly after chat assistant header
    sample_hdr = chat_wrap("print(5)")
    hdr_ids = tok.encode(sample_hdr, add_special_tokens=False)
    digits = []
    for d in range(1, 10):
        s = str(d)
        full = tok.encode(sample_hdr + s, add_special_tokens=False)
        if len(full) == len(hdr_ids) + 1 and full[:len(hdr_ids)] == hdr_ids:
            digits.append((s, full[-1]))
    _require(len(digits) >= 8, f"Need >=8 clean single-token digits after chat header, got {len(digits)}")

    def build_chat_code_tracking():
        prop_vars = [("a", "b", "c"), ("p", "q", "r"), ("u", "v", "w"), ("m", "n", "k")]
        test_vars = [("x", "y", "z"), ("i", "j", "t"), ("d", "e", "f"), ("g", "h", "s")]

        def make_split(vgroups, off):
            rows = []
            idx = 0
            for va, vb, vc in vgroups:
                for _ in range(6):
                    v1, t1 = digits[(idx + off) % len(digits)]
                    v2, _ = digits[(idx + off + 2) % len(digits)]
                    v3, t3 = digits[(idx + off + 5) % len(digits)]
                    idx += 1
                    u = f"What does this Python snippet print?\n```python\n{va} = {v1}\n{vb} = {v2}\n{vc} = {va}\n{va} = {v3}\nprint({vc})\n```"
                    rows.append((chat_wrap(u), t1, t3))
            return rows[:24]

        return make_split(prop_vars, 0), make_split(test_vars, 1)

    def build_ioi():
        cand = ["Alice","Bob","Carol","David","Emma","Frank","Grace","Henry","Sarah","Mark",
                "Laura","Kevin","Julia","Brian","Rachel","Peter","Hannah","Daniel","Megan","Lucas"]
        good = [(nm, single_tok_id(" " + nm)) for nm in cand]
        good = [(nm, tid) for nm, tid in good if tid is not None]
        p_n, t_n = good[:10], good[10:20]
        p_pl, t_pl = ["office","kitchen","library"], ["museum","theater","harbor"]
        p_ob, t_ob = ["letter","book","watch","folder"], ["ticket","camera","journal","parcel"]

        def mk(names, places, objs):
            rows, idx = [], 0
            for i in range(0, len(names) - 1, 2):
                n1, t1 = names[i]; n2, t2 = names[i + 1]
                for pl in places:
                    ob = objs[idx % len(objs)]; idx += 1
                    rows.append((f"When {n1} and {n2} arrived at the {pl}, {n2} handed the {ob} to", t1, t2))
                    rows.append((f"When {n2} and {n1} arrived at the {pl}, {n1} handed the {ob} to", t2, t1))
            return rows[:24]

        return mk(p_n, p_pl, p_ob), mk(t_n, t_pl, t_ob)

    def enc_batch(rows):
        enc = tok([r[0] for r in rows], return_tensors="pt", padding=True).to(device)
        lp = enc["attention_mask"].sum(dim=1) - 1
        g = torch.tensor([r[1] for r in rows], dtype=torch.long, device=device)
        b = torch.tensor([r[2] for r in rows], dtype=torch.long, device=device)
        return enc, lp, g, b

    class QwenRig:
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
                def _hk(mod, args, layer=l):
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
                self.hooks.append(self.model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(_hk))

        def detach(self):
            for h in self.hooks:
                h.remove()
            self.hooks = []

        def eval_ld(self, enc, lp, g, b) -> np.ndarray:
            with torch.no_grad():
                logits = self.model(**enc, use_cache=False).logits
                B = logits.shape[0]
                last = logits[torch.arange(B, device=device), lp, :]
                return (last[torch.arange(B, device=device), g] - last[torch.arange(B, device=device), b]).to(torch.float64).cpu().numpy()

    rig = QwenRig(model)
    rig.attach()

    # =========================================================================
    # TEST 2.5A + 2.5B: CHAT-TEMPLATE CODE TRACKING + RADEMACHER-SIGNED KV TELESCOPE
    # =========================================================================
    print("\n[TEST 2.5A & 2.5B] Chat-Template Python Code Tracking + Rademacher-Signed 7:1 KV-Group Rescue...", flush=True)
    code_pr, code_te = build_chat_code_tracking()
    enc_cp, lp_cp, g_cp, b_cp = enc_batch(code_pr)
    enc_ct, lp_ct, g_ct, b_ct = enc_batch(code_te)
    rig.cache_means(enc_cp)
    base_cp = rig.eval_ld(enc_cp, lp_cp, g_cp, b_cp)
    base_ct = rig.eval_ld(enc_ct, lp_ct, g_ct, b_ct)
    print(f"  Chat-Template Code Baseline: prop LD={base_cp.mean():+.3f} (acc={(base_cp>0).mean()*100:.1f}%) | "
          f"held-out LD={base_ct.mean():+.3f} (acc={(base_ct>0).mean()*100:.1f}%)", flush=True)

    # Layer scan (28 passes)
    layer_eff = {}
    for l in range(n_layers):
        rig.interventions = {(l, h): 1.0 for h in range(n_heads)}
        layer_eff[l] = float(base_cp.mean() - rig.eval_ld(enc_cp, lp_cp, g_cp, b_cp).mean())
    rig.interventions.clear()
    top_layers = sorted(layer_eff.keys(), key=lambda l: abs(layer_eff[l]), reverse=True)[:8]
    print("  Top 8 layers (Chat Code):", [(f"L{l}", round(layer_eff[l], 3)) for l in top_layers], flush=True)

    # Full head scan inside top 8 layers (224 passes) for ground-truth Top-10 ranking
    head_eff = {}
    for l in sorted(top_layers):
        for h in range(n_heads):
            rig.interventions = {(l, h): 1.0}
            head_eff[(l, h)] = float(base_cp.mean() - rig.eval_ld(enc_cp, lp_cp, g_cp, b_cp).mean())
    rig.interventions.clear()
    sorted_abs = sorted(head_eff.items(), key=lambda kv: abs(kv[1]), reverse=True)
    sorted_pos = sorted(head_eff.items(), key=lambda kv: kv[1], reverse=True)
    top10_abs = [k for k, _ in sorted_abs[:10]]
    top10_pos = [k for k, _ in sorted_pos[:10]]
    print("  Top 6 pos heads (Chat Code):", [(f"L{k[0]}.H{k[1]}(KV{k[1]//gqa_ratio})", round(v, 3)) for k, v in sorted_pos[:6]], flush=True)

    # Compare UNSIGNED KV-group scan (1 pass/group) vs 4-DRAW RADEMACHER SIGNED (+-1) KV-group scan (4 passes/group)
    # Note: 4 draws over 4 KV groups = 16 passes/layer vs 28 passes/layer (or 2 draws = 8 passes = 3.5x faster!)
    rng_rad = np.random.default_rng(20261216)
    rad_patterns = [rng_rad.choice([-1.0, 1.0], size=gqa_ratio) for _ in range(4)]
    kv_unsigned = {}
    kv_rad2 = {}
    kv_rad4 = {}
    for l in sorted(top_layers):
        for kv in range(n_kv_heads):
            hs = [kv * gqa_ratio + q for q in range(gqa_ratio)]
            rig.interventions = {(l, h): 1.0 for h in hs}
            u_val = abs(float(base_cp.mean() - rig.eval_ld(enc_cp, lp_cp, g_cp, b_cp).mean()))
            kv_unsigned[(l, kv)] = u_val
            # Rademacher +-1 draws at Goldilocks amplitude alpha = 0.50!
            r_vals = []
            for pat in rad_patterns:
                rig.interventions = {(l, hs[q]): float(0.5 * pat[q]) for q in range(gqa_ratio)}
                r_vals.append(abs(float(base_cp.mean() - rig.eval_ld(enc_cp, lp_cp, g_cp, b_cp).mean())))
            kv_rad2[(l, kv)] = max(u_val, max(r_vals[:2]) * 2.0)
            kv_rad4[(l, kv)] = max(u_val, max(r_vals) * 2.0)
    rig.interventions.clear()

    def kv_recall(score_map, target_heads, k_groups=8):
        top_g = {k for k, _ in sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)[:k_groups]}
        return sum(1 for (l, h) in target_heads if (l, h // gqa_ratio) in top_g) / len(target_heads)

    rec_u_pos = kv_recall(kv_unsigned, top10_pos, 8)
    rec_r2_pos = kv_recall(kv_rad2, top10_pos, 8)
    rec_r4_pos = kv_recall(kv_rad4, top10_pos, 8)
    rec_u_abs = kv_recall(kv_unsigned, top10_abs, 8)
    rec_r2_abs = kv_recall(kv_rad2, top10_abs, 8)
    rec_r4_abs = kv_recall(kv_rad4, top10_abs, 8)
    print(f"  [KV-GROUP RECALL @ top-8/32 groups] Top-10 Pos: Unsigned={rec_u_pos*100:.0f}% -> Rad-2={rec_r2_pos*100:.0f}% -> Rad-4={rec_r4_pos*100:.0f}% | "
          f"Top-10 |Eff|: Unsigned={rec_u_abs*100:.0f}% -> Rad-2={rec_r2_abs*100:.0f}% -> Rad-4={rec_r4_abs*100:.0f}%", flush=True)

    # Chat-Template 8x8 (64-pair) Python Swap Grid + Blind Spectral-Cliff & Zero-Neural-Weight Symbolic Crystal!
    print("\n[TEST 2.5A-2] Chat-Template 8x8 (64-pair) Python Swap Grid + Blind Spectral Cliff & Zero-Weight Crystal...", flush=True)
    syms = [digits[i][0] for i in range(8)]
    sym_tids = [digits[i][1] for i in range(8)]
    grid_prompts = [
        chat_wrap(f"What does this Python snippet print?\n```python\na = {a}\nb = {b}\na, b = b, a\nprint(a)\n```")
        for a in syms for b in syms
    ]
    enc_g = tok(grid_prompts, return_tensors="pt", padding=True).to(device)
    lp_g = enc_g["attention_mask"].sum(dim=1) - 1
    peak_l = top_layers[0]
    cap_g = {}
    hg = model.model.layers[peak_l].register_forward_hook(
        lambda mod, args, out: cap_g.__setitem__("h", (out[0] if isinstance(out, tuple) else out).detach().clone())
    )
    with torch.no_grad():
        out_g = model(**enc_g, use_cache=False).logits
    hg.remove()

    B_g = len(grid_prompts)
    last_g = out_g[torch.arange(B_g, device=device), lp_g, :][:, sym_tids].to(torch.float64).cpu().numpy()
    true_swap = np.array([j for i in range(8) for j in range(8)], dtype=np.int64)
    swap_acc = float(np.mean(np.argmax(last_g, axis=-1) == true_swap))
    lg_c = last_g - last_g.mean(axis=-1, keepdims=True)
    _, sv_log, _ = np.linalg.svd(lg_c, full_matrices=False)
    r95_log = int(np.searchsorted(np.cumsum(sv_log ** 2) / np.sum(sv_log ** 2), 0.95) + 1)

    h_peak = cap_g["h"][torch.arange(B_g, device=device), lp_g, :].to(torch.float64).cpu().numpy()
    h_peak_c = h_peak - h_peak.mean(axis=0, keepdims=True)
    _, sv_hid, _ = np.linalg.svd(h_peak_c, full_matrices=False)
    cum_h = np.cumsum(sv_hid ** 2) / np.sum(sv_hid ** 2)
    r90_hid = int(np.searchsorted(cum_h, 0.90) + 1)
    r95_hid = int(np.searchsorted(cum_h, 0.95) + 1)

    # Blind zero-neural-weight symbolic readout test: fit linear readout strictly on 48 train pairs -> test on 16 UNSEEN (a, b) pairs!
    rng_sp = np.random.default_rng(42)
    idx_all = rng_sp.permutation(64)
    tr_i, te_i = idx_all[:48], idx_all[48:]
    # Pure symbolic one-hot bilinear features for (a, b): 16 features -> 8 logits (128 scalars vs 7.6B neural weights!)
    F_sym = np.zeros((64, 16), dtype=np.float64)
    for k in range(64):
        F_sym[k, k // 8] = 1.0
        F_sym[k, 8 + (k % 8)] = 1.0
    W_sym = np.linalg.solve(F_sym[tr_i].T @ F_sym[tr_i] + 1e-4 * np.eye(16), F_sym[tr_i].T @ lg_c[tr_i])
    pred_sym_te = F_sym[te_i] @ W_sym
    sym_te_acc = float(np.mean(np.argmax(pred_sym_te, axis=-1) == true_swap[te_i]))
    sym_te_dm = float(np.sum((lg_c[te_i] - pred_sym_te) ** 2) / (np.sum(lg_c[te_i] ** 2) + 1e-12))
    sym_te_cos = float(np.dot(pred_sym_te.ravel(), lg_c[te_i].ravel()) / (np.linalg.norm(pred_sym_te) * np.linalg.norm(lg_c[te_i]) + 1e-12))
    print(f"  [7.6B Chat Swap Grid] neural_acc={swap_acc*100:.1f}% | Logit rank(95%)={r95_log}D/8D | "
          f"L{peak_l} hidden dim(90/95%)={r90_hid}D/{r95_hid}D of 3,584D!", flush=True)
    print(f"  [7.6B Zero-Neural-Weight 128-Scalar Symbolic Crystal on 16 UNSEEN pairs]: "
          f"acc={sym_te_acc*100:.1f}% | dark_matter={sym_te_dm*100:.2f}% | logit_cos={sym_te_cos:+.5f}", flush=True)

    # =========================================================================
    # TEST 2.5C: LATE-LAYER GQA CROSS-vs-INTRA HYPOTHESIS (LAYERS L26 & L27!)
    # =========================================================================
    ioi_pr, ioi_te = build_ioi()
    enc_ip, lp_ip, g_ip, b_ip = enc_batch(ioi_pr)
    enc_it, lp_it, g_it, b_it = enc_batch(ioi_te)
    rig.cache_means(enc_ip)
    base_it = rig.eval_ld(enc_it, lp_it, g_it, b_it)

    late_gqa_results = {}
    for target_l in [26, 27]:
        print(f"\n[TEST 2.5C] Measuring ALL 378 pairs (84 intra vs 294 cross) in LATE Layer {target_l} (IOI)...", flush=True)
        singles = []
        for h in range(n_heads):
            rig.interventions = {(target_l, h): 1.0}
            singles.append(rig.eval_ld(enc_it, lp_it, g_it, b_it))
        intra_v, cross_v = [], []
        pmat = np.zeros((n_heads, n_heads), dtype=np.float64)
        cnt = 0
        for h1 in range(n_heads):
            for h2 in range(h1 + 1, n_heads):
                rig.interventions = {(target_l, h1): 1.0, (target_l, h2): 1.0}
                both = rig.eval_ld(enc_it, lp_it, g_it, b_it)
                rms = float(np.sqrt(np.mean((both - singles[h1] - singles[h2] + base_it) ** 2)))
                pmat[h1, h2] = pmat[h2, h1] = rms
                if (h1 // gqa_ratio) == (h2 // gqa_ratio):
                    intra_v.append(rms)
                else:
                    cross_v.append(rms)
                cnt += 1
                if cnt % 126 == 0:
                    print(f"    ... L{target_l} pairs {cnt}/378 done", flush=True)
        rig.interventions.clear()
        mi, mc = float(np.mean(intra_v)), float(np.mean(cross_v))
        obs_d = mc - mi
        rng_p = np.random.default_rng(9000 + target_l)
        ge = 0
        for _ in range(10000):
            grp = rng_p.permutation(n_heads) // gqa_ratio
            si = sc = 0.0
            for h1 in range(n_heads):
                for h2 in range(h1 + 1, n_heads):
                    if grp[h1] == grp[h2]:
                        si += pmat[h1, h2]
                    else:
                        sc += pmat[h1, h2]
            if abs((sc / 294.0) - (si / 84.0)) >= abs(obs_d):
                ge += 1
        pval = float((ge + 1) / 10001.0)
        late_gqa_results[f"L{target_l}"] = {
            "layer": target_l,
            "mean_intra": round(mi, 5),
            "mean_cross": round(mc, 5),
            "median_intra": round(float(np.median(intra_v)), 5),
            "median_cross": round(float(np.median(cross_v)), 5),
            "cross_to_intra_ratio": round(mc / (mi + 1e-12), 3),
            "perm_p_10k": round(pval, 5),
        }
        print(f"  [L{target_l} GQA 7:1] intra={mi:.5f} vs cross={mc:.5f} | cross/intra={mc/(mi+1e-12):.3f}x | perm_p={pval:.4f}", flush=True)

    # =========================================================================
    # TEST 2.5D: DUAL-TASK GOLDILOCKS alpha* CURVE IN NATIVE bf16 (IOI + CHAT CODE!)
    # =========================================================================
    def run_alpha_curve(tname, enc_pr, enc_te, lp_te, g_te, b_te, top8):
        rig.cache_means(enc_pr)
        base_v = rig.eval_ld(enc_te, lp_te, g_te, b_te)
        rng_a = np.random.default_rng(777)
        masks = rng_a.integers(0, 2, size=(12, 8))
        masks[0] = np.ones(8, dtype=int)
        rows = []
        print(f"\n[TEST 2.5D] Goldilocks alpha* curve ({tname}, native bf16)...", flush=True)
        for alpha in [0.05, 0.10, 0.25, 0.50, 1.00]:
            s_arr = []
            for lh in top8:
                rig.interventions = {lh: alpha}
                s_arr.append(float(base_v.mean() - rig.eval_ld(enc_te, lp_te, g_te, b_te).mean()))
            s_arr = np.array(s_arr, dtype=np.float64)
            rig.interventions = {lh: alpha for lh in top8}
            joint = float(base_v.mean() - rig.eval_ld(enc_te, lp_te, g_te, b_te).mean())
            ym = []
            for rm in masks:
                rig.interventions = {top8[i]: alpha for i in range(8) if rm[i] == 1}
                ym.append(float(base_v.mean() - rig.eval_ld(enc_te, lp_te, g_te, b_te).mean()))
            ym = np.array(ym, dtype=np.float64)
            Mf = masks.astype(np.float64)
            est = np.linalg.solve(Mf.T @ Mf + 1e-4 * np.eye(8), Mf.T @ ym)
            nl = float(abs(joint - np.sum(s_arr)) / (abs(np.sum(s_arr)) + 1e-12))
            snr = float(-20.0 * np.log10(max(nl, 1e-6)))
            err = float(np.linalg.norm(est - s_arr) / (np.linalg.norm(s_arr) + 1e-12))
            t3 = set(np.argsort(np.abs(s_arr))[-3:].tolist()) == set(np.argsort(np.abs(est))[-3:].tolist())
            rows.append({"alpha": alpha, "nonlin_ratio": round(nl, 4), "snr_db": round(snr, 2), "scalar_err": round(err, 4), "top3_match": bool(t3)})
            print(f"  alpha={alpha:.2f}: nonlin={nl*100:5.2f}% (SNR={snr:5.1f} dB) | err={err:.4f} | top3_match={t3}", flush=True)
        rig.interventions.clear()
        return rows

    top8_chat_code = [k for k, _ in sorted_pos[:8]]
    # Known top-8 IOI heads from Rung 2
    top8_ioi = [(20, 24), (27, 13), (27, 10), (15, 20), (27, 12), (0, 1), (27, 9), (26, 26)]
    alpha_code = run_alpha_curve("Chat_Code_Tracking", enc_cp, enc_ct, lp_ct, g_ct, b_ct, top8_chat_code)
    alpha_ioi = run_alpha_curve("Language_IOI", enc_ip, enc_it, lp_it, g_it, b_it, top8_ioi)

    rig.detach()
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n[RUNG 2.5 POLISH COMPLETE] Elapsed={elapsed}s | Peak VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB", flush=True)

    return {
        "rung": "Apollo_Rung2_5_Qwen25_7B_Polish_A100",
        "model": model_id,
        "hardware": gpu_name,
        "elapsed_seconds": elapsed,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "test_25A_chat_code_and_swap_crystal": {
            "chat_code_prop_acc": round(float((base_cp > 0).mean()), 4),
            "chat_code_heldout_acc": round(float((base_ct > 0).mean()), 4),
            "chat_code_heldout_ld": round(float(base_ct.mean()), 4),
            "chat_code_top_layers": [[int(l), round(layer_eff[l], 4)] for l in top_layers],
            "chat_code_top8_pos_heads": [[f"L{k[0]}.H{k[1]}", round(v, 4), int(k[1] // gqa_ratio)] for k, v in sorted_pos[:8]],
            "swap_grid_64_neural_acc": round(swap_acc, 4),
            "swap_logit_rank_95pct_of_8": r95_log,
            "swap_hidden_layer": int(peak_l),
            "swap_hidden_rank_90pct_of_3584": r90_hid,
            "swap_hidden_rank_95pct_of_3584": r95_hid,
            "swap_hidden_top10_svs": [round(float(x), 2) for x in sv_hid[:10]],
            "swap_zero_weight_128scalar_unseen16_acc": round(sym_te_acc, 4),
            "swap_zero_weight_128scalar_unseen16_dm": round(sym_te_dm, 4),
            "swap_zero_weight_128scalar_unseen16_cos": round(sym_te_cos, 5),
        },
        "test_25B_rademacher_kv_group_rescue": {
            "top10_pos_recall": {"unsigned": rec_u_pos, "rademacher_2draw": rec_r2_pos, "rademacher_4draw": rec_r4_pos},
            "top10_abs_recall": {"unsigned": rec_u_abs, "rademacher_2draw": rec_r2_abs, "rademacher_4draw": rec_r4_abs},
        },
        "test_25C_late_layer_gqa_commutators": late_gqa_results,
        "test_25D_goldilocks_alpha_curves_bf16": {
            "chat_code_tracking": alpha_code,
            "language_ioi": alpha_ioi,
        },
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Glasswing Rung 2.5 Quick Polish on Qwen2.5-7B-Instruct")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)

    if args.check_only:
        print(json.dumps({"status": "CHECK_OK", "model": args.model, "gpu": args.gpu}, indent=2))
        return 0

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-apollo-rung2-5-polish")
    vol = modal.Volume.from_name(args.volume, create_if_missing=True)
    image = (
        modal.Image.from_registry(DEFAULT_IMAGE)
        .env({"PYTHONPATH": "/root", "PYTHONDONTWRITEBYTECODE": "1", "HF_HOME": "/cache/hf_home", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
        .run_commands(
            "for py in /opt/conda/bin/python /opt/venv/bin/python /opt/*/bin/python /usr/local/bin/python /usr/bin/python3; do "
            "if test -x \"$py\" && \"$py\" -c 'import torch'; then "
            "\"$py\" -m pip install --break-system-packages --no-cache-dir transformers safetensors huggingface_hub accelerate; "
            "break; fi; done"
        )
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_rung2_5_polish_modal.py")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=900)(_remote_run_rung2_5)

    with modal.enable_output():
        with app.run():
            res = remote_fn.remote(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_out = out_dir / "rung2_5_polish_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {p_out} ({res['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
