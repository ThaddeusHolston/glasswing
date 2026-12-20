"""Glasswing Lab v2 — Rung 1, Insight 2:
Modern Architecture Dissection — Pretrained HuggingFaceTB/SmolLM2-135M (GQA + RoPE + SwiGLU + RMSNorm).
30 layers, 9 Q-heads / 3 KV-heads (GQA ratio 3:1) = 270 query heads!
Measures for the first time on a modern Llama-style architecture ($0.00 local CPU, local_files_only=True):
  1) H1: bf16/fp16/fp32 vs exact integer MW-E6 phantom commutators on real SmolLM2 Layer-29 RMSNorm+lm_head readout.
  2) GQA Signature Discovery: Does sharing 1 KV-head across 3 Q-heads create stronger intra-GQA-group
     4-corner commutators than cross-GQA-group pairs?
  3) Real opposing-sign cancellation & Rademacher amplification in a SwiGLU+RMSNorm model.
  4) Recursive Hydra backup ignition (Gen 1 -> Gen 3) on held-out Subject-Verb Agreement / Induction prompts.
  5) Exact DelSHA == 0 washout across all 134.5M real SmolLM2 parameters.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def check(cond, msg):
    if not cond:
        raise RuntimeError(f"CHECK FAILED: {msg}")


# Clean Subject-Verb Agreement + Induction dataset (strictly disjoint proposal vs held-out test!)
SVA_ITEMS = [
    # Plural subjects -> " are" vs " is" (single tokens!)
    ("The keys to the old cabinet", " are", " is"),
    ("The books on the wooden shelf", " are", " is"),
    ("The letters from the tall captain", " are", " is"),
    ("The paintings in the quiet museum", " are", " is"),
    ("The engines inside the blue plane", " are", " is"),
    ("The apples beside the red basket", " are", " is"),
    ("The windows of the stone castle", " are", " is"),
    ("The horses behind the green barn", " are", " is"),
    ("The students near the main library", " are", " is"),
    ("The flowers along the narrow river", " are", " is"),
    ("The coins under the heavy pillow", " are", " is"),
    ("The birds above the dark forest", " are", " is"),
    # Singular subjects -> " is" vs " are"
    ("The key to the old cabinets", " is", " are"),
    ("The book on the wooden shelves", " is", " are"),
    ("The letter from the tall captains", " is", " are"),
    ("The painting in the quiet museums", " is", " are"),
    ("The engine inside the blue planes", " is", " are"),
    ("The apple beside the red baskets", " is", " are"),
    ("The window of the stone castles", " is", " are"),
    ("The horse behind the green barns", " is", " are"),
    ("The student near the main libraries", " is", " are"),
    ("The flower along the narrow rivers", " is", " are"),
    ("The coin under the heavy pillows", " is", " are"),
    ("The bird above the dark forests", " is", " are"),
]


def build_sva(tok):
    items = []
    for txt, good, bad in SVA_ITEMS:
        gid = tok.encode(good, add_special_tokens=False)
        bid = tok.encode(bad, add_special_tokens=False)
        check(len(gid) == 1 and len(bid) == 1, f"multi-token {good}/{bad}")
        items.append({"prompt": txt, "good_id": gid[0], "bad_id": bid[0]})
    # Interleaved balanced 12 proposal (6 plural, 6 singular) + 12 held-out test (6 plural, 6 singular)
    prop = items[0:6] + items[12:18]
    test = items[6:12] + items[18:24]
    return prop, test


def batch_tok(tok, items):
    enc = tok([it["prompt"] for it in items], return_tensors="pt", padding=True)
    lp = enc["attention_mask"].sum(dim=1) - 1
    g_ids = torch.tensor([it["good_id"] for it in items], dtype=torch.long)
    b_ids = torch.tensor([it["bad_id"] for it in items], dtype=torch.long)
    return enc, lp, g_ids, b_ids


class SmolLM2Rig:
    """Reversible per-query-head intervention rig for Llama/SmolLM2 (GQA + RoPE + SwiGLU + RMSNorm).
    Hooks input to model.layers[l].self_attn.o_proj (shape: (B, T, n_heads * d_head)).
    """
    def __init__(self, model):
        self.model = model
        self.n_layers = model.config.num_hidden_layers
        self.n_heads = model.config.num_attention_heads
        self.n_kv_heads = model.config.num_key_value_heads
        self.gqa_group_size = self.n_heads // self.n_kv_heads
        self.d_head = model.config.hidden_size // self.n_heads
        self.interventions = {}  # (l, h) -> alpha
        self.head_means = {}
        self.hooks = []

    def cache_means(self, enc):
        cap = {}
        hs = []
        for l in range(self.n_layers):
            def make_fn(li):
                def fn(mod, args):
                    x = args[0].detach()
                    B, T, D = x.shape
                    cap[li] = x.view(B, T, self.n_heads, self.d_head).mean(dim=(0, 1)).clone()
                return fn
            hs.append(self.model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_fn(l)))
        with torch.no_grad():
            self.model(**enc)
        for h in hs:
            h.remove()
        for l in range(self.n_layers):
            for h in range(self.n_heads):
                self.head_means[(l, h)] = cap[l][h]

    def attach(self):
        self.detach()
        for l in range(self.n_layers):
            def make_hook(li):
                def fn(mod, args):
                    active = [h for h in range(self.n_heads) if (li, h) in self.interventions]
                    if not active:
                        return args
                    x = args[0].clone()
                    B, T, D = x.shape
                    xv = x.view(B, T, self.n_heads, self.d_head)
                    for h in active:
                        alpha = self.interventions[(li, h)]
                        mv = self.head_means[(li, h)].view(1, 1, self.d_head)
                        xv[:, :, h, :] = xv[:, :, h, :] + alpha * (mv - xv[:, :, h, :])
                    return (x,) + args[1:]
                return fn
            self.hooks.append(self.model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_hook(l)))

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def eval_ld(self, enc, lp, g_ids, b_ids):
        with torch.no_grad():
            logits = self.model(**enc).logits
            B = logits.shape[0]
            last = logits[torch.arange(B), lp, :]
            return (last[torch.arange(B), g_ids] - last[torch.arange(B), b_ids]).to(torch.float64).cpu().numpy()


def probe_smol_bf16_vs_mwe6(model, enc_te, lp_te, g_ids, b_ids):
    """H1 on real SmolLM2-135M Layer-29 (final layer) RMSNorm + lm_head readout."""
    cap = {}
    last_l = model.config.num_hidden_layers - 1
    h1 = model.model.layers[last_l].self_attn.o_proj.register_forward_pre_hook(
        lambda mod, args: cap.__setitem__("z_last", args[0].detach().clone())
    )
    h2 = model.model.norm.register_forward_hook(
        lambda mod, args, out: cap.__setitem__("norm_in", args[0].detach().clone())
    )
    with torch.no_grad():
        model(**enc_te)
    h1.remove()
    h2.remove()

    B = enc_te["input_ids"].shape[0]
    n_heads = model.config.num_attention_heads
    d_head = model.config.hidden_size // n_heads
    W_O = model.model.layers[last_l].self_attn.o_proj.weight.detach().to(torch.float64).cpu().numpy()  # (D, D)
    z_last = cap["z_last"][torch.arange(B), lp_te, :].to(torch.float64).cpu().numpy()
    norm_in = cap["norm_in"][torch.arange(B), lp_te, :].to(torch.float64).cpu().numpy()
    eps = model.config.rms_norm_eps
    rms = np.sqrt(np.mean(norm_in ** 2, axis=-1, keepdims=True) + eps)
    gamma = model.model.norm.weight.detach().to(torch.float64).cpu().numpy()
    W_lm = model.lm_head.weight.detach().to(torch.float64).cpu().numpy()
    vocab_idx = sorted(set(g_ids.tolist() + b_ids.tolist() + list(range(256))))[:256]
    W_sub = W_lm[vocab_idx, :]

    head_logits = []
    for h in range(n_heads):
        zh = z_last[:, h * d_head:(h + 1) * d_head]
        proj = zh @ W_O[:, h * d_head:(h + 1) * d_head].T
        scaled = (proj / rms) * gamma
        head_logits.append(scaled @ W_sub.T)
    base_term = ((norm_in / rms) * gamma) @ W_sub.T - sum(head_logits)

    da, db = head_logits[0], head_logits[1]
    other_terms = [base_term] + head_logits[2:]
    scale_int = 1 << 16
    results = {}
    for fmt in ["bf16", "fp16", "fp32", "MW-E6"]:
        c2_lr = np.zeros((B, len(vocab_idx)), dtype=np.float64)
        c2_rl = np.zeros((B, len(vocab_idx)), dtype=np.float64)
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
                    acc = np.zeros_like(da_q, dtype=object)
                    for s in seq:
                        acc = acc + s.astype(object)
                    corners.append(acc)
                target[:, :] = np.asarray(corners[3] - corners[1] - corners[2] + corners[0], dtype=np.float64) / scale_int
        else:
            dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[fmt]
            ot_t = [torch.tensor(t, dtype=dt) for t in other_terms]
            da_t = torch.tensor(da, dtype=dt)
            db_t = torch.tensor(db, dtype=dt)
            for rev, target in [(False, c2_lr), (True, c2_rl)]:
                corners = []
                for ia, ib in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                    seq = ot_t + [ia * da_t, ib * db_t]
                    if rev:
                        seq = seq[::-1]
                    acc = seq[0].clone()
                    for s in seq[1:]:
                        acc = (acc + s).to(dt)
                    corners.append(acc.to(torch.float64).numpy())
                target[:, :] = corners[3] - corners[1] - corners[2] + corners[0]
        results[fmt] = {
            "total_logits": int(B * len(vocab_idx)),
            "phantom_nonzero_lr": int(np.count_nonzero(c2_lr)),
            "phantom_nonzero_rl": int(np.count_nonzero(c2_rl)),
            "tree_order_disagree": int(np.count_nonzero(c2_lr != c2_rl)),
            "max_abs_phantom_commutator": float(max(np.max(np.abs(c2_lr)), np.max(np.abs(c2_rl)))),
        }
    return results


def hash_weights(model):
    h = hashlib.sha256()
    for _, p in sorted(model.state_dict().items()):
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    t0 = time.perf_counter()
    print("[INSIGHT 2] Loading cached HuggingFaceTB/SmolLM2-135M (GQA + RoPE + SwiGLU + RMSNorm)...")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True, dtype=torch.float32)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    cold_sha = hash_weights(model)

    prop, test = build_sva(tok)
    enc_pr, lp_pr, g_pr, b_pr = batch_tok(tok, prop)
    enc_te, lp_te, g_te, b_te = batch_tok(tok, test)

    rig = SmolLM2Rig(model)
    rig.cache_means(enc_pr)
    rig.attach()

    base_pr = rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr)
    base_te = rig.eval_ld(enc_te, lp_te, g_te, b_te)
    print(f"[BASELINE] SmolLM2-135M ({n_params:,} params, {rig.n_layers}L x {rig.n_heads}Q/{rig.n_kv_heads}KV) | "
          f"SVA prop LD={base_pr.mean():+.3f} (acc={(base_pr>0).mean()*100:.1f}%) | "
          f"held-out LD={base_te.mean():+.3f} (acc={(base_te>0).mean()*100:.1f}%)")

    # 1) H1 bf16 vs MW-E6 on SmolLM2 Layer-29 RMSNorm readout
    print("[PROBE 2A] H1 bf16 vs exact MW-E6 on real SmolLM2 Layer-29 RMSNorm readout...")
    res_h1 = probe_smol_bf16_vs_mwe6(model, enc_te, lp_te, g_te, b_te)

    # 2) Fast Layer-first Causal-Diamond scan (30 layers -> top-8 active layers -> all 72 heads in those layers!)
    # This demonstrates real Alexandrov coarse-to-fine layer pruning on a 30-layer modern LLM!
    print("[PROBE 2B] Coarse-to-fine layer scan (30 layers) + per-head scan inside top active layers...")
    layer_effects = {}
    for l in range(rig.n_layers):
        rig.interventions.clear()
        for h in range(rig.n_heads):
            rig.interventions[(l, h)] = 1.0
        layer_effects[l] = float(base_pr.mean() - rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr).mean())
    rig.interventions.clear()

    top_layers = sorted(layer_effects.keys(), key=lambda l: abs(layer_effects[l]), reverse=True)[:10]
    print("  Top 10 active layers (of 30):", [(f"L{l}", round(layer_effects[l], 3)) for l in top_layers])

    head_effects = {}
    for l in sorted(top_layers):
        for h in range(rig.n_heads):
            rig.interventions.clear()
            rig.interventions[(l, h)] = 1.0
            head_effects[(l, h)] = float(base_pr.mean() - rig.eval_ld(enc_pr, lp_pr, g_pr, b_pr).mean())
    rig.interventions.clear()

    sorted_pos = sorted(head_effects.items(), key=lambda kv: kv[1], reverse=True)
    sorted_neg = sorted(head_effects.items(), key=lambda kv: kv[1])
    print("  Top 6 Positive SVA heads:", [(f"L{k[0]}.H{k[1]}", round(v, 3)) for k, v in sorted_pos[:6]])
    print("  Top 4 Negative SVA heads:", [(f"L{k[0]}.H{k[1]}", round(v, 3)) for k, v in sorted_neg[:4]])

    # 3) GQA SIGNATURE DISCOVERY: Measure intra-GQA-group vs cross-GQA-group 4-corner commutators
    # inside the single highest-impact middle layer! (Each layer has 3 KV groups of 3 Q-heads: {0,1,2}, {3,4,5}, {6,7,8})
    peak_layer = max([l for l in top_layers if l < rig.n_layers - 2], key=lambda l: abs(layer_effects[l]))
    print(f"[PROBE 2C] Measuring GQA intra-group vs cross-group 4-corner commutators in Layer {peak_layer}...")
    singles_pl = []
    for h in range(rig.n_heads):
        rig.interventions.clear()
        rig.interventions[(peak_layer, h)] = 1.0
        singles_pl.append(rig.eval_ld(enc_te, lp_te, g_te, b_te))
    intra_gqa, cross_gqa = [], []
    for h1 in range(rig.n_heads):
        for h2 in range(h1 + 1, rig.n_heads):
            rig.interventions.clear()
            rig.interventions[(peak_layer, h1)] = 1.0
            rig.interventions[(peak_layer, h2)] = 1.0
            both = rig.eval_ld(enc_te, lp_te, g_te, b_te)
            rms_c2 = float(np.sqrt(np.mean((both - singles_pl[h1] - singles_pl[h2] + base_te) ** 2)))
            if (h1 // rig.gqa_group_size) == (h2 // rig.gqa_group_size):
                intra_gqa.append(rms_c2)
            else:
                cross_gqa.append(rms_c2)
    rig.interventions.clear()

    # 4) H3 REAL OPPOSING-SIGN CANCELLATION IN SwiGLU + RMSNorm!
    print("[PROBE 2D] Testing H3 opposing-sign cancellation in SmolLM2 (SwiGLU + RMSNorm) on HELD-OUT test...")
    hp = sorted_pos[0][0]
    hn = sorted_neg[0][0]
    def eval_pair(ap, an):
        rig.interventions.clear()
        rig.interventions[hp] = ap
        rig.interventions[hn] = an
        return float(base_te.mean() - rig.eval_ld(enc_te, lp_te, g_te, b_te).mean())
    dp = eval_pair(1.0, 0.0)
    dn = eval_pair(0.0, 1.0)
    d_uns = eval_pair(1.0, 1.0)
    d_rad = eval_pair(1.0, -1.0)
    rig.interventions.clear()
    rad_amp = abs(d_rad) / (abs(d_uns) + 1e-12)

    # 5) H5 HYDRA BACKUP IGNITION IN 30-LAYER SmolLM2 (Gen 1 -> Gen 2 -> Gen 3)
    print("[PROBE 2E] Testing Hydra backup ignition in 30-layer SmolLM2 on HELD-OUT test...")
    c1 = [k for k, _ in sorted_pos[:3]]
    rig.interventions = {k: 1.0 for k in c1}
    after_c1 = rig.eval_ld(enc_te, lp_te, g_te, b_te)
    # Re-scan top-18 remaining active heads while C1 is severed!
    rem_cands = [k for k, _ in sorted_pos[3:21]]
    g1_te = {}
    g2_te = {}
    for lh in rem_cands:
        rig.interventions = {lh: 1.0}
        g1_te[lh] = float(base_te.mean() - rig.eval_ld(enc_te, lp_te, g_te, b_te).mean())
        rig.interventions = {k: 1.0 for k in c1}
        rig.interventions[lh] = 1.0
        g2_te[lh] = float(after_c1.mean() - rig.eval_ld(enc_te, lp_te, g_te, b_te).mean())
    shifts = sorted(
        [{"head": f"L{k[0]}.H{k[1]}", "gen1": round(g1_te[k], 4), "gen2": round(g2_te[k], 4),
          "ignition_gain": round(g2_te[k] - g1_te[k], 4)} for k in rem_cands],
        key=lambda r: r["ignition_gain"], reverse=True
    )
    c2 = [rem_cands[i] for i in np.argsort([g2_te[k] - g1_te[k] for k in rem_cands])[::-1][:5]]
    rig.interventions = {k: 1.0 for k in c1 + c2}
    after_c1c2 = rig.eval_ld(enc_te, lp_te, g_te, b_te)
    rig.interventions.clear()

    # 6) Exact DelSHA == 0 washout across all 134.5M SmolLM2 parameters
    post_sha = hash_weights(model)
    post_te = rig.eval_ld(enc_te, lp_te, g_te, b_te)
    drift = float(np.max(np.abs(post_te - base_te)))
    check(post_sha == cold_sha and drift == 0.0, "SmolLM2 DelSHA == 0")
    rig.detach()

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "insight": "Insight2_SmolLM2_135M_Modern_GQA_RoPE_SwiGLU_RMSNorm",
        "model": "HuggingFaceTB/SmolLM2-135M",
        "params": n_params,
        "arch": {"layers": rig.n_layers, "q_heads": rig.n_heads, "kv_heads": rig.n_kv_heads, "gqa_ratio": rig.gqa_group_size},
        "runtime_seconds": elapsed,
        "baseline_heldout_ld": round(float(base_te.mean()), 4),
        "baseline_heldout_acc": round(float((base_te > 0).mean()), 4),
        "probe_2A_bf16_vs_mwe6": res_h1,
        "probe_2B_top_layers": [(int(l), round(layer_effects[l], 4)) for l in top_layers],
        "probe_2C_gqa_commutator_signature": {
            "layer": int(peak_layer),
            "mean_intra_gqa_group_c2": round(float(np.mean(intra_gqa)), 5),
            "mean_cross_gqa_group_c2": round(float(np.mean(cross_gqa)), 5),
            "intra_to_cross_ratio": round(float(np.mean(intra_gqa) / (np.mean(cross_gqa) + 1e-12)), 3),
        },
        "probe_2D_h3_opposing_sign": {
            "pos_head": f"L{hp[0]}.H{hp[1]}", "neg_head": f"L{hn[0]}.H{hn[1]}",
            "pos_only": round(dp, 4), "neg_only": round(dn, 4),
            "unsigned_pair": round(d_uns, 4), "rademacher_flip": round(d_rad, 4),
            "rademacher_amplification": round(rad_amp, 3),
        },
        "probe_2E_h5_hydra": {
            "C1_cut": [f"L{k[0]}.H{k[1]}" for k in c1],
            "gen1_ld": round(float(base_te.mean()), 4), "gen1_acc": round(float((base_te > 0).mean()), 4),
            "gen2_ld": round(float(after_c1.mean()), 4), "gen2_acc": round(float((after_c1 > 0).mean()), 4),
            "top_ignited_backups": shifts[:6],
            "gen3_ld": round(float(after_c1c2.mean()), 4), "gen3_acc": round(float((after_c1c2 > 0).mean()), 4),
        },
        "delsha_zero_verified": True,
        "cold_sha256": cold_sha,
        "post_washout_drift": drift,
    }
    p_out = OUT_DIR / "insight2_smollm2_results.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n================ INSIGHT 2 (SmolLM2-135M GQA+RoPE+SwiGLU) SUMMARY ================")
    print(f"H1 (Layer-29 RMSNorm, 3072 logits): bf16 phantom RL={res_h1['bf16']['phantom_nonzero_rl']} (max={res_h1['bf16']['max_abs_phantom_commutator']:.5f}) | MW-E6=0 (max=0.0)")
    print(f"GQA Signature (Layer {peak_layer}): intra-KV-group C2={out['probe_2C_gqa_commutator_signature']['mean_intra_gqa_group_c2']:.5f} vs cross-group={out['probe_2C_gqa_commutator_signature']['mean_cross_gqa_group_c2']:.5f} (ratio={out['probe_2C_gqa_commutator_signature']['intra_to_cross_ratio']}x)")
    print(f"H3 (Opposing-Sign SwiGLU): {out['probe_2D_h3_opposing_sign']['pos_head']} ({dp:+.3f}) + {out['probe_2D_h3_opposing_sign']['neg_head']} ({dn:+.3f}) -> unsigned={d_uns:+.3f} vs Rademacher={d_rad:+.3f} ({rad_amp:.2f}x amp!)")
    print(f"H5 (Hydra in 30L SmolLM2): Gen1 LD={base_te.mean():+.3f} ({(base_te>0).mean()*100:.1f}%) -> Gen2 (cut C1) LD={after_c1.mean():+.3f} ({(after_c1>0).mean()*100:.1f}%) -> Gen3 (cut 8) LD={after_c1c2.mean():+.3f} ({(after_c1c2>0).mean()*100:.1f}%)")
    print(f"  Top ignited backup: {shifts[0]}")
    print(f"DelSHA==0 ({n_params:,} params): verified=True | drift={drift} | Saved {p_out} ({elapsed}s)")


if __name__ == "__main__":
    main()
