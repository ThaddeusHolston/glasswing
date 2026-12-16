r"""
PHASE 2 — INDEPENDENT BOLTZ-2 (MIT OPEN-SOURCE ALPHAFOLD-3-CLASS) 3D ATOMIC FOLDING VERIFICATION!
Verifies our Jubilee-Savant-Bio (ESM-2 3B) designed Human Cardiac PKP2 constructs in a COMPLETELY
INDEPENDENT all-atom 3D diffusion folding model (Boltz-2 v2.2.1, MIT License — zero self-grading!).

Workflow on Modal A100-40GB (~3-5 min total, ~$0.15-$0.30, caches Boltz-2 weights on /cache/boltz_cache!):
  STEP 1 (15s, ALREADY-CACHED ESM-2 3B, DelSHA == 0!):
    - Synthesizes exact 520-aa PKP2 Armadillo-Core (res 341..860) Jubilee-Savant designs using
      Whitened Null-Space Polyphonic Chords strictly on held-out exposed ARM surface sites:
        01_WT_PKP2_ARM             : Wild-Type human PKP2 ARM 1..8 core (res 341..860, 520 aa)
        02_SAVANT_SUPER_SOLUBLE    : 3B Jubilee-Savant -Hydro surface chord (high solubility!)
        03_SAVANT_ACIDIC           : 3B Jubilee-Savant -Charge surface chord (acidic surface!)
        04_SAVANT_POLYPHONIC       : 3B Jubilee-Savant -Hydro +Order simultaneous chord!
        05_ARVC_H733D              : Real ClinVar pathogenic ARVC single mutant p.H733D
        06_RESCUE_H733D_A691R      : 3B Savant +4.36-nat (78x!) salt-bridge double-mutant p.H733D + p.A691R
        07_RESCUE_H733D_A691T      : 650M Savant +3.00-nat (20x!) H-bond double-mutant p.H733D + p.A691T
        08_ARVC_C796R              : Real ClinVar pathogenic ARVC single mutant p.C796R
        09_RESCUE_C796R_A836E      : 650M Savant salt-bridge double-mutant p.C796R + p.A836E
    - Unloads ESM-2 3B completely before launching Boltz-2.

  STEP 2 (Independent MIT Boltz-2 v2.2.1 All-Atom 3D Folding!):
    - Folds ALL 9 constructs from scratch via `boltz predict --model boltz2 --use_msa_server`.

  STEP 3 (Exact All-Atom 3D Structural & Salt-Bridge Geometry Verification!):
    - Exact Kabsch-aligned C-alpha RMSD (A) & TM-score vs. BOTH Boltz-2 WT AND AlphaFold AF-Q99959-F1!
    - Exact Boltz-2 pTM, global pLDDT, and local +/-5-residue pLDDT around H733 & C796!
    - DIRECT ALL-ATOM SIDE-CHAIN SALT-BRIDGE & H-BOND DISTANCE MEASUREMENTS (A):
        * Arg691 (NE/NH1/NH2) <-> Asp733 (OD1/OD2) in 06_RESCUE_H733D_A691R!
        * Thr691 (OG1)        <-> Asp733 (OD1/OD2) in 07_RESCUE_H733D_A691T!
        * Arg796 (NE/NH1/NH2) <-> Glu836 (OE1/OE2) in 09_RESCUE_C796R_A836E!
    - Saves ALL 9 folded all-atom mmCIF (.cif) files locally for interactive 3D Mol* visualization!

Zero `assert` statements (`python -O -B` safe). Live blue Modal output (`modal.enable_output()`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_VOLUME = "jubilee-v5-horizon-cache"
ESM_MODEL = "facebook/esm2_t36_3B_UR50D"
OUT_DIR_LOCAL = Path(__file__).resolve().parent
PKP2_JSON_LOCAL = OUT_DIR_LOCAL / "pkp2_ground_truth.json"

ARM_START_1BASED = 341
ARM_END_1BASED = 860  # 520 aa structured Armadillo superhelix (ARM 1..8)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_PROPS: Dict[str, Tuple[float, float, float]] = {
    "A": (1.8, 88.6, 0.0),   "R": (-4.5, 173.4, 1.0),  "N": (-3.5, 114.1, 0.0), "D": (-3.5, 111.1, -1.0),
    "C": (2.5, 108.5, 0.0),  "Q": (-3.5, 143.8, 0.0),  "E": (-3.5, 138.4, -1.0),"G": (-0.4, 60.1, 0.0),
    "H": (-3.2, 153.2, 0.1), "I": (4.5, 166.7, 0.0),   "L": (3.8, 166.7, 0.0),  "K": (-3.9, 168.6, 1.0),
    "M": (1.9, 162.9, 0.0),  "F": (2.8, 189.9, 0.0),   "P": (-1.6, 112.7, 0.0), "S": (-0.8, 89.0, 0.0),
    "T": (-0.7, 116.1, 0.0), "W": (-0.9, 227.8, 0.0),  "Y": (-1.3, 193.6, 0.0), "V": (4.2, 140.0, 0.0),
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"BOLTZ-2 VERIFY CHECK FAILED: {msg}")


# =============================================================================
# EXACT 3D STRUCTURAL GEOMETRY KERNELS (KABSCH RMSD, TM-SCORE, ATOMIC DISTANCES)
# =============================================================================
def kabsch_rmsd_and_tmscore(P_np, Q_np) -> Tuple[float, float]:
    """Exact Kabsch optimal superposition RMSD (A) and Zhang-Skolnick TM-score between (N, 3) C-alpha sets."""
    import numpy as np

    P = np.asarray(P_np, dtype=np.float64)
    Q = np.asarray(Q_np, dtype=np.float64)
    _require(P.shape == Q.shape and P.ndim == 2 and P.shape[1] == 3, f"Shape mismatch: {P.shape} vs {Q.shape}")
    N = P.shape[0]
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D_sign = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D_sign @ U.T
    P_aln = Pc @ R.T
    diff_sq = np.sum((P_aln - Qc) ** 2, axis=1)
    rmsd = float(math.sqrt(float(np.mean(diff_sq))))
    d0 = 1.24 * ((max(16, N) - 15.0) ** (1.0 / 3.0)) - 1.8
    d0 = max(0.5, d0)
    tm = float(np.mean(1.0 / (1.0 + diff_sq / (d0 * d0))))
    return round(rmsd, 3), round(tm, 4)


def parse_all_atoms_from_cif(cif_text: str) -> Tuple[Dict[int, Dict[str, List[float]]], Dict[int, float]]:
    """Parse exact all-atom coordinates `atoms[res_1based][atom_name] = [x,y,z]` & per-residue CA B-factor (pLDDT)."""
    lines = cif_text.splitlines()
    atoms: Dict[int, Dict[str, List[float]]] = {}
    ca_plddt: Dict[int, float] = {}
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j = i + 1
            cols = []
            while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                cols.append(lines[j].strip())
                j += 1
            if cols:
                cidx = {c: idx for idx, c in enumerate(cols)}
                c_grp = cidx["_atom_site.group_PDB"]
                c_atm = cidx["_atom_site.label_atom_id"]
                c_seq = cidx.get("_atom_site.label_seq_id", cidx.get("_atom_site.auth_seq_id"))
                c_x = cidx["_atom_site.Cartn_x"]
                c_y = cidx["_atom_site.Cartn_y"]
                c_z = cidx["_atom_site.Cartn_z"]
                c_b = cidx.get("_atom_site.B_iso_or_equiv")
                while j < len(lines):
                    rs = lines[j].strip()
                    if not rs or rs.startswith("#") or rs == "loop_" or rs.startswith("_"):
                        break
                    parts = rs.split()
                    if len(parts) >= len(cols) and parts[c_grp] == "ATOM":
                        try:
                            r_id = int(parts[c_seq])
                        except ValueError:
                            j += 1
                            continue
                        aname = parts[c_atm].strip('"').strip("'")
                        xyz = [float(parts[c_x]), float(parts[c_y]), float(parts[c_z])]
                        atoms.setdefault(r_id, {})[aname] = xyz
                        if aname == "CA" and c_b is not None:
                            ca_plddt[r_id] = float(parts[c_b])
                    j += 1
                i = j
                continue
        i += 1
    return atoms, ca_plddt


def min_atom_pair_distance(
    atoms: Dict[int, Dict[str, List[float]]],
    res1_1b: int,
    names1: List[str],
    res2_1b: int,
    names2: List[str],
) -> Tuple[Optional[float], str]:
    """Return exact minimum Euclidean distance (A) across specified side-chain heavy atoms."""
    a1 = atoms.get(res1_1b, {})
    a2 = atoms.get(res2_1b, {})
    best_d = None
    best_pair = "NONE"
    for n1 in names1:
        if n1 not in a1:
            continue
        p1 = a1[n1]
        for n2 in names2:
            if n2 not in a2:
                continue
            p2 = a2[n2]
            d = math.sqrt(sum((p1[k] - p2[k]) ** 2 for k in range(3)))
            if best_d is None or d < best_d:
                best_d = d
                best_pair = f"{n1}-{n2}"
    return (round(best_d, 3) if best_d is not None else None), best_pair


def build_boltz2_yaml(seq_str: str) -> str:
    return f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {seq_str}\n"


def _apply_mutations(seq_full: str, muts: List[Tuple[int, str, str]]) -> str:
    """Apply list of (1-based full PKP2 pos, expected_wt, new_aa) safely."""
    chars = list(seq_full)
    for pos_1b, exp_wt, new_aa in muts:
        _require(chars[pos_1b - 1] == exp_wt, f"WT mismatch at {pos_1b}: expected {exp_wt}, got {chars[pos_1b - 1]}")
        chars[pos_1b - 1] = new_aa
    return "".join(chars)


# =============================================================================
# REMOTE MODAL A100-40GB ENGINE: ESM-2 3B SAVANT SYNTHESIS -> BOLTZ-2 3D FOLDING
# =============================================================================
def _remote_run_boltz2_verify() -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    t0 = time.perf_counter()
    _require(torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[PHASE 2 BOLTZ-2 3D ORACLE] Hardware: {gpu_name}", flush=True)

    pkp2 = json.loads(Path("/root/pkp2_ground_truth.json").read_text(encoding="utf-8"))
    seq_full = pkp2["sequence"]
    L_full = len(seq_full)
    coords_af = np.array(pkp2["ca_coords_angstrom"], dtype=np.float64)
    plddt_af = np.array(pkp2["plddt"], dtype=np.float64)
    struct_idx = np.array(pkp2["structured_indices_0based"], dtype=np.int64)

    arm_s0 = ARM_START_1BASED - 1
    arm_e0 = ARM_END_1BASED
    coords_af_arm = coords_af[arm_s0:arm_e0]  # (520, 3) AlphaFold ground-truth 3D reference!

    # Compute surface exposure (CN_10A <= 13) strictly inside the 520-aa ARM core!
    D_full = np.sqrt(np.maximum(0.0, np.sum((coords_af[:, None, :] - coords_af[None, :, :]) ** 2, axis=-1)))
    cn10 = np.sum((D_full > 0.1) & (D_full <= 10.0), axis=1)
    # Held-out odd-indexed surface sites strictly inside ARM 341..860!
    ho_arm_surf = [int(i) for i in struct_idx if (arm_s0 <= i < arm_e0) and cn10[i] <= 13 and (i % 2 == 1)]
    ho_arm_surf = ho_arm_surf[:28]
    _require(len(ho_arm_surf) >= 20, f"Too few held-out ARM surface sites: {len(ho_arm_surf)}")

    # -------------------------------------------------------------------------
    # STEP 1: SYNTHESIZE EXACT 3B JUBILEE-SAVANT SURFACE CHORD SEQUENCES (DelSHA == 0!)
    # -------------------------------------------------------------------------
    print(f"[STEP 1/3] Synthesizing 3B Jubilee-Savant ARM-core sequences ({len(ho_arm_surf)} held-out surface sites)...", flush=True)
    tok = AutoTokenizer.from_pretrained(ESM_MODEL)
    try:
        esm = AutoModelForMaskedLM.from_pretrained(ESM_MODEL, dtype=torch.bfloat16).to("cuda")
    except TypeError:
        esm = AutoModelForMaskedLM.from_pretrained(ESM_MODEL, torch_dtype=torch.bfloat16).to("cuda")
    esm.eval()

    n_layers = int(esm.config.num_hidden_layers)
    mask_tid = int(tok.mask_token_id)
    aa20_ids = [int(tok.convert_tokens_to_ids(a)) for a in AA20]
    wt_ids = tok(seq_full, return_tensors="pt")["input_ids"][0]

    steer_band = [24, 29, 34]
    with torch.inference_mode():
        out_wt = esm(input_ids=wt_ids.unsqueeze(0).to("cuda"), output_hidden_states=True)
        H_wt = {l: out_wt.hidden_states[l + 1][0, 1 : L_full + 1, :].to(torch.float32).cpu().numpy() for l in steer_band}
        del out_wt

    # Fit orthogonal Whitened Null-Space dials STRICTLY on even-indexed Train residues!
    tr_all = np.arange(0, L_full, 2)
    tr_s = struct_idx[0::2]
    ord_tr = np.array([i for i in range(0, L_full, 2) if plddt_af[i] >= 70.0 or plddt_af[i] < 50.0], dtype=np.int64)
    y_hyd_tr = np.array([AA_PROPS[seq_full[i]][0] for i in tr_all], dtype=np.float64)
    y_chg_tr = np.array([AA_PROPS[seq_full[i]][2] for i in tr_all], dtype=np.float64)
    y_ord_tr = (plddt_af[ord_tr] >= 70.0).astype(np.float64)

    def _ridge_dir(X, y):
        Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
        yc = y.astype(np.float64) - y.mean()
        K = Xc @ Xc.T
        lam = 0.10 * (float(np.trace(K)) / max(1, Xc.shape[0]) + 1e-12)
        w = Xc.T @ np.linalg.solve(K + lam * np.eye(Xc.shape[0]), yc)
        return w / (np.linalg.norm(w) + 1e-12)

    def _ortho(v, cols):
        u = v.copy()
        Q, _ = np.linalg.qr(cols, mode="reduced")
        u = u - Q @ (Q.T @ u)
        return u / (np.linalg.norm(u) + 1e-12)

    u_hyd, u_chg, u_ord = {}, {}, {}
    for l in steer_band:
        Xc = H_wt[l][tr_s].astype(np.float64) - H_wt[l][tr_s].mean(axis=0, keepdims=True)
        Yc = coords_af[tr_s] - coords_af[tr_s].mean(axis=0, keepdims=True)
        K = Xc @ Xc.T
        lam = 0.05 * (float(np.trace(K)) / max(1, Xc.shape[0]) + 1e-12)
        W3 = Xc.T @ np.linalg.solve(K + lam * np.eye(Xc.shape[0]), Yc)
        Qg, _ = np.linalg.qr(W3, mode="reduced")
        uh0 = _ridge_dir(H_wt[l][tr_all], y_hyd_tr)
        uc0 = _ridge_dir(H_wt[l][tr_all], y_chg_tr)
        uo0 = _ridge_dir(H_wt[l][ord_tr], y_ord_tr)
        uh = _ortho(uh0, np.column_stack([Qg, uc0]))
        uc = _ortho(uc0, np.column_stack([Qg, uh]))
        uo = _ortho(uo0, np.column_stack([Qg, uh, uc]))
        rms_l = float(np.mean(np.linalg.norm(H_wt[l][tr_s], axis=1)))
        u_hyd[l] = uh * (0.18 * rms_l)
        u_chg[l] = uc * (0.18 * rms_l)
        u_ord[l] = uo * (0.18 * rms_l)

    @torch.inference_mode()
    def synthesize_chord_seq(vec_by_l: Dict[int, np.ndarray]) -> Tuple[str, List[str]]:
        chars = list(seq_full)
        mut_list = []
        for s0 in range(0, len(ho_arm_surf), 8):
            sub = ho_arm_surf[s0 : s0 + 8]
            tps = [s + 1 for s in sub]
            b_ids = torch.stack([wt_ids.clone() for _ in range(len(sub))], dim=0).to("cuda")
            for bi, tp in enumerate(tps):
                b_ids[bi, tp] = mask_tid
            hooks = []
            for li, vnp in vec_by_l.items():
                vt = torch.tensor(vnp, dtype=torch.bfloat16, device="cuda")

                def _mk(v_t, tp_l):
                    def _hk(_m, _i, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        hn = hs.clone()
                        for bi, tpi in enumerate(tp_l):
                            hn[bi, tpi, :] = hn[bi, tpi, :] + v_t
                        return (hn,) + out[1:] if isinstance(out, tuple) else hn
                    return _hk

                hooks.append(esm.esm.encoder.layer[li].register_forward_hook(_mk(vt, tps)))
            try:
                lg = esm(input_ids=b_ids).logits.to(torch.float32)
                for bi, (s_idx, tp) in enumerate(zip(sub, tps)):
                    best_aa = AA20[int(torch.argmax(lg[bi, tp, aa20_ids]).item())]
                    if best_aa != seq_full[s_idx]:
                        mut_list.append(f"{seq_full[s_idx]}{s_idx+1}{best_aa}")
                    chars[s_idx] = best_aa
                del lg
            finally:
                for hk in hooks:
                    hk.remove()
                del b_ids
        return "".join(chars), mut_list

    seq_sol_full, muts_sol = synthesize_chord_seq({l: -1.3 * u_hyd[l] for l in steer_band})
    seq_acd_full, muts_acd = synthesize_chord_seq({l: -1.3 * u_chg[l] for l in steer_band})
    seq_pol_full, muts_pol = synthesize_chord_seq({l: -1.1 * u_hyd[l] + 0.9 * u_ord[l] for l in steer_band})

    # Unload ESM-2 3B cleanly before launching Boltz-2!
    del esm, tok, H_wt
    gc.collect()
    torch.cuda.empty_cache()

    # Build ALL 9 520-aa ARM-core (res 341..860) constructs for Independent Boltz-2 3D Atomic Verification!
    constructs_full = {
        "01_WT_PKP2_ARM": (seq_full, []),
        "02_SAVANT_SUPER_SOLUBLE": (seq_sol_full, muts_sol),
        "03_SAVANT_ACIDIC": (seq_acd_full, muts_acd),
        "04_SAVANT_POLYPHONIC": (seq_pol_full, muts_pol),
        "05_ARVC_H733D": (_apply_mutations(seq_full, [(733, "H", "D")]), ["H733D"]),
        "06_RESCUE_H733D_A691R": (_apply_mutations(seq_full, [(733, "H", "D"), (691, "A", "R")]), ["H733D", "A691R"]),
        "07_RESCUE_H733D_A691T": (_apply_mutations(seq_full, [(733, "H", "D"), (691, "A", "T")]), ["H733D", "A691T"]),
        "08_ARVC_C796R": (_apply_mutations(seq_full, [(796, "C", "R")]), ["C796R"]),
        "09_RESCUE_C796R_A836E": (_apply_mutations(seq_full, [(796, "C", "R"), (836, "A", "E")]), ["C796R", "A836E"]),
    }

    in_dir = Path("/tmp/boltz_in")
    out_dir = Path("/tmp/boltz_out")
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_meta = {}
    for name, (s_f, mlist) in constructs_full.items():
        s_arm = s_f[arm_s0:arm_e0]
        _require(len(s_arm) == 520, f"Expected 520 aa ARM core for {name}, got {len(s_arm)}")
        surf_hyd = float(np.mean([AA_PROPS[s_f[i]][0] for i in ho_arm_surf]))
        surf_chg = float(np.mean([AA_PROPS[s_f[i]][2] for i in ho_arm_surf]))
        net_chg = float(sum(AA_PROPS[ch][2] for ch in s_arm))
        seq_meta[name] = {
            "length_aa": len(s_arm),
            "n_mutations_vs_wt": len(mlist),
            "mutations": mlist,
            "target_surface_hydropathy": round(surf_hyd, 3),
            "target_surface_charge": round(surf_chg, 3),
            "arm_total_net_charge": round(net_chg, 1),
            "sequence_arm_341_860": s_arm,
        }
        (in_dir / f"{name}.yaml").write_text(build_boltz2_yaml(s_arm), encoding="utf-8")
        print(
            f"  [PREPARED {name:24s}] muts={len(mlist):2d} | surf_hydro={surf_hyd:+.2f} | surf_chg={surf_chg:+.2f} | net_chg={net_chg:+.1f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # STEP 2: RUN INDEPENDENT MIT OPEN-SOURCE BOLTZ-2 (ALPHAFOLD-3-CLASS 3D DIFFUSION!)
    # -------------------------------------------------------------------------
    print("\n[STEP 2/3] Running Independent Boltz-2 (v2.2.1, MIT License) 3D Atomic Diffusion on ALL 9 Constructs...", flush=True)
    t_b = time.perf_counter()
    boltz_cmd = [
        "boltz", "predict", str(in_dir),
        "--out_dir", str(out_dir),
        "--cache", "/cache/boltz_cache",
        "--model", "boltz2",
        "--use_msa_server",
        "--accelerator", "gpu",
        "--no_kernels",
        "--num_workers", "2",
        "--recycling_steps", "3",
        "--sampling_steps", "100",
        "--diffusion_samples", "1",
        "--override",
    ]
    proc = subprocess.run(boltz_cmd, check=False, text=True)
    _require(proc.returncode == 0, f"Boltz-2 predict exited with code {proc.returncode}")
    print(f"[BOLTZ-2 COMPLETE in {time.perf_counter()-t_b:.1f}s]", flush=True)

    # -------------------------------------------------------------------------
    # STEP 3: EXACT ALL-ATOM 3D VERIFICATION (RMSD, TM-SCORE, pLDDT & SALT BRIDGES!)
    # -------------------------------------------------------------------------
    print("\n================ STEP 3/3: INDEPENDENT BOLTZ-2 3D ATOMIC VERIFICATION ================", flush=True)
    pred_root = out_dir / "boltz_results_boltz_in" / "predictions"

    folded_atoms: Dict[str, Dict[int, Dict[str, List[float]]]] = {}
    folded_ca: Dict[str, Any] = {}
    folded_plddt: Dict[str, Dict[int, float]] = {}
    folded_conf: Dict[str, Dict[str, Any]] = {}
    cif_texts: Dict[str, str] = {}

    for name in constructs_full.keys():
        cdir = pred_root / name
        cifs = sorted(cdir.glob("*_model_0.cif")) if cdir.exists() else []
        if not cifs:
            cifs = sorted(out_dir.rglob(f"{name}_model_0.cif"))
        _require(len(cifs) >= 1, f"Missing Boltz-2 model_0.cif for {name} under {out_dir}")
        ctext = cifs[0].read_text(encoding="utf-8")
        cif_texts[name] = ctext
        atms, pld = parse_all_atoms_from_cif(ctext)
        _require(len(atms) == 520, f"Expected 520 residues in {name} CIF, got {len(atms)}")
        ca_arr = np.array([atms[r]["CA"] for r in range(1, 521)], dtype=np.float64)
        folded_atoms[name] = atms
        folded_ca[name] = ca_arr
        # Normalize B-factor pLDDT strictly to 0..100 scale if Boltz writes 0..1
        if pld and max(pld.values()) <= 1.05:
            pld = {k: v * 100.0 for k, v in pld.items()}
        folded_plddt[name] = pld
        confs = sorted(cdir.glob("confidence_*_model_0.json")) if cdir.exists() else []
        if not confs:
            confs = sorted(out_dir.rglob(f"confidence_{name}_model_0.json"))
        folded_conf[name] = json.loads(confs[0].read_text(encoding="utf-8")) if confs else {}

    ca_wt_boltz = folded_ca["01_WT_PKP2_ARM"]
    # Structured core mask inside 341..860 (where AlphaFold pLDDT >= 70 -> excludes flexible internal loops!)
    af_arm_struct_mask = plddt_af[arm_s0:arm_e0] >= 70.0

    # Local 1-based positions inside 341..860 construct:
    # full 691 -> local 351 | full 733 -> local 393 | full 796 -> local 456 | full 836 -> local 496
    p691, p733, p796, p836 = 691 - ARM_START_1BASED + 1, 733 - ARM_START_1BASED + 1, 796 - ARM_START_1BASED + 1, 836 - ARM_START_1BASED + 1

    ver_table = {}
    for name in constructs_full.keys():
        ca_cur = folded_ca[name]
        rmsd_wt_all, tm_wt_all = kabsch_rmsd_and_tmscore(ca_cur, ca_wt_boltz)
        rmsd_wt_core, tm_wt_core = kabsch_rmsd_and_tmscore(ca_cur[af_arm_struct_mask], ca_wt_boltz[af_arm_struct_mask])
        rmsd_af_core, tm_af_core = kabsch_rmsd_and_tmscore(ca_cur[af_arm_struct_mask], coords_af_arm[af_arm_struct_mask])

        pld_vals = [folded_plddt[name].get(r, 0.0) for r in range(1, 521)]
        # Normalize pLDDT scale cleanly (Boltz-2 writes 0..100 in B-factor or 0..1 in json)
        mean_plddt = float(np.mean(pld_vals))
        loc_733 = float(np.mean([folded_plddt[name].get(r, 0.0) for r in range(p733 - 5, p733 + 6)]))
        loc_796 = float(np.mean([folded_plddt[name].get(r, 0.0) for r in range(p796 - 5, p796 + 6)]))
        ptm = round(float(folded_conf[name].get("ptm", 0.0)), 4)
        cplddt = round(float(folded_conf[name].get("complex_plddt", 0.0)), 4)

        row = {
            **seq_meta[name],
            "boltz2_ptm": ptm,
            "boltz2_complex_plddt": cplddt,
            "boltz2_mean_ca_plddt": round(mean_plddt, 2),
            "local_plddt_H733_pm5": round(loc_733, 2),
            "local_plddt_C796_pm5": round(loc_796, 2),
            "rmsd_vs_boltz_wt_all520_A": rmsd_wt_all,
            "tm_vs_boltz_wt_all520": tm_wt_all,
            "rmsd_vs_boltz_wt_core_A": rmsd_wt_core,
            "tm_vs_boltz_wt_core": tm_wt_core,
            "rmsd_vs_alphafold_core_A": rmsd_af_core,
            "tm_vs_alphafold_core": tm_af_core,
        }
        ver_table[name] = row
        print(
            f"  [{name:24s}] pTM={ptm:.3f} pLDDT={cplddt:.3f} | "
            f"vs WT(core) RMSD={rmsd_wt_core:5.2f}A TM={tm_wt_core:.3f} | "
            f"vs AF(core) RMSD={rmsd_af_core:5.2f}A TM={tm_af_core:.3f} | "
            f"loc733={loc_733:.1f} loc796={loc_796:.1f}",
            flush=True,
        )

    # EXACT ALL-ATOM SALT-BRIDGE & H-BOND DISTANCE MEASUREMENTS IN BOLTZ-2 3D COORDINATES!!
    sb_691_733_r, sb_691_733_r_pair = min_atom_pair_distance(
        folded_atoms["06_RESCUE_H733D_A691R"], p691, ["NE", "NH1", "NH2"], p733, ["OD1", "OD2"]
    )
    ca_691_733_r, _ = min_atom_pair_distance(folded_atoms["06_RESCUE_H733D_A691R"], p691, ["CA"], p733, ["CA"])
    ca_691_733_wt, _ = min_atom_pair_distance(folded_atoms["01_WT_PKP2_ARM"], p691, ["CA"], p733, ["CA"])

    hb_691_733_t, hb_691_733_t_pair = min_atom_pair_distance(
        folded_atoms["07_RESCUE_H733D_A691T"], p691, ["OG1"], p733, ["OD1", "OD2"]
    )
    sb_796_836_e, sb_796_836_e_pair = min_atom_pair_distance(
        folded_atoms["09_RESCUE_C796R_A836E"], p796, ["NE", "NH1", "NH2"], p836, ["OE1", "OE2"]
    )
    ca_796_836_e, _ = min_atom_pair_distance(folded_atoms["09_RESCUE_C796R_A836E"], p796, ["CA"], p836, ["CA"])

    atomic_bridges = {
        "H733D_plus_A691R_salt_bridge": {
            "min_polar_dist_A": sb_691_733_r, "atom_pair": sb_691_733_r_pair,
            "ca_ca_dist_A": ca_691_733_r, "wt_ca_ca_dist_A": ca_691_733_wt,
            "is_physical_salt_bridge_lt4A": bool(sb_691_733_r is not None and sb_691_733_r < 4.0),
        },
        "H733D_plus_A691T_hbond": {
            "min_polar_dist_A": hb_691_733_t, "atom_pair": hb_691_733_t_pair,
            "is_physical_hbond_lt3_6A": bool(hb_691_733_t is not None and hb_691_733_t < 3.6),
        },
        "C796R_plus_A836E_salt_bridge": {
            "min_polar_dist_A": sb_796_836_e, "atom_pair": sb_796_836_e_pair,
            "ca_ca_dist_A": ca_796_836_e,
            "is_physical_salt_bridge_lt4A": bool(sb_796_836_e is not None and sb_796_836_e < 4.0),
        },
    }
    print("\n================ ALL-ATOM 3D RESCUE INTERACTION MEASUREMENTS (BOLTZ-2!) ================", flush=True)
    print(f"  [06_RESCUE_H733D_A691R] Arg691 <-> Asp733 min polar dist = {sb_691_733_r} A ({sb_691_733_r_pair}) | CA-CA={ca_691_733_r}A (WT={ca_691_733_wt}A) | SALT BRIDGE (<4A): {atomic_bridges['H733D_plus_A691R_salt_bridge']['is_physical_salt_bridge_lt4A']}", flush=True)
    print(f"  [07_RESCUE_H733D_A691T] Thr691 <-> Asp733 min polar dist = {hb_691_733_t} A ({hb_691_733_t_pair}) | H-BOND (<3.6A): {atomic_bridges['H733D_plus_A691T_hbond']['is_physical_hbond_lt3_6A']}", flush=True)
    print(f"  [09_RESCUE_C796R_A836E] Arg796 <-> Glu836 min polar dist = {sb_796_836_e} A ({sb_796_836_e_pair}) | CA-CA={ca_796_836_e}A | SALT BRIDGE (<4A): {atomic_bridges['C796R_plus_A836E_salt_bridge']['is_physical_salt_bridge_lt4A']}", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n[PHASE 2 BOLTZ-2 3D VERIFICATION COMPLETE in {elapsed}s]", flush=True)
    return {
        "engine": "Phase 2 — Independent Boltz-2 (v2.2.1, MIT License) 3D Atomic Verification of Jubilee Savant Bio PKP2 Constructs",
        "folding_engine": "Boltz-2 (v2.2.1, MIT License, --use_msa_server)",
        "design_engine": "Jubilee Savant Bio (ESM-2 3B + 650M, DelSHA == 0)",
        "gpu": gpu_name,
        "elapsed_seconds": elapsed,
        "arm_range_1based": [ARM_START_1BASED, ARM_END_1BASED],
        "constructs": ver_table,
        "atomic_rescue_bridges": atomic_bridges,
        "folded_cifs": cif_texts,
    }


def _run_local_preflight() -> int:
    """$0.00 local preflight validating PKP2 ARM slice, Kabsch RMSD/TM-score math, mmCIF parser & atomic distances."""
    import numpy as np

    _require(PKP2_JSON_LOCAL.exists(), f"Missing {PKP2_JSON_LOCAL}")
    pkp2 = json.loads(PKP2_JSON_LOCAL.read_text(encoding="utf-8"))
    seq = pkp2["sequence"]
    _require(len(seq[ARM_START_1BASED - 1 : ARM_END_1BASED]) == 520, "ARM slice length != 520")
    # Verify exact WT residues at our ARVC + rescue sites!
    _ = _apply_mutations(seq, [(733, "H", "D"), (691, "A", "R")])
    _ = _apply_mutations(seq, [(796, "C", "R"), (836, "A", "E")])

    # Verify Kabsch RMSD == 0.0 & TM == 1.0 under arbitrary rigid 3D rotation + translation!
    coords = np.array(pkp2["ca_coords_angstrom"], dtype=np.float64)[ARM_START_1BASED - 1 : ARM_END_1BASED]
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    coords_rot = coords @ Q.T + np.array([15.0, -22.0, 9.5])
    rmsd0, tm0 = kabsch_rmsd_and_tmscore(coords_rot, coords)
    _require(rmsd0 < 1e-3 and tm0 > 0.9999, f"Kabsch invariance failed: rmsd={rmsd0}, tm={tm0}")

    # Verify all-atom parser on real AF-Q99959-F1.cif!
    p_cif = OUT_DIR_LOCAL / "AF-Q99959-F1.cif"
    _require(p_cif.exists(), f"Missing {p_cif}")
    atms, plds = parse_all_atoms_from_cif(p_cif.read_text(encoding="utf-8"))
    _require(len(atms) == 881, f"Expected 881 residues from AF-Q99959-F1.cif, got {len(atms)}")
    d691_733, _ = min_atom_pair_distance(atms, 691, ["CA"], 733, ["CA"])
    d796_836, _ = min_atom_pair_distance(atms, 796, ["CA"], 836, ["CA"])

    print(json.dumps({
        "preflight": "PHASE2_BOLTZ2_VERIFY_PASS",
        "arm_length_aa": 520,
        "kabsch_rigid_rmsd": rmsd0,
        "kabsch_rigid_tm": tm0,
        "af_wt_CA_691_733_A": d691_733,
        "af_wt_CA_796_836_A": d796_836,
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 — Independent Boltz-2 3D Atomic Verification of Jubilee Savant PKP2")
    parser.add_argument("--gpu", default="A100-40GB")
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--out-dir", default=str(OUT_DIR_LOCAL))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)

    if args.preflight:
        return _run_local_preflight()

    _require(PKP2_JSON_LOCAL.exists(), f"Missing {PKP2_JSON_LOCAL}")
    import modal  # type: ignore[import-not-found]

    app = modal.App("jubilee-savant-bio-phase2-boltz2-pkp2")
    vol = modal.Volume.from_name(args.volume, create_if_missing=True)
    # Clean Python 3.11 image matching Boltz-2 v2.2.1 exact constraints (python<3.13, numpy<2.0, torch>=2.2)!
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "build-essential", "libxrender1", "libxext6", "wget")
        .pip_install(
            "torch==2.6.0",
            "numpy==1.26.4",
            "boltz==2.2.1",
            "transformers>=4.48.0",
            "safetensors>=0.4.5",
            "huggingface_hub>=0.28.0",
            "accelerate>=1.0.0",
        )
        .env({
            "PYTHONPATH": "/root",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": "/cache/hf_home",
            "BOLTZ_CACHE": "/cache/boltz_cache",
        })
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_boltz2_verify_pkp2_modal.py")
        .add_local_file(str(PKP2_JSON_LOCAL.resolve()), remote_path="/root/pkp2_ground_truth.json")
    )

    remote_fn = app.function(gpu=args.gpu, image=image, volumes={"/cache": vol}, timeout=2400)(_remote_run_boltz2_verify)

    print(f"[LAUNCHER] Dispatching Phase 2 Boltz-2 (MIT) 3D Atomic Verification (9 PKP2 Constructs) to Modal {args.gpu}...", flush=True)
    with modal.enable_output():
        with app.run():
            res = remote_fn.remote()

    out_dir = Path(args.out_dir)
    cif_dir = out_dir / "boltz2_folded_cifs"
    cif_dir.mkdir(parents=True, exist_ok=True)
    cifs = res.pop("folded_cifs", {})
    for cname, ctext in cifs.items():
        (cif_dir / f"{cname}_boltz2.cif").write_text(ctext, encoding="utf-8")

    p_out = out_dir / "phase2_boltz2_pkp2_3d_verification_results.json"
    p_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ PHASE 2 BOLTZ-2 3D VERIFICATION SAVED ================")
    print(f"Summary JSON : {p_out}")
    print(f"9 All-Atom 3D mmCIFs saved in: {cif_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
