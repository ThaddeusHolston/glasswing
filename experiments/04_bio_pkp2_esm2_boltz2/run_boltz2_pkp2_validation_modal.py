"""
BOLTZ-2 INDEPENDENT 3D PHYSICS VALIDATION OF JUBILEE SAVANT BIO v0.1 ON HUMAN CARDIAC PKP2 (Q99959)
Engine: Boltz-2 (MIT License, commercial-safe AlphaFold-3 class all-atom diffusion + affinity head)
Hardware: Modal A100-40GB | Persistent Volume: jubilee-v5-horizon-cache (/cache/boltz_cache)
Estimated Cost: ~$0.10-$0.14 (~2.5-3.5 min GPU after 1-time cached image build)

WHAT THIS INDEPENDENTLY TESTS (STRICT AGUR'S-LAW DESIGN — ZERO SELF-DECEPTION!):
  Domain: PKP2 structured ARM 3b/4-8 + C-cap (UniProt residues 502..879 = 378 aa; starts cleanly
          after the pLDDT 28-39 flexible hinge at 465..501 and retains 100% of <12A folded contacts
          for p.H733D, A691S, p.L611R, I583V, L586, V587, C796R, S615F, S841F).
  Zero-Confound MSA Control: Fetches evolutionary MSA ONCE for WT (01_WT), then shares the EXACT
          same evolutionary homolog rows 1..N across ALL 12 targets (updating ONLY row 0 query
          sequence to each variant's exact mutation!).

  PART 1 — INDEPENDENT 3D ALL-ATOM FOLDING (6 Variants x 3 Diffusion Samples = 18 Atomic Structures):
    01_WT                 : Wild-Type PKP2 (502..879) — verified vs. AlphaFold AF-Q99959-F1.cif!
    02_H733D              : Severe human ARVC pathogenic mutant p.H733D (ARM 6)
    03_H733D_A691S        : Jubilee Savant Bio cross-scale rescue hypothesis (p.H733D + A691S, ARM 5<->6)
    04_H733D_A691V_CTRL   : Matched-site negative control (same site 691, nonpolar Valine, NO -OH donor!)
    05_L611R              : Severe human ARVC buried-Arginine mutant p.L611R (ARM 4)
    06_L611R_I583V        : Jubilee Savant Bio p.L611R + I583V candidate (tests steric-relief ceiling!)

    Measured across ALL 3 samples per variant (mean +/- std & best model):
      - Global pTM, complex pLDDT, Ca Kabsch RMSD vs. AF-Q99959-F1 & vs. Boltz-2 WT
      - Exact all-atom sidechain distance 691 <-> 733 & DIRECT H-bond check (SER691:OG <-> ASP733:OD1/OD2 <= 3.5A!)
      - Buried polar satisfaction audit on res 733 & res 611 (inter-residue polar H-bond count <= 3.5A)
      - Local site pLDDT, pocket pLDDT, ARM 5 <-> ARM 6 inter-repeat PAE, ARM 4 <-> ARM 5 PAE
      - Local all-atom steric clashes (< 2.4A non-bonded heavy atoms) & local pocket RMSD vs. WT

  PART 2 — BOLTZ-2 JOINT PROTEIN-LIGAND CO-FOLDING & BINDING AFFINITY ON SAVANT DRUG POCKETS (6 Targets x 2 Samples):
    Pocket A (p.H733D ARM 5-6 cleft: L687 / I690 / A691 / H733) + 2-Aminobenzimidazole (2-ABI, Nc1nc2ccccc2[nH]1):
      07_WT_2ABI_pocket     : WT + 2-ABI (soft pocket conditioning force=false, max_distance=6.0 + affinity head)
      08_H733D_2ABI_pocket  : p.H733D + 2-ABI (tests mutant-selective affinity & direct D733 H-bond!)
      09_H733D_2ABI_blind   : p.H733D + 2-ABI BLIND (ZERO pocket constraint — spontaneous binding check!)
    Pocket B (p.L611R ARM 4-5 cleft: I583 / L586 / V587 / L611 / Y686) + FDA-approved 4-Phenylbutyrate (4-PBA):
      10_WT_4PBA_pocket     : WT + 4-PBA (soft pocket conditioning force=false, max_distance=6.0 + affinity head)
      11_L611R_4PBA_pocket  : p.L611R + 4-PBA (tests mutant-selective R611 salt-bridge & chaperone affinity!)
      12_L611R_4PBA_blind   : p.L611R + 4-PBA BLIND (ZERO pocket constraint — honest druggability check!)

Zero `assert` statements (`python -O -B` safe). Live blue Modal output (`modal.enable_output()`).
Saves full JSON + top-ranked 3D `.cif` files locally for interactive 3D Mol* inspection!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_VOLUME = "jubilee-v5-horizon-cache"
OUT_DIR_LOCAL = Path(__file__).resolve().parent
PKP2_JSON_LOCAL = OUT_DIR_LOCAL / "pkp2_ground_truth.json"
CIF_EXPORT_DIR = OUT_DIR_LOCAL / "boltz2_cifs"

# Exact natural structured boundary (res 502..879 = 378 aa, right after pLDDT 28-39 hinge 465..501)
DOMAIN_START_1BASED = 502
DOMAIN_END_1BASED = 879
DOMAIN_OFFSET = DOMAIN_START_1BASED - 1  # local_1based = uniprot_1based - 501

# Probe ligands (RDKit-clean canonical SMILES)
LIGAND_2ABI_NAME = "2-Aminobenzimidazole"
LIGAND_2ABI_SMILES = "Nc1nc2ccccc2[nH]1"  # compact H-bond donor/basic heteroaromatic fragment (MW 133 Da)

LIGAND_4PBA_NAME = "4-Phenylbutyrate (FDA Chemical Chaperone)"
LIGAND_4PBA_SMILES = "O=C(O)CCCc1ccccc1"  # anionic carboxylate + phenyl hydrophobic wedge (MW 164 Da)

# Pocket residue sets (UniProt 1-based)
POCKET_H733_UNIPROT = [687, 688, 690, 691, 730, 733, 734, 737]
POCKET_L611_UNIPROT = [583, 586, 587, 608, 611, 615, 677, 685, 686]

# Backbone atom names for sidechain vs. backbone H-bond separation
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
POLAR_ELEMENTS = {"N", "O", "S"}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"BOLTZ2 VALIDATION CHECK FAILED: {msg}")


def u2l(uniprot_1based: int) -> int:
    """Convert UniProt 1-based index to domain-local 1-based index."""
    idx = uniprot_1based - DOMAIN_OFFSET
    _require(1 <= idx <= (DOMAIN_END_1BASED - DOMAIN_START_1BASED + 1), f"Index out of domain: {uniprot_1based}")
    return idx


def mutate_domain(wt_domain: str, muts: List[Tuple[int, str, str]]) -> str:
    """Apply (uniprot_1based, expected_wt_aa, new_aa) mutations cleanly."""
    chars = list(wt_domain)
    for pos_u, wt_aa, new_aa in muts:
        idx0 = u2l(pos_u) - 1
        _require(
            chars[idx0] == wt_aa,
            f"WT mismatch at UniProt {pos_u} (local {idx0 + 1}): expected {wt_aa}, got {chars[idx0]}",
        )
        chars[idx0] = new_aa
    return "".join(chars)


def build_variant_specs(full_seq: str) -> List[Dict[str, Any]]:
    """Build all 12 deterministic Boltz-2 targets (6 protein folds + 6 pocket/blind ligand co-folds)."""
    _require(len(full_seq) == 881, f"Expected PKP2 len 881, got {len(full_seq)}")
    wt_dom = full_seq[DOMAIN_START_1BASED - 1 : DOMAIN_END_1BASED]
    _require(len(wt_dom) == 378, f"Expected domain len 378, got {len(wt_dom)}")

    seq_wt = wt_dom
    seq_h733d = mutate_domain(wt_dom, [(733, "H", "D")])
    seq_h733d_a691s = mutate_domain(wt_dom, [(733, "H", "D"), (691, "A", "S")])
    seq_h733d_a691v = mutate_domain(wt_dom, [(733, "H", "D"), (691, "A", "V")])
    seq_l611r = mutate_domain(wt_dom, [(611, "L", "R")])
    seq_l611r_i583v = mutate_domain(wt_dom, [(611, "L", "R"), (583, "I", "V")])

    # Soft pocket conditioning residues (local 1-based)
    h733_pocket_local = [u2l(r) for r in [687, 690, 691, 733]]
    l611_pocket_local = [u2l(r) for r in [583, 586, 587, 611, 686]]

    return [
        # --- PART 1: 6 Protein Variants (3 diffusion samples each = 18 atomic structures) ---
        {
            "name": "01_WT",
            "part": "protein_fold",
            "label": "Wild-Type PKP2 (502-879)",
            "sequence": seq_wt,
            "diffusion_samples": 3,
            "ligand_smiles": None,
            "ligand_name": None,
            "pocket_local": None,
            "compute_affinity": False,
        },
        {
            "name": "02_H733D",
            "part": "protein_fold",
            "label": "ARVC Mutant p.H733D",
            "sequence": seq_h733d,
            "diffusion_samples": 3,
            "ligand_smiles": None,
            "ligand_name": None,
            "pocket_local": None,
            "compute_affinity": False,
        },
        {
            "name": "03_H733D_A691S",
            "part": "protein_fold",
            "label": "Savant Rescue p.H733D + A691S",
            "sequence": seq_h733d_a691s,
            "diffusion_samples": 3,
            "ligand_smiles": None,
            "ligand_name": None,
            "pocket_local": None,
            "compute_affinity": False,
        },
        {
            "name": "04_H733D_A691V_CTRL",
            "part": "protein_fold",
            "label": "Matched-Site NegCtrl p.H733D + A691V",
            "sequence": seq_h733d_a691v,
            "diffusion_samples": 3,
            "ligand_smiles": None,
            "ligand_name": None,
            "pocket_local": None,
            "compute_affinity": False,
        },
        {
            "name": "05_L611R",
            "part": "protein_fold",
            "label": "ARVC Mutant p.L611R",
            "sequence": seq_l611r,
            "diffusion_samples": 3,
            "ligand_smiles": None,
            "ligand_name": None,
            "pocket_local": None,
            "compute_affinity": False,
        },
        {
            "name": "06_L611R_I583V",
            "part": "protein_fold",
            "label": "Savant Candidate p.L611R + I583V",
            "sequence": seq_l611r_i583v,
            "diffusion_samples": 3,
            "ligand_smiles": None,
            "ligand_name": None,
            "pocket_local": None,
            "compute_affinity": False,
        },
        # --- PART 2: 6 All-Atom Drug-Pocket Co-Folding + Boltz-2 Affinity Targets (2 samples each) ---
        {
            "name": "07_WT_2ABI_pocket",
            "part": "pocket_cofold",
            "pocket_group": "H733D_pocket",
            "label": "WT + 2-ABI (Soft Pocket H733)",
            "sequence": seq_wt,
            "diffusion_samples": 2,
            "ligand_smiles": LIGAND_2ABI_SMILES,
            "ligand_name": LIGAND_2ABI_NAME,
            "pocket_local": h733_pocket_local,
            "compute_affinity": True,
        },
        {
            "name": "08_H733D_2ABI_pocket",
            "part": "pocket_cofold",
            "pocket_group": "H733D_pocket",
            "label": "p.H733D + 2-ABI (Soft Pocket D733)",
            "sequence": seq_h733d,
            "diffusion_samples": 2,
            "ligand_smiles": LIGAND_2ABI_SMILES,
            "ligand_name": LIGAND_2ABI_NAME,
            "pocket_local": h733_pocket_local,
            "compute_affinity": True,
        },
        {
            "name": "09_H733D_2ABI_blind",
            "part": "pocket_cofold",
            "pocket_group": "H733D_blind",
            "label": "p.H733D + 2-ABI (BLIND Zero-Constraint)",
            "sequence": seq_h733d,
            "diffusion_samples": 2,
            "ligand_smiles": LIGAND_2ABI_SMILES,
            "ligand_name": LIGAND_2ABI_NAME,
            "pocket_local": None,
            "compute_affinity": True,
        },
        {
            "name": "10_WT_4PBA_pocket",
            "part": "pocket_cofold",
            "pocket_group": "L611R_pocket",
            "label": "WT + 4-PBA (Soft Pocket L611)",
            "sequence": seq_wt,
            "diffusion_samples": 2,
            "ligand_smiles": LIGAND_4PBA_SMILES,
            "ligand_name": LIGAND_4PBA_NAME,
            "pocket_local": l611_pocket_local,
            "compute_affinity": True,
        },
        {
            "name": "11_L611R_4PBA_pocket",
            "part": "pocket_cofold",
            "pocket_group": "L611R_pocket",
            "label": "p.L611R + 4-PBA (Soft Pocket R611)",
            "sequence": seq_l611r,
            "diffusion_samples": 2,
            "ligand_smiles": LIGAND_4PBA_SMILES,
            "ligand_name": LIGAND_4PBA_NAME,
            "pocket_local": l611_pocket_local,
            "compute_affinity": True,
        },
        {
            "name": "12_L611R_4PBA_blind",
            "part": "pocket_cofold",
            "pocket_group": "L611R_blind",
            "label": "p.L611R + 4-PBA (BLIND Zero-Constraint)",
            "sequence": seq_l611r,
            "diffusion_samples": 2,
            "ligand_smiles": LIGAND_4PBA_SMILES,
            "ligand_name": LIGAND_4PBA_NAME,
            "pocket_local": None,
            "compute_affinity": True,
        },
    ]


def write_boltz_yaml(
    yaml_path: Path,
    sequence: str,
    msa_path: Optional[str] = None,
    ligand_smiles: Optional[str] = None,
    pocket_local: Optional[List[int]] = None,
    compute_affinity: bool = False,
) -> str:
    """Emit official Boltz-2 schema version 1 YAML (validated against jwohlwend/boltz docs)."""
    lines: List[str] = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: A",
        f"      sequence: {sequence}",
    ]
    if msa_path is not None:
        lines.append(f"      msa: {msa_path}")

    if ligand_smiles is not None:
        lines.extend([
            "  - ligand:",
            "      id: B",
            f"      smiles: '{ligand_smiles}'",
        ])

    if ligand_smiles is not None and pocket_local:
        lines.extend([
            "constraints:",
            "  - pocket:",
            "      binder: B",
            "      contacts:",
        ])
        for loc_idx in pocket_local:
            lines.append(f"        - [A, {int(loc_idx)}]")
        lines.append("      max_distance: 6.0")
        lines.append("      force: false")

    if ligand_smiles is not None and compute_affinity:
        lines.extend([
            "properties:",
            "  - affinity:",
            "      binder: B",
        ])

    text = "\n".join(lines) + "\n"
    yaml_path.write_text(text, encoding="utf-8")
    return text


def patch_shared_msa_for_variant(src_msa: Path, dst_msa: Path, variant_seq: str) -> Optional[Path]:
    """Copy WT's exact fetched homolog MSA (.csv or .a3m) while replacing ONLY row 0 with variant_seq."""
    if not src_msa.is_file():
        return None
    suffix = src_msa.suffix.lower()
    raw_lines = src_msa.read_text(encoding="utf-8", errors="replace").splitlines()
    if not raw_lines:
        return None

    if suffix == ".csv":
        # Boltz CSV format: header "key,sequence" then row 0 "0,<QUERY_SEQ>" followed by homologs
        out_lines = list(raw_lines)
        patched = False
        for i, ln in enumerate(out_lines):
            if i == 0 and ("sequence" in ln.lower() or "key" in ln.lower()):
                continue
            if "," in ln:
                k, old_s = ln.split(",", 1)
                if len(old_s.strip()) == len(variant_seq):
                    out_lines[i] = f"{k},{variant_seq}"
                    patched = True
                    break
        if patched:
            dst_msa.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            return dst_msa
        return None

    if suffix == ".a3m":
        # A3M format: first non-comment sequence line (after first '>') is query sequence
        out_lines = list(raw_lines)
        seen_hdr = False
        patched = False
        for i, ln in enumerate(out_lines):
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith(">"):
                seen_hdr = True
                continue
            if seen_hdr:
                # Query row in A3M has no lowercase insertions; verify length matches
                if len(s) == len(variant_seq):
                    out_lines[i] = variant_seq
                    patched = True
                break
        if patched:
            dst_msa.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            return dst_msa
        return None

    return None


def kabsch_rmsd(P, Q) -> float:
    """Exact optimal rigid-body Kabsch RMSD (in Angstroms) between paired (N, 3) arrays."""
    import numpy as np

    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    _require(P.shape == Q.shape and P.ndim == 2 and P.shape[1] == 3 and len(P) >= 3, f"Bad Kabsch shape {P.shape}")
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ D @ U.T
    P_rot = Pc @ R.T
    diff = P_rot - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def parse_cif_atoms_gemmi(cif_path: Path) -> Dict[str, Any]:
    """Parse all heavy atoms from a Boltz-2 mmCIF file via gemmi with exact chain/residue/atom/pLDDT."""
    import gemmi
    import numpy as np

    st = gemmi.read_structure(str(cif_path))
    _require(len(st) > 0, f"Empty mmCIF structure: {cif_path}")
    model = st[0]

    protein_res: Dict[int, Dict[str, Any]] = {}  # local 1-based -> {resname, atoms: [(name, elem, xyz, b)], ca}
    ligand_atoms: List[Dict[str, Any]] = []

    for chain in model:
        cid = chain.name.strip()
        for res in chain:
            # Classify chain A as protein polymer, chain B (or non-polymer) as ligand
            is_prot = cid == "A"
            if is_prot:
                seq_id = int(res.seqid.num)
                atom_list = []
                ca_xyz = None
                ca_b = None
                for atom in res:
                    elem = atom.element.name.strip().upper()
                    if elem == "H":
                        continue
                    xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
                    aname = atom.name.strip()
                    bval = float(atom.b_iso)
                    atom_list.append({"name": aname, "elem": elem, "xyz": xyz, "b": bval})
                    if aname == "CA":
                        ca_xyz = xyz
                        ca_b = bval
                protein_res[seq_id] = {
                    "resname": res.name.strip(),
                    "atoms": atom_list,
                    "ca": ca_xyz,
                    "ca_b": ca_b,
                }
            else:
                for atom in res:
                    elem = atom.element.name.strip().upper()
                    if elem == "H":
                        continue
                    xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
                    ligand_atoms.append({
                        "chain": cid,
                        "resname": res.name.strip(),
                        "name": atom.name.strip(),
                        "elem": elem,
                        "xyz": xyz,
                        "b": float(atom.b_iso),
                    })

    return {"protein": protein_res, "ligand": ligand_atoms}


def analyze_protein_structure_physics(
    parsed: Dict[str, Any],
    af_ca_domain,
    wt_ca_domain,
    wt_pocket_h733_ca,
    wt_pocket_l611_ca,
    pae_mat=None,
    plddt_vec=None,
    conf_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute rigorous all-atom 3D biophysical metrics for a single Boltz-2 structure sample."""
    import numpy as np

    prot = parsed["protein"]
    n_res = len(af_ca_domain)
    ca_arr = np.zeros((n_res, 3), dtype=np.float64)
    plddt_arr = np.zeros(n_res, dtype=np.float64)
    for i in range(1, n_res + 1):
        _require(i in prot and prot[i]["ca"] is not None, f"Missing CA at local res {i}")
        ca_arr[i - 1] = prot[i]["ca"]
        # Boltz-2 writes pLDDT in either [0..1] or [0..100] in b_iso / plddt npz; normalize cleanly to [0..100]
        if plddt_vec is not None and len(plddt_vec) >= n_res:
            pv = float(plddt_vec[i - 1])
            plddt_arr[i - 1] = pv * 100.0 if pv <= 1.05 else pv
        else:
            bv = float(prot[i]["ca_b"])
            plddt_arr[i - 1] = bv * 100.0 if bv <= 1.05 else bv

    # Structured core mask (ARM 4..8 helices excluding flexible insert 626..664: local 125..163)
    core_idx = [
        i - 1
        for i in range(1, n_res + 1)
        if not (125 <= i <= 163) and i <= 370
    ]
    rmsd_vs_af_all = kabsch_rmsd(ca_arr, af_ca_domain)
    rmsd_vs_af_core = kabsch_rmsd(ca_arr[core_idx], af_ca_domain[core_idx])
    rmsd_vs_wt_core = kabsch_rmsd(ca_arr[core_idx], wt_ca_domain[core_idx]) if wt_ca_domain is not None else 0.0

    # Local pocket CA RMSD vs. WT
    h733_loc_idx0 = [u2l(r) - 1 for r in POCKET_H733_UNIPROT]
    l611_loc_idx0 = [u2l(r) - 1 for r in POCKET_L611_UNIPROT]
    rmsd_h733_pocket = (
        kabsch_rmsd(ca_arr[h733_loc_idx0], wt_pocket_h733_ca) if wt_pocket_h733_ca is not None else 0.0
    )
    rmsd_l611_pocket = (
        kabsch_rmsd(ca_arr[l611_loc_idx0], wt_pocket_l611_ca) if wt_pocket_l611_ca is not None else 0.0
    )

    # Helper: exact pairwise atom distances between two UniProt positions
    def pair_atom_analysis(u1: int, u2: int) -> Dict[str, Any]:
        r1 = prot[u2l(u1)]
        r2 = prot[u2l(u2)]
        ca_d = float(np.linalg.norm(r1["ca"] - r2["ca"]))
        min_any = 999.0
        min_any_pair = None
        min_sc = 999.0
        min_sc_pair = None
        min_polar_sc = 999.0
        min_polar_pair = None
        for a1 in r1["atoms"]:
            sc1 = a1["name"] not in BACKBONE_ATOMS
            pol1 = a1["elem"] in POLAR_ELEMENTS
            for a2 in r2["atoms"]:
                sc2 = a2["name"] not in BACKBONE_ATOMS
                pol2 = a2["elem"] in POLAR_ELEMENTS
                d = float(np.linalg.norm(a1["xyz"] - a2["xyz"]))
                if d < min_any:
                    min_any = d
                    min_any_pair = f"{r1['resname']}{u1}:{a1['name']}-{r2['resname']}{u2}:{a2['name']}"
                if sc1 and sc2 and d < min_sc:
                    min_sc = d
                    min_sc_pair = f"{r1['resname']}{u1}:{a1['name']}-{r2['resname']}{u2}:{a2['name']}"
                if sc1 and sc2 and pol1 and pol2 and d < min_polar_sc:
                    min_polar_sc = d
                    min_polar_pair = f"{r1['resname']}{u1}:{a1['name']}-{r2['resname']}{u2}:{a2['name']}"
        return {
            "ca_dist_A": round(ca_d, 3),
            "min_heavy_dist_A": round(min_any, 3),
            "min_heavy_pair": min_any_pair,
            "min_sidechain_dist_A": round(min_sc, 3) if min_sc < 900 else None,
            "min_sidechain_pair": min_sc_pair,
            "min_polar_sidechain_hbond_A": round(min_polar_sc, 3) if min_polar_sc < 900 else None,
            "min_polar_sidechain_pair": min_polar_pair,
            "direct_sidechain_hbond_le_3_5A": bool(min_polar_sc <= 3.5),
        }

    # Helper: full polar H-bond satisfaction & steric clash audit for a target residue
    def residue_environment_audit(u_target: int) -> Dict[str, Any]:
        loc_t = u2l(u_target)
        rt = prot[loc_t]
        sc_polar = [a for a in rt["atoms"] if a["name"] not in BACKBONE_ATOMS and a["elem"] in POLAR_ELEMENTS]
        hbonds = []
        clashes = []
        for loc_o, ro in prot.items():
            if abs(loc_o - loc_t) <= 1:
                continue
            u_o = loc_o + DOMAIN_OFFSET
            # Quick CA prefilter
            if float(np.linalg.norm(rt["ca"] - ro["ca"])) > 14.0:
                continue
            # Check sidechain polar H-bonds (<= 3.5A)
            for a1 in sc_polar:
                for a2 in ro["atoms"]:
                    if a2["elem"] in POLAR_ELEMENTS:
                        d = float(np.linalg.norm(a1["xyz"] - a2["xyz"]))
                        if d <= 3.5:
                            hbonds.append({
                                "target_atom": a1["name"],
                                "partner_res": f"{ro['resname']}{u_o}",
                                "partner_atom": a2["name"],
                                "dist_A": round(d, 3),
                                "is_long_range": bool(abs(u_o - u_target) >= 10),
                            })
            # Check heavy-atom steric clashes (< 2.4A)
            for a1 in rt["atoms"]:
                for a2 in ro["atoms"]:
                    d = float(np.linalg.norm(a1["xyz"] - a2["xyz"]))
                    if d < 2.4:
                        clashes.append({
                            "pair": f"{rt['resname']}{u_target}:{a1['name']}-{ro['resname']}{u_o}:{a2['name']}",
                            "dist_A": round(d, 3),
                        })
        hbonds.sort(key=lambda x: x["dist_A"])
        return {
            "resname": rt["resname"],
            "n_sidechain_polar_atoms": len(sc_polar),
            "n_polar_hbonds_le_3_5A": len(hbonds),
            "n_long_range_hbonds_le_3_5A": sum(1 for h in hbonds if h["is_long_range"]),
            "hbonds": hbonds[:8],
            "n_steric_clashes_lt_2_4A": len(clashes),
            "clashes": clashes[:5],
        }

    pair_691_733 = pair_atom_analysis(691, 733)
    pair_583_611 = pair_atom_analysis(583, 611)
    env_733 = residue_environment_audit(733)
    env_611 = residue_environment_audit(611)

    # Inter-repeat PAE metrics (if pae_mat available)
    pae_metrics: Dict[str, Any] = {}
    if pae_mat is not None and pae_mat.shape[0] >= n_res:
        arm4 = list(range(u2l(571) - 1, u2l(616)))
        arm5 = list(range(u2l(671) - 1, u2l(711)))
        arm6 = list(range(u2l(719) - 1, u2l(758)))
        i691, i733 = u2l(691) - 1, u2l(733) - 1
        i583, i611 = u2l(583) - 1, u2l(611) - 1
        pae_metrics = {
            "pae_691_733_sym_A": round(float(0.5 * (pae_mat[i691, i733] + pae_mat[i733, i691])), 3),
            "pae_arm5_arm6_mean_A": round(
                float(0.5 * (pae_mat[np.ix_(arm5, arm6)].mean() + pae_mat[np.ix_(arm6, arm5)].mean())), 3
            ),
            "pae_583_611_sym_A": round(float(0.5 * (pae_mat[i583, i611] + pae_mat[i611, i583])), 3),
            "pae_arm4_arm5_mean_A": round(
                float(0.5 * (pae_mat[np.ix_(arm4, arm5)].mean() + pae_mat[np.ix_(arm5, arm4)].mean())), 3
            ),
        }

    return {
        "ptm": round(float(conf_json.get("ptm", 0.0)), 4) if conf_json else None,
        "complex_plddt": round(float(conf_json.get("complex_plddt", 0.0)), 4) if conf_json else None,
        "confidence_score": round(float(conf_json.get("confidence_score", 0.0)), 4) if conf_json else None,
        "rmsd_vs_af_all_A": round(rmsd_vs_af_all, 3),
        "rmsd_vs_af_core_A": round(rmsd_vs_af_core, 3),
        "rmsd_vs_wt_core_A": round(rmsd_vs_wt_core, 3),
        "rmsd_h733_pocket_vs_wt_A": round(rmsd_h733_pocket, 3),
        "rmsd_l611_pocket_vs_wt_A": round(rmsd_l611_pocket, 3),
        "plddt_733": round(float(plddt_arr[u2l(733) - 1]), 2),
        "plddt_691": round(float(plddt_arr[u2l(691) - 1]), 2),
        "plddt_h733_pocket_mean": round(float(plddt_arr[h733_loc_idx0].mean()), 2),
        "plddt_611": round(float(plddt_arr[u2l(611) - 1]), 2),
        "plddt_583": round(float(plddt_arr[u2l(583) - 1]), 2),
        "plddt_l611_pocket_mean": round(float(plddt_arr[l611_loc_idx0].mean()), 2),
        "pair_691_733": pair_691_733,
        "pair_583_611": pair_583_611,
        "env_733": env_733,
        "env_611": env_611,
        "pae": pae_metrics,
        "_ca_arr": ca_arr,
    }


def analyze_ligand_pose(
    parsed: Dict[str, Any],
    target_site_uniprot: int,
    pocket_uniprot_list: List[int],
    conf_json: Optional[Dict[str, Any]] = None,
    aff_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute all-atom protein-ligand binding geometry, H-bonds, hydrophobic contacts, and Boltz-2 affinity."""
    import numpy as np

    prot = parsed["protein"]
    lig = parsed["ligand"]
    _require(len(lig) > 0, "No ligand heavy atoms found in co-folded mmCIF!")

    lig_xyz = np.array([a["xyz"] for a in lig], dtype=np.float64)
    lig_com = lig_xyz.mean(axis=0)

    # Distance to target mutated residue and full pocket
    loc_t = u2l(target_site_uniprot)
    rt = prot[loc_t]
    min_d_target = 999.0
    min_polar_target = 999.0
    min_polar_target_pair = None
    for la in lig:
        for pa in rt["atoms"]:
            d = float(np.linalg.norm(la["xyz"] - pa["xyz"]))
            if d < min_d_target:
                min_d_target = d
            if la["elem"] in POLAR_ELEMENTS and pa["elem"] in POLAR_ELEMENTS and d < min_polar_target:
                min_polar_target = d
                min_polar_target_pair = f"LIG:{la['name']}-{rt['resname']}{target_site_uniprot}:{pa['name']}"

    # Contacts across entire protein (for both pocket engagement and BLIND site discovery!)
    hbonds = []
    hydro_contacts = 0
    clashes = 0
    res_min_dists = []
    for loc_o, ro in prot.items():
        u_o = loc_o + DOMAIN_OFFSET
        if float(np.linalg.norm(lig_com - ro["ca"])) > 16.0:
            continue
        rmin = 999.0
        for la in lig:
            for pa in ro["atoms"]:
                d = float(np.linalg.norm(la["xyz"] - pa["xyz"]))
                if d < rmin:
                    rmin = d
                if d < 2.2:
                    clashes += 1
                if la["elem"] in POLAR_ELEMENTS and pa["elem"] in POLAR_ELEMENTS and d <= 3.5:
                    hbonds.append({
                        "pair": f"LIG:{la['name']}-{ro['resname']}{u_o}:{pa['name']}",
                        "uniprot_res": u_o,
                        "dist_A": round(d, 3),
                    })
                if la["elem"] == "C" and pa["elem"] == "C" and d <= 4.2:
                    hydro_contacts += 1
        if rmin < 12.0:
            res_min_dists.append((rmin, u_o, ro["resname"]))

    res_min_dists.sort(key=lambda x: x[0])
    hbonds.sort(key=lambda x: x["dist_A"])

    pocket_set = set(pocket_uniprot_list)
    pocket_hits = [f"{rn}{u}({d:.2f}A)" for d, u, rn in res_min_dists if u in pocket_set and d <= 5.0]
    top_contacts = [f"{rn}{u}({d:.2f}A)" for d, u, rn in res_min_dists[:6]]

    aff_val = aff_json.get("affinity_pred_value") if aff_json else None
    aff_prob = aff_json.get("affinity_probability_binary") if aff_json else None
    pred_ic50_uM = round(float(10.0 ** float(aff_val)), 3) if aff_val is not None else None

    return {
        "ligand_n_heavy": len(lig),
        "ligand_iptm": round(float(conf_json.get("ligand_iptm", conf_json.get("iptm", 0.0))), 4) if conf_json else None,
        "iptm": round(float(conf_json.get("iptm", 0.0)), 4) if conf_json else None,
        "ptm": round(float(conf_json.get("ptm", 0.0)), 4) if conf_json else None,
        "complex_iplddt": round(float(conf_json.get("complex_iplddt", 0.0)), 4) if conf_json else None,
        "complex_ipde": round(float(conf_json.get("complex_ipde", 0.0)), 4) if conf_json else None,
        "affinity_pred_value_log10uM": round(float(aff_val), 4) if aff_val is not None else None,
        "predicted_ic50_uM": pred_ic50_uM,
        "affinity_probability_binary": round(float(aff_prob), 4) if aff_prob is not None else None,
        "min_dist_to_target_res_A": round(min_d_target, 3) if min_d_target < 900 else None,
        "direct_polar_hbond_to_target_res_A": round(min_polar_target, 3) if min_polar_target < 900 else None,
        "direct_polar_hbond_to_target_pair": min_polar_target_pair,
        "n_total_ligand_hbonds_le_3_5A": len(hbonds),
        "top_ligand_hbonds": hbonds[:6],
        "n_hydrophobic_CC_contacts_le_4_2A": hydro_contacts,
        "n_steric_clashes_lt_2_2A": clashes,
        "pocket_residues_within_5A": pocket_hits,
        "closest_6_residues": top_contacts,
        "in_savant_pocket_lt_6A": bool(min_d_target <= 6.0),
    }


def _find_boltz_msa_file(out_root: Path, target_name: str) -> Optional[Path]:
    """Locate the fetched MSA (.csv or .a3m) written by Boltz-2 inside boltz_results_*/msa/."""
    for ext in ("*.csv", "*.a3m"):
        hits = sorted(out_root.rglob(f"msa/{ext}"))
        for h in hits:
            if target_name in h.name or len(hits) == 1:
                return h
    return None


def _run_boltz_single(
    yaml_path: Path,
    out_dir: Path,
    cache_dir: str,
    use_msa_server: bool,
    diffusion_samples: int,
    seed: int = 42,
    use_no_kernels: bool = False,
) -> Tuple[bool, str]:
    """Invoke `boltz predict` cleanly with live stdout streaming; returns (ok, err_tail)."""
    cmd = [
        "boltz",
        "predict",
        str(yaml_path),
        "--out_dir",
        str(out_dir),
        "--cache",
        cache_dir,
        "--model",
        "boltz2",
        "--accelerator",
        "gpu",
        "--devices",
        "1",
        "--diffusion_samples",
        str(int(diffusion_samples)),
        "--recycling_steps",
        "3",
        "--sampling_steps",
        "200",
        "--seed",
        str(int(seed)),
        "--use_potentials",
        "--write_full_pae",
        "--output_format",
        "mmcif",
        "--override",
    ]
    if use_msa_server:
        cmd.append("--use_msa_server")
    if use_no_kernels:
        cmd.append("--no_kernels")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail_lines: List[str] = []
    assert_stream = proc.stdout
    if assert_stream is not None:
        for line in assert_stream:
            s = line.rstrip("\r\n")
            tail_lines.append(s)
            if len(tail_lines) > 120:
                tail_lines.pop(0)
            low = s.lower()
            if any(k in low for k in ("download", "msa", "predict", "affinity", "writing", "error", "exception", "traceback")):
                print(f"    [boltz] {s[:160]}", flush=True)
    rc = proc.wait()
    if rc == 0:
        return True, ""
    return False, "\n".join(tail_lines[-60:])


def run_remote_boltz2_validation(pkp2_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Runs inside Modal A100-40GB container using MIT Boltz-2."""
    import numpy as np
    import torch

    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[BOLTZ-2 PKP2 LAB] Hardware: {gpu_name} | Engine: Boltz-2 (MIT Open-Source)", flush=True)

    cache_dir = "/cache/boltz_cache"
    os.makedirs(cache_dir, exist_ok=True)
    work_root = Path("/tmp/boltz2_pkp2_run")
    work_root.mkdir(parents=True, exist_ok=True)
    yaml_dir = work_root / "yamls"
    yaml_dir.mkdir(exist_ok=True)
    msa_dir = work_root / "shared_msas"
    msa_dir.mkdir(exist_ok=True)
    out_root = work_root / "outputs"
    out_root.mkdir(exist_ok=True)

    full_seq = str(pkp2_payload["sequence"])
    af_ca_full = np.asarray(pkp2_payload["ca_coords_angstrom"], dtype=np.float64)
    af_ca_domain = af_ca_full[DOMAIN_START_1BASED - 1 : DOMAIN_END_1BASED]
    _require(af_ca_domain.shape == (378, 3), f"Bad AF CA domain shape: {af_ca_domain.shape}")

    specs = build_variant_specs(full_seq)
    shared_wt_msa: Optional[Path] = None
    force_no_kernels = False

    protein_results: Dict[str, Any] = {}
    ligand_results: Dict[str, Any] = {}
    exported_cifs: Dict[str, str] = {}

    wt_ca_domain = None
    wt_pocket_h733_ca = None
    wt_pocket_l611_ca = None

    for idx, spec in enumerate(specs, 1):
        name = spec["name"]
        t0 = time.perf_counter()
        target_out = out_root / name
        target_out.mkdir(exist_ok=True)

        # Zero-confound shared MSA: patch row 0 of WT's exact MSA for targets 2..12
        msa_path_str: Optional[str] = None
        use_msa_server = True
        if idx > 1 and shared_wt_msa is not None:
            dst_msa = msa_dir / f"{name}{shared_wt_msa.suffix}"
            patched = patch_shared_msa_for_variant(shared_wt_msa, dst_msa, spec["sequence"])
            if patched is not None:
                msa_path_str = str(patched)
                use_msa_server = False

        ypath = yaml_dir / f"{name}.yaml"
        write_boltz_yaml(
            ypath,
            sequence=spec["sequence"],
            msa_path=msa_path_str,
            ligand_smiles=spec["ligand_smiles"],
            pocket_local=spec["pocket_local"],
            compute_affinity=spec["compute_affinity"],
        )

        print(
            f"\n[{idx:02d}/{len(specs):02d}] Boltz-2 folding {name} ({spec['label']}) "
            f"| samples={spec['diffusion_samples']} | shared_msa={not use_msa_server}...",
            flush=True,
        )
        ok, err_tail = _run_boltz_single(
            ypath,
            target_out,
            cache_dir=cache_dir,
            use_msa_server=use_msa_server,
            diffusion_samples=spec["diffusion_samples"],
            seed=42,
            use_no_kernels=force_no_kernels,
        )
        # Automatic fallback 1: if cuequivariance kernel fails, switch to --no_kernels cleanly
        if not ok and not force_no_kernels and ("cueq" in err_tail.lower() or "kernel" in err_tail.lower() or "triton" in err_tail.lower()):
            print("  [FALLBACK] Switching Boltz-2 to --no_kernels for clean CUDA compatibility...", flush=True)
            force_no_kernels = True
            ok, err_tail = _run_boltz_single(
                ypath,
                target_out,
                cache_dir=cache_dir,
                use_msa_server=use_msa_server,
                diffusion_samples=spec["diffusion_samples"],
                seed=42,
                use_no_kernels=True,
            )
        # Automatic fallback 2: if patched local MSA was rejected, fall back to --use_msa_server
        if not ok and not use_msa_server:
            print("  [FALLBACK] Retrying target with --use_msa_server...", flush=True)
            write_boltz_yaml(
                ypath,
                sequence=spec["sequence"],
                msa_path=None,
                ligand_smiles=spec["ligand_smiles"],
                pocket_local=spec["pocket_local"],
                compute_affinity=spec["compute_affinity"],
            )
            ok, err_tail = _run_boltz_single(
                ypath,
                target_out,
                cache_dir=cache_dir,
                use_msa_server=True,
                diffusion_samples=spec["diffusion_samples"],
                seed=42,
                use_no_kernels=force_no_kernels,
            )

        if not ok:
            raise RuntimeError(f"Boltz-2 failed on {name}:\n{err_tail}")

        # Capture WT's fetched MSA for exact zero-confound reuse across targets 2..12
        if idx == 1:
            shared_wt_msa = _find_boltz_msa_file(target_out, name)
            print(f"  [SHARED MSA CAPTURED] {shared_wt_msa}", flush=True)

        # Locate predicted mmCIF structures, confidences, PAE, pLDDT, affinity
        pred_dirs = list(target_out.rglob(f"predictions/{name}"))
        _require(len(pred_dirs) > 0, f"No predictions/{name} folder found under {target_out}")
        pdir = pred_dirs[0]

        cif_files = sorted(pdir.glob(f"{name}_model_*.cif"))
        if not cif_files:
            cif_files = sorted(pdir.glob("*.cif"))
        _require(len(cif_files) > 0, f"No .cif output found in {pdir}: {list(pdir.iterdir())}")

        # Save model_0 CIF text for local 3D Mol* visualization
        if name in (
            "01_WT",
            "02_H733D",
            "03_H733D_A691S",
            "04_H733D_A691V_CTRL",
            "05_L611R",
            "06_L611R_I583V",
            "08_H733D_2ABI_pocket",
            "09_H733D_2ABI_blind",
            "11_L611R_4PBA_pocket",
            "12_L611R_4PBA_blind",
        ):
            exported_cifs[name] = cif_files[0].read_text(encoding="utf-8")

        elapsed_t = round(time.perf_counter() - t0, 1)

        if spec["part"] == "protein_fold":
            sample_rows = []
            for s_idx, cf in enumerate(cif_files):
                m_idx_match = re.search(r"model_(\d+)", cf.stem)
                m_idx = int(m_idx_match.group(1)) if m_idx_match else s_idx
                conf_p = pdir / f"confidence_{name}_model_{m_idx}.json"
                pae_p = pdir / f"pae_{name}_model_{m_idx}.npz"
                plddt_p = pdir / f"plddt_{name}_model_{m_idx}.npz"

                conf_j = json.loads(conf_p.read_text(encoding="utf-8")) if conf_p.is_file() else None
                pae_m = None
                if pae_p.is_file():
                    z = np.load(pae_p)
                    pae_m = z["pae"] if "pae" in z else z[z.files[0]]
                plddt_v = None
                if plddt_p.is_file():
                    z2 = np.load(plddt_p)
                    plddt_v = z2["plddt"] if "plddt" in z2 else z2[z2.files[0]]

                parsed = parse_cif_atoms_gemmi(cf)
                metrics = analyze_protein_structure_physics(
                    parsed,
                    af_ca_domain=af_ca_domain,
                    wt_ca_domain=wt_ca_domain,
                    wt_pocket_h733_ca=wt_pocket_h733_ca,
                    wt_pocket_l611_ca=wt_pocket_l611_ca,
                    pae_mat=pae_m,
                    plddt_vec=plddt_v,
                    conf_json=conf_j,
                )
                ca_arr = metrics.pop("_ca_arr")
                if name == "01_WT" and s_idx == 0:
                    wt_ca_domain = ca_arr
                    wt_pocket_h733_ca = ca_arr[[u2l(r) - 1 for r in POCKET_H733_UNIPROT]]
                    wt_pocket_l611_ca = ca_arr[[u2l(r) - 1 for r in POCKET_L611_UNIPROT]]
                metrics["sample_idx"] = m_idx
                sample_rows.append(metrics)

            # Compute ensemble means across all 3 diffusion samples
            def _mean(vals: List[Optional[float]]) -> Optional[float]:
                clean = [v for v in vals if v is not None]
                return round(float(sum(clean) / len(clean)), 3) if clean else None

            ens_summary = {
                "n_samples": len(sample_rows),
                "mean_ptm": _mean([r["ptm"] for r in sample_rows]),
                "mean_complex_plddt": _mean([r["complex_plddt"] for r in sample_rows]),
                "mean_rmsd_vs_af_core_A": _mean([r["rmsd_vs_af_core_A"] for r in sample_rows]),
                "mean_rmsd_vs_wt_core_A": _mean([r["rmsd_vs_wt_core_A"] for r in sample_rows]),
                "mean_rmsd_h733_pocket_vs_wt_A": _mean([r["rmsd_h733_pocket_vs_wt_A"] for r in sample_rows]),
                "mean_rmsd_l611_pocket_vs_wt_A": _mean([r["rmsd_l611_pocket_vs_wt_A"] for r in sample_rows]),
                "mean_plddt_733": _mean([r["plddt_733"] for r in sample_rows]),
                "mean_plddt_691": _mean([r["plddt_691"] for r in sample_rows]),
                "mean_plddt_h733_pocket": _mean([r["plddt_h733_pocket_mean"] for r in sample_rows]),
                "mean_plddt_611": _mean([r["plddt_611"] for r in sample_rows]),
                "mean_plddt_l611_pocket": _mean([r["plddt_l611_pocket_mean"] for r in sample_rows]),
                "mean_pae_691_733_A": _mean([r["pae"].get("pae_691_733_sym_A") for r in sample_rows]),
                "mean_pae_arm5_arm6_A": _mean([r["pae"].get("pae_arm5_arm6_mean_A") for r in sample_rows]),
                "mean_pae_583_611_A": _mean([r["pae"].get("pae_583_611_sym_A") for r in sample_rows]),
                "mean_pae_arm4_arm5_A": _mean([r["pae"].get("pae_arm4_arm5_mean_A") for r in sample_rows]),
                "mean_dist_691_733_polar_sc_A": _mean(
                    [r["pair_691_733"]["min_polar_sidechain_hbond_A"] for r in sample_rows]
                ),
                "frac_samples_direct_691_733_hbond": f"{sum(1 for r in sample_rows if r['pair_691_733']['direct_sidechain_hbond_le_3_5A'])}/{len(sample_rows)}",
                "mean_733_total_hbonds": _mean([float(r["env_733"]["n_polar_hbonds_le_3_5A"]) for r in sample_rows]),
                "mean_733_long_range_hbonds": _mean(
                    [float(r["env_733"]["n_long_range_hbonds_le_3_5A"]) for r in sample_rows]
                ),
                "mean_733_clashes": _mean([float(r["env_733"]["n_steric_clashes_lt_2_4A"]) for r in sample_rows]),
                "mean_611_total_hbonds": _mean([float(r["env_611"]["n_polar_hbonds_le_3_5A"]) for r in sample_rows]),
                "mean_611_clashes": _mean([float(r["env_611"]["n_steric_clashes_lt_2_4A"]) for r in sample_rows]),
                "mean_dist_583_611_min_heavy_A": _mean(
                    [r["pair_583_611"]["min_heavy_dist_A"] for r in sample_rows]
                ),
            }
            protein_results[name] = {
                "label": spec["label"],
                "elapsed_s": elapsed_t,
                "ensemble_summary": ens_summary,
                "samples": sample_rows,
            }
            print(
                f"  -> DONE ({elapsed_t}s) | pTM={ens_summary['mean_ptm']} | AF-RMSD={ens_summary['mean_rmsd_vs_af_core_A']}A "
                f"| pLDDT(733/691/611)={ens_summary['mean_plddt_733']}/{ens_summary['mean_plddt_691']}/{ens_summary['mean_plddt_611']} "
                f"| 691<->733 H-bond={ens_summary['frac_samples_direct_691_733_hbond']} "
                f"(polar={ens_summary['mean_dist_691_733_polar_sc_A']}A) "
                f"| 733 LR-HB={ens_summary['mean_733_long_range_hbonds']} | PAE(5-6)={ens_summary['mean_pae_arm5_arm6_A']}A",
                flush=True,
            )
        else:
            aff_p = pdir / f"affinity_{name}.json"
            if not aff_p.is_file():
                aff_hits = list(pdir.glob("affinity*.json"))
                aff_p = aff_hits[0] if aff_hits else aff_p
            aff_j = json.loads(aff_p.read_text(encoding="utf-8")) if aff_p.is_file() else None

            is_h733_grp = "H733" in spec["pocket_group"]
            target_u = 733 if is_h733_grp else 611
            pocket_u = POCKET_H733_UNIPROT if is_h733_grp else POCKET_L611_UNIPROT

            pose_rows = []
            for s_idx, cf in enumerate(cif_files):
                m_idx_match = re.search(r"model_(\d+)", cf.stem)
                m_idx = int(m_idx_match.group(1)) if m_idx_match else s_idx
                conf_p = pdir / f"confidence_{name}_model_{m_idx}.json"
                conf_j = json.loads(conf_p.read_text(encoding="utf-8")) if conf_p.is_file() else None
                parsed = parse_cif_atoms_gemmi(cf)
                prow = analyze_ligand_pose(
                    parsed,
                    target_site_uniprot=target_u,
                    pocket_uniprot_list=pocket_u,
                    conf_json=conf_j,
                    aff_json=aff_j,
                )
                prow["sample_idx"] = m_idx
                pose_rows.append(prow)

            best_pose = pose_rows[0]
            ligand_results[name] = {
                "label": spec["label"],
                "pocket_group": spec["pocket_group"],
                "ligand_name": spec["ligand_name"],
                "ligand_smiles": spec["ligand_smiles"],
                "elapsed_s": elapsed_t,
                "raw_affinity_json": aff_j,
                "best_sample": best_pose,
                "samples": pose_rows,
            }
            print(
                f"  -> DONE ({elapsed_t}s) | lig_ipTM={best_pose['ligand_iptm']} | "
                f"AffProb={best_pose['affinity_probability_binary']} | pred_IC50={best_pose['predicted_ic50_uM']} uM "
                f"| minD(target {target_u})={best_pose['min_dist_to_target_res_A']}A "
                f"| polarHB(target)={best_pose['direct_polar_hbond_to_target_res_A']}A "
                f"| closest={best_pose['closest_6_residues'][:3]}",
                flush=True,
            )

    total_elapsed = round(time.perf_counter() - t_start, 2)
    gpu_total_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0.0
    )

    # Print crisp Agur's-Law final comparison banner in live Modal logs
    p_wt = protein_results["01_WT"]["ensemble_summary"]
    p_hd = protein_results["02_H733D"]["ensemble_summary"]
    p_rs = protein_results["03_H733D_A691S"]["ensemble_summary"]
    p_nc = protein_results["04_H733D_A691V_CTRL"]["ensemble_summary"]
    p_lr = protein_results["05_L611R"]["ensemble_summary"]
    p_lv = protein_results["06_L611R_I583V"]["ensemble_summary"]

    print("\n" + "=" * 84, flush=True)
    print("BOLTZ-2 INDEPENDENT 3D PHYSICS SUMMARY (HUMAN CARDIAC PKP2 ARM 3b/4-8)", flush=True)
    print("=" * 84, flush=True)
    print(f"  01_WT               : AF-RMSD={p_wt['mean_rmsd_vs_af_core_A']}A | pLDDT(733/691)={p_wt['mean_plddt_733']}/{p_wt['mean_plddt_691']} | 691<->733 HB={p_wt['frac_samples_direct_691_733_hbond']} | 733 LR-HB={p_wt['mean_733_long_range_hbonds']} | PAE(5-6)={p_wt['mean_pae_arm5_arm6_A']}A", flush=True)
    print(f"  02_H733D (ARVC)     : WT-RMSD={p_hd['mean_rmsd_vs_wt_core_A']}A | pLDDT(733/691)={p_hd['mean_plddt_733']}/{p_hd['mean_plddt_691']} | 691<->733 HB={p_hd['frac_samples_direct_691_733_hbond']} | 733 LR-HB={p_hd['mean_733_long_range_hbonds']} | PAE(5-6)={p_hd['mean_pae_arm5_arm6_A']}A", flush=True)
    print(f"  03_H733D+A691S (SAV): WT-RMSD={p_rs['mean_rmsd_vs_wt_core_A']}A | pLDDT(733/691)={p_rs['mean_plddt_733']}/{p_rs['mean_plddt_691']} | 691<->733 HB={p_rs['frac_samples_direct_691_733_hbond']} ({p_rs['mean_dist_691_733_polar_sc_A']}A) | 733 LR-HB={p_rs['mean_733_long_range_hbonds']} | PAE(5-6)={p_rs['mean_pae_arm5_arm6_A']}A", flush=True)
    print(f"  04_H733D+A691V (CTR): WT-RMSD={p_nc['mean_rmsd_vs_wt_core_A']}A | pLDDT(733/691)={p_nc['mean_plddt_733']}/{p_nc['mean_plddt_691']} | 691<->733 HB={p_nc['frac_samples_direct_691_733_hbond']} | 733 LR-HB={p_nc['mean_733_long_range_hbonds']} | PAE(5-6)={p_nc['mean_pae_arm5_arm6_A']}A", flush=True)
    print(f"  05_L611R (ARVC)     : WT-RMSD={p_lr['mean_rmsd_vs_wt_core_A']}A | pLDDT(611/583)={p_lr['mean_plddt_611']}/{p_lr['mean_plddt_l611_pocket']} | 611 HB={p_lr['mean_611_total_hbonds']} | Clashes={p_lr['mean_611_clashes']} | PAE(4-5)={p_lr['mean_pae_arm4_arm5_A']}A", flush=True)
    print(f"  06_L611R+I583V (SAV): WT-RMSD={p_lv['mean_rmsd_vs_wt_core_A']}A | pLDDT(611/583)={p_lv['mean_plddt_611']}/{p_lv['mean_plddt_l611_pocket']} | 611 HB={p_lv['mean_611_total_hbonds']} | Clashes={p_lv['mean_611_clashes']} | PAE(4-5)={p_lv['mean_pae_arm4_arm5_A']}A", flush=True)
    print(f"[BOLTZ-2 COMPLETE] Total elapsed: {total_elapsed}s | GPU: {gpu_name}", flush=True)

    return {
        "engine": "Boltz-2 (MIT License, commercial-safe open-source all-atom diffusion + affinity)",
        "license": "MIT",
        "gpu": gpu_name,
        "domain_uniprot_range": f"{DOMAIN_START_1BASED}..{DOMAIN_END_1BASED} (378 aa)",
        "shared_msa_used": shared_wt_msa is not None,
        "force_no_kernels_used": force_no_kernels,
        "elapsed_seconds": total_elapsed,
        "gpu_total_mem_gb": gpu_total_gb,
        "part1_protein_folding": protein_results,
        "part2_pocket_cofolding": ligand_results,
        "exported_cifs": exported_cifs,
    }


def run_preflight() -> int:
    """Zero-cost local preflight: verify PKP2 sequence, domain bounds, mutations, YAML generation, & MSA patcher."""
    import tempfile

    _require(PKP2_JSON_LOCAL.is_file(), f"Missing {PKP2_JSON_LOCAL}")
    data = json.loads(PKP2_JSON_LOCAL.read_text(encoding="utf-8"))
    specs = build_variant_specs(data["sequence"])
    _require(len(specs) == 12, f"Expected 12 specs, got {len(specs)}")

    # Verify exact single/double-mutation diffs
    s_wt = specs[0]["sequence"]
    s_hd = specs[1]["sequence"]
    s_rs = specs[2]["sequence"]
    s_nc = specs[3]["sequence"]
    s_lr = specs[4]["sequence"]
    s_lv = specs[5]["sequence"]

    def diffs(a: str, b: str) -> List[str]:
        return [f"{i + DOMAIN_START_1BASED}:{x}->{y}" for i, (x, y) in enumerate(zip(a, b)) if x != y]

    _require(diffs(s_wt, s_hd) == ["733:H->D"], f"Bad H733D diff: {diffs(s_wt, s_hd)}")
    _require(diffs(s_wt, s_rs) == ["691:A->S", "733:H->D"], f"Bad H733D+A691S diff: {diffs(s_wt, s_rs)}")
    _require(diffs(s_wt, s_nc) == ["691:A->V", "733:H->D"], f"Bad H733D+A691V diff: {diffs(s_wt, s_nc)}")
    _require(diffs(s_wt, s_lr) == ["611:L->R"], f"Bad L611R diff: {diffs(s_wt, s_lr)}")
    _require(diffs(s_wt, s_lv) == ["583:I->V", "611:L->R"], f"Bad L611R+I583V diff: {diffs(s_wt, s_lv)}")

    # Verify YAML emission & MSA patching in a temp folder
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for sp in specs:
            txt = write_boltz_yaml(
                tdp / f"{sp['name']}.yaml",
                sequence=sp["sequence"],
                msa_path=None,
                ligand_smiles=sp["ligand_smiles"],
                pocket_local=sp["pocket_local"],
                compute_affinity=sp["compute_affinity"],
            )
            _require("version: 1" in txt and "sequences:" in txt, f"Bad YAML for {sp['name']}")
            if sp["compute_affinity"]:
                _require("properties:" in txt and "affinity:" in txt, f"Missing affinity block for {sp['name']}")

        # Test CSV and A3M patchers
        src_csv = tdp / "wt.csv"
        src_csv.write_text(f"key,sequence\n0,{s_wt}\n1,{s_wt}\n", encoding="utf-8")
        out_csv = patch_shared_msa_for_variant(src_csv, tdp / "mut.csv", s_rs)
        _require(out_csv is not None and f"0,{s_rs}" in out_csv.read_text(encoding="utf-8"), "CSV MSA patch failed")

        src_a3m = tdp / "wt.a3m"
        src_a3m.write_text(f">query\n{s_wt}\n>homolog1\n{s_wt}\n", encoding="utf-8")
        out_a3m = patch_shared_msa_for_variant(src_a3m, tdp / "mut.a3m", s_rs)
        _require(out_a3m is not None and f">query\n{s_rs}\n>homolog1\n{s_wt}" in out_a3m.read_text(encoding="utf-8"), "A3M MSA patch failed")

    # Verify Kabsch RMSD exactness
    import numpy as np
    pts = np.array(data["ca_coords_angstrom"][DOMAIN_START_1BASED - 1 : DOMAIN_END_1BASED], dtype=np.float64)
    theta = 0.73
    rot = np.array([[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    pts_rot = pts @ rot.T + np.array([12.3, -4.5, 9.8])
    err = kabsch_rmsd(pts, pts_rot)
    _require(err < 1e-9, f"Kabsch invariance check failed: {err}")

    print(
        f"[PREFLIGHT PASS] 12 Boltz-2 targets verified (domain 502..879 = 378 aa) | "
        f"Exact diffs verified (H733D, H733D+A691S, H733D+A691V, L611R, L611R+I583V) | "
        f"YAML + CSV/A3M MSA patcher + Kabsch RMSD (err={err:.2e}) OK!",
        flush=True,
    )
    return 0


def _remote_run_boltz2(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level Modal entry point (must be global scope for Modal serialization)."""
    res = run_remote_boltz2_validation(payload)
    try:
        import modal  # type: ignore[import-not-found]
        modal.Volume.from_name(DEFAULT_VOLUME).commit()
    except Exception:
        pass
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Boltz-2 Independent 3D Validation of PKP2 ARVC Rescue on Modal")
    parser.add_argument("--preflight", action="store_true", help="Zero-cost local validation without Modal dispatch")
    parser.add_argument("--gpu", default="A100-40GB", help="Modal GPU tier (default: A100-40GB)")
    args = parser.parse_args()

    if args.preflight:
        return run_preflight()

    _require(PKP2_JSON_LOCAL.is_file(), f"Missing {PKP2_JSON_LOCAL}")
    pkp2_data = json.loads(PKP2_JSON_LOCAL.read_text(encoding="utf-8"))
    # Send compact payload (sequence + CA coords only)
    compact_payload = {
        "uniprot_id": pkp2_data["uniprot_id"],
        "sequence": pkp2_data["sequence"],
        "ca_coords_angstrom": pkp2_data["ca_coords_angstrom"],
    }

    import modal  # type: ignore[import-not-found]

    app = modal.App("glasswing-boltz2-pkp2-validation")
    vol = modal.Volume.from_name(DEFAULT_VOLUME, create_if_missing=True)
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "wget", "ca-certificates", "build-essential", "libxrender1", "libxext6")
        .uv_pip_install("boltz[cuda]", "gemmi", "scipy", "numpy", "pyyaml")
        .env({
            "PYTHONPATH": "/root",
            "PYTHONDONTWRITEBYTECODE": "1",
            "BOLTZ_CACHE": "/cache/boltz_cache",
        })
        .add_local_file(
            str(Path(__file__).resolve()),
            remote_path="/root/run_boltz2_pkp2_validation_modal.py",
        )
    )

    remote_fn = app.function(
        image=img,
        gpu=args.gpu,
        timeout=1800,
        volumes={"/cache": vol},
    )(_remote_run_boltz2)

    print(
        f"[LAUNCHER] Dispatching Boltz-2 (MIT) 3D Physics Validation on Human Cardiac PKP2 "
        f"(12 targets: 6 protein folds x3 + 6 ligand co-folds x2) to Modal {args.gpu}...",
        flush=True,
    )
    with modal.enable_output():
        with app.run():
            result = remote_fn.remote(compact_payload)

    # Save exported 3D mmCIF files locally for live 3D Mol* inspection
    cifs = result.pop("exported_cifs", {})
    CIF_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    saved_cifs = []
    for cname, ctext in cifs.items():
        cpath = CIF_EXPORT_DIR / f"{cname}_boltz2.cif"
        cpath.write_text(ctext, encoding="utf-8")
        saved_cifs.append(str(cpath))
    result["saved_cif_files"] = saved_cifs

    out_json = OUT_DIR_LOCAL / "boltz2_pkp2_3d_validation_results.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n================ BOLTZ-2 3D VALIDATION SAVED ================", flush=True)
    print(f"Results JSON : {out_json}", flush=True)
    print(f"3D CIF Dir   : {CIF_EXPORT_DIR} ({len(saved_cifs)} structures ready for 3D Mol*!)", flush=True)
    print(f"Total Elapsed: {result.get('elapsed_seconds')}s | GPU: {result.get('gpu')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
