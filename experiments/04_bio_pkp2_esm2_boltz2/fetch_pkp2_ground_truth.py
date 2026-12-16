"""
Fetch & Programmatically Verify Real Human Cardiac PKP2 (Plakophilin-2, UniProt Q99959) Ground Truth:
  1) Exact canonical protein sequence + Armadillo repeat domain boundaries from UniProtKB REST API (1 QPS).
  2) Real 3D C-alpha (x, y, z) coordinates + per-residue pLDDT from AlphaFold DB (AF-Q99959-F1, 1 QPS).
  3) Real human Pathogenic/Likely Pathogenic vs. Benign/Likely Benign missense variants from NCBI ClinVar (<=2 QPS).
  4) Strict programmatic verification: every missense variant's wild-type residue MUST match canonical Q99959[pos-1]!

Records license notification files in C:\\dp-cocl\\.licenses\\ per UniProt / AlphaFold DB / ClinVar terms.
Zero `assert` statements (`python -O -B` safe).
"""
from __future__ import annotations

import datetime
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(r"C:\dp-cocl")
LIC_DIR = ROOT / ".licenses"
OUT_DIR = ROOT / "glasswing_lab" / "v7_bio_glasswing"
LIC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"PKP2 DATA VERIFICATION FAILED: {msg}")


def _polite_get(url: str, delay_s: float = 0.5) -> bytes:
    time.sleep(delay_s)
    req = urllib.request.Request(url, headers={"User-Agent": "BioGlasswingResearch/1.0 (academic)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def record_licenses() -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    entries = {
        "uniprot_database_LICENSE.txt": f"UniProt Database accessed at {ts}. Terms: https://www.uniprot.org/help/license and https://www.uniprot.org/help/api_queries\n",
        "alphafold_database_fetch_and_analyze_LICENSE.txt": f"AlphaFold Protein Structure Database accessed at {ts}. Terms: https://alphafold.ebi.ac.uk/\n",
        "clinvar_database_LICENSE.txt": f"NCBI ClinVar Database accessed at {ts}. Terms: https://www.ncbi.nlm.nih.gov/clinvar/\n",
    }
    for fname, body in entries.items():
        p = LIC_DIR / fname
        if not p.exists():
            p.write_text(body, encoding="utf-8")


def _dihedral_rad(p0: List[float], p1: List[float], p2: List[float], p3: List[float]) -> float:
    """Exact IUPAC backbone dihedral angle in radians [-pi, pi]."""
    import math as _m

    b0 = [p0[k] - p1[k] for k in range(3)]
    b1 = [p2[k] - p1[k] for k in range(3)]
    b2 = [p3[k] - p2[k] for k in range(3)]
    b1n = _m.sqrt(sum(v * v for v in b1)) + 1e-12
    b1u = [v / b1n for v in b1]
    dot01 = sum(b0[k] * b1u[k] for k in range(3))
    dot21 = sum(b2[k] * b1u[k] for k in range(3))
    v = [b0[k] - dot01 * b1u[k] for k in range(3)]
    w = [b2[k] - dot21 * b1u[k] for k in range(3)]
    x = sum(v[k] * w[k] for k in range(3))
    # cross(b1u, v)
    cx = [
        b1u[1] * v[2] - b1u[2] * v[1],
        b1u[2] * v[0] - b1u[0] * v[2],
        b1u[0] * v[1] - b1u[1] * v[0],
    ]
    y = sum(cx[k] * w[k] for k in range(3))
    return _m.atan2(y, x)


def parse_cif_ca_plddt_and_ramachandran(cif_text: str) -> Tuple[str, List[List[float]], List[float], List[List[Optional[float]]]]:
    """Parse exact ATOM N/CA/C coordinates, B-factor (pLDDT), and Ramachandran (phi, psi) dihedrals from mmCIF."""
    lines = cif_text.splitlines()
    cols: List[str] = []
    ca_rows: Dict[int, Tuple[str, float, float, float, float]] = {}
    bb_atoms: Dict[int, Dict[str, List[float]]] = {}

    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln == "loop_":
            j = i + 1
            tmp_cols = []
            while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                tmp_cols.append(lines[j].strip())
                j += 1
            if tmp_cols:
                cols = tmp_cols
                col_idx = {c: idx for idx, c in enumerate(cols)}
                c_group = col_idx["_atom_site.group_PDB"]
                c_atom = col_idx["_atom_site.label_atom_id"]
                c_comp = col_idx["_atom_site.label_comp_id"]
                c_seq = col_idx["_atom_site.label_seq_id"]
                c_x = col_idx["_atom_site.Cartn_x"]
                c_y = col_idx["_atom_site.Cartn_y"]
                c_z = col_idx["_atom_site.Cartn_z"]
                c_b = col_idx["_atom_site.B_iso_or_equiv"]
                while j < len(lines):
                    row_s = lines[j].strip()
                    if not row_s or row_s.startswith("#") or row_s == "loop_" or row_s.startswith("_"):
                        break
                    parts = row_s.split()
                    if len(parts) >= len(cols) and parts[c_group] == "ATOM":
                        atom_id = parts[c_atom]
                        if atom_id in ("N", "CA", "C"):
                            seq_id = int(parts[c_seq])
                            xyz = [float(parts[c_x]), float(parts[c_y]), float(parts[c_z])]
                            bb_atoms.setdefault(seq_id, {})[atom_id] = xyz
                            if atom_id == "CA":
                                aa3 = parts[c_comp].capitalize()
                                aa1 = AA3_TO_1.get(aa3, "X")
                                ca_rows[seq_id] = (aa1, xyz[0], xyz[1], xyz[2], float(parts[c_b]))
                    j += 1
                i = j
                continue
        i += 1

    _require(len(ca_rows) > 500, f"Parsed too few CA residues from mmCIF: {len(ca_rows)}")
    max_id = max(ca_rows.keys())
    _require(len(ca_rows) == max_id, f"Non-contiguous CA residue IDs: {len(ca_rows)} vs max {max_id}")
    seq = "".join(ca_rows[k][0] for k in range(1, max_id + 1))
    coords = [[round(ca_rows[k][1], 3), round(ca_rows[k][2], 3), round(ca_rows[k][3], 3)] for k in range(1, max_id + 1)]
    plddt = [round(ca_rows[k][4], 2) for k in range(1, max_id + 1)]

    rama: List[List[Optional[float]]] = []
    for k in range(1, max_id + 1):
        phi: Optional[float] = None
        psi: Optional[float] = None
        if k > 1 and "C" in bb_atoms.get(k - 1, {}) and all(a in bb_atoms.get(k, {}) for a in ("N", "CA", "C")):
            phi = round(_dihedral_rad(bb_atoms[k - 1]["C"], bb_atoms[k]["N"], bb_atoms[k]["CA"], bb_atoms[k]["C"]), 5)
        if k < max_id and all(a in bb_atoms.get(k, {}) for a in ("N", "CA", "C")) and "N" in bb_atoms.get(k + 1, {}):
            psi = round(_dihedral_rad(bb_atoms[k]["N"], bb_atoms[k]["CA"], bb_atoms[k]["C"], bb_atoms[k + 1]["N"]), 5)
        rama.append([phi, psi])
    return seq, coords, plddt, rama


def fetch_clinvar_pkp2_missense(canonical_seq: str) -> Dict[str, List[Dict[str, Any]]]:
    """Query NCBI ClinVar esearch + esummary for verified PKP2 Pathogenic & Benign missense variants."""
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    out: Dict[str, List[Dict[str, Any]]] = {"pathogenic": [], "benign": []}
    # Match exact p.Arg123Cys style protein change in ClinVar title
    p_re = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")

    queries = {
        "pathogenic": 'PKP2[gene] AND ("clinsig pathogenic"[Properties] OR "clinsig likely pathogenic"[Properties]) AND "missense variant"[Molecular Consequence]',
        "benign": 'PKP2[gene] AND ("clinsig benign"[Properties] OR "clinsig likely benign"[Properties]) AND "missense variant"[Molecular Consequence]',
    }

    for label, q in queries.items():
        qs = urllib.parse.urlencode({"db": "clinvar", "term": q, "retmax": 500, "retmode": "json"})
        es = json.loads(_polite_get(base + "esearch.fcgi?" + qs, delay_s=0.6).decode("utf-8"))
        id_list = es.get("esearchresult", {}).get("idlist", [])
        print(f"  [ClinVar {label}] found {len(id_list)} raw records", flush=True)
        if not id_list:
            continue

        # Fetch esummary in chunks of 100
        seen_mut = set()
        for s0 in range(0, min(len(id_list), 400), 100):
            chunk = ",".join(id_list[s0 : s0 + 100])
            sm_qs = urllib.parse.urlencode({"db": "clinvar", "id": chunk, "retmode": "json"})
            sm = json.loads(_polite_get(base + "esummary.fcgi?" + sm_qs, delay_s=0.6).decode("utf-8"))
            res = sm.get("result", {})
            for uid in res.get("uids", []):
                rec = res.get(uid, {})
                title = str(rec.get("title", ""))
                # Check strict germline classification string
                gc = rec.get("germline_classification", {})
                desc = str(gc.get("description", rec.get("clinical_significance", {}).get("description", ""))).lower()
                rev = str(gc.get("review_status", ""))
                if "conflicting" in desc or "uncertain" in desc:
                    continue
                if label == "pathogenic" and "pathogenic" not in desc:
                    continue
                if label == "benign" and "benign" not in desc:
                    continue
                # Must reference PKP2 and canonical RefSeq NP_004563 (isoform 2b, 881 aa = Q99959-1) or match exact wt AA
                m = p_re.search(title)
                if not m:
                    continue
                wt3, pos_s, mut3 = m.group(1), m.group(2), m.group(3)
                wt1 = AA3_TO_1.get(wt3)
                mut1 = AA3_TO_1.get(mut3)
                pos = int(pos_s)
                if not wt1 or not mut1 or wt1 == mut1:
                    continue
                # Match directly against canonical Q99959 (881 aa) — handle known 44-aa exon 6 isoform shift cleanly ONLY if exact RefSeq says NP_001005242!
                canon_pos = pos
                if "NP_001005242" in title or "NM_001005242" in title:
                    # NP_001005242 is isoform 2a (837 aa, lacks residues 366..409 of 881-aa Q99959-1)
                    if pos >= 366:
                        canon_pos = pos + 44
                if not (1 <= canon_pos <= len(canonical_seq)):
                    continue
                if canonical_seq[canon_pos - 1] != wt1:
                    continue
                key = (canon_pos, wt1, mut1)
                if key in seen_mut:
                    continue
                seen_mut.add(key)
                out[label].append({
                    "uid": str(uid),
                    "pos_1based": canon_pos,
                    "wt": wt1,
                    "mut": mut1,
                    "hgvs_p": f"p.{wt1}{canon_pos}{mut1}",
                    "clinsig": desc,
                    "review_status": rev,
                    "title": title[:140],
                })
        out[label].sort(key=lambda d: d["pos_1based"])
        print(f"  [ClinVar {label}] verified {len(out[label])} unique Q99959-matched missense variants!", flush=True)
    return out


def main() -> int:
    record_licenses()

    # 1) UniProt Q99959 (Human PKP2)
    print("[1/3] Fetching UniProtKB Q99959 (Human Cardiac PKP2)...", flush=True)
    up_json = json.loads(_polite_get("https://rest.uniprot.org/uniprotkb/Q99959.json", delay_s=0.5).decode("utf-8"))
    seq = str(up_json["sequence"]["value"])
    gene = up_json["genes"][0]["geneName"]["value"]
    _require(gene == "PKP2", f"Unexpected gene {gene}")
    arm_repeats = []
    for feat in up_json.get("features", []):
        if feat.get("type") in ("Repeat", "Domain") and "ARM" in str(feat.get("description", "")).upper():
            loc = feat["location"]
            arm_repeats.append({
                "type": feat["type"],
                "description": feat["description"],
                "start": int(loc["start"]["value"]),
                "end": int(loc["end"]["value"]),
            })
    print(f"  UniProt {gene} (Q99959): length={len(seq)} aa | ARM repeats={len(arm_repeats)}", flush=True)

    # 2) AlphaFold DB AF-Q99959-F1
    print("[2/3] Fetching AlphaFold DB AF-Q99959-F1 metadata & mmCIF...", flush=True)
    af_meta = json.loads(_polite_get("https://alphafold.ebi.ac.uk/api/prediction/Q99959", delay_s=0.5).decode("utf-8"))
    _require(isinstance(af_meta, list) and len(af_meta) >= 1, "Empty AlphaFold API response for Q99959")
    entry = af_meta[0]
    cif_url = entry["cifUrl"]
    cif_bytes = _polite_get(cif_url, delay_s=0.5)
    p_cif = OUT_DIR / "AF-Q99959-F1.cif"
    p_cif.write_bytes(cif_bytes)
    cif_seq, ca_coords, plddt, rama_rad = parse_cif_ca_plddt_and_ramachandran(cif_bytes.decode("utf-8"))
    _require(cif_seq == seq, f"AlphaFold mmCIF sequence (len={len(cif_seq)}) != UniProt Q99959 (len={len(seq)})!")
    structured_idx = [i for i, v in enumerate(plddt) if v >= 70.0]
    # Sanity-check alpha-helix Ramachandran signature on structured ARM core (alpha-helix: phi ~ -63 deg, psi ~ -42 deg!)
    import math as _m
    s_phis = [_m.degrees(rama_rad[i][0]) for i in structured_idx if rama_rad[i][0] is not None]
    s_psis = [_m.degrees(rama_rad[i][1]) for i in structured_idx if rama_rad[i][1] is not None]
    helix_frac = sum(1 for ph, ps in zip(s_phis, s_psis) if (-100 <= ph <= -35 and -70 <= ps <= -10)) / max(1, len(s_phis))
    print(
        f"  AlphaFold AF-Q99959-F1 verified EXACT sequence match ({len(seq)} aa)! "
        f"Mean pLDDT={sum(plddt)/len(plddt):.1f} | Structured (pLDDT>=70): {len(structured_idx)}/{len(seq)} | "
        f"Ramachandran alpha-helix fraction in ARM core = {100*helix_frac:.1f}%!",
        flush=True,
    )

    # 3) NCBI ClinVar PKP2 Missense Variants
    print("[3/3] Fetching & verifying NCBI ClinVar PKP2 Pathogenic vs. Benign missense variants...", flush=True)
    clinvar = fetch_clinvar_pkp2_missense(seq)

    # Check how many verified variants fall in structured (pLDDT>=70) vs disordered regions
    for lbl in ("pathogenic", "benign"):
        for v in clinvar[lbl]:
            v["plddt"] = plddt[v["pos_1based"] - 1]
            v["in_structured_arm"] = bool(v["plddt"] >= 70.0)

    n_path_s = sum(1 for v in clinvar["pathogenic"] if v["in_structured_arm"])
    n_ben_s = sum(1 for v in clinvar["benign"] if v["in_structured_arm"])
    print(
        f"  Structured-domain variants (pLDDT>=70): Pathogenic={n_path_s}/{len(clinvar['pathogenic'])} | "
        f"Benign={n_ben_s}/{len(clinvar['benign'])}",
        flush=True,
    )

    payload = {
        "uniprot_id": "Q99959",
        "gene": gene,
        "protein_name": "Plakophilin-2 (Human Cardiac Desmosome)",
        "length": len(seq),
        "sequence": seq,
        "arm_repeats": arm_repeats,
        "alphafold_entry_id": entry.get("entryId", "AF-Q99959-F1"),
        "alphafold_model_version": entry.get("latestVersion"),
        "ca_coords_angstrom": ca_coords,
        "ramachandran_phi_psi_rad": rama_rad,
        "plddt": plddt,
        "structured_indices_0based": structured_idx,
        "clinvar_missense": clinvar,
    }
    p_out = OUT_DIR / "pkp2_ground_truth.json"
    p_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved verified PKP2 ground truth: {p_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
