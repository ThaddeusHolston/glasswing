"""Zero-dependency pure-stdlib mmCIF parser for independent 3D atomic verification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

POLAR_SIDECHAIN_PREFIXES = ("N", "O")
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}


def parse_mmcif_atoms(
    cif_path: Path,
    seq_offset: int = 0,
) -> Dict[int, Dict[str, Tuple[str, float, float, float, float]]]:
    """Parse _atom_site records from an mmCIF file.

    Returns mapping: full_resnum -> {atom_name: (resname, x, y, z, b_factor)}.
    For PKP2 ARM 341-860 constructs, pass seq_offset=340.
    """
    lines = Path(cif_path).read_text(encoding="utf-8").splitlines()
    headers: List[str] = []
    atoms: Dict[int, Dict[str, Tuple[str, float, float, float, float]]] = {}

    in_atom_loop = False
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line == "loop_":
            j = i + 1
            cols: List[str] = []
            while j < n and lines[j].strip().startswith("_"):
                cols.append(lines[j].strip())
                j += 1
            if cols and cols[0].startswith("_atom_site."):
                headers = cols
                in_atom_loop = True
                i = j
                continue
        if in_atom_loop:
            if not line or line.startswith("#") or line.startswith("_") or line == "loop_":
                in_atom_loop = False
                i += 1
                continue
            parts = line.split()
            if len(parts) >= len(headers):
                col = {h: parts[idx] for idx, h in enumerate(headers)}
                if col.get("_atom_site.group_PDB") == "ATOM":
                    seq_id = int(col["_atom_site.label_seq_id"]) + seq_offset
                    atom_id = col["_atom_site.label_atom_id"]
                    comp_id = col["_atom_site.label_comp_id"]
                    x = float(col["_atom_site.Cartn_x"])
                    y = float(col["_atom_site.Cartn_y"])
                    z = float(col["_atom_site.Cartn_z"])
                    bfac = float(col.get("_atom_site.B_iso_or_equiv", "0.0"))
                    atoms.setdefault(seq_id, {})[atom_id] = (comp_id, x, y, z, bfac)
        i += 1
    return atoms


def _dist(a: Tuple[str, float, float, float, float], b: Tuple[str, float, float, float, float]) -> float:
    return math.sqrt((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2 + (a[3] - b[3]) ** 2)


def ca_distance(
    atoms: Dict[int, Dict[str, Tuple[str, float, float, float, float]]],
    res_a: int,
    res_b: int,
) -> float:
    """Compute exact Euclidean CA-CA distance in Angstroms between two residues."""
    if res_a not in atoms or "CA" not in atoms[res_a]:
        raise RuntimeError(f"Missing CA atom for residue {res_a}")
    if res_b not in atoms or "CA" not in atoms[res_b]:
        raise RuntimeError(f"Missing CA atom for residue {res_b}")
    return _dist(atoms[res_a]["CA"], atoms[res_b]["CA"])


def min_polar_distance(
    atoms: Dict[int, Dict[str, Tuple[str, float, float, float, float]]],
    res_a: int,
    res_b: int,
) -> Tuple[float, str]:
    """Return (min_distance_A, 'ATOM_A-ATOM_B') across sidechain polar N/O atoms."""
    if res_a not in atoms or res_b not in atoms:
        raise RuntimeError(f"Missing residue {res_a} or {res_b} in mmCIF")
    best_d = float("inf")
    best_pair = ""
    for aname, aval in atoms[res_a].items():
        if aname in BACKBONE_ATOMS or not aname.startswith(POLAR_SIDECHAIN_PREFIXES):
            continue
        for bname, bval in atoms[res_b].items():
            if bname in BACKBONE_ATOMS or not bname.startswith(POLAR_SIDECHAIN_PREFIXES):
                continue
            d = _dist(aval, bval)
            if d < best_d:
                best_d = d
                best_pair = f"{aname}-{bname}"
    if not best_pair:
        raise RuntimeError(f"No sidechain polar atoms found for pair ({res_a}, {res_b})")
    return best_d, best_pair
