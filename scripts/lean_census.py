"""Deterministic Lean 4 theorem census for Neural Crystallography (v6.3.0).

Counts:
  - Total standalone `.lean` modules under `lean/`
  - Total `theorem` / `lemma` declarations
  - Distinct declaration names
  - Distinct normalized theorem statements (transparently separating standalone
    cross-file helper/prefix copies from unique mathematical statements)
  - Single-step `rfl` proof declarations (e.g., record-projection specs)
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"

THM_PAT = re.compile(r"^\s*(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z0-9_'\.]+)", re.M)


def census() -> Dict[str, object]:
    lean_files = sorted(LEAN_DIR.glob("*.lean"))
    records: List[Tuple[str, str, str, bool]] = []
    per_file: List[Dict[str, object]] = []

    for lf in lean_files:
        txt = lf.read_text(encoding="utf-8")
        matches = list(THM_PAT.finditer(txt))
        file_rfl = 0
        for i, m in enumerate(matches):
            name = m.group(2)
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(txt)
            block = txt[start:end]
            stmt_part, _, proof_part = block.partition(":=")
            stmt_norm = re.sub(r"\s+", " ", stmt_part).strip()
            stmt_body = re.sub(
                r"^(?:private\s+|protected\s+)?(?:theorem|lemma)\s+[A-Za-z0-9_'\.]+\s*",
                "",
                stmt_norm,
            )
            first_line = proof_part.strip().splitlines()[0].strip() if proof_part.strip() else ""
            is_rfl = first_line in ("rfl", "by rfl")
            if is_rfl:
                file_rfl += 1
            records.append((lf.name, name, stmt_body, is_rfl))
        per_file.append({"file": lf.name, "declarations": len(matches), "pure_rfl": file_rfl})

    name_counts = collections.Counter(n for _, n, _, _ in records)
    stmt_counts = collections.Counter(s for _, _, s, _ in records)
    total_decl = len(records)
    distinct_names = len(name_counts)
    distinct_stmts = len(stmt_counts)
    pure_rfl = sum(1 for _, _, _, r in records if r)

    return {
        "lean_modules": len(lean_files),
        "total_theorem_declarations": total_decl,
        "distinct_theorem_names": distinct_names,
        "distinct_theorem_statements": distinct_stmts,
        "cross_file_duplicate_statements": total_decl - distinct_stmts,
        "pure_rfl_declarations": pure_rfl,
        "per_file": per_file,
    }


def main() -> int:
    data = census()
    if "--json" in sys.argv:
        print(json.dumps(data, indent=2))
    else:
        print(f"Lean 4 Modules:                   {data['lean_modules']}")
        print(f"Total theorem/lemma declarations: {data['total_theorem_declarations']}")
        print(f"Distinct theorem names:           {data['distinct_theorem_names']}")
        print(f"Distinct theorem statements:      {data['distinct_theorem_statements']}")
        print(f"Cross-file duplicate statements:  {data['cross_file_duplicate_statements']}")
        print(f"Single-step rfl declarations:     {data['pure_rfl_declarations']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
