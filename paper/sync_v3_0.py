"""Import verified Flagship v3.0 signed preprint artifacts into this public GitHub repository.

Keeps double-blind anonymous review PDFs/TeX strictly out of the public signed repository.

Usage:
    python -O -B paper/sync_v3_0.py --src /path/to/glasswing_whitepaper_v3_0
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_V30_FILES = [
    "GlasswingCoreV3.lean",
    "lean_check_v3_0.log",
    "glasswing_v3_0_preprint.pdf",
    "glasswing_v3_0_preprint.tex",
    "numbers_v3_0.tex",
    "five_paradigms_attestation_v3_0.json",
]

OPTIONAL_V30_FILES = [
    "ingest_five_paradigms.py",
    "verify_bundle_v3_0.py",
    "build_v30.py",
    "fonts.conf",
    "verification_v3_0.json",
]

EXCLUDE_PUBLIC_NAMES = {
    "glasswing_v3_0_neurips_anonymous.pdf",
    "glasswing_v3_0_neurips_anonymous.tex",
    "review_checklist.tex",
    "README_REVIEW.md",
    "V30_RELEASE_NOTES_AND_EVIDENCE_LEDGER.md",
}


def _scrub_local_paths(text: str, src: Path) -> str:
    """Replace local workspace paths derived from `src` with portable repo-relative paths."""
    src_str = str(src)
    parent_str = str(src.parent)
    replacements = [
        (src_str + "\\verified_", "./verified_"),
        (src_str, "./paper/v3_0"),
        (parent_str + "\\glasswing_lab", "./results"),
        (parent_str + "\\.venv\\Scripts\\python.exe", "python"),
        (parent_str + "\\", "./"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync verified v3.0 signed preprint into standalone Glasswing repo.")
    parser.add_argument("--src", required=True, help="Path to verified glasswing_whitepaper_v3_0 output directory.")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    if not src.is_dir():
        raise RuntimeError(f"Source directory not found: {src}")

    missing = [fn for fn in REQUIRED_V30_FILES if not (src / fn).is_file()]
    if missing:
        raise RuntimeError(f"Missing required v3.0 deliverables in {src}: {missing}")

    dst_v30 = REPO_ROOT / "paper" / "v3_0"
    dst_v30.mkdir(parents=True, exist_ok=True)

    # Remove any excluded anonymous-review files if previously present
    for ex in EXCLUDE_PUBLIC_NAMES:
        p = dst_v30 / ex
        if p.exists():
            p.unlink()

    # Copy Lean v3 kernel to lean/
    shutil.copy2(src / "GlasswingCoreV3.lean", REPO_ROOT / "lean" / "GlasswingCoreV3.lean")
    shutil.copy2(src / "lean_check_v3_0.log", dst_v30 / "lean_check_v3_0.log")

    # Copy ALL shared .tex and .sty sources (excluding anonymous wrapper/checklist)
    tex_count = 0
    for f in sorted(src.iterdir()):
        if f.is_file() and f.suffix.lower() in (".tex", ".sty") and f.name not in EXCLUDE_PUBLIC_NAMES:
            shutil.copy2(f, dst_v30 / f.name)
            tex_count += 1

    # Copy signed preprint PDF & attestation JSON
    for fn in REQUIRED_V30_FILES:
        if fn in ("GlasswingCoreV3.lean", "lean_check_v3_0.log") or fn.endswith(".tex"):
            continue
        shutil.copy2(src / fn, dst_v30 / fn)

    for fn in OPTIONAL_V30_FILES:
        if (src / fn).is_file():
            dst_file = dst_v30 / fn
            if fn.endswith((".md", ".py", ".log")):
                raw = (src / fn).read_text(encoding="utf-8")
                dst_file.write_text(_scrub_local_paths(raw, src), encoding="utf-8", newline="\n")
            else:
                shutil.copy2(src / fn, dst_file)

    print(f"[SYNC] Imported verified v3.0 signed preprint, {tex_count} TeX/sty sources, and GlasswingCoreV3.lean")
    print("[SYNC] Regenerating MANIFEST.sha256 and running full verify_repo.py gate...")

    rc1 = subprocess.run([sys.executable, "-O", "-B", str(REPO_ROOT / "verify_repo.py"), "--write-manifest"], cwd=REPO_ROOT).returncode
    if rc1 != 0:
        raise RuntimeError(f"Manifest generation failed with exit code {rc1}")

    rc2 = subprocess.run([sys.executable, "-O", "-B", str(REPO_ROOT / "verify_repo.py")], cwd=REPO_ROOT).returncode
    if rc2 != 0:
        raise RuntimeError(f"Repository verification failed with exit code {rc2}")

    print("[SYNC PASS] Standalone repository is cleanly synced (signed preprint only) and ready to mint!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
