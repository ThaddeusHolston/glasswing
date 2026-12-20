"""Shared write confinement. Import before third party packages."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def permit(path):
    if isinstance(path,int) or path is None or os.fsdecode(path).lower()==os.devnull:
        return
    if not Path(os.fsdecode(path)).resolve().is_relative_to(ROOT):
        raise PermissionError("write beyond bundle: "+str(path))

def audit(event, args):
    if event=="open":
        path, mode, flags=args
        if (mode and any(c in mode for c in "wax+")) or flags & (os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREAT|os.O_TRUNC):
            permit(path)
    elif event in ("os.remove","os.mkdir","os.rmdir","os.utime","os.truncate","os.chmod","os.chown","os.chdir"):
        permit(args[0])
    elif event in ("os.rename","os.link","os.symlink"):
        permit(args[0])
        permit(args[1])
    elif event in ("os.system","os.startfile"):
        raise PermissionError(event)

sys.addaudithook(audit)
os.environ.update(TEMP=str(ROOT),TMP=str(ROOT),TMPDIR=str(ROOT),HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",TOKENIZERS_PARALLELISM="false",
    OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="4",OMP_NUM_THREADS="4",
    TORCHINDUCTOR_CACHE_DIR=str(ROOT/"compiler_cache"))
sys.dont_write_bytecode=True

def check(ok,message):
    if not ok:
        raise RuntimeError(message)
