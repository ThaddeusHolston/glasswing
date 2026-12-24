"""Exact raw-byte SHA-256 weight integrity verification (DelSHA == 0)."""

from __future__ import annotations

import hashlib
from typing import Any, Tuple


def hash_model_parameters(model: Any) -> Tuple[str, int]:
    """Compute a deterministic SHA-256 digest over raw uint8 bytes of every parameter tensor."""
    import torch

    h = hashlib.sha256()
    total_params = 0
    for name, param in model.named_parameters():
        h.update(name.encode("utf-8"))
        t = param.detach().cpu().contiguous()
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
        total_params += t.numel()
    return h.hexdigest(), total_params


def verify_delsha_zero(before_hex: str, after_hex: str) -> None:
    """Raise RuntimeError if before/after full-model raw-byte digests differ."""
    if before_hex != after_hex:
        raise RuntimeError(
            f"DelSHA == 0 VIOLATION: before={before_hex[:24]} != after={after_hex[:24]}"
        )
