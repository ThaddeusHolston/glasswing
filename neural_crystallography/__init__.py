"""Neural Crystallography — Core verification utilities (DelSHA == 0)."""

from .delsha import hash_model_parameters, verify_delsha_zero

__version__ = "6.3.0"
__all__ = [
    "__version__",
    "hash_model_parameters",
    "verify_delsha_zero",
]
