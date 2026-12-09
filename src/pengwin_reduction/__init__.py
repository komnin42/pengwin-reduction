"""Tools for synthetic fracture generation and reduction planning."""

from .case_generation_3d import (
    FractureConfig,
    derive_case_seed,
    discover_template_masks,
    generate_batch,
    generate_single_case,
)

__all__ = [
    "FractureConfig",
    "derive_case_seed",
    "discover_template_masks",
    "generate_batch",
    "generate_single_case",
]
__version__ = "0.1.0"
