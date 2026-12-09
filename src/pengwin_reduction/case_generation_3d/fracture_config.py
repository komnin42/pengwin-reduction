"""Settings of the 3D generator: one bone (FractureConfig) and a whole pelvis (PelvisConfig)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FractureConfig:
    """Parameters controlling fracture geometry and fragment displacement."""

    n_fragments: int | None = None
    min_fragments: int = 3
    max_fragments: int = 5
    min_fragment_voxels: int = 1_000
    min_fragment_fraction: float = 0.06
    split_quantile_min: float = 0.32
    split_quantile_max: float = 0.68
    split_attempts_per_fragment: int = 80
    roughness_mm: float = 2.0
    roughness_waves: int = 4
    roughness_wavelength_min_mm: float = 10.0
    roughness_wavelength_max_mm: float = 28.0
    max_rotation_deg: float = 12.0
    translation_min_mm: float = 4.0
    translation_max_mm: float = 12.0
    tangential_jitter_mm: float = 2.0
    keep_largest_fixed: bool = True
    # How far the fragments are moved:
    #   "uniform":  rotation up to max_rotation_deg and a shift of translation_min_mm..translation_max_mm
    #   "clinical": every fragment gets the (rotation, movement) of a real moving fragment from the
    #               170 clinical PENGWIN cases (see clinical_displacements.json)
    displacement_model: str = "uniform"
    clinical_displacements_file: str | None = None  # None = clinical_displacements.json next to this file
    rotation_scale: float = 1.0  # set by the overlap tries (step 3) to make the clinical rotation smaller
    # Start overlap check: if moved fragments stick into each other, they are moved again.
    # The tries go in three steps, from "change as little as possible" to "change more":
    #   1. full_rotation_attempts:  new random draw, same rotation, same outward direction
    #   2. away_direction_attempts: same rotation, but push each fragment away from its neighbours
    #   3. the rest:                away from neighbours AND a smaller rotation (x retry_rotation_scale each try)
    max_displacement_attempts: int = 15  # how many tries in total before the case counts as failed
    full_rotation_attempts: int = 5      # step 1 tries (the first one is the original draw)
    away_direction_attempts: int = 5     # step 2 tries
    retry_rotation_scale: float = 0.8    # step 3: max rotation x 0.8 each try (12 -> 9.6 -> 7.7 deg ...)
    overlap_tolerance_mm: float = 2.0    # deeper than this inside the other fragment = overlap (proposal: 2 mm)
    overlap_min_points: int = 3          # at least this many such points (same rule as collision_detection_3d)

    def __post_init__(self) -> None:
        if not 2 <= self.min_fragments <= self.max_fragments:
            raise ValueError("Expected 2 <= min_fragments <= max_fragments")
        if self.n_fragments is not None and not self.min_fragments <= self.n_fragments <= self.max_fragments:
            raise ValueError("n_fragments must lie between min_fragments and max_fragments")
        if self.min_fragment_voxels < 1:
            raise ValueError("min_fragment_voxels must be positive")
        if not 0.0 < self.min_fragment_fraction < 0.5:
            raise ValueError("min_fragment_fraction must lie between 0 and 0.5")
        if not 0.0 < self.split_quantile_min < self.split_quantile_max < 1.0:
            raise ValueError("Split quantiles must satisfy 0 < min < max < 1")
        if self.split_attempts_per_fragment < 1:
            raise ValueError("split_attempts_per_fragment must be positive")
        if self.roughness_mm < 0 or self.roughness_waves < 1:
            raise ValueError("Roughness must be non-negative and use at least one wave")
        if not 0 < self.roughness_wavelength_min_mm <= self.roughness_wavelength_max_mm:
            raise ValueError("Invalid roughness wavelength interval")
        if self.max_rotation_deg < 0:
            raise ValueError("max_rotation_deg must be non-negative")
        if not 0 <= self.translation_min_mm <= self.translation_max_mm:
            raise ValueError("Invalid translation interval")
        if self.tangential_jitter_mm < 0:
            raise ValueError("tangential_jitter_mm must be non-negative")
        if self.displacement_model not in ("uniform", "clinical"):
            raise ValueError('displacement_model must be "uniform" or "clinical"')
        if not 0.0 <= self.rotation_scale <= 1.0:
            raise ValueError("rotation_scale must lie in [0, 1]")
        if self.max_displacement_attempts < 1:
            raise ValueError("max_displacement_attempts must be positive")
        if self.full_rotation_attempts < 1 or self.away_direction_attempts < 0:
            raise ValueError("full_rotation_attempts must be positive, away_direction_attempts non-negative")
        if not 0.0 < self.retry_rotation_scale <= 1.0:
            raise ValueError("retry_rotation_scale must lie in (0, 1]")
        if self.overlap_tolerance_mm < 0 or self.overlap_min_points < 1:
            raise ValueError("Invalid overlap check settings")

    def choose_fragment_count(self, rng: np.random.Generator) -> int:
        if self.n_fragments is not None:
            return self.n_fragments
        return int(rng.integers(self.min_fragments, self.max_fragments + 1))


# ------------------------------------------------------------------ whole pelvis
# A whole pelvis = the three bones of one sample (sacrum SA, left ilium LI, right
# ilium RI) in one case. Each bone is cut with the same generator as above, then
# all pieces are moved together. The README of the PENGWIN simulation data says the
# bones of one sample can be combined; they are in the same world coordinates (mm).

PELVIS_BONES = ("SA", "LI", "RI")


# Fragment ids like in PENGWIN: 1-100 sacrum, 101-200 left ilium, 201-300 right ilium.
PELVIS_ID_OFFSETS = {"SA": 0, "LI": 100, "RI": 200}


@dataclass(frozen=True)
class PelvisConfig:
    """How many pieces a whole pelvis gets (the cutting itself uses FractureConfig)."""

    min_fragments: int = 4           # pieces in the whole pelvis, at least
    max_fragments: int = 8           # ... and at most
    max_sacrum_fragments: int = 2    # the sacrum is hard to cut, so it gets 1-2 pieces
    max_fragments_per_bone: int = 4  # each ilium gets 1-4 pieces

    def __post_init__(self) -> None:
        if not 3 <= self.min_fragments <= self.max_fragments:
            raise ValueError("Expected 3 <= min_fragments <= max_fragments")
        if not 1 <= self.max_sacrum_fragments <= self.max_fragments_per_bone:
            raise ValueError("Expected 1 <= max_sacrum_fragments <= max_fragments_per_bone")
        if self.max_fragments > self.max_sacrum_fragments + 2 * self.max_fragments_per_bone:
            raise ValueError("max_fragments is more than the bones can give")
