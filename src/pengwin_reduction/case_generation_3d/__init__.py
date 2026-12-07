"""Generate reproducible synthetic fractures (3D cases) from binary NIfTI bone masks.

The pipeline deliberately separates the medical-image representation from the
mesh representation:

1. Load a binary NIfTI mask and keep its largest connected component.
2. Recursively split the bone with random, gently undulating planes until the
   requested number of connected fragments exists.
3. Convert each fragment to a mesh in NIfTI world coordinates (millimetres).
4. Keep the largest fragment as an anchor and rigidly displace the others.
5. Export a PENGWIN-style OBJ and the inverse transforms needed to reconstruct
   the intact bone.

This is a data-generation baseline, not a biomechanical fracture simulator.
Every result is validated and its random seed and parameters are recorded.
"""

from .batch_generator import derive_case_seed, generate_batch
from .displacement_sampler import load_clinical_displacements, sample_fragment_displacements
from .fracture_config import FractureConfig, PelvisConfig
from .fragment_label_checker import validate_fragment_labels
from .mask_reader import clean_mask, discover_pelvis_samples, discover_template_masks, load_nifti_mask
from .mask_splitter import split_mask_into_fragments
from .mesh_builder import Mesh, labels_to_meshes, mesh_topology
from .overlap_free_displacement_sampler import away_from_neighbour_directions, contact_pivots, find_start_overlaps
from .case_writer import write_multi_object_obj
from .pelvis_batch_generator import generate_pelvis_batch
from .pelvis_case_generator import generate_pelvis_case
from .single_case_generator import generate_single_case
