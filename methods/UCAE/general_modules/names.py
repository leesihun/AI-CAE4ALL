"""Closed name table (design note 4.2, appendix A): every channel has one of these names; units SI.

The index of a name is its row in the name table E of the encoder and its row in the decoder output O_i (n_name x 3).
Append new names at the END only; never reorder (trained weights depend on the order).

Scope (2026-12-24): 3D solids (plates and beams meshed as solids), isotropic materials, static and transient
analyses, linear and nonlinear (plasticity, Neo-Hookean rubber, large deformation, contact). Stress and strain: global
components, element values averaged to the nodes, Cauchy stress, logarithmic strain, tensor shear strain (eps_xy, not
gamma_xy). Loads as traction (Pa) at the nodes of the loaded surface, never nodal forces. Shells and anisotropic
materials are out of scope; they will get new names appended at the end.
2026-12-28: six shell names appended (SHELL_CONDITION, SHELL_PHYSICS_FIELD); checkpoints with the first 48 still load.
2026-12-29: node_area and node_volume appended (MESH_CONDITION); checkpoints with the first 48 or 54 still load.
"""

_TENSOR = ("xx", "yy", "zz", "xy", "yz", "zx")
_XYZ = ("x", "y", "z")


def _vec(name):
    return [f"{name}_{c}" for c in _XYZ]


def _ten(name):
    return [f"{name}_{c}" for c in _TENSOR]


COORDINATES = ("x", "y", "z")                                                     # m, undeformed

# table A: physics field (state at time n)
PHYSICS_FIELD = tuple(
    _vec("displacement")                                                         # m
    + _vec("velocity") + _vec("acceleration")                                    # m/s, m/s^2, transient
    + _ten("stress")                                                             # Pa
    + _ten("strain")                                                             # -
    + ["equivalent_plastic_strain",                                              # -, plasticity
       "von_mises_stress"]                                                       # Pa, optional (follows from stress)
)

# table B: coordinates + condition (given for the step n -> n+1)
CONDITION = tuple(
    _vec("prescribed_displacement")                                              # m, fixed = 0, elsewhere NaN
    + _vec("traction")                                                           # Pa, loaded surface, elsewhere NaN
    + _vec("body_acceleration")                                                  # m/s^2, gravity, rotation (w^2 r)
    + ["temperature_change",                                                     # K, from the stress-free state
       "time_step",                                                              # s, transient only
       "youngs_modulus", "poisson_ratio",                                        # Pa, -  (linear elastic part)
       "thermal_expansion",                                                      # 1/K
       "density",                                                                # kg/m^3, transient
       "rayleigh_alpha", "rayleigh_beta",                                        # 1/s, s
       "yield_strength", "hardening_modulus",                                    # Pa, bilinear isotropic hardening
       "hyperelastic_c10", "hyperelastic_d1",                                    # Pa, 1/Pa, Neo-Hookean (rubber)
       "friction_coefficient"]                                                   # -, contact surface, elsewhere NaN
)

# appended 2026-12-28: shells (S4/S3, results at the mid-surface; the shell dataset of
# _typical_build/shell writes these rows in this order between the solid rows and part_id)
SHELL_CONDITION = ("shell_thickness",                                            # m, thickness of the shell at the node
                   "shell_normal_x", "shell_normal_y", "shell_normal_z")         # -, unit normal of the mid-surface
SHELL_PHYSICS_FIELD = ("von_mises_stress_top",                                   # Pa, surface on the +normal side
                       "von_mises_stress_bottom")                                # Pa, surface on the -normal side
N_NAME_SOLID = 48                                                                 # name table of models trained before
# appended 2026-12-29: how much surface and volume each node stands for, so that a model can turn traction (Pa) into force
# and body acceleration into a mass force without knowing the element size. Structural files from 12-29 carry them
# (_typical_build/area/augment.py); there sum(traction * node_area) = applied surface force.
MESH_CONDITION = ("node_area",                                                   # m^2, share of the outer surface, 0 inside
                  "node_volume")                                                 # m^3, share of the volume (NaN: surface-only data)

NAMES = list(COORDINATES + PHYSICS_FIELD + CONDITION + SHELL_CONDITION + SHELL_PHYSICS_FIELD + MESH_CONDITION)
INDEX = {name: j for j, name in enumerate(NAMES)}
N_NAME = len(NAMES)

# table A = physics field, table B = coordinates + condition (design note 2)
TABLE_A_NAMES = PHYSICS_FIELD + SHELL_PHYSICS_FIELD
TABLE_B_NAMES = COORDINATES + CONDITION + SHELL_CONDITION + MESH_CONDITION
COORDINATE_INDEX = tuple(INDEX[n] for n in COORDINATES)

assert N_NAME == 56 and len(TABLE_A_NAMES) == 25 and len(TABLE_B_NAMES) == 31 and len(set(NAMES)) == N_NAME
assert NAMES.index("friction_coefficient") == N_NAME_SOLID - 1                   # the first 48 never move


def check_checkpoint_names(names, path):
    """A checkpoint's name table must be the start of NAMES (names are only ever appended): a model trained with fewer
    names loads with its own n_name and reads every analysis that uses only those names."""
    names = list(names)
    if names != NAMES[:len(names)]:
        raise SystemExit(f"{path}: the closed name table differs from names.py")
    return len(names)

# channels that turn together when the analysis is rotated or reflected (general_modules/augment.py): vectors
# (x, y, z components) and symmetric tensors (xx yy zz xy yz zx, tensor shear). Every other name is a scalar.
VECTOR_GROUPS = (COORDINATES,) + tuple(tuple(_vec(n)) for n in (
    "displacement", "velocity", "acceleration", "prescribed_displacement", "traction", "body_acceleration"))
TENSOR_GROUPS = (tuple(_ten("stress")), tuple(_ten("strain")))
# vectors added after the tensors, so the group order of moment caches written before (vectors, then tensors) holds.
# The shell normal turns as a plain vector (n -> Q n also under a reflection: the top side stays the top side).
LATER_VECTOR_GROUPS = (SHELL_CONDITION[1:],)
