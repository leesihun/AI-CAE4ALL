"""Closed name table (design note 4.2, appendix A): every channel has one of these names; units SI.

The index of a name is its row in the name table E of the encoder and its row in the decoder output O_i (n_name x 3).
Append new names at the END only; never reorder (trained weights depend on the order).

Scope (2026-12-24): 3D solids (plates and beams meshed as solids), isotropic materials, static and transient
analyses, linear and nonlinear (plasticity, Neo-Hookean rubber, large deformation, contact). Stress and strain: global
components, element values averaged to the nodes, Cauchy stress, logarithmic strain, tensor shear strain (eps_xy, not
gamma_xy). Loads as traction (Pa) at the nodes of the loaded surface, never nodal forces. Shells and anisotropic
materials are out of scope; they will get new names appended at the end.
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

NAMES = list(COORDINATES + PHYSICS_FIELD + CONDITION)
INDEX = {name: j for j, name in enumerate(NAMES)}
N_NAME = len(NAMES)

# table A = physics field, table B = coordinates + condition (design note 2)
TABLE_A_NAMES = PHYSICS_FIELD
TABLE_B_NAMES = COORDINATES + CONDITION
COORDINATE_INDEX = tuple(INDEX[n] for n in COORDINATES)

assert N_NAME == 48 and len(PHYSICS_FIELD) == 23 and len(TABLE_B_NAMES) == 25 and len(set(NAMES)) == N_NAME

# channels that turn together when the analysis is rotated or reflected (general_modules/augment.py): vectors
# (x, y, z components) and symmetric tensors (xx yy zz xy yz zx, tensor shear). Every other name is a scalar.
VECTOR_GROUPS = (COORDINATES,) + tuple(tuple(_vec(n)) for n in (
    "displacement", "velocity", "acceleration", "prescribed_displacement", "traction", "body_acceleration"))
TENSOR_GROUPS = (tuple(_ten("stress")), tuple(_ten("strain")))
