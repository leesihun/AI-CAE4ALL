"""
Condition-name registry for the DrivAerNet++ car families (case 2 of the
generative design optimization study).

A separate registry from ``condition_names.FEA_CONDITIONS`` and from
``drivaerml_conditions``, per SDFFlow/CLAUDE.md "Conditioning datasets beyond
DeepJEB". It writes the same ``cond_extra`` sidecar layout (the ``SIDECAR_*``
constants are re-exported from ``condition_names``).

Two CSVs ship labels for every DrivAerNet++ design, joined on the car id (the
shell file stem, e.g. ``shells/F_D_WM_WW_0864.ply`` -> ``F_D_WM_WW_0864``):

    DrivAerNetPlusPlus_Cd_8k_Updated.csv     ID, Drag_Value         (C_D)
    DrivAerNetPlusPlus_CarDesign_Areas.csv   Car Design, Frontal Area (m^2)

``DrivAerNet_ParametricData.csv`` is NOT used: it has no row for the fastback
family (F_D_WM_WW), one of the three built here. Vehicle dimensions instead come
from an optional third CSV measured on the closed shells themselves
(``car_id,length_m,width_m,height_m,wheelbase_m,track_m,clearance_m``; the shell
builder's per-part bounds: body = the part with the largest x extent, wheels =
the other four, wheelbase / track = distance between the mean wheel centres
front-rear / left-right, clearance = lowest body point above the ground plane).

Names:
    cd                  C_D label (dimensionless, identity)
    frontal_area_m2     frontal area A [m^2] (identity)
    cd_a_m2             C_D * A [m^2], the drag area (identity)
    length_m / width_m / height_m / wheelbase_m / track_m / clearance_m
                        shell dimensions [m] from the dims CSV (identity)
    family_fastback / family_estate_wwc / family_estate_ww
                        one-hot of the id prefix; for stratified splits and
                        per-family evaluation, not meant as an FM input on
                        their own
None is skewed (C_D 0.21-0.34, A 2.1-2.7 m^2), so every transform is identity.
"""

from general_modules.condition_names import (  # noqa: F401  (re-exported)
    SIDECAR_CREATED_ATTR, SIDECAR_CSV_COLUMNS_ATTR, SIDECAR_DATASET,
    SIDECAR_MISSING_ATTR, SIDECAR_MISSING_ROWS_ATTR, SIDECAR_NAMES_ATTR,
    SIDECAR_SOURCE_ATTR, SIDECAR_TRANSFORMS_ATTR,
)

FAMILIES = {
    'family_fastback': 'F_D_WM_WW_',
    'family_estate_wwc': 'E_S_WWC_WM_',
    'family_estate_ww': 'E_S_WW_WM_',
}

DRIVAERNETPP_CONDITIONS = {
    'cd': {'source': 'cd_csv', 'transform': 'identity', 'unit': 'dimensionless', 'kind': 'aero_coeff'},
    'frontal_area_m2': {'source': 'area_csv', 'transform': 'identity', 'unit': 'm2', 'kind': 'geometry'},
    'cd_a_m2': {'source': 'cd_csv*area_csv', 'transform': 'identity', 'unit': 'm2', 'kind': 'aero_area'},
}
DIM_NAMES = ('length_m', 'width_m', 'height_m', 'wheelbase_m', 'track_m', 'clearance_m')
for _name in DIM_NAMES:
    DRIVAERNETPP_CONDITIONS[_name] = {'source': 'dims_csv', 'transform': 'identity', 'unit': 'm',
                                      'kind': 'geometry'}
for _name, _prefix in FAMILIES.items():
    DRIVAERNETPP_CONDITIONS[_name] = {'source': f'id prefix {_prefix}', 'transform': 'identity',
                                      'unit': 'one_hot', 'kind': 'family'}
del _name, _prefix

assert all(name == name.lower() for name in DRIVAERNETPP_CONDITIONS)


def all_names():
    return list(DRIVAERNETPP_CONDITIONS.keys())


def describe(name):
    key = str(name).strip().lower()
    entry = DRIVAERNETPP_CONDITIONS.get(key)
    if entry is None:
        return None
    out = dict(entry)
    out['name'] = key
    return out


def to_stored(name, raw_value):
    return float(raw_value)


def from_stored(name, stored_value):
    return float(stored_value)


def car_id_from_source(source):
    """``'.../shells/F_D_WM_WW_0864.ply'`` -> ``'F_D_WM_WW_0864'``; None when empty."""
    if source is None:
        return None
    if isinstance(source, bytes):
        source = source.decode('utf-8', 'replace')
    stem = str(source).replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]
    stem = stem.rsplit('.', 1)[0] if '.' in stem else stem
    return stem or None


def value(name, car_id, cd_rows, area_rows, dims_rows=None):
    """Raw value of ``name`` for one car, NaN when its label row is missing.

    ``dims_rows`` maps car id -> {dim name: value}; needed only for ``DIM_NAMES``.
    """
    nan = float('nan')
    if name in FAMILIES:
        return 1.0 if car_id.startswith(FAMILIES[name]) else 0.0
    if name in DIM_NAMES:
        if dims_rows is None:
            raise KeyError(f'{name} needs the dims CSV')
        return float(dims_rows.get(car_id, {}).get(name, nan))
    cd = cd_rows.get(car_id, nan)
    area = area_rows.get(car_id, nan)
    if name == 'cd':
        return cd
    if name == 'frontal_area_m2':
        return area
    if name == 'cd_a_m2':
        return cd * area
    raise KeyError(name)
