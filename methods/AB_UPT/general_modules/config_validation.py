"""Centralized config validation for the AB-UPT runtime.

Entry points:
    validate_config(config, source)      -- static checks; called by load_config on every parse,
                                            before any dataset load (also on a checkpoint's model_config).
    validate_temporal_contract(config)   -- called once num_timesteps is known; enforces
                                            input_var == output_var for T > 1.
    validate_checkpoint(checkpoint)      -- schema of a checkpoint written by training_profiles/setup.py.

ai_cae4all/specs/ab_upt.py mirrors these rules for the launcher; keep the two in step.
"""

import os

from general_modules.time_integration import AR_RT, resolve_time_integration

VALID_MODES = {'train', 'inference'}
VALID_COORDINATE_NORMALIZATIONS = {'centered_isotropic', 'bbox'}
VALID_OPTIMIZERS = {'adamw', 'lion'}
VALID_NEIGHBOR_SELECTIONS = {'nearest', 'index'}

# MeshGraphNets-only architecture/preprocessing keys and Transolver-only model keys. Their presence means a config
# of another method was passed by mistake; failing loudly beats silently ignoring a switch the user thought active.
MGN_ARCHITECTURE_KEYS = {
    'edge_var', 'message_passing_num', 'mp_per_level', 'coarsening_type',
    'voronoi_clusters', 'multiscale_levels', 'world_radius_multiplier',
    'world_max_num_neighbors', 'world_edge_backend', 'coarse_world_edges',
}
TRANSOLVER_ONLY_KEYS = {
    'slice_num', 'attention_kernel', 'chunk_size', 'amortized_training', 'amortized_cache_nodes',
    'amortized_query_nodes', 'infer_mode', 'temperature_init', 'temperature_min', 'temperature_max',
    'parallel_mode', 'dropout', 'use_world_edges', 'use_multiscale',
}

# Required in a training config (an inference config takes them from the checkpoint).
TRAIN_ARCHITECTURE_KEYS = ('latent_dim', 'num_layers', 'num_heads')


def _format_list(values):
    return ', '.join(sorted(str(v) for v in values))


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value):
    """A config number: int, float or a string like '1e-4' (the parser keeps those as strings)."""
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _check_int(config, source, key, minimum):
    if key in config:
        value = config[key]
        if not _is_int(value) or value < minimum:
            raise ValueError(f"{source}: {key} must be an integer >= {minimum}, got {value!r}")


def _check_branch_counts(config, source, key, branches):
    """anchor_nodes / query_nodes / anchor_infer_nodes: one integer >= 0, or one per branch [surface, volume]."""
    if key not in config:
        return
    values = _as_list(config[key])
    if not values or any(not _is_int(v) or v < 0 for v in values):
        raise ValueError(f"{source}: {key} must be an integer >= 0 (or one per branch), got {config[key]!r}")
    if len(values) not in (1, branches):
        raise ValueError(
            f"{source}: {key} has {len(values)} values; give one (every branch) or one per branch "
            f"({branches}: surface, volume)")


def validate_config(config, source='configuration', check_paths=True):
    """Static validation: no dataset access, safe to run immediately after parsing. `check_paths` False skips
    the existence checks of the input files (structural checks only)."""
    mode = str(config.get('mode', '')).lower()
    if 'mode' in config and mode not in VALID_MODES:
        raise ValueError(f"{source}: mode must be one of {sorted(VALID_MODES)}, got '{mode}'")

    model_name = str(config.get('model', '')).lower()
    if 'model' in config and model_name != 'ab_upt':
        raise ValueError(f"{source}: model must be 'ab_upt', got '{model_name}'")

    if 'train_ratio' in config:
        from general_modules.grouped_split import split_ratios
        try:
            split_ratios(config)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{source}: train_ratio must be a number in (0, 1], got {config['train_ratio']!r}"
            ) from exc

    foreign = (MGN_ARCHITECTURE_KEYS | TRANSOLVER_ONLY_KEYS).intersection(config.keys())
    if foreign:
        raise ValueError(
            f"{source} contains MeshGraphNets- or Transolver-only keys that AB-UPT does not support: "
            f"{_format_list(foreign)}. Remove them rather than relying on them being silently ignored "
            f"(multi-GPU training is DDP whenever gpu_ids lists several devices).")

    if mode == 'train':
        missing = [k for k in TRAIN_ARCHITECTURE_KEYS if k not in config]
        if missing:
            raise ValueError(f"{source}: training needs {_format_list(missing)}")

    coord_norm = config.get('coordinate_normalization', 'centered_isotropic')
    if coord_norm not in VALID_COORDINATE_NORMALIZATIONS:
        raise ValueError(
            f"{source}: coordinate_normalization must be one of {sorted(VALID_COORDINATE_NORMALIZATIONS)}, "
            f"got '{coord_norm}'")
    if 'coordinate_scale' in config:
        scale = _number(config['coordinate_scale'])
        if scale is None or scale <= 0:
            raise ValueError(f"{source}: coordinate_scale must be a number > 0, got {config['coordinate_scale']!r}")

    # --- architecture (only the keys present, so this also checks a checkpoint's model_config) ---
    for key in ('latent_dim', 'num_layers', 'num_heads', 'mlp_ratio', 'geometry_neighbors', 'geometry_blocks'):
        _check_int(config, source, key, 1)
    for key in ('geometry_supernodes', 'cross_branch_blocks', 'branch_specific_blocks', 'infer_chunk_size',
                'positional_features', 'max_train_batches', 'max_val_batches'):
        _check_int(config, source, key, 0)
    if 'latent_dim' in config and 'num_heads' in config:
        dim, heads = config['latent_dim'], config['num_heads']
        if dim % heads != 0:
            raise ValueError(f"{source}: latent_dim ({dim}) must be divisible by num_heads ({heads})")
        if dim // heads < 6:
            raise ValueError(
                f"{source}: latent_dim / num_heads = {dim // heads} is too small for 3D rotary embeddings "
                f"(each head needs >= 6 channels)")
    radius = 0.0
    if 'geometry_radius' in config:
        radius = _number(config['geometry_radius'])
        if radius is None or radius < 0:
            raise ValueError(f"{source}: geometry_radius must be a number >= 0, got {config['geometry_radius']!r}")
    selection = config.get('geometry_neighbor_selection', 'nearest')
    if selection not in VALID_NEIGHBOR_SELECTIONS:
        raise ValueError(
            f"{source}: geometry_neighbor_selection must be one of {sorted(VALID_NEIGHBOR_SELECTIONS)}, "
            f"got {selection!r}")
    if selection == 'index' and not radius:
        raise ValueError(
            f"{source}: geometry_neighbor_selection 'index' (the first geometry_neighbors points within the radius, "
            f"in point order) needs geometry_radius > 0")
    for key in ('decoder_norm', 'use_node_types'):
        if key in config and not isinstance(config[key], bool):
            raise ValueError(f"{source}: {key} must be true or false, got {config[key]!r}")

    surface = config.get('surface_node_types')
    branches = 1
    if surface is not None:
        values = _as_list(surface)
        if not values or any(not _is_int(v) for v in values):
            raise ValueError(f"{source}: surface_node_types must be node-type values (integers), got {surface!r}")
        if config.get('use_node_types', False) is not True:
            raise ValueError(
                f"{source}: surface_node_types reads the node-type row (the last row), so it needs "
                f"use_node_types True")
        branches = 2
    for key in ('anchor_nodes', 'query_nodes', 'anchor_infer_nodes'):
        _check_branch_counts(config, source, key, branches)

    cross = config.get('cross_branch_blocks', 0)
    specific = config.get('branch_specific_blocks', 0)
    if branches == 1 and (cross or specific):
        raise ValueError(
            f"{source}: cross_branch_blocks / branch_specific_blocks need two branches; set surface_node_types "
            f"or leave them at 0")
    if 'num_layers' in config and _is_int(cross) and _is_int(specific):
        layers = config['num_layers']
        if 2 * cross > layers or specific > layers - 2 * cross:
            raise ValueError(
                f"{source}: num_layers {layers} has no room for {cross} cross-branch block(s) (each a self + a "
                f"cross-branch block) and {specific} branch-specific self-attention block(s) after them")

    scheme = resolve_time_integration(config)                    # raises on an unknown scheme
    query = [v for v in _as_list(config.get('query_nodes', 0)) if _is_int(v)]
    if scheme == AR_RT and any(query):
        raise ValueError(
            f"{source}: query_nodes must be 0 under time_integration 'ar_rt': the rollout feeds the whole "
            f"predicted state back, so every non-anchor node is evaluated as a query anyway")
    anchors = [v for v in _as_list(config.get('anchor_nodes', 4096)) if _is_int(v)]
    if any(q > 0 for q in query) and len(anchors) == 1 and anchors[0] == 0:
        raise ValueError(
            f"{source}: query_nodes > 0 needs anchor_nodes > 0 (anchor_nodes 0 makes every node an anchor)")

    optimizer = str(config.get('optimizer', 'adamw')).lower()
    if optimizer not in VALID_OPTIMIZERS:
        raise ValueError(f"{source}: optimizer must be one of {sorted(VALID_OPTIMIZERS)}, got '{optimizer}'")
    if 'min_learningr' in config:
        lr_min = _number(config['min_learningr'])
        if lr_min is None or lr_min < 0:
            raise ValueError(f"{source}: min_learningr must be a number >= 0, got {config['min_learningr']!r}")

    cond_var = config.get('cond_var')
    if cond_var is not None and (not _is_int(cond_var) or cond_var < 0):
        raise ValueError(f"{source}: cond_var must be a non-negative integer, got {cond_var!r}")

    output_var = config.get('output_var')
    loss_weights = config.get('feature_loss_weights')
    if output_var is not None and loss_weights is not None:
        loss_weights = _as_list(loss_weights)
        if len(loss_weights) != output_var:
            raise ValueError(
                f"{source}: feature_loss_weights has {len(loss_weights)} entries, "
                f"expected output_var={output_var}")

    # --- path existence, mode-dependent ---
    if not check_paths:
        return
    if mode == 'train':
        dataset_dir = config.get('dataset_dir')
        if dataset_dir and not os.path.exists(dataset_dir):
            raise FileNotFoundError(f"{source}: dataset_dir does not exist: {dataset_dir}")
    elif mode == 'inference':
        modelpath = config.get('modelpath')
        if modelpath and not os.path.exists(modelpath):
            raise FileNotFoundError(f"{source}: modelpath does not exist: {modelpath}")
        infer_dataset = config.get('infer_dataset')
        if infer_dataset and not os.path.exists(infer_dataset):
            raise FileNotFoundError(f"{source}: infer_dataset does not exist: {infer_dataset}")


def validate_temporal_contract(config):
    """Called once num_timesteps is known (after dataset load).

    Temporal (T > 1) autoregressive datasets require input_var == output_var: the delta target is computed as
    state[t+1, :output_var] - state[t, :input_var]. `cond_var` rows are input-only and static across the unroll,
    so they are outside this constraint.
    """
    num_timesteps = config.get('num_timesteps')
    if num_timesteps is not None and num_timesteps > 1:
        input_var = config.get('input_var')
        output_var = config.get('output_var')
        if input_var != output_var:
            raise ValueError(
                f"Temporal dataset (num_timesteps={num_timesteps}) requires "
                f"input_var == output_var, got input_var={input_var}, output_var={output_var}"
            )


def validate_checkpoint(checkpoint, source='checkpoint'):
    """Reject checkpoints missing required schema, or from an incompatible model."""
    required = ('model_state_dict', 'normalization', 'model_config')
    missing = [k for k in required if k not in checkpoint]
    if missing:
        raise ValueError(f"{source} is missing required keys: {_format_list(missing)}")

    model_config = checkpoint.get('model_config', {})
    if isinstance(model_config, dict):
        validate_config(model_config, f"{source} model_config")

    if checkpoint.get('checkpoint_version') is None:
        raise ValueError(
            f"{source} has no checkpoint_version; refusing to guess metadata for an "
            f"unversioned or foreign checkpoint."
        )
