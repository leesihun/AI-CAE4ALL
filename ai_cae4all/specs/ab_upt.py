from __future__ import annotations

from pathlib import Path

from ..diagnostics import Severity
from .base import (
    MethodSpec,
    PathKind,
    PathRule,
    RESUME_KEYS,
    SPLIT_KEYS,
    SpecValidationContext,
    as_list,
    integer,
    numeric,
    validate_common_values,
    validate_nonnegative_int_fields,
    validate_positive_fields,
    validate_resume,
)


# Every key methods/AB_UPT reads. Mirrors AB_UPT/general_modules/config_validation.py.
AB_UPT_KEYS = frozenset(
    {
        "split_group_attr",
        "model", "mode", "gpu_ids", "log_file_dir", "modelpath",
        "dataset_dir", "infer_dataset", "inference_output_dir", "infer_timesteps",
        "split_seed", "input_var", "output_var", "cond_var", "feature_loss_weights",
        "positional_features", "use_node_types", "coordinate_normalization", "coordinate_scale",
        # Transformer (Transolver's names for the shared things).
        "latent_dim", "num_layers", "num_heads", "mlp_ratio", "small_output_init",
        # Anchor attention.
        "anchor_nodes", "query_nodes", "anchor_infer_nodes", "infer_chunk_size",
        # Geometry encoder (supernode pooling + Transformer); off with geometry_supernodes 0.
        "geometry_supernodes", "geometry_radius", "geometry_neighbors", "geometry_blocks",
        "geometry_neighbor_selection",
        # Surface / volume branches from the node-type row; one branch when surface_node_types is unset.
        "surface_node_types", "cross_branch_blocks", "branch_specific_blocks", "decoder_norm",
        # Optimization (optimizer lion + EMA = the paper's recipe).
        "optimizer", "training_epochs", "batch_size", "learningr", "min_learningr", "weight_decay",
        "warmup_epochs", "num_workers", "prefetch_factor", "grad_accum_steps", "max_grad_norm",
        "std_noise", "noise_gamma",
        # Time integration: ar_ot or ar_rt.
        "time_integration",
        "augment_geometry", "use_amp", "use_checkpointing", "use_ema", "ema_decay",
        "use_compile", "val_interval", "test_interval", "test_max_batches",
        "test_batch_idx", "write_preprocessing",
        "max_train_batches", "max_val_batches", "display_trainset",
        "display_testset", "plot_feature_idx",
        "write_test_predictions", "use_parallel_stats",
    }
)

# Keys of other mesh methods the native validator rejects outright (a Transolver or MeshGraphNets config passed by
# mistake). Known to the spec so they get one clear error instead of an unknown-key warning.
AB_UPT_FOREIGN_KEYS = frozenset(
    {
        "edge_var", "message_passing_num", "mp_per_level", "coarsening_type",
        "voronoi_clusters", "multiscale_levels", "world_radius_multiplier",
        "world_max_num_neighbors", "world_edge_backend", "coarse_world_edges",
        "slice_num", "attention_kernel", "chunk_size", "amortized_training", "amortized_cache_nodes",
        "amortized_query_nodes", "infer_mode", "temperature_init", "temperature_min", "temperature_max",
        "parallel_mode", "dropout", "use_world_edges", "use_multiscale",
    }
)

COORDINATE_NORMALIZATIONS = ("centered_isotropic", "bbox")
OPTIMIZERS = ("adamw", "lion")
NEIGHBOR_SELECTIONS = ("nearest", "index")


def _branch_counts(ctx: SpecValidationContext, name: str, branches: int) -> None:
    if name not in ctx.values:
        return
    values = as_list(ctx.values[name])
    if not values or any(integer(v) is None or integer(v) < 0 for v in values):
        ctx.add("ABUPT-ANCHOR-001", Severity.ERROR,
                f"{name} must be an integer >= 0, or one per branch (surface, volume).", field_name=name)
    elif len(values) not in (1, branches):
        ctx.add("ABUPT-ANCHOR-002", Severity.ERROR,
                f"{name} has {len(values)} values; give one, or one per branch ({branches}).", field_name=name)


def validate_ab_upt(ctx: SpecValidationContext) -> None:
    validate_common_values(ctx)
    values = ctx.values
    if ctx.mode == "train":
        for name in ("latent_dim", "num_layers", "num_heads"):
            if name not in values:
                ctx.add("ABUPT-REQ", Severity.ERROR, f"{name} is required for AB-UPT training.", field_name=name)

    validate_positive_fields(ctx, ("latent_dim", "num_layers", "num_heads", "mlp_ratio", "geometry_neighbors",
                                   "geometry_blocks", "coordinate_scale"), "ABUPT-POSITIVE")
    latent = integer(values.get("latent_dim"))
    heads = integer(values.get("num_heads"))
    if latent is not None and heads is not None and heads > 0:
        if latent % heads != 0:
            ctx.add("ABUPT-HEADS-001", Severity.ERROR,
                    f"latent_dim ({latent}) must be divisible by num_heads ({heads}).", field_name="num_heads")
        elif latent // heads < 6:
            ctx.add("ABUPT-HEADS-002", Severity.ERROR,
                    f"latent_dim / num_heads = {latent // heads}: each head needs >= 6 channels for 3D rotary "
                    f"embeddings.", field_name="num_heads")
    validate_nonnegative_int_fields(
        ctx,
        ("geometry_supernodes", "cross_branch_blocks", "branch_specific_blocks", "infer_chunk_size",
         "positional_features", "max_train_batches", "max_val_batches"),
        "ABUPT-INT-VALUE",
    )
    radius = 0.0
    if "geometry_radius" in values:
        radius = numeric(values["geometry_radius"])
        if radius is None or radius < 0:
            ctx.add("ABUPT-GEOM-001", Severity.ERROR,
                    "geometry_radius must be a number >= 0 (0 = the geometry_neighbors nearest points).",
                    field_name="geometry_radius")
    selection = str(values.get("geometry_neighbor_selection", "nearest")).lower()
    if selection not in NEIGHBOR_SELECTIONS:
        ctx.add("ABUPT-GEOM-002", Severity.ERROR, "geometry_neighbor_selection must be nearest or index.",
                field_name="geometry_neighbor_selection")
    elif selection == "index" and not radius:
        ctx.add("ABUPT-GEOM-003", Severity.ERROR,
                "geometry_neighbor_selection index (the first geometry_neighbors points within the radius, in point "
                "order) needs geometry_radius > 0.", field_name="geometry_neighbor_selection")
    for name in ("decoder_norm", "use_node_types"):
        if name in values and not isinstance(values[name], bool):
            ctx.add("ABUPT-BOOL", Severity.ERROR, f"{name} must be true or false.", field_name=name)

    branches = 1
    if values.get("surface_node_types") is not None:
        types = as_list(values["surface_node_types"])
        if not types or any(integer(v) is None for v in types):
            ctx.add("ABUPT-BRANCH-001", Severity.ERROR,
                    "surface_node_types must list node-type values (integers).", field_name="surface_node_types")
        if values.get("use_node_types", False) is not True:
            ctx.add("ABUPT-BRANCH-002", Severity.ERROR,
                    "surface_node_types reads the node-type row, so it needs use_node_types True.",
                    field_name="surface_node_types")
        branches = 2
    for name in ("anchor_nodes", "query_nodes", "anchor_infer_nodes"):
        _branch_counts(ctx, name, branches)

    cross = integer(values.get("cross_branch_blocks", 0)) or 0
    specific = integer(values.get("branch_specific_blocks", 0)) or 0
    if branches == 1 and (cross or specific):
        ctx.add("ABUPT-BRANCH-003", Severity.ERROR,
                "cross_branch_blocks / branch_specific_blocks need two branches (set surface_node_types).",
                field_name="cross_branch_blocks" if cross else "branch_specific_blocks")
    layers = integer(values.get("num_layers"))
    if layers is not None and (2 * cross > layers or specific > layers - 2 * cross):
        ctx.add("ABUPT-BRANCH-004", Severity.ERROR,
                f"num_layers {layers} has no room for {cross} cross-branch block(s) (a self + a cross-branch "
                f"block each) and {specific} branch-specific self-attention block(s) after them.",
                field_name="num_layers")

    scheme = str(values.get("time_integration", "ar_ot")).lower().replace("-", "_").replace(" ", "_")
    scheme = {"arot": "ar_ot", "arrt": "ar_rt"}.get(scheme, scheme)
    if scheme not in {"ar_ot", "ar_rt"}:
        ctx.add("ABUPT-TIME-001", Severity.ERROR, "time_integration must be ar_ot or ar_rt.",
                field_name="time_integration")
    queries = [integer(v) or 0 for v in as_list(values.get("query_nodes", 0))]
    if scheme == "ar_rt" and any(queries):
        ctx.add("ABUPT-TIME-002", Severity.ERROR,
                "query_nodes must be 0 under time_integration ar_rt: every non-anchor node is evaluated "
                "anyway, because the rollout feeds the whole predicted state back.", field_name="query_nodes")
    anchors = as_list(values.get("anchor_nodes", 4096))
    if any(queries) and len(anchors) == 1 and integer(anchors[0]) == 0:
        ctx.add("ABUPT-ANCHOR-003", Severity.ERROR,
                "query_nodes > 0 needs anchor_nodes > 0 (anchor_nodes 0 makes every node an anchor).",
                field_name="query_nodes")

    if str(values.get("coordinate_normalization", "centered_isotropic")).lower() not in COORDINATE_NORMALIZATIONS:
        ctx.add("ABUPT-COORD-001", Severity.ERROR,
                "coordinate_normalization must be centered_isotropic or bbox.", field_name="coordinate_normalization")
    if str(values.get("optimizer", "adamw")).lower() not in OPTIMIZERS:
        ctx.add("ABUPT-OPTIM-001", Severity.ERROR, "optimizer must be adamw or lion.", field_name="optimizer")
    if "min_learningr" in values:
        lr_min = numeric(values["min_learningr"])
        if lr_min is None or lr_min < 0:
            ctx.add("ABUPT-OPTIM-002", Severity.ERROR, "min_learningr must be a number >= 0.",
                    field_name="min_learningr")
    if "cond_var" in values and (integer(values["cond_var"]) is None or integer(values["cond_var"]) < 0):
        ctx.add("ABUPT-COND-001", Severity.ERROR, "cond_var must be a non-negative integer.", field_name="cond_var")

    if "test_batch_idx" in values:
        for index, raw_value in enumerate(as_list(values["test_batch_idx"])):
            value = integer(raw_value)
            if value is None or value < 0:
                ctx.add("ABUPT-TEST-INDEX", Severity.ERROR,
                        f"test_batch_idx[{index}] must be a non-negative integer.", field_name="test_batch_idx")

    if values.get("write_preprocessing", False) is not False:
        dataset_name = Path(str(values.get("dataset_dir", ""))).name
        if ctx.mode != "train" or not dataset_name.endswith("_ab_upt_runtime.h5"):
            ctx.add("ABUPT-WRITE-001", Severity.ERROR,
                    "write_preprocessing=True is allowed only for a dedicated *_ab_upt_runtime.h5 training copy.",
                    field_name="write_preprocessing")

    for name in sorted(AB_UPT_FOREIGN_KEYS.intersection(values)):
        ctx.add("ABUPT-FOREIGN-KEY", Severity.ERROR,
                f"{name} is a Transolver- or MeshGraphNets-only key and is rejected by AB-UPT.", field_name=name)

    if ctx.mode == "inference":
        ctx.add("ABUPT-CKPT-001", Severity.NOTICE,
                "AB-UPT inference restores architecture and normalization from the checkpoint; anchor_infer_nodes "
                "and infer_chunk_size come from this config.", field_name="modelpath")


def build_ab_upt_spec() -> MethodSpec:
    return MethodSpec(
        spec_id="ab_upt",
        display_name="AB-UPT",
        model_ids=("ab_upt",),
        repository="methods/AB_UPT",
        entrypoint="AB_UPT_main.py",
        valid_modes=("train", "inference"),
        known_keys=AB_UPT_KEYS | AB_UPT_FOREIGN_KEYS | RESUME_KEYS | SPLIT_KEYS,
        required_by_mode={
            "train": frozenset({"dataset_dir", "modelpath", "input_var", "output_var", "training_epochs",
                                "batch_size", "learningr", "latent_dim", "num_layers", "num_heads"}),
            "inference": frozenset({"modelpath", "infer_dataset", "input_var", "output_var"}),
        },
        recommended_by_mode={"train": frozenset({"feature_loss_weights", "split_seed", "anchor_nodes"})},
        defaults={
            "coordinate_normalization": "centered_isotropic", "coordinate_scale": 1000.0, "mlp_ratio": 4,
            "anchor_nodes": 4096, "query_nodes": 0, "anchor_infer_nodes": 0, "infer_chunk_size": 0,
            "geometry_supernodes": 0, "geometry_radius": 0.0, "geometry_neighbors": 32, "geometry_blocks": 1,
            "geometry_neighbor_selection": "nearest",
            "cross_branch_blocks": 0, "branch_specific_blocks": 0, "decoder_norm": False,
            "optimizer": "adamw", "min_learningr": 1e-8, "time_integration": "ar_ot",
        },
        defaults_by_mode={"inference": {"inference_output_dir": "../../output/ab_upt/rollout"}},
        path_rules=(
            PathRule("dataset_dir", PathKind.INPUT_FILE, frozenset({"train"})),
            PathRule("modelpath", PathKind.OUTPUT_FILE, frozenset({"train"})),
            PathRule("modelpath", PathKind.INPUT_FILE, frozenset({"inference"})),
            PathRule("infer_dataset", PathKind.INPUT_FILE, frozenset({"inference"})),
            PathRule("inference_output_dir", PathKind.OUTPUT_DIR, frozenset({"inference"})),
        ),
        validators=(validate_ab_upt, validate_resume),
        import_modules=("torch", "h5py", "torch_geometric"),
        dataset_kind="mesh_hdf5",
    )
