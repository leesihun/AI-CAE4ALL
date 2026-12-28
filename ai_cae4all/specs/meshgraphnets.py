from __future__ import annotations

from ..diagnostics import Severity
from .base import (
    MethodSpec,
    PathKind,
    PathRule,
    RESUME_KEYS,
    SpecValidationContext,
    as_list,
    integer,
    SPLIT_KEYS,
    validate_common_values,
    validate_positive_fields,
    validate_resume,
)


# Keys consumed by the live deterministic runtime (traced from config[...] /
# config.get(...) reachable from MeshGraphNets_main.py).
MGN_KEYS = frozenset(
    {
        "use_deformed_edge", "displacement_indices", "write_preprocessing",
        "split_group_attr",
        "model", "mode", "gpu_ids", "parallel_mode", "log_file_dir", "modelpath",
        # Warm start: weights to initialize training from. The pretrain-one-step
        # then fine-tune-on-rollout recipe (time_integration ar_ot -> ar_rt) is
        # unexpressible without it.
        "init_modelpath",
        "dataset_dir", "infer_dataset", "inference_output_dir", "infer_timesteps",
        "split_seed", "input_var", "output_var", "cond_var", "feature_loss_weights", "edge_var",
        # split_seed decides data-split MEMBERSHIP; training_seed (default:
        # split_seed) seeds initial weights, batch order and noise, so runs that
        # differ only in training_seed are repeats on one split. model_split
        # does not read it.
        "training_seed",
        "positional_features", "message_passing_num", "training_epochs", "batch_size",
        "learningr", "latent_dim", "num_workers", "prefetch_factor", "pin_memory", "std_noise",
        "noise_gamma", "noise_std_ratio", "weight_decay", "warmup_epochs",
        "augment_geometry", "grad_accum_steps", "use_checkpointing",
        "use_amp", "use_ema", "ema_decay", "use_compile", "test_interval",
        "val_interval", "test_max_batches", "train_eval_subset_size",
        "display_trainset", "display_testset", "use_node_types", "use_world_edges",
        "world_radius_multiplier", "world_max_num_neighbors", "world_edge_backend",
        "coarse_world_edges", "coarse_cache_per_worker", "use_parallel_stats",
        "test_batch_idx", "plot_feature_idx", "use_multiscale", "coarsening_type",
        "voronoi_clusters", "multiscale_levels", "mp_per_level", "profile_batches",
        "pipeline_microbatches",
        # Learned inter-level transfer operators (ATTENTION_TRANSFER_DESIGN.md Part I).
        "pool_type", "pool_heads", "unpool_type",
        # Prolongation operator: True (default) = learned bipartite UnpoolBlock,
        # False = broadcast the coarse state over each cluster. Successor to the
        # legacy `bipartite_unpool` key (documented but never implemented here).
        "learned_interpolation",
        # Multi-partition coarsening (ATTENTION_TRANSFER_DESIGN.md Part II).
        "voronoi_branches",
        # Time integration: ar_ot or ar_rt.
        "time_integration",
        # Multiscale hierarchy cache (general_modules/multiscale_cache.py).
        "hierarchy_cache_dir", "hierarchy_cache_build_workers",
        "hierarchy_cache_wait_timeout", "hierarchy_cache_keep",
    }
)

# Exact mirror of MeshGraphNets/general_modules/removed_feature_guard.py
# REMOVED_CONFIG_KEYS: the native loader raises on these before any HDF5 access.
MGN_NATIVE_REMOVED_KEYS = frozenset(
    {
        "use_vae", "vae_latent_dim", "vae_mp_layers", "vae_encoder_mp_layers", "vae_graph_aware", "free_bits",
        "posterior_min_std", "lambda_mmd", "lambda_kl", "lambda_det", "alpha_recon",
        "beta_aux", "num_vae_samples", "inference_samples", "vae_valid_prior_samples", "fit_latent_gmm",
        "gmm_components", "gmm_covariance_type", "gmm_reg_covar",
        "train_conditional_prior", "use_conditional_prior", "prior_temperature",
        "prior_mixture_components", "prior_hidden_dim", "prior_mp_layers",
        "prior_min_std", "prior_loss_type", "prior_epochs", "prior_learningr",
        "prior_batch_size", "prior_num_workers", "prior_val_interval",
        "prior_diagnose_interval", "prior_mc_samples", "resume_prior", "num_z",
    }
)

# Variational-runtime keys the deterministic guard does not reject; the native
# deterministic runtime silently ignores them, so their presence is a strong
# wrong-repository signal but not a native hard failure.
MGN_VARIATIONAL_IGNORED_KEYS = frozenset(
    {
        "recon_loss", "mmd_bandwidth", "prior_type", "prior_family",
        "prior_nll_weight", "prior_fm_steps", "prior_kl_reg_weight",
        "prior_cov_rank", "inference_batch_size", "inference_batch_size_max",
        "inference_batch_size_min", "inference_batch_vram_fraction", "eval_dataset",
        "static_cache_per_worker",
        "make_histogram", "show_histogram", "histogram_bins",
        "histogram_clip_quantile",
    }
)


# Keys renamed on 2026-10-22. Mirror of general_modules/renamed_keys.py in each
# native repo, which refuses them in a config file; the launcher says so first.
MGN_RENAMED_KEYS = {
    "geometry_state_mode": "use_deformed_edge (True = displacement, False = fixed)",
    "displacement_state_indices": "displacement_indices",
}


def check_renamed_keys(ctx: SpecValidationContext, renamed: dict) -> None:
    for old in sorted(set(renamed).intersection(ctx.values)):
        ctx.add(
            "CFG-RENAMED-001",
            Severity.ERROR,
            f"{old} was renamed to {renamed[old]}; the native loader refuses the old name.",
            field_name=old,
            hint=f"Replace the key with {renamed[old].split(' ')[0]}.",
        )


def validate_meshgraphnets(ctx: SpecValidationContext) -> None:
    validate_common_values(ctx)
    check_renamed_keys(ctx, MGN_RENAMED_KEYS)
    values = ctx.values
    if "edge_var" in values and integer(values["edge_var"]) != 8:
        ctx.add(
            "MGN-EDGE-001",
            Severity.ERROR,
            f"edge_var must be 8 for MeshGraphNets; got {values['edge_var']!r}.",
            field_name="edge_var",
        )

    use_multiscale = values.get("use_multiscale", False) is True
    if use_multiscale:
        for name in ("coarsening_type", "multiscale_levels", "voronoi_clusters", "mp_per_level"):
            if name not in values:
                ctx.add(
                    "MGN-MULTI-REQ",
                    Severity.ERROR,
                    f"{name} is required when use_multiscale=True.",
                    field_name=name,
                )
        coarsening_modes = {"bfs", "voronoi_centroid", "voronoi_inherit", "voronoi_seedmean"}
        for entry in as_list(values.get("coarsening_type", [])):
            entry_name = str(entry).lower()
            if entry_name == "voronoi":
                ctx.add(
                    "MGN-COARSEN-001",
                    Severity.ERROR,
                    "The bare coarsening_type 'voronoi' alias was removed; the native hierarchy build raises on it.",
                    field_name="coarsening_type",
                    hint="Use voronoi_centroid (the direct successor), voronoi_inherit, or voronoi_seedmean.",
                )
            elif entry_name not in coarsening_modes:
                ctx.add(
                    "MGN-COARSEN-002",
                    Severity.ERROR,
                    f"Unknown coarsening_type entry {entry_name!r}.",
                    field_name="coarsening_type",
                    hint="Valid per-level modes: bfs, voronoi_centroid, voronoi_inherit, voronoi_seedmean.",
                )
        levels = integer(values.get("multiscale_levels"))
        mp = values.get("mp_per_level")
        clusters = values.get("voronoi_clusters")
        if levels is not None and levels <= 0:
            ctx.add("MGN-MULTI-LEVEL", Severity.ERROR, "multiscale_levels must be > 0.", field_name="multiscale_levels")
        if levels is not None and mp is not None:
            length = len(as_list(mp))
            expected = 2 * levels + 1
            if length != expected:
                ctx.add(
                    "MGN-MULTI-001",
                    Severity.ERROR,
                    f"mp_per_level must contain {expected} entries for multiscale_levels={levels}; found {length}.",
                    field_name="mp_per_level",
                )
        if values.get("learned_interpolation", True) is False:
            if str(values.get("unpool_type", "sum")).strip().lower() == "attention":
                ctx.add(
                    "MGN-UNPOOL-001",
                    Severity.ERROR,
                    "unpool_type 'attention' requires learned_interpolation True; the "
                    "attention score head lives inside UnpoolBlock, which the broadcast "
                    "path does not build.",
                    field_name="unpool_type",
                    hint="Set unpool_type sum, or learned_interpolation True.",
                )
            if str(values.get("parallel_mode", "ddp")).strip().lower() == "model_split":
                ctx.add(
                    "MGN-UNPOOL-002",
                    Severity.ERROR,
                    "learned_interpolation False is not supported by parallel_mode "
                    "model_split, whose separate V-cycle always builds the learned "
                    "UnpoolBlock and would ignore the setting.",
                    field_name="parallel_mode",
                    hint="Use parallel_mode ddp.",
                )
        if levels is not None and clusters is not None and len(as_list(clusters)) not in {1, levels}:
            ctx.add(
                "MGN-MULTI-002",
                Severity.ERROR,
                f"voronoi_clusters must contain one reusable value or {levels} per-level entries; found {len(as_list(clusters))}.",
                field_name="voronoi_clusters",
            )
    elif "message_passing_num" not in values:
        ctx.add(
            "MGN-MP-REQ",
            Severity.ERROR,
            "message_passing_num is required when use_multiscale is false or absent.",
            field_name="message_passing_num",
        )

    validate_positive_fields(ctx, ("message_passing_num",), "MGN-POSITIVE-001")

    parallel_mode = str(values.get("parallel_mode", "ddp")).lower().strip()
    if parallel_mode not in {"ddp", "model_split"}:
        ctx.add(
            "MGN-PARALLEL-001",
            Severity.ERROR,
            "parallel_mode must be 'ddp' or 'model_split'.",
            field_name="parallel_mode",
        )
    if parallel_mode == "model_split":
        gpu_ids = as_list(values.get("gpu_ids", []))
        if len(gpu_ids) < 2:
            ctx.add(
                "MGN-PARALLEL-002",
                Severity.ERROR,
                "parallel_mode=model_split requires at least two gpu_ids.",
                field_name="gpu_ids",
            )

    if ctx.model_id == "meshgraphnets":
        for name in sorted(MGN_NATIVE_REMOVED_KEYS.intersection(values)):
            ctx.add(
                "MGN-REMOVED-VAR",
                Severity.ERROR,
                f"{name} is rejected by the deterministic runtime's removed-feature guard. Use model meshgraphnets-v for the variational runtime.",
                field_name=name,
            )
        for name in sorted(MGN_VARIATIONAL_IGNORED_KEYS.intersection(values)):
            ctx.add(
                "MGN-VARIATIONAL-IGNORED",
                Severity.WARNING,
                f"{name} configures the variational runtime; the deterministic runtime silently ignores it. Use model meshgraphnets-v if the variational behavior is intended.",
                field_name=name,
                promote_in_strict=True,
            )


def build_meshgraphnets_spec() -> MethodSpec:
    return MethodSpec(
        spec_id="meshgraphnets",
        display_name="MeshGraphNets",
        model_ids=("meshgraphnets",),
        repository="methods/MeshGraphNets",
        entrypoint="MeshGraphNets_main.py",
        valid_modes=("train", "inference"),
        known_keys=MGN_KEYS | MGN_NATIVE_REMOVED_KEYS | MGN_VARIATIONAL_IGNORED_KEYS | RESUME_KEYS | SPLIT_KEYS,
        required_by_mode={
            "train": frozenset({"dataset_dir", "modelpath", "input_var", "output_var", "edge_var", "latent_dim", "training_epochs", "batch_size", "learningr"}),
            "inference": frozenset({"modelpath", "infer_dataset", "input_var", "output_var", "edge_var"}),
        },
        recommended_by_mode={"train": frozenset({"feature_loss_weights", "split_seed", "parallel_mode"})},
        defaults={"parallel_mode": "ddp", "use_multiscale": False, "use_world_edges": False, "use_checkpointing": False, "use_ema": False},
        defaults_by_mode={"inference": {"inference_output_dir": "../../output/meshgraphnets/rollout"}},
        path_rules=(
            PathRule("dataset_dir", PathKind.INPUT_FILE, frozenset({"train"})),
            PathRule("init_modelpath", PathKind.INPUT_FILE, frozenset({"train"})),
            PathRule("modelpath", PathKind.OUTPUT_FILE, frozenset({"train"})),
            PathRule("modelpath", PathKind.INPUT_FILE, frozenset({"inference"})),
            PathRule("infer_dataset", PathKind.INPUT_FILE, frozenset({"inference"})),
            PathRule("inference_output_dir", PathKind.OUTPUT_DIR, frozenset({"inference"})),
        ),
        validators=(validate_meshgraphnets, validate_resume),
        import_modules=("torch", "h5py", "torch_geometric"),
        dataset_kind="mesh_hdf5",
    )
