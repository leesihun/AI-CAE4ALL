"""UCAE (universal CAE encoder-decoder): one encoder and one decoder for every structural analysis (stage 1, modes
train / inference) and a processor between them (stage 2, modes train_processor / predict).

The native runtime (methods/UCAE/general_modules/config_validation.py) checks every value; this spec lists the
same keys, the required ones per mode and the paths, so an unknown key is flagged before launch. `dataset_dir`
is a FOLDER: `<name>.h5` (training) and `<name>_infer.h5` (validation, inference) for every name in `datasets`,
so there is no single-file mesh probe (`dataset_kind=None`). Stage 2 trains only the processor: `encoder_modelpath`
is the frozen stage-1 checkpoint, `modelpath` the processor's (it carries a copy of the frozen model).
"""
from __future__ import annotations

from ..diagnostics import Severity
from .base import (
    MethodSpec,
    PathKind,
    PathRule,
    RESUME_KEYS,
    SPLIT_KEYS,
    SpecValidationContext,
    as_list,
    validate_common_values,
    validate_resume,
)

# Mirrors KNOWN in methods/UCAE/general_modules/config_validation.py (DEFAULTS + the three output paths;
# train_ratio comes with SPLIT_KEYS, resume_training / resume_interval_minutes with RESUME_KEYS).
UCAE_KEYS = frozenset(
    {
        "model", "mode", "gpu_ids", "seed",
        # data
        "dataset_dir", "datasets", "channels", "cache_dir", "use_data_cache", "dataset_sampling_power",
        "max_analyses", "max_nodes", "time0_share",
        "augment_rotation", "augment_shift", "channel_subset", "subset_pair",
        # network
        "latent_dim", "encoder_blocks", "decoder_blocks", "head_size", "input_layer",
        # loss
        "lambda_vbar", "lambda_ell", "kl_weight", "physical_weight", "physical_start_epoch",
        "consistency_weight", "presence_weight",
        # training
        "training_epochs", "warmup_epochs", "batch_size", "grad_accum_steps",
        "learningr", "weight_decay", "max_grad_norm", "use_amp", "use_compile", "num_workers",
        "prefetch_factor", "num_threads", "val_interval", "val_batches",
        # outputs and inference
        "modelpath", "log_file_dir", "inference_output_dir",
        "infer_max_analyses", "infer_max_times", "infer_chunk_size",
        # stage 2: processor
        "encoder_modelpath", "processor", "processor_width", "processor_layers", "processor_heads",
        "processor_mlp_ratio", "processor_checkpointing", "loss_nodes", "optimizer", "ema_decay",
        "anchor_nodes", "anchor_infer_nodes", "geometry_supernodes", "geometry_neighbors",
        "transolver_slices", "himgn_mp_per_level", "himgn_clusters",
        "encoder_train", "encoder_lr_scale", "encoder_grad_nodes",          # one-stage control (train_processor); native validates
        "use_tf32",                                                          # TF32 matrix products (both trainers; default true)
        "use_cudagraphs",                                                    # stage 1: fixed-shape batches + CUDA graphs
        "progress_minutes", "keep_checkpoint_every",                          # report only: progress line, kept model copies
        "cache_compress", "delete_cache_at_end",                              # data cache: compressed blocks, deleted at the end
        "train_subset",                                                       # share of the training analyses used (data-amount study)
    }
)

UCAE_INPUT_LAYERS = ("layernorm", "linear")
UCAE_PROCESSORS = ("ab_upt", "transolver", "himgn")     # PROCESSORS in the native config_validation.py
UCAE_OPTIMIZERS = ("adamw", "lion")                     # OPTIMIZERS there (read by train_processor only)
UCAE_TRAIN_MODES = frozenset({"train", "train_processor"})
UCAE_INFER_MODES = frozenset({"inference", "predict"})


def validate_ucae(ctx: SpecValidationContext) -> None:
    validate_common_values(ctx)
    values = ctx.values
    if len(as_list(values.get("gpu_ids", 0))) > 1:
        ctx.add("UCAE-GPU-001", Severity.ERROR, "UCAE trains on one GPU; give a single gpu_ids value.",
                field_name="gpu_ids")
    if "datasets" in values and not [d for d in as_list(values["datasets"]) if d not in ("", None)]:
        ctx.add("UCAE-DATA-001", Severity.ERROR, "datasets must name at least one file stem.", field_name="datasets")
    if "train_ratio" in values and values["train_ratio"] != 1:
        ctx.add("UCAE-SPLIT-001", Severity.ERROR,
                "train_ratio must be 1.0: UCAE validates on the separate <name>_infer.h5 files.",
                field_name="train_ratio")
    d, hs = values.get("latent_dim", 128), values.get("head_size", 16)
    if isinstance(d, int) and isinstance(hs, int) and hs > 0 and d % hs:
        ctx.add("UCAE-NET-001", Severity.ERROR, f"latent_dim ({d}) must be a multiple of head_size ({hs}).",
                field_name="latent_dim")
    if "input_layer" in values and values["input_layer"] not in UCAE_INPUT_LAYERS:
        ctx.add("UCAE-NET-002", Severity.ERROR,
                f"input_layer must be one of {', '.join(UCAE_INPUT_LAYERS)}; got {values['input_layer']!r}.",
                field_name="input_layer")
    if values.get("subset_pair") is True and values.get("channel_subset") is True:
        ctx.add("UCAE-AUG-001", Severity.ERROR,
                "subset_pair and channel_subset exclude each other (subset_pair keeps the full view as well).",
                field_name="subset_pair")
    if "processor" in values and values["processor"] not in UCAE_PROCESSORS:
        ctx.add("UCAE-PROC-001", Severity.ERROR,
                f"processor must be one of {', '.join(UCAE_PROCESSORS)}; got {values['processor']!r}.",
                field_name="processor")
    if "optimizer" in values and values["optimizer"] not in UCAE_OPTIMIZERS:
        ctx.add("UCAE-PROC-003", Severity.ERROR,
                f"optimizer must be one of {', '.join(UCAE_OPTIMIZERS)}; got {values['optimizer']!r}.",
                field_name="optimizer")
    width, heads = values.get("processor_width", 256), values.get("processor_heads", 8)
    if isinstance(width, int) and isinstance(heads, int) and heads > 0 and width % heads:
        ctx.add("UCAE-PROC-002", Severity.ERROR,
                f"processor_width ({width}) must be a multiple of processor_heads ({heads}).",
                field_name="processor_width")


def build_ucae_spec() -> MethodSpec:
    return MethodSpec(
        spec_id="ucae",
        display_name="UCAE",
        model_ids=("ucae",),
        repository="methods/UCAE",
        entrypoint="UCAE_main.py",
        valid_modes=("train", "inference", "train_processor", "predict"),
        known_keys=UCAE_KEYS | RESUME_KEYS | SPLIT_KEYS,
        required_by_mode={
            "train": frozenset({"dataset_dir", "datasets", "modelpath", "log_file_dir"}),
            "inference": frozenset({"dataset_dir", "datasets", "modelpath", "inference_output_dir"}),
            "train_processor": frozenset({"dataset_dir", "datasets", "encoder_modelpath", "modelpath",
                                          "log_file_dir"}),
            "predict": frozenset({"dataset_dir", "datasets", "modelpath", "inference_output_dir"}),
        },
        recommended_by_mode={
            "train": frozenset({"seed", "cache_dir", "training_epochs", "batch_size",
                                "learningr"}),
            "train_processor": frozenset({"seed", "cache_dir", "processor", "training_epochs",
                                          "batch_size", "learningr"}),
        },
        defaults={"seed": 0, "cache_dir": "../../output/ucae/cache"},
        defaults_by_mode={"train_processor": {"processor": "ab_upt"}},
        path_rules=(
            PathRule("dataset_dir", PathKind.INPUT_DIR, UCAE_TRAIN_MODES | UCAE_INFER_MODES),
            PathRule("modelpath", PathKind.OUTPUT_FILE, UCAE_TRAIN_MODES),
            PathRule("modelpath", PathKind.INPUT_FILE, UCAE_INFER_MODES),
            PathRule("encoder_modelpath", PathKind.INPUT_FILE, frozenset({"train_processor"})),
            PathRule("log_file_dir", PathKind.OUTPUT_FILE, UCAE_TRAIN_MODES),
            PathRule("inference_output_dir", PathKind.OUTPUT_DIR, UCAE_INFER_MODES),
        ),
        validators=(validate_ucae, validate_resume),
        import_modules=("torch", "h5py", "numpy"),
        dataset_kind=None,
        checkpoint_normalization=False,   # mu, s per sample; the checkpoint holds weights + settings
    )
