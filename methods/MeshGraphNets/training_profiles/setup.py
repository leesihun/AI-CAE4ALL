"""
Shared setup helpers for training launchers.

Both `single_training.py` and `distributed_training.py` use these builders to
avoid maintaining duplicate dataset/model/optimizer/checkpoint logic.
"""

import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from general_modules.data_loader import load_data
from general_modules.grouped_split import split_ratios
from model.MeshGraphNets import MeshGraphNets
from training_profiles.amp import describe_amp, resolve_amp_dtype
from training_profiles.training_loop import build_ema_model


# ---------------------------------------------------------------------------
# Random streams
# ---------------------------------------------------------------------------

def seed_training(config, rank: int = 0) -> int:
    """Seed initial weights, batch order and noise; return the seed used.

    `training_seed` defaults to `split_seed`. Runs that differ only in
    `training_seed` share the train/val/test split, so they are repeats of one
    experiment. `rank` shifts the stream so that DDP ranks draw different noise.
    """
    seed = int(config.get('training_seed', config.get('split_seed', 42)))
    stream = seed + int(rank)
    random.seed(stream)
    np.random.seed(stream % 2**32)
    torch.manual_seed(stream)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(stream)
    return seed


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def build_dataset_splits(config, split_seed: int):
    """
    Load dataset, split (r, (1-r)/2, (1-r)/2) for r = `train_ratio` (default
    1.0: every sample trains, val and test are empty; 0.8 is the former
    80/10/10), inject metadata into config, and return the three split
    datasets.  Writing normalization stats to HDF5 and barrier synchronization
    (for DDP) are left to the caller.
    """
    dataset = load_data(config)

    train_dataset, val_dataset, test_dataset = dataset.split(
        *split_ratios(config), seed=split_seed)

    # Inject dataset-derived metadata so the model can be constructed correctly
    config['num_timesteps'] = train_dataset.num_timesteps
    if config.get('use_node_types', False) and train_dataset.num_node_types is not None:
        config['num_node_types'] = train_dataset.num_node_types

    # Noise target-correction ratio (node_std / delta_std) — used in forward pass
    if train_dataset.node_std is not None and train_dataset.delta_std is not None:
        output_var = config['output_var']
        config['noise_std_ratio'] = (
            train_dataset.node_std[:output_var] / np.maximum(train_dataset.delta_std, 1e-8)
        ).tolist()

    # AR-RT rebuilds normalized features on-device at every unrolled step, so
    # the training loop needs the same stats the dataset normalizes with.
    config['_norm_stats'] = build_normalization_dict(train_dataset)
    config['_norm_stats']['world_edge_radius'] = train_dataset.world_edge_radius

    return train_dataset, val_dataset, test_dataset


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_init_weights(model, ema_model, config, device):
    """Warm-start `model` from an existing checkpoint named by `init_modelpath`.

    Training always started from scratch, which makes the standard recipe for
    rollout training impossible to express: pretrain one-step (AR-OT, cheap and
    stable), then fine-tune the same weights on the full rollout (AR-RT, ~2x the
    cost per epoch but optimizing the metric that is actually reported). Without
    a warm start, AR-RT has to relearn one-step dynamics from noise inside the
    expensive objective.

    Mirrors SDFFlow's `init_vae_modelpath`. Deliberately strict: a checkpoint
    whose architecture does not match raises instead of quietly leaving randomly
    initialized weights in place, which would look like a bad training run.
    """
    init_path = str(config.get('init_modelpath', '') or '').strip()
    if not init_path:
        return
    path = Path(init_path)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"init_modelpath does not exist: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    target = model.module if hasattr(model, 'module') else model
    target.load_state_dict(state)
    source_epoch = checkpoint.get('epoch') if isinstance(checkpoint, dict) else None
    print(f"Warm start: loaded weights from {path}"
          + (f" (epoch {source_epoch})" if source_epoch is not None else ""))
    # Seeding EMA from the same weights rather than the fresh random ones stops
    # the first validations of a fine-tune from scoring a half-random average.
    if ema_model is not None:
        ema_target = ema_model.module if hasattr(ema_model, 'module') else ema_model
        ema_target.load_state_dict(state)
        print("Warm start: EMA shadow seeded from the same weights")


def build_model_and_ema(config, device):
    """
    Instantiate MeshGraphNets, wrap with EMA if configured, and optionally
    compile with torch.compile.  Returns (model, ema_model); ema_model is None
    when `use_ema` is not set.
    """
    model = MeshGraphNets(config, str(device)).to(device)

    ema_model = build_ema_model(model, config)
    if ema_model is not None:
        ema_model = ema_model.to(device)

    # Before torch.compile so the loaded weights are what gets compiled.
    load_init_weights(model, ema_model, config, device)

    if config.get('use_compile', False):
        model = torch.compile(model, dynamic=True)

    return model, ema_model


def log_model_summary(model, config, ema_model=None):
    """Print a one-time summary of enabled model features and parameter counts."""
    print('\n' * 2)
    print("Model initialized successfully")
    if config.get('use_checkpointing', False):
        print("Gradient checkpointing: ENABLED")
    if config.get('use_amp', True):
        print(f"Mixed precision (AMP): ENABLED ({describe_amp(resolve_amp_dtype())})")
    if config.get('use_compile', False):
        print("torch.compile: ENABLED (dynamic=True)")
    if ema_model is not None:
        print(f"EMA: ENABLED (decay={config.get('ema_decay', 0.999)})")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")


# ---------------------------------------------------------------------------
# Optimizer / Scheduler
# ---------------------------------------------------------------------------

def build_optimizer_scheduler(config, params, total_epochs: int):
    """
    Build fused AdamW and a SequentialLR: linear warmup then cosine warm restarts.

    Optimizer hyper-parameters:
        weight_decay   (config key, default 0.0 -- arXiv:2010.03409 trains with
                        plain Adam and no decay, and AdamW at weight_decay 0 is
                        exactly Adam; use decimal form in config files, the
                        parser reads `1e-4` as a string)

    Scheduler hyper-parameters:
        warmup_epochs  (config key, default 3)
        cosine_T0 = total_epochs - warmup_epochs  (one full cycle over remaining epochs)
        cosine_T_mult = 1
        eta_min = 1e-8
    """
    learning_rate = config.get('learningr')
    weight_decay = float(config.get('weight_decay', 0.0))
    use_fused = torch.cuda.is_available()
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay, fused=use_fused)

    warmup_epochs = int(config.get('warmup_epochs', 3))
    remaining_epochs = max(total_epochs - warmup_epochs, 1)
    cosine_T0 = remaining_epochs

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=warmup_epochs
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=cosine_T0, T_mult=1, eta_min=1e-8
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
    )
    return optimizer, scheduler, warmup_epochs, cosine_T0


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def build_normalization_dict(train_dataset) -> dict:
    """Collect normalization stats and optional extras into a serialisable dict."""
    norm = {
        'node_mean': train_dataset.node_mean,
        'node_std':  train_dataset.node_std,
        'edge_mean': train_dataset.edge_mean,
        'edge_std':  train_dataset.edge_std,
        'delta_mean': train_dataset.delta_mean,
        'delta_std':  train_dataset.delta_std,
    }
    if train_dataset.use_node_types and train_dataset.node_type_to_idx is not None:
        norm['node_type_to_idx'] = train_dataset.node_type_to_idx
        norm['num_node_types']   = train_dataset.num_node_types
    if train_dataset.use_world_edges and train_dataset.world_edge_radius is not None:
        norm['world_edge_radius'] = train_dataset.world_edge_radius
    if train_dataset.use_multiscale and len(train_dataset.coarse_edge_means) > 0:
        norm['coarse_edge_means'] = train_dataset.coarse_edge_means
        norm['coarse_edge_stds']  = train_dataset.coarse_edge_stds
    return norm


def build_model_config(config) -> dict:
    """Collect architecture hyper-parameters into a serialisable dict."""
    return {
        'input_var':         config.get('input_var'),
        'output_var':        config.get('output_var'),
        'cond_var':          config.get('cond_var', 0),
        'use_deformed_edge': config.get('use_deformed_edge', True),
        'displacement_indices': config.get('displacement_indices'),
        'edge_var':          config.get('edge_var'),
        'latent_dim':        config.get('latent_dim'),
        'message_passing_num': config.get('message_passing_num'),
        'use_node_types':    config.get('use_node_types', False),
        'num_node_types':    config.get('num_node_types', 0),
        'positional_features': config.get('positional_features', 0),
        # Records whether the model was fit on static (T=1, direct-field) or
        # temporal (T>1, delta) targets, so inference can reproduce the training
        # input contract instead of guessing from the inference file.
        'num_timesteps':     config.get('num_timesteps'),
        'use_world_edges':   config.get('use_world_edges', False),
        'use_checkpointing': config.get('use_checkpointing', False),
        'use_multiscale':    config.get('use_multiscale', False),
        'multiscale_levels': config.get('multiscale_levels', 1),
        'mp_per_level':      config.get('mp_per_level', None),
        'coarsening_type':   config.get('coarsening_type', 'bfs'),
        'voronoi_clusters':  config.get('voronoi_clusters', None),
        'voronoi_branches':  config.get('voronoi_branches', None),
        'pool_type':         config.get('pool_type', 'mean'),
        'pool_heads':        config.get('pool_heads', 4),
        'unpool_type':       config.get('unpool_type', 'sum'),
        'learned_interpolation': config.get('learned_interpolation', True),
    }


def save_checkpoint(
    epoch: int,
    bare_model,          # unwrapped model (no DDP wrapper)
    ema_model,
    optimizer,
    scheduler,
    train_loss: float,
    valid_loss: float,
    config,
    train_dataset,
    modelpath: str,
) -> None:
    """Build and write a checkpoint dict to `modelpath`."""
    save_dict = {
        'epoch':               epoch,
        'model_state_dict':    bare_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'train_loss':          train_loss,
        'valid_loss':          valid_loss,
        'normalization':       build_normalization_dict(train_dataset),
        'model_config':        build_model_config(config),
    }
    if ema_model is not None:
        save_dict['ema_state_dict'] = ema_model.state_dict()
    model_dir = os.path.dirname(modelpath)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    torch.save(save_dict, modelpath)


# ---------------------------------------------------------------------------
# Post-training helpers
# ---------------------------------------------------------------------------

def cleanup_dataloaders(*loaders) -> None:
    """Explicitly shut down DataLoader persistent workers before process exit.

    Without this, `persistent_workers=True` keeps worker processes alive until the
    Python interpreter tears down, at which point `multiprocessing.resource_tracker`
    reports "There appear to be N leaked semaphore objects to clean up at shutdown"
    (one semaphore per worker × loader).

    Call this at the end of every training worker function (single, DDP, model_split).
    """
    import gc
    for loader in loaders:
        if loader is None:
            continue
        it = getattr(loader, '_iterator', None)
        if it is not None and hasattr(it, '_shutdown_workers'):
            try:
                it._shutdown_workers()
            except Exception:
                pass
        try:
            loader._iterator = None
        except Exception:
            pass
    gc.collect()


def release_hierarchy_cache(config, *datasets, delete: bool = True) -> None:
    """Close this process's hierarchy-cache readers and delete the cache file.

    The multiscale hierarchy cache is rebuilt at the start of every run (its
    signature pins the source HDF5's size+mtime, which `write_preprocessing_
    to_hdf5` changes), so keeping it only leaves one multi-GB file behind per
    run. `multiscale_cache.release_cache` skips the delete when another job
    still has the file open; `hierarchy_cache_keep true` disables it entirely.

    Call *after* `cleanup_dataloaders` — worker processes must be gone first,
    or Windows refuses the delete as in-use. Under DDP every rank calls it with
    `delete=False` first, then rank 0 deletes past a barrier, so no rank is
    still holding a handle when the file goes away.
    """
    cache_path = None
    for dataset in datasets:
        if dataset is None:
            continue
        reader = getattr(dataset, '_ms_reader', None)
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass
            dataset._ms_reader = None
        cache_path = cache_path or getattr(dataset, '_ms_cache_path', None)

    if cache_path is None or not delete:
        return
    from general_modules.multiscale_cache import release_cache
    release_cache(cache_path, config)


def init_log_file(config, config_filename: str, resumed_at=None):
    """Create the epoch log file (config embedded) and return its path, or None.

    Also records `config['log_dir']`, which the training profiler uses as the
    destination for its chrome trace. A resumed run (`resumed_at` = its first
    epoch) appends a resume line to the existing log instead of replacing it.
    """
    log_file_dir = config.get('log_file_dir')
    if not log_file_dir:
        return None

    log_file = os.path.normpath(log_file_dir)
    log_dir = os.path.dirname(log_file)
    os.makedirs(log_dir, exist_ok=True)
    config['log_dir'] = log_dir

    if resumed_at is not None and os.path.exists(log_file):
        from general_modules.resume_state import resume_log_line
        with open(log_file, 'a') as f:
            f.write(resume_log_line(resumed_at) + '\n')
        return log_file

    with open(log_file, 'w') as f:
        f.write("Training epoch log file\n")
        f.write(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Log file absolute path: {os.path.abspath(log_file)}\n")
        with open(config_filename, 'r') as fc:
            f.write(fc.read())
    return log_file
