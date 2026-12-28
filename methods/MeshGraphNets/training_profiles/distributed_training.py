import os
import signal
import threading
import time
import datetime
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from training_profiles.setup import (
    build_dataset_splits,
    build_model_and_ema,
    build_optimizer_scheduler,
    cleanup_dataloaders,
    init_log_file,
    log_model_summary,
    release_hierarchy_cache,
    save_checkpoint,
    seed_training,
)
from training_profiles.ar_rollout import ar_rt_enabled
from training_profiles.training_loop import (
    log_training_config,
    run_periodic_test,
    train_epoch,
    validate_epoch,
)

# Per-process shutdown flag, set by signal handler
_stop_event = threading.Event()

_FORCED_EXIT_DELAY_SECONDS = 10


def _signal_handler(signum, frame):
    """Handle SIGINT/SIGTERM by setting the stop flag and scheduling a forced exit."""
    _stop_event.set()
    # Start a daemon thread that force-kills the process after a grace period.
    # This covers the case where the main thread is stuck inside a blocking C++
    # NCCL call and cannot check _stop_event.
    def _force_exit():
        time.sleep(_FORCED_EXIT_DELAY_SECONDS)
        os._exit(1)
    t = threading.Thread(target=_force_exit, daemon=True)
    t.start()

def train_worker(rank, world_size, config, gpu_ids, config_filename='config.txt'):
    """Training worker for distributed training.

    Args:
        rank: Process rank (0 to world_size-1)
        world_size: Total number of processes
        config: Configuration dictionary
        gpu_ids: List of GPU IDs to use
        config_filename: Path to the config file (default: config.txt)
    """
    try:
        _train_worker_inner(rank, world_size, config, gpu_ids, config_filename)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _train_worker_inner(rank, world_size, config, gpu_ids, config_filename):
    """Actual training logic, called inside the error-handling wrapper."""
    # Register signal handlers so Ctrl+C (SIGINT on main → SIGTERM on workers)
    # sets the stop flag instead of killing the process mid-collective.
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # Enable NCCL flight recorder for debugging collective mismatches
    os.environ.setdefault('TORCH_NCCL_TRACE_BUFFER_SIZE', '1000')

    # Get the physical GPU ID for this rank
    gpu_id = gpu_ids[rank]
    port = config['_ddp_port']
    setup_distributed(rank, world_size, gpu_id, port)

    # Set device
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
        if rank == 0:
            print(f'[Rank {rank}] Using physical GPU {gpu_id}, device: {device}')
            print(f'Initial GPU memory: {torch.cuda.memory_allocated()/1e9:.2f}GB')
    else:
        device = torch.device('cpu')
        if rank == 0:
            print(f'Using device: {device}')

    # ---- Dataset ----
    if rank == 0:
        print("\nLoading dataset...")
    split_seed = int(config.get('split_seed', 42))
    # Without the key a DDP run keeps its former unseeded weights and sampler 0.
    sampler_seed = 0
    if 'training_seed' in config:
        sampler_seed = seed_training(config, rank)
        if rank == 0:
            print(f'Training RNG seed: {sampler_seed} (+ rank)')
    train_dataset, val_dataset, test_dataset = build_dataset_splits(config, split_seed)
    if torch.cuda.is_available() and rank == 0:
        print(f'After dataset load: {torch.cuda.memory_allocated()/1e9:.2f}GB')

    if rank == 0:
        print("Writing train-derived normalization stats to HDF5...")
        train_dataset.write_preprocessing_to_hdf5(split_seed)
        if config.get('use_node_types', False) and train_dataset.num_node_types is not None:
            print(f"  Node types enabled: {train_dataset.num_node_types} types will be added to input")
    dist.barrier()

    # Create distributed samplers
    if rank == 0:
        print("\nCreating dataloaders (distributed train, rank-0 eval)...")
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True,
                                       seed=sampler_seed)

    # Create dataloaders
    num_workers = int(config.get('num_workers', 0))
    # Pinning is done by one thread in the parent process, so it serializes the
    # whole input pipeline regardless of num_workers. On large graph batches
    # (~0.5 GB) with per-sample-varying tensor shapes the pinned-memory caching
    # allocator misses every batch, and pinning costs far more than the faster
    # H2D copy saves. Opt out with `pin_memory False` in the config.
    pin_memory = bool(config.get('pin_memory', True)) and torch.cuda.is_available()
    config['_pin_memory'] = pin_memory
    mp_context = 'spawn' if num_workers > 0 else None
    prefetch_factor = int(config.get('prefetch_factor', 4)) if num_workers > 0 else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor,
        multiprocessing_context=mp_context,
    )

    # train_ratio 1.0 leaves val and test empty (a shuffled loader over zero
    # samples raises), so those loaders are None and their passes are skipped.
    has_val = len(val_dataset) > 0
    if rank == 0 and has_val:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor,
            multiprocessing_context=mp_context,
        )
    else:
        val_loader = None

    # Test loader only needed on rank 0 (no DDP forward, uses unwrapped model)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=True,
        pin_memory=pin_memory
    ) if len(test_dataset) > 0 else None
    if rank == 0:
        train_eval_subset_size = min(len(train_dataset), int(config.get('train_eval_subset_size', 128)))
        train_eval_rng = np.random.default_rng(split_seed)
    else:
        train_eval_subset_size = None
        train_eval_rng = None
    if torch.cuda.is_available() and rank == 0:
        print(f'After dataloader creation: {torch.cuda.memory_allocated()/1e9:.2f}GB')

    # ---- Model ----
    if rank == 0:
        print("\nInitializing model...")
    model, ema_model = build_model_and_ema(config, device)

    # Wrap with DistributedDataParallel
    if torch.cuda.is_available():
        # AR-RT runs one forward per unrolled step before a single backward, so
        # every parameter's gradient hook fires once per step. DDP's reducer
        # rejects that ("marked ready twice") unless the graph is declared
        # static, which also legalizes the per-step checkpointing.
        static_graph = ar_rt_enabled(config)
        if static_graph:
            print("  DDP: static_graph=True (required by AR-RT unrolling)")
        ddp_model = DDP(
            model,
            device_ids=[gpu_id],
            broadcast_buffers=True,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            static_graph=static_graph,
        )
    else:
        ddp_model = DDP(
            model,
            broadcast_buffers=True,
            find_unused_parameters=False,
            gradient_as_bucket_view=True
        )

    if torch.cuda.is_available() and rank == 0:
        print(f'After model initialization: {torch.cuda.memory_allocated()/1e9:.2f}GB')

    if rank == 0:
        log_model_summary(ddp_model, config, ema_model)

    # ---- Optimizer / Scheduler ----
    if rank == 0:
        print("\nInitializing optimizer...")
    total_epochs = config.get('training_epochs')
    optimizer, scheduler, warmup_epochs, cosine_T0 = build_optimizer_scheduler(
        config, ddp_model.parameters(), total_epochs
    )
    use_fused = torch.cuda.is_available()
    if rank == 0:
        print(f"Optimizer: AdamW (fused={use_fused}, weight_decay={float(config.get('weight_decay', 0.0))})")
        print(f"Scheduler: LinearLR warmup ({warmup_epochs} epochs) -> "
              f"CosineAnnealingWarmRestarts (T_0={cosine_T0}, T_mult=1, eta_min=1e-8)")

    if torch.cuda.is_available() and rank == 0:
        print(f'After optimizer creation: {torch.cuda.memory_allocated()/1e9:.2f}GB')
        print(f'Peak memory so far: {torch.cuda.max_memory_allocated()/1e9:.2f}GB')

    if rank == 0:
        log_training_config(config)
        print("\n" + "=" * 60)
        print("Starting training loop...")
        print("=" * 60 + "\n")

    start_time = time.time()

    log_file = None
    if rank == 0:
        log_file = init_log_file(config, config_filename)

    # Synchronize all processes before starting training
    dist.barrier(device_ids=[gpu_id])

    modelname = config.get('modelpath')
    val_interval = int(config.get('val_interval', 1))
    if rank == 0 and not has_val:
        print("no validation split (train_ratio 1.0): checkpoint = latest epoch")

    interrupted = False
    for epoch in range(config.get('training_epochs')):
        # Set epoch for distributed sampler (important for shuffling)
        train_sampler.set_epoch(epoch)

        train_metrics = train_epoch(ddp_model, train_loader, optimizer, device, config, epoch, ema_model=ema_model)

        # Synchronize stop decision across all ranks — if ANY rank wants to stop,
        # ALL ranks must stop together to avoid NCCL collective mismatches.
        stop_flag = torch.tensor([1.0 if _stop_event.is_set() else 0.0], device=device)
        dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
        if stop_flag.item() > 0:
            interrupted = True
            if rank == 0:
                print("\nTraining interrupted by user (after train_epoch).")
            break

        train_totals = torch.tensor(
            [train_metrics['sum'], float(train_metrics['count'])],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(train_totals, op=dist.ReduceOp.SUM)
        train_loss = (train_totals[0] / train_totals[1]).item()

        if rank == 0:
            eval_model = ema_model.module if ema_model is not None else model

            # Resample train_eval subset each epoch for an unbiased training loss estimate
            train_eval_indices = train_eval_rng.choice(
                len(train_dataset), size=train_eval_subset_size, replace=False
            ).tolist()
            train_eval_loader = DataLoader(
                Subset(train_dataset, train_eval_indices),
                batch_size=config['batch_size'],
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                prefetch_factor=prefetch_factor,
                multiprocessing_context=mp_context,
            )
            train_eval_metrics = validate_epoch(model, train_eval_loader, device, config, epoch)
            train_eval_loss = train_eval_metrics['mean']
            if has_val:
                valid_loss = validate_epoch(eval_model, val_loader, device, config, epoch)['mean']
            else:
                valid_loss = float('nan')
        else:
            train_eval_loss = 0.0
            valid_loss = 0.0
        train_eval_loss_tensor = torch.tensor([train_eval_loss], device=device)
        valid_loss_tensor = torch.tensor([valid_loss], device=device)
        dist.broadcast(train_eval_loss_tensor, src=0)
        dist.broadcast(valid_loss_tensor, src=0)
        train_eval_loss = train_eval_loss_tensor.item()
        valid_loss = valid_loss_tensor.item()

        stop_flag = torch.tensor([1.0 if _stop_event.is_set() else 0.0], device=device)
        dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
        if stop_flag.item() > 0:
            interrupted = True
            if rank == 0:
                print("\nTraining interrupted by user (after validate_epoch).")
            break

        # Step scheduler on all ranks (valid_loss is identical after all_reduce)
        # Read before step(): afterwards it is the next epoch's LR, and after the
        # last epoch a warm restart reports the peak LR for an epoch that never runs.
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        # Per epoch, node-weighted optimization and evaluation losses.
        if rank == 0:
            valid_str = f"Valid: {valid_loss:.2e} " if has_val else ""
            print(
                f"Epoch {epoch}/{config['training_epochs']} "
                f"TrainOpt: {train_loss:.2e} "
                f"TrainEval: {train_eval_loss:.2e} "
                f"{valid_str}"
                f"LR: {current_lr:.2e}"
            )

        if log_file and rank == 0:
            with open(log_file, 'a') as f:
                val_str = f"Valid {valid_loss:.4e}" if has_val else "Valid skipped"
                f.write(
                    f"Elapsed: {time.time() - start_time:.2f}s "
                    f"Epoch {epoch} TrainOpt {train_loss:.4e} "
                    f"TrainEval {train_eval_loss:.4e} "
                    f"{val_str} LR: {current_lr:.4e}\n"
                )

        # Periodically test the model on the test set
        # Use unwrapped model to avoid DDP deadlock (only rank 0 runs this)
        # Barrier ensures all ranks wait so rank 1+ don't race into next epoch's
        # DDP forward/backward while rank 0 is still running test_model
        test_interval = int(config.get('test_interval', 10))
        last_epoch = epoch == config.get('training_epochs') - 1
        if epoch % test_interval == 0 or last_epoch:
            if rank == 0:
                run_periodic_test(eval_model, test_loader, device, config, epoch, train_dataset)
            dist.barrier(device_ids=[gpu_id])

        # No validation split: keep the latest model at every val_interval
        # epoch (the last epoch is saved after the loop).
        if rank == 0 and not has_val and epoch % val_interval == 0 and not last_epoch:
            save_checkpoint(
                epoch, ddp_model.module, ema_model, optimizer, scheduler,
                train_loss, valid_loss, config, train_dataset, modelname,
            )

    if rank == 0:
        if interrupted:
            print("\nTraining interrupted. No checkpoint saved.")
        else:
            save_checkpoint(
                epoch, ddp_model.module, ema_model, optimizer, scheduler,
                train_loss, valid_loss, config, train_dataset, modelname,
            )
            if has_val:
                print(f"\nTraining finished. Final model saved at epoch {epoch} with validation loss {valid_loss:.2e}")
            else:
                print(f"\nTraining finished. Final model saved at epoch {epoch} with training loss {train_loss:.2e}")

    cleanup_dataloaders(train_loader, val_loader, test_loader)

    # Every rank drops its hierarchy-cache handle first; only then may rank 0
    # delete the file (Windows refuses a delete while any rank holds it open).
    # Skipped after an interrupt: a rank may already be gone, and collectives on
    # a half-dead group hang. The next run's _prune_siblings collects the file.
    release_hierarchy_cache(config, train_dataset, val_dataset, test_dataset, delete=False)
    if not interrupted:
        try:
            dist.barrier(device_ids=[gpu_id])
        except Exception:
            return
        if rank == 0:
            release_hierarchy_cache(config, train_dataset)

def setup_distributed(rank, world_size, gpu_id, port):
    """Initialize distributed training process group.

    Args:
        rank: Process rank (0 to world_size-1)
        world_size: Total number of processes
        gpu_id: Physical GPU ID to use for this rank
        port: TCP port for the rendezvous store
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = port

    dist.init_process_group(
        backend='nccl' if torch.cuda.is_available() else 'gloo',
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(minutes=60)
    )

    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
