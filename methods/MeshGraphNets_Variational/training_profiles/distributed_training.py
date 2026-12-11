import contextlib
import os
import signal
import threading
import time
import datetime
import traceback

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader

from training_profiles.setup import (
    build_dataset_splits,
    build_model_and_ema,
    build_optimizer_scheduler,
    cleanup_dataloaders,
    dump_memory_snapshot,
    init_log_file,
    log_model_summary,
    release_hierarchy_cache,
    resolve_prior_type,
    save_checkpoint,
    start_memory_history,
)
from training_profiles.ar_rollout import ar_rt_enabled
from training_profiles.training_loop import (
    bank_joint_checkpoint,
    evaluate_vae_learned_prior_epoch,
    evaluate_vae_posterior_epoch,
    freeze_for_prior_fit,
    log_training_config,
    run_periodic_test,
    train_epoch,
    train_prior_epoch,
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

@contextlib.contextmanager
def _rank0_only_eval(module):
    """Run a rank-0-only evaluation without the cross-rank MMD gather.

    Validation and the periodic test run on rank 0 alone, but the posterior
    forward reaches `_mmd` -> `gather_across_ranks`, an all_gather the other
    ranks never join: rank 0 blocks in the collective and the rest in the
    loss broadcast, forever. (Since `mmd_gather_ranks` defaulted to true, on
    2026-11-18, every multi-GPU run with the MMD regularizer and validation
    deadlocked at its first validation.) MMD is not part of the validation
    metrics, so switching the gather off here changes no reported number.
    """
    inner = module.model            # MeshGraphNets wrapper -> EncoderProcessorDecoder
    saved = inner.mmd_gather_ranks
    inner.mmd_gather_ranks = False
    try:
        yield
    finally:
        inner.mmd_gather_ranks = saved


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

    # Normalize prior selection BEFORE building the model so MeshGraphNets reads
    # the same `prior_type` on every rank.
    prior_type = resolve_prior_type(config)
    if rank == 0 and config.get('use_vae', False):
        print(f"Prior mode: {prior_type}")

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
    train_dataset, val_dataset, test_dataset = build_dataset_splits(config, split_seed)
    if torch.cuda.is_available() and rank == 0:
        print(f'After dataset load: {torch.cuda.memory_allocated()/1e9:.2f}GB')

    if rank == 0:
        print("Writing train-derived normalization stats to HDF5...")
        train_dataset.write_preprocessing_to_hdf5(split_seed)
        if config.get('use_node_types', False) and train_dataset.num_node_types is not None:
            print(f"  Node types enabled: {train_dataset.num_node_types} types will be added to input")
    # device_ids pins the barrier to this rank's GPU. Without it NCCL guesses,
    # and every rank guessing device 0 leaves four extra CUDA contexts on GPU 0
    # (a few hundred MB each) for the rest of the run -- GPU 0 is already the
    # heaviest rank since it alone runs validation and the periodic test.
    dist.barrier(device_ids=[gpu_id] if torch.cuda.is_available() else None)

    # Create distributed samplers
    if rank == 0:
        print("\nCreating dataloaders (distributed train, rank-0 eval)...")
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)

    # Create dataloaders
    num_workers = int(config.get('num_workers', 0))
    # Page-locking is serialized in the CUDA driver and these batches are large,
    # variable-size graphs, so the pinned-buffer cache does not get reused. With
    # several ranks x several workers all pinning, that lock can cost more than
    # the faster host-to-device copy buys -- measured at 0.17x a single GPU on an
    # 8-rank run. Default is the historical behaviour; set pin_memory False in the
    # config to take it out of the path.
    pin_memory = bool(config.get('pin_memory', torch.cuda.is_available()))
    config['_pin_memory'] = pin_memory
    mp_context = 'spawn' if num_workers > 0 else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=int(config.get('prefetch_factor', 4)) if num_workers > 0 else None,
        multiprocessing_context=mp_context,
    )

    # The validation loader is rank-0 only and NOT sharded: every other rank
    # blocks on the broadcast below while it runs, so its cost does not fall
    # with world_size. `batch_size` is PER RANK, so a DDP run that lowers it to
    # hold the global batch would also shrink this loader and multiply the
    # number of validation batches. val_batch_size keeps the two independent.
    val_batch_size = int(config.get('val_batch_size', config['batch_size']))
    # train_ratio 1.0 (the default) leaves val and test empty: no loaders, the
    # latest epoch is the kept checkpoint (see the single-GPU trainer).
    has_val = len(val_dataset) > 0
    if rank == 0 and not has_val:
        print("No validation split (train_ratio 1.0): validation skipped; the kept "
              "checkpoint is the latest epoch (saved every val_interval epochs and at the end).")
    if rank == 0 and has_val:
        val_loader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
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
        # stochastic_mode noise is the same case: noise_draws forwards, one backward.
        noise_mode = bool(getattr(model, 'noise_mode', False))
        static_graph = ar_rt_enabled(config) or noise_mode
        if static_graph:
            why = 'AR-RT unrolling' if ar_rt_enabled(config) else 'stochastic_mode noise draws'
            print(f"  DDP: static_graph=True (required by {why})")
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

    best_valid_loss = float('inf')
    last_valid_loss = float('inf')
    last_saved_epoch = -1

    # ---- Optimizer / Scheduler ----
    if rank == 0:
        print("\nInitializing optimizer...")
    total_epochs = config.get('training_epochs')
    optimizer, scheduler, warmup_epochs, cosine_T0 = build_optimizer_scheduler(
        config, ddp_model.parameters(), total_epochs
    )
    use_fused = torch.cuda.is_available()
    if rank == 0:
        print(
            f"Optimizer: Adam (fused={use_fused}, coupled L2 "
            f"weight_decay={float(config.get('weight_decay', 0.0))})"
        )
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

    mem_recording = start_memory_history(rank)

    # Synchronize all processes before starting training
    dist.barrier(device_ids=[gpu_id])

    modelname = config.get('modelpath')
    use_vae = config.get('use_vae', False)
    reg_name = str(config.get('latent_reg', 'mmd')).lower().strip()
    # Number of prior samples per graph used for the CRPS validation score
    # (consumed inside evaluate_vae_learned_prior_epoch); validate it here.
    if use_vae and int(config.get('vae_valid_prior_samples', 8)) < 1:
        raise ValueError("vae_valid_prior_samples must be >= 1")

    # prior_freeze_epoch > 0: the last epochs are a prior-only tail (simulator
    # frozen, latent standardization fitted on the pooled training set, fresh
    # cosine over the prior). The tail steps the bare prior, outside the DDP
    # wrapper: train_prior_epoch averages its gradients over the ranks itself,
    # and freeze_for_prior_fit gathers every rank's shard before fitting, so
    # every rank holds the same prior throughout. See training_loop.
    prior_freeze = int(config.get('prior_freeze_epoch', 0) or 0)
    if prior_freeze and int(config.get('prior_moment_calibration_epochs', 0) or 0) > 0:
        # The moment/residual split is not wired through the ranks. Preflight
        # refuses this too; this is the last line of defence.
        raise NotImplementedError(
            'prior_moment_calibration_epochs is supported on a single GPU only; set '
            'gpu_ids to one card or prior_moment_calibration_epochs 0')
    if int(config.get('local_warmup_epochs', 0) or 0) > 0:
        # The z_g snapshot is one full pass over the training set and the
        # checkpoint selection restarts at the warmup's end; neither is
        # wired through the DDP ranks. Preflight refuses this too.
        raise NotImplementedError(
            'local_warmup_epochs is supported on a single GPU only; set gpu_ids '
            'to one card or local_warmup_epochs 0')
    best_by = str(config.get('best_by', 'recon')).lower().strip()
    val_interval = int(config.get('val_interval', 1))

    interrupted = False
    for epoch in range(config.get('training_epochs')):
        # Set epoch for distributed sampler (important for shuffling)
        train_sampler.set_epoch(epoch)

        if prior_freeze and epoch == prior_freeze:
            # Every rank: the gather inside is a collective. `model` is the
            # module under ddp_model; the DDP wrapper is never called again.
            optimizer, scheduler = freeze_for_prior_fit(
                model, ema_model, train_loader, device, config,
                remaining_epochs=total_epochs - epoch,
            )
            # Keep the joint-phase best beside the checkpoint and restart the
            # selection, as the single-GPU trainer does (only rank 0 saves).
            if rank == 0:
                bank_joint_checkpoint(modelname, last_saved_epoch, best_valid_loss, best_by)
            best_valid_loss = float('inf')
            last_saved_epoch = -1
            dist.barrier(device_ids=[gpu_id] if torch.cuda.is_available() else None)
        in_prior_tail = bool(prior_freeze and epoch >= prior_freeze)
        if in_prior_tail:
            train_metrics = train_prior_epoch(model, train_loader, optimizer, device, config, epoch, ema_model=ema_model)
        else:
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

        if use_vae and 'reg_mean' in train_metrics:
            reg_tensor = torch.tensor([train_metrics['reg_mean']], device=device, dtype=torch.float64)
            dist.all_reduce(reg_tensor, op=dist.ReduceOp.SUM)
            train_metrics['reg_mean'] = (reg_tensor[0] / world_size).item()
        for key in ('aux_mean', 'prior_loss_mean', 'kl_anchor_mean'):
            if use_vae and key in train_metrics:
                term = torch.tensor([train_metrics[key]], device=device, dtype=torch.float64)
                dist.all_reduce(term, op=dist.ReduceOp.SUM)
                train_metrics[key] = (term[0] / world_size).item()
        if use_vae and 'total_mean' in train_metrics:
            total_tensor = torch.tensor(
                [train_metrics['total_mean'] * train_metrics['count']],
                device=device, dtype=torch.float64,
            )
            dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
            train_metrics['total_mean'] = (total_tensor[0] / train_totals[1]).item()

        last_epoch = epoch == total_epochs - 1
        do_val = has_val and ((epoch % val_interval == 0) or last_epoch)
        eval_model = ema_model.module if ema_model is not None else model
        valid_metrics, valid_learned_prior_metrics = {}, None
        if rank == 0 and do_val:
            with _rank0_only_eval(eval_model):
                if use_vae:
                    valid_metrics = evaluate_vae_posterior_epoch(
                        eval_model, val_loader, device, config, epoch,
                        progress_name='Valid'
                    )
                    # Inference-mirroring eval: z from the learned p(z|graph).
                    # Produces the CRPS score (and the [PriorDiag] spread
                    # diagnostic). None when the model has no learned prior.
                    valid_learned_prior_metrics = evaluate_vae_learned_prior_epoch(
                        eval_model, val_loader, device, config, epoch,
                        progress_name='CRPS'
                    )
                else:
                    valid_metrics = validate_epoch(eval_model, val_loader, device, config, epoch)
            valid_loss = valid_metrics['mean']
        elif rank == 0:
            valid_loss = last_valid_loss  # reuse last known for checkpoint metadata
        else:
            valid_loss = 0.0
        valid_loss_tensor = torch.tensor([valid_loss], device=device)
        dist.broadcast(valid_loss_tensor, src=0)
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
        # Rank 0 only: it is the rank that also runs validation and the periodic
        # test, so its footprint is the one that OOMs first. A peak that keeps
        # climbing means reshuffling is still drawing heavier batches; a reserved
        # far above peak means allocator fragmentation.
        vram_str = (f" | VRAM peak={train_metrics.get('peak_gb', 0.0):.2f}GB "
                    f"reserved={train_metrics.get('reserved_gb', 0.0):.2f}GB")
        crps_str = ''
        if valid_learned_prior_metrics is not None and 'crps' in valid_learned_prior_metrics:
            crps_str = f" | CRPS  {valid_learned_prior_metrics['crps']:.2e}"
        if rank == 0:
            if in_prior_tail:
                # Only the prior's flow-matching loss is optimised here; printing
                # the joint slots as 0.00e+00 would read as a perfect fit.
                val_str = f" | Valid  recon={valid_loss:.2e}" if do_val else ''
                print(
                    f"Epoch {epoch}/{total_epochs} LR: {current_lr:.2e} | "
                    f"PRIOR-FIT  fm={train_metrics.get('prior_loss_mean', 0.0):.2e} "
                    f"(simulator frozen)"
                    f"{val_str}{crps_str}{vram_str}"
                )
            elif use_vae:
                val_str = (
                    f" | Valid  recon={valid_loss:.2e} {reg_name}={valid_metrics.get('reg_mean', 0.0):.2e} "
                    f"total={valid_metrics.get('total_mean', valid_loss):.2e}"
                ) if do_val else ''
                print(
                    f"Epoch {epoch}/{total_epochs} LR: {current_lr:.2e} | "
                    f"Train  recon={train_loss:.2e} {reg_name}={train_metrics.get('reg_mean', 0.0):.2e} total={train_metrics.get('total_mean', train_loss):.2e}"
                    f"{val_str}{crps_str}{vram_str}"
                )
            else:
                val_str = f"Valid: {valid_loss:.2e} " if do_val else ''
                print(
                    f"Epoch {epoch}/{total_epochs} "
                    f"Train: {train_loss:.2e} "
                    f"{val_str}"
                    f"LR: {current_lr:.2e}"
                    f"{vram_str}"
                )

        # Only rank 0 saves checkpoints — only when validation improves or on last epoch.
        if rank == 0:
            # best_by crps: rank checkpoints by the inference-mirroring CRPS
            # (z from the learned prior) instead of posterior reconstruction --
            # recon can improve while the generative path degrades.
            select_loss = valid_loss
            if (best_by == 'crps'
                    and valid_learned_prior_metrics is not None
                    and 'crps' in valid_learned_prior_metrics):
                select_loss = float(valid_learned_prior_metrics['crps'])
            is_best = do_val and select_loss < best_valid_loss
            # No validation split: keep the latest model, on the validation cadence.
            save_latest = not has_val and (epoch % val_interval == 0 or last_epoch)
            # `modelname` holds ONE checkpoint, so saving unconditionally on the
            # final epoch overwrote the best one — which left `best_by` mattering
            # only for runs that were killed early. Keep the best; fall back to
            # the last epoch only when validation never saved anything at all.
            if is_best or save_latest or (last_epoch and last_saved_epoch < 0):
                if is_best:
                    best_valid_loss = select_loss
                if do_val:
                    last_valid_loss = valid_loss
                last_saved_epoch = epoch
                save_checkpoint(
                    epoch, ddp_model.module, ema_model, optimizer, scheduler,
                    train_loss, valid_loss, config, train_dataset, modelname,
                )
                reason = []
                if is_best:
                    reason.append(f"new best ({valid_loss:.2e})")
                if save_latest:
                    reason.append("latest epoch (no validation split)")
                elif last_epoch and not is_best:
                    reason.append("last epoch; no validated checkpoint existed")
                print(f"  -> Model saved at epoch {epoch}: {', '.join(reason)}")

        if log_file and rank == 0:
            with open(log_file, 'a') as f:
                if use_vae:
                    # The other train terms, for the loss plots (val has no aux/prior)
                    train_extra = ''.join(
                        f" {short}={train_metrics[key]:.4e}"
                        for key, short in (('aux_mean', 'aux'), ('prior_loss_mean', 'prior'),
                                           ('kl_anchor_mean', 'kl_anchor'))
                        if key in train_metrics)
                    val_str = (
                        f"Valid recon={valid_loss:.4e} {reg_name}={valid_metrics.get('reg_mean', 0.0):.4e} "
                        f"total={valid_metrics.get('total_mean', valid_loss):.4e}"
                    ) if do_val else "Valid skipped"
                    if valid_learned_prior_metrics is not None and 'crps' in valid_learned_prior_metrics:
                        val_str += f" | CRPS {valid_learned_prior_metrics['crps']:.4e}"
                    f.write(
                        f"Elapsed: {time.time() - start_time:.2f}s "
                        f"Epoch {epoch} LR: {current_lr:.4e} | "
                        f"Train recon={train_loss:.4e} {reg_name}={train_metrics.get('reg_mean', 0.0):.4e} total={train_metrics.get('total_mean', train_loss):.4e}{train_extra} | "
                        f"{val_str}{vram_str}\n"
                    )
                else:
                    val_str = f"Valid {valid_loss:.4e}" if do_val else "Valid skipped"
                    f.write(
                        f"Elapsed: {time.time() - start_time:.2f}s "
                        f"Epoch {epoch} Train {train_loss:.4e} "
                        f"{val_str} LR: {current_lr:.4e}"
                        f"{vram_str}\n"
                    )

        # Periodically test the model on the test set
        # Use unwrapped model to avoid DDP deadlock (only rank 0 runs this)
        # Barrier ensures all ranks wait so rank 1+ don't race into next epoch's
        # DDP forward/backward while rank 0 is still running test_model
        test_interval = int(config.get('test_interval', 10))
        if epoch % test_interval == 0 or last_epoch:
            if rank == 0:
                with _rank0_only_eval(eval_model):
                    run_periodic_test(eval_model, test_loader, device, config, epoch, train_dataset)
            dist.barrier(device_ids=[gpu_id] if torch.cuda.is_available() else None)

        if rank == 0:
            dump_memory_snapshot(epoch, mem_recording, config)

    if rank == 0:
        if interrupted:
            criterion = str(config.get("best_by", "recon")).lower().strip()
            print(f"\nTraining interrupted. Kept checkpoint: epoch "
                  f"{last_saved_epoch} (best by {criterion}), validation "
                  f"loss {last_valid_loss:.2e}")
        else:
            # Kept checkpoint is the BEST one, not the final epoch.
            criterion = (str(config.get("best_by", "recon")).lower().strip() if has_val
                         else "latest epoch, no validation split")
            print(f"\nTraining finished. Kept checkpoint: epoch "
                  f"{last_saved_epoch} (best by {criterion}), validation "
                  f"loss {last_valid_loss:.2e}")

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
