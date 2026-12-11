import os
import random
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from general_modules.resume_state import TrainingResume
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
from training_profiles.training_loop import (
    evaluate_vae_learned_prior_epoch,
    bank_joint_checkpoint,
    bank_moment_checkpoint,
    evaluate_vae_posterior_epoch,
    freeze_for_prior_fit,
    freeze_moments_for_residual_fit,
    log_training_config,
    run_periodic_test,
    set_zg_anchor,
    snapshot_zg_posterior,
    train_epoch,
    train_prior_epoch,
    validate_epoch,
)


def _saved_past(modelpath, switch_epoch):
    """True when `modelpath` holds a checkpoint from `switch_epoch` on. In a
    resumed run that means a cut-off launch already passed the switch and banked
    the previous stage's best; banking again would copy the new stage's model."""
    if not modelpath or not os.path.exists(modelpath):
        return False
    try:
        saved = torch.load(modelpath, map_location='cpu', weights_only=False)
    except Exception:
        return False
    return int(saved.get('epoch', -1)) >= switch_epoch


def single_worker(config, config_filename='config.txt'):
    """Single GPU/CPU training entry point."""
    gpu_ids = config.get('gpu_ids')
    print("Starting single-process training...")

    # A controlled architecture sweep needs identical initialization, data
    # order and stochastic posterior/FM draws across arms. split_seed controls
    # only the membership of each split; it does not seed any of these streams.
    training_seed = int(config.get('training_seed', 42))
    random.seed(training_seed)
    np.random.seed(training_seed)
    torch.manual_seed(training_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_seed)
    print(f"Training RNG seed: {training_seed}")

    # Normalize prior selection BEFORE any model is built. MeshGraphNets reads
    # `prior_type` in __init__ to decide whether to instantiate self.prior.
    prior_type = resolve_prior_type(config)
    if config.get('use_vae', False):
        print(f"Prior mode: {prior_type}")

    if torch.cuda.is_available():
        gpu_id = gpu_ids
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
        print(f'Using physical GPU {gpu_id}, device: {device}')
        print(f'Initial GPU memory: {torch.cuda.memory_allocated()/1e9:.2f}GB')
    else:
        device = torch.device('cpu')
        print(f'Using device: {device}')

    # ---- Dataset ----
    print("\nLoading dataset...")
    split_seed = int(config.get('split_seed', 42))
    train_dataset, val_dataset, test_dataset = build_dataset_splits(config, split_seed)
    if torch.cuda.is_available():
        print(f'After dataset load: {torch.cuda.memory_allocated()/1e9:.2f}GB')

    print("Writing train-derived normalization stats to HDF5...")
    train_dataset.write_preprocessing_to_hdf5(split_seed)

    if config.get('use_node_types', False) and train_dataset.num_node_types is not None:
        print(f"  Node types enabled: {train_dataset.num_node_types} types will be added to input")

    # ---- DataLoaders ----
    print("\nCreating dataloaders...")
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
    train_generator = torch.Generator().manual_seed(training_seed)
    val_generator = torch.Generator().manual_seed(training_seed + 1)
    test_generator = torch.Generator().manual_seed(training_seed + 2)
    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=int(config.get('prefetch_factor', 4)) if num_workers > 0 else None,
        multiprocessing_context=mp_context, generator=train_generator,
    )
    # train_ratio 1.0 (the default) leaves val and test empty; a shuffling
    # DataLoader refuses an empty dataset, so those loaders are None.
    has_val = len(val_dataset) > 0
    val_loader = DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        multiprocessing_context=mp_context, generator=val_generator,
    ) if has_val else None
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=True, pin_memory=pin_memory,
        generator=test_generator,
    ) if len(test_dataset) > 0 else None
    if not has_val:
        print("No validation split (train_ratio 1.0): validation skipped; the kept "
              "checkpoint is the latest epoch (saved every val_interval epochs and at the end).")

    if torch.cuda.is_available():
        print(f'After dataloader creation: {torch.cuda.memory_allocated()/1e9:.2f}GB')

    # ---- Model ----
    print("\nInitializing model...")
    model, ema_model = build_model_and_ema(config, device)
    if torch.cuda.is_available():
        print(f'After model initialization: {torch.cuda.memory_allocated()/1e9:.2f}GB')

    log_model_summary(model, config, ema_model)

    # ---- Optimizer / Scheduler ----
    print("\nInitializing optimizer...")
    total_epochs = config.get('training_epochs')
    optimizer, scheduler, warmup_epochs, cosine_T0 = build_optimizer_scheduler(
        config, model.parameters(), total_epochs
    )
    use_fused = torch.cuda.is_available()
    print(
        f"Optimizer: Adam (fused={use_fused}, coupled L2 "
        f"weight_decay={float(config.get('weight_decay', 0.0))})"
    )
    print(f"Scheduler: LinearLR warmup ({warmup_epochs} epochs) -> "
          f"CosineAnnealingWarmRestarts (T_0={cosine_T0}, T_mult=1, eta_min=1e-8)")

    if torch.cuda.is_available():
        print(f'After optimizer creation: {torch.cuda.memory_allocated()/1e9:.2f}GB')
        print(f'Peak memory so far: {torch.cuda.max_memory_allocated()/1e9:.2f}GB')

    log_training_config(config)

    modelname = config.get('modelpath')
    # prior_freeze_epoch > 0 turns the last epochs into a prior-only tail:
    # simulator frozen, latent standardization fitted, fresh cosine over
    # the prior alone. See training_loop.freeze_for_prior_fit.
    prior_freeze = int(config.get('prior_freeze_epoch', 0) or 0)
    moment_calibration = int(config.get('prior_moment_calibration_epochs', 0) or 0)
    moment_switch = prior_freeze + moment_calibration
    # local_warmup_epochs > 0 (hybrid): z_l withheld from every graph until
    # then; zg_anchor_weight > 0 keeps each sample's z_g near the posterior it
    # had at that point. See training_loop.snapshot_zg_posterior.
    hybrid = str(config.get('latent_type', 'global')).lower().strip() == 'hybrid'
    local_warmup = int(config.get('local_warmup_epochs', 0) or 0) if hybrid else 0
    zg_anchor_on = local_warmup > 0 and float(config.get('zg_anchor_weight', 0) or 0) > 0
    zg_anchor = None
    if getattr(model, 'noise_mode', False):
        # These schedules act on the posterior or the prior, which noise mode
        # does not build. Preflight refuses this too.
        for name, on in (('prior_freeze_epoch', prior_freeze > 0),
                         ('local_warmup_epochs', local_warmup > 0),
                         ('zg_anchor_weight',
                          float(config.get('zg_anchor_weight', 0) or 0) > 0)):
            if on:
                raise ValueError(f'{name} schedules the posterior or the prior; '
                                 f'stochastic_mode noise has neither. Set it to 0.')

    best_valid_loss = float('inf')
    last_valid_loss = float('inf')
    last_saved_epoch = -1
    start_epoch, elapsed_before = 0, 0.0
    resume = TrainingResume(config, modelname)
    state = resume.load()
    if state is not None:
        start_epoch, elapsed_before = state['epoch'] + 1, state['elapsed']
        # A state from inside the prior-only tail: re-apply its freeze and
        # rebuild its optimizer before loading their state.
        if prior_freeze and start_epoch > prior_freeze:
            optimizer, scheduler = freeze_for_prior_fit(
                model, ema_model, train_loader, device, config,
                remaining_epochs=total_epochs - prior_freeze, fit_standardization=False,
            )
            if moment_calibration > 0 and start_epoch > moment_switch:
                optimizer, scheduler = freeze_moments_for_residual_fit(
                    model, config, remaining_epochs=total_epochs - moment_switch,
                )
        model.load_state_dict(state['model'])
        if ema_model is not None:
            ema_model.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        # A persistent-worker loader draws its worker base seed from its generator
        # only when its iterator is first built; build it now, before the
        # generators are restored, so that draw matches the uninterrupted run.
        for loader in (train_loader, val_loader):
            if loader is not None and loader.persistent_workers:
                iter(loader)
        # The loaders shuffle from their own generators, outside the global RNG.
        for generator, generator_state in zip(
                (train_generator, val_generator, test_generator), state['loaders']):
            generator.set_state(generator_state)
        best_valid_loss = state['best_valid_loss']
        last_valid_loss = state['last_valid_loss']
        last_saved_epoch = state['last_saved_epoch']
        zg_anchor = state.get('zg_anchor')
        if zg_anchor is not None:
            set_zg_anchor(model, zg_anchor)
        del state

    print("\n" + "=" * 60)
    print("Starting training loop...")
    print("=" * 60 + "\n")
    start_time = time.time() - elapsed_before

    # ---- Logging ----
    log_file = init_log_file(config, config_filename, resumed_at=start_epoch or None)

    use_vae = config.get('use_vae', False)
    # Number of prior samples per graph used for the CRPS validation score
    # (consumed inside evaluate_vae_learned_prior_epoch); validate it here.
    if use_vae and int(config.get('vae_valid_prior_samples', 8)) < 1:
        raise ValueError("vae_valid_prior_samples must be >= 1")

    val_interval = int(config.get('val_interval', 1))
    mem_recording = start_memory_history()

    try:
        resume.restore_rng()
        for epoch in range(start_epoch, total_epochs):
            if local_warmup and epoch == local_warmup:
                # The warmup model reads z_g only; checkpoint selection
                # restarts so the kept model is one that has seen z_l.
                print(f"\n  [local-warmup] epoch {epoch}: z_l enters the processor; "
                      f"checkpoint selection restarts")
                best_valid_loss = float('inf')
                last_saved_epoch = -1
                if zg_anchor_on and zg_anchor is None:
                    zg_anchor = snapshot_zg_posterior(model, train_loader, device, config)
                    set_zg_anchor(model, zg_anchor)
            if prior_freeze and epoch == prior_freeze:
                optimizer, scheduler = freeze_for_prior_fit(
                    model, ema_model, train_loader, device, config,
                    remaining_epochs=total_epochs - epoch,
                )
                # The tail is the treatment. `modelname` holds one checkpoint
                # chosen by best_by over the whole run, so a joint-phase CRPS no
                # tail epoch beats would keep a joint model in it and the arm
                # would evaluate a model the tail never touched. Keep that joint
                # best beside it and restart the selection for the tail.
                if not (start_epoch and _saved_past(modelname, epoch)):
                    bank_joint_checkpoint(
                        modelname, last_saved_epoch, best_valid_loss,
                        str(config.get('best_by', 'recon')).lower().strip(),
                    )
                best_valid_loss = float('inf')
                last_saved_epoch = -1
            if (prior_freeze and moment_calibration > 0
                    and epoch == moment_switch):
                optimizer, scheduler = freeze_moments_for_residual_fit(
                    model, config, remaining_epochs=total_epochs - epoch,
                )
                if not (start_epoch and _saved_past(modelname, epoch)):
                    bank_moment_checkpoint(
                        modelname, last_saved_epoch, best_valid_loss,
                        str(config.get('best_by', 'recon')).lower().strip(),
                    )
                best_valid_loss = float('inf')
                last_saved_epoch = -1
            if prior_freeze and epoch >= prior_freeze:
                train_metrics = train_prior_epoch(
                    model, train_loader, optimizer, device, config, epoch, ema_model=ema_model,
                )
            else:
                train_metrics = train_epoch(
                    model, train_loader, optimizer, device, config, epoch, ema_model=ema_model,
                )

            train_loss = train_metrics['mean']
            # Read before step(): afterwards it is the next epoch's LR, and after the
            # last epoch a warm restart reports the peak LR for an epoch that never runs.
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()
            # A peak that keeps climbing across epochs means reshuffling is still
            # drawing heavier batches; a reserved far above peak is allocator
            # fragmentation. Neither is visible from memory_allocated().
            vram_str = (f" | VRAM peak={train_metrics.get('peak_gb', 0.0):.2f}GB "
                        f"reserved={train_metrics.get('reserved_gb', 0.0):.2f}GB")

            do_val = has_val and ((epoch % val_interval == 0) or (epoch == total_epochs - 1))

            eval_model = ema_model.module if ema_model is not None else model
            if do_val:
                if use_vae:
                    valid_metrics = evaluate_vae_posterior_epoch(
                        eval_model, val_loader, device, config, epoch, progress_name='Valid'
                    )
                    # Inference-mirroring eval: z from the learned p(z|graph).
                    # Produces the CRPS score (and the [PriorDiag] spread
                    # diagnostic). None when the model has no learned prior.
                    valid_learned_prior_metrics = evaluate_vae_learned_prior_epoch(
                        eval_model, val_loader, device, config, epoch,
                        progress_name='CRPS'
                    )
                else:
                    valid_metrics      = validate_epoch(eval_model, val_loader, device, config, epoch)
                    valid_learned_prior_metrics = None
                valid_loss = valid_metrics['mean']
            else:
                valid_loss = last_valid_loss  # reuse last known for checkpoint metadata
                valid_metrics = {}
                valid_learned_prior_metrics = None

            # best_by crps: rank checkpoints by the inference-mirroring CRPS
            # (z from the learned prior) instead of posterior reconstruction.
            # Posterior recon can keep improving while the generative path
            # degrades; for a model whose product is the generated distribution,
            # CRPS is the metric that matches the objective.
            select_loss = valid_loss
            if (str(config.get('best_by', 'recon')).lower().strip() == 'crps'
                    and valid_learned_prior_metrics is not None
                    and 'crps' in valid_learned_prior_metrics):
                select_loss = float(valid_learned_prior_metrics['crps'])

            in_prior_tail = bool(prior_freeze and epoch >= prior_freeze)
            if in_prior_tail:
                # The tail optimises ONLY the prior's flow-matching loss, so the
                # recon / latent-regularizer / aux slots are genuinely not being trained. Printing
                # them as 0.00e+00 on the joint line would read as "reconstruction
                # is perfect" to anyone tailing the log.
                crps_str = ''
                if (do_val and valid_learned_prior_metrics is not None
                        and 'crps' in valid_learned_prior_metrics):
                    crps_str = f" | CRPS  {valid_learned_prior_metrics['crps']:.2e}"
                val_str = f" | Valid  recon={valid_loss:.2e}" if do_val else ''
                if moment_calibration > 0 and epoch < moment_switch:
                    prior_stage = 'moments'
                elif moment_calibration > 0:
                    prior_stage = 'residual_fm'
                else:
                    prior_stage = 'fm'
                print(
                    f"Epoch {epoch}/{total_epochs} LR: {current_lr:.2e} | "
                    f"PRIOR-FIT  {prior_stage}={train_metrics.get('prior_loss_mean', 0.0):.2e} "
                    f"(simulator frozen)"
                    f"{val_str}{crps_str}{vram_str}"
                )
            elif use_vae:
                reg_name    = str(config.get('latent_reg', 'mmd')).lower().strip()
                train_reg   = train_metrics.get('reg_mean', 0.0)
                train_aux   = train_metrics.get('aux_mean', 0.0)
                train_total = train_metrics.get('total_mean', train_loss)
                zg_str = (f" zg_anchor={train_metrics['zg_anchor_mean']:.2e}"
                          if 'zg_anchor_mean' in train_metrics else '')
                if do_val:
                    valid_reg   = valid_metrics.get('reg_mean', 0.0)
                    valid_total = valid_metrics.get('total_mean', valid_loss)
                    crps_str = ''
                    if (valid_learned_prior_metrics is not None
                            and 'crps' in valid_learned_prior_metrics):
                        crps_str = f" | CRPS  {valid_learned_prior_metrics['crps']:.2e}"
                    print(
                        f"Epoch {epoch}/{total_epochs} LR: {current_lr:.2e} | "
                        f"Train  recon={train_loss:.2e} {reg_name}={train_reg:.2e} aux={train_aux:.2e}{zg_str} total={train_total:.2e} | "
                        f"Valid  recon={valid_loss:.2e} {reg_name}={valid_reg:.2e} total={valid_total:.2e}"
                        f"{crps_str}{vram_str}"
                    )
                else:
                    print(
                        f"Epoch {epoch}/{total_epochs} LR: {current_lr:.2e} | "
                        f"Train  recon={train_loss:.2e} {reg_name}={train_reg:.2e} aux={train_aux:.2e}{zg_str} total={train_total:.2e}"
                        f"{vram_str}"
                    )
            else:
                if do_val:
                    print(
                        f"Epoch {epoch}/{total_epochs} "
                        f"Train: {train_loss:.2e} "
                        f"Valid: {valid_loss:.2e} LR: {current_lr:.2e}"
                        f"{vram_str}"
                    )
                else:
                    print(
                        f"Epoch {epoch}/{total_epochs} "
                        f"Train: {train_loss:.2e} LR: {current_lr:.2e}"
                        f"{vram_str}"
                    )

            last_epoch = (epoch == total_epochs - 1)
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
                save_checkpoint(
                    epoch, model, ema_model, optimizer, scheduler,
                    train_loss, valid_loss, config, train_dataset, modelname,
                )
                last_saved_epoch = epoch
                reason = []
                if is_best:
                    reason.append(f"new best ({valid_loss:.2e})")
                if save_latest:
                    reason.append("latest epoch (no validation split)")
                elif last_epoch and not is_best:
                    reason.append("last epoch; no validated checkpoint existed")
                print(f"  -> Model saved at epoch {epoch}: {', '.join(reason)}")

            if log_file:
                with open(log_file, 'a') as f:
                    elapsed = time.time() - start_time
                    if use_vae:
                        reg_name = str(config.get('latent_reg', 'mmd')).lower().strip()
                        val_str = (
                            f"Valid recon={valid_loss:.4e} {reg_name}={valid_metrics.get('reg_mean',0):.4e} "
                            f"total={valid_metrics.get('total_mean',valid_loss):.4e}"
                        ) if do_val else "Valid skipped"
                        if (do_val and valid_learned_prior_metrics is not None
                                and 'crps' in valid_learned_prior_metrics):
                            val_str += (
                                f" | CRPS {valid_learned_prior_metrics['crps']:.4e}"
                            )
                        # The other train terms, for the loss plots (val has no aux/prior)
                        train_extra = ''.join(
                            f" {short}={train_metrics[key]:.4e}"
                            for key, short in (('aux_mean', 'aux'), ('prior_loss_mean', 'prior'),
                                               ('kl_anchor_mean', 'kl_anchor'),
                                               ('zg_anchor_mean', 'zg_anchor'))
                            if key in train_metrics)
                        f.write(
                            f"Elapsed: {elapsed:.2f}s Epoch {epoch} LR: {current_lr:.4e} | "
                            f"Train recon={train_loss:.4e} {reg_name}={train_metrics.get('reg_mean',0):.4e} "
                            f"total={train_metrics.get('total_mean',train_loss):.4e}{train_extra} | "
                            f"{val_str}{vram_str}\n"
                        )
                    else:
                        val_str = f"Valid {valid_loss:.4e}" if do_val else "Valid skipped"
                        f.write(
                            f"Elapsed: {elapsed:.2f}s "
                            f"Epoch {epoch} Train {train_loss:.4e} "
                            f"{val_str} LR: {current_lr:.4e}"
                            f"{vram_str}\n"
                        )

            test_interval = int(config.get('test_interval', 10))
            last_epoch = epoch == total_epochs - 1
            if epoch % test_interval == 0 or last_epoch:
                run_periodic_test(eval_model, test_loader, device, config, epoch, train_dataset)

            dump_memory_snapshot(epoch, mem_recording, config)

            if resume.due(epoch, total_epochs):
                resume.save({
                    'epoch': epoch, 'model': model.state_dict(),
                    'ema': ema_model.state_dict() if ema_model is not None else None,
                    'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'loaders': [g.get_state() for g in (train_generator, val_generator, test_generator)],
                    'best_valid_loss': best_valid_loss, 'last_valid_loss': last_valid_loss,
                    'last_saved_epoch': last_saved_epoch,
                    'elapsed': time.time() - start_time,
                    'zg_anchor': (None if zg_anchor is None
                                  else tuple(t.detach().cpu() for t in zg_anchor)),
                })

        resume.finish()
        # The kept checkpoint is the BEST one, not the final epoch, so
        # name the criterion: an epoch well below total_epochs here is
        # the expected outcome, not a sign the run stopped early.
        criterion = (str(config.get("best_by", "recon")).lower().strip() if has_val
                     else "latest epoch, no validation split")
        print(f"\nTraining finished. Kept checkpoint: epoch {last_saved_epoch} "
              f"(best by {criterion}), validation loss {last_valid_loss:.2e}")
    except KeyboardInterrupt:
        criterion = str(config.get("best_by", "recon")).lower().strip()
        print(f"\nTraining interrupted by user. Kept checkpoint: epoch "
              f"{last_saved_epoch} (best by {criterion}), validation loss "
              f"{last_valid_loss:.2e}"
              + (f" Resume state: {resume.path}" if resume.enabled and os.path.exists(resume.path) else ""))

    cleanup_dataloaders(train_loader, val_loader, test_loader)
    release_hierarchy_cache(config, train_dataset, val_dataset, test_dataset)
