"""Stage 1: hierarchical VAE training (reconstruction + warmup-KL).

Runs single-process or, under ``parallel_mode`` ddp, as one rank of a spawned
distributed job (gradients shared across ranks; rank 0 owns validation, logging,
and checkpoint writes). The loss follows the SimulGenVAE convention
``alpha * recon + beta * sum(KL)`` with a linear KL beta warmup.
"""

import os
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from general_modules import distributed as D
from general_modules.field_viz import plot_field_reconstruction
from general_modules.fom_dataset import build_dataset_splits
from general_modules.resume_state import TrainingResume
from model.common import add_sn, initialize_weights_He
from training_profiles.setup import (
    append_log,
    artifact_dir,
    build_ema_model,
    build_optimizer_scheduler,
    build_vae,
    init_log_file,
    log_model_summary,
    resolve_device,
    save_checkpoint,
)


def _kl_beta(epoch, total_epochs, init_beta, beta_target, start_frac, warmup_epochs):
    """Linear beta warmup: init_beta until `start`, ramp to beta_target over `warmup`."""
    start = int(total_epochs * start_frac)
    end = start + warmup_epochs if warmup_epochs > 0 else int(total_epochs * 0.8)
    end = max(end, start + 1)
    if epoch < start:
        return init_beta
    if epoch >= end:
        return beta_target
    return (epoch - start) * (beta_target - init_beta) / (end - start) + init_beta


@torch.no_grad()
def run_reconstruction_test(model, val_dataset, config, device, epoch, normalization, out_dir):
    """Periodic reconstruction picture on the held-out split (rank 0 only).

    With no validation split (train_ratio 1.0) the caller passes the training
    split instead.

    Runs the same forward the validation loss uses and hands truth and
    reconstruction to field_viz; no collective, so it does not need a barrier.
    """
    if val_dataset is None or len(val_dataset) == 0:
        return None
    count = min(int(config.get('num_test_samples', 2)), len(val_dataset))
    was_training = model.training
    model.eval()

    sample_ids = getattr(val_dataset, 'sample_ids', None)
    truths, reconstructions, labels = [], [], []
    for i in range(count):
        field, index = val_dataset[i]
        output = model(field.unsqueeze(0).to(device))
        reconstruction = output[0] if isinstance(output, (tuple, list)) else output
        truths.append(field.numpy())
        reconstructions.append(reconstruction[0].float().cpu().numpy())
        index = int(index)
        identifier = (sample_ids[index] if sample_ids is not None and index < len(sample_ids)
                      else index)
        labels.append(f'sample {identifier}')

    if was_training:
        model.train()

    written = plot_field_reconstruction(
        truths, reconstructions, os.path.join(out_dir, f'vae_recon_epoch{epoch:05d}.png'),
        epoch=epoch, sample_labels=labels, normalization=normalization,
        dpi=int(config.get('plot_dpi', 140)),
    )
    if written:
        print(f'  [viz] {written}')
    return written


def vae_worker(config, config_filename='config.txt'):
    device = resolve_device(config)
    split_seed = int(config.get('split_seed', 42))
    rank0 = D.is_main_process()
    world_size = D.get_world_size()

    if rank0:
        print('\nLoading dataset...')
    train_dataset, val_dataset, _test_dataset = build_dataset_splits(config, split_seed)
    normalization = train_dataset.normalization
    num_channels = train_dataset.num_channels
    num_time = train_dataset.num_time

    num_workers = int(config.get('num_workers', 0))
    pin_memory = torch.cuda.is_available()
    batch_size = int(config.get('batch_size', 16))

    if world_size > 1:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=D.get_rank(), shuffle=True)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=train_sampler,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=num_workers > 0)
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=num_workers > 0)
    # train_ratio 1.0 leaves no validation split: validation is skipped and the
    # latest model is checkpointed instead of a validated one.
    has_val = len(val_dataset) > 0
    val_loader = (DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)
                  if rank0 and has_val else None)
    viz_dataset = val_dataset if has_val else train_dataset

    if rank0:
        print('\nInitializing model...')
    model, num_filter_enc = build_vae(config, num_channels, num_time, batch_size)
    model.apply(initialize_weights_He)
    model.apply(add_sn)   # spectral norm registered in place
    model = model.to(device)

    ema_model = build_ema_model(model, config)
    if ema_model is not None:
        ema_model = ema_model.to(device)

    train_model, _is_fsdp = D.wrap_model(model, config, device)
    if rank0:
        log_model_summary(model, config, ema_model)

    total_epochs = int(config.get('training_epochs', 500))
    optimizer, scheduler = build_optimizer_scheduler(config, train_model.parameters(), total_epochs)

    alpha = float(config.get('alpha', 1.0))
    init_beta = 10.0 ** (-int(config.get('init_beta_divisor', 4)))
    beta_target = float(config.get('beta_target', 1.0))
    kl_warmup_epochs = int(config.get('kl_warmup_epochs', 0))
    kl_start_frac = float(config.get('kl_warmup_start_frac', 0.3))

    use_amp = bool(config.get('use_amp', False))
    amp_enabled = use_amp and device.type == 'cuda'
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled and amp_dtype == torch.float16)

    val_interval = int(config.get('val_interval', 20))
    test_interval = max(1, int(config.get('test_interval', 50)))
    display_testset = bool(config.get('display_testset', True))
    modelpath = config.get('vae_modelpath', '../../output/simulgenvae/simulgenvae_vae.pth')
    valid_loss = float('nan')
    # The KL beta is a function of the epoch; everything else the next epoch
    # reads is in the resume state.
    start_epoch, elapsed_before = 0, 0.0
    resume = TrainingResume(config, modelpath)
    state = resume.load()
    if state is not None:
        model.load_state_dict(state['model'])
        if ema_model is not None:
            ema_model.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        valid_loss = state['valid_loss']
        start_epoch, elapsed_before = state['epoch'] + 1, state['elapsed']
        del state
        # A persistent-worker loader draws its worker base seed only when its
        # iterator is first built; build it now so that draw does not come
        # out of the restored RNG stream.
        if train_loader.persistent_workers:
            iter(train_loader)
    log_file = init_log_file(config, config_filename, resumed_at=start_epoch or None) if rank0 else None
    viz_dir = artifact_dir(config, modelpath) if rank0 else None

    if rank0:
        if not has_val:
            print('No validation split (train_ratio 1.0): validation skipped; the VAE is saved '
                  'every val_interval epochs and at the last epoch (the latest model is kept); '
                  'reconstruction pictures use training samples.')
        print('\n' + '=' * 60)
        print('Starting hierarchical VAE training loop...')
        print('=' * 60 + '\n')
    start_time = time.time() - elapsed_before

    def checkpoint_payload(epoch):
        return {
            'stage': 'vae',
            'epoch': epoch,
            'model_state': D.full_state_dict(train_model, False),
            'ema_state': (D.unwrap_model(ema_model).state_dict() if ema_model is not None else None),
            'config': config,
            'normalization': normalization,
            'split_manifest': train_dataset.split_manifest,
            'num_channels': num_channels,
            'num_time': num_time,
            'num_filter_enc': num_filter_enc,
        }

    def maybe_save(epoch):
        payload = checkpoint_payload(epoch)
        if rank0:
            save_checkpoint(modelpath, payload)

    try:
        resume.restore_rng()
        for epoch in range(start_epoch, total_epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            train_model.train()
            beta = _kl_beta(epoch, total_epochs, init_beta, beta_target,
                            kl_start_frac, kl_warmup_epochs)
            recon_sum, kl_sum, batches = 0.0, 0.0, 0
            for field, _idx in train_loader:
                field = field.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
                    _out, recon_loss, kl_losses, _recon_mse = train_model(field)
                    kl_total = sum(kl_losses)
                    loss = alpha * recon_loss + beta * kl_total
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if ema_model is not None:
                    ema_model.update_parameters(model)
                recon_sum += float(recon_loss.item())
                kl_sum += float(kl_total.item())
                batches += 1

            # Read before step(): afterwards it is the next epoch's LR, and after the
            # last epoch a warm restart reports the peak LR for an epoch that never runs.
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()
            train_recon = D.reduce_epoch_mean(recon_sum, batches, device)
            train_kl = D.reduce_epoch_mean(kl_sum, batches, device)

            last_epoch = epoch == total_epochs - 1
            do_val = (epoch % val_interval == 0) or last_epoch
            eval_model = D.unwrap_model(ema_model) if ema_model is not None else model
            if do_val and not has_val and not last_epoch:
                maybe_save(epoch)   # on every rank: FSDP's full state dict is a collective
            if do_val and rank0 and has_val:
                valid_loss = _validate(eval_model, val_loader, device, alpha)
                print(f'Epoch {epoch}/{total_epochs} Recon: {train_recon:.4e} '
                      f'KL: {train_kl:.4e} Beta: {beta:.2e} ValRecon: {valid_loss:.4e} LR: {current_lr:.2e}')
            elif rank0:
                print(f'Epoch {epoch}/{total_epochs} Recon: {train_recon:.4e} '
                      f'KL: {train_kl:.4e} Beta: {beta:.2e} LR: {current_lr:.2e}')
            if rank0:
                elapsed = time.time() - start_time
                val_str = (f'ValRecon {valid_loss:.4e}' if do_val and has_val
                           else 'Val none (train_ratio 1.0)' if do_val else 'Val skipped')
                append_log(log_file, f'Elapsed: {elapsed:.2f}s Epoch {epoch} '
                                     f'Recon {train_recon:.4e} KL {train_kl:.4e} Beta {beta:.4e} {val_str} '
                                     f'LR {current_lr:.4e}')

            if (rank0 and display_testset
                    and (epoch % test_interval == 0 or epoch == total_epochs - 1)):
                run_reconstruction_test(eval_model, viz_dataset, config, device, epoch,
                                        normalization, viz_dir)

            if resume.due(epoch, total_epochs):
                resume.save({
                    'epoch': epoch, 'model': model.state_dict(),
                    'ema': ema_model.state_dict() if ema_model is not None else None,
                    'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict(), 'valid_loss': valid_loss,
                    'elapsed': time.time() - start_time,
                })

        maybe_save(total_epochs - 1)
        resume.finish()
        D.barrier()
        if rank0:
            print(f'\nTraining finished. VAE saved to {modelpath} '
                  + (f'(val recon {valid_loss:.2e})' if has_val
                     else '(latest epoch; no validation split)'))
    except KeyboardInterrupt:
        if rank0:
            print('\nTraining interrupted by user. Saving checkpoint...'
                  + (f' Resume state: {resume.path}' if resume.enabled and os.path.exists(resume.path) else ''))
        maybe_save(-1)


@torch.no_grad()
def _validate(model, val_loader, device, alpha):
    model.eval()
    total, batches = 0.0, 0
    for field, _idx in val_loader:
        field = field.to(device)
        _out, recon_loss, _kl, _mse = model(field)
        total += alpha * float(recon_loss.item())
        batches += 1
    model.train()
    return total / max(batches, 1)
