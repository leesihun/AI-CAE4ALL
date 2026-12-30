"""Config checks of the UCAE runtime (called by load_config on every parse) and the defaults.

The parser keeps the native AI-CAE4ALL quirks: a single value is a scalar, `1e-4` stays a string (write 0.0001),
strings are lowercased except PATH_KEYS. with_defaults() fills every key the config leaves out.
"""
from general_modules.names import NAMES

VALID_MODES = {'train', 'inference', 'train_processor', 'predict'}    # stage 1, stage 1, stage 2, stage 2
PROCESSORS = ('ab_upt', 'transolver', 'himgn')                        # model/processors.CORES

DEFAULTS = {
    'model': 'ucae', 'mode': 'train', 'gpu_ids': 0, 'seed': 0,
    # data: dataset_dir is a FOLDER with <file>.h5 (training) and <file>_infer.h5 (validation / inference)
    'dataset_dir': '../../dataset/foundation_model/structural',
    'datasets': [],                 # file stems: <name>.h5 and <name>_infer.h5 in dataset_dir
    'channels': [],                 # use only these channels (+ x, y, z); leave the key out = every channel
    'cache_dir': '../../output/ucae/cache',
    'use_data_cache': False,        # uncompressed memory-mapped copy of the h5 values in cache_dir (fast reads)
    'dataset_sampling_power': 0.5,  # P(dataset) ~ (number of analyses)^power: 0 = equal, 1 = proportional
    'max_analyses': 0,              # > 0: only the first analyses of every dataset (quick runs)
    'max_nodes': 0,                 # random nodes kept per sample (0 = all); statistics use all nodes
    'time0_share': 0.02,            # share of samples at time 0 (unloaded state / initial condition)
    'augment_rotation': False,      # training samples turned by a random rotation / reflection (augment.py)
    'augment_shift': 0.0,           # origin moved by up to this many coordinate scales per axis (0 = off)
    'channel_subset': False,        # training samples keep only some channels of table A (channel_subset.py)
    'subset_pair': False,           # every training sample ALSO gets a subset view of table A (not with channel_subset)
    # network (design note 4-5)
    'latent_dim': 128,              # d
    'encoder_blocks': 2,            # L
    'decoder_blocks': 2,            # M
    'head_size': 16,                # heads h = d / head_size
    'input_layer': 'layernorm',     # MLP_v, MLP_c: 'layernorm' (first models) or 'linear' (no LayerNorm + linear path)
    # loss (design note 6.1)
    'lambda_vbar': 1.0,
    'lambda_ell': 10.0,
    'kl_weight': 0.0,               # > 0: variational token, + kl_weight * KL(N(mu, sigma^2) || N(0, I)) per node row
    'physical_weight': 0.0,         # alpha of the physical-value loss mean_k log(1 + e_k^2) (model/ucae.py), 0 = off
    'physical_start_epoch': 0,      # the physical-value loss joins the training loss from this epoch on
    'consistency_weight': 0.0,      # subset_pair: weight of the full-vs-subset agreement of the shared channels
    'presence_weight': 0.0,         # > 0: decoder also gives a presence logit per name, trained on B of tables A and B
    # training: one epoch = one pass over the training data (every analysis once, general_modules/epoch_order.py);
    # an optimizer step = batch_size x grad_accum_steps samples
    'training_epochs': 100, 'warmup_epochs': 1,
    'batch_size': 8, 'grad_accum_steps': 1, 'learningr': 0.0005, 'weight_decay': 0.01, 'max_grad_norm': 1.0,
    'use_amp': False, 'num_workers': 0, 'prefetch_factor': 4, 'num_threads': 0,
    'use_compile': False,           # torch.compile the stage-1 loss with encoder + decoder (CUDA + Triton): with use_amp
                                    # 3.5x faster than fp32 on a 3090 (s16_best, 2026-12-28); same checkpoints
    'val_interval': 1, 'val_batches': 4,
    'resume_training': False, 'resume_interval_minutes': 15,
    # inference (relative L2 with the decoded mean and scale)
    'infer_max_analyses': 0, 'infer_max_times': 10, 'infer_chunk_size': 65536,
    # stage 2 (modes train_processor, predict): the processor between the frozen encoder and decoder of
    # `encoder_modelpath`. It also reads the data keys, augment_rotation / augment_shift, lambda_vbar, lambda_ell,
    # physical_weight / physical_start_epoch and the training keys above; max_nodes = random nodes per training
    # sample for a processor without mesh (0 = all). latent_dim etc. come from the stage-1 checkpoint.
    'processor': 'ab_upt',          # ab_upt | transolver | himgn (model/processors)
    'processor_width': 256,         # width of the processor's node features
    'processor_layers': 8,          # blocks (ab_upt, transolver)
    'processor_heads': 8,           # attention heads (ab_upt, transolver)
    'processor_mlp_ratio': 2,       # hidden size of a block's MLP = ratio x width (ab_upt, transolver)
    'processor_checkpointing': False,   # recompute activations in the backward pass: less memory, slower (himgn)
    'loss_nodes': 0,                # random nodes of a training sample that enter the loss (0 = all of them)
    'optimizer': 'adamw',           # train_processor: adamw | lion (training_profiles/lion.py)
    'ema_decay': 0.0,               # train_processor: > 0 = exponential moving average of the processor's weights
                                    # per optimizer step; validation and the checkpoint use the average (0 = off)
    'anchor_nodes': 4096,           # ab_upt: anchors per training sample (the other nodes of the sample only read)
    'anchor_infer_nodes': 0,        # ab_upt: anchors at inference (0 = every node is an anchor)
    'geometry_supernodes': 4096,    # ab_upt: supernodes of the geometry encoder, drawn among the anchors (0 = no
                                    # geometry encoder and no geometry block)
    'geometry_neighbors': 32,       # ab_upt: nearest anchors pooled into each supernode
    'transolver_slices': 64,        # transolver: slices per head
    'himgn_mp_per_level': [4, 6, 8, 6, 4],  # himgn: GnBlocks down the levels, on the coarsest, up again (2 L + 1)
    'himgn_clusters': [0.1, 100],   # himgn: nodes of each coarse level (below 1: share of the mesh nodes, else count)
}

REQUIRED = {
    'train': ('model', 'mode', 'gpu_ids', 'dataset_dir', 'datasets', 'modelpath', 'log_file_dir'),
    'inference': ('model', 'mode', 'gpu_ids', 'dataset_dir', 'datasets', 'modelpath', 'inference_output_dir'),
    'train_processor': ('model', 'mode', 'gpu_ids', 'dataset_dir', 'datasets', 'encoder_modelpath', 'modelpath',
                        'log_file_dir'),
    'predict': ('model', 'mode', 'gpu_ids', 'dataset_dir', 'datasets', 'modelpath', 'inference_output_dir'),
}
# Read with config.get, NOT in DEFAULTS: with_defaults would add them to every config, and the resume fingerprint
# of a training started before they existed would change (it would then start again from epoch 0).
#   encoder_train      train_processor: frozen (default) | finetune (encoder + decoder of encoder_modelpath trained
#                      too, at learningr x encoder_lr_scale) | scratch (encoder + decoder with the settings of
#                      encoder_modelpath but new random weights, all trained together at learningr): one-stage
#                      (end-to-end) training, a control for the frozen stage 2
#   encoder_lr_scale   finetune: learning-rate factor of the encoder + decoder (default 0.1)
#   encoder_grad_nodes finetune / scratch: 0 (default) = the encoder's weight gradient from every node row, exactly
#                      (activation checkpointing in pieces, ~4x the encoder work); m > 0 = from m random rows per
#                      table and analysis, scaled to all rows (unbiased; about the cost of a frozen encoder plus m
#                      rows). model/stage2.encode_tokens
STAGE2_EXTRA = {'encoder_train': 'frozen', 'encoder_lr_scale': 0.1, 'encoder_grad_nodes': 0}
ENCODER_TRAIN = ('frozen', 'finetune', 'scratch')
# Speed keys read with config.get (not in DEFAULTS, so the resume fingerprint of a running training stays valid):
#   use_tf32   32-bit matrix products in TF32 on the tensor cores (training_profiles/setup.py set_matmul_precision);
#              the precision-sensitive layers stay ~32-bit (model/ucae.exact_linear). Default: on in train_processor,
#              off in train (with use_amp, TF32 on top of bf16 measured slower there)
#   use_cudagraphs  train (stage 1) with use_compile: batches of fixed shapes (general_modules/batch.py pad, same loss)
#              and the compiled loss replayed as CUDA graphs (torch.compile mode reduce-overhead): one launch per step
#              in place of thousands of small kernels
SPEED_EXTRA = {'use_tf32': None, 'use_cudagraphs': False}     # use_tf32 None = the mode's default above
# Report keys, read with config.get for the same reason (2026-12-30); they change no computed value:
#   progress_minutes       a progress line inside an epoch (step, epoch-to-date loss, steps/s, time left in the epoch)
#                          on the console at most every this many minutes; 0 = only the line at the end of an epoch
#   keep_checkpoint_every  also keep a copy of the model every this many epochs, beside modelpath as
#                          <name>_ep<N>.pth (N = epochs done); modelpath itself is always the latest. 0 = no copies
REPORT_EXTRA = {'progress_minutes': 10.0, 'keep_checkpoint_every': 10}
# Data-cache keys (2026-12-30), config.get as well:
#   cache_compress       the data cache in compressed blocks (general_modules/data.py): ~40 % of the plain cache,
#                        same values; a cache of the other kind is not reused (its own file name)
#   delete_cache_at_end  delete the data caches the run read after its final checkpoint (train, train_processor).
#                        Not for runs that share cache_dir with others still running
CACHE_EXTRA = {'cache_compress': False, 'delete_cache_at_end': False}
# Data-amount key (2026-12-30), config.get as well:
#   train_subset   train, train_processor: train on this share of the training analyses of every dataset only
#                  (0 < share <= 1), a random choice fixed for a file (the same for every seed; a smaller share is
#                  a part of a larger one). The data cache and the validation file are not affected. For the
#                  question "would more data help?" (training_profiles/setup.py open_sets)
DATA_EXTRA = {'train_subset': 1.0}
KNOWN = set(DEFAULTS) | set(STAGE2_EXTRA) | set(SPEED_EXTRA) | set(REPORT_EXTRA) | set(CACHE_EXTRA) | set(DATA_EXTRA) | {'modelpath', 'log_file_dir', 'inference_output_dir', 'train_ratio',
                                           'encoder_modelpath'}
PATHS = ('dataset_dir', 'cache_dir', 'modelpath', 'log_file_dir', 'inference_output_dir', 'encoder_modelpath')
POSITIVE_INT = ('latent_dim', 'encoder_blocks', 'decoder_blocks', 'head_size', 'training_epochs',
                'batch_size', 'grad_accum_steps', 'val_interval', 'infer_chunk_size',
                'processor_width', 'processor_layers', 'processor_heads', 'processor_mlp_ratio', 'anchor_nodes',
                'transolver_slices', 'geometry_neighbors')
NONNEGATIVE_INT = ('seed', 'max_analyses', 'max_nodes', 'warmup_epochs', 'num_workers', 'prefetch_factor',
                   'num_threads', 'val_batches', 'infer_max_analyses', 'infer_max_times', 'physical_start_epoch',
                   'loss_nodes', 'anchor_infer_nodes', 'geometry_supernodes', 'keep_checkpoint_every')
NUMBER = ('time0_share', 'dataset_sampling_power', 'lambda_vbar', 'lambda_ell', 'learningr', 'weight_decay',
          'max_grad_norm', 'resume_interval_minutes', 'train_ratio', 'augment_shift', 'kl_weight', 'physical_weight',
          'consistency_weight', 'presence_weight', 'ema_decay', 'encoder_lr_scale', 'progress_minutes', 'train_subset')
BOOL = ('use_amp', 'use_compile', 'resume_training', 'use_data_cache', 'augment_rotation', 'channel_subset',
        'subset_pair', 'processor_checkpointing', 'use_tf32', 'use_cudagraphs', 'cache_compress',
        'delete_cache_at_end')
INPUT_LAYERS = ('layernorm', 'linear')
OPTIMIZERS = ('adamw', 'lion')


def _as_list(value):
    return value if isinstance(value, list) else [value]


LISTS = ('datasets', 'channels', 'himgn_mp_per_level', 'himgn_clusters')


def with_defaults(config):
    """A copy of the config with every missing key at its default and the keys of LISTS always lists."""
    out = dict(DEFAULTS, **config)
    for key in LISTS:
        out[key] = list(_as_list(out[key]))
    return out


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _stage2_errors(config):
    """Checks of the processor keys (each with its default, so a stage-1 config passes untouched)."""
    errors = []
    name = config.get('processor', DEFAULTS['processor'])
    if name not in PROCESSORS:
        errors.append(f"processor must be one of {', '.join(PROCESSORS)}, got {name!r}")
    if config.get('optimizer', 'adamw') not in OPTIMIZERS:
        errors.append(f"optimizer must be one of {', '.join(OPTIMIZERS)}, got {config['optimizer']!r}")
    ema = config.get('ema_decay', 0)
    if isinstance(ema, (int, float)) and not isinstance(ema, bool) and not 0 <= ema < 1:
        errors.append(f"ema_decay must be in [0, 1), got {ema!r}")
    if config.get('encoder_train', 'frozen') not in ENCODER_TRAIN:
        errors.append(f"encoder_train must be one of {', '.join(ENCODER_TRAIN)}, got {config['encoder_train']!r}")
    scale = config.get('encoder_lr_scale', 0.1)
    if isinstance(scale, (int, float)) and not isinstance(scale, bool) and scale <= 0:
        errors.append(f"encoder_lr_scale must be > 0, got {scale!r}")
    grad_nodes = config.get('encoder_grad_nodes', 0)
    if not isinstance(grad_nodes, int) or isinstance(grad_nodes, bool) or grad_nodes < 0:
        errors.append(f"encoder_grad_nodes must be an integer >= 0, got {grad_nodes!r}")
    elif grad_nodes and config.get('encoder_train', 'frozen') == 'frozen':
        errors.append("encoder_grad_nodes needs encoder_train finetune or scratch (a frozen encoder gets no gradient)")
    if config.get('mode') in ('train', 'inference'):
        for key in STAGE2_EXTRA:
            if key in config:
                errors.append(f"{key} is read by mode train_processor only")
    if config.get('mode') == 'train':
        for key in ('optimizer', 'ema_decay'):
            if key in config and config[key] != DEFAULTS[key]:
                errors.append(f"{key} is read by mode train_processor only (stage 1 trains with AdamW, no average)")
    width, heads = (config.get(k, DEFAULTS[k]) for k in ('processor_width', 'processor_heads'))
    if _is_int(width) and _is_int(heads) and heads > 0:
        if width % heads:
            errors.append(f"processor_width ({width}) must be a multiple of processor_heads ({heads})")
        elif name == 'ab_upt' and width // heads < 6:
            errors.append(f"ab_upt: heads of size processor_width / processor_heads = {width // heads} are too "
                          "small for the 3D rotary embedding (at least 6)")
        elif name == 'ab_upt' and width < 8 and config.get('geometry_supernodes', DEFAULTS['geometry_supernodes']):
            errors.append(f"ab_upt: processor_width ({width}) is too small for the geometry encoder (at least 8; "
                          "geometry_supernodes 0 turns it off)")
    # the same two rules as `checked` in model/processors/himgn.py (that module needs torch, this one must not)
    mp, clusters = (_as_list(config.get(k, DEFAULTS[k])) for k in ('himgn_mp_per_level', 'himgn_clusters'))
    if len(mp) < 3 or len(mp) % 2 == 0 or any(not _is_int(m) or m < 1 for m in mp):
        errors.append("himgn_mp_per_level must be 2 L + 1 integers >= 1 for L coarse levels (4 6 8 6 4 for L = 2), "
                      f"got {config.get('himgn_mp_per_level')!r}")
    elif len(clusters) != len(mp) // 2 or any(isinstance(c, bool) or not isinstance(c, (int, float)) or c <= 0
                                              or (c >= 1 and c != int(c)) for c in clusters):
        errors.append(f"himgn_clusters must be {len(mp) // 2} numbers, one per coarse level (below 1: share of the "
                      f"mesh nodes, else a count), got {config.get('himgn_clusters')!r}")
    return errors


# Keys that no longer exist, with what to do instead (an old config fails loudly instead of training differently).
REMOVED = {'steps_per_epoch': "removed 2026-12-29: one epoch is always one pass over the training data (every "
                              "analysis once); delete the line and set training_epochs in passes"}


def validate_config(config, source='configuration'):
    errors = [f"{key}: {why}" for key, why in REMOVED.items() if key in config]
    unknown = sorted(set(config) - KNOWN - set(REMOVED))
    if unknown:
        errors.append(f"unknown keys {', '.join(unknown)}")
    if config.get('model', 'ucae') != 'ucae':
        errors.append(f"model must be ucae, got {config.get('model')!r}")
    mode = config.get('mode')
    if mode not in VALID_MODES:
        errors.append(f"mode must be one of {', '.join(sorted(VALID_MODES))}, got {mode!r}")
    for key in REQUIRED.get(mode, ()):
        if key not in config:
            errors.append(f"{key} is required in {mode} mode")
    for key in PATHS:
        if key in config and not isinstance(config[key], str):
            errors.append(f"{key} must be one path (no commas or spaces), got {config[key]!r}")
    for key in _as_list(config.get('datasets', [])):
        if not isinstance(key, str) or not key:
            errors.append(f"datasets must be file stems, got {key!r}")
    wrong = [c for c in _as_list(config.get('channels', [])) if c not in NAMES]
    if wrong:
        errors.append(f"channels {wrong} are not in the name table (general_modules/names.py)")
    for key in _as_list(config.get('gpu_ids', 0)):
        if not isinstance(key, int) or isinstance(key, bool):
            errors.append(f"gpu_ids must be integers (-1 = CPU), got {config['gpu_ids']!r}")
    if len(_as_list(config.get('gpu_ids', 0))) > 1:
        errors.append("UCAE trains on one GPU; give a single gpu_ids value")
    for key in POSITIVE_INT + NONNEGATIVE_INT:
        if key in config:
            v = config[key]
            if not isinstance(v, int) or isinstance(v, bool) or v < (1 if key in POSITIVE_INT else 0):
                errors.append(f"{key} must be an integer {'> 0' if key in POSITIVE_INT else '>= 0'}, got {v!r}")
    for key in NUMBER:
        if key in config and (isinstance(config[key], bool) or not isinstance(config[key], (int, float))):
            errors.append(f"{key} must be a number (write 0.0001, not 1e-4), got {config[key]!r}")
    for key in BOOL:
        if key in config and not isinstance(config[key], bool):
            errors.append(f"{key} must be true or false, got {config[key]!r}")
    if config.get('use_cudagraphs') is True and config.get('use_compile') is not True:
        errors.append("use_cudagraphs needs use_compile true (the CUDA graphs are recorded by torch.compile)")
    if 'train_ratio' in config and config['train_ratio'] != 1:
        errors.append("train_ratio must be 1.0: UCAE validates on the separate <file>_infer.h5 files")
    d = config.get('latent_dim', DEFAULTS['latent_dim'])
    hs = config.get('head_size', DEFAULTS['head_size'])
    if isinstance(d, int) and isinstance(hs, int) and hs > 0 and d % hs:
        errors.append(f"latent_dim ({d}) must be a multiple of head_size ({hs})")
    power = config.get('dataset_sampling_power', 0.5)
    if isinstance(power, (int, float)) and not 0 <= power <= 1:
        errors.append(f"dataset_sampling_power must be in [0, 1], got {power!r}")
    if config.get('input_layer', 'layernorm') not in INPUT_LAYERS:
        errors.append(f"input_layer must be one of {', '.join(INPUT_LAYERS)}, got {config['input_layer']!r}")
    for key in ('augment_shift', 'kl_weight', 'physical_weight', 'consistency_weight', 'presence_weight'):
        x = config.get(key, 0)
        if isinstance(x, (int, float)) and not isinstance(x, bool) and x < 0:
            errors.append(f"{key} must be >= 0, got {x!r}")
    if config.get('subset_pair') is True and config.get('channel_subset') is True:
        errors.append("subset_pair and channel_subset exclude each other (subset_pair keeps the full view as well)")
    cw = config.get('consistency_weight', 0)
    if isinstance(cw, (int, float)) and not isinstance(cw, bool) and cw > 0 and config.get('subset_pair') is not True:
        errors.append("consistency_weight > 0 needs subset_pair true")
    share = config.get('time0_share', 0)
    if isinstance(share, (int, float)) and not 0 <= share <= 1:
        errors.append(f"time0_share must be in [0, 1], got {share!r}")
    subset = config.get('train_subset', 1.0)
    if isinstance(subset, (int, float)) and not isinstance(subset, bool) and not 0 < subset <= 1:
        errors.append(f"train_subset must be in (0, 1], got {subset!r}")
    errors += _stage2_errors(config)
    if errors:
        raise ValueError(f"{source}: " + "; ".join(errors))
