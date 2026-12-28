#!/usr/bin/env python3
"""Writes the configs of the b300_dabc2 round (standard library only). Run again after editing a base config: the
output is a pure function of the base files below and the overrides here.

    python configs/UCAE/b300_dabc2/make_sweep.py

Round: Deformed-ABC v2 (deformed_abc_v2.h5 trains, deformed_abc_v2_infer.h5 is the inference set), the whole UCAE
pipeline on B300:
  stage 1  encoder + decoder, recipe of sweep stage 16 (s16_best: bf16 + torch.compile), latent_dim 64 and 128;
  stage 2  processor between the frozen encoder and decoder of each stage-1 run, three arms (ARMS): ab_upt,
           transolver, himgn, so 3 x 2 = 6 jobs once stage 1 is done (7 cards are in use: card 1 is faulty).
Every training is followed by its scoring on the inference set (stage 1: mode inference, stage 2: mode predict).

What differs from the base configs, and why (B300 cards have far more memory than the 8-24 GB cards the base
configs were written for):
  stage 1  batch_size 16 x grad_accum_steps 1 instead of 8 x 2: the same 16 samples per optimizer step;
  stage 2  more nodes per training sample (a sample is one analysis, one forward pass each, so memory buys nodes,
           not batch): transolver all nodes (no train / inference slice mismatch), himgn without activation
           checkpointing; ab_upt as in its base config, which already is the reference AB-UPT layout (192 wide,
           geometry block + 11 blocks, 16,384 anchors per sample while training and at inference, anchors drawn
           at random in every pass); budget and optimizer recipe stay as in the base configs (200,000 analyses, one
           per step; each processor with the recipe of its own paper: ab_upt Lion 5e-5 + EMA 0.9999, transolver
           AdamW 1e-3, himgn AdamW 1e-4 + EMA 0.99 with clipping at 3);
  both     infer_chunk_size 131072 (> the largest analysis, 86,333 nodes: one encoder call per table), more loader
           workers (the himgn sample builder needs CPU).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parent                                  # configs/UCAE
OUT = '../../output/ucae/b300_dabc2'
DIMS = (64, 128)
ARMS = ('ab_upt', 'transolver', 'himgn')                     # the same tuple as in run.py

DATA = {
    'dataset_dir': '../../dataset/foundation_model/structural',
    'datasets': 'deformed_abc_v2',
    'cache_dir': f'{OUT}/cache',
}
STAGE1_TRAIN = dict(DATA, batch_size='16', grad_accum_steps='1', num_workers='8')
STAGE1_INFER = dict(DATA, infer_chunk_size='131072')
STAGE2_TRAIN = dict(DATA, infer_chunk_size='131072', num_workers='12')
STAGE2_ARM = {                                         # arm: (processor = its base config, overrides)
    'ab_upt': ('ab_upt', {}),                          # the base config is the reference layout already
    'transolver': ('transolver', {'max_nodes': '0'}),
    'himgn': ('himgn', {'processor_checkpointing': 'False'}),
}
STAGE2_PREDICT = dict(DATA, infer_chunk_size='131072')


def rewrite(src, overrides, header):
    """Base config text with the values of `overrides` replaced in place (inline comment kept, unless the value
    changed: then the comment is dropped, since it may describe the old value). Keys missing from the base are
    appended."""
    left, out = dict(overrides), [header]
    for line in src.read_text(encoding='utf-8').splitlines():
        if line.startswith('% sweep stage'):                       # the base run's own title line
            continue
        body = line.split('#')[0]
        key = body.split()[0] if body.strip() and not body.lstrip().startswith('%') else None
        if key in left:
            value = left.pop(key)
            old = body.split(None, 1)[1].strip() if len(body.split(None, 1)) > 1 else ''
            comment = line[len(body):] if old == value else ''
            line = f'{key:<22} {value}' + (f'    {comment.strip()}' if comment else '')
        out.append(line.rstrip())
    if left:
        out.append('')
        out.append('% added by b300_dabc2/make_sweep.py')
        out += [f'{k:<22} {v}' for k, v in left.items()]
    return '\n'.join(out) + '\n'


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def main():
    s16 = CONFIGS / 'sweep' / 's16_best'
    written = []
    for d in DIMS:
        run = f's1_d{d}'
        head = (f'% b300_dabc2 {run}: stage 1 on Deformed-ABC v2, latent_dim {d}, recipe of s16_best '
                f'(written by configs/UCAE/b300_dabc2/make_sweep.py; edit that, not this file)')
        train = dict(STAGE1_TRAIN, latent_dim=str(d), modelpath=f'{OUT}/{run}/model.pth',
                     log_file_dir=f'{OUT}/{run}/train.log')
        infer = dict(STAGE1_INFER, modelpath=f'{OUT}/{run}/model.pth', inference_output_dir=f'{OUT}/{run}/infer')
        for name, base, ov in (('config_train_ucae.txt', s16 / 'config_train_ucae.txt', train),
                               ('config_infer_ucae.txt', s16 / 'config_infer_ucae.txt', infer)):
            write(HERE / run / name, rewrite(base, ov, head))
            written.append(f'{run}/{name}')
        for arm in ARMS:
            p, arm_overrides = STAGE2_ARM[arm]
            run2 = f's2_d{d}_{arm}'
            head2 = (f'% b300_dabc2 {run2}: stage 2, processor {p} on the frozen s1_d{d} '
                     f'(written by configs/UCAE/b300_dabc2/make_sweep.py; edit that, not this file)')
            train2 = dict(STAGE2_TRAIN, **arm_overrides, encoder_modelpath=f'{OUT}/{run}/model.pth',
                          modelpath=f'{OUT}/{run2}/model.pth', log_file_dir=f'{OUT}/{run2}/train.log')
            pred = dict(STAGE2_PREDICT, modelpath=f'{OUT}/{run2}/model.pth',
                        inference_output_dir=f'{OUT}/{run2}/predict')
            base = CONFIGS / 'stage2'
            for name, src, ov in (('config_train_processor.txt', base / f'config_train_{p}_ucae.txt', train2),
                                  ('config_predict.txt', base / f'config_predict_{p}_ucae.txt', pred)):
                write(HERE / run2 / name, rewrite(src, ov, head2))
                written.append(f'{run2}/{name}')
    print(f'{len(written)} configs written under {HERE}')


if __name__ == '__main__':
    main()
