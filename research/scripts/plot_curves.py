#!/usr/bin/env python3
"""Plot comparable train-loss and validation-mIoU curves from MMEngine logs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path('/home/pc/mmseg_AI/research')
MODELS = {
    'U-Net small': 'unet_small',
    'DeepLabV3+ R18': 'deeplabv3plus_r18',
    'SegFormer-B0': 'segformer_b0',
}


def newest_scalars(model: str) -> Path:
    candidates = list((ROOT / 'work_dirs' / model).glob('*/vis_data/scalars.json'))
    if not candidates:
        raise FileNotFoundError(f'No scalars.json found for {model}')
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_records(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    plt.style.use('seaborn-v0_8-whitegrid')
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    for label, model in MODELS.items():
        records = load_records(newest_scalars(model))
        train = [row for row in records if 'loss' in row and 'iter' in row]
        val = [row for row in records if 'mIoU' in row and 'step' in row]
        axes[0].plot([row['iter'] for row in train], [row['loss'] for row in train], label=label)
        axes[1].plot([row['step'] for row in val], [row['mIoU'] for row in val],
                     marker='o', label=label)

    axes[0].set(title='Training loss', xlabel='Iteration', ylabel='Loss')
    axes[1].set(title='Validation mIoU', xlabel='Iteration', ylabel='mIoU (%)')
    axes[1].set_ylim(0, 100)
    for axis in axes:
        axis.legend(frameon=True)
    figure.tight_layout()
    output = ROOT / 'results' / 'training_curves.png'
    figure.savefig(output, bbox_inches='tight')
    print(output)


if __name__ == '__main__':
    main()
