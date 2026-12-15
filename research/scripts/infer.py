#!/usr/bin/env python3
"""Run a trained model and save both class-index mask and colored overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from mmseg.apis import inference_model, init_model


PALETTE = np.asarray([[0, 0, 0], [255, 215, 0], [40, 180, 60], [220, 50, 50]], dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('/home/pc/mmseg_AI/research/results/inference'))
    parser.add_argument('--opacity', type=float, default=0.42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = init_model(str(args.config), str(args.checkpoint), device='cuda:0')
    result = inference_model(model, str(args.image))
    mask = result.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
    image_bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(args.image)
    color_rgb = PALETTE[mask]
    color_bgr = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(image_bgr, 1 - args.opacity, color_bgr, args.opacity, 0)
    stem = args.image.stem
    cv2.imwrite(str(args.output_dir / f'{stem}_mask.png'), mask)
    cv2.imwrite(str(args.output_dir / f'{stem}_overlay.jpg'), overlay)
    print(args.output_dir / f'{stem}_overlay.jpg')


if __name__ == '__main__':
    main()

