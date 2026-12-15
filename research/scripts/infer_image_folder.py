#!/usr/bin/env python3
"""Infer an unlabelled folder; save integer masks and paginated visual checks."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from mmseg.apis import inference_model, init_model

CLASSES = ['background', 'Target corridor', 'Target crop row', 'Non target field']
PALETTE = np.array([[0, 0, 0], [0, 215, 255], [60, 180, 40], [50, 50, 220]], dtype=np.uint8)


def save(path, img):
    if not cv2.imwrite(str(path), img):
        raise OSError(f'Cannot write {path}')


def panel(img, title, nearest=False):
    h, w = img.shape[:2]
    ratio = min(480 / w, 270 / h)
    resized = cv2.resize(img, (round(w * ratio), round(h * ratio)),
                         interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    canvas = np.full((310, 480, 3), 245, dtype=np.uint8)
    y = 40 + (270 - resized.shape[0]) // 2
    x = (480 - resized.shape[1]) // 2
    canvas[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    cv2.putText(canvas, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config', type=Path)
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('image_dir', type=Path)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    paths = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'})
    if not paths:
        raise ValueError('No input images')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ('masks', 'mask_color', 'overlays', 'sheets'):
        (args.output_dir / name).mkdir()
    model = init_model(str(args.config), str(args.checkpoint), device=args.device)
    selected = set(np.linspace(0, len(paths)-1, min(5, len(paths))).astype(int).tolist())
    preview, rows, records, errors = [], [], [], []
    start = time.perf_counter()
    for i, path in enumerate(paths):
        img = cv2.imread(str(path))
        if img is None:
            errors.append({'image': str(path), 'error': 'Image decode failed'})
            continue
        with torch.inference_mode():
            result = inference_model(model, img)
            mask = result.pred_sem_seg.data.squeeze().cpu().numpy().astype(np.uint8)
            confidence = float(result.seg_logits.data.float().softmax(dim=0).amax(dim=0).mean().cpu())
        if mask.shape != img.shape[:2] or not np.isin(mask, [0, 1, 2, 3]).all():
            raise ValueError(f'Invalid prediction: {path}')
        color = PALETTE[mask]
        overlay = cv2.addWeighted(img, .58, color, .42, 0)
        # Full input name avoids collisions between different image suffixes.
        save(args.output_dir / 'masks' / (path.name + '.png'), mask)
        save(args.output_dir / 'mask_color' / (path.name + '.png'), color)
        save(args.output_dir / 'overlays' / (path.name + '.jpg'), overlay)
        row = np.hstack([panel(img, f'{i+1:03d} Original'), panel(color, 'Prediction (not GT)', True), panel(overlay, 'Overlay')])
        rows.append(row)
        if i in selected:
            preview.append(row)
        if len(rows) == 5 or i == len(paths)-1:
            save(args.output_dir / 'sheets' / f'page_{(i//5)+1:03d}.jpg', np.vstack(rows))
            rows = []
        records.append({'index': i+1, 'image': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'height': img.shape[0], 'width': img.shape[1],
                        'mean_max_probability_not_accuracy': confidence,
                        'class_fractions': {c: float((mask == j).mean()) for j, c in enumerate(CLASSES)}})
        if (i+1) % 20 == 0 or i == len(paths)-1:
            print(f'{i+1}/{len(paths)} complete', flush=True)
    if rows:
        save(args.output_dir / 'sheets' / 'last_partial.jpg', np.vstack(rows))
    if preview:
        save(args.output_dir / 'preview_5x3.jpg', np.vstack(preview))
    report = {'config': str(args.config), 'checkpoint': str(args.checkpoint),
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'source': str(args.image_dir), 'input_count': len(paths), 'success_count': len(records),
              'elapsed_seconds_including_io': time.perf_counter()-start,
              'classes': dict(enumerate(CLASSES)), 'has_ground_truth': False,
              'note': 'No GT: no accuracy/IoU measured. Softmax confidence is not accuracy. No postprocessing.',
              'preview_indices_1based': [i+1 for i in sorted(selected)], 'errors': errors, 'images': records}
    (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(args.output_dir, flush=True)


if __name__ == '__main__':
    main()
