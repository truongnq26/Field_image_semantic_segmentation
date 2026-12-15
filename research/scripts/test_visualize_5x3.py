#!/usr/bin/env python3
"""Create a reproducible 5x3 test contact sheet: image, GT, prediction."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from mmseg.apis import inference_model, init_model


IGNORE_INDEX = 255


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Create a 5-row x 3-column qualitative test figure.')
    parser.add_argument('config', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument(
        '--data-root',
        type=Path,
        default=Path('/home/pc/mmseg_AI/data/semantic_dataset'))
    parser.add_argument('--split', default='test')
    parser.add_argument('--count', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--panel-width', type=int, default=480)
    parser.add_argument('--panel-height', type=int, default=270)
    parser.add_argument('--output-dir', required=True, type=Path)
    return parser.parse_args()


def resolve_sample_paths(
        data_root: Path, split: str, stem: str) -> tuple[Path, Path]:
    image_candidates = [
        data_root / 'images' / split / f'{stem}.jpg',
        data_root / 'images' / split / f'{stem}.jpeg',
        data_root / 'images' / split / f'{stem}.png',
        data_root / 'images' / f'{stem}.jpg',
    ]
    mask_candidates = [
        data_root / 'masks' / split / f'{stem}.png',
        data_root / 'masks' / f'{stem}.png',
    ]
    image_path = next((path for path in image_candidates if path.is_file()), None)
    mask_path = next((path for path in mask_candidates if path.is_file()), None)
    if image_path is None:
        raise FileNotFoundError(f'Cannot find image for sample {stem!r}')
    if mask_path is None:
        raise FileNotFoundError(f'Cannot find GT mask for sample {stem!r}')
    return image_path, mask_path


def colorize(mask: np.ndarray, palette_rgb: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f'Expected a 2-D mask, got shape {mask.shape}')
    ignore = mask == IGNORE_INDEX
    invalid = ((mask < 0) | (mask >= len(palette_rgb))) & ~ignore
    if invalid.any():
        values = np.unique(mask[invalid]).tolist()
        raise ValueError(f'Mask contains invalid class IDs: {values}')
    color_rgb = np.full((*mask.shape, 3), [255, 0, 255], dtype=np.uint8)
    color_rgb[~ignore] = palette_rgb[mask[~ignore]]
    return cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)


def make_panel(
        image: np.ndarray, title: str, width: int, height: int) -> np.ndarray:
    interpolation = cv2.INTER_AREA if (
        image.shape[1] > width or image.shape[0] > height) else cv2.INTER_LINEAR
    image = cv2.resize(image, (width, height), interpolation=interpolation)
    canvas = cv2.copyMakeBorder(
        image, 38, 0, 0, 0, cv2.BORDER_CONSTANT, value=(248, 248, 248))
    cv2.putText(
        canvas,
        title,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    return canvas


def calculate_metrics(
        prediction: np.ndarray, ground_truth: np.ndarray,
        class_names: tuple[str, ...]) -> dict:
    class_iou = {}
    valid_ious = []
    valid = ground_truth != IGNORE_INDEX
    for class_id, class_name in enumerate(class_names):
        pred_class = (prediction == class_id) & valid
        gt_class = ground_truth == class_id
        intersection = np.logical_and(pred_class, gt_class).sum()
        union = np.logical_or(pred_class, gt_class).sum()
        iou = None if union == 0 else float(intersection / union)
        class_iou[class_name] = iou
        if iou is not None:
            valid_ious.append(iou)
    accuracy = float((prediction[valid] == ground_truth[valid]).mean())
    return {
        'mIoU': float(np.mean(valid_ious)),
        'pixel_accuracy': accuracy,
        'class_IoU': class_iou,
    }


def main() -> None:
    args = parse_args()
    if args.count <= 0:
        raise ValueError('--count must be greater than zero')
    if args.panel_width <= 0 or args.panel_height <= 0:
        raise ValueError('Panel dimensions must be greater than zero')
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    split_file = args.data_root / 'splits' / f'{args.split}.txt'
    if not split_file.is_file():
        raise FileNotFoundError(split_file)
    stems = [
        line.strip()
        for line in split_file.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if args.count > len(stems):
        raise ValueError(
            f'Requested {args.count} samples, but {args.split!r} has '
            f'only {len(stems)} samples')

    selected = random.Random(args.seed).sample(stems, args.count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = init_model(str(args.config), str(args.checkpoint), device=args.device)
    class_names = tuple(model.dataset_meta['classes'])
    palette_rgb = np.asarray(model.dataset_meta['palette'], dtype=np.uint8)
    if palette_rgb.shape != (len(class_names), 3):
        raise ValueError(
            f'Invalid palette shape {palette_rgb.shape} for {len(class_names)} classes')

    rows = []
    records = []
    for index, stem in enumerate(selected, start=1):
        image_path, gt_path = resolve_sample_paths(
            args.data_root, args.split, stem)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        ground_truth = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
        if image_bgr is None:
            raise RuntimeError(f'OpenCV cannot read {image_path}')
        if ground_truth is None:
            raise RuntimeError(f'OpenCV cannot read {gt_path}')
        if ground_truth.ndim == 3:
            ground_truth = ground_truth[:, :, 0]
        ground_truth = ground_truth.astype(np.int64)

        result = inference_model(model, str(image_path))
        prediction = (
            result.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(
                np.int64))
        if prediction.shape != ground_truth.shape:
            prediction = cv2.resize(
                prediction.astype(np.uint8),
                (ground_truth.shape[1], ground_truth.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int64)

        metrics = calculate_metrics(prediction, ground_truth, class_names)
        gt_color = colorize(ground_truth, palette_rgb)
        pred_color = colorize(prediction, palette_rgb)
        cv2.imwrite(
            str(args.output_dir / f'{index:02d}_{stem}_prediction.png'),
            prediction.astype(np.uint8))
        cv2.imwrite(
            str(args.output_dir / f'{index:02d}_{stem}_prediction_color.png'),
            pred_color)

        original_panel = make_panel(
            image_bgr,
            f'{index:02d} | Anh goc | {stem}',
            args.panel_width,
            args.panel_height,
        )
        gt_panel = make_panel(
            gt_color,
            'Mask GT',
            args.panel_width,
            args.panel_height,
        )
        pred_panel = make_panel(
            pred_color,
            f'Predict | mIoU {metrics["mIoU"] * 100:.2f}%',
            args.panel_width,
            args.panel_height,
        )
        rows.append(np.hstack([original_panel, gt_panel, pred_panel]))
        records.append({
            'index': index,
            'stem': stem,
            'image': str(image_path),
            'ground_truth': str(gt_path),
            **metrics,
        })

    contact_sheet = np.vstack(rows)
    contact_sheet_path = args.output_dir / f'contact_sheet_{args.count}x3.jpg'
    if not cv2.imwrite(
            str(contact_sheet_path), contact_sheet,
            [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError(f'Cannot write {contact_sheet_path}')

    summary = {
        'config': str(args.config.resolve()),
        'checkpoint': str(args.checkpoint.resolve()),
        'data_root': str(args.data_root.resolve()),
        'split': args.split,
        'seed': args.seed,
        'count': args.count,
        'classes': list(class_names),
        'palette_rgb': palette_rgb.tolist(),
        'ignore_index': IGNORE_INDEX,
        'mean_sample_mIoU': float(
            np.mean([record['mIoU'] for record in records])),
        'samples': records,
    }
    metrics_path = args.output_dir / 'metrics_5x3.json'
    metrics_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8')

    print(f'Contact sheet: {contact_sheet_path}')
    print(f'Metrics: {metrics_path}')


if __name__ == '__main__':
    main()
