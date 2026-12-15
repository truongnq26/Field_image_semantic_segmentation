#!/usr/bin/env python3
"""Create semantic masks and a reproducible train/val/test dataset.

Input directories contain flat, same-stem JPEG + LabelMe JSON pairs. The
train_val directory is split reproducibly with a seed; the test directory is
kept untouched as an independent test set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


CLASS_NAMES = (
    'background',
    'Target corridor',
    'Target crop row',
    'Non target field',
)
LABEL_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
PALETTE_RGB = np.asarray(
    [[0, 0, 0], [255, 215, 0], [40, 180, 60], [220, 50, 50]],
    dtype=np.uint8,
)
IGNORE_INDEX = 255
MARKER_NAME = '.semantic_dataset_generated_by_build_semantic_dataset'
IMAGE_SUFFIXES = ('.jpg', '.jpeg')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Rasterize LabelMe polygons and split train_val with a fixed seed.')
    parser.add_argument(
        '--train-val-dir', type=Path,
        default=Path('/home/pc/mmseg_AI/data/train_val'))
    parser.add_argument(
        '--test-dir', type=Path,
        default=Path('/home/pc/mmseg_AI/data/test'))
    parser.add_argument(
        '--output', type=Path,
        default=Path('/home/pc/mmseg_AI/data/semantic_dataset'))
    parser.add_argument('--val-ratio', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--image-mode', choices=('hardlink', 'copy'), default='hardlink',
        help='Hardlinks are regular files and avoid duplicating about 450 MB of images.')
    parser.add_argument('--preview-count', type=int, default=4)
    parser.add_argument(
        '--overwrite', action='store_true',
        help='Recreate an existing output only if it contains this script marker.')
    return parser.parse_args()


def inventory(directory: Path) -> tuple[dict[str, Path], dict[str, Path], list[str], list[str]]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    images = {
        path.stem: path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    annotations = {path.stem: path for path in directory.glob('*.json') if path.is_file()}
    json_without_image = sorted(annotations.keys() - images.keys())
    image_without_json = sorted(images.keys() - annotations.keys())
    return images, annotations, json_without_image, image_without_json


def reset_output(output: Path, overwrite: bool) -> None:
    marker = output / MARKER_NAME
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f'{output} is not empty; pass --overwrite to recreate it')
        if not marker.exists():
            raise RuntimeError(f'Refusing to overwrite an unrecognized directory: {output}')
        for name in ('images', 'masks', 'splits', 'previews'):
            target = output / name
            if target.exists():
                shutil.rmtree(target)
        for name in ('manifest.csv', 'stats.json', 'classes.txt'):
            target = output / name
            if target.exists():
                target.unlink()
    output.mkdir(parents=True, exist_ok=True)
    marker.touch()


def split_train_val(stems: list[str], val_ratio: float, seed: int) -> tuple[list[str], list[str]]:
    if not 0 < val_ratio < 1:
        raise ValueError('--val-ratio must be between 0 and 1')
    shuffled = sorted(stems)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * val_ratio)))
    val = sorted(shuffled[:val_count])
    train = sorted(shuffled[val_count:])
    return train, val


def rasterize(annotation_path: Path, image_path: Path) -> tuple[np.ndarray, Counter[str]]:
    annotation = json.loads(annotation_path.read_text(encoding='utf-8'))
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')
    height, width = image.shape[:2]
    json_width = annotation.get('imageWidth')
    json_height = annotation.get('imageHeight')
    if json_width not in (None, width) or json_height not in (None, height):
        raise ValueError(
            f'Image/annotation size mismatch for {image_path.name}: '
            f'image={width}x{height}, json={json_width}x{json_height}')

    mask = np.full((height, width), IGNORE_INDEX, dtype=np.uint8)
    shape_counts: Counter[str] = Counter()
    for shape_index, shape in enumerate(annotation.get('shapes', [])):
        label = shape.get('label')
        if label not in LABEL_TO_ID:
            raise ValueError(
                f'Unknown label {label!r} in {annotation_path.name}; '
                f'expected one of {CLASS_NAMES}')
        shape_type = shape.get('shape_type', 'polygon')
        if shape_type != 'polygon':
            raise ValueError(
                f'Unsupported shape_type {shape_type!r} in {annotation_path.name}, '
                f'shape {shape_index}; only polygon is supported')
        points = np.asarray(shape.get('points', []), dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError(f'Invalid polygon in {annotation_path.name}, shape {shape_index}')
        points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
        points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
        cv2.fillPoly(mask, [points.astype(np.int32)], LABEL_TO_ID[label])
        shape_counts[label] += 1
    return mask, shape_counts


def place_image(source: Path, destination: Path, mode: str) -> None:
    if mode == 'copy':
        shutil.copy2(source, destination)
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def colorize(mask: np.ndarray) -> np.ndarray:
    color_rgb = np.full((*mask.shape, 3), (255, 0, 255), dtype=np.uint8)
    valid = mask != IGNORE_INDEX
    color_rgb[valid] = PALETTE_RGB[mask[valid]]
    return cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)


def write_preview(image_path: Path, mask: np.ndarray, destination: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    color = colorize(mask)
    overlay = cv2.addWeighted(image, 0.58, color, 0.42, 0)
    preview = np.hstack((image, color, overlay))
    target_width = 1800
    if preview.shape[1] > target_width:
        scale = target_width / preview.shape[1]
        preview = cv2.resize(
            preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(destination), preview, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f'Failed to write preview: {destination}')


def main() -> None:
    args = parse_args()
    if args.preview_count < 0:
        raise ValueError('--preview-count cannot be negative')

    train_val_images, train_val_json, train_val_orphan_json, train_val_orphan_images = inventory(
        args.train_val_dir)
    test_images, test_json, test_orphan_json, test_orphan_images = inventory(args.test_dir)
    if train_val_orphan_images or test_orphan_images:
        raise ValueError(
            'Every image must have a JSON annotation. '
            f'train_val missing={train_val_orphan_images[:10]}, '
            f'test missing={test_orphan_images[:10]}')

    train_val_stems = sorted(train_val_images.keys() & train_val_json.keys())
    test_stems = sorted(test_images.keys() & test_json.keys())
    duplicate_stems = sorted(set(train_val_stems) & set(test_stems))
    if duplicate_stems:
        raise ValueError(f'Stems occur in both train_val and test: {duplicate_stems[:10]}')
    if len(train_val_stems) < 2 or not test_stems:
        raise ValueError('Need at least two train_val pairs and one test pair')

    train_stems, val_stems = split_train_val(train_val_stems, args.val_ratio, args.seed)
    assignments = {'train': train_stems, 'val': val_stems, 'test': test_stems}
    source_images = {**train_val_images, **test_images}
    source_json = {**train_val_json, **test_json}

    reset_output(args.output, args.overwrite)
    for split in assignments:
        (args.output / 'images' / split).mkdir(parents=True, exist_ok=True)
        (args.output / 'masks' / split).mkdir(parents=True, exist_ok=True)
        (args.output / 'previews' / split).mkdir(parents=True, exist_ok=True)
    (args.output / 'splits').mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    stats: dict[str, object] = {
        'classes': list(CLASS_NAMES),
        'palette_rgb': PALETTE_RGB.tolist(),
        'ignore_index': IGNORE_INDEX,
        'seed': args.seed,
        'val_ratio': args.val_ratio,
        'image_mode': args.image_mode,
        'source': {
            'train_val_dir': str(args.train_val_dir.resolve()),
            'test_dir': str(args.test_dir.resolve()),
            'train_val_json_without_image': train_val_orphan_json,
            'test_json_without_image': test_orphan_json,
        },
        'splits': {},
    }

    for split, stems in assignments.items():
        pixel_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
        ignore_pixels = 0
        polygon_counts: Counter[str] = Counter()
        preview_stems = set(random.Random(args.seed + len(split)).sample(
            stems, min(args.preview_count, len(stems))))

        for stem in stems:
            image_source = source_images[stem]
            annotation_source = source_json[stem]
            mask, sample_shape_counts = rasterize(annotation_source, image_source)
            polygon_counts.update(sample_shape_counts)

            image_destination = args.output / 'images' / split / image_source.name
            mask_destination = args.output / 'masks' / split / f'{stem}.png'
            place_image(image_source, image_destination, args.image_mode)
            if not cv2.imwrite(str(mask_destination), mask):
                raise OSError(f'Failed to write mask: {mask_destination}')

            valid = mask != IGNORE_INDEX
            counts = np.bincount(mask[valid], minlength=len(CLASS_NAMES))
            pixel_counts += counts
            ignore_pixels += int((~valid).sum())
            manifest_rows.append([
                stem, split, str(image_source), str(annotation_source),
                *counts.tolist(), int((~valid).sum()),
            ])
            if stem in preview_stems:
                write_preview(
                    image_source, mask,
                    args.output / 'previews' / split / f'{stem}_preview.jpg')

        total_valid = int(pixel_counts.sum())
        stats['splits'][split] = {
            'images': len(stems),
            'pixel_counts': {
                name: int(pixel_counts[index]) for index, name in enumerate(CLASS_NAMES)
            },
            'pixel_frequency': {
                name: (float(pixel_counts[index] / total_valid) if total_valid else 0.0)
                for index, name in enumerate(CLASS_NAMES)
            },
            'ignore_pixels': ignore_pixels,
            'polygon_counts': dict(polygon_counts),
        }
        (args.output / 'splits' / f'{split}.txt').write_text(
            ''.join(f'{stem}\n' for stem in stems), encoding='utf-8')

    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'stem', 'split', 'source_image', 'source_json',
            *[f'pixels_{name}' for name in CLASS_NAMES], 'ignore_pixels',
        ])
        writer.writerows(manifest_rows)
    (args.output / 'classes.txt').write_text(
        ''.join(f'{index}\t{name}\t{PALETTE_RGB[index].tolist()}\n'
                for index, name in enumerate(CLASS_NAMES)),
        encoding='utf-8')
    (args.output / 'stats.json').write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print(f'Output: {args.output}')
    print(f'Train: {len(train_stems)} | Val: {len(val_stems)} | Test: {len(test_stems)}')
    print(f'Skipped orphan JSON without image: {len(train_val_orphan_json) + len(test_orphan_json)}')


if __name__ == '__main__':
    main()
