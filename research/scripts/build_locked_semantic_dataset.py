#!/usr/bin/env python3
"""Rasterize an existing train/val/test LabelMe split without reshuffling it."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


CLASSES = (
    'background',
    'Target corridor',
    'Target crop row',
    'Non target field',
)
LABEL_TO_ID = {name: index for index, name in enumerate(CLASSES)}
PALETTE_RGB = np.asarray(
    [[0, 0, 0], [255, 215, 0], [40, 180, 60], [220, 50, 50]],
    dtype=np.uint8,
)
IGNORE_INDEX = 255
SPLITS = ('train', 'val', 'test')
MARKER = '.generated_by_build_locked_semantic_dataset'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image-mode', choices=('hardlink', 'copy'), default='hardlink')
    parser.add_argument('--preview-count', type=int, default=3)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def inventory(directory: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    images = {
        path.stem: path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in ('.jpg', '.jpeg')
    }
    annotations = {
        path.stem: path for path in directory.glob('*.json') if path.is_file()
    }
    missing_json = sorted(images.keys() - annotations.keys())
    missing_image = sorted(annotations.keys() - images.keys())
    if missing_json or missing_image:
        raise ValueError(
            f'Unpaired files in {directory}: images_without_json={missing_json[:10]}, '
            f'json_without_images={missing_image[:10]}')
    return images, annotations


def reset_output(output: Path, overwrite: bool) -> None:
    marker = output / MARKER
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f'{output} is not empty; pass --overwrite')
        if not marker.exists():
            raise RuntimeError(f'Refusing to overwrite unrecognized directory: {output}')
        for name in ('images', 'masks', 'masks_binary_crop', 'splits', 'previews'):
            path = output / name
            if path.exists():
                shutil.rmtree(path)
        for name in ('manifest.csv', 'stats.json', 'classes.txt'):
            path = output / name
            if path.exists():
                path.unlink()
    output.mkdir(parents=True, exist_ok=True)
    marker.touch()


def rasterize(annotation_path: Path, image_path: Path) -> tuple[np.ndarray, Counter]:
    annotation = json.loads(annotation_path.read_text(encoding='utf-8'))
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    if annotation.get('imageWidth') not in (None, width):
        raise ValueError(f'Width mismatch: {annotation_path}')
    if annotation.get('imageHeight') not in (None, height):
        raise ValueError(f'Height mismatch: {annotation_path}')

    mask = np.full((height, width), IGNORE_INDEX, dtype=np.uint8)
    counts = Counter()
    for index, shape in enumerate(annotation.get('shapes', [])):
        label = shape.get('label')
        if label not in LABEL_TO_ID:
            raise ValueError(f'Unknown label {label!r}: {annotation_path}')
        if shape.get('shape_type', 'polygon') != 'polygon':
            raise ValueError(f'Only polygons are supported: {annotation_path}, shape {index}')
        points = np.asarray(shape.get('points', []), dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError(f'Invalid polygon: {annotation_path}, shape {index}')
        points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
        points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
        cv2.fillPoly(mask, [points.astype(np.int32)], LABEL_TO_ID[label])
        counts[label] += 1
    return mask, counts


def place_image(source: Path, destination: Path, mode: str) -> None:
    if mode == 'copy':
        shutil.copy2(source, destination)
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def make_preview(image_path: Path, mask: np.ndarray, destination: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    color = np.full((*mask.shape, 3), (255, 0, 255), dtype=np.uint8)
    valid = mask != IGNORE_INDEX
    color[valid] = PALETTE_RGB[mask[valid]]
    color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(image, 0.55, color, 0.45, 0)
    preview = np.hstack((image, color, overlay))
    scale = min(1.0, 1800 / preview.shape[1])
    preview = cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(destination), preview, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(destination)


def main() -> None:
    args = parse_args()
    if args.preview_count < 0:
        raise ValueError('--preview-count must be non-negative')
    for split in SPLITS:
        if not (args.source / split).is_dir():
            raise FileNotFoundError(args.source / split)

    inventories = {}
    seen = set()
    for split in SPLITS:
        images, annotations = inventory(args.source / split)
        overlap = seen & images.keys()
        if overlap:
            raise ValueError(f'Stems occur in multiple splits: {sorted(overlap)[:10]}')
        seen.update(images)
        inventories[split] = (images, annotations)

    reset_output(args.output, args.overwrite)
    for split in SPLITS:
        for directory in ('images', 'masks', 'masks_binary_crop', 'previews'):
            (args.output / directory / split).mkdir(parents=True, exist_ok=True)
    (args.output / 'splits').mkdir(parents=True, exist_ok=True)

    stats = {
        'classes': list(CLASSES),
        'binary_classes': ['other', 'Target crop row'],
        'ignore_index': IGNORE_INDEX,
        'palette_rgb': PALETTE_RGB.tolist(),
        'source': str(args.source.resolve()),
        'split_policy': 'preserve_source_directories',
        'splits': {},
    }
    manifest = []
    for split in SPLITS:
        images, annotations = inventories[split]
        stems = sorted(images)
        pixel_counts = np.zeros(len(CLASSES), dtype=np.int64)
        ignore_pixels = 0
        polygon_counts = Counter()
        unchecked = 0

        for sample_index, stem in enumerate(stems):
            annotation = json.loads(annotations[stem].read_text(encoding='utf-8'))
            unchecked += int(not bool(annotation.get('checked', False)))
            mask, counts = rasterize(annotations[stem], images[stem])
            polygon_counts.update(counts)
            valid = mask != IGNORE_INDEX
            bincount = np.bincount(mask[valid], minlength=len(CLASSES))
            pixel_counts += bincount
            ignore_count = int((~valid).sum())
            ignore_pixels += ignore_count

            binary = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
            binary[valid] = 0
            binary[mask == LABEL_TO_ID['Target crop row']] = 1

            place_image(images[stem], args.output / 'images' / split / images[stem].name,
                        args.image_mode)
            if not cv2.imwrite(str(args.output / 'masks' / split / f'{stem}.png'), mask):
                raise OSError(stem)
            if not cv2.imwrite(
                    str(args.output / 'masks_binary_crop' / split / f'{stem}.png'), binary):
                raise OSError(stem)
            if sample_index < args.preview_count:
                make_preview(
                    images[stem], mask,
                    args.output / 'previews' / split / f'{stem}_preview.jpg')
            manifest.append([
                stem, split, str(images[stem]), str(annotations[stem]),
                *bincount.tolist(), ignore_count, bool(annotation.get('checked', False)),
            ])

        total_valid = int(pixel_counts.sum())
        stats['splits'][split] = {
            'images': len(stems),
            'unchecked_json': unchecked,
            'pixel_counts': dict(zip(CLASSES, map(int, pixel_counts))),
            'pixel_frequency': dict(zip(
                CLASSES,
                [float(value / total_valid) if total_valid else 0.0
                 for value in pixel_counts],
            )),
            'ignore_pixels': ignore_pixels,
            'polygon_counts': dict(polygon_counts),
        }
        (args.output / 'splits' / f'{split}.txt').write_text(
            ''.join(f'{stem}\n' for stem in stems), encoding='utf-8')

    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'stem', 'split', 'source_image', 'source_json',
            *[f'pixels_{name}' for name in CLASSES], 'ignore_pixels', 'checked',
        ])
        writer.writerows(manifest)
    (args.output / 'classes.txt').write_text(
        ''.join(f'{index}: {name}\n' for index, name in enumerate(CLASSES))
        + f'{IGNORE_INDEX}: ignore\n', encoding='utf-8')
    (args.output / 'stats.json').write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
