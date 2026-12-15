#!/usr/bin/env python3
"""Rasterize a flat LabelMe image/JSON folder as an MMSeg test dataset."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


CLASSES = ('background', 'Target corridor', 'Target crop row', 'Non target field')
LABEL_TO_ID = {name: index for index, name in enumerate(CLASSES)}
IGNORE_INDEX = 255
MARKER = '.generated_by_build_labelme_test_dataset'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def reset_output(output: Path, overwrite: bool) -> None:
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f'{output} is not empty; pass --overwrite')
        if not (output / MARKER).is_file():
            raise RuntimeError(f'Refusing to overwrite unrecognized directory: {output}')
        for name in ('images', 'masks', 'splits'):
            path = output / name
            if path.exists():
                shutil.rmtree(path)
        for name in ('classes.txt', 'stats.json'):
            path = output / name
            if path.exists():
                path.unlink()
    output.mkdir(parents=True, exist_ok=True)
    (output / MARKER).touch()


def rasterize(annotation_path: Path, image_path: Path) -> tuple[np.ndarray, Counter]:
    annotation = json.loads(annotation_path.read_text(encoding='utf-8'))
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    mask = np.full((height, width), IGNORE_INDEX, dtype=np.uint8)
    counts = Counter()
    for index, shape in enumerate(annotation.get('shapes', [])):
        label = shape.get('label')
        if label not in LABEL_TO_ID:
            raise ValueError(f'Unknown label {label!r}: {annotation_path}')
        if shape.get('shape_type', 'polygon') != 'polygon':
            raise ValueError(f'Only polygons are supported: {annotation_path}, {index}')
        points = np.asarray(shape.get('points', []), dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError(f'Invalid polygon: {annotation_path}, {index}')
        points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
        points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
        cv2.fillPoly(mask, [points.astype(np.int32)], LABEL_TO_ID[label])
        counts[label] += 1
    return mask, counts


def main() -> None:
    args = parse_args()
    reset_output(args.output, args.overwrite)
    image_out = args.output / 'images/test'
    mask_out = args.output / 'masks/test'
    split_out = args.output / 'splits'
    image_out.mkdir(parents=True)
    mask_out.mkdir(parents=True)
    split_out.mkdir(parents=True)

    images = {
        path.stem: path for path in args.source.iterdir()
        if path.is_file() and path.suffix.lower() in ('.jpg', '.jpeg', '.png')
    }
    annotations = {path.stem: path for path in args.source.glob('*.json')}
    if images.keys() != annotations.keys():
        raise ValueError(
            f'Unpaired stems: images_only={sorted(images.keys()-annotations.keys())[:10]}, '
            f'json_only={sorted(annotations.keys()-images.keys())[:10]}')

    pixel_counts = np.zeros(len(CLASSES), dtype=np.int64)
    ignore_pixels = 0
    polygon_counts = Counter()
    unchecked = 0
    stems = sorted(images)
    for stem in stems:
        annotation = json.loads(annotations[stem].read_text(encoding='utf-8'))
        unchecked += int(not bool(annotation.get('checked', False)))
        mask, counts = rasterize(annotations[stem], images[stem])
        polygon_counts.update(counts)
        valid = mask != IGNORE_INDEX
        pixel_counts += np.bincount(mask[valid], minlength=len(CLASSES))
        ignore_pixels += int((~valid).sum())
        try:
            os.link(images[stem], image_out / images[stem].name)
        except OSError:
            shutil.copy2(images[stem], image_out / images[stem].name)
        if not cv2.imwrite(str(mask_out / f'{stem}.png'), mask):
            raise OSError(mask_out / f'{stem}.png')

    (split_out / 'test.txt').write_text(''.join(f'{stem}\n' for stem in stems))
    (args.output / 'classes.txt').write_text(
        ''.join(f'{index}: {name}\n' for index, name in enumerate(CLASSES))
        + '255: ignore\n')
    stats = {
        'source': str(args.source.resolve()),
        'images': len(stems),
        'unchecked_json': unchecked,
        'classes': list(CLASSES),
        'ignore_index': IGNORE_INDEX,
        'pixel_counts': dict(zip(CLASSES, map(int, pixel_counts))),
        'ignore_pixels': ignore_pixels,
        'polygon_counts': dict(polygon_counts),
    }
    (args.output / 'stats.json').write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
