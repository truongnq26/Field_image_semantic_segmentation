#!/usr/bin/env python3
"""Convert paired LabelMe JSON/JPEG files in a ZIP to MMSegmentation format."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image


CLASS_NAMES = (
    'background',
    'Target corridor',
    'Target crop row',
    'Non target field',
)
PALETTE = np.asarray([
    [0, 0, 0],
    [255, 215, 0],
    [40, 180, 60],
    [220, 50, 50],
], dtype=np.uint8)
LABEL_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IGNORE_INDEX = 255
FRAME_RE = re.compile(
    r'(?P<date>\d{8})_\d{6}_\d+_(?P<row>row\d+)_(?P<run>run\d+)_frame(?P<frame>\d+)$')


@dataclass
class Sample:
    stem: str
    image_bytes: bytes
    mask: np.ndarray
    group: str
    frame: int
    pixel_counts: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', required=True, type=Path, help='Input ZIP containing paired JPEG/JSON files.')
    parser.add_argument('--output', required=True, type=Path, help='Output dataset directory.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--block-size', type=int, default=250, help='Frames per leakage-safe temporal group.')
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--test-ratio', type=float, default=0.15)
    parser.add_argument('--search-trials', type=int, default=5000, help='Group split candidates to balance.')
    parser.add_argument('--preview-count', type=int, default=12)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def temporal_group(stem: str, block_size: int) -> tuple[str, int]:
    match = FRAME_RE.search(stem)
    if not match:
        raise ValueError(f'Cannot parse row/run/frame from filename: {stem}')
    frame = int(match.group('frame'))
    group = f"{match.group('date')}_{match.group('row')}_{match.group('run')}_block{frame // block_size:04d}"
    return group, frame


def polygon_mask(annotation: dict, width: int, height: int) -> np.ndarray:
    mask = np.full((height, width), IGNORE_INDEX, dtype=np.uint8)
    for shape in annotation.get('shapes', []):
        label = shape.get('label')
        if label not in LABEL_TO_ID:
            raise ValueError(f'Unknown label {label!r}; expected one of {CLASS_NAMES}')
        if shape.get('shape_type', 'polygon') != 'polygon':
            raise ValueError(f'Only polygon labels are supported, got {shape.get("shape_type")!r}')
        points = np.asarray(shape.get('points', []), dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError(f'Invalid polygon for label {label!r}')
        points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
        points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
        cv2.fillPoly(mask, [points.astype(np.int32)], LABEL_TO_ID[label])
    return mask


def load_samples(zip_path: Path, block_size: int) -> list[Sample]:
    with ZipFile(zip_path) as archive:
        files = [name for name in archive.namelist() if not name.endswith('/')]
        json_by_stem = {PurePosixPath(name).stem: name for name in files if name.lower().endswith('.json')}
        image_by_stem = {
            PurePosixPath(name).stem: name
            for name in files
            if name.lower().endswith(('.jpg', '.jpeg'))
        }
        if set(json_by_stem) != set(image_by_stem):
            missing_images = sorted(set(json_by_stem) - set(image_by_stem))
            missing_json = sorted(set(image_by_stem) - set(json_by_stem))
            raise ValueError(f'Unpaired files. Missing images={missing_images[:5]}, missing JSON={missing_json[:5]}')

        samples = []
        for stem in sorted(json_by_stem):
            annotation = json.loads(archive.read(json_by_stem[stem]))
            image_bytes = archive.read(image_by_stem[stem])
            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size
            if annotation.get('imageWidth') not in (None, width) or annotation.get('imageHeight') not in (None, height):
                raise ValueError(f'Image/annotation size mismatch for {stem}')
            mask = polygon_mask(annotation, width, height)
            counts = np.bincount(mask[mask != IGNORE_INDEX], minlength=len(CLASS_NAMES))
            group, frame = temporal_group(stem, block_size)
            samples.append(Sample(stem, image_bytes, mask, group, frame, counts))
    return samples


def choose_group_split(samples: list[Sample], seed: int, val_ratio: float, test_ratio: float,
                       trials: int) -> dict[str, str]:
    group_samples: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        group_samples[sample.group].append(sample)
    groups = sorted(group_samples)
    if len(groups) < 5:
        raise ValueError(f'Need at least five temporal groups, found {len(groups)}')

    n_test = max(1, round(len(groups) * test_ratio))
    n_val = max(1, round(len(groups) * val_ratio))
    global_pixels = sum((s.pixel_counts for s in samples), np.zeros(len(CLASS_NAMES), dtype=np.int64))
    global_freq = global_pixels / global_pixels.sum()
    target_sizes = {
        'train': len(samples) * (1 - val_ratio - test_ratio),
        'val': len(samples) * val_ratio,
        'test': len(samples) * test_ratio,
    }
    rng = random.Random(seed)
    best_score = float('inf')
    best_assignment = None
    for _ in range(trials):
        shuffled = groups.copy()
        rng.shuffle(shuffled)
        assignment = {}
        for group in shuffled[:n_test]:
            assignment[group] = 'test'
        for group in shuffled[n_test:n_test + n_val]:
            assignment[group] = 'val'
        for group in shuffled[n_test + n_val:]:
            assignment[group] = 'train'

        split_samples = {name: [] for name in ('train', 'val', 'test')}
        for group, values in group_samples.items():
            split_samples[assignment[group]].extend(values)
        score = 0.0
        for split, values in split_samples.items():
            score += 2.0 * ((len(values) - target_sizes[split]) / max(target_sizes[split], 1)) ** 2
            pixels = sum((s.pixel_counts for s in values), np.zeros(len(CLASS_NAMES), dtype=np.int64))
            if np.any(pixels == 0):
                score += 1000.0
            else:
                score += float(np.abs(pixels / pixels.sum() - global_freq).sum())
        if score < best_score:
            best_score = score
            best_assignment = assignment
    assert best_assignment is not None
    return best_assignment


def reset_output(output: Path, overwrite: bool) -> None:
    marker = output / '.prepared_by_mmseg_research'
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f'{output} is not empty; pass --overwrite to recreate it')
        if not marker.exists():
            raise RuntimeError(f'Refusing to overwrite unrecognized directory: {output}')
        for name in ('images', 'masks', 'splits', 'previews'):
            path = output / name
            if path.exists():
                shutil.rmtree(path)
        for name in ('manifest.csv', 'stats.json'):
            path = output / name
            if path.exists():
                path.unlink()
    output.mkdir(parents=True, exist_ok=True)
    marker.touch()


def write_preview(image_bytes: bytes, mask: np.ndarray, output: Path) -> None:
    image = np.asarray(Image.open(io.BytesIO(image_bytes)).convert('RGB'))
    color_mask = np.zeros_like(image)
    valid = mask != IGNORE_INDEX
    color_mask[valid] = PALETTE[mask[valid]]
    overlay = image.copy()
    overlay[valid] = np.clip(0.58 * image[valid] + 0.42 * color_mask[valid], 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(output, quality=92)


def main() -> None:
    args = parse_args()
    if args.val_ratio <= 0 or args.test_ratio <= 0 or args.val_ratio + args.test_ratio >= 1:
        raise ValueError('val/test ratios must be positive and sum to less than one')
    reset_output(args.output, args.overwrite)
    samples = load_samples(args.zip, args.block_size)
    assignment = choose_group_split(
        samples, args.seed, args.val_ratio, args.test_ratio, args.search_trials)

    for name in ('images', 'masks', 'splits', 'previews'):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    split_rows: dict[str, list[Sample]] = {name: [] for name in ('train', 'val', 'test')}
    for sample in samples:
        split_rows[assignment[sample.group]].append(sample)

    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['stem', 'split', 'temporal_group', 'frame', *[f'pixels_{name}' for name in CLASS_NAMES]])
        for sample in sorted(samples, key=lambda item: item.frame):
            split = assignment[sample.group]
            writer.writerow([sample.stem, split, sample.group, sample.frame, *sample.pixel_counts.tolist()])
            (args.output / 'images' / f'{sample.stem}.jpg').write_bytes(sample.image_bytes)
            if not cv2.imwrite(str(args.output / 'masks' / f'{sample.stem}.png'), sample.mask):
                raise OSError(f'Failed to write mask for {sample.stem}')

    split_stats = {}
    for split, values in split_rows.items():
        values.sort(key=lambda item: item.frame)
        (args.output / 'splits' / f'{split}.txt').write_text(
            ''.join(f'{sample.stem}\n' for sample in values), encoding='utf-8')
        pixels = sum((s.pixel_counts for s in values), np.zeros(len(CLASS_NAMES), dtype=np.int64))
        ignore_pixels = sum(int((s.mask == IGNORE_INDEX).sum()) for s in values)
        split_stats[split] = {
            'images': len(values),
            'groups': sorted({s.group for s in values}),
            'pixel_counts': dict(zip(CLASS_NAMES, map(int, pixels))),
            'pixel_frequency': dict(zip(CLASS_NAMES, map(float, pixels / pixels.sum()))),
            'ignore_pixels': ignore_pixels,
        }

    train_pixels = np.asarray(list(split_stats['train']['pixel_counts'].values()), dtype=np.float64)
    train_freq = train_pixels / train_pixels.sum()
    class_weights = 1.0 / np.sqrt(np.maximum(train_freq, 1e-12))
    class_weights = np.clip(class_weights / class_weights.mean(), 0.25, 4.0)

    preview_samples = sorted(samples, key=lambda item: item.frame)
    preview_ids = np.linspace(0, len(preview_samples) - 1, min(args.preview_count, len(samples)), dtype=int)
    for idx in preview_ids:
        sample = preview_samples[int(idx)]
        write_preview(sample.image_bytes, sample.mask, args.output / 'previews' / f'{sample.stem}.jpg')

    stats = {
        'source_zip': str(args.zip.resolve()),
        'source_sha256': sha256(args.zip),
        'classes': list(CLASS_NAMES),
        'palette_rgb': PALETTE.tolist(),
        'ignore_index': IGNORE_INDEX,
        'split_seed': args.seed,
        'temporal_block_size': args.block_size,
        'num_images': len(samples),
        'image_size': [int(samples[0].mask.shape[1]), int(samples[0].mask.shape[0])],
        'splits': split_stats,
        'suggested_train_class_weights': dict(zip(CLASS_NAMES, map(float, class_weights))),
    }
    (args.output / 'stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()

