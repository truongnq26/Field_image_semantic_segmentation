#!/usr/bin/env python3
"""Run MMSeg inference over a video without GUI/Matplotlib overhead."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from mmseg.apis import inference_model, init_model


PALETTE_RGB = np.asarray(
    [[0, 0, 0], [255, 215, 0], [40, 180, 60], [220, 50, 50]],
    dtype=np.uint8,
)
CLASS_NAMES = [
    'background',
    'Target corridor',
    'Target crop row',
    'Non target field',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sample-fps', type=float, default=6.0)
    parser.add_argument('--output-width', type=int, default=1280)
    parser.add_argument('--opacity', type=float, default=0.42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--fast', action='store_true', help='Benchmark FP32/AMP FP16 and select faster inference mode')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_video = args.output_dir / 'overlay_sampled.mp4'
    metrics_path = args.output_dir / 'video_metrics.json'
    snapshots_dir = args.output_dir / 'snapshots'
    snapshots_dir.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {args.video}')
    input_fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    input_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    input_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if input_fps <= 0 or args.sample_fps <= 0 or args.sample_fps > input_fps:
        raise ValueError('sample-fps must be > 0 and <= input FPS')
    stride = max(1, round(input_fps / args.sample_fps))
    output_fps = input_fps / stride
    selected_total = math.ceil(frame_count / stride)
    output_height = round(input_height * args.output_width / input_width)
    if output_height % 2:
        output_height += 1

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*'mp4v'),
        output_fps,
        (args.output_width, output_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f'Cannot create output: {output_video}')

    model = init_model(str(args.config), str(args.checkpoint), device=args.device)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    use_amp = False
    precision_benchmark = {}
    if args.fast:
        torch.backends.cudnn.benchmark = True
        ok, probe = cap.read()
        if not ok: raise RuntimeError('Cannot read probe frame')
        cap.release()
        cap = cv2.VideoCapture(str(args.video))
        for amp in [False, True]:
            try:
                timings = []
                for j in range(25):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    with torch.inference_mode(), torch.autocast('cuda', enabled=amp):
                        trial = inference_model(model, probe)
                        trial_mask = trial.pred_sem_seg.data.cpu().numpy()
                    torch.cuda.synchronize()
                    if not torch.isfinite(trial.seg_logits.data).all(): raise RuntimeError('Nonfinite logits')
                    if j >= 5: timings.append(time.perf_counter()-t)
                precision_benchmark['fp16' if amp else 'fp32'] = float(np.median(timings))
            except (RuntimeError, NotImplementedError) as exc:
                if not amp: raise
                precision_benchmark['fp16_error'] = str(exc)
        use_amp = precision_benchmark.get('fp16', float('inf')) < precision_benchmark['fp32']
        print('Precision benchmark', precision_benchmark, 'selected', 'fp16' if use_amp else 'fp32', flush=True)
    palette_bgr = PALETTE_RGB[:, ::-1]
    snapshot_indices = {
        0,
        max(0, selected_total // 4),
        max(0, selected_total // 2),
        max(0, 3 * selected_total // 4),
        max(0, selected_total - 1),
    }

    records: list[dict] = []
    previous_small: np.ndarray | None = None
    selected_index = 0
    source_index = 0
    started = time.perf_counter()
    inference_times = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if source_index % stride:
                source_index += 1
                continue

            torch.cuda.synchronize() if args.device.startswith('cuda') else None
            inference_started = time.perf_counter()
            with torch.inference_mode(), torch.autocast('cuda', enabled=use_amp):
                result = inference_model(model, frame)
                mask = result.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
            inference_times.append(time.perf_counter()-inference_started)
            color = palette_bgr[mask]
            overlay = cv2.addWeighted(frame, 1.0 - args.opacity, color, args.opacity, 0.0)
            output_frame = cv2.resize(
                overlay, (args.output_width, output_height), interpolation=cv2.INTER_AREA
            )
            writer.write(output_frame)

            counts = np.bincount(mask.ravel(), minlength=len(CLASS_NAMES))[:len(CLASS_NAMES)]
            fractions = counts / mask.size
            confidence = None
            if not args.fast and hasattr(result, 'seg_logits') and result.seg_logits is not None:
                logits = result.seg_logits.data
                confidence = float(torch.softmax(logits, dim=0).amax(dim=0).mean().cpu())

            small = cv2.resize(mask, (320, 180), interpolation=cv2.INTER_NEAREST)
            change_fraction = None
            if previous_small is not None:
                change_fraction = float(np.mean(small != previous_small))
            previous_small = small
            records.append(
                {
                    'sample_index': selected_index,
                    'source_frame': source_index,
                    'time_seconds': source_index / input_fps,
                    'mean_max_probability': confidence,
                    'change_fraction_from_previous_sample': change_fraction,
                    'class_fraction': {
                        name: float(value) for name, value in zip(CLASS_NAMES, fractions)
                    },
                }
            )

            if selected_index in snapshot_indices:
                prefix = f'{selected_index:04d}_{source_index / input_fps:06.2f}s'
                cv2.imwrite(str(snapshots_dir / f'{prefix}_original.jpg'), frame)
                cv2.imwrite(str(snapshots_dir / f'{prefix}_overlay.jpg'), overlay)
                cv2.imwrite(str(snapshots_dir / f'{prefix}_mask.png'), mask)

            selected_index += 1
            if selected_index % 50 == 0:
                print(f'Processed {selected_index}/{selected_total} sampled frames', flush=True)
            source_index += 1
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - started
    confidences = [r['mean_max_probability'] for r in records if r['mean_max_probability'] is not None]
    changes = [r['change_fraction_from_previous_sample'] for r in records if r['change_fraction_from_previous_sample'] is not None]
    class_means = {
        name: float(np.mean([r['class_fraction'][name] for r in records]))
        for name in CLASS_NAMES
    }
    summary = {
        'input_video': str(args.video),
        'config': str(args.config),
        'checkpoint': str(args.checkpoint),
        'input': {
            'width': input_width,
            'height': input_height,
            'fps': input_fps,
            'frames': frame_count,
            'duration_seconds': frame_count / input_fps,
        },
        'sampling': {
            'stride': stride,
            'fps': output_fps,
            'processed_frames': selected_index,
        },
        'processing': {
            'precision': 'AMP FP16' if use_amp else 'FP32',
            'precision_benchmark_median_seconds': precision_benchmark,
            'inference_with_preprocess_and_cpu_mask_fps': 1 / float(np.mean(inference_times)),
            'inference_latency_p50_ms': float(np.median(inference_times)*1000),
            'inference_latency_p95_ms': float(np.quantile(inference_times,.95)*1000),
            'note': 'Pipeline FPS includes decode, overlay, video write and statistics; excludes initialization, warmup and subsequent H264 encoding. Fast mode omits confidence computation. No TensorRT; not an absolute hardware maximum.',
            'elapsed_seconds': elapsed,
            'sampled_frames_per_second': selected_index / elapsed if elapsed else None,
        },
        'prediction_summary': {
            'mean_max_probability': float(np.mean(confidences)) if confidences else None,
            'p05_max_probability': float(np.quantile(confidences, 0.05)) if confidences else None,
            'mean_change_fraction_between_samples': float(np.mean(changes)) if changes else None,
            'mean_class_fraction': class_means,
        },
        'frames': records,
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'Video: {output_video}')
    print(f'Metrics: {metrics_path}')
    print(json.dumps(summary['prediction_summary'], indent=2))


if __name__ == '__main__':
    main()
