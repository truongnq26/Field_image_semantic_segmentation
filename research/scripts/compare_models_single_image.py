#!/usr/bin/env python3
"""Compare multiple MMSeg checkpoints on one image without ground truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from mmseg.apis import inference_model, init_model


CLASSES = ('background', 'Target corridor', 'Target crop row', 'Non target field')
PALETTE_BGR = np.asarray([
    [0, 0, 0], [0, 215, 255], [60, 180, 40], [50, 50, 220]
], dtype=np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model', action='append', nargs=3,
                        metavar=('NAME', 'CONFIG', 'CHECKPOINT'), required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--panel-width', type=int, default=480)
    parser.add_argument('--opacity', type=float, default=0.42)
    return parser.parse_args()


def panel(image: np.ndarray, width: int, text: str,
          interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    height = int(round(image.shape[0] * width / image.shape[1]))
    output = cv2.resize(image, (width, height), interpolation=interpolation)
    cv2.rectangle(output, (0, 0), (output.shape[1], 38), (248, 248, 248), -1)
    cv2.putText(output, text, (9, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (20, 20, 20), 1, cv2.LINE_AA)
    return output


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.image)

    masks = []
    overlays = []
    summaries = []
    for index, (name, config, checkpoint) in enumerate(args.model, start=1):
        print(f'[{index}/{len(args.model)}] {name}', flush=True)
        model = init_model(config, checkpoint, device=args.device)
        result = inference_model(model, str(args.image))
        prediction = result.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
        if prediction.shape != image.shape[:2]:
            prediction = cv2.resize(prediction, (image.shape[1], image.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
        color = PALETTE_BGR[np.clip(prediction, 0, len(PALETTE_BGR) - 1)]
        overlay = cv2.addWeighted(image, 1.0 - args.opacity, color, args.opacity, 0)

        safe_name = name.replace('/', '_').replace(' ', '_')
        cv2.imwrite(str(args.output_dir / f'{safe_name}_mask.png'), prediction)
        cv2.imwrite(str(args.output_dir / f'{safe_name}_mask_color.png'), color)
        cv2.imwrite(str(args.output_dir / f'{safe_name}_overlay.jpg'), overlay,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        summary = {
            'model': name,
            'config': config,
            'checkpoint': checkpoint,
            'class_fraction': {
                class_name: float((prediction == class_id).mean())
                for class_id, class_name in enumerate(CLASSES)
            },
        }
        logits = getattr(result, 'seg_logits', None)
        if logits is not None:
            probabilities = torch.softmax(logits.data.detach().float(), dim=0)
            max_probability = probabilities.amax(dim=0)
            entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=0)
            entropy /= np.log(len(CLASSES))
            sample_stride = max(1, int(np.ceil(np.sqrt(max_probability.numel() / 500_000))))
            sample = max_probability[::sample_stride, ::sample_stride].contiguous()
            summary.update({
                'mean_max_probability': float(max_probability.mean().cpu()),
                'p10_max_probability': float(torch.quantile(sample, 0.10).cpu()),
                'mean_normalized_entropy': float(entropy.mean().cpu()),
            })
        summaries.append(summary)
        masks.append((name, color))
        overlays.append((name, overlay))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    blank = np.full_like(image, 245)
    top = [panel(image, args.panel_width, 'Anh goc')]
    bottom = [panel(blank, args.panel_width, 'Overlay (khong co GT)')]
    for name, color in masks:
        top.append(panel(color, args.panel_width, f'Mask | {name}', cv2.INTER_NEAREST))
    for (name, overlay), summary in zip(overlays, summaries):
        confidence = summary.get('mean_max_probability')
        label = f'Overlay | {name}'
        if confidence is not None:
            label += f' | conf={confidence:.3f}'
        bottom.append(panel(overlay, args.panel_width, label))
    sheet = np.vstack([np.hstack(top), np.hstack(bottom)])
    sheet_path = args.output_dir / 'comparison_masks_overlays.jpg'
    cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    output = {
        'image': str(args.image.resolve()),
        'note': 'Confidence is not accuracy; no ground-truth mask was supplied.',
        'models': summaries,
        'contact_sheet': str(sheet_path),
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
