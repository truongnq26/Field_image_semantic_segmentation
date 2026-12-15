"""Moderate augmentations for field-row domain generalization experiments."""

from __future__ import annotations

import cv2
import numpy as np
from mmcv.transforms import BaseTransform

from mmseg.registry import TRANSFORMS


def _odd_kernel(value: int) -> int:
    return value if value % 2 else value + 1


@TRANSFORMS.register_module()
class FieldAppearanceAug(BaseTransform):
    """Apply realistic field-camera appearance changes to RGB only.

    One primary color/illumination operation is selected when the transform is
    active. Blur and sensor noise are sampled independently at low probability.
    Geometry and semantic masks are not changed.
    """

    def __init__(self, prob: float = 0.85, blur_prob: float = 0.15,
                 noise_prob: float = 0.10, shadow_prob: float = 0.20,
                 gamma_range=(0.70, 1.45), exposure_range=(0.75, 1.25),
                 temperature_range=(0.85, 1.15),
                 saturation_range=(0.65, 1.25), noise_sigma_range=(3.0, 10.0)):
        self.prob = prob
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.shadow_prob = shadow_prob
        self.gamma_range = gamma_range
        self.exposure_range = exposure_range
        self.temperature_range = temperature_range
        self.saturation_range = saturation_range
        self.noise_sigma_range = noise_sigma_range

    @staticmethod
    def _gamma(image: np.ndarray, value: float) -> np.ndarray:
        table = np.array([((i / 255.0) ** value) * 255 for i in range(256)],
                         dtype=np.uint8)
        return cv2.LUT(image, table)

    @staticmethod
    def _shadow(image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        start_top = np.random.uniform(-0.15, 0.55) * width
        end_top = start_top + np.random.uniform(0.18, 0.42) * width
        start_bottom = np.random.uniform(-0.10, 0.55) * width
        end_bottom = start_bottom + np.random.uniform(0.22, 0.55) * width
        polygon = np.array([
            [start_top, 0], [end_top, 0],
            [end_bottom, height - 1], [start_bottom, height - 1]
        ], dtype=np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        sigma = max(9.0, min(height, width) * np.random.uniform(0.015, 0.045))
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)
        strength = np.random.uniform(0.20, 0.45)
        factor = 1.0 - strength * mask.astype(np.float32) / 255.0
        return np.clip(image.astype(np.float32) * factor[..., None], 0, 255).astype(np.uint8)

    def transform(self, results: dict) -> dict:
        if np.random.random() >= self.prob:
            return results

        image = results['img']
        # BGR is used here; RGB conversion happens later in the preprocessor.
        if np.random.random() < self.shadow_prob:
            operation = 'shadow'
        else:
            operation = np.random.choice(
                ['gamma', 'exposure', 'temperature', 'saturation'])

        if operation == 'gamma':
            image = self._gamma(image, np.random.uniform(*self.gamma_range))
        elif operation == 'exposure':
            alpha = np.random.uniform(*self.exposure_range)
            beta = np.random.uniform(-12.0, 12.0)
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        elif operation == 'temperature':
            factor = np.random.uniform(*self.temperature_range)
            temp = image.astype(np.float32)
            temp[..., 0] *= factor       # blue
            temp[..., 2] *= 2.0 - factor  # red, inverse direction
            image = np.clip(temp, 0, 255).astype(np.uint8)
        elif operation == 'saturation':
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] *= np.random.uniform(*self.saturation_range)
            hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
            image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        if np.random.random() < self.blur_prob:
            if np.random.random() < 0.5:
                kernel_size = int(np.random.choice([3, 5, 7]))
                image = cv2.GaussianBlur(image, (kernel_size, kernel_size),
                                         sigmaX=np.random.uniform(0.4, 1.4))
            else:
                kernel_size = _odd_kernel(int(np.random.choice([3, 5, 7])))
                kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
                kernel[kernel_size // 2, :] = 1.0 / kernel_size
                image = cv2.filter2D(image, -1, kernel)

        if np.random.random() < self.noise_prob:
            sigma = np.random.uniform(*self.noise_sigma_range)
            noise = np.random.normal(0.0, sigma, image.shape).astype(np.float32)
            image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        results['img'] = image
        return results


@TRANSFORMS.register_module()
class RandomFieldPerspective(BaseTransform):
    """Apply a small perspective warp to image and all segmentation maps."""

    def __init__(self, prob: float = 0.10, distortion: float = 0.025,
                 pad_val: int = 0, seg_pad_val: int = 255):
        self.prob = prob
        self.distortion = distortion
        self.pad_val = pad_val
        self.seg_pad_val = seg_pad_val

    def transform(self, results: dict) -> dict:
        if np.random.random() >= self.prob:
            return results

        image = results['img']
        height, width = image.shape[:2]
        src = np.float32([
            [0, 0], [width - 1, 0],
            [0, height - 1], [width - 1, height - 1]
        ])
        max_x = self.distortion * width
        max_y = self.distortion * height
        offsets = np.column_stack((
            np.random.uniform(-max_x, max_x, 4),
            np.random.uniform(-max_y, max_y, 4))).astype(np.float32)
        dst = src + offsets
        matrix = cv2.getPerspectiveTransform(src, dst)

        results['img'] = cv2.warpPerspective(
            image, matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(self.pad_val, self.pad_val, self.pad_val))
        for key in results.get('seg_fields', []):
            results[key] = cv2.warpPerspective(
                results[key], matrix, (width, height), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=self.seg_pad_val)
        results['img_shape'] = results['img'].shape[:2]
        return results
