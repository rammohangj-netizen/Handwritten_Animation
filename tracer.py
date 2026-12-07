"""
tracer.py - Image Preprocessing, Foreground Mask Extraction, Distance Transform,
Centerline Skeletonization, and Stroke vs. Solid Fill Separation.
"""

from typing import Tuple, Optional, Dict, Any
import cv2
import numpy as np
from skimage.morphology import skeletonize


class ImageTracer:
    """Handles image loading, mask extraction, distance transform, skeletonization,
    and separation of thin strokes vs large solid fills."""

    def __init__(
        self,
        blur_kernel_size: int = 3,
        adaptive_block_size: int = 25,
        adaptive_c: float = 10.0,
        min_component_size: int = 15,
        max_stroke_width: float = 25.0,
    ):
        """
        Args:
            blur_kernel_size: Kernel size for slight initial smoothing to reduce sensor noise.
            adaptive_block_size: Block size for adaptive thresholding (must be odd).
            adaptive_c: Constant subtracted from mean/gaussian in adaptive thresholding.
            min_component_size: Minimum pixel area to keep in mask (filters dust/speckles).
            max_stroke_width: Maximum half-stroke radius in distance transform before
                              a region is classified as solid fill instead of linework.
        """
        self.blur_kernel_size = blur_kernel_size
        self.adaptive_block_size = adaptive_block_size if adaptive_block_size % 2 == 1 else adaptive_block_size + 1
        self.adaptive_c = adaptive_c
        self.min_component_size = min_component_size
        self.max_stroke_width = max_stroke_width

    def load_image(self, image_path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Loads image as BGR and optional alpha channel."""
        raw_img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if raw_img is None:
            raise FileNotFoundError(f"Failed to load image from: {image_path}")

        if len(raw_img.shape) == 2:
            bgr = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR)
            return bgr, None

        if raw_img.shape[2] == 4:
            bgr = raw_img[:, :, :3]
            alpha = raw_img[:, :, 3]
            if np.all(alpha == 255):
                return bgr, None
            return bgr, alpha

        return raw_img, None

    def extract_ink_mask(self, bgr_image: np.ndarray, alpha_channel: Optional[np.ndarray] = None) -> np.ndarray:
        """Extracts binary foreground mask (foreground = 255, background = 0)."""
        h, w = bgr_image.shape[:2]

        if alpha_channel is not None and not np.all(alpha_channel == 255):
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[alpha_channel > 30] = 255
            return self._clean_mask(mask)

        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        if self.blur_kernel_size > 1:
            blurred = cv2.GaussianBlur(gray, (self.blur_kernel_size, self.blur_kernel_size), 0)
        else:
            blurred = gray

        border_pixels = np.concatenate([
            gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
        ])
        median_border = np.median(border_pixels)
        is_light_bg = median_border > 127

        if is_light_bg:
            thresh_adapt = cv2.adaptiveThreshold(
                blurred,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                self.adaptive_block_size,
                self.adaptive_c,
            )
            _, thresh_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            thresh = cv2.bitwise_or(thresh_adapt, thresh_otsu)
        else:
            thresh_adapt = cv2.adaptiveThreshold(
                blurred,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                self.adaptive_block_size,
                self.adaptive_c,
            )
            _, thresh_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = cv2.bitwise_or(thresh_adapt, thresh_otsu)

        return self._clean_mask(thresh)

    def _clean_mask(self, mask: np.ndarray) -> np.ndarray:
        """Removes speckle noise smaller than min_component_size."""
        if self.min_component_size <= 0:
            return mask

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)

        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area >= self.min_component_size:
                cleaned[labels == label] = 255

        return cleaned

    def compute_distance_transform(self, binary_mask: np.ndarray) -> np.ndarray:
        """Computes Euclidean distance transform on binary mask."""
        return cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)

    def separate_stroke_and_fill(
        self,
        binary_mask: np.ndarray,
        dist_transform: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Separates the foreground mask into:
          - stroke_mask: Outlines, linework, and boundaries to be traced by virtual pen
          - fill_mask: Interior regions of large solid fills (half-width > max_stroke_width)
        """
        has_large_fills = np.any(dist_transform > self.max_stroke_width)
        if not has_large_fills:
            return binary_mask.copy(), np.zeros_like(binary_mask)

        # Identify solid fill cores where distance exceeds threshold
        erosion_radius = int(round(self.max_stroke_width * 0.8))
        kernel_dim = max(3, erosion_radius * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_dim, kernel_dim))

        # Erode mask so that the outer perimeter (boundary) remains in stroke_mask
        fill_candidate = cv2.erode(binary_mask, kernel)

        # Keep only connected components in fill_candidate that actually reached max_stroke_width
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fill_candidate, connectivity=8)
        fill_mask = np.zeros_like(binary_mask)

        for label in range(1, num_labels):
            comp_pixels = (labels == label)
            if np.any(dist_transform[comp_pixels] > self.max_stroke_width):
                fill_mask[comp_pixels] = 255

        # Smooth edges of fill_mask
        if np.any(fill_mask > 0):
            fill_mask = cv2.morphologyEx(fill_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        # Stroke mask is whatever is not in fill_mask
        stroke_mask = binary_mask.copy()
        stroke_mask[fill_mask > 0] = 0

        # Clean any microscopic disconnected artifacts from stroke_mask
        stroke_mask = self._clean_mask(stroke_mask)

        return stroke_mask, fill_mask

    def compute_skeleton(self, binary_mask: np.ndarray) -> np.ndarray:
        """Reduces binary mask down to 1-pixel-wide centerline skeleton."""
        bool_mask = binary_mask > 0
        skeleton_bool = skeletonize(bool_mask)
        return (skeleton_bool * 255).astype(np.uint8)

    def process(self, image_path: str) -> Dict[str, Any]:
        """
        Executes full preprocessing pipeline.
        Returns:
            - bgr: original BGR image
            - alpha: original alpha channel (or None)
            - mask: full binary ink mask
            - stroke_mask: linework and shape outlines
            - fill_mask: solid interior regions (revealed in fill phase)
            - dist_transform: float32 distance transform map
            - skeleton: 1-pixel skeleton computed on stroke_mask
            - height, width: image dimensions
        """
        bgr, alpha = self.load_image(image_path)
        h, w = bgr.shape[:2]

        full_mask = self.extract_ink_mask(bgr, alpha)
        dist_transform = self.compute_distance_transform(full_mask)

        stroke_mask, fill_mask = self.separate_stroke_and_fill(full_mask, dist_transform)
        skeleton = self.compute_skeleton(stroke_mask)

        return {
            "bgr": bgr,
            "alpha": alpha,
            "mask": full_mask,
            "stroke_mask": stroke_mask,
            "fill_mask": fill_mask,
            "dist_transform": dist_transform,
            "skeleton": skeleton,
            "height": h,
            "width": w,
        }
