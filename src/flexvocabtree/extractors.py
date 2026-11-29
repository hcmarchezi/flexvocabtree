import math
from typing import Any, List, Optional, Set, Tuple

import cv2
import numpy as np


class MserSift:
    """
    Feature extraction as in Nister & Stewenius (CVPR 2006), section 6.

    1. Maximally Stable Extremal Regions are detected.
    2. Each region's second-moment ellipse is warped to a circular patch (affine
       normalisation).
    3. The patch is rotated to a canonical direction: the peak of its gradient
       orientation histogram.
    4. A 128-d SIFT descriptor is computed on the normalised patch.

    The paper does not state the ellipse scale or patch size; the defaults below follow
    common practice (patch covering 3 standard deviations of the region).

    Exposes OpenCV's ``detectAndCompute`` so it can be used wherever a cv2.Feature2D is.

    Parameters
    ----------
    max_features : int
        Keep at most this many regions per image, largest first.
    patch_size : int
        Side, in pixels, of the normalised square patch.
    ellipse_scale : float
        Number of standard deviations of the region mapped to the patch radius.
    """

    def __init__(self, max_features: int = 500, patch_size: int = 41, ellipse_scale: float = 3.0) -> None:
        self._mser = cv2.MSER_create()
        self._sift = cv2.SIFT_create()
        self._max_features = max_features
        self._patch_size = patch_size
        self._ellipse_scale = ellipse_scale
        center = (patch_size - 1) / 2.0
        yy, xx = np.mgrid[0:patch_size, 0:patch_size]
        sigma = patch_size / 3.0
        self._orientation_window = np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * sigma ** 2))

    def _normalised_patch(self, image: np.ndarray, points: np.ndarray
                          ) -> Optional[Tuple[np.ndarray, Tuple[float, float], float]]:
        pts = points.astype(np.float64)
        mean = pts.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(pts.T))
        if eigenvalues.min() <= 1e-6:
            return None
        radius = (self._patch_size - 1) / 2.0
        # patch (u) -> image (x):  x = mean + M (u - c), mapping the circle of radius `radius`
        # onto the ellipse of `ellipse_scale` standard deviations
        shape = eigenvectors @ np.diag(np.sqrt(eigenvalues))
        mapping = (self._ellipse_scale / radius) * shape
        offset = mean - mapping @ np.array([radius, radius])
        affine = np.hstack([mapping, offset[:, None]]).astype(np.float32)
        patch = cv2.warpAffine(image, affine, (self._patch_size, self._patch_size),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        size = 2.0 * self._ellipse_scale * math.sqrt(eigenvalues.max())
        return patch, (float(mean[0]), float(mean[1])), size

    def _dominant_orientation(self, patch: np.ndarray) -> float:
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1)
        magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        histogram, _ = np.histogram(angle, bins=36, range=(0, 360),
                                    weights=magnitude * self._orientation_window)
        peak = (int(np.argmax(histogram)) + 0.5) * 10.0
        # OpenCV SIFT stores angles as 360 - theta (image y axis points down)
        return (360.0 - peak) % 360.0

    def detectAndCompute(self, image: np.ndarray, mask: Any) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
        regions, _ = self._mser.detectRegions(image)
        regions = sorted(regions, key=len, reverse=True)

        keypoints: List[cv2.KeyPoint] = []
        descriptors: List[np.ndarray] = []
        seen: Set[Tuple[int, int, int]] = set()
        center = (self._patch_size - 1) / 2.0
        for points in regions:
            if len(keypoints) >= self._max_features:
                break
            if len(points) < 10:
                continue
            # nested MSERs are often near-identical; keep one per (centre, size)
            key = (int(points[:, 0].mean() / 2), int(points[:, 1].mean() / 2), int(math.log2(len(points)) * 4))
            if key in seen:
                continue
            seen.add(key)

            normalised = self._normalised_patch(image, points)
            if normalised is None:
                continue
            patch, position, size = normalised
            angle = self._dominant_orientation(patch)
            patch_keypoint = cv2.KeyPoint(center, center, self._patch_size / 6.0, angle)
            _, descriptor = self._sift.compute(patch, [patch_keypoint])
            if descriptor is None or len(descriptor) == 0:
                continue
            descriptors.append(descriptor[0])
            keypoints.append(cv2.KeyPoint(position[0], position[1], size, angle))

        if not descriptors:
            return keypoints, None
        return keypoints, np.array(descriptors, dtype=np.float32)
