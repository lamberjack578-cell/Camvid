import cv2
import numpy as np


def _apply_per_image(arr: np.ndarray, fn) -> np.ndarray:
    """支持 (H, W, 3) 或 (B, 3, H, W) 的 float32 [0, 1] 输入。"""
    if arr.ndim == 4:
        out = np.empty_like(arr, dtype=np.float32)
        for i in range(arr.shape[0]):
            hwc = np.transpose(arr[i], (1, 2, 0))
            out[i] = np.transpose(fn(hwc), (2, 0, 1))
        return out
    return fn(arr).astype(np.float32)


def gamma_correction(arr: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """gamma > 1 用于压暗过曝图像。"""
    return np.power(np.clip(arr, 0.0, 1.0), gamma).astype(np.float32)


def hist_eq_luma(arr: np.ndarray) -> np.ndarray:
    """在 YCrCb 亮度通道上做全局直方图均衡。"""
    def _fn(hwc):
        u8 = np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8)
        ycrcb = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0
    return _apply_per_image(arr, _fn)


def clahe_luma(arr: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """在 YCrCb 亮度通道上做 CLAHE 局部自适应直方图均衡。"""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    def _fn(hwc):
        u8 = np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8)
        ycrcb = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0
    return _apply_per_image(arr, _fn)