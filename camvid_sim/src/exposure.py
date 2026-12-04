import numpy as np


def overexpose(img: np.ndarray, gain: float, mode: str = "soft", quantize_8bit: bool = False) -> np.ndarray:
    """
    过曝模拟。
    img: float32, 范围 [0, 1], shape (H, W, 3) 或 (B, 3, H, W)
    gain: 曝光增益（如 2.0, 4.0, 8.0）
    mode: "soft" (1 - exp(-x), 保留高光细微梯度) 或 "hard" (clip(x, 0, 1), 高光完全截断)
    quantize_8bit: 是否模拟 8-bit 传感器量化
    """
    x = img * float(gain)
    if mode == "hard":
        out = np.clip(x, 0.0, 1.0)
    elif mode == "soft":
        out = 1.0 - np.exp(-x)
    else:
        raise ValueError(f"未知过曝模式: {mode}")

    if quantize_8bit:
        out = np.round(out * 255.0) / 255.0
    return out.astype(np.float32)


if __name__ == "__main__":
    from pathlib import Path
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 抽 3 张测试集图像，对比原图与 gain=2/4/8 在 soft 和 hard 下的效果
    test_imgs = sorted(Path("data/camvid/test").glob("*.png"))[:3]
    out_dir = Path("results/E1/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    for mode in ["soft", "hard"]:
        fig, axes = plt.subplots(3, 4, figsize=(16, 9))
        gains = [1.0, 2.0, 4.0, 8.0]
        for r, p in enumerate(test_imgs):
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            for c, g in enumerate(gains):
                vis = img if g == 1.0 else overexpose(img, gain=g, mode=mode)
                axes[r, c].imshow(vis)
                axes[r, c].axis("off")
                if r == 0:
                    axes[r, c].set_title("Original" if g == 1.0 else f"{mode} gain={g}")
        plt.tight_layout()
        save_path = out_dir / f"overexpose_check_{mode}.png"
        plt.savefig(save_path, dpi=120)
        plt.close(fig)
        print(f"已保存: {save_path}")