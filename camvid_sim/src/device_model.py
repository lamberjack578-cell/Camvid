import numpy as np

# 占位参数：时间尺度对标 InfoMat 2026 Fig. 3E (0.2s ~ 5s 明适应窗口)，
# 稳态比例参考 Fig. 2C (I_steady / I_peak ≈ 0.45~0.50)，偏振差异待替换为实测拟合值。
# 偏振态顺序: 0=Pedestrian, 1=Building, 2=Car, 3=Sky, 4=Neutral
DEFAULT_TAU = np.array([0.4, 1.2, 2.5, 5.0, 1.8], dtype=np.float32)   # 单位: s
DEFAULT_ISS = np.array([0.35, 0.45, 0.40, 0.55, 0.48], dtype=np.float32)


def device_response(
    L: np.ndarray,
    pol: np.ndarray,
    t: float,
    tau: np.ndarray = DEFAULT_TAU,
    i_ss: np.ndarray = DEFAULT_ISS,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    简化光热释电/偏振自适应响应模型：
    I(t) = I_ss[p] * I0 + (I0 - I_ss[p] * I0) * exp(-t / tau[p])
    说明：稳态电流与入射光强成比例（I_steady = i_ss[p] * I0），
    保证稳态下仍保留局部纹理对比度，而非全部压成单一常数。
    """
    I0 = np.power(np.clip(L, 0.0, 1.0), gamma).astype(np.float32)
    tau_map = np.asarray(tau, dtype=np.float32)[pol]
    iss_map = np.asarray(i_ss, dtype=np.float32)[pol] * I0
    return iss_map + (I0 - iss_map) * np.exp(-float(t) / tau_map)


def readout(I: np.ndarray, lo: float = 0.15, hi: float = 0.85) -> np.ndarray:
    """阈值读出窗口，将光电流线性映射到 [0, 1] 图像强度。"""
    return np.clip((I - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def process_image(
    L_rgb: np.ndarray,
    pol: np.ndarray,
    t: float,
    tau: np.ndarray = DEFAULT_TAU,
    i_ss: np.ndarray = DEFAULT_ISS,
    gamma: float = 1.0,
    lo: float = 0.15,
    hi: float = 0.85,
    keep_color: bool = False,
) -> np.ndarray:
    """
    L_rgb: float32 in [0, 1], shape (H, W, 3) 或 (B, 3, H, W)
    pol:   int64, shape (H, W) 或 (B, H, W)
    keep_color:
      - False（默认，贴合物理）：先取亮度再复制为 3 通道灰度图
      - True（对照选项）：按逐像素衰减系数缩放 RGB 通道，保留色彩
    """
    is_batch_chw = (L_rgb.ndim == 4)
    if is_batch_chw:
        # (B, 3, H, W) -> (B, H, W)
        L = L_rgb.mean(axis=1)
        I_t = device_response(L, pol, t, tau=tau, i_ss=i_ss, gamma=gamma)
        out = readout(I_t, lo=lo, hi=hi)
        if keep_color:
            scale = out / np.maximum(L, 1e-6)
            return np.clip(L_rgb * scale[:, None, :, :], 0.0, 1.0).astype(np.float32)
        return np.repeat(out[:, None, :, :], 3, axis=1)
    else:
        # (H, W, 3) -> (H, W)
        L = L_rgb.mean(axis=2)
        I_t = device_response(L, pol, t, tau=tau, i_ss=i_ss, gamma=gamma)
        out = readout(I_t, lo=lo, hi=hi)
        if keep_color:
            scale = out / np.maximum(L, 1e-6)
            return np.clip(L_rgb * scale[:, :, None], 0.0, 1.0).astype(np.float32)
        return np.stack([out] * 3, axis=2)


if __name__ == "__main__":
    from pathlib import Path
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from exposure import overexpose
    from polarization import make_pol_map

    # 取 2 张测试图，在 soft gain=8.0 下观察 t 随时间演化的“目标逐步浮现”过程
    test_imgs = sorted(Path("data/camvid/test").glob("*.png"))[:2]
    test_msks = sorted(Path("data/camvid/testannot").glob("*.png"))[:2]
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_list = [0.0, 0.2, 0.4, 1.0, 2.0, 5.0]
    fig, axes = plt.subplots(2, 2 + len(t_list), figsize=(22, 5.5))

    for r, (ip, mp) in enumerate(zip(test_imgs, test_msks)):
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        msk = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED).astype(np.int64)
        over = overexpose(img, gain=8.0, mode="soft")
        pol = make_pol_map(msk, eps=0.0)

        axes[r, 0].imshow(img); axes[r, 0].axis("off")
        axes[r, 1].imshow(over); axes[r, 1].axis("off")
        if r == 0:
            axes[r, 0].set_title("Original")
            axes[r, 1].set_title("Overexp (soft g=8)")

        for c, t in enumerate(t_list, start=2):
            vis = process_image(over, pol, t=t, keep_color=False)
            axes[r, c].imshow(vis)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(f"t = {t} s")

    plt.tight_layout()
    save_path = out_dir / "device_adaptation_check.png"
    plt.savefig(save_path, dpi=130)
    plt.close(fig)
    print(f"已保存器件动态适应检查图: {save_path}")