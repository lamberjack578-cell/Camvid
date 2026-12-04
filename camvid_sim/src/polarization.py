import numpy as np
from dataset import CLASS_NAMES

# 重点关注的 4 个类别 -> 偏振态 0~3，其余所有类（含 void）-> 4（中性）
CLASS_TO_POL = {
    "Pedestrian": 0,
    "Building": 1,
    "Car": 2,
    "Sky": 3,
}
NUM_POL_STATES = 5
POL_NAMES = ["Pedestrian (p0)", "Building (p1)", "Car (p2)", "Sky (p3)", "Neutral (p4)"]


def make_pol_map(
    label_map: np.ndarray,
    class_names=CLASS_NAMES,
    eps: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    由单张或批量语义标签生成偏振态图。
    label_map: int64, shape (H, W) 或 (B, H, W)
    eps: 偏振噪声概率（0.0 表示无噪声）
    返回: int64, 与 label_map 同 shape，取值 0~4
    """
    pol = np.full(label_map.shape, 4, dtype=np.int64)
    for idx, name in enumerate(class_names):
        if name in CLASS_TO_POL:
            pol[label_map == idx] = CLASS_TO_POL[name]

    if eps > 0.0:
        rng = rng if rng is not None else np.random.default_rng(0)
        flip = rng.random(pol.shape) < eps
        pol[flip] = rng.integers(0, NUM_POL_STATES, size=int(flip.sum()))

    return pol


if __name__ == "__main__":
    from pathlib import Path
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 5 种偏振态的可视化配色：红(行人)、蓝(建筑)、绿(汽车)、青(天空)、灰(中性)
    POL_PALETTE = np.array([
        [230, 57, 70],    # 0: Pedestrian
        [69, 123, 157],   # 1: Building
        [42, 157, 143],   # 2: Car
        [168, 218, 220],  # 3: Sky
        [90, 90, 90],     # 4: Neutral
    ], dtype=np.uint8)

    test_imgs = sorted(Path("data/camvid/test").glob("*.png"))[:3]
    test_msks = sorted(Path("data/camvid/testannot").glob("*.png"))[:3]
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    eps_list = [0.0, 0.1, 0.3]
    fig, axes = plt.subplots(3, 1 + len(eps_list), figsize=(16, 9))

    for r, (ip, mp) in enumerate(zip(test_imgs, test_msks)):
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        msk = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED).astype(np.int64)

        axes[r, 0].imshow(img)
        axes[r, 0].axis("off")
        if r == 0:
            axes[r, 0].set_title("Original")

        for c, eps in enumerate(eps_list, start=1):
            pol = make_pol_map(msk, eps=eps, rng=np.random.default_rng(42 + r))
            axes[r, c].imshow(POL_PALETTE[pol])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(f"Pol Map (eps={eps})")

    plt.tight_layout()
    save_path = out_dir / "pol_check.png"
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"已保存偏振合成检查图: {save_path}")