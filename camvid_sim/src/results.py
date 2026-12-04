from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import PALETTE, normalize
from exposure import overexpose
from polarization import make_pol_map
from device_model import process_image
from evaluate import load_e0_model

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path("results/figures/proposal")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_fig1_and_fig2():
    e2 = pd.read_csv("results/E2/metrics/E2_soft_g8_rgb.csv")
    e4 = pd.read_csv("results/E4/metrics/E4_soft_g8_rgb.csv")
    e3 = pd.read_csv("results/E3/metrics/E3_soft_g8.csv")

    e0_miou = 0.6687
    e1_miou = 0.5101
    clahe_miou = float(e3.loc[e3["method"] == "CLAHE", "mIoU"].values[0])
    gamma_miou = float(e3.loc[e3["method"] == "Gamma_3.0", "mIoU"].values[0])

    # ---------- 图 1: mIoU 随适应时间 t 变化 ----------
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=200)
    ax.plot(e2["t"], e2["mIoU"], "o-", color="#D62828", linewidth=2.4, markersize=6, label="E2: 偏振自适应器件模型")
    ax.plot(e4["t"], e4["mIoU"], "s--", color="#457B9D", linewidth=2.0, markersize=5, label="E4: 无偏振消融对照")

    ax.axhline(e0_miou, color="#2A9D8F", linestyle=":", linewidth=1.8, label=f"E0: 原图上限 ({e0_miou:.4f})")
    ax.axhline(e1_miou, color="#6C757D", linestyle="-.", linewidth=1.8, label=f"E1: 过曝下限 ({e1_miou:.4f})")
    ax.axhline(gamma_miou, color="#E9C46A", linestyle="--", linewidth=1.5, label=f"E3: Gamma 3.0 ({gamma_miou:.4f})")
    ax.axhline(clahe_miou, color="#F4A261", linestyle="--", linewidth=1.5, label=f"E3: CLAHE ({clahe_miou:.4f})")

    ax.set_xlabel("适应时间 t (s)", fontsize=12)
    ax.set_ylabel("测试集 mIoU", fontsize=12)
    ax.set_title("过曝场景下语义分割 mIoU 随器件适应时间的恢复曲线 (soft, gain=8)", fontsize=12)
    ax.set_ylim(0.30, 0.72)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    p1 = OUT_DIR / "fig1_miou_vs_t.png"
    plt.savefig(p1, dpi=200)
    plt.close(fig)
    print(f"已保存: {p1}")

    # ---------- 图 2: 四类目标依次浮现 ----------
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=200)
    targets = [
        ("IoU_Pedestrian", "行人 Pedestrian (τ=0.4s)", "#E63946", "o"),
        ("IoU_Building",   "建筑 Building (τ=1.2s)",   "#457B9D", "s"),
        ("IoU_Car",        "汽车 Car (τ=2.5s)",        "#2A9D8F", "^"),
        ("IoU_Sky",        "天空 Sky (τ=5.0s)",        "#F4A261", "D"),
    ]
    for col, label, color, marker in targets:
        ax.plot(e2["t"], e2[col], marker=marker, color=color, linewidth=2.2, markersize=6, label=label)
        idx_max = e2[col].idxmax()
        t_peak, v_peak = e2.loc[idx_max, "t"], e2.loc[idx_max, col]
        ax.annotate(f"{v_peak:.3f}@{t_peak:g}s", xy=(t_peak, v_peak),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=color)

    ax.set_xlabel("适应时间 t (s)", fontsize=12)
    ax.set_ylabel("各类别 IoU", fontsize=12)
    ax.set_title("不同偏振态目标随适应时间依次显现的 IoU 演化曲线", fontsize=12)
    ax.set_ylim(0.28, 0.92)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    p2 = OUT_DIR / "fig2_class_emergence.png"
    plt.savefig(p2, dpi=200)
    plt.close(fig)
    print(f"已保存: {p2}")


@torch.no_grad()
def plot_fig3_visual(sample_idx: int = 0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_e0_model("results/E0/weights/best_model.pth", device)

    img_path = sorted(Path("data/camvid/test").glob("*.png"))[sample_idx]
    msk_path = sorted(Path("data/camvid/testannot").glob("*.png"))[sample_idx]

    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    msk = cv2.imread(str(msk_path), cv2.IMREAD_UNCHANGED).astype(np.int64)
    over = overexpose(img, gain=8.0, mode="soft")
    pol = make_pol_map(msk, eps=0.0)

    stages = [
        ("Original (E0)", img),
        ("Overexp (E1)", over),
        ("Device t=0.4s", process_image(over, pol, t=0.4, keep_color=True)),
        ("Device t=1.0s", process_image(over, pol, t=1.0, keep_color=True)),
        ("Device t=5.0s", process_image(over, pol, t=5.0, keep_color=True)),
    ]

    def _predict(rgb_hwc):
        h, w = rgb_hwc.shape[:2]
        ph = (32 - h % 32) % 32
        pad = np.pad(rgb_hwc, ((0, ph), (0, 0), (0, 0)), constant_values=0.0)
        x = torch.from_numpy(pad).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(normalize(x)).float().argmax(1)[0, :h, :w].cpu().numpy()
        return PALETTE[pred]

    fig, axes = plt.subplots(2, len(stages), figsize=(18, 5.8), dpi=180)
    for c, (title, vis) in enumerate(stages):
        axes[0, c].imshow(vis)
        axes[0, c].set_title(title, fontsize=11)
        axes[0, c].axis("off")

        axes[1, c].imshow(_predict(vis))
        axes[1, c].axis("off")
        if c == 0:
            axes[1, c].set_ylabel("分割预测", fontsize=11)

    plt.tight_layout()
    p3 = OUT_DIR / "fig3_visual_emergence.png"
    plt.savefig(p3, dpi=180)
    plt.close(fig)
    print(f"已保存: {p3}")


if __name__ == "__main__":
    plot_fig1_and_fig2()
    plot_fig3_visual(sample_idx=0)