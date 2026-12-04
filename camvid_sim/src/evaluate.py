import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

from dataset import CamVidDataset, normalize, NUM_CLASSES, CLASS_NAMES
from metrics import confusion_matrix, iou_from_cm
from exposure import overexpose
from polarization import make_pol_map
from device_model import process_image
from baselines import gamma_correction, hist_eq_luma, clahe_luma


def load_e0_model(weights_path: str, device: torch.device):
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
    ).to(device)
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def eval_pipeline(model, loader, device, transform_fn):
    """transform_fn(x_np, y_np) -> x_proc_np。注意：y_np 仅允许在合成偏振图时使用，不进入网络推理。"""
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    for x, y in loader:
        x_proc = transform_fn(x.numpy(), y.numpy())
        x_t = torch.from_numpy(x_proc).to(device, non_blocking=True)
        y_t = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(normalize(x_t))
        cm += confusion_matrix(logits.float().argmax(1), y_t)
    iou = iou_from_cm(cm)
    return {
        "miou": torch.nanmean(iou).item(),
        "acc": (cm.diag().sum() / cm.sum()).item(),
        "iou": iou.cpu().numpy(),
    }


def _save_csv(path: Path, header: list[str], rows: list[list]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"已保存: {path}\n")


def run_e2_e4(model, loader, device, mode: str, gain: float, keep_color: bool, is_ablation: bool = False):
    exp_name = "E4" if is_ablation else "E2"
    t_list = [0.0, 0.2, 0.4, 1.0, 2.0, 5.0, 10.0]
    header = ["exp", "mode", "gain", "keep_color", "t", "mIoU", "pixel_acc"] + [f"IoU_{n}" for n in CLASS_NAMES]
    rows = []

    title = "E4 无偏振消融 (全图统一中性偏振)" if is_ablation else "E2 器件响应模型 (含偏振差异)"
    print(f"=== {title} | {mode} gain={gain} keep_color={keep_color} ===")
    print(f"{'t (s)':>6} | {'mIoU':>7} {'Acc':>7} | {'Ped':>6} {'Bldg':>6} {'Car':>6} {'Sky':>6}")
    print("-" * 55)

    for t in t_list:
        def _tf(x_np, y_np, t_val=t):
            over = overexpose(x_np, gain=gain, mode=mode)
            if is_ablation:
                pol = np.full(y_np.shape, 4, dtype=np.int64)
            else:
                pol = make_pol_map(y_np, eps=0.0)
            return process_image(over, pol, t=t_val, keep_color=keep_color)

        res = eval_pipeline(model, loader, device, _tf)
        iou = res["iou"]
        print(f"{t:>6.1f} | {res['miou']:>7.4f} {res['acc']:>7.4f} | {iou[9]:>6.4f} {iou[1]:>6.4f} {iou[8]:>6.4f} {iou[0]:>6.4f}")
        rows.append([exp_name, mode, gain, keep_color, t, f"{res['miou']:.4f}", f"{res['acc']:.4f}"] + [f"{v:.4f}" for v in iou])

    suffix = f"{mode}_g{int(gain)}_{'rgb' if keep_color else 'gray'}"
    _save_csv(Path(f"results/{exp_name}/metrics/{exp_name}_{suffix}.csv"), header, rows)


def run_e3(model, loader, device, mode: str, gain: float):
    header = ["exp", "mode", "gain", "method", "mIoU", "pixel_acc"] + [f"IoU_{n}" for n in CLASS_NAMES]
    rows = []
    methods = [
        ("Gamma_2.2", lambda arr: gamma_correction(arr, gamma=2.2)),
        ("Gamma_3.0", lambda arr: gamma_correction(arr, gamma=3.0)),
        ("HistEq", hist_eq_luma),
        ("CLAHE", clahe_luma),
    ]

    print(f"=== E3 传统增强对照 | {mode} gain={gain} ===")
    print(f"{'method':<10} | {'mIoU':>7} {'Acc':>7} | {'Ped':>6} {'Bldg':>6} {'Car':>6} {'Sky':>6}")
    print("-" * 58)

    for name, fn in methods:
        res = eval_pipeline(model, loader, device, lambda x_np, y_np, f=fn: f(overexpose(x_np, gain=gain, mode=mode)))
        iou = res["iou"]
        print(f"{name:<10} | {res['miou']:>7.4f} {res['acc']:>7.4f} | {iou[9]:>6.4f} {iou[1]:>6.4f} {iou[8]:>6.4f} {iou[0]:>6.4f}")
        rows.append(["E3", mode, gain, name, f"{res['miou']:.4f}", f"{res['acc']:.4f}"] + [f"{v:.4f}" for v in iou])

    _save_csv(Path(f"results/E3/metrics/E3_{mode}_g{int(gain)}.csv"), header, rows)


def run_e5(model, loader, device, mode: str, gain: float, t_fixed: float, keep_color: bool):
    eps_list = [0.0, 0.05, 0.1, 0.2, 0.3]
    seeds = [42, 43, 44]
    header = ["exp", "mode", "gain", "t", "eps", "seed", "mIoU", "pixel_acc"] + [f"IoU_{n}" for n in CLASS_NAMES]
    rows = []

    print(f"=== E5 偏振噪声鲁棒性 | {mode} gain={gain} t={t_fixed}s keep_color={keep_color} ===")
    print(f"{'eps':>5} | {'mIoU_mean':>9} {'mIoU_std':>8} | {'Ped':>6} {'Bldg':>6} {'Car':>6} {'Sky':>6}")
    print("-" * 62)

    for eps in eps_list:
        mious, ious = [], []
        for s in seeds:
            rng = np.random.default_rng(s)
            def _tf(x_np, y_np, e=eps, r=rng):
                over = overexpose(x_np, gain=gain, mode=mode)
                pol = make_pol_map(y_np, eps=e, rng=r)
                return process_image(over, pol, t=t_fixed, keep_color=keep_color)

            res = eval_pipeline(model, loader, device, _tf)
            mious.append(res["miou"])
            ious.append(res["iou"])
            rows.append(["E5", mode, gain, t_fixed, eps, s, f"{res['miou']:.4f}", f"{res['acc']:.4f}"] + [f"{v:.4f}" for v in res["iou"]])

        mean_iou = np.mean(ious, axis=0)
        print(f"{eps:>5.2f} | {np.mean(mious):>9.4f} {np.std(mious):>8.4f} | {mean_iou[9]:>6.4f} {mean_iou[1]:>6.4f} {mean_iou[8]:>6.4f} {mean_iou[0]:>6.4f}")

    suffix = f"{mode}_g{int(gain)}_t{t_fixed}_{'rgb' if keep_color else 'gray'}"
    _save_csv(Path(f"results/E5/metrics/E5_{suffix}.csv"), header, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=["E2", "E3", "E4", "E5", "all"])
    ap.add_argument("--weights", default="results/E0/weights/best_model.pth")
    ap.add_argument("--data-root", default="data/camvid")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--mode", default="soft", choices=["soft", "hard"])
    ap.add_argument("--gain", type=float, default=8.0)
    ap.add_argument("--t-e5", type=float, default=2.0, help="E5 噪声测试固定的适应时间 t")
    ap.add_argument("--keep-color", action="store_true", help="是否保留 RGB 色彩（默认灰度 3 通道）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_e0_model(args.weights, device)
    test_set = CamVidDataset(args.data_root, "test")
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    if args.exp in ("E2", "all"):
        run_e2_e4(model, test_loader, device, args.mode, args.gain, args.keep_color, is_ablation=False)
    if args.exp in ("E3", "all"):
        run_e3(model, test_loader, device, args.mode, args.gain)
    if args.exp in ("E4", "all"):
        run_e2_e4(model, test_loader, device, args.mode, args.gain, args.keep_color, is_ablation=True)
    if args.exp in ("E5", "all"):
        run_e5(model, test_loader, device, args.mode, args.gain, args.t_e5, args.keep_color)


if __name__ == "__main__":
    main()