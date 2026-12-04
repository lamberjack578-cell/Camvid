# CamVid Polarization-Adaptive Vision Simulation

面向复杂光照环境的仿生偏振自适应视觉传感仿真工程（基于 CamVid 道路语义分割数据集与 PyTorch U-Net）。

在缺少大规模实测器件阵列数据的前提下，本仓库通过简化光热释电/偏振自适应响应模型，在冻结分割网络的条件下验证：**过曝导致识别退化 → 经过偏振相关的器件时间衰减模型 → 目标随适应时间逐步显现、分割 mIoU 回升** 的可行性，并与传统图像增强方法及无偏振消融组进行对照。

---

## 核心实验结果（Test Set, 233 images）

基线模型为在原始 CamVid（11 类，367/101/233 官方划分）上训练 50 epoch 的 U-Net (ResNet34)，后续 E1–E5 均**冻结该权重**直接评估。

| 实验组 | 条件设定 | Test mIoU | Pedestrian | Building | Car | Sky |
|---|---|---:|---:|---:|---:|---:|
| **E0 原图上限** | 原始 CamVid 测试集 | **0.6687** | 0.5788 | 0.8220 | 0.8216 | 0.9220 |
| **E1 过曝下限** | `soft`, gain=8.0 | 0.5101 | 0.4801 | 0.7592 | 0.7465 | 0.5968 |
| **E2 器件模型 (RGB)** | `soft`, gain=8.0 (峰值 t=5s)* | **0.5979** | **0.6709*** | **0.7886*** | **0.7941*** | **0.8519** |
| **E4 无偏振消融 (RGB)** | `soft`, gain=8.0 (峰值 t=5s) | 0.5599 | 0.5366 | 0.7123 | 0.7896 | 0.6740 |
| **E3 传统增强** | CLAHE / Gamma 3.0 | 0.5593 / 0.5952 | 0.5141 / 0.5543 | 0.7784 / 0.7917 | 0.7553 / 0.7829 | 0.7370 / 0.7786 |
| **E1 硬截断下限** | `hard`, gain=4.0 | 0.4052 | 0.4562 | 0.6779 | 0.7280 | 0.3581 |
| **E2 器件模型 (Gray)** | `hard`, gain=4.0 (峰值 t=2s)* | **0.4102** | **0.5135*** | **0.7283** | **0.7154*** | **0.4101*** |
| **E4 无偏振消融 (Gray)** | `hard`, gain=4.0 (峰值 t=2s) | 0.3841 | 0.4387 | 0.6104 | 0.6789 | 0.3224 |
| **E3 传统增强 (硬截断)** | HistEq / CLAHE | 0.3795 / 0.4056 | 0.4546 / 0.4726 | 0.5934 / 0.6720 | 0.6717 / 0.7132 | 0.3518 / 0.3629 |

> \* 分类别数值为该类在对应适应时刻达到的峰值 IoU（行人、建筑在 t=1.0 s 达峰，汽车在 t=2.0 s 达峰，天空在 t=5.0 s 达峰）。

### 1. mIoU 随适应时间恢复曲线与对照组比较
![mIoU recovery curve](camvid_sim/results/figures/proposal/fig1_miou_vs_t.png)

### 2. 四类重点目标随适应时间依次显现
![Class emergence](camvid_sim/results/figures/proposal/fig2_class_emergence.png)

### 3. 典型街景动态适应与分割预测对比
![Visual emergence](camvid_sim/results/figures/proposal/fig3_visual_emergence.png)

---

## 目录结构

```text
camvid_sim/
├── configs/default.yaml       # 训练与实验配置
├── src/
│   ├── dataset.py             # CamVid 数据读取、配对断言与归一化
│   ├── metrics.py             # 混淆矩阵与各类 IoU 计算
│   ├── train_seg.py           # E0 基准训练与独立评估（支持断点恢复）
│   ├── exposure.py            # E1 软饱和 / 硬截断过曝模拟
│   ├── polarization.py        # 偏振通道合成与噪声扰动（仅用于生成输入）
│   ├── device_model.py        # 器件动态衰减响应模型与读出窗口
│   ├── baselines.py           # E3 传统图像增强对照（Gamma / HistEq / CLAHE）
│   ├── evaluate.py            # E1–E5 批量评估入口
│   └── plot_results.py        # 核心结果图生成
└── results/
    ├── E0/ ~ E5/              # 各阶段指标 CSV（权重 .pth 与原始数据集已忽略）
    └── figures/               # 过程检查图与汇总结果图
```

---

## 快速运行

```bash
cd camvid_sim

# 1. 训练 E0 基线（需先将 SegNet-CamVid 放入 data/camvid/）
python src/train_seg.py --config configs/default.yaml

# 2. 运行 E2–E5 批量仿真评估（示例：soft gain=8, 保留色彩）
python src/evaluate.py --exp all --mode soft --gain 8.0 --keep-color

# 3. 生成汇总结果图
python src/plot_results.py
```

---

## 说明与边界

- 当前器件弛豫时间窗口（0.2–5 s）与稳态比例参考 γ-InSe 光热释电明适应文献趋势设定，偏振通道由语义标签合成（推理阶段不接触标签），仅作立项前概念验证。
- 后续将替换为实测双端器件波形拟合参数，并针对像素级偏振噪声（E5）开展微调与鲁棒性优化。
