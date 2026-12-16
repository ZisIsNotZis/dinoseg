[English](README.md) | 简体中文

<p align="center">
  <img src="assets/logo.svg" alt="dinoseg — 点击标注分割" width="480">
</p>

# dinoseg

在少数图上点击前景和背景，用冻结的 DINOv3 图块特征把标注传播到整批图像。适合探索工业质检中的重复外观。已验证公开图像，工业精度尚未测量。

[离线看板](dashboard.html) · [验证与限制](docs/project-status.md)

## 快速开始

使用 Python 3.12、可写的图像副本和 [Meta 官方授权](https://github.com/facebookresearch/dinov3)的 ViT-S/16 LVD-1689M 权重。把权重放到下方路径。已有环境或源码可跳过对应创建步骤。窗口需要图形桌面。

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch torchvision opencv-python numpy
git clone https://github.com/facebookresearch/dinov3.git dinov3
export DINO_HUB="$PWD/dinov3"
export DINO_WEIGHTS="$PWD/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
python dinoseg3.py a.jpg b.jpg
```

默认用 CUDA 提取特征，未检测到 CUDA 时使用 CPU。可设置 `DINO_DEVICE=cpu`。按 v 对照线性结果，尤其在最近邻漏掉大片目标时。权重完整校验值和公开照片复核命令见[验证记录](docs/project-status.md)。

## 标注与复核

左键点目标，右键点背景，中键删除。重复点击同一图块会改写类别。先各点几处，再翻到未标图检查误分，补点后重新查看。白边圆点表示人工标注。退出时无需另存。

| 按键 | 用途 |
|---|---|
| 1–4、[、] | 直接选择前四类（取模）或逐类切换 |
| v | 最近邻 → 线性 → 仅原图和标记 |
| f | 按线性分类器平均最大概率从低到高排列，优先复核不确定图 |
| w / s、a / d | 减少或增加行、列 |
| q / e、Tab / r | 后退或前进一屏、两屏 |
| Esc | 退出 |

## 无头导出

传入所有参考图和待预测图。至少需要一个已有标注。两种模式共用窗口预测器。

```bash
python dinoseg3.py --export masks --predictor knn a.jpg b.jpg
python dinoseg3.py --export probes --predictor linear a.jpg b.jpg
```

输出如 `masks/b.jpg.mask.png`，是原图尺寸的单通道 uint8 类别图。界面第 1 类存为 0，背景存为 `CLS`（默认 1），普通看图软件中几乎全黑。文件同名或已存在会拒绝写入。中断后保留已写文件，重跑请选择新目录。

## 数据约定

- `CLS=1..254`。图块行列 `EMBH`、`EMBW` 默认各 40，每块 16×16。窗口行列 `CVSH`、`CVSW` 默认各 1。
- `<图>.99,3B` 存 99 个 uint8 三元组 (行, 列, 类别)。旧版全零为空位，左上角第 1 类用 (0,0,255) 表示。旧程序无法读取此扩展。保持类别数、网格、图像内容不变，新标注附带 `.99,3B.json`，记录图像 SHA256、类别数和网格。重开不匹配时请恢复原配置和图片，或将两个标注文件一起归档后重新标注。旧标签缺少元数据，首次修改前请自行核对配置，修改后会记录当前设置。单进程编辑。
- `<图>.rgb-v2-权重摘要-图像摘要.40,40,384e` 存储 32 字节校验值和可删除的 float16 特征，损坏后自动重建。旧版 BGR 缓存不再使用。输入变化后重启程序。

运行 `python -m unittest -v` 验证合成样例。历史脚本仅存档，第二版缺少 util.py。贡献前请阅读 [贡献说明](CONTRIBUTING.md)。

## 相关工作

与同一作者的 `dino.py` 项目同源、使用同一份权重（都是 DINO 特征做机器视觉），但**没有共享代码，也没有运行依赖**。`dino.py` 用纯 `ggml`/GGUF 跑 DINOv2/v3 前向；`dinoseg` 用 PyTorch `torch.hub` 跑 DINOv3，并在上面搭交互式标注器。

## 许可证

GNU AGPL-3.0-only，版权归 ZisIsNotZis 所有。见 [`LICENSE`](LICENSE)。
