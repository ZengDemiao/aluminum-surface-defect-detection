<h1 align="center">🧠 CNN 图像分类逐步教程</h1>

<p align="center">
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-Training-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://pytorch.org/vision/stable/models.html"><img src="https://img.shields.io/badge/Model-ResNet18-5C3EE8?style=flat" alt="ResNet18"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python"></a>
</p>

> 从 LabelImg 目标检测转到 CNN 图像分类：环境配置、预处理、迁移学习与训练评估逐步教程。

这篇教程对应已经整理好的 **2197 张铝型材图片**。目标是从零跑通一个 **ResNet18 图像分类基线**，理解每一步在做什么，而不是只复制一段看不懂的代码。

## 🧭 0. 先分清两个任务

| 任务 | 标注方式 | 模型输出 | 典型工具 |
| --- | --- | --- | --- |
| 目标检测 | 图片 + 瑕疵类别 + 边界框坐标 | 类别、位置框 | LabelImg |
| 图像分类 | 整张图片 + 一个类别编号 | 属于某一类的概率 | 本教程 |

我们的 CSV 已经提供了分类标签。例如：

```text
image_path = data/images/0001903a...jpg
label = 脏点
label_id = 8
```

模型不需要边界框。它会从整张图中学习纹理和形状特征，最后输出 13 个分数，取最大分数对应的类别作为预测结果。

> 编号更正：凸粉的实际 `label_id` 是 **10**，不是 8；8 是脏点。代码会从 CSV 自动读取映射，不建议手写编号。

## 💻 1. 第一步：配置独立 Python 环境

**为什么先装环境？** 目前检查到用于数据整理的 Python 3.12.14 没有安装 PyTorch 和 torchvision。你的 Python 3.13 可以使用：PyTorch 2.11 官方兼容矩阵支持 Python 3.10～3.14，也有对应的 Windows 轮子。预处理中的 `ToTensor`、模型构建、反向传播都依赖这些包，所以现在不能直接运行训练代码。

你的电脑是 RTX 4050 Laptop，显存约 6 GB，驱动版本 610.88，可以安装 CUDA 版 PyTorch。建议为课程项目建立独立虚拟环境，不要改动数据整理脚本依赖的环境。

### 1.1 打开 PowerShell，进入项目目录

```powershell
cd "C:\PWZ\东软\人工智能引论\作业报告\作业6——期末大作业"
```

检查 Python：

```powershell
py -0p
py -3.13 --version
```

如果 `py -3.13` 不存在，先运行 `python --version` 确认默认解释器；也可以把后面的 `py -3.13` 换成实际安装的 3.13 解释器路径。不要为了这个项目卸载原来的 3.13。

### 1.2 创建并激活虚拟环境

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

激活后，命令行前面通常会出现 `(.venv)`。如果 PowerShell 禁止运行激活脚本，可执行：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 1.3 安装 CUDA 版 PyTorch 和其他依赖

```powershell
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

第一条 PyTorch 安装命令指定 CUDA 12.8 软件源，并固定 torch/torchvision 版本，避免版本不匹配；第二条安装 pandas、Pillow、scikit-learn 等依赖。安装可能需要一些时间。

版本依据：[PyTorch 官方兼容矩阵](https://android.xilinx.googlesource.com/platform/external/pytorch/+/RELEASE.md#1) 和 [PyTorch 安装页面](https://pytorch.org/get-started/locally/)。

### 1.4 验证环境

把下面几行粘贴到 PowerShell，注意是 `python -c`，不是直接粘贴 Python 代码：

```powershell
python -c "import torch, torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

期望看到：

```text
CUDA available: True
GPU: NVIDIA GeForce RTX 4050 Laptop GPU
```

如果 `CUDA available: False`，暂时也能用 CPU 跑通，但训练会很慢。先检查是否在激活 `.venv` 的终端里运行，以及安装时是否使用了 CUDA 软件源。

## 🏷️ 2. 第二步：理解 CSV 标签和类别不均衡

在项目目录运行：

```powershell
python -c "import pandas as pd; d=pd.read_csv('data/splits/train.csv'); print(d[['filename','label','label_id']].head()); print(d['label'].value_counts())"
```

这里每一行表示一张训练图片。`label_id` 是整数标签，`label` 是对应的中文名称。训练时两个字段都要保留：前者用于计算损失，后者用于打印结果。

当前训练集共 1406 张，类别数量不均衡，例如无瑕疵样本 652 张，而碰凹只有 4 张。第一版先普通训练，观察小类别表现；之后可以尝试 `--use-class-weights`。

## 🗂️ 3. 第三步：Dataset——告诉程序“一张样本长什么样”

核心代码位于 `classifier_baseline.py` 的 `DefectDataset` 类。它的工作流程是：

1. 读取 CSV 的一行；
2. 根据 `image_path` 找到图片；
3. 用 Pillow 打开图片并转换为 RGB；
4. 对图片应用预处理；
5. 返回 `(image, label_id)`。

关键代码：

```python
class DefectDataset(Dataset):
    def __init__(self, csv_path, root_dir, transform=None):
        self.samples = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples.iloc[index]
        image_path = self.root_dir / row["image_path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = int(row["label_id"])
        return image, label
```

`DataLoader` 再把 Dataset 提供的单张样本组装成批次。例如 `batch_size=16` 时，一个批次形状为：

```text
images: [16, 3, 256, 256]
labels: [16]
```

含义是 16 张图、每张 3 个 RGB 通道、每张 256×256 像素，以及 16 个整数标签。

## 🖼️ 4. 第四步：预处理——统一尺寸、转张量、归一化

### 4.1 为什么统一尺寸？

原始图片是 2560×1920，而 CNN 通常需要固定尺寸输入。批次中的图片必须形状一致，因此统一缩放到 256×256。

### 4.2 为什么转 ToTensor？

Pillow 图片的像素范围是 0～255，类型也不是张量。`ToTensor()` 做两件事：

```text
Pillow 图片 → PyTorch Tensor
像素值 0～255 → 0～1
```

### 4.3 为什么归一化？

不同通道的像素分布不同。归一化把每个通道变换为接近零均值、单位方差，使优化更稳定。这里使用 ImageNet 预训练模型的统计量：

```python
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
```

计算公式是：

```text
归一化后的值 = (原值 - mean) / std
```

### 4.4 为什么训练集和验证集处理不同？

训练集加入少量随机增强，让模型不完全记住某一张图：

```python
transforms.RandomHorizontalFlip(p=0.5)
transforms.ColorJitter(brightness=0.05, contrast=0.05)
```

验证集和测试集不加随机增强，因为它们需要提供稳定、可比较的评估结果。

本教程使用整图缩放，不做随机裁剪，避免把图片边缘的瑕疵裁掉。后续如果发现小缺陷缩小后难以识别，再比较 320×320 或切块分类方案。

## 🚀 5. 第五步：迁移学习——站在预训练模型肩膀上

从零训练 CNN 需要大量数据。我们只有 1406 张训练图片，因此使用 ImageNet 上预训练好的 ResNet18。

预训练模型已经学过边缘、纹理、形状等通用视觉特征。我们保留这些特征提取能力，把最后一层改为 13 类输出：

```python
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

in_features = model.fc.in_features
model.fc = nn.Linear(in_features, 13)
```

原来的最后一层输出 1000 个 ImageNet 类别，现在输出本任务的 13 个缺陷类别。

## 🔁 6. 第六步：理解训练循环

一个 epoch 表示模型完整看过一遍训练集。每一批数据依次执行：

```text
前向传播 → 计算损失 → 反向传播 → 更新参数
```

对应代码：

```python
optimizer.zero_grad(set_to_none=True)
logits = model(images)
loss = criterion(logits, targets)
loss.backward()
optimizer.step()
```

`CrossEntropyLoss` 适合多分类任务。标签直接使用整数，例如 `8`，不需要手工转换为 one-hot。

验证阶段使用 `torch.no_grad()`，只评估、不更新参数。脚本根据**验证集损失**保存最佳模型，而不是根据训练集准确率保存。

## 🧪 7. 第七步：按顺序运行，不要一开始就看 test

### 7.1 冒烟测试：先检查能否跑通

```powershell
python classifier_baseline.py --smoke-test
```

这一步只读取少量数据并做一次模型前向传播，不会正式训练。期望输出：

```text
训练批形状：images=torch.Size([2, 3, 256, 256]), targets=torch.Size([2])
模型输出形状：torch.Size([2, 13])
冒烟测试通过
```

### 7.2 正式训练基线

```powershell
python classifier_baseline.py --image-size 256 --batch-size 16 --epochs 20
```

RTX 4050 6 GB 可以先尝试 batch size 32，并用 2 个进程提前读取图片：

```powershell
python classifier_baseline.py --image-size 256 --batch-size 32 --epochs 20 --num-workers 2
```

Windows 初次运行多进程加载时，脚本必须放在 `if __name__ == "__main__":` 中执行；本脚本已经做好这一点。如果出现 `CUDA out of memory`，把 batch size 改成 16；如果多进程报错，先去掉 `--num-workers 2`。

第一轮之后想更换配置，建议先备份运行目录，避免覆盖之前的模型和记录：

```powershell
Copy-Item -Path "runs\resnet18_256" -Destination "runs\resnet18_256_first_run" -Recurse
```

**重要：只有执行了备份命令，旧模型才会保留。** 不同实验默认写入同一个 `runs/resnet18_256`，后一次训练会覆盖此前的 `best_resnet18.pt`、`history.json` 和指标文件。可用下面这条命令确认备份确实存在：

```powershell
Test-Path "runs\resnet18_256_first_run\best_resnet18.pt"
```

返回 `True` 才表示备份成功。如果中途按 `Ctrl+C`，脚本可能来不及保存当前轮的 `history.json`，但此前保存的最佳模型不会因此丢失。

如果坚持使用较小的 batch size 16：

```powershell
python classifier_baseline.py --image-size 256 --batch-size 8 --epochs 20
```

训练过程中会显示类似：

```text
Epoch 01/20 | train loss=... | val loss=..., acc=...
```

重点观察验证损失和验证准确率。如果训练准确率持续上升，但验证准确率不再上升，可能出现过拟合。

脚本会在验证损失改善时保存：

```text
runs/resnet18_256/best_resnet18.pt
```

并保存每轮记录：

```text
runs/resnet18_256/history.json
```

### 7.3 可选实验：类别加权

基线完成后，再单独运行这个实验，不要覆盖前一个模型前先记录结果：

```powershell
python classifier_baseline.py --image-size 256 --batch-size 16 --epochs 20 --use-class-weights
```

它会覆盖同一运行目录，因此做新实验前请先把 `runs/resnet18_256` 复制为其他名称，例如 `runs/resnet18_256_weighted`。

### 7.4 先评估验证集：分析逐类表现

训练结束后，先用最佳模型评估 val，不读取 test：

```powershell
python classifier_baseline.py --evaluate runs/resnet18_256/best_resnet18.pt --evaluate-split val
```

重点看：

- `accuracy`：总体准确率；
- `macro avg`：每个类别同等重要的平均指标，能暴露小类别问题；
- 每个类别的 `recall`：真实为该类别的图片中，有多少被正确找出；
- 混淆矩阵：行是真实类别，列是预测类别。

### 7.5 最终测试：方案确定后再执行

```powershell
python classifier_baseline.py --evaluate runs/resnet18_256/best_resnet18.pt
```

这会输出 test 的总体准确率、每个类别的 precision/recall/F1，并生成：

```text
runs/resnet18_256/test_metrics.json
runs/resnet18_256/test_confusion_matrix.csv
```

平时调参只看 train/val，不要反复使用 test，否则 test 就失去了独立评估意义。

### 7.6 如果训练准确率接近 100%，验证准确率不再提高

可尝试标签平滑。它把“正确答案概率为 1”改为“正确答案概率略小于 1”，防止模型对训练样本过度自信：

```powershell
python classifier_baseline.py --image-size 256 --batch-size 32 --epochs 20 --num-workers 2 --label-smoothing 0.1
```

标签平滑和类别权重是两种不同实验，建议一次只改变一个因素，并先备份上一轮运行目录。

## 📈 8. 建议的实验顺序

1. 256×256、ResNet18、普通交叉熵，建立基线；
2. 查看验证集各类别召回率，判断小类别是否被忽略；
3. 如果小类别差，再试类别加权；
4. 比较 224 和 320 输入尺寸，观察小缺陷是否改善；
5. 方案全部确定后，只用最终模型评估 test。

## 🩺 9. 常见问题

### ModuleNotFoundError: No module named 'torch'

当前终端没有激活虚拟环境，或尚未安装依赖。进入项目目录，执行 `.\.venv\Scripts\Activate.ps1` 后重试。

### CUDA available: False

检查是否使用 CUDA 版 PyTorch，以及是否在正确的 `.venv` 中运行。CPU 也能运行，但速度明显更慢。

### CUDA out of memory

把 `--batch-size 16` 改成 `--batch-size 8`，或把 `--image-size 256` 改成 224。

### Windows 下多进程报错

先不加 `--num-workers`，使用默认值 0。跑通后再尝试 `--num-workers 2`。

### FileNotFoundError: 图片不存在

请在“作业6——期末大作业”目录运行脚本。脚本内部使用自身位置定位数据，也可以从其他目录通过完整路径启动。
