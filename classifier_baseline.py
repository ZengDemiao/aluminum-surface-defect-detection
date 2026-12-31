"""铝型材表面缺陷分类基线：数据读取 → 预处理 → ResNet18 → 训练/验证 → 最终测试。

本脚本默认只使用 train/val，不会自动读取 test。
训练全部方案确定后，才使用 --evaluate 对 test 做一次最终评估。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


# 所有路径都相对于本脚本，避免从不同终端目录启动时找不到数据。
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SPLIT_DIR = DATA_DIR / "splits"

# ImageNet 预训练模型使用的统计量。模型权重就是按这些数值预训练的。
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42) -> None:
    """固定随机种子，使实验尽量可以复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_class_names(csv_path: Path) -> list[str]:
    """从 label_id 建立“数字编号 → 类别名称”，不凭记忆手写映射。"""
    frame = pd.read_csv(csv_path)
    pairs = frame[["label_id", "label"]].drop_duplicates().sort_values("label_id")
    pairs = pairs.astype({"label_id": int})
    expected_ids = list(range(len(pairs)))
    if pairs["label_id"].tolist() != expected_ids:
        raise ValueError(f"类别编号必须从 0 连续编号，实际为：{pairs['label_id'].tolist()}")
    return pairs["label"].tolist()


class DefectDataset(Dataset):
    """每次根据 CSV 中的一行，读取一张图片及其分类标签。"""

    def __init__(self, csv_path: Path, root_dir: Path, transform=None) -> None:
        self.samples = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.transform = transform

        missing_paths = [
            str(root_dir / relative_path)
            for relative_path in self.samples["image_path"]
            if not (root_dir / relative_path).is_file()
        ]
        if missing_paths:
            raise FileNotFoundError(f"有 {len(missing_paths)} 张图片不存在，例如：{missing_paths[0]}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        row = self.samples.iloc[index]
        image_path = self.root_dir / row["image_path"]

        # PNG 可能带透明通道；模型输入统一为三通道 RGB。
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        # CrossEntropyLoss 需要整数类别，不需要 one-hot。
        label = int(row["label_id"])
        return image, label


def build_transforms(image_size: int):
    """训练集做保守增强；验证/测试只做确定性的统一尺寸和归一化。"""
    train_transform = transforms.Compose([
        # 整图缩放，不裁剪，避免把位于边缘的瑕疵裁掉。
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        # 只做很轻的颜色扰动，保持表面纹理信息。
        transforms.ColorJitter(brightness=0.05, contrast=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_transform, eval_transform


def build_model(num_classes: int) -> nn.Module:
    """加载 ImageNet 预训练 ResNet18，只替换最后的分类层。"""
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # 原模型输出 1000 个 ImageNet 类别；这里改为本任务的 13 类。
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, use_cuda: bool):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_cuda,
        # num_workers > 0 时保留进程，避免每个 epoch 重新创建进程。
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def run_one_epoch(model, loader, criterion, optimizer, device, training: bool):
    """一个 epoch 就是让模型完整看过一遍训练集。"""
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    # 验证时关闭梯度，节省显存；训练时必须保留梯度。
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)          # 形状：[batch_size, 13]
            loss = criterion(logits, targets)

            if training:
                loss.backward()             # 反向传播，计算参数梯度
                optimizer.step()            # 根据梯度更新参数

            batch_count = targets.size(0)
            total_loss += loss.item() * batch_count
            predictions = logits.argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += batch_count
            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "targets": all_targets,
        "predictions": all_predictions,
    }


def calculate_class_weights(train_csv: Path, num_classes: int) -> torch.Tensor:
    """可选：少数类给予更大损失权重，缓解类别不均衡。"""
    labels = pd.read_csv(train_csv)["label_id"].astype(int).tolist()
    counts = Counter(labels)
    weights = [
        len(labels) / (num_classes * counts[class_id])
        for class_id in range(num_classes)
    ]
    return torch.tensor(weights, dtype=torch.float32)


def smoke_test(train_csv: Path, val_csv: Path, class_names: list[str], image_size: int, device) -> None:
    """不正式训练，只检查图片、张量、标签和模型是否能顺利接通。"""
    train_transform, eval_transform = build_transforms(image_size)
    train_dataset = DefectDataset(train_csv, BASE_DIR, train_transform)
    val_dataset = DefectDataset(val_csv, BASE_DIR, eval_transform)

    train_loader = make_loader(train_dataset, batch_size=2, shuffle=False, num_workers=0, use_cuda=False)
    val_loader = make_loader(val_dataset, batch_size=2, shuffle=False, num_workers=0, use_cuda=False)
    model = build_model(len(class_names)).to(device)

    images, targets = next(iter(train_loader))
    images = images.to(device)
    targets = targets.to(device)
    logits = model(images)
    loss = nn.CrossEntropyLoss()(logits, targets)

    val_images, _ = next(iter(val_loader))
    print(f"训练集样本数：{len(train_dataset)}；验证集样本数：{len(val_dataset)}")
    print(f"训练批形状：images={tuple(images.shape)}, targets={tuple(targets.shape)}")
    print(f"验证批形状：images={tuple(val_images.shape)}")
    print(f"像素归一化后范围：min={images.min().item():.3f}, max={images.max().item():.3f}")
    print(f"模型输出形状：{tuple(logits.shape)}，类别数={len(class_names)}")
    print(f"首批损失值：{loss.item():.4f}")
    if tuple(images.shape) != (2, 3, image_size, image_size):
        raise AssertionError("图片张量形状不符合预期")
    if tuple(logits.shape) != (2, len(class_names)):
        raise AssertionError("模型输出类别数不符合预期")
    if not torch.isfinite(loss):
        raise AssertionError("损失值不是有限数值")
    print("冒烟测试通过：数据读取、预处理、标签和模型前向传播均正常。")


def train(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")
    if device.type == "cuda":
        print(f"显卡：{torch.cuda.get_device_name(0)}")
        # 输入尺寸固定时，让 cuDNN 自动选择较快的卷积实现。
        torch.backends.cudnn.benchmark = True

    train_csv = SPLIT_DIR / "train.csv"
    val_csv = SPLIT_DIR / "val.csv"
    class_names = get_class_names(train_csv)
    print(f"类别映射：{dict(enumerate(class_names))}")

    if args.smoke_test:
        smoke_test(train_csv, val_csv, class_names, args.image_size, device)
        return

    train_transform, eval_transform = build_transforms(args.image_size)
    train_dataset = DefectDataset(train_csv, BASE_DIR, train_transform)
    val_dataset = DefectDataset(val_csv, BASE_DIR, eval_transform)
    use_cuda = device.type == "cuda"
    train_loader = make_loader(train_dataset, args.batch_size, True, args.num_workers, use_cuda)
    val_loader = make_loader(val_dataset, args.batch_size, False, args.num_workers, use_cuda)

    model = build_model(len(class_names)).to(device)
    if args.use_class_weights:
        weights = calculate_class_weights(train_csv, len(class_names)).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
        print("已启用类别加权交叉熵。")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.label_smoothing > 0:
        print(f"已启用标签平滑：{args.label_smoothing}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.3, patience=2
    )

    run_dir = BASE_DIR / "runs" / f"resnet18_{args.image_size}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = run_dir / "best_resnet18.pt"
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, float]] = []
    started_at = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        train_result = run_one_epoch(
            model, train_loader, criterion, optimizer, device, training=True
        )
        val_result = run_one_epoch(
            model, val_loader, criterion, optimizer, device, training=False
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "val_loss": val_result["loss"],
            "val_accuracy": val_result["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        scheduler.step(val_result["loss"])
        epoch_seconds = time.time() - epoch_started
        print(
            f"Epoch {epoch:02d}/{args.epochs} | {epoch_seconds:.1f}s | "
            f"train loss={train_result['loss']:.4f}, acc={train_result['accuracy']:.4f} | "
            f"val loss={val_result['loss']:.4f}, acc={val_result['accuracy']:.4f}"
        )

        # 只根据验证集损失保存最佳模型，不查看 test。
        if val_result["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_result["loss"]
            best_epoch = epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
                "use_class_weights": args.use_class_weights,
                "label_smoothing": args.label_smoothing,
                "best_epoch": epoch,
                "best_val_loss": best_val_loss,
                "best_val_accuracy": val_result["accuracy"],
                "seed": args.seed,
            }, best_checkpoint)
            print(f"  -> 已保存新的最佳模型：{best_checkpoint}")
        elif epoch - best_epoch >= args.patience:
            print(f"验证损失连续 {args.patience} 轮没有改善，触发早停。")
            break

    with (run_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)
    elapsed_minutes = (time.time() - started_at) / 60
    print(f"训练结束，用时 {elapsed_minutes:.1f} 分钟；最佳轮次：{best_epoch}；最佳验证损失：{best_val_loss:.4f}")
    print("下一步：先分析验证集结果；确认方案后，再运行 --evaluate 做最终测试。")


def evaluate(args) -> None:
    """使用保存的最佳模型评估验证集或最终测试集。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.evaluate, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    image_size = int(checkpoint["image_size"])

    _, eval_transform = build_transforms(image_size)
    split_name = args.evaluate_split
    eval_dataset = DefectDataset(SPLIT_DIR / f"{split_name}.csv", BASE_DIR, eval_transform)
    eval_loader = make_loader(eval_dataset, args.batch_size, False, args.num_workers, device.type == "cuda")
    model = build_model(len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # 评估使用普通交叉熵，指标更容易解释。
    criterion = nn.CrossEntropyLoss()
    result = run_one_epoch(model, eval_loader, criterion, None, device, training=False)
    print(f"{split_name} 集：{len(eval_dataset)} 张；loss={result['loss']:.4f}；accuracy={result['accuracy']:.4f}")
    print(classification_report(
        result["targets"],
        result["predictions"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    ))

    run_dir = Path(args.evaluate).resolve().parent
    matrix = confusion_matrix(result["targets"], result["predictions"], labels=list(range(len(class_names))))
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        run_dir / f"{split_name}_confusion_matrix.csv", encoding="utf-8-sig"
    )
    metrics = {
        "checkpoint": str(Path(args.evaluate).resolve()),
        "split": split_name,
        "images": len(eval_dataset),
        "loss": result["loss"],
        "accuracy": result["accuracy"],
        "class_names": class_names,
    }
    metrics_path = run_dir / f"{split_name}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
    print(f"混淆矩阵已保存：{run_dir / f'{split_name}_confusion_matrix.csv'}")


def parse_args():
    parser = argparse.ArgumentParser(description="铝型材表面缺陷图像分类基线")
    parser.add_argument("--image-size", type=int, default=256, choices=[224, 256, 320])
    parser.add_argument("--batch-size", type=int, default=16, help="显存不足时改为 8")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7, help="连续多少轮无改善后早停")
    parser.add_argument("--num-workers", type=int, default=0, help="Windows 上建议先用 0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-class-weights", action="store_true", help="启用类别加权损失")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="标签平滑系数，常用 0.05～0.1")
    parser.add_argument("--smoke-test", action="store_true", help="只验证数据与模型，不正式训练")
    parser.add_argument("--evaluate", type=str, default=None, help="最佳模型路径；指定后只做最终测试")
    parser.add_argument(
        "--evaluate-split",
        choices=["val", "test"],
        default="test",
        help="评估 val 用于调参；评估 test 用于最终报告",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.evaluate:
        evaluate(arguments)
    else:
        train(arguments)
