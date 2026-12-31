"""生成第一部分所需的训练曲线、实验对比和最终测试可视化。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "runs" / "resnet18_256"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def configure_chinese_font() -> None:
    sns.set_theme(style="whitegrid", font_scale=1.05)
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            plt.rcParams["font.family"] = font_manager.FontProperties(
                fname=str(font_path)
            ).get_name()
            break
            plt.rcParams["axes.unicode_minus"] = False


def plot_training_curves(history: list[dict]) -> None:
    epochs = [row["epoch"] for row in history]
    best_epoch = min(history, key=lambda row: row["val_loss"])["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", label="Train loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], marker="o", label="Val loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch: {best_epoch}")
    axes[0].set(title="Loss curve", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()

    axes[1].plot(
        epochs,
        [r["train_accuracy"] * 100 for r in history],
        marker="o",
        label="Train accuracy",
    )
    axes[1].plot(
        epochs,
        [r["val_accuracy"] * 100 for r in history],
        marker="o",
        label="Val accuracy",
    )
    axes[1].axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch: {best_epoch}")
    axes[1].set(title="Accuracy curve", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(70, 102))
    axes[1].legend()

    fig.suptitle("ResNet18 baseline training process", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_optimization_comparison() -> None:
    models = ["Baseline", "Class-weighted", "Label smoothing", "Baseline rerun"]
    accuracy = np.array([92.88, 89.74, 91.74, 93.16])
    macro_f1 = np.array([87.68, 88.58, 88.13, 88.17])

    x = np.arange(len(models))
    width = 0.34
    fig, ax = plt.subplots(figsize=(11, 5.6))
    bars1 = ax.bar(x - width / 2, accuracy, width, label="Val accuracy", color="#4C78A8")
    bars2 = ax.bar(x + width / 2, macro_f1, width, label="Val macro F1", color="#F58518")

    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.35,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x, models)
    ax.set_ylim(80, 97)
    ax.set_ylabel("Validation score (%)")
    ax.set_title("Optimization experiments on the validation set")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "optimization_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_confusion_and_class_metrics() -> tuple[list[str], np.ndarray, dict]:
    with (RUN_DIR / "test_confusion_matrix.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    class_names = rows[0][1:]
    confusion = np.array([[int(value) for value in row[1:]] for row in rows[1:]])

    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    true_positive = np.diag(confusion)
    precision = np.divide(
        true_positive, predicted, out=np.zeros(len(class_names)), where=predicted != 0
    )
    recall = np.divide(
        true_positive, support, out=np.zeros(len(class_names)), where=support != 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(class_names)),
        where=(precision + recall) != 0,
    )
    metrics = {
        "class_names": class_names,
        "support": support.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
    }
    return class_names, confusion, metrics


def plot_test_confusion(class_names: list[str], confusion: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        linewidths=0.4,
        linecolor="white",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set(title="Test-set confusion matrix (440 images)", xlabel="Predicted class", ylabel="True class")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(metrics: dict) -> None:
    names = np.array(metrics["class_names"])
    f1 = np.array(metrics["f1"]) * 100
    order = np.argsort(f1)
    colors = ["#E45756" if value < 85 else "#54A24B" for value in f1[order]]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(names[order], f1[order], color=colors)
    for bar, value in zip(bars, f1[order]):
        ax.text(value + 0.8, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 108)
    ax.set_xlabel("F1-score (%)")
    ax.set_title("Per-class F1-score on the test set")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_per_class_f1.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_report(metrics: dict, best_epoch: int) -> None:
    class_rows = []
    for index, name in enumerate(metrics["class_names"]):
        class_rows.append(
            f"| {name} | {metrics['support'][index]} | {metrics['precision'][index] * 100:.2f}% "
            f"| {metrics['recall'][index] * 100:.2f}% | {metrics['f1'][index] * 100:.2f}% |"
        )

    report = f"""# 第一部分：模型训练与优化

## 1. 任务与数据

本项目面向金属表面缺陷图像分类，共 13 个类别。清洗并去除跨集合重复后，训练集 1406 张、验证集 351 张、测试集 440 张。模型选择只使用训练集和验证集，测试集仅在最终模型确定后使用一次。

## 2. 基础模型

- 算法：ResNet18 卷积神经网络；
- 输入尺寸：256×256；
- 迁移学习：加载 ImageNet 预训练权重，替换最后的全连接层为 13 类分类头；
- 数据增强：随机水平翻转、轻度颜色扰动、ImageNet 标准化；
- 优化器：AdamW，初始学习率 1×10⁻⁴；
- 损失函数：交叉熵；
- 训练策略：验证损失下降时保存最佳模型，连续 7 轮不改善触发早停。

## 3. 优化实验与结果对比

所有实验保持相同数据划分和主要训练配置，每次只改变一个因素。

| 实验 | 改变内容 | 验证准确率 | 验证 Macro F1 | 结论 |
|---|---|---:|---:|---|
| 基础模型 | ImageNet 预训练 ResNet18 | 92.88% | 87.68% | 基线 |
| 类别加权 | 按类别频率计算权重 | 89.74% | 88.58% | Macro F1 提高 0.90 个百分点，但准确率下降 3.14 个百分点，不采用 |
| 标签平滑 | 平滑系数 0.1 | 91.74% | 88.13% | 未超过基线，不采用 |
| 基线复现 | 相同配置重新训练 | 93.16% | 88.17% | 作为最终模型 |

类别加权使“不导电”等小类别召回率有所改善，但无瑕疵样本的错误明显增加，说明直接提高少数类别权重会改变模型决策倾向。标签平滑没有带来稳定收益。因此最终选择整体准确率、无瑕疵样本召回率和宏平均指标更均衡的基线复现模型。

![优化实验对比](results/figures/optimization_comparison.png)

## 4. 训练过程

最终模型训练 {best_epoch} 轮后取得最低验证损失。训练后期训练准确率接近 100%，验证准确率提升有限，说明存在一定过拟合；标签平滑和类别加权正是针对这一问题开展的优化尝试。

![训练曲线](results/figures/training_curves.png)

## 5. 最终测试结果

最终模型在未参与调参的 440 张测试图像上取得：

| 指标 | 结果 |
|---|---:|
| Accuracy | 92.27% |
| Macro Precision | 92.80% |
| Macro Recall | 89.70% |
| Macro F1 | 90.63% |
| Weighted F1 | 92.16% |

### 逐类结果

| 类别 | 样本数 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
{chr(10).join(class_rows)}

![逐类F1](results/figures/test_per_class_f1.png)

## 6. 混淆矩阵与错误分析

![测试集混淆矩阵](results/figures/test_confusion_matrix.png)

模型对漏底、脏点、无瑕疵样本等类别表现较好；“其他”召回率最低，主要被误判为脏点。凸粉和碰伤也容易与擦花、脏点混淆。这说明后续可以通过增加易混类别样本、局部裁剪增强或更有针对性的损失设计继续改进。

## 7. 实验结论

本部分完成了 ResNet18 迁移学习训练、类别加权和标签平滑两组优化实验，并通过验证集指标、训练曲线和混淆矩阵展示效果差异。实验表明优化并不一定带来全面提升，最终依据验证集表现选择基线复现模型，测试集准确率为 92.27%，Macro F1 为 90.63%。
"""
    (ROOT / "第一部分_模型训练与优化报告.md").write_text(report, encoding="utf-8")


def main() -> None:
    configure_chinese_font()
    history = json.loads((RUN_DIR / "history.json").read_text(encoding="utf-8"))
    best_epoch = min(history, key=lambda row: row["val_loss"])["epoch"]
    plot_training_curves(history)
    plot_optimization_comparison()
    class_names, confusion, metrics = load_confusion_and_class_metrics()
    plot_test_confusion(class_names, confusion)
    plot_per_class_f1(metrics)
    write_report(metrics, best_epoch)
    print("已生成图表：", FIG_DIR)
    print("已生成报告：", ROOT / "第一部分_模型训练与优化报告.md")


if __name__ == "__main__":
    main()
