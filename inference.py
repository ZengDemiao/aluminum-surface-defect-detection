"""加载自训练 ResNet18 模型，并对单张图片进行缺陷分类。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "runs" / "resnet18_256" / "best_resnet18.pt"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class PredictionResult:
    """单张图片的预测结果。probabilities 与 class_names 的索引一一对应。"""

    class_names: list[str]
    probabilities: list[float]
    image_size: int
    device: str
    best_epoch: int | None
    val_accuracy: float | None

    @property
    def top1_index(self) -> int:
        return max(range(len(self.probabilities)), key=self.probabilities.__getitem__)

    @property
    def top1_label(self) -> str:
        return self.class_names[self.top1_index]

    @property
    def top1_probability(self) -> float:
        return self.probabilities[self.top1_index]

    def top_k(self, k: int = 3) -> list[dict[str, float | str | int]]:
        """返回按概率降序排列的前 k 个类别。"""
        indices = sorted(
            range(len(self.probabilities)),
            key=self.probabilities.__getitem__,
            reverse=True,
        )[:k]
        return [
            {
                "class_id": index,
                "label": self.class_names[index],
                "probability": float(self.probabilities[index]),
            }
            for index in indices
        ]


class DefectClassifier:
    """封装模型加载和推理，避免每个请求重复构建模型。"""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到模型文件：{self.model_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            # 防止小模型在 CPU 上创建过多线程，反而降低响应速度。
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True,
        )
        self.class_names = [str(name) for name in checkpoint["class_names"]]
        self.image_size = int(checkpoint["image_size"])
        self.best_epoch = checkpoint.get("best_epoch")
        self.val_accuracy = checkpoint.get("best_val_accuracy")

        # 推理时不需要重新下载 ImageNet 权重，直接构建结构后加载训练权重。
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def predict(self, image: Image.Image) -> PredictionResult:
        """对 PIL 图片进行分类；输入会先转为 RGB，兼容透明通道图片。"""
        if not isinstance(image, Image.Image):
            raise TypeError("image 必须是 PIL.Image.Image 对象")

        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0].cpu().tolist()

        return PredictionResult(
            class_names=list(self.class_names),
            probabilities=[float(value) for value in probabilities],
            image_size=self.image_size,
            device=str(self.device),
            best_epoch=self.best_epoch,
            val_accuracy=self.val_accuracy,
        )


def open_uploaded_image(file_object) -> Image.Image:
    """读取上传文件并做基本校验，返回独立于文件对象的 PIL 图片。"""
    try:
        file_object.seek(0)
        with Image.open(file_object) as image:
            return image.convert("RGB").copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("无法读取图片，请上传 JPG、JPEG 或 PNG 格式的有效图片。") from exc
