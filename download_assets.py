#!/usr/bin/env python3
"""从 GitHub Release 下载模型权重和提交压缩包。"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

OWNER = "ZengDemiao"
REPO = "aluminum-surface-defect-detection"
TAG = "v1.0"

ASSETS = {
    "runs__resnet18_256__best_resnet18.pt": "runs/resnet18_256/best_resnet18.pt",
    "runs__resnet18_256_baseline_recovered__best_resnet18.pt": (
        "runs/resnet18_256_baseline_recovered/best_resnet18.pt"
    ),
    "runs__resnet18_256_label_smoothing__best_resnet18.pt": (
        "runs/resnet18_256_label_smoothing/best_resnet18.pt"
    ),
    "part1_model_training_and_optimization.zip": "学号_姓名_第一部分_模型训练与优化.zip",
    "part2_app_submission_with_ppt.zip": "第二部分_应用提交包_含课堂汇报PPT.zip",
    "part2_app_submission_defense_ready.zip": "第二部分_应用提交包_答辩可用版.zip",
}


def main() -> None:
    api = f"https://api.github.com/repos/{OWNER}/{REPO}/releases/tags/{TAG}"
    request = urllib.request.Request(api, headers={"User-Agent": "aluminum-defect-project"})
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)

    available = {asset["name"]: asset for asset in release.get("assets", [])}
    missing = sorted(set(ASSETS) - set(available))
    if missing:
        raise SystemExit("Release 中缺少以下文件：" + "、".join(missing))

    for asset_name, relative_path in ASSETS.items():
        target = Path(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"下载 {asset_name} -> {target}")
        request = urllib.request.Request(
            available[asset_name]["browser_download_url"],
            headers={"User-Agent": "aluminum-defect-project"},
        )
        with urllib.request.urlopen(request, timeout=300) as response, target.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)

    print("全部模型和提交包已下载完成。")


if __name__ == "__main__":
    main()
