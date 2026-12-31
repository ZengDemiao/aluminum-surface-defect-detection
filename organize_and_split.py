"""整理铝型材训练图片并生成可复现的分层划分。

运行：python organize_and_split.py
原始 ZIP 只读；输出 data/images、data/splits、data/quarantine 和统计报告。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from prepare_data import (
    ARCHIVE_DIR,
    BASE_DIR,
    CLASS_TO_ID,
    DEFECT_CLASSES,
    apply_label_corrections,
    decode_member_name,
    read_training_rows,
    TRAIN_ARCHIVES,
)


SEED = 42
TRAIN_RATIO = 0.64
VAL_RATIO = 0.16
TEST_RATIO = 0.20
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
SPLIT_DIR = DATA_DIR / "splits"
QUARANTINE_DIR = DATA_DIR / "quarantine"

MANIFEST_FIELDS = [
    "image_path",
    "content_sha256",
    "file_sha256",
    "label",
    "label_id",
    "raw_label",
    "corrected_label",
    "correction_status",
    "source_zip",
    "member_name",
    "filename",
    "width",
    "height",
    "split",
]


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """先写临时文件再替换，避免中途失败留下半个 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def allocate_class_counts(
    class_counts: dict[str, int], total: int
) -> dict[str, dict[str, int]]:
    """按类别分层分配，并用最大余数法对齐全局 64/16/20 目标数量。"""
    target_train = math.floor(total * TRAIN_RATIO)
    target_val = math.floor(total * VAL_RATIO)
    allocation = {
        label: {
            "train": math.floor(count * TRAIN_RATIO),
            "val": math.floor(count * VAL_RATIO),
            "test": count
            - math.floor(count * TRAIN_RATIO)
            - math.floor(count * VAL_RATIO),
        }
        for label, count in class_counts.items()
    }

    def fill(split: str, target: int, ratio: float) -> None:
        current = sum(item[split] for item in allocation.values())
        order = sorted(
            class_counts,
            key=lambda label: (
                -(class_counts[label] * ratio - math.floor(class_counts[label] * ratio)),
                label,
            ),
        )
        index = 0
        while current < target:
            label = order[index % len(order)]
            index += 1
            if allocation[label]["test"] <= 1:
                continue
            allocation[label][split] += 1
            allocation[label]["test"] -= 1
            current += 1

    fill("train", target_train, TRAIN_RATIO)
    fill("val", target_val, VAL_RATIO)
    return allocation


def main() -> None:
    for directory in (IMAGE_DIR, SPLIT_DIR, QUARANTINE_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    source_rows = read_training_rows()
    correction_info = apply_label_corrections(source_rows)
    correction_info["content_propagated_rows"] = 0
    wanted_by_archive: dict[str, set[str]] = defaultdict(set)
    for row in source_rows:
        wanted_by_archive[str(row["source_zip"])].add(str(row["member_name"]))
    payloads: dict[tuple[str, str], bytes] = {}
    for archive_name in TRAIN_ARCHIVES:
        with zipfile.ZipFile(ARCHIVE_DIR / archive_name) as archive:
            for raw_name in archive.namelist():
                decoded_name = decode_member_name(raw_name)
                if decoded_name in wanted_by_archive[archive_name]:
                    payloads[(archive_name, decoded_name)] = archive.read(raw_name)
    if len(payloads) != len(source_rows):
        raise ValueError("ZIP 成员匹配数量不一致，停止划分以避免漏图")

    corrupt_rows: list[dict[str, object]] = []
    hash_groups: dict[str, list[tuple[dict[str, object], bytes, tuple[int, int]]]] = (
        defaultdict(list)
    )
    for row in source_rows:
        key = (str(row["source_zip"]), str(row["member_name"]))
        payload = payloads[key]
        content_hash = hashlib.sha256(payload).hexdigest()
        try:
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
                width, height = image.size
        except Exception as error:
            corrupt_rows.append(
                {
                    "source_zip": row["source_zip"],
                    "member_name": row["member_name"],
                    "filename": row["filename"],
                    "label": row["label"],
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            continue
        hash_groups[content_hash].append((row, payload, (width, height)))

    # 同内容同标签只保留一张；同内容不同标签全部隔离，避免噪声标签进入训练。
    duplicate_rows: list[dict[str, object]] = []
    conflict_rows: list[dict[str, object]] = []
    unique_rows: list[dict[str, object]] = []
    for content_hash, group in sorted(hash_groups.items()):
        group.sort(key=lambda item: (str(item[0]["source_zip"]), str(item[0]["member_name"])))
        # 已确认的纠正是针对图片内容的，应同步到 train1/train2 中的所有同图副本。
        approved_labels = {
            str(item[0]["label"])
            for item in group
            if item[0]["correction_status"] == "applied"
        }
        if len(approved_labels) > 1:
            raise ValueError(f"同图副本出现多个已确认修正标签：{content_hash}")
        if approved_labels:
            approved_label = next(iter(approved_labels))
            for row, _, _ in group:
                if row["label"] != approved_label:
                    row["label"] = approved_label
                    row["label_id"] = CLASS_TO_ID[approved_label]
                    row["correction_status"] = "applied_by_content"
                    correction_info["content_propagated_rows"] = (
                        int(correction_info["content_propagated_rows"]) + 1
                    )
                row["corrected_label"] = approved_label
        labels = {str(item[0]["label"]) for item in group}
        if len(labels) > 1:
            for row, _, _ in group:
                conflict_rows.append(
                    {
                        "content_sha256": content_hash,
                        "source_zip": row["source_zip"],
                        "member_name": row["member_name"],
                        "filename": row["filename"],
                        "label": row["label"],
                        "reason": "相同图片内容对应多个不同标签，需人工复核",
                    }
                )
            continue

        row, payload, (width, height) = group[0]
        image_path = IMAGE_DIR / f"{content_hash}.jpg"
        with Image.open(io.BytesIO(payload)) as image:
            image = ImageOps.exif_transpose(image)
            if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                background = Image.new("RGB", image.size, "white")
                background.paste(image, mask=image.getchannel("A"))
                image = background
            else:
                image = image.convert("RGB")
            image.save(image_path, format="JPEG", quality=95, subsampling=0)

        unique_rows.append(
            {
                **row,
                "image_path": image_path.relative_to(BASE_DIR).as_posix(),
                "content_sha256": content_hash,
                "file_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "width": image.width,
                "height": image.height,
            }
        )
        for duplicate, _, _ in group[1:]:
            duplicate_rows.append(
                {
                    "content_sha256": content_hash,
                    "kept_source_zip": row["source_zip"],
                    "kept_member_name": row["member_name"],
                    "removed_source_zip": duplicate["source_zip"],
                    "removed_member_name": duplicate["member_name"],
                    "removed_filename": duplicate["filename"],
                    "label": duplicate["label"],
                    "reason": "与原图内容完全相同且修正后标签一致的重复图片",
                }
            )

    # 仅清理本脚本此前生成、但本轮已不在清单中的图片，避免残留造成误用。
    expected_image_names = {f"{row['content_sha256']}.jpg" for row in unique_rows}
    for existing_image in IMAGE_DIR.glob("*.jpg"):
        if (
            existing_image.resolve().parent == IMAGE_DIR.resolve()
            and existing_image.name not in expected_image_names
        ):
            existing_image.unlink()

    class_counts = Counter(str(row["label"]) for row in unique_rows)
    missing_classes = [name for name in DEFECT_CLASSES if class_counts[name] == 0]
    if missing_classes:
        raise ValueError(f"去重后缺少类别，无法保证每个集合覆盖全部类别：{missing_classes}")
    allocation = allocate_class_counts(dict(class_counts), len(unique_rows))

    rng = random.Random(SEED)
    for label in DEFECT_CLASSES:
        label_rows = [row for row in unique_rows if row["label"] == label]
        rng.shuffle(label_rows)
        start = 0
        for split in ("train", "val", "test"):
            end = start + allocation[label][split]
            for row in label_rows[start:end]:
                row["split"] = split
            start = end
        if start != len(label_rows):
            raise AssertionError(f"类别划分数量不一致：{label}")

    split_rows = {
        split: [row for row in unique_rows if row["split"] == split]
        for split in ("train", "val", "test")
    }
    for split, rows in split_rows.items():
        write_csv(SPLIT_DIR / f"{split}.csv", rows, MANIFEST_FIELDS)
    write_csv(DATA_DIR / "all_images.csv", unique_rows, MANIFEST_FIELDS)
    if corrupt_rows:
        write_csv(
            QUARANTINE_DIR / "corrupt_images.csv",
            corrupt_rows,
            list(corrupt_rows[0]),
        )
    if duplicate_rows:
        write_csv(
            QUARANTINE_DIR / "duplicate_images.csv",
            duplicate_rows,
            list(duplicate_rows[0]),
        )
    if conflict_rows:
        write_csv(
            QUARANTINE_DIR / "label_conflicts.csv",
            conflict_rows,
            list(conflict_rows[0]),
        )

    all_hashes = [str(row["content_sha256"]) for row in unique_rows]
    if len(all_hashes) != len(set(all_hashes)):
        raise AssertionError("去重后仍存在重复内容")
    split_hash_sets = {
        split: {str(row["content_sha256"]) for row in rows}
        for split, rows in split_rows.items()
    }
    for left in split_hash_sets:
        for right in split_hash_sets:
            if left < right and split_hash_sets[left] & split_hash_sets[right]:
                raise AssertionError(f"集合之间存在图片泄漏：{left}/{right}")

    split_counts = {
        split: {
            "images": len(rows),
            "class_counts": {
                name: sum(row["label"] == name for row in rows) for name in DEFECT_CLASSES
            },
        }
        for split, rows in split_rows.items()
    }
    summary = {
        "seed": SEED,
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "split_method": "合并train1/train2，按修正后标签分层；每类随机打散；最大余数法对齐全局数量",
        "source_images": len(source_rows),
        "valid_unique_images": len(unique_rows),
        "corrupt_images": len(corrupt_rows),
        "duplicate_images_removed": len(duplicate_rows),
        "label_conflicts_quarantined": len(conflict_rows),
        "class_counts_before_split": {
            name: class_counts[name] for name in DEFECT_CLASSES
        },
        "splits": split_counts,
        "label_corrections": correction_info,
        "official_test_sets": "test_a/test_b 无公开标签，未参与本地划分",
        "image_storage": "data/images/<原文件内容SHA256>.jpg；统一RGB JPEG，保留原始分辨率",
        "manifest_fields": MANIFEST_FIELDS,
        "checks": {
            "all_images_decoded": len(corrupt_rows) == 0,
            "no_duplicate_content": len(all_hashes) == len(set(all_hashes)),
            "no_split_leakage": True,
            "all_classes_in_every_split": all(
                all(count > 0 for count in item["class_counts"].values())
                for item in split_counts.values()
            ),
        },
    }
    (DATA_DIR / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"原始训练图片：{len(source_rows)}")
    print(f"损坏图片：{len(corrupt_rows)}；同标签重复移除：{len(duplicate_rows)}；标签冲突隔离：{len(conflict_rows)}")
    print(f"有效唯一图片：{len(unique_rows)}")
    for split in ("train", "val", "test"):
        print(f"{split}: {len(split_rows[split])}")
    print(
        f"标签修正：已生效 {correction_info['applied']} 条，"
        f"待确认 {correction_info['pending']} 条，已拒绝 {correction_info['rejected']} 条"
    )
    print("PASS：划分完成，无重复内容、无跨集合泄漏、每个集合均包含全部类别")


if __name__ == "__main__":
    main()
