"""铝型材瑕疵数据准备第一步：只读扫描训练集，生成统一标签清单。

运行：python prepare_data.py
不解压、不修改原始压缩包；输出保存在脚本所在目录的 data_ready 文件夹。
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
ARCHIVE_DIR = BASE_DIR / "dataset-industry"
OUTPUT_DIR = BASE_DIR / "data_ready"
CORRECTIONS_PATH = BASE_DIR / "label_corrections.csv"
TRAIN_ARCHIVES = [
    "guangdong_round1_train1_20180903.zip",
    "guangdong_round1_train2_20180916.zip",
]
TEST_ARCHIVES = [
    "guangdong_round1_test_a_20180916.zip",
    "guangdong_round1_test_b_20181009.zip",
]

# 初赛为单标签分类。以下类别来自实际压缩包，而不是照搬网页介绍。
# 实际数据中的“碰凹”和“碰伤”保留为不同类别，不擅自合并。
DEFECT_CLASSES = [
    "不导电",
    "擦花",
    "桔皮",
    "漏底",
    "起坑",
    "碰伤",
    "碰凹",
    "横条压凹",
    "脏点",
    "涂层开裂",
    "凸粉",
    "其他",
    "无瑕疵样本",
]
CLASS_TO_ID = {name: index for index, name in enumerate(DEFECT_CLASSES)}


def decode_member_name(name: str) -> str:
    """修复该压缩包的中文文件名乱码；无法修复时保留原名。"""
    for source_encoding in ("cp437", "utf-8"):
        try:
            name = name.encode(source_encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return name


def is_image(member_name: str) -> bool:
    return member_name.lower().endswith((".jpg", ".jpeg", ".png"))


def read_training_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for archive_name in TRAIN_ARCHIVES:
        archive_path = ARCHIVE_DIR / archive_name
        if not archive_path.exists():
            raise FileNotFoundError(f"缺少压缩包：{archive_path}")
        with zipfile.ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"压缩包损坏：{archive_name}，损坏项：{bad_member}")
            for raw_name in archive.namelist():
                name = decode_member_name(raw_name)
                if name.startswith("__MACOSX/") or not is_image(name):
                    continue
                parts = name.split("/")
                if "train1" in archive_name:
                    # train1 没有类别文件夹，文件名形如“漏底20180901094526时间戳.jpg”。
                    raw_label = parts[-1].split("2018")[0]
                    label = raw_label
                else:
                    # train2 中“其他”下面还有子目录，需要合并为“其他”。
                    relative_parts = parts[1:]
                    if relative_parts[0] == "无瑕疵样本":
                        # 无瑕疵样本直接放在该文件夹下，没有下一级类别目录。
                        raw_label = "无瑕疵样本"
                    else:
                        raw_label = relative_parts[1]
                    if raw_label == "其他":
                        label = "其他"
                    else:
                        label = raw_label
                if raw_label == "其他":
                    label = "其他"
                elif label == "无瑕疵样本":
                    pass
                elif label in CLASS_TO_ID:
                    pass
                else:
                    raise ValueError(f"未知类别：{label}，来源：{archive_name}/{name}")
                rows.append(
                    {
                        "source_zip": archive_name,
                        "member_name": name,
                        "filename": parts[-1],
                        "raw_label": raw_label,
                        "label": label,
                        "label_id": CLASS_TO_ID[label],
                        "split": "unassigned",
                    }
                )
    return rows


def apply_label_corrections(
    train_rows: list[dict[str, object]],
) -> dict[str, object]:
    """按独立修正表覆盖训练标签；只有“已确认”的记录会真正生效。"""
    counts: dict[str, object] = {
        "file": CORRECTIONS_PATH.name,
        "records": 0,
        "applied": 0,
        "pending": 0,
        "rejected": 0,
        "applied_filenames": [],
    }
    for row in train_rows:
        row["corrected_label"] = ""
        row["correction_status"] = "none"
    if not CORRECTIONS_PATH.exists():
        return counts

    # train1/train2 可能出现同名文件，必须同时用来源压缩包和文件名定位。
    rows_by_key = {
        (str(row["source_zip"]), str(row["filename"])): row for row in train_rows
    }
    if len(rows_by_key) != len(train_rows):
        raise ValueError("训练清单中存在重复的“压缩包+文件名”，无法安全匹配标签修正记录")

    required_fields = {
        "filename", "source_zip", "raw_label", "corrected_label", "status", "reason"
    }
    # WPS 可能把 CSV 保存为 GBK；优先按 UTF-8 BOM 读取，再兼容 GBK。
    raw_bytes = CORRECTIONS_PATH.read_bytes()
    try:
        correction_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        correction_text = raw_bytes.decode("gb18030")
    with io.StringIO(correction_text, newline="") as file:
        reader = csv.DictReader(file)
        missing_fields = required_fields - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(f"标签修正表缺少字段：{sorted(missing_fields)}")
        seen: set[tuple[str, str]] = set()
        for line_number, correction in enumerate(reader, start=2):
            filename = (correction.get("filename") or "").strip()
            source_zip = (correction.get("source_zip") or "").strip()
            if not filename:
                raise ValueError(f"标签修正表第 {line_number} 行缺少 filename")
            if not source_zip:
                raise ValueError(f"标签修正表第 {line_number} 行缺少 source_zip")
            key = (source_zip, filename)
            if key in seen:
                raise ValueError(f"标签修正表存在重复的“压缩包+文件名”：{key}")
            seen.add(key)
            if key not in rows_by_key:
                raise ValueError(f"标签修正表文件不在训练数据中：{key}")

            row = rows_by_key[key]
            raw_label = (correction.get("raw_label") or "").strip()
            corrected_label = (correction.get("corrected_label") or "").strip()
            status = (correction.get("status") or "").strip()
            if source_zip != row["source_zip"] or raw_label != row["raw_label"]:
                raise ValueError(f"标签修正表与原数据不一致：{filename}")
            if corrected_label not in CLASS_TO_ID:
                raise ValueError(f"标签修正表目标类别无效：{filename} -> {corrected_label}")
            if corrected_label == raw_label:
                raise ValueError(f"标签修正记录没有实际变化：{filename}")
            if status not in {"待确认", "已确认", "approved", "rejected"}:
                raise ValueError(f"标签修正表状态无效：{filename} -> {status}")

            counts["records"] = int(counts["records"]) + 1
            row["corrected_label"] = corrected_label
            if status in {"已确认", "approved"}:
                row["label"] = corrected_label
                row["label_id"] = CLASS_TO_ID[corrected_label]
                row["correction_status"] = "applied"
                counts["applied"] = int(counts["applied"]) + 1
                counts["applied_filenames"].append(filename)
            elif status == "rejected":
                row["correction_status"] = "rejected"
                counts["rejected"] = int(counts["rejected"]) + 1
            else:
                row["correction_status"] = "pending"
                counts["pending"] = int(counts["pending"]) + 1
    return counts


def read_test_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for archive_name in TEST_ARCHIVES:
        archive_path = ARCHIVE_DIR / archive_name
        if not archive_path.exists():
            raise FileNotFoundError(f"缺少压缩包：{archive_path}")
        with zipfile.ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"压缩包损坏：{archive_name}，损坏项：{bad_member}")
            for raw_name in archive.namelist():
                name = decode_member_name(raw_name)
                if name.startswith("__MACOSX/") or not is_image(name):
                    continue
                rows.append(
                    {
                        "source_zip": archive_name,
                        "member_name": name,
                        "filename": name.split("/")[-1],
                        "note": "官方测试集无公开标签，不用于本地准确率评估",
                    }
                )
    return rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = read_training_rows()
    test_rows = read_test_rows()
    original_counts = Counter(str(row["label"]) for row in train_rows)
    correction_counts = apply_label_corrections(train_rows)

    train_csv = OUTPUT_DIR / "train_inventory.csv"
    with train_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(train_rows[0]))
        writer.writeheader()
        writer.writerows(train_rows)

    test_csv = OUTPUT_DIR / "official_test_inventory.csv"
    with test_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(test_rows[0]))
        writer.writeheader()
        writer.writerows(test_rows)

    counts = Counter(str(row["label"]) for row in train_rows)
    summary = {
        "task": "single_label_image_classification",
        "labeled_train_images": len(train_rows),
        "official_unlabeled_test_images": len(test_rows),
        "num_classes": len(DEFECT_CLASSES),
        "class_to_id": CLASS_TO_ID,
        "class_counts": {name: counts.get(name, 0) for name in DEFECT_CLASSES},
        "original_class_counts": {
            name: original_counts.get(name, 0) for name in DEFECT_CLASSES
        },
        "label_corrections": correction_counts,
        "missing_classes": [name for name in DEFECT_CLASSES if counts.get(name, 0) == 0],
        "train_by_archive": dict(Counter(str(row["source_zip"]) for row in train_rows)),
        "test_by_archive": dict(Counter(str(row["source_zip"]) for row in test_rows)),
        "note": "以实际压缩包统计为准；不要直接沿用网页上的旧统计数字。",
    }
    summary_path = OUTPUT_DIR / "dataset_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"扫描完成：有标签训练图片 {len(train_rows)} 张，无标签官方测试图片 {len(test_rows)} 张")
    print(f"类别数：{len(DEFECT_CLASSES)}，未识别类别：{len(summary['missing_classes'])}")
    for name in DEFECT_CLASSES:
        print(f"  {CLASS_TO_ID[name]:2d}  {name}: {counts.get(name, 0)}")
    print(f"PASS：已生成 {train_csv.name}、{test_csv.name}、{summary_path.name}")
    print(
        "标签修正："
        f"记录 {correction_counts['records']} 条，"
        f"已生效 {correction_counts['applied']} 条，"
        f"待确认 {correction_counts['pending']} 条，"
        f"已拒绝 {correction_counts['rejected']} 条"
    )


if __name__ == "__main__":
    main()
