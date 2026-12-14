"""Module tải, xác minh cấu trúc và phân chia bộ dữ liệu chữ viết tay tiếng Việt.

Hỗ trợ tự động:
- Tải dữ liệu từ Hugging Face Hub (mở công khai hoặc gated có HF_TOKEN).
- Kiểm tra dữ liệu đã tồn tại cục bộ để tránh tải lại.
- Tự động xác minh tên cột thực tế (không giả định cứng).
- Kiểm tra ảnh lỗi, ảnh rỗng, nhãn lỗi, số kênh màu, định dạng gốc và ảnh trùng lặp.
- Tách tập train / val / test có kiểm soát (ưu tiên giữ nguyên split test chính thức).
- Lưu lưới ảnh mẫu kèm nhãn để kiểm tra trực quan.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import unicodedata

# Tránh lỗi treo hf-xet và cảnh báo symlink trên Windows
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
from datasets import Dataset, DatasetDict, Image as HFImage, load_dataset, load_from_disk
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import (
    get_project_root,
    load_config,
    resolve_path,
    save_json,
    set_seed,
    setup_logger,
)

# Cấu hình font hiển thị tiếng Việt có dấu ổn định trên Windows
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def sanitize_repo_id(repo_id: str) -> str:
    """Chuyển tên repo Hugging Face thành tên thư mục hợp lệ trên Windows."""
    return re.sub(r"[^A-Za-z0-9._-]+", "__", repo_id.strip())


def detect_columns(
    dataset: Dataset,
    cfg_image_col: Optional[str] = None,
    cfg_text_col: Optional[str] = None,
) -> Tuple[str, str, Optional[str]]:
    """Tự động phát hiện cột ảnh, cột văn bản và cột group (writer_id/page_id nếu có)."""
    features = dataset.features
    col_names = list(features.keys())

    # 1. Xác định cột ảnh
    image_col = cfg_image_col
    if image_col is None:
        for name, feat in features.items():
            if isinstance(feat, HFImage):
                image_col = name
                break
    if image_col is None:
        for candidate in ("image", "img", "images", "pixel_values"):
            if candidate in col_names:
                image_col = candidate
                break
    if image_col is None or image_col not in col_names:
        raise ValueError(
            f"Không tìm thấy cột ảnh trong schema thực tế: {list(features.items())}"
        )

    # 2. Xác định cột văn bản
    text_col = cfg_text_col
    if text_col is None:
        preferred = (
            "text",
            "content",
            "label",
            "transcription",
            "transcript",
            "ground_truth",
            "caption",
            "sentence",
            "gt",
        )
        for candidate in preferred:
            if candidate in col_names:
                text_col = candidate
                break
    if text_col is None:
        for name, feat in features.items():
            if name != image_col and getattr(feat, "dtype", None) == "string":
                text_col = name
                break
    if text_col is None or text_col not in col_names:
        raise ValueError(
            f"Không tìm thấy cột văn bản trong schema thực tế: {list(features.items())}"
        )

    # 3. Kiểm tra xem có cột writer_id / page_id / doc_id hay không
    group_col = None
    for candidate in ("writer_id", "writer", "author_id", "page_id", "doc_id", "source_id"):
        if candidate in col_names:
            group_col = candidate
            break

    return image_col, text_col, group_col


def load_or_download_dataset(
    cfg: Dict[str, Any],
    force_redownload: bool = False,
    logger=None,
) -> Tuple[DatasetDict, Path]:
    """Tải dataset từ Hugging Face nếu chưa có cục bộ, ngược lại nạp từ đĩa."""
    log = logger or setup_logger("download")
    data_cfg = cfg["data"]
    dataset_name: str = data_cfg["dataset_name"]
    dataset_config: Optional[str] = data_cfg.get("dataset_config")
    raw_dir = resolve_path(data_cfg["raw_dir"])
    local_dir = raw_dir / sanitize_repo_id(dataset_name)

    if local_dir.exists() and not force_redownload:
        log.info("Đã tìm thấy dữ liệu cục bộ tại: %s (bỏ qua tải lại).", local_dir)
        ds = load_from_disk(str(local_dir))
        if isinstance(ds, Dataset):
            ds = DatasetDict({"train": ds})
        return ds, local_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    token_arg: Any = hf_token if hf_token else None

    log.info("Đang tải dataset '%s' từ Hugging Face Hub...", dataset_name)
    try:
        kwargs: Dict[str, Any] = {}
        if dataset_config:
            kwargs["name"] = dataset_config
        if token_arg:
            kwargs["token"] = token_arg
        ds = load_dataset(dataset_name, **kwargs)
    except Exception as exc:
        err_msg = str(exc)
        if any(k in err_msg.lower() for k in ("gated", "401", "403", "unauthorized", "access")):
            log.error(
                "Không thể truy cập dataset '%s' do yêu cầu quyền truy cập (gated/private).\n"
                "Hướng dẫn khắc phục:\n"
                "  1. Truy cập https://huggingface.co/datasets/%s và gửi yêu cầu cấp quyền.\n"
                "  2. Tạo Access Token (Read) tại https://huggingface.co/settings/tokens\n"
                "  3. Đặt biến môi trường: $env:HF_TOKEN = 'hf_...'\n"
                "  4. Hoặc đổi `data.dataset_name` trong configs/config.yaml sang nguồn mở "
                "'HenryBui/vietnamese_handwriting_line_ocr'.",
                dataset_name,
                dataset_name,
            )
        raise

    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})

    log.info("Đang lưu bản sao cục bộ (Arrow format) vào: %s", local_dir)
    ds.save_to_disk(str(local_dir))
    return ds, local_dir


def inspect_split(
    split_ds: Dataset,
    split_name: str,
    image_col: str,
    text_col: str,
    min_w: int = 8,
    min_h: int = 8,
    min_text_len: int = 1,
    max_text_len: int = 200,
) -> Dict[str, Any]:
    """Kiểm tra toàn bộ mẫu trong một split: ảnh lỗi, nhãn rỗng, kích thước, kênh màu, hash trùng."""
    valid_indices: List[int] = []
    invalid_records: List[Dict[str, Any]] = []
    mode_counter: Counter = Counter()
    format_counter: Counter = Counter()
    widths: List[int] = []
    heights: List[int] = []
    text_lens: List[int] = []
    image_hashes: Dict[int, str] = {}

    # Tắt tự decode để kiểm tra raw bytes khi có thể, nhưng dùng PIL trực tiếp để xác minh mở được ảnh
    for idx in tqdm(range(len(split_ds)), desc=f"Kiểm tra split '{split_name}'", leave=False):
        row = split_ds[idx]
        img = row.get(image_col)
        raw_text = row.get(text_col)

        # Kiểm tra văn bản
        if raw_text is None or not isinstance(raw_text, str):
            invalid_records.append({"index": idx, "reason": "text_none_or_not_str"})
            continue
        norm_text = unicodedata.normalize("NFC", raw_text).strip()
        if len(norm_text) < min_text_len:
            invalid_records.append({"index": idx, "reason": "empty_text"})
            continue
        if len(norm_text) > max_text_len:
            invalid_records.append(
                {"index": idx, "reason": f"text_too_long({len(norm_text)})"}
            )
            continue

        # Kiểm tra ảnh
        if img is None:
            invalid_records.append({"index": idx, "reason": "image_none"})
            continue
        try:
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img))
            w, h = img.size
            mode = img.mode
            fmt = img.format or "ARROW_EMBEDDED"
            # Thử chuyển sang mảng numpy để phát hiện ảnh bị hỏng/cắt cụt
            arr = np.asarray(img)
            if arr.size == 0:
                invalid_records.append({"index": idx, "reason": "empty_pixel_array"})
                continue
            if w < min_w or h < min_h:
                invalid_records.append({"index": idx, "reason": f"image_too_small({w}x{h})"})
                continue
        except Exception as exc:
            invalid_records.append({"index": idx, "reason": f"corrupt_image: {exc}"})
            continue

        img_hash = hashlib.md5(arr.tobytes()).hexdigest()
        image_hashes[idx] = img_hash
        valid_indices.append(idx)
        mode_counter[mode] += 1
        format_counter[fmt] += 1
        widths.append(w)
        heights.append(h)
        text_lens.append(len(norm_text))

    unique_hashes = set(image_hashes.values())
    num_internal_dups = len(image_hashes) - len(unique_hashes)

    return {
        "split": split_name,
        "total_rows": len(split_ds),
        "valid_rows": len(valid_indices),
        "invalid_rows": len(invalid_records),
        "invalid_rate": round(len(invalid_records) / max(len(split_ds), 1), 6),
        "invalid_examples": invalid_records[:20],
        "valid_indices": valid_indices,
        "image_modes": dict(mode_counter),
        "image_formats": dict(format_counter),
        "internal_duplicate_images": num_internal_dups,
        "unique_hashes": unique_hashes,
        "width_summary": {
            "min": int(min(widths)) if widths else 0,
            "max": int(max(widths)) if widths else 0,
            "mean": round(float(np.mean(widths)), 2) if widths else 0.0,
        },
        "height_summary": {
            "min": int(min(heights)) if heights else 0,
            "max": int(max(heights)) if heights else 0,
            "mean": round(float(np.mean(heights)), 2) if heights else 0.0,
        },
        "text_length_summary": {
            "min": int(min(text_lens)) if text_lens else 0,
            "max": int(max(text_lens)) if text_lens else 0,
            "mean": round(float(np.mean(text_lens)), 2) if text_lens else 0.0,
        },
        "text_lengths_by_valid_pos": text_lens,
    }


def build_splits(
    ds: DatasetDict,
    inspections: Dict[str, Dict[str, Any]],
    group_col: Optional[str],
    val_ratio: float,
    seed: int,
    logger=None,
) -> Dict[str, Any]:
    """Tạo bảng chỉ số (manifest) train / val / test nhất quán và chống rò rỉ dữ liệu."""
    log = logger or setup_logger("download")
    split_keys = list(ds.keys())

    # Xác định tên split test và validation nếu dataset có sẵn
    val_key = next((k for k in ("validation", "val", "valid", "dev") if k in split_keys), None)
    test_key = next((k for k in ("test", "eval") if k in split_keys), None)
    train_key = "train" if "train" in split_keys else split_keys[0]

    strategy_note = ""

    if val_key is not None and test_key is not None:
        train_refs = [{"hf_split": train_key, "index": i} for i in inspections[train_key]["valid_indices"]]
        val_refs = [{"hf_split": val_key, "index": i} for i in inspections[val_key]["valid_indices"]]
        test_refs = [{"hf_split": test_key, "index": i} for i in inspections[test_key]["valid_indices"]]
        strategy_note = "Giữ nguyên hoàn toàn 3 split chính thức (train/validation/test) của dataset."
    elif test_key is not None:
        # Giữ nguyên 100% test; tách val từ train
        train_valid_indices = inspections[train_key]["valid_indices"]
        train_text_lens = inspections[train_key]["text_lengths_by_valid_pos"]

        if group_col is not None:
            groups = [ds[train_key][i][group_col] for i in train_valid_indices]
            splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
            tr_pos, va_pos = next(splitter.split(train_valid_indices, groups=groups))
            strategy_note = (
                f"Giữ nguyên 100% split '{test_key}'. Tách validation ({val_ratio:.0%}) từ '{train_key}' "
                f"theo GroupShuffleSplit trên cột '{group_col}' để tránh trùng người viết/trang."
            )
        else:
            # Phân tầng theo 5 khoảng độ dài văn bản để phân bố câu ngắn/dài đồng đều
            lens_arr = np.array(train_text_lens)
            bins = np.quantile(lens_arr, [0.2, 0.4, 0.6, 0.8])
            strata = np.digitize(lens_arr, bins=np.unique(bins))
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
            tr_pos, va_pos = next(splitter.split(train_valid_indices, strata))
            strategy_note = (
                f"Giữ nguyên 100% split '{test_key}'. Dataset không có cột writer_id/page_id, "
                f"nên tách validation ({val_ratio:.0%}) từ '{train_key}' bằng StratifiedShuffleSplit "
                f"(theo phân vị độ dài văn bản, seed={seed})."
            )

        train_refs = [{"hf_split": train_key, "index": int(train_valid_indices[p])} for p in tr_pos]
        val_refs = [{"hf_split": train_key, "index": int(train_valid_indices[p])} for p in va_pos]
        test_refs = [{"hf_split": test_key, "index": int(i)} for i in inspections[test_key]["valid_indices"]]
    else:
        # Chỉ có 1 split duy nhất -> chia 80/10/10 phân tầng theo độ dài
        all_valid = inspections[train_key]["valid_indices"]
        lens_arr = np.array(inspections[train_key]["text_lengths_by_valid_pos"])
        bins = np.quantile(lens_arr, [0.2, 0.4, 0.6, 0.8])
        strata = np.digitize(lens_arr, bins=np.unique(bins))

        s1 = StratifiedShuffleSplit(n_splits=1, test_size=2 * val_ratio, random_state=seed)
        tr_pos, temp_pos = next(s1.split(all_valid, strata))
        temp_strata = strata[temp_pos]
        s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
        va_rel, te_rel = next(s2.split(temp_pos, temp_strata))

        train_refs = [{"hf_split": train_key, "index": int(all_valid[p])} for p in tr_pos]
        val_refs = [{"hf_split": train_key, "index": int(all_valid[temp_pos[p]])} for p in va_rel]
        test_refs = [{"hf_split": train_key, "index": int(all_valid[temp_pos[p]])} for p in te_rel]
        strategy_note = (
            f"Dataset chỉ có 1 split '{train_key}'. Đã tách phân tầng train/val/test "
            f"({1 - 2 * val_ratio:.0%}/{val_ratio:.0%}/{val_ratio:.0%}, seed={seed})."
        )

    log.info("Chiến lược chia dữ liệu: %s", strategy_note)
    log.info(
        "Số mẫu sau phân chia -> train: %d | val: %d | test: %d",
        len(train_refs),
        len(val_refs),
        len(test_refs),
    )

    return {
        "strategy": strategy_note,
        "counts": {
            "train": len(train_refs),
            "val": len(val_refs),
            "test": len(test_refs),
        },
        "splits": {
            "train": train_refs,
            "val": val_refs,
            "test": test_refs,
        },
    }


def save_sample_preview(
    ds: DatasetDict,
    splits_manifest: Dict[str, Any],
    image_col: str,
    text_col: str,
    output_path: Path,
    num_samples: int = 8,
    seed: int = 42,
) -> Path:
    """Hiển thị và lưu lưới ảnh mẫu kèm nhãn thực tế từ tập train."""
    rng = np.random.default_rng(seed)
    train_refs = splits_manifest["splits"]["train"]
    chosen_pos = rng.choice(len(train_refs), size=min(num_samples, len(train_refs)), replace=False)

    fig, axes = plt.subplots(len(chosen_pos), 1, figsize=(14, 2.0 * len(chosen_pos)))
    if len(chosen_pos) == 1:
        axes = [axes]

    for ax, pos in zip(axes, chosen_pos):
        ref = train_refs[int(pos)]
        sample = ds[ref["hf_split"]][ref["index"]]
        img: Image.Image = sample[image_col]
        text = unicodedata.normalize("NFC", str(sample[text_col])).strip()

        ax.imshow(img, cmap="gray" if img.mode == "L" else None)
        ax.set_title(
            f"[{ref['hf_split']}#{ref['index']} | {img.size[0]}×{img.size[1]} | {img.mode}]  \"{text}\"",
            fontsize=10,
            loc="left",
            pad=4,
        )
        ax.axis("off")

    plt.suptitle("Mẫu ảnh chữ viết tay và nhãn gốc từ bộ dữ liệu", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_download_pipeline(
    config_path: Optional[str] = None,
    force_redownload: bool = False,
) -> Dict[str, Any]:
    """Chạy toàn bộ quy trình tải, kiểm tra tính toàn vẹn và lưu metadata dataset."""
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])
    log_file = resolve_path(cfg["training"]["log_dir"]) / "download.log"
    logger = setup_logger("download", log_file=log_file)

    ds, local_dir = load_or_download_dataset(cfg, force_redownload=force_redownload, logger=logger)

    first_split = next(iter(ds.keys()))
    image_col, text_col, group_col = detect_columns(
        ds[first_split],
        cfg_image_col=cfg["data"].get("image_column"),
        cfg_text_col=cfg["data"].get("text_column"),
    )

    logger.info("Các split thực tế trong dataset: %s", list(ds.keys()))
    logger.info("Schema thực tế: %s", {k: str(v) for k, v in ds[first_split].features.items()})
    logger.info(
        "Phát hiện cột -> image='%s', text='%s', group='%s'",
        image_col,
        text_col,
        group_col,
    )

    data_cfg = cfg["data"]
    inspections: Dict[str, Dict[str, Any]] = {}
    for split_name, split_ds in ds.items():
        inspections[split_name] = inspect_split(
            split_ds=split_ds,
            split_name=split_name,
            image_col=image_col,
            text_col=text_col,
            min_w=data_cfg.get("min_image_width", 8),
            min_h=data_cfg.get("min_image_height", 8),
            min_text_len=data_cfg.get("min_text_length", 1),
            max_text_len=data_cfg.get("max_text_length", 200),
        )
        info = inspections[split_name]
        logger.info(
            "Split '%s': tổng=%d | hợp lệ=%d | lỗi=%d (%.2f%%) | mode=%s | trùng nội bộ=%d",
            split_name,
            info["total_rows"],
            info["valid_rows"],
            info["invalid_rows"],
            info["invalid_rate"] * 100.0,
            info["image_modes"],
            info["internal_duplicate_images"],
        )

    # Kiểm tra trùng lặp ảnh giữa train và test (nếu cùng tồn tại)
    cross_split_overlap = 0
    if "train" in inspections and "test" in inspections:
        cross_split_overlap = len(
            inspections["train"]["unique_hashes"] & inspections["test"]["unique_hashes"]
        )
        logger.info("Số ảnh trùng hash tuyệt đối giữa train và test: %d", cross_split_overlap)

    splits_manifest = build_splits(
        ds=ds,
        inspections=inspections,
        group_col=group_col,
        val_ratio=float(data_cfg.get("val_ratio", 0.10)),
        seed=int(cfg["project"]["seed"]),
        logger=logger,
    )

    metadata_dir = resolve_path(data_cfg["metadata_dir"])
    metadata_dir.mkdir(parents=True, exist_ok=True)

    # Loại bỏ các trường set/list lớn trước khi xuất dataset_info.json
    clean_inspections: Dict[str, Any] = {}
    for s_name, s_info in inspections.items():
        clean_inspections[s_name] = {
            k: v
            for k, v in s_info.items()
            if k not in ("valid_indices", "unique_hashes", "text_lengths_by_valid_pos")
        }

    dataset_info = {
        "dataset_name": data_cfg["dataset_name"],
        "local_arrow_dir": str(local_dir),
        "hf_splits": list(ds.keys()),
        "schema": {k: str(v) for k, v in ds[first_split].features.items()},
        "image_column": image_col,
        "text_column": text_col,
        "group_column": group_col,
        "cross_split_train_test_overlap": cross_split_overlap,
        "split_inspections": clean_inspections,
        "split_strategy": splits_manifest["strategy"],
        "final_split_counts": splits_manifest["counts"],
    }

    info_path = save_json(dataset_info, metadata_dir / "dataset_info.json")
    splits_path = save_json(
        {
            "dataset_name": data_cfg["dataset_name"],
            "local_arrow_dir": str(local_dir),
            "image_column": image_col,
            "text_column": text_col,
            "strategy": splits_manifest["strategy"],
            "counts": splits_manifest["counts"],
            "splits": splits_manifest["splits"],
        },
        metadata_dir / "splits.json",
    )

    preview_path = save_sample_preview(
        ds=ds,
        splits_manifest=splits_manifest,
        image_col=image_col,
        text_col=text_col,
        output_path=resolve_path(cfg["training"]["plot_dir"]) / "download_samples.png",
        num_samples=8,
        seed=int(cfg["project"]["seed"]),
    )

    logger.info("Đã lưu metadata: %s và %s", info_path, splits_path)
    logger.info("Đã lưu ảnh xem trước mẫu dữ liệu: %s", preview_path)
    return dataset_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải và xác minh bộ dữ liệu HTR tiếng Việt.")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn tới file config.yaml")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Tải lại bộ dữ liệu ngay cả khi đã có bản cục bộ.",
    )
    args = parser.parse_args()
    run_download_pipeline(config_path=args.config, force_redownload=args.force)


if __name__ == "__main__":
    main()
