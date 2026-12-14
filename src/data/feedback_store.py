"""Kho lưu trữ mẫu ảnh và nhãn văn bản đã được người dùng chỉnh sửa (Human-in-the-Loop).

Cấu trúc lưu trữ tại `data/user_feedback/`:
  - images/<sample_id>.png : Ảnh dòng chữ (đã chuẩn hóa nền sáng, sẵn sàng huấn luyện).
  - manifest.jsonl         : Danh sách metadata (id, image_rel_path, corrected_text, original_prediction, ...).
"""

from __future__ import annotations

import json
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from src.preprocessing.preprocessing import estimate_background_value, read_image, to_grayscale
from src.utils import resolve_path


DEFAULT_FEEDBACK_DIR = "data/user_feedback"


def get_feedback_dir(feedback_dir: Optional[str | Path] = None) -> Path:
    root = resolve_path(feedback_dir or DEFAULT_FEEDBACK_DIR)
    (root / "images").mkdir(parents=True, exist_ok=True)
    return root


def _manifest_path(feedback_dir: Optional[str | Path] = None) -> Path:
    return get_feedback_dir(feedback_dir) / "manifest.jsonl"


def _normalize_image_for_storage(image: Image.Image, auto_invert_dark_bg: bool = True) -> Image.Image:
    """Chuyển ảnh dòng chữ về RGB sạch, tự đảo màu nếu là ảnh nền tối (Dark Mode)."""
    raw_arr, _ = read_image(image)
    gray = to_grayscale(raw_arr)
    if auto_invert_dark_bg and estimate_background_value(gray) < 120:
        if raw_arr.ndim == 2:
            raw_arr = 255 - raw_arr
        else:
            raw_arr = 255 - raw_arr[:, :, :3]
    if raw_arr.ndim == 2:
        return Image.fromarray(raw_arr, mode="L").convert("RGB")
    return Image.fromarray(raw_arr[:, :, :3]).convert("RGB")


def save_feedback_sample(
    image: Image.Image,
    corrected_text: str,
    original_prediction: str = "",
    source_name: str = "upload",
    engine_used: str = "",
    auto_invert_dark_bg: bool = True,
    feedback_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Lưu một mẫu ảnh dòng chữ cùng nhãn tiếng Việt đã sửa (chuẩn Unicode NFC)."""
    cleaned_text = unicodedata.normalize("NFC", corrected_text.strip())
    if not cleaned_text:
        raise ValueError("Nhãn văn bản đã sửa không được để trống.")

    root = get_feedback_dir(feedback_dir)
    sample_id = f"fb_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    img_rel = f"images/{sample_id}.png"
    img_abs = root / img_rel

    clean_img = _normalize_image_for_storage(image, auto_invert_dark_bg=auto_invert_dark_bg)
    clean_img.save(img_abs, format="PNG")

    record: Dict[str, Any] = {
        "id": sample_id,
        "image_rel_path": img_rel,
        "corrected_text": cleaned_text,
        "original_prediction": unicodedata.normalize("NFC", original_prediction.strip()),
        "source_name": source_name,
        "engine_used": engine_used,
        "image_size": [int(clean_img.size[0]), int(clean_img.size[1])],
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(_manifest_path(feedback_dir), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record


def list_feedback_samples(feedback_dir: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Đọc toàn bộ mẫu người dùng đã lưu (tự bỏ qua mục bị xóa ảnh trên đĩa)."""
    root = get_feedback_dir(feedback_dir)
    mpath = _manifest_path(feedback_dir)
    if not mpath.exists():
        return []

    records: List[Dict[str, Any]] = []
    with open(mpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            img_abs = root / rec.get("image_rel_path", "")
            if img_abs.exists():
                rec["image_abs_path"] = str(img_abs)
                records.append(rec)
    return records


def _rewrite_manifest(records: List[Dict[str, Any]], feedback_dir: Optional[str | Path] = None) -> None:
    mpath = _manifest_path(feedback_dir)
    with open(mpath, "w", encoding="utf-8") as f:
        for rec in records:
            clean = {k: v for k, v in rec.items() if k != "image_abs_path"}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def update_feedback_text(
    sample_id: str,
    new_text: str,
    feedback_dir: Optional[str | Path] = None,
) -> bool:
    """Cập nhật lại nhãn đúng của một mẫu đã lưu."""
    cleaned = unicodedata.normalize("NFC", new_text.strip())
    if not cleaned:
        raise ValueError("Nhãn văn bản không được để trống.")
    records = list_feedback_samples(feedback_dir)
    updated = False
    for rec in records:
        if rec["id"] == sample_id:
            rec["corrected_text"] = cleaned
            updated = True
            break
    if updated:
        _rewrite_manifest(records, feedback_dir)
    return updated


def delete_feedback_sample(sample_id: str, feedback_dir: Optional[str | Path] = None) -> bool:
    """Xóa một mẫu khỏi kho học thêm (cả metadata lẫn tệp ảnh PNG)."""
    records = list_feedback_samples(feedback_dir)
    kept: List[Dict[str, Any]] = []
    deleted = False
    for rec in records:
        if rec["id"] == sample_id:
            img_p = Path(rec["image_abs_path"])
            if img_p.exists():
                img_p.unlink()
            deleted = True
        else:
            kept.append(rec)
    if deleted:
        _rewrite_manifest(kept, feedback_dir)
    return deleted


def clear_all_feedback(feedback_dir: Optional[str | Path] = None) -> int:
    """Xóa toàn bộ các mẫu trong kho học thêm."""
    records = list_feedback_samples(feedback_dir)
    count = len(records)
    for rec in records:
        img_p = Path(rec["image_abs_path"])
        if img_p.exists():
            img_p.unlink()
    _rewrite_manifest([], feedback_dir)
    return count
