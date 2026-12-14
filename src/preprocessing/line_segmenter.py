"""Module tự động phát hiện và tách từng dòng chữ (Line Segmentation) cho ảnh nhiều dòng / cả trang.

Giúp các mô hình Line-level HTR/OCR (CRNN + BiLSTM + CTC và VietOCR) có thể nhận dạng được
cả ảnh chụp nhiều dòng chữ viết tay hoặc ảnh chụp màn hình đoạn văn bản đánh máy nhiều dòng.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.preprocessing.preprocessing import (
    ImageInput,
    estimate_background_value,
    read_image,
    to_grayscale,
)


def segment_text_lines(
    image_source: ImageInput,
    min_line_height: int = 10,
    min_ink_pixels: int = 25,
    pad_y_ratio: float = 0.22,
    pad_x: int = 12,
    auto_invert_dark_bg: bool = True,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Tách ảnh đầu vào thành danh sách các dòng chữ từ trên xuống dưới bằng hình chiếu ngang.

    Thuật toán:
    1. Chuyển ảnh xám, tự động đảo màu nếu ảnh nền tối (Dark Mode).
    2. Nhị phân hóa thích nghi (Otsu / Adaptive Threshold) để tách nét mực khỏi nền giấy.
    3. Phép giãn nở ngang nhẹ để nối liền các chữ trên cùng 1 dòng (không nối dính dòng trên/dưới).
    4. Tính hình chiếu ngang (Horizontal Projection Profile) tìm các dải dòng liên tục.
    5. Tinh chỉnh bounding box theo cả trục X lẫn trục Y với đệm lề bảo toàn dấu tiếng Việt.

    Returns:
        (lines, was_inverted)
        Mỗi phần tử trong `lines`: {"line_idx": int, "bbox": (x1, y1, x2, y2), "image": PIL.Image}
    """
    raw_arr, _ = read_image(image_source)
    gray = to_grayscale(raw_arr)
    h, w = gray.shape

    bg_val = estimate_background_value(gray)
    was_inverted = False
    work_gray = gray
    if auto_invert_dark_bg and bg_val < 120:
        work_gray = 255 - gray
        was_inverted = True

    # Nhị phân hóa tách mực tối trên nền sáng
    _, binary = cv2.threshold(work_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Nếu nền không đều (bóng đèn chụp điện thoại) làm Otsu chọn quá nhiều pixel (>55% ảnh),
    # chuyển sang Adaptive Gaussian Threshold để lọc nền sạch hơn
    ink_ratio = float(np.mean(binary > 0))
    if ink_ratio > 0.50:
        block_size = max(15, (min(h, w) // 16) | 1)
        binary = cv2.adaptiveThreshold(
            work_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            12,
        )

    # Khử nhiễu điểm đơn lẻ 1-2px
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Giãn nở ngang nhẹ để kết nối các từ trên cùng dòng, giữ nguyên chiều dọc để không dính dòng
    dil_w = max(5, min(25, w // 35))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, 1))
    connected = cv2.dilate(binary, horiz_kernel, iterations=1)

    # Hình chiếu ngang: số pixel mực trên mỗi hàng y
    row_proj = (connected > 0).sum(axis=1)
    max_proj = int(row_proj.max()) if row_proj.size else 0
    if max_proj == 0:
        return [
            {
                "line_idx": 1,
                "bbox": (0, 0, w, h),
                "image": Image.fromarray(work_gray, mode="L"),
            }
        ], was_inverted

    # Ngưỡng cắt khoảng trắng giữa các dòng (rất nhỏ để không cắt mất hàng chứa dấu thanh)
    row_thresh = max(2, int(0.015 * max_proj))
    active = row_proj >= row_thresh

    # Tìm các khoảng [y_start, y_end] liên tục
    raw_bands: List[Tuple[int, int]] = []
    in_band = False
    start_y = 0
    for y in range(h):
        if active[y] and not in_band:
            start_y = y
            in_band = True
        elif not active[y] and in_band:
            raw_bands.append((start_y, y))
            in_band = False
    if in_band:
        raw_bands.append((start_y, h))

    if not raw_bands:
        return [
            {
                "line_idx": 1,
                "bbox": (0, 0, w, h),
                "image": Image.fromarray(work_gray, mode="L"),
            }
        ], was_inverted

    # Gộp các dải quá mỏng (dấu sắc/hỏi/mũ/nặng tách rời khỏi thân chữ) vào dải dòng gần nhất
    heights = [y2 - y1 for y1, y2 in raw_bands]
    median_h = float(np.median([bh for bh in heights if bh >= min_line_height] or heights))
    merged_bands: List[List[int]] = []
    for y1, y2 in raw_bands:
        bh = y2 - y1
        if not merged_bands:
            merged_bands.append([y1, y2])
            continue
        prev_y1, prev_y2 = merged_bands[-1]
        gap = y1 - prev_y2
        prev_h = prev_y2 - prev_y1
        # Nếu dải hiện tại hoặc dải trước rất mỏng (dấu rời) và nằm sát nhau -> gộp chung 1 dòng
        is_diacritic_band = bh < max(min_line_height, 0.42 * median_h)
        prev_is_diacritic = prev_h < max(min_line_height, 0.42 * median_h)
        if gap <= max(3, int(0.18 * median_h)) and (is_diacritic_band or prev_is_diacritic):
            merged_bands[-1][1] = y2
        else:
            merged_bands.append([y1, y2])

    # Cắt từng dòng với lề đệm an toàn bảo toàn dấu tiếng Việt
    results: List[Dict[str, Any]] = []
    for y1, y2 in merged_bands:
        band_bin = binary[y1:y2, :]
        ink_count = int((band_bin > 0).sum())
        if (y2 - y1) < min_line_height or ink_count < min_ink_pixels:
            continue

        xs = np.where(band_bin.sum(axis=0) > 0)[0]
        if len(xs) == 0:
            continue

        bh = y2 - y1
        pad_y = max(3, int(round(bh * pad_y_ratio)))
        cx1 = max(0, int(xs.min()) - pad_x)
        cx2 = min(w, int(xs.max()) + 1 + pad_x)
        cy1 = max(0, y1 - pad_y)
        cy2 = min(h, y2 + pad_y)

        crop_gray = work_gray[cy1:cy2, cx1:cx2]
        results.append(
            {
                "line_idx": len(results) + 1,
                "bbox": (cx1, cy1, cx2, cy2),
                "image": Image.fromarray(crop_gray, mode="L"),
            }
        )

    if not results:
        return [
            {
                "line_idx": 1,
                "bbox": (0, 0, w, h),
                "image": Image.fromarray(work_gray, mode="L"),
            }
        ], was_inverted

    return results, was_inverted


def draw_segmented_lines(
    image_source: ImageInput,
    lines: List[Dict[str, Any]],
) -> Image.Image:
    """Vẽ khung đánh số từng dòng đã tách lên ảnh gốc để người dùng kiểm tra trực quan."""
    raw_arr, _ = read_image(image_source)
    if raw_arr.ndim == 2:
        vis = Image.fromarray(raw_arr, mode="L").convert("RGB")
    else:
        vis = Image.fromarray(raw_arr).convert("RGB")

    draw = ImageDraw.Draw(vis)
    stroke_w = max(2, vis.size[1] // 250)
    for item in lines:
        x1, y1, x2, y2 = item["bbox"]
        idx = item["line_idx"]
        draw.rectangle([x1, y1, x2, y2], outline=(16, 185, 129), width=stroke_w)
        draw.rectangle([x1, max(0, y1 - 18), x1 + 36, y1], fill=(16, 185, 129))
        draw.text((x1 + 4, max(0, y1 - 16)), f"L{idx}", fill=(255, 255, 255))
    return vis
