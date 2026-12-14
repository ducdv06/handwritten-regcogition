"""Module suy luận (Inference) nhận dạng văn bản chữ viết tay tiếng Việt từ ảnh mới.

Đáp ứng đầy đủ Mục 11 & 12:
- Nạp lại mô hình, vocab.json và cấu hình tiền xử lý qua `model_loader.py` (không huấn luyện lại).
- Hỗ trợ cả Greedy Decoding và CTC Prefix Beam Search.
- Trả về văn bản dự đoán, thời gian inference (ms), ảnh sau tiền xử lý để kiểm tra trực quan,
  và điểm tự tin đường đi (kèm ghi chú kỹ thuật minh bạch về bản chất của điểm số này).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image

from src.models.model_loader import load_trained_model
from src.preprocessing.preprocessing import (
    ImageInput,
    estimate_background_value,
    normalize_image,
    read_image,
    to_grayscale,
)
from src.utils import resolve_path, setup_logger


class VietnameseHTRPredictor:
    """Lớp suy luận hoàn chỉnh, tải mô hình 1 lần và tái sử dụng cho nhiều ảnh."""

    def __init__(
        self,
        model_dir: str | Path = "models/crnn",
        weights_filename: str = "best_model.pth",
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        (
            self.model,
            self.text_encoder,
            self.preprocessor,
            self.cfg,
            self.meta,
        ) = load_trained_model(
            model_dir=self.model_dir,
            weights_filename=weights_filename,
            device=device,
        )
        self.device = torch.device(self.meta["device"])

    @torch.no_grad()
    def predict(
        self,
        image_source: ImageInput,
        decode_method: str = "greedy",
        beam_width: int = 5,
        override_denoise: Optional[str] = None,
        override_deskew: Optional[bool] = None,
        override_crop: Optional[bool] = None,
        auto_invert_dark_bg: bool = True,
        extra_pad_y_ratio: float = 0.0,
    ) -> Dict[str, Any]:
        """Nhận dạng một ảnh dòng chữ viết tay tiếng Việt.

        Lưu ý về `sequence_confidence`:
        Đây là trung bình hình học xác suất (exp(mean log-prob)) dọc theo đường đi giải mã CTC
        (hoặc tổng các đường đi đồng nghĩa nếu dùng Prefix Beam Search), được chuẩn hóa theo độ dài T.
        Chỉ số này phản ánh mức độ chắc chắn tương đối của bộ giải mã, không nên hiểu đồng nhất
        như xác suất hậu nghiệm tuyệt đối của cả câu.
        """
        t_start = time.perf_counter()

        # Tự động xử lý ảnh nền tối (Dark Mode -> chữ đen nền trắng) & đệm lề tùy chọn cho ảnh cắt sát
        effective_source: ImageInput = image_source
        auto_inverted = False
        if auto_invert_dark_bg or extra_pad_y_ratio > 0.0:
            raw_arr, _ = read_image(image_source)
            gray = to_grayscale(raw_arr)
            bg_val = estimate_background_value(gray)
            if auto_invert_dark_bg and bg_val < 120:
                gray = 255 - gray
                bg_val = 255 - bg_val
                auto_inverted = True
            if extra_pad_y_ratio > 0.0:
                _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                ys, xs = np.where(mask > 0)
                if len(ys) > 10 and len(xs) > 10:
                    th = int(ys.max() - ys.min() + 1)
                    my = int(th * extra_pad_y_ratio)
                    mx = int(th * extra_pad_y_ratio)
                    cropped = gray[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
                    gray = cv2.copyMakeBorder(
                        cropped, my, my, mx, mx, cv2.BORDER_CONSTANT, value=int(bg_val)
                    )
                    override_crop = False
            effective_source = Image.fromarray(gray, mode="L")

        # Cho phép người dùng thử bật/tắt khử nhiễu/deskew/crop trên giao diện demo mà không làm hỏng config mặc định
        old_denoise = self.preprocessor.config.denoise_method
        old_deskew = self.preprocessor.config.apply_deskew
        old_crop = self.preprocessor.config.apply_crop
        try:
            if override_denoise is not None:
                self.preprocessor.config.denoise_method = override_denoise
            if override_deskew is not None:
                self.preprocessor.config.apply_deskew = override_deskew
            if override_crop is not None:
                self.preprocessor.config.apply_crop = override_crop

            proc_u8, valid_w, stages = self.preprocessor.preprocess_to_uint8(
                effective_source, apply_augmentation=False, return_stages=True
            )
            norm_np = normalize_image(
                proc_u8,
                mean=self.preprocessor.config.normalize_mean,
                std=self.preprocessor.config.normalize_std,
            )
        finally:
            self.preprocessor.config.denoise_method = old_denoise
            self.preprocessor.config.apply_deskew = old_deskew
            self.preprocessor.config.apply_crop = old_crop

        t_pre = time.perf_counter()
        tensor = torch.from_numpy(norm_np).unsqueeze(0).to(self.device)  # (1, 1, H, W)
        log_probs = self.model(tensor).cpu().numpy()  # (T, 1, V)

        valid_t = max(
            1, min(int(np.ceil(valid_w / self.model.DOWNSAMPLE_WIDTH)), log_probs.shape[0])
        )

        if decode_method == "beam_search":
            texts, confs = self.text_encoder.decode_beam_search(
                log_probs,
                input_lengths=[valid_t],
                beam_width=beam_width,
                return_confidence=True,
            )
        else:
            texts, confs = self.text_encoder.decode_greedy(
                log_probs,
                input_lengths=[valid_t],
                return_confidence=True,
            )

        t_end = time.perf_counter()
        return {
            "text": texts[0],
            "sequence_confidence": round(float(confs[0]), 4),
            "confidence_note": (
                "Điểm tin cậy đường đi chuẩn hóa theo độ dài (length-normalized path probability); "
                "chỉ mang tính tham khảo tương đối, không phải xác suất từng timestep riêng lẻ."
            ),
            "decode_method": decode_method,
            "beam_width": beam_width if decode_method == "beam_search" else 1,
            "inference_time_ms": round((t_end - t_start) * 1000.0, 2),
            "preprocess_time_ms": round((t_pre - t_start) * 1000.0, 2),
            "model_time_ms": round((t_end - t_pre) * 1000.0, 2),
            "input_tensor_shape": tuple(tensor.shape),
            "timesteps": valid_t,
            "preprocessed_image": Image.fromarray(proc_u8, mode="L"),
            "stages": stages,
            "auto_inverted": auto_inverted,
            "device": str(self.device),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Nhận dạng chữ viết tay tiếng Việt từ file ảnh.")
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn tới ảnh cần nhận dạng")
    parser.add_argument("--model-dir", type=str, default="models/crnn", help="Thư mục checkpoint")
    parser.add_argument("--decode", type=str, default="greedy", choices=["greedy", "beam_search"])
    parser.add_argument("--beam-width", type=int, default=5)
    args = parser.parse_args()

    logger = setup_logger("predict")
    predictor = VietnameseHTRPredictor(model_dir=resolve_path(args.model_dir))
    res = predictor.predict(args.image, decode_method=args.decode, beam_width=args.beam_width)

    logger.info("Ảnh đầu vào: %s", args.image)
    logger.info("Kết quả nhận dạng: %s", res["text"])
    logger.info(
        "Thời gian: %.2f ms (tiền xử lý %.2f ms + mô hình %.2f ms) | Độ tự tin chuỗi: %.2f%% | Thiết bị: %s",
        res["inference_time_ms"],
        res["preprocess_time_ms"],
        res["model_time_ms"],
        res["sequence_confidence"] * 100.0,
        res["device"],
    )


if __name__ == "__main__":
    main()
