"""Module tích hợp các mô hình Pretrained Vietnamese OCR (Hướng A):

1. `VietOCRHandwritingONNX` (`vudang449/vietocr-vietnamese-handwriting`):
   - Kiến trúc VGG19-BN + Transformer khởi tạo từ trọng số VietOCR chữ in và fine-tune trên
     ~60,000+ dòng chữ viết tay tiếng Việt thực tế (`5CD-AI/Viet-Handwriting-OCR-v2`).
   - Đóng gói ONNX (FP16) gọn nhẹ (~77 MB), chạy nhanh và ổn định qua `onnxruntime`.

2. `VietOCRGeneralPredictor` (`pbcquoc/vietocr` — `vgg_transformer`):
   - Trọng số chính thức huấn luyện trên hàng triệu dòng văn bản tiếng Việt (chữ đánh máy,
     tài liệu in, ảnh scan, biển báo và chữ viết rõ nét).
   - Tự động tương thích Pillow 10–13 (`Image.ANTIALIAS` patch) và PyTorch 2.x.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from src.preprocessing.preprocessing import (
    ImageInput,
    estimate_background_value,
    read_image,
    to_grayscale,
)

# Tránh lỗi treo hf-xet trên Windows
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Vá tương thích Pillow >= 10 cho thư viện vietocr cũ (Image.ANTIALIAS đã đổi thành Resampling.LANCZOS)
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS  # type: ignore[attr-defined]


from src.utils import resolve_path


def load_vietocr_vgg_transformer_cfg() -> Any:
    """Nạp cấu hình VietOCR vgg_transformer từ bản lưu cục bộ (hoạt động hoàn toàn offline, không phụ thuộc vocr.vn)."""
    from vietocr.tool.config import Cfg
    import yaml

    local_cfg = resolve_path("configs/vietocr_vgg_transformer.yml")
    if local_cfg.exists():
        with open(local_cfg, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return Cfg(data)
    return Cfg.load_config_from_name("vgg_transformer")


def _prepare_rgb_for_vietocr(
    image_source: ImageInput,
    auto_invert_dark_bg: bool = True,
) -> Image.Image:
    """Đọc ảnh, tự đảo màu nếu nền tối (Dark Mode) và chuyển sang RGB sạch."""
    raw_arr, _ = read_image(image_source)
    gray = to_grayscale(raw_arr)
    bg_val = estimate_background_value(gray)
    if auto_invert_dark_bg and bg_val < 120:
        if raw_arr.ndim == 2:
            raw_arr = 255 - raw_arr
        else:
            raw_arr = 255 - raw_arr[:, :, :3]
    if raw_arr.ndim == 2:
        return Image.fromarray(raw_arr, mode="L").convert("RGB")
    return Image.fromarray(raw_arr[:, :, :3]).convert("RGB")


class VietOCRHandwritingONNX:
    """Bộ nhận dạng chữ viết tay tiếng Việt Pretrained (~60k dòng) qua ONNX Runtime."""

    REPO_ID = "vudang449/vietocr-vietnamese-handwriting"

    def __init__(self, cache_dir: Optional[str | Path] = None) -> None:
        import onnxruntime as ort

        dl_kwargs: Dict[str, Any] = {}
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            dl_kwargs["local_dir"] = str(cache_dir)

        enc_path = hf_hub_download(self.REPO_ID, filename="encoder_fp16.onnx", **dl_kwargs)
        dec_path = hf_hub_download(self.REPO_ID, filename="decoder_fp16.onnx", **dl_kwargs)
        vocab_path = hf_hub_download(self.REPO_ID, filename="vocab.txt", **dl_kwargs)

        providers = ["CPUExecutionProvider"]
        self.enc_session = ort.InferenceSession(enc_path, providers=providers)
        self.dec_session = ort.InferenceSession(dec_path, providers=providers)
        self.enc_in_name = self.enc_session.get_inputs()[0].name
        self.dec_in_tgt = self.dec_session.get_inputs()[0].name
        self.dec_in_mem = self.dec_session.get_inputs()[1].name

        self.vocab: List[str] = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        self.sos_id = 1
        self.eos_id = 2
        self.meta = {
            "engine": "VietOCR Handwriting (Pretrained 60k dòng — ONNX)",
            "repo": self.REPO_ID,
            "architecture": "VGG19-BN + Transformer",
            "vocab_size": len(self.vocab),
            "device": "ONNX Runtime (CPU FP16)",
        }

    @staticmethod
    def _preprocess_onnx(rgb_img: Image.Image, img_height: int = 32, min_w: int = 32, max_w: int = 512) -> tuple[np.ndarray, Image.Image]:
        w, h = rgb_img.size
        new_w = int(round(img_height * (w / float(max(h, 1)))))
        # Làm tròn bội số 10 như chuẩn VietOCR và giới hạn trong [min_w, max_w]
        new_w = int(math.ceil(new_w / 10.0) * 10)
        new_w = max(min_w, min(new_w, max_w))
        resized = rgb_img.resize((new_w, img_height), Image.Resampling.LANCZOS)
        arr = (np.asarray(resized, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        return arr, resized

    def predict(
        self,
        image_source: ImageInput,
        auto_invert_dark_bg: bool = True,
        max_seq_len: int = 128,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rgb = _prepare_rgb_for_vietocr(image_source, auto_invert_dark_bg=auto_invert_dark_bg)
        x, resized_pil = self._preprocess_onnx(rgb)
        t_pre = time.perf_counter()

        memory = self.enc_session.run(None, {self.enc_in_name: x})[0]
        ids: List[int] = [self.sos_id]
        log_probs_chosen: List[float] = []

        for _ in range(max_seq_len):
            tgt_inp = np.array([ids], dtype=np.int64).T  # (seq_len, 1)
            logits = self.dec_session.run(
                None, {self.dec_in_tgt: tgt_inp, self.dec_in_mem: memory}
            )[0]
            # Lấy phân bố bước cuối cùng
            step_logits = logits[0] if logits.ndim == 2 else logits[-1, 0]
            step_logits = step_logits.astype(np.float64)
            step_logits = step_logits - np.max(step_logits)
            probs = np.exp(step_logits) / np.sum(np.exp(step_logits))
            tok = int(np.argmax(probs))
            if tok == self.eos_id:
                break
            ids.append(tok)
            log_probs_chosen.append(float(math.log(max(probs[tok], 1e-12))))

        chars = [self.vocab[i] for i in ids[1:] if 0 <= i < len(self.vocab)]
        text = "".join(chars).strip()
        conf = float(math.exp(np.mean(log_probs_chosen))) if log_probs_chosen else 0.0
        t_end = time.perf_counter()

        return {
            "text": text,
            "sequence_confidence": round(conf, 4),
            "confidence_note": "Trung bình hình học xác suất token sinh bởi Transformer Decoder (VietOCR Handwriting).",
            "decode_method": "autoregressive_greedy",
            "inference_time_ms": round((t_end - t0) * 1000.0, 2),
            "preprocess_time_ms": round((t_pre - t0) * 1000.0, 2),
            "model_time_ms": round((t_end - t_pre) * 1000.0, 2),
            "input_tensor_shape": tuple(x.shape),
            "timesteps": int(memory.shape[0]),
            "preprocessed_image": resized_pil,
            "device": self.meta["device"],
        }


class VietOCRGeneralPredictor:
    """Bộ nhận dạng chữ in & chữ viết rõ nét VietOCR chính thức (`vgg_transformer`)."""

    def __init__(self, device: Optional[str] = None) -> None:
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor

        cfg = load_vietocr_vgg_transformer_cfg()
        cfg["cnn"]["pretrained"] = False
        cfg["predictor"]["beamsearch"] = False
        target_dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        cfg["device"] = target_dev

        self.device = target_dev
        self.detector = Predictor(cfg)
        self.meta = {
            "engine": "VietOCR General (vgg_transformer — Pretrained chữ in & đa năng)",
            "repo": "pbcquoc/vietocr",
            "architecture": "VGG19-BN + Transformer",
            "device": target_dev,
        }

    def predict(
        self,
        image_source: ImageInput,
        auto_invert_dark_bg: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rgb = _prepare_rgb_for_vietocr(image_source, auto_invert_dark_bg=auto_invert_dark_bg)
        t_pre = time.perf_counter()

        text, prob = self.detector.predict(rgb, return_prob=True)
        t_end = time.perf_counter()

        # Tạo bản xem trước đúng chiều cao 32px của VietOCR
        w, h = rgb.size
        new_w = max(32, min(512, int(round(32 * w / float(max(h, 1))))))
        resized_pil = rgb.resize((new_w, 32), Image.Resampling.LANCZOS)

        return {
            "text": str(text).strip(),
            "sequence_confidence": round(float(prob) if prob is not None else 0.0, 4),
            "confidence_note": "Xác suất trung bình của chuỗi ký tự từ Transformer Decoder (VietOCR General).",
            "decode_method": "autoregressive_greedy",
            "inference_time_ms": round((t_end - t0) * 1000.0, 2),
            "preprocess_time_ms": round((t_pre - t0) * 1000.0, 2),
            "model_time_ms": round((t_end - t_pre) * 1000.0, 2),
            "input_tensor_shape": (1, 3, 32, new_w),
            "timesteps": new_w // 4,
            "preprocessed_image": resized_pil,
            "device": self.device,
        }


class VietOCRFinetunedPredictor:
    """Mô hình VietOCR Handwriting đã fine-tune Mixed Replay (chữ viết tay + giả lập vở kẻ/bút bi + chữ in)."""

    def __init__(
        self,
        weights_path: str | Path = "models/vietocr_finetuned/best_vietocr.pth",
        device: Optional[str] = None,
    ) -> None:
        from vietocr.tool.config import Cfg
        from vietocr.tool.translate import build_model, resize as vietocr_resize, translate

        w_path = Path(weights_path)
        if not w_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số fine-tuned: {w_path}. "
                "Hãy chạy `python -m src.training.finetune_vietocr` trước."
            )

        target_dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        cfg = load_vietocr_vgg_transformer_cfg()
        cfg["cnn"]["pretrained"] = False
        cfg["device"] = target_dev

        self.device = torch.device(target_dev)
        self.model, self.vocab = build_model(cfg)
        sd = torch.load(w_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self._vietocr_resize = vietocr_resize
        self._translate = translate

        self.meta = {
            "engine": "VietOCR Handwriting Fine-tuned (Mixed Replay — 8 epochs)",
            "base": "vudang449/vietocr-vietnamese-handwriting/best_ep11.pth",
            "architecture": "VGG19-BN + Transformer",
            "parameters": f"{sum(p.numel() for p in self.model.parameters()):,}",
            "weights_path": str(w_path),
            "device": str(self.device),
        }

    @torch.no_grad()
    def predict(
        self,
        image_source: ImageInput,
        auto_invert_dark_bg: bool = True,
        max_seq_len: int = 128,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rgb = _prepare_rgb_for_vietocr(image_source, auto_invert_dark_bg=auto_invert_dark_bg)
        w, h = rgb.size
        new_w, new_h = self._vietocr_resize(w, h, 32, 32, 512)
        resized_pil = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        arr = np.asarray(resized_pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        t_pre = time.perf_counter()

        sent, probs = self._translate(tensor, self.model, max_seq_length=max_seq_len)
        text = self.vocab.decode(sent[0].tolist()).strip()
        prob_val = float(probs[0]) if probs is not None and np.isfinite(probs[0]) else 0.0
        t_end = time.perf_counter()

        return {
            "text": text,
            "sequence_confidence": round(max(0.0, min(1.0, prob_val)), 4),
            "confidence_note": "Xác suất trung bình chuỗi ký tự từ Transformer Decoder (VietOCR Fine-tuned Mixed Replay).",
            "decode_method": "autoregressive_greedy",
            "inference_time_ms": round((t_end - t0) * 1000.0, 2),
            "preprocess_time_ms": round((t_pre - t0) * 1000.0, 2),
            "model_time_ms": round((t_end - t_pre) * 1000.0, 2),
            "input_tensor_shape": tuple(tensor.shape),
            "timesteps": new_w // 4,
            "preprocessed_image": resized_pil,
            "device": str(self.device),
        }
