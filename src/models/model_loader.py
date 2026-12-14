"""Module lưu và nạp lại mô hình đã huấn luyện (Checkpoint, Vocabulary, Config, Preprocessor).

Đáp ứng đầy đủ Mục 11:
- Quản lý cấu trúc lưu chuẩn trong models/<model_dir>/:
    best_model.pth
    last_checkpoint.pth
    vocab.json
    config.json
    training_history.json
- Đảm bảo 100% tính đồng nhất giữa lúc huấn luyện và lúc inference (kiến trúc, vocab, tiền xử lý).
- Không huấn luyện lại khi nạp mô hình cho suy luận.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from src.models.crnn import CRNN, build_model_from_config
from src.preprocessing.preprocessing import ImagePreprocessor, PreprocessConfig
from src.text.text_encoder import VietnameseTextEncoder
from src.utils import load_json, save_json


def save_model_artifacts(
    save_dir: str | Path,
    model: CRNN,
    cfg: Dict[str, Any],
    text_encoder: VietnameseTextEncoder,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    epoch: int = 0,
    best_val_cer: float = 1.0,
    history: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
) -> Dict[str, Path]:
    """Lưu đồng bộ trọng số tốt nhất, checkpoint resume, vocab.json, config.json và history."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = text_encoder.save(out_dir / "vocab.json")
    config_path = save_json(cfg, out_dir / "config.json")

    saved_paths: Dict[str, Path] = {
        "vocab": vocab_path,
        "config": config_path,
    }

    if history is not None:
        saved_paths["history"] = save_json(history, out_dir / "training_history.json")

    checkpoint_payload: Dict[str, Any] = {
        "epoch": epoch,
        "total_epochs": int(cfg.get("training", {}).get("epochs", epoch)),
        "best_val_cer": best_val_cer,
        "model_state_dict": model.state_dict(),
        "model_config": cfg["model"],
        "preprocessing_config": cfg["preprocessing"],
        "vocab_size": text_encoder.vocab_size,
    }
    if optimizer is not None:
        checkpoint_payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint_payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        checkpoint_payload["scaler_state_dict"] = scaler.state_dict()

    last_ckpt_path = out_dir / "last_checkpoint.pth"
    torch.save(checkpoint_payload, last_ckpt_path)
    saved_paths["last_checkpoint"] = last_ckpt_path

    if is_best:
        best_payload = {
            "epoch": epoch,
            "best_val_cer": best_val_cer,
            "model_state_dict": model.state_dict(),
            "model_config": cfg["model"],
            "preprocessing_config": cfg["preprocessing"],
            "vocab_size": text_encoder.vocab_size,
        }
        best_path = out_dir / "best_model.pth"
        torch.save(best_payload, best_path)
        saved_paths["best_model"] = best_path

    return saved_paths


def load_trained_model(
    model_dir: str | Path,
    weights_filename: str = "best_model.pth",
    device: Optional[str | torch.device] = None,
) -> Tuple[CRNN, VietnameseTextEncoder, ImagePreprocessor, Dict[str, Any], Dict[str, Any]]:
    """Nạp đầy đủ (model eval, text_encoder, preprocessor, config, checkpoint_meta) cho suy luận.

    Đảm bảo không xảy ra lệch kiến trúc, lệch từ điển hay lệch kích thước tiền xử lý so với lúc train.
    """
    dir_path = Path(model_dir)
    weights_path = dir_path / weights_filename
    vocab_path = dir_path / "vocab.json"
    config_path = dir_path / "config.json"

    for p in (weights_path, vocab_path, config_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Thiếu file thành phần mô hình bắt buộc: {p}. "
                f"Hãy đảm bảo đã hoàn tất bước huấn luyện trước khi suy luận."
            )

    if device is None:
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    cfg = load_json(config_path)
    text_encoder = VietnameseTextEncoder.load(vocab_path)
    preprocessor = ImagePreprocessor(PreprocessConfig.from_dict(cfg), augmentor=None)

    checkpoint = torch.load(weights_path, map_location=target_device, weights_only=False)
    model = build_model_from_config(cfg, vocab_size=text_encoder.vocab_size)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(target_device)
    model.eval()

    meta = {
        "epoch": checkpoint.get("epoch"),
        "best_val_cer": checkpoint.get("best_val_cer"),
        "device": str(target_device),
        "weights_path": str(weights_path),
        "parameters": model.count_parameters(),
    }
    return model, text_encoder, preprocessor, cfg, meta
