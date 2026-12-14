"""Các tiện ích dùng chung: đọc config, thiết lập logging, cố định seed và đường dẫn."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def get_project_root() -> Path:
    """Trả về đường dẫn thư mục gốc của dự án (chứa configs/, src/, data/, models/)."""
    return Path(__file__).resolve().parent.parent


def resolve_path(path_like: str | Path, project_root: Path | None = None) -> Path:
    """Chuyển đường dẫn tương đối trong config thành đường dẫn tuyệt đối theo thư mục gốc dự án."""
    root = project_root or get_project_root()
    p = Path(path_like)
    return p if p.is_absolute() else (root / p)


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Đọc file cấu hình YAML."""
    cfg_path = (
        resolve_path(config_path)
        if config_path is not None
        else get_project_root() / "configs" / "config.yaml"
    )
    if not cfg_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Any, path: str | Path) -> Path:
    """Lưu dữ liệu JSON chuẩn UTF-8 (giữ nguyên ký tự tiếng Việt không bị escape)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return target


def load_json(path: str | Path) -> Any:
    """Đọc file JSON chuẩn UTF-8."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Không tìm thấy file JSON: {target}")
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int = 42) -> None:
    """Cố định seed cho Python, NumPy và PyTorch nhằm đảm bảo khả năng tái lập thực nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # BẮT BUỘC tắt cudnn.benchmark vì bài toán HTR dùng Dynamic Width Padding
            # (mỗi batch có chiều rộng khác nhau -> bật benchmark sẽ gây re-tune ~10s/batch!).
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_logger(
    name: str,
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Khởi tạo logger ghi ra màn hình và (tùy chọn) ra file log UTF-8."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
