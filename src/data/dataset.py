"""PyTorch Dataset cho bài toán nhận dạng dòng chữ viết tay tiếng Việt.

Đọc trực tiếp theo cơ chế lazy (Arrow memory-mapped) từ dữ liệu đã lưu cục bộ ở Giai đoạn 2,
kết hợp ImagePreprocessor (có Data Augmentation chỉ cho tập train) và VietnameseTextEncoder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset as HFDataset, DatasetDict, load_from_disk
from torch.utils.data import Dataset

from src.preprocessing.preprocessing import ImagePreprocessor
from src.text.text_encoder import VietnameseTextEncoder
from src.utils import load_json


class VietHTRLineDataset(Dataset):
    """PyTorch Dataset trả về cặp (ảnh tensor chuẩn hóa, chuỗi nhãn CTC) cho từng dòng chữ."""

    def __init__(
        self,
        splits_json_path: str | Path,
        split_name: str,
        preprocessor: ImagePreprocessor,
        text_encoder: VietnameseTextEncoder,
        is_train: bool = False,
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.split_name = split_name
        self.preprocessor = preprocessor
        self.text_encoder = text_encoder
        self.is_train = is_train

        manifest = load_json(splits_json_path)
        self.image_col: str = manifest["image_column"]
        self.text_col: str = manifest["text_column"]
        self.local_arrow_dir = Path(manifest["local_arrow_dir"])

        refs: List[Dict[str, Any]] = manifest["splits"][split_name]
        if max_samples is not None and max_samples > 0:
            refs = refs[:max_samples]
        self.refs = refs

        ds = load_from_disk(str(self.local_arrow_dir))
        if isinstance(ds, HFDataset):
            ds = DatasetDict({"train": ds})
        self.hf_dataset: DatasetDict = ds

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ref = self.refs[idx]
        sample = self.hf_dataset[ref["hf_split"]][ref["index"]]

        pil_img = sample[self.image_col]
        raw_text = str(sample[self.text_col])
        norm_text = self.text_encoder.normalize_text(raw_text)

        # Chỉ áp dụng augmentation khi is_train=True
        img_np, valid_width = self.preprocessor(
            pil_img, apply_augmentation=self.is_train
        )
        encoded_ids, oov_chars = self.text_encoder.encode(norm_text)

        # Phòng ngừa hiếm gặp nếu 100% ký tự bị OOV (tránh target_length = 0 gây lỗi CTC)
        if len(encoded_ids) == 0:
            space_idx = self.text_encoder.char_to_idx.get(" ", 1)
            encoded_ids = [space_idx]

        return {
            "image": torch.from_numpy(img_np),  # (1, H, W) float32
            "valid_width": int(valid_width),
            "target": torch.tensor(encoded_ids, dtype=torch.long),  # (L,)
            "target_length": len(encoded_ids),
            "text": norm_text,
            "oov_count": len(oov_chars),
            "hf_split": ref["hf_split"],
            "hf_index": int(ref["index"]),
        }
