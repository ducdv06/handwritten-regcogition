"""Wrapper cho torch.nn.CTCLoss kiểm tra chặt chẽ chiều dữ liệu và điều kiện độ dài chuỗi."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class CTCLossWrapper(nn.Module):
    """Hàm mất mát CTC an toàn: luôn ép FP32, kiểm tra shape và ngăn chặn NaN/Inf."""

    def __init__(self, blank_idx: int = 0, zero_infinity: bool = True) -> None:
        super().__init__()
        self.blank_idx = blank_idx
        self.criterion = nn.CTCLoss(
            blank=blank_idx,
            reduction="mean",
            zero_infinity=zero_infinity,
        )

    def forward(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        """Tính CTC Loss trung bình trên batch và trả về số mẫu vi phạm T < L (nếu có).

        Args:
            log_probs: (T, B, V) float32 (đã qua log_softmax).
            targets: (sum(L),) long 1D.
            input_lengths: (B,) long — số timestep thực tế của từng ảnh.
            target_lengths: (B,) long — độ dài chuỗi nhãn từng mẫu.
        """
        if log_probs.ndim != 3:
            raise ValueError(f"log_probs phải có 3 chiều (T, B, V), nhận: {tuple(log_probs.shape)}")

        t_max, batch_size, _ = log_probs.shape
        if input_lengths.numel() != batch_size or target_lengths.numel() != batch_size:
            raise ValueError(
                f"Kích thước lengths không khớp batch_size={batch_size}: "
                f"input_lengths={input_lengths.numel()}, target_lengths={target_lengths.numel()}"
            )
        if int(target_lengths.sum().item()) != int(targets.numel()):
            raise ValueError(
                f"Tổng target_lengths ({int(target_lengths.sum().item())}) != len(targets) ({targets.numel()})"
            )

        # Đảm bảo input_lengths không vượt quá T thực tế của feature sequence
        safe_in_lens = torch.clamp(input_lengths.to(dtype=torch.long), min=1, max=t_max)
        safe_tgt_lens = target_lengths.to(dtype=torch.long)
        num_short = int((safe_in_lens < safe_tgt_lens).sum().item())

        # Luôn tính CTCLoss ở FP32 (tránh tràn số khi dùng Mixed Precision FP16)
        loss = self.criterion(
            log_probs.float(),
            targets.to(dtype=torch.long),
            safe_in_lens,
            safe_tgt_lens,
        )
        return loss, num_short
