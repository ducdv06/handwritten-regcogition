"""Mô hình Deep Learning nền tảng: CRNN + BiLSTM + CTC cho nhận dạng chữ viết tay tiếng Việt.

Kiến trúc tổng thể:
    IMAGE INPUT (B, 1, 64, W)
        |
        v
    7-LAYER CNN BACKBONE (Conv2d + BatchNorm + ReLU + Asymmetric MaxPool)
        -> Feature Map (B, 512, 1, W/4)
        |
        v
    MAP-TO-SEQUENCE (squeeze height=1, permute -> (T=W/4, B, 512)) + Dropout
        |
        v
    SEQUENCE MODELING:
      - rnn_type="bilstm": 2-layer Bidirectional LSTM (hidden=256/chiều -> 512)
      - rnn_type="lstm":   2-layer Unidirectional LSTM (hidden=256 -> 256) [đối chứng Mục 9]
      - rnn_type="none":   Không dùng RNN (CNN + CTC thuần) [đối chứng Mục 9]
        |
        v
    LINEAR CLASSIFICATION + LOG_SOFTMAX (FP32) -> (T, B, vocab_size)
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import setup_logger


class ConvBlock(nn.Module):
    """Khối tích chập tiêu chuẩn: Conv2d -> BatchNorm2d -> ReLU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Tuple[int, int] | int = 3,
        stride: Tuple[int, int] | int = 1,
        padding: Tuple[int, int] | int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CRNN(nn.Module):
    """Kiến trúc CRNN linh hoạt hỗ trợ BiLSTM, LSTM 1 chiều và CNN thuần (đều đầu ra CTC)."""

    DOWNSAMPLE_WIDTH: int = 4

    def __init__(
        self,
        vocab_size: int,
        in_channels: int = 1,
        img_height: int = 64,
        cnn_out_channels: int = 512,
        rnn_type: str = "bilstm",
        rnn_hidden_size: int = 256,
        rnn_num_layers: int = 2,
        rnn_dropout: float = 0.25,
        feat_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        if img_height not in (32, 48, 64):
            raise ValueError(f"img_height phải thuộc (32, 48, 64), nhận được: {img_height}")
        rnn_type_clean = rnn_type.lower().strip()
        if rnn_type_clean not in ("bilstm", "lstm", "none"):
            raise ValueError(f"rnn_type phải là 'bilstm', 'lstm' hoặc 'none', nhận được: {rnn_type}")

        self.vocab_size = vocab_size
        self.in_channels = in_channels
        self.img_height = img_height
        self.cnn_out_channels = cnn_out_channels
        self.rnn_type = rnn_type_clean
        self.rnn_hidden_size = rnn_hidden_size
        self.rnn_num_layers = rnn_num_layers

        # ===== 1. CNN FEATURE EXTRACTOR =====
        # Mục tiêu:
        # - Giảm chiều cao H từ 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1 (gom toàn bộ nét chữ & dấu trên/dưới).
        # - Giảm chiều rộng W đúng 4 lần (W -> W/2 -> W/4) nhờ Asymmetric MaxPool (2, 1) ở các tầng sâu
        #   nhằm giữ độ phân giải ngang dày đặc cho chuỗi ký tự tiếng Việt + CTC.
        c = cnn_out_channels
        self.cnn_stages = nn.ModuleDict(
            {
                # (B, 1, 64, W) -> (B, 64, 32, W/2)
                "stage1": nn.Sequential(
                    ConvBlock(in_channels, 64, kernel_size=3, stride=1, padding=1),
                    nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
                ),
                # (B, 64, 32, W/2) -> (B, 128, 16, W/4)
                "stage2": nn.Sequential(
                    ConvBlock(64, 128, kernel_size=3, stride=1, padding=1),
                    nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
                ),
                # (B, 128, 16, W/4) -> (B, 256, 8, W/4)
                "stage3": nn.Sequential(
                    ConvBlock(128, 256, kernel_size=3, stride=1, padding=1),
                    ConvBlock(256, 256, kernel_size=3, stride=1, padding=1),
                    nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                ),
                # (B, 256, H/8, W/4) -> (B, 512, H/16, W/4) [H=64->4 | H=48->3 | H=32->2]
                "stage4": nn.Sequential(
                    ConvBlock(256, c, kernel_size=3, stride=1, padding=1),
                    nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                ),
                # Với H=64: (4 -> 2) bằng MaxPool(2,1); với H=48 giữ nguyên 3 hàng để tránh cắt bỏ
                # hàng đáy (nơi chứa dấu nặng '.'), sau đó gộp sạch bằng Conv (3,1)!
                "stage5": (
                    nn.Sequential(
                        ConvBlock(c, c, kernel_size=3, stride=1, padding=1),
                        nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                    )
                    if img_height == 64
                    else ConvBlock(c, c, kernel_size=3, stride=1, padding=1)
                ),
            }
        )

        # Gộp chiều cao còn lại về đúng 1 mà không làm mất pixel vùng dấu trên/dưới
        if img_height == 64:
            self.height_collapse = ConvBlock(c, c, kernel_size=(2, 1), stride=(1, 1), padding=(0, 0))
        elif img_height == 48:
            self.height_collapse = ConvBlock(c, c, kernel_size=(3, 1), stride=(1, 1), padding=(0, 0))
        else:  # img_height == 32 -> còn 2 hàng sau stage5
            self.height_collapse = ConvBlock(c, c, kernel_size=(2, 1), stride=(1, 1), padding=(0, 0))

        self.feat_dropout = nn.Dropout(p=feat_dropout)

        # ===== 2. SEQUENCE MODELING (BiLSTM / LSTM / None) =====
        if self.rnn_type == "bilstm":
            self.rnn: nn.Module | None = nn.LSTM(
                input_size=c,
                hidden_size=rnn_hidden_size,
                num_layers=rnn_num_layers,
                bidirectional=True,
                dropout=rnn_dropout if rnn_num_layers > 1 else 0.0,
                batch_first=False,
            )
            classifier_in_dim = rnn_hidden_size * 2
        elif self.rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=c,
                hidden_size=rnn_hidden_size,
                num_layers=rnn_num_layers,
                bidirectional=False,
                dropout=rnn_dropout if rnn_num_layers > 1 else 0.0,
                batch_first=False,
            )
            classifier_in_dim = rnn_hidden_size
        else:
            self.rnn = None
            classifier_in_dim = c

        # ===== 3. LINEAR CLASSIFIER =====
        self.classifier = nn.Linear(classifier_in_dim, vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        """Khởi tạo trọng số Kaiming cho Conv và Xavier cho Linear/LSTM giúp CTC hội tụ sớm."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def count_parameters(self) -> int:
        """Đếm tổng số tham số huấn luyện được của mô hình."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def compute_output_length(self, input_width: int) -> int:
        """Tính số timestep đầu ra T tương ứng với chiều rộng ảnh W."""
        return max(1, input_width // self.DOWNSAMPLE_WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền thuận.

        Args:
            x: Tensor ảnh đầu vào shape (B, C, H, W).
        Returns:
            log_probs: Tensor float32 shape (T, B, vocab_size) tương thích trực tiếp torch.nn.CTCLoss.
        """
        if x.ndim != 4:
            raise ValueError(f"Kỳ vọng tensor 4D (B, C, H, W), nhận được shape={tuple(x.shape)}")

        feat = x
        for stage in self.cnn_stages.values():
            feat = stage(feat)
        feat = self.height_collapse(feat)  # (B, C_out, 1, W/4)

        if feat.size(2) != 1:
            raise RuntimeError(
                f"Chiều cao Feature Map sau CNN phải bằng 1, nhưng nhận được shape={tuple(feat.shape)}"
            )

        # Map-to-Sequence: (B, C_out, 1, T) -> (B, C_out, T) -> (T, B, C_out)
        seq = feat.squeeze(2).permute(2, 0, 1).contiguous()
        seq = self.feat_dropout(seq)

        if self.rnn is not None:
            seq, _ = self.rnn(seq)  # (T, B, D_rnn)

        logits = self.classifier(seq)  # (T, B, vocab_size)
        # Luôn tính log_softmax ở FP32 để tránh mất ổn định số học (NaN/Inf) khi bật AMP FP16
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs

    @torch.no_grad()
    def trace_tensor_shapes(
        self, batch_size: int = 4, width: int = 512
    ) -> List[Tuple[str, Tuple[int, ...]]]:
        """Theo dõi và in chính xác kích thước Tensor qua từng lớp từ Input đến Output."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        x = torch.randn(batch_size, self.in_channels, self.img_height, width, device=device)
        trace: List[Tuple[str, Tuple[int, ...]]] = [("Input Image", tuple(x.shape))]

        feat = x
        for name, stage in self.cnn_stages.items():
            feat = stage(feat)
            trace.append((f"CNN {name}", tuple(feat.shape)))

        feat = self.height_collapse(feat)
        trace.append(("CNN height_collapse", tuple(feat.shape)))

        seq = feat.squeeze(2).permute(2, 0, 1).contiguous()
        trace.append(("Map-to-Sequence (T, B, C)", tuple(seq.shape)))

        if self.rnn is not None:
            seq, _ = self.rnn(seq)
            trace.append((f"RNN ({self.rnn_type})", tuple(seq.shape)))

        logits = self.classifier(seq)
        trace.append(("Linear + LogSoftmax (T, B, V)", tuple(logits.shape)))

        if was_training:
            self.train()
        return trace


def build_model_from_config(cfg: Dict, vocab_size: int) -> CRNN:
    """Khởi tạo mô hình CRNN từ cấu hình YAML và kích thước từ điển."""
    m = cfg["model"]
    return CRNN(
        vocab_size=vocab_size,
        in_channels=int(m.get("in_channels", 1)),
        img_height=int(m.get("img_height", 64)),
        cnn_out_channels=int(m.get("cnn_out_channels", 512)),
        rnn_type=str(m.get("rnn_type", "bilstm")),
        rnn_hidden_size=int(m.get("rnn_hidden_size", 256)),
        rnn_num_layers=int(m.get("rnn_num_layers", 2)),
        rnn_dropout=float(m.get("rnn_dropout", 0.25)),
        feat_dropout=float(m.get("feat_dropout", 0.20)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra kiến trúc và kích thước Tensor của CRNN.")
    parser.add_argument("--rnn-type", type=str, default="bilstm", choices=["bilstm", "lstm", "none"])
    parser.add_argument("--img-height", type=int, default=48, choices=[32, 48, 64])
    parser.add_argument("--vocab-size", type=int, default=161)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--width", type=int, default=512)
    args = parser.parse_args()

    logger = setup_logger("crnn")
    model = CRNN(vocab_size=args.vocab_size, img_height=args.img_height, rnn_type=args.rnn_type)
    logger.info("Mô hình CRNN (rnn_type=%s) | Tổng số tham số: %s", args.rnn_type, f"{model.count_parameters():,}")
    for layer_name, shape in model.trace_tensor_shapes(batch_size=args.batch_size, width=args.width):
        logger.info("  %-30s -> %s", layer_name, shape)


if __name__ == "__main__":
    main()
