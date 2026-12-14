"""Module Fine-tune mô hình VietOCR Handwriting (`best_ep11.pth` — 60k dòng) theo chiến lược Mixed Replay.

Mục tiêu:
- Khởi tạo từ checkpoint PyTorch `vudang449/vietocr-vietnamese-handwriting/best_ep11.pth`
  (kiến trúc VGG19-BN + Transformer, đã huấn luyện trên 60,000+ dòng viết tay + triệu dòng chữ in).
- Chống quên thảm họa (Catastrophic Forgetting) bằng cách trộn:
  1. 6,325 dòng chữ viết tay thật (`UIT-HWDB-line`) kèm augmentation mô phỏng ảnh chụp đời thật
     (bút bi xanh/đen, ánh sáng không đều, dòng kẻ vở mờ, mờ tiêu cự nhẹ, xoay nhẹ).
  2. 2,500 dòng chữ đánh máy & font chữ viết tay tiếng Việt (nhiều font phổ biến, câu ngắn & dài).
- Dùng Discriminative Learning Rate (CNN backbone lr=3e-5, Transformer lr=1e-4) + OneCycleLR + Label Smoothing.
- Đánh giá song song sau mỗi epoch trên CẢ HAI miền (chữ viết tay thật + chữ đánh máy đa font).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset, DatasetDict, load_from_disk
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset as TorchDataset
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Vá tương thích Pillow >= 10 và tắt hf-xet trên Windows
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS  # type: ignore[attr-defined]
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from vietocr.tool.config import Cfg
from vietocr.tool.translate import build_model, resize as vietocr_resize, translate

from src.evaluation.evaluation import compute_cer, compute_wer
from src.utils import load_config, load_json, resolve_path, save_json, set_seed, setup_logger

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PRETRAINED_REPO = "vudang449/vietocr-vietnamese-handwriting"
PRETRAINED_FILE = "best_ep11.pth"

# Danh sách font Windows phổ biến có hỗ trợ đầy đủ tiếng Việt có dấu
CANDIDATE_FONTS = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/ariali.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/timesi.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/segoeuii.ttf",
    "C:/Windows/Fonts/segoesc.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
    "C:/Windows/Fonts/verdana.ttf",
    "C:/Windows/Fonts/georgia.ttf",
    "C:/Windows/Fonts/consola.ttf",
]


def discover_available_fonts() -> List[str]:
    """Tự động tìm các file font TrueType hỗ trợ tiếng Việt hiện có trên máy."""
    available: List[str] = []
    for fpath in CANDIDATE_FONTS:
        if Path(fpath).exists():
            try:
                ImageFont.truetype(fpath, 32)
                available.append(fpath)
            except Exception:
                continue
    if not available:
        raise RuntimeError("Không tìm thấy font TrueType tiếng Việt nào trong C:/Windows/Fonts/.")
    return available


def augment_real_world_rgb(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentation mô phỏng ảnh chụp thực tế (vở kẻ ngang/ô ly, bút bi xanh, bóng sáng, mờ nhẹ)."""
    out = img_rgb.astype(np.float32)
    h, w, _ = out.shape

    # 1. Xoay nhẹ ±1.5 độ + co giãn nhẹ
    if rng.random() < 0.55:
        angle = float(rng.uniform(-1.5, 1.5))
        scale = float(rng.uniform(0.96, 1.03))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        out = cv2.warpAffine(
            out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    # 2. Giả lập mực bút bi xanh / xanh đậm (chỉ tác động lên pixel tối = nét mực)
    if rng.random() < 0.25:
        ink_mask = np.clip((180.0 - out.mean(axis=2)) / 180.0, 0.0, 1.0)[:, :, None]
        blue_shift = np.array(
            [rng.uniform(-15, 10), rng.uniform(5, 35), rng.uniform(55, 125)], dtype=np.float32
        )
        out = out + ink_mask * blue_shift

    # 3. Giả lập dòng kẻ vở kẻ ngang / ô ly mờ (chống nhiễu giấy học sinh)
    if rng.random() < 0.25:
        line_color = np.array(
            [rng.uniform(170, 215), rng.uniform(185, 225), rng.uniform(205, 240)],
            dtype=np.float32,
        )
        alpha = float(rng.uniform(0.25, 0.55))
        # Đường kẻ ngang (baseline + dòng trên)
        y_base = int(h * rng.uniform(0.68, 0.84))
        y_top = int(h * rng.uniform(0.15, 0.30))
        thick = max(1, h // 90)
        for yy in (y_top, y_base):
            y1, y2 = max(0, yy), min(h, yy + thick)
            out[y1:y2, :, :] = (1.0 - alpha) * out[y1:y2, :, :] + alpha * line_color
        # Thêm vài vạch kẻ dọc mờ (ô ly) với xác suất nhỏ
        if rng.random() < 0.35:
            step_x = max(24, int(h * rng.uniform(0.6, 1.1)))
            offset_x = int(rng.integers(0, step_x))
            for xx in range(offset_x, w, step_x):
                x2 = min(w, xx + thick)
                out[:, xx:x2, :] = (1.0 - alpha * 0.7) * out[:, xx:x2, :] + (alpha * 0.7) * line_color

    # 4. Giả lập ánh sáng chụp điện thoại không đều (gradient sáng/bóng đổ)
    if rng.random() < 0.30:
        gx = np.linspace(rng.uniform(0.84, 1.06), rng.uniform(0.84, 1.06), w, dtype=np.float32)
        gy = np.linspace(rng.uniform(0.92, 1.04), rng.uniform(0.92, 1.04), h, dtype=np.float32)
        grad = (gy[:, None] * gx[None, :])[:, :, None]
        out = out * grad

    # 5. Độ sáng, tương phản, mờ nhẹ & nhiễu cảm biến nhẹ
    if rng.random() < 0.55:
        contrast = float(rng.uniform(0.85, 1.18))
        bright = float(rng.uniform(0.88, 1.12))
        mean_v = float(out.mean())
        out = (out - mean_v) * contrast + mean_v
        out = out * bright

    if rng.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.4, 0.9)))

    if rng.random() < 0.30:
        noise = rng.normal(0.0, float(rng.uniform(2.0, 7.0)), size=out.shape).astype(np.float32)
        out = out + noise

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def render_synthetic_typed_line(
    text: str,
    fonts: List[str],
    rng: np.random.Generator,
) -> Image.Image:
    """Tạo ảnh dòng chữ đánh máy tiếng Việt chân thực (nhiều font, cỡ chữ, màu mực, nền giấy)."""
    fpath = fonts[int(rng.integers(0, len(fonts)))]
    fsize = int(rng.integers(22, 52))
    font = ImageFont.truetype(fpath, fsize)

    # Nền trắng / giấy hơi ngà / xám sáng
    bg_base = int(rng.integers(225, 256))
    bg_color = (
        max(0, min(255, bg_base + int(rng.integers(-6, 4)))),
        max(0, min(255, bg_base + int(rng.integers(-6, 4)))),
        max(0, min(255, bg_base + int(rng.integers(-6, 4)))),
    )

    # Màu mực đen / xám đậm / xanh đậm
    if rng.random() < 0.80:
        ink_v = int(rng.integers(0, 55))
        fg_color = (ink_v, ink_v, ink_v)
    else:
        fg_color = (int(rng.integers(0, 35)), int(rng.integers(15, 65)), int(rng.integers(75, 165)))

    probe = Image.new("RGB", (16, 16), bg_color)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    tw = max(8, bbox[2] - bbox[0])
    th = max(8, bbox[3] - bbox[1])

    pad_x = int(rng.integers(8, max(12, int(th * 0.45))))
    pad_top = int(rng.integers(4, max(8, int(th * 0.35))))
    pad_bot = int(rng.integers(4, max(8, int(th * 0.35))))

    img = Image.new("RGB", (tw + 2 * pad_x, th + pad_top + pad_bot), bg_color)
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - bbox[0], pad_top - bbox[1]), text, fill=fg_color, font=font)

    # Nhẹ nhàng thêm biến thiên camera/nén ảnh để sát ảnh chụp màn hình hoặc scan
    arr = np.asarray(img)
    if rng.random() < 0.45:
        arr = augment_real_world_rgb(arr, rng)
    return Image.fromarray(arr, mode="RGB")


def process_pil_for_vietocr(
    pil_img: Image.Image,
    img_height: int = 32,
    min_w: int = 32,
    max_w: int = 512,
) -> np.ndarray:
    """Chuyển PIL RGB -> mảng float32 shape (3, 32, W) trong [0, 1] đúng chuẩn VietOCR."""
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    new_w, new_h = vietocr_resize(w, h, img_height, min_w, max_w)
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return arr


class MixedVietOCRDataset(TorchDataset):
    """Dataset Mixed Replay kết hợp chữ viết tay thật (UIT-HWDB-line) + chữ đánh máy tiếng Việt."""

    def __init__(
        self,
        splits_json_path: str | Path,
        vocab: Any,
        fonts: List[str],
        num_synthetic: int = 2500,
        img_height: int = 32,
        min_w: int = 32,
        max_w: int = 512,
        seed: int = 42,
    ) -> None:
        manifest = load_json(splits_json_path)
        self.image_col = manifest["image_column"]
        self.text_col = manifest["text_column"]
        self.refs = manifest["splits"]["train"]

        ds = load_from_disk(manifest["local_arrow_dir"])
        if isinstance(ds, Dataset):
            ds = DatasetDict({"train": ds})
        self.hf_dataset = ds

        self.vocab = vocab
        self.fonts = fonts
        self.img_height = img_height
        self.min_w = min_w
        self.max_w = max_w

        # Chuẩn bị kho câu văn bản tiếng Việt thật (cả câu dài lẫn cụm 1-5 từ ngắn) cho mẫu đánh máy
        rng = np.random.default_rng(seed)
        all_train_texts = [
            unicodedata.normalize("NFC", str(ds[r["hf_split"]][r["index"]][self.text_col])).strip()
            for r in self.refs
        ]
        synth_texts: List[str] = []
        for i in range(num_synthetic):
            base_line = all_train_texts[int(rng.integers(0, len(all_train_texts)))]
            words = base_line.split()
            # 35% cụm ngắn (1-4 từ), 35% trung bình (5-10 từ), 30% nguyên dòng dài
            p = rng.random()
            if p < 0.35 and len(words) >= 2:
                k = int(rng.integers(1, min(5, len(words) + 1)))
                start = int(rng.integers(0, len(words) - k + 1))
                chosen = " ".join(words[start : start + k])
            elif p < 0.70 and len(words) >= 5:
                k = int(rng.integers(4, min(11, len(words) + 1)))
                start = int(rng.integers(0, len(words) - k + 1))
                chosen = " ".join(words[start : start + k])
            else:
                chosen = base_line
            synth_texts.append(chosen)

        self.synth_texts = synth_texts
        self.num_real = len(self.refs)
        self.num_synth = len(self.synth_texts)

    def __len__(self) -> int:
        return self.num_real + self.num_synth

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng()
        if idx < self.num_real:
            ref = self.refs[idx]
            sample = self.hf_dataset[ref["hf_split"]][ref["index"]]
            pil_img = sample[self.image_col].convert("RGB")
            text = unicodedata.normalize("NFC", str(sample[self.text_col])).strip()
            if rng.random() < 0.75:
                arr_rgb = augment_real_world_rgb(np.asarray(pil_img), rng)
                pil_img = Image.fromarray(arr_rgb, mode="RGB")
        else:
            text = self.synth_texts[idx - self.num_real]
            pil_img = render_synthetic_typed_line(text, self.fonts, rng)

        img_np = process_pil_for_vietocr(pil_img, self.img_height, self.min_w, self.max_w)
        # Lọc các ký tự chắc chắn nằm trong vocab VietOCR
        safe_text = "".join(ch for ch in text if ch in self.vocab.c2i)
        if not safe_text:
            safe_text = " "
        word_ids = self.vocab.encode(safe_text)  # [1 (<sos>), ..., 2 (<eos>)]
        # Giới hạn độ dài token tối đa khớp positional encoding (max_seq_length=1024, nhưng giới hạn 140)
        if len(word_ids) > 140:
            word_ids = word_ids[:139] + [self.vocab.eos]

        return {"img": img_np, "word": word_ids, "text": safe_text}


class VietOCRCollateFn:
    """Collate chuẩn cho PyTorch 2.x + VietOCR Transformer (padding mask float 0 / -inf chính xác)."""

    def __init__(self, pad_id: int = 0, mask_token_id: int = 3, mlm_prob: float = 0.05) -> None:
        self.pad_id = pad_id
        self.mask_token_id = mask_token_id
        self.mlm_prob = mlm_prob

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        bs = len(batch)
        _, h, _ = batch[0]["img"].shape
        max_w = max(item["img"].shape[2] for item in batch)

        # Pad ảnh ngắn về max_w bằng màu biên phải tự nhiên
        imgs = np.empty((bs, 3, h, max_w), dtype=np.float32)
        for i, item in enumerate(batch):
            im = item["img"]
            w_i = im.shape[2]
            pad_col = np.median(im[:, :, -1], axis=1, keepdims=True)  # (3, 1)
            imgs[i] = pad_col[:, :, None]
            imgs[i, :, :, :w_i] = im

        # Tách tgt_input (bắt đầu <sos>, bỏ <eos> cuối) & tgt_output (bỏ <sos> đầu, kết thúc <eos>)
        max_seq = max(len(item["word"]) - 1 for item in batch)
        tgt_input = np.full((max_seq, bs), self.pad_id, dtype=np.int64)
        tgt_output = np.full((bs, max_seq), self.pad_id, dtype=np.int64)
        pad_mask = np.ones((bs, max_seq), dtype=bool)

        for i, item in enumerate(batch):
            seq = item["word"]
            L = len(seq) - 1
            tgt_input[:L, i] = seq[:-1]
            tgt_output[i, :L] = seq[1:]
            pad_mask[i, :L] = False

        # Masked Language Modeling nhẹ (5%) giống VietOCR gốc giúp Decoder học ngôn ngữ tiếng Việt chắc hơn
        if self.mlm_prob > 0:
            rand_m = np.random.random(size=tgt_input.shape) < self.mlm_prob
            rand_m &= (tgt_input != 0) & (tgt_input != 1) & (tgt_input != 2)
            tgt_input[rand_m] = self.mask_token_id

        # QUAN TRỌNG CHO PYTORCH 2.x:
        # LanguageTransformer gọi `tgt_key_padding_mask.float()` -> dùng float additive mask (0.0 và -inf)
        tgt_padding_mask_float = torch.zeros((bs, max_seq), dtype=torch.float32)
        tgt_padding_mask_float.masked_fill_(torch.from_numpy(pad_mask), float("-inf"))

        return {
            "img": torch.from_numpy(imgs),
            "tgt_input": torch.from_numpy(tgt_input),
            "tgt_output": torch.from_numpy(tgt_output),
            "tgt_padding_mask": tgt_padding_mask_float,
            "texts": [item["text"] for item in batch],
        }


def build_fixed_typed_benchmark(fonts: List[str]) -> List[Tuple[Image.Image, str]]:
    """Tạo bộ kiểm thử cố định 16 dòng chữ đánh máy (nhiều font, ngắn/dài) để đảm bảo không bị quên chữ in."""
    phrases = [
        "Xin chào Việt Nam",
        "Hệ thống nhận dạng chữ viết tay tiếng Việt",
        "Thành công là khi bố và con trai có dũng khí bước vào bếp, nấu những món ăn mẹ thích",
        "Việt Nam đổi mới và phát triển kinh tế xã hội trong thời đại mới.",
        "Trường Đại học Công nghệ Thông tin — ĐHQG TP.HCM năm 2026.",
        "Đắk Lắk, Quảng Ngãi, Thừa Thiên Huế, Hải Phòng, Cần Thơ.",
        "Phân tích dữ liệu lớn và Trí tuệ nhân tạo ứng dụng.",
        "Số 123/45 đường Nguyễn Huệ, Quận 1 (tầng 8, phòng 802).",
    ]
    rng = np.random.default_rng(2026)
    items: List[Tuple[Image.Image, str]] = []
    for i, text in enumerate(phrases):
        for variant in range(2):
            fpath = fonts[(i * 2 + variant) % len(fonts)]
            fsize = 34 if variant == 0 else 44
            font = ImageFont.truetype(fpath, fsize)
            bg = (255, 255, 255) if variant == 0 else (242, 242, 240)
            fg = (10, 10, 10) if variant == 0 else (20, 40, 110)
            probe = Image.new("RGB", (16, 16), bg)
            bbox = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            img = Image.new("RGB", (tw + 32, th + 24), bg)
            ImageDraw.Draw(img).text((16 - bbox[0], 12 - bbox[1]), text, fill=fg, font=font)
            items.append((img, text))
    return items


@torch.no_grad()
def evaluate_vietocr_model(
    model: nn.Module,
    vocab: Any,
    samples: List[Tuple[Image.Image, str]],
    device: torch.device,
    desc: str = "Eval",
) -> Tuple[float, float, float]:
    """Đánh giá CER, WER và Exact Match của mô hình VietOCR trên danh sách (PIL Image, text)."""
    model.eval()
    gts: List[str] = []
    prs: List[str] = []

    for pil_img, gt in tqdm(samples, desc=desc, leave=False):
        arr = process_pil_for_vietocr(pil_img)
        tensor = torch.from_numpy(arr).unsqueeze(0).to(device)
        sent, _ = translate(tensor, model, max_seq_length=128)
        pred = vocab.decode(sent[0].tolist()).strip()
        gts.append(gt)
        prs.append(pred)

    cer = compute_cer(gts, prs)["cer"]
    wer = compute_wer(gts, prs)["wer"]
    exact = sum(g == p for g, p in zip(gts, prs)) / max(len(gts), 1)
    return cer, wer, exact


def plot_vietocr_finetune_history(history: Dict[str, Any], out_path: Path) -> Path:
    """Vẽ biểu đồ quá trình fine-tune VietOCR (Loss + CER viết tay + CER chữ đánh máy)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    train_eps = history["train_epochs"]
    eval_eps = history["eval_epochs"]

    axes[0].plot(train_eps, history["train_loss"], marker="o", color="#2E86AB", label="Train CE Loss")
    axes[0].set_title("Train Cross-Entropy Loss (VietOCR Fine-tune)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(
        eval_eps, [v * 100 for v in history["val_hw_cer"]], marker="o", color="#D95F02", label="Val Chữ viết tay CER (%)"
    )
    axes[1].plot(
        eval_eps, [v * 100 for v in history["val_typed_cer"]], marker="s", color="#1B9E77", label="Benchmark Chữ đánh máy CER (%)"
    )
    axes[1].set_title("So sánh CER hai miền (Epoch 0 = Pretrained gốc)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("CER (%) — Thấp hơn là tốt hơn")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    plt.suptitle("Fine-tune VietOCR Handwriting (best_ep11.pth + Mixed Replay)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_vietocr_finetune(
    epochs: int = 8,
    batch_size: int = 16,
    grad_accum: int = 2,
    cnn_lr: float = 3e-5,
    transformer_lr: float = 1e-4,
    num_synthetic: int = 2500,
    val_hw_subset: int = 200,
    save_dir: str = "models/vietocr_finetuned",
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Chạy toàn bộ quy trình fine-tune VietOCR Mixed Replay và đánh giá đối chứng trên tập Test."""
    proj_cfg = load_config(config_path)
    set_seed(int(proj_cfg["project"]["seed"]))

    out_dir = resolve_path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = resolve_path(proj_cfg["training"]["log_dir"]) / "finetune_vietocr.log"
    logger = setup_logger("finetune_vietocr", log_file=log_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    # 1. Nạp checkpoint pretrained best_ep11.pth
    pretrained_path = hf_hub_download(
        PRETRAINED_REPO, filename=PRETRAINED_FILE, local_dir=str(out_dir)
    )
    v_cfg = Cfg.load_config_from_name("vgg_transformer")
    v_cfg["cnn"]["pretrained"] = False
    v_cfg["device"] = str(device)
    model, vocab = build_model(v_cfg)

    raw_sd = torch.load(pretrained_path, map_location="cpu", weights_only=False)
    state_dict = raw_sd["state_dict"] if isinstance(raw_sd, dict) and "state_dict" in raw_sd else raw_sd
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())

    # 2. Chuẩn bị Dataset Mixed Replay + 2 bộ Validation (Chữ viết tay thật + Chữ đánh máy)
    splits_path = resolve_path(proj_cfg["data"]["metadata_dir"]) / "splits.json"
    fonts = discover_available_fonts()
    logger.info("Đã phát hiện %d font chữ tiếng Việt trên máy.", len(fonts))

    train_ds = MixedVietOCRDataset(
        splits_json_path=splits_path,
        vocab=vocab,
        fonts=fonts,
        num_synthetic=num_synthetic,
        seed=int(proj_cfg["project"]["seed"]),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=VietOCRCollateFn(pad_id=vocab.pad, mask_token_id=3, mlm_prob=0.05),
    )

    manifest = load_json(splits_path)
    hf_ds = load_from_disk(manifest["local_arrow_dir"])
    if isinstance(hf_ds, Dataset):
        hf_ds = DatasetDict({"train": hf_ds})
    img_col, txt_col = manifest["image_column"], manifest["text_column"]

    val_refs = manifest["splits"]["val"][:val_hw_subset]
    val_hw_samples = [
        (
            hf_ds[r["hf_split"]][r["index"]][img_col].convert("RGB"),
            unicodedata.normalize("NFC", str(hf_ds[r["hf_split"]][r["index"]][txt_col])).strip(),
        )
        for r in val_refs
    ]
    val_typed_samples = build_fixed_typed_benchmark(fonts)

    test_refs = manifest["splits"]["test"]
    test_hw_samples = [
        (
            hf_ds[r["hf_split"]][r["index"]][img_col].convert("RGB"),
            unicodedata.normalize("NFC", str(hf_ds[r["hf_split"]][r["index"]][txt_col])).strip(),
        )
        for r in test_refs
    ]

    # 3. Đo mốc Baseline (Epoch 0 — ngay trước khi fine-tune)
    base_hw_cer, base_hw_wer, base_hw_ex = evaluate_vietocr_model(
        model, vocab, val_hw_samples, device, desc="Baseline Val HW"
    )
    base_ty_cer, base_ty_wer, _ = evaluate_vietocr_model(
        model, vocab, val_typed_samples, device, desc="Baseline Val Typed"
    )
    best_score = 0.75 * base_hw_cer + 0.25 * base_ty_cer
    logger.info(
        "=== MỐC TRƯỚC FINE-TUNE (Epoch 0 — best_ep11.pth gốc) ===\n"
        "  Val Viết tay (%d mẫu): CER=%.2f%% | WER=%.2f%% | Exact=%.2f%%\n"
        "  Val Chữ đánh máy (%d mẫu): CER=%.2f%% | WER=%.2f%% | Score=%.4f",
        len(val_hw_samples),
        base_hw_cer * 100,
        base_hw_wer * 100,
        base_hw_ex * 100,
        len(val_typed_samples),
        base_ty_cer * 100,
        base_ty_wer * 100,
        best_score,
    )

    # 4. Discriminative Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        [
            {"params": model.cnn.parameters(), "lr": cnn_lr},
            {"params": model.transformer.parameters(), "lr": transformer_lr},
        ],
        weight_decay=1e-4,
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[cnn_lr, transformer_lr],
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
        anneal_strategy="cos",
        div_factor=5.0,
        final_div_factor=50.0,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad, label_smoothing=0.05)

    history: Dict[str, Any] = {
        "base_model": f"{PRETRAINED_REPO}/{PRETRAINED_FILE}",
        "parameters": total_params,
        "train_real_samples": train_ds.num_real,
        "train_synth_samples": train_ds.num_synth,
        "train_epochs": [],
        "train_loss": [],
        "eval_epochs": [0],
        "val_hw_cer": [round(base_hw_cer, 5)],
        "val_hw_wer": [round(base_hw_wer, 5)],
        "val_typed_cer": [round(base_ty_cer, 5)],
        "composite_score": [round(best_score, 5)],
        "best_epoch": 0,
        "total_training_time_sec": 0.0,
    }

    # Lưu sẵn bản gốc phòng trường hợp cần đối chiếu
    best_path = out_dir / "best_vietocr.pth"
    torch.save(model.state_dict(), best_path)

    logger.info(
        "Bắt đầu Fine-tune VietOCR Mixed Replay (%d thật + %d chữ in = %d dòng/epoch) | "
        "Epochs=%d | Batch=%d×%d=%d | LR_CNN=%.1e | LR_Trans=%.1e | Device=%s",
        train_ds.num_real,
        train_ds.num_synth,
        len(train_ds),
        epochs,
        batch_size,
        grad_accum,
        batch_size * grad_accum,
        cnn_lr,
        transformer_lr,
        device,
    )

    t_total_0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        n_batches = 0
        pbar = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            desc=f"VietOCR FT Epoch {epoch:02d}/{epochs:02d}",
            leave=False,
        )
        for step, batch in pbar:
            imgs = batch["img"].to(device, non_blocking=True)
            tgt_in = batch["tgt_input"].to(device, non_blocking=True)
            tgt_out = batch["tgt_output"].to(device, non_blocking=True)
            pad_mask = batch["tgt_padding_mask"].to(device, non_blocking=True)

            logits = model(imgs, tgt_in, pad_mask)  # (B, T, V)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            (loss / grad_accum).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                try:
                    scheduler.step()
                except ValueError:
                    pass

            running_loss += float(loss.item())
            n_batches += 1
            if step % 30 == 0 or step == len(train_loader):
                pbar.set_postfix(loss=f"{running_loss / max(n_batches, 1):.4f}")

        avg_loss = running_loss / max(n_batches, 1)
        val_hw_cer, val_hw_wer, val_hw_ex = evaluate_vietocr_model(
            model, vocab, val_hw_samples, device, desc=f"Val HW Ep{epoch}"
        )
        val_ty_cer, val_ty_wer, _ = evaluate_vietocr_model(
            model, vocab, val_typed_samples, device, desc=f"Val Typed Ep{epoch}"
        )
        score = 0.75 * val_hw_cer + 0.25 * val_ty_cer
        ep_sec = time.perf_counter() - ep_t0
        vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0

        history["train_epochs"].append(epoch)
        history["train_loss"].append(round(avg_loss, 5))
        history["eval_epochs"].append(epoch)
        history["val_hw_cer"].append(round(val_hw_cer, 5))
        history["val_hw_wer"].append(round(val_hw_wer, 5))
        history["val_typed_cer"].append(round(val_ty_cer, 5))
        history["composite_score"].append(round(score, 5))
        history["total_training_time_sec"] = round(time.perf_counter() - t_total_0, 2)

        is_best = score < best_score
        if is_best:
            best_score = score
            history["best_epoch"] = epoch
            torch.save(model.state_dict(), best_path)

        torch.save(model.state_dict(), out_dir / "last_vietocr.pth")
        save_json(history, out_dir / "finetune_history.json")

        star = " ★ BEST" if is_best else ""
        logger.info(
            "Epoch %02d/%02d | Loss: %.4f | Val Viết tay CER: %.2f%% (WER %.2f%%) | "
            "Val Chữ in CER: %.2f%% | Score: %.4f | %.1fs | VRAM: %.0fMB%s",
            epoch,
            epochs,
            avg_loss,
            val_hw_cer * 100,
            val_hw_wer * 100,
            val_ty_cer * 100,
            score,
            ep_sec,
            vram_mb,
            star,
        )

    # 5. Đánh giá cuối cùng bằng Best Checkpoint trên toàn bộ 201 mẫu Test chính thức + Bộ chữ đánh máy
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    t_eval_0 = time.perf_counter()
    test_cer, test_wer, test_exact = evaluate_vietocr_model(
        model, vocab, test_hw_samples, device, desc="Final Test HW (201)"
    )
    eval_ms = (time.perf_counter() - t_eval_0) / max(len(test_hw_samples), 1) * 1000.0
    final_ty_cer, final_ty_wer, final_ty_ex = evaluate_vietocr_model(
        model, vocab, val_typed_samples, device, desc="Final Test Typed"
    )

    plot_path = resolve_path(proj_cfg["training"]["plot_dir"]) / "training_curves_vietocr_ft.png"
    plot_vietocr_finetune_history(history, plot_path)

    final_report = {
        "model_name": "VietOCR Handwriting Fine-tuned (Mixed Replay)",
        "base_checkpoint": f"{PRETRAINED_REPO}/{PRETRAINED_FILE}",
        "saved_weights": str(best_path),
        "best_epoch": history["best_epoch"],
        "parameters": total_params,
        "total_training_time_sec": history["total_training_time_sec"],
        "test_handwriting_201": {
            "cer": round(test_cer, 5),
            "wer": round(test_wer, 5),
            "exact_line_accuracy": round(test_exact, 5),
            "ms_per_line": round(eval_ms, 2),
        },
        "benchmark_typed_16": {
            "cer": round(final_ty_cer, 5),
            "wer": round(final_ty_wer, 5),
            "exact_line_accuracy": round(final_ty_ex, 5),
        },
        "plot_path": str(plot_path),
    }
    report_path = save_json(
        final_report,
        resolve_path(proj_cfg["training"]["prediction_dir"]) / "vietocr_finetuned_report.json",
    )
    logger.info(
        "=== KẾT QUẢ CUỐI CÙNG VIETOCR FINE-TUNED (Best Epoch %d) ===\n"
        "  Tập Test Viết tay thật (201 dòng): CER = %.2f%% | WER = %.2f%% | Exact = %.2f%% | %.1f ms/dòng\n"
        "  Bộ kiểm thử Chữ đánh máy (16 dòng): CER = %.2f%% | WER = %.2f%% | Exact = %.2f%%\n"
        "  Báo cáo: %s | Biểu đồ: %s",
        history["best_epoch"],
        test_cer * 100,
        test_wer * 100,
        test_exact * 100,
        eval_ms,
        final_ty_cer * 100,
        final_ty_wer * 100,
        final_ty_ex * 100,
        report_path,
        plot_path,
    )
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune VietOCR Handwriting (Mixed Replay).")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--cnn-lr", type=float, default=3e-5)
    parser.add_argument("--transformer-lr", type=float, default=1e-4)
    parser.add_argument("--num-synthetic", type=int, default=2500)
    parser.add_argument("--save-dir", type=str, default="models/vietocr_finetuned")
    args = parser.parse_args()

    run_vietocr_finetune(
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        cnn_lr=args.cnn_lr,
        transformer_lr=args.transformer_lr,
        num_synthetic=args.num_synthetic,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
