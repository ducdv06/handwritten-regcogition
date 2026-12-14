"""Module tiền xử lý ảnh và tăng cường dữ liệu (Data Augmentation) cho HTR tiếng Việt.

Đáp ứng đầy đủ Mục 5:
- Đọc ảnh an toàn từ đường dẫn, PIL Image hoặc numpy array (PNG, JPG, JPEG, BMP, WEBP).
- Chuyển ảnh xám (xử lý đúng kênh Alpha RGBA trên nền trắng).
- Khử nhiễu tùy chọn (Gaussian, Median, Bilateral) — cân nhắc bảo toàn dấu nhỏ tiếng Việt.
- Hiệu chỉnh độ nghiêng (Deskew) có ngưỡng bảo vệ.
- Cắt vùng chữ an toàn (Cropping) có đệm lề tránh cắt mất dấu thanh / dấu phụ.
- Chuẩn hóa chiều cao giữ nguyên tỷ lệ khung hình, giới hạn chiều rộng tối đa và padding bội số của 4.
- Chuẩn hóa cường độ pixel về [-1.0, 1.0].
- Tăng cường dữ liệu on-the-fly cho tập train: xoay nhẹ, dịch chuyển, co giãn, độ sáng, tương phản,
  nhiễu Gaussian và biến dạng đàn hồi (Elastic Distortion).
- Trực quan hóa so sánh từng bước xử lý trên mẫu ảnh thật.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import matplotlib
import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import load_config, load_json, resolve_path, set_seed, setup_logger

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ImageInput = Union[str, Path, Image.Image, np.ndarray]


@dataclass
class PreprocessConfig:
    """Cấu hình tiền xử lý ảnh dùng thống nhất giữa train, validation, test và inference."""

    img_height: int = 64
    max_width: int = 1280
    min_width: int = 32
    in_channels: int = 1
    denoise_method: str = "none"  # none | gaussian | median | bilateral
    apply_deskew: bool = False
    apply_crop: bool = True
    crop_margin_y: int = 6
    crop_margin_x: int = 10
    invert_if_dark_bg: bool = False
    normalize_mean: float = 0.5
    normalize_std: float = 0.5
    width_multiple: int = 4

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "PreprocessConfig":
        p = cfg.get("preprocessing", cfg)
        return cls(
            img_height=int(p.get("img_height", 64)),
            max_width=int(p.get("max_width", 1280)),
            min_width=int(p.get("min_width", 32)),
            in_channels=int(p.get("in_channels", 1)),
            denoise_method=str(p.get("denoise_method", "none")).lower(),
            apply_deskew=bool(p.get("apply_deskew", False)),
            apply_crop=bool(p.get("apply_crop", True)),
            crop_margin_y=int(p.get("crop_margin_y", 6)),
            crop_margin_x=int(p.get("crop_margin_x", 10)),
            invert_if_dark_bg=bool(p.get("invert_if_dark_bg", False)),
            normalize_mean=float(p.get("normalize_mean", 0.5)),
            normalize_std=float(p.get("normalize_std", 0.5)),
            width_multiple=int(p.get("width_multiple", 4)),
        )


def read_image(source: ImageInput) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Đọc ảnh an toàn từ đường dẫn, PIL.Image hoặc np.ndarray; trả về mảng RGB/Gray uint8 và metadata."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file ảnh: {path}")
        try:
            pil_img = Image.open(path)
            pil_img.load()
        except Exception as exc:
            raise ValueError(f"Không thể đọc file ảnh '{path}': {exc}") from exc
    elif isinstance(source, Image.Image):
        pil_img = source
    elif isinstance(source, np.ndarray):
        if source.size == 0:
            raise ValueError("Ảnh đầu vào (numpy array) bị rỗng.")
        arr = source.copy()
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        channels = 1 if arr.ndim == 2 else arr.shape[2]
        return arr, {
            "width": int(arr.shape[1]),
            "height": int(arr.shape[0]),
            "channels": int(channels),
            "mode": "L" if channels == 1 else ("RGBA" if channels == 4 else "RGB"),
        }
    else:
        raise TypeError(f"Kiểu dữ liệu ảnh không được hỗ trợ: {type(source)}")

    # Xử lý ảnh có kênh alpha (RGBA/LA/P có transparency) bằng cách ghép lên nền trắng
    orig_mode = pil_img.mode
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil_img = Image.alpha_composite(white_bg, rgba).convert("RGB")
    elif pil_img.mode not in ("L", "RGB"):
        pil_img = pil_img.convert("RGB")

    arr = np.asarray(pil_img)
    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Ảnh đầu vào có kích thước rỗng (0 pixel).")

    channels = 1 if arr.ndim == 2 else arr.shape[2]
    meta = {
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "channels": int(channels),
        "mode": orig_mode,
    }
    return arr, meta


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Chuyển ảnh RGB/RGBA về ảnh xám uint8 (H, W)."""
    if img.ndim == 2:
        return img.copy()
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0].copy()
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    raise ValueError(f"Số kênh màu không hợp lệ: shape={img.shape}")


def estimate_background_value(gray: np.ndarray) -> int:
    """Ước lượng mức xám nền giấy dựa trên trung vị các viền biên của ảnh."""
    top = gray[0, :]
    bottom = gray[-1, :]
    left = gray[:, 0]
    right = gray[:, -1]
    borders = np.concatenate([top, bottom, left, right])
    return int(np.median(borders))


def denoise_image(gray: np.ndarray, method: str = "none") -> np.ndarray:
    """Khử nhiễu ảnh xám theo phương pháp chỉ định.

    Nhận xét cho chữ viết tay tiếng Việt:
    - 'none': giữ nguyên 100% độ sắc nét của dấu chấm nặng (.) và dấu hỏi/ngã mảnh.
    - 'gaussian': làm mịn đều, dễ làm mờ nhẹ dấu nhỏ nếu kernel lớn (chỉ dùng ksize=3).
    - 'median': lọc nhiễu muối tiêu tốt nhưng có nguy cơ xóa mất dấu chấm nhỏ 1–2 px.
    - 'bilateral': làm mịn nền giấy trong khi giữ biên nét chữ sắc nét hơn Gaussian/Median.
    """
    m = method.lower().strip()
    if m in ("none", "", "off"):
        return gray
    if m == "gaussian":
        return cv2.GaussianBlur(gray, (3, 3), sigmaX=0.6)
    if m == "median":
        return cv2.medianBlur(gray, 3)
    if m == "bilateral":
        return cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)
    raise ValueError(f"Phương pháp khử nhiễu không hợp lệ: '{method}'")


def crop_text_region(
    gray: np.ndarray,
    margin_y: int = 6,
    margin_x: int = 10,
) -> np.ndarray:
    """Cắt vùng chứa chữ an toàn với lề đệm (margin) để không bao giờ cắt mất dấu tiếng Việt.

    Hoạt động bằng cách tách nét mực bằng ngưỡng Otsu (thích nghi với nền xám hoặc trắng).
    Nếu phát hiện vùng chữ quá nhỏ hoặc bất thường sẽ giữ nguyên ảnh gốc để bảo toàn dữ liệu.
    """
    h, w = gray.shape
    if h < 12 or w < 12:
        return gray

    # Xác định nền sáng hay nền tối dựa trên viền ảnh
    bg_val = estimate_background_value(gray)
    if bg_val >= 127:
        # Nền sáng, chữ tối -> dùng THRESH_BINARY_INV + OTSU
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Dùng phép dilation nhẹ theo trục dọc/ngang để kết nối dấu thanh rời với thân chữ,
    # nhưng vẫn kiểm tra trên toàn bộ pixel mực > 0
    ys, xs = np.where(mask > 0)
    if len(xs) < 10 or len(ys) < 10:
        return gray

    y_min = max(0, int(ys.min()) - margin_y)
    y_max = min(h, int(ys.max()) + 1 + margin_y)
    x_min = max(0, int(xs.min()) - margin_x)
    x_max = min(w, int(xs.max()) + 1 + margin_x)

    # Tránh cắt nhầm làm ảnh quá bé (nhiễu đơn điểm)
    if (y_max - y_min) < max(8, int(0.15 * h)) or (x_max - x_min) < max(12, int(0.05 * w)):
        return gray

    return gray[y_min:y_max, x_min:x_max]


def deskew_image(
    gray: np.ndarray,
    min_angle: float = 0.8,
    max_angle: float = 10.0,
) -> Tuple[np.ndarray, float]:
    """Ước lượng và hiệu chỉnh góc nghiêng của dòng chữ bằng tối đa hóa phương sai hình chiếu ngang.

    Phương pháp hình chiếu ngang (Horizontal Projection Profile Variance) an toàn cho chữ viết tay
    hơn `minAreaRect` vì không bị nhiễu bởi độ nghiêng tự nhiên của nét chữ (cursive slant).
    Chỉ xoay khi góc ước lượng nằm trong [min_angle, max_angle].
    """
    h, w = gray.shape
    if h < 16 or w < 32:
        return gray, 0.0

    # Thu nhỏ ảnh tạm để tìm góc nhanh và ổn định
    scale = min(1.0, 256.0 / max(w, 1))
    small = cv2.resize(gray, (max(16, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    best_angle = 0.0
    best_score = -1.0
    sh, sw = binary.shape
    center_s = (sw / 2.0, sh / 2.0)

    for angle in np.linspace(-max_angle, max_angle, 41):
        mat = cv2.getRotationMatrix2D(center_s, float(angle), 1.0)
        rot = cv2.warpAffine(binary, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1).astype(np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    if abs(best_angle) < min_angle:
        return gray, 0.0

    bg_val = estimate_background_value(gray)
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    corrected = cv2.warpAffine(
        gray,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_val,
    )
    return corrected, best_angle


def resize_and_pad(
    gray: np.ndarray,
    img_height: int = 64,
    max_width: int = 1280,
    min_width: int = 32,
    width_multiple: int = 4,
) -> Tuple[np.ndarray, int]:
    """Chuẩn hóa chiều cao ảnh giữ nguyên tỷ lệ khung hình, giới hạn max_width và pad bội số của 4.

    Trả về:
        - ảnh uint8 kích thước (img_height, padded_width)
        - valid_width: chiều rộng thực của vùng nội dung trước khi pad (để tính đúng input_length CTC)
    """
    h, w = gray.shape
    scale = img_height / float(max(h, 1))
    new_w = max(1, int(round(w * scale)))

    # Xử lý ảnh quá rộng: thu gọn về max_width thay vì cắt bỏ chữ ở cuối dòng
    if new_w > max_width:
        new_w = max_width

    interp = cv2.INTER_AREA if (new_w < w or img_height < h) else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (new_w, img_height), interpolation=interp)

    target_w = max(min_width, new_w)
    if width_multiple > 1:
        target_w = int(math.ceil(target_w / width_multiple) * width_multiple)
    target_w = min(max_width, target_w) if max_width % width_multiple == 0 else target_w

    if target_w > new_w:
        bg_val = estimate_background_value(resized)
        padded = np.full((img_height, target_w), bg_val, dtype=np.uint8)
        padded[:, :new_w] = resized
        return padded, new_w

    return resized, new_w


def normalize_image(
    gray: np.ndarray,
    mean: float = 0.5,
    std: float = 0.5,
) -> np.ndarray:
    """Chuẩn hóa ảnh xám uint8 (H, W) -> float32 (1, H, W) trong khoảng [-1, 1]."""
    arr = gray.astype(np.float32) / 255.0
    arr = (arr - mean) / std
    return arr[np.newaxis, :, :]


class VietnameseHTRAugmentor:
    """Tăng cường dữ liệu on-the-fly chuyên biệt cho chữ viết tay tiếng Việt.

    Chỉ dùng cho tập `train` (không bao giờ dùng cho `val`/`test`).
    Các biên độ biến đổi được giữ nhỏ có chủ đích để:
    - Bảo toàn hoàn toàn nội dung văn bản (không lật ngang/dọc, không cắt mất chữ).
    - Không làm biến dạng hay mất các dấu phụ và dấu thanh nhỏ của tiếng Việt.
    """

    def __init__(self, aug_cfg: Dict[str, Any]) -> None:
        self.enabled = bool(aug_cfg.get("enabled", True))
        self.prob = float(aug_cfg.get("prob", 0.65))
        self.max_rotation_deg = float(aug_cfg.get("max_rotation_deg", 2.0))
        self.max_translate_x = float(aug_cfg.get("max_translate_x", 0.02))
        self.max_translate_y = float(aug_cfg.get("max_translate_y", 0.04))
        self.scale_range = tuple(aug_cfg.get("scale_range", [0.95, 1.05]))
        self.brightness_range = tuple(aug_cfg.get("brightness_range", [0.85, 1.15]))
        self.contrast_range = tuple(aug_cfg.get("contrast_range", [0.85, 1.15]))
        self.gaussian_noise_std = float(aug_cfg.get("gaussian_noise_std", 0.025))
        self.elastic_prob = float(aug_cfg.get("elastic_prob", 0.20))
        self.elastic_alpha = float(aug_cfg.get("elastic_alpha", 6.0))
        self.elastic_sigma = float(aug_cfg.get("elastic_sigma", 3.0))

    def _affine_transform(self, gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Xoay nhẹ, co giãn nhẹ và dịch chuyển nhỏ với biên lặp (BORDER_REPLICATE)."""
        h, w = gray.shape
        angle = float(rng.uniform(-self.max_rotation_deg, self.max_rotation_deg))
        scale = float(rng.uniform(self.scale_range[0], self.scale_range[1]))
        tx = float(rng.uniform(-self.max_translate_x, self.max_translate_x)) * w
        ty = float(rng.uniform(-self.max_translate_y, self.max_translate_y)) * h

        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        return cv2.warpAffine(
            gray,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _elastic_distortion(self, gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Biến dạng đàn hồi nhẹ (Simard et al., 2003) mô phỏng sự biến thiên nét viết tay."""
        h, w = gray.shape
        dx = gaussian_filter(
            (rng.random((h, w)) * 2.0 - 1.0), sigma=self.elastic_sigma, mode="reflect"
        ) * self.elastic_alpha
        dy = gaussian_filter(
            (rng.random((h, w)) * 2.0 - 1.0), sigma=self.elastic_sigma, mode="reflect"
        ) * self.elastic_alpha

        x_grid, y_grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = (x_grid + dx.astype(np.float32)).astype(np.float32)
        map_y = (y_grid + dy.astype(np.float32)).astype(np.float32)
        return cv2.remap(
            gray,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _photometric_transform(self, gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Điều chỉnh độ sáng, độ tương phản và thêm nhiễu Gaussian nhẹ."""
        arr = gray.astype(np.float32) / 255.0

        # Tương phản quanh trung bình ảnh
        if rng.random() < 0.7:
            contrast = float(rng.uniform(self.contrast_range[0], self.contrast_range[1]))
            mean_val = float(arr.mean())
            arr = (arr - mean_val) * contrast + mean_val

        # Độ sáng
        if rng.random() < 0.7:
            brightness = float(rng.uniform(self.brightness_range[0], self.brightness_range[1]))
            arr = arr * brightness

        # Nhiễu Gaussian
        if rng.random() < 0.5 and self.gaussian_noise_std > 0:
            noise = rng.normal(0.0, self.gaussian_noise_std, size=arr.shape).astype(np.float32)
            arr = arr + noise

        return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)

    def __call__(
        self, gray: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        if not self.enabled:
            return gray
        gen = rng or np.random.default_rng()
        if gen.random() > self.prob:
            return gray

        out = gray
        if gen.random() < 0.75:
            out = self._affine_transform(out, gen)
        if gen.random() < self.elastic_prob:
            out = self._elastic_distortion(out, gen)
        if gen.random() < 0.75:
            out = self._photometric_transform(out, gen)
        return out


class ImagePreprocessor:
    """Pipeline tiền xử lý hoàn chỉnh dùng chung cho Dataset, Evaluation và Streamlit Inference."""

    def __init__(
        self,
        config: PreprocessConfig,
        augmentor: Optional[VietnameseHTRAugmentor] = None,
    ) -> None:
        self.config = config
        self.augmentor = augmentor

    def preprocess_to_uint8(
        self,
        source: ImageInput,
        apply_augmentation: bool = False,
        return_stages: bool = False,
    ) -> Union[Tuple[np.ndarray, int], Tuple[np.ndarray, int, Dict[str, np.ndarray]]]:
        """Thực hiện tiền xử lý tới ảnh uint8 (H, W) đã chuẩn hóa kích thước."""
        raw_img, _ = read_image(source)
        gray = to_grayscale(raw_img)
        stages: Dict[str, np.ndarray] = {"original": raw_img, "grayscale": gray}

        if self.config.invert_if_dark_bg and estimate_background_value(gray) < 100:
            gray = 255 - gray

        proc = gray
        if self.config.denoise_method != "none":
            proc = denoise_image(proc, self.config.denoise_method)
        stages["denoised"] = proc

        if self.config.apply_crop:
            proc = crop_text_region(
                proc,
                margin_y=self.config.crop_margin_y,
                margin_x=self.config.crop_margin_x,
            )
        stages["cropped"] = proc

        if self.config.apply_deskew:
            proc, _ = deskew_image(proc)
        stages["deskewed"] = proc

        resized, valid_w = resize_and_pad(
            proc,
            img_height=self.config.img_height,
            max_width=self.config.max_width,
            min_width=self.config.min_width,
            width_multiple=self.config.width_multiple,
        )
        stages["resized_padded"] = resized

        final_uint8 = resized
        if apply_augmentation and self.augmentor is not None:
            final_uint8 = self.augmentor(resized)
            stages["augmented"] = final_uint8

        if return_stages:
            return final_uint8, valid_w, stages
        return final_uint8, valid_w

    def __call__(
        self,
        source: ImageInput,
        apply_augmentation: bool = False,
    ) -> Tuple[np.ndarray, int]:
        """Trả về tensor ảnh float32 shape (1, H, W) và valid_width (px)."""
        uint8_img, valid_w = self.preprocess_to_uint8(
            source, apply_augmentation=apply_augmentation, return_stages=False
        )
        tensor = normalize_image(
            uint8_img,
            mean=self.config.normalize_mean,
            std=self.config.normalize_std,
        )
        return tensor, valid_w


def visualize_preprocessing_comparison(
    config_path: Optional[str] = None,
    sample_index: int = 12,
) -> Path:
    """Tạo biểu đồ trực quan so sánh ảnh gốc, grayscale, các bộ lọc khử nhiễu, chuẩn hóa và augmentation."""
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])
    logger = setup_logger("preprocessing")

    metadata_dir = resolve_path(cfg["data"]["metadata_dir"])
    plot_dir = resolve_path(cfg["training"]["plot_dir"])
    plot_dir.mkdir(parents=True, exist_ok=True)

    splits_data = load_json(metadata_dir / "splits.json")
    ds = load_from_disk(splits_data["local_arrow_dir"])
    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})

    ref = splits_data["splits"]["train"][sample_index]
    sample = ds[ref["hf_split"]][ref["index"]]
    raw_pil = sample[splits_data["image_column"]]
    gt_text = sample[splits_data["text_column"]]

    p_cfg = PreprocessConfig.from_dict(cfg)
    augmentor = VietnameseHTRAugmentor(cfg["augmentation"])
    preprocessor = ImagePreprocessor(p_cfg, augmentor=augmentor)

    final_u8, valid_w, stages = preprocessor.preprocess_to_uint8(
        raw_pil, apply_augmentation=False, return_stages=True
    )

    # So sánh các bộ lọc khử nhiễu trên ảnh grayscale gốc
    gray = stages["grayscale"]
    g_gauss = denoise_image(gray, "gaussian")
    g_median = denoise_image(gray, "median")
    g_bilat = denoise_image(gray, "bilateral")

    # Tạo 2 mẫu augmentation khác nhau
    rng1 = np.random.default_rng(101)
    rng2 = np.random.default_rng(202)
    aug1 = augmentor(final_u8, rng=rng1)
    aug2 = augmentor(final_u8, rng=rng2)

    items = [
        (f"1. Ảnh gốc ({gray.shape[1]}×{gray.shape[0]} px) — Nhãn: \"{gt_text}\"", gray),
        ("2. Khử nhiễu: Gaussian Blur (3×3, sigma=0.6)", g_gauss),
        ("3. Khử nhiễu: Median Blur (3×3) — lưu ý rủi ro làm mờ dấu chấm nhỏ", g_median),
        ("4. Khử nhiễu: Bilateral Filter (d=5) — giữ biên nét tốt hơn", g_bilat),
        (
            f"5. Sau Crop an toàn + Resize giữ tỷ lệ (H={p_cfg.img_height}, W={final_u8.shape[1]}, valid_w={valid_w})",
            final_u8,
        ),
        ("6. Data Augmentation — Biến thể 1 (Affine + Photometric/Elastic)", aug1),
        ("7. Data Augmentation — Biến thể 2 (Affine + Photometric/Elastic)", aug2),
    ]

    fig, axes = plt.subplots(len(items), 1, figsize=(15, 1.9 * len(items)))
    for ax, (title, im) in zip(axes, items):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.axis("off")

    plt.suptitle("So sánh trực quan từng bước tiền xử lý và Data Augmentation", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = plot_dir / "preprocessing_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Kiểm tra shape tensor đầu ra chuẩn hóa
    norm_tensor, _ = preprocessor(raw_pil, apply_augmentation=False)
    logger.info(
        "Kiểm tra tiền xử lý thành công | Tensor shape=%s | dtype=%s | min=%.3f | max=%.3f",
        tuple(norm_tensor.shape),
        norm_tensor.dtype,
        float(norm_tensor.min()),
        float(norm_tensor.max()),
    )
    logger.info("Đã lưu ảnh so sánh tiền xử lý tại: %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra và trực quan hóa module tiền xử lý ảnh.")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn config.yaml")
    parser.add_argument("--sample-index", type=int, default=12, help="Chỉ số mẫu trong tập train")
    args = parser.parse_args()
    visualize_preprocessing_comparison(config_path=args.config, sample_index=args.sample_index)


if __name__ == "__main__":
    main()
