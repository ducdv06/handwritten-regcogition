"""Module Phân tích và Khám phá Dữ liệu (EDA) cho bài toán HTR tiếng Việt.

Thực hiện đầy đủ Mục 4:
- Thống kê ảnh (chiều rộng, chiều cao, tỷ lệ khung hình, chế độ màu).
- Thống kê văn bản (tổng dòng, tổng từ, tổng ký tự, độ dài min/mean/median/max/p95/p99).
- Phân bố tần suất ký tự và phân tích chuyên sâu dấu thanh & dấu phụ tiếng Việt (qua Unicode NFD).
- Đánh giá định lượng điều kiện CTC theo chiều cao ảnh và max_width trước khi chọn siêu tham số.
- Xuất toàn bộ biểu đồ EDA độ phân giải cao vào outputs/plots/.
"""

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import (
    load_config,
    load_json,
    resolve_path,
    save_json,
    set_seed,
    setup_logger,
)

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")

# Mã Unicode tổ hợp cho 5 dấu thanh tiếng Việt trong dạng phân rã NFD
VIETNAMESE_TONE_MARKS = {
    "\u0301": "Sắc (´)",
    "\u0300": "Huyền (`)",
    "\u0309": "Hỏi (̉)",
    "\u0303": "Ngã (~)",
    "\u0323": "Nặng (.)",
}

# Các chữ cái có dấu phụ / chữ đặc thù của tiếng Việt (dạng chữ thường)
VIETNAMESE_SPECIAL_BASE_LETTERS = set("ăâđêôơư")

# Tập nguyên âm cơ sở tiếng Việt để đếm thanh điệu (bao gồm thanh ngang)
VIETNAMESE_BASE_VOWELS = set("aeiouyAEIOUY")


def analyze_vietnamese_diacritics(texts: List[str]) -> Dict[str, Any]:
    """Phân tích chi tiết thanh điệu, chữ có dấu phụ và ký tự tiếng Việt có dấu."""
    tone_counter: Counter = Counter()
    accented_char_counter: Counter = Counter()
    special_letter_counter: Counter = Counter()

    total_chars = 0
    total_vietnamese_accented_chars = 0
    lines_with_diacritics = 0

    for text in texts:
        nfc = unicodedata.normalize("NFC", text)
        has_diacritic = False
        for ch in nfc:
            total_chars += 1
            decomposed = unicodedata.normalize("NFD", ch)
            base_char = decomposed[0]
            combining_marks = decomposed[1:]

            # Ký tự tiếng Việt có dấu (không thuộc ASCII thuần hoặc là đ/Đ)
            if ch.lower() == "đ" or (base_char.isalpha() and len(combining_marks) > 0):
                accented_char_counter[ch] += 1
                total_vietnamese_accented_chars += 1
                has_diacritic = True

            # Đếm chữ cái đặc thù tiếng Việt (ă, â, đ, ê, ô, ơ, ư)
            if ch.lower() == "đ":
                special_letter_counter["đ / Đ"] += 1
            else:
                # Phục hồi chữ cái gốc có dấu phụ (loại bỏ dấu thanh, giữ mũ/trăng/móc)
                non_tone_marks = [m for m in combining_marks if m not in VIETNAMESE_TONE_MARKS]
                base_with_diacritic = unicodedata.normalize("NFC", base_char + "".join(non_tone_marks)).lower()
                if base_with_diacritic in VIETNAMESE_SPECIAL_BASE_LETTERS:
                    special_letter_counter[f"{base_with_diacritic} / {base_with_diacritic.upper()}"] += 1

            # Đếm 5 thanh điệu có dấu
            found_tone = False
            for mark in combining_marks:
                if mark in VIETNAMESE_TONE_MARKS:
                    tone_counter[VIETNAMESE_TONE_MARKS[mark]] += 1
                    found_tone = True
            if not found_tone and base_char in VIETNAMESE_BASE_VOWELS:
                tone_counter["Ngang (không dấu thanh)"] += 1

        if has_diacritic:
            lines_with_diacritics += 1

    return {
        "total_chars": total_chars,
        "total_accented_chars": total_vietnamese_accented_chars,
        "accented_char_ratio": round(total_vietnamese_accented_chars / max(total_chars, 1), 4),
        "lines_with_diacritics_ratio": round(lines_with_diacritics / max(len(texts), 1), 4),
        "tone_distribution": dict(tone_counter.most_common()),
        "special_letter_distribution": dict(special_letter_counter.most_common()),
        "top_accented_chars": dict(accented_char_counter.most_common(40)),
        "unique_accented_chars": len(accented_char_counter),
    }


def count_consecutive_repeats(text: str) -> int:
    """Đếm số cặp ký tự giống nhau đứng liền kề (CTC cần ít nhất 1 BLANK ở giữa)."""
    if len(text) <= 1:
        return 0
    return sum(1 for a, b in zip(text, text[1:]) if a == b)


def evaluate_ctc_feasibility(
    df: pd.DataFrame,
    heights: Tuple[int, ...] = (32, 48, 64),
    max_widths: Tuple[int, ...] = (512, 768, 1024, 1280),
    downsample_w: int = 4,
) -> List[Dict[str, Any]]:
    """Đánh giá tỷ lệ mẫu thỏa mãn điều kiện CTC (T >= L + consecutive_repeats) theo H & max_width."""
    rows: List[Dict[str, Any]] = []
    min_ctc_len = df["char_len"].values + df["consecutive_repeats"].values
    orig_w = df["width"].values.astype(np.float64)
    orig_h = df["height"].values.astype(np.float64)

    for target_h in heights:
        scaled_w = np.round(orig_w * (target_h / np.maximum(orig_h, 1.0)))
        for max_w in max_widths:
            clipped_w = np.minimum(scaled_w, max_w)
            t_steps = np.floor(clipped_w / downsample_w)
            valid_ratio = float(np.mean(t_steps >= min_ctc_len))
            clipped_ratio = float(np.mean(scaled_w > max_w))
            rows.append(
                {
                    "img_height": target_h,
                    "max_width": max_w,
                    "max_timesteps": max_w // downsample_w,
                    "ctc_valid_ratio": round(valid_ratio, 5),
                    "width_clipped_ratio": round(clipped_ratio, 5),
                    "num_ctc_violations": int(np.sum(t_steps < min_ctc_len)),
                }
            )
    return rows


def summarize_numeric(series: pd.Series) -> Dict[str, float]:
    """Tạo bảng thống kê mô tả cho một biến số."""
    return {
        "min": round(float(series.min()), 2),
        "p05": round(float(series.quantile(0.05)), 2),
        "median": round(float(series.median()), 2),
        "mean": round(float(series.mean()), 2),
        "std": round(float(series.std(ddof=0)), 2),
        "p95": round(float(series.quantile(0.95)), 2),
        "p99": round(float(series.quantile(0.99)), 2),
        "max": round(float(series.max()), 2),
    }


def _can_use_kde(df: pd.DataFrame, col: str) -> bool:
    """Chỉ bật KDE khi mọi split đều có phương sai > 0 (tránh lỗi singular matrix khi width hằng số)."""
    for _, grp in df.groupby("split"):
        if grp[col].nunique() < 3 or float(grp[col].std(ddof=0)) < 1e-6:
            return False
    return True


def plot_image_dimensions(df: pd.DataFrame, out_path: Path) -> None:
    """Vẽ 3 biểu đồ: chiều rộng, chiều cao và tỷ lệ khung hình W/H."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    sns.histplot(
        data=df, x="width", hue="split", bins=35, kde=_can_use_kde(df, "width"), ax=axes[0], element="step"
    )
    axes[0].set_title("Phân bố chiều rộng ảnh (px)", fontweight="bold")
    axes[0].set_xlabel("Chiều rộng (px)")
    axes[0].set_ylabel("Số lượng dòng")

    sns.histplot(
        data=df, x="height", hue="split", bins=40, kde=_can_use_kde(df, "height"), ax=axes[1], element="step"
    )
    axes[1].set_title("Phân bố chiều cao ảnh (px)", fontweight="bold")
    axes[1].set_xlabel("Chiều cao (px)")
    axes[1].set_ylabel("Số lượng dòng")

    sns.histplot(
        data=df,
        x="aspect_ratio",
        hue="split",
        bins=45,
        kde=_can_use_kde(df, "aspect_ratio"),
        ax=axes[2],
        element="step",
    )
    axes[2].set_title("Phân bố tỷ lệ khung hình (Width / Height)", fontweight="bold")
    axes[2].set_xlabel("Tỷ lệ khung hình (W / H)")
    axes[2].set_ylabel("Số lượng dòng")

    plt.suptitle("Phân tích kích thước hình ảnh trong bộ dữ liệu HTR tiếng Việt", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_text_lengths(df: pd.DataFrame, out_path: Path) -> None:
    """Vẽ phân bố số lượng ký tự và số lượng từ trên mỗi dòng."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    sns.histplot(data=df, x="char_len", hue="split", bins=40, kde=True, ax=axes[0], element="step")
    axes[0].axvline(df["char_len"].mean(), color="crimson", linestyle="--", label=f"TB = {df['char_len'].mean():.1f}")
    axes[0].set_title("Phân bố số lượng ký tự trên mỗi dòng", fontweight="bold")
    axes[0].set_xlabel("Số ký tự / dòng")
    axes[0].set_ylabel("Số lượng dòng")
    axes[0].legend()

    sns.histplot(data=df, x="word_len", hue="split", bins=30, kde=True, ax=axes[1], element="step")
    axes[1].axvline(df["word_len"].mean(), color="crimson", linestyle="--", label=f"TB = {df['word_len'].mean():.1f}")
    axes[1].set_title("Phân bố số lượng từ trên mỗi dòng", fontweight="bold")
    axes[1].set_xlabel("Số từ / dòng")
    axes[1].set_ylabel("Số lượng dòng")
    axes[1].legend()

    plt.suptitle("Phân bố độ dài nhãn văn bản theo từng tập dữ liệu", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_characters(char_counter: Counter, out_path: Path, top_k: int = 40) -> None:
    """Vẽ biểu đồ top ký tự xuất hiện nhiều nhất."""
    top_items = char_counter.most_common(top_k)
    labels = ["<SPACE>" if ch == " " else ch for ch, _ in top_items]
    counts = [cnt for _, cnt in top_items]

    fig, ax = plt.subplots(figsize=(15, 5.2))
    sns.barplot(x=labels, y=counts, color="#2E86AB", ax=ax)
    ax.set_title(f"Top {top_k} ký tự xuất hiện nhiều nhất trong tập huấn luyện", fontsize=13, fontweight="bold")
    ax.set_xlabel("Ký tự")
    ax.set_ylabel("Số lần xuất hiện")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_vietnamese_diacritics(diacritic_stats: Dict[str, Any], out_path: Path) -> None:
    """Vẽ phân bố 6 thanh điệu và top 30 ký tự tiếng Việt có dấu."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1, 1.8]})

    # Biểu đồ 1: Phân bố thanh điệu
    tones = diacritic_stats["tone_distribution"]
    tone_names = list(tones.keys())
    tone_counts = list(tones.values())
    sns.barplot(y=tone_names, x=tone_counts, palette="viridis", hue=tone_names, legend=False, ax=axes[0])
    axes[0].set_title("Phân bố 6 thanh điệu tiếng Việt", fontweight="bold")
    axes[0].set_xlabel("Số lần xuất hiện trên nguyên âm")
    axes[0].set_ylabel("Thanh điệu")

    # Biểu đồ 2: Top 30 ký tự có dấu
    top_acc = list(diacritic_stats["top_accented_chars"].items())[:30]
    acc_chars = [c for c, _ in top_acc]
    acc_counts = [v for _, v in top_acc]
    sns.barplot(x=acc_chars, y=acc_counts, color="#D95F02", ax=axes[1])
    axes[1].set_title("Top 30 ký tự tiếng Việt có dấu phổ biến nhất", fontweight="bold")
    axes[1].set_xlabel("Ký tự có dấu")
    axes[1].set_ylabel("Số lần xuất hiện")

    plt.suptitle("Phân tích đặc trưng dấu thanh và ký tự có dấu tiếng Việt", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_lines(
    ds: DatasetDict,
    df: pd.DataFrame,
    image_col: str,
    text_col: str,
    out_path: Path,
) -> None:
    """Hiển thị 9 ảnh mẫu đại diện (ngắn, trung bình, dài) kèm nhãn thực tế."""
    train_df = df[df["split"] == "train"].sort_values("char_len").reset_index(drop=True)
    if len(train_df) == 0:
        return
    # Chọn 3 mẫu ngắn (10%), 3 mẫu trung bình (50%), 3 mẫu dài (95%)
    quantiles = [0.05, 0.10, 0.15, 0.45, 0.50, 0.55, 0.90, 0.95, 0.98]
    chosen_rows = [train_df.iloc[min(int(q * len(train_df)), len(train_df) - 1)] for q in quantiles]

    fig, axes = plt.subplots(len(chosen_rows), 1, figsize=(15, 1.9 * len(chosen_rows)))
    for ax, row in zip(axes, chosen_rows):
        sample = ds[row["hf_split"]][int(row["hf_index"])]
        img = sample[image_col]
        text = unicodedata.normalize("NFC", str(sample[text_col])).strip()
        ax.imshow(img, cmap="gray" if img.mode == "L" else None)
        ax.set_title(
            f"Len={int(row['char_len'])} ký tự | {int(row['width'])}×{int(row['height'])} px "
            f"(AR={row['aspect_ratio']:.1f}) | Nhãn: \"{text}\"",
            fontsize=9.5,
            loc="left",
            pad=3,
        )
        ax.axis("off")

    plt.suptitle("Ảnh mẫu đại diện theo độ dài dòng (ngắn → trung bình → dài)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline EDA dựa trên splits.json đã xác minh ở bước download."""
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])

    log_file = resolve_path(cfg["training"]["log_dir"]) / "eda.log"
    logger = setup_logger("eda", log_file=log_file)

    metadata_dir = resolve_path(cfg["data"]["metadata_dir"])
    plot_dir = resolve_path(cfg["training"]["plot_dir"])
    plot_dir.mkdir(parents=True, exist_ok=True)

    splits_data = load_json(metadata_dir / "splits.json")
    dataset_info = load_json(metadata_dir / "dataset_info.json")
    local_dir = Path(splits_data["local_arrow_dir"])
    image_col = splits_data["image_column"]
    text_col = splits_data["text_column"]

    ds = load_from_disk(str(local_dir))
    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})

    records: List[Dict[str, Any]] = []
    train_texts: List[str] = []
    all_texts: List[str] = []
    train_char_counter: Counter = Counter()
    all_char_counter: Counter = Counter()
    all_word_counter: Counter = Counter()

    for split_name in ("train", "val", "test"):
        refs = splits_data["splits"].get(split_name, [])
        for ref in tqdm(refs, desc=f"EDA split '{split_name}'", leave=False):
            sample = ds[ref["hf_split"]][ref["index"]]
            img = sample[image_col]
            text = unicodedata.normalize("NFC", str(sample[text_col])).strip()
            w, h = img.size
            words = text.split()

            records.append(
                {
                    "split": split_name,
                    "hf_split": ref["hf_split"],
                    "hf_index": ref["index"],
                    "width": w,
                    "height": h,
                    "aspect_ratio": round(w / max(h, 1), 3),
                    "mode": img.mode,
                    "char_len": len(text),
                    "word_len": len(words),
                    "consecutive_repeats": count_consecutive_repeats(text),
                }
            )
            all_texts.append(text)
            all_char_counter.update(text)
            all_word_counter.update(words)
            if split_name == "train":
                train_texts.append(text)
                train_char_counter.update(text)

    df = pd.DataFrame(records)
    df.to_csv(metadata_dir / "eda_samples_table.csv", index=False, encoding="utf-8-sig")

    # Kiểm tra ký tự OOV xuất hiện trong val/test nhưng không có trong train
    val_test_chars = set(all_char_counter.keys()) - set(train_char_counter.keys())
    diacritic_stats = analyze_vietnamese_diacritics(all_texts)
    ctc_table = evaluate_ctc_feasibility(df)

    # Lưu bảng tần suất ký tự
    char_freq_rows = [
        {
            "char": ch,
            "repr": repr(ch),
            "unicode_codepoint": f"U+{ord(ch):04X}",
            "count_all": cnt,
            "count_train": train_char_counter.get(ch, 0),
        }
        for ch, cnt in all_char_counter.most_common()
    ]
    pd.DataFrame(char_freq_rows).to_csv(
        metadata_dir / "char_frequency.csv", index=False, encoding="utf-8-sig"
    )

    # Tỷ lệ ảnh/nhãn lỗi tổng thể từ bước inspection
    total_raw = sum(v["total_rows"] for v in dataset_info["split_inspections"].values())
    total_invalid = sum(v["invalid_rows"] for v in dataset_info["split_inspections"].values())

    eda_summary = {
        "dataset_name": splits_data["dataset_name"],
        "total_raw_rows": total_raw,
        "total_valid_lines": int(len(df)),
        "total_invalid_rows": total_invalid,
        "invalid_rate": round(total_invalid / max(total_raw, 1), 6),
        "split_counts": {k: int((df["split"] == k).sum()) for k in ("train", "val", "test")},
        "total_characters": int(sum(all_char_counter.values())),
        "unique_characters_all": len(all_char_counter),
        "unique_characters_train": len(train_char_counter),
        "oov_chars_in_val_test": sorted(list(val_test_chars)),
        "total_words": int(sum(all_word_counter.values())),
        "unique_words": len(all_word_counter),
        "char_length_stats": summarize_numeric(df["char_len"]),
        "word_length_stats": summarize_numeric(df["word_len"]),
        "image_width_stats": summarize_numeric(df["width"]),
        "image_height_stats": summarize_numeric(df["height"]),
        "aspect_ratio_stats": summarize_numeric(df["aspect_ratio"]),
        "image_modes": df["mode"].value_counts().to_dict(),
        "vietnamese_diacritics": diacritic_stats,
        "ctc_feasibility": ctc_table,
    }

    summary_path = save_json(eda_summary, metadata_dir / "eda_summary.json")

    # Tạo 5 biểu đồ trực quan
    plot_image_dimensions(df, plot_dir / "eda_image_dimensions.png")
    plot_text_lengths(df, plot_dir / "eda_text_length.png")
    plot_top_characters(train_char_counter, plot_dir / "eda_top_characters.png")
    plot_vietnamese_diacritics(diacritic_stats, plot_dir / "eda_vietnamese_diacritics.png")
    plot_sample_lines(ds, df, image_col, text_col, plot_dir / "eda_sample_lines.png")

    logger.info("=== KẾT QUẢ TỔNG HỢP EDA ===")
    logger.info("Tổng dòng hợp lệ: %d (train=%d, val=%d, test=%d)",
                eda_summary["total_valid_lines"],
                eda_summary["split_counts"]["train"],
                eda_summary["split_counts"]["val"],
                eda_summary["split_counts"]["test"])
    logger.info("Ký tự: tổng=%d | duy nhất(all)=%d | duy nhất(train)=%d | OOV(val/test)=%s",
                eda_summary["total_characters"],
                eda_summary["unique_characters_all"],
                eda_summary["unique_characters_train"],
                eda_summary["oov_chars_in_val_test"])
    logger.info("Từ: tổng=%d | duy nhất=%d", eda_summary["total_words"], eda_summary["unique_words"])
    logger.info("Độ dài dòng (ký tự): min=%.0f | mean=%.2f | median=%.0f | p95=%.0f | max=%.0f",
                eda_summary["char_length_stats"]["min"],
                eda_summary["char_length_stats"]["mean"],
                eda_summary["char_length_stats"]["median"],
                eda_summary["char_length_stats"]["p95"],
                eda_summary["char_length_stats"]["max"])
    logger.info("Kích thước ảnh W: min=%.0f | mean=%.1f | p95=%.0f | max=%.0f",
                eda_summary["image_width_stats"]["min"],
                eda_summary["image_width_stats"]["mean"],
                eda_summary["image_width_stats"]["p95"],
                eda_summary["image_width_stats"]["max"])
    logger.info("Kích thước ảnh H: min=%.0f | mean=%.1f | p95=%.0f | max=%.0f",
                eda_summary["image_height_stats"]["min"],
                eda_summary["image_height_stats"]["mean"],
                eda_summary["image_height_stats"]["p95"],
                eda_summary["image_height_stats"]["max"])
    logger.info("Tỷ lệ ký tự có dấu tiếng Việt: %.2f%% | Dòng chứa dấu: %.2f%%",
                diacritic_stats["accented_char_ratio"] * 100.0,
                diacritic_stats["lines_with_diacritics_ratio"] * 100.0)
    logger.info("Đã lưu báo cáo EDA tại: %s", summary_path)
    logger.info("Đã lưu 5 biểu đồ EDA vào thư mục: %s", plot_dir)
    return eda_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân tích khám phá dữ liệu (EDA) cho HTR tiếng Việt.")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn tới file config.yaml")
    args = parser.parse_args()
    run_eda(config_path=args.config)


if __name__ == "__main__":
    main()
