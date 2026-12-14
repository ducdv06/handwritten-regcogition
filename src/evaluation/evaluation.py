"""Module đánh giá chất lượng nhận dạng chữ viết tay tiếng Việt (CER, WER, Confusion Matrix & Phân tích lỗi).

Đáp ứng đầy đủ Mục 9:
- Tính chính xác CER = (S + D + I) / N và WER = (S + D + I) / N bằng quy hoạch động Levenshtein.
- Phân tích chuyên sâu lỗi mất dấu / sai dấu tiếng Việt (so sánh không dấu vs có dấu).
- Thống kê các cặp ký tự bị nhầm nhiều nhất và vẽ Confusion Matrix cho Top ký tự hay nhầm.
- Xuất mẫu dự đoán đúng hoàn toàn & mẫu nhận dạng sai tiêu biểu để phân tích định tính.
- Tổng hợp bảng so sánh nhiều mô hình (Model | CER | WER | Training Time | Parameters).
"""

from __future__ import annotations

import argparse
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.dataloader import create_dataloaders
from src.models.model_loader import load_trained_model
from src.utils import load_config, resolve_path, save_json, setup_logger

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def levenshtein_alignment(
    ref: Sequence[str], hyp: Sequence[str]
) -> Tuple[int, int, int, List[Tuple[str, str, str]]]:
    """Tính khoảng cách chỉnh sửa (S, D, I) và truy vết chi tiết từng phép biến đổi.

    Returns:
        (substitutions, deletions, insertions, ops)
        Trong đó mỗi phần tử trong `ops` có dạng (op_type, ref_token, hyp_token):
          - ("equal", r, h)
          - ("sub", r, h)
          - ("del", r, "")
          - ("ins", "", h)
    """
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0=eq, 1=sub, 2=del, 3=ins

    for i in range(1, n + 1):
        dp[i, 0] = i
        bt[i, 0] = 2
    for j in range(1, m + 1):
        dp[0, j] = j
        bt[0, j] = 3

    for i in range(1, n + 1):
        r_i = ref[i - 1]
        for j in range(1, m + 1):
            h_j = hyp[j - 1]
            if r_i == h_j:
                dp[i, j] = dp[i - 1, j - 1]
                bt[i, j] = 0
            else:
                cost_sub = dp[i - 1, j - 1] + 1
                cost_del = dp[i - 1, j] + 1
                cost_ins = dp[i, j - 1] + 1
                best = cost_sub
                op = 1
                if cost_del < best:
                    best = cost_del
                    op = 2
                if cost_ins < best:
                    best = cost_ins
                    op = 3
                dp[i, j] = best
                bt[i, j] = op

    # Truy vết ngược
    ops: List[Tuple[str, str, str]] = []
    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i, j]
        if op == 0:
            ops.append(("equal", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif op == 1:
            ops.append(("sub", ref[i - 1], hyp[j - 1]))
            subs += 1
            i -= 1
            j -= 1
        elif op == 2:
            ops.append(("del", ref[i - 1], ""))
            dels += 1
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            ins += 1
            j -= 1

    ops.reverse()
    return subs, dels, ins, ops


def strip_vietnamese_diacritics(text: str) -> str:
    """Loại bỏ toàn bộ dấu thanh và dấu phụ tiếng Việt để tách riêng lỗi mất dấu vs lỗi chữ cái gốc."""
    nfc = unicodedata.normalize("NFC", text)
    nfd = unicodedata.normalize("NFD", nfc)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def compute_cer(
    references: Sequence[str], hypotheses: Sequence[str]
) -> Dict[str, Any]:
    """Tính Character Error Rate tổng thể: CER = (S + D + I) / N."""
    total_s = total_d = total_i = total_n = 0
    for ref, hyp in zip(references, hypotheses):
        r = unicodedata.normalize("NFC", str(ref))
        h = unicodedata.normalize("NFC", str(hyp))
        s, d, ins, _ = levenshtein_alignment(list(r), list(h))
        total_s += s
        total_d += d
        total_i += ins
        total_n += len(r)
    cer = (total_s + total_d + total_i) / max(total_n, 1)
    return {
        "cer": float(cer),
        "substitutions": int(total_s),
        "deletions": int(total_d),
        "insertions": int(total_i),
        "total_chars": int(total_n),
    }


def compute_wer(
    references: Sequence[str], hypotheses: Sequence[str]
) -> Dict[str, Any]:
    """Tính Word Error Rate tổng thể: WER = (S + D + I) / N."""
    total_s = total_d = total_i = total_n = 0
    for ref, hyp in zip(references, hypotheses):
        r_words = unicodedata.normalize("NFC", str(ref)).split()
        h_words = unicodedata.normalize("NFC", str(hyp)).split()
        s, d, ins, _ = levenshtein_alignment(r_words, h_words)
        total_s += s
        total_d += d
        total_i += ins
        total_n += len(r_words)
    wer = (total_s + total_d + total_i) / max(total_n, 1)
    return {
        "wer": float(wer),
        "substitutions": int(total_s),
        "deletions": int(total_d),
        "insertions": int(total_i),
        "total_words": int(total_n),
    }


def analyze_vietnamese_errors(
    references: Sequence[str], hypotheses: Sequence[str]
) -> Dict[str, Any]:
    """Phân tích chuyên sâu lỗi: mất/sai dấu tiếng Việt, nhầm hoa/thường, nhầm ký tự và confusion pairs."""
    sub_pairs: Counter = Counter()
    diacritic_only_sub = 0
    case_only_sub = 0
    base_letter_sub = 0
    total_subs = 0
    total_dels = 0
    total_ins = 0
    deleted_chars: Counter = Counter()
    inserted_chars: Counter = Counter()
    diacritic_error_pairs: Counter = Counter()

    # So sánh CER có dấu vs CER sau khi bỏ dấu
    cer_with_diacritics = compute_cer(references, hypotheses)["cer"]
    cer_no_diacritics = compute_cer(
        [strip_vietnamese_diacritics(r) for r in references],
        [strip_vietnamese_diacritics(h) for h in hypotheses],
    )["cer"]

    exact_line_matches = 0
    exact_no_diacritic_matches = 0

    for ref, hyp in zip(references, hypotheses):
        r = unicodedata.normalize("NFC", str(ref))
        h = unicodedata.normalize("NFC", str(hyp))
        if r == h:
            exact_line_matches += 1
        if strip_vietnamese_diacritics(r) == strip_vietnamese_diacritics(h):
            exact_no_diacritic_matches += 1

        s, d, ins, ops = levenshtein_alignment(list(r), list(h))
        total_subs += s
        total_dels += d
        total_ins += ins

        for op_type, r_ch, h_ch in ops:
            if op_type == "sub":
                sub_pairs[(r_ch, h_ch)] += 1
                if r_ch.lower() == h_ch.lower():
                    case_only_sub += 1
                elif strip_vietnamese_diacritics(r_ch).lower() == strip_vietnamese_diacritics(h_ch).lower():
                    diacritic_only_sub += 1
                    diacritic_error_pairs[(r_ch, h_ch)] += 1
                else:
                    base_letter_sub += 1
            elif op_type == "del":
                deleted_chars[r_ch] += 1
            elif op_type == "ins":
                inserted_chars[h_ch] += 1

    return {
        "cer_with_diacritics": round(cer_with_diacritics, 5),
        "cer_without_diacritics": round(cer_no_diacritics, 5),
        "diacritic_cer_gap": round(max(0.0, cer_with_diacritics - cer_no_diacritics), 5),
        "exact_line_accuracy": round(exact_line_matches / max(len(references), 1), 5),
        "exact_no_diacritic_accuracy": round(exact_no_diacritic_matches / max(len(references), 1), 5),
        "substitution_breakdown": {
            "total_substitutions": total_subs,
            "diacritic_only_errors": diacritic_only_sub,
            "diacritic_error_share": round(diacritic_only_sub / max(total_subs, 1), 4),
            "case_only_errors": case_only_sub,
            "base_character_errors": base_letter_sub,
        },
        "total_deletions": total_dels,
        "total_insertions": total_ins,
        "top_confusion_pairs": [
            {"ref": r, "hyp": h, "count": cnt}
            for (r, h), cnt in sub_pairs.most_common(30)
        ],
        "top_diacritic_confusion_pairs": [
            {"ref": r, "hyp": h, "count": cnt}
            for (r, h), cnt in diacritic_error_pairs.most_common(25)
        ],
        "top_deleted_chars": [{"char": c, "count": cnt} for c, cnt in deleted_chars.most_common(15)],
        "top_inserted_chars": [{"char": c, "count": cnt} for c, cnt in inserted_chars.most_common(15)],
    }


def plot_confusion_matrix(
    references: Sequence[str],
    hypotheses: Sequence[str],
    out_path: Path,
    top_k: int = 25,
) -> Optional[Path]:
    """Vẽ Confusion Matrix tập trung vào Top K ký tự hay bị nhầm lẫn nhất (rõ ràng, không bị loãng)."""
    sub_counts: Counter = Counter()
    char_error_freq: Counter = Counter()

    for ref, hyp in zip(references, hypotheses):
        r = unicodedata.normalize("NFC", str(ref))
        h = unicodedata.normalize("NFC", str(hyp))
        _, _, _, ops = levenshtein_alignment(list(r), list(h))
        for op_type, r_ch, h_ch in ops:
            if op_type == "sub":
                sub_counts[(r_ch, h_ch)] += 1
                char_error_freq[r_ch] += 1
                char_error_freq[h_ch] += 1

    if not char_error_freq:
        return None

    selected_chars = [c for c, _ in char_error_freq.most_common(top_k)]
    labels = ["<SP>" if c == " " else c for c in selected_chars]
    idx_map = {c: i for i, c in enumerate(selected_chars)}

    mat = np.zeros((len(selected_chars), len(selected_chars)), dtype=np.int32)
    for (r_ch, h_ch), cnt in sub_counts.items():
        if r_ch in idx_map and h_ch in idx_map:
            mat[idx_map[r_ch], idx_map[h_ch]] += cnt

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        mat,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Số lần nhầm lẫn (Substitution)"},
        ax=ax,
    )
    ax.set_title(
        f"Ma trận nhầm lẫn (Substitution Confusion Matrix) — Top {len(selected_chars)} ký tự sai nhiều nhất",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Ký tự mô hình dự đoán (Predicted)")
    ax.set_ylabel("Ký tự nhãn đúng (Ground Truth)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


@torch.no_grad()
def evaluate_checkpoint(
    model_dir: str | Path,
    split: str = "test",
    decode_method: str = "greedy",
    beam_width: int = 5,
    output_prefix: str = "crnn_bilstm",
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Đánh giá đầy đủ một checkpoint trên tập val hoặc test, xuất báo cáo lỗi & confusion matrix."""
    logger = setup_logger("evaluation")
    model, encoder, _, model_cfg, meta = load_trained_model(model_dir)
    device = torch.device(meta["device"])

    # Dùng config lưu trong model_dir để đảm bảo preprocessing giống hệt lúc train
    cfg = load_config(config_path) if config_path else model_cfg
    # Giữ đồng bộ phần preprocessing từ model_cfg
    cfg["preprocessing"] = model_cfg["preprocessing"]
    _, val_loader, test_loader = create_dataloaders(cfg, encoder)
    loader = test_loader if split == "test" else val_loader

    all_refs: List[str] = []
    all_hyps: List[str] = []
    all_confs: List[float] = []
    all_hf_indices: List[int] = []

    t0 = time.perf_counter()
    for batch in tqdm(loader, desc=f"Đánh giá '{split}' ({decode_method})"):
        images = batch["images"].to(device, non_blocking=True)
        in_lens = batch["input_lengths"].cpu().tolist()
        log_probs = model(images).cpu().numpy()

        if decode_method == "beam_search":
            preds, confs = encoder.decode_beam_search(
                log_probs, input_lengths=in_lens, beam_width=beam_width, return_confidence=True
            )
        else:
            preds, confs = encoder.decode_greedy(
                log_probs, input_lengths=in_lens, return_confidence=True
            )

        all_refs.extend(batch["texts"])
        all_hyps.extend(preds)
        all_confs.extend(confs)
        all_hf_indices.extend(batch["hf_indices"])

    elapsed = time.perf_counter() - t0
    cer_res = compute_cer(all_refs, all_hyps)
    wer_res = compute_wer(all_refs, all_hyps)
    err_analysis = analyze_vietnamese_errors(all_refs, all_hyps)

    # Tính CER từng mẫu để lọc các ca đúng và sai nặng nhất
    per_sample_rows: List[Dict[str, Any]] = []
    for hf_idx, ref, hyp, conf in zip(all_hf_indices, all_refs, all_hyps, all_confs):
        s_cer = compute_cer([ref], [hyp])["cer"]
        s_wer = compute_wer([ref], [hyp])["wer"]
        diacritic_only = (
            ref != hyp
            and strip_vietnamese_diacritics(ref) == strip_vietnamese_diacritics(hyp)
        )
        per_sample_rows.append(
            {
                "hf_index": hf_idx,
                "ground_truth": ref,
                "prediction": hyp,
                "cer": round(s_cer, 4),
                "wer": round(s_wer, 4),
                "confidence": round(conf, 4),
                "exact_match": ref == hyp,
                "diacritic_only_line_error": diacritic_only,
                "char_len": len(ref),
            }
        )

    pred_df = pd.DataFrame(per_sample_rows)
    pred_dir = resolve_path(cfg["training"]["prediction_dir"])
    plot_dir = resolve_path(cfg["training"]["plot_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)

    csv_path = pred_dir / f"{output_prefix}_{split}_{decode_method}_predictions.csv"
    pred_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    cm_path = plot_confusion_matrix(
        all_refs,
        all_hyps,
        out_path=plot_dir / f"{output_prefix}_{split}_{decode_method}_confusion_matrix.png",
    )

    best_examples = pred_df.sort_values(["cer", "char_len"], ascending=[True, False]).head(10).to_dict("records")
    worst_examples = pred_df.sort_values("cer", ascending=False).head(15).to_dict("records")
    diacritic_examples = pred_df[pred_df["diacritic_only_line_error"]].head(10).to_dict("records")

    report = {
        "model_dir": str(model_dir),
        "split": split,
        "decode_method": decode_method,
        "beam_width": beam_width if decode_method == "beam_search" else 1,
        "num_samples": len(all_refs),
        "parameters": meta["parameters"],
        "checkpoint_epoch": meta["epoch"],
        "inference_time_sec": round(elapsed, 2),
        "ms_per_line": round((elapsed / max(len(all_refs), 1)) * 1000.0, 2),
        "cer": round(cer_res["cer"], 5),
        "wer": round(wer_res["wer"], 5),
        "cer_details": cer_res,
        "wer_details": wer_res,
        "error_analysis": err_analysis,
        "best_examples": best_examples,
        "worst_examples": worst_examples,
        "diacritic_only_line_examples": diacritic_examples,
        "predictions_csv": str(csv_path),
        "confusion_matrix_plot": str(cm_path) if cm_path else None,
    }

    report_path = save_json(
        report, pred_dir / f"{output_prefix}_{split}_{decode_method}_report.json"
    )
    logger.info(
        "=== ĐÁNH GIÁ %s (%s | %s) ===\n"
        "  CER = %.2f%% | WER = %.2f%% | CER không dấu = %.2f%% (khoảng chênh dấu = %.2f%%)\n"
        "  Tỷ lệ lỗi thay thế chỉ do sai dấu: %.2f%% (%d/%d)\n"
        "  Thời gian suy luận: %.2fs (%.1f ms/dòng) | Báo cáo: %s",
        output_prefix,
        split,
        decode_method,
        cer_res["cer"] * 100.0,
        wer_res["wer"] * 100.0,
        err_analysis["cer_without_diacritics"] * 100.0,
        err_analysis["diacritic_cer_gap"] * 100.0,
        err_analysis["substitution_breakdown"]["diacritic_error_share"] * 100.0,
        err_analysis["substitution_breakdown"]["diacritic_only_errors"],
        err_analysis["substitution_breakdown"]["total_substitutions"],
        elapsed,
        report["ms_per_line"],
        report_path,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá mô hình HTR trên tập val/test.")
    parser.add_argument("--model-dir", type=str, default="models/crnn", help="Thư mục chứa mô hình đã lưu")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--decode", type=str, default="greedy", choices=["greedy", "beam_search"])
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--prefix", type=str, default="crnn_bilstm")
    args = parser.parse_args()

    evaluate_checkpoint(
        model_dir=resolve_path(args.model_dir),
        split=args.split,
        decode_method=args.decode,
        beam_width=args.beam_width,
        output_prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
