"""Module xử lý văn bản tiếng Việt, quản lý Character Vocabulary và giải mã CTC.

Đáp ứng đầy đủ Mục 6 & Mục 7.3:
- Chuẩn hóa Unicode về dạng NFC (tránh tách ký tự gốc + dấu tổ hợp NFD gây sai từ điển).
- Xây dựng Character Vocabulary từ dữ liệu train, giữ chữ hoa/thường, nguyên âm có dấu,
  dấu thanh, khoảng trắng và dấu câu.
- Tách biệt hoàn toàn ký tự CTC BLANK (index = 0) với ký tự khoảng trắng (' ').
- Hỗ trợ encode, kiểm tra ký tự OOV, kiểm tra điều kiện độ dài CTC.
- Giải mã Greedy Decoder và Prefix Beam Search Decoder chuẩn CTC (log-space ổn định số học).
- Lưu / tải bộ từ điển dưới dạng JSON thống nhất giữa huấn luyện và suy luận.
"""

from __future__ import annotations

import argparse
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk

from src.utils import load_config, load_json, resolve_path, save_json, setup_logger


def _log_add(a: float, b: float) -> float:
    """Tính log(exp(a) + exp(b)) ổn định số học (tránh tràn hoặc mất số dấu phẩy động)."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class VietnameseTextEncoder:
    """Bộ mã hóa và giải mã ký tự tiếng Việt tương thích hoàn toàn với CTC Loss."""

    def __init__(
        self,
        chars: Sequence[str],
        blank_token: str = "<BLANK>",
        unicode_form: str = "NFC",
        preserve_case: bool = True,
        strip_whitespace: bool = True,
        collapse_spaces: bool = True,
    ) -> None:
        self.blank_token = blank_token
        self.blank_idx = 0
        self.unicode_form = unicode_form
        self.preserve_case = preserve_case
        self.strip_whitespace = strip_whitespace
        self.collapse_spaces = collapse_spaces

        # Đảm bảo không trùng lặp và giữ index 0 duy nhất cho CTC BLANK
        unique_chars: List[str] = []
        seen = set()
        for ch in chars:
            norm_ch = unicodedata.normalize(self.unicode_form, ch)
            if norm_ch == blank_token or len(norm_ch) != 1:
                continue
            if norm_ch not in seen:
                seen.add(norm_ch)
                unique_chars.append(norm_ch)

        self.idx_to_char: List[str] = [self.blank_token] + unique_chars
        self.char_to_idx: Dict[str, int] = {
            ch: idx for idx, ch in enumerate(self.idx_to_char)
        }

        # Xác minh tách biệt tuyệt đối BLANK và khoảng trắng
        if " " in self.char_to_idx:
            assert self.char_to_idx[" "] != self.blank_idx, (
                "Lỗi nghiêm trọng: khoảng trắng trùng chỉ số với CTC BLANK!"
            )

    @property
    def vocab_size(self) -> int:
        """Tổng số lớp đầu ra (bao gồm BLANK tại index 0)."""
        return len(self.idx_to_char)

    def normalize_text(self, text: str) -> str:
        """Chuẩn hóa văn bản tiếng Việt về NFC và chuẩn hóa khoảng trắng."""
        norm = unicodedata.normalize(self.unicode_form, str(text))
        if not self.preserve_case:
            norm = norm.lower()
        if self.collapse_spaces:
            norm = re.sub(r"\s+", " ", norm)
        if self.strip_whitespace:
            norm = norm.strip()
        return norm

    def encode(self, text: str) -> Tuple[List[int], List[str]]:
        """Chuyển chuỗi văn bản thành dãy chỉ số nguyên; trả về kèm danh sách ký tự OOV (nếu có)."""
        norm = self.normalize_text(text)
        indices: List[int] = []
        oov_chars: List[str] = []
        for ch in norm:
            idx = self.char_to_idx.get(ch)
            if idx is None:
                oov_chars.append(ch)
            else:
                indices.append(idx)
        return indices, oov_chars

    def encode_strict(self, text: str) -> List[int]:
        """Chuyển văn bản thành dãy chỉ số nguyên (bỏ qua ký tự OOV nếu xuất hiện trong val/test)."""
        indices, _ = self.encode(text)
        return indices

    @staticmethod
    def min_required_ctc_timesteps(encoded_indices: Sequence[int]) -> int:
        """Độ dài timestep tối thiểu T để CTC biểu diễn được chuỗi nhãn: L + số cặp ký tự liền kề trùng nhau."""
        if not encoded_indices:
            return 0
        repeats = sum(
            1 for a, b in zip(encoded_indices, encoded_indices[1:]) if a == b
        )
        return len(encoded_indices) + repeats

    def check_ctc_valid(self, input_length: int, encoded_indices: Sequence[int]) -> bool:
        """Kiểm tra điều kiện toán học của CTC: T >= L + số ký tự lặp liên tiếp."""
        return input_length >= self.min_required_ctc_timesteps(encoded_indices)

    def decode_indices(self, indices: Sequence[int], collapse_ctc: bool = True) -> str:
        """Chuyển dãy chỉ số thành chuỗi văn bản (có áp dụng quy tắc sáp nhập CTC nếu collapse_ctc=True)."""
        chars: List[str] = []
        prev_idx: Optional[int] = None
        for raw_idx in indices:
            idx = int(raw_idx)
            if collapse_ctc:
                if idx != self.blank_idx and idx != prev_idx:
                    if 0 < idx < len(self.idx_to_char):
                        chars.append(self.idx_to_char[idx])
                prev_idx = idx
            else:
                if idx != self.blank_idx and 0 < idx < len(self.idx_to_char):
                    chars.append(self.idx_to_char[idx])
        return "".join(chars)

    def decode_greedy(
        self,
        log_probs: np.ndarray,
        input_lengths: Optional[Sequence[int]] = None,
        return_confidence: bool = False,
    ) -> Union[List[str], Tuple[List[str], List[float]]]:
        """CTC Greedy Decoder cho batch log_probs shape (T, B, V).

        Lưu ý khoa học về `confidence`:
        Không coi xác suất của từng timestep riêng lẻ là độ tin cậy toàn câu.
        Ở đây tính điểm tin cậy tổng hợp theo trung bình hình học xác suất (exp(mean log-prob))
        của đường đi tối ưu (Viterbi path) trên các bước có hiệu lực; chỉ số này là ước lượng
        tương đối (heuristic path score), không phải xác suất hậu nghiệm đã hiệu chuẩn toàn câu.
        """
        if log_probs.ndim == 2:
            # Cho phép truyền vào 1 mẫu duy nhất shape (T, V)
            log_probs = log_probs[:, np.newaxis, :]

        t_max, batch_size, _ = log_probs.shape
        pred_indices = np.argmax(log_probs, axis=-1)  # (T, B)
        max_log_probs = np.max(log_probs, axis=-1)    # (T, B)

        decoded_texts: List[str] = []
        confidences: List[float] = []

        for b in range(batch_size):
            valid_t = int(input_lengths[b]) if input_lengths is not None else t_max
            valid_t = max(1, min(valid_t, t_max))
            seq = pred_indices[:valid_t, b]
            text = self.decode_indices(seq.tolist(), collapse_ctc=True)
            decoded_texts.append(text)

            if return_confidence:
                # Trung bình hình học xác suất theo bước hợp lệ (được chuẩn hóa theo độ dài)
                avg_log_p = float(np.mean(max_log_probs[:valid_t, b]))
                confidences.append(float(math.exp(max(avg_log_p, -50.0))))

        if return_confidence:
            return decoded_texts, confidences
        return decoded_texts

    def decode_beam_search_single(
        self,
        log_probs_single: np.ndarray,
        beam_width: int = 5,
        top_k_per_step: int = 12,
    ) -> Tuple[str, float]:
        """CTC Prefix Beam Search cho 1 mẫu (T, V) sử dụng log-space để cộng gộp các đường đi đồng nghĩa.

        Khác với Greedy chỉ chọn argmax từng timestep, Prefix Beam Search cộng tổng xác suất
        của mọi đường đi khác nhau (khác vị trí BLANK / lặp ký tự) nhưng sáp nhập thành CÙNG một chuỗi.
        """
        t_len, vocab_size = log_probs_single.shape
        top_k = min(top_k_per_step, vocab_size)

        # beams[prefix] = (log_prob_ending_with_blank, log_prob_ending_with_non_blank)
        beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}

        for t in range(t_len):
            step_lp = log_probs_single[t]
            # Luôn giữ BLANK + top_k ký tự có xác suất cao nhất ở timestep t để tăng tốc
            top_indices = np.argpartition(step_lp, -top_k)[-top_k:]
            cand_indices = set(int(i) for i in top_indices)
            cand_indices.add(self.blank_idx)

            next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = defaultdict(
                lambda: (-math.inf, -math.inf)
            )

            for prefix, (p_b, p_nb) in beams.items():
                p_total = _log_add(p_b, p_nb)
                last_char = prefix[-1] if prefix else None

                for c in cand_indices:
                    lp_c = float(step_lp[c])
                    if c == self.blank_idx:
                        nb_b, nb_nb = next_beams[prefix]
                        next_beams[prefix] = (_log_add(nb_b, p_total + lp_c), nb_nb)
                    else:
                        if c == last_char:
                            # Lặp cùng ký tự không có BLANK ở giữa -> giữ nguyên prefix
                            cur_b, cur_nb = next_beams[prefix]
                            next_beams[prefix] = (cur_b, _log_add(cur_nb, p_nb + lp_c))
                            # Lặp cùng ký tự sau BLANK -> mở rộng prefix thêm c
                            new_prefix = prefix + (c,)
                            np_b, np_nb = next_beams[new_prefix]
                            next_beams[new_prefix] = (np_b, _log_add(np_nb, p_b + lp_c))
                        else:
                            new_prefix = prefix + (c,)
                            np_b, np_nb = next_beams[new_prefix]
                            next_beams[new_prefix] = (np_b, _log_add(np_nb, p_total + lp_c))

            # Cắt tỉa giữ top `beam_width` ứng viên tốt nhất
            sorted_beams = sorted(
                next_beams.items(),
                key=lambda item: _log_add(item[1][0], item[1][1]),
                reverse=True,
            )[:beam_width]
            beams = dict(sorted_beams)

        best_prefix, (best_b, best_nb) = max(
            beams.items(), key=lambda item: _log_add(item[1][0], item[1][1])
        )
        best_log_prob = _log_add(best_b, best_nb)
        # Chuẩn hóa theo độ dài T -> điểm tự tin tương đối trên (0, 1]
        norm_conf = float(math.exp(max(best_log_prob / max(t_len, 1), -50.0)))
        decoded_text = "".join(self.idx_to_char[i] for i in best_prefix if 0 < i < len(self.idx_to_char))
        return decoded_text, norm_conf

    def decode_beam_search(
        self,
        log_probs: np.ndarray,
        input_lengths: Optional[Sequence[int]] = None,
        beam_width: int = 5,
        return_confidence: bool = False,
    ) -> Union[List[str], Tuple[List[str], List[float]]]:
        """Giải mã batch (T, B, V) bằng Prefix Beam Search."""
        if log_probs.ndim == 2:
            log_probs = log_probs[:, np.newaxis, :]
        t_max, batch_size, _ = log_probs.shape

        texts: List[str] = []
        confs: List[float] = []
        for b in range(batch_size):
            valid_t = int(input_lengths[b]) if input_lengths is not None else t_max
            valid_t = max(1, min(valid_t, t_max))
            txt, conf = self.decode_beam_search_single(
                log_probs[:valid_t, b, :], beam_width=beam_width
            )
            texts.append(txt)
            confs.append(conf)

        if return_confidence:
            return texts, confs
        return texts

    @classmethod
    def build_from_texts(
        cls,
        texts: Iterable[str],
        blank_token: str = "<BLANK>",
        unicode_form: str = "NFC",
        preserve_case: bool = True,
        strip_whitespace: bool = True,
        collapse_spaces: bool = True,
    ) -> "VietnameseTextEncoder":
        """Xây dựng từ điển ký tự từ tập văn bản train (sắp xếp ổn định theo mã Unicode)."""
        dummy = cls(
            chars=[],
            blank_token=blank_token,
            unicode_form=unicode_form,
            preserve_case=preserve_case,
            strip_whitespace=strip_whitespace,
            collapse_spaces=collapse_spaces,
        )
        char_set = set()
        for t in texts:
            norm = dummy.normalize_text(t)
            char_set.update(norm)

        sorted_chars = sorted(char_set)
        return cls(
            chars=sorted_chars,
            blank_token=blank_token,
            unicode_form=unicode_form,
            preserve_case=preserve_case,
            strip_whitespace=strip_whitespace,
            collapse_spaces=collapse_spaces,
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Lưu từ điển và cấu hình mã hóa thành file JSON UTF-8."""
        payload = {
            "vocab_size": self.vocab_size,
            "blank_token": self.blank_token,
            "blank_idx": self.blank_idx,
            "unicode_form": self.unicode_form,
            "preserve_case": self.preserve_case,
            "strip_whitespace": self.strip_whitespace,
            "collapse_spaces": self.collapse_spaces,
            "chars": self.idx_to_char[1:],
            "idx_to_char": {str(i): c for i, c in enumerate(self.idx_to_char)},
            "char_to_idx": self.char_to_idx,
        }
        return save_json(payload, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "VietnameseTextEncoder":
        """Nạp lại bộ mã hóa giống hệt lúc huấn luyện từ file vocab.json."""
        data = load_json(path)
        return cls(
            chars=data["chars"],
            blank_token=data.get("blank_token", "<BLANK>"),
            unicode_form=data.get("unicode_form", "NFC"),
            preserve_case=bool(data.get("preserve_case", True)),
            strip_whitespace=bool(data.get("strip_whitespace", True)),
            collapse_spaces=bool(data.get("collapse_spaces", True)),
        )


def build_and_save_vocab(config_path: Optional[str] = None) -> VietnameseTextEncoder:
    """Xây dựng vocab từ tập train trong splits.json, kiểm tra OOV trên val/test và lưu vocab.json."""
    cfg = load_config(config_path)
    logger = setup_logger("text_encoder")

    metadata_dir = resolve_path(cfg["data"]["metadata_dir"])
    splits_data = load_json(metadata_dir / "splits.json")
    ds = load_from_disk(splits_data["local_arrow_dir"])
    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})

    text_col = splits_data["text_column"]
    train_texts = [
        ds[ref["hf_split"]][ref["index"]][text_col]
        for ref in splits_data["splits"]["train"]
    ]

    text_cfg = cfg["text"]
    encoder = VietnameseTextEncoder.build_from_texts(
        texts=train_texts,
        blank_token=text_cfg.get("blank_token", "<BLANK>"),
        unicode_form=text_cfg.get("unicode_form", "NFC"),
        preserve_case=bool(text_cfg.get("preserve_case", True)),
        strip_whitespace=bool(text_cfg.get("strip_whitespace", True)),
        collapse_spaces=bool(text_cfg.get("collapse_spaces", True)),
    )

    vocab_path = resolve_path(cfg["training"]["save_dir"]) / "vocab.json"
    encoder.save(vocab_path)

    # Kiểm tra OOV trên val và test
    for split_name in ("val", "test"):
        oov_found = set()
        for ref in splits_data["splits"].get(split_name, []):
            txt = ds[ref["hf_split"]][ref["index"]][text_col]
            _, oov = encoder.encode(txt)
            oov_found.update(oov)
        logger.info("Kiểm tra OOV trên tập '%s': %s", split_name, sorted(list(oov_found)))

    # Kiểm tra round-trip NFC + BLANK vs SPACE + ký tự lặp liên tiếp
    test_phrases = [
        "Tiếng Việt có dấu: ệ, ổ, ữ, ắ, ự, Đ, đ",
        "Trường Sơn — năm 2026 (số 1100, oo, nn)",
        # Test chuỗi NFD phân rã phải được chuẩn hóa về NFC
        unicodedata.normalize("NFD", "Việt Nam đổi mới"),
    ]
    for phrase in test_phrases:
        ids, oov = encoder.encode(phrase)
        # Mô phỏng chuỗi đầu ra CTC có chèn BLANK và lặp timestep
        ctc_sim: List[int] = []
        for idx in ids:
            ctc_sim.extend([encoder.blank_idx, idx, idx])
        ctc_sim.append(encoder.blank_idx)
        decoded = encoder.decode_indices(ctc_sim, collapse_ctc=True)
        expected = encoder.normalize_text(phrase)
        if not oov:
            assert decoded == expected, f"Round-trip lỗi: '{decoded}' != '{expected}'"

    logger.info(
        "Đã xây dựng và lưu từ điển tại %s | vocab_size=%d (gồm BLANK=%d, space_idx=%s)",
        vocab_path,
        encoder.vocab_size,
        encoder.blank_idx,
        encoder.char_to_idx.get(" "),
    )
    return encoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Xây dựng và kiểm thử bộ mã hóa văn bản tiếng Việt.")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn config.yaml")
    args = parser.parse_args()
    build_and_save_vocab(config_path=args.config)


if __name__ == "__main__":
    main()
