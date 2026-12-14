"""Module Huấn luyện Học thêm (Incremental Fine-tuning với Experience Replay) cho cả CRNN và VietOCR.

Nguyên lý kỹ thuật chống quên chữ cũ (Catastrophic Forgetting):
- Khi người dùng sửa sai vài dòng chữ lạ (1 đến vài chục mẫu), nếu chỉ train riêng trên các mẫu mới này
  thì mô hình sẽ học vẹt và làm hỏng khả năng nhận dạng các kiểu chữ trước đó.
- Module này trộn mẫu mới của người dùng (có nhân bản nhẹ + augmentation biến đổi tự nhiên)
  cùng với một lô mẫu ôn tập (Experience Replay) lấy từ tập dữ liệu UIT-HWDB-line gốc (và chữ đánh máy
  cho VietOCR), sử dụng tốc độ học thấp an toàn (FP32 trên GTX 1650).
- Luôn giữ nguyên vẹn bản mô hình gốc (`models/crnn/` và `models/vietocr_finetuned/`), lưu bản học thêm
  sang thư mục riêng (`models/crnn_adapted/` và `models/vietocr_adapted/`) kèm nút khôi phục 1 chạm.
"""

from __future__ import annotations

import copy
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image
from torch.utils.data import DataLoader, Dataset as TorchDataset

from src.data.dataloader import CTCCollateFn
from src.data.feedback_store import list_feedback_samples
from src.evaluation.evaluation import compute_cer, compute_wer
from src.models.model_loader import load_trained_model, save_model_artifacts
from src.preprocessing.preprocessing import (
    ImagePreprocessor,
    PreprocessConfig,
    VietnameseHTRAugmentor,
)
from src.text.text_encoder import VietnameseTextEncoder
from src.training.loss import CTCLossWrapper
from src.utils import load_json, resolve_path, save_json, set_seed

ProgressCallback = Optional[Callable[[int, int, float, str], None]]

ADAPTED_CRNN_DIR = "models/crnn_adapted"
BASE_CRNN_DIR = "models/crnn"
ADAPTED_VIETOCR_DIR = "models/vietocr_adapted"
BASE_VIETOCR_WEIGHTS = "models/vietocr_finetuned/best_vietocr.pth"


def _load_replay_pool(
    splits_path: str | Path = "data/metadata/splits.json",
    split_name: str = "train",
    max_samples: int = 120,
    seed: int = 42,
) -> List[Tuple[Image.Image, str]]:
    """Nạp một tập nhỏ các dòng chữ thật từ bộ UIT-HWDB-line cục bộ để làm mẫu ôn tập."""
    sp = resolve_path(splits_path)
    if not sp.exists() or max_samples <= 0:
        return []
    manifest = load_json(sp)
    arrow_dir = Path(manifest["local_arrow_dir"])
    if not arrow_dir.exists():
        return []
    ds = load_from_disk(str(arrow_dir))
    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})
    refs = manifest["splits"].get(split_name, [])
    if not refs:
        return []

    rng = np.random.default_rng(seed)
    n = min(max_samples, len(refs))
    chosen = rng.choice(len(refs), size=n, replace=False)
    img_col = manifest["image_column"]
    txt_col = manifest["text_column"]

    samples: List[Tuple[Image.Image, str]] = []
    for idx in chosen:
        ref = refs[int(idx)]
        row = ds[ref["hf_split"]][ref["index"]]
        text = unicodedata.normalize("NFC", str(row[txt_col])).strip()
        if text:
            samples.append((row[img_col], text))
    return samples


# ==================== 1. HỌC THÊM CHO CRNN + BiLSTM + CTC ====================

class _CRNNIncrementalDataset(TorchDataset):
    def __init__(
        self,
        feedback_items: List[Tuple[Image.Image, str]],
        replay_items: List[Tuple[Image.Image, str]],
        preprocessor: ImagePreprocessor,
        text_encoder: VietnameseTextEncoder,
        feedback_repeat: int = 6,
    ) -> None:
        self.samples: List[Tuple[Image.Image, str, bool]] = []
        for _ in range(max(1, feedback_repeat)):
            for img, txt in feedback_items:
                self.samples.append((img, txt, True))
        for img, txt in replay_items:
            self.samples.append((img, txt, False))
        self.preprocessor = preprocessor
        self.text_encoder = text_encoder

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img, text, is_fb = self.samples[idx]
        arr, valid_w = self.preprocessor(img, apply_augmentation=True)
        encoded, _ = self.text_encoder.encode(text)
        return {
            "image": torch.from_numpy(arr),
            "valid_width": int(valid_w),
            "target": torch.tensor(encoded, dtype=torch.long),
            "target_length": len(encoded),
            "text": text,
            "hf_index": int(idx),
            "is_feedback": is_fb,
        }


@torch.no_grad()
def _eval_crnn_samples(
    model: nn.Module,
    preprocessor: ImagePreprocessor,
    text_encoder: VietnameseTextEncoder,
    samples: List[Tuple[Image.Image, str]],
    device: torch.device,
) -> Tuple[float, float, List[str]]:
    model.eval()
    gts: List[str] = []
    preds: List[str] = []
    for img, gt in samples:
        arr, _ = preprocessor(img, apply_augmentation=False)
        x = torch.from_numpy(arr).unsqueeze(0).to(device)
        log_probs = model(x).cpu().numpy()  # (T, 1, V)
        pred_text = text_encoder.decode_greedy(log_probs, return_confidence=False)[0]
        gts.append(gt)
        preds.append(pred_text)
    cer = compute_cer(gts, preds)["cer"] if gts else 0.0
    wer = compute_wer(gts, preds)["wer"] if gts else 0.0
    return cer, wer, preds


def incremental_train_crnn(
    epochs: int = 8,
    lr: float = 1e-4,
    replay_size: int = 64,
    feedback_repeat: int = 6,
    batch_size: int = 8,
    continue_from_adapted: bool = True,
    feedback_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    progress_callback: ProgressCallback = None,
) -> Dict[str, Any]:
    """Huấn luyện học thêm (Incremental Fine-tuning) cho CRNN + BiLSTM + CTC."""
    set_seed(42)
    t0 = time.perf_counter()

    records = list_feedback_samples(feedback_dir)
    if not records:
        raise ValueError("Chưa có mẫu nào trong kho học thêm. Hãy chỉnh sửa và lưu ít nhất 1 mẫu trước.")

    out_dir = resolve_path(output_dir or ADAPTED_CRNN_DIR)
    base_dir = resolve_path(BASE_CRNN_DIR)
    start_dir = out_dir if (continue_from_adapted and (out_dir / "best_model.pth").exists()) else base_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, text_encoder, eval_preproc, cfg, base_meta = load_trained_model(start_dir, device=device)

    # Kiểm tra ký tự OOV trên các mẫu người dùng sửa
    feedback_items: List[Tuple[Image.Image, str]] = []
    valid_records: List[Dict[str, Any]] = []
    oov_chars: set[str] = set()
    for rec in records:
        txt = rec["corrected_text"]
        encoded, oov_list = text_encoder.encode(txt)
        oov_chars.update(oov_list)
        if len(encoded) > 0:
            img = Image.open(rec["image_abs_path"]).convert("RGB")
            feedback_items.append((img, txt))
            valid_records.append(rec)

    if not feedback_items:
        raise ValueError("Không có mẫu hợp lệ nào chứa ký tự thuộc từ điển CRNN.")

    # Nạp mẫu ôn tập (Train) + mẫu kiểm chứng chống quên (Val)
    replay_items = _load_replay_pool(split_name="train", max_samples=replay_size, seed=42)
    val_check_items = _load_replay_pool(split_name="val", max_samples=32, seed=123)

    # Đánh giá TRƯỚC khi học thêm
    fb_cer_before, fb_wer_before, preds_before = _eval_crnn_samples(
        model, eval_preproc, text_encoder, feedback_items, device
    )
    val_cer_before, _, _ = _eval_crnn_samples(
        model, eval_preproc, text_encoder, val_check_items, device
    )

    # Tạo preprocessor kèm augmentation nhẹ cho dữ liệu học thêm
    aug_dict = copy.deepcopy(cfg.get("augmentation", {}))
    aug_dict["enabled"] = True
    train_preproc = ImagePreprocessor(
        PreprocessConfig.from_dict(cfg),
        augmentor=VietnameseHTRAugmentor(aug_dict),
    )

    train_ds = _CRNNIncrementalDataset(
        feedback_items=feedback_items,
        replay_items=replay_items,
        preprocessor=train_preproc,
        text_encoder=text_encoder,
        feedback_repeat=feedback_repeat,
    )
    collate_fn = CTCCollateFn(downsample_w=4)
    loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    criterion = CTCLossWrapper(blank_idx=text_encoder.blank_idx, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    history_losses: List[float] = []
    best_state = copy.deepcopy(model.state_dict())
    best_score = fb_cer_before + 0.5 * val_cer_before

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch in loader:
            imgs = batch["images"].to(device)
            targets = batch["targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            optimizer.zero_grad(set_to_none=True)
            log_probs = model(imgs)
            loss, _ = criterion(log_probs, targets, input_lengths, target_lengths)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                ep_loss += float(loss.item())
                n_steps += 1
        scheduler.step()
        avg_loss = ep_loss / max(n_steps, 1)
        history_losses.append(round(avg_loss, 4))

        cur_fb_cer, _, _ = _eval_crnn_samples(model, eval_preproc, text_encoder, feedback_items, device)
        cur_val_cer, _, _ = _eval_crnn_samples(model, eval_preproc, text_encoder, val_check_items, device)
        cur_score = cur_fb_cer + 0.5 * cur_val_cer
        if cur_score <= best_score:
            best_score = cur_score
            best_state = copy.deepcopy(model.state_dict())

        if progress_callback is not None:
            progress_callback(
                ep,
                epochs,
                avg_loss,
                f"Epoch {ep}/{epochs} | Loss={avg_loss:.4f} | CER mẫu mới={cur_fb_cer*100:.2f}% | CER ôn tập={cur_val_cer*100:.2f}%",
            )

    model.load_state_dict(best_state)
    fb_cer_after, fb_wer_after, preds_after = _eval_crnn_samples(
        model, eval_preproc, text_encoder, feedback_items, device
    )
    val_cer_after, _, _ = _eval_crnn_samples(
        model, eval_preproc, text_encoder, val_check_items, device
    )

    elapsed = time.perf_counter() - t0
    meta_history = {
        "engine": "crnn_adapted",
        "started_from": str(start_dir),
        "num_feedback_samples": len(feedback_items),
        "replay_size": len(replay_items),
        "epochs": epochs,
        "lr": lr,
        "train_losses": history_losses,
        "feedback_cer_before": round(fb_cer_before, 4),
        "feedback_cer_after": round(fb_cer_after, 4),
        "val_replay_cer_before": round(val_cer_before, 4),
        "val_replay_cer_after": round(val_cer_after, 4),
        "elapsed_sec": round(elapsed, 2),
        "oov_chars_skipped": sorted(oov_chars),
    }

    save_model_artifacts(
        save_dir=out_dir,
        model=model,
        cfg=cfg,
        text_encoder=text_encoder,
        epoch=int(base_meta.get("epoch") or 0) + epochs,
        best_val_cer=float(val_cer_after),
        history=meta_history,
        is_best=True,
    )

    comparisons = [
        {
            "id": rec["id"],
            "ground_truth": txt,
            "pred_before": pb,
            "pred_after": pa,
        }
        for rec, (_, txt), pb, pa in zip(valid_records, feedback_items, preds_before, preds_after)
    ]

    return {
        **meta_history,
        "output_dir": str(out_dir),
        "comparisons": comparisons,
    }


# ==================== 2. HỌC THÊM CHO VIETOCR FINE-TUNED ====================

class _VietOCRIncrementalDataset(TorchDataset):
    def __init__(
        self,
        feedback_items: List[Tuple[Image.Image, str]],
        replay_hw_items: List[Tuple[Image.Image, str]],
        replay_typed_items: List[Tuple[Image.Image, str]],
        vocab: Any,
        feedback_repeat: int = 6,
        seed: int = 42,
    ) -> None:
        from src.training.finetune_vietocr import augment_real_world_rgb, process_pil_for_vietocr

        self._augment = augment_real_world_rgb
        self._process = process_pil_for_vietocr
        self.vocab = vocab
        self.rng = np.random.default_rng(seed)

        self.samples: List[Tuple[Image.Image, str, bool]] = []
        for _ in range(max(1, feedback_repeat)):
            for img, txt in feedback_items:
                self.samples.append((img, txt, True))
        for img, txt in replay_hw_items:
            self.samples.append((img, txt, True))
        for img, txt in replay_typed_items:
            self.samples.append((img, txt, False))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pil_img, text, do_aug = self.samples[idx]
        rgb = pil_img.convert("RGB")
        if do_aug:
            arr_u8 = self._augment(np.asarray(rgb), self.rng)
            rgb = Image.fromarray(arr_u8, mode="RGB")
        img_chw = self._process(rgb, img_height=32, min_w=32, max_w=512)
        safe_text = "".join(ch for ch in text if ch in self.vocab.c2i) or " "
        word = self.vocab.encode(safe_text)
        if len(word) > 140:
            word = word[:139] + [self.vocab.eos]
        return {"img": img_chw, "word": word, "text": safe_text}


@torch.no_grad()
def _eval_vietocr_samples(
    model: nn.Module,
    vocab: Any,
    samples: List[Tuple[Image.Image, str]],
    device: torch.device,
) -> Tuple[float, float, List[str]]:
    from vietocr.tool.translate import translate
    from src.training.finetune_vietocr import process_pil_for_vietocr

    model.eval()
    gts: List[str] = []
    preds: List[str] = []
    for img, gt in samples:
        arr = process_pil_for_vietocr(img, img_height=32, min_w=32, max_w=512)
        x = torch.from_numpy(arr).unsqueeze(0).to(device)
        sent, _ = translate(x, model, max_seq_length=128)
        pred = vocab.decode(sent[0].tolist()).strip()
        gts.append(gt)
        preds.append(pred)
    cer = compute_cer(gts, preds)["cer"] if gts else 0.0
    wer = compute_wer(gts, preds)["wer"] if gts else 0.0
    return cer, wer, preds


def incremental_train_vietocr(
    epochs: int = 6,
    lr: float = 5e-5,
    replay_size: int = 40,
    feedback_repeat: int = 6,
    batch_size: int = 8,
    continue_from_adapted: bool = True,
    feedback_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    progress_callback: ProgressCallback = None,
) -> Dict[str, Any]:
    """Huấn luyện học thêm (Incremental Fine-tuning với Mixed Replay) cho VietOCR."""
    if not hasattr(Image, "ANTIALIAS"):
        Image.ANTIALIAS = Image.Resampling.LANCZOS  # type: ignore[attr-defined]

    from vietocr.tool.translate import build_model
    from src.inference.vietocr_engine import load_vietocr_vgg_transformer_cfg
    from src.training.finetune_vietocr import (
        VietOCRCollateFn,
        discover_available_fonts,
        render_synthetic_typed_line,
    )

    set_seed(42)
    t0 = time.perf_counter()

    records = list_feedback_samples(feedback_dir)
    if not records:
        raise ValueError("Chưa có mẫu nào trong kho học thêm. Hãy chỉnh sửa và lưu ít nhất 1 mẫu trước.")

    out_dir = resolve_path(output_dir or ADAPTED_VIETOCR_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapted_weights = out_dir / "best_vietocr.pth"
    base_weights = resolve_path(BASE_VIETOCR_WEIGHTS)
    start_weights = adapted_weights if (continue_from_adapted and adapted_weights.exists()) else base_weights
    if not start_weights.exists():
        raise FileNotFoundError(f"Không tìm thấy trọng số VietOCR nền tảng: {start_weights}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_vietocr_vgg_transformer_cfg()
    cfg["cnn"]["pretrained"] = False
    cfg["device"] = str(device)

    model, vocab = build_model(cfg)
    sd = torch.load(start_weights, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.to(device)

    feedback_items: List[Tuple[Image.Image, str]] = [
        (Image.open(rec["image_abs_path"]).convert("RGB"), rec["corrected_text"])
        for rec in records
    ]

    # Nạp mẫu ôn tập chữ viết tay + một ít mẫu chữ đánh máy để chống quên cả 2 miền
    n_hw = max(0, int(replay_size * 0.75))
    n_typed = max(0, replay_size - n_hw)
    replay_hw = _load_replay_pool(split_name="train", max_samples=n_hw, seed=42)
    val_check_items = _load_replay_pool(split_name="val", max_samples=16, seed=123)

    replay_typed: List[Tuple[Image.Image, str]] = []
    if n_typed > 0:
        try:
            fonts = discover_available_fonts()
            rng = np.random.default_rng(77)
            pool_texts = [t for _, t in replay_hw] or [t for _, t in feedback_items]
            for i in range(n_typed):
                src_txt = pool_texts[i % len(pool_texts)]
                words = src_txt.split()
                if len(words) > 6 and i % 2 == 0:
                    start_w = int(rng.integers(0, max(1, len(words) - 4)))
                    src_txt = " ".join(words[start_w : start_w + int(rng.integers(2, 6))])
                replay_typed.append((render_synthetic_typed_line(src_txt, fonts, rng), src_txt))
        except Exception:
            replay_typed = []

    # Đánh giá TRƯỚC khi học thêm
    fb_cer_before, fb_wer_before, preds_before = _eval_vietocr_samples(model, vocab, feedback_items, device)
    val_cer_before, _, _ = _eval_vietocr_samples(model, vocab, val_check_items, device)

    train_ds = _VietOCRIncrementalDataset(
        feedback_items=feedback_items,
        replay_hw_items=replay_hw,
        replay_typed_items=replay_typed,
        vocab=vocab,
        feedback_repeat=feedback_repeat,
        seed=42,
    )
    collate = VietOCRCollateFn(pad_id=0, mask_token_id=3, mlm_prob=0.03)
    loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
    )

    cnn_params = list(model.cnn.parameters())
    cnn_ids = {id(p) for p in cnn_params}
    trans_params = [p for p in model.parameters() if id(p) not in cnn_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": cnn_params, "lr": lr * 0.35},
            {"params": trans_params, "lr": lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.05)

    history_losses: List[float] = []
    best_state = copy.deepcopy(model.state_dict())
    best_fb_cer = fb_cer_before
    best_loss = float("inf")

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch in loader:
            imgs = batch["img"].to(device)
            tgt_in = batch["tgt_input"].to(device)
            tgt_out = batch["tgt_output"].to(device)
            tgt_pad = batch["tgt_padding_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs, tgt_in, tgt_pad)
            loss = criterion(outputs.reshape(-1, outputs.size(-1)), tgt_out.reshape(-1))
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ep_loss += float(loss.item())
                n_steps += 1
        scheduler.step()
        avg_loss = ep_loss / max(n_steps, 1)
        history_losses.append(round(avg_loss, 4))

        cur_fb_cer, _, _ = _eval_vietocr_samples(model, vocab, feedback_items, device)
        if (cur_fb_cer < best_fb_cer) or (cur_fb_cer == best_fb_cer and avg_loss <= best_loss):
            best_fb_cer = cur_fb_cer
            best_loss = avg_loss
            best_state = copy.deepcopy(model.state_dict())

        if progress_callback is not None:
            progress_callback(
                ep,
                epochs,
                avg_loss,
                f"Epoch {ep}/{epochs} | Loss={avg_loss:.4f} | CER mẫu mới={cur_fb_cer*100:.2f}%",
            )

    model.load_state_dict(best_state)
    fb_cer_after, fb_wer_after, preds_after = _eval_vietocr_samples(model, vocab, feedback_items, device)
    val_cer_after, _, _ = _eval_vietocr_samples(model, vocab, val_check_items, device)

    torch.save(model.state_dict(), adapted_weights)
    elapsed = time.perf_counter() - t0
    meta_history = {
        "engine": "vietocr_adapted",
        "started_from": str(start_weights),
        "weights_path": str(adapted_weights),
        "num_feedback_samples": len(feedback_items),
        "replay_hw_size": len(replay_hw),
        "replay_typed_size": len(replay_typed),
        "epochs": epochs,
        "lr": lr,
        "train_losses": history_losses,
        "feedback_cer_before": round(fb_cer_before, 4),
        "feedback_cer_after": round(fb_cer_after, 4),
        "val_replay_cer_before": round(val_cer_before, 4),
        "val_replay_cer_after": round(val_cer_after, 4),
        "elapsed_sec": round(elapsed, 2),
    }
    save_json(meta_history, out_dir / "adapt_history.json")

    comparisons = [
        {
            "id": rec["id"],
            "ground_truth": txt,
            "pred_before": pb,
            "pred_after": pa,
        }
        for rec, (_, txt), pb, pa in zip(records, feedback_items, preds_before, preds_after)
    ]

    return {
        **meta_history,
        "output_dir": str(out_dir),
        "comparisons": comparisons,
    }


def reset_adapted_model(target: str) -> bool:
    """Xóa bản học thêm để khôi phục hoàn toàn về bản mô hình gốc."""
    if target == "crnn":
        p = resolve_path(ADAPTED_CRNN_DIR)
    elif target == "vietocr":
        p = resolve_path(ADAPTED_VIETOCR_DIR)
    else:
        raise ValueError(f"target không hợp lệ: {target}")
    if p.exists():
        shutil.rmtree(p)
        return True
    return False
