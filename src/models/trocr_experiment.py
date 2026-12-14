"""Module nghiên cứu và thực nghiệm mô hình nâng cao TrOCR (Giai đoạn 7 — Mục 10).

Kiến trúc TrOCR (Li et al., 2021 — Microsoft Research):
  1. Vision Encoder (ViT / DeiT / BEiT): Chia ảnh dòng thành các patch 16×16 và mã hóa ngữ cảnh
     toàn cục bằng Self-Attention (thay thế hoàn toàn CNN + BiLSTM).
  2. Transformer Decoder (RoBERTa / mBART / BART): Sinh chuỗi token tự hồi quy (autoregressive)
     kết hợp Cross-Attention lên biểu diễn ảnh, sử dụng Cross-Entropy Loss (không cần CTC).

Lưu ý thực tế về tiếng Việt & phần cứng GTX 1650 (4 GB VRAM):
- `microsoft/trocr-small-handwritten` (~62M tham số, DeiT-Small + MiniLM/RoBERTa): có thể chạy
  suy luận và thử fine-tune nhẹ (batch_size=2, grad_accum=16, gradient_checkpointing) trên 4 GB VRAM,
  tuy nhiên tokenizer tiếng Anh gốc (SentencePiece / BPE) chia nhỏ dấu tiếng Việt kém tối ưu.
- `microsoft/trocr-base-handwritten` (~334M tham số) cần >= 12–16 GB VRAM để fine-tune ổn định.
- Mọi kết quả đánh giá đều đo trực tiếp trên tập `test` thực tế, tuyệt đối không giả lập.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image
from torch.utils.data import DataLoader, Dataset as TorchDataset
from tqdm import tqdm

from src.evaluation.evaluation import analyze_vietnamese_errors, compute_cer, compute_wer
from src.utils import load_config, load_json, resolve_path, save_json, set_seed, setup_logger


class TrOCRLineDataset(TorchDataset):
    """PyTorch Dataset chuẩn bị ảnh RGB và nhãn token cho VisionEncoderDecoderModel (TrOCR)."""

    def __init__(
        self,
        splits_json_path: str | Path,
        split_name: str,
        processor: Any,
        max_target_length: int = 128,
        max_samples: Optional[int] = None,
    ) -> None:
        manifest = load_json(splits_json_path)
        self.image_col = manifest["image_column"]
        self.text_col = manifest["text_column"]
        refs = manifest["splits"][split_name]
        if max_samples is not None and max_samples > 0:
            refs = refs[:max_samples]
        self.refs = refs
        ds = load_from_disk(manifest["local_arrow_dir"])
        if isinstance(ds, Dataset):
            ds = DatasetDict({"train": ds})
        self.hf_dataset = ds
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ref = self.refs[idx]
        sample = self.hf_dataset[ref["hf_split"]][ref["index"]]
        img: Image.Image = sample[self.image_col].convert("RGB")
        text = str(sample[self.text_col]).strip()

        pixel_values = self.processor(img, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_target_length,
        ).input_ids
        # Thay pad_token_id bằng -100 để CrossEntropyLoss bỏ qua vị trí padding
        pad_id = self.processor.tokenizer.pad_token_id
        labels = [tok if tok != pad_id else -100 for tok in labels]

        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(labels, dtype=torch.long),
            "text": text,
        }


def inspect_trocr_feasibility(
    model_name: str = "microsoft/trocr-small-handwritten",
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Kiểm tra kiến trúc, bộ tokenizer tiếng Việt và mức VRAM thực tế của TrOCR trên phần cứng hiện tại."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    cfg = load_config(config_path)
    logger = setup_logger("trocr")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    logger.info("Đang tải cấu hình & trọng số TrOCR: '%s'...", model_name)
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)

    total_params = sum(p.numel() for p in model.parameters())
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())

    # Kiểm tra tokenizer có giữ nguyên vẹn dấu tiếng Việt không (round-trip)
    vn_probe = "Tiếng Việt có dấu: đổi mới, trường học, nghệ thuật, Đắk Lắk."
    tok_ids = processor.tokenizer(vn_probe).input_ids
    tok_decoded = processor.tokenizer.decode(tok_ids, skip_special_tokens=True)

    info = {
        "model_name": model_name,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": gpu_vram_gb,
        "total_parameters": total_params,
        "encoder_parameters": enc_params,
        "decoder_parameters": dec_params,
        "encoder_type": model.config.encoder.model_type,
        "decoder_type": model.config.decoder.model_type,
        "vietnamese_tokenizer_probe_input": vn_probe,
        "vietnamese_tokenizer_probe_roundtrip": tok_decoded,
        "vietnamese_roundtrip_exact": (vn_probe.strip() == tok_decoded.strip()),
        "token_count_for_probe": len(tok_ids),
    }

    out_path = save_json(
        info, resolve_path(cfg["training"]["prediction_dir"]) / "trocr_feasibility.json"
    )
    logger.info(
        "TrOCR '%s' | Tổng tham số: %s (Encoder=%s, Decoder=%s) | "
        "Vietnamese tokenizer round-trip exact=%s ('%s')",
        model_name,
        f"{total_params:,}",
        f"{enc_params:,}",
        f"{dec_params:,}",
        info["vietnamese_roundtrip_exact"],
        tok_decoded,
    )
    logger.info("Đã lưu kiểm tra khả thi TrOCR tại: %s", out_path)
    return info


@torch.no_grad()
def evaluate_trocr_on_test(
    model_name_or_dir: str,
    config_path: Optional[str] = None,
    max_samples: Optional[int] = None,
    batch_size: int = 4,
    max_new_tokens: int = 128,
    output_name: str = "trocr_test_report.json",
) -> Dict[str, Any]:
    """Đánh giá mô hình TrOCR (pretrained zero-shot hoặc đã fine-tune) trực tiếp trên tập Test."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    cfg = load_config(config_path)
    logger = setup_logger("trocr")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = TrOCRProcessor.from_pretrained(model_name_or_dir)
    model = VisionEncoderDecoderModel.from_pretrained(model_name_or_dir).to(device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())

    splits_path = resolve_path(cfg["data"]["metadata_dir"]) / "splits.json"
    manifest = load_json(splits_path)
    ds = load_from_disk(manifest["local_arrow_dir"])
    if isinstance(ds, Dataset):
        ds = DatasetDict({"train": ds})

    refs = manifest["splits"]["test"]
    if max_samples is not None and max_samples > 0:
        refs = refs[:max_samples]

    all_refs: List[str] = []
    all_hyps: List[str] = []
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(refs), batch_size), desc=f"Đánh giá TrOCR ({model_name_or_dir})"):
        chunk = refs[start : start + batch_size]
        imgs = [ds[r["hf_split"]][r["index"]][manifest["image_column"]].convert("RGB") for r in chunk]
        gts = [str(ds[r["hf_split"]][r["index"]][manifest["text_column"]]).strip() for r in chunk]

        pixel_values = processor(images=imgs, return_tensors="pt").pixel_values.to(device)
        gen_ids = model.generate(pixel_values, max_new_tokens=max_new_tokens)
        preds = processor.batch_decode(gen_ids, skip_special_tokens=True)

        all_refs.extend(gts)
        all_hyps.extend([p.strip() for p in preds])

    elapsed = time.perf_counter() - t0
    cer_res = compute_cer(all_refs, all_hyps)
    wer_res = compute_wer(all_refs, all_hyps)
    err_analysis = analyze_vietnamese_errors(all_refs, all_hyps)

    report = {
        "model_name": model_name_or_dir,
        "num_samples": len(all_refs),
        "parameters": total_params,
        "cer": round(cer_res["cer"], 5),
        "wer": round(wer_res["wer"], 5),
        "inference_time_sec": round(elapsed, 2),
        "ms_per_line": round((elapsed / max(len(all_refs), 1)) * 1000.0, 2),
        "error_analysis": err_analysis,
        "sample_predictions": [
            {"ground_truth": r, "prediction": h} for r, h in list(zip(all_refs, all_hyps))[:10]
        ],
    }

    out_path = save_json(
        report, resolve_path(cfg["training"]["prediction_dir"]) / output_name
    )
    logger.info(
        "TrOCR (%s) trên %d mẫu Test | CER=%.2f%% | WER=%.2f%% | %.1f ms/dòng | Lưu: %s",
        model_name_or_dir,
        len(all_refs),
        cer_res["cer"] * 100.0,
        wer_res["wer"] * 100.0,
        report["ms_per_line"],
        out_path,
    )
    return report


def finetune_trocr(
    model_name: str = "microsoft/trocr-small-handwritten",
    save_dir: str = "models/trocr_small",
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 16,
    lr: float = 5e-5,
    freeze_encoder: bool = True,
    max_train_samples: Optional[int] = None,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Fine-tune TrOCR nhẹ có bảo vệ VRAM (freeze encoder + grad accumulation cho GPU 4 GB)."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    cfg = load_config(config_path)
    set_seed(int(cfg["project"]["seed"]))
    logger = setup_logger("trocr_train", log_file=resolve_path(cfg["training"]["log_dir"]) / "trocr.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        logger.info("Đã đóng băng Vision Encoder để tiết kiệm VRAM cho GPU 4 GB.")

    model.to(device)
    splits_path = resolve_path(cfg["data"]["metadata_dir"]) / "splits.json"
    train_ds = TrOCRLineDataset(
        splits_path, "train", processor, max_target_length=128, max_samples=max_train_samples
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )

    t0 = time.perf_counter()
    epoch_losses: List[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(
            tqdm(train_loader, desc=f"TrOCR Epoch {epoch}/{epochs}"), start=1
        ):
            pv = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            out = model(pixel_values=pv, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.item())

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(len(train_loader), 1)
        epoch_losses.append(round(avg_loss, 4))
        logger.info("TrOCR Epoch %d/%d | Train Loss: %.4f", epoch, epochs, avg_loss)

    out_dir = resolve_path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    total_sec = round(time.perf_counter() - t0, 2)
    logger.info("Đã lưu TrOCR fine-tuned tại %s (thời gian: %.1fs)", out_dir, total_sec)

    eval_report = evaluate_trocr_on_test(
        model_name_or_dir=str(out_dir),
        config_path=config_path,
        output_name="trocr_finetuned_test_report.json",
    )
    eval_report["training_time_sec"] = total_sec
    eval_report["epoch_losses"] = epoch_losses
    save_json(
        eval_report,
        resolve_path(cfg["training"]["prediction_dir"]) / "trocr_finetuned_test_report.json",
    )
    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Nghiên cứu & thử nghiệm mô hình TrOCR (Mục 10).")
    parser.add_argument(
        "--mode",
        type=str,
        default="inspect",
        choices=["inspect", "eval-zeroshot", "finetune"],
    )
    parser.add_argument("--model-name", type=str, default="microsoft/trocr-small-handwritten")
    parser.add_argument("--save-dir", type=str, default="models/trocr_small")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-freeze-encoder", action="store_true")
    args = parser.parse_args()

    if args.mode == "inspect":
        inspect_trocr_feasibility(model_name=args.model_name)
    elif args.mode == "eval-zeroshot":
        evaluate_trocr_on_test(
            model_name_or_dir=args.model_name,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            output_name="trocr_zeroshot_test_report.json",
        )
    elif args.mode == "finetune":
        finetune_trocr(
            model_name=args.model_name,
            save_dir=args.save_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            freeze_encoder=not args.no_freeze_encoder,
            max_train_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()
