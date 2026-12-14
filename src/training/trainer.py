"""Module Trainer quản lý toàn bộ vòng lặp huấn luyện, validation, Early Stopping và Checkpoint.

Đáp ứng đầy đủ Mục 8 & Mục 11:
- Hỗ trợ GPU CUDA (có tối ưu VRAM cho GTX 1650 4GB, tự động cảnh báo lỗi FP16 trên GTX 16xx) và CPU.
- Hỗ trợ Gradient Accumulation, Gradient Clipping, Adam / AdamW, OneCycleLR / ReduceLROnPlateau / Cosine.
- Hiển thị Train Loss, Val Loss, Val CER, Val WER, LR, thời gian và VRAM sau mỗi epoch.
- Lưu `best_model.pth` theo Val CER thấp nhất và `last_checkpoint.pth` để có thể Resume Training.
- Vẽ biểu đồ Loss, CER và WER tự động sau huấn luyện.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.evaluation import compute_cer, compute_wer
from src.models.crnn import CRNN
from src.models.model_loader import save_model_artifacts
from src.text.text_encoder import VietnameseTextEncoder
from src.training.loss import CTCLossWrapper
from src.utils import resolve_path, setup_logger

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_training_history(history: Dict[str, Any], out_path: Path) -> Path:
    """Vẽ biểu đồ Training/Validation Loss và Validation CER/WER qua từng epoch."""
    epochs = history["epochs"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    axes[0].plot(epochs, history["train_loss"], marker="o", markersize=3, label="Train CTC Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", markersize=3, label="Val CTC Loss")
    axes[0].set_title("Biểu đồ CTC Loss qua các Epoch", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CTC Loss")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(
        epochs, [v * 100.0 for v in history["val_cer"]], marker="o", markersize=3, label="Val CER (%)"
    )
    axes[1].plot(
        epochs, [v * 100.0 for v in history["val_wer"]], marker="s", markersize=3, label="Val WER (%)"
    )
    axes[1].set_title("Biểu đồ Validation CER & WER (%)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Tỷ lệ lỗi (%)")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    plt.suptitle(
        f"Quá trình huấn luyện — {history.get('model_label', 'CRNN + BiLSTM + CTC')}",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


class CRNNTrainer:
    """Bộ huấn luyện chuyên biệt cho CRNN + CTC trên chữ viết tay tiếng Việt."""

    def __init__(
        self,
        model: CRNN,
        cfg: Dict[str, Any],
        text_encoder: VietnameseTextEncoder,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_dir: Path,
        plot_path: Optional[Path] = None,
        model_label: str = "CRNN + BiLSTM + CTC",
        logger=None,
    ) -> None:
        self.cfg = cfg
        self.t_cfg = cfg["training"]
        self.text_encoder = text_encoder
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.plot_path = plot_path or (resolve_path(self.t_cfg["plot_dir"]) / "training_curves.png")
        self.model_label = model_label
        self.logger = logger or setup_logger(
            "trainer", log_file=resolve_path(self.t_cfg["log_dir"]) / "training.log"
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.criterion = CTCLossWrapper(blank_idx=text_encoder.blank_idx, zero_infinity=True)

        # Kiểm tra an toàn AMP FP16 trên dòng GPU GTX 16xx (Turing không Tensor Core thường sinh NaN)
        req_amp = bool(self.t_cfg.get("use_amp", False))
        if req_amp and self.device.type == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            if "1650" in gpu_name or "1660" in gpu_name:
                self.logger.warning(
                    "Phát hiện GPU '%s' (dòng GTX 16xx dễ phát sinh NaN với cuDNN FP16). "
                    "Tự động chuyển sang FP32 ổn định!",
                    gpu_name,
                )
                req_amp = False
        self.use_amp = req_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.epochs = int(self.t_cfg.get("epochs", 35))
        self.grad_accum = max(1, int(self.t_cfg.get("gradient_accumulation_steps", 1)))
        self.grad_clip = float(self.t_cfg.get("grad_clip_norm", 5.0))
        self.patience = int(self.t_cfg.get("early_stopping_patience", 8))
        self.min_delta = float(self.t_cfg.get("early_stopping_min_delta", 0.0005))

        # Optimizer
        lr = float(self.t_cfg.get("learning_rate", 1e-3))
        wd = float(self.t_cfg.get("weight_decay", 1e-4))
        opt_name = str(self.t_cfg.get("optimizer", "adamw")).lower()
        if opt_name == "adam":
            self.optimizer: torch.optim.Optimizer = torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=wd
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=wd
            )

        # Scheduler
        self.scheduler_name = str(self.t_cfg.get("scheduler", "onecycle")).lower()
        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.grad_accum))
        if self.scheduler_name == "onecycle":
            self.scheduler: Any = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=lr,
                epochs=self.epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=0.15,
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=100.0,
            )
            self.step_scheduler_per_batch = True
        elif self.scheduler_name == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs, eta_min=lr * 0.01
            )
            self.step_scheduler_per_batch = False
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
            )
            self.step_scheduler_per_batch = False

        self.start_epoch = 1
        self.best_val_cer = float("inf")
        self.no_improve_epochs = 0
        self.history: Dict[str, Any] = {
            "model_label": self.model_label,
            "parameters": self.model.count_parameters(),
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "epochs": [],
            "train_loss": [],
            "val_loss": [],
            "val_cer": [],
            "val_wer": [],
            "learning_rate": [],
            "epoch_time_sec": [],
            "total_training_time_sec": 0.0,
            "best_val_cer": None,
            "best_epoch": None,
        }

    def resume_from_checkpoint(self, ckpt_path: str | Path) -> None:
        """Khôi phục trạng thái mô hình, optimizer, scheduler, scaler và lịch sử để tiếp tục huấn luyện."""
        path = Path(ckpt_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint để resume: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt and self.scheduler is not None:
            saved_total = ckpt.get("total_epochs")
            if saved_total is None or int(saved_total) == self.epochs:
                try:
                    self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                except Exception as exc:
                    self.logger.warning("Không thể khôi phục scheduler state (%s), giữ scheduler mới.", exc)
            else:
                self.logger.info(
                    "Tổng số epoch thay đổi (%s -> %d), dùng scheduler mới cho phần huấn luyện tiếp.",
                    saved_total,
                    self.epochs,
                )
        if "scaler_state_dict" in ckpt and self.use_amp:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])

        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        self.best_val_cer = float(ckpt.get("best_val_cer", float("inf")))

        hist_path = path.parent / "training_history.json"
        if hist_path.exists():
            from src.utils import load_json

            self.history = load_json(hist_path)

        self.logger.info(
            "Đã khôi phục checkpoint '%s' -> tiếp tục từ Epoch %d (best_val_cer=%.4f)",
            path,
            self.start_epoch,
            self.best_val_cer,
        )

    def _train_one_epoch(self, epoch: int) -> Tuple[float, int]:
        """Huấn luyện 1 epoch với Gradient Accumulation & Gradient Clipping."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        valid_batches = 0
        total_short_warnings = 0

        pbar = tqdm(
            enumerate(self.train_loader, start=1),
            total=len(self.train_loader),
            desc=f"Epoch {epoch:02d}/{self.epochs:02d} [Train]",
            leave=False,
        )
        for step, batch in pbar:
            images = batch["images"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)
            in_lens = batch["input_lengths"].to(self.device, non_blocking=True)
            tgt_lens = batch["target_lengths"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=torch.float16):
                log_probs = self.model(images)

            loss, n_short = self.criterion(log_probs, targets, in_lens, tgt_lens)
            total_short_warnings += n_short

            if not torch.isfinite(loss):
                self.logger.warning("Bỏ qua batch %d (epoch %d) vì loss không hữu hạn: %s", step, epoch, loss)
                self.optimizer.zero_grad(set_to_none=True)
                continue

            scaled_loss = loss / self.grad_accum
            if self.use_amp:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step % self.grad_accum == 0 or step == len(self.train_loader):
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                if self.step_scheduler_per_batch:
                    try:
                        self.scheduler.step()
                    except ValueError:
                        pass

            running_loss += float(loss.item())
            valid_batches += 1
            if step % 20 == 0 or step == len(self.train_loader):
                pbar.set_postfix(loss=f"{running_loss / max(valid_batches, 1):.4f}")

        return running_loss / max(valid_batches, 1), total_short_warnings

    @torch.no_grad()
    def _validate(self, epoch: int) -> Tuple[float, float, float, List[Tuple[str, str]]]:
        """Đánh giá trên tập validation: Val Loss, Val CER, Val WER và vài mẫu dự đoán minh họa."""
        self.model.eval()
        running_loss = 0.0
        valid_batches = 0
        all_refs: List[str] = []
        all_hyps: List[str] = []

        for batch in tqdm(
            self.val_loader,
            desc=f"Epoch {epoch:02d}/{self.epochs:02d} [Val]  ",
            leave=False,
        ):
            images = batch["images"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)
            in_lens = batch["input_lengths"].to(self.device, non_blocking=True)
            tgt_lens = batch["target_lengths"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=torch.float16):
                log_probs = self.model(images)

            loss, _ = self.criterion(log_probs, targets, in_lens, tgt_lens)
            if torch.isfinite(loss):
                running_loss += float(loss.item())
                valid_batches += 1

            preds = self.text_encoder.decode_greedy(
                log_probs.cpu().numpy(),
                input_lengths=batch["input_lengths"].cpu().tolist(),
                return_confidence=False,
            )
            all_refs.extend(batch["texts"])
            all_hyps.extend(preds)

        val_loss = running_loss / max(valid_batches, 1)
        val_cer = compute_cer(all_refs, all_hyps)["cer"]
        val_wer = compute_wer(all_refs, all_hyps)["wer"]
        sample_pairs = list(zip(all_refs[:3], all_hyps[:3]))
        return val_loss, val_cer, val_wer, sample_pairs

    def fit(self) -> Dict[str, Any]:
        """Chạy toàn bộ chu trình huấn luyện có Early Stopping và lưu toàn bộ artifacts."""
        self.logger.info(
            "Bắt đầu huấn luyện '%s' | Thiết bị: %s (%s) | Tham số: %s | AMP: %s | "
            "Batch: %d×%d=%d | Epochs: %d",
            self.model_label,
            self.device,
            self.history["gpu_name"],
            f"{self.model.count_parameters():,}",
            self.use_amp,
            int(self.t_cfg["batch_size"]),
            self.grad_accum,
            int(self.t_cfg["batch_size"]) * self.grad_accum,
            self.epochs,
        )

        total_t0 = time.perf_counter()
        prev_total_time = float(self.history.get("total_training_time_sec", 0.0))

        for epoch in range(self.start_epoch, self.epochs + 1):
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ep_t0 = time.perf_counter()

            train_loss, n_short = self._train_one_epoch(epoch)
            val_loss, val_cer, val_wer, sample_pairs = self._validate(epoch)
            ep_sec = time.perf_counter() - ep_t0

            if not self.step_scheduler_per_batch:
                if self.scheduler_name == "reduce_on_plateau":
                    self.scheduler.step(val_cer)
                else:
                    self.scheduler.step()

            cur_lr = float(self.optimizer.param_groups[0]["lr"])
            vram_mb = (
                torch.cuda.max_memory_allocated() / 1e6 if self.device.type == "cuda" else 0.0
            )

            self.history["epochs"].append(epoch)
            self.history["train_loss"].append(round(train_loss, 5))
            self.history["val_loss"].append(round(val_loss, 5))
            self.history["val_cer"].append(round(val_cer, 5))
            self.history["val_wer"].append(round(val_wer, 5))
            self.history["learning_rate"].append(cur_lr)
            self.history["epoch_time_sec"].append(round(ep_sec, 2))
            self.history["total_training_time_sec"] = round(
                prev_total_time + (time.perf_counter() - total_t0), 2
            )

            is_best = val_cer < (self.best_val_cer - self.min_delta)
            if is_best:
                self.best_val_cer = val_cer
                self.no_improve_epochs = 0
                self.history["best_val_cer"] = round(val_cer, 5)
                self.history["best_epoch"] = epoch
            else:
                self.no_improve_epochs += 1

            save_model_artifacts(
                save_dir=self.save_dir,
                model=self.model,
                cfg=self.cfg,
                text_encoder=self.text_encoder,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler if self.use_amp else None,
                epoch=epoch,
                best_val_cer=self.best_val_cer,
                history=self.history,
                is_best=is_best,
            )

            star = " ★ BEST" if is_best else ""
            self.logger.info(
                "Epoch %02d/%02d | Train Loss: %.4f | Val Loss: %.4f | Val CER: %.2f%% | "
                "Val WER: %.2f%% | LR: %.2e | %.1fs | VRAM: %.0fMB%s",
                epoch,
                self.epochs,
                train_loss,
                val_loss,
                val_cer * 100.0,
                val_wer * 100.0,
                cur_lr,
                ep_sec,
                vram_mb,
                star,
            )
            if n_short > 0 and epoch == self.start_epoch:
                self.logger.info("  (Lưu ý CTC: %d mẫu có T < L đã được zero_infinity xử lý an toàn)", n_short)

            if epoch == 1 or epoch % 5 == 0 or is_best:
                gt0, pr0 = sample_pairs[0]
                self.logger.info("  Mẫu Val | GT: \"%s\"  -->  Pred: \"%s\"", gt0[:90], pr0[:90])

            if self.no_improve_epochs >= self.patience:
                self.logger.info(
                    "Early Stopping kích hoạt sau %d epoch không cải thiện Val CER (best=%.2f%% tại epoch %s).",
                    self.patience,
                    self.best_val_cer * 100.0,
                    self.history["best_epoch"],
                )
                break

        plot_training_history(self.history, self.plot_path)
        self.logger.info(
            "Hoàn tất huấn luyện '%s' | Tổng thời gian: %.1fs | Best Val CER: %.2f%% (Epoch %s) | Biểu đồ: %s",
            self.model_label,
            self.history["total_training_time_sec"],
            self.best_val_cer * 100.0,
            self.history["best_epoch"],
            self.plot_path,
        )
        return self.history
