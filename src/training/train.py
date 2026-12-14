"""Script CLI chính để huấn luyện mô hình CRNN (+ BiLSTM / LSTM / CNN thuần) + CTC.

Ví dụ lệnh chạy:
  # Huấn luyện mô hình chính CRNN + BiLSTM + CTC
  python -m src.training.train

  # Tiếp tục huấn luyện từ last_checkpoint.pth
  python -m src.training.train --resume models/crnn/last_checkpoint.pth

  # Chạy thực nghiệm đối chứng CRNN + LSTM 1 chiều + CTC
  python -m src.training.train --rnn-type lstm --save-dir models/crnn_unilstm --epochs 20
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from src.data.dataloader import create_dataloaders
from src.models.crnn import build_model_from_config
from src.text.text_encoder import VietnameseTextEncoder, build_and_save_vocab
from src.training.trainer import CRNNTrainer
from src.utils import load_config, resolve_path, set_seed, setup_logger


def run_training(
    config_path: Optional[str] = None,
    rnn_type: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    save_dir: Optional[str] = None,
    plot_name: Optional[str] = None,
    resume_path: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
) -> dict:
    """Điều phối tải config, vocab, DataLoader, mô hình và chạy CRNNTrainer."""
    cfg = load_config(config_path)
    set_seed(int(cfg["project"]["seed"]))

    if rnn_type is not None:
        cfg["model"]["rnn_type"] = rnn_type
    if epochs is not None:
        cfg["training"]["epochs"] = epochs
    if batch_size is not None:
        cfg["training"]["batch_size"] = batch_size
    if lr is not None:
        cfg["training"]["learning_rate"] = lr
    if save_dir is not None:
        cfg["training"]["save_dir"] = save_dir

    target_save_dir = resolve_path(cfg["training"]["save_dir"])
    target_save_dir.mkdir(parents=True, exist_ok=True)

    active_rnn = str(cfg["model"]["rnn_type"]).lower()
    label_map = {
        "bilstm": "CRNN + BiLSTM + CTC",
        "lstm": "CRNN + LSTM 1 chiều + CTC",
        "none": "CNN + CTC (không RNN)",
    }
    model_label = label_map.get(active_rnn, f"CRNN ({active_rnn}) + CTC")

    log_file = resolve_path(cfg["training"]["log_dir"]) / f"train_{active_rnn}.log"
    logger = setup_logger(f"train_{active_rnn}", log_file=log_file)

    # Đảm bảo vocab.json tồn tại và thống nhất
    default_vocab_path = resolve_path("models/crnn/vocab.json")
    target_vocab_path = target_save_dir / "vocab.json"
    if target_vocab_path.exists():
        text_encoder = VietnameseTextEncoder.load(target_vocab_path)
    elif default_vocab_path.exists():
        text_encoder = VietnameseTextEncoder.load(default_vocab_path)
        text_encoder.save(target_vocab_path)
    else:
        text_encoder = build_and_save_vocab(config_path=config_path)
        text_encoder.save(target_vocab_path)

    train_loader, val_loader, _ = create_dataloaders(
        cfg,
        text_encoder,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
    )
    model = build_model_from_config(cfg, vocab_size=text_encoder.vocab_size)

    plot_filename = plot_name or f"training_curves_{active_rnn}.png"
    plot_path = resolve_path(cfg["training"]["plot_dir"]) / plot_filename

    trainer = CRNNTrainer(
        model=model,
        cfg=cfg,
        text_encoder=text_encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        save_dir=target_save_dir,
        plot_path=plot_path,
        model_label=model_label,
        logger=logger,
    )

    effective_resume = resume_path or cfg["training"].get("resume_from")
    if effective_resume:
        trainer.resume_from_checkpoint(resolve_path(effective_resume))

    return trainer.fit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình nhận dạng chữ viết tay tiếng Việt.")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn file config.yaml")
    parser.add_argument("--rnn-type", type=str, default=None, choices=["bilstm", "lstm", "none"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--plot-name", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn last_checkpoint.pth để tiếp tục")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    run_training(
        config_path=args.config,
        rnn_type=args.rnn_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        plot_name=args.plot_name,
        resume_path=args.resume,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )


if __name__ == "__main__":
    main()
