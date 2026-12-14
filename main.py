"""Điểm vào CLI thống nhất cho toàn bộ hệ thống Vietnamese Handwritten Text Recognition.

Các lệnh hỗ trợ:
  python main.py download       # Tải, xác minh schema & chia dữ liệu train/val/test
  python main.py eda            # Phân tích khám phá dữ liệu & xuất biểu đồ EDA
  python main.py preprocess     # Kiểm tra & vẽ so sánh tiền xử lý ảnh
  python main.py vocab          # Xây dựng & kiểm tra bộ từ điển ký tự NFC
  python main.py train          # Huấn luyện mô hình CRNN + BiLSTM + CTC
  python main.py eval           # Đánh giá CER/WER, confusion matrix & phân tích lỗi
  python main.py predict --image <path>   # Suy luận trên ảnh chữ viết tay mới
  python main.py adapt --engine vietocr   # Học thêm từ các mẫu người dùng đã sửa sai
  python main.py app            # Khởi chạy ứng dụng demo Streamlit
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.utils import resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vietnamese Handwritten Text Recognition System — CLI điều phối"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Tải và xác minh bộ dữ liệu")
    p_dl.add_argument("--config", type=str, default=None)
    p_dl.add_argument("--force", action="store_true")

    p_eda = sub.add_parser("eda", help="Chạy phân tích dữ liệu (EDA)")
    p_eda.add_argument("--config", type=str, default=None)

    p_pre = sub.add_parser("preprocess", help="Trực quan hóa so sánh tiền xử lý ảnh")
    p_pre.add_argument("--config", type=str, default=None)
    p_pre.add_argument("--sample-index", type=int, default=12)

    p_voc = sub.add_parser("vocab", help="Xây dựng Character Vocabulary tiếng Việt NFC")
    p_voc.add_argument("--config", type=str, default=None)

    p_tr = sub.add_parser("train", help="Huấn luyện mô hình CRNN + CTC")
    p_tr.add_argument("--config", type=str, default=None)
    p_tr.add_argument("--rnn-type", type=str, default=None, choices=["bilstm", "lstm", "none"])
    p_tr.add_argument("--epochs", type=int, default=None)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--lr", type=float, default=None)
    p_tr.add_argument("--save-dir", type=str, default=None)
    p_tr.add_argument("--resume", type=str, default=None)

    p_ev = sub.add_parser("eval", help="Đánh giá mô hình trên tập val/test")
    p_ev.add_argument("--model-dir", type=str, default="models/crnn")
    p_ev.add_argument("--split", type=str, default="test", choices=["val", "test"])
    p_ev.add_argument("--decode", type=str, default="greedy", choices=["greedy", "beam_search"])
    p_ev.add_argument("--beam-width", type=int, default=5)
    p_ev.add_argument("--prefix", type=str, default="crnn_bilstm")

    p_pr = sub.add_parser("predict", help="Nhận dạng chữ viết tay từ ảnh mới")
    p_pr.add_argument("--image", type=str, required=True)
    p_pr.add_argument("--model-dir", type=str, default="models/crnn")
    p_pr.add_argument("--decode", type=str, default="greedy", choices=["greedy", "beam_search"])
    p_pr.add_argument("--beam-width", type=int, default=5)

    p_ad = sub.add_parser("adapt", help="Học thêm (Incremental Fine-tuning) từ kho mẫu người dùng đã sửa")
    p_ad.add_argument("--engine", type=str, default="vietocr", choices=["vietocr", "crnn"])
    p_ad.add_argument("--epochs", type=int, default=6)
    p_ad.add_argument("--replay-size", type=int, default=48)
    p_ad.add_argument("--lr", type=float, default=None)
    p_ad.add_argument("--from-base", action="store_true", help="Bắt đầu lại từ bản gốc thay vì bản đã học thêm")

    p_app = sub.add_parser("app", help="Chạy giao diện demo Streamlit")
    p_app.add_argument("--port", type=int, default=8501)

    args = parser.parse_args()

    if args.command == "download":
        from src.data.download import run_download_pipeline

        run_download_pipeline(config_path=args.config, force_redownload=args.force)
    elif args.command == "eda":
        from src.data.eda import run_eda

        run_eda(config_path=args.config)
    elif args.command == "preprocess":
        from src.preprocessing.preprocessing import visualize_preprocessing_comparison

        visualize_preprocessing_comparison(
            config_path=args.config, sample_index=args.sample_index
        )
    elif args.command == "vocab":
        from src.text.text_encoder import build_and_save_vocab

        build_and_save_vocab(config_path=args.config)
    elif args.command == "train":
        from src.training.train import run_training

        run_training(
            config_path=args.config,
            rnn_type=args.rnn_type,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_dir=args.save_dir,
            resume_path=args.resume,
        )
    elif args.command == "eval":
        from src.evaluation.evaluation import evaluate_checkpoint

        evaluate_checkpoint(
            model_dir=resolve_path(args.model_dir),
            split=args.split,
            decode_method=args.decode,
            beam_width=args.beam_width,
            output_prefix=args.prefix,
        )
    elif args.command == "predict":
        from src.inference.predict import VietnameseHTRPredictor

        predictor = VietnameseHTRPredictor(model_dir=resolve_path(args.model_dir))
        res = predictor.predict(args.image, decode_method=args.decode, beam_width=args.beam_width)
        print(f"Văn bản dự đoán: {res['text']}")
        print(
            f"Thời gian: {res['inference_time_ms']:.2f} ms | "
            f"Độ tự tin đường đi: {res['sequence_confidence']*100:.2f}%"
        )
    elif args.command == "adapt":
        from src.training.incremental_train import incremental_train_crnn, incremental_train_vietocr

        def _cb(ep: int, tot: int, loss_v: float, msg: str) -> None:
            print(f"  {msg}")

        if args.engine == "vietocr":
            rep = incremental_train_vietocr(
                epochs=args.epochs,
                lr=args.lr if args.lr is not None else 5e-5,
                replay_size=args.replay_size,
                continue_from_adapted=not args.from_base,
                progress_callback=_cb,
            )
        else:
            rep = incremental_train_crnn(
                epochs=args.epochs,
                lr=args.lr if args.lr is not None else 1e-4,
                replay_size=args.replay_size,
                continue_from_adapted=not args.from_base,
                progress_callback=_cb,
            )
        print(
            f"Hoàn tất học thêm ({args.engine}) trong {rep['elapsed_sec']:.1f}s | "
            f"CER mẫu mới: {rep['feedback_cer_before']*100:.2f}% -> {rep['feedback_cer_after']*100:.2f}% | "
            f"CER ôn tập cũ: {rep['val_replay_cer_before']*100:.2f}% -> {rep['val_replay_cer_after']*100:.2f}%"
        )
    elif args.command == "app":
        app_path = Path(__file__).resolve().parent / "app" / "streamlit_app.py"
        cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(args.port)]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
