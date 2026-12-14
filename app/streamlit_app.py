"""Ứng dụng Web Demo hiện đại (Streamlit 1.68) cho Hệ thống Nhận dạng Chữ viết tay Tiếng Việt.

Tính năng nổi bật:
1. Giao diện hiện đại sáng sạch (Hero header, thẻ thông tin mô hình, thẻ kết quả nổi bật, thanh điều khiển gọn).
2. Ba nguồn đầu vào linh hoạt ngay trên Tab chính:
   - ✍️ Viết trực tiếp trên bảng vẽ (HTML5 Canvas mượt, chọn màu mực, độ dày nét, dòng kẻ mờ, tẩy, hoàn tác, 1/nhiều dòng).
   - 📤 Tải ảnh từ máy tính (PNG, JPG, JPEG) hỗ trợ tách nhiều dòng tự động hoặc cắt khung đỏ thủ công.
   - 🧪 Thử nhanh 201 ảnh chữ viết tay thật trong tập Test UIT-HWDB-line kèm đối chiếu CER/WER.
3. Đa động cơ nhận dạng (tự động nhận diện bản Đã Học Thêm):
   - VietOCR Đã Học Thêm / VietOCR Fine-tuned (Mixed Replay) / VietOCR ONNX / VietOCR General.
   - CRNN + BiLSTM Đã Học Thêm / CRNN + BiLSTM + CTC Gốc / Các bản đối chứng.
4. Human-in-the-Loop (Sửa kết quả sai & Dạy lại mô hình chống quên chữ cũ ngay trên giao diện web).
"""

from __future__ import annotations

import hashlib
import html
import importlib
import io
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.writing_pad as writing_pad_module
import src.data.feedback_store as feedback_module
import src.inference.predict as predict_module
import src.inference.vietocr_engine as vietocr_module
import src.preprocessing.line_segmenter as seg_module
import src.training.incremental_train as inc_train_module
from src.utils import load_json

st.set_page_config(
    page_title="Nhận Dạng Chữ Viết Tay Tiếng Việt — AI HTR",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Tổng thể trang */
        .block-container {
            padding-top: 1.15rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1240px;
        }
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem !important;
        }

        /* Hero Banner đầu trang */
        .vhtr-hero {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 58%, #0284C7 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.7rem;
            border-radius: 18px;
            box-shadow: 0 8px 26px rgba(30, 58, 138, 0.18);
            margin-bottom: 1.25rem;
        }
        .vhtr-hero h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.015em;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .vhtr-hero p {
            margin: 0.4rem 0 0.85rem 0;
            font-size: 0.96rem;
            color: rgba(255, 255, 255, 0.90);
            line-height: 1.45;
        }
        .vhtr-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .vhtr-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(255, 255, 255, 0.16);
            backdrop-filter: blur(6px);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #FFFFFF;
            font-size: 0.82rem;
            font-weight: 600;
            padding: 4px 12px;
            border-radius: 999px;
        }

        /* Thẻ thông số mô hình trên Sidebar */
        .vhtr-model-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 12px 14px;
            margin: 8px 0 12px 0;
            font-size: 0.86rem;
        }
        .vhtr-model-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 4px 0;
            border-bottom: 1px dashed #E2E8F0;
        }
        .vhtr-model-row:last-child {
            border-bottom: none;
        }
        .vhtr-model-k {
            color: #64748B;
            font-weight: 500;
        }
        .vhtr-model-v {
            color: #0F172A;
            font-weight: 700;
            text-align: right;
        }

        /* Thẻ kết quả nhận dạng nổi bật */
        .vhtr-result-card {
            background: #FFFFFF;
            border: 1px solid #BBF7D0;
            border-left: 6px solid #10B981;
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 4px 16px rgba(16, 185, 129, 0.09);
            margin: 0.5rem 0 0.9rem 0;
        }
        .vhtr-result-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #059669;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .vhtr-result-text {
            font-size: 1.32rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.58;
            white-space: pre-wrap;
            word-break: break-word;
        }

        /* Thẻ tiêu đề section */
        .vhtr-section-title {
            font-size: 1.06rem;
            font-weight: 700;
            color: #1E293B;
            margin: 0.9rem 0 0.45rem 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Làm đẹp metric card của Streamlit */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 10px 14px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.82rem !important;
            color: #64748B !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
            color: #0F172A !important;
            font-weight: 700 !important;
        }

        /* Làm đẹp Tab bar */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: #FFFFFF;
            padding: 6px;
            border-radius: 14px;
            border: 1px solid #E2E8F0;
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 8px 18px !important;
            font-weight: 600 !important;
            color: #475569 !important;
        }
        .stTabs [aria-selected="true"] {
            background: #EFF6FF !important;
            color: #1D4ED8 !important;
        }

        /* Nút chính mềm mại */
        button[kind="primary"] {
            border-radius: 10px !important;
            font-weight: 700 !important;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.22);
        }
        button[kind="secondary"] {
            border-radius: 10px !important;
            font-weight: 600 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def list_local_crnn_models() -> dict[str, Path]:
    models_root = PROJECT_ROOT / "models"
    found: dict[str, Path] = {}
    if not models_root.exists():
        return found
    for sub in sorted(models_root.iterdir()):
        if sub.is_dir() and (sub / "best_model.pth").exists() and (sub / "vocab.json").exists():
            found[sub.name] = sub
    return found


def _file_mtime_token(path_str: str) -> float:
    p = Path(path_str)
    if p.is_dir():
        bm = p / "best_model.pth"
        return bm.stat().st_mtime if bm.exists() else 0.0
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_resource(show_spinner="Đang nạp mô hình CRNN tự huấn luyện...")
def get_crnn_predictor(model_dir_str: str, mtime_token: float = 0.0):
    importlib.reload(predict_module)
    return predict_module.VietnameseHTRPredictor(model_dir=model_dir_str)


@st.cache_resource(show_spinner="Đang nạp VietOCR Handwriting Fine-tuned...")
def get_vietocr_finetuned(weights_path_str: str, mtime_token: float = 0.0):
    importlib.reload(vietocr_module)
    return vietocr_module.VietOCRFinetunedPredictor(weights_path=weights_path_str)


@st.cache_resource(show_spinner="Đang nạp VietOCR Handwriting (Pretrained 60k dòng — ONNX)...")
def get_vietocr_hw(version: int = 2):
    importlib.reload(vietocr_module)
    return vietocr_module.VietOCRHandwritingONNX(
        cache_dir=PROJECT_ROOT / "models" / "vietocr_handwriting_onnx"
    )


@st.cache_resource(show_spinner="Đang nạp VietOCR General (vgg_transformer)...")
def get_vietocr_general(version: int = 2):
    importlib.reload(vietocr_module)
    return vietocr_module.VietOCRGeneralPredictor()


def load_sample_test_image(index: int) -> tuple[Optional[Image.Image], str]:
    splits_path = PROJECT_ROOT / "data" / "metadata" / "splits.json"
    if not splits_path.exists():
        return None, ""
    try:
        from datasets import Dataset, DatasetDict, load_from_disk

        splits = load_json(splits_path)
        ds = load_from_disk(splits["local_arrow_dir"])
        if isinstance(ds, Dataset):
            ds = DatasetDict({"train": ds})
        test_refs = splits["splits"]["test"]
        ref = test_refs[index % len(test_refs)]
        sample = ds[ref["hf_split"]][ref["index"]]
        return sample[splits["image_column"]], str(sample[splits["text_column"]])
    except Exception:
        return None, ""


def _image_signature(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").resize((64, 32)).save(buf, format="PNG")
    return hashlib.md5(buf.getvalue()).hexdigest()[:12]


def _render_model_info_card(rows: List[tuple[str, str]]) -> None:
    html_rows = "".join(
        f'<div class="vhtr-model-row"><span class="vhtr-model-k">{html.escape(k)}</span>'
        f'<span class="vhtr-model-v">{html.escape(str(v))}</span></div>'
        for k, v in rows
    )
    st.markdown(f'<div class="vhtr-model-card">{html_rows}</div>', unsafe_allow_html=True)


def _execute_ocr(
    predictor: Any,
    target_image: Image.Image,
    multiline: bool,
    auto_invert: bool,
    decode_method: str,
    beam_width: int,
    override_denoise: str,
    override_deskew: bool,
    override_crop: bool,
    extra_pad_y: float,
    filename_stem: str,
    engine_label: str,
    ground_truth_ref: Optional[str] = None,
    from_writing_pad: bool = False,
) -> Dict[str, Any]:
    """Chạy suy luận thống nhất cho cả Bảng viết tay, Ảnh tải lên và Mẫu Test."""
    importlib.reload(seg_module)
    t_all_0 = time.perf_counter()

    if multiline:
        lines, _ = seg_module.segment_text_lines(
            target_image, auto_invert_dark_bg=(False if from_writing_pad else auto_invert)
        )
        line_results: List[Dict[str, Any]] = []
        for item in lines:
            r = predictor.predict(
                image_source=item["image"],
                decode_method=decode_method,
                beam_width=beam_width,
                override_denoise=override_denoise,
                override_deskew=override_deskew,
                override_crop=override_crop,
                auto_invert_dark_bg=False,
                extra_pad_y_ratio=extra_pad_y,
            )
            r["line_idx"] = item["line_idx"]
            line_results.append(r)

        total_ms = (time.perf_counter() - t_all_0) * 1000.0
        predicted_text = "\n".join(r["text"] for r in line_results if r["text"])
        avg_conf = sum(r["sequence_confidence"] for r in line_results) / max(len(line_results), 1)
        vis_boxes = seg_module.draw_segmented_lines(target_image, lines)

        return {
            "mode": "multiline",
            "sig": _image_signature(target_image),
            "run_id": f"{time.time():.4f}",
            "filename_stem": filename_stem,
            "engine_label": engine_label,
            "auto_invert": False if from_writing_pad else auto_invert,
            "orig_w": target_image.size[0],
            "lines": lines,
            "line_results": line_results,
            "vis_boxes": vis_boxes,
            "total_ms": total_ms,
            "predicted_text": predicted_text,
            "avg_conf": avg_conf,
            "ground_truth_ref": ground_truth_ref,
        }

    # Chế độ 1 dòng: nếu từ bảng viết tay thì cắt gọn nền trắng chừa lề an toàn để chữ rõ nét nhất
    img_for_model = (
        writing_pad_module.crop_canvas_ink_safely(target_image)
        if from_writing_pad
        else target_image
    )
    result = predictor.predict(
        image_source=img_for_model,
        decode_method=decode_method,
        beam_width=beam_width,
        override_denoise=override_denoise,
        override_deskew=override_deskew,
        override_crop=override_crop,
        auto_invert_dark_bg=(False if from_writing_pad else auto_invert),
        extra_pad_y_ratio=extra_pad_y,
    )
    return {
        "mode": "single",
        "sig": _image_signature(img_for_model),
        "run_id": f"{time.time():.4f}",
        "filename_stem": filename_stem,
        "engine_label": engine_label,
        "auto_invert": False if from_writing_pad else auto_invert,
        "target_image": img_for_model.copy(),
        "result": result,
        "predicted_text": result["text"],
        "ground_truth_ref": ground_truth_ref,
    }


def main() -> None:
    inject_custom_css()

    local_crnn = list_local_crnn_models()
    ft_weights = PROJECT_ROOT / "models" / "vietocr_finetuned" / "best_vietocr.pth"
    adapted_vietocr_weights = PROJECT_ROOT / "models" / "vietocr_adapted" / "best_vietocr.pth"
    feedback_samples = feedback_module.list_feedback_samples()

    engine_options: Dict[str, tuple[str, str]] = {}
    if adapted_vietocr_weights.exists():
        engine_options["✨ VietOCR Đã Học Thêm (Từ mẫu bạn sửa)"] = ("vietocr_ft", str(adapted_vietocr_weights))
    if ft_weights.exists():
        engine_options["🏆 VietOCR Fine-tuned (Khuyên dùng)"] = ("vietocr_ft", str(ft_weights))
    engine_options["⭐ VietOCR Handwriting Gốc (ONNX 60k dòng)"] = ("vietocr_hw", "")
    engine_options["📄 VietOCR General (Chuyên chữ đánh máy)"] = ("vietocr_gen", "")
    if "crnn_adapted" in local_crnn:
        engine_options["✨ CRNN + BiLSTM Đã Học Thêm"] = ("crnn", str(local_crnn["crnn_adapted"]))
    if "crnn" in local_crnn:
        engine_options["🧠 CRNN + BiLSTM + CTC (Nhanh nhất)"] = ("crnn", str(local_crnn["crnn"]))
    for k, p in local_crnn.items():
        if k not in ("crnn", "crnn_adapted"):
            engine_options[f"🔬 Đối chứng CRNN ({k})"] = ("crnn", str(p))

    # ===== SIDEBAR GỌN GÀNG =====
    with st.sidebar:
        st.markdown("### ⚙️ Cấu hình Mô hình")
        chosen_label = st.selectbox(
            "Chọn Engine nhận dạng",
            options=list(engine_options.keys()),
            index=0,
        )
        engine_kind, engine_path = engine_options[chosen_label]

        if engine_kind == "vietocr_ft":
            predictor: Any = get_vietocr_finetuned(engine_path, _file_mtime_token(engine_path))
            is_adapted = "vietocr_adapted" in engine_path
            _render_model_info_card(
                [
                    ("Kiến trúc", "VGG19-BN + Transformer"),
                    ("Tham số", predictor.meta.get("parameters", "37.6M")),
                    ("Thiết bị", str(predictor.meta.get("device", "cpu")).upper()),
                    ("Trạng thái", "Đã học thêm" if is_adapted else "Mixed Replay (8 ep)"),
                ]
            )
            active_device = str(predictor.meta.get("device", "cpu")).upper()
        elif engine_kind == "vietocr_hw":
            predictor = get_vietocr_hw()
            _render_model_info_card(
                [
                    ("Kiến trúc", "VGG19-BN + Transformer"),
                    ("Từ điển", f"{predictor.meta.get('vocab_size', 233)} ký tự"),
                    ("Thiết bị", "ONNX CPU (FP16)"),
                    ("Nguồn", "Pretrained 60k dòng"),
                ]
            )
            active_device = "ONNX CPU"
        elif engine_kind == "vietocr_gen":
            predictor = get_vietocr_general()
            _render_model_info_card(
                [
                    ("Kiến trúc", "VGG19-BN + Transformer"),
                    ("Thiết bị", str(predictor.meta.get("device", "cpu")).upper()),
                    ("Thế mạnh", "Chữ in / đánh máy"),
                ]
            )
            active_device = str(predictor.meta.get("device", "cpu")).upper()
        else:
            predictor = get_crnn_predictor(engine_path, _file_mtime_token(engine_path))
            val_cer_s = (
                f"{predictor.meta['best_val_cer'] * 100:.2f}%"
                if predictor.meta.get("best_val_cer") is not None
                else "N/A"
            )
            _render_model_info_card(
                [
                    ("Kiến trúc", f"CRNN ({predictor.cfg['model'].get('rnn_type', 'bilstm')}) + CTC"),
                    ("Tham số", f"{predictor.meta['parameters']:,}"),
                    ("Val CER", val_cer_s),
                    ("Thiết bị", str(predictor.meta["device"]).upper()),
                ]
            )
            active_device = str(predictor.meta["device"]).upper()

        decode_method = "greedy"
        beam_width = 5
        override_crop = True
        override_deskew = False
        override_denoise = "none"
        extra_pad_y = 0.0

        with st.expander("🛠️ Tùy chọn tiền xử lý & giải mã", expanded=False):
            show_preproc = st.checkbox("Hiển thị ảnh sau tiền xử lý / khung tách dòng", value=True)
            auto_invert = st.checkbox(
                "Tự động đảo màu ảnh nền tối (Dark Mode)",
                value=True,
                help="Tự chuyển ảnh chụp màn hình chữ trắng nền đen sang chữ đen nền trắng.",
            )
            if engine_kind == "crnn":
                decode_label = st.radio(
                    "Giải mã CTC",
                    options=["CTC Prefix Beam Search", "Greedy Decoding (nhanh)"],
                    index=0,
                )
                decode_method = "beam_search" if "Beam" in decode_label else "greedy"
                if decode_method == "beam_search":
                    beam_width = st.slider("Độ rộng Beam", 2, 15, 5)
                override_crop = st.checkbox("Cắt viền an toàn (Cropping)", value=True)
                override_deskew = st.checkbox("Tự động chỉnh nghiêng (Deskew)", value=False)
                extra_pad_y = st.slider("Đệm lề dọc (cụm chữ ngắn)", 0.0, 0.45, 0.0, 0.05)
                override_denoise = st.selectbox(
                    "Bộ lọc khử nhiễu",
                    options=["none", "bilateral", "gaussian", "median"],
                    index=0,
                )

        st.markdown("---")
        st.caption(
            f"📚 **Kho học thêm:** {len(feedback_samples)} mẫu đã lưu\n\n"
            "💡 *Mẹo:* Khi viết trực tiếp trên bảng, nên dùng **VietOCR Fine-tuned** để đọc chuẩn nhất."
        )

    # ===== HERO HEADER =====
    short_engine = chosen_label.split("(")[0].strip()
    st.markdown(
        f"""
        <div class="vhtr-hero">
            <h1>✍️ Hệ Thống Nhận Dạng Chữ Viết Tay Tiếng Việt</h1>
            <p>Viết trực tiếp trên bảng web hoặc tải ảnh văn bản tiếng Việt có dấu (1 dòng & nhiều dòng), chỉnh sửa lỗi sai và dạy lại mô hình ngay lập tức.</p>
            <div class="vhtr-badges">
                <span class="vhtr-badge">🤖 {html.escape(short_engine)}</span>
                <span class="vhtr-badge">⚡ Thiết bị: {html.escape(active_device)}</span>
                <span class="vhtr-badge">🎓 Kho mẫu học thêm: {len(feedback_samples)} mẫu</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_demo, tab_adapt, tab_results = st.tabs(
        [
            "✍️ Viết & Nhận dạng",
            f"🎓 Kho mẫu sửa & Dạy lại ({len(feedback_samples)})",
            "📊 Kết quả thực nghiệm & EDA",
        ]
    )

    # ==================== TAB 1: BẢNG VIẾT TAY + TẢI ẢNH + CHỈNH SỬA ====================
    with tab_demo:
        source_mode = st.radio(
            "Chọn cách nhập chữ viết tay:",
            options=[
                "✍️ Viết trực tiếp trên bảng",
                "📤 Tải ảnh từ máy (PNG, JPG)",
                "🧪 Thử mẫu Test thật (UIT-HWDB)",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )

        # --- NGUỒN 1: VIẾT TRỰC TIẾP TRÊN BẢNG ---
        if source_mode.startswith("✍️"):
            c_hdr, c_opt = st.columns([3, 1.5])
            c_hdr.markdown('<div class="vhtr-section-title">1. Bảng viết tay trực tiếp</div>', unsafe_allow_html=True)
            pad_multiline = c_opt.checkbox(
                "Tự động tách nhiều dòng khi viết",
                value=False,
                help="Bật tùy chọn này nếu bạn bấm 'Mở rộng' và viết từ 2 dòng trở lên trên bảng.",
            )

            pad_img, pad_just_submitted, pad_is_tall = writing_pad_module.render_writing_pad(key="vhtr_live_pad")

            if pad_just_submitted:
                if pad_img is None:
                    st.warning("Bảng đang trống — hãy viết ít nhất một từ rồi bấm nhận dạng nhé!")
                else:
                    use_multi = pad_multiline or pad_is_tall
                    with st.spinner("Đang nhận dạng chữ bạn vừa viết..."):
                        st.session_state["last_ocr"] = _execute_ocr(
                            predictor=predictor,
                            target_image=pad_img,
                            multiline=use_multi,
                            auto_invert=False,
                            decode_method=decode_method,
                            beam_width=beam_width,
                            override_denoise=override_denoise,
                            override_deskew=override_deskew,
                            override_crop=override_crop,
                            extra_pad_y=extra_pad_y,
                            filename_stem="bang_viet_tay",
                            engine_label=chosen_label,
                            ground_truth_ref=None,
                            from_writing_pad=True,
                        )

        # --- NGUỒN 2 & 3: TẢI ẢNH HOẶC THỬ MẪU TEST ---
        else:
            input_image: Optional[Image.Image] = None
            ground_truth_ref: Optional[str] = None
            filename_stem = "ket_qua_htr"

            if source_mode.startswith("📤"):
                uploaded = st.file_uploader(
                    "Kéo thả hoặc chọn ảnh chữ viết tay / văn bản đánh máy (PNG, JPG, JPEG)",
                    type=["png", "jpg", "jpeg"],
                )
                if uploaded is not None:
                    input_image = Image.open(uploaded)
                    filename_stem = Path(uploaded.name).stem
            else:
                col_idx, col_gt = st.columns([1.2, 3])
                sample_idx = col_idx.number_input(
                    "Chỉ số mẫu Test (0 – 200):",
                    min_value=0,
                    max_value=200,
                    value=7,
                    step=1,
                )
                input_image, ground_truth_ref = load_sample_test_image(int(sample_idx))
                filename_stem = f"test_sample_{int(sample_idx)}"
                if ground_truth_ref:
                    col_gt.info(f"**Nhãn gốc (Ground Truth):** {ground_truth_ref}")

            if input_image is None:
                st.info("👆 Hãy tải lên một ảnh chữ viết tay hoặc chọn mẫu Test để bắt đầu nhận dạng.")
            else:
                with st.container(border=True):
                    st.markdown('<div class="vhtr-section-title">1. Ảnh đầu vào & Chế độ xử lý dòng</div>', unsafe_allow_html=True)
                    orig_w, orig_h = input_image.size
                    orig_ar = orig_w / max(orig_h, 1)
                    likely_multiline = (orig_ar < 4.2 and orig_h > 110 and source_mode.startswith("📤"))

                    layout_options = [
                        "Nhận dạng trực tiếp 1 dòng",
                        "Tự động tách nhiều dòng (đoạn văn / trang vở)",
                        "Cắt chọn thủ công 1 dòng (khung đỏ)",
                    ]
                    layout_mode = st.radio(
                        "Chế độ đọc ảnh:",
                        options=layout_options,
                        index=1 if likely_multiline else 0,
                        horizontal=True,
                    )

                    target_image = input_image
                    if layout_mode.startswith("Cắt chọn"):
                        c_top, c_bot, c_left, c_right = st.columns(4)
                        y1_pct = c_top.slider("Lề trên (%)", 0, 95, 0)
                        y2_pct = c_bot.slider("Lề dưới (%)", 5, 100, 100)
                        x1_pct = c_left.slider("Lề trái (%)", 0, 95, 0)
                        x2_pct = c_right.slider("Lề phải (%)", 5, 100, 100)
                        y2_pct = max(y2_pct, min(100, y1_pct + 5))
                        x2_pct = max(x2_pct, min(100, x1_pct + 5))

                        x1, x2 = int(orig_w * x1_pct / 100), int(orig_w * x2_pct / 100)
                        y1, y2 = int(orig_h * y1_pct / 100), int(orig_h * y2_pct / 100)
                        preview_box = input_image.convert("RGB").copy()
                        draw = ImageDraw.Draw(preview_box)
                        draw.rectangle([x1, y1, x2, y2], outline=(220, 38, 38), width=max(2, orig_h // 150))
                        st.image(
                            preview_box,
                            caption=f"Vùng khung đỏ sẽ cắt ({x2 - x1}×{y2 - y1} px)",
                            use_container_width=True,
                        )
                        target_image = input_image.crop((x1, y1, x2, y2))
                    else:
                        st.image(
                            input_image,
                            caption=f"Ảnh gốc — {orig_w}×{orig_h} px (tỷ lệ W/H = {orig_ar:.2f})",
                            width=min(max(orig_w, 320), 920),
                        )

                    if st.button("🚀 Nhận dạng văn bản", type="primary", use_container_width=True):
                        with st.spinner("Đang tiền xử lý và nhận dạng..."):
                            st.session_state["last_ocr"] = _execute_ocr(
                                predictor=predictor,
                                target_image=target_image,
                                multiline=layout_mode.startswith("Tự động tách"),
                                auto_invert=auto_invert,
                                decode_method=decode_method,
                                beam_width=beam_width,
                                override_denoise=override_denoise,
                                override_deskew=override_deskew,
                                override_crop=override_crop,
                                extra_pad_y=extra_pad_y,
                                filename_stem=filename_stem,
                                engine_label=chosen_label,
                                ground_truth_ref=ground_truth_ref,
                                from_writing_pad=False,
                            )

        # ==================== HIỂN THỊ KẾT QUẢ & CHỈNH SỬA ====================
        last_ocr = st.session_state.get("last_ocr")
        if last_ocr is not None:
            predicted_text = last_ocr["predicted_text"]
            run_id = last_ocr["run_id"]

            st.markdown('<div class="vhtr-section-title">2. Kết quả nhận dạng</div>', unsafe_allow_html=True)
            safe_display = html.escape(predicted_text) if predicted_text else "(Không phát hiện ký tự nào)"
            st.markdown(
                f"""
                <div class="vhtr-result-card">
                    <div class="vhtr-result-label">Văn bản tiếng Việt nhận dạng được</div>
                    <div class="vhtr-result-text">{safe_display}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if last_ocr["mode"] == "multiline":
                lines = last_ocr["lines"]
                line_results = last_ocr["line_results"]
                m1, m2, m3 = st.columns(3)
                m1.metric("Số dòng phát hiện", f"{len(lines)} dòng")
                m2.metric("Tổng thời gian", f"{last_ocr['total_ms']:.1f} ms")
                m3.metric("Độ tin cậy trung bình", f"{last_ocr['avg_conf'] * 100:.1f}%")

                if show_preproc:
                    with st.expander(f"🖼️ Xem khung tách {len(lines)} dòng và chi tiết từng dòng", expanded=True):
                        st.image(
                            last_ocr["vis_boxes"],
                            caption=f"Các khung xanh đánh số L1..L{len(lines)}",
                            width=min(max(last_ocr["orig_w"], 320), 860),
                        )
                        for item, r in zip(lines, line_results):
                            st.markdown(
                                f"**Dòng {item['line_idx']}** (`{r['inference_time_ms']:.0f} ms` | tin cậy `{r['sequence_confidence']*100:.1f}%`): `{r['text']}`"
                            )
                            st.image(item["image"], width=min(max(item["image"].size[0], 180), 680))
            else:
                result = last_ocr["result"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Tổng thời gian", f"{result['inference_time_ms']:.1f} ms")
                m2.metric("Tiền xử lý", f"{result['preprocess_time_ms']:.1f} ms")
                m3.metric("Mô hình AI", f"{result['model_time_ms']:.1f} ms")
                m4.metric(
                    "Độ tin cậy chuỗi*",
                    f"{result['sequence_confidence'] * 100:.1f}%",
                    help=result["confidence_note"],
                )

                if last_ocr.get("ground_truth_ref"):
                    from src.evaluation.evaluation import compute_cer, compute_wer

                    gt_ref = last_ocr["ground_truth_ref"]
                    s_cer = compute_cer([gt_ref], [predicted_text])["cer"] * 100.0
                    s_wer = compute_wer([gt_ref], [predicted_text])["wer"] * 100.0
                    st.info(f"📏 Đối chiếu nhãn gốc: **CER = {s_cer:.2f}%** | **WER = {s_wer:.2f}%**")

                if show_preproc:
                    with st.expander("🖼️ Xem ảnh sau tiền xử lý đưa vào mô hình", expanded=False):
                        proc_img: Image.Image = result["preprocessed_image"]
                        st.image(
                            proc_img,
                            caption=(
                                f"Ảnh chuẩn hóa ({proc_img.size[0]}×{proc_img.size[1]} px) "
                                f"| Tensor: {result['input_tensor_shape']} | Timesteps: {result['timesteps']}"
                            ),
                            width=min(max(proc_img.size[0], 180), 820),
                        )

            col_copy, col_dl = st.columns([3.2, 1.1])
            with col_copy:
                st.code(predicted_text, language=None)
            with col_dl:
                st.download_button(
                    label="💾 Tải xuống (.TXT)",
                    data=predicted_text.encode("utf-8"),
                    file_name=f"{last_ocr['filename_stem']}_ocr.txt",
                    mime="text/plain; charset=utf-8",
                    use_container_width=True,
                )

            # --- KHU VỰC CHỈNH SỬA & LƯU HỌC THÊM ---
            with st.container(border=True):
                st.markdown(
                    '<div class="vhtr-section-title">3. ✏️ Sửa nếu mô hình đọc sai & Lưu để dạy lại</div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Sửa lại chữ/dấu tiếng Việt cho chính xác rồi bấm lưu. Sau khi lưu mẫu, chuyển sang tab "
                    "**🎓 Kho mẫu sửa & Dạy lại** để huấn luyện bổ sung cho kiểu chữ của bạn!"
                )

                if last_ocr["mode"] == "single":
                    edited_text = st.text_input(
                        "Văn bản chuẩn (chỉnh sửa trực tiếp):",
                        value=predicted_text,
                        key=f"edit_single_{run_id}",
                    )
                    c_btn1, c_btn2 = st.columns([2.2, 2])
                    if c_btn1.button(
                        "💾 Lưu mẫu đã sửa vào kho học thêm",
                        key=f"save_single_{run_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        if not edited_text.strip():
                            st.warning("Vui lòng nhập văn bản chuẩn trước khi lưu.")
                        else:
                            rec = feedback_module.save_feedback_sample(
                                image=last_ocr["target_image"],
                                corrected_text=edited_text,
                                original_prediction=predicted_text,
                                source_name=last_ocr["filename_stem"],
                                engine_used=last_ocr["engine_label"],
                                auto_invert_dark_bg=last_ocr["auto_invert"],
                            )
                            st.success(f"✅ Đã lưu mẫu `{rec['id']}`: **{rec['corrected_text']}**")
                            st.rerun()
                    if last_ocr.get("ground_truth_ref") and c_btn2.button(
                        "📋 Lưu nhanh theo nhãn gốc (Ground Truth)",
                        key=f"save_gt_{run_id}",
                        use_container_width=True,
                    ):
                        rec = feedback_module.save_feedback_sample(
                            image=last_ocr["target_image"],
                            corrected_text=last_ocr["ground_truth_ref"],
                            original_prediction=predicted_text,
                            source_name=last_ocr["filename_stem"],
                            engine_used=last_ocr["engine_label"],
                            auto_invert_dark_bg=last_ocr["auto_invert"],
                        )
                        st.success(f"✅ Đã lưu mẫu `{rec['id']}` theo nhãn gốc!")
                        st.rerun()
                else:
                    edited_lines: List[tuple[bool, Dict[str, Any], str, str]] = []
                    for idx_l, (item, r) in enumerate(zip(last_ocr["lines"], last_ocr["line_results"])):
                        with st.container(border=True):
                            c_img, c_txt = st.columns([2, 3])
                            with c_img:
                                st.image(
                                    item["image"],
                                    caption=f"Dòng {item['line_idx']}",
                                    width=min(max(item["image"].size[0], 160), 420),
                                )
                            with c_txt:
                                keep = st.checkbox(
                                    f"Lưu dòng {item['line_idx']}",
                                    value=True,
                                    key=f"keep_l_{run_id}_{idx_l}",
                                )
                                txt_val = st.text_input(
                                    f"Nhãn chuẩn dòng {item['line_idx']}:",
                                    value=r["text"],
                                    key=f"edit_l_{run_id}_{idx_l}",
                                )
                                edited_lines.append((keep, item, txt_val, r["text"]))

                    if st.button(
                        "💾 Lưu các dòng đã chọn vào kho học thêm",
                        key=f"save_multi_{run_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        saved_cnt = 0
                        for keep, item, txt_val, orig_pred in edited_lines:
                            if keep and txt_val.strip():
                                feedback_module.save_feedback_sample(
                                    image=item["image"],
                                    corrected_text=txt_val,
                                    original_prediction=orig_pred,
                                    source_name=f"{last_ocr['filename_stem']}_L{item['line_idx']}",
                                    engine_used=last_ocr["engine_label"],
                                    auto_invert_dark_bg=False,
                                )
                                saved_cnt += 1
                        if saved_cnt > 0:
                            st.success(f"✅ Đã lưu **{saved_cnt} dòng** vào kho học thêm!")
                            st.rerun()
                        else:
                            st.warning("Chưa có dòng hợp lệ nào được chọn.")

    # ==================== TAB 2: KHO MẪU SỬA & DẠY LẠI MÔ HÌNH ====================
    with tab_adapt:
        with st.container(border=True):
            st.markdown(
                '<div class="vhtr-section-title">🎓 Cơ chế học thêm kiểu chữ mới an toàn (Experience Replay)</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                "Hệ thống trộn **các mẫu chữ bạn vừa sửa** (từ bảng viết tay hoặc ảnh tải lên) cùng **dữ liệu ôn tập cũ** "
                "để mô hình học thuộc nét chữ mới mà **không bị quên chữ viết tay hay chữ đánh máy cũ**. "
                "Trọng số gốc luôn được giữ nguyên vẹn và có thể khôi phục bằng 1 cú nhấp chuột."
            )

        with st.expander("➕ Thêm nhanh ảnh 1 dòng chữ mới kèm nhãn đúng (tải từ máy)", expanded=False):
            up_fb = st.file_uploader(
                "Chọn ảnh 1 dòng chữ mới (PNG, JPG, JPEG):",
                type=["png", "jpg", "jpeg"],
                key="fb_quick_upload",
            )
            txt_fb = st.text_input("Nội dung tiếng Việt chuẩn của dòng ảnh:", key="fb_quick_text")
            inv_fb = st.checkbox("Tự đảo màu nếu ảnh nền tối", value=True, key="fb_quick_inv")
            if st.button("➕ Lưu mẫu vào kho", key="fb_quick_add"):
                if up_fb is None or not txt_fb.strip():
                    st.warning("Vui lòng chọn ảnh và nhập đầy đủ văn bản chuẩn.")
                else:
                    rec = feedback_module.save_feedback_sample(
                        image=Image.open(up_fb),
                        corrected_text=txt_fb,
                        original_prediction="(Thêm thủ công)",
                        source_name=Path(up_fb.name).stem,
                        engine_used="manual",
                        auto_invert_dark_bg=inv_fb,
                    )
                    st.success(f"✅ Đã thêm mẫu `{rec['id']}` vào kho!")
                    st.rerun()

        col_h1, col_h2 = st.columns([3.2, 1.1])
        col_h1.markdown(
            f'<div class="vhtr-section-title">📚 Kho mẫu đã sửa ({len(feedback_samples)} mẫu)</div>',
            unsafe_allow_html=True,
        )
        if len(feedback_samples) > 0 and col_h2.button("🗑️ Xóa toàn bộ kho", use_container_width=True):
            n_del = feedback_module.clear_all_feedback()
            st.warning(f"Đã xóa {n_del} mẫu khỏi kho.")
            st.rerun()

        if not feedback_samples:
            st.info(
                "Kho mẫu hiện đang trống. Bạn có thể viết trực tiếp trên bảng ở Tab 1, nhận dạng, sửa lại nếu sai "
                "rồi bấm **Lưu mẫu đã sửa vào kho học thêm**."
            )
        else:
            for rec in reversed(feedback_samples):
                with st.container(border=True):
                    c_img, c_info, c_act = st.columns([2.2, 3.6, 1.2])
                    with c_img:
                        st.image(rec["image_abs_path"], use_container_width=True)
                        st.caption(f"`{rec['id']}` · {rec['created_at']}")
                    with c_info:
                        st.caption(f"Dự đoán trước khi sửa: `{rec.get('original_prediction', '')}`")
                        new_val = st.text_input(
                            "Nhãn đúng dùng để dạy lại:",
                            value=rec["corrected_text"],
                            key=f"upd_txt_{rec['id']}",
                        )
                    with c_act:
                        st.write("")
                        if st.button("💾 Lưu", key=f"btn_upd_{rec['id']}", use_container_width=True):
                            if new_val.strip():
                                feedback_module.update_feedback_text(rec["id"], new_val)
                                st.rerun()
                        if st.button("❌ Xóa", key=f"btn_del_{rec['id']}", use_container_width=True):
                            feedback_module.delete_feedback_sample(rec["id"])
                            st.rerun()

        with st.container(border=True):
            st.markdown('<div class="vhtr-section-title">🚀 Huấn luyện học thêm (Dạy lại mô hình)</div>', unsafe_allow_html=True)
            target_choice = st.radio(
                "Chọn mô hình muốn dạy lại:",
                options=[
                    "VietOCR Fine-tuned (VGG19 + Transformer — Tốt nhất cho nhiều kiểu chữ)",
                    "CRNN + BiLSTM + CTC (Tự huấn luyện — Rất nhanh ~25 giây)",
                ],
                horizontal=False,
            )
            is_vietocr_target = target_choice.startswith("VietOCR")

            c_p1, c_p2, c_p3, c_p4 = st.columns(4)
            adapt_epochs = c_p1.slider("Số lượt học (Epochs)", 2, 20, 6 if is_vietocr_target else 8)
            adapt_replay = c_p2.slider("Mẫu ôn tập cũ (Replay)", 16, 160, 24 if is_vietocr_target else 48, step=8)
            adapt_repeat = c_p3.slider("Lặp mẫu mới / epoch", 2, 15, 6)
            adapt_lr = c_p4.select_slider(
                "Tốc độ học (LR)",
                options=[1e-5, 3e-5, 5e-5, 8e-5, 1e-4, 2e-4],
                value=8e-5 if is_vietocr_target else 1e-4,
                format_func=lambda x: f"{x:.0e}",
            )
            continue_adapted = st.checkbox("Học tiếp từ bản đã học thêm trước đó (nếu có)", value=True)

            col_tr, col_rst = st.columns([3, 1.5])
            train_clicked = col_tr.button(
                "🎓 Bắt đầu dạy lại mô hình ngay",
                type="primary",
                disabled=(len(feedback_samples) == 0),
                use_container_width=True,
            )
            reset_clicked = col_rst.button("↩️ Khôi phục bản gốc", use_container_width=True)

            if reset_clicked:
                ok = inc_train_module.reset_adapted_model("vietocr" if is_vietocr_target else "crnn")
                st.cache_resource.clear()
                if ok:
                    st.success("✅ Đã xóa bản học thêm và quay về mô hình gốc!")
                else:
                    st.info("Hiện chưa có bản học thêm cho mô hình này.")
                st.rerun()

            if train_clicked:
                prog_bar = st.progress(0.0, text="Đang chuẩn bị dữ liệu và nạp mô hình...")
                status_box = st.empty()

                def _on_progress(ep: int, total_ep: int, loss_val: float, msg: str) -> None:
                    prog_bar.progress(min(1.0, ep / max(total_ep, 1)), text=msg)
                    status_box.info(msg)

                try:
                    importlib.reload(inc_train_module)
                    if is_vietocr_target:
                        report = inc_train_module.incremental_train_vietocr(
                            epochs=adapt_epochs,
                            lr=float(adapt_lr),
                            replay_size=adapt_replay,
                            feedback_repeat=adapt_repeat,
                            continue_from_adapted=continue_adapted,
                            progress_callback=_on_progress,
                        )
                    else:
                        report = inc_train_module.incremental_train_crnn(
                            epochs=adapt_epochs,
                            lr=float(adapt_lr),
                            replay_size=adapt_replay,
                            feedback_repeat=adapt_repeat,
                            continue_from_adapted=continue_adapted,
                            progress_callback=_on_progress,
                        )

                    st.cache_resource.clear()
                    st.session_state["last_adapt_report"] = report
                    prog_bar.progress(1.0, text="Hoàn tất dạy lại mô hình!")
                    st.success(
                        f"🎉 Dạy lại thành công trong **{report['elapsed_sec']:.1f} giây**! "
                        "Chọn bản **`✨ Đã Học Thêm`** ở thanh bên trái để kiểm chứng ngay."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Lỗi khi dạy lại mô hình: {exc}")

        adapt_report = st.session_state.get("last_adapt_report")
        if adapt_report is not None:
            st.markdown(
                '<div class="vhtr-section-title">📈 Đối chiếu TRƯỚC và SAU khi dạy lại</div>',
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4 = st.columns(4)
            fb_b = adapt_report["feedback_cer_before"] * 100.0
            fb_a = adapt_report["feedback_cer_after"] * 100.0
            vl_b = adapt_report["val_replay_cer_before"] * 100.0
            vl_a = adapt_report["val_replay_cer_after"] * 100.0
            m1.metric("CER mẫu mới", f"{fb_a:.2f}%", delta=f"{fb_a - fb_b:+.2f}%", delta_color="inverse")
            m2.metric("CER ôn tập chữ cũ", f"{vl_a:.2f}%", delta=f"{vl_a - vl_b:+.2f}%", delta_color="inverse")
            m3.metric("Mẫu mới đã học", f"{adapt_report['num_feedback_samples']} mẫu")
            m4.metric("Thời gian train", f"{adapt_report['elapsed_sec']:.1f} s")

            if adapt_report.get("oov_chars_skipped"):
                st.warning(
                    f"Từ điển CRNN chưa có ký tự `{adapt_report['oov_chars_skipped']}`. "
                    "Hãy chọn **VietOCR Fine-tuned** (233 ký tự) nếu cần học các ký tự đặc biệt này."
                )

            if adapt_report.get("comparisons"):
                df_cmp = pd.DataFrame(adapt_report["comparisons"]).rename(
                    columns={
                        "id": "Mã mẫu",
                        "ground_truth": "Nhãn chuẩn bạn sửa",
                        "pred_before": "Trước khi dạy lại",
                        "pred_after": "Sau khi dạy lại",
                    }
                )
                st.dataframe(df_cmp, use_container_width=True, hide_index=True)

    # ==================== TAB 3: KẾT QUẢ THỰC NGHIỆM & EDA ====================
    with tab_results:
        st.markdown(
            '<div class="vhtr-section-title">🏆 Bảng tổng hợp 8 cấu hình mô hình trên tập Test chính thức (201 dòng)</div>',
            unsafe_allow_html=True,
        )
        comp_csv = PROJECT_ROOT / "outputs" / "predictions" / "model_comparison.csv"
        if comp_csv.exists():
            st.dataframe(pd.read_csv(comp_csv), use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có bảng tổng hợp `outputs/predictions/model_comparison.csv`.")

        plot_dir = PROJECT_ROOT / "outputs" / "plots"
        sub_t1, sub_t2, sub_t3 = st.tabs(["📈 Huấn luyện & Đối chứng", "🔍 Phân tích lỗi & Tiền xử lý", "📊 Khám phá dữ liệu (EDA)"])

        with sub_t1:
            for title, fname in [
                ("Quá trình Fine-tune VietOCR Handwriting (Mixed Replay)", "training_curves_vietocr_ft.png"),
                ("So sánh các biến thể CRNN trên tập Test", "model_comparison.png"),
                ("Quá trình huấn luyện (CRNN + BiLSTM + CTC)", "training_curves_bilstm.png"),
            ]:
                p = plot_dir / fname
                if p.exists():
                    st.markdown(f"#### {title}")
                    st.image(str(p), use_container_width=True)

        with sub_t2:
            for title, fname in [
                ("Ma trận nhầm lẫn ký tự (Test Set)", "crnn_bilstm_test_greedy_confusion_matrix.png"),
                ("So sánh trực quan tiền xử lý & Augmentation", "preprocessing_comparison.png"),
                ("Sơ đồ cơ chế CRNN + BiLSTM + CTC", "diagram_crnn_ctc_walkthrough.png"),
                ("Sơ đồ luồng hoạt động 6 bước của hệ thống", "diagram_system_pipeline.png"),
            ]:
                p = plot_dir / fname
                if p.exists():
                    st.markdown(f"#### {title}")
                    st.image(str(p), use_container_width=True)

        with sub_t3:
            for title, fname in [
                ("Kích thước ảnh & tỷ lệ khung hình", "eda_image_dimensions.png"),
                ("Phân bố độ dài văn bản theo tập dữ liệu", "eda_text_length.png"),
                ("Phân bố thanh điệu & Top 30 ký tự tiếng Việt có dấu", "eda_vietnamese_diacritics.png"),
                ("Các mẫu dòng chữ viết tay thực tế", "eda_sample_lines.png"),
            ]:
                p = plot_dir / fname
                if p.exists():
                    st.markdown(f"#### {title}")
                    st.image(str(p), use_container_width=True)


if __name__ == "__main__":
    main()
