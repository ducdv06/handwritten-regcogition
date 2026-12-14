"""Component Bảng viết tay trực tiếp (HTML5 Canvas) dùng API chính thức `st.components.v2` của Streamlit 1.68.

Ưu điểm:
- Không phụ thuộc thư viện ngoài (`streamlit-drawable-canvas` cũ bị lỗi trên Streamlit mới).
- Hỗ trợ chuột, cảm ứng và bút vẽ (PointerEvent), nội suy đường cong mượt (Quadratic Bezier).
- Dòng kẻ hướng dẫn mờ hiển thị bằng lớp phủ CSS (giúp viết thẳng hàng) nhưng KHÔNG xuất vào ảnh gửi AI,
  bảo đảm ảnh đầu ra luôn là nền trắng tinh nét mực sắc nét.
- Giữ nguyên nét chữ người dùng vừa viết qua các lần rerun của Streamlit.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Optional, Tuple

import streamlit as st
from PIL import Image

_PAD_HTML = """
<div class="vhtr-pad-card">
  <div class="vhtr-toolbar">
    <div class="vhtr-tool-group">
      <button type="button" class="vhtr-btn active" data-action="pen" title="Bút viết">✏️ Bút</button>
      <button type="button" class="vhtr-btn" data-action="eraser" title="Tẩy nét vẽ">🧹 Tẩy</button>
    </div>

    <div class="vhtr-divider"></div>

    <div class="vhtr-tool-group" title="Màu mực">
      <span class="vhtr-label">Mực:</span>
      <button type="button" class="vhtr-swatch active" data-color="#111827" style="background:#111827;" title="Mực đen"></button>
      <button type="button" class="vhtr-swatch" data-color="#1D4ED8" style="background:#1D4ED8;" title="Bút bi xanh"></button>
      <button type="button" class="vhtr-swatch" data-color="#0F2942" style="background:#0F2942;" title="Xanh đen"></button>
    </div>

    <div class="vhtr-divider"></div>

    <div class="vhtr-tool-group">
      <span class="vhtr-label">Nét:</span>
      <input type="range" class="vhtr-slider" data-role="width" min="2" max="12" step="1" value="4" />
      <span class="vhtr-width-val" data-role="width-val">4 px</span>
    </div>

    <div class="vhtr-divider"></div>

    <div class="vhtr-tool-group">
      <button type="button" class="vhtr-btn active" data-action="toggle-guides" title="Bật/tắt dòng kẻ mờ hỗ trợ viết thẳng">📏 Dòng kẻ</button>
      <button type="button" class="vhtr-btn" data-action="toggle-tall" title="Mở rộng bảng để viết nhiều dòng">↕️ Mở rộng</button>
    </div>

    <div class="vhtr-spacer"></div>

    <div class="vhtr-tool-group">
      <button type="button" class="vhtr-btn" data-action="undo" title="Hoàn tác nét vừa viết">↩️ Hoàn tác</button>
      <button type="button" class="vhtr-btn" data-action="redo" title="Làm lại">↪️ Làm lại</button>
      <button type="button" class="vhtr-btn vhtr-btn-danger" data-action="clear" title="Xóa toàn bộ bảng">🗑️ Xóa</button>
    </div>
  </div>

  <div class="vhtr-stage" data-role="stage">
    <canvas class="vhtr-canvas" data-role="canvas"></canvas>
    <div class="vhtr-guides" data-role="guides"></div>
    <div class="vhtr-placeholder" data-role="placeholder">
      ✍️ Giữ chuột trái (hoặc dùng bút/ngón tay) để viết tiếng Việt có dấu trực tiếp vào đây...
    </div>
  </div>

  <div class="vhtr-footer">
    <div class="vhtr-hint" data-role="status">
      💡 Mẹo: Viết chữ rõ dấu, khoảng cách vừa phải giữa các từ. Dòng kẻ mờ chỉ hỗ trợ nhìn thẳng và không làm nhiễu AI.
    </div>
    <button type="button" class="vhtr-submit" data-action="submit">
      🚀 Nhận dạng chữ vừa viết
    </button>
  </div>
</div>
"""

_PAD_CSS = """
:host {
  display: block;
  font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif;
}
* {
  box-sizing: border-box;
}
.vhtr-pad-card {
  background: #FFFFFF;
  border: 1px solid #DBE4F0;
  border-radius: 16px;
  box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
  overflow: hidden;
}
.vhtr-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 10px 14px;
  background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%);
  border-bottom: 1px solid #E2E8F0;
}
.vhtr-tool-group {
  display: flex;
  align-items: center;
  gap: 6px;
}
.vhtr-divider {
  width: 1px;
  height: 22px;
  background: #CBD5E1;
  margin: 0 2px;
}
.vhtr-spacer {
  flex: 1 1 auto;
}
.vhtr-label {
  font-size: 12.5px;
  font-weight: 600;
  color: #475569;
}
.vhtr-width-val {
  font-size: 12px;
  font-weight: 600;
  color: #1E40AF;
  min-width: 32px;
}
.vhtr-btn {
  appearance: none;
  border: 1px solid #CBD5E1;
  background: #FFFFFF;
  color: #1E293B;
  font-size: 12.5px;
  font-weight: 600;
  padding: 6px 11px;
  border-radius: 9px;
  cursor: pointer;
  transition: all 0.14s ease;
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.vhtr-btn:hover {
  border-color: #93C5FD;
  background: #EFF6FF;
  color: #1D4ED8;
}
.vhtr-btn.active {
  background: #2563EB;
  border-color: #2563EB;
  color: #FFFFFF;
  box-shadow: 0 2px 6px rgba(37, 99, 235, 0.28);
}
.vhtr-btn-danger:hover {
  border-color: #FCA5A5;
  background: #FEF2F2;
  color: #DC2626;
}
.vhtr-swatch {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  border: 2px solid #FFFFFF;
  box-shadow: 0 0 0 1.5px #CBD5E1;
  cursor: pointer;
  padding: 0;
  transition: transform 0.12s ease;
}
.vhtr-swatch:hover {
  transform: scale(1.12);
}
.vhtr-swatch.active {
  box-shadow: 0 0 0 2.5px #2563EB;
  transform: scale(1.1);
}
.vhtr-slider {
  width: 78px;
  accent-color: #2563EB;
  cursor: pointer;
}
.vhtr-stage {
  position: relative;
  width: 100%;
  height: 240px;
  background: #FFFFFF;
  transition: height 0.2s ease;
  user-select: none;
  -webkit-user-select: none;
}
.vhtr-stage.tall {
  height: 410px;
}
.vhtr-canvas {
  display: block;
  width: 100%;
  height: 100%;
  cursor: crosshair;
  touch-action: none;
}
.vhtr-guides {
  position: absolute;
  inset: 0;
  pointer-events: none;
  background-image:
    repeating-linear-gradient(
      to bottom,
      transparent 0px,
      transparent 99px,
      rgba(59, 130, 246, 0.17) 99px,
      rgba(59, 130, 246, 0.17) 100px
    ),
    repeating-linear-gradient(
      to bottom,
      transparent 0px,
      transparent 49px,
      rgba(148, 163, 184, 0.12) 49px,
      rgba(148, 163, 184, 0.12) 50px
    );
  background-position: 0 36px;
}
.vhtr-guides.hidden {
  display: none;
}
.vhtr-placeholder {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  pointer-events: none;
  color: #94A3B8;
  font-size: 14.5px;
  font-weight: 500;
  padding: 16px;
  text-align: center;
}
.vhtr-placeholder.hidden {
  display: none;
}
.vhtr-footer {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 14px;
  background: #F8FAFC;
  border-top: 1px solid #E2E8F0;
}
.vhtr-hint {
  font-size: 12.5px;
  color: #475569;
}
.vhtr-submit {
  appearance: none;
  border: none;
  background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
  color: #FFFFFF;
  font-size: 13.5px;
  font-weight: 700;
  padding: 9px 20px;
  border-radius: 10px;
  cursor: pointer;
  box-shadow: 0 3px 10px rgba(37, 99, 235, 0.30);
  transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.vhtr-submit:hover {
  transform: translateY(-1px);
  box-shadow: 0 5px 14px rgba(37, 99, 235, 0.38);
}
.vhtr-submit:active {
  transform: translateY(0px);
}
"""

_PAD_JS = """
export default function(component) {
  const { parentElement, setStateValue, setTriggerValue } = component;

  // Giữ nguyên hoàn toàn nét vẽ qua các lần Streamlit rerun
  if (parentElement.__vhtrPadInit) {
    parentElement.__vhtrSetState = setStateValue;
    parentElement.__vhtrSetTrigger = setTriggerValue;
    if (parentElement.__vhtrPendingSubmit && parentElement.__vhtrStatusEl) {
      parentElement.__vhtrPendingSubmit = false;
      parentElement.__vhtrStatusEl.textContent = '✅ Đã nhận dạng xong! Bạn có thể viết tiếp hoặc nhấn Xóa để thử chữ mới.';
    }
    return;
  }
  parentElement.__vhtrPadInit = true;
  parentElement.__vhtrSetState = setStateValue;
  parentElement.__vhtrSetTrigger = setTriggerValue;
  parentElement.__vhtrPendingSubmit = false;

  const stage = parentElement.querySelector('[data-role="stage"]');
  const canvas = parentElement.querySelector('[data-role="canvas"]');
  const guides = parentElement.querySelector('[data-role="guides"]');
  const placeholder = parentElement.querySelector('[data-role="placeholder"]');
  const statusEl = parentElement.querySelector('[data-role="status"]');
  parentElement.__vhtrStatusEl = statusEl;
  const widthSlider = parentElement.querySelector('[data-role="width"]');
  const widthValEl = parentElement.querySelector('[data-role="width-val"]');

  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  const state = {
    tool: 'pen',
    color: '#111827',
    lineWidth: 4,
    drawing: false,
    strokes: [],
    redoStack: [],
    currentStroke: null,
    isTall: false,
    showGuides: true,
    submitSeq: 0,
  };

  function getCanvasLogicalSize() {
    const rect = stage.getBoundingClientRect();
    const w = Math.max(600, Math.round(rect.width || 920));
    const h = state.isTall ? 410 : 240;
    return { w, h };
  }

  function resizeAndRedraw() {
    const { w, h } = getCanvasLogicalSize();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    redrawAll();
  }

  function drawStroke(st) {
    if (!st || !st.points || st.points.length === 0) return;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = st.tool === 'eraser' ? '#FFFFFF' : st.color;
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = st.tool === 'eraser' ? Math.max(16, st.width * 3.2) : st.width;

    const pts = st.points;
    if (pts.length === 1) {
      // Dấu chấm nặng (.) hoặc dấu chấm câu khi click 1 điểm
      ctx.beginPath();
      ctx.arc(pts[0].x, pts[0].y, ctx.lineWidth * 0.58, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      return;
    }

    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length - 1; i++) {
      const midX = (pts[i].x + pts[i + 1].x) / 2;
      const midY = (pts[i].y + pts[i + 1].y) / 2;
      ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
    }
    const last = pts[pts.length - 1];
    ctx.lineTo(last.x, last.y);
    ctx.stroke();
    ctx.restore();
  }

  function redrawAll() {
    const { w, h } = getCanvasLogicalSize();
    ctx.save();
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);
    ctx.restore();

    for (const st of state.strokes) {
      drawStroke(st);
    }
    if (state.currentStroke) {
      drawStroke(state.currentStroke);
    }
    placeholder.classList.toggle('hidden', state.strokes.length > 0 || state.drawing);
  }

  function exportCleanPngDataUrl() {
    // Xuất ảnh sạch tỷ lệ 1x (nền trắng, nét mực rõ, không dính dòng kẻ hướng dẫn)
    const { w, h } = getCanvasLogicalSize();
    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const octx = out.getContext('2d');
    octx.fillStyle = '#FFFFFF';
    octx.fillRect(0, 0, w, h);
    octx.drawImage(canvas, 0, 0, w, h);
    return out.toDataURL('image/png');
  }

  function syncToPython(triggerSubmit) {
    const setSt = parentElement.__vhtrSetState;
    const setTr = parentElement.__vhtrSetTrigger;
    const hasInk = state.strokes.some((s) => s.tool !== 'eraser' && s.points.length > 0);
    const payload = {
      image_data: hasInk ? exportCleanPngDataUrl() : '',
      stroke_count: state.strokes.length,
      is_tall: state.isTall,
    };
    if (setSt) {
      setSt('pad_data', payload);
    }
    if (triggerSubmit && setTr) {
      state.submitSeq += 1;
      setTr('submit_payload', { ...payload, seq: state.submitSeq });
    }
  }

  function getPoint(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    state.drawing = true;
    state.redoStack = [];
    state.currentStroke = {
      tool: state.tool,
      color: state.color,
      width: state.lineWidth,
      points: [getPoint(e)],
    };
    placeholder.classList.add('hidden');
    drawStroke(state.currentStroke);
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!state.drawing || !state.currentStroke) return;
    e.preventDefault();
    const pt = getPoint(e);
    const pts = state.currentStroke.points;
    const prev = pts[pts.length - 1];
    const dist = Math.hypot(pt.x - prev.x, pt.y - prev.y);
    if (dist < 1.2) return;
    pts.push(pt);
    redrawAll();
  });

  function endStroke(e) {
    if (!state.drawing) return;
    state.drawing = false;
    if (state.currentStroke) {
      state.strokes.push(state.currentStroke);
      state.currentStroke = null;
    }
    redrawAll();
    statusEl.textContent = `✍️ Đã vẽ ${state.strokes.length} nét. Nhấn "Nhận dạng chữ vừa viết" để đọc ngay!`;
    syncToPython(false);
  }

  canvas.addEventListener('pointerup', endStroke);
  canvas.addEventListener('pointercancel', endStroke);

  // Xử lý thanh công cụ
  const penBtn = parentElement.querySelector('[data-action="pen"]');
  const eraserBtn = parentElement.querySelector('[data-action="eraser"]');
  const guidesBtn = parentElement.querySelector('[data-action="toggle-guides"]');
  const tallBtn = parentElement.querySelector('[data-action="toggle-tall"]');

  penBtn.addEventListener('click', () => {
    state.tool = 'pen';
    penBtn.classList.add('active');
    eraserBtn.classList.remove('active');
    canvas.style.cursor = 'crosshair';
  });

  eraserBtn.addEventListener('click', () => {
    state.tool = 'eraser';
    eraserBtn.classList.add('active');
    penBtn.classList.remove('active');
    canvas.style.cursor = 'cell';
  });

  parentElement.querySelectorAll('.vhtr-swatch').forEach((sw) => {
    sw.addEventListener('click', () => {
      parentElement.querySelectorAll('.vhtr-swatch').forEach((x) => x.classList.remove('active'));
      sw.classList.add('active');
      state.color = sw.getAttribute('data-color') || '#111827';
      state.tool = 'pen';
      penBtn.classList.add('active');
      eraserBtn.classList.remove('active');
    });
  });

  widthSlider.addEventListener('input', () => {
    state.lineWidth = parseInt(widthSlider.value, 10) || 4;
    widthValEl.textContent = `${state.lineWidth} px`;
  });

  guidesBtn.addEventListener('click', () => {
    state.showGuides = !state.showGuides;
    guidesBtn.classList.toggle('active', state.showGuides);
    guides.classList.toggle('hidden', !state.showGuides);
  });

  tallBtn.addEventListener('click', () => {
    state.isTall = !state.isTall;
    tallBtn.classList.toggle('active', state.isTall);
    stage.classList.toggle('tall', state.isTall);
    tallBtn.textContent = state.isTall ? '↕️ Thu gọn (1 dòng)' : '↕️ Mở rộng (Nhiều dòng)';
    setTimeout(() => {
      resizeAndRedraw();
      syncToPython(false);
    }, 220);
  });

  parentElement.querySelector('[data-action="undo"]').addEventListener('click', () => {
    if (state.strokes.length === 0) return;
    state.redoStack.push(state.strokes.pop());
    redrawAll();
    statusEl.textContent = state.strokes.length
      ? `↩️ Còn ${state.strokes.length} nét trên bảng.`
      : 'Bảng đang trống.';
    syncToPython(false);
  });

  parentElement.querySelector('[data-action="redo"]').addEventListener('click', () => {
    if (state.redoStack.length === 0) return;
    state.strokes.push(state.redoStack.pop());
    redrawAll();
    syncToPython(false);
  });

  parentElement.querySelector('[data-action="clear"]').addEventListener('click', () => {
    state.strokes = [];
    state.redoStack = [];
    state.currentStroke = null;
    redrawAll();
    statusEl.textContent = '🗑️ Đã xóa sạch bảng. Bạn có thể viết chữ mới!';
    syncToPython(false);
  });

  parentElement.querySelector('[data-action="submit"]').addEventListener('click', () => {
    const hasInk = state.strokes.some((s) => s.tool !== 'eraser' && s.points.length > 0);
    if (!hasInk) {
      statusEl.textContent = '⚠️ Bảng đang trống — hãy viết ít nhất một chữ trước khi bấm nhận dạng!';
      return;
    }
    parentElement.__vhtrPendingSubmit = true;
    statusEl.textContent = '⏳ Đang gửi chữ viết tay sang mô hình AI nhận dạng...';
    syncToPython(true);
  });

  // Khởi tạo kích thước và theo dõi co giãn màn hình
  resizeAndRedraw();
  const ro = new ResizeObserver(() => resizeAndRedraw());
  ro.observe(stage);
}
"""

_WRITING_PAD_COMPONENT = st.components.v2.component(
    "vhtr_writing_pad",
    html=_PAD_HTML,
    css=_PAD_CSS,
    js=_PAD_JS,
    isolate_styles=True,
)


def crop_canvas_ink_safely(
    pil_img: Image.Image,
    pad_x: int = 26,
    pad_y: int = 18,
    ink_threshold: int = 235,
) -> Image.Image:
    """Cắt gọn phần nền trắng rộng quanh nét chữ viết trên bảng (chừa lề an toàn giữ trọn dấu tiếng Việt).

    Rất quan trọng khi người dùng viết 1 dòng chữ giữa bảng cao 240 px:
    nếu không cắt gọn khoảng trắng trên/dưới, chữ sẽ bị thu nhỏ chỉ còn ~8 px khi resize về H=32 px cho VietOCR.
    """
    import numpy as np

    gray = np.asarray(pil_img.convert("L"))
    ys, xs = np.where(gray < ink_threshold)
    if len(xs) == 0 or len(ys) == 0:
        return pil_img
    h, w = gray.shape
    x1 = max(0, int(xs.min()) - pad_x)
    x2 = min(w, int(xs.max()) + 1 + pad_x)
    y1 = max(0, int(ys.min()) - pad_y)
    y2 = min(h, int(ys.max()) + 1 + pad_y)
    return pil_img.crop((x1, y1, x2, y2))


def decode_canvas_data_url(data_url: str) -> Optional[Image.Image]:
    """Giải mã chuỗi `data:image/png;base64,...` từ HTML5 Canvas thành PIL RGB Image."""
    if not data_url or "," not in data_url:
        return None
    try:
        _, b64 = data_url.split(",", 1)
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def render_writing_pad(key: str = "main_writing_pad") -> Tuple[Optional[Image.Image], bool, bool]:
    """Hiển thị bảng viết tay trực tiếp và trả về `(pil_image, just_submitted, is_tall)`.

    - `pil_image`: Ảnh nét viết hiện tại trên bảng (hoặc None nếu bảng trống).
    - `just_submitted`: True nếu người dùng vừa bấm nút "Nhận dạng chữ vừa viết" trên bảng.
    - `is_tall`: True nếu bảng đang ở chế độ mở rộng nhiều dòng.
    """
    res: Any = _WRITING_PAD_COMPONENT(
        key=key,
        on_pad_data_change=lambda: None,
        on_submit_payload_change=lambda: None,
    )

    submit_payload = getattr(res, "submit_payload", None) or (
        res.get("submit_payload") if isinstance(res, dict) else None
    )
    pad_data = getattr(res, "pad_data", None) or (
        res.get("pad_data") if isinstance(res, dict) else None
    )

    just_submitted = False
    active_payload = pad_data
    if isinstance(submit_payload, dict) and submit_payload.get("image_data"):
        seq = int(submit_payload.get("seq", 0))
        seq_key = f"_last_pad_submit_seq_{key}"
        if seq > st.session_state.get(seq_key, 0):
            st.session_state[seq_key] = seq
            just_submitted = True
            active_payload = submit_payload

    if not isinstance(active_payload, dict):
        return None, False, False

    img = decode_canvas_data_url(str(active_payload.get("image_data", "")))
    is_tall = bool(active_payload.get("is_tall", False))
    return img, just_submitted, is_tall
