# Vietnamese Handwritten Text Recognition System (Line-level HTR)

Hệ thống nhận dạng chữ viết tay tiếng Việt có dấu cấp độ dòng (**Line-level Handwritten Text Recognition**) hoàn chỉnh bằng **PyTorch**, xây dựng trên kiến trúc nền tảng **CRNN + BiLSTM + CTC**, kèm pipeline phân tích dữ liệu (EDA), tiền xử lý ảnh bảo toàn dấu tiếng Việt, thực nghiệm đối chứng kiến trúc, nghiên cứu **TrOCR**, và ứng dụng Web Demo bằng **Streamlit**.

---

## 1. Tổng quan Dự án & Kết quả Nổi bật

- **Bài toán:** Chuyển ảnh chụp/scan một dòng chữ viết tay tiếng Việt thành chuỗi văn bản chuẩn **Unicode NFC** đầy đủ chữ hoa/thường, dấu phụ (`ă, â, đ, ê, ô, ơ, ư`), dấu thanh (`sắc, huyền, hỏi, ngã, nặng`) và dấu câu.
- **Mô hình tốt nhất:** **CRNN + BiLSTM + CTC** (`8,525,409` tham số) huấn luyện từ đầu trong `25 epochs` trên GPU **NVIDIA GeForce GTX 1650 (4 GB VRAM)**.
- **Hiệu năng kiểm chứng trên tập Test chính thức (201 dòng chưa từng thấy):**
  - **Greedy Decoding:** **CER = `6.67%`** | **WER = `19.30%`** | **Exact Line Accuracy = `23.38%`** | Tốc độ **`15.7 ms/dòng`**.
  - **CTC Prefix Beam Search (`beam_width = 5`):** **CER = `6.58%`** | **WER = `18.93%`** | **Exact Line Accuracy = `23.88%`** | Tốc độ **`26.7 ms/dòng`**.
  - **Độ bền vững dấu tiếng Việt:** CER sau khi bỏ dấu là `5.51%`, tức toàn bộ hệ thống dấu phụ + 5 thanh điệu tiếng Việt chỉ làm tăng thêm **`1.07%` CER**.

---

## 2. Nguồn Dữ liệu, Giấy phép & Khả năng Chuyển đổi `VietHTR-Line`

### 2.1. Dữ liệu đang sử dụng trong thực nghiệm
- **Nguồn mở trên Hugging Face:** [`HenryBui/vietnamese_handwriting_line_ocr`](https://huggingface.co/datasets/HenryBui/vietnamese_handwriting_line_ocr) (cấu trúc tương ứng bộ chuẩn học thuật **UIT-HWDB-line** — ĐH Công nghệ Thông tin, ĐHQG-HCM, phát triển từ HANDS-VNOnDB).
- **Lý do lựa chọn:** Bộ [`5CD-AI/VietHTR-Line`](https://huggingface.co/datasets/5CD-AI/VietHTR-Line) (~60,247 dòng, giấy phép `CC BY-NC-ND 4.0`) là bộ **Gated Dataset** yêu cầu điền form xin cấp quyền và chờ duyệt. Nguồn mở `HenryBui/vietnamese_handwriting_line_ocr` cho phép tải trực tiếp không cần phê duyệt, dữ liệu viết tay tiếng Việt thật 100%, phù hợp để huấn luyện và chạy đầy đủ thực nghiệm đối chứng trên GPU 4 GB VRAM.
- **Khả năng nâng cấp 1 dòng cấu hình:** Chỉ cần đổi `data.dataset_name: "5CD-AI/VietHTR-Line"` trong `configs/config.yaml` (sau khi thiết lập `$env:HF_TOKEN`) là toàn bộ pipeline chạy lại nguyên vẹn nhờ cơ chế tự nhận diện cột (`detect_columns`).

### 2.2. Thống kê EDA đã kiểm chứng trực tiếp trên dữ liệu tải về
- **Tổng số mẫu hợp lệ:** **7,229 dòng** (`0` ảnh lỗi, `0` nhãn rỗng, `0` ảnh trùng hash tuyệt đối giữa `train` và `test`).
- **Phân chia dữ liệu:**
  - `train`: **6,325** dòng (tách 90% phân tầng từ `7,028` dòng train gốc theo phân vị độ dài văn bản, `seed=42`).
  - `val`: **703** dòng (10% tách từ train gốc để chọn checkpoint tốt nhất và Early Stopping).
  - `test`: **201** dòng (**giữ nguyên 100% split test chính thức**, hoàn toàn không chạm tới khi huấn luyện/chọn siêu tham số).
- **Đặc trưng ảnh & văn bản:**
  - Chế độ màu: `100%` ảnh xám (`mode='L'`), chiều rộng gốc cố định `2048 px`, chiều cao trung vị `152 px` (`min=72, p95=359, max=2290`), tỷ lệ khung hình trung bình `13.12` (`p95=18.12`).
  - Tổng số ký tự: `489,667` (`160` ký tự duy nhất trong `train`, `1` ký tự OOV `'Ă'` trong `val`, `0` ký tự OOV trong `test`). Tổng số từ: `113,505` (`5,418` từ duy nhất).
  - Độ dài dòng: trung bình `67.74` ký tự (`min=2, median=71, p95=90, max=158`).
  - **Mật độ dấu tiếng Việt:** `99.81%` số dòng chứa dấu; `21.83%` tổng số ký tự mang dấu (`86` ký tự có dấu khác nhau). Phân bố thanh điệu: Ngang `73,801` | Sắc `23,724` | Huyền `20,207` | Nặng `17,911` | Hỏi `10,615` | Ngã `5,009`.

### 2.3. Tuân thủ Giấy phép & Trích dẫn
- **Nguyên tắc sử dụng:** Dữ liệu viết tay tiếng Việt gốc (UIT-HWDB / HANDS-VNOnDB, cũng như `5CD-AI/VietHTR-Line` dưới giấy phép `CC BY-NC-ND 4.0`) chỉ dành cho **nghiên cứu và học tập phi thương mại**, **không tái phân phối dữ liệu đã chỉnh sửa hay trọng số phái sinh trái phép**.
- Toàn bộ thư mục `data/raw/`, `data/processed/`, `models/**/*.pth` đã được đưa vào `.gitignore`. Data Augmentation được thực hiện động on-the-fly trong RAM chỉ trên tập `train`.
- **Trích dẫn học thuật:**
  - *UIT-HWDB (Nguyen et al., IEEE RIVF 2022):* `"UIT-HWDB: Using Transferring Method to Construct A Novel Benchmark for Evaluating Unconstrained Handwriting Image Recognition in Vietnamese"`.
  - *HANDS-VNOnDB (Nguyen et al., Pattern Recognition 2018):* `"A database of unconstrained Vietnamese online handwriting and recognition experiments by recurrent neural networks"`.
  - *VietHTR-Line (Hoang et al., 5CD-AI 2026):* `https://huggingface.co/datasets/5CD-AI/VietHTR-Line`.

---

## 3. Cấu trúc Thư mục Dự án

```text
D:\handwritten regcogition\
├── app/
│   └── streamlit_app.py              # Giao diện Web Demo tiếng Việt
├── configs/
│   └── config.yaml                   # Cấu hình tập trung cho toàn hệ thống
├── data/
│   ├── raw/                          # Bản sao cục bộ Arrow (không commit)
│   ├── processed/                    # Thư mục tạm xử lý cục bộ (không commit)
│   └── metadata/                     # dataset_info.json, splits.json, eda_summary.json, char_frequency.csv
├── models/
│   ├── crnn/                         # Mô hình chính: CRNN + BiLSTM + CTC
│   │   ├── best_model.pth            # Trọng số tốt nhất theo Val CER
│   │   ├── last_checkpoint.pth       # Checkpoint đầy đủ để Resume Training
│   │   ├── vocab.json                # Từ điển 161 lớp (BLANK=0 + 160 ký tự NFC)
│   │   ├── config.json               # Bản sao cấu hình lúc huấn luyện
│   │   └── training_history.json     # Lịch sử Train/Val Loss, CER, WER từng epoch
│   ├── cnn_ctc/                      # Mô hình đối chứng 1: CNN + CTC (không RNN)
│   └── crnn_unilstm/                 # Mô hình đối chứng 2: CRNN + LSTM 1 chiều + CTC
├── notebooks/
│   ├── 01_data_exploration.ipynb     # Notebook EDA trực quan
│   ├── 02_preprocessing.ipynb        # Notebook so sánh tiền xử lý & mã hóa NFC/CTC
│   └── 03_model_experiments.ipynb    # Notebook tổng hợp kết quả & suy luận mẫu
├── outputs/
│   ├── logs/                         # File log chi tiết các giai đoạn
│   ├── plots/                        # Biểu đồ EDA, tiền xử lý, loss/CER, confusion matrix, so sánh mô hình
│   └── predictions/                  # Báo cáo JSON/CSV đánh giá & bảng model_comparison.csv
├── src/
│   ├── utils.py                      # Config, logging, seed, JSON helpers
│   ├── data/
│   │   ├── download.py               # Tải, kiểm tra ảnh lỗi/trùng lặp, chia splits
│   │   ├── eda.py                    # Thống kê, phân tích dấu tiếng Việt, kiểm tra CTC
│   │   ├── dataset.py                # PyTorch Dataset (VietHTRLineDataset)
│   │   └── dataloader.py             # BucketBatchSampler + Dynamic Width Padding Collate
│   ├── preprocessing/
│   │   └── preprocessing.py          # Đọc ảnh, Grayscale, Denoise, Crop, Deskew, Resize/Pad, Augment
│   ├── text/
│   │   └── text_encoder.py           # Unicode NFC, Vocab JSON, Encode, Greedy & Prefix Beam Search
│   ├── models/
│   │   ├── crnn.py                   # Kiến trúc CRNN (hỗ trợ bilstm / lstm / none)
│   │   ├── model_loader.py           # Lưu & nạp mô hình đồng nhất cho inference
│   │   └── trocr_experiment.py       # Nghiên cứu & đánh giá TrOCR (Mục 10)
│   ├── training/
│   │   ├── loss.py                   # CTCLossWrapper an toàn FP32 + kiểm tra độ dài
│   │   ├── trainer.py                # Vòng lặp train/val, Early Stopping, Resume, vẽ biểu đồ
│   │   └── train.py                  # CLI huấn luyện chính
│   ├── evaluation/
│   │   └── evaluation.py             # CER, WER, phân tích lỗi dấu tiếng Việt, Confusion Matrix
│   └── inference/
│       └── predict.py                # Pipeline suy luận ảnh mới
├── main.py                           # CLI điều phối thống nhất toàn dự án
├── requirements.txt
└── README.md
```

---

## 4. Hướng dẫn Cài đặt & Sử dụng

### 4.1. Cài đặt môi trường (Windows PowerShell)

```powershell
cd "D:\handwritten regcogition"
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Cài PyTorch hỗ trợ CUDA (NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 2. Cài các thư viện còn lại
pip install -r requirements.txt
```

### 4.2. Các lệnh chạy toàn bộ Pipeline qua `main.py`

```powershell
# Bật UTF-8 trên Windows console để hiển thị tiếng Việt sắc nét
$env:PYTHONUTF8 = "1"

# Giai đoạn 2: Tải dữ liệu & phân tích EDA
python main.py download
python main.py eda

# Giai đoạn 3: Kiểm tra tiền xử lý & xây dựng từ điển tiếng Việt NFC
python main.py preprocess
python main.py vocab

# Giai đoạn 5: Huấn luyện CRNN + BiLSTM + CTC (hoặc tiếp tục từ checkpoint)
python main.py train --epochs 25
python main.py train --resume models/crnn/last_checkpoint.pth --epochs 35

# Giai đoạn 6: Đánh giá trên tập Test bằng Greedy hoặc Prefix Beam Search
python main.py eval --model-dir models/crnn --split test --decode greedy
python main.py eval --model-dir models/crnn --split test --decode beam_search --beam-width 5

# Suy luận trên ảnh chữ viết tay mới (không huấn luyện lại)
python main.py predict --image "outputs/predictions/sample_test_line.png" --decode beam_search

# Giai đoạn 8: Khởi chạy giao diện Web Demo Streamlit
python main.py app
# (Hoặc: streamlit run app/streamlit_app.py)
```

---

## 5. Kết quả Thực nghiệm & Phân tích Lỗi

### 5.1. Bảng Tổng hợp So sánh Mô hình trên Tập Test (201 dòng)

| Model | Test CER | Test WER | Exact Line Acc | Inference (ms/dòng) | Training Time (GTX 1650) | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| **CNN + CTC (không RNN, 15 ep)** | 10.47% | 30.90% | 8.96% | 16.45 ms | 44.1 phút | 5,371,489 |
| **CRNN + LSTM 1 chiều + CTC (15 ep)** | 9.81% | 28.68% | 11.44% | 19.52 ms | 64.6 phút | 6,645,089 |
| **CRNN + BiLSTM + CTC (Greedy, 25 ep)** | 6.67% | 19.30% | 23.38% | **15.67 ms** | 75.9 phút | 8,525,409 |
| **CRNN + BiLSTM + CTC (Beam k=5, 25 ep)** | **6.58%** | **18.93%** | **23.88%** | 26.68 ms | 75.9 phút | 8,525,409 |
| **TrOCR-Small (Pretrained Zero-shot)** | 65.90% | 107.78% | 0.00% | 170.24 ms | 0 phút *(FT ~86p/ep)* | 61,596,672 |

*(Tại cùng mốc Epoch 15 trên tập Validation: `CNN+CTC = 6.91% CER`, `CRNN+UniLSTM = 6.53% CER`, `CRNN+BiLSTM = 4.78% CER` — chứng minh ngữ cảnh hai chiều của BiLSTM đóng góp bước nhảy chất lượng lớn nhất.)*

### 5.2. Phân tích Lỗi Chi tiết trên `CRNN + BiLSTM + CTC (Beam k=5)`
- **Tổng số ký tự tập Test:** `13,102` ký tự (`3,006` từ). Tổng lỗi ký tự: `597` thay thế (S), `198` xóa (D), `67` chèn (I).
- **Phân tách lỗi thay thế (`597` lỗi):**
  1. **Lỗi do nét chữ gốc dễ nhầm (`436 / 597 = 73.0%`):** phổ biến nhất là `m → n` (`17`), `t → l` (`13`), `u → n` (`11`), `i → n` (`11`), `b → l` (`7`), `g → y` (`5`) khi người viết nối nét nhanh.
  2. **Lỗi chỉ do sai/mất dấu tiếng Việt (`134 / 597 = 22.45%`):** phổ biến nhất là `ư → u` (`12` — mất móc nhỏ), `ạ → a` (`7`) và `ụ → u` (`3` — mất dấu chấm nặng phía dưới), `á → a` (`3`), `à → ã` (`3`), `ở → ờ` (`2`), `ữ → ừ` (`2`).
  3. **Lỗi chữ hoa/thường (`27 / 597 = 4.5%`):** ví dụ `T → t`, `C → c`, `V → v`.
- **Lỗi xóa ký tự (`198` lỗi):** đứng đầu là khoảng trắng `' '` (`36` lần do hai từ viết dính sát) và chữ `'i'` mảnh (`16` lần).
- **Ảnh hưởng của phong cách người viết (Out-of-distribution Writer):** Gần như toàn bộ 15 ca lỗi nặng nhất (`CER 21%–37%`) tập trung liên tiếp trong đoạn `test#64..#100` (một phong cách viết tay rất ngoáy và liền nét), trong khi gần 1/4 toàn bộ tập Test đạt **0.00% CER** kể cả câu dài 75–89 ký tự.

---

## 6. Giải thích Bản chất Thuật toán (Kiến thức Cốt lõi)

### 6.1. Ảnh được biểu diễn thành Tensor như thế nào?
Một ảnh dòng chữ xám kích thước cao `H = 48 px`, rộng `W = 512 px` là một ma trận 2D các cường độ sáng `0..255` (`0` = nét mực đen, `255` = nền giấy trắng). Sau bước chuẩn hóa `(x / 255.0 - 0.5) / 0.5`, mỗi pixel mang giá trị thực `float32` trong `[-1.0, +1.0]`. Khi gom thành một mini-batch gồm `B = 16` ảnh có `C = 1` kênh xám, đầu vào của mạng là một Tensor 4 chiều dạng **`(B, C, H, W) = (16, 1, 48, 512)`**.

### 6.2. CNN trích xuất đặc trưng ra sao & Kích thước Tensor qua từng lớp
Mỗi lớp `Conv2d` trượt các bộ lọc (kernel `3×3`) trên ảnh để phát hiện lần lượt: cạnh/nét nghiêng/dấu chấm ở tầng nông → móc chữ/vòng tròn/mũ dấu ở tầng trung → hình dáng trọn vẹn của ký tự và dấu chồng tầng ở tầng sâu. `BatchNorm2d` ổn định phân bố kích hoạt giúp hội tụ nhanh, còn `MaxPool2d` bất đối xứng `(2, 1)` nén chiều cao về `1` trong khi **chỉ giảm chiều rộng `4×`** để giữ độ phân giải ngang dày đặc cho chuỗi ký tự:

| Lớp | Cấu hình chính | Kích thước Tensor đầu ra (với `B=16, H=48, W=512`) |
|---|---|---|
| Input | Ảnh xám chuẩn hóa | `(16, 1, 48, 512)` |
| CNN Stage 1 | `Conv(1→64, 3×3, s=1, p=1) + BN + ReLU + MaxPool(2×2)` | `(16, 64, 24, 256)` |
| CNN Stage 2 | `Conv(64→128, 3×3, s=1, p=1) + BN + ReLU + MaxPool(2×2)` | `(16, 128, 12, 128)` |
| CNN Stage 3 | `2×Conv(128→256→256, 3×3) + MaxPool(2×1)` | `(16, 256, 6, 128)` |
| CNN Stage 4 | `Conv(256→512, 3×3) + MaxPool(2×1)` | `(16, 512, 3, 128)` |
| CNN Stage 5 | `Conv(512→512, 3×3)` *(không pool để giữ hàng đáy chứa dấu `.`)* | `(16, 512, 3, 128)` |
| Height Collapse | `Conv(512→512, kernel=3×1, p=0)` | `(16, 512, 1, 128)` |
| Map-to-Sequence | `squeeze(2)` → `permute(2, 0, 1)` | `(128, 16, 512)` = `(T, B, C)` |
| BiLSTM (2 lớp) | `hidden=256/chiều` × `2 chiều` → `512` | `(128, 16, 512)` |
| Linear + LogSoftmax | `Linear(512 → 161)` + `LogSoftmax(dim=-1)` (FP32) | `(128, 16, 161)` = `(T, B, V)` |

### 6.3. Vì sao CNN một mình không giải quyết tốt bài toán nhận dạng chuỗi?
Mỗi cột đặc trưng `t` sau CNN chỉ quan sát được một **vùng tiếp nhận cục bộ (local receptive field)** hẹp khoảng vài chục pixel — nó không biết các chữ đứng trước hay sau là gì. Thực nghiệm đối chứng trong dự án chứng minh rõ điều này: **`CNN + CTC` đạt `10.47%` CER (`30.90%` WER)** và hay tạo từ vô nghĩa về mặt chính tả (như `"Ginh viên"`, `"Hhoảng"`), trong khi thêm **BiLSTM** giảm ngay lỗi xuống **`6.58%` CER (`18.93%` WER)**.

### 6.4. BiLSTM hoạt động như thế nào?
Sau khi chuyển Feature Map `(B, 512, 1, T)` thành chuỗi `T` vector theo chiều ngang `(T, B, 512)`, **Bidirectional LSTM** chạy song song 2 mạng hồi quy:
- **Chiều xuôi (trái → phải):** cập nhật trạng thái ẩn $\overrightarrow{h}_t$ tóm tắt ngữ cảnh các nét và ký tự đã thấy trước vị trí `t`.
- **Chiều ngược (phải → trái):** cập nhật trạng thái ẩn $\overleftarrow{h}_t$ tóm tắt ngữ cảnh các nét và ký tự ở phía sau vị trí `t`.
- Ghép nối $[\overrightarrow{h}_t; \overleftarrow{h}_t] \in \mathbb{R}^{512}$ giúp tại mỗi vị trí `t`, mô hình biết **cả âm đầu lẫn vần/phụ âm cuối của từ tiếng Việt** — giải thích vì sao **BiLSTM (`6.67%` CER)** vượt trội hoàn toàn **LSTM 1 chiều (`9.81%` CER)**.

### 6.5. Mã hóa văn bản tiếng Việt, CTC Loss & Giải mã (Greedy vs Beam Search)
- **Unicode NFC & Vocabulary:** Tiếng Việt có thể lưu ở dạng tổ hợp NFD (`e` + `ˆ` + `.` = 3 codepoint) hoặc dựng sẵn NFC (`ệ` = 1 codepoint). Toàn bộ nhãn được chuẩn hóa về **NFC** trước khi xây `vocab.json` gồm `161` lớp, trong đó **`index = 0` dành riêng cho `<BLANK>`** và **`index = 1` dành cho khoảng trắng `' '`** (tuyệt đối không gộp chung).
- **CTC giải quyết bài toán căn chỉnh ra sao?** Khi viết tay, chữ `m` rộng hơn chữ `i` gấp 3–4 lần và ta không có tọa độ từng ký tự. CTC cho phép mạng xuất ra chuỗi dài `T = W/4` ký tự kèm ký tự rỗng `<BLANK>` (`ε`), rồi sáp nhập theo 2 bước: (1) gộp các ký tự giống nhau đứng liền kề, (2) xóa `<BLANK>`. Nhờ đó `n-n-ε-n` giải mã thành `nn`, còn `n-n-n` thành `n`. Điều kiện toán học để CTC hợp lệ là $T \ge L + \text{số cặp ký tự lặp liền kề}$.
- **Tính CTC Loss & Backpropagation:** Thay vì chọn 1 căn chỉnh cố định, CTC dùng thuật toán quy hoạch động Forward–Backward tính tổng xác suất của **mọi đường đi hợp lệ** sáp nhập về nhãn đúng $y$, rồi tối thiểu hóa $-\log P(y \mid x)$. Quá trình lan truyền ngược (**Backpropagation**) tính đạo hàm riêng của CTC Loss theo từng trọng số (qua BPTT cho BiLSTM và đạo hàm tích chập cho CNN), cắt ngưỡng gradient (`grad_clip_norm = 5.0`), tích lũy gradient 2 bước (`batch 16×2 = 32`) và cập nhật trọng số bằng **AdamW + OneCycleLR**.
- **Greedy vs Prefix Beam Search:** Greedy chọn `argmax` tại từng timestep (cực nhanh, `15.7 ms/dòng`). Prefix Beam Search duy trì đồng thời `k = 5` tiền tố tốt nhất và **cộng gộp xác suất của nhiều đường đi khác nhau có cùng chuỗi sau sáp nhập**, giúp cải thiện thực tế từ `6.67% → 6.58%` CER và `19.30% → 18.93%` WER.

### 6.6. Vì sao mô hình vẫn có thể nhận dạng sai dấu tiếng Việt?
1. **Kích thước vật lý siêu nhỏ của dấu:** Dấu nặng (`.`), dấu móc (`ư, ơ`), dấu hỏi (`̉`), dấu ngã (`̃`) chỉ chiếm vài pixel ở chiều cao `48 px`, dễ bị mờ khi viết nét mảnh hoặc trùng nhiễu nền giấy.
2. **Lệch vị trí ngang khi viết tay nhanh:** Người viết thường đặt dấu sắc/huyền/mũ lệch sang chữ cái kế bên; nếu không đủ ngữ cảnh ngôn ngữ, mô hình dễ gắn dấu nhầm nguyên âm (ví dụ `"đất đai" → "đất đái"`).
3. **Mất cân bằng tần suất tự nhiên:** Theo EDA, thanh Ngã (`5,009`) hiếm gấp ~5 lần thanh Sắc (`23,724`), nên các cặp chữ dấu ngã/hỏi/huyền (`à/ã`, `ở/ờ`, `ữ/ừ`) có xác suất nhầm cao hơn.

### 6.7. File `.pth` chứa gì & Cách tái sử dụng mô hình không cần train lại
- **`models/crnn/best_model.pth` (~32.6 MB):** Chứa `model_state_dict` (trọng số đã học của toàn bộ lớp Conv, BN, BiLSTM, Linear) cùng siêu dữ liệu `epoch`, `best_val_cer`, `model_config`, `preprocessing_config` và `vocab_size`.
- **`models/crnn/last_checkpoint.pth` (~97.6 MB):** Chứa thêm `optimizer_state_dict` (các moment bậc 1, bậc 2 của AdamW) và `scheduler_state_dict` để phục hồi huấn luyện tiếp (`--resume`) mà không mất trạng thái tối ưu hóa.
- **Tái sử dụng khi Inference:** Module `src/models/model_loader.py` đọc đồng bộ `config.json` + `vocab.json` + `best_model.pth`, khởi tạo đúng kiến trúc `CRNN`, đặt `model.eval()` và `torch.no_grad()`, dùng đúng `ImagePreprocessor` (không augmentation) để suy luận ngay trên ảnh mới trong `~15–26 ms`.

---

## 7. Giới hạn Hiện tại & Hướng Phát triển

1. **Phạm vi nhận dạng:** Hệ thống hiện giải quyết bài toán **Line-level HTR** (nhận dạng từng dòng đã cắt sẵn). Để đọc cả trang tài liệu nhiều dòng, cần ghép thêm bước phát hiện & cắt dòng chữ (**Text Line Detection**, ví dụ CRAFT / DBNet / YOLO-Line) ở phía trước.
2. **Giới hạn phần cứng đối với TrOCR:** Thử nghiệm thực tế cho thấy `microsoft/trocr-small-handwritten` (61.6M tham số) có tokenizer hỗ trợ đầy đủ tiếng Việt nhưng cần ~`86 phút/epoch` ở FP32 trên GTX 1650 (4 GB VRAM), còn `trocr-base` (334M tham số) vượt quá 4 GB VRAM. Ngoài ra, bộ mã hóa ảnh vuông `384×384` của TrOCR bất lợi với dòng chữ viết tay dài tỷ lệ `13:1–20:1`. Khuyến nghị dùng script `src/models/trocr_experiment.py --mode finetune` trên GPU ≥ 12–16 GB VRAM (Google Colab T4 / Kaggle P100) với kiến trúc hỗ trợ độ phân giải chữ nhật hoặc kết hợp **VietOCR / PARSeq**.
3. **Thiếu mô hình ngôn ngữ (Language Model) khi giải mã:** Hiện Prefix Beam Search giải mã thuần thị giác (không dùng từ điển/LM tiếng Việt). Tích hợp **KenLM (n-gram tiếng Việt)** hoặc bước hậu xử lý sửa lỗi chính tả tiếng Việt nhẹ (chỉ can thiệp ở vùng độ tự tin thấp) sẽ giảm mạnh nhóm lỗi sai dấu `22.45%` (`"chút/chứt"`, `"Nâng/Nàng"`, `"Trịnh/Trinh"`) và lỗi dính khoảng trắng.
4. **Mở rộng quy mô dữ liệu:** Khi được cấp quyền `5CD-AI/VietHTR-Line` (~60,247 dòng), chỉ cần cập nhật `dataset_name` trong `configs/config.yaml` để huấn luyện lại với dữ liệu lớn gấp ~8.5 lần nhằm nâng cao khả năng tổng quát hóa trước các nét chữ ngoáy chưa từng thấy.
