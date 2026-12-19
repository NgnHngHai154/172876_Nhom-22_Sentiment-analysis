# Phát hiện phàn nàn trong đánh giá thương mại điện tử tiếng Việt

Dự án học máy phân loại đánh giá sản phẩm tiếng Việt thành **không phàn nàn** hoặc **phàn nàn**. Hệ thống sử dụng pipeline xử lý ngôn ngữ tự nhiên cổ điển, kết hợp TF-IDF cấp từ và ký tự, metadata ngôn ngữ học cùng thông tin lĩnh vực sản phẩm.

Repository được thực hiện bởi Nhóm 22 cho học phần IT3190 *Nhập môn Học máy và Khai phá dữ liệu* tại Đại học Bách khoa Hà Nội (HUST).

## Tổng quan

Dự án hỗ trợ tự động phát hiện các bình luận cần được bộ phận chăm sóc khách hàng hoặc người bán xem xét. Đây là bài toán phân loại nhị phân, không sử dụng Deep Learning hoặc Transformer.

| Nhãn | Ý nghĩa |
|---:|---|
| `0` | Không phàn nàn: khen ngợi, hài lòng hoặc trung tính |
| `1` | Phàn nàn: chê sản phẩm/dịch vụ hoặc cần được xử lý |

## Tính năng

- Chuẩn hóa văn bản tiếng Việt, xử lý URL, emoji/emoticon, ký tự kéo dài và teencode.
- Tách từ bằng `pyvi`, bảo toàn token đặc biệt như đánh giá sao và tín hiệu cảm xúc.
- Khử câu trùng giữa train, validation và test để hạn chế rò rỉ dữ liệu.
- Kết hợp TF-IDF cấp từ, TF-IDF ký tự `char_wb`, metadata văn bản và domain.
- So sánh mô hình bằng cross-validation và chọn ngưỡng trên validation.
- Lưu artifact mô hình phục vụ suy luận trực tiếp.
- Demo Gradio hỗ trợ nhiều bình luận, domain tùy chọn, xác suất dự đoán và lịch sử.
- Kiểm thử tự động cho pipeline, tiền xử lý, chống leakage, suy luận và demo.

## Dữ liệu

Dự án sử dụng [ViOCD (Vietnamese Online Customer Complaints Dataset)](https://huggingface.co/datasets/tarudesu/ViOCD). Bộ dữ liệu gồm 5.484 bình luận thuộc bốn domain:

| Domain | Số bình luận |
|---|---:|
| `app` | 2.010 |
| `fashion` | 1.683 |
| `cosmetic` | 1.328 |
| `mobile` | 463 |

Các tập sau tiền xử lý được lưu trong repository:

- `train_dd.csv`: 4.136 bình luận
- `val_dd.csv`: 544 bình luận
- `test_dd.csv`: 549 bình luận

Dữ liệu thô không được lưu. Hàm `prepare_viocd_splits()` trong [`src/preprocess.py`](src/preprocess.py) tải dữ liệu bằng `datasets.load_dataset()` và lưu kết quả tại [`data/processed/`](data/processed/).

## Phương pháp

```mermaid
flowchart LR
    A[ViOCD] --> B[Chuẩn hóa văn bản]
    B --> C[Tách từ và khử câu trùng]
    C --> D[TF-IDF từ]
    C --> E[TF-IDF ký tự]
    C --> F[Metadata văn bản]
    C --> G[Đặc trưng domain]
    D --> H[Ensemble voting]
    E --> H
    F --> H
    G --> H
    H --> I[Chọn ngưỡng validation]
    I --> J[Dự đoán nhãn]
```

Mô hình được chọn là `VotingEnsemble (CalSVC + LR + CalRidge)`:

- Calibrated linear SVC: `C=0.4`
- Logistic Regression: `alpha=0.2`
- Calibrated Ridge Classifier: `alpha=1.2`
- Trọng số: `[2, 1, 1]`
- Đặc trưng: `word+char+meta+domain`
- Ngưỡng phân loại: `0.55`
- Random seed: `42`

## Cấu trúc repository

```text
.
├── app/demo_gradio.py              # Giao diện web Gradio
├── data/processed/                 # Dữ liệu train/validation/test
├── models/                         # Pipeline và artifact mô hình
├── notebooks/                      # Năm notebook thực nghiệm
├── reports/                        # Kết quả, biểu đồ và phân tích lỗi
├── resources/teencode.json         # Từ điển chuẩn hóa teencode
├── src/
│   ├── config.py                   # Đường dẫn và cấu hình tái lập
│   ├── preprocess.py               # Làm sạch và chuẩn bị dữ liệu
│   ├── features.py                 # Xây dựng đặc trưng
│   ├── train.py                    # Huấn luyện và thực nghiệm
│   ├── evaluate.py                 # Đánh giá và phân tích lỗi
│   └── predict.py                  # Hàm suy luận
├── tests/                          # Kiểm thử tự động
├── requirements.txt
└── README.md
```

## Công nghệ sử dụng

- **Ngôn ngữ:** Python
- **Xử lý dữ liệu:** pandas, NumPy
- **Học máy:** scikit-learn
- **Xử lý tiếng Việt:** pyvi
- **Dữ liệu:** Hugging Face `datasets`
- **Lưu mô hình:** joblib
- **Notebook và trực quan hóa:** Jupyter, Matplotlib
- **Giao diện:** Gradio
- **Kiểm thử:** pytest

## Cài đặt

Repository chưa khai báo phiên bản Python cụ thể. Tạo môi trường ảo bằng phiên bản Python tương thích với các dependency trong `requirements.txt`:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Cài đặt dependency:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu muốn tạo lại dữ liệu từ ViOCD:

```bash
python -c "from src.preprocess import prepare_viocd_splits; prepare_viocd_splits()"
```

## Hướng dẫn sử dụng

### Chạy demo Gradio

```bash
python app/demo_gradio.py
```

Demo nạp `models/best_pipeline.joblib` và `models/model_meta.json`. Người dùng có thể nhập mỗi dòng một bình luận, chọn domain (`app`, `fashion`, `cosmetic`, `mobile`), xem dự đoán và lưu lịch sử tại `reports/prediction_history.csv`.

### Suy luận bằng Python

```python
import joblib

from src.predict import load_threshold, predict

model = joblib.load("models/best_pipeline.joblib")
results = predict(
    ["Giao sai màu, shop không phản hồi"],
    model,
    threshold=load_threshold(),
    domains="fashion",
)
print(results)
```

### Chạy lại thực nghiệm

```bash
python -c "from src.train import run_experiments_cv; run_experiments_cv(save_artifacts=True)"
```

Hoặc:

```bash
python src/train.py
```

### Chạy kiểm thử

```bash
pytest -q tests/
```

## Kết quả thực nghiệm

Các số liệu dưới đây được ghi trong [`models/model_meta.json`](models/model_meta.json) của mô hình đã lưu. Tập test được đánh giá bằng ngưỡng đã chọn trên validation.

| Metric | Điểm trên test |
|---|---:|
| Accuracy | 0.9162 |
| Precision (lớp phàn nàn) | 0.9003 |
| Recall (lớp phàn nàn) | 0.9391 |
| F1 (lớp phàn nàn) | 0.9193 |
| Macro F1 | 0.9161 |

Ma trận nhầm lẫn là `[[241, 29], [17, 262]]`, tương ứng 46 bình luận dự đoán sai. Cross-validation 5-fold trên `train_dd` đạt F1 `0.9169 ± 0.0098` cho lớp phàn nàn. Các báo cáo bổ sung nằm trong [`reports/`](reports/).

## Hạn chế và hướng phát triển

Pipeline TF-IDF có thể gặp khó khăn với câu mỉa mai, ngữ cảnh ẩn phức tạp và bình luận vừa khen vừa phàn nàn. Từ điển teencode cần được cập nhật theo ngôn ngữ trực tuyến mới. Khi không có domain, mô hình vẫn suy luận với `unknown` nhưng hiệu năng có thể thay đổi nhẹ.

Hướng phát triển:

- Mở rộng và tự động cập nhật từ điển tiếng lóng tiếng Việt.
- Đánh giá các mô hình ngôn ngữ tiếng Việt được huấn luyện trước.
- Mở rộng sang phân loại theo khía cạnh hoặc đa nhãn.
- Bổ sung dữ liệu thương mại điện tử mới và đa dạng hơn.

## Thành viên thực hiện

| Thành viên | Đóng góp chính |
|---|---|
| Phạm Đức Anh | Định nghĩa bài toán, giao diện Gradio, tích hợp và kiểm thử |
| Hoàng Đặng Xuân Mỹ | Huấn luyện, ablation, tinh chỉnh mô hình và phân tích lỗi |
| Nguyễn Hoàng Hải | Dữ liệu ViOCD, EDA, tiền xử lý và chống leakage |
| Dương Tuyết Mai | Biểu diễn đặc trưng và đánh giá |
| Mai Thu Trang | Tài liệu và slide thuyết trình |

**Giảng viên hướng dẫn:** Nguyễn Thị Kim Anh

## Tài liệu tham khảo

1. [ViOCD — Vietnamese Online Customer Complaints Dataset](https://huggingface.co/datasets/tarudesu/ViOCD)
2. Pedregosa et al. (2011), [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html).
3. Wang và Manning (2012), [Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/).
4. [pyvi — Vietnamese language processing toolkit](https://github.com/trungtv/pyvi)

