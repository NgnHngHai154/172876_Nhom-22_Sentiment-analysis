# Phát hiện phàn nàn trong đánh giá thương mại điện tử tiếng Việt

Bài tập lớn môn **Nhập môn Học máy và Khai phá dữ liệu (IT3190)** — Nhóm 22, Mã lớp `172876`, Đại học Bách khoa Hà Nội (HUST).  
Hệ thống phân loại bình luận sản phẩm tiếng Việt thành **Không phàn nàn (0)** hoặc **Phàn nàn (1)** bằng pipeline **ML cổ điển đa góc nhìn (Word + Character `char_wb` TF-IDF + Metadata ngôn ngữ học + Domain)** kết hợp **`VotingEnsemble (CalibratedSVC + LogisticRegression + CalibratedRidge)`**.

---

## 1. Đặt vấn đề và Mục tiêu
Các sàn thương mại điện tử (Shopee, Lazada, Tiki) tiếp nhận lượng lớn đánh giá mỗi ngày. Việc rà soát thủ công tốn nhiều thời gian và dễ bỏ sót các phản hồi cần xử lý kịp thời.

**Mục tiêu của hệ thống:**
- Phân loại tự động bình luận **Không phàn nàn (0)** và **Phàn nàn (1)** trong phạm vi **Machine Learning cổ điển / TF-IDF** (không dùng Deep Learning hay Transformer).
- Thống kê tỷ lệ phàn nàn để hỗ trợ bộ phận chăm sóc khách hàng và người bán phát hiện sớm vấn đề (chất lượng, giao sai mẫu, đóng gói, vận chuyển).
- Đảm bảo pipeline có khả năng tái lập (`reproducible`, `RANDOM_STATE = 42`), chống rò rỉ dữ liệu tuyệt đối, có bộ kiểm thử tự động (`pytest`) và giao diện web Gradio trực quan.

---

## 2. Dữ liệu (ViOCD)
- **Nguồn dữ liệu:** Bộ dữ liệu công khai **ViOCD** (Vietnamese Online Customer Complaints Dataset) tại [`tarudesu/ViOCD`](https://huggingface.co/datasets/tarudesu/ViOCD).
- **Quy mô:** `5,484` bình luận tiếng Việt trên 4 lĩnh vực (`app`: 2,010; `fashion`: 1,683; `cosmetic`: 1,328; `mobile`: 463), không có giá trị thiếu (`NaN = 0`).
- **Đặc trưng phân bố từ EDA:**
  - Tỷ lệ phàn nàn theo domain khác biệt rõ rệt: `app` (`75.1%`), `fashion` (`43.5%`), `cosmetic` (`35.8%`), `mobile` (`29.6%`).
  - Bình luận phàn nàn dài hơn gấp đôi: trung bình `38.5` từ so với `18.5` từ ở lớp không phàn nàn.
  - Có `41` câu trùng `train–test`, `37` câu trùng `train–val`, `4` câu trùng `val–test` và `1` cặp câu mâu thuẫn nhãn trong `train`.
- **Định nghĩa nhãn:**
  - `0 — Không phàn nàn`: bình luận khen ngợi, hài lòng hoặc nhận xét trung tính.
  - `1 — Phàn nàn`: bình luận chê chất lượng/dịch vụ, hoặc các góp ý, câu hỏi cần được xử lý.
- **Tỷ lệ phân chia sau tiền xử lý & khử trùng (chống leakage):**
  - Ban đầu: `train` (`4,387`), `validation` (`548`), `test` (`549`).
  - Sau lọc câu rỗng ở `train` và khử trùng chéo/mâu thuẫn nhãn **chỉ dựa trên `df_train` (tuyệt đối không chạm `test_dd`)**: **`train_dd = 4,136`**, **`val_dd = 544`**, **`test_dd = 549`**.

---

## 3. Phương pháp và Quy trình xử lý
1. **Tiền xử lý nâng cao (`src/preprocess.py`, `resources/teencode.json`):**
   - Chuẩn hóa Unicode `NFC`, chuyển chữ thường, loại bỏ URL, ký tự ngoại lai (CJK) và cụm hệ thống `"...bài đánh giá đầy đủ"`.
   - Quy đổi đánh giá sao (`5 sao` → `star_5`), emoticon và emoji Unicode (dùng regex biên dịch sẵn `re.compile`, xóa ký tự biến thể ẩn `\ufe0f`, `\u200d` trước khi ánh xạ sang `emo_pos`, `emo_neg`, `emo_other`).
   - **Sửa lỗi từ điển & bảo toàn tín hiệu ngôn ngữ:**
     - Loại bỏ ánh xạ sai ngữ cảnh `"qua": "quá"` trong `teencode.json` (từng làm hỏng >131 văn bản như `"hôm qua"` → `"hôm quá"`, `"dùng qua"` → `"dùng quá"`); không đưa các ánh xạ rủi ro như `"kg": "không"` hay `"nc": "nói chuyện"`; bổ sung từ viết tắt đặc trưng TMĐT (`nhah` → `nhanh`, `hqa` → `hôm qua`, `sever` → `server`, `ap` → `app`).
     - Chuẩn hóa kéo dài chữ cái có dấu tiếng Việt (`ACCENTED_REPEAT_RE`) và chữ cái thường (`LETTER_REPEAT_RE`), đồng thời trích xuất cờ `has_elongated` *trước khi* thu gọn lặp.
     - Tách từ ghép tiếng Việt bằng `pyvi` (`ViTokenizer`), **tách rời bảo vệ token đặc biệt** (`star_1..5`, `emo_pos`, `emo_neg`, `emo_other`) khỏi lỗi dính từ ghép (ví dụ sửa lỗi `nhĩ_emo_pos` → `nhĩ emo_pos`).
     - **Giữ lại từ `"mà"`** khỏi `STOPWORDS` (cùng các từ phủ định `không`, `chưa`, `chẳng` và dấu `!`, `?`) vì `"mà"` thường đóng vai trò liên từ tương phản quan trọng (*"mua 5 đôi mà gởi có 2 đôi"*).
   - Hàm `prepare_viocd_splits()` chuẩn hóa quy trình tách tập tất định và khẳng định `len(test_dd) == 549`.

2. **Trích xuất đặc trưng đa góc nhìn (`src/features.py` — `ColumnTransformer`, tổng `37,896` đặc trưng):**
   - **Nhánh `word` (trọng số `1.0`):** `TfidfVectorizer` trên `clean_tokens` (`ngram_range=(1, 2)`, `min_df=1`, `max_df=0.95`, `max_features=25,000`, `sublinear_tf=True`, `token_pattern=r"(?u)\b\w+\b|[!?]"`).
   - **Nhánh `char` (trọng số `0.8`):** `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_df=0.95, max_features=40,000, sublinear_tf=True)` trên `clean_text` để bắt từ sai chính tả, không dấu (`nhah`, `van con gàu`, `rat kho`) và tiếng lóng ngoài từ điển.
   - **Nhánh `meta` (trọng số `0.1`):** `TextMetaExtractor` + `MaxAbsScaler` gồm 11 tín hiệu nhẹ (`log_word_count`, `log_char_len`, `qmark_count`, `exclam_count`, `has_elongated`, `negation_count`, `contrast_count`, `emo_pos_count`, `emo_neg_count`, `star_1_2`, `star_4_5`).
   - **Nhánh `domain` (trọng số `0.35`):** `DomainNormalizer` + `OneHotEncoder(handle_unknown="ignore")` trên 4 lĩnh vực (`app`, `fashion`, `cosmetic`, `mobile`); khi suy luận không có thông tin lĩnh vực, tự động đưa về `"unknown"` (vector toàn 0).
   - Mọi bộ biến đổi chỉ `fit` trên `train_dd` (trong từng fold CV). Module còn cung cấp `NBFeatureTransformer` (trọng số Naive Bayes log-count ratio có chặn phương sai/tổng bằng 0) để thử nghiệm đối chứng trên các nhánh TF-IDF thưa.

3. **Mô hình phân loại & Khóa lựa chọn (`src/train.py`):**
   - Thử nghiệm có hệ thống các họ mô hình ML cổ điển (`MultinomialNB`, `ComplementNB`, `LogisticRegression` dùng `alpha=1/C` tương thích hoàn toàn `scikit-learn 1.10.0` không cảnh báo `FutureWarning`, `LinearSVC`, `CalibratedClassifierCV(LinearSVC)`, `CalibratedClassifierCV(RidgeClassifier)`, `SGDClassifier(modified_huber)`, `NB-Weighted LR/SVC`, `VotingClassifier`, `StackingClassifier`).
   - **Nguyên tắc chống rò rỉ chọn mô hình:** Mô hình thắng cuộc được khóa **duy nhất theo `CV F1(1)` 5-fold StratifiedKFold trên `train_dd`**; ngưỡng quyết định `best_threshold` được tinh chỉnh **duy nhất trên `val_dd`**; tập `test_dd` chỉ được đánh giá **1 lần duy nhất** sau khi đã khóa mô hình và ngưỡng.

4. **Đánh giá & Triển khai (`src/evaluate.py`, `src/predict.py`, `app/demo_gradio.py`):**
   - Hỗ trợ cả `predict_proba` và `decision_function` (qua sigmoid), diễn giải trọng số đa nhánh `plot_top_features()`, xuất phân tích lỗi (`reports/error_analysis.csv`).
   - Giao diện web Gradio nạp `models/best_pipeline.joblib` + `models/model_meta.json`, hỗ trợ nhập 1 hoặc nhiều bình luận, chọn `Domain` tùy chọn (`Không chọn`, `app`, `fashion`, `cosmetic`, `mobile`) và lưu lịch sử duyệt kèm ngày giờ.

---

## 4. Cấu trúc thư mục
```text
├── app/
│   └── demo_gradio.py              # Giao diện web Gradio (best_pipeline.joblib, tùy chọn Domain + lịch sử duyệt)
├── data/
│   ├── raw/                        # Dữ liệu gốc (nếu lưu cục bộ)
│   └── processed/                  # Dữ liệu đã tiền xử lý & khử trùng (train_dd, val_dd, test_dd)
├── models/
│   ├── best_pipeline.joblib        # Pipeline thắng cuộc (ColumnTransformer + VotingEnsemble)
│   ├── model_meta.json             # Metadata cấu hình, CV, threshold tối ưu, kết quả Test
│   ├── tfidf_vectorizer.joblib     # Artifact tương thích ngược (legacy word TF-IDF)
│   └── logreg_model.joblib         # Artifact tương thích ngược (legacy LogisticRegression)
├── notebooks/                      # Pipeline thực nghiệm tái lập từ đầu đến cuối
│   ├── 01_eda_preprocess.ipynb     # EDA, tiền xử lý nâng cao, xuất data/processed/
│   ├── 02_tfidf.ipynb              # So sánh cấu hình TF-IDF (không ghi đè model chính) & ablation
│   ├── 03_model_tuning.ipynb       # CV search, đối chứng đa mô hình & tối ưu ngưỡng trên Val
│   ├── 04_evaluation_error.ipynb   # Đánh giá 1 lần trên Test, phân tích lỗi FP/FN & top features
│   └── 05_demo.ipynb               # Demo suy luận với domain cụ thể và fallback domain='unknown'
├── reports/
│   ├── figures/                    # Biểu đồ EDA, ablation, model_comparison, threshold, CM, top_features
│   ├── ablation_results.csv        # Bảng ablation 5-fold CV theo từng nhánh đặc trưng
│   ├── experiment_comparison.csv   # Bảng đối chứng lịch sử, tái lập, re-run & ứng viên ML cổ điển
│   └── error_analysis.csv          # Danh sách 46 mẫu dự đoán sai trên tập Test (29 FP, 17 FN)
├── resources/
│   └── teencode.json               # Từ điển chuẩn hóa từ viết tắt / teencode đã làm sạch
├── slides/
│   ├── thamkhao/                   # Template Beamer HUST & BTL_Nhom22_slides.tex (14 slides)
│   ├── BTL_Nhom22_slides_hust.pptx # Slide báo cáo HUST (14 slides, Segoe UI, 14/16/22 pt)
│   └── THUYET_TRINH_15_PHUT.md     # Kịch bản thuyết trình 15 phút + hỏi đáp phản biện
├── src/                            # Mã nguồn dùng chung (Single Source of Truth)
│   ├── config.py
│   ├── preprocess.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/                          # Bộ kiểm thử tự động (35 pytest test cases)
│   ├── test_pipeline.py
│   └── test_demo.py
├── README.md
└── requirements.txt
```

---

## 5. Cài đặt, Kiểm thử và Hướng dẫn chạy
```bash
pip install -r requirements.txt
```

Chạy bộ kiểm thử tự động (`35` tests kiểm tra tiền xử lý, chống leakage trên `test_dd`, biến đổi đặc trưng, suy luận với/không có `domain`, và các handler Gradio):
```bash
pytest -q tests/
```

Chạy lại toàn bộ pipeline huấn luyện & xuất bảng thực nghiệm:
```bash
python -c "from src.train import run_experiments_cv; run_experiments_cv(save_artifacts=True)"
```

Hoặc thực thi tuần tự 5 notebook trong `notebooks/`:
`01_eda_preprocess.ipynb` → `02_tfidf.ipynb` → `03_model_tuning.ipynb` → `04_evaluation_error.ipynb` → `05_demo.ipynb`.

Khởi chạy giao diện web demo Gradio:
```bash
python app/demo_gradio.py
```

---

## 6. Kết quả thực nghiệm (ViOCD)

### 6.1. Nghiên cứu Ablation đặc trưng trên `train_dd` (5-fold StratifiedKFold CV)
Kiểm chứng đóng góp của từng nhánh đặc trưng bằng `CalibratedSVC(C=0.45)` và `LogisticRegression(alpha=0.3)` (`reports/ablation_results.csv`):

| Tập đặc trưng | Mô hình | Dùng `domain` | CV Accuracy | CV F1(1) | CV F1-macro |
|---|---|---|---|---|---|
| `word_only` | `CalibratedSVC(C=0.45)` | Không | 0.8997 | 0.9087 | 0.8986 |
| `word+char` | `CalibratedSVC(C=0.45)` | Không | 0.9033 | 0.9116 | 0.9024 |
| `word+char+meta` | `CalibratedSVC(C=0.45)` | Không | 0.9023 | 0.9107 | 0.9014 |
| `word+char+domain` | `CalibratedSVC(C=0.45)` | Có | 0.9084 | 0.9160 | 0.9076 |
| **`word+char+meta+domain`** | **`CalibratedSVC(C=0.45)`** | **Có** | **0.9091** | **0.9166** | **0.9083** |
| `word+char+meta+domain` | `LogisticRegression(alpha=0.3)` | Có | 0.9069 | 0.9149 | 0.9061 |

- **Nhận xét:** Bổ sung `char_wb` (`3–5`) tăng `CV F1(1)` từ `0.9087` lên `0.9116` (+0.29%) nhờ bắt được lỗi chính tả và từ không dấu. Kết hợp thêm `domain` và `meta` đẩy `CV F1(1)` lên **`0.9166`** (tổng cộng +0.79% so với `word_only`).

### 6.2. Đối chứng đa mô hình ML cổ điển (`StratifiedKFold=5` & `Test`)
Tổng hợp đối chiếu giữa mốc lịch sử ban đầu, kết quả tái lập trên notebook `04` cũ, baseline chạy lại trên tiền xử lý mới, và các mô hình ML cổ điển đề xuất (`reports/experiment_comparison.csv`):

| Nhóm | Mô hình | Đặc trưng | CV Acc | CV F1(1) | Test Acc | Test F1(1) |
|---|---|---|---|---|---|---|
| Lịch sử báo cáo | `MultinomialNB (historical)` | `word_tfidf(1-2, 12k)` | — | 0.8782 | — | 0.8714 |
| Lịch sử báo cáo | `LogisticRegression tuned (historical)` | `word_tfidf(1-2, 12k)` | — | 0.9101 | 0.9144 | 0.9185 |
| Lịch sử báo cáo | `LinearSVC (historical)` | `word_tfidf(1-2, 12k)` | — | 0.9108 | — | 0.9172 |
| Tái lập `04_eval` | `MultinomialNB (04_eval)` | `word_tfidf(1-2, 12k)` | — | 0.8782 | 0.8670 | 0.8744 |
| Tái lập `04_eval` | `LogisticRegression tuned (04_eval)` | `word_tfidf(1-2, 12k)` | — | 0.9101 | 0.9089 | 0.9135 |
| Tái lập `04_eval` | `LinearSVC (04_eval)` | `word_tfidf(1-2, 12k)` | — | 0.9108 | 0.9144 | 0.9191 |
| Baseline chạy lại | `MultinomialNB (re-run)` | `word_tfidf(1-2, 12k)` | 0.8634 ± 0.0122 | 0.8787 ± 0.0105 | 0.8634 | 0.8714 |
| Baseline chạy lại | `LogisticRegression (re-run)` | `word_tfidf(1-2, 12k)` | 0.8992 ± 0.0101 | 0.9085 ± 0.0086 | 0.9162 | 0.9201 |
| Baseline chạy lại | `LinearSVC (re-run)` | `word_tfidf(1-2, 12k)` | 0.9026 ± 0.0096 | 0.9114 ± 0.0079 | 0.9162 | 0.9204 |
| Ứng viên đề xuất | `ComplementNB` | `word+char+meta+domain` | 0.8540 ± 0.0120 | 0.8683 ± 0.0108 | 0.8597 | 0.8651 |
| Ứng viên đề xuất | `NB-Weighted LogisticRegression` | `nb(word+char)+meta+domain` | 0.8897 ± 0.0156 | 0.8997 ± 0.0134 | 0.8962 | 0.9005 |
| Ứng viên đề xuất | `NB-Weighted CalibratedSVC` | `nb(word+char)+meta+domain` | 0.8968 ± 0.0127 | 0.9055 ± 0.0107 | 0.9107 | 0.9139 |
| Ứng viên đề xuất | `SGDClassifier (modified_huber)` | `word+char+meta+domain` | 0.9023 ± 0.0110 | 0.9107 ± 0.0093 | 0.9107 | 0.9148 |
| Ứng viên đề xuất | `VotingEnsemble (No-Domain)` | `word+char+meta` | 0.9040 ± 0.0107 | 0.9122 ± 0.0097 | 0.9180 | 0.9215 |
| Ứng viên đề xuất | `StackingEnsemble` | `word+char+meta+domain` | 0.9062 ± 0.0116 | 0.9141 ± 0.0102 | 0.9144 | 0.9180 |
| Ứng viên đề xuất | `CalibratedRidge (alpha=0.8)` | `word+char+meta+domain` | 0.9067 ± 0.0083 | 0.9145 ± 0.0075 | 0.9199 | 0.9233 |
| Ứng viên đề xuất | `LogisticRegression (alpha=0.3)` | `word+char+meta+domain` | 0.9069 ± 0.0119 | 0.9149 ± 0.0108 | 0.9144 | 0.9180 |
| Ứng viên đề xuất | `VotingEnsemble4` | `word+char+meta+domain` | 0.9084 ± 0.0121 | 0.9161 ± 0.0109 | 0.9144 | 0.9180 |
| Ứng viên đề xuất | `CalibratedLinearSVC (C=0.45)` | `word+char+meta+domain` | 0.9091 ± 0.0115 | 0.9166 ± 0.0105 | 0.9162 | 0.9199 |
| **Mô hình chọn (`th=0.50`)** | **`VotingEnsemble (CalSVC + LR + CalRidge)`** | `word+char+meta+domain` | **0.9093 ± 0.0109** | **0.9169 ± 0.0098** | 0.9126 | 0.9164 |
| **Mô hình chọn (`th=0.55`, Val)** | **`VotingEnsemble (CalSVC + LR + CalRidge)`** | `word+char+meta+domain` | **0.9093 ± 0.0109** | **0.9169 ± 0.0098** | **0.9162** | **0.9193** |
| **Kiểm chứng ẩn Domain (`th=0.55`)** | **`VotingEnsemble` (`domain='unknown'`)** | `word+char+meta` (masked) | **0.9093 ± 0.0109** | **0.9169 ± 0.0098** | 0.9126 | 0.9143 |

- **Tính trung thực chống rò rỉ khi chọn mô hình:** Mặc dù `CalibratedRidge (alpha=0.8)` đạt `Test F1(1) = 0.9233` (và `VotingEnsemble No-Domain` đạt `0.9215`), nhóm **không chọn lại mô hình theo kết quả tập Test** để tránh rò rỉ lựa chọn trên Test (*test-set selection leakage*). Tiêu chí lựa chọn được khóa chặt trên **5-fold CV `F1(1)` trên `train_dd`**, nơi **`VotingEnsemble (CalSVC(C=0.4) + LR(alpha=0.2) + CalRidge(alpha=1.2))` (trọng số `[2, 1, 1]`)** đạt điểm cao nhất (**`CV F1(1) = 0.9169`**, `CV Accuracy = 0.9093`, `CV F1-macro = 0.9086`), vượt tất cả các mốc baseline lịch sử (`0.9108`) và tái lập (`0.9108`).
- **Tác động của làm sạch tiền xử lý:** Khi chạy lại 3 baseline cũ trên dữ liệu sau khi sửa lỗi `teencode.json` và giữ token đặc biệt, `LinearSVC` và `LogisticRegression` đều tăng điểm Test F1(1) lên `0.9204` và `0.9201` (so với `0.9191` và `0.9135` ở `04_eval` cũ).

### 6.3. Tối ưu Threshold trên Validation & Đánh giá cuối cùng trên Test
- **Tối ưu ngưỡng trên `val_dd` (`544` mẫu, bước `0.02` trong `[0.25, 0.70]`):**
  - `threshold = 0.40`: Recall(1) = `0.9645`, Precision(1) = `0.8803`, F1(1) = `0.9205`
  - `threshold = 0.50`: Recall(1) = `0.9468`, Precision(1) = `0.9051`, F1(1) = `0.9255`, Accuracy = `0.9210`
  - **`threshold = 0.55` (tối ưu F1 lớp 1):** Recall(1) = `0.9362`, Precision(1) = `0.9199`, **Val F1(1) = `0.9279`**, Accuracy = `0.9246`
- **Kết quả đánh giá cuối cùng trên `test_dd` (`549` mẫu, `threshold = 0.55`):**
  - **Accuracy:** `0.9162` (95% Bootstrap CI: `[0.8944, 0.9399]`) | **F1-macro:** `0.9161` (95% CI: `[0.8936, 0.9395]`)
  - **Lớp 0 (Không phàn nàn):** Precision = `0.9341`, Recall = `0.8926`, F1 = `0.9129` (`270` mẫu)
  - **Lớp 1 (Phàn nàn):** Precision = `0.9003`, **Recall = `0.9391`**, **F1 = `0.9193`** (95% CI: `[0.8956, 0.9418]`, `279` mẫu)
  - **Confusion Matrix:** `[[241, 29], [17, 262]]` — tổng **`46`** mẫu sai (`29` False Positive, `17` False Negative).
  - **Learning Curve (`reports/figures/learning_curve.png`):** Đường `CV 5-fold F1(1)` tăng đều từ `20%` đến `100%` tập `train_dd` và tiệm cận ổn định ở `0.9169 ± 0.0098`, cho thấy mô hình tổng quát hóa tốt, không bị overfitting nghiêm trọng.

### 6.4. Ảnh hưởng của `domain` & Phân tích lỗi trên Train OOF / Test
- **Ảnh hưởng của `domain` khi huấn luyện & suy luận:**
  - Trên `5-fold CV`: thêm nhánh `domain` giúp `VotingEnsemble` tăng từ `0.9122 ± 0.0097` (`No-Domain`) lên **`0.9169 ± 0.0098`** (**+0.47% F1**).
  - Khi suy luận trên Test nếu che `domain` (`domain='unknown'`): `Accuracy` đạt `0.9126`, `F1(1)` đạt `0.9143` (giảm `0.50%` so với có `domain` `0.9193`), chứng tỏ mô hình tận dụng tốt thông tin ngành hàng nhưng vẫn hoạt động ổn định khi thiếu `domain`.
- **Hiệu năng theo từng `domain` trên `test_dd` (`threshold = 0.55`):**

| Domain | Số mẫu | Tỉ lệ phàn nàn | Accuracy | Precision(1) | Recall(1) | F1(1) | F1-macro |
|---|---|---|---|---|---|---|---|
| `app` | 194 | 73.20% | 0.8918 | 0.8954 | 0.9648 | 0.9288 | 0.8515 |
| `fashion` | 159 | 44.03% | 0.9245 | 0.9028 | 0.9286 | 0.9155 | 0.9237 |
| `cosmetic` | 150 | 36.00% | 0.9200 | 0.8889 | 0.8889 | 0.8889 | 0.9132 |
| `mobile` | 46 | 28.26% | 0.9783 | 1.0000 | 0.9231 | 0.9600 | 0.9725 |

- **Phân tích lỗi trên Train Out-of-Fold (`reports/train_oof_errors.csv` — `398 / 4,136` mẫu) & Test (`reports/error_analysis.csv` — `46 / 549` mẫu):**
  - Danh sách các mẫu dự đoán sai của mô hình cuối cùng trên tập `train` (5-fold Out-of-Fold: `204 FP, 194 FN`) đã được xuất ra `reports/train_oof_errors.csv` để rà soát các bình luận nghi ngờ nhiễu nhãn.
  - Trên Test (`46` mẫu sai): `app` `21` lỗi (`16 FP, 5 FN`), `fashion` `12` lỗi (`7 FP, 5 FN`), `cosmetic` `12` lỗi (`6 FP, 6 FN`), `mobile` `1` lỗi (`0 FP, 1 FN`). Dạng lỗi phổ biến là bình luận khen kèm hỏi/nhắc nhẹ (`FP`) hoặc vừa khen vừa chê tinh tế / sai chính tả nặng (`FN`).
- **Diễn giải trọng số (`reports/figures/top_features.png`):**
  - Kéo về lớp **Phàn nàn (1):** `hơi`, `nhưng`, `không`, `tệ`, `bị`, `không được`, `sai`, `mỏng`, `[meta] log_word_count`, `không đúng`, `không giống`, `[char] kh`.
  - Kéo về lớp **Không phàn nàn (0):** `đẹp`, `không bị`, `bạn`, `các bạn`, `biết`, `hay`, `rất`, `tốt`, `[char] đẹ`, `[char] đẹp`.

---

## 7. Hạn chế và Hướng phát triển
- **Hạn chế:** Pipeline TF-IDF + mô hình tuyến tính / ensemble cổ điển chưa nắm bắt tốt câu mỉa mai, châm biếm phức tạp hoặc phụ thuộc ngữ cảnh xa; bộ từ điển `teencode.json` cần cập nhật theo tiếng lóng mới; các bình luận vừa khen vừa góp ý nhẹ chỉ được gán một nhãn nhị phân nên dễ gây nhập nhằng ranh giới (`FP`/`FN`).
- **Hướng phát triển:** Bổ sung tự động hóa cập nhật từ điển tiếng lóng trên dữ liệu huấn luyện mới; thử nghiệm đối chứng với mô hình ngôn ngữ tiền huấn luyện tiếng Việt (như **PhoBERT**) khi có hạ tầng GPU; mở rộng bài toán sang phân loại đa nhãn theo khía cạnh (chất lượng, giao hàng, đóng gói, ứng dụng).

---

## 8. Thành viên thực hiện (Nhóm 22 — Lớp 172876)
| Thành viên | Vai trò chính |
|---|---|
| Phạm Đức Anh | Định nghĩa bài toán, giao diện Gradio (`app/demo_gradio.py`), tổng hợp & kiểm thử |
| Hoàng Đặng Xuân Mỹ | Huấn luyện, ablation & tinh chỉnh mô hình (`src/train.py`, `03_model_tuning.ipynb`), phân tích lỗi |
| Nguyễn Hoàng Hải | Dữ liệu ViOCD, EDA, tiền xử lý nâng cao & chống rò rỉ dữ liệu (`src/preprocess.py`, `01_eda_preprocess.ipynb`) |
| Dương Tuyết Mai | Biểu diễn đặc trưng đa góc nhìn & đánh giá (`src/features.py`, `src/evaluate.py`, `02_tfidf.ipynb`, `04_evaluation_error.ipynb`) |
| Mai Thu Trang | Tài liệu báo cáo (`README.md`), slide thuyết trình (`.tex`, `.pptx`) và kịch bản trình bày |

**Giảng viên hướng dẫn:** Nguyễn Thị Kim Anh.

---

## 9. Tài liệu tham khảo & Nguồn công cụ
1. Bộ dữ liệu ViOCD: [tarudesu/ViOCD trên Hugging Face](https://huggingface.co/datasets/tarudesu/ViOCD).
2. Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, JMLR 12, pp. 2825–2830.
3. Wang & Manning (2012), *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification*, ACL 2012.
4. Thư viện tách từ tiếng Việt `pyvi`: [https://github.com/trungtv/pyvi](https://github.com/trungtv/pyvi).
5. Chuẩn tổ chức dự án Cookiecutter Data Science: [https://cookiecutter-data-science.drivendata.org/](https://cookiecutter-data-science.drivendata.org/).
