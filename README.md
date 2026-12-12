# Phát hiện phàn nàn từ bình luận tiếng Việt (Nhóm 22 - IT3190)

Bài tập lớn môn Nhập môn Học máy (IT3190), Nhóm 22. Dự án xây dựng mô hình phân loại bình luận sản phẩm tiếng Việt thành **không phàn nàn (0)** và **phàn nàn (1)**, sử dụng TF-IDF và Logistic Regression.

## 1. Bối cảnh và mục tiêu
Các sàn thương mại điện tử (Shopee, Lazada, Tiki) nhận rất nhiều đánh giá mỗi ngày.
Việc đọc và phân loại thủ công tốn thời gian và dễ bỏ sót phản hồi phàn nàn quan trọng.
Dự án xây dựng mô hình học máy tự động phát hiện phàn nàn từ nội dung bình luận.

Mục tiêu:
- Tự động phân loại bình luận có phàn nàn / không phàn nàn.
- Thống kê tỷ lệ phàn nàn để đánh giá vấn đề cần được xử lý.
- Giúp phát hiện sớm các vấn đề thường gặp (chất lượng, sai mô tả, đóng gói, giao hàng).

## 2. Dữ liệu
Bộ dữ liệu ViOCD: https://huggingface.co/datasets/tarudesu/ViOCD
Nhãn 1 (phàn nàn) còn gồm một số câu hỏi và đề xuất, nên hiểu là "cần được xử lý".

## 3. Phương pháp
1. Tiền xử lý: chuẩn hóa Unicode, chữ thường, bỏ URL, rút gọn ký tự lặp, xử lý teencode, tách từ.
2. Biểu diễn: TF-IDF (unigram + bigram).
3. Mô hình: Logistic Regression.
4. Đánh giá: Accuracy, Precision, Recall, F1-score, ma trận nhầm lẫn.

## 4. Cài đặt và chạy
```bash
pip install -r requirements.txt
jupyter notebook
```
Chạy lần lượt các notebook trong `notebooks/` từ `01_eda_preprocess.ipynb` → `02_tfidf.ipynb` → `03_model_tuning.ipynb` → `04_evaluation_error.ipynb` → `05_demo.ipynb`.

Hoặc chạy giao diện demo web (sau khi đã có `models/*.joblib`):
```bash
python app/demo_gradio.py
```

## 5. Cấu trúc thư mục
```
data/        dữ liệu gốc và dữ liệu đã xử lý
notebooks/   notebook làm việc của từng thành viên
src/         các hàm dùng chung
resources/   từ điển teencode
models/      mô hình và vectorizer đã lưu
reports/     biểu đồ, bảng kết quả, phân tích lỗi
slides/      slide thuyết trình
```

## 6. Hạn chế

- Nhãn 1 bao gồm nhiều dạng nội dung; mô hình học theo nhãn của bộ dữ liệu, không xác định riêng từng loại khiếu nại.
- Teencode, chính tả biến thể, mỉa mai, phủ định phức tạp và bình luận vừa khen vừa chê có thể gây nhầm lẫn.
- TF-IDF không biểu diễn tốt ngữ cảnh dài; tỷ lệ nhãn khác nhau đáng kể giữa các domain.

## 7. Kết quả thực nghiệm (ViOCD)
- Sau tiền xử lý & loại trùng: `train` 4,136 | `val` 544 | `test` 549.
- Cấu hình tốt nhất trên Validation: TF-IDF (`clean_tokens`, `ngram_range=(1, 2)`, `min_df=2`, `vocab=14,222`) + Logistic Regression (`C=10.0`, `class_weight=None`, `Val F1_1 = 0.9276`).
- Kết quả trên tập **Test** (549 mẫu):
  - **Accuracy:** `0.9162` | **F1-macro:** `0.9160`
  - **Lớp 1 (Phàn nàn):** Precision = `0.8896`, Recall = `0.9534`, F1 = `0.9204`
  - **Confusion Matrix:** `[[237, 33], [13, 266]]` (`FP = 33`, `FN = 13`)

## Nhóm thực hiện

Nhóm 22 — lớp 172876, Đại học Bách khoa Hà Nội. Thành viên: Đức Anh, Mỹ, Hải, Dương Mai và Mai Trang.
