# Phân loại cảm xúc bình luận tiếng Việt (Nhóm 22 - IT3190)

Bài tập lớn môn Học máy: phân loại nhị phân cảm xúc bình luận sản phẩm
tiếng Việt thành **tích cực (0)** và **tiêu cực (1)** bằng TF-IDF và Logistic Regression.

## 1. Bối cảnh và mục tiêu
Các sàn thương mại điện tử (Shopee, Lazada, Tiki) nhận rất nhiều đánh giá mỗi ngày.
Việc đọc và phân loại thủ công tốn thời gian và dễ bỏ sót phản hồi tiêu cực quan trọng.
Dự án xây dựng mô hình học máy tự động nhận diện cảm xúc từ nội dung bình luận.

Mục tiêu:
- Tự động phân loại bình luận tích cực / tiêu cực.
- Thống kê tỷ lệ tích cực / tiêu cực để đánh giá mức độ hài lòng.
- Giúp phát hiện sớm các vấn đề thường gặp (chất lượng, sai mô tả, đóng gói, giao hàng).

## 2. Dữ liệu
Bộ dữ liệu ViOCD: https://huggingface.co/datasets/tarudesu/ViOCD
Nhãn 1 (tiêu cực) còn gồm một số câu hỏi và đề xuất, nên hiểu là "cần được xử lý".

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
Mở file `[Nhóm 22 - IT3190] BTL sentiment analysis.ipynb` và chọn Restart & Run All.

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

## 6. Phân công
| Thành viên | Công việc chính |
|---|---|
| Đức Anh | Mô tả bài toán, demo, ghép notebook |
| Mỹ | Mô hình Logistic Regression, tuning, phân tích lỗi |
| Hải | Dữ liệu, EDA, tiền xử lý |
| Dương Mai | TF-IDF, đánh giá, slides |
| Mai Trang | Thuyết trình |

## 7. Kết quả
(Điền sau khi có số liệu cuối.)

## 8. Hạn chế
- Teencode, sai chính tả, mỉa mai có thể bị nhận diện sai.
- Một bình luận vừa khen vừa chê chỉ nhận một nhãn.
- TF-IDF không nắm được ngữ cảnh (ví dụ "không tồi").