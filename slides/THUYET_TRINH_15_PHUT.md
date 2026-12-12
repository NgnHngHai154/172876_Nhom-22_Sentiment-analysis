# Kịch bản thuyết trình Bài tập lớn IT3190 (15 phút)

**Đề tài:** Phát hiện phàn nàn trong đánh giá thương mại điện tử tiếng Việt  
**Nhóm thực hiện:** Nhóm 22 — Lớp 172876 (Phạm Đức Anh, Hoàng Đặng Xuân Mỹ, Nguyễn Hoàng Hải, Dương Tuyết Mai, Mai Thu Trang)  
**Giảng viên hướng dẫn:** Nguyễn Thị Kim Anh  
**Thời lượng dự kiến:** ~13 phút trình bày + 2 phút hỏi đáp (tổng 15 phút)

---

## Slide 1 — Trang bìa (0:00 – 0:30 | ~30 giây)
Em xin kính chào Cô và các bạn. Hôm nay, thay mặt Nhóm 22, em xin trình bày báo cáo Bài tập lớn môn Nhập môn Học máy và Khai phá dữ liệu với đề tài: **Phát hiện phàn nàn trong đánh giá thương mại điện tử tiếng Việt**.

## Slide 2 — Nội dung trình bày (0:30 – 1:00 | ~30 giây)
Bài trình bày của nhóm gồm 5 phần chính theo đúng quy trình xây dựng và kiểm chứng một hệ thống học máy cổ điển:
1. Đặt vấn đề và định nghĩa bài toán.
2. Khám phá dữ liệu (EDA) trên bộ dữ liệu ViOCD.
3. Quy trình tiền xử lý nâng cao và chống rò rỉ dữ liệu.
4. Trích xuất đặc trưng đa góc nhìn và mô hình Ensemble ML cổ điển.
5. Thực nghiệm Ablation, đối chứng đa mô hình, demo Gradio và kiểm thử tự động.

## Slide 3 — Đặt vấn đề & Định nghĩa bài toán (1:00 – 1:45 | ~45 giây)
- Các sàn thương mại điện tử tiếp nhận hàng nghìn đánh giá mỗi ngày. Việc đọc thủ công vừa tốn nhân lực, vừa dễ bỏ sót các phản hồi cần xử lý kịp thời.
- Nhóm sử dụng bộ dữ liệu công khai **ViOCD** (`tarudesu/ViOCD`) và chuẩn hóa bài toán thành **phân loại nhị phân** trong phạm vi **Machine Learning cổ điển / TF-IDF**:
  - **Nhãn 0 — Không phàn nàn:** các đánh giá khen ngợi, hài lòng hoặc nhận xét trung tính.
  - **Nhãn 1 — Phàn nàn:** các đánh giá chê chất lượng, giao sai, đóng gói kém, hoặc góp ý, câu hỏi cần bộ phận chăm sóc khách hàng xử lý.
- Mục tiêu cốt lõi là tối ưu **`F1` lớp 1**, đảm bảo pipeline tái lập (`RANDOM_STATE = 42`), chống rò rỉ dữ liệu tuyệt đối và có bộ kiểm thử tự động.

## Slide 4 — Tổng quan bộ dữ liệu ViOCD (1:45 – 2:30 | ~45 giây)
- Bộ dữ liệu ViOCD gồm tổng cộng **5,484** bình luận tiếng Việt, chia sẵn 3 tập theo tỷ lệ 80/10/10: `train` 4,387 mẫu, `validation` 548 mẫu và `test` 549 mẫu.
- Dữ liệu hoàn toàn không có giá trị thiếu (`NaN = 0`) và chỉ gồm 2 nhãn hợp lệ 0 và 1.
- Như biểu đồ bên phải minh họa, tỷ lệ giữa hai nhãn rất cân bằng trên cả 3 tập (nhãn Phàn nàn chiếm **52.2%** ở `train`, **51.6%** ở `val` và **50.8%** ở `test`).

## Slide 5 — Phân bố theo Domain & Độ dài bình luận (2:30 – 3:30 | ~1 phút)
- Khi phân tích sâu hơn theo 4 lĩnh vực (biểu đồ bên trái), tỷ lệ phàn nàn khác biệt rất rõ: lĩnh vực `app` (2,010 mẫu) có tỷ lệ phàn nàn cao nhất lên tới **75.1%**, tiếp theo là `fashion` (**43.5%**), `cosmetic` (**35.8%**) và thấp nhất là `mobile` (**29.6%**).
- Ở biểu đồ boxplot bên phải, độ dài bình luận cũng phân biệt mạnh: câu phàn nàn dài trung bình **38.5 từ**, gấp đôi câu không phàn nàn (**18.5 từ**). Đây chính là cơ sở thực nghiệm để nhóm bổ sung nhánh đặc trưng `domain` và tín hiệu độ dài vào mô hình.

## Slide 6 — Nhiễu ngôn ngữ & Rủi ro rò rỉ từ EDA (3:30 – 4:30 | ~1 phút)
Từ EDA, nhóm phát hiện hai nhóm vấn đề bắt buộc phải xử lý:
1. **Nhiễu ngôn ngữ:** teencode (`ko`, `dc`, `sp`), từ sai chính tả hoặc không dấu (`nhah`, `van con`), ký tự lặp có dấu (`tệeeeee`), URL và emoji chứa ký tự biến thể Unicode ẩn (`\ufe0f` trong `❤️`).
2. **Trùng lặp và rò rỉ dữ liệu:** Có **41 câu trùng giữa `train` và `test`**, **37 câu trùng giữa `train` và `val`**, 4 câu giữa `val` và `test`, cùng **1 cặp câu giống hệt trong `train` nhưng bị gán hai nhãn trái ngược**. Nếu không khử trùng có kiểm soát, mô hình sẽ học thuộc lòng các câu trùng với tập `test`.

## Slide 7 — Quy trình tiền xử lý nâng cao & Tách từ tiếng Việt (4:30 – 6:00 | ~1 phút 30 giây)
Bên cạnh chuẩn hóa Unicode `NFC`, xóa URL/CJK và ánh xạ đánh giá sao (`star_5`) cùng emoji (`emo_pos`, `emo_neg`), nhóm đã rà soát và khắc phục 4 lỗi tinh vi trong bước tiền xử lý:
1. **Sửa lỗi từ điển `resources/teencode.json`:** Loại bỏ ánh xạ sai ngữ cảnh `"qua" -> "quá"` từng làm hỏng hơn 131 bình luận (như `"hôm qua"` biến thành `"hôm quá"`), tránh các từ gây nhiễu như `"kg" -> "không"`, và bổ sung từ viết tắt đặc thù TMĐT (`nhah`, `hqa`, `sever`, `ap`).
2. **Xử lý kéo dài âm có dấu:** Trích xuất cờ `has_elongated` *trước khi* thu gọn các ký tự lặp bằng `ACCENTED_REPEAT_RE` và `LETTER_REPEAT_RE`.
3. **Bảo vệ token đặc biệt:** Tách rời `star_*` và `emo_*` sau khi `ViTokenizer` chạy để tránh lỗi ghép dính từ ghép như `"nhĩ_emo_pos"` thành `"nhĩ emo_pos"`.
4. **Giữ tín hiệu tương phản:** Giữ lại từ `"mà"` khỏi danh sách `STOPWORDS` cùng các từ phủ định (`không`, `chưa`, `chẳng`) và dấu `!`, `?`, vì `"mà"` trong đánh giá TMĐT thường báo hiệu tương phản (*"mua 5 đôi mà gởi có 2 đôi"*).

## Slide 8 — Khử trùng lặp & Chống rò rỉ dữ liệu (6:00 – 6:45 | ~45 giây)
- Nhóm dùng cột `clean_tokens` sau tách từ làm khóa so sánh để bắt được cả những câu gần trùng.
- Nguyên tắc chống rò rỉ: tập khóa mâu thuẫn nhãn (`conflict_keys`) **chỉ được tính nội bộ trên `df_train`**, tuyệt đối không đọc `df_test["label"]`.
- Kết quả giữ nguyên toàn bộ **549** mẫu `test_dd` làm chuẩn cố định; `val_dd` còn **544** mẫu; `train_dd` còn **4,136** mẫu (đóng gói đồng nhất trong hàm `prepare_viocd_splits`).

## Slide 9 — Đặc trưng đa góc nhìn & Ensemble ML cổ điển (6:45 – 8:00 | ~1 phút 15 giây)
Thay vì chỉ dùng `TfidfVectorizer` 1 nhánh và `LogisticRegression` đơn lẻ, nhóm thiết kế pipeline **`ColumnTransformer` đa góc nhìn** (`37,896` đặc trưng, chỉ `fit` trên `train_dd`):
- **Nhánh `word` (w=1.0):** Word TF-IDF `(1, 2)`, `max_features=25,000`, `sublinear_tf=True` giữ các cụm phủ định (*"không đẹp"*, *"chưa nhận"*).
- **Nhánh `char` (w=0.8):** Character `char_wb` TF-IDF `(3, 5)`, `max_features=40,000` giúp nhận diện từ gõ nhầm và tiếng Việt không dấu (*"nhah"*, *"van con"*).
- **Nhánh `meta` (w=0.1):** 11 tín hiệu ngôn ngữ học nhẹ chuẩn hóa bằng `MaxAbsScaler` (`log_word_count`, số dấu `?`/`!`, `has_elongated`, số từ phủ định/tương phản, `star`, `emo`).
- **Nhánh `domain` (w=0.35):** `OneHotEncoder(handle_unknown="ignore")`, tự động đưa về `"unknown"` khi suy luận không truyền lĩnh vực.
- **Mô hình `VotingEnsemble`:** Kết hợp soft-voting trọng số `[2, 1, 1]` từ 3 bộ phân loại tuyến tính đã hiệu chỉnh xác suất là `CalibratedSVC(C=0.4)`, `LogisticRegression(alpha=0.2)` (dùng `alpha=1/C` tương thích hoàn toàn `scikit-learn 1.10.0` không còn `FutureWarning`) và `CalibratedRidge(alpha=1.2)`.

## Slide 10 — Nghiên cứu Ablation (CV) & Tối ưu Threshold (Val) (8:00 – 9:15 | ~1 phút 15 giây)
- **Bảng Ablation trên `train_dd` (`StratifiedKFold=5`, `CalibratedSVC`):**
  - Chỉ dùng `word_only` đạt CV F1(1) = **`0.9087`**.
  - Bổ sung `char_wb` (`word+char`) tăng lên **`0.9116`** (+0.29%); riêng `word+char+meta` đạt **`0.9107`** còn `word+char+domain` đạt **`0.9160`**.
  - Khi kết hợp đầy đủ `word+char+meta+domain`, CV F1(1) tăng lên **`0.9166`**, và với **`VotingEnsemble`** đạt đỉnh **`0.9169`** (`CV Accuracy = 0.9093`).
- **Tối ưu ngưỡng quyết định trên `val_dd` (`544` mẫu, biểu đồ bên phải):**
  - Ngưỡng mặc định `0.50` đạt Val F1(1) = `0.9255`; ngưỡng **`0.55`** đạt đỉnh **Val F1(1) = `0.9279`** (`Recall = 0.9362`, `Precision = 0.9199`), cân bằng tốt giữa hạn chế bỏ sót phàn nàn (`FN`) và tránh báo nhầm (`FP`).

## Slide 11 — Đánh giá trên tập Test & Phân tích lỗi (9:15 – 10:30 | ~1 phút 15 giây)
Đem pipeline và ngưỡng `0.55` đã khóa đánh giá **một lần duy nhất** trên **549** mẫu `test_dd`:
- Mô hình đạt **Test Accuracy = `91.62%` (`0.9162`)** và **F1-macro = `0.9161`** (cao hơn ngưỡng mặc định `0.50` là `0.9126` / `0.9164`).
- Riêng lớp **1 — Phàn nàn** đạt **Precision = `0.9003`**, **Recall = `0.9391`** và **F1 = `0.9193`**; lớp 0 đạt F1 = `0.9129`.
- **Kiểm chứng fallback `domain="unknown"`:** Khi ẩn hoàn toàn nhãn lĩnh vực lúc suy luận, mô hình vẫn đạt **Test Accuracy = `0.9126`** và **Test F1(1) = `0.9143`**, chứng minh tính ổn định ngoài thực tế.
- **Phân tích lỗi (`reports/error_analysis.csv`):** Tổng số lỗi giảm xuống còn **46/549 mẫu** (**29 FP, 17 FN**; `app` 21, `fashion` 12, `cosmetic` 12, `mobile` 1). Các ca lỗi còn lại chủ yếu là bình luận khen kèm hỏi/nhận xét nhẹ (*"quần đẹp nhưng 1m6 mặc hơi ngắn"*) hoặc sai chính tả nặng (*"van con gàu"*).

## Slide 12 — Đối chứng đa mô hình ML cổ điển & Diễn giải trọng số (10:30 – 11:45 | ~1 phút 15 giây)
- Nhóm đối chứng trên cùng quy trình 5-fold CV giữa nhóm baseline lịch sử/tái lập (`MultinomialNB` `0.8787`, `LogisticRegression` `0.9085–0.9101`, `LinearSVC` `0.9108–0.9114`), các mô hình đơn lẻ đa góc nhìn (`ComplementNB` `0.8683`, `NB-Weighted CalSVC` `0.9055`, `CalibratedRidge` `0.9145`, `CalibratedLinearSVC` `0.9166`), bản không dùng domain (`VotingEnsemble No-Domain` `0.9122` CV / `0.9215` Test) và **`VotingEnsemble` (`0.9169` CV / `0.9193` Test)**.
- **Lưu ý trung thực khoa học:** Dù `CalibratedRidge(alpha=0.8)` có `Test F1(1) = 0.9233`, nhóm **tuyệt đối không đổi mô hình sau khi xem tập Test** mà giữ nguyên **`VotingEnsemble`** đã thắng trên `train_dd` CV (`0.9169`) để chống rò rỉ lựa chọn trên tập Test.
- Biểu đồ trọng số bên phải cho thấy mô hình học đúng tín hiệu ngôn ngữ: `hơi`, `nhưng`, `không`, `tệ`, `bị`, `[meta] log_word_count` kéo mạnh về **Phàn nàn**, còn `đẹp`, `không bị`, `tốt`, `rất` kéo về **Không phàn nàn**.

## Slide 13 — Demo Gradio, Kiểm thử tự động & Hướng phát triển (11:45 – 12:45 | ~1 phút)
- **Giao diện Demo (`app/demo_gradio.py`):** Đã đồng bộ sang `models/best_pipeline.joblib` + `models/model_meta.json`, hỗ trợ nhập 1 hoặc nhiều bình luận, chọn `Domain` tùy chọn (mặc định `Không chọn` → `unknown`) và lưu lịch sử duyệt.
- **Kiểm thử & Tái lập:** Toàn bộ **35/35 pytest tests** (`test_pipeline.py`, `test_demo.py`) đều vượt qua 100%, và cả **5 notebook (`01`–`05`)** thực thi trọn vẹn từ đầu đến cuối không lỗi, không cảnh báo `FutureWarning`.
- **Hạn chế & Hướng phát triển:** Pipeline ML cổ điển vẫn khó xử lý câu mỉa mai hoặc ngữ cảnh dài. Hướng tiếp theo là tự động cập nhật `teencode.json`, thử nghiệm đối chứng **PhoBERT** khi có hạ tầng GPU và mở rộng phân loại đa nhãn theo khía cạnh.

## Slide 14 — Tài liệu tham khảo & Cảm ơn (12:45 – 13:15 | ~30 giây)
Trên đây là toàn bộ phần trình bày của Nhóm 22 cùng các nguồn dữ liệu và tài liệu tham khảo chính. Em xin trân trọng cảm ơn Cô và các bạn đã lắng nghe; nhóm rất mong nhận được câu hỏi và góp ý phản biện ạ.

---

## Phần dự phòng Hỏi & Đáp (Q&A | ~2 phút)

1. **Câu hỏi: Vì sao `CalibratedRidge` đạt `Test F1(1) = 0.9233` cao hơn `VotingEnsemble` (`0.9193`) nhưng nhóm vẫn chọn `VotingEnsemble`?**  
   **Trả lời:** Vì nguyên tắc chống rò rỉ tập Test quy định mô hình phải được khóa hoàn toàn trên **5-fold CV `train_dd`** và ngưỡng khóa trên **`val_dd`**, rồi mới chạy Test đúng 1 lần. Trên `train_dd` CV, `VotingEnsemble` đạt cao nhất (`0.9169` so với `0.9145` của `CalibratedRidge`). Nếu nhìn Test rồi quay lại đổi sang `CalibratedRidge` thì sẽ mắc lỗi *test-set selection leakage*.

2. **Câu hỏi: Khi triển khai thực tế nếu người dùng không cung cấp `domain` thì độ chính xác có bị giảm mạnh không?**  
   **Trả lời:** Nhóm đã kiểm chứng trực tiếp kịch bản này bằng cách che toàn bộ cột `domain` trên `test_dd` thành `"unknown"`. Kết quả mô hình vẫn đạt **Test Accuracy = `0.9126`** và **Test F1(1) = `0.9143`**, chỉ giảm nhẹ `0.0036` Accuracy so với khi có đủ `domain`, cho thấy các nhánh `word` + `char_wb` + `meta` đã gánh phần lớn tín hiệu phân loại.

3. **Câu hỏi: Nhóm có dùng mô hình Deep Learning nào không, và vì sao chọn `char_wb` + ensemble tuyến tính?**  
   **Trả lời:** Không ạ, toàn bộ pipeline giữ nghiêm ngặt trong phạm vi **ML cổ điển / TF-IDF (`scikit-learn`)**. Việc bổ sung `char_wb (3–5)` giúp giải quyết các lỗi thực tế trong `error_analysis.csv` như viết sai chính tả hoặc không dấu (`nhah`, `van con gàu`) mà `pyvi` không tách được, trong khi thời gian huấn luyện chỉ mất khoảng `2.5 giây` và vẫn diễn giải được trọng số từng đặc trưng.

4. **Câu hỏi: Việc sửa `teencode.json` (bỏ `"qua": "quá"`) và giữ lại từ `"mà"` có tác động thực tế thế nào?**  
   **Trả lời:** Trước đây `"qua": "quá"` làm sai nghĩa hơn 131 câu trong `train_dd` (ví dụ `"hôm qua"` thành `"hôm quá"`), và `ViTokenizer` ghép `"nhĩ emo_pos"` thành `"nhĩ_emo_pos"`. Sau khi sửa tiền xử lý, khi chạy lại 3 baseline `word_tfidf` cũ trên dữ liệu mới, `LinearSVC` tăng Test F1(1) lên `0.9204` và `LogisticRegression` tăng lên `0.9201` (so với `0.9191` và `0.9135` ở `04_eval` cũ).
