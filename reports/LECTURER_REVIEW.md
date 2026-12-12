# ĐÁNH GIÁ PHẢN BIỆN ĐỘC LẬP THEO GÓC NHÌN GIẢNG VIÊN (M4)

- **Học phần:** Nhập môn Học máy và Khai phá dữ liệu (`IT3190`) — Mã lớp `172876` (Đại học Bách khoa Hà Nội)
- **Đề tài:** Phát hiện phàn nàn trong đánh giá thương mại điện tử tiếng Việt (`tarudesu/ViOCD`)
- **Nhóm thực hiện:** Nhóm 22 (Phạm Đức Anh, Hoàng Đặng Xuân Mỹ, Nguyễn Hoàng Hải, Dương Tuyết Mai, Mai Thu Trang)
- **Vai trò đánh giá:** Giảng viên phản biện độc lập & Kiểm toán viên Gate 2 (độc lập hoàn toàn với quá trình triển khai M1, M2, M3)
- **Kết luận nghiệm thu (Gate 2 Verdict):** **APPROVED** *(Không có lỗi nghiêm trọng/chặn nghiệm thu; các khuyến nghị học thuật không chặn nghiệm thu được ghi nhận chi tiết bên dưới)*

---

## 1. Bảng điểm Rubric tổng hợp (Thang 10)

| STT | Tiêu chí đánh giá | Trọng số | Điểm (/10) | Điểm quy đổi | Nhận xét tóm tắt |
|---|---|---:|---:|---:|---|
| 1 | **Phương pháp thực nghiệm, tiền xử lý & chống rò rỉ dữ liệu** | 30% | **9.2** | 2.76 | Chống leakage chặt chẽ (`conflict_keys` chỉ tính trên `train_dd`, `test_dd = 549` bất biến), sửa đúng lỗi `teencode.json`, tách token đặc biệt an toàn; còn hạn chế nhỏ ở từ điển thủ công và `STAR_RE`. |
| 2 | **Nâng cấp đặc trưng & mô hình ML cổ điển / TF-IDF, diễn giải & phân tích lỗi** | 25% | **9.0** | 2.25 | Tuân thủ nghiêm ngặt ML cổ điển; nâng cấp đa nhánh `ColumnTransformer` (`37,896` features) + `VotingEnsemble` vượt mốc baseline trên CV; trung thực không đổi sang `CalibratedRidge` theo Test; thiếu kiểm định ý nghĩa thống kê (McNemar / CI). |
| 3 | **Chất lượng mã nguồn, kiểm thử tự động, notebooks & giao diện demo** | 25% | **9.3** | 2.33 | Kiến trúc mô-đun `src/` rõ ràng, hết `FutureWarning` trên `sklearn 1.10.0`, `35/35 pytest` thực chất đạt 100%, 5 notebook thực thi sạch, Gradio hỗ trợ `Domain` & lịch sử duyệt; còn biến `clean_tokens_neg` dư nhẹ ở suy luận. |
| 4 | **Báo cáo (`README.md`), slide (`.tex`/`.pptx`) & kịch bản thuyết trình 15 phút** | 20% | **9.2** | 1.84 | Số liệu khớp 100% giữa `model_meta.json`, CSV, `README.md`, `.tex`, `.pptx` và kịch bản; `.pptx` chuẩn 14 slide HUST (`Segoe UI`, `14/16/22 pt`); cần lưu ý `.tex` chưa biên dịch PDF cục bộ và ghi chú lưới `0.40`/`0.50`. |
| **Tổng cộng** | | **100%** | | **9.18 / 10** | **Xuất sắc (Mức A+)** — Đạt yêu cầu bài tập lớn IT3190 ở mức rất tốt. |

---

## 2. Bằng chứng kiểm chứng độc lập (Verification Evidence)

Toàn bộ các kết quả dưới đây được kiểm toán trực tiếp trên kho mã nguồn và dữ liệu hiện hữu tại thời điểm nghiệm thu:

1. **Tuân thủ ràng buộc ML cổ điển / TF-IDF:**
   - Kiểm tra AST trên `src/*.py`, `app/demo_gradio.py`, `notebooks/01..05*.ipynb` và `requirements.txt` (`pandas`, `numpy`, `scikit-learn>=1.10.0`, `matplotlib`, `datasets`, `pyvi`, `joblib`, `jupyter`, `gradio`): **0** thư viện Deep Learning / Transformer (`torch`, `transformers`, `tensorflow`, `keras`, `sentence-transformers`). `PhoBERT` chỉ xuất hiện ở mục *Hạn chế & Hướng phát triển*.
2. **Tính toàn vẹn dữ liệu & chống rò rỉ (`src/preprocess.py`, `data/processed/*.csv`):**
   - Hàm `deduplicate_splits()` tính `conflict_keys` nội bộ trên `df_train_clean` (`groupby(key)["label"].nunique()`), không đọc `df_test["label"]`.
   - Kiểm chứng kích thước thực tế: `train_dd.csv` = `(4136, 6)` (`pos_rate=0.5389`), `val_dd.csv` = `(544, 6)` (`pos_rate=0.5184`), `test_dd.csv` = `(549, 6)` (`pos_rate=0.5082`), `0` nhãn `NaN`, tập khóa `clean_tokens` giao nhau giữa 3 tập bằng rỗng.
   - Kiểm chứng sửa lỗi tiền xử lý: `resources/teencode.json` đã bỏ `"qua": "quá"`, giữ `"mà"` khỏi `STOPWORDS`, hàm `_split_special_tokens()` tách được `nhĩ_emo_pos` → `nhĩ emo_pos`, `ACCENTED_REPEAT_RE` thu gọn từ kéo dài có dấu và `extract_text_signals()` bắt `has_elongated` trước khi thu gọn.
3. **Kiểm chứng mô hình, số liệu & đối chiếu tài liệu (`models/model_meta.json`, `reports/*.csv`):**
   - Nạp trực tiếp `models/best_pipeline.joblib` (`ColumnTransformer` `37,896` đặc trưng = `25,000` word + `12,881` char + `11` meta + `4` domain; `VotingEnsemble` gồm `CalibratedSVC(C=0.4)`, `LogisticRegression(alpha=0.2)`, `CalibratedRidge(alpha=1.2)` trọng số `[2, 1, 1]`) và chạy suy luận trên `test_dd.csv` tại `best_threshold = 0.55`:
     - **Có `domain`:** `Accuracy = 0.9162`, `Precision(1) = 0.9003`, `Recall(1) = 0.9391`, `F1(1) = 0.9193`, `F1-macro = 0.9161`, Confusion Matrix `[[241, 29], [17, 262]]` (`46` lỗi: `29 FP`, `17 FN`; theo domain: `app=21`, `fashion=12`, `cosmetic=12`, `mobile=1`). Khớp tuyệt đối với `model_meta.json`, `reports/error_analysis.csv` và `reports/figures/confusion_matrix_test.png`.
     - **Khi che `domain="unknown"`:** `Accuracy = 0.9126`, `Precision(1) = 0.9110`, `Recall(1) = 0.9176`, `F1(1) = 0.9143`, `F1-macro = 0.9125`. Khớp tuyệt đối với `model_meta.json` và `reports/experiment_comparison.csv`.
     - **Tối ưu ngưỡng trên `val_dd.csv`:** Kiểm tra tại `0.40` (`F1=0.9205`, `R=0.9645`, `P=0.8803`), `0.50` (`F1=0.9255`, `R=0.9468`, `P=0.9051`, `Acc=0.9210`) và `0.55` (`F1=0.9279`, `R=0.9362`, `P=0.9199`, `Acc=0.9246`). Khớp 100% với `README.md`, `.tex`, `.pptx` và `THUYET_TRINH_15_PHUT.md`.
4. **Kiểm thử tự động (`tests/`), Notebooks (`notebooks/01..05*.ipynb`) & Demo (`app/demo_gradio.py`):**
   - Thực thi `python -B -m pytest -q -p no:cacheprovider tests/`: **35/35 passed trong 18.62s** (`24` test trong `tests/test_pipeline.py`, `11` test trong `tests/test_demo.py`, có kiểm thử đột biến đối kháng nhãn `df_test` trong `test_deduplicate_splits_anti_leakage_and_counts` và kiểm thử khởi chạy Gradio non-blocking `prevent_thread_lock=True`).
   - Kiểm toán JSON cả 5 notebook (`01`–`05`): `0` lỗi thực thi (`error`), `0` cảnh báo `FutureWarning`/`DeprecationWarning`, `0` lệnh `%pip`/`!pip install`.
5. **Kiểm toán Slide PowerPoint (`slides/BTL_Nhom22_slides_hust.pptx`):**
   - Đủ `14` slide, tỷ lệ `16:9` (`13.33 x 7.5` inch), duy nhất 1 họ font `['Segoe UI']`, đúng 3 cỡ chữ `[14.0, 16.0, 22.0]` pt, nhúng đầy đủ 7 biểu đồ cập nhật từ `reports/figures/`.

---

## 3. Nhận xét chi tiết theo từng tiêu chí

### Tiêu chí 1: Phương pháp thực nghiệm, tiền xử lý & chống rò rỉ dữ liệu (`9.2 / 10`)
- **Điểm mạnh:**
  - Quy trình chống rò rỉ được thiết kế bài bản từ gốc: khử trùng dựa trên `clean_tokens` sau tách từ (bắt cả câu gần trùng), tính `conflict_keys` chỉ trên `df_train` để không rò nhãn `test`/`val`, và cố định `test_dd = 549` mẫu qua `assert` trong `prepare_viocd_splits()` và `run_experiments_cv()`.
  - Phát hiện và khắc phục được các lỗi tiền xử lý có tác động định lượng rõ ràng: loại bỏ `"qua": "quá"` (vốn phá hỏng >131 văn bản như `"hôm qua"`), xử lý biến thể emoji ẩn `\ufe0f`/`\u200d`, tách token đặc biệt khỏi lỗi dính từ của `ViTokenizer` (`nhĩ_emo_pos`), giữ lại liên từ tương phản `"mà"`. Việc chạy lại 3 baseline cũ trên dữ liệu đã làm sạch (`rerun_baseline`) giúp tách bạch rõ đóng góp của tiền xử lý (`LinearSVC` tăng Test `F1(1)` từ `0.9191` lên `0.9204`; `LogisticRegression` từ `0.9135` lên `0.9201`).
- **Điểm yếu / Hạn chế:**
  - `STAR_RE = re.compile(r"\b([1-5])\s*(?:star|sao|☆|⭐)")` vẫn xử lý chưa triệt để chuỗi ghép lỗi gõ như `"5 1star"` trong `error_analysis.csv` dòng 38 (biến thành `"5 star_1"`, gây hiểu nhầm đánh giá 5 sao thành 1 sao).
  - Bộ từ điển `resources/teencode.json` vẫn dựa vào quy tắc thủ công; một số ánh xạ ngắn như `"ok": "tốt"` hoặc `"j": "gì"` dễ bị cũ khi gặp tiếng lóng mới hoặc ngữ cảnh tiếng Anh xen kẽ.

### Tiêu chí 2: Nâng cấp đặc trưng & mô hình ML cổ điển, diễn giải & phân tích lỗi (`9.0 / 10`)
- **Điểm mạnh:**
  - Kiến trúc `ColumnTransformer` đa góc nhìn (`word` + `char_wb (3-5)` + `11 meta` + `domain`) bám sát đặc thù dữ liệu ViOCD (lỗi chính tả/không dấu như `van con gàu`, chênh lệch độ dài 38.5 vs 18.5 từ, và phân bố phàn nàn lệch mạnh theo `domain`: `app` 75.1% vs `mobile` 29.6%).
  - Đã thử nghiệm đa dạng các họ ML cổ điển (`ComplementNB`, `SGDClassifier`, `CalibratedRidge`, `CalibratedLinearSVC`, `NBFeatureTransformer` kiểu Wang & Manning có chặn cột 0/phương sai 0, `VotingClassifier`, `StackingClassifier`) cùng bảng ablation chuẩn mực trên 5-fold CV.
  - **Điểm cộng đạo đức nghiên cứu rất lớn:** Dù `CalibratedRidge(alpha=0.8)` đạt `Test F1(1) = 0.9233` (cao hơn `0.9193` của `VotingEnsemble` trên `test_dd`), nhóm giữ vững kỷ luật khoa học, **không chọn lại mô hình theo Test** mà khóa `VotingEnsemble` vì thắng trên 5-fold CV (`0.9169` vs `0.9145`).
  - Có đối chứng trường hợp `domain="unknown"` tại suy luận (`0.9193` → `0.9143` F1(1), `0.9162` → `0.9126` Accuracy) và phân tích 46 ca lỗi kèm diễn giải trọng số đa nhánh qua `_extract_feature_weights()`.
- **Điểm yếu / Hạn chế:**
  - **Thiếu đánh giá độ bất định thống kê:** Tập `test_dd` chỉ có `n = 549` mẫu. Khi tính khoảng tin cậy Bootstrap 95% (2,000 lần lấy mẫu lại) trên `VotingEnsemble (th=0.55)`, `Test F1(1)` nằm trong `[0.8956, 0.9418]` và `Test Accuracy` trong `[0.8944, 0.9399]` (biên độ `±2.3%`). Do đó, chênh lệch `0.9193` (`VotingEnsemble`) so với `0.9233` (`CalibratedRidge`, chênh ~2–3 mẫu) hay `0.9204` (`LinearSVC re-run`) nằm hoàn toàn trong phương sai lấy mẫu; báo cáo nên bổ sung độ lệch chuẩn giữa các fold CV (`std`) hoặc kiểm định McNemar để lập luận chặt chẽ hơn.
  - **Tác động của `domain` và nhánh `meta`:** Trong bảng ablation (`ablation_results.csv`), bổ sung `meta` vào `word+char` làm `CV F1(1)` giảm nhẹ (`0.9116 → 0.9107`), chỉ khi đi kèm `domain` thì `word+char+meta+domain` (`0.9166`) mới nhỉnh hơn `word+char+domain` (`0.9160`). Ngoài ra, trọng số các nhánh (`1.0 / 0.8 / 0.1 / 0.35`) và tập siêu tham số của các base estimator trong `VotingEnsemble` (`C=0.4`, `alpha=0.2`, `alpha=1.2`) được chọn bán thủ công chứ chưa tối ưu đồng thời bằng tìm kiếm hệ thống. Đáng chú ý, `VotingEnsemble (No-Domain)` đạt `Test F1(1) = 0.9215` (chỉ có `CV F1(1) = 0.9122`), cho thấy sự phụ thuộc vào biến `domain` cần được lưu ý khi triển khai ngoài tập dữ liệu không rõ lĩnh vực.
  - **Biên ranh giới với câu góp ý/tương phản nhẹ:** Ngay cả trong `05_demo.ipynb`, câu mẫu kinh điển `"Mua 5 đôi mà gởi có 2 đôi ạ"` (`domain="fashion"`) nhận xác suất `p_complaint = 0.4692 < 0.55` nên vẫn bị dự đoán nhầm sang `không phàn nàn` (tương đồng với dòng 25 trong `error_analysis.csv` có `p_complaint = 0.495`), phản ánh giới hạn cố hữu của biểu diễn túi từ khi thiếu hiểu biết định lượng/suy luận logic (`5 đôi` vs `2 đôi`).

### Tiêu chí 3: Chất lượng mã nguồn, kiểm thử tự động, notebooks & giao diện demo (`9.3 / 10`)
- **Điểm mạnh:**
  - Mã nguồn sạch, tuân thủ nguyên tắc *Single Source of Truth* (notebooks và Gradio đều gọi trực tiếp hàm trong `src/`), tương thích tốt `scikit-learn 1.10.0` (đổi `C` sang `alpha=1/C`, không còn `FutureWarning`), xử lý đầy đủ đầu vào biên (`None`, `NaN`, chuỗi rỗng, danh sách rỗng `predict([]) -> []`, kiểm tra độ dài `domains` ném `ValueError`).
  - Bộ kiểm thử `35/35 pytest` có giá trị kiểm chứng thực chất (không mock giả hành vi cốt lõi), kiểm tra cả `NBFeatureTransformer` với cột toàn 0/hằng số, kiểm tra khả năng tương thích ngược `analyze_comments(text)` 1 tham số lẫn 2 tham số, và kiểm thử `demo.launch(prevent_thread_lock=True)`.
  - 5 notebook chạy mượt từ đầu đến cuối không lỗi, không ghi đè lệch artifact trong `02_tfidf.ipynb`.
- **Điểm yếu / Hạn chế:**
  - Cột `clean_tokens_neg` (`mark_negation=True`) vẫn được sinh và lưu trong `prepare_viocd_splits()` và tạo trong DataFrame của `src/predict.py` dù pipeline thắng cuộc (`best_pipeline.joblib`) không dùng nhánh này, làm tăng nhẹ chi phí `ViTokenizer.tokenize` lúc suy luận hàng loạt (mất thêm một lần tách từ không sử dụng).
  - Trong `_extract_feature_weights()` (`src/evaluate.py`), việc chuẩn hóa L2 vector trọng số của từng mô hình con trước khi cộng theo trọng số voting (`[2, 1, 1]`) là hợp lý để trực quan hóa định hướng từ khóa, nhưng cần hiểu đó là *trọng số đóng góp xấp xỉ* chứ không phải hệ số suy diễn trực tiếp của từng xác suất đã hiệu chỉnh (`CalibratedClassifierCV`).

### Tiêu chí 4: Báo cáo (`README.md`), slide (`.tex`/`.pptx`) & kịch bản thuyết trình 15 phút (`9.2 / 10`)
- **Điểm mạnh:**
  - Tính nhất quán số liệu rất cao: mâu thuẫn giữa Slide 11 và Slide 12 trước đây đã được xử lý triệt để; toàn bộ chỉ số trong `README.md`, `BTL_Nhom22_slides.tex`, `BTL_Nhom22_slides_hust.pptx` và `THUYET_TRINH_15_PHUT.md` khớp 100% với `model_meta.json` và `reports/*.csv`.
  - Bố cục thuyết trình 15 phút phân bổ thời gian hợp lý (~13 phút trình bày + 2 phút hỏi đáp), có sẵn 4 câu hỏi phản biện trọng tâm rất sát thực tế hội đồng (tại sao không chọn `CalibratedRidge`, ảnh hưởng khi thiếu `domain`, vai trò `char_wb`, tác động sửa `teencode.json`).
  - Bản `.pptx` đạt chuẩn trình bày học thuật HUST (`14` slides, `Segoe UI`, đúng 3 cỡ chữ `14/16/22 pt`, biểu đồ sắc nét).
- **Điểm yếu / Hạn chế:**
  - Môi trường máy hiện tại chưa cài `pdflatex` / `xelatex`, nên tệp `slides/thamkhao/BTL_Nhom22_slides.tex` mới được kiểm toán ở mức mã nguồn LaTeX chứ chưa biên dịch ra PDF để kiểm tra lỗi tràn khung (*overfull vbox/hbox*) thực tế.
  - Ở `README.md` mục 6.3 và Slide 10 có nêu mô tả *"quét bước `0.02` trong `[0.25, 0.70]`"* và liệt kê các mốc `0.40`, `0.50`, `0.55`. Về mặt số học, `np.arange(0.25, 0.71, 0.02)` đi qua các bước lẻ (`0.39, 0.41, ..., 0.49, 0.51, ..., 0.55`); các con số tại `0.40` (`F1=0.9205`) và `0.50` (`F1=0.9255`) là chính xác khi tính trực tiếp trên `val_dd`, nhưng nên chú thích rõ đó là *mốc tham chiếu minh họa* (và ngưỡng mặc định `0.50`) bên cạnh lưới bước `0.02`.

---

## 4. Khuyến nghị cải tiến cho các bước tiếp theo (Không chặn nghiệm thu)

1. **Bổ sung thống kê độ tin cậy khi báo cáo:** Lưu thêm `cv_f1_std` trong `experiment_comparison.csv` và tính kiểm định McNemar / Bootstrap CI 95% trên `test_dd` để chứng minh sự khác biệt giữa các mô hình là do tín hiệu thực hay phương sai mẫu nhỏ (`n = 549`).
2. **Tối ưu tốc độ suy luận trong `src/predict.py`:** Chỉ tính `clean_tokens_neg` khi `model` thực sự tham chiếu cột này (hoặc bỏ hẳn khỏi bước suy luận mặc định nếu không dùng nhánh negation-marking), giúp giảm một nửa số lần gọi `ViTokenizer.tokenize`.
3. **Tinh chỉnh regex số sao & cập nhật từ điển:** Chỉnh `STAR_RE` để tránh tách nhầm cụm dạng `"5 1star"` thành `"5 star_1"`, đồng thời thiết lập script bán tự động phát hiện OOV trên `train_dd` để bảo trì `resources/teencode.json`.
4. **Biên dịch thử tệp `.tex` trên Overleaf hoặc TeX Live:** Trước buổi bảo vệ nếu dùng bản LaTeX Beamer, cần biên dịch ra PDF để kiểm tra bố cục bảng Slide 10, Slide 12 không bị tràn lề dưới.
5. **Khám phá ngoài phạm vi bài tập lớn (Future Work):** Thử nghiệm đối chứng với PhoBERT / ViSoBERT hoặc phân loại đa nhãn theo khía cạnh (chất lượng, giao hàng, đóng gói, vận hành app) để xử lý tốt các ca vừa khen vừa góp ý nhẹ.
