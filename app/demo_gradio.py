"""Giao diện web demo phát hiện phàn nàn bằng Gradio (gộp 1/nhiều dòng + lịch sử duyệt)."""
from datetime import datetime
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import joblib
import pandas as pd

from src.config import MODEL_DIR, REPORT_DIR
from src.predict import predict, summarize

HISTORY_PATH = REPORT_DIR / "prediction_history.csv"
HISTORY_COLS = [
    "Ngày giờ",
    "Bình luận",
    "Nhãn",
    "Dự đoán",
    "P(phàn nàn)",
    "P(không phàn nàn)",
]

vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
model = joblib.load(MODEL_DIR / "logreg_model.joblib")


def _read_history_df() -> pd.DataFrame:
    if HISTORY_PATH.exists() and HISTORY_PATH.stat().st_size > 0:
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame(columns=HISTORY_COLS)


def _format_history_view(df: pd.DataFrame):
    if df.empty:
        return df, {"n": 0, "complaint": 0, "no_complaint": 0, "complaint_ratio": 0.0}
    n = len(df)
    complaint = int((df["Nhãn"] == 1).sum())
    no_complaint = n - complaint
    stats = {
        "n": n,
        "complaint": complaint,
        "no_complaint": no_complaint,
        "complaint_ratio": round(complaint / n, 4),
    }
    return df.iloc[::-1].reset_index(drop=True), stats


def analyze_comments(raw_text: str):
    """Phân tích 1 hoặc nhiều bình luận (mỗi dòng là 1 bình luận)."""
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    if not lines:
        return [], {}, [], "Vui lòng nhập ít nhất 1 bình luận."
    results = predict(lines, model, vectorizer)
    table = [
        [r["text"], r["label_name"], r["p_complaint"], r["p_no_complaint"]]
        for r in results
    ]
    return table, summarize(results), results, f"Đã phân tích {len(results)} bình luận. Bấm 'Lưu vào lịch sử' để lưu."


def save_to_history(latest_results):
    """Lưu các bình luận vừa phân tích vào lịch sử kèm ngày giờ."""
    if not latest_results:
        df_hist = _read_history_df()
        view_df, stats = _format_history_view(df_hist)
        return "Chưa có kết quả để lưu. Hãy bấm 'Phân tích' trước.", view_df, stats

    now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    new_rows = [
        {
            "Ngày giờ": now_str,
            "Bình luận": r["text"],
            "Nhãn": r["label"],
            "Dự đoán": r["label_name"],
            "P(phàn nàn)": r["p_complaint"],
            "P(không phàn nàn)": r["p_no_complaint"],
        }
        for r in latest_results
    ]
    df_hist = _read_history_df()
    df_updated = pd.concat([df_hist, pd.DataFrame(new_rows)], ignore_index=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_updated.to_csv(HISTORY_PATH, index=False, encoding="utf-8-sig")

    view_df, stats = _format_history_view(df_updated)
    return f"Đã lưu {len(new_rows)} bình luận lúc {now_str}.", view_df, stats


def refresh_history():
    df_hist = _read_history_df()
    return _format_history_view(df_hist)


def clear_history():
    if HISTORY_PATH.exists():
        HISTORY_PATH.unlink()
    empty = pd.DataFrame(columns=HISTORY_COLS)
    view_df, stats = _format_history_view(empty)
    return "Đã xóa toàn bộ lịch sử duyệt.", view_df, stats


with gr.Blocks(title="Phát hiện phàn nàn - Nhóm 22 IT3190") as demo:
    gr.Markdown("# Phát hiện phàn nàn trong đánh giá TMĐT tiếng Việt (Nhóm 22 - IT3190)")
    latest_state = gr.State([])

    with gr.Tab("Phân tích bình luận"):
        inp = gr.Textbox(
            lines=6,
            label="Nhập 1 hoặc nhiều bình luận (mỗi dòng là 1 bình luận)",
            placeholder="Ví dụ:\nSản phẩm đẹp, đóng gói cẩn thận ❤️\nGiao sai màu, shop ko rep 😡",
        )
        with gr.Row():
            btn_analyze = gr.Button("Phân tích", variant="primary")
            btn_save = gr.Button("Lưu vào lịch sử")

        status_msg = gr.Textbox(label="Trạng thái", interactive=False)
        out_table = gr.Dataframe(
            headers=["Bình luận", "Dự đoán", "P(phàn nàn)", "P(không phàn nàn)"],
            label="Chi tiết từng bình luận",
        )
        out_summary = gr.JSON(label="Thống kê tổng hợp")

    with gr.Tab("Lịch sử duyệt"):
        with gr.Row():
            btn_refresh = gr.Button("Làm mới")
            btn_clear = gr.Button("Xóa lịch sử")
        hist_status = gr.Textbox(label="Thông báo", interactive=False)
        hist_table = gr.Dataframe(headers=HISTORY_COLS, label="Lịch sử bình luận đã lưu (mới nhất ở trên)")
        hist_summary = gr.JSON(label="Thống kê lịch sử")

    btn_analyze.click(
        analyze_comments,
        inputs=inp,
        outputs=[out_table, out_summary, latest_state, status_msg],
    )
    btn_save.click(
        save_to_history,
        inputs=latest_state,
        outputs=[status_msg, hist_table, hist_summary],
    )
    btn_refresh.click(refresh_history, outputs=[hist_table, hist_summary])
    btn_clear.click(clear_history, outputs=[hist_status, hist_table, hist_summary])
    demo.load(refresh_history, outputs=[hist_table, hist_summary])


if __name__ == "__main__":
    demo.launch()
