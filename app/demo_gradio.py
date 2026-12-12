"""Giao diện web demo phát hiện phàn nàn bằng Gradio (gộp 1/nhiều dòng, hỗ trợ domain + lịch sử duyệt)."""
from datetime import datetime
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import joblib
import pandas as pd

from src.config import BEST_PIPELINE_PATH, META_PATH, MODEL_DIR, REPORT_DIR
from src.predict import load_threshold, predict, summarize

HISTORY_PATH = REPORT_DIR / "prediction_history.csv"
HISTORY_COLS = [
    "Ngày giờ",
    "Bình luận",
    "Nhãn",
    "Dự đoán",
    "P(phàn nàn)",
    "P(không phàn nàn)",
]
DOMAIN_CHOICES = ["Không chọn", "app", "fashion", "cosmetic", "mobile"]


def _load_model_artifacts():
    """Nạp best_pipeline.joblib (ưu tiên) hoặc fallback sang cặp vectorizer + logreg rời."""
    meta = {}
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    if BEST_PIPELINE_PATH.exists():
        loaded_model = joblib.load(BEST_PIPELINE_PATH)
        loaded_vec = None
    else:
        loaded_vec = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
        loaded_model = joblib.load(MODEL_DIR / "logreg_model.joblib")

    model_name = meta.get("best_model_name", type(loaded_model).__name__)
    return loaded_model, loaded_vec, model_name, meta


model, vectorizer, ACTIVE_MODEL_NAME, MODEL_META = _load_model_artifacts()
ACTIVE_THRESHOLD = load_threshold()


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


def analyze_comments(raw_text: str, domain: str = "Không chọn"):
    """Phân tích 1 hoặc nhiều bình luận (mỗi dòng là 1 bình luận, domain tùy chọn)."""
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    if not lines:
        return [], {}, [], "Vui lòng nhập ít nhất 1 bình luận."
    dom_arg = domain if (domain and str(domain).strip() and domain != "Không chọn") else "unknown"
    results = predict(lines, model, vectorizer=vectorizer, domains=dom_arg)
    table = [
        [r["text"], r["label_name"], r["p_complaint"], r["p_no_complaint"]]
        for r in results
    ]
    dom_note = f" (domain={dom_arg})" if dom_arg != "unknown" else ""
    return (
        table,
        summarize(results),
        results,
        f"Đã phân tích {len(results)} bình luận{dom_note}. Bấm 'Lưu vào lịch sử' để lưu.",
    )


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
    gr.Markdown(
        f"# Phát hiện phàn nàn trong đánh giá TMĐT tiếng Việt (Nhóm 22 - IT3190)\n"
        f"*Mô hình đang dùng (`best_model_name`): `{ACTIVE_MODEL_NAME}` | "
        f"Ngưỡng phân loại (`best_threshold`): `{ACTIVE_THRESHOLD}`*"
    )
    latest_state = gr.State([])

    with gr.Tab("Phân tích bình luận"):
        with gr.Row():
            inp = gr.Textbox(
                lines=6,
                scale=4,
                label="Nhập 1 hoặc nhiều bình luận (mỗi dòng là 1 bình luận)",
                placeholder="Ví dụ:\nSản phẩm đẹp, đóng gói cẩn thận ❤️\nGiao sai màu, shop ko rep 😡",
            )
            domain_inp = gr.Dropdown(
                choices=DOMAIN_CHOICES,
                value="Không chọn",
                scale=1,
                label="Lĩnh vực (Domain - tùy chọn)",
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
        inputs=[inp, domain_inp],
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
