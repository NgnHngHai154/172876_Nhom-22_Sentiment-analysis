"""Dự đoán phát hiện phàn nàn và thống kê trên văn bản thô."""
from src.config import LABEL_NAMES
from src.preprocess import preprocess, segment


def predict(texts, model, vectorizer):
    """Phát hiện phàn nàn trong văn bản THÔ.

    texts: 1 chuỗi hoặc list chuỗi.
    Trả về list dict với label, label_name, p_complaint, p_no_complaint.
    """
    if isinstance(texts, str):
        texts = [texts]
    cleaned = [segment(preprocess(t)) for t in texts]
    X = vectorizer.transform(cleaned)
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]
    return [
        {
            "text": t,
            "label": int(lb),
            "label_name": LABEL_NAMES[int(lb)],
            "p_complaint": round(float(p), 4),
            "p_no_complaint": round(float(1.0 - p), 4),
        }
        for t, lb, p in zip(texts, preds, probs)
    ]


def summarize(results):
    """Thống kê tỷ lệ phàn nàn từ kết quả predict."""
    n = len(results)
    complaint = sum(1 for r in results if r["label"] == 1)
    no_complaint = n - complaint
    return {
        "n": n,
        "complaint": complaint,
        "no_complaint": no_complaint,
        "complaint_ratio": round(complaint / n, 4) if n else 0.0,
        "no_complaint_ratio": round(no_complaint / n, 4) if n else 0.0,
    }
